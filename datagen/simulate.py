#!/usr/bin/env python3
"""
Run SUMO via TraCI and collect per-junction features for:
  - Congestion regression  (targets: future queue / delay / congestion_ratio)
  - RL traffic signal control (state: queue, pressure, phase, speed, ...)

All settings are read from sim_config.yaml.

Run from datagen/ directory:
    python simulate.py --scenario morning_peak
    python simulate.py --scenario all          # runs every period in config

Output: output/features_{scenario}.csv
"""
import os
import sys
import csv
import math
import random
import argparse
from collections import defaultdict, deque
from statistics import mean as _mean, stdev as _stdev

import yaml
import traci
import sumolib

CFG_FILE = "sim_config.yaml"


# ─── Config ──────────────────────────────────────────────────────────────────

def _load_cfg():
    with open(CFG_FILE) as f:
        return yaml.safe_load(f)

CFG = _load_cfg()

NET_FILE          = CFG["network"]["net_file"]
DETECTOR_FILE     = CFG["network"]["detector_file"]
VTYPES_FILE       = CFG["network"]["vtypes_file"]
OUTPUT_DIR        = CFG["simulation"]["output_dir"]
STEP_LENGTH       = CFG["simulation"]["step_length"]
COLLECTION_STEP   = CFG["simulation"]["collection_interval"]
TELEPORT_TIME     = CFG["simulation"]["teleport_time"]

TL_JUNCTIONS      = {v["id"]: k for k, v in CFG["junctions"].items()}

FREE_FLOW_SPEED   = CFG["features"]["free_flow_speed_ms"]
SPILLBACK_THRESH  = CFG["features"]["spillback_threshold"]
ROLLING_WINDOWS   = CFG["features"]["rolling_window_steps"]   # e.g. [3, 6]
TARGET_HORIZONS   = CFG["features"]["target_horizons_s"]       # e.g. [30, 60, 120]

THROUGHPUT_WINDOW = 60     # rolling window (seconds) for throughput / arrival rate
AVG_VEH_GAP      = 5.0    # mixed fleet: 75% motorcycle (4m slot) + 25% car (7m slot) → ~5m avg
DAY_SECONDS       = 86400

SUMO_BINARY       = "sumo"
VALID_DAY_TYPES   = ["weekday", "weekend"]


# ─── Column schema (built from config) ───────────────────────────────────────

def _build_columns():
    cols = [
        # identifiers
        "sim_time", "scenario", "day_type", "junction_id", "junction_name",
        # queue / demand
        "queue_total", "queue_mean_per_lane",
        "vehicles_total", "outgoing_vehicles",
        "lane_density",          # vehicles per 100 m of incoming lane
        "vc_ratio",              # vehicles_total / lane_capacity  [0-1]
        # speed / occupancy
        "mean_speed_ms", "mean_occupancy_pct",
        "speed_ratio",           # mean_speed / free_flow_speed  [0-1]
        # delay
        "total_waiting_s", "avg_delay_per_veh",
        # flow rates (rolling THROUGHPUT_WINDOW s)
        "arrival_rate_vpm",      # new vehicles arriving per minute
        "throughput_veh_per_min",
        # traffic-light phase
        "current_phase", "phase_elapsed_s", "time_to_switch_s", "n_phases",
        "green_phase",           # 1 if phase contains green signal
        "cycle_progress",        # phase_elapsed / (phase_elapsed + time_to_switch)
        # RL pressure metric
        "pressure",              # incoming_queue − outgoing_queue  (MaxPressure)
        "congestion_ratio",      # queue_total / lane_capacity  [0-1]
        # temporal derivatives
        "queue_growth",          # Δqueue  (1st derivative)
        "queue_acceleration",    # Δqueue_growth  (2nd derivative)
    ]
    # rolling statistics  (post-hoc)
    for w in ROLLING_WINDOWS:
        cols.append(f"rolling_queue_mean_{w}")
    cols.append(f"rolling_queue_std_{ROLLING_WINDOWS[-1]}")
    cols += [
        # edge-level inter-junction flow
        "upstream_edge_flow", "downstream_edge_flow",
        # network-wide (post-hoc, cross-junction)
        "network_queue_sum",
        "network_mean_congestion",
        "junction_queue_rank",   # 1 = most congested in network
        "upstream_spillback",    # 1 if any other junction congestion > threshold
        # cyclic time encoding
        "time_sin", "time_cos",
    ]
    # regression targets — absolute future value (post-hoc shifted time series)
    for h in TARGET_HORIZONS:
        cols.append(f"target_queue_{h}s")
    for h in TARGET_HORIZONS:
        cols.append(f"target_delay_{h}s")
    for h in TARGET_HORIZONS:
        cols.append(f"target_congestion_{h}s")
    # regression targets — delta (future - now): captures whether congestion is growing or clearing
    for h in TARGET_HORIZONS:
        cols.append(f"target_queue_delta_{h}s")
    for h in TARGET_HORIZONS:
        cols.append(f"target_delay_delta_{h}s")
    for h in TARGET_HORIZONS:
        cols.append(f"target_congestion_delta_{h}s")
    return cols

COLUMNS = _build_columns()


# ─── Per-junction collector ───────────────────────────────────────────────────

class JunctionCollector:
    """Collects raw TraCI features for one TL junction each collection step."""

    def __init__(self, tl_id: str, name: str, net: sumolib.net.Net):
        self.tl_id = tl_id
        self.name  = name

        node = net.getNode(tl_id)

        self.incoming_lanes = [
            lane.getID() for edge in node.getIncoming() for lane in edge.getLanes()
        ]
        self.outgoing_lanes = [
            lane.getID() for edge in node.getOutgoing() for lane in edge.getLanes()
        ]
        self.incoming_edges = [e.getID() for e in node.getIncoming()]
        self.outgoing_edges = [e.getID() for e in node.getOutgoing()]

        self.n_incoming       = max(len(self.incoming_lanes), 1)
        self.total_capacity   = sum(
            lane.getLength() / AVG_VEH_GAP
            for edge in node.getIncoming() for lane in edge.getLanes()
        )
        self.total_lane_len   = max(
            sum(lane.getLength() for edge in node.getIncoming() for lane in edge.getLanes()),
            1.0,
        )

        # Per-step state
        self.prev_queue        = 0
        self.prev_queue_growth = 0
        self.last_phase        = -1
        self.phase_start_time  = 0.0

        # Rolling buffers
        self._prev_out_vehs: set  = set()
        self._throughput_buf: list = []
        self._prev_in_vehs: set   = set()
        self._arrival_buf: list   = []

    def collect(self, sim_time: float) -> dict:
        # ── Incoming lane metrics ──────────────────────────────────────────
        queue_vals = [traci.lane.getLastStepHaltingNumber(l) for l in self.incoming_lanes]
        count_vals = [traci.lane.getLastStepVehicleNumber(l)  for l in self.incoming_lanes]
        speed_vals = [traci.lane.getLastStepMeanSpeed(l)       for l in self.incoming_lanes]
        occ_vals   = [traci.lane.getLastStepOccupancy(l)       for l in self.incoming_lanes]
        wait_vals  = [traci.lane.getWaitingTime(l)             for l in self.incoming_lanes]

        queue_total    = sum(queue_vals)
        vehicles_total = sum(count_vals)
        total_waiting  = sum(wait_vals)
        mean_speed     = sum(speed_vals) / self.n_incoming
        mean_occ       = sum(occ_vals)   / self.n_incoming
        avg_delay      = total_waiting   / max(vehicles_total, 1)

        lane_density   = (vehicles_total / self.total_lane_len) * 100.0
        vc_ratio       = vehicles_total / max(self.total_capacity, 1)
        speed_ratio    = mean_speed     / FREE_FLOW_SPEED

        # ── Outgoing lane metrics ─────────────────────────────────────────
        out_queue = sum(traci.lane.getLastStepHaltingNumber(l) for l in self.outgoing_lanes)
        out_veh   = sum(traci.lane.getLastStepVehicleNumber(l) for l in self.outgoing_lanes)
        pressure  = queue_total - out_queue
        congestion_ratio = queue_total / max(self.total_capacity, 1)

        # ── Temporal derivatives ──────────────────────────────────────────
        queue_growth       = queue_total - self.prev_queue
        queue_acceleration = queue_growth - self.prev_queue_growth
        self.prev_queue_growth = queue_growth
        self.prev_queue        = queue_total

        # ── Throughput (vehicles newly on outgoing lanes) ─────────────────
        cur_out_vehs: set = set()
        for l in self.outgoing_lanes:
            cur_out_vehs.update(traci.lane.getLastStepVehicleIDs(l))
        new_through = len(cur_out_vehs - self._prev_out_vehs)
        self._prev_out_vehs = cur_out_vehs
        self._throughput_buf.append((sim_time, new_through))
        self._throughput_buf = [
            (t, v) for t, v in self._throughput_buf if t > sim_time - THROUGHPUT_WINDOW
        ]
        throughput_vpm = sum(v for _, v in self._throughput_buf) / (THROUGHPUT_WINDOW / 60.0)

        # ── Arrival rate (vehicles newly on incoming edges) ───────────────
        cur_in_vehs: set = set()
        for e in self.incoming_edges:
            cur_in_vehs.update(traci.edge.getLastStepVehicleIDs(e))
        new_arrivals = len(cur_in_vehs - self._prev_in_vehs)
        self._prev_in_vehs = cur_in_vehs
        self._arrival_buf.append((sim_time, new_arrivals))
        self._arrival_buf = [
            (t, v) for t, v in self._arrival_buf if t > sim_time - THROUGHPUT_WINDOW
        ]
        arrival_rate_vpm = sum(v for _, v in self._arrival_buf) / (THROUGHPUT_WINDOW / 60.0)

        # ── Traffic-light phase ───────────────────────────────────────────
        phase = traci.trafficlight.getPhase(self.tl_id)
        if phase != self.last_phase:
            self.phase_start_time = sim_time
            self.last_phase = phase

        next_switch    = traci.trafficlight.getNextSwitch(self.tl_id)
        time_to_switch = max(0.0, next_switch - sim_time)
        phase_elapsed  = sim_time - self.phase_start_time

        logic       = traci.trafficlight.getAllProgramLogics(self.tl_id)[0]
        n_phases    = len(logic.phases)
        phase_state = logic.phases[phase].state
        green_phase = 1 if ("G" in phase_state or "g" in phase_state) else 0

        total_phase_time = phase_elapsed + time_to_switch
        cycle_progress   = phase_elapsed / total_phase_time if total_phase_time > 0 else 0.0

        # ── Edge-level inter-junction flow ────────────────────────────────
        upstream_flow   = sum(traci.edge.getLastStepVehicleNumber(e) for e in self.incoming_edges)
        downstream_flow = sum(traci.edge.getLastStepVehicleNumber(e) for e in self.outgoing_edges)

        # ── Cyclic time encoding ──────────────────────────────────────────
        time_sin = math.sin(2 * math.pi * sim_time / DAY_SECONDS)
        time_cos = math.cos(2 * math.pi * sim_time / DAY_SECONDS)

        return {
            "sim_time":               sim_time,
            "junction_id":            self.tl_id,
            "junction_name":          self.name,
            "queue_total":            queue_total,
            "queue_mean_per_lane":    round(queue_total / self.n_incoming, 3),
            "vehicles_total":         vehicles_total,
            "outgoing_vehicles":      out_veh,
            "lane_density":           round(lane_density, 4),
            "vc_ratio":               round(vc_ratio, 4),
            "mean_speed_ms":          round(mean_speed, 3),
            "mean_occupancy_pct":     round(mean_occ, 3),
            "speed_ratio":            round(speed_ratio, 4),
            "total_waiting_s":        round(total_waiting, 2),
            "avg_delay_per_veh":      round(avg_delay, 3),
            "arrival_rate_vpm":       round(arrival_rate_vpm, 3),
            "throughput_veh_per_min": round(throughput_vpm, 3),
            "current_phase":          phase,
            "phase_elapsed_s":        round(phase_elapsed, 2),
            "time_to_switch_s":       round(time_to_switch, 2),
            "n_phases":               n_phases,
            "green_phase":            green_phase,
            "cycle_progress":         round(cycle_progress, 4),
            "pressure":               pressure,
            "congestion_ratio":       round(congestion_ratio, 4),
            "queue_growth":           queue_growth,
            "queue_acceleration":     queue_acceleration,
            "upstream_edge_flow":     upstream_flow,
            "downstream_edge_flow":   downstream_flow,
            "time_sin":               round(time_sin, 6),
            "time_cos":               round(time_cos, 6),
        }


# ─── Post-processing ──────────────────────────────────────────────────────────

def _add_rolling_stats(rows_by_junction: dict):
    """Rolling queue mean/std per junction time series."""
    for junc_rows in rows_by_junction.values():
        junc_rows.sort(key=lambda r: r["sim_time"])
        bufs = {w: deque(maxlen=w) for w in ROLLING_WINDOWS}
        for row in junc_rows:
            q = row["queue_total"]
            for w in ROLLING_WINDOWS:
                bufs[w].append(q)
                wlist = list(bufs[w])
                row[f"rolling_queue_mean_{w}"] = round(_mean(wlist), 3)
            largest = ROLLING_WINDOWS[-1]
            wlist = list(bufs[largest])
            row[f"rolling_queue_std_{largest}"] = (
                round(_stdev(wlist), 3) if len(wlist) > 1 else 0.0
            )


def _add_network_features(rows_by_time: dict):
    """Cross-junction features — requires all junctions collected for same sim_time."""
    for t_rows in rows_by_time.values():
        queues      = {r["junction_id"]: r["queue_total"]      for r in t_rows}
        congestions = {r["junction_id"]: r["congestion_ratio"] for r in t_rows}

        net_queue_sum   = sum(queues.values())
        net_mean_cong   = _mean(list(congestions.values()))
        sorted_ids      = sorted(queues, key=queues.get, reverse=True)
        ranks           = {jid: i + 1 for i, jid in enumerate(sorted_ids)}

        for r in t_rows:
            jid          = r["junction_id"]
            other_congs  = [c for j, c in congestions.items() if j != jid]
            spillback    = 1 if any(c > SPILLBACK_THRESH for c in other_congs) else 0

            r["network_queue_sum"]      = net_queue_sum
            r["network_mean_congestion"]= round(net_mean_cong, 4)
            r["junction_queue_rank"]    = ranks[jid]
            r["upstream_spillback"]     = spillback


def _add_regression_targets(rows_by_junction: dict):
    """Shift time series to produce absolute and delta regression target columns."""
    for junc_rows in rows_by_junction.values():
        junc_rows.sort(key=lambda r: r["sim_time"])
        n = len(junc_rows)

        for h in TARGET_HORIZONS:
            steps_ahead = h // COLLECTION_STEP
            for i, row in enumerate(junc_rows):
                fi = i + steps_ahead
                if fi < n:
                    future = junc_rows[fi]
                    row[f"target_queue_{h}s"]             = future["queue_total"]
                    row[f"target_delay_{h}s"]             = future["avg_delay_per_veh"]
                    row[f"target_congestion_{h}s"]        = future["congestion_ratio"]
                    row[f"target_queue_delta_{h}s"]       = future["queue_total"]       - row["queue_total"]
                    row[f"target_delay_delta_{h}s"]       = future["avg_delay_per_veh"] - row["avg_delay_per_veh"]
                    row[f"target_congestion_delta_{h}s"]  = future["congestion_ratio"]  - row["congestion_ratio"]
                else:
                    row[f"target_queue_{h}s"]             = ""
                    row[f"target_delay_{h}s"]             = ""
                    row[f"target_congestion_{h}s"]        = ""
                    row[f"target_queue_delta_{h}s"]       = ""
                    row[f"target_delay_delta_{h}s"]       = ""
                    row[f"target_congestion_delta_{h}s"]  = ""


# ─── Simulation runner ────────────────────────────────────────────────────────

def _placeholder_row():
    """Zero-filled placeholders for post-hoc columns added after simulation."""
    row = {}
    for w in ROLLING_WINDOWS:
        row[f"rolling_queue_mean_{w}"] = 0.0
    row[f"rolling_queue_std_{ROLLING_WINDOWS[-1]}"] = 0.0
    row["network_queue_sum"]       = 0
    row["network_mean_congestion"] = 0.0
    row["junction_queue_rank"]     = 0
    row["upstream_spillback"]      = 0
    for h in TARGET_HORIZONS:
        row[f"target_queue_{h}s"]            = ""
        row[f"target_delay_{h}s"]            = ""
        row[f"target_congestion_{h}s"]       = ""
        row[f"target_queue_delta_{h}s"]      = ""
        row[f"target_delay_delta_{h}s"]      = ""
        row[f"target_congestion_delta_{h}s"] = ""
    return row


def _vary_signal_timings(scenario: str, seed: int):
    """
    Randomise TL phase durations per run so the RL model sees varied cycle patterns.
    Peak scenarios get longer cycles (more vehicles to clear); night gets shorter ones.
    Uses best-effort TraCI calls — silently skips any TL that doesn't support modification.
    """
    rng  = random.Random(seed)
    bias = {"morning_peak": 1.15, "evening_peak": 1.15,
            "midday": 1.0, "night": 0.70}.get(scenario, 1.0)

    for tl_id in traci.trafficlight.getIDList():
        try:
            logics = traci.trafficlight.getAllProgramLogics(tl_id)
            if not logics:
                continue
            logic      = logics[0]
            Phase      = type(logic.phases[0])
            Logic      = type(logic)
            new_phases = []
            for phase in logic.phases:
                factor  = rng.uniform(0.85, 1.15) * bias
                new_dur = max(5, round(phase.duration * factor))
                min_dur = max(5, round(getattr(phase, "minDur", phase.duration) * factor))
                max_dur = max(5, round(getattr(phase, "maxDur", phase.duration) * factor))
                new_phases.append(Phase(new_dur, phase.state, min_dur, max_dur))
            traci.trafficlight.setProgramLogic(
                tl_id,
                Logic(logic.programID + "_v", logic.type,
                      logic.currentPhaseIndex, new_phases)
            )
            traci.trafficlight.setProgram(tl_id, logic.programID + "_v")
        except Exception:
            pass   # skip TLs that don't support logic replacement


def run(scenario: str, day_type: str, route_file: str, duration: int, output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    out_csv = os.path.join(output_dir, f"features_{day_type}_{scenario}.csv")

    sumo_cmd = [
        SUMO_BINARY,
        "-n",  NET_FILE,
        "-r",  route_file,
        "-a",  f"{VTYPES_FILE},{DETECTOR_FILE}",
        "--step-length",          str(STEP_LENGTH),
        "--time-to-teleport",     str(TELEPORT_TIME),
        "--collision.action",     "warn",
        "--no-warnings",
        "--duration-log.disable",
        "--begin",  "0",
        "--end",    str(duration),
    ]

    traci.start(sumo_cmd)
    _vary_signal_timings(scenario, random.randint(0, 99999))
    net = sumolib.net.readNet(NET_FILE, withInternal=False)

    collectors = {
        tl_id: JunctionCollector(tl_id, name, net)
        for tl_id, name in TL_JUNCTIONS.items()
    }

    all_rows: list = []
    step = 0

    while traci.simulation.getMinExpectedNumber() > 0 or step < duration:
        traci.simulationStep()
        step += 1

        if step % COLLECTION_STEP != 0:
            continue

        sim_time = traci.simulation.getTime()
        for collector in collectors.values():
            row = collector.collect(sim_time)
            row["scenario"] = scenario
            row["day_type"] = day_type
            row.update(_placeholder_row())
            all_rows.append(row)

    traci.close()
    print(f"  Collected {len(all_rows)} raw rows — running post-processing...")

    # Index by junction and time for post-processing passes
    rows_by_junction: dict = defaultdict(list)
    rows_by_time: dict     = defaultdict(list)
    for row in all_rows:
        rows_by_junction[row["junction_id"]].append(row)
        rows_by_time[row["sim_time"]].append(row)

    _add_rolling_stats(rows_by_junction)
    _add_network_features(rows_by_time)
    _add_regression_targets(rows_by_junction)

    # Sort final output by time then junction name
    all_rows.sort(key=lambda r: (r["sim_time"], r["junction_name"]))

    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"  Saved → {out_csv}  ({len(all_rows)} rows × {len(COLUMNS)} features)")
    return out_csv


# ─── Entry point ─────────────────────────────────────────────────────────────

def main():
    valid_scenarios = list(CFG["demand"]["periods"].keys())

    parser = argparse.ArgumentParser(
        description="Collect SUMO junction features for regression + RL training"
    )
    parser.add_argument(
        "--scenario",
        default="morning_peak",
        choices=valid_scenarios + ["all"],
        help="Time-of-day period or 'all' to run every period defined in config",
    )
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument(
        "--day-type",
        default="weekday",
        choices=VALID_DAY_TYPES,
        help="Day type — weekday uses full demand, weekend uses 0.55× scale",
    )
    args = parser.parse_args()

    scenarios = valid_scenarios if args.scenario == "all" else [args.scenario]

    for scenario in scenarios:
        route_file = f"routes/{args.day_type}_{scenario}.rou.xml"
        duration   = CFG["demand"]["periods"][scenario]["duration"]

        for required in [NET_FILE, DETECTOR_FILE, route_file]:
            if not os.path.exists(required):
                print(f"[ERROR] Missing file: {required}")
                if "routes" in required:
                    print(f"  → Run: python generate_routes.py --day-type {args.day_type}")
                elif "detectors" in required:
                    print("  → Run: python generate_detectors.py")
                sys.exit(1)

        print(f"\n[{args.day_type}/{scenario}]  duration={duration}s")
        run(scenario, args.day_type, route_file, duration, args.output_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()
