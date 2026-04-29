#!/usr/bin/env python3
"""
Flow-based SUMO route generation.

Improvements over randomTrips:
  - Realistic OD pairs from fringe_entries in sim_config.yaml
  - True Poisson arrivals (exponential inter-arrival time sampling)
  - Time-varying rates: demand_profile applied per sub-interval, not averaged
  - Directional asymmetry: morning inbound / evening outbound via directional_scale
  - Vehicle mix: 75% motorcycle, 22% car, 3% bus (Nepal urban observed)

Run from datagen/ directory:
    python generate_routes.py --day-type weekday
    python generate_routes.py --day-type weekend
"""
import os
import sys
import random
import argparse
import subprocess
import xml.etree.ElementTree as ET

import yaml

CFG_FILE       = "sim_config.yaml"
DUAROUTER      = "duarouter"
VALID_DAY_TYPES = ["weekday", "weekend"]

# Nepal urban vehicle mix (Kathmandu observed, PCU-adjusted)
VTYPE_SHARES = [
    ("motorcycle", 0.75),
    ("car",        0.22),
    ("bus",        0.03),
]


def load_cfg():
    with open(CFG_FILE) as f:
        return yaml.safe_load(f)


# ─── Flow computation ─────────────────────────────────────────────────────────

def _build_flows(cfg, period_name, day_type):
    """
    Return list of flow dicts, one per (entry × destination × vtype × sub-interval).

    vph = base_peak_vph × day_scale × junction_weight × directional_scale
          × profile_mult × dest_weight × vtype_share
    """
    period_cfg  = cfg["demand"]["periods"][period_name]
    profile     = period_cfg["demand_profile"]
    duration    = period_cfg["duration"]
    n           = len(profile)
    interval    = duration // n

    base_vph    = cfg["demand"]["base_peak_vph"]
    day_scale   = cfg["demand"]["day_types"][day_type]["scale"]
    junctions   = cfg["junctions"]
    entries     = cfg["demand"]["fringe_entries"]

    flows = []
    for entry in entries.values():
        jw = junctions[entry["junction"]]["weight"]
        ds = entry.get("directional_scale", {}).get(period_name, 1.0)

        for dest in entry["destinations"]:
            for vtype, vshare in VTYPE_SHARES:
                for i, mult in enumerate(profile):
                    vph = (base_vph * day_scale * jw * ds
                           * mult * dest["weight"] * vshare)
                    if vph >= 0.5:   # skip negligible trickle flows
                        flows.append({
                            "from":  entry["edge"],
                            "to":    dest["to"],
                            "vtype": vtype,
                            "vph":   vph,
                            "begin": i * interval,
                            "end":   (i + 1) * interval,
                        })
    return flows


# ─── Poisson trip sampling ────────────────────────────────────────────────────

def _sample_trips(flows, seed):
    """
    Sample vehicle departures using exponential inter-arrival times.

    For a Poisson process with rate λ = vph/3600:
      inter-arrival gap ~ Exp(λ)  → true Poisson arrival statistics.
    Produces natural platoon-like bursts rather than evenly-spaced insertions.
    """
    rng   = random.Random(seed)
    trips = []

    for flow in flows:
        rate = flow["vph"] / 3600.0
        t    = flow["begin"] + rng.expovariate(rate)
        while t < flow["end"]:
            trips.append({
                "depart": round(t, 2),
                "from":   flow["from"],
                "to":     flow["to"],
                "type":   flow["vtype"],
            })
            t += rng.expovariate(rate)

    trips.sort(key=lambda x: x["depart"])
    for i, trip in enumerate(trips):
        trip["id"] = str(i)
    return trips


# ─── File I/O ─────────────────────────────────────────────────────────────────

def _write_trips(trips, path):
    root = ET.Element("routes")
    for t in trips:
        el = ET.SubElement(root, "trip")
        el.set("id",     t["id"])
        el.set("depart", str(t["depart"]))
        el.set("from",   t["from"])
        el.set("to",     t["to"])
        el.set("type",   t["type"])
    with open(path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write(ET.tostring(root, encoding="unicode"))


def _run_duarouter(net_file, trip_file, route_file, seed):
    """Convert trip file to route file via duarouter.
    vtypes are NOT passed here — SUMO loads them via -a at simulation time.
    Passing them to duarouter would embed them in the route file causing duplicate-type errors.
    """
    cmd = [
        DUAROUTER,
        "-n",            net_file,
        "--route-files", trip_file,
        "-o",            route_file,
        "--seed",        str(seed),
        "--ignore-errors",
        "--no-warnings",
        "--remove-loops",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  [ERROR] duarouter failed:\n{result.stderr[:600]}")
        sys.exit(1)


# ─── Per-scenario entry point ─────────────────────────────────────────────────

def generate(cfg, period_name, day_type, seed):
    net_file    = cfg["network"]["net_file"]
    vtypes_file = cfg["network"]["vtypes_file"]
    route_file  = f"routes/{day_type}_{period_name}.rou.xml"
    trip_file   = f"routes/.tmp_{day_type}_{period_name}.trips.xml"
    alt_file    = route_file.replace(".rou.xml", ".rou.alt.xml")

    flows = _build_flows(cfg, period_name, day_type)
    trips = _sample_trips(flows, seed)

    print(f"  {day_type}/{period_name}: {len(trips)} trips  seed={seed}")
    _write_trips(trips, trip_file)
    _run_duarouter(net_file, trip_file, route_file, seed)

    for f in (trip_file, alt_file):
        if os.path.exists(f):
            os.remove(f)

    print(f"  → {route_file}")
    return route_file


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate SUMO route files (flow-based, Poisson arrivals)"
    )
    parser.add_argument(
        "--day-type", default="weekday", choices=VALID_DAY_TYPES,
        help="weekday=full demand, weekend=55%% demand"
    )
    args = parser.parse_args()

    cfg = load_cfg()

    if not os.path.exists(cfg["network"]["net_file"]):
        raise FileNotFoundError(f"Network not found: {cfg['network']['net_file']}")

    result = subprocess.run(["which", DUAROUTER], capture_output=True)
    if result.returncode != 0:
        print(f"[ERROR] {DUAROUTER} not found — is SUMO installed?")
        sys.exit(1)

    os.makedirs("routes", exist_ok=True)
    print(f"Generating routes  day_type={args.day_type}")

    for period_name in cfg["demand"]["periods"]:
        seed = random.randint(0, 99999)
        generate(cfg, period_name, args.day_type, seed)

    print(f"\nAll {args.day_type} route files ready in routes/")


if __name__ == "__main__":
    main()
