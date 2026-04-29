import numpy as np
import pandas as pd

from .config import FEATURE_COLS

# 2 actions only: tabular Q converges much faster with a small action space.
# Action 0 = keep current phase
# Action 1 = advance to next phase: (current_phase + 1) % n_phases
N_ACTIONS = 2

STATE_COLS = [
    "queue_total", "vc_ratio", "arrival_rate_vpm",
    "congestion_ratio", "mean_speed_ms", "current_phase", "time_to_switch_s", "n_phases",
]

# Effective queue multipliers when action is taken
_GOOD_SWITCH = 0.85   # advance when ML says growing  → queue drops 15%
_BAD_SWITCH  = 1.08   # advance when ML says declining → queue rises 8%
_BAD_KEEP    = 1.12   # keep   when ML says growing   → queue rises 12%
_GOOD_KEEP   = 1.00   # keep   when ML says declining → no change


def discretize(state: dict) -> tuple:
    """
    Small 3-tuple state: tabular Q-learning needs a compact state space.
    With 8 episodes and ~300 epochs, a large state explodes the Q-table
    with entries that are never visited enough to converge.
    """
    return (
        min(int(state.get("queue_total",  0) / 10), 10),   # 0–10  (11 bins)
        int(state.get("current_phase",    0)) % 4,          # 0–3
        min(int(state.get("p_growing",    0) * 4),  3),    # 0–3  (4 bins)
    )


class TrafficEnv:
    """
    Data-driven RL environment focused on a single junction (default: koteshwor).

    State:  (queue_bin, current_phase, p_growing_bin)
    Action: 0 = keep phase | 1 = advance to next phase
    Reward: delta_queue + ML alignment bonus  →  range roughly −20 to +24
    """

    def __init__(self, df: pd.DataFrame, model, scaler, focus_junction: str = None):
        self.df             = df.reset_index(drop=True)
        self.model          = model
        self.scaler         = scaler
        self.focus_junction = focus_junction
        self._precompute_p_growing()
        if focus_junction:
            self._build_upstream_lookup()
        self.episodes = self._build_episodes()

    # ------------------------------------------------------------------
    def _precompute_p_growing(self):
        feat = [c for c in FEATURE_COLS if c in self.df.columns]
        X_s  = self.scaler.transform(self.df[feat].fillna(0))
        classes  = list(self.model.classes_)
        grow_idx = classes.index("growing")
        self.df = self.df.copy()
        self.df["_p_growing"] = self.model.predict_proba(X_s)[:, grow_idx]

    def _build_upstream_lookup(self):
        other = self.df[self.df["junction_name"] != self.focus_junction]
        self._upstream: dict = {}
        for (t, sc, dt, jn), grp in other.groupby(
            ["sim_time", "scenario", "day_type", "junction_name"]
        ):
            key = (t, sc, dt)
            if key not in self._upstream:
                self._upstream[key] = {}
            self._upstream[key][jn] = float(grp["_p_growing"].iloc[0])

    def _build_episodes(self):
        df_ep = self.df
        if self.focus_junction:
            df_ep = df_ep[df_ep["junction_name"] == self.focus_junction]
        group_cols = [c for c in ["junction_name", "scenario", "day_type"]
                      if c in df_ep.columns]
        episodes = []
        for _, grp in df_ep.groupby(group_cols):
            grp = grp.sort_values("sim_time").reset_index(drop=True)
            if len(grp) >= 5:
                episodes.append(grp)
        return episodes

    @property
    def n_episodes(self) -> int:
        return len(self.episodes)

    # ------------------------------------------------------------------
    def reset(self, ep_idx: int = None) -> dict:
        if ep_idx is None:
            ep_idx = np.random.randint(self.n_episodes)
        self._ep           = self.episodes[ep_idx]
        self._step         = 0
        self._prev_p       = float(self._ep.iloc[0]["_p_growing"])
        self._prev_queue   = float(self._ep.iloc[0].get("queue_total", 0))
        return self._get_state(0)

    def step(self, action: int):
        row          = self._ep.iloc[self._step]
        n_phases     = int(row.get("n_phases", 4))
        curr_phase   = int(row.get("current_phase", 0))
        curr_p       = float(row["_p_growing"])
        actual_queue = float(row.get("queue_total", 0))

        # Decode action: 0 = keep, 1 = advance to next phase
        target_phase = curr_phase if action == 0 else (curr_phase + 1) % n_phases
        is_switch    = (target_phase != curr_phase)
        growing      = self._prev_p > 0.5

        # Simulate effect on queue
        if   is_switch and     growing:  mult = _GOOD_SWITCH
        elif is_switch and not growing:  mult = _BAD_SWITCH
        elif not is_switch and growing:  mult = _BAD_KEEP
        else:                            mult = _GOOD_KEEP
        eff_queue = actual_queue * mult

        # Delta-based reward: improvement + explicit ML alignment bonus
        queue_delta = self._prev_queue - eff_queue    # positive = queue got smaller
        if   is_switch and     growing:  ml_bonus = +2.0   # correct: switch when congested
        elif is_switch and not growing:  ml_bonus = -2.0   # wrong:   switch when fine
        elif not is_switch and growing:  ml_bonus = -1.0   # missed:  kept when congested
        else:                            ml_bonus = +0.5   # correct: kept when fine

        reward = queue_delta + ml_bonus
        info   = {
            "eff_queue":    eff_queue,
            "actual_queue": actual_queue,
            "p_growing":    curr_p,
            "target_phase": target_phase,
            "is_switch":    is_switch,
        }

        self._prev_p     = curr_p
        self._prev_queue = actual_queue
        self._step      += 1
        done             = self._step >= len(self._ep)
        next_state       = self._get_state(min(self._step, len(self._ep) - 1))
        return next_state, reward, done, info

    # ------------------------------------------------------------------
    def _get_state(self, idx: int) -> dict:
        row   = self._ep.iloc[idx]
        state = {c: float(row[c]) for c in STATE_COLS if c in self._ep.columns}
        state["p_growing"] = float(row["_p_growing"])

        if self.focus_junction and hasattr(self, "_upstream"):
            key = (row.get("sim_time"), row.get("scenario"), row.get("day_type"))
            for jn, p in self._upstream.get(key, {}).items():
                state[f"{jn}_p_growing"] = p

        return state
