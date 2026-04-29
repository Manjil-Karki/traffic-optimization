#!/usr/bin/env python3
"""
Exploratory analysis and statistical validation of output/all_features.csv.

Run from datagen/ directory:
    python analyze.py
    python analyze.py --input output/all_features.csv

Outputs: output/plots/*.png  +  a printed summary report
"""
import argparse
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

PLOT_DIR   = "output/plots"
PALETTE    = {"weekday": "#4C72B0", "weekend": "#DD8452"}

TARGET_COLS = [
    "target_queue_30s",  "target_queue_60s",  "target_queue_120s",
    "target_delay_30s",  "target_delay_60s",  "target_delay_120s",
    "target_congestion_30s", "target_congestion_60s", "target_congestion_120s",
]
DELTA_TARGET_COLS = [
    "target_queue_delta_30s",  "target_queue_delta_60s",  "target_queue_delta_120s",
    "target_delay_delta_30s",  "target_delay_delta_60s",  "target_delay_delta_120s",
    "target_congestion_delta_30s", "target_congestion_delta_60s", "target_congestion_delta_120s",
]
FEATURE_COLS = [
    "queue_total", "queue_mean_per_lane", "vehicles_total",
    "lane_density", "vc_ratio",
    "mean_speed_ms", "speed_ratio", "mean_occupancy_pct",
    "avg_delay_per_veh", "total_waiting_s",
    "arrival_rate_vpm", "throughput_veh_per_min",
    "pressure", "congestion_ratio",
    "queue_growth", "queue_acceleration",
    "upstream_edge_flow", "downstream_edge_flow",
    "network_queue_sum", "network_mean_congestion",
]
RANGE_CHECKS = {
    "vc_ratio":          (0.0, 5.0),
    "speed_ratio":       (0.0, 3.0),
    "congestion_ratio":  (0.0, 5.0),
    "mean_occupancy_pct":(0.0, 100.0),
    "green_phase":       (0,   1),
    "upstream_spillback":(0,   1),
    "cycle_progress":    (0.0, 1.0),
}

# ─── helpers ─────────────────────────────────────────────────────────────────

def savefig(name: str):
    path = os.path.join(PLOT_DIR, name)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  saved → {path}")


def section(title: str):
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}")


# ─── 1. Load ─────────────────────────────────────────────────────────────────

def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["scenario"]  = df["scenario"].astype("category")
    df["day_type"]  = df["day_type"].astype("category")
    df["junction_name"] = df["junction_name"].astype("category")
    return df


# ─── 2. Overview ─────────────────────────────────────────────────────────────

def report_overview(df: pd.DataFrame):
    section("OVERVIEW")
    print(f"  Rows × Cols : {df.shape}")
    print(f"  Scenarios   : {sorted(df['scenario'].unique())}")
    print(f"  Day types   : {sorted(df['day_type'].unique())}")
    print(f"  Junctions   : {sorted(df['junction_name'].unique())}")
    print(f"  Sim time    : {df['sim_time'].min():.0f}s – {df['sim_time'].max():.0f}s")
    print(f"\n  Rows per (day_type × scenario):")
    print(df.groupby(["day_type", "scenario"], observed=True).size().to_string())


# ─── 3. Missing value analysis ───────────────────────────────────────────────

def report_missing(df: pd.DataFrame):
    section("MISSING VALUES")
    miss = df.isnull().sum()
    miss = miss[miss > 0].sort_values(ascending=False)

    if miss.empty:
        # targets stored as "" (string) when horizon exceeds run length
        empty_str = (df[TARGET_COLS] == "").sum()
        empty_str = empty_str[empty_str > 0]
        if not empty_str.empty:
            print("  No NaN found but target columns have empty strings (end-of-run rows):")
            for col, n in empty_str.items():
                pct = n / len(df) * 100
                print(f"    {col:<35} {n:>6}  ({pct:.1f}%)")
        else:
            print("  No missing values found.")
    else:
        for col, n in miss.items():
            pct = n / len(df) * 100
            print(f"    {col:<35} {n:>6}  ({pct:.1f}%)")

    # visualise target NaN rates
    target_miss = []
    for col in TARGET_COLS:
        n_miss = (df[col] == "").sum() if df[col].dtype == object else df[col].isnull().sum()
        target_miss.append(n_miss / len(df) * 100)

    fig, ax = plt.subplots(figsize=(10, 3))
    bars = ax.bar(TARGET_COLS, target_miss, color="#DD8452")
    ax.set_ylabel("% missing / empty")
    ax.set_title("Target column: % end-of-run rows (expected to increase with horizon)")
    ax.set_xticklabels(TARGET_COLS, rotation=40, ha="right", fontsize=8)
    for bar, val in zip(bars, target_miss):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                    f"{val:.1f}%", ha="center", va="bottom", fontsize=7)
    plt.tight_layout()
    savefig("01_target_missing_rate.png")


# ─── 4. Range / sanity checks ────────────────────────────────────────────────

def report_range_checks(df: pd.DataFrame):
    section("RANGE / SANITY CHECKS")
    any_fail = False
    for col, (lo, hi) in RANGE_CHECKS.items():
        if col not in df.columns:
            continue
        n_out = ((df[col] < lo) | (df[col] > hi)).sum()
        flag  = "FAIL" if n_out > 0 else "ok  "
        if n_out > 0:
            any_fail = True
        print(f"  [{flag}] {col:<25} expected [{lo}, {hi}]  —  {n_out} violations")

    if not any_fail:
        print("  All range checks passed.")

    # Check: speed_ratio > 1 is physically possible (free-flow exceeded on empty roads)
    sr_over = (df["speed_ratio"] > 1).sum()
    pct = sr_over / len(df) * 100
    note = "ok (sparse network)" if pct < 30 else "HIGH — check free_flow_speed_ms"
    print(f"\n  speed_ratio > 1  :  {sr_over} rows ({pct:.1f}%)  → {note}")


# ─── 5. Descriptive statistics ───────────────────────────────────────────────

def report_descriptive(df: pd.DataFrame):
    section("DESCRIPTIVE STATISTICS (key features)")
    cols = [c for c in FEATURE_COLS if c in df.columns]
    stats = df[cols].describe().T[["mean", "std", "min", "50%", "max"]]
    stats.columns = ["mean", "std", "min", "median", "max"]
    print(stats.round(4).to_string())


# ─── 6. Feature distributions ────────────────────────────────────────────────

def plot_feature_distributions(df: pd.DataFrame):
    section("PLOTTING feature distributions")
    cols = [c for c in FEATURE_COLS if c in df.columns]
    n    = len(cols)
    ncols = 4
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 3))
    axes = axes.flatten()

    for i, col in enumerate(cols):
        ax = axes[i]
        for dt, grp in df.groupby("day_type", observed=True):
            grp[col].dropna().plot.kde(ax=ax, label=dt, color=PALETTE.get(dt))
        ax.set_title(col, fontsize=9)
        ax.set_xlabel("")
        ax.legend(fontsize=7)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Feature distributions — weekday vs weekend", fontsize=12, y=1.01)
    plt.tight_layout()
    savefig("02_feature_distributions.png")


# ─── 7. Weekday vs weekend boxplots ──────────────────────────────────────────

def plot_weekday_vs_weekend(df: pd.DataFrame):
    section("PLOTTING weekday vs weekend comparison")
    key_cols = ["queue_total", "congestion_ratio", "avg_delay_per_veh",
                "mean_speed_ms", "throughput_veh_per_min", "vc_ratio"]
    key_cols = [c for c in key_cols if c in df.columns]

    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    axes = axes.flatten()

    for i, col in enumerate(key_cols):
        ax = axes[i]
        order = sorted(df["scenario"].unique())
        sns.boxplot(
            data=df, x="scenario", y=col, hue="day_type",
            order=order, palette=PALETTE, ax=ax, fliersize=2,
        )
        ax.set_title(col, fontsize=10)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=20)
        ax.legend(fontsize=7)

    fig.suptitle("Weekday vs Weekend — key metrics by scenario", fontsize=12)
    plt.tight_layout()
    savefig("03_weekday_vs_weekend_boxplots.png")


# ─── 8. Time series per junction ─────────────────────────────────────────────

def plot_time_series(df: pd.DataFrame):
    section("PLOTTING time series")
    scenarios = sorted(df["scenario"].unique())
    junctions = sorted(df["junction_name"].unique())
    metrics   = ["queue_total", "congestion_ratio", "avg_delay_per_veh"]

    for scenario in scenarios:
        sub = df[df["scenario"] == scenario]
        fig, axes = plt.subplots(len(metrics), 1, figsize=(12, 3 * len(metrics)), sharex=True)

        for ax, metric in zip(axes, metrics):
            for junc in junctions:
                for dt, grp in sub[sub["junction_name"] == junc].groupby("day_type", observed=True):
                    g = grp.sort_values("sim_time")
                    ax.plot(g["sim_time"], g[metric],
                            label=f"{junc}/{dt}", alpha=0.8, linewidth=1.2)
            ax.set_ylabel(metric, fontsize=9)
            ax.legend(fontsize=7, ncol=3)
            ax.grid(True, linewidth=0.4)

        axes[-1].set_xlabel("sim_time (s)")
        fig.suptitle(f"Time series — {scenario}", fontsize=12)
        plt.tight_layout()
        savefig(f"04_timeseries_{scenario}.png")


# ─── 9. Target variable distributions ────────────────────────────────────────

def plot_targets(df: pd.DataFrame):
    section("PLOTTING target variable distributions")

    # Convert target cols to numeric (empty strings → NaN)
    tdf = df.copy()
    for col in TARGET_COLS:
        tdf[col] = pd.to_numeric(tdf[col], errors="coerce")

    fig, axes = plt.subplots(3, 3, figsize=(13, 10))
    axes = axes.flatten()

    for i, col in enumerate(TARGET_COLS):
        ax = axes[i]
        for dt, grp in tdf.groupby("day_type", observed=True):
            vals = grp[col].dropna()
            if len(vals) > 5:
                vals.plot.kde(ax=ax, label=dt, color=PALETTE.get(dt))
        ax.set_title(col, fontsize=9)
        ax.set_xlabel("")
        ax.legend(fontsize=7)

    fig.suptitle("Target variable distributions — weekday vs weekend", fontsize=12)
    plt.tight_layout()
    savefig("05_target_distributions.png")

    # Target means by scenario + junction
    section("TARGET MEANS by scenario")
    tdf_valid = tdf.dropna(subset=TARGET_COLS[:3])
    summary = tdf_valid.groupby(["scenario", "junction_name"], observed=True)[TARGET_COLS[:3]].mean()
    print(summary.round(3).to_string())


# ─── 10. Correlation heatmap ─────────────────────────────────────────────────

def plot_correlation(df: pd.DataFrame):
    section("PLOTTING correlation heatmap")

    tdf = df.copy()
    for col in TARGET_COLS:
        tdf[col] = pd.to_numeric(tdf[col], errors="coerce")

    num_cols = [c for c in FEATURE_COLS + TARGET_COLS if c in tdf.columns]
    corr     = tdf[num_cols].corr()

    fig, ax = plt.subplots(figsize=(18, 14))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, ax=ax, cmap="RdBu_r", center=0,
        vmin=-1, vmax=1, linewidths=0.3,
        annot=False, xticklabels=True, yticklabels=True,
    )
    ax.set_title("Feature × Target correlation matrix", fontsize=13)
    ax.tick_params(labelsize=7)
    plt.tight_layout()
    savefig("06_correlation_heatmap.png")

    # Print top correlations with targets
    section("TOP FEATURE CORRELATIONS with target_queue_30s")
    feat_only = [c for c in FEATURE_COLS if c in corr.columns]
    if "target_queue_30s" in corr.columns:
        top = corr["target_queue_30s"][feat_only].abs().sort_values(ascending=False).head(10)
        for feat, val in top.items():
            raw = corr["target_queue_30s"][feat]
            print(f"    {feat:<30}  r = {raw:+.3f}")


# ─── 11. Delta target analysis — congestion prediction quality ───────────────

def report_delta_targets(df: pd.DataFrame):
    section("DELTA TARGET ANALYSIS — congestion prediction quality")

    tdf = df.copy()
    all_cols = DELTA_TARGET_COLS + TARGET_COLS + FEATURE_COLS
    for col in all_cols:
        if col in tdf.columns:
            tdf[col] = pd.to_numeric(tdf[col], errors="coerce")

    # 1. Delta target statistics
    print("  Delta target statistics (non-zero = model has something to learn):")
    print(f"  {'column':<35} {'mean':>8} {'std':>8} {'%nonzero':>10} {'min':>8} {'max':>8}")
    for col in DELTA_TARGET_COLS:
        if col not in tdf.columns:
            continue
        vals = tdf[col].dropna()
        pct  = (vals != 0).mean() * 100
        print(f"  {col:<35} {vals.mean():>8.3f} {vals.std():>8.3f} {pct:>9.1f}% "
              f"{vals.min():>8.2f} {vals.max():>8.2f}")

    # 2. Feature correlations with delta targets
    feat_cols = [c for c in FEATURE_COLS if c in tdf.columns]
    delta_key = "target_queue_delta_30s"
    if delta_key in tdf.columns:
        print(f"\n  Top feature correlations with {delta_key}:")
        corr = tdf[feat_cols + [delta_key]].corr()[delta_key][feat_cols]
        top  = corr.abs().sort_values(ascending=False).head(10)
        for feat in top.index:
            print(f"    {feat:<32}  r = {corr[feat]:+.3f}")

    # 3. Naive baseline vs model opportunity
    print("\n  Prediction baseline (naive 'delta=0' model):")
    for col in ["target_queue_delta_30s", "target_queue_delta_60s", "target_queue_delta_120s"]:
        if col not in tdf.columns:
            continue
        vals = tdf[col].dropna()
        rmse_baseline = float(np.sqrt((vals ** 2).mean()))
        print(f"    {col:<35}  baseline RMSE (predict 0) = {rmse_baseline:.3f}")

    print("\n  Interpretation:")
    print("    baseline RMSE > 3  → strong temporal dynamics, model can learn meaningfully")
    print("    baseline RMSE < 1  → mostly steady state, delta targets near zero")

    # 4. Plot delta distributions
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col in zip(axes, ["target_queue_delta_30s",
                               "target_queue_delta_60s",
                               "target_queue_delta_120s"]):
        if col not in tdf.columns:
            continue
        for dt, grp in tdf.groupby("day_type", observed=True):
            vals = grp[col].dropna()
            if len(vals) > 5:
                vals.plot.kde(ax=ax, label=dt, color=PALETTE.get(dt))
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(col.replace("target_queue_delta_", "Δqueue "), fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle("Delta queue distributions — centred on 0 = steady state, spread = dynamics",
                 fontsize=11)
    plt.tight_layout()
    savefig("07_delta_target_distributions.png")


# ─── 12. Per-junction summary ────────────────────────────────────────────────

def report_per_junction(df: pd.DataFrame):
    section("PER-JUNCTION SUMMARY")
    summary = df.groupby(["junction_name", "day_type"], observed=True).agg(
        rows=("sim_time", "count"),
        mean_queue=("queue_total", "mean"),
        max_queue=("queue_total", "max"),
        mean_congestion=("congestion_ratio", "mean"),
        mean_delay=("avg_delay_per_veh", "mean"),
        mean_speed=("mean_speed_ms", "mean"),
    ).round(3)
    print(summary.to_string())


# ─── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="output/all_features.csv")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"[ERROR] File not found: {args.input}")
        return

    os.makedirs(PLOT_DIR, exist_ok=True)

    print(f"Loading {args.input} ...")
    df = load(args.input)

    report_overview(df)
    report_missing(df)
    report_range_checks(df)
    report_descriptive(df)
    report_per_junction(df)

    plot_feature_distributions(df)
    plot_weekday_vs_weekend(df)
    plot_time_series(df)
    plot_targets(df)
    plot_correlation(df)
    report_delta_targets(df)

    print(f"\nAll plots saved to {PLOT_DIR}/")


if __name__ == "__main__":
    main()
