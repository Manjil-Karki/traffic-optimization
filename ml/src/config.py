from pathlib import Path

DATA_PATH = Path(__file__).parents[2] / "datagen" / "output" / "all_features.csv"

RANDOM_SEED = 42

DELTA_COL = "target_queue_delta_30s"
LABEL_COL = "congestion_trend"

GROW_THRESH    =  2.0
DECLINE_THRESH = -2.0

CLASSES = ["declining", "stable", "growing"]

CATEGORICAL_COLS = ["scenario", "day_type", "junction_name"]

FEATURE_COLS = [
    "queue_total",
    "queue_mean_per_lane",
    "vehicles_total",
    "lane_density",
    "vc_ratio",
    "mean_speed_ms",
    "mean_occupancy_pct",
    "speed_ratio",
    "total_waiting_s",
    "avg_delay_per_veh",
    "arrival_rate_vpm",
    "throughput_veh_per_min",
    "pressure",
    "congestion_ratio",
    "queue_growth",
    "queue_acceleration",
    "rolling_queue_mean_3",
    "rolling_queue_mean_6",
    "rolling_queue_std_6",
    "downstream_edge_flow",
    "network_queue_sum",
    "network_mean_congestion",
    "junction_queue_rank",
    "upstream_spillback",
    "time_sin",
    "time_cos",
    "current_phase",
    "phase_elapsed_s",
    "time_to_switch_s",
    "n_phases",
    "green_phase",
    "cycle_progress",
    "scenario_enc",
    "day_type_enc",
    "junction_name_enc",
]

PCA_COMPONENTS = 10
CV_FOLDS       = 5
TEST_SIZE      = 0.20

MODEL_PARAM_GRIDS = {
    "random_forest": {
        "n_estimators": [100],
        "max_depth":    [None, 10],
        "class_weight": [None, "balanced"],
    },
    "svm": {
        "estimator__C":            [0.1, 1.0, 10.0],
        "estimator__class_weight": [None, "balanced"],
    },
    "lda": {
        "solver":    ["lsqr", "eigen"],
        "shrinkage": [None, "auto"],
    },
}
