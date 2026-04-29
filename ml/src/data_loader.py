import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

from .config import DATA_PATH, RANDOM_SEED, TEST_SIZE, LABEL_COL, CLASSES


def load_data(path=None) -> pd.DataFrame:
    p = path or DATA_PATH
    df = pd.read_csv(p)
    df = df.dropna(subset=[LABEL_COL]) if LABEL_COL in df.columns else df
    return df.reset_index(drop=True)


def split_data(df: pd.DataFrame):
    if LABEL_COL not in df.columns:
        raise ValueError(f"Label column '{LABEL_COL}' not found. Run features.create_labels() first.")

    df_sorted = (df.sort_values("sim_time") if "sim_time" in df.columns else df).reset_index(drop=True)

    X = df_sorted.drop(columns=[LABEL_COL])
    y = df_sorted[LABEL_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y,
        shuffle=True,
    )
    return X_train, X_test, y_train, y_test


def get_class_weights(y: pd.Series) -> dict:
    counts = y.value_counts()
    total  = len(y)
    n_cls  = len(counts)
    return {cls: total / (n_cls * cnt) for cls, cnt in counts.items()}
