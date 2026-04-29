import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from imblearn.over_sampling import SMOTE

from .config import (
    DELTA_COL, LABEL_COL, GROW_THRESH, DECLINE_THRESH,
    CATEGORICAL_COLS, FEATURE_COLS, PCA_COMPONENTS, RANDOM_SEED,
)


def create_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df[LABEL_COL] = pd.cut(
        df[DELTA_COL],
        bins=[-np.inf, DECLINE_THRESH, GROW_THRESH, np.inf],
        labels=["declining", "stable", "growing"],
    ).astype(str)
    df = df[df[LABEL_COL] != "nan"].reset_index(drop=True)
    return df


def encode_categoricals(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    encoders = {}
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            le = LabelEncoder()
            df[f"{col}_enc"] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
    return df, encoders


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in FEATURE_COLS if c in df.columns]
    return df[cols].copy()


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame) -> tuple:
    scaler = StandardScaler()
    X_train_s = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )
    X_test_s = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index,
    )
    return X_train_s, X_test_s, scaler


def apply_pca(X_train, X_test, n_components=PCA_COMPONENTS):
    pca = PCA(n_components=n_components, random_state=RANDOM_SEED)
    X_train_p = pca.fit_transform(X_train)
    X_test_p  = pca.transform(X_test)
    cols = [f"pc{i+1}" for i in range(n_components)]
    return (
        pd.DataFrame(X_train_p, columns=cols),
        pd.DataFrame(X_test_p,  columns=cols),
        pca,
    )


def apply_smote(X_train, y_train):
    sm = SMOTE(random_state=RANDOM_SEED)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    return pd.DataFrame(X_res, columns=X_train.columns), pd.Series(y_res, name=y_train.name)


def build_Xy(df: pd.DataFrame) -> tuple:
    df = create_labels(df)
    df, _ = encode_categoricals(df)
    X = select_features(df)
    y = df[LABEL_COL]
    return X, y
