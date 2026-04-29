import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.model_selection import learning_curve, StratifiedKFold
from sklearn.inspection import permutation_importance

from .config import CLASSES, CV_FOLDS, RANDOM_SEED


def classification_summary(name: str, model, X_test, y_test) -> pd.DataFrame:
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, target_names=CLASSES, output_dict=True)
    df = pd.DataFrame(report).T
    print(f"\n=== {name} ===")
    print(df.round(3).to_string())
    return df


def plot_confusion_matrices(models: dict, X_test, y_test, save_path=None):
    n = len(models)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, (name, model) in zip(axes, models.items()):
        y_pred = model.predict(X_test)
        cm     = confusion_matrix(y_test, y_pred, labels=CLASSES)
        disp   = ConfusionMatrixDisplay(cm, display_labels=CLASSES)
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig


def plot_roc_curves(models: dict, X_test, y_test, save_path=None):
    fig, axes = plt.subplots(1, len(CLASSES), figsize=(5 * len(CLASSES), 4))
    for ax, cls in zip(axes, CLASSES):
        for name, model in models.items():
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X_test)
                classes = list(model.classes_)
                if cls in classes:
                    idx = classes.index(cls)
                    RocCurveDisplay.from_predictions(
                        (y_test == cls).astype(int),
                        proba[:, idx],
                        name=name,
                        ax=ax,
                    )
        ax.set_title(f"ROC — {cls}")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig


def plot_learning_curves(models: dict, X_train, y_train, max_rows=10_000, save_path=None):
    n   = len(models)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]

    if len(X_train) > max_rows:
        rng  = np.random.default_rng(RANDOM_SEED)
        idx  = rng.choice(len(X_train), max_rows, replace=False)
        X_lc = X_train.iloc[idx] if hasattr(X_train, "iloc") else X_train[idx]
        y_lc = y_train.iloc[idx] if hasattr(y_train, "iloc") else y_train[idx]
    else:
        X_lc, y_lc = X_train, y_train

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
    for ax, (name, model) in zip(axes, models.items()):
        sizes, train_s, val_s = learning_curve(
            model, X_lc, y_lc,
            cv=cv, scoring="f1_macro",
            n_jobs=-1, train_sizes=np.linspace(0.1, 1.0, 5),
        )
        ax.plot(sizes, train_s.mean(1), label="train")
        ax.plot(sizes, val_s.mean(1),   label="val")
        ax.fill_between(sizes, train_s.mean(1) - train_s.std(1), train_s.mean(1) + train_s.std(1), alpha=0.2)
        ax.fill_between(sizes, val_s.mean(1)   - val_s.std(1),   val_s.mean(1)   + val_s.std(1),   alpha=0.2)
        ax.set_title(f"Learning curve — {name}")
        ax.set_xlabel("Train size")
        ax.set_ylabel("F1 macro")
        ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig


def plot_feature_importance(models: dict, X_test, y_test, feature_names, top_n=15,
                            max_perm_rows=1500, save_path=None):
    n   = len(models)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]
    rng = np.random.default_rng(RANDOM_SEED)
    for ax, (name, model) in zip(axes, models.items()):
        if hasattr(model, "feature_importances_"):
            imp = model.feature_importances_
        else:
            if len(X_test) > max_perm_rows:
                idx_s = rng.choice(len(X_test), max_perm_rows, replace=False)
                Xs = X_test.iloc[idx_s] if hasattr(X_test, "iloc") else X_test[idx_s]
                ys = y_test.iloc[idx_s] if hasattr(y_test, "iloc") else y_test[idx_s]
            else:
                Xs, ys = X_test, y_test
            r   = permutation_importance(model, Xs, ys, n_repeats=5,
                                         random_state=RANDOM_SEED, n_jobs=-1)
            imp = r.importances_mean
        idx = np.argsort(imp)[-top_n:]
        ax.barh([feature_names[i] for i in idx], imp[idx])
        ax.set_title(f"Feature importance — {name}")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig


def plot_pca_scatter(X_pca, y, max_per_class=1000, save_path=None):
    fig, ax = plt.subplots(figsize=(7, 5))
    rng = np.random.default_rng(RANDOM_SEED)
    for cls in CLASSES:
        idx = np.where((y == cls).values)[0]
        if len(idx) > max_per_class:
            idx = rng.choice(idx, max_per_class, replace=False)
        ax.scatter(X_pca.values[idx, 0], X_pca.values[idx, 1], label=cls, alpha=0.4, s=8)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(f"PCA scatter — congestion trend (≤{max_per_class} pts/class)")
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig


def plot_model_comparison(reports: dict, save_path=None):
    metrics = ["precision", "recall", "f1-score"]
    rows    = []
    for name, df in reports.items():
        for cls in CLASSES:
            for m in metrics:
                rows.append({"model": name, "class": cls, "metric": m, "value": df.loc[cls, m]})
    data = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4))
    for ax, m in zip(axes, metrics):
        pivot = data[data["metric"] == m].pivot(index="class", columns="model", values="value")
        pivot.plot(kind="bar", ax=ax, legend=(m == metrics[-1]))
        ax.set_title(m)
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", rotation=0)
    plt.suptitle("Model comparison by class", y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    return fig
