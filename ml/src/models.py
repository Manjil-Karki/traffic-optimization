import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from .config import RANDOM_SEED, CV_FOLDS, MODEL_PARAM_GRIDS


def get_models() -> dict:
    # n_jobs=1 on RF — GridSearchCV(n_jobs=-1) handles outer parallelism.
    # CalibratedClassifierCV cv=3 (not 5) to avoid 5×5 nested fold explosion on SVM.
    return {
        "random_forest": RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=1),
        "svm":           CalibratedClassifierCV(
                             LinearSVC(random_state=RANDOM_SEED, max_iter=3000),
                             cv=3,
                         ),
        "lda":           LinearDiscriminantAnalysis(),
    }


def _n_fits(param_grid: dict) -> int:
    n = 1
    for v in param_grid.values():
        n *= len(v)
    return n * CV_FOLDS


def train_with_gridsearch(name: str, model, X_train, y_train):
    param_grid = MODEL_PARAM_GRIDS.get(name, {})
    if not param_grid:
        t0 = time.time()
        print(f"[{name}] fitting (no grid search)...", flush=True)
        model.fit(X_train, y_train)
        print(f"[{name}] done in {time.time()-t0:.1f}s", flush=True)
        return model, None

    n_fits = _n_fits(param_grid)
    print(f"[{name}] GridSearchCV — {n_fits} fits ({n_fits // CV_FOLDS} combos × {CV_FOLDS} folds)  "
          f"train_size={X_train.shape}", flush=True)
    t0 = time.time()

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    gs = GridSearchCV(
        model,
        param_grid,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
        refit=True,
        verbose=1,
    )
    gs.fit(X_train, y_train)

    elapsed = time.time() - t0
    print(f"[{name}] done in {elapsed:.1f}s  best CV F1={gs.best_score_:.4f}  "
          f"params={gs.best_params_}", flush=True)
    return gs.best_estimator_, gs


def train_all(X_train, y_train) -> tuple[dict, dict]:
    models     = get_models()
    trained    = {}
    gs_results = {}
    total      = len(models)

    t_all = time.time()
    for i, (name, model) in enumerate(models.items(), 1):
        print(f"\n{'='*55}\n[{i}/{total}] Training: {name}\n{'='*55}", flush=True)
        best, gs = train_with_gridsearch(name, model, X_train, y_train)
        trained[name]    = best
        gs_results[name] = gs

    print(f"\nAll models trained in {time.time()-t_all:.1f}s total", flush=True)
    return trained, gs_results
