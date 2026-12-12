"""Shared helpers for Phase 2: full dataset, cross-validation, metrics."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from student_project.student_project import (
    RandomForest,
    load_data,
    preprocess_data,
    train_gb_pipeline,
)

ROOT = Path(__file__).resolve().parent.parent
FULL_CSV = ROOT / "datasets" / "student-mat.csv"
RESULTS_DIR = ROOT / "results"


def load_full_xy():
    """Full UCI dataset (395 rows), preprocessed with the Phase 1 function."""
    df = load_data(FULL_CSV)
    proc = preprocess_data(df)
    X = proc.drop(columns="at_risk")
    y = proc["at_risk"]
    return X, y


def get_cv(n_splits=5, n_repeats=5, seed=42):
    """5-fold x 5 repeats = 25 train/test splits, identical every time."""
    return RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)


# ---- every "method" is a function: (Xtr, ytr, Xte) -> (predicted labels, score for class 1)
def run_dummy(Xtr, ytr, Xte):
    majority = int(ytr.mean() >= 0.5)
    return np.full(len(Xte), majority), np.full(len(Xte), float(ytr.mean()))


def run_gb(Xtr, ytr, Xte):
    model = train_gb_pipeline(Xtr, ytr)
    return model.predict(Xte), model.predict_proba(Xte)[:, 1]


def run_rf(Xtr, ytr, Xte, n_estimators=25, max_depth=6):
    model = RandomForest(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    model.fit(Xtr.values, ytr.values)
    return model.predict(Xte.values), model.predict_proba(Xte.values)


def cross_validate(runner, X, y, cv=None, **kwargs):
    """Run one method on every split; return one row of metrics per split."""
    cv = cv or get_cv()
    rows = []
    for i, (tr, te) in enumerate(cv.split(X, y)):
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        ytr, yte = y.iloc[tr], y.iloc[te]
        pred, score = runner(Xtr, ytr, Xte, **kwargs)
        rows.append({
            "split": i,
            "f1": f1_score(yte, pred, zero_division=0),
            "auc": roc_auc_score(yte, score),
        })
    return pd.DataFrame(rows)


def summarize(results):
    """results: {method name: per-split DataFrame} -> mean/std table."""
    out = []
    for name, df in results.items():
        out.append({
            "method": name,
            "F1 mean": df["f1"].mean(), "F1 std": df["f1"].std(),
            "AUC mean": df["auc"].mean(), "AUC std": df["auc"].std(),
        })
    return pd.DataFrame(out).round(3)