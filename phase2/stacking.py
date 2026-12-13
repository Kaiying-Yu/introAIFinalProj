"""Stacking: RF and GB from Phase 1 plus logistic regression (LR), combined
by a second logistic regression that learns how much to trust each one.

The combiner is trained on predictions for rows the base models did not see
(a 5-fold CV inside each training fold), so it does not over-trust a model
that just memorised its training data.

Also compared: a plain average of the three models, and every model with a
decision threshold tuned on training data.

Results go to results/stacking_*.csv.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from phase2.common import (RESULTS_DIR, cross_validate, get_cv, load_full_xy,
                           run_gb, run_rf, summarize)
from phase2.feature_selection import paired_test


def run_lr(Xtr, ytr, Xte):
    model = LogisticRegression(max_iter=1000)
    model.fit(Xtr, ytr)
    return model.predict(Xte), model.predict_proba(Xte)[:, 1]


BASES = {"RF": run_rf, "GB": run_gb, "LR": run_lr}
META_COEF = []          # one row per outer split


def oof_scores(Xtr, ytr, n_inner=5, seed=0):
    """Out-of-fold P(at_risk) of every base model on the training fold."""
    Z = np.zeros((len(Xtr), len(BASES)))
    inner = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    for itr, iva in inner.split(Xtr, ytr):
        for j, base in enumerate(BASES.values()):
            _, score = base(Xtr.iloc[itr], ytr.iloc[itr], Xtr.iloc[iva])
            Z[iva, j] = score
    return Z


def base_test_scores(Xtr, ytr, Xte):
    """Refit every base model on the whole training fold, score the test fold."""
    return np.column_stack([base(Xtr, ytr, Xte)[1] for base in BASES.values()])


def run_stacking(Xtr, ytr, Xte):
    Z_train = oof_scores(Xtr, ytr)
    Z_test = base_test_scores(Xtr, ytr, Xte)
    meta = LogisticRegression()
    meta.fit(Z_train, ytr)
    META_COEF.append(dict(zip(BASES, meta.coef_[0]), intercept=meta.intercept_[0]))
    p = meta.predict_proba(Z_test)[:, 1]
    return (p >= 0.5).astype(int), p


def run_average(Xtr, ytr, Xte):
    p = base_test_scores(Xtr, ytr, Xte).mean(axis=1)
    return (p >= 0.5).astype(int), p


# Only about 1/3 of students are at risk, so 0.5 is a poor cut-off. For every
# model, pick the cut-off with the best F1 on training-fold predictions.
THRESHOLDS = np.linspace(0.05, 0.95, 91)


def best_threshold(y_true, score):
    f1s = [f1_score(y_true, (score >= t).astype(int), zero_division=0) for t in THRESHOLDS]
    return THRESHOLDS[int(np.argmax(f1s))]


def run_all_tuned(Xtr, ytr, Xte):
    """One pass per split -> tuned-threshold predictions for every model."""
    Z_train = oof_scores(Xtr, ytr)                 # OOF scores of RF, GB, LR
    Z_test = base_test_scores(Xtr, ytr, Xte)
    # meta OOF scores on the training fold (meta is cheap: 3 inputs)
    meta_oof = cross_val_predict(LogisticRegression(), Z_train, ytr, cv=5,
                                 method="predict_proba")[:, 1]
    meta = LogisticRegression().fit(Z_train, ytr)

    out = {}
    for j, name in enumerate(BASES):
        t = best_threshold(ytr, Z_train[:, j])
        out[f"{name} (tuned t)"] = ((Z_test[:, j] >= t).astype(int), Z_test[:, j])
    t = best_threshold(ytr, Z_train.mean(axis=1))
    p = Z_test.mean(axis=1)
    out["Average (tuned t)"] = ((p >= t).astype(int), p)
    t = best_threshold(ytr, meta_oof)
    p = meta.predict_proba(Z_test)[:, 1]
    out["Stacking (tuned t)"] = ((p >= t).astype(int), p)
    return out


def cross_validate_multi(runner, X, y):
    """Like common.cross_validate, but runner returns {name: (pred, score)}."""
    rows = {}
    for i, (tr, te) in enumerate(get_cv().split(X, y)):
        outs = runner(X.iloc[tr], y.iloc[tr], X.iloc[te])
        yte = y.iloc[te]
        for name, (pred, score) in outs.items():
            rows.setdefault(name, []).append({
                "split": i, "f1": f1_score(yte, pred, zero_division=0),
                "auc": roc_auc_score(yte, score)})
        print(f"  split {i + 1}/25 done", flush=True)
    return {name: pd.DataFrame(r) for name, r in rows.items()}


if __name__ == "__main__":
    X, y = load_full_xy()

    methods = {"RF (Phase 1)": run_rf, "GB (Phase 1)": run_gb, "LR": run_lr,
               "Average (RF+GB+LR)": run_average, "Stacking (RF+GB+LR)": run_stacking}
    results = {}
    for name, runner in methods.items():
        print("running", name, flush=True)
        results[name] = cross_validate(runner, X, y)

    print("running tuned-threshold versions of every model", flush=True)
    results.update(cross_validate_multi(run_all_tuned, X, y))

    summary = summarize(results)
    print("\n=== all methods ===")
    print(summary.to_string(index=False))

    # stacking vs each Phase 1 model, at the default and at the tuned threshold
    comparisons = [("RF (Phase 1)", "Stacking (RF+GB+LR)", "t=0.5"),
                   ("GB (Phase 1)", "Stacking (RF+GB+LR)", "t=0.5"),
                   ("RF (tuned t)", "Stacking (tuned t)", "tuned t"),
                   ("GB (tuned t)", "Stacking (tuned t)", "tuned t")]
    rows = []
    for ref, new, setting in comparisons:
        for metric in ("f1", "auc"):
            d, wins, ties, p = paired_test(results[ref], results[new], metric)
            rows.append({"threshold": setting, "stacking vs": ref.split(" (")[0],
                         "metric": metric,
                         "reference": results[ref][metric].mean(),
                         "stacking": results[new][metric].mean(),
                         "mean diff": d, "wins/25": wins, "ties": ties,
                         "wilcoxon p": p})
    paired = pd.DataFrame(rows).round(3)
    print("\n=== paired comparison ===")
    print(paired.to_string(index=False))

    coef = pd.DataFrame(META_COEF)
    print("\n=== meta-model weights (mean over 25 splits) ===")
    print(coef.mean().round(3).to_string())

    RESULTS_DIR.mkdir(exist_ok=True)
    summary.to_csv(RESULTS_DIR / "stacking_summary.csv", index=False)
    paired.to_csv(RESULTS_DIR / "stacking_paired.csv", index=False)
    pd.concat(results, names=["method"]).to_csv(RESULTS_DIR / "stacking_per_split.csv")
    coef.round(4).to_csv(RESULTS_DIR / "stacking_meta_coef.csv", index_label="split")
