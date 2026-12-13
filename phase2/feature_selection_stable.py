"""Same feature selection as feature_selection.py, but k is chosen more
reliably: the 3-fold CV inside each training fold is repeated 3 times and
averaged, because a single run picked k almost at random.

F1 is reported at t=0.5 and at a threshold tuned on training data.

Run:  python -m phase2.feature_selection_stable       (RF)
      python -m phase2.feature_selection_stable LR    (logistic regression)

Results go to results/fs_stable_*.csv (fs_stable_lr_*.csv for LR).
"""
import sys
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from phase2.common import RESULTS_DIR, load_full_xy, run_rf, summarize
from phase2.feature_selection import K_VALUES, paired_test, run_fs, top_k_features
from phase2.stacking import best_threshold, cross_validate_multi, run_lr

MODELS = {"RF": run_rf, "LR": run_lr}
MODEL = sys.argv[1].upper() if len(sys.argv) > 1 else "RF"
BASE = MODELS[MODEL]

CHOSEN_K = []
INNER_LOG = []          # one dict per outer fold: {k: mean inner AUC}


def inner_cv(Xtr, ytr, base, ks, n_inner=3, n_repeats=3, seed=0):
    """Repeated inner CV on the training fold.

    Returns {k: mean AUC} and {k: OOF score per training row, averaged
    over the repeats} (used to tune the decision threshold).
    """
    inner = RepeatedStratifiedKFold(n_splits=n_inner, n_repeats=n_repeats,
                                    random_state=seed)
    splits = list(inner.split(Xtr, ytr))      # same inner splits for every k
    mean_auc, oof = {}, {}
    for k in ks:
        aucs, score_sum = [], np.zeros(len(Xtr))
        for itr, iva in splits:
            _, score = run_fs(Xtr.iloc[itr], ytr.iloc[itr], Xtr.iloc[iva], base, k)
            aucs.append(roc_auc_score(ytr.iloc[iva], score))
            score_sum[iva] += score
        mean_auc[k] = np.mean(aucs)
        oof[k] = score_sum / n_repeats        # each row is validated once per repeat
    return mean_auc, oof


def run_baseline_and_fs(Xtr, ytr, Xte):
    """One pass per outer split -> baseline and FS, each at t=0.5 and tuned t."""
    n_all = Xtr.shape[1]
    mean_auc, oof = inner_cv(Xtr, ytr, BASE, K_VALUES + [n_all])
    INNER_LOG.append(mean_auc)

    k = max(mean_auc, key=mean_auc.get)
    CHOSEN_K.append(k)
    print(f"  outer fold {len(CHOSEN_K):2d}: chose k={k}", flush=True)

    out = {}
    # baseline: all features
    pred, score = BASE(Xtr, ytr, Xte)
    t = best_threshold(ytr, oof[n_all])
    out[f"{MODEL} baseline"] = (pred, score)
    out[f"{MODEL} baseline (tuned t)"] = ((score >= t).astype(int), score)
    # feature selection: top-k MI features
    cols = top_k_features(Xtr, ytr, k)
    pred, score = BASE(Xtr[cols], ytr, Xte[cols])
    t = best_threshold(ytr, oof[k])
    out[f"{MODEL} + MI (stable k)"] = (pred, score)
    out[f"{MODEL} + MI (stable k, tuned t)"] = ((score >= t).astype(int), score)
    return out


if __name__ == "__main__":
    X, y = load_full_xy()

    print(f"running {MODEL} baseline and {MODEL} + stable-k MI selection")
    per_split = cross_validate_multi(run_baseline_and_fs, X, y)

    rows = []
    for setting, ref, new in [("t=0.5", f"{MODEL} baseline", f"{MODEL} + MI (stable k)"),
                              ("tuned t", f"{MODEL} baseline (tuned t)",
                               f"{MODEL} + MI (stable k, tuned t)")]:
        for metric in ("f1", "auc"):
            d, wins, ties, p = paired_test(per_split[ref], per_split[new], metric)
            rows.append({"threshold": setting, "model": MODEL, "metric": metric,
                         "baseline": per_split[ref][metric].mean(),
                         "with FS": per_split[new][metric].mean(),
                         "mean diff": d, "wins/25": wins, "ties": ties,
                         "wilcoxon p": p})
    paired_tbl = pd.DataFrame(rows).round(3)

    print(f"\n=== {MODEL} baseline vs stable-k MI selection ===")
    print(summarize(per_split).to_string(index=False))
    print(paired_tbl.to_string(index=False))
    print("chosen k per fold ->", Counter(CHOSEN_K))

    RESULTS_DIR.mkdir(exist_ok=True)
    prefix = "fs_stable" if MODEL == "RF" else f"fs_stable_{MODEL.lower()}"
    pd.concat(per_split, names=["method"]).to_csv(RESULTS_DIR / f"{prefix}_per_split.csv")
    paired_tbl.to_csv(RESULTS_DIR / f"{prefix}_summary.csv", index=False)
    pd.DataFrame(INNER_LOG).round(4).to_csv(
        RESULTS_DIR / f"{prefix}_inner_auc.csv", index_label="outer_fold")
