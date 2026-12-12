"""Step 2b: MI feature selection with a STABLE choice of k (RF only).

In feature_selection.py, k was chosen per outer fold by a single inner 3-fold CV.
With ~316 training rows that estimate is noisy, so the chosen k jumped between
5 and 39 and the result fell below the baseline.

Here k is chosen by REPEATED inner CV (3 folds x 3 repeats = 9 inner splits)
and the mean AUC over all 9 is used, which reduces the variance of the choice.
Everything else (MI ranking on training data only, same 25 outer splits) is
unchanged, so the numbers are directly comparable with the baseline.

Outputs (in results/):
  fs_stable_per_split.csv   per-split metrics, RF baseline vs RF + stable-k MI
  fs_stable_summary.csv     paired comparison (mean diff, wins, Wilcoxon p)
  fs_stable_inner_auc.csv   inner-CV mean AUC for every k in every outer fold
"""
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from phase2.common import (RESULTS_DIR, cross_validate, load_full_xy, run_rf,
                           summarize)
from phase2.feature_selection import K_VALUES, paired_test, run_fs, top_k_features

CHOSEN_K = []
INNER_LOG = []          # one dict per outer fold: {k: mean inner AUC}


def choose_k_stable(Xtr, ytr, base, ks=K_VALUES, n_inner=3, n_repeats=3, seed=0):
    """Repeated inner CV on the training fold: k with the best mean AUC."""
    inner = RepeatedStratifiedKFold(n_splits=n_inner, n_repeats=n_repeats,
                                    random_state=seed)
    splits = list(inner.split(Xtr, ytr))      # same inner splits for every k
    mean_auc = {}
    for k in ks + [Xtr.shape[1]]:
        aucs = []
        for itr, iva in splits:
            _, score = run_fs(Xtr.iloc[itr], ytr.iloc[itr], Xtr.iloc[iva], base, k)
            aucs.append(roc_auc_score(ytr.iloc[iva], score))
        mean_auc[k] = np.mean(aucs)
    INNER_LOG.append(mean_auc)
    return max(mean_auc, key=mean_auc.get)


def run_rf_fs_stable(Xtr, ytr, Xte):
    k = choose_k_stable(Xtr, ytr, run_rf)
    CHOSEN_K.append(k)
    print(f"  outer fold {len(CHOSEN_K):2d}: chose k={k}", flush=True)
    cols = top_k_features(Xtr, ytr, k)
    return run_rf(Xtr[cols], ytr, Xte[cols])


if __name__ == "__main__":
    X, y = load_full_xy()

    print("running RF baseline")
    baseline = cross_validate(run_rf, X, y)
    print("running RF + stable-k MI selection")
    stable = cross_validate(run_rf_fs_stable, X, y)

    per_split = {"RF baseline": baseline, "RF + MI (stable k)": stable}
    rows = []
    for metric in ("f1", "auc"):
        d, wins, ties, p = paired_test(baseline, stable, metric)
        rows.append({"model": "RF", "metric": metric,
                     "baseline": baseline[metric].mean(),
                     "with FS": stable[metric].mean(),
                     "mean diff": d, "wins/25": wins, "ties": ties,
                     "wilcoxon p": p})
    paired_tbl = pd.DataFrame(rows).round(3)

    print("\n=== RF baseline vs stable-k MI selection ===")
    print(summarize(per_split).to_string(index=False))
    print(paired_tbl.to_string(index=False))
    print("chosen k per fold ->", Counter(CHOSEN_K))

    RESULTS_DIR.mkdir(exist_ok=True)
    pd.concat(per_split, names=["method"]).to_csv(RESULTS_DIR / "fs_stable_per_split.csv")
    paired_tbl.to_csv(RESULTS_DIR / "fs_stable_summary.csv", index=False)
    pd.DataFrame(INNER_LOG).round(4).to_csv(
        RESULTS_DIR / "fs_stable_inner_auc.csv", index_label="outer_fold")
