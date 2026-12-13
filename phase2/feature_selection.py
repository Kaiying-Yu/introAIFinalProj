"""Feature selection for RF and GB: keep the k features with the highest
mutual information (MI) with at_risk, ranked on training data only.

Runs two experiments:
  - k sweep: try fixed k values to see how scores change with k.
  - nested k: pick k inside each training fold with a 3-fold CV.

Results go to results/fs_*.csv.
"""
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from phase2.common import (RESULTS_DIR, cross_validate, load_full_xy, run_gb,
                           run_rf, summarize)

K_VALUES = [5, 10, 15, 20, 25, 30]          # 39 features total = baseline
BASE_MODELS = {"GB": run_gb, "RF": run_rf}

# records which features were chosen in each outer fold (filled by run_fs_nested)
SELECTED = {name: Counter() for name in BASE_MODELS}
CHOSEN_K = {name: [] for name in BASE_MODELS}


def top_k_features(Xtr, ytr, k, seed=42):
    """Rank features by mutual information with the label on TRAINING data only."""
    if k >= Xtr.shape[1]:
        return list(Xtr.columns)
    # All features are discrete (0/1 or small integers), so count-based MI.
    # The default (continuous) version gave a different ranking per seed.
    mi = mutual_info_classif(Xtr, ytr, discrete_features=True, random_state=seed)
    order = np.argsort(mi)[::-1]                  # highest MI first
    return list(Xtr.columns[order[:k]])


def run_fs(Xtr, ytr, Xte, base, k):
    """Fixed-k selection, then the base Phase 1 model."""
    cols = top_k_features(Xtr, ytr, k)
    return base(Xtr[cols], ytr, Xte[cols])


def choose_k(Xtr, ytr, base, ks=K_VALUES, n_inner=3, seed=0):
    """Inner CV on the training fold: return the k with the best mean AUC."""
    inner = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    mean_auc = {}
    for k in ks + [Xtr.shape[1]]:                 # also allow "keep everything"
        aucs = []
        for itr, iva in inner.split(Xtr, ytr):
            _, score = run_fs(Xtr.iloc[itr], ytr.iloc[itr], Xtr.iloc[iva], base, k)
            aucs.append(roc_auc_score(ytr.iloc[iva], score))
        mean_auc[k] = np.mean(aucs)
    return max(mean_auc, key=mean_auc.get)


def run_fs_nested(Xtr, ytr, Xte, base, name):
    k = choose_k(Xtr, ytr, base)
    cols = top_k_features(Xtr, ytr, k)
    CHOSEN_K[name].append(k)
    SELECTED[name].update(cols)
    return base(Xtr[cols], ytr, Xte[cols])


def paired_test(base_df, new_df, metric):
    """Paired comparison over the SAME 25 splits."""
    diff = new_df[metric].values - base_df[metric].values
    wins = int((diff > 0).sum())
    ties = int((diff == 0).sum())
    p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
    return diff.mean(), wins, ties, p


if __name__ == "__main__":
    X, y = load_full_xy()
    n_feat = X.shape[1]
    print(f"X shape: {X.shape}")

    # k sweep
    sweep = {}
    for name, base in BASE_MODELS.items():
        for k in K_VALUES + [n_feat]:
            label = f"{name} k={k}" + (" (all)" if k == n_feat else "")
            print("running", label)
            sweep[label] = cross_validate(run_fs, X, y, base=base, k=k)
    sweep_tbl = summarize(sweep)
    print("\n=== k sweep ===")
    print(sweep_tbl.to_string(index=False))

    # nested k vs baseline
    per_split, rows = {}, []
    for name, base in BASE_MODELS.items():
        print("running nested", name)
        baseline = sweep[f"{name} k={n_feat} (all)"]
        nested = cross_validate(run_fs_nested, X, y, base=base, name=name)
        per_split[f"{name} baseline"] = baseline
        per_split[f"{name} + MI selection"] = nested
        for metric in ("f1", "auc"):
            d, wins, ties, p = paired_test(baseline, nested, metric)
            rows.append({"model": name, "metric": metric,
                         "baseline": baseline[metric].mean(),
                         "with FS": nested[metric].mean(),
                         "mean diff": d, "wins/25": wins, "ties": ties,
                         "wilcoxon p": p})
    paired_tbl = pd.DataFrame(rows).round(3)
    print("\n=== baseline vs nested-k MI selection ===")
    print(summarize(per_split).to_string(index=False))
    print(paired_tbl.to_string(index=False))
    for name in BASE_MODELS:
        print(f"{name}: chosen k per fold -> {Counter(CHOSEN_K[name])}")

    # how often each feature was selected
    freq = pd.DataFrame({name: pd.Series(cnt) / len(CHOSEN_K[name])
                         for name, cnt in SELECTED.items()}).fillna(0)
    freq = freq.sort_values(list(BASE_MODELS)[0], ascending=False).round(2)
    print("\n=== fraction of folds each feature was selected (top 15) ===")
    print(freq.head(15).to_string())

    # save
    RESULTS_DIR.mkdir(exist_ok=True)
    sweep_tbl.to_csv(RESULTS_DIR / "fs_sweep_summary.csv", index=False)
    pd.concat(per_split, names=["method"]).to_csv(RESULTS_DIR / "fs_per_split.csv")
    paired_tbl.to_csv(RESULTS_DIR / "fs_summary.csv", index=False)
    freq.to_csv(RESULTS_DIR / "fs_selected_features.csv", index_label="feature")
