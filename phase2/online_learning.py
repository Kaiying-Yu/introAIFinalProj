"""Online learning with the Weighted Majority algorithm (AIMA 19.8.6).

Simulation: 20% of students are "base" data the school already has. The other
80% arrive one by one in random order, in 8 batches. RF, GB and LR are the
experts. For each new student, Weighted Majority (WM) predicts from the
experts' weighted vote, then sees the true label and shrinks the weight of
every expert that was wrong (multiply by beta).

Two kinds of experts:
  - fixed: trained once on the base data and never changed
  - retrained: after every batch, retrained on all students seen so far

Compared against static models (base data only) and against retrained models
with equal weights. Repeated over 20 random orders; AUC is the main score.

Results go to results/online_*.csv.
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from phase2.common import RESULTS_DIR, load_full_xy, run_gb, run_rf
from phase2.stacking import best_threshold, run_lr

EXPERTS = {"RF": run_rf, "GB": run_gb, "LR": run_lr}
BASE_FRAC = 0.2
N_BATCHES = 8
N_RUNS = 20
MAIN = "WM soft + retrain (beta=0.5)"


def expert_scores(X_train, y_train, X_new):
    """Train every expert on X_train; return their scores for X_new."""
    return np.column_stack([run(X_train, y_train, X_new)[1] for run in EXPERTS.values()])


def retrained_scores(X_base, y_base, X_stream, y_stream, batches):
    """Before each batch, retrain the experts on base + all stream students seen so far."""
    P = np.empty((len(X_stream), len(EXPERTS)))
    for b, idx in enumerate(batches):
        seen = np.concatenate(batches[:b]) if b else np.array([], dtype=int)
        X_train = pd.concat([X_base, X_stream.iloc[seen]])
        y_train = pd.concat([y_base, y_stream.iloc[seen]])
        P[idx] = expert_scores(X_train, y_train, X_stream.iloc[idx])
    return P


def weighted_majority(P, y, beta, hard):
    """P: (n_students, n_experts) expert scores, y: true labels, in arrival order.

    hard=True : AIMA version. Each expert votes 0/1; a wrong vote costs 1.
    hard=False: experts give a probability; the loss is |p - y|, so an expert
                that was confidently wrong is punished more.
    Returns the score for each student (made BEFORE seeing its label) and the
    normalised weights after each student.
    """
    votes = (P >= 0.5).astype(float) if hard else P
    w = np.ones(P.shape[1])
    scores, history = np.empty(len(y)), []
    for i in range(len(y)):
        scores[i] = w @ votes[i] / w.sum()          # weighted vote
        loss = np.abs(votes[i] - y[i])
        w = w * beta ** loss                        # shrink wrong experts
        history.append(w / w.sum())
    return scores, np.array(history)


def online_f1(y, score, batches):
    """F1 with a cut-off re-tuned before each batch, on students already seen."""
    pred = np.empty(len(y), dtype=int)
    for b, idx in enumerate(batches):
        seen = np.concatenate(batches[:b]) if b else []
        t = best_threshold(y[seen], score[seen]) if b else 0.5
        pred[idx] = score[idx] >= t
    return f1_score(y, pred, zero_division=0)


def one_run(X, y, seed):
    X_base, X_stream, y_base, y_stream = train_test_split(
        X, y, train_size=BASE_FRAC, stratify=y, random_state=seed)   # shuffled order
    batches = np.array_split(np.arange(len(y_stream)), N_BATCHES)
    P_fixed = expert_scores(X_base, y_base, X_stream)
    P_retrain = retrained_scores(X_base, y_base, X_stream, y_stream, batches)
    y_stream = y_stream.to_numpy()

    methods = {}
    for kind, P in [("Static", P_fixed), ("Retrain", P_retrain)]:
        for j, name in enumerate(EXPERTS):
            methods[f"{kind} {name}"] = P[:, j]
        methods[f"{kind} average"] = P.mean(axis=1)

    weights = {}
    for kind, P in [("", P_fixed), (" + retrain", P_retrain)]:
        for label, beta, hard in [("WM hard", 0.5, True), ("WM soft", 0.5, False),
                                  ("WM soft", 0.8, False)]:
            name = f"{label}{kind} (beta={beta})"
            methods[name], weights[name] = weighted_majority(P, y_stream, beta, hard)

    overall, per_batch = [], []
    for name, s in methods.items():
        overall.append({"run": seed, "method": name,
                        "auc": roc_auc_score(y_stream, s),
                        "f1": f1_score(y_stream, (s >= 0.5).astype(int), zero_division=0),
                        "f1_tuned": online_f1(y_stream, s, batches)})
        for b, idx in enumerate(batches):
            per_batch.append({"run": seed, "method": name, "batch": b + 1,
                              "auc": roc_auc_score(y_stream[idx], s[idx])})

    w_rows = []        # weights at the end of each batch, for the two main WM variants
    for name in ["WM soft (beta=0.5)", MAIN]:
        w = weights[name]
        w_rows += [{"run": seed, "method": name, "batch": b + 1,
                    **dict(zip(EXPERTS, w[idx[-1]]))} for b, idx in enumerate(batches)]
    return overall, per_batch, w_rows


def paired(df, ref, new, metric):
    a = df[df.method == ref].set_index("run")[metric]
    b = df[df.method == new].set_index("run")[metric]
    d = b - a
    return {"WM vs": ref, "metric": metric, "reference": a.mean(), "WM": b.mean(),
            "mean diff": d.mean(), f"wins/{len(d)}": int((d > 0).sum()),
            "wilcoxon p": wilcoxon(d).pvalue if (d != 0).any() else 1.0}


if __name__ == "__main__":
    X, y = load_full_xy()
    overall, per_batch, w_rows = [], [], []
    for seed in range(N_RUNS):
        o, p, w = one_run(X, y, seed)
        overall += o; per_batch += p; w_rows += w
        print(f"run {seed + 1}/{N_RUNS} done", flush=True)
    overall, per_batch, w_rows = map(pd.DataFrame, (overall, per_batch, w_rows))

    summary = overall.groupby("method", sort=False)[["auc", "f1", "f1_tuned"]] \
                     .agg(["mean", "std"]).round(3)
    print("\n=== whole stream, mean (std) over runs ===")
    print(summary.to_string())

    rows = [paired(overall, ref, MAIN, m)
            for ref in ["Static RF", "Static average", "Retrain RF", "Retrain average"]
            for m in ["auc", "f1_tuned"]]
    paired_tbl = pd.DataFrame(rows).round(3)
    print(f"\n=== {MAIN} vs others ===")
    print(paired_tbl.to_string(index=False))

    curve = per_batch.groupby(["method", "batch"], sort=False).auc.mean().unstack().round(3)
    print("\n=== AUC per batch (mean over runs) ===")
    print(curve.to_string())
    print("\n=== WM weights at end of each batch (mean over runs) ===")
    print(w_rows.groupby(["method", "batch"], sort=False)[list(EXPERTS)].mean().round(3).to_string())

    RESULTS_DIR.mkdir(exist_ok=True)
    overall.to_csv(RESULTS_DIR / "online_per_run.csv", index=False)
    summary.to_csv(RESULTS_DIR / "online_summary.csv")
    paired_tbl.to_csv(RESULTS_DIR / "online_paired.csv", index=False)
    per_batch.to_csv(RESULTS_DIR / "online_per_batch.csv", index=False)
    w_rows.to_csv(RESULTS_DIR / "online_weights.csv", index=False)
