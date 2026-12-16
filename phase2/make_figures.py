"""Draw the report figures from the CSV files in results/.

Run:  python -m phase2.make_figures
Figures go to figures/*.png.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase2.common import RESULTS_DIR, ROOT

FIG_DIR = ROOT / "figures"

TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
# Okabe-Ito colors. Each color means one thing in every figure:
# RF/GB/LR keep their own color, gray is the reference ("before", static),
# vermillion is the Phase 2 method (stacking, tuned threshold, Weighted Majority).
EXPERT_COLOR = {"RF": "#0072B2", "GB": "#E69F00", "LR": "#009E73"}
STATIC_GRAY = "#555555"
ACCENT, ACCENT_LIGHT = "#D55E00", "#EEB08A"
RETRAIN_COLOR, WM_COLOR = "#CC79A7", ACCENT

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "text.color": TEXT, "axes.labelcolor": TEXT_2,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.edgecolor": "#bfbfbf", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "lines.linewidth": 2, "lines.markersize": 6,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def end_label(ax, x, y, text, color, dy=0.0):
    """Name a line at its right end, in text ink with a colored marker beside it."""
    ax.annotate(text, (x, y), xytext=(8, dy), textcoords="offset points",
                va="center", color=TEXT, fontsize=9)
    ax.plot([x], [y], "o", color=color, markersize=6, zorder=5,
            markeredgecolor="white", markeredgewidth=1.5)


def online_learning_curve():
    df = pd.read_csv(RESULTS_DIR / "online_per_batch.csv")
    lines = [("Static average", "Static (base data only)", STATIC_GRAY, "--"),
             ("Retrain average", "Retrained, equal weights", RETRAIN_COLOR, "-"),
             ("WM soft + retrain (beta=0.5)", "Retrained + Weighted Majority", WM_COLOR, "-")]
    fig, ax = plt.subplots(figsize=(7, 4))
    for method, label, color, style in lines:
        g = df[df.method == method].groupby("batch").auc
        mean, se = g.mean(), g.std() / np.sqrt(g.count())
        ax.fill_between(mean.index, mean - se, mean + se, color=color, alpha=0.08, lw=0)
        ax.plot(mean.index, mean.values, style, color=color)
        end_label(ax, mean.index[-1], mean.values[-1], label, color)
    ax.set_xlabel("Batch of new students (about 40 each)")
    ax.set_ylabel("AUC on the batch")
    ax.set_xticks(range(1, 9))
    ax.set_xlim(0.8, 8.2)
    fig.savefig(FIG_DIR / "online_learning_curve.png")
    plt.close(fig)


def online_weights():
    df = pd.read_csv(RESULTS_DIR / "online_weights.csv")
    panels = [("WM soft (beta=0.5)", "Fixed experts"),
              ("WM soft + retrain (beta=0.5)", "Experts retrained every batch")]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
    for ax, (method, title) in zip(axes, panels):
        w = df[df.method == method].groupby("batch")[list(EXPERT_COLOR)].mean()
        for name, color in EXPERT_COLOR.items():
            ax.plot(w.index, w[name], "-", color=color, label=name)
        ax.set_title(title, loc="left", color=TEXT)
        ax.set_xlabel("Batch")
        ax.set_xticks(range(1, 9))
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Share of total weight")
    axes[1].legend(loc="upper right", ncol=3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "online_weights.png")
    plt.close(fig)


def stacking_auc():
    """Stacking's AUC minus each other model's AUC, on the same split."""
    df = pd.read_csv(RESULTS_DIR / "stacking_per_split.csv")
    auc = df.pivot_table(index="split", columns="method", values="auc")
    stack = auc["Stacking (RF+GB+LR)"]
    refs = [("RF (Phase 1)", "vs RF (Phase 1)"), ("GB (Phase 1)", "vs GB (Phase 1)"),
            ("LR", "vs LR"), ("Average (RF+GB+LR)", "vs plain average")]
    fig, ax = plt.subplots(figsize=(6, 2.8))
    for i, (ref, label) in enumerate(refs):
        d = stack - auc[ref]
        mean, half = d.mean(), 2.064 * d.std() / np.sqrt(len(d))   # 95% t interval, n=25
        ax.errorbar(mean, i, xerr=half, fmt="o", color=ACCENT, ecolor=ACCENT_LIGHT,
                    elinewidth=3, capsize=0, markersize=8)
        ax.annotate(f"{mean:+.3f}  ({int((d > 0).sum())}/25 splits better)",
                    (mean + half, i), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT)
    ax.axvline(0, color=STATIC_GRAY, lw=1)
    ax.set_yticks(range(len(refs)), [r[1] for r in refs])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-0.02, 0.08)
    ax.set_xlabel("AUC gain of stacking")
    fig.savefig(FIG_DIR / "stacking_auc.png")
    plt.close(fig)


def stacking_meta_weights():
    coef = pd.read_csv(RESULTS_DIR / "stacking_meta_coef.csv")[list(EXPERT_COLOR)]
    mean, sd = coef.mean(), coef.std()
    fig, ax = plt.subplots(figsize=(4.5, 3))
    x = np.arange(len(mean))
    ax.bar(x, mean, width=0.55, yerr=sd, color=[EXPERT_COLOR[n] for n in mean.index],
           ecolor=STATIC_GRAY, capsize=0, error_kw={"elinewidth": 1.5})
    for i, v in enumerate(mean):
        ax.annotate(f"{v:.2f}", (i + 0.275, v), xytext=(4, 0),
                    textcoords="offset points", ha="left", va="center",
                    fontsize=9, color=TEXT)
    ax.set_xticks(x, mean.index)
    ax.set_ylim(top=(mean + sd).max() * 1.15)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Meta-model coefficient")
    fig.savefig(FIG_DIR / "stacking_meta_weights.png")
    plt.close(fig)


def fs_k_sweep():
    df = pd.read_csv(RESULTS_DIR / "fs_sweep_summary.csv")
    df["model"] = df.method.str.split().str[0]
    df["k"] = df.method.str.extract(r"k=(\d+)").astype(int)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for name in ["RF", "GB"]:
        d = df[df.model == name].sort_values("k")
        ax.plot(d.k, d["AUC mean"], "-o", color=EXPERT_COLOR[name],
                markeredgecolor="white", markeredgewidth=1.5)
        end_label(ax, d.k.iloc[-1], d["AUC mean"].iloc[-1], name, EXPERT_COLOR[name])
    ax.set_xlabel("k = number of features kept")
    ax.set_ylabel("Mean AUC")
    ax.set_xticks([5, 10, 15, 20, 25, 30, 39], ["5", "10", "15", "20", "25", "30", "39\n(all)"])
    fig.savefig(FIG_DIR / "fs_k_sweep.png")
    plt.close(fig)


def threshold_f1():
    df = pd.read_csv(RESULTS_DIR / "stacking_summary.csv").set_index("method")
    pairs = [("RF", "RF (Phase 1)", "RF (tuned t)"),
             ("GB", "GB (Phase 1)", "GB (tuned t)"),
             ("LR", "LR", "LR (tuned t)"),
             ("Plain average", "Average (RF+GB+LR)", "Average (tuned t)"),
             ("Stacking", "Stacking (RF+GB+LR)", "Stacking (tuned t)")]
    fig, ax = plt.subplots(figsize=(6, 3))
    for i, (label, fixed, tuned) in enumerate(pairs):
        a, b = df.loc[fixed, "F1 mean"], df.loc[tuned, "F1 mean"]
        ax.plot([a, b], [i, i], "-", color="#d9d9d9", lw=2, zorder=1)
        ax.plot(a, i, "o", color=STATIC_GRAY, markersize=8, zorder=2)
        ax.plot(b, i, "o", color=ACCENT, markersize=8, zorder=2)
        ax.annotate(f"+{b - a:.2f}", (b, i), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT)
    ax.set_yticks(range(len(pairs)), [p[0] for p in pairs])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean F1")
    ax.plot([], [], "o", color=STATIC_GRAY, label="threshold 0.5")
    ax.plot([], [], "o", color=ACCENT, label="threshold tuned on training data")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8)
    ax.set_xlim(right=0.56)
    fig.savefig(FIG_DIR / "threshold_f1.png")
    plt.close(fig)


if __name__ == "__main__":
    FIG_DIR.mkdir(exist_ok=True)
    for draw in [online_learning_curve, online_weights, stacking_auc,
                 stacking_meta_weights, fs_k_sweep, threshold_f1]:
        draw()
        print("saved", draw.__name__)
