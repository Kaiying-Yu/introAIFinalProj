## Start Here — Course Project

This repo contains the starter code and tests for the Foundations of AI project.

### Project Instructions

Please read the Phase 1 project guides before coding:

> /docs/Phase1_Instructions.md
>
> /docs/Phase1_Instructions_FAQs.md

### Install dependencies
We highly suggest using the same python verison/environment you used for pacman projects to avoid compatibility issues.

```bash
pip install -r requirements.txt
```

### To verify your work

```bash
pytest tests/test_phase1_public.py
```

## Phase 2

All Phase 2 code is in `phase2/` and uses the full dataset (`datasets/student-mat.csv`, 395 students).
Run every script from the repo root. Each one writes its tables to `results/`.

| Script | What it does | Time |
|---|---|---|
| `python -m phase2.baseline` | Phase 1 models (and a majority-class dummy) on the full data | ~1 min |
| `python -m phase2.feature_selection` | Feature selection by mutual information, for RF and GB | ~12 min |
| `python -m phase2.feature_selection_stable` | Same, with a more reliable choice of k (RF) | ~20 min |
| `python -m phase2.feature_selection_stable LR` | Same, with logistic regression | ~3 min |
| `python -m phase2.stacking` | Stacking of RF, GB and logistic regression | ~8 min |
| `python -m phase2.online_learning` | Online learning with Weighted Majority | ~15 min |
| `python -m phase2.make_figures` | Draws the report figures from `results/` into `figures/` | seconds |

All scripts use the same 25 cross-validation splits (5 folds x 5 repeats, fixed seed), so their numbers can be compared split by split.
Shared helpers are in `phase2/common.py`.
