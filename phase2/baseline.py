"""Step 1: baseline of the Phase 1 models on the FULL dataset."""
import pandas as pd

from phase2.common import (RESULTS_DIR, cross_validate, load_full_xy, run_dummy,
                           run_gb, run_rf, summarize)

if __name__ == "__main__":
    X, y = load_full_xy()
    print("X shape:", X.shape, "| at_risk rate:", round(y.mean(), 3))

    results = {
        "dummy": cross_validate(run_dummy, X, y),
        "GB (Phase 1)": cross_validate(run_gb, X, y),
        "RF (Phase 1)": cross_validate(run_rf, X, y),
    }
    print(summarize(results).to_string(index=False))

    RESULTS_DIR.mkdir(exist_ok=True)
    pd.concat({k: v for k, v in results.items()}, names=["method"]).to_csv(
        RESULTS_DIR / "baseline_per_split.csv")
    summarize(results).to_csv(RESULTS_DIR / "baseline_summary.csv", index=False)