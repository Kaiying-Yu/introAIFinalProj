# student_project/student_project.py
"""
Student starter (broken by design) for CS4100/5100 Phase 1.
This file is intentionally TODO-heavy. Students must implement the functions
below to pass the tests.

Design goals:
- Clear error messages (NotImplementedError) instead of silent wrong types.
- Helpful guidance in docstrings about expected behavior.
- Safe to import (no heavy compute at import time).
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter

# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    """
    Load the student dataset.

    Behavior expected by autograder / tests:
    - If path is None:
        prefer "student-mat-mini.csv" in repo root (fast), else
        prefer "datasets/student-mat-mini.csv", else
        fall back to "datasets/student-mat.csv" or "student-mat.csv".
    - Return: pandas.DataFrame

    NOTE TO STUDENTS: Implement this to read CSV using the correct separator
    (UCI full dataset uses ';'). If you don't have the full dataset locally,
    run the provided generator script to create the mini CSV.

    Currently this function is left as a TODO for you to implement.
    """
    # Helpful explicit error rather than returning None
    # Students should implement the loading logic described above.
    if path is None:
        root = Path(__file__).resolve().parent.parent
        candidates = [
            root / "student-mat-mini.csv",
            root / "datasets/student-mat-mini.csv",
            root / "datasets/student-mat.csv",
            root / "student-mat.csv"
        ]
        for candidate in candidates:
            if candidate.exists():
                path = candidate
                break

        if path is None:
            raise FileNotFoundError("No suitable student dataset CSV found in expected locations.")

    return pd.read_csv(path, sep=None, engine="python")


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
    Return a dictionary of summary statistics, e.g.:
        {"mean_G3": ..., "median_absences": ...}

    TODO: implement using load_data().
    """
    df = load_data()
    return {
        "mean_G3": df["G3"].mean(),
        "median_absences": df["absences"].median()
    }


def compute_correlations():
    """
    Compute and return a pandas DataFrame of correlations (df.corr()) for numeric columns.

    TODO: implement using load_data().
    """
    df = load_data()
    return df.corr(numeric_only=True)


def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    Expected contract (must meet autograder checks):
    - Create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    - Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    - Encode categorical variables (one-hot or similar) so NO object dtypes remain
    - Impute missing values
    - Scale numeric columns to [0,1] range
    - Return a pandas DataFrame that includes 'at_risk' and only numeric columns otherwise

    NOTE: Tests assert target is exactly (G3 < 10) and will fail if you change it.
    """
    from sklearn.preprocessing import MinMaxScaler

    df = df.copy()
    y = (df['G3'] < 10).astype(int)
    df = df.drop(columns=["G1", "G2", "G3", "at_risk"], errors="ignore")

    num_cols = df.select_dtypes(include="number").columns
    cat_cols = [c for c in df.columns if c not in num_cols]

    # Impute
    df[num_cols] = df[num_cols].fillna(df[num_cols].mean())
    for c in cat_cols:
        df[c] = df[c].fillna(df[c].mode().iloc[0])

    # One-hot
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=int)

    # Scale numeric columns to [0,1]
    scaler = MinMaxScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])

    # Add target column back
    df['at_risk'] = y

    return df


# -------------------------
# Section B: Gradient Boosting Pipeline (Broken starter)
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """
    Build and fit a sklearn Pipeline that includes:
      ("preprocessor", ColumnTransformer(...)) and ("classifier", GradientBoostingClassifier)

    - Must return a fitted sklearn-like pipeline with .predict() and preferably .predict_proba()
    - Tests expect a named step "preprocessor" to exist (if you return a Pipeline)

    TODO: implement. The starter returns an unfitted pipeline / raises if sklearn is missing.
    """
    if X_train is None or y_train is None:
        raise ValueError("X_train and y_train must be provided")

    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer, make_column_transformer
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
    from sklearn.ensemble import GradientBoostingClassifier

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", MinMaxScaler())
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, X_train.select_dtypes(include="number").columns),
            ("cat", categorical_transformer, [c for c in X_train.columns if c not in X_train.select_dtypes(include="number").columns])
        ]
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", GradientBoostingClassifier(random_state=42))
    ])

    model.fit(X_train, y_train)
    return model
    

# -------------------------
# Section C: Random Forest (From Scratch) skeleton
# -------------------------
def _gini(y):
    """Gini impurity of a 1-D array of integer class labels."""
    if len(y) == 0:
        return 0.0
    counts = np.bincount(y)
    probs = counts / len(y)
    return 1.0 - np.sum(probs ** 2)


class DecisionTree:
    def __init__(self, max_depth=None):
        self.max_depth = max_depth
        self.tree = None

    def fit(self, X, y):
        """Build the tree recursively and store it in self.tree."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        self.tree = self._build(X, y, depth=0)
        return self

    def _majority(self, y):
        if len(y) == 0:
            return 0
        return int(np.bincount(y).argmax())

    def _best_split(self, X, y):
        """Return (feature_index, threshold, gain) of the best split, or (None, None, 0)."""
        n, d = X.shape
        parent = _gini(y)
        best_feat, best_thr, best_gain = None, None, 1e-12   # tiny floor ignores float noise

        for j in range(d):
            values = np.unique(X[:, j])
            if len(values) < 2:
                continue
            thresholds = (values[:-1] + values[1:]) / 2      # midpoints between neighbours
            for t in thresholds:
                mask = X[:, j] <= t
                n_left = int(mask.sum())
                n_right = n - n_left
                weighted = (n_left / n) * _gini(y[mask]) + (n_right / n) * _gini(y[~mask])
                gain = parent - weighted
                if gain > best_gain:
                    best_feat, best_thr, best_gain = j, t, gain

        if best_feat is None:
            return None, None, 0.0
        return best_feat, best_thr, best_gain

    def _build(self, X, y, depth):
        # stopping rules -> leaf
        if (len(y) < 2
                or len(np.unique(y)) == 1
                or (self.max_depth is not None and depth >= self.max_depth)):
            return {"leaf": True, "value": self._majority(y)}

        feat, thr, gain = self._best_split(X, y)
        if feat is None:                                      # no split improves Gini
            return {"leaf": True, "value": self._majority(y)}

        mask = X[:, feat] <= thr
        return {
            "leaf": False,
            "feature": feat,
            "threshold": thr,
            "left": self._build(X[mask], y[mask], depth + 1),
            "right": self._build(X[~mask], y[~mask], depth + 1),
        }

    def _predict_one(self, x):
        node = self.tree
        while not node["leaf"]:
            if x[node["feature"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return node["value"]

    def predict(self, X):
        """Return an array with one predicted label per row of X."""
        if self.tree is None:
            raise ValueError("DecisionTree is not fitted yet. Call fit(X, y) first.")
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_one(x) for x in X])


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        """Bagging: train each tree on its own bootstrap sample (drawn with replacement)."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        n = len(X)
        size = n if self.sample_size is None else int(self.sample_size)
        rng = np.random.default_rng(self.random_state)

        self.trees = []
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, size=size)          # with replacement
            tree = DecisionTree(max_depth=self.max_depth)
            tree.fit(X[idx], y[idx])
            self.trees.append(tree)
        return self

    def _all_votes(self, X):
        X = np.asarray(X, dtype=float)
        # shape: (n_trees, n_samples)
        return np.array([tree.predict(X) for tree in self.trees])

    def predict(self, X):
        """Majority vote across all trees, one label per row of X."""
        if not self.trees:
            raise ValueError("RandomForest is not fitted yet. Call fit(X, y) first.")
        votes = self._all_votes(X)
        return np.array([np.bincount(col).argmax() for col in votes.T])

    def predict_proba(self, X):
        """Fraction of trees voting for class 1 (handy for ROC-AUC)."""
        if not self.trees:
            raise ValueError("RandomForest is not fitted yet. Call fit(X, y) first.")
        return self._all_votes(X).mean(axis=0)
