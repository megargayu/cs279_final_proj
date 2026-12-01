"""
Features and models for predicting per-residue error from the residue dataset
(`dataset.py`): protein-relative (z-scored) features and targets, the
standardized ElasticNetCV pipeline and grouped cross-validation helpers.
"""

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from dataset import ID_COLUMNS, TARGETS
from utils import ANGLE_METRICS

# Lets `groups` reach ElasticNetCV's inner splitter, so α and the L1 ratio are
# chosen on held-out proteins rather than held-out residues.
sklearn.set_config(enable_metadata_routing=True)

# Labels duplicating ss_*/sc_neighbors, one of each sum-to-1 set, and a per-aa constant.
DROPPED = ["dssp", "layer", "ss_L", "struct_frac_L", "ref"]
ANGLES = ["phi", "psi", "omega_angle"]  # ordered list of utils.ANGLE_METRICS
assert set(ANGLES) == ANGLE_METRICS
CATEGORICAL = ["aa"]
LOG_TARGETS = {"ca_rmsd"}  # log1p before standardizing within the protein
PROTEIN = "target_id"  # one starting model: the unit targets are relative to and ρ is scored in
L1_RATIOS = [0.1, 0.5, 0.7, 0.9, 0.95, 1.0]  # sklearn's advice: weight the grid toward lasso
INNER_FOLDS = 5
Z_CLIP = 5  # features that barely vary within a protein (omega, fa_rep) otherwise reach |z| ≈ 20

SCORING = {
    "R²": "r2",
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
}


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Model inputs: drop ids, targets and redundant columns; angles become sin/cos.

    Every numeric residue feature is z-scored within its starting model, using
    that model's own features only (no targets, so nothing leaks across folds):
    0 where the protein's SD is 0, clipped to ±Z_CLIP. The whole-structure
    `struct_*` columns are kept as-is but are not model inputs (`model_columns`).
    """
    X = df.drop(columns=ID_COLUMNS + TARGETS + DROPPED)
    for angle in ANGLES:
        radians = np.deg2rad(X.pop(angle))
        X[f"sin_{angle}"] = np.sin(radians)
        X[f"cos_{angle}"] = np.cos(radians)

    residue = residue_numeric(X)
    by_protein = X[residue].groupby(df[PROTEIN])
    sd = by_protein.transform("std")
    z = (X[residue] - by_protein.transform("mean")) / sd.where(sd > 0)
    X[residue] = z.fillna(0).clip(-Z_CLIP, Z_CLIP)
    return X


def residue_numeric(X: pd.DataFrame) -> list[str]:
    """Numeric per-residue features: not categorical and not whole-structure `struct_*`."""
    return [c for c in X.columns if c not in CATEGORICAL and not c.startswith("struct_")]


def model_columns(X: pd.DataFrame) -> list[str]:
    """The model's inputs: the z-scored residue features and the one-hot `aa` (no `struct_*`)."""
    return residue_numeric(X) + CATEGORICAL


def relative_target(df: pd.DataFrame, target: str) -> pd.Series:
    """
    The target as a z-score within its own starting model (log1p first for
    LOG_TARGETS), so each residue is scored against the rest of its protein.

    The transform uses only that protein's residues, so applying it before CV
    leaks nothing across folds. It is monotone within a protein, so per-protein
    Spearman ρ on it equals ρ on the raw target.
    """
    y = df[target]
    if target in LOG_TARGETS:
        y = np.log1p(y)
    by_protein = y.groupby(df[PROTEIN])
    return ((y - by_protein.transform("mean")) / by_protein.transform("std")).rename(target)


def make_model(columns: list[str]) -> Pipeline:
    """
    Standardize + one-hot, then ElasticNetCV. α and the L1 ratio are picked by
    GroupKFold on the `groups` passed to fit (route them with `params`).
    """
    numeric = [c for c in columns if c not in CATEGORICAL]
    preprocess = ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric),
            (
                "aa",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                CATEGORICAL,
            ),
        ],
        verbose_feature_names_out=False,
    )
    regression = ElasticNetCV(
        l1_ratio=L1_RATIOS, cv=GroupKFold(INNER_FOLDS), max_iter=10_000, n_jobs=-1
    )
    return Pipeline([("preprocess", preprocess), ("regression", regression)])


def evaluate(model, X: pd.DataFrame, y: pd.Series, groups: pd.Series, splits, params=None):
    """
    Scores (mean ± SD over folds), fold estimators and out-of-fold predictions.

    `splits` is a list of (train, test) index arrays, fixed up front so that the
    `groups` routed through `params` reach only the model's inner CV.
    """
    scores = cross_validate(
        model,
        X,
        y,
        cv=splits,
        scoring=SCORING,
        params=params,
        return_estimator=True,
    )
    predictions = pd.Series(np.nan, index=y.index)
    for estimator, (_, test) in zip(scores["estimator"], splits):
        predictions.iloc[test] = estimator.predict(X.iloc[test])
    row = {}
    for metric in SCORING:
        values = scores[f"test_{metric}"] * (1 if metric == "R²" else -1)
        row[metric] = f"{values.mean():.3f} ± {values.std():.3f}"
    return row, scores["estimator"], predictions


def per_protein_spearman(y: pd.Series, predicted: pd.Series, proteins: pd.Series) -> pd.Series:
    """Spearman ρ between true and predicted error within each protein."""
    frame = pd.DataFrame({"y": y, "predicted": predicted, "protein": proteins})
    return frame.groupby("protein").apply(
        lambda p: spearmanr(p["y"], p["predicted"]).statistic, include_groups=False
    )


def fold_coefficients(estimators) -> pd.DataFrame:
    """One row per fitted fold estimator, one column per (preprocessed) feature."""
    return pd.DataFrame(
        [
            pd.Series(
                pipeline.named_steps["regression"].coef_,
                index=pipeline.named_steps["preprocess"].get_feature_names_out(),
            )
            for pipeline in estimators
        ]
    )
