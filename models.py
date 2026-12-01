"""
Features and models for predicting per-residue error from the residue dataset
(`dataset.py`): feature construction, the standardized RidgeCV pipeline and
grouped cross-validation helpers.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from dataset import ID_COLUMNS, TARGETS
from utils import ANGLE_METRICS

# Labels duplicating ss_*/sc_neighbors, one of each sum-to-1 set, and a per-aa constant.
DROPPED = ["dssp", "layer", "ss_L", "struct_frac_L", "ref"]
ANGLES = ["phi", "psi", "omega_angle"]  # ordered list of utils.ANGLE_METRICS
assert set(ANGLES) == ANGLE_METRICS
CATEGORICAL = ["aa"]
LOG_TARGETS = {"ca_rmsd"}  # fit on log1p(target), predicted back in the original units
ALPHAS = np.logspace(-2, 5, 15)

SCORING = {
    "R²": "r2",
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
}


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Model inputs: drop ids, targets and redundant columns; angles become sin/cos."""
    X = df.drop(columns=ID_COLUMNS + TARGETS + DROPPED)
    for angle in ANGLES:
        radians = np.deg2rad(X.pop(angle))
        X[f"sin_{angle}"] = np.sin(radians)
        X[f"cos_{angle}"] = np.cos(radians)
    return X


def feature_sets(X: pd.DataFrame) -> dict[str, list[str]]:
    """All features, and all but the whole-structure `struct_*` ones."""
    return {
        "all": list(X.columns),
        "no struct_": [c for c in X.columns if not c.startswith("struct_")],
    }


def make_model(columns: list[str], target: str):
    """Standardize + one-hot, then RidgeCV; log1p-transformed target for LOG_TARGETS."""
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
    model = Pipeline([("preprocess", preprocess), ("regression", RidgeCV(alphas=ALPHAS))])
    if target in LOG_TARGETS:
        return TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)
    return model


def fitted_pipeline(estimator) -> Pipeline:
    """The fitted preprocess + ridge pipeline, unwrapping the target transform if any."""
    if isinstance(estimator, TransformedTargetRegressor):
        return estimator.regressor_
    return estimator


def evaluate(model, X: pd.DataFrame, y: pd.Series, groups: pd.Series, cv):
    """Grouped CV scores (mean ± SD over folds), fold estimators and out-of-fold predictions."""
    scores = cross_validate(
        model, X, y, groups=groups, cv=cv, scoring=SCORING, return_estimator=True
    )
    predictions = cross_val_predict(model, X, y, groups=groups, cv=cv)
    row = {}
    for metric in SCORING:
        values = scores[f"test_{metric}"] * (1 if metric == "R²" else -1)
        row[metric] = f"{values.mean():.3f} ± {values.std():.3f}"
    return row, scores["estimator"], predictions


def fold_coefficients(estimators) -> pd.DataFrame:
    """One row per fitted fold estimator, one column per (preprocessed) feature."""
    rows = []
    for estimator in estimators:
        pipeline = fitted_pipeline(estimator)
        rows.append(
            pd.Series(
                pipeline.named_steps["regression"].coef_,
                index=pipeline.named_steps["preprocess"].get_feature_names_out(),
            )
        )
    return pd.DataFrame(rows)
