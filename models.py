"""
Features and models for predicting per-residue error from the residue dataset
(`dataset.py`): sequence- and space-neighborhood context, protein-relative
(z-scored) features and targets, the standardized ElasticNetCV pipeline,
grouped cross-validation helpers, and out-of-fold linear attributions for the
elastic net.
"""

import numpy as np
import pandas as pd
import sklearn
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from dataset import COORD_COLUMNS, ID_COLUMNS, TARGETS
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
L1_RATIOS = [
    0.1,
    0.5,
    0.7,
    0.9,
    0.95,
    1.0,
]  # sklearn's advice: weight the grid toward lasso
INNER_FOLDS = 5
Z_CLIP = 5  # features that barely vary within a protein (omega, fa_rep) otherwise reach |z| ≈ 20
AA_CATEGORIES = list("ACDEFGHIKLMNPQRSTVWY")  # the 20 amino acids, in a fixed order
# log1p before anything else: ≥ 0, and reaches ~10⁵ REU across chain gaps,
# which would otherwise inflate its protein's SD and flatten every other z.
LOG_FEATURES = ["cart_bonded"]

# Single-structure features added after the first models (README candidates).
NEW_ROSETTA = ["cart_bonded", "sap", "chain_break", "gap_distance"]

# Neighborhood context: errors come in contiguous stretches, so each residue
# also sees the average of these features around it, along the chain (±k
# residues) and in space (CA within SPATIAL_RADIUS Å).
CONTEXT_FEATURES = [
    "fa_atr", "fa_elec", "fa_rep", "fa_sol", "fa_dun", "rama_prepro",
    "sasa_hydrophobic", "sasa_polar", "sc_neighbors", "hbond_lr_bb", "hbond_count",
    "packstat", "buried_unsat", "ss_E", "ss_H", "cart_bonded", "sap",
]  # fmt: skip
SEQ_WINDOWS = [2, 5]
SPATIAL_RADIUS = 10.0
SPATIAL_SUFFIX = f"_sp{SPATIAL_RADIUS:g}"
CA_NEIGHBORS = f"ca_neighbors{SPATIAL_SUFFIX}"  # residues with CA within SPATIAL_RADIUS

STRUCT_PREFIX = "struct_"  # whole-structure metrics, broadcast onto every residue
INTERACTION = "_x_"  # `{f}_x_{struct}`: a residue feature times a whole-structure one

SCORING = {
    "R²": "r2",
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
}


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Model inputs: drop ids, coordinates, targets and redundant columns; log1p
    LOG_FEATURES; angles become sin/cos; add neighborhood context
    (`context_features`).

    Every numeric residue feature, context included, is z-scored within its
    starting model, using that model's own features only (no targets, so
    nothing leaks across folds): 0 where the protein's SD is 0, clipped to
    ±Z_CLIP. The whole-structure `struct_*` columns are kept as-is but are not
    model inputs (`model_columns`).
    """
    X = df.drop(columns=ID_COLUMNS + COORD_COLUMNS + TARGETS + DROPPED)
    X[LOG_FEATURES] = np.log1p(X[LOG_FEATURES])
    for angle in ANGLES:
        radians = np.deg2rad(X.pop(angle))
        X[f"sin_{angle}"] = np.sin(radians)
        X[f"cos_{angle}"] = np.cos(radians)
    X = pd.concat([X, context_features(df, X)], axis=1)

    residue = residue_numeric(X)
    by_protein = X[residue].groupby(df[PROTEIN])
    sd = by_protein.transform("std")
    z = (X[residue] - by_protein.transform("mean")) / sd.where(sd > 0)
    X[residue] = z.fillna(0).clip(-Z_CLIP, Z_CLIP)
    return X


def context_features(df: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """
    Neighborhood means of CONTEXT_FEATURES (as they are in `X`, before z-scoring):

    - `{f}_seq{k}`: centred rolling mean over ±k rows (each k in SEQ_WINDOWS)
      within one chain of one starting model, in residue order, shrinking at
      chain ends;
    - `{f}_sp10`: mean over the residues whose CA is within SPATIAL_RADIUS Å,
      the residue itself included;
    - `ca_neighbors_sp10`: how many such residues there are (a burial measure).

    Rows exist only for residues matched to the experimental structure, so
    neighborhoods skip a starting model's few unmatched residues, and a
    sequence window can reach across a gap.
    """
    values = X[CONTEXT_FEATURES]
    out = {}
    chains = values.groupby([df[PROTEIN], df["chain"]], sort=False)
    for k in SEQ_WINDOWS:
        smoothed = chains.transform(
            lambda c, k=k: c.rolling(2 * k + 1, center=True, min_periods=1).mean()
        )
        out.update({f"{f}_seq{k}": smoothed[f] for f in CONTEXT_FEATURES})

    spatial = pd.DataFrame(np.nan, index=X.index, columns=CONTEXT_FEATURES)
    neighbors = pd.Series(np.nan, index=X.index)
    for rows in df.groupby(PROTEIN, sort=False).indices.values():
        ca = df[COORD_COLUMNS].to_numpy()[rows]
        within = cKDTree(ca).query_ball_point(ca, SPATIAL_RADIUS)
        counts = np.array([len(w) for w in within])
        adjacency = csr_matrix(
            (
                np.ones(counts.sum()),
                np.concatenate(within),
                np.r_[0, np.cumsum(counts)],
            ),
            shape=(len(rows), len(rows)),
        )
        spatial.iloc[rows] = adjacency @ values.to_numpy()[rows] / counts[:, None]
        neighbors.iloc[rows] = counts
    out.update({f"{f}{SPATIAL_SUFFIX}": spatial[f] for f in CONTEXT_FEATURES})
    out[CA_NEIGHBORS] = neighbors
    return pd.DataFrame(out, index=X.index)


def feature_sets(columns: list[str]) -> dict[str, list[str]]:
    """
    Nested subsets of the model columns for ablation: the original features,
    + the NEW_ROSETTA features, + sequence context, + spatial context (all).
    """
    sequence = [c for c in columns if any(c.endswith(f"_seq{k}") for k in SEQ_WINDOWS)]
    spatial = [c for c in columns if c.endswith(SPATIAL_SUFFIX)]
    added = [NEW_ROSETTA, sequence, spatial]
    names = ["+ new Rosetta", "+ sequence context", "+ spatial context"]
    excluded = set().union(*added)
    sets = {"original": [c for c in columns if c not in excluded]}
    for name, group in zip(names, added):
        excluded -= set(group)
        sets[name] = [c for c in columns if c not in excluded]  # keeps `columns` order
    return sets


def structure_interactions(df: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """
    `{f}_x_{struct}` = z(f) × standardized struct, for each of CONTEXT_FEATURES
    (their within-protein z-scores, as `make_features` leaves them in `X`) and
    each `struct_*` column. These let the protein's overall state change how
    much a residue feature counts, the only way whole-structure metrics can
    change a linear model's ranking within a protein.

    Each struct value is first standardized across starting models (one value
    per model, so large proteins don't count more); otherwise a product like
    `fa_rep × struct_n_residues` is nearly a rescaled `fa_rep`. Only features
    are used, no targets, so nothing leaks across folds.
    """
    struct = [c for c in X.columns if c.startswith(STRUCT_PREFIX)]
    per_model = X[struct].groupby(df[PROTEIN]).first()
    scaled = (X[struct] - per_model.mean()) / per_model.std()
    return pd.DataFrame(
        {
            f"{f}{INTERACTION}{s}": X[f] * scaled[s]
            for f in CONTEXT_FEATURES
            for s in struct
        },
        index=X.index,
    )


def structure_sets(columns: list[str], X: pd.DataFrame) -> dict[str, list[str]]:
    """
    The full model columns plus whole-structure information, for ablation:
    `struct_*` alone, their interactions with CONTEXT_FEATURES alone
    (`structure_interactions`, which `X` must already hold), and both.
    """
    struct = [c for c in X.columns if c.startswith(STRUCT_PREFIX)]
    interactions = [c for c in X.columns if INTERACTION in c]
    return {
        "full": columns,
        "+ struct_*": columns + struct,
        "+ struct_* × context": columns + interactions,
        "+ both": columns + struct + interactions,
    }


def residue_numeric(X: pd.DataFrame) -> list[str]:
    """Numeric per-residue features: not categorical and not whole-structure `struct_*`."""
    return [
        c for c in X.columns if c not in CATEGORICAL and not c.startswith(STRUCT_PREFIX)
    ]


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
    return ((y - by_protein.transform("mean")) / by_protein.transform("std")).rename(
        target
    )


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
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore",
                    sparse_output=False,
                    categories=[AA_CATEGORIES],
                ),
                CATEGORICAL,
            ),
        ],
        verbose_feature_names_out=False,
    )
    regression = ElasticNetCV(
        l1_ratio=L1_RATIOS, cv=GroupKFold(INNER_FOLDS), max_iter=10_000, n_jobs=-1
    )
    return Pipeline([("preprocess", preprocess), ("regression", regression)])


def evaluate(
    model, X: pd.DataFrame, y: pd.Series, groups: pd.Series, splits, params=None
):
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


def per_protein_spearman(
    y: pd.Series, predicted: pd.Series, proteins: pd.Series
) -> pd.Series:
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


def linear_contributions(
    estimators, X: pd.DataFrame, splits
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Out-of-fold elastic-net contributions, coef × (x − training-fold mean) on the
    preprocessed features: exact SHAP values of a linear model with the training
    data as background. The `aa_*` one-hot columns are summed into one `aa`
    column, so the amino acid gets a single attribution.

    Returns (contributions, base); their row sum plus base is the prediction.
    """
    contributions, base = [], pd.Series(np.nan, index=X.index)
    for pipeline, (train, test) in zip(estimators, splits):
        preprocess, regression = (
            pipeline.named_steps["preprocess"],
            pipeline.named_steps["regression"],
        )
        background = preprocess.transform(X.iloc[train]).mean(axis=0)
        fold = pd.DataFrame(
            (preprocess.transform(X.iloc[test]) - background) * regression.coef_,
            index=X.index[test],
            columns=preprocess.get_feature_names_out(),
        )
        contributions.append(fold)
        base.iloc[test] = regression.intercept_ + background @ regression.coef_
    contributions = pd.concat(contributions).loc[X.index]
    one_hot = [c for c in contributions.columns if c.startswith("aa_")]
    contributions["aa"] = contributions.pop(one_hot[0])
    for c in one_hot[1:]:
        contributions["aa"] += contributions.pop(c)
    return contributions, base
