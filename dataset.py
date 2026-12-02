"""
The residue dataset: one row per residue of a CASP refinement starting model.

Inputs are the starting model's own single-structure Rosetta metrics
(`eval_metrics.py`); whole-structure metrics are broadcast onto every residue
with a `struct_` prefix. Targets are that residue's error vs. the experimental
structure (`sim_metrics.py`). Each row also carries the residue's CA
coordinates in the starting model (`COORD_COLUMNS`), for spatial-neighborhood
features; they are not model inputs.

Computing the Rosetta metrics is slow, so each round's rows are cached to
`data/casp<NN>/residue_dataset.csv`. Delete a round's file to rebuild it, or
run `uv run python dataset.py` to build every missing cache up front.
"""

import pandas as pd

from casp_download import base_target
from data_loaders import ALL_CASP, CASPRefinement
from eval_metrics import (
    protein_residues,
    residue_key,
    residue_metrics,
    structure_metrics,
)
from sim_metrics import residue_lddt, residue_rmsd

TARGETS = ["ca_rmsd", "lddt"]
ID_COLUMNS = ["casp_round", "target_id", "group", "chain", "resnum", "icode"]
COORD_COLUMNS = ["ca_x", "ca_y", "ca_z"]  # Å, starting model


def build_rows(loader: CASPRefinement, id: str) -> list[dict]:
    """One row per residue of the starting model present in the experimental structure."""
    start = loader.load_starting(id)
    exp = loader.load_experimental(id)

    features = residue_metrics(start)
    struct = {f"struct_{k}": v for k, v in structure_metrics(start).items()}
    rmsd = residue_rmsd(start, exp)
    lddt = residue_lddt(start, exp)
    ca = {
        residue_key(start, i): dict(zip(COORD_COLUMNS, start.residue(i).xyz("CA")))
        for i in protein_residues(start)
    }

    rows = []
    for key in sorted(features.keys() & rmsd.keys() & lddt.keys()):
        chain, (_, resnum, icode) = key
        rows.append(
            {
                "target_id": id,
                "chain": chain,
                "resnum": resnum,
                "icode": icode.strip(),
                **ca[key],
                **features[key],
                **struct,
                **rmsd[key],
                **lddt[key],
            }
        )
    return rows


def build_dataset(loader: CASPRefinement) -> pd.DataFrame:
    """Rows for every target in a round, skipping (and reporting) targets that fail."""
    rows, failed = [], {}
    ids = sorted(loader.all_ids())
    for n, id in enumerate(ids, 1):
        print(f"CASP{loader.round} [{n}/{len(ids)}] {id}:", end=" ", flush=True)
        try:
            target_rows = build_rows(loader, id)
        except Exception as e:
            failed[id] = repr(e)
            print(f"FAILED ({e!r})")
            continue
        rows.extend(target_rows)
        print(f"{len(target_rows)} residues")
    if failed:
        print(f"Skipped {len(failed)} targets: {sorted(failed)}")
    return pd.DataFrame(rows)


def load_round(loader: CASPRefinement) -> pd.DataFrame:
    """
    One round's residue rows, from its cache file if there is one.

    Adds `casp_round` and `group` (round plus base target, e.g. `R1040v1` ->
    `CASP14:R1040`), so starting models sharing an experimental structure can
    be kept in the same CV fold.
    """
    path = loader.data_path / "residue_dataset.csv"
    if path.exists():
        round_data = pd.read_csv(path, dtype={"chain": str, "icode": str})
        round_data["icode"] = round_data["icode"].fillna("")
    else:
        round_data = build_dataset(loader)
        round_data.to_csv(path, index=False)
    # Set here, not cached, so older cache files without these columns still work.
    round_data["casp_round"] = loader.round
    round_data["group"] = [f"CASP{loader.round}:{base_target(id)}" for id in round_data["target_id"]]
    return round_data


def load_dataset(loaders: list[CASPRefinement] | None = None) -> pd.DataFrame:
    """Every round's rows (all of `ALL_CASP` by default), without rows missing a target."""
    if loaders is None:
        loaders = [casp() for casp in ALL_CASP]
    data = pd.concat([load_round(loader) for loader in loaders], ignore_index=True)
    return data.dropna(subset=TARGETS).reset_index(drop=True)


if __name__ == "__main__":
    data = load_dataset()
    print(
        f"{len(data)} residues from {data['target_id'].nunique()} starting models "
        f"({data['group'].nunique()} base targets)"
    )
    print(
        data.groupby("casp_round").agg(
            residues=("target_id", "size"),
            starting_models=("target_id", "nunique"),
            base_targets=("group", "nunique"),
        )
    )
