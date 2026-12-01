"""
Similarity metrics between two structures; e.g. RMSD and lDDT.

Per-residue metrics (see `residue_rmsd`, `residue_lddt`) are keyed like `eval_metrics.residue_metrics`,
so they can be joined onto its feature rows as training targets.
"""

from pyrosetta.rosetta.core.pose import Pose
from pyrosetta.rosetta.core.scoring import lDDT_Calculator, rmsd_atoms
from pyrosetta.rosetta.core.simple_metrics.metrics import RMSDMetric
from pyrosetta.rosetta.core.simple_metrics.per_residue_metrics import (
    PerResidueRMSDMetric,
)
from pyrosetta.rosetta.std import (
    map_unsigned_long_double,
    map_unsigned_long_unsigned_long,
)

from eval_metrics import Metrics, ResidueKey, protein_residues, residue_key


def residue_mapping(pose_1: Pose, pose_2: Pose) -> map_unsigned_long_unsigned_long:
    """
    Map pose_1 residue index -> pose_2 residue index for the protein residues
    present in both, matched by (chain, PDB number, insertion code).
    """
    index_2 = {residue_key(pose_2, i): i for i in protein_residues(pose_2)}
    mapping = map_unsigned_long_unsigned_long()
    for i in protein_residues(pose_1):
        j = index_2.get(residue_key(pose_1, i))
        if j is not None:
            mapping[i] = j
    return mapping


def ca_rmsd(model: Pose, reference: Pose) -> float:
    """
    Calculate the CA RMSD between a model (e.g. a starting model) and a reference
    (e.g. its experimental structure) after optimal superposition, over the
    residues present in both (see `residue_mapping`).

    Uses Rosetta's RMSDMetric. Residues that Rosetta couldn't load (e.g. ones
    missing backbone atoms) are excluded. Does not reject any atoms, and does not
    do multiple cycles like PyMOL. Neither input pose is moved.
    """
    metric = _ca_superimposed(RMSDMetric(), model, reference)
    return metric.calculate(model)


def residue_rmsd(model: Pose, reference: Pose) -> dict[ResidueKey, Metrics]:
    """
    Per-residue CA RMSD, i.e. the distance between each residue's CA in the model
    and in the reference after the same global CA superposition as `ca_rmsd`.
    Combining them (root mean square over residues) gives back `ca_rmsd`.

    Uses Rosetta's PerResidueRMSDMetric. Returns a mapping from residue key
    (see `eval_metrics.residue_key`) to {"ca_rmsd": Å}, for model residues
    present in the reference only. Neither input pose is moved.
    """
    mapping = residue_mapping(model, reference)
    metric = _ca_superimposed(PerResidueRMSDMetric(), model, reference, mapping)
    # The metric also returns NaN for model residues missing from the reference.
    values = metric.calculate(model)
    return {residue_key(model, i): {"ca_rmsd": values[i]} for i, _ in mapping.items()}


def _ca_superimposed(
    metric,
    model: Pose,
    reference: Pose,
    mapping: map_unsigned_long_unsigned_long | None = None,
):
    """
    Configure an RMSDMetric or PerResidueRMSDMetric for CA atoms, superimposed
    on the residues matched by `residue_mapping`.
    """
    metric.set_comparison_pose(reference)
    metric.set_rmsd_type(rmsd_atoms.rmsd_protein_bb_ca)
    metric.set_run_superimpose(True)  # the RMSD metrics don't superimpose by default
    metric.set_residue_mapping(mapping or residue_mapping(model, reference))
    metric.set_corresponding_atoms_robust(False)  # fail instead of skipping atoms
    return metric


def lddt(model: Pose, reference: Pose) -> float:
    """
    Global lDDT (0-1, higher is better) of a model against a reference, over the
    residues present in both (see `residue_mapping`).

    lDDT compares all heavy-atom distances within 15 Å in the reference with the
    same distances in the model, so unlike RMSD it needs no superposition and
    isn't dominated by rigid-body shifts of whole domains.

    Uses Rosetta's lDDT_Calculator (SWISS-MODEL defaults, considering
    chemically equivalent atoms like PHE ring flips; no stereochemistry
    penalties). Neither input pose is moved.
    """
    return lDDT_Calculator()(reference, model, residue_mapping(reference, model))


def residue_lddt(model: Pose, reference: Pose) -> dict[ResidueKey, Metrics]:
    """
    Per-residue lDDT (0-1, higher is better), computed like `lddt`.

    Returns a mapping from residue key (see `eval_metrics.residue_key`) to
    {"lddt": value}, for residues present in both structures only.
    """
    values = map_unsigned_long_double()
    lDDT_Calculator().residue_lDDT(
        reference, model, residue_mapping(reference, model), values
    )
    # Rosetta indexes the result by the reference's residues.
    return {residue_key(reference, i): {"lddt": v} for i, v in values.items()}
