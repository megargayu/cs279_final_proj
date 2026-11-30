"""
Similarity metrics between two structures; e.g. RMSD.
"""

from pyrosetta.rosetta.core.pose import Pose
from pyrosetta.rosetta.core.scoring import rmsd_atoms
from pyrosetta.rosetta.core.simple_metrics.metrics import RMSDMetric
from pyrosetta.rosetta.std import map_unsigned_long_unsigned_long

from eval_metrics import protein_residues, residue_key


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
    metric = RMSDMetric()
    metric.set_comparison_pose(reference)
    metric.set_rmsd_type(rmsd_atoms.rmsd_protein_bb_ca)
    metric.set_run_superimpose(True)  # RMSDMetric doesn't superimpose by default
    metric.set_residue_mapping(residue_mapping(model, reference))
    metric.set_corresponding_atoms_robust(False)  # fail instead of skipping atoms
    return metric.calculate(model)
