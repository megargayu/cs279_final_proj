"""
Similarity metrics between two structures; e.g. RMSD.
"""

from Bio.PDB import Superimposer
from Bio.PDB.Atom import Atom
from Bio.PDB.Structure import Structure


def ca_atoms(structure: Structure) -> dict[tuple[str, tuple], Atom]:
    """
    Map (chain id, residue id) -> CA atom for the standard residues of the first model.

    Hetero residues are skipped so that e.g. calcium ions (also named "CA")
    aren't mistaken for alpha carbons.
    """
    return {
        (residue.get_parent().id, residue.id): residue["CA"]
        for residue in structure[0].get_residues()
        if residue.id[0] == " " and "CA" in residue
    }


def ca_rmsd(struct_1: Structure, struct_2: Structure) -> float:
    """
    Calculate the CA RMSD between a starting model and its experimental structure
    after optimal superposition, over the residues present in both.

    Does not reject any atoms, and does not do multiple cyles like PyMOL.
    """
    start_cas = ca_atoms(struct_1)
    exp_cas = ca_atoms(struct_2)
    common = sorted(start_cas.keys() & exp_cas.keys())

    superimposer = Superimposer()
    superimposer.set_atoms([exp_cas[k] for k in common], [start_cas[k] for k in common])
    return float(superimposer.rms)
