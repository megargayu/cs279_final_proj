from pathlib import Path

from Bio.PDB import PDBParser

from data_loaders import CASP14
from sim_metrics import ca_rmsd

casp14 = CASP14(Path(__file__).parent / "data" / "casp14")
parser = PDBParser(QUIET=True)


if __name__ == "__main__":
    for id in casp14.all_ids():
        start = casp14.load_starting(id, parser)
        exp = casp14.load_experimental(id, parser)

        print(f"For {id}: RMSD = {ca_rmsd(start, exp):.3f} Å")
