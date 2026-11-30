from pathlib import Path

from data_loaders import CASP14
from eval_metrics import load_pose
from sim_metrics import ca_rmsd

casp14 = CASP14(Path(__file__).parent / "data" / "casp14")


if __name__ == "__main__":
    for id in casp14.all_ids():
        start = load_pose(casp14.starting_path(id))
        exp = load_pose(casp14.experimental_path(id))

        print(f"For {id}: RMSD = {ca_rmsd(start, exp):.3f} Å")
