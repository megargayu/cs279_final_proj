from pathlib import Path
from random import choice

from data_loaders import CASP14
from eval_metrics import Metrics, ResidueKey, residue_metrics
from plots import create_metric_heatmap
from sim_metrics import ca_rmsd, lddt, residue_lddt, residue_rmsd

casp14 = CASP14(Path(__file__).parent / "data" / "casp14")

NON_NUMERIC_METRICS = {"aa", "layer", "dssp"}
ANGLE_METRICS = {"phi", "psi", "omega_angle"}  # degrees, periodic


def metric_differences(
    start: dict[ResidueKey, Metrics], exp: dict[ResidueKey, Metrics]
) -> dict[ResidueKey, dict[str, float]]:
    """
    Per-residue (start - experimental) differences of every numeric metric, for
    residues present in both structures. Angle differences are wrapped to
    [-180, 180) so e.g. 179° vs -179° is a 2° difference, not 358°.
    """
    diffs = {}
    for resid in start.keys() & exp.keys():
        start_metrics, exp_metrics = start[resid], exp[resid]
        diffs[resid] = {}
        for metric in start_metrics:  # keeps residue_metrics' grouping order
            if metric in NON_NUMERIC_METRICS or metric not in exp_metrics:
                continue

            diff = start_metrics[metric] - exp_metrics[metric]
            if metric in ANGLE_METRICS:
                diff = (diff + 180) % 360 - 180
            diffs[resid][metric] = diff
    return diffs


if __name__ == "__main__":
    id = choice(list(casp14.all_ids()))

    start = casp14.load_starting(id)
    exp = casp14.load_experimental(id)

    rmsd = ca_rmsd(start, exp)
    global_lddt = lddt(start, exp)
    print(f"For {id}: RMSD = {rmsd:.3f} Å, lDDT = {global_lddt:.3f}")

    differences = metric_differences(residue_metrics(start), residue_metrics(exp))
    residue_rmsds = {k: v["ca_rmsd"] for k, v in residue_rmsd(start, exp).items()}
    residue_lddts = {k: v["lddt"] for k, v in residue_lddt(start, exp).items()}

    create_metric_heatmap(
        differences,
        residue_rmsds,
        residue_lddts,
        title=f"{id}: residue metric differences "
        f"(Cα RMSD {rmsd:.2f} Å, lDDT {global_lddt:.2f})",
    )
