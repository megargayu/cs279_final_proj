from eval_metrics import ResidueKey, Metrics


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
