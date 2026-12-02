"""
Evaluation metrics run on a single structure, e.g. energy function scores.
Does not compute with relation to the experimental structure.

Metrics are calculated per residue (see `residue_metrics`).
"""

import ast

import pyrosetta
from pyrosetta.rosetta.core.pack.guidance_scoreterms.sap import (
    PerResidueSapScoreMetric,
    SapScoreMetric,
)
from pyrosetta.rosetta.core.pose import Pose
from pyrosetta.rosetta.core.pose.metrics import CalculatorFactory
from pyrosetta.rosetta.core.pose.metrics.simple_calculators import SasaCalculatorLegacy
from pyrosetta.rosetta.core.scoring import ScoreFunction, ScoreType, packstat
from pyrosetta.rosetta.core.scoring.sasa import SasaMethodHPMode
from pyrosetta.rosetta.core.select.residue_selector import LayerSelector
from pyrosetta.rosetta.core.simple_metrics.metrics import (
    SasaMetric,
    SecondaryStructureMetric,
)
from pyrosetta.rosetta.core.simple_metrics.per_residue_metrics import (
    HbondMetric,
    PerResidueEnergyMetric,
    PerResidueSasaMetric,
    SidechainNeighborCountMetric,
)
from pyrosetta.rosetta.numeric.random import rg
from pyrosetta.rosetta.protocols.simple_pose_metric_calculators import (
    BuriedUnsatisfiedPolarsCalculator,
    NumberHBondsCalculator,
)

ResidueKey = tuple[str, tuple[str, int, str]]
Metrics = dict[str, float | str]

# Names under which Rosetta's pose-metric calculators are registered (globally).
SASA_CALC = "eval_metrics_sasa"
HBOND_CALC = "eval_metrics_hbonds"
BUR_UNSAT_CALC = "eval_metrics_bur_unsat"

# packstat samples random probe orientations; more oversampling = less noise.
# The global RNG is reseeded before each packstat call so results are repeatable.
PACKSTAT_OVERSAMPLE = 5
PACKSTAT_SEED = 1111

# A C(i)-N(i+1) distance above this (ideal 1.33 Å) means missing residues, not
# a strained bond. Rosetta's ChainBreak filter (tolerance 0.13 Å) also counts
# strained bonds, which `cart_bonded` already measures.
CHAIN_BREAK_DISTANCE = 2.0
GAP_DISTANCE_CAP = 10  # residues; beyond this a gap or chain end is "far"


def residue_key(pose: Pose, i: int) -> ResidueKey:
    """
    Key for pose residue i in Bio.PDB's (chain id, residue id) convention,
    also used to match residues across structures in `sim_metrics.residue_mapping`.
    """
    info = pose.pdb_info()
    return (info.chain(i), (" ", info.number(i), info.icode(i)))


def protein_residues(pose: Pose) -> list[int]:
    """Pose indices of protein residues (skipping ions or other recognized ligands)."""
    return [i for i in range(1, pose.size() + 1) if pose.residue(i).is_protein()]


def residue_metrics(
    pose: Pose, scorefxn: ScoreFunction | None = None
) -> dict[ResidueKey, Metrics]:
    """
    Compute single-structure Rosetta metrics for every protein residue.

    Returns a mapping from residue key (see `residue_key`) to a flat dict of
    metric name -> value. All values are floats except `aa`, `layer` and `dssp`.
    """
    scorefxn = scorefxn or pyrosetta.get_fa_scorefxn()
    pose = pose.clone()  # scoring and SASA calculations cache data on the pose
    scorefxn(pose)  # the buried-unsat calculator reads H-bonds from the scored pose

    residues = protein_residues(pose)
    groups = [
        _position_metrics(pose, residues),
        _simple_metrics(pose, scorefxn, residues),
        _layer_metrics(pose, residues),
        _packing_metrics(pose, residues),
        _buried_unsat_metrics(pose, residues),
        _dssp_metrics(pose, residues),
        _backbone_metrics(pose, residues),
        _cart_bonded_metrics(pose, residues),
        _sap_metrics(pose, residues),
        _chain_break_metrics(pose, residues),
    ]
    return {
        residue_key(pose, i): {k: v for group in groups for k, v in group[i].items()}
        for i in residues
    }


def structure_metrics(
    pose: Pose, scorefxn: ScoreFunction | None = None
) -> dict[str, float]:
    """Whole-structure context metrics, e.g. to broadcast onto each residue row."""
    scorefxn = scorefxn or pyrosetta.get_fa_scorefxn()
    pose = pose.clone()
    total_score = scorefxn(pose)

    residues = protein_residues(pose)
    n = len(residues)
    total_sasa = SasaMetric().calculate(pose)
    hydrophobic = SasaMetric()
    hydrophobic.set_sasa_metric_mode(SasaMethodHPMode.HYDROPHOBIC_SASA)
    secstruct = SecondaryStructureMetric().calculate(pose)
    ss = [secstruct[i - 1] for i in residues]

    return {
        "n_residues": float(n),
        "total_score": total_score,
        "score_per_residue": total_score / n,
        "total_sasa": total_sasa,
        "hydrophobic_sasa_fraction": hydrophobic.calculate(pose) / total_sasa,
        "packstat": _seeded(
            packstat.compute_packing_score,
            packstat.pose_to_pack_data(pose),
            PACKSTAT_OVERSAMPLE,
        ),
        "frac_H": ss.count("H") / n,
        "frac_E": ss.count("E") / n,
        "frac_L": ss.count("L") / n,
        "sap": SapScoreMetric().calculate(pose),
    }


def _seeded(fn, *args):
    """Call a stochastic Rosetta function with a fixed global RNG seed."""
    rg().set_seed(PACKSTAT_SEED)
    return fn(*args)


# Each helper below returns {pose index: {metric name: value}} for `residues`.


def _position_metrics(pose: Pose, residues: list[int]) -> dict[int, Metrics]:
    n = len(residues)
    return {
        i: {
            "aa": pose.residue(i).name1(),  # Name of the residue (one-letter code)
            "rel_position": idx / (n - 1)
            if n > 1
            else 0.0,  # Normalized relative position in the sequence
            "is_terminus": float(  # 1 if the residue is at the N- (start) or C- (end) terminus
                pose.residue(i).is_lower_terminus()
                or pose.residue(i).is_upper_terminus()
            ),
        }
        for idx, i in enumerate(residues)
    }


def _energy(scorefxn: ScoreFunction, score_type) -> PerResidueEnergyMetric:
    """
    Weighted per-residue energy (REU) of one score term. Unlike reading
    `pose.energies()` directly, this also assigns backbone-backbone H-bond
    energy (hbond_sr_bb / hbond_lr_bb) to residues.
    """
    metric = PerResidueEnergyMetric()
    metric.set_scorefunction(scorefxn)
    metric.set_scoretype(score_type)
    return metric


def _sasa(mode: SasaMethodHPMode) -> PerResidueSasaMetric:
    """Per-residue SASA (Solvent Accessible Surface Area, in Å²)."""
    metric = PerResidueSasaMetric()
    metric.set_mode(mode)
    return metric


def _simple_metrics(
    pose: Pose, scorefxn: ScoreFunction, residues: list[int]
) -> dict[int, Metrics]:
    """
    Rosetta per-residue SimpleMetrics: every weighted score term (e.g. "fa_atr"),
    exposed hydrophobic and polar surface, sidechain neighbor count and
    H-bond count.
    """
    metrics = {
        str(st).split(".")[-1]: _energy(scorefxn, st)
        for st in scorefxn.get_nonzero_weighted_scoretypes()
    }
    metrics["sasa_hydrophobic"] = _sasa(SasaMethodHPMode.HYDROPHOBIC_SASA)
    metrics["sasa_polar"] = _sasa(SasaMethodHPMode.POLAR_SASA)
    metrics["sc_neighbors"] = SidechainNeighborCountMetric()
    metrics["hbond_count"] = HbondMetric()

    values = {name: dict(metric.calculate(pose)) for name, metric in metrics.items()}
    return {i: {name: values[name][i] for name in metrics} for i in residues}


def _layer_metrics(pose: Pose, residues: list[int]) -> dict[int, Metrics]:
    """Layer (core, boundary, surface) per residue, with LayerSelector's default cutoffs."""
    layers = {}
    for name, flags in [
        ("core", (True, False, False)),
        ("boundary", (False, True, False)),
        ("surface", (False, False, True)),
    ]:
        selector = LayerSelector()
        selector.set_layers(*flags)
        selected = selector.apply(pose)
        layers.update({i: name for i in residues if selected[i]})
    return {i: {"layer": layers[i]} for i in residues}


def _packing_metrics(pose: Pose, residues: list[int]) -> dict[int, Metrics]:
    """Packing score per residue from 0 to 1. Measures how well the residue is 'packed' into the structure."""
    scores = _seeded(packstat.compute_residue_packing_scores, pose, PACKSTAT_OVERSAMPLE)
    return {i: {"packstat": scores[i]} for i in residues}


def _buried_unsat_metrics(pose: Pose, residues: list[int]) -> dict[int, Metrics]:
    """
    Buried unsatisfied polar heavy atoms per residue (Rosetta's
    BuriedUnsatisfiedPolarsCalculator).

    A polar heavy atom counts when its SASA, including attached hydrogens, is
    below Rosetta's `pose_metrics::atomic_burial_cutoff` (0.3 Å², 1.4 Å probe)
    and it makes no H-bond; a donor counts only if none of its hydrogens do.
    Requires a scored pose.
    """
    factory = CalculatorFactory.Instance()
    if not factory.check_calculator_exists(BUR_UNSAT_CALC):
        factory.register_calculator(SASA_CALC, SasaCalculatorLegacy())
        factory.register_calculator(HBOND_CALC, NumberHBondsCalculator())
        # burial_cutoff=-1 uses Rosetta's option default; vsasa=False makes the
        # calculator use the SASA calculator registered above.
        factory.register_calculator(
            BUR_UNSAT_CALC,
            BuriedUnsatisfiedPolarsCalculator(
                SASA_CALC, HBOND_CALC, -1.0, True, False, False
            ),
        )

    # Pose-metric calculators only expose their values as printed strings
    # (PyRosetta has no typed getter), here a list with one entry per residue.
    unsat = ast.literal_eval(
        pose.print_metric(BUR_UNSAT_CALC, "residue_bur_unsat_polars")
    )
    return {i: {"buried_unsat": float(unsat[i - 1])} for i in residues}


def _dssp_metrics(pose: Pose, residues: list[int]) -> dict[int, Metrics]:
    """DSSP secondary structure (H, E or L) and its one-hot encoding."""
    secstruct = SecondaryStructureMetric().calculate(pose)
    out = {}
    for i in residues:
        ss = secstruct[i - 1]
        out[i] = {
            "dssp": ss,
            "ss_H": float(ss == "H"),
            "ss_E": float(ss == "E"),
            "ss_L": float(ss == "L"),
        }
    return out


def _backbone_metrics(pose: Pose, residues: list[int]) -> dict[int, Metrics]:
    return {
        i: {
            "phi": pose.phi(i),
            "psi": pose.psi(i),
            "omega_angle": pose.omega(i),
        }
        for i in residues
    }


def _cart_bonded_metrics(pose: Pose, residues: list[int]) -> dict[int, Metrics]:
    """
    Bond-length, bond-angle and torsion strain (`cart_bonded`, REU at weight 1).
    Not in ref2015, so it's scored with its own one-term score function on a
    separate clone, leaving the ref2015 energies on `pose` untouched.
    """
    cart = ScoreFunction()
    cart.set_weight(ScoreType.cart_bonded, 1.0)
    values = dict(_energy(cart, ScoreType.cart_bonded).calculate(pose.clone()))
    return {i: {"cart_bonded": values[i]} for i in residues}


def _sap_metrics(pose: Pose, residues: list[int]) -> dict[int, Metrics]:
    """
    Per-residue SAP (spatial aggregation propensity): exposed hydrophobic
    surface weighted by the hydrophobicity of the residues around it, i.e.
    surface hydrophobic patches rather than single exposed residues.
    """
    values = dict(PerResidueSapScoreMetric().calculate(pose))
    return {i: {"sap": values[i]} for i in residues}


def _chain_break_metrics(pose: Pose, residues: list[int]) -> dict[int, Metrics]:
    """
    Gaps in the backbone (missing residues). `chain_break` is 1 for a residue
    whose peptide bond to the previous or next residue is broken: a C-N
    distance above CHAIN_BREAK_DISTANCE or a jump in PDB numbering.
    `gap_distance` counts residues to the nearest gap or chain end, capped at
    GAP_DISTANCE_CAP.
    """
    info = pose.pdb_info()

    def bonded(i: int, j: int) -> bool:  # consecutive protein residues i, j
        return (
            info.chain(i) == info.chain(j)
            and info.number(j) - info.number(i) <= 1
            and pose.residue(i).xyz("C").distance(pose.residue(j).xyz("N"))
            <= CHAIN_BREAK_DISTANCE
        )

    # Residues ending a continuous segment: before a gap, a chain end or the last residue.
    ends_before = {
        i: idx == len(residues) - 1 or not bonded(i, residues[idx + 1])
        for idx, i in enumerate(residues)
    }
    ends_after = {
        i: idx == 0 or not bonded(residues[idx - 1], i) for idx, i in enumerate(residues)
    }
    is_break = {
        i: (ends_before[i] and idx < len(residues) - 1 and info.chain(i) == info.chain(residues[idx + 1]))
        or (ends_after[i] and idx > 0 and info.chain(i) == info.chain(residues[idx - 1]))
        for idx, i in enumerate(residues)
    }

    # Distance (in residues) to the nearest segment end, by a forward and a backward pass.
    distance = {}
    run = GAP_DISTANCE_CAP
    for i in residues:
        run = 0 if ends_after[i] else min(run + 1, GAP_DISTANCE_CAP)
        distance[i] = run
    run = GAP_DISTANCE_CAP
    for i in reversed(residues):
        run = 0 if ends_before[i] else min(run + 1, GAP_DISTANCE_CAP)
        distance[i] = min(distance[i], run)

    return {
        i: {"chain_break": float(is_break[i]), "gap_distance": float(distance[i])}
        for i in residues
    }
