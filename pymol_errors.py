"""
Color CASP starting models in PyMOL by each residue's true or predicted error.

Colors are each residue's percentile rank within its starting model (what the
per-protein Spearman ρ scores), from blue (best) through gray (median) to red
(worst), using `error_colors.ERROR_COLORS`. "true" is the residue's error vs. the
experimental structure; "predicted" is the elastic net's out-of-fold prediction.
Both are read from `data/residue_predictions.csv`, which experiments.ipynb writes.
Residues without a row (not matched to the experimental structure) are gray.

In the PyMOL GUI, from this directory:
    run pymol_errors.py
    show_errors TR760, lddt, predicted     # target: ca_rmsd | lddt; source: true | predicted
    color_errors TR760_start, TR760, ca_rmsd, true   # recolor an already loaded object

Headless, for figures (4 PNGs in figure_panels/, spheres on the picked residues):
    pymol -cq pymol_errors.py -d 'render_errors TR760, 181+217'

Standard library only, since PyMOL's bundled Python has no PyRosetta or pandas.
"""

import csv
import inspect
import sys
from pathlib import Path

from pymol import cmd

# PyMOL's `run` sets __file__ to its own package, but the code object keeps this file's path.
PROJECT = Path(inspect.getframeinfo(inspect.currentframe()).filename).resolve().parent
sys.path.insert(0, str(PROJECT))
from casp_download import base_target  # noqa: E402  (standard library only)
from error_colors import badness_ranks, rank_color  # noqa: E402

PREDICTIONS = PROJECT / "data" / "residue_predictions.csv"
OUT_DIR = PROJECT / "figure_panels"
TARGETS = {"ca_rmsd": True, "lddt": False}  # target: higher is worse
SOURCES = ["true", "predicted"]
MISSING_COLOR = "grey50"
EXPERIMENTAL_COLOR = "grey80"


def structure_paths(id: str) -> tuple[Path, Path]:
    """The starting and experimental PDB files for a target, from any CASP round."""
    matches = sorted(PROJECT.glob(f"data/casp*/starting/{id}.pdb"))
    if not matches:
        raise FileNotFoundError(f"No starting structure for {id}")
    start = matches[0]
    experimental = start.parent.parent / "experimental"
    for name in (id, base_target(id)):
        if (experimental / f"{name}.pdb").exists():
            return start, experimental / f"{name}.pdb"
    raise FileNotFoundError(f"No experimental structure for {id}")


def apply_style() -> None:
    """Cartoon render settings shared by the figure panels."""
    cmd.hide("everything")
    cmd.show("cartoon")
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_transparency", 0)
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 0)
    cmd.set("ray_shadows", 0)
    cmd.set("ambient", 0.4)
    cmd.set("specular", 0.2)
    cmd.set("antialias", 2)
    cmd.set("ray_trace_mode", 1)  # thin black outlines, reads well when small
    cmd.set("ray_trace_gain", 0.4)


def read_predictions(id: str) -> dict[tuple[str, str], dict[str, str]]:
    """Rows of `PREDICTIONS` for one starting model, keyed by (chain, PyMOL resi)."""
    if not PREDICTIONS.exists():
        raise FileNotFoundError(f"{PREDICTIONS} is missing; run experiments.ipynb first")
    with open(PREDICTIONS, newline="") as f:
        return {
            (row["chain"].strip(), row["resnum"] + row["icode"].strip()): row
            for row in csv.DictReader(f)
            if row["target_id"] == id
        }


def _check(target: str, source: str) -> None:
    if target not in TARGETS:
        raise ValueError(f"target must be one of {list(TARGETS)}, not {target!r}")
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, not {source!r}")


def color_errors(obj: str, id: str, target: str = "lddt", source: str = "predicted") -> None:
    """Color `obj` (starting model `id`) by percentile rank of `target`'s `source` value."""
    _check(target, source)
    rows = read_predictions(id)
    if not rows:
        raise ValueError(f"No predictions for {id} in {PREDICTIONS}")
    keys = list(rows)
    values = [float(rows[k][f"{target}_{'true' if source == 'true' else 'pred'}_z"]) for k in keys]
    cmd.color(MISSING_COLOR, obj)
    for (chain, resi), rank in zip(keys, badness_ranks(values, TARGETS[target])):
        name = f"err_{int(round(rank * 1000)):04d}"  # shared names: at most 1001 colors
        cmd.set_color(name, list(rank_color(rank)))
        cmd.color(name, f"%{obj} and chain '{chain}' and resi \\{resi}")
    print(f"{obj}: {len(keys)} residues colored by {source} {target} rank (red = worst)")


def load_structures(id: str) -> tuple[str, str]:
    """Load starting and experimental models as `<id>_start` and `<id>_exp`, aligned."""
    start_path, exp_path = structure_paths(id)
    start, exp = f"{id}_start", f"{id}_exp"
    cmd.delete(f"{start} or {exp}")
    # multiplex=0: a multi-model PDB stays one object (extra models become states).
    cmd.load(str(exp_path), exp, multiplex=0)
    cmd.load(str(start_path), start, multiplex=0)
    cmd.remove(f"({start} or {exp}) and (hetatm or solvent or hydro)")
    # cycles=0: fit every aligned CA, as the dataset's RMSD does.
    cmd.align(f"{start} and name CA", f"{exp} and name CA", cycles=0)
    return start, exp


def show_errors(id: str, target: str = "lddt", source: str = "predicted") -> None:
    """Load `id`, color its starting model by error, and keep the experimental one hidden."""
    _check(target, source)
    start, exp = load_structures(id)
    cmd.hide("everything", f"{start} or {exp}")
    cmd.show("cartoon", f"{start} or {exp}")
    cmd.color(EXPERIMENTAL_COLOR, exp)
    cmd.disable(exp)
    color_errors(start, id, target, source)
    cmd.orient(start)


def render_errors(id: str, picks: str = "", size: int = 800) -> list[Path]:
    """
    Save `figure_panels/<id>_<target>_<source>.png` for both targets and sources, all
    from one view. `picks` (PyMOL resi, e.g. "181+217") are shown as Cα spheres.
    """
    start, exp = load_structures(id)
    cmd.delete(exp)
    apply_style()
    if picks:
        cmd.show("spheres", f"{start} and name CA and resi {picks}")
        cmd.set("sphere_scale", 0.9)
    cmd.orient(start)
    cmd.zoom(start, complete=1, buffer=1)
    OUT_DIR.mkdir(exist_ok=True)
    paths = []
    for target in TARGETS:
        for source in SOURCES:
            color_errors(start, id, target, source)
            path = OUT_DIR / f"{id}_{target}_{source}.png"
            cmd.png(str(path), width=int(size), height=int(size), dpi=300, ray=1)
            paths.append(path)
    print(f"wrote {len(paths)} renders to {OUT_DIR}")
    return paths


cmd.extend("color_errors", color_errors)
cmd.extend("show_errors", show_errors)
cmd.extend("render_errors", render_errors)
