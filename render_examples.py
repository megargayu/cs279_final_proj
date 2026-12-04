"""
Render starting models superimposed on their experimental structures, for figures.

Experimental structures are light gray and starting models orange, superimposed on
all matched Cα atoms with no outlier rejection (like `sim_metrics.ca_rmsd`).
Writes one transparent PNG per target to `figure_panels/<id>.png`.

Usage (headless; PyMOL's own Python has no PyRosetta, so this reads the PDB files directly):
    pymol -cq render_examples.py -- R1074v1 R1033 TR896
"""

import sys
from pathlib import Path

from pymol import cmd

# PyMOL sets __file__ to its own package; argv[0] is this script.
this_path = Path(sys.argv[0]).resolve().parent
sys.path.insert(0, str(this_path))
from casp_download import base_target  # standard library only, so PyMOL can import it

out_dir = this_path / "figure_panels"

EXPERIMENTAL_COLOR = "grey80"
STARTING_COLOR = "orange"
SIZE_PX = 1200


def structure_paths(id: str) -> tuple[Path, Path]:
    """The starting and experimental PDB files for a target, from any CASP round."""
    matches = sorted(this_path.glob(f"data/casp*/starting/{id}.pdb"))
    if not matches:
        raise FileNotFoundError(f"No starting structure for {id}")
    start = matches[0]
    experimental = start.parent.parent / "experimental"
    for name in (id, base_target(id)):
        if (experimental / f"{name}.pdb").exists():
            return start, experimental / f"{name}.pdb"
    raise FileNotFoundError(f"No experimental structure for {id}")


def render(id: str) -> None:
    start_path, exp_path = structure_paths(id)
    cmd.reinitialize()
    cmd.load(str(exp_path), "exp")
    cmd.load(str(start_path), "start")
    cmd.remove("hetatm or solvent or hydro")
    # cycles=0: fit every aligned CA, as the dataset's RMSD does.
    rmsd = cmd.align("start and name CA", "exp and name CA", cycles=0)[0]
    print(f"{id}: PyMOL Cα RMSD {rmsd:.2f} Å")

    cmd.hide("everything")
    cmd.show("cartoon")
    cmd.color(EXPERIMENTAL_COLOR, "exp")
    cmd.color(STARTING_COLOR, "start")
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
    cmd.orient("exp or start")
    cmd.zoom("exp or start", complete=1, buffer=1)
    out_dir.mkdir(exist_ok=True)
    cmd.png(str(out_dir / f"{id}.png"), width=SIZE_PX, height=SIZE_PX, dpi=300, ray=1)


for id in sys.argv[1:]:
    render(id)
