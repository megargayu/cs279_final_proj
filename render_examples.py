"""
Render starting models superimposed on their experimental structures, for figures.

Experimental structures are light gray and starting models orange, superimposed on
all matched Cα atoms with no outlier rejection (like `sim_metrics.ca_rmsd`).
Writes one transparent PNG per target to `figure_panels/<id>.png`, cropped to the
structure so it fills its frame in figures.odp.

Usage (headless; PyMOL's own Python has no PyRosetta, so this reads the PDB files directly):
    pymol -cq render_examples.py -- R1074v1 TR760 TR896
"""

import sys
from pathlib import Path

from PIL import Image  # bundled with PyMOL
from pymol import cmd

# PyMOL sets __file__ to its own package; argv[0] is this script.
sys.path.insert(0, str(Path(sys.argv[0]).resolve().parent))
from pymol_errors import (  # standard library + PyMOL only
    EXPERIMENTAL_COLOR,
    OUT_DIR,
    apply_style,
    structure_paths,
)

STARTING_COLOR = "orange"
SIZE_PX = 2400


def render(id: str) -> None:
    start_path, exp_path = structure_paths(id)
    cmd.reinitialize()
    cmd.load(str(exp_path), "exp")
    cmd.load(str(start_path), "start")
    cmd.remove("hetatm or solvent or hydro")
    # cycles=0: fit every aligned CA, as the dataset's RMSD does.
    rmsd = cmd.align("start and name CA", "exp and name CA", cycles=0)[0]
    print(f"{id}: PyMOL Cα RMSD {rmsd:.2f} Å")

    apply_style()
    cmd.color(EXPERIMENTAL_COLOR, "exp")
    cmd.color(STARTING_COLOR, "start")
    cmd.orient("exp or start")
    cmd.zoom("exp or start", complete=1, buffer=1)
    OUT_DIR.mkdir(exist_ok=True)
    path = OUT_DIR / f"{id}.png"
    cmd.png(str(path), width=SIZE_PX, height=SIZE_PX, dpi=300, ray=1)
    image = Image.open(path)
    image.crop(image.getchannel("A").getbbox()).save(path)


for id in sys.argv[1:]:
    render(id)
