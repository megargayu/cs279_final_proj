"""
Allows you to load CASP14 structures into PyMOL and align them for visualization.

Usage: Open PyMOL and run the following command in the PyMOL command line:
    run view_pymol.py
    load_casp14 <id>
"""

from pathlib import Path

from data_loaders import CASP14

try:
    from pymol import cmd
except ImportError:
    raise ImportError("Please run this code in PyMOL!")

this_path = Path("/home/ayush/Documents/Stanford/CS 279/final_proj")
casp14 = CASP14(this_path / "data" / "casp14")


def load_casp14(id: str) -> None:
    start_path = casp14.starting_path(id)
    exp_path = casp14.experimental_path(id)

    cmd.load(str(start_path), f"{id}_start")
    cmd.load(str(exp_path), f"{id}_exp")
    cmd.align(f"{id}_start", f"{id}_exp")
    cmd.zoom(f"{id}_exp")


cmd.extend("load_casp14", load_casp14)
