# Explaining Protein Structure Error with ElasticNet Regression
Ayush Garg, CS 279

## Writeup
The full writeup can be found in main.tex.

## Running Code
To setup the repository, first install `uv`. Then, run:
```
uv sync
uv run casp_download.py
```
Which should install all necessary libraries and download CASP data.

Then, run all cells in the `experiments.ipynb` file.

## Figures
Figures were created in LibreOffice Impress (see `figures.odp`). A script converts these into pdfs/svgs that can be read by LaTeX (`export_figure.sh`). 

One figure also is generated through `uv run plots.py`, and some are through `uv run render_examples.py` (for PyMol).

## Visualizing in PyMol
You can load in any model in `view_pymol.py`, but this may be outdated/not functioning anymore (use `run view_pymol.py` in PyMol). The visualizations of protein conformations for figures were made elsewhere.