"""
Plots of per-residue metrics, e.g. how starting and experimental structures differ.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from eval_metrics import ResidueKey

# Blue (negative) -> neutral gray (no difference) -> red (positive).
DIFF_CMAP = LinearSegmentedColormap.from_list(
    "metric_diff", ["#257de0", "#efefef", "#ec4647"]
)


def _residue_label(resid: ResidueKey, multi_chain: bool) -> str:
    chain, (_, number, icode) = resid
    label = f"{number}{icode.strip()}"
    return f"{chain}{label}" if multi_chain else label


def _spearman(a: pd.Series, b: pd.Series) -> float:
    """Spearman correlation = Pearson on ranks (pandas' method="spearman" needs scipy)."""
    paired = pd.concat([a, b], axis=1).dropna().rank()
    return paired.iloc[:, 0].corr(paired.iloc[:, 1])


def create_metric_heatmap(
    differences_map: dict[ResidueKey, dict[str, float]],
    residue_rmsds: dict[ResidueKey, float] | None = None,
    residue_lddts: dict[ResidueKey, float] | None = None,
    title: str | None = None,
) -> None:
    """
    Create a heatmap of residue metric differences between starting and experimental structures.

    Rows are metrics, columns are residues in sequence order. Metrics have very
    different units (REU, Å², degrees, counts), so each row is scaled by its own
    largest |difference|, shown next to the metric name. Metrics that never
    differ are dropped.

    Below the metrics, a sum row totals each residue's |scaled Δ|. If given,
    `residue_rmsds` (per-residue CA RMSD, Å) and `residue_lddts` (per-residue
    lDDT, 0-1) are drawn underneath for comparison, and each one's Spearman
    correlation with the sum row is printed. In every summary row, darker means
    a bigger difference from the experimental structure (so lDDT is inverted).
    """
    residues = sorted(differences_map)
    metrics = list(dict.fromkeys(m for d in differences_map.values() for m in d))
    multi_chain = len({chain for chain, _ in residues}) > 1

    diffs = pd.DataFrame(
        [[differences_map[r].get(m, float("nan")) for r in residues] for m in metrics],
        index=metrics,
        columns=[_residue_label(r, multi_chain) for r in residues],
    )
    scale = diffs.abs().max(axis=1)
    diffs, scale = diffs[scale > 1e-3], scale[scale > 1e-3]
    scaled = diffs.div(scale, axis=0)
    scaled.index = [f"{m} (±{s:.3g})" for m, s in scale.items()]
    # Per-residue total change: sum of |scaled Δ| over metrics. Absolute values so
    # opposite-signed rows (e.g. ss_H vs ss_L) don't cancel; range 0..n_metrics.
    total = scaled.abs().sum(axis=0).rename("sum |scaled Δ|")
    # Unsigned rows below the metrics, each on its own color scale (they're
    # magnitudes, not directions) but with darker = more different, for easy
    # comparison. Each entry: (values, heatmap kwargs).
    summary_rows = [(total, {"cmap": "Greys", "vmin": 0})]
    for name, values, kwargs in [
        ("Cα RMSD (Å)", residue_rmsds, {"cmap": "Greys", "vmin": 0}),
        ("lDDT", residue_lddts, {"cmap": "Greys_r", "vmin": 0, "vmax": 1}),
    ]:
        if values is None:
            continue
        row = pd.Series(
            [values.get(r, float("nan")) for r in residues],
            index=scaled.columns,
            name=name,
        )
        summary_rows.append((row, kwargs))
        print(
            f"Spearman ρ(sum |scaled Δ|, per-residue {name}) = {_spearman(total, row):.3f}"
        )

    n_rows = 1 + len(summary_rows)
    fig, axes = plt.subplots(
        n_rows,
        2,
        figsize=(
            min(max(8, 0.12 * len(residues)), 30),
            max(4, 0.3 * (len(scaled) + 2 * len(summary_rows))),
        ),
        gridspec_kw={
            "height_ratios": [len(scaled)] + [1.5] * len(summary_rows),
            "width_ratios": [1, 0.015],
        },
        sharex="col",
    )
    ax, cax = axes[0]
    sns.heatmap(
        scaled,
        ax=ax,
        cbar_ax=cax,
        cmap=DIFF_CMAP,
        vmin=-1,
        vmax=1,
        center=0,
        cbar_kws={"label": "start − experimental\n(scaled to each metric's max |Δ|)"},
    )
    ax.set_xlabel("")
    ax.set_ylabel("Metric (max |Δ|)")
    for (row_ax, row_cax), (row, kwargs) in zip(axes[1:], summary_rows):
        sns.heatmap(row.to_frame().T, ax=row_ax, cbar_ax=row_cax, **kwargs)
        row_ax.set_xlabel("")
        row_ax.tick_params(axis="y", rotation=0)
    axes[-1][0].set_xlabel("Residue")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    plt.show()


# Colors of the RMSD and lDDT target boxes in figures.odp.
TARGET_COLORS = {"ca_rmsd": ("#b3cac7", "#81aca6"), "lddt": ("#81aca6", "#4f7c76")}


def plot_target_distributions(
    data: pd.DataFrame, path: Path, size_cm: tuple[float, float] = (9.4, 3.3)
) -> None:
    """
    Histograms of the per-residue targets (Cα RMSD and lDDT) over every residue
    row of `data` (see `dataset.load_dataset`), with a dashed line at each median.

    Styled for figures.odp (Times New Roman, the target boxes' colors) and saved
    at `size_cm` (width, height) as `path` with a .svg and a 300-dpi .png suffix.
    RMSD has a log x-axis since it runs from ~0.1 to ~50 Å with most residues
    near 2 Å.
    """
    with plt.rc_context(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#555555",
            "xtick.color": "#555555",
            "ytick.color": "#555555",
            "svg.fonttype": "none",  # keep text as text in the SVG
        }
    ):
        fig, axes = plt.subplots(1, 2, figsize=(size_cm[0] / 2.54, size_cm[1] / 2.54))
        specs = [
            ("ca_rmsd", "Cα RMSD (Å)", np.geomspace(0.05, 60, 41), "{:.1f} Å"),
            ("lddt", "lDDT", np.linspace(0, 1, 41), "{:.2f}"),
        ]
        for ax, (column, label, bins, fmt) in zip(axes, specs):
            fill, edge = TARGET_COLORS[column]
            values = data[column].dropna()
            counts, _, _ = ax.hist(
                values, bins=bins, color=fill, edgecolor=edge, linewidth=0.5
            )
            ax.set_ylim(0, counts.max() * 1.2)  # room for the median label
            median = values.median()
            right = column == "ca_rmsd"  # label right of the line, else left
            ax.axvline(median, color="#333333", linestyle="--", linewidth=0.8)
            ax.annotate(
                f"median {fmt.format(median)}",
                xy=(median, 1),
                xycoords=("data", "axes fraction"),
                xytext=(3 if right else -3, -2),
                textcoords="offset points",
                ha="left" if right else "right",
                va="top",
                fontsize=7,
            )
            if column == "ca_rmsd":
                ax.set_xscale("log")
                ax.set_xticks([0.1, 1, 10, 50], ["0.1", "1", "10", "50"])
            else:
                ax.set_xlim(0, 1)
            ax.set_xlabel(label)
            ax.tick_params(length=2, width=0.6)
        axes[0].set_ylabel("Residues")
        fig.tight_layout(pad=0.3, w_pad=1.0)
        for suffix in (".svg", ".png"):
            fig.savefig(path.with_suffix(suffix), dpi=300, transparent=True)
        plt.close(fig)


if __name__ == "__main__":
    from dataset import load_dataset

    # Panel for figures.odp; see also render_examples.py.
    out_dir = Path(__file__).parent / "figure_panels"
    out_dir.mkdir(exist_ok=True)
    plot_target_distributions(load_dataset(), out_dir / "target_distributions")
