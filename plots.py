"""
Plots of per-residue metrics, e.g. how starting and experimental structures differ.
"""

import matplotlib.pyplot as plt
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
