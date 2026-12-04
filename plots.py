"""
Plots of per-residue metrics, e.g. how starting and experimental structures differ.
"""

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from error_colors import ERROR_COLORS
from eval_metrics import ResidueKey

# Blue (negative / best) -> neutral gray -> red (positive / worst); PyMOL renders
# (pymol_errors.py) use the same stops.
DIFF_CMAP = LinearSegmentedColormap.from_list("metric_diff", ERROR_COLORS)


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


# Colors of the RMSD and lDDT target boxes in figures.odp: (fill, edge).
TARGET_COLORS = {"ca_rmsd": ("#b3cac7", "#81aca6"), "lddt": ("#81aca6", "#4f7c76")}
TARGET_NAMES = {"ca_rmsd": "Cα RMSD", "lddt": "lDDT"}

# matplotlib settings shared by every figures.odp panel.
PANEL_RC = {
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


def _panel_style():
    """Context manager with figures.odp's panel style (Times New Roman, 8 pt)."""
    return plt.rc_context(PANEL_RC)


def _inches(size_cm: tuple[float, float]) -> tuple[float, float]:
    return size_cm[0] / 2.54, size_cm[1] / 2.54


def _save_panel(fig: plt.Figure, path: Path, pad: float = 0.3) -> None:
    """
    Lay out `fig` tightly and save it as `path` with .svg and 300-dpi .png suffixes.

    `pad` is the margin in font sizes. LibreOffice draws Times slightly wider than
    matplotlib measures it, so text flush with the edge (long right-aligned tick
    labels) needs a larger `pad` to avoid being clipped on the slide.
    """
    fig.tight_layout(pad=pad, w_pad=1.0)
    for suffix in (".svg", ".png"):
        fig.savefig(path.with_suffix(suffix), dpi=300, transparent=True)


def plot_target_distributions(
    data: pd.DataFrame, path: Path, size_cm: tuple[float, float] = (11.47, 3.3)
) -> None:
    """
    Histograms of the per-residue targets (Cα RMSD and lDDT) over every residue
    row of `data` (see `dataset.load_dataset`), with a dashed line at each median.

    Styled for figures.odp (Times New Roman, the target boxes' colors) and saved
    at `size_cm` (width, height) as `path` with a .svg and a 300-dpi .png suffix.
    RMSD has a log x-axis since it runs from ~0.1 to ~50 Å with most residues
    near 2 Å.
    """
    with _panel_style():
        fig, axes = plt.subplots(1, 2, figsize=_inches(size_cm))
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
        _save_panel(fig, path)
        plt.close(fig)


def plot_set_comparison(
    values: pd.DataFrame,
    path: Path,
    connect: bool,
    size_cm: tuple[float, float] = (16.97, 5.0),
) -> plt.Figure:
    """
    Mean per-protein ρ of several feature sets, one panel per target.

    `values` has one row per feature set (in plot order) and one column per target.
    With `connect`, the points are joined in order (nested sets, e.g. adding
    context); otherwise a dashed line marks the first set, for comparing the others
    with it. Saved as `path` (.svg and .png) and returned for display.
    """
    with _panel_style():
        fig, axes = plt.subplots(
            1, len(values.columns), figsize=_inches(size_cm), sharey=True
        )
        positions = np.arange(len(values))
        labels = [textwrap.fill(name, 11) for name in values.index]
        for ax, target in zip(axes, values.columns):
            fill, edge = TARGET_COLORS[target]
            column = values[target].to_numpy()
            if not connect:
                ax.axhline(column[0], color="#999999", linestyle="--", linewidth=0.6)
            ax.plot(
                positions,
                column,
                color=edge,
                linestyle="-" if connect else "none",
                linewidth=1.2,
                marker="o",
                markersize=4,
                markerfacecolor=fill,
                markeredgecolor=edge,
            )
            # A rising line runs up and to the right of each point, so connected
            # labels go to the upper left to stay clear of it.
            for x, value in zip(positions, column):
                ax.annotate(
                    f"{value:.3f}",
                    (x, value),
                    xytext=(-3, 3) if connect else (0, 4),
                    textcoords="offset points",
                    ha="right" if connect else "center",
                    va="bottom",
                    fontsize=7,
                    color="#444444",
                )
            ax.set_xticks(positions, labels, fontsize=7)
            ax.set_xlim(-0.6 if connect else -0.4, len(values) - 0.6)
            ax.set_title(TARGET_NAMES[target], fontsize=8)
            ax.grid(axis="y", alpha=0.3, linewidth=0.4)
            ax.tick_params(length=2, width=0.6)
        axes[0].margins(y=0.25)
        axes[0].set_ylabel("Mean per-protein ρ")
        _save_panel(fig, path)
    return fig


def plot_oof_scatter(
    y_true: dict[str, pd.Series],
    y_pred: dict[str, pd.Series],
    path: Path,
    size_cm: tuple[float, float] = (16.97, 6.5),
) -> plt.Figure:
    """
    True vs. out-of-fold predicted target (z within protein), one panel per target,
    with y = x dashed and the pooled R² in the corner.

    Only the points are rasterized, so the SVG stays small while text stays vector.
    Saved as `path` (.svg and .png) and returned for display.
    """
    with _panel_style():
        fig, axes = plt.subplots(1, len(y_true), figsize=_inches(size_cm))
        for ax, target in zip(axes, y_true):
            _, edge = TARGET_COLORS[target]
            true, predicted = y_true[target], y_pred[target]
            ax.scatter(
                true,
                predicted,
                s=0.6,
                alpha=0.12,
                color=edge,
                linewidths=0,
                rasterized=True,
            )
            lo = min(true.min(), predicted.min())
            hi = max(true.max(), predicted.max())
            ax.plot([lo, hi], [lo, hi], color="#333333", linestyle="--", linewidth=0.6)
            r2 = 1 - ((true - predicted) ** 2).sum() / ((true - true.mean()) ** 2).sum()
            ax.text(
                0.03,
                0.97,
                f"R² = {r2:.3f}",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=7,
            )
            ax.set_title(TARGET_NAMES[target], fontsize=8)
            ax.set_xlabel("True (z within protein)")
            ax.tick_params(length=2, width=0.6)
        axes[0].set_ylabel("Predicted (z)")
        _save_panel(fig, path)
    return fig


def _feature_bars(
    ax: plt.Axes, target: str, values: pd.Series, errors: pd.Series | None = None
) -> None:
    """Horizontal bars of per-feature values, largest at the top."""
    fill, edge = TARGET_COLORS[target]
    ax.barh(
        values.index,
        values,
        xerr=errors,
        height=0.65,
        color=fill,
        edgecolor=edge,
        linewidth=0.5,
        error_kw={"elinewidth": 0.6, "ecolor": "#555555", "capsize": 0},
    )
    ax.set_ylim(-0.6, len(values) - 0.4)
    ax.set_title(TARGET_NAMES[target], fontsize=8)
    ax.grid(axis="x", alpha=0.3, linewidth=0.4)
    ax.tick_params(axis="y", labelsize=7, length=0)
    ax.tick_params(axis="x", length=2, width=0.6)


def plot_coefficients(
    coefficients: dict[str, pd.DataFrame],
    path: Path,
    top_n: int = 15,
    size_cm: tuple[float, float] = (16.97, 7.5),
) -> plt.Figure:
    """
    The `top_n` largest elastic-net coefficients per target, mean ± SD over folds.

    `coefficients` maps each target to a frame with "mean" and "std" columns, one
    row per feature. Saved as `path` (.svg and .png) and returned for display.
    """
    with _panel_style():
        fig, axes = plt.subplots(1, len(coefficients), figsize=_inches(size_cm))
        for ax, (target, coefs) in zip(axes, coefficients.items()):
            top = coefs.loc[coefs["mean"].abs().sort_values().index[-top_n:]]
            _feature_bars(ax, target, top["mean"], top["std"])
            ax.axvline(0, color="#888888", linewidth=0.6)
            ax.set_xlabel("Coefficient (target SD per feature SD)")
        _save_panel(fig, path, pad=1.2)
    return fig


def plot_importance(
    importance: pd.DataFrame,
    path: Path,
    top_n: int = 15,
    size_cm: tuple[float, float] = (16.97, 7.5),
) -> plt.Figure:
    """
    The `top_n` features by mean |attribution| per target.

    `importance` has one row per feature and one column per target. Saved as
    `path` (.svg and .png) and returned for display.
    """
    with _panel_style():
        fig, axes = plt.subplots(1, len(importance.columns), figsize=_inches(size_cm))
        for ax, target in zip(axes, importance.columns):
            _feature_bars(ax, target, importance[target].nlargest(top_n).iloc[::-1])
            ax.set_xlabel("Mean |attribution| (target SD)")
        _save_panel(fig, path, pad=1.2)
    return fig


def plot_residue_profile(
    resnums: np.ndarray,
    true: dict[str, pd.Series],
    predicted: dict[str, pd.Series],
    marks: dict[str, int],
    path: Path,
    size_cm: tuple[float, float] = (16.97, 4.4),
) -> plt.Figure:
    """
    True and predicted target (z within protein) along one single-chain starting
    model, one row per target, with x = PDB residue number. Lines break where the
    numbering jumps (missing residues). `marks` maps a label to a residue number
    to mark with a dotted line. Saved as `path` (.svg and .png) and returned.
    """
    resnums = np.asarray(resnums)
    gap = np.flatnonzero(np.diff(resnums) != 1) + 1  # first residue after each gap

    def broken(values):  # NaN between gaps so the lines don't bridge them
        return np.insert(resnums.astype(float), gap, np.nan), np.insert(
            np.asarray(values, dtype=float), gap, np.nan
        )

    with _panel_style():
        fig, axes = plt.subplots(len(true), 1, figsize=_inches(size_cm), sharex=True)
        for ax, target in zip(axes, true):
            _, edge = TARGET_COLORS[target]
            ax.plot(*broken(true[target]), color="#888888", linewidth=0.9, label="true")
            ax.plot(*broken(predicted[target]), color=edge, linewidth=1.2, label="predicted")
            ax.axhline(0, color="#bbbbbb", linewidth=0.4)
            for x in marks.values():
                ax.axvline(x, color="#555555", linewidth=0.6, linestyle=":")
            ax.set_ylabel(f"{TARGET_NAMES[target]} (z)")
            ax.grid(axis="y", alpha=0.3, linewidth=0.4)
            ax.tick_params(length=2, width=0.6)
        for label, x in marks.items():
            axes[0].annotate(
                label,
                (x, 1),
                xycoords=("data", "axes fraction"),
                xytext=(0, 1),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
                color="#444444",
            )
        axes[0].legend(
            loc="upper left", bbox_to_anchor=(0, 1.32), ncols=2, frameon=False, fontsize=7
        )
        axes[-1].set_xlim(resnums.min() - 1, resnums.max() + 1)
        axes[-1].set_xlabel("Residue number")
        _save_panel(fig, path)
    return fig


def plot_residue_attributions(
    contributions: dict[str, pd.DataFrame],
    base: dict[str, pd.Series],
    features: pd.DataFrame,
    picks: dict[str, int],
    path: Path,
    n_shown: int = 10,
    size_cm: tuple[float, float] = (16.97, 8.4),
) -> plt.Figure:
    """
    Attribution bars for a few residues, one row per target and one column per
    residue: the `n_shown` largest |attributions| plus the rest summed, each
    labelled with the feature's (z-scored) value from `features`.

    `contributions` and `base` are `models.linear_contributions` output per
    target; `picks` maps a column title to a row label of them. Saved as `path`
    (.svg and .png) and returned.
    """
    with _panel_style():
        fig, axes = plt.subplots(
            len(contributions), len(picks), figsize=_inches(size_cm), squeeze=False
        )
        for row, target in zip(axes, contributions):
            fill, edge = TARGET_COLORS[target]
            for ax, (title, index) in zip(row, picks.items()):
                values = contributions[target].loc[index]
                shown = values.abs().nlargest(n_shown).index
                rest = values.drop(shown)
                labels = [
                    f"aa = {features.at[index, 'aa']}"
                    if f == "aa"
                    else f"{f} = {features.at[index, f]:+.2f}"
                    for f in shown
                ]
                bars = pd.Series(
                    [*values[shown], rest.sum()],
                    index=[*labels, f"{len(rest)} other features"],
                ).iloc[::-1]  # largest at the top, "other" at the bottom
                ax.barh(
                    bars.index,
                    bars,
                    height=0.65,
                    color=["#d9d9d9"] + [fill] * n_shown,
                    edgecolor=["#aaaaaa"] + [edge] * n_shown,
                    linewidth=0.5,
                )
                ax.axvline(0, color="#888888", linewidth=0.6)
                ax.set_ylim(-0.6, len(bars) - 0.4)
                z = round(base[target].loc[index] + values.sum(), 2) + 0.0  # no "-0.00"
                ax.set_title(
                    f"{TARGET_NAMES[target]}, {title}\npredicted z = {z:+.2f}",
                    fontsize=7.5,
                )
                ax.grid(axis="x", alpha=0.3, linewidth=0.4)
                ax.tick_params(axis="y", labelsize=7, length=0)
                ax.tick_params(axis="x", length=2, width=0.6)
        for ax in axes[-1]:
            ax.set_xlabel("Attribution (z)")
        _save_panel(fig, path, pad=1.2)
    return fig


def plot_structure_errors(
    images: dict[tuple[str, str], Path],
    path: Path,
    size_cm: tuple[float, float] = (16.97, 4.6),
) -> plt.Figure:
    """
    PyMOL renders (`pymol_errors.render_errors`) side by side, keyed by (target,
    source), above a colorbar of the percentile-rank gradient. All renders share
    one view, so they are cropped to the union of their non-transparent pixels.
    Saved as `path` (.svg and .png) and returned.
    """
    pictures = [plt.imread(p) for p in images.values()]
    opaque = np.any([pic[..., 3] > 0 for pic in pictures], axis=0)
    rows, cols = np.flatnonzero(opaque.any(axis=1)), np.flatnonzero(opaque.any(axis=0))
    crop = np.s_[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    with _panel_style():
        fig = plt.figure(figsize=_inches(size_cm))
        grid = fig.add_gridspec(2, len(images), height_ratios=[1, 0.05], hspace=0.25)
        for i, ((target, source), pic) in enumerate(zip(images, pictures)):
            ax = fig.add_subplot(grid[0, i])
            ax.imshow(pic[crop], interpolation="lanczos")
            ax.set_axis_off()
            ax.set_title(f"{TARGET_NAMES[target]}, {source}", fontsize=8)
        cax = fig.add_subplot(grid[1, 1:-1])
        bar = fig.colorbar(
            plt.cm.ScalarMappable(cmap=DIFF_CMAP), cax=cax, orientation="horizontal"
        )
        bar.set_ticks([0, 0.5, 1], labels=["best", "median", "worst"])
        bar.set_label("Percentile rank within protein", fontsize=7)
        bar.outline.set_linewidth(0.5)
        cax.tick_params(length=2, width=0.6, labelsize=7)
        fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.2, wspace=0.05)
        for suffix in (".svg", ".png"):
            fig.savefig(path.with_suffix(suffix), dpi=300, transparent=True)
    return fig


if __name__ == "__main__":
    from dataset import load_dataset

    # Panel for figures.odp; see also render_examples.py.
    out_dir = Path(__file__).parent / "figure_panels"
    out_dir.mkdir(exist_ok=True)
    plot_target_distributions(load_dataset(), out_dir / "target_distributions")
