"""
The error gradient shared by PyMOL renders (`pymol_errors.py`) and matplotlib panels
(`plots.py`): blue (best) -> neutral gray (median) -> red (worst).

Standard library only, since PyMOL's bundled Python has no pandas or matplotlib.
"""

ERROR_COLORS = ["#257de0", "#efefef", "#ec4647"]


def _rgb(hex_color: str) -> tuple[float, float, float]:
    return tuple(int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5))


def rank_color(t: float) -> tuple[float, float, float]:
    """RGB (0-1) at `t` in [0, 1], linear between evenly spaced stops like
    matplotlib's `LinearSegmentedColormap.from_list(ERROR_COLORS)`."""
    t = min(max(t, 0.0), 1.0) * (len(ERROR_COLORS) - 1)
    i = min(int(t), len(ERROR_COLORS) - 2)
    lo, hi = _rgb(ERROR_COLORS[i]), _rgb(ERROR_COLORS[i + 1])
    return tuple(a + (b - a) * (t - i) for a, b in zip(lo, hi))


def badness_ranks(values: list[float], higher_is_worse: bool) -> list[float]:
    """
    Percentile of each value within `values`, in [0, 1] with 1 = worst (ties averaged).

    Higher is worse for Cα RMSD, lower is worse for lDDT.
    """
    if len(values) < 2:
        return [0.5] * len(values)
    order = sorted(range(len(values)), key=lambda i: values[i] * (1 if higher_is_worse else -1))
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        for k in range(start, end + 1):
            ranks[order[k]] = (start + end) / 2 / (len(values) - 1)
        start = end + 1
    return ranks
