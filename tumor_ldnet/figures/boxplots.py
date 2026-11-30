"""Accuracy boxplots: NRMSE and e_TV on log axes, Dice and CCC as 1 - value.

Panels with only positive values use a log axis spanning whole decades.
Exact zeros stay at zero (a symlog axis keeps them on the baseline). A box of
height zero (all of the central half is a perfect score) is drawn as a line
plus the individual misses, without the mean marker. Fliers are hidden.
Every figure carries the per-box median and range (``fig.box_stats``), which
feed the appendix tables.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, NullFormatter, SymmetricalLogLocator

from .style import (
    COLOR_TEST,
    COLOR_TRAIN,
    LABEL_PT,
    LEGEND_PT,
    TICK_PT,
    TITLE_PT,
    boxplot_figsize,
)

TITLE_NRMSE = r"NRMSE"
TITLE_DICE = r"$1 - \mathrm{Dice}$"
TITLE_CCC = r"$1 - \mathrm{CCC}$"
TITLE_VOLUME = r"$e_{\mathrm{TV}}$"

_MEDIAN_PROPS = dict(color="k", linewidth=0.6)
_WHISKER_PROPS = dict(color="0.35", linewidth=0.5)
_CAP_PROPS = dict(color="0.35", linewidth=0.5)
_BOX_PROPS = dict(linewidth=0.5)
_FLIER_PROPS = dict(marker="", markersize=0)
_MEAN_PROPS = dict(
    marker="D", markerfacecolor="#c0392b", markeredgecolor="#c0392b", markersize=3.2
)


def _clean(values_list):
    out = []
    for values in values_list:
        values = np.asarray(values, dtype=float).ravel()
        out.append(np.maximum(values[np.isfinite(values)], 0.0))
    return out


def _gaps(scores_list):
    return _clean([1.0 - np.asarray(s, dtype=float) for s in scores_list])


def _decade_floor(v):
    return 10.0 ** np.floor(np.log10(v))


def _decade_ceil(v):
    return 10.0 ** np.ceil(np.log10(v))


def _grid(ax, minor=True):
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.4, which="major")
    if minor:
        ax.grid(axis="y", linestyle=":", linewidth=0.4, alpha=0.3, which="minor")
    ax.set_axisbelow(True)


def finish_log_axis(ax, low, high):
    low, high = _decade_floor(low), _decade_ceil(high)
    if high <= low:
        high = low * 10.0
    ax.set_yscale("log")
    ax.set_ylim(low, high)
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=12))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=12))
    ax.yaxis.set_minor_formatter(NullFormatter())
    _grid(ax)


def _collapsed(values):
    if values.size == 0:
        return False
    q1, q3 = np.percentile(values, [25, 75])
    return float(q3) <= 0.0 and float(q1) <= 0.0


def _shown_extent(values):
    if _collapsed(values):
        misses = values[values > 0.0]
        if misses.size == 0:
            return 0.0, []
        drawn = [float(v) for v in misses]
        return max(drawn), drawn
    q1, q3 = np.percentile(values, [25, 75])
    iqr = q3 - q1
    inside = values[(values >= q1 - 1.5 * iqr) & (values <= q3 + 1.5 * iqr)]
    if inside.size == 0:
        inside = values
    mean = float(np.mean(values))
    positive = [float(v) for v in inside if v > 0.0]
    if mean > 0.0:
        positive.append(mean)
    return max(float(inside.max()), mean), positive


def _boxplot(ax, data, colors, widths):
    bp = ax.boxplot(
        data,
        showmeans=True,
        meanprops=_MEAN_PROPS,
        medianprops=_MEDIAN_PROPS,
        whiskerprops=_WHISKER_PROPS,
        capprops=_CAP_PROPS,
        boxprops=_BOX_PROPS,
        flierprops=_FLIER_PROPS,
        patch_artist=True,
        widths=widths,
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_edgecolor("0.25")
        patch.set_linewidth(0.5)
        patch.set_alpha(0.85)
    ax.set_xticks([])
    ax.tick_params(axis="x", bottom=False)
    return bp


def styled_boxplot(ax, data_list, colors):
    """Boxplot on a log axis (positive values)."""
    _boxplot(ax, data_list, colors, 0.55)
    ax.tick_params(axis="x", bottom=False, labelsize=TICK_PT)
    ax.tick_params(axis="y", which="both", labelsize=TICK_PT)
    highs, positive = [], []
    for values in _clean(data_list):
        if values.size:
            high, pos = _shown_extent(values)
            highs.append(high)
            positive.extend(pos)
    if positive:
        finish_log_axis(ax, min(positive), max(highs))
    else:
        ax.set_yscale("log")
    ax.tick_params(axis="y", which="both", right=False)
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)


def draw_residual_boxplot(ax, values_list, colors, cleaned=False):
    """Boxplot of nonnegative errors on a log axis; exact zeros remain at zero."""
    gaps = values_list if cleaned else _clean(values_list)
    plotted = [v if v.size else np.array([np.nan]) for v in gaps]
    has_zero = any(v.size and np.any(v <= 0) for v in gaps)
    bp = _boxplot(ax, plotted, colors, 0.5)
    for index, values in enumerate(gaps):
        if values.size == 0 or not _collapsed(values):
            continue
        bp["means"][index].set_visible(False)
        misses = values[values > 0.0]
        if misses.size:
            ax.scatter(
                np.full(misses.size, index + 1),
                misses,
                s=16,
                marker="o",
                facecolors=colors[index],
                edgecolors="black",
                linewidths=0.4,
                zorder=4,
            )
    highs, positive = [], []
    for values in gaps:
        if values.size:
            high, pos = _shown_extent(values)
            highs.append(high)
            positive.extend(pos)
    if has_zero:
        linthresh = (
            10.0 ** (np.floor(np.log10(min(positive))) - 1.0) if positive else 1e-3
        )
        top = _decade_ceil(max(max(highs) if highs else linthresh * 10, linthresh * 10))
        ax.set_yscale("symlog", linthresh=linthresh, linscale=0.35)
        ax.set_ylim(-0.08 * linthresh, top)
        ax.yaxis.set_major_locator(SymmetricalLogLocator(base=10, linthresh=linthresh))
        ax.yaxis.set_minor_locator(
            SymmetricalLogLocator(base=10, linthresh=linthresh, subs=np.arange(2, 10))
        )
        ax.yaxis.set_minor_formatter(NullFormatter())
        _grid(ax, minor=False)
    elif positive:
        finish_log_axis(ax, min(positive), max(highs))
    else:
        ax.set_yscale("log")
        _grid(ax)
    ax.tick_params(axis="y", which="both", right=False)
    return has_zero


def draw_complement_boxplot(ax, scores_list, colors):
    return draw_residual_boxplot(ax, _gaps(scores_list), colors, cleaned=True)


def _box_stats(title, labels, data_list):
    records = []
    for label, values in zip(labels, data_list):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        records.append(
            dict(
                panel=title,
                group=label,
                n=int(values.size),
                median=float(np.median(values)),
                min=float(values.min()),
                max=float(values.max()),
            )
        )
    return records


def write_box_stats(fig, path) -> None:
    records = getattr(fig, "box_stats", None)
    if not records:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def _draw_panel(ax, kind, data, colors):
    if kind == "complement":
        draw_complement_boxplot(ax, data, colors)
        return _gaps(data)
    if kind == "zero":
        draw_residual_boxplot(ax, data, colors)
        return data
    styled_boxplot(ax, data, colors)
    return data


def _box_axes(n, bottom=0.18, top=0.88, left=0.085, right=0.995, wspace=0.38):
    fig = plt.figure(figsize=boxplot_figsize())
    gs = fig.add_gridspec(
        1, n, left=left, right=right, bottom=bottom, top=top, wspace=wspace
    )
    return fig, [fig.add_subplot(gs[0, i]) for i in range(n)]


def _finish(fig, axes, titles, xticklabels=None):
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=TITLE_PT, pad=4)
        ax.tick_params(axis="y", which="both", labelsize=TICK_PT)
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
        if xticklabels is None:
            ax.set_xticks([])
            ax.tick_params(axis="x", bottom=False)
        else:
            ax.set_xticks(range(1, len(xticklabels) + 1))
            ax.set_xticklabels(xticklabels, fontsize=TICK_PT)
            ax.tick_params(axis="x", bottom=True, labelsize=TICK_PT, pad=2, rotation=0)
            ax.set_xlabel(r"$\sigma$", fontsize=LABEL_PT, labelpad=1)
    return fig


def draw_forward_boxplots(panels):
    """``panels``: (title, kind, train values, test values); kind 'log', 'zero' or 'complement'."""
    fig, axes = _box_axes(len(panels), bottom=0.18, top=0.84)
    colors = [COLOR_TRAIN, COLOR_TEST]
    stats, titles = [], []
    for ax, (title, kind, train, test) in zip(axes, panels):
        stats += _box_stats(
            title, ["Train", "Test"], _draw_panel(ax, kind, [train, test], colors)
        )
        titles.append(title)
    fig = _finish(fig, axes, titles)
    fig.box_stats = stats
    handles = [
        Patch(facecolor=COLOR_TRAIN, alpha=0.85, label="Train"),
        Patch(facecolor=COLOR_TEST, alpha=0.85, label="Test"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.12),
        bbox_transform=fig.transFigure,
        ncol=2,
        fontsize=LEGEND_PT,
        framealpha=0.85,
        borderaxespad=0.0,
    )
    return fig


def draw_inversion_boxplots(groups, panels):
    """``groups``: (x label, table); ``panels``: (column, color, kind, title)."""
    fig, axes = _box_axes(
        len(panels), bottom=0.24, top=0.86, left=0.09, right=0.995, wspace=0.50
    )
    labels = [lab for lab, _ in groups]
    stats, titles = [], []
    for ax, (col, color, kind, title) in zip(axes, panels):
        data = [frame[col].dropna().values for _, frame in groups]
        stats += _box_stats(
            title, labels, _draw_panel(ax, kind, data, [color] * len(data))
        )
        titles.append(title)
    fig = _finish(fig, axes, titles, xticklabels=labels)
    fig.box_stats = stats
    return fig
