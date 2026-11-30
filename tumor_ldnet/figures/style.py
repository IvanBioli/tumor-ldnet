"""Figure size and type for the journal page (text width 145 mm).

Figures are drawn at that width so 10 pt type stays 10 pt on the page; include
them with ``\\includegraphics`` and no rescaling. LaTeX is used for text
(``text.usetex``); set ``TUMOR_LDNET_USETEX=0`` if LaTeX is not installed.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib as mpl

LINEWIDTH_MM = 145.0
LINEWIDTH_IN = LINEWIDTH_MM / 25.4
COLOR_TRAIN = "#a8c8e8"
COLOR_TEST = "#2166ac"
C_HMC = "#1171BE"
TITLE_PT = 10
LABEL_PT = 10
TICK_PT = 9
LEGEND_PT = 9
BOX_HEIGHT_IN = 2.55
SNAPSHOT_ROW_IN = 1.18
SNAPSHOT_LEGEND_IN = 0.38


def usetex() -> bool:
    return os.environ.get("TUMOR_LDNET_USETEX", "1") != "0"


def rcparams() -> dict:
    return {
        "text.usetex": usetex(),
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "font.size": TITLE_PT,
        "axes.labelsize": LABEL_PT,
        "axes.titlesize": TITLE_PT,
        "xtick.labelsize": TICK_PT,
        "ytick.labelsize": TICK_PT,
        "legend.fontsize": LEGEND_PT,
        "axes.linewidth": 0.8,
        "savefig.bbox": None,
        "savefig.pad_inches": 0.0,
        "savefig.dpi": 600,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.transparent": False,
    }


def apply() -> None:
    mpl.use("Agg")
    mpl.rcParams.update(rcparams())


def snapshot_figsize(n_rows: int = 3) -> tuple[float, float]:
    return (LINEWIDTH_IN, SNAPSHOT_ROW_IN * n_rows + SNAPSHOT_LEGEND_IN)


def boxplot_figsize() -> tuple[float, float]:
    return (LINEWIDTH_IN, BOX_HEIGHT_IN)


def save(fig, path, tight=False, dpi=None) -> Path:
    """Save a figure (PDF by default) at the canvas size."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {
        "bbox_inches": "tight" if tight else None,
        "pad_inches": 0.0 if not tight else 0.1,
    }
    if dpi is not None:
        kwargs["dpi"] = dpi
    fig.savefig(path, **kwargs)
    print(f"  saved {path}")
    return path
