"""Shared paths, sizes, colours and helpers for the manuscript figures.

Two stages. `derive_<name>.py` reads raw runs or the analysis cache and writes one small table per
figure into `DERIVED_DIR`. `fig_<name>.py` reads only `DERIVED_DIR` and imports only numpy,
matplotlib and this module. Every path is defined here and can be overridden by an environment
variable, so the folder runs unchanged after being copied elsewhere:

    VPETS_PAPER_RAW      root of the raw data (default /Volumes/T7/VPETS_invitro)
    VPETS_PAPER_CACHE    analysis cache written by resp_gram.py / speckle_tracks.py (default ../cache)
    VPETS_PAPER_ANALYSIS folder holding the analysis scripts the derive stage imports (default ..)
    VPETS_PAPER_DERIVED  per-figure tables (default ./derived)
    VPETS_PAPER_FIGS     output figures (default ./figures)

Figures are designed at final printed size (IEEE two-column): text is 9 pt for axis labels and
panel letters, 8 pt for ticks and legends, and nothing is rescaled afterwards.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE         = os.path.dirname(os.path.abspath(__file__))
RAW_DIR      = os.environ.get("VPETS_PAPER_RAW", "/Volumes/T7/VPETS_invitro")
CACHE_DIR    = os.environ.get("VPETS_PAPER_CACHE", os.path.join(HERE, "..", "cache"))
ANALYSIS_DIR = os.environ.get("VPETS_PAPER_ANALYSIS", os.path.join(HERE, ".."))
DERIVED_DIR  = os.environ.get("VPETS_PAPER_DERIVED", os.path.join(HERE, "derived"))
FIG_DIR      = os.environ.get("VPETS_PAPER_FIGS", os.path.join(HERE, "figures"))

SINGLE_W_IN  = 3.5              # in, single-column width
DOUBLE_W_IN  = 7.16             # in, double-column width
LABEL_PT     = 9                # pt, axis labels and panel letters
TICK_PT      = 8                # pt, tick labels and legends
LINE_PT      = 1.0              # pt, data lines
MARKER_PT    = 4.0              # pt, largest marker
PNG_DPI      = 600

C_VPETS      = "#0072B2"        # Okabe-Ito blue
C_EDGE       = "#E69F00"        # Okabe-Ito orange
C_SPECKLE    = "#009E73"        # Okabe-Ito green
C_ARM        = "#222222"        # logged arm motion
C_THRESH     = "#555555"        # thresholds, dashed
C_THRESH_2   = "#AAAAAA"        # secondary threshold (slip pulses excluded), lighter
C_DOTS       = "#9A9A9A"        # individual pulses, faint and rasterized
SEQ_COLORS   = ("#440154", "#3B528B", "#21908C", "#5DC863", "#D8B100")   # sequential set, 5 levels

DIST_LABEL   = "Euclidean distance / reference energy"   # Eq. 1 as a fraction of the reference signal's energy

# The arm's logged array frame has its lateral axes reversed relative to the element table
# (`channels/xyz_m`): a 180 degree turn about z, traced to the stated +x direction of the session
# calibration. Every derive script applies this ONE correction to logged positions and to logged
# rotation vectors, so figures are in the element-table frame.
LOGGED_TO_ELEMENT_SIGN = (-1.0, -1.0, 1.0)   # multiplies logged (x, y, z) and rotation-vector components


def apply() -> None:
    """Set the matplotlib defaults shared by every figure."""
    plt.rcParams.update({
        "font.size": TICK_PT, "axes.labelsize": LABEL_PT, "axes.titlesize": LABEL_PT,
        "xtick.labelsize": TICK_PT, "ytick.labelsize": TICK_PT, "legend.fontsize": TICK_PT,
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans", "pdf.fonttype": 42, "ps.fonttype": 42,
        "lines.linewidth": LINE_PT, "lines.markersize": MARKER_PT, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "legend.frameon": False, "legend.handlelength": 1.6, "legend.borderaxespad": 0.3,
        "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": PNG_DPI, "figure.dpi": 150,
    })


def panel_label(ax: plt.Axes, letter: str, inside: bool = False) -> None:
    """Write a bold panel letter such as "(a)" at the top-left of an axes.

    :param ax: the panel.
    :param letter: text, e.g. "(a)".
    :param inside: True puts it inside the axes, False just above the top-left corner.
    """
    if inside:
        ax.text(0.02, 0.97, letter, transform=ax.transAxes, fontsize=LABEL_PT, fontweight="bold", va="top", ha="left")
    else:
        ax.text(0.0, 1.03, letter, transform=ax.transAxes, fontsize=LABEL_PT, fontweight="bold", va="bottom", ha="left")


def to_element_frame(xyz):
    """Logged array-frame vectors (position or rotation vector) expressed in the element-table frame.

    :param xyz: array of shape (..., 3).
    :returns: the same array with the lateral components negated (`LOGGED_TO_ELEMENT_SIGN`).
    """
    import numpy as np
    return np.asarray(xyz, float) * np.asarray(LOGGED_TO_ELEMENT_SIGN)


def derived(name: str) -> str:
    """Path of a table in the derived folder."""
    os.makedirs(DERIVED_DIR, exist_ok=True)
    return os.path.join(DERIVED_DIR, name)


def save(fig: plt.Figure, name: str) -> None:
    """Write `<name>.png` (600 dpi) and `<name>.pdf` into the figure folder.

    :param fig: the figure, already at final size.
    :param name: file stem without extension.
    """
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, name + ".png"), dpi=PNG_DPI)
    fig.savefig(os.path.join(FIG_DIR, name + ".pdf"), dpi=PNG_DPI)
    plt.close(fig)
