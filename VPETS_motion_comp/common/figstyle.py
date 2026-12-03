"""Figure style shared by the analysis scripts (matches the paper's figure scripts)."""
from pathlib import Path

import matplotlib.pyplot as plt

FIGSIZE = (9, 6)
COLOR_WITHIN = "lime"      # classified as the reference configuration
COLOR_EXCEEDED = "red"     # classified as moved
SHADE_ALPHA = 0.2


def apply_style():
    plt.rcParams.update({
        "figure.figsize": FIGSIZE,
        "axes.labelsize": 24,
        "xtick.labelsize": 18,
        "ytick.labelsize": 18,
        "legend.fontsize": 20,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def save(fig, out_dir, name):
    """Write <out_dir>/<name>.png and .pdf; returns the PNG path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}")
    plt.close(fig)
    return out_dir / f"{name}.png"
