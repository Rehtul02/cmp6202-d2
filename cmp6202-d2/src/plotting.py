"""Shared matplotlib styling: recessive grid, thin marks, consistent palette."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import FIG, GRID, TEXT  # noqa: E402


def style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT,
        "xtick.color": "#666666", "ytick.color": "#666666",
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2, "legend.frameon": False,
    })


def save(fig, name):
    path = FIG / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path
