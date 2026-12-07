"""One shared style and export convention for every figure."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

from .classes import RGB, NAMES
from .config import FIGURES_DIR

OKABE_ITO = ("#0072B2", "#E69F00", "#009E73", "#D55E00",
             "#CC79A7", "#56B4E9", "#F0E442", "#000000")
CLASS_CMAP = ListedColormap(RGB / 255)
CLASS_NORM = BoundaryNorm(range(10), 9)


# Report figures are drawn at the width they are printed at and included at
# \linewidth in LaTeX, so the point sizes below are the printed sizes.
FULL_WIDTH = 6.5  # full text width, 165 mm
HALF_WIDTH = 3.2  # one of two side-by-side figures, 81 mm


def report_style():
    """Print-size text: 11 pt everywhere."""
    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11,
        "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11,
        "legend.title_fontsize": 11, "figure.titlesize": 11,
    })


def width_inches(full=True):
    """A4 full-column (17 cm) or single-column (8.5 cm) width."""
    return (17 if full else 8.5) / 2.54


def apply_style():
    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11,
        "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11,
        "figure.dpi": 100, "savefig.dpi": 300, "pdf.fonttype": 42,
        "axes.prop_cycle": plt.cycler(color=OKABE_ITO),
    })


def mask_legend(fig, indices=range(9), ncol=2, **kwargs):
    """Attach the dataset colour legend to a figure."""
    handles = [Patch(facecolor=RGB[i] / 255, edgecolor="0.4", label=NAMES[i])
               for i in indices]
    return fig.legend(handles=handles, loc="lower center", ncol=ncol, **kwargs)


def save_fig(fig, name):
    """Write vector PDF and 300 dpi PNG, preserving the designed width."""
    (FIGURES_DIR / name).parent.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"{name}.{extension}", dpi=300)
    plt.close(fig)


apply_style()
