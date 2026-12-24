"""One plotting style for all notebooks."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED = "#191919", "#666666"
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])


def use_style():
    plt.rcParams.update({
        "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED, "text.color": INK,
        "axes.titlecolor": INK, "axes.titlelocation": "left",
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.6,
        "axes.axisbelow": True, "legend.frameon": False,
    })


def polar_axes(ax, max_colat=40):
    """Magnetic pole at the centre, midnight at the bottom, dawn on the right."""
    ax.set_theta_zero_location("S")
    ax.set_theta_direction(1)
    ax.set_xticks(np.arange(0, 2 * np.pi, np.pi / 2), ["0 MLT", "6 MLT", "12 MLT", "18 MLT"])
    ticks = np.arange(10, max_colat + 1, 10)
    ax.set_ylim(0, max_colat)
    ax.set_yticks(ticks, [f"{90 - t}°" for t in ticks])
    return ax


def flux_map(ax, table, lat_edges, mlt_edges, **kwargs):
    """Draw a (latitude x MLT) table on polar axes."""
    ax.grid(False)
    mesh = ax.pcolormesh(np.asarray(mlt_edges) * 2 * np.pi / 24, 90 - np.asarray(lat_edges), table,
                         cmap=kwargs.pop("cmap", SEQUENTIAL), **kwargs)
    polar_axes(ax, 90 - min(lat_edges))
    return mesh
