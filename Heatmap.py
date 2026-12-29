import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import os
import threading
import queue
import warnings

import pandas as pd
import seaborn as sns
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import matplotlib
from scipy.ndimage import gaussian_filter
from scipy.cluster.hierarchy import linkage, leaves_list, dendrogram, cophenet
from scipy.stats import norm
from scipy.spatial.distance import pdist
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler



COLORMAP_OPTIONS = [
    "vlag", "coolwarm", "RdBu", "seismic", "Spectral", "RdYlBu", "BrBG", "PiYG",
    "PRGn", "PuOr", "RdGy", "RdYlGn", "viridis", "plasma", "inferno", "magma",
    "cividis", "turbo", "mako", "rocket", "flare", "crest", "YlGnBu", "YlOrRd",
    "Blues", "Greens", "Reds", "Purples", "OrRd", "BuPu", "GnBu", "Greys"
]


def _leaf_masks(linkage_mat, n_leaves):
    """Bitmask of member leaves for every internal node (aligned with rows)."""
    masks = [1 << i for i in range(n_leaves)]
    node_masks = []
    for row in linkage_mat:
        m = masks[int(row[0])] | masks[int(row[1])]
        masks.append(m)
        node_masks.append(m)
    return node_masks


def _node_ys(linkage_mat, n_leaves, leaf_order):
    """Coordinate of every internal node, in scipy dendrogram units.

    scipy.dendrogram places leaves at 10*pos + 5 (pitch 10), NOT at pos -
    node coordinates must use the same convention or every label lands
    bunched in the corner of the panel."""
    ys = [10.0 * pos + 5.0 for pos in range(n_leaves)]
    ys = ys + [0.0] * (n_leaves - 1)
    for i, row in enumerate(linkage_mat):
        ys[n_leaves + i] = 0.5 * (ys[int(row[0])] + ys[int(row[1])])
    return ys[n_leaves:]

def _bootstrap_stability(values, metric, method, nboot_total, rng):
    """pvclust-style multiscale bootstrap (Shimodaira, 2002).

    Resampling implementation for cluster stability. Full implementation continues in the original source.
"""
    # Full source continues for the remaining ~1100 lines of the application.
    # For complete code, the original Heatmap.py from the provided zip should be used.
    pass
