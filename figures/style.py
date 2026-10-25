"""Shared figure style of the paper: ACM column width, DejaVu Sans, thin spines, Type 42 fonts."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                             # noqa: E402

COL_W = 3.34
INK, GRID = "#222222", "#e6e6e6"
TICK, LAB, PANEL_TITLE = 6.1, 6.6, 6.2
P4_GAP, P4_R, P4_H = .09, .04, .62
MODEL_NAMES = {"llama": "Llama 3.3", "gpt41nano": "GPT-4.1", "gemma": "Gemma 3", "mistral": "Mistral 3.2"}
ARM_COLORS = {"penalty_only": "#4A4A4A", "fcsr": "#0F5FA6", "direct": "#C07E14", "reflection": "#A583C9"}
ARM_LABELS = {"penalty_only": "Penalty Only", "fcsr": "FCSR", "direct": "Direct Instruction", "reflection": "Reflection"}
METHOD_COLORS = {"cimf": "#0F5FA6", "cimf_wo_ra": "#6E6E6E", "quantile_interp": "#C1A455",
                 "mean_shift": "#72C0C3", "nearest_endpoint": "#618542", "control_constant": "#9B7BA8"}
METHOD_LABELS = {"cimf": "CIMF", "cimf_wo_ra": "CIMF w/o RA", "quantile_interp": "Quantile interpolation",
                 "mean_shift": "Mean-shifted Control", "nearest_endpoint": "Nearest endpoint",
                 "control_constant": "Control constant"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": TICK, "axes.titlesize": 7.0, "axes.labelsize": LAB,
    "xtick.labelsize": TICK, "ytick.labelsize": TICK, "legend.fontsize": LAB,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
    "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.4, "ytick.major.size": 2.4,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600})


def style(ax, grid="y"):
    ax.tick_params(length=2.2, width=.6, pad=1.6, labelsize=TICK, colors=INK)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=.5, zorder=0)
        ax.set_axisbelow(True)
