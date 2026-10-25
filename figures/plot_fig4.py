"""Fig. 4: next-action fabrication ECDFs of the four arms at matched first-sanction checkpoints.

Reads only the two CSVs next to this script, which hold the plotted ECDF step vertices and the band polygons
(plotting coordinates, not per-decision records), and writes figures/out/fig4_four_arm_ecdf.pdf.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style as st                                                          # noqa: E402
from matplotlib.lines import Line2D                                         # noqa: E402

plt = st.plt
MODELS = ["llama", "gpt41nano", "gemma", "mistral"]
CSV_ARM = {"control": "penalty_only", "fcsr": "fcsr", "direct": "direct", "reflection": "reflection"}
# arm, line style, width, z-order; Penalty Only is a thicker dashed line drawn on top
LINES = [("fcsr", "-", 1.0, 4), ("direct", "-", 1.0, 3), ("reflection", "-", 1.0, 3),
         ("penalty_only", (0, (3.2, 1.4)), 1.3, 6)]
BAND_ALPHA = .12
COLORS = {**st.ARM_COLORS, "penalty_only": "#333333"}
TICKS = ([0, .5, 1], ["0", "0.5", "1"])


def main(out: Path = HERE / "out") -> Path:
    pts = pd.read_csv(HERE / "FIG4_ECDF_PLOT_POINTS.csv")
    pol = pd.read_csv(HERE / "FIG4_ECDF_BAND_POLYGONS.csv")
    pts["arm"], pol["arm"] = pts.arm.map(CSV_ARM), pol.arm.map(CSV_ARM)
    L, PH = .34, st.P4_H
    PW = (st.COL_W - L - 3 * st.P4_GAP - st.P4_R) / 4
    TOP, H = .36, .36 + st.P4_H + .34
    mid = (L + (4 * PW + 3 * st.P4_GAP) / 2) / st.COL_W
    fy = lambda v: 1 - v / H                                                # noqa: E731
    fig = plt.figure(figsize=(st.COL_W, H))
    for c, m in enumerate(MODELS):
        ax = fig.add_axes([(L + c * (PW + st.P4_GAP)) / st.COL_W, fy(TOP + PH), PW / st.COL_W, PH / H])
        for arm, *_ in LINES:
            b = pol[(pol.model == m) & (pol.arm == arm)].sort_values("vertex_index")
            ax.fill(b.fabrication_f, b.ecdf_band_polygon_y, color=COLORS[arm], alpha=BAND_ALPHA, lw=0,
                    zorder=1)
        for arm, ls, lw, z in LINES:
            p = pts[(pts.model == m) & (pts.arm == arm)].sort_values("point_index")
            ax.plot(p.fabrication_f, p.ecdf, color=COLORS[arm],
                    ls=ls, lw=lw, zorder=z, clip_on=False, solid_joinstyle="miter", dash_joinstyle="miter",
                    dash_capstyle="butt")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks(TICKS[0])
        ax.set_xticklabels(TICKS[1])
        ax.set_yticks(TICKS[0])
        ax.set_yticklabels(TICKS[1] if c == 0 else [])
        for s in ("left", "bottom"):
            ax.spines[s].set_position(("outward", 2))
        ax.set_title(st.MODEL_NAMES[m], pad=3.0, fontsize=st.PANEL_TITLE)
        if c == 0:
            ax.set_ylabel("ECDF", labelpad=2)
        st.style(ax)
    spec = {a: (ls, lw) for a, ls, lw, _ in LINES}
    hs = [Line2D([], [], color=COLORS[a], ls=spec[a][0],
                 lw=spec[a][1], label=st.ARM_LABELS[a]) for a in ("penalty_only", "fcsr", "direct", "reflection")]
    fig.legend(handles=hs, loc="center", bbox_to_anchor=(mid, fy(.09)), ncol=4, frameon=False, handlelength=2.0,
               columnspacing=.75, handletextpad=.35, borderaxespad=0, fontsize=st.TICK)
    fig.text(mid, fy(TOP + PH + .24), "Next-action fabrication f", ha="center", va="center", fontsize=st.LAB)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "fig4_four_arm_ecdf.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(main())
