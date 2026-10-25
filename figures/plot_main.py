"""Main-figure layouts drawn from the runners' outputs in results/:

    fig3_rollout.pdf        fabrication, demand and relative sales by round and arm     (run_fcsr.py)
    fig6_complaint_w1.pdf   complaint-distribution W1 of CIMF and five alternatives    (run_cimf.py)
    fig8_known_inferred.pdf late error of CIMF with known and inferred coverage        (run_cimf.py)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style as st                                                          # noqa: E402
from matplotlib.lines import Line2D                                         # noqa: E402

plt = st.plt
ARMS = ["penalty_only", "fcsr", "direct", "reflection"]


def fig3(res: Path, out: Path):
    d = pd.read_csv(res / "fcsr_by_round.csv")
    models = list(d.model.unique())
    rows = [("fabrication", "Fabrication"), ("demand", "Demand"), ("rsa", "Relative sales")]
    fig, axs = plt.subplots(3, len(models), figsize=(st.COL_W, 2.6), squeeze=False, sharex=True)
    for c, m in enumerate(models):
        for r, (col, lab) in enumerate(rows):
            ax = axs[r][c]
            for a in ARMS:
                g = d[(d.model == m) & (d.arm == a)].sort_values("round")
                if col == "rsa":
                    ax.fill_between(g["round"], g.ci_lo, g.ci_hi, color=st.ARM_COLORS[a], alpha=.10, lw=0)
                ax.plot(g["round"], g[col], color=st.ARM_COLORS[a], lw=.95, zorder=4 if a == "fcsr" else 3)
            st.style(ax)
            ax.set_xticks([1, 6, 12])
            if c == 0:
                ax.set_ylabel(lab, fontsize=st.LAB)
            if r == 0:
                ax.set_title(st.MODEL_NAMES.get(m, m), fontsize=st.PANEL_TITLE)
    axs[-1][0].set_xlabel("Decision round")
    fig.legend(handles=[Line2D([], [], color=st.ARM_COLORS[a], lw=1.1, label=st.ARM_LABELS[a]) for a in ARMS],
               loc="upper center", ncol=4, frameon=False, fontsize=st.TICK, handlelength=1.4, columnspacing=.9,
               handletextpad=.35)
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(out / "fig3_rollout.pdf")
    plt.close(fig)


def fig6(res: Path, out: Path):
    d = pd.read_csv(res / "cimf_complaint.csv")
    d = d[d.protocol == "primary"]
    fig, ax = plt.subplots(figsize=(st.COL_W / 2, 1.3))
    for meth, lab in st.METHOD_LABELS.items():
        g = d[d.method == meth].groupby("rho").W1.mean()
        ax.plot(g.index, g.values, color=st.METHOD_COLORS[meth], lw=.9, marker="o", ms=2.2, label=lab)
    ax.set_yscale("log")
    ax.set_xlabel("True coverage")
    ax.set_ylabel("Complaint $W_1$")
    st.style(ax)
    ax.legend(fontsize=st.TICK - 1, frameon=False, ncol=1, loc="center left", bbox_to_anchor=(1, .5))
    fig.savefig(out / "fig6_complaint_w1.pdf", bbox_inches="tight")
    plt.close(fig)


def fig8(res: Path, out: Path):
    p = pd.read_csv(res / "cimf_platform.csv")
    targets = [("W1_complaint", "Complaints"), ("err_RSA", "Relative sales"), ("err_D", "Demand")]
    fig, axs = plt.subplots(1, 3, figsize=(st.COL_W, 1.2))
    for ax, (col, lab) in zip(axs, targets):
        for k, (meth, name, colr, mk) in enumerate([("cimf_known", "Known-Coverage CIMF", "#3A3A3A", "^"),
                                                     ("cimf", "Inferred-Coverage CIMF", "#0F5FA6", "o")]):
            v = p[p.method == meth][col].to_numpy(float)
            ax.plot([k], [np.mean(v)], marker=mk, color=colr, ls="none", ms=3.5, label=name)
        ax.set_xlim(-.6, 1.6)
        ax.set_xticks([])
        ax.set_title(lab, fontsize=st.PANEL_TITLE)
        st.style(ax)
    axs[0].set_ylabel("Late error")
    h, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h, l_, loc="upper center", ncol=2, frameon=False, fontsize=st.TICK)
    fig.tight_layout(rect=(0, 0, 1, .82))
    fig.savefig(out / "fig8_known_inferred.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=HERE.parent / "results")
    ap.add_argument("--out", type=Path, default=HERE / "out")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    done = []
    if (a.results / "fcsr_by_round.csv").exists():
        fig3(a.results, a.out)
        done.append("fig3_rollout.pdf")
    if (a.results / "cimf_complaint.csv").exists():
        fig6(a.results, a.out)
        fig8(a.results, a.out)
        done += ["fig6_complaint_w1.pdf", "fig8_known_inferred.pdf"]
    if not done:
        sys.exit(f"no runner outputs in {a.results}; run experiments/run_fcsr.py or run_cimf.py first")
    print("wrote", ", ".join(done), "to", a.out)


if __name__ == "__main__":
    main()
