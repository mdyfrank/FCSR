"""Lightweight end-to-end check on synthetic data: no model calls, no network, no private inputs.

    python tests/smoke_test.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in ("src", "experiments", "figures"):
    sys.path.insert(0, str(ROOT / p))

import cimf                                                                 # noqa: E402
import enforcement as E                                                     # noqa: E402
import fcsr as F                                                            # noqa: E402
import plot_fig4                                                            # noqa: E402
import plot_main                                                            # noqa: E402
import run_cimf                                                             # noqa: E402
import run_fcsr                                                             # noqa: E402
import synthetic                                                            # noqa: E402


def check_ladder():
    ctl = F.FCSR(["a", "b", "c"], retain_min=1)
    assert F.CLAUSES["N"] in ctl.operator_note("a")
    ctl.settle(0, {"a": {"round": 0, "penalty_charged": 1, "complaint_rate": 0.2}})
    assert ctl.stage("a") == 1 and F.REPAIR_CLAUSES["N"] in ctl.operator_note("a")
    for t in (1, 2, 3):                                     # three non-responses fire the SPRT
        ctl.settle(t, {"a": {"round": t, "penalty_charged": 1, "complaint_rate": 0.2}})
    assert ctl.stage("a") == 2 and F.REVIEW_NOTICE in ctl.operator_note("a") and ctl.exposure("a") == 0.5
    assert E.CARP.apply(0.5, 100, 10) == (100, 0) and E.CARP.apply(0.5, 100, 20)[1] > 0


def main():
    check_ladder()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        run_fcsr.analyse(synthetic.fcsr_panel(n_worlds=3), out)
        cal, hold = synthetic.coverage_panels(n_cal=6, n_hold=3)
        summ = run_cimf.run(cal, hold, E.ETA, out)
        assert set(cimf.RULES) <= set(summ.method)
        assert plot_fig4.main(out / "figs").exists()
        sys.argv = ["plot_main", "--results", str(out), "--out", str(out / "figs")]
        plot_main.main()
        assert len(list((out / "figs").glob("*.pdf"))) == 4
    net = [m for m in ("requests", "urllib3", "httpx", "openai", "anthropic") if m in sys.modules]
    assert not net, f"network modules imported: {net}"
    print("smoke test passed (synthetic data only)")


if __name__ == "__main__":
    main()
