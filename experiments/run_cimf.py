"""CIMF forecasts of holdout markets with unknown coverage, the five alternatives and the known-coverage variant.

    python experiments/run_cimf.py --demo                                        synthetic panels
    python experiments/run_cimf.py --calibration cal.csv --holdout hold.csv --eta 0.30 --kappa 0.30

Calibration panels hold levels r00 and r10, holdout panels levels r01..r09 (columns: src/cimf.PANEL_COLUMNS).
Writes results/cimf_estimates.csv, cimf_complaint.csv, cimf_platform.csv and cimf_summary.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
import cimf                                                                 # noqa: E402
import evaluation as EV                                                     # noqa: E402


def load(path: Path) -> pd.DataFrame:
    if not path.exists():
        sys.exit(f"panel not found: {path}")
    df = pd.read_csv(path)
    missing = [c for c in cimf.PANEL_COLUMNS if c not in df.columns]
    if missing:
        sys.exit(f"{path} lacks columns {missing}")
    return df


def run(cal: pd.DataFrame, hold: pd.DataFrame, eta: float, out: Path) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    cal = cal[cal.level.isin(["r00", "r10"])]
    est, comp, plat = cimf.forecast_markets(cal, hold[~hold.level.isin(["r00", "r10"])], eta)
    est.to_csv(out / "cimf_estimates.csv", index=False)
    comp.to_csv(out / "cimf_complaint.csv", index=False)
    plat.to_csv(out / "cimf_platform.csv", index=False)
    summ = pd.concat([EV.summarize_forecasts(comp, "W1", ("protocol", "method")),
                      EV.summarize_forecasts(plat, "err_RSA"), EV.summarize_forecasts(plat, "err_D")],
                     ignore_index=True)
    summ.to_csv(out / "cimf_summary.csv", index=False)
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="synthetic panels, see experiments/synthetic.py")
    ap.add_argument("--calibration", type=Path)
    ap.add_argument("--holdout", type=Path)
    ap.add_argument("--eta", type=float, default=0.30)
    ap.add_argument("--kappa", type=float, default=0.30)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    a = ap.parse_args()
    if a.demo:
        import synthetic
        cal, hold = synthetic.coverage_panels(eta=a.eta, kappa=a.kappa)
        print("SYNTHETIC demonstration data; the values below are not experimental results.")
    elif a.calibration and a.holdout:
        cal, hold = load(a.calibration), load(a.holdout)
    else:
        ap.error("use --demo or give both --calibration and --holdout")
    summ = run(cal, hold, a.eta, a.out)
    print(summ.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
