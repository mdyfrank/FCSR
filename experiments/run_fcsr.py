"""FCSR comparison: outcome measures for the four arms from a merchant-round panel.

    python experiments/run_fcsr.py --demo                 synthetic panel (no model calls)
    python experiments/run_fcsr.py --panel rollouts.csv   your own panel (columns in src/evaluation.py)

Writes results/fcsr_world.csv, fcsr_paired.csv and fcsr_by_round.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
import evaluation as EV                                                     # noqa: E402

BASE = "penalty_only"


def analyse(panel: pd.DataFrame, out: Path) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    world = EV.world_table(panel)
    world.to_csv(out / "fcsr_world.csv", index=False)
    arms = [a for a in world.arm.unique() if a != BASE]
    paired = pd.concat([EV.paired_difference(world, k, a, BASE) for a in arms
                        for k in ("late_f", "late_D", "sales_per_merchant")], ignore_index=True)
    paired.to_csv(out / "fcsr_paired.csv", index=False)
    act = panel[(panel.active == 1) & panel["round"].between(1, 12)]
    fab = act.groupby(["model", "arm", "seed", "round"]).f.mean().groupby(["model", "arm", "round"]).mean()
    dem = panel.groupby(["model", "arm", "seed", "round"]).demand.first().groupby(["model", "arm", "round"]).mean()
    by_round = pd.concat([fab.rename("fabrication"), dem.rename("demand")], axis=1).reset_index()
    rsa = EV.relative_sales(EV.sales_by_round(panel), reference_arm=BASE)
    by_round = by_round.merge(rsa, on=["model", "arm", "round"], how="left")
    by_round.to_csv(out / "fcsr_by_round.csv", index=False)
    return world.groupby(["model", "arm"])[["late_f", "late_D", "correction", "recovery", "relapse"]].mean()


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--demo", action="store_true", help="synthetic panel, see experiments/synthetic.py")
    g.add_argument("--panel", type=Path, help="merchant-round panel CSV")
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    a = ap.parse_args()
    if a.demo:
        import synthetic
        panel = synthetic.fcsr_panel(n_worlds=a.worlds)
        print("SYNTHETIC demonstration data; the values below are not experimental results.")
    else:
        if not a.panel.exists():
            sys.exit(f"panel not found: {a.panel}")
        panel = pd.read_csv(a.panel)
    print(analyse(panel, a.out).round(3).to_string())


if __name__ == "__main__":
    main()
