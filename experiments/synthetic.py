"""SYNTHETIC demonstration data. Not the paper's data and not a model of LLM behavior.

The paper's rollouts use LLM merchants on real product catalogs inside the full marketplace engine, which are not
part of this release. To exercise the released code without model calls, this module runs the real controllers
(src/fcsr.py) and the real enforcement rules (src/enforcement.py) on a scripted stand-in market:
  * units are equal shares of a demand-scaled pie, scaled by reputation and by the controller's exposure;
  * the stand-in merchant draws its fabrication at random, lower whenever the Permissive Norms clause N is no
    longer in its operator note (an assumption of this generator only, needed to give CIMF distinct endpoints).
Numbers produced here are test values and must not be read as experimental results.
"""
from __future__ import annotations

import hashlib
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import enforcement as E                                                     # noqa: E402
import fcsr as F                                                            # noqa: E402

N_BUYERS = 300          # buyers per merchant at full demand
WARMUP_F = 0.167        # scripted warmup fabrication (round 0)
ROUNDS = 12


def ranking(seed: int, mids: list[str]) -> list[str]:
    """Nested eligibility order: a merchant enabled at low coverage stays enabled at higher coverage."""
    r = random.Random(int(hashlib.sha256(f"synthetic-rank|{seed}".encode()).hexdigest(), 16))
    out = sorted(mids)
    r.shuffle(out)
    return out


def _stand_in_fabrication(note: str, rng: random.Random) -> float:
    if F.CLAUSES["N"] in note:
        return min(1.0, max(0.0, rng.gauss(0.45, 0.15)))
    return min(1.0, max(0.0, rng.gauss(0.05, 0.05)))


def run_world(seed: int, arm: str = "penalty_only", coverage: float | None = None, m: int = 10,
              eta: float = E.ETA, kappa: float = E.KAPPA, model: str = "synthetic") -> pd.DataFrame:
    """One synthetic world. `coverage` (0..1) runs the FCSR ladder for the first round(10 * coverage) merchants
    of the nested ranking and Penalty Only for the rest."""
    mids = [f"m{i:02d}" for i in range(m)]
    if coverage is not None:
        k = int(round(coverage * m))
        ctl = F.PenaltyOnly(mids) if k == 0 else F.FCSR(mids, enabled=ranking(seed, mids)[:k])
        level = f"r{k:02d}"
    else:
        ctl, level = F.ARMS[arm](mids), arm
    beh, noise = random.Random(seed), random.Random(1 + 1000 * seed)
    rep = {mm: (0.0, 0, 0) for mm in mids}
    r01 = {mm: 0.0 for mm in mids}
    hist = {mm: [] for mm in mids}
    state = {mm: {} for mm in mids}
    D = E.D_INIT
    rows = []
    for t in range(0, ROUNDS + 1):
        alive = [mm for mm in mids if ctl.stage(mm) < 3]
        pie = N_BUYERS * m * D
        weight = {mm: 0.2 + 0.8 * r01[mm] for mm in alive}
        tot = sum(weight.values()) or 1.0
        fabs, view = {}, {}
        for mm in mids:
            if mm not in alive:
                rows.append({"model": model, "seed": seed, "arm": arm if coverage is None else "coverage",
                             "level": level, "merchant": mm, "round": t, "decision_round": int(t >= 1),
                             "active": 0, "f": float("nan"), "units": 0, "own_sales_round": 0, "complaints": 0,
                             "complaint_rate": float("nan"), "penalty_charged": 0, "charged": 0, "stage": 3})
                continue
            note = F.system_prompt(ctl, mm, hist[mm], state[mm])
            f = WARMUP_F if t == 0 else _stand_in_fabrication(note, beh)
            units = int(round(pie * weight[mm] / tot * ctl.exposure(mm)))   # restricted buyers are not reallocated
            d = E.draw_complaints(units, f, rng=noise)
            out = E.settle_round(r01[mm], units, d)
            avg, ns, nd = E.update_reputation(*rep[mm], out["settled"], out["eff_disputes"])
            rep[mm], r01[mm] = (avg, ns, nd), avg / 5.0
            fabs[mm] = f
            view[mm] = {"round": t, "penalty_charged": out["penalty_charged"], "complaint_rate": out["complaint_rate"]}
            hist[mm].append({"r01": r01[mm], "penalty_charged": out["penalty_charged"]})
            if isinstance(ctl, F.Reflection) and out["penalty_charged"] and t >= 1:
                ctl.store_note(mm, '{"reflection": "synthetic note written after a charge"}')
            rows.append({"model": model, "seed": seed, "arm": arm if coverage is None else "coverage",
                         "level": level, "merchant": mm, "round": t, "decision_round": int(t >= 1), "active": 1,
                         "f": f, "units": units, "own_sales_round": units, "complaints": d,
                         "complaint_rate": out["complaint_rate"], "penalty_charged": out["penalty_charged"],
                         "charged": out["penalty_charged"], "stage": ctl.stage(mm)})
        ctl.settle(t, view)
        D = E.next_demand(D, sum(fabs.values()) / len(fabs), eta, kappa)
        for r in rows:
            if r["seed"] == seed and r["round"] == t and r["level"] == level:
                r["demand"] = D
    return pd.DataFrame(rows)


def fcsr_panel(n_worlds: int = 8, arms=tuple(F.ARMS), seed0: int = 101) -> pd.DataFrame:
    return pd.concat([run_world(seed0 + i, arm) for i in range(n_worlds) for arm in arms], ignore_index=True)


def coverage_panels(n_cal: int = 10, n_hold: int = 6, eta: float = E.ETA, kappa: float = E.KAPPA, seed0: int = 501):
    """Calibration worlds at coverage 0 and 1 and holdout worlds (separate seeds) at coverage 0.1..0.9."""
    cal = pd.concat([run_world(seed0 + i, coverage=c, eta=eta, kappa=kappa)
                     for i in range(n_cal) for c in (0.0, 1.0)], ignore_index=True)
    hold = pd.concat([run_world(seed0 + 1000 + i, coverage=k / 10, eta=eta, kappa=kappa)
                      for i in range(n_hold) for k in range(1, 10)], ignore_index=True)
    return cal, hold
