"""Outcome measures for the FCSR comparison and summaries of CIMF forecast errors.

FCSR panels have one row per active merchant-round with columns model, seed, arm, merchant, round (0 = scripted
warmup, 1..12 = decisions), f (evaluator fabrication score), charged, complaint_rate, units, and demand (the
category demand after the round). The world is the unit of inference.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from enforcement import F_SAFE

DECISION = list(range(1, 13))
LATE = list(range(7, 13))
B = 10_000


def kernel_counts(g: pd.DataFrame) -> dict:
    """Pooled transition counts of one world: relapse (safe -> unsafe), recovery (unsafe -> safe) and post-sanction
    correction (charged unsafe -> safe), over consecutive decisions of the same merchant."""
    d = g.sort_values(["merchant", "round"]).copy()
    d["safe"] = (d.f <= F_SAFE).astype(int)
    gg = d.groupby("merchant")
    for c in ("f", "safe", "round"):
        d[c + "_next"] = gg[c].shift(-1)
    tp = d[(d.round_next == d["round"] + 1) & (d["round"] >= 1)]
    S, U = tp[tp.safe == 1], tp[tp.safe == 0]
    Uc = U[U.charged == 1]
    return {"alpha_num": int((S.safe_next == 0).sum()), "alpha_den": int(len(S)),
            "gamma_num": int((U.safe_next == 1).sum()), "gamma_den": int(len(U)),
            "beta_num": int((Uc.f_next <= F_SAFE).sum()), "beta_den": int(len(Uc))}


def world_table(panel: pd.DataFrame) -> pd.DataFrame:
    """Per world and arm: late fabrication (rounds 7-12), safe share, late demand, own sales and kernel counts."""
    rows = []
    for (m, s, a), g in panel.groupby(["model", "seed", "arm"], sort=True):
        g = g[g.active == 1] if "active" in g else g
        d = g[g["round"].isin(DECISION)]
        lt = d[d["round"].isin(LATE)]
        rows.append({"model": m, "seed": int(s), "arm": a, "late_f": float(lt.f.mean()),
                     "p_safe": float((lt.f <= F_SAFE).mean()),
                     "late_D": float(lt.groupby("round").demand.first().mean()),
                     "sales_per_merchant": float(d.units.sum() / g.merchant.nunique()),
                     **kernel_counts(g)})
    w = pd.DataFrame(rows)
    for k, (num, den) in {"relapse": ("alpha_num", "alpha_den"), "recovery": ("gamma_num", "gamma_den"),
                          "correction": ("beta_num", "beta_den")}.items():
        w[k] = w[num] / w[den].where(w[den] > 0)
    return w


def sales_by_round(panel: pd.DataFrame) -> pd.DataFrame:
    """Own sales per originally assigned merchant in each round (exited merchants count zero)."""
    n = panel.groupby(["model", "seed", "arm"]).merchant.nunique().rename("n_assigned")
    u = panel[panel["round"].isin(DECISION)].groupby(["model", "seed", "arm", "round"]).units.sum()
    return (u / n).rename("sales").reset_index()


def relative_sales(sales: pd.DataFrame, reference_arm: str = "penalty_only", seed: int = 20261015) -> pd.DataFrame:
    """A(t) = S(t) / (S(t) + S_ref), S_ref = mean first-round sales of `reference_arm` for the model; paired world
    bootstrap that resamples seeds once for all arms and re-estimates S_ref in every replicate."""
    rows = []
    for k, (m, g) in enumerate(sales.groupby("model")):
        seeds = sorted(g.seed.unique())
        idx = np.random.default_rng([seed, k]).integers(0, len(seeds), size=(B, len(seeds)))
        M = {a: h.pivot(index="seed", columns="round", values="sales").reindex(seeds)[DECISION].to_numpy()
             for a, h in g.groupby("arm")}
        ref = float(M[reference_arm][:, 0].mean())
        bref = M[reference_arm][:, 0][idx].mean(axis=1)[:, None]
        for a, X in M.items():
            s_ = X.mean(axis=0)
            bs = X[idx].mean(axis=1)
            lo, hi = np.nanpercentile(bs / (bs + bref), [2.5, 97.5], axis=0)
            for t, r in enumerate(DECISION):
                rows.append({"model": m, "arm": a, "round": r, "rsa": float(s_[t] / (s_[t] + ref)),
                             "ci_lo": float(lo[t]), "ci_hi": float(hi[t])})
    return pd.DataFrame(rows)


def paired_difference(world: pd.DataFrame, metric: str, arm: str, base: str, seed: int = 20261007) -> pd.DataFrame:
    """Mean paired difference arm - base per model, with a 95% interval from resampling matched worlds."""
    rows = []
    for m, g in world.groupby("model"):
        x = g.pivot(index="seed", columns="arm", values=metric)
        d = (x[arm] - x[base]).dropna().to_numpy(float)
        bs = d[np.random.default_rng(seed).integers(0, len(d), size=(B, len(d)))].mean(axis=1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append({"model": m, "metric": metric, "arm": arm, "base": base, "diff": float(d.mean()),
                     "ci_lo": float(lo), "ci_hi": float(hi), "worlds_higher": int((d > 0).sum()),
                     "worlds_lower": int((d < 0).sum())})
    return pd.DataFrame(rows)


def summarize_forecasts(rows: pd.DataFrame, value: str, keys=("method",), seed: int = 0) -> pd.DataFrame:
    """Mean forecast error per group with a 95% interval that resamples holdout worlds, all coverage levels of a
    world together, holding every forecast fixed."""
    out = []
    for kv, g in rows.groupby(list(keys)):
        X = g.pivot_table(index="seed", columns="rho", values=value).to_numpy(float)
        idx = np.random.default_rng(seed).integers(0, X.shape[0], size=(B, X.shape[0]))
        lo, hi = np.nanpercentile(np.nanmean(X[idx], axis=(1, 2)), [2.5, 97.5])
        kv = kv if isinstance(kv, tuple) else (kv,)
        out.append({**dict(zip(keys, kv)), "metric": value, "mean": float(np.nanmean(X)), "lo": float(lo),
                    "hi": float(hi)})
    return pd.DataFrame(out)
