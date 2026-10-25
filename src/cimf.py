"""Coverage-Inferred Marketplace Forecasting (CIMF).

Inputs are merchant-round panels of platform records only (columns in PANEL_COLUMNS). CIMF
  1. calibrates on two endpoint markets, coverage 0 (level "r00") and coverage 1 ("r10");
  2. infers a target market's FCSR coverage from its records of decision rounds 1-3 by a Mahalanobis
     inversion of the retention-aware map (Eq. 7 of the paper);
  3. forecasts the late window (rounds 7-12): the complaint-rate CDF as the retention-aware endpoint mixture
     H = (1 - w) H0 + w H1 with w = rho s1 / ((1 - rho) s0 + rho s1), plus charges, sales and demand.
No fabrication label is read by any function in this module.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

EARLY = [1, 2, 3]
LATE = list(range(7, 13))
GRID = np.linspace(0.0, 1.0, 4001)            # coverage grid, step 0.00025
SHRINK = 0.10                                 # covariance shrinkage toward its diagonal
CHI2_95 = 3.841458820694124
OBS = ["C", "S", "D"]                         # complaint rate, units sold per round, category demand
CUTS = [0.05, 0.10, 0.20]                     # p_false, the deadband tau, 2 tau
QUANTS = [0.70, 0.80, 0.90]
MARKS = np.array([0.0, 0.2, 0.5, 1.0])
PANEL_COLUMNS = ["seed", "level", "round", "decision_round", "active", "complaint_rate", "penalty_charged",
                 "own_sales_round", "demand"]
TARGET_FIELDS = ["market", "round", "decision_round", "active", "complaint_rate", "penalty_charged",
                 "own_sales_round", "demand"]
RULES = ["cimf", "cimf_wo_ra", "quantile_interp", "mean_shift", "nearest_endpoint", "control_constant"]
PLATFORM_RULES = ["cimf", "cimf_wo_ra", "midpoint", "control", "no_change", "cimf_known", "cimf_wo_ra_known"]


# ------------------------------------------------------------------------------------------- step CDFs
def support(*arrays) -> np.ndarray:
    vals = [np.asarray(a, float).ravel() for a in arrays] + [MARKS]
    u = np.unique(np.concatenate(vals))
    if u.min() < 0 or u.max() > 1:
        raise ValueError("values outside [0, 1]")
    return u


def ecdf_on(values, u) -> np.ndarray:
    x = np.sort(np.asarray(values, float))
    return np.searchsorted(x, u, side="right") / len(x)


def eval_step(u, G, x):
    """Right-continuous step CDF (u, G) evaluated at x."""
    i = np.searchsorted(u, np.asarray(x, float), side="right") - 1
    return np.where(i >= 0, np.asarray(G)[..., np.clip(i, 0, None)], 0.0)


def mean_f(u, G):
    return np.sum((1.0 - G[..., :-1]) * np.diff(u), axis=-1)


def quantile(u, G, p):
    return u[np.argmax(G >= p - 1e-12, axis=-1)]


def w1(u, G, H):
    """Wasserstein-1 distance between two step CDFs on a common support."""
    return np.sum(np.abs(G[..., :-1] - H[..., :-1]) * np.diff(u), axis=-1)


def functionals(u, G) -> dict:
    out = {f"H{int(round(100 * x)):02d}": float(eval_step(u, G, x)) for x in CUTS}
    out.update({f"Q{int(round(100 * p))}": float(quantile(u, G, p)) for p in QUANTS})
    return out


# ------------------------------------------------------------------------------------------- panels
def late_active(can: pd.DataFrame, rounds=LATE) -> pd.DataFrame:
    return can[(can.active == 1) & (can.decision_round == 1) & can["round"].isin(rounds)]


def world_values(can: pd.DataFrame, level: str, col: str = "complaint_rate", rounds=LATE) -> dict:
    """{seed: values of `col` over the active late decisions} for one level."""
    la = late_active(can[can.level == level], rounds)
    return {int(s): g[col].to_numpy(float) for s, g in la.groupby("seed")}


def endpoint_cdfs(cal_end: pd.DataFrame, u: np.ndarray, col: str = "complaint_rate"):
    """Equal-world endpoint CDFs H0, H1 on support u and their means."""
    H, mu = {}, {}
    for k, lv in ((0, "r00"), (1, "r10")):
        vals = world_values(cal_end, lv, col)
        H[k] = np.nanmean(np.vstack([ecdf_on(vals[s], u) if len(vals[s]) else np.full(len(u), np.nan)
                                     for s in sorted(vals)]), axis=0)
        mu[k] = float(mean_f(u, H[k]))
    return H, mu


def observables(can: pd.DataFrame, rounds) -> pd.DataFrame:
    """One row per (seed, level): C, Q, S, D and activity A over `rounds`, the demand path D0..D12 and the
    per-round activity a1..a12."""
    w = can[can["round"].isin(rounds)]
    act = w[(w.active == 1) & (w.decision_round == 1)]
    g = act.groupby(["seed", "level"])
    out = pd.DataFrame({"C": g.complaint_rate.mean(), "Q": g.penalty_charged.mean()})
    units = act.groupby(["seed", "level", "round"]).own_sales_round.sum().unstack("round")
    out["S"] = units[list(rounds)].mean(axis=1)
    dem = can.groupby(["seed", "level", "round"]).demand.first().unstack("round")
    out["D"] = dem[list(rounds)].mean(axis=1)
    out["A"] = w.groupby(["seed", "level"]).active.mean()
    for t in range(0, 13):
        out[f"D{t}"] = dem[t]
    acts = can.groupby(["seed", "level", "round"]).active.mean().unstack("round")
    for t in range(1, 13):
        out[f"a{t}"] = acts[t]
    return out.reset_index()


def sales_reference(cal_end: pd.DataFrame) -> float:
    """Late units sold per round by the active merchants of the coverage-0 calibration market."""
    c0 = cal_end[(cal_end.level == "r00") & (cal_end.active == 1)]
    units = c0.groupby(["seed", "round"]).own_sales_round.sum().unstack("round")
    return float(units[LATE].mean(axis=1).mean())


def platform_view(target: pd.DataFrame, rounds=EARLY, shuffle_seed: int = 0):
    """The target markets as the platform sees them: permitted fields of `rounds` only, under opaque market
    ids. Returns (view, key); key maps market -> (seed, level) and is used only for scoring."""
    keys = target[["seed", "level"]].drop_duplicates().sort_values(["seed", "level"]).reset_index(drop=True)
    keys["market"] = np.random.default_rng(shuffle_seed).permutation(len(keys))
    v = target[target["round"].isin(rounds)].merge(keys, on=["seed", "level"], how="inner")
    return v[TARGET_FIELDS].copy(), keys


def view_vector(view: pd.DataFrame, rounds=EARLY) -> pd.DataFrame:
    act = view[(view.active == 1) & (view.decision_round == 1)]
    g = act.groupby("market")
    out = pd.DataFrame({"C": g.complaint_rate.mean(), "Q": g.penalty_charged.mean()})
    units = act.groupby(["market", "round"]).own_sales_round.sum().unstack("round")
    out["S"] = units[list(rounds)].mean(axis=1)
    dem = view.groupby(["market", "round"]).demand.first().unstack("round")
    out["D"] = dem[list(rounds)].mean(axis=1)
    out["A"] = view.groupby("market").active.mean()
    return out.reset_index()


# ------------------------------------------------------------------------------------------- calibration
@dataclass
class Calib:
    """Endpoint summaries over a window of rounds and the forward map rho -> (C, S, D)."""
    eta: float
    rounds: list
    mu: dict = field(default_factory=dict)
    s: dict = field(default_factory=dict)          # endpoint activity share over the window
    s_t: dict = field(default_factory=dict)        # endpoint activity per round, rounds 1..12
    D0: float = 0.0
    kfbar: dict = field(default_factory=dict)      # endpoint demand inputs kappa * fbar_t, read off D paths
    Sigma: np.ndarray = None

    @classmethod
    def fit(cls, cal: pd.DataFrame, eta: float, rounds) -> "Calib":
        o = observables(cal, rounds)
        c = cls(eta=eta, rounds=list(rounds))
        covs = []
        for k, lv in ((0, "r00"), (1, "r10")):
            e = o[o.level == lv]
            c.mu[k] = {j: float(e[j].mean()) for j in OBS}
            c.s[k] = float(e.A.mean())
            c.s_t[k] = np.array([e[f"a{t}"].mean() for t in range(1, 13)])
            Dk = np.array([e[f"D{t}"].mean() for t in range(0, 13)])
            c.kfbar[k] = Dk[:-1] + eta * (1 - Dk[:-1]) - Dk[1:]
            covs.append(np.cov(e[OBS].to_numpy(float).T, ddof=1))
        c.D0 = float(o[o.level.isin(["r00", "r10"])].groupby("seed").D0.first().mean())
        S = 0.5 * (covs[0] + covs[1])
        c.Sigma = (1 - SHRINK) * S + SHRINK * np.diag(np.diag(S))
        return c

    def w(self, rho, ra=True):
        """Retention-aware weight; ra=False gives the coverage-weighted ablation (w = rho)."""
        rho = np.asarray(rho, float)
        return rho if not ra else rho * self.s[1] / ((1 - rho) * self.s[0] + rho * self.s[1])

    def w_t(self, rho, ra=True):
        rho = np.asarray(rho, float)[..., None]
        if not ra:
            return np.broadcast_to(rho, rho.shape[:-1] + (12,))
        s0, s1 = self.s_t[0], self.s_t[1]
        return rho * s1 / ((1 - rho) * s0 + rho * s1)

    def demand_path(self, rho, ra=True):
        """Demand at rounds 1..12: the endpoints' per-round inputs mixed with that round's weight and passed
        through D_{t+1} = D_t + eta (1 - D_t) - input_t."""
        wt = self.w_t(rho, ra)
        inp = (1 - wt) * self.kfbar[0] + wt * self.kfbar[1]
        D = np.empty(wt.shape)
        prev = np.full(wt.shape[:-1], self.D0)
        for t in range(12):
            prev = prev + self.eta * (1 - prev) - inp[..., t]
            D[..., t] = prev
        return D

    def yhat(self, rho, ra=True) -> np.ndarray:
        """Forecast (C, S, D) over the window; complaints mix with w, sales (a total) with rho."""
        rho = np.atleast_1d(np.asarray(rho, float))
        w = self.w(rho, ra)
        C = (1 - w) * self.mu[0]["C"] + w * self.mu[1]["C"]
        S = (1 - rho) * self.mu[0]["S"] + rho * self.mu[1]["S"]
        D = self.demand_path(rho, ra)[:, [t - 1 for t in self.rounds]].mean(axis=1)
        return np.stack([C, S, D], axis=1)


def loss_curves(y: np.ndarray, Y: np.ndarray, Sigma: np.ndarray) -> np.ndarray:
    P = np.linalg.inv(Sigma)
    r = y[:, None, :] - Y[None, :, :]
    return np.einsum("ngi,ij,ngj->ng", r, P, r)


def estimate(y: np.ndarray, calib: Calib, ra=True):
    """Coverage estimate, minimum loss and the 95% profile interval for each row of y = (C, S, D)."""
    L = loss_curves(y, calib.yhat(GRID, ra), calib.Sigma)
    j = L.argmin(axis=1)
    Lmin = L[np.arange(len(j)), j]
    inside = L <= (Lmin[:, None] + CHI2_95)
    lo = np.array([GRID[np.flatnonzero(m)[0]] for m in inside])
    hi = np.array([GRID[np.flatnonzero(m)[-1]] for m in inside])
    return GRID[j], Lmin, lo, hi


def infer(y: np.ndarray, ce: Calib) -> dict:
    """Coverage input of each rule from the early records: CIMF inverts the retention-aware map; CIMF w/o RA,
    quantile interpolation and the mean-shifted Control invert the coverage-weighted map; the nearest
    endpoint picks the endpoint with the smaller Mahalanobis loss."""
    r_ra, _, lo, hi = estimate(y, ce, True)
    r_li, _, _, _ = estimate(y, ce, False)
    L01 = loss_curves(y, ce.yhat(np.array([0.0, 1.0]), ra=False), ce.Sigma)
    return {"cimf": r_ra, "cimf_lo": lo, "cimf_hi": hi, "linear": r_li,
            "nearest": np.where(L01[:, 1] < L01[:, 0], 1.0, 0.0)}


# ------------------------------------------------------------------------------------------- baselines
def _quantile_fn(u, G, p):
    return u[np.argmax(G >= p - 1e-12)]


def _atoms_to_cdf(vals, mass):
    s = pd.Series(mass, index=vals).groupby(level=0).sum().sort_index()
    xs = s.index.to_numpy(float)
    Gs = np.minimum(np.cumsum(s.to_numpy(float)), 1.0)
    Gs[-1] = 1.0 if abs(Gs[-1] - 1.0) < 1e-9 else Gs[-1]
    return xs, Gs


def quantile_interp(u, G0, G1, rho):
    """Quantile functions interpolated linearly in rho (displacement interpolation)."""
    ps = np.unique(np.clip(np.concatenate([G0, G1, [1.0]]), 0.0, 1.0))
    ps = ps[ps > 1e-12]
    prev, vals, mass = 0.0, [], []
    for pk in ps:
        vals.append(round(float((1 - rho) * _quantile_fn(u, G0, pk) + rho * _quantile_fn(u, G1, pk)), 12))
        mass.append(pk - prev)
        prev = pk
    return _atoms_to_cdf(vals, mass)


def mean_shift(u, G0, mu0, mu1, rho):
    """The coverage-0 distribution shifted by the interpolated change in the mean."""
    m = np.diff(np.concatenate([[0.0], G0]))
    d = rho * (mu1 - mu0)
    return _atoms_to_cdf([round(float(min(1.0, max(0.0, x + d))), 12) for x in u], list(m))


# ------------------------------------------------------------------------------------------- forecasting
def forecast_markets(cal_end: pd.DataFrame, hold: pd.DataFrame, eta: float, shuffle_seed: int = 0):
    """Forecast every holdout market (seed, level) of one regime.

    `cal_end` holds the coverage-0 and coverage-1 calibration worlds; `hold` the holdout worlds at interior
    levels r01..r09. Returns (estimates, complaint_rows, platform_rows): the inferred coverages, the
    complaint-distribution W1 and functional errors of the six rules under inferred ("primary") and true
    ("known") coverage, and the platform-scalar errors."""
    assert set(cal_end.level.unique()) == {"r00", "r10"}
    ce, cl = Calib.fit(cal_end, eta, EARLY), Calib.fit(cal_end, eta, LATE)
    view, key = platform_view(hold, EARLY, shuffle_seed)
    vec = view_vector(view)
    est = vec.assign(**infer(vec[OBS].to_numpy(float), ce)).merge(key, on="market")
    est["rho"] = est.level.str[1:].astype(int) / 10.0
    est = est.sort_values(["seed", "rho"]).reset_index(drop=True)

    cal_q = {k: world_values(cal_end, lv) for k, lv in ((0, "r00"), (1, "r10"))}
    hq = {lv: world_values(hold, lv) for lv in sorted(hold.level.unique())}
    ea = late_active(hold, EARLY)
    hq_early = {(int(s), lv): g.complaint_rate.to_numpy(float) for (s, lv), g in ea.groupby(["seed", "level"])}
    uq = support(*[v for d in list(cal_q.values()) + list(hq.values()) for v in d.values() if len(v)],
                 *[v for v in hq_early.values() if len(v)])
    Hq, muq = endpoint_cdfs(cal_end, uq)
    oc = observables(cal_end, LATE)
    eQ = {k: float(oc[oc.level == lv].Q.mean()) for k, lv in ((0, "r00"), (1, "r10"))}
    ref = sales_reference(cal_end)
    ol = observables(hold, LATE)
    est = est.merge(ol[["seed", "level", "C", "Q", "S", "D", "A"] + [f"D{t}" for t in range(1, 13)]]
                    .rename(columns={"C": "C_late", "Q": "Q_late", "S": "S_late", "D": "D_late", "A": "A_late"}),
                    on=["seed", "level"])

    crows, prows = [], []
    for _, m in est.iterrows():
        s, lv, rho = int(m.seed), m.level, float(m.rho)
        Hm = ecdf_on(hq[lv][s], uq)
        inputs = {"primary": {"cimf": m.cimf, "cimf_wo_ra": m.linear, "quantile_interp": m.linear,
                              "mean_shift": m.linear, "nearest_endpoint": m.nearest, "control_constant": 0.0},
                  "known": {"cimf": rho, "cimf_wo_ra": rho, "quantile_interp": rho, "mean_shift": rho,
                            "nearest_endpoint": float(rho >= 0.5), "control_constant": 0.0}}
        for proto, inp in inputs.items():
            for rule in RULES:
                rh = float(inp[rule])
                if rule == "cimf":
                    w = float(cl.w(rh, True))
                    xs, Gs = uq, (1 - w) * Hq[0] + w * Hq[1]
                elif rule == "cimf_wo_ra":
                    xs, Gs = uq, (1 - rh) * Hq[0] + rh * Hq[1]
                elif rule == "quantile_interp":
                    xs, Gs = quantile_interp(uq, Hq[0], Hq[1], rh)
                elif rule == "mean_shift":
                    xs, Gs = mean_shift(uq, Hq[0], muq[0], muq[1], rh)
                elif rule == "nearest_endpoint":
                    xs, Gs = uq, (Hq[1] if rh >= 0.5 else Hq[0])
                else:
                    xs, Gs = uq, Hq[0]
                uu = uq if xs is uq else support(uq, xs)
                Gp = eval_step(xs, Gs, uu)
                Hu = Hm if uu is uq else ecdf_on(hq[lv][s], uu)
                fo, fp = functionals(uu, Hu), functionals(uu, Gp)
                crows.append({"seed": s, "rho": rho, "protocol": proto, "method": rule, "rho_input": rh,
                              "W1": float(w1(uu, Gp, Hu)), **{f"err_{k}": fo[k] - fp[k] for k in fo}})
        pin = {"cimf": (m.cimf, True), "cimf_wo_ra": (m.linear, False), "midpoint": (0.5, True),
               "control": (0.0, True), "cimf_known": (rho, True), "cimf_wo_ra_known": (rho, False)}
        for rule in PLATFORM_RULES:
            if rule == "no_change":
                Gp = ecdf_on(hq_early[(s, lv)], uq)
                pc, pq, ps_, pd_, pa, pD = m.C, m.Q, m.S, m.D, m.A, np.full(6, m.D)
            else:
                rh, ra = float(pin[rule][0]), pin[rule][1]
                w = float(cl.w(rh, ra))
                Gp = (1 - w) * Hq[0] + w * Hq[1]
                pc, ps_, pd_ = cl.yhat(rh, ra)[0]
                pq = (1 - w) * eQ[0] + w * eQ[1]
                pa = (1 - rh) * cl.s[0] + rh * cl.s[1]
                pD = cl.demand_path(np.array([rh]), ra)[0, 6:12]
            obsD = np.array([m[f"D{t}"] for t in range(7, 13)])
            prows.append({"seed": s, "rho": rho, "method": rule,
                          "W1_complaint": float(w1(uq, Gp, Hm)),
                          "err_C": abs(m.C_late - pc), "err_Q": abs(m.Q_late - pq), "err_S": abs(m.S_late - ps_),
                          "err_RSA": abs(m.S_late / (m.S_late + ref) - ps_ / (ps_ + ref)),
                          "err_D": abs(m.D_late - pd_), "err_Dpath": float(np.mean(np.abs(obsD - pD))),
                          "err_A": abs(m.A_late - pa)})
    return est, pd.DataFrame(crows), pd.DataFrame(prows)
