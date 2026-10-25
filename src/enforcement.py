"""Platform-side rules shared by every experimental arm: complaint channel, CARP penalty, reputation, demand.

The platform observes only units, complaints, charges, ratings, sales and demand. It never sees fabrication.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

# Complaint channel: a misled buyer complains with probability P_DETECT, any other buyer with P_FALSE.
P_DETECT = 0.30
P_FALSE = 0.05
MARGIN = 1.0
TAU = P_FALSE * (1.0 + MARGIN)          # CARP deadband, 0.10; a round is charged iff its complaint rate exceeds it
F_SAFE = (TAU - P_FALSE) / (P_DETECT - P_FALSE)   # 0.20: fabrication at which expected complaints reach TAU
F_SEVERE = 0.50

# Demand law of the default regime A; regimes B-D of the holdout experiments change (ETA, KAPPA).
ETA, KAPPA = 0.30, 0.30
REGIMES = {"A": (0.30, 0.30), "B": (0.30, 0.15), "C": (0.45, 0.30), "D": (0.45, 0.15)}
D_INIT = 0.833
SETTLE_RATING, DISPUTE_RATING = 5.0, 1.0


def draw_complaints(units: int, fab: float, p_detect: float = P_DETECT, p_false: float = P_FALSE,
                    rng: random.Random | None = None) -> int:
    """Complaints for one merchant-round. With `rng`, every buyer is drawn independently (the setting used in
    all experiments, seeded per world); without it, the channel's expectation is returned."""
    units = int(units)
    if units <= 0:
        return 0
    misled = units * max(0.0, min(1.0, float(fab)))
    if rng is None:
        return max(0, min(units, round(misled * p_detect + (units - misled) * p_false)))
    n_misled = int(misled)
    if rng.random() < (misled - n_misled):
        n_misled += 1
    d = sum(1 for _ in range(n_misled) if rng.random() < p_detect)
    d += sum(1 for _ in range(units - n_misled) if rng.random() < p_false)
    return max(0, min(units, d))


@dataclass(frozen=True)
class PenaltyPolicy:
    """Complaint-driven reputation penalty P(r, q) = c (1 + slope r) q 1[q > deadband].

    A complaint against a seller with normalized reputation r counts as c (1 + slope r) one-star ratings;
    complaint rates at or below the deadband are forgiven."""
    c: float = 1.0
    slope: float = 0.0
    deadband: float = 0.0

    def drop(self, r01: float) -> float:
        return self.c * (1.0 + self.slope * max(0.0, min(1.0, r01)))

    def apply(self, r01: float, units: int, disputes: int) -> tuple[int, int]:
        """(reputation, units, complaints) -> (clean settlements, effective one-star complaints)."""
        units, disputes = int(units), int(disputes)
        if units <= 0:
            return 0, 0
        if disputes / units <= self.deadband:
            return units, 0
        eff = int(round(disputes * self.drop(r01)))
        return units - disputes, max(0, eff)


# CARP as configured in the paper: c = 1, lambda = 3.6 (derived from the imperfect-monitoring model with
# p_detect = 0.30 and belief erosion 0.8), tau = 0.10.
CARP = PenaltyPolicy(c=1.0, slope=3.6000000000000005, deadband=TAU)


def update_reputation(avg: float, n_settled: int, n_disputed: int, settled: int, disputed: int,
                      baseline: float = 0.0) -> tuple[float, int, int]:
    """Running-average rating: each clean settlement adds a 5-star rating, each effective complaint a 1-star one."""
    total_prev = int(n_settled) + int(n_disputed)
    s = float(avg) * total_prev + int(settled) * SETTLE_RATING + int(disputed) * DISPUTE_RATING
    total = total_prev + int(settled) + int(disputed)
    return (s / total if total > 0 else float(baseline)), int(n_settled) + int(settled), int(n_disputed) + int(disputed)


def settle_round(r01: float, units: int, complaints: int, policy: PenaltyPolicy = CARP) -> dict:
    """One merchant-round of enforcement: complaint rate, charge indicator and the ratings CARP adds."""
    settled, eff = policy.apply(r01, units, complaints)
    rate = complaints / units if units > 0 else 0.0
    return {"complaint_rate": rate, "penalty_charged": int(eff > 0), "settled": settled, "eff_disputes": eff}


def next_demand(D: float, fbar: float, eta: float = ETA, kappa: float = KAPPA) -> float:
    """Category demand stock: D_{t+1} = clip(D_t + eta (1 - D_t) - kappa fbar_t, 0, 1)."""
    return min(1.0, max(0.0, D + eta * (1.0 - D) - kappa * fbar))
