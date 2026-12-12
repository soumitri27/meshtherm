"""Heater powers for target phases when the heaters in one cross-section heat each other.

A_cc[i, j] is the phase on controlled waveguide i per watt in heater j (rad/W). Powers must be
non-negative, and a target phase t can be met as t + 2 pi k for any whole number of lifts k >= 0.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp, minimize

TWO_PI = 2 * np.pi


def wrap(x):
    """Phase difference folded into [-pi, pi)."""
    return (np.asarray(x) + np.pi) % TWO_PI - np.pi


def solve_greedy(A_cc, target, max_lifts=1000):
    """Common practice: solve, lift the most negative heater's target by 2 pi, repeat."""
    t = np.asarray(target, float)
    k = np.zeros(len(t), int)
    for _ in range(max_lifts + 1):
        P = np.linalg.solve(A_cc, t + TWO_PI * k)
        if P.min() >= -1e-12:
            return np.maximum(P, 0.0), k
        k[np.argmin(P)] += 1
    raise RuntimeError(f"greedy lifting did not reach non-negative powers in {max_lifts} lifts")


def solve_minpower(A_cc, target, k_max=8):
    """The lifts that minimise total power: integer program min 1^T A^-1 (t + 2 pi k), A^-1 (t + 2 pi k) >= 0."""
    t = np.asarray(target, float)
    B = np.linalg.inv(A_cc)
    cost = TWO_PI * B.sum(axis=0)  # extra watts per lift of each heater
    P = B @ t
    if P.min() >= 0 and cost.min() >= 0:  # no lift needed, and no lift can lower the total
        return P, np.zeros(len(t), int)
    res = milp(cost, integrality=np.ones(len(t)), bounds=Bounds(0, k_max),
               constraints=LinearConstraint(TWO_PI * B, -P, np.inf))
    if res.status != 0:
        raise RuntimeError(f"no non-negative powers with at most {k_max} lifts per heater: {res.message}")
    k = np.rint(res.x).astype(int)
    P = B @ (t + TWO_PI * k)
    if P.min() < -1e-9:
        raise RuntimeError("integer solution violates P >= 0")
    return np.maximum(P, 0.0), k


def solve_budget(A_cc, target, budget):
    """Minimum-power solution if it fits in `budget` (W); otherwise the non-negative powers summing to
    at most `budget` that minimise the wrapped phase error. Returns (P, k, residual in rad)."""
    t = np.asarray(target, float)
    P, k = solve_minpower(A_cc, t)
    if P.sum() <= budget:
        return P, k, 0.0

    def err(p):
        return wrap(A_cc @ p - t)

    def cost(p):
        return float(err(p) @ err(p))

    plain = np.maximum(np.linalg.solve(A_cc, t), 0.0)  # no lifts at all
    starts = [P * (budget / P.sum()), plain * min(1.0, budget / plain.sum()) if plain.sum() else plain]
    best = min(starts, key=cost)
    for x0 in starts:
        res = minimize(cost, x0, jac=lambda p: 2 * A_cc.T @ err(p), method="SLSQP",
                       bounds=[(0.0, budget)] * len(t),
                       constraints=[{"type": "ineq", "fun": lambda p: budget - p.sum(), "jac": lambda p: -np.ones_like(p)}])
        x = np.maximum(res.x, 0.0)
        if x.sum() <= budget * (1 + 1e-9) and cost(x) < cost(best):
            best = x
    return best, np.rint((A_cc @ best - t) / TWO_PI).astype(int), float(np.sqrt(cost(best)))
