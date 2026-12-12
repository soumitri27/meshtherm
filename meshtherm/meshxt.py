"""Thermal crosstalk inside a Clements mesh: the phases each column's heaters really produce.

Each column has two cross-sections, one through its external (phi) heaters and one through its internal
(theta) heaters, with a heater on the upper arm k of every MZI. Heat stays within its cross-section
(the assumption of Fyrillas et al. for their Fig. 1), so each cross-section is solved on its own.
"""
from __future__ import annotations

import numpy as np

from .calibrate import solve_budget, solve_greedy, solve_minpower
from .coupling import coupling_matrix, phase_matrix
from .geometry import column_section
from .mesh import STAGES, Mesh, unitary

METHODS = ("none", "greedy", "minpower", "diff", "extended")


def section_matrices(preset: dict, m: int) -> dict[int, np.ndarray]:
    """Phase matrix A (rad/W, shape m x heaters) of the even (0) and odd (1) column cross-sections."""
    out = {}
    for parity in (0, 1):
        heated = list(range(parity, m - 1, 2))
        if not heated:
            out[parity] = np.zeros((m, 0))
            continue
        cs = column_section(m, heated, **preset["geometry"])
        out[parity] = phase_matrix(coupling_matrix(cs), preset["wavelength"], preset["dn_dT"])
    return out


def implement(mesh: Mesh, A_by_parity: dict, method: str = "extended", budget: float | None = None):
    """Program `mesh` through heaters that heat each other. Returns (implemented unitary, total power W).

    "none": each heater driven as if alone (t / A_ii).
    "greedy", "minpower": the phase on every heated arm is exact (the restricted model of Fyrillas et al.),
        with the 2 pi lifts chosen greedily or for the least total power.
    "diff": the phase difference between the two arms of every MZI is exact (least-power lifts), so each
        MZI's split is right, but the phase both arms share is left as an error.
    "extended": as "diff", and the phase that both arms of an MZI share is carried into the next column's
        targets, so the result equals the target up to output phases. This is the invariant phase
        transformation behind the extended model of Fyrillas et al. (their Theorem 1); here heat stays in
        its cross-section, so the reduced system is solved column by column in the order light meets them.
    budget: watts per cross-section, with "minpower", "diff" or "extended": stay within it, minimising the
        wrapped error.
    Heat on waveguides outside these targets cannot be compensated within the cross-section.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if budget is not None and method not in ("minpower", "diff", "extended"):
        raise ValueError("a budget works with method 'minpower', 'diff' or 'extended'")
    m = mesh.m
    induced, total = {}, 0.0
    carried = np.zeros(m)  # "extended": phase each mode brings from earlier columns
    for c in range(m):
        here = [(k, n) for n, (cc, k) in enumerate(mesh.slots) if cc == c]
        if not here:
            continue
        rows = [k for k, _ in here]
        lower = [k + 1 for k in rows]
        A = A_by_parity[c % 2][:, [(k - c % 2) // 2 for k in rows]]
        for stage, field in zip(STAGES, (mesh.phi, mesh.theta)):
            t = np.mod(np.array([field[n] for _, n in here]) - (carried[rows] - carried[lower]), 2 * np.pi)
            M = A[rows] - A[lower] if method in ("diff", "extended") else A[rows]
            if method == "none":
                P = t / A[rows, range(len(rows))]
            elif budget is not None:
                P = solve_budget(M, t, budget)[0]
            elif method == "greedy":
                P = solve_greedy(M, t)[0]
            else:
                P = solve_minpower(M, t)[0]
            for j, phase in enumerate(A @ P):
                induced[c, stage, j] = phase
            if method == "extended":  # each pair keeps only its common phase: the difference is the target
                carried = carried + A @ P
                carried[rows] = carried[lower]
            total += P.sum()
    bare = Mesh(m, mesh.slots, np.zeros_like(mesh.theta), np.zeros_like(mesh.phi), mesh.out_phase)
    return unitary(bare, induced), total
