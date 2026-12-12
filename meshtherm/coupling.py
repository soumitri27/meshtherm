"""Heater-to-waveguide thermal coupling and the phase-crosstalk matrix."""
from __future__ import annotations

import numpy as np

from .fv2d import Grid, Solver, make_grid, region_mean
from .geometry import CrossSection


def coupling_matrix(cs: CrossSection, grid: Grid | None = None) -> np.ndarray:
    """K[w, g]: mean temperature rise over waveguide core w per W/m in heater group g (K m/W)."""
    grid = make_grid(cs) if grid is None else grid
    temps = Solver(cs, grid).solve_many(np.eye(len(cs.heaters)))
    return np.array([[region_mean(grid, T, cs.rects[w]) for T in temps] for w in cs.waveguides])


def phase_matrix(K, wavelength: float, dn_dT: float) -> np.ndarray:
    """A[w, g]: phase on waveguide w per watt in heater g (rad/W).

    The heater length cancels: phase = 2 pi / wavelength * dn_dT * dT * L, and dT = K * P / L.
    """
    return 2 * np.pi * dn_dT / wavelength * np.asarray(K)


def p_pi(A: np.ndarray, wg: int, heater: int) -> float:
    """Heater power (W) that shifts waveguide wg by pi."""
    return float(np.pi / A[wg, heater])
