"""Steady 2D heat conduction over a chip cross-section, by finite volumes.

T is the temperature rise above the heat sink for heaters that are long compared with the
cross-section, so heater powers are per unit length (W/m). The bottom face is held at T = 0,
the side faces are adiabatic, and the top face follows CrossSection.top_bc.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from .geometry import CrossSection, Rect

_TOL = 1e-12  # m: breakpoints closer than this are merged


@dataclass
class Grid:
    xf: np.ndarray  # face x coordinates, nx + 1
    yf: np.ndarray  # face y coordinates, ny + 1
    kmap: np.ndarray  # cell conductivity, shape (ny, nx)

    @property
    def dx(self):
        return np.diff(self.xf)

    @property
    def dy(self):
        return np.diff(self.yf)

    @property
    def xc(self):
        return 0.5 * (self.xf[:-1] + self.xf[1:])

    @property
    def yc(self):
        return 0.5 * (self.yf[:-1] + self.yf[1:])


def _axis(breaks, feats, hi, h_min, growth, h_max, min_cells):
    """Faces on [0, hi] through every breakpoint; cells grow by `growth` away from features."""
    knots = [0.0]
    for v in np.sort(np.clip(breaks, 0.0, hi)):
        if v - knots[-1] > _TOL:
            knots.append(float(v))
    knots[-1] = hi

    def step(x):
        d = min((max(f0 - x, x - f1, 0.0) for f0, f1 in feats), default=np.inf)
        return min(h_max, h_min + growth * d)

    faces = [0.0]
    for a, b in zip(knots, knots[1:]):
        marks = [a]
        while marks[-1] < b - _TOL:
            marks.append(marks[-1] + step(marks[-1]))
        steps = np.diff(marks)
        if len(steps) < min_cells:
            inner = np.linspace(a, b, min_cells + 1)[1:]
        else:  # shrink the marched steps slightly so the last face lands on b
            inner = a + np.cumsum(steps) * ((b - a) / steps.sum())
        inner[-1] = b
        faces.extend(inner)
    return np.array(faces)


def _cells(grid: Grid, r: Rect):
    return np.ix_((grid.yc > r.y0) & (grid.yc < r.y1), (grid.xc > r.x0) & (grid.xc < r.x1))


def make_grid(cs: CrossSection, h_min=50e-9, growth=0.25, h_max=5e-6, min_cells=3) -> Grid:
    """Non-uniform grid with faces on every layer and rect edge, finest at heaters and cores."""
    feats = [cs.rects[i] for g in cs.heaters for i in g] + [cs.rects[i] for i in cs.waveguides]
    xb = [0.0, cs.width] + [v for r in cs.rects for v in (r.x0, r.x1)]
    yb = list(np.cumsum([0.0] + [t for _, t in cs.layers])) + [v for r in cs.rects for v in (r.y0, r.y1)]
    xf = _axis(xb, [(r.x0, r.x1) for r in feats], cs.width, h_min, growth, h_max, min_cells)
    yf = _axis(yb, [(r.y0, r.y1) for r in feats], cs.height, h_min, growth, h_max, min_cells)
    grid = Grid(xf, yf, np.full((len(yf) - 1, len(xf) - 1), np.nan))
    y0 = 0.0
    for name, t in cs.layers:
        grid.kmap[(grid.yc > y0) & (grid.yc < y0 + t)] = cs.conductivity[name]
        y0 += t
    for r in cs.rects:  # later rects paint over earlier ones
        grid.kmap[_cells(grid, r)] = cs.conductivity[r.material]
    if np.isnan(grid.kmap).any():
        raise ValueError("cells outside every layer")
    return grid


class Solver:
    """Assembles and factorises the conduction matrix once; every solve reuses the factors."""

    def __init__(self, cs: CrossSection, grid: Grid):
        if cs.top_bc not in ("adiabatic", "isothermal"):
            raise ValueError(f"top_bc must be 'adiabatic' or 'isothermal', not {cs.top_bc!r}")
        self.cs, self.grid = cs, grid
        ny, nx = grid.kmap.shape
        dx, dy, k = grid.dx, grid.dy, grid.kmap
        hx = dx[None, :] / (2 * k)  # half-cell thermal resistance times face length
        hy = dy[:, None] / (2 * k)
        gx = dy[:, None] / (hx[:, :-1] + hx[:, 1:])  # conductance through vertical faces, W/(m K)
        gy = dx[None, :] / (hy[:-1] + hy[1:])
        diag = np.zeros((ny, nx))
        diag[:, :-1] += gx
        diag[:, 1:] += gx
        diag[:-1] += gy
        diag[1:] += gy
        diag[0] += dx / hy[0]  # bottom face held at T = 0
        if cs.top_bc == "isothermal":
            diag[-1] += dx / hy[-1]
        idx = np.arange(nx * ny).reshape(ny, nx)
        rows = np.concatenate([idx.ravel(), idx[:, :-1].ravel(), idx[:, 1:].ravel(), idx[:-1].ravel(), idx[1:].ravel()])
        cols = np.concatenate([idx.ravel(), idx[:, 1:].ravel(), idx[:, :-1].ravel(), idx[1:].ravel(), idx[:-1].ravel()])
        vals = np.concatenate([diag.ravel(), -gx.ravel(), -gx.ravel(), -gy.ravel(), -gy.ravel()])
        self.lu = splu(coo_matrix((vals, (rows, cols)), shape=(nx * ny, nx * ny)).tocsc())
        area = dy[:, None] * dx[None, :]
        self._unit = np.zeros((len(cs.heaters), ny, nx))  # per-cell share of 1 W/m in each heater group
        for g, group in enumerate(cs.heaters):
            for i in group:
                self._unit[g][_cells(grid, cs.rects[i])] = area[_cells(grid, cs.rects[i])]
            self._unit[g] /= self._unit[g].sum()

    def source(self, powers) -> np.ndarray:
        """Heat input per cell (W/m); each group's power is split over its strips by area."""
        powers = np.asarray(powers, float)
        if powers.shape != (len(self._unit),):
            raise ValueError(f"expected {len(self._unit)} heater powers, got shape {powers.shape}")
        return np.einsum("g,gyx->yx", powers, self._unit)

    def solve_many(self, P) -> list[np.ndarray]:
        S = np.stack([self.source(p).ravel() for p in P], axis=1)
        X = self.lu.solve(S)
        return [X[:, c].reshape(self.grid.kmap.shape) for c in range(X.shape[1])]

    def solve(self, powers) -> np.ndarray:
        return self.solve_many([powers])[0]


def region_mean(grid: Grid, T: np.ndarray, rect: Rect) -> float:
    """Area-weighted mean of T over the cells inside rect."""
    sel = _cells(grid, rect)
    w = grid.dy[sel[0]] * grid.dx[sel[1]]
    if w.size == 0:
        raise ValueError("rect contains no cell centres")
    return float((T[sel] * w).sum() / w.sum())
