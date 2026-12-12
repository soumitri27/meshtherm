import numpy as np
import pytest

from meshtherm.fv2d import Solver, make_grid, region_mean
from meshtherm.geometry import CrossSection, Rect, column_section, load_preset

UM = 1e-6


def preset_section(heated, top_bc="adiabatic"):
    g = load_preset("fyrillas2025")["geometry"]
    return column_section(6, list(heated), top_bc=top_bc, **g)


def cells_in(grid, r):
    return np.ix_((grid.yc > r.y0) & (grid.yc < r.y1), (grid.xc > r.x0) & (grid.xc < r.x1))


def test_1d_layered():
    # Full-width core and heater: the problem is 1D, so the FV answer is exact.
    W = 5 * UM
    core = Rect(0, W, 12 * UM, 12.15 * UM, "core")
    heater = Rect(0, W, 14 * UM, 14.4 * UM, "heater")
    cs = CrossSection(W, [("substrate", 10 * UM), ("oxide", 5 * UM), ("air", 3 * UM)],
                      [core, heater], heaters=[[1]], waveguides=[0],
                      conductivity={"substrate": 130.0, "oxide": 1.4, "air": 0.03, "core": 30.0, "heater": 200.0})
    q = 2.0
    grid = make_grid(cs)
    T = Solver(cs, grid).solve([q])
    expected = q / W * (10 * UM / 130 + 2 * UM / 1.4 + 0.075 * UM / 30)
    assert region_mean(grid, T, core) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("top_bc", ["adiabatic", "isothermal"])
def test_energy_balance(top_bc):
    cs = preset_section([1, 3], top_bc)
    grid = make_grid(cs)
    P = [0.03, 0.05]
    T = Solver(cs, grid).solve(P)
    out = (grid.dx * 2 * grid.kmap[0] / grid.dy[0]) @ T[0]
    if top_bc == "isothermal":
        top = (grid.dx * 2 * grid.kmap[-1] / grid.dy[-1]) @ T[-1]
        assert top > 0
        out += top
    assert out == pytest.approx(sum(P), rel=1e-9)


def test_reciprocity():
    cs = preset_section([1, 4])
    grid = make_grid(cs)
    TA, TB = Solver(cs, grid).solve_many([[1.0, 0.0], [0.0, 1.0]])

    def group_mean(T, g):
        rects = [cs.rects[i] for i in cs.heaters[g]]
        return sum(region_mean(grid, T, r) * r.area for r in rects) / sum(r.area for r in rects)

    assert group_mean(TA, 1) == pytest.approx(group_mean(TB, 0), rel=1e-9)


def series_mean(src, obs, W, H, k, q, n_terms=3000, chunk=250):
    """Exact mean temperature over `obs` for a uniform source `src` in a homogeneous box:
    T = 0 at y = 0, adiabatic at y = H and at x = 0, W (cosine in x, quarter-sine in y)."""
    b = (np.arange(n_terms) + 0.5) * np.pi / H
    Y = (np.cos(b * src.y0) - np.cos(b * src.y1)) * (np.cos(b * obs.y0) - np.cos(b * obs.y1)) / b**2 / (H / 2)
    total = 0.0
    for n0 in range(0, n_terms, chunk):
        a = np.arange(n0, n0 + chunk) * np.pi / W
        safe = np.where(a > 0, a, 1.0)

        def ix(r):
            return np.where(a > 0, (np.sin(a * r.x1) - np.sin(a * r.x0)) / safe, r.x1 - r.x0)

        X = ix(src) * ix(obs) / np.where(a > 0, W / 2, W)
        total += np.sum(X[:, None] * Y[None, :] / (a[:, None] ** 2 + b[None, :] ** 2))
    return q / src.area / k * total / obs.area


# Default grid: within 1 %. A finer grading must close most of the gap (measured: 2.4e-3 -> 2.7e-4).
@pytest.mark.parametrize("grid_kw, rel", [({}, 0.01), ({"growth": 0.1, "h_max": 1e-6}, 5e-4)])
def test_fourier_series_2d(grid_kw, rel):
    W, H, k = 200 * UM, 100 * UM, 1.4
    src = Rect(99 * UM, 101 * UM, 94.8 * UM, 95.2 * UM, "heater")
    obs = [Rect((100 + d - 0.4) * UM, (100 + d + 0.4) * UM, 92.925 * UM, 93.075 * UM, "core") for d in (0, 10, 30)]
    cs = CrossSection(W, [("oxide", H)], [src, *obs], heaters=[[0]], waveguides=[1, 2, 3],
                      conductivity={"oxide": k, "heater": k, "core": k})
    grid = make_grid(cs, **grid_kw)
    T = Solver(cs, grid).solve([1.0])
    for r in obs:
        assert region_mean(grid, T, r) == pytest.approx(series_mean(src, r, W, H, k, 1.0), rel=rel)


def test_min_cells():
    cs = preset_section([0, 2, 4])
    grid = make_grid(cs)
    y = np.cumsum([0.0] + [t for _, t in cs.layers])
    spans = [(r.x0, r.x1, r.y0, r.y1) for r in cs.rects] + [(0.0, cs.width, a, b) for a, b in zip(y, y[1:])]
    for x0, x1, y0, y1 in spans:
        assert ((grid.xc > x0) & (grid.xc < x1)).sum() >= 3
        assert ((grid.yc > y0) & (grid.yc < y1)).sum() >= 3
    assert grid.dx.max() <= 5e-6 * (1 + 1e-9) and grid.dy.max() <= 5e-6 * (1 + 1e-9)


def test_strip_split():
    cs = preset_section([2])
    grid = make_grid(cs)
    s = Solver(cs, grid).source([0.09])
    for i in cs.heaters[0]:
        assert s[cells_in(grid, cs.rects[i])].sum() == pytest.approx(0.03, rel=1e-12)
    assert s.sum() == pytest.approx(0.09, rel=1e-12)


def test_strip_split_by_area():
    narrow = Rect(2 * UM, 3 * UM, 8 * UM, 8.4 * UM, "heater")
    wide = Rect(6 * UM, 9 * UM, 8 * UM, 8.4 * UM, "heater")
    cs = CrossSection(12 * UM, [("oxide", 10 * UM)], [narrow, wide], heaters=[[0, 1]], waveguides=[],
                      conductivity={"oxide": 1.4, "heater": 200.0})
    grid = make_grid(cs)
    s = Solver(cs, grid).source([1.0])
    assert s[cells_in(grid, narrow)].sum() == pytest.approx(0.25, rel=1e-12)
    assert s[cells_in(grid, wide)].sum() == pytest.approx(0.75, rel=1e-12)
