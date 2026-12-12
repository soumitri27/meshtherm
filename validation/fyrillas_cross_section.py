"""Fyrillas et al., arXiv:2506.05988, Fig. 1 cross-section: this model against the published numbers.

Published (Appendix A): 18 mA and 14 V on the 5 mm heater of waveguide 4 give 2 pi on that
waveguide, a 9 K rise on it and a 12.5 K maximum rise. Fig. 1c: the phase on all six waveguides,
digitized from the marker pixels on its log axis (one pixel is 1.8 % in phase). Phase ratios to waveguide 4 equal
temperature ratios when the waveguides are identical, so the ratios need no dn/dT.

Run from the repository root: python -m validation.fyrillas_cross_section
"""
import csv
from pathlib import Path

import numpy as np

from meshtherm.fv2d import Solver, make_grid, region_mean
from meshtherm.geometry import column_section, load_preset

UM = 1e-6
Q = 14.0 * 18e-3 / 5e-3  # W/m on waveguide 4's heater (Appendix A)
FIG1C = np.array([0.0276, 0.0443, 0.1103, 6.69, 0.1124, 0.0506])  # rad, waveguides 1 to 6
PUBLISHED = {"dT_wg4_K": 9.0, "dT_max_K": 12.5}

# (label, geometry overrides, grid options, top boundary)
VARIANTS = [
    ("preset: margin 13.5 um, pitch 45 um, top adiabatic", {}, {}, "adiabatic"),
    ("top of the air layer isothermal", {}, {}, "isothermal"),
    ("wide domain: margin 300 um", {"margin": 300 * UM}, {}, "adiabatic"),
    ("pitch 43 um (Fig. 8 inset)", {"pitch": 43 * UM}, {}, "adiabatic"),
    ("grid: h_min 25 nm", {}, {"h_min": 25e-9}, "adiabatic"),
    ("grid: growth 0.1, h_max 1 um", {}, {"growth": 0.1, "h_max": 1e-6}, "adiabatic"),
    # Sensitivity, not fits: the silicon left under the trenches carries all neighbour heat.
    ("sensitivity: trench 175 um (75 um of Si left)", {"trench_depth": 175 * UM}, {}, "adiabatic"),
    ("sensitivity: trench 150 um (100 um of Si left)", {"trench_depth": 150 * UM}, {}, "adiabatic"),
    ("sensitivity: no trench", {"trench_depth": 0.0}, {}, "adiabatic"),
]


def run(geometry, grid_kw, top_bc):
    """Core-mean rise of each waveguide and the maximum rise, waveguide 4's heater at Q."""
    cs = column_section(6, [1, 3], top_bc=top_bc, **dict(load_preset("fyrillas2025")["geometry"], **geometry))
    grid = make_grid(cs, **grid_kw)
    T = Solver(cs, grid).solve([0.0, Q])  # waveguide 2's heater is present but off, as in Fig. 1
    return np.array([region_mean(grid, T, cs.rects[w]) for w in cs.waveguides]), float(T.max()), grid.kmap.size


def main():
    fig_ratio = FIG1C / FIG1C[3]
    out = Path(__file__).parent / "results" / "fyrillas_cross_section.csv"
    out.parent.mkdir(exist_ok=True)
    head = ["case", "cells", "dT_wg4_K", "dT_max_K"] + [f"ratio_wg{j}" for j in range(1, 7)]
    rows = [["published (Appendix A; Fig. 1c ratios)", "", PUBLISHED["dT_wg4_K"], PUBLISHED["dT_max_K"],
             *np.round(fig_ratio, 5)]]
    print(f"Q = {Q:.1f} W/m on waveguide 4. Fig. 1c ratios: " + " ".join(f"{r:.4f}" for r in fig_ratio))
    for label, geometry, grid_kw, top_bc in VARIANTS:
        dT, dT_max, cells = run(geometry, grid_kw, top_bc)
        ratio = dT / dT[3]
        rows.append([label, cells, round(dT[3], 4), round(dT_max, 4), *np.round(ratio, 5)])
        print(f"\n{label} ({cells} cells)")
        print(f"  waveguide 4: {dT[3]:.3f} K (published 9), maximum {dT_max:.3f} K (published 12.5)")
        print("  ratio to waveguide 4: " + " ".join(f"{r:.4f}" for r in ratio))
        print("  model / Fig. 1c:      " + " ".join(f"{m / f:.3f}" for m, f in zip(ratio, fig_ratio)))
    with out.open("w", newline="") as f:
        csv.writer(f).writerows([head, *rows])
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
