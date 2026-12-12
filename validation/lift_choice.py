"""When does the choice of 2 pi lifts matter? Greedy repair against the minimum-power integer program.

Six heaters in a row; each heats its neighbours by a fraction c and its next neighbours by c / 4.
2000 random targets per row of the table, uniform in [0, 2 pi). Then the same coupling read from
this repository's cross-sections, for comparison: heaters in a Clements column sit two pitches apart.

Run from the repository root: python -m validation.lift_choice
"""
import csv
from pathlib import Path

import numpy as np

from meshtherm.calibrate import solve_greedy, solve_minpower
from meshtherm.geometry import load_preset
from meshtherm.meshxt import section_matrices


def chain(n, c, own=25.0):
    A = np.diag(np.full(n, own))
    for d, f in ((1, c), (2, c / 4)):
        A += np.diag(np.full(n - d, own * f), d) + np.diag(np.full(n - d, own * f), -d)
    return A


def main():
    rows = [("heater_coupling", "any_lift", "lifts_differ", "mean_saving_where_differ")]
    for c in (0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40):
        A, rng = chain(6, c), np.random.default_rng(0)
        res = [(solve_greedy(A, t), solve_minpower(A, t)) for t in rng.uniform(0, 2 * np.pi, (2000, 6))]
        g = np.array([Pg.sum() for (Pg, _), _ in res])
        mp = np.array([Pm.sum() for _, (Pm, _) in res])
        lifted = np.mean([kg.any() for (_, kg), _ in res])
        differ = g - mp > 1e-9
        saving = np.mean((g - mp)[differ] / g[differ]) if differ.any() else 0.0
        rows.append((c, lifted, differ.mean(), saving))
        print(f"coupling {c:4.0%}: some lift in {lifted:5.1%}, lifts differ in {differ.mean():5.1%}, "
              f"min-power saves {saving:.1%} there")
    print("\nheater-to-heater and heater-to-lower-arm coupling in the 6-mode even column cross-section:")
    for label, over in (("preset", {}), ("no trench", {"trench_depth": 0.0}),
                        ("no trench, pitch 20 um", {"trench_depth": 0.0, "pitch": 20e-6})):
        p = load_preset("fyrillas2025")
        p["geometry"] = dict(p["geometry"], **over)
        A = section_matrices(p, 6)[0]
        print(f"  {label:24s} heater to heater {A[2, 0] / A[0, 0]:.2%}, heater to lower arm {A[1, 0] / A[0, 0]:.2%}")
    out = Path(__file__).parent / "results" / "lift_choice.csv"
    with out.open("w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
