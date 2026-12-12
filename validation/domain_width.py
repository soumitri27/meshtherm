"""How far out the insulated side walls must sit.

An insulated side acts as a mirror and returns heat to the chip. The fyrillas2025 preset puts the walls
13.5 um outside the outer waveguides, as read from Fyrillas et al.'s Fig. 8; this script compares that
with 300 and 600 um for the heater nearest the middle of an even column of a 6-mode mesh.

Run from the repository root: python -m validation.domain_width
"""
import csv
from pathlib import Path

from meshtherm.geometry import load_preset
from meshtherm.meshxt import section_matrices
from meshtherm.sweep import crosstalk

UM = 1e-6
M = 6
LAYOUTS = [(0, 25), (0, 60), (200, 25), (200, 60)]  # trench depth, pitch (um)
MARGINS = (13.5, 300, 600)  # um


def main():
    p = load_preset("fyrillas2025")
    rows = [("trench_depth_um", "pitch_um", "margin_um", "arm_coupling", "heater_coupling", "p_pi_W")]
    for depth, pitch in LAYOUTS:
        print(f"trench {depth} um, pitch {pitch} um")
        for margin in MARGINS:
            g = dict(p["geometry"], pitch=pitch * UM, trench_depth=depth * UM, margin=margin * UM)
            c = crosstalk(section_matrices(dict(p, geometry=g), M), M)
            rows.append((depth, pitch, margin, c["arm_coupling"], c["heater_coupling"], c["p_pi_W"]))
            print(f"  margin {margin:5g} um: unheated arm {100 * c['arm_coupling']:.3f} %, "
                  f"nearest heated arm {100 * c['heater_coupling']:.3f} %, P_pi {1e3 * c['p_pi_W']:.1f} mW")
    out = Path(__file__).parent / "results" / "domain_width.csv"
    with out.open("w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
