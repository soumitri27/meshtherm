"""Why arm-difference calibration wins on uniform random phases but loses on Haar-random targets.

Fyrillas et al. (Fig. 1d) draw every phase uniformly from [0, 2 pi). A Clements decomposition of a
Haar-random unitary returns internal phases theta below pi. This script programs six kinds of target
through the same crosstalk and swaps the internal (theta) and external (phi) phases between them, to show
which phases decide whether "diff" beats "none". Side walls 300 um out, as in the layout sweep.

Run from the repository root: python -m validation.target_phases
"""
import csv
from pathlib import Path

import numpy as np

from meshtherm.geometry import load_preset
from meshtherm.mesh import Mesh, clements_slots, decompose, haar, unitary
from meshtherm.meshxt import implement, section_matrices
from meshtherm.metrics import amplitude_fidelity

UM = 1e-6
M, N, SEED = 6, 150, 7
METHODS = ("none", "diff", "extended")
LAYOUTS = [(0, 25), (200, 25), (200, 45)]  # trench depth, pitch (um)


def main():
    rng = np.random.default_rng(SEED)
    slots = clements_slots(M)
    uniform = lambda lo, hi: rng.uniform(lo, hi, len(slots))
    H = [decompose(haar(M, rng)) for _ in range(N)]
    U = [Mesh(M, slots, uniform(0, 2 * np.pi), uniform(0, 2 * np.pi), np.zeros(M)) for _ in range(N)]
    sets = {
        "Haar targets": H,
        "uniform phases": U,
        "Haar phi, uniform theta": [Mesh(M, slots, u.theta, h.phi, h.out_phase) for h, u in zip(H, U)],
        "uniform phi, Haar theta": [Mesh(M, slots, h.theta, u.phi, u.out_phase) for h, u in zip(H, U)],
        "theta uniform in [0, pi)": [Mesh(M, slots, uniform(0, np.pi), u.phi, u.out_phase) for u in U],
        "theta uniform in [pi, 2 pi)": [Mesh(M, slots, uniform(np.pi, 2 * np.pi), u.phi, u.out_phase) for u in U],
    }
    theta_max = max(m.theta.max() for m in H)
    print(f"{N} targets per set, seed {SEED}; largest theta from decompose(): {theta_max:.3f} rad (pi = {np.pi:.3f})")
    p = load_preset("fyrillas2025")
    rows = [("trench_depth_um", "pitch_um", "targets", *(f"{m}_amp_infidelity" for m in METHODS))]
    for depth, pitch in LAYOUTS:
        g = dict(p["geometry"], pitch=pitch * UM, trench_depth=depth * UM, margin=300 * UM)
        A = section_matrices(dict(p, geometry=g), M)
        print(f"\ntrench {depth} um, pitch {pitch} um: amplitude infidelity, " + " / ".join(METHODS))
        for name, meshes in sets.items():
            r = [np.mean([1 - amplitude_fidelity(unitary(m), implement(m, A, method)[0]) for m in meshes])
                 for method in METHODS]
            rows.append((depth, pitch, name, *r))
            verdict = "diff beats none" if r[1] < r[0] else "none beats diff"
            print(f"  {name:28s} " + " / ".join(f"{100 * v:.4f}%" for v in r) + f"   {verdict}")
    out = Path(__file__).parent / "results" / "target_phases.csv"
    with out.open("w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
