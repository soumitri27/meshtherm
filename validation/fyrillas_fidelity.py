"""Fyrillas et al., arXiv:2506.05988, Fig. 1d: amplitude fidelity of a 6-mode Clements mesh.

Published: 99.3 % average amplitude fidelity over 2000 configurations, every controlled phase uniform in
[0, 2 pi), when only the crosstalk between controlled phase shifters is compensated (restricted model)
and heat flows only within each cross-section. Here the same protocol runs on this repository's
crosstalk matrices for each calibration method; all methods see the same 2000 configurations.

Run from the repository root: python -m validation.fyrillas_fidelity
"""
import csv
from pathlib import Path

import numpy as np

from meshtherm.geometry import load_preset
from meshtherm.mesh import Mesh, clements_slots, unitary
from meshtherm.meshxt import implement, section_matrices
from meshtherm.metrics import amplitude_fidelity

UM = 1e-6
M, N_CONFIGS, SEED = 6, 2000, 2026
PUBLISHED = 0.993
METHODS = ("none", "greedy", "minpower", "diff", "extended")
VARIANTS = [
    ("preset", {}),
    ("top isothermal", {"top_bc": "isothermal"}),
    ("wide domain: margin 300 um", {"margin": 300 * UM}),
    ("pitch 43 um", {"pitch": 43 * UM}),
    ("sensitivity: trench 175 um", {"trench_depth": 175 * UM}),
    ("sensitivity: no trench", {"trench_depth": 0.0}),
]


def main():
    rng = np.random.default_rng(SEED)
    slots = clements_slots(M)
    meshes = [Mesh(M, slots, rng.uniform(0, 2 * np.pi, len(slots)), rng.uniform(0, 2 * np.pi, len(slots)), np.zeros(M))
              for _ in range(N_CONFIGS)]
    targets = [unitary(mesh) for mesh in meshes]
    rows = [("variant", "method", "mean_F_a", "std_F_a", "mean_power_W", "published_F_a_restricted")]
    print(f"{N_CONFIGS} configurations, seed {SEED}; published restricted-model average {PUBLISHED:.1%}")
    for label, over in VARIANTS:
        preset = load_preset("fyrillas2025")
        preset["geometry"] = dict(preset["geometry"], **over)
        A = section_matrices(preset, M)
        F, W = {}, {}
        for method in METHODS:
            runs = [implement(mesh, A, method) for mesh in meshes]
            F[method] = np.array([amplitude_fidelity(U0, U) for U0, (U, _) in zip(targets, runs)])
            W[method] = np.array([w for _, w in runs])
            rows.append((label, method, F[method].mean(), F[method].std(), W[method].mean(),
                         PUBLISHED if method in ("greedy", "minpower") else ""))
        differ = np.abs(W["greedy"] - W["minpower"]) > 1e-9
        print(f"\n{label}")
        for method in METHODS:
            print(f"  {method:9s} F_a {F[method].mean():.4%} (sd {F[method].std():.2%})  power {W[method].mean():.3f} W")
        print(f"  greedy and min-power lifts differ in {differ.mean():.1%} of configurations", end="")
        if differ.any():
            saved = (W["greedy"] - W["minpower"])[differ]
            gain = (F["minpower"] - F["greedy"])[differ]
            print(f"; there min-power saves {saved.mean():.3f} W and changes F_a by {gain.mean():+.3%} on average")
        else:
            print()
    out = Path(__file__).parent / "results" / "fyrillas_fidelity.csv"
    with out.open("w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
