"""Layout sweeps: from pitch and trench depth to crosstalk and quantum-task errors."""
from __future__ import annotations

import numpy as np

from .geometry import column_section
from .mesh import BS, decompose, haar
from .meshxt import implement, section_matrices
from .metrics import (amplitude_fidelity, boson_distribution, hom_visibility, interferometer_error,
                      process_fidelity, tvd)

METHODS = ("none", "minpower", "diff", "extended")


def routed_beamsplitter(m: int) -> np.ndarray:
    """A 50:50 beamsplitter between modes 0 and m - 1, identity elsewhere: both photons cross the mesh."""
    T = np.eye(m, dtype=complex)
    T[np.ix_([0, m - 1], [0, m - 1])] = BS
    return T


def crosstalk(A: dict, m: int) -> dict:
    """For the heater nearest the middle of an even column: its phase on the unheated arm of its own MZI
    (one pitch away) and on the nearest other heated arm, as fractions of its own; and its P_pi."""
    ks = list(range(0, m - 1, 2))
    k = ks[len(ks) // 2]
    g = ks.index(k)
    own = A[0][k, g]
    return {"arm_coupling": A[0][k + 1, g] / own,
            "heater_coupling": max((A[0][kk, g] for kk in ks if kk != k), default=0.0) / own,
            "p_pi_W": np.pi / own}


def layout_metrics(preset: dict, m=6, samples=100, seed=0, methods=METHODS) -> dict:
    """Crosstalk of one layout and the errors it causes, averaged over `samples` Haar-random targets."""
    A = section_matrices(preset, m)
    row = crosstalk(A, m)
    # QKD: an interferometer arm one pitch from a heater set to pi picks up arm_coupling * pi of phase.
    row["qkd_error_at_pi"] = interferometer_error(np.pi * row["arm_coupling"])
    rng = np.random.default_rng(seed)
    targets = [haar(m, rng) for _ in range(samples)]
    meshes = [decompose(U) for U in targets]
    bs_mesh = decompose(routed_beamsplitter(m))
    ideal2 = [boson_distribution(U, [0, 1]) for U in targets]
    ideal3 = [boson_distribution(U, [0, 1, 2]) for U in targets]
    for method in methods:
        runs = [implement(mesh, A, method) for mesh in meshes]
        V = [v for v, _ in runs]
        row[f"{method}_amp_infidelity"] = 1 - np.mean([amplitude_fidelity(U, v) for U, v in zip(targets, V)])
        row[f"{method}_proc_infidelity"] = 1 - np.mean([process_fidelity(U, v) for U, v in zip(targets, V)])
        row[f"{method}_tvd2"] = np.mean([tvd(p, boson_distribution(v, [0, 1])) for p, v in zip(ideal2, V)])
        row[f"{method}_tvd3"] = np.mean([tvd(p, boson_distribution(v, [0, 1, 2])) for p, v in zip(ideal3, V)])
        row[f"{method}_hom_visibility"] = hom_visibility(implement(bs_mesh, A, method)[0], 0, m - 1, 0, m - 1)
        row[f"{method}_power_W"] = np.mean([w for _, w in runs])
    return row


def sweep(preset: dict, pitches, depths, m=6, samples=100, seed=0):
    """layout_metrics over a grid of pitch and trench depth (metres). Returns (rows, skipped), where
    skipped lists (pitch um, depth um, reason) for layouts that put a heater or core inside a trench."""
    rows, skipped = [], []
    for d in depths:
        for p in pitches:
            geometry = dict(preset["geometry"], pitch=p, trench_depth=d)
            try:
                column_section(m, list(range(m)), **geometry)
            except ValueError as e:
                skipped.append((round(p * 1e6, 6), round(d * 1e6, 6), str(e)))
                continue
            row = layout_metrics(dict(preset, geometry=geometry), m=m, samples=samples, seed=seed)
            rows.append({"pitch_um": round(p * 1e6, 6), "trench_depth_um": round(d * 1e6, 6),
                         "margin_um": round(geometry["margin"] * 1e6, 6), **row})
    return rows, skipped
