"""How far an implemented unitary V is from the target U, in the terms each quantum task cares about."""
from __future__ import annotations

from collections import Counter
from itertools import combinations_with_replacement
from math import factorial, prod

import numpy as np


def amplitude_fidelity(U, V) -> float:
    """Fyrillas et al., Eq. (2): Tr(|U|^T |V|) / m, absolute values taken element-wise."""
    return float(np.sum(np.abs(U) * np.abs(V)) / len(U))


def process_fidelity(U, V) -> float:
    """|Tr(U^H V)|^2 / m^2; blind to a global phase."""
    return float(abs(np.trace(np.conj(U).T @ V)) ** 2 / len(U) ** 2)


def permanent(M) -> complex:
    """Ryser's formula, O(2^n n^2): fine for the few-photon cases used here."""
    M = np.asarray(M)
    n = len(M)
    total = 0
    for mask in range(1, 1 << n):
        cols = [j for j in range(n) if mask >> j & 1]
        total += (-1) ** len(cols) * np.prod(M[:, cols].sum(axis=1))
    return (-1) ** n * total if n else 1


def boson_distribution(U, inputs) -> dict[tuple[int, ...], float]:
    """Output probabilities for indistinguishable photons entering modes `inputs` (repeats allowed),
    over every occupation pattern: |Perm(U_ST)|^2 / (prod s_i! prod t_j!)."""
    U = np.asarray(U)
    m = len(U)
    t_fact = prod(factorial(c) for c in Counter(inputs).values())
    out = {}
    for rows in combinations_with_replacement(range(m), len(inputs)):
        occ = tuple(rows.count(j) for j in range(m))
        out[occ] = abs(permanent(U[np.ix_(rows, inputs)])) ** 2 / (prod(map(factorial, occ)) * t_fact)
    return out


def tvd(p: dict, q: dict) -> float:
    """Total variation distance between two distributions given as {outcome: probability}."""
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in p.keys() | q.keys())


def hom_visibility(U, a, b, c, d) -> float:
    """Photons in a and b, coincidence at c and d: 1 - P(indistinguishable) / P(distinguishable)."""
    x, y = U[c, a] * U[d, b], U[c, b] * U[d, a]
    return float(1 - abs(x + y) ** 2 / (abs(x) ** 2 + abs(y) ** 2))


def interferometer_error(delta) -> float:
    """Error probability of a two-path interferometer (e.g. a QKD phase or time-bin analyser)
    biased by a phase delta: (1 - cos delta) / 2."""
    return float(np.sin(delta / 2) ** 2)
