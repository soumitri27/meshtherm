from itertools import permutations

import numpy as np
import pytest

from meshtherm.mesh import BS, haar
from meshtherm.metrics import (amplitude_fidelity, boson_distribution, hom_visibility, interferometer_error,
                               permanent, process_fidelity, tvd)


def test_permanent_matches_brute_force():
    rng = np.random.default_rng(0)
    M = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    brute = sum(np.prod([M[i, s[i]] for i in range(4)]) for s in permutations(range(4)))
    assert permanent(M) == pytest.approx(brute, rel=1e-12)


def test_boson_probabilities_sum_to_one():
    U = haar(5, np.random.default_rng(1))
    p = boson_distribution(U, [0, 1, 3])
    assert len(p) == 35  # 3 photons in 5 modes, bunched patterns included
    assert sum(p.values()) == pytest.approx(1.0, abs=1e-12)


def test_single_photon_is_born_rule():
    U = haar(4, np.random.default_rng(2))
    p = boson_distribution(U, [2])
    for j in range(4):
        occ = tuple(int(i == j) for i in range(4))
        assert p[occ] == pytest.approx(abs(U[j, 2]) ** 2, rel=1e-12)


def test_hom():
    assert hom_visibility(BS, 0, 1, 0, 1) == pytest.approx(1.0, abs=1e-12)
    # Through the identity the photons never meet: no interference.
    assert hom_visibility(np.eye(2), 0, 1, 0, 1) == pytest.approx(0.0, abs=1e-12)


def test_tvd_and_fidelities():
    p = {(1, 0): 0.3, (0, 1): 0.7}
    assert tvd(p, dict(p)) == 0.0
    assert tvd(p, {(1, 0): 1.0}) == pytest.approx(0.7)
    U = haar(6, np.random.default_rng(3))
    assert amplitude_fidelity(U, U) == pytest.approx(1.0, abs=1e-12)
    assert process_fidelity(U, np.exp(0.4j) * U) == pytest.approx(1.0, abs=1e-12)
    assert interferometer_error(np.pi) == pytest.approx(1.0) and interferometer_error(0.0) == 0.0
