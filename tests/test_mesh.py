import numpy as np
import pytest

from meshtherm.mesh import Mesh, clements_slots, decompose, haar, mzi, unitary


def test_mzi_is_unitary():
    rng = np.random.default_rng(0)
    for theta, phi in rng.uniform(0, 2 * np.pi, size=(50, 2)):
        T = mzi(theta, phi)
        assert np.allclose(T.conj().T @ T, np.eye(2), atol=1e-14)


@pytest.mark.parametrize("m", [2, 3, 5, 6, 12])
def test_decompose_rebuilds(m):
    rng = np.random.default_rng(m)
    for _ in range(5):
        U = haar(m, rng)
        assert np.abs(unitary(decompose(U)) - U).max() < 1e-10


@pytest.mark.parametrize("U", [np.eye(5), np.eye(4)[[1, 0, 3, 2]], np.roll(np.eye(5), 1, axis=0),
                               np.diag(np.exp(1j * np.arange(6))), np.eye(2)])
def test_decompose_degenerate(U):
    # Zero pivots everywhere: the nulling angles come from atan2(0, 0) and must still rebuild U.
    assert np.abs(unitary(decompose(U)) - U).max() < 1e-10


@pytest.mark.parametrize("m", range(2, 13))
def test_slots_rectangular(m):
    slots = clements_slots(m)
    assert len(slots) == m * (m - 1) // 2 == len(set(slots))
    assert max(c for c, _ in slots) < m
    assert all(k % 2 == c % 2 and 0 <= k < m - 1 for c, k in slots)


def test_induced_zero_is_noop():
    mesh = decompose(haar(6, np.random.default_rng(3)))
    zeros = {(c, stage, mode): 0.0 for c in range(6) for stage in ("ext", "int") for mode in range(6)}
    assert np.allclose(unitary(mesh, zeros), unitary(mesh), atol=1e-14)


def test_induced_on_controlled_mode_adds_to_its_phase():
    mesh = decompose(haar(5, np.random.default_rng(4)))
    i = 4
    c, k = mesh.slots[i]
    for stage, field in (("ext", "phi"), ("int", "theta")):
        shifted = Mesh(mesh.m, mesh.slots, mesh.theta.copy(), mesh.phi.copy(), mesh.out_phase)
        getattr(shifted, field)[i] += 0.3
        assert np.allclose(unitary(mesh, {(c, stage, k): 0.3}), unitary(shifted), atol=1e-14)
