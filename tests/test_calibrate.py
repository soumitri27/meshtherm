import numpy as np
import pytest

from meshtherm.calibrate import solve_budget, solve_greedy, solve_minpower, wrap
from meshtherm.geometry import load_preset
from meshtherm.mesh import Mesh, clements_slots, unitary
from meshtherm.meshxt import implement, section_matrices
from meshtherm.metrics import amplitude_fidelity, process_fidelity


def chain(n, own=25.0, nn=0.02, nnn=0.004):
    """rad/W crosstalk between n heaters in a row: nearest and next-nearest neighbour fractions."""
    A = np.diag(np.full(n, own))
    for d, f in ((1, nn), (2, nnn)):
        A += np.diag(np.full(n - d, own * f), d) + np.diag(np.full(n - d, own * f), -d)
    return A


def random_mesh(m, rng):
    slots = clements_slots(m)
    return Mesh(m, slots, rng.uniform(0, 2 * np.pi, len(slots)), rng.uniform(0, 2 * np.pi, len(slots)), np.zeros(m))


@pytest.mark.parametrize("nn", [0.02, 0.15])
def test_lifts_terminate_nonnegative_and_hit_targets(nn):
    A = chain(6, nn=nn, nnn=nn / 4)
    rng = np.random.default_rng(0)
    for t in rng.uniform(0, 2 * np.pi, (500, 6)):
        for solve in (solve_greedy, solve_minpower):
            P, k = solve(A, t)
            assert P.min() >= 0
            assert np.abs(wrap(A @ P - t)).max() < 1e-9


@pytest.mark.parametrize("nn", [0.02, 0.15])
def test_minpower_never_worse_than_greedy(nn):
    A = chain(6, nn=nn, nnn=nn / 4)
    rng = np.random.default_rng(1)
    gaps = [solve_greedy(A, t)[0].sum() - solve_minpower(A, t)[0].sum() for t in rng.uniform(0, 2 * np.pi, (500, 6))]
    assert min(gaps) > -1e-12


def test_budget_loose_returns_exact_solution():
    A, t = chain(4), np.array([0.05, 3.0, 6.0, 1.0])
    P, k = solve_minpower(A, t)
    Pb, kb, res = solve_budget(A, t, budget=P.sum() * 1.01)
    assert np.allclose(Pb, P) and (kb == k).all() and res == 0.0


def test_budget_tight_is_feasible_and_beats_scaling():
    A, t = chain(4), np.array([0.05, 3.0, 6.0, 1.0])
    P, _ = solve_minpower(A, t)
    budget = 0.6 * P.sum()
    Pb, _, res = solve_budget(A, t, budget)
    assert Pb.min() >= 0 and Pb.sum() <= budget * (1 + 1e-9)
    assert 0 < res <= np.linalg.norm(wrap(A @ (0.6 * P) - t)) + 1e-12


def own_arm_matrices(m, own=25.0, controlled=0.0):
    """Heat reaches only the heated arms: each heater's own (own) and the other heated arms (controlled)."""
    A = {}
    for p in (0, 1):
        ks = list(range(p, m - 1, 2))
        A[p] = np.zeros((m, len(ks)))
        for g, k in enumerate(ks):
            A[p][ks, g] = controlled
            A[p][k, g] = own
    return A


def test_no_crosstalk_gives_unit_fidelity():
    mesh = random_mesh(6, np.random.default_rng(2))
    for method in ("none", "greedy", "minpower", "diff", "extended"):
        U, power = implement(mesh, own_arm_matrices(6), method)
        assert np.abs(U - unitary(mesh)).max() < 1e-12


def test_restricted_cancels_crosstalk_between_heated_arms():
    mesh = random_mesh(6, np.random.default_rng(5))
    A = own_arm_matrices(6, controlled=1.5)
    for method in ("greedy", "minpower", "diff", "extended"):
        assert np.abs(implement(mesh, A, method)[0] - unitary(mesh)).max() < 1e-9
    assert np.abs(implement(mesh, A, "none")[0] - unitary(mesh)).max() > 1e-3


def test_diff_cancels_heat_on_the_lower_arm():
    # One MZI; its heater also warms the lower arm. Only the arm difference matters (up to a global phase).
    mesh = random_mesh(2, np.random.default_rng(6))
    A = {0: np.array([[25.0], [0.5]]), 1: np.zeros((2, 0))}
    assert process_fidelity(unitary(mesh), implement(mesh, A, "diff")[0]) == pytest.approx(1.0, abs=1e-12)
    assert process_fidelity(unitary(mesh), implement(mesh, A, "minpower")[0]) < 1 - 1e-6


def test_extended_matches_the_target_up_to_output_phases():
    # No trenches, so heat reaches the unheated arms. Carrying each MZI's common phase into the next
    # column leaves only output phases, which intensity and photon-counting measurements cannot see.
    preset = load_preset("fyrillas2025")
    A = section_matrices(dict(preset, geometry=dict(preset["geometry"], trench_depth=0.0, margin=300e-6)), 6)
    for seed in (8, 9):
        mesh = random_mesh(6, np.random.default_rng(seed))
        U = unitary(mesh)
        D = implement(mesh, A, "extended")[0] @ U.conj().T
        assert np.abs(D - np.diag(np.diag(D))).max() < 1e-9 and np.allclose(np.abs(np.diag(D)), 1, atol=1e-9)
        Dd = implement(mesh, A, "diff")[0] @ U.conj().T  # each MZI exact, but the phases between them are not
        assert np.abs(Dd - np.diag(np.diag(Dd))).max() > 1e-4


def test_budget_caps_every_cross_section():
    mesh = random_mesh(4, np.random.default_rng(7))
    A = own_arm_matrices(4, controlled=1.0)
    for method in ("minpower", "extended"):
        _, free = implement(mesh, A, method)
        _, capped = implement(mesh, A, method, budget=0.05)
        assert capped < free and capped <= 0.05 * 2 * 4 * (1 + 1e-9)  # 4 columns, 2 cross-sections each
    with pytest.raises(ValueError):
        implement(mesh, A, "none", budget=0.05)


def test_preset_section_matrices():
    A = section_matrices(load_preset("fyrillas2025"), 6)
    assert A[0].shape == (6, 3) and A[1].shape == (6, 2)
    mesh = random_mesh(6, np.random.default_rng(3))
    for method in ("none", "greedy", "minpower", "diff"):
        U, power = implement(mesh, A, method)
        assert 0.99 < amplitude_fidelity(unitary(mesh), U) < 1 and power > 0
