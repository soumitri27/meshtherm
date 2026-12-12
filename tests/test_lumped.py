import numpy as np
import pytest

from meshtherm.lumped import (eq36_dT, extract_cw, extract_gss_approx, extract_gss_exact, nn_ratio,
                              pair_dT)

# Gurses et al., arXiv:2206.04525v2, Section III test structure.
G, F_C, P_PI, P_PI1 = 62.8e-6, 56.8e3, 10.6e-3, 62.6e-3


def test_eq36_closed_form_random_points():
    rng = np.random.default_rng(1)
    for P1, R, Rss in rng.uniform([1e-3, 1e3, 1e3], [1.0, 1e6, 1e7], size=(1000, 3)):
        assert eq36_dT(P1, R, Rss) == pytest.approx(pair_dT(P1, R, Rss), rel=1e-12)


def test_eq36_closed_form_symbolic():
    sp = pytest.importorskip("sympy")
    P1, R, Rss = sp.symbols("P1 R R_SS", positive=True)
    assert sp.simplify(eq36_dT(P1, R, Rss) - pair_dT(P1, R, Rss)) == 0


def test_cw_440():
    assert extract_cw(G, F_C) == pytest.approx(440e-12, abs=1e-12)


def test_gss_457():
    assert extract_gss_exact(G, P_PI, P_PI1) == pytest.approx(4.57e-6, abs=0.02e-6)


def test_gss_approx_differs():
    assert extract_gss_approx(G, P_PI, P_PI1) == pytest.approx(3.54e-6, abs=0.02e-6)


def test_nn_ratio_matches_power_ratio():
    assert nn_ratio(G, extract_gss_exact(G, P_PI, P_PI1)) == pytest.approx(P_PI / P_PI1, rel=1e-12)
    assert P_PI / P_PI1 == pytest.approx(0.169, abs=5e-4)
