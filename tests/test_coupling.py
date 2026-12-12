import numpy as np
import pytest

from meshtherm.coupling import coupling_matrix, p_pi, phase_matrix
from meshtherm.geometry import column_section, load_preset


def test_K_positive_and_diagonal_largest():
    # Fyrillas Fig. 1 column: controlled phase shifters on waveguides 2 and 4 (indices 1, 3).
    cs = column_section(6, [1, 3], **load_preset("fyrillas2025")["geometry"])
    K = coupling_matrix(cs)
    assert K.shape == (6, 2)
    assert (K > 0).all()
    assert K[:, 0].argmax() == 1 and K[:, 1].argmax() == 3
    # Heat from waveguide 4's heater falls off on both sides.
    assert K[3, 1] > K[2, 1] > K[1, 1] > K[0, 1]
    assert K[3, 1] > K[4, 1] > K[5, 1]


def test_A_scaling():
    # A coupling of 9 K at 50.4 W/m, with dn/dT fitted to 2 pi at 9 K over 5 mm, must put
    # 2 pi at 50.4 W/m x 5 mm = 252 mW whatever the heater length (Fyrillas, Appendix A).
    L = 5e-3
    dn_dT = 925e-9 / (L * 9.0)
    A = phase_matrix(np.array([[9.0 / 50.4]]), 925e-9, dn_dT)
    assert 2 * p_pi(A, 0, 0) == pytest.approx(0.252, rel=1e-12)
