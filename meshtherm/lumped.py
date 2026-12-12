"""Lumped thermal model of Gurses et al., arXiv:2206.04525v2 (IEEE JSTQE 2022), Section II.

Nodes: heater H, waveguide W, substrate S and an ideal sink E. Section II-B sets G = G_SW = G_SH and
keeps only first-order crosstalk, through G_SS^(1). Below, R = 1/G and R_SS = 1/G_SS^(1).
Plain arithmetic only, so the functions also accept SymPy symbols.
"""
from __future__ import annotations

import math


def extract_cw(G, f_c):
    """Eq. (35): C_W = (5/2) G tau, with tau = 1 / (2 pi f_c) from the measured bandwidth."""
    return 2.5 * G / (2 * math.pi * f_c)


def eq36_dT(P1, R, R_SS):
    """Eq. (36) as printed: the waveguide rise when only the neighbouring heater runs, at P1."""
    Rx = 2 * R + R_SS
    num = 4 * R**4 * Rx + 12 * R**3 * Rx**2 + 9 * R**2 * Rx**3
    den = 4 * (8 * R**5 * Rx + 28 * R**4 * Rx**2 + 30 * R**3 * Rx**3 + 9 * R**2 * Rx**4)
    return P1 * R**2 * num / den


def pair_dT(P1, R, R_SS):
    """Eq. (36) reduced: R^2 R_X (2R + 3 R_X)^2 is common to both sides and cancels."""
    return P1 * R**2 / (4 * (R_SS + 4 * R))


def extract_gss_exact(G, P_pi, P_pi1):
    """G_SS^(1) from Eq. (36) with Delta T_pi = P_pi / (12 G) (Eq. 12): G / (3 P_pi1 / P_pi - 4)."""
    return G / (3 * P_pi1 / P_pi - 4)


def extract_gss_approx(G, P_pi, P_pi1):
    """Eq. (38), for R_SS >> R: 1/G_SS^(1) = P_pi1 / (4 G^2 Delta T_pi) = 3 P_pi1 / (G P_pi)."""
    return G * P_pi / (3 * P_pi1)


def nn_ratio(G, G_SS1):
    """Rise of a waveguide from its neighbour's heater over the rise from its own, equal power."""
    R, R_SS = 1 / G, 1 / G_SS1
    return 3 * R / (4 * R + R_SS)


def gurses_table():
    """Rows of (quantity, this code, paper, where): extraction from the Section III test structure."""
    G, f_c, P_pi, P_pi1 = 62.8e-6, 56.8e3, 10.6e-3, 62.6e-3  # Section III
    g_ss = extract_gss_exact(G, P_pi, P_pi1)
    return [
        ("C_W (pJ/K), Eq. 35 from G and the 56.8 kHz bandwidth", extract_cw(G, f_c) * 1e12, 440.0, "Sec. III"),
        ("Delta T_pi (K), Eq. 12", P_pi / (12 * G), None, "derived"),
        ("G_SS^(1) (uW/K), Eq. 36 in closed form", g_ss * 1e6, 4.57, "Sec. III"),
        ("G_SS^(1) (uW/K), Eq. 38 approximation", extract_gss_approx(G, P_pi, P_pi1) * 1e6, None, "not stated"),
        ("nearest-neighbour ratio 3R / (4R + R_SS)", nn_ratio(G, g_ss), P_pi / P_pi1, "P_pi / P_pi^(1)"),
    ]
