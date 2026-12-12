"""Rectangular (Clements) mesh of Mach-Zehnder interferometers.

MZI convention: mzi(theta, phi) = BS diag(e^{i theta}, 1) BS diag(e^{i phi}, 1), with
BS = [[1, 1j], [1j, 1]] / sqrt(2). Both phase shifters sit on the upper (lower-index) arm: phi is the
external stage, met first, and theta the internal stage between the two beamsplitters. Column c holds
MZIs on modes (k, k + 1) for k = c % 2, c % 2 + 2, ... The decomposition is the nulling scheme of
Clements et al., Optica 3, 1460 (2016), rewritten for this convention.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BS = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
STAGES = ("ext", "int")


def mzi(theta, phi) -> np.ndarray:
    return BS @ np.diag([np.exp(1j * theta), 1]) @ BS @ np.diag([np.exp(1j * phi), 1])


@dataclass
class Mesh:
    m: int
    slots: list[tuple[int, int]]  # (column, k): one MZI on modes k, k + 1
    theta: np.ndarray  # internal phase per slot
    phi: np.ndarray  # external phase per slot
    out_phase: np.ndarray  # phase screen after the last column, one per mode


def clements_slots(m: int) -> list[tuple[int, int]]:
    return [(c, k) for c in range(m) for k in range(c % 2, m - 1, 2)]


def haar(m: int, rng: np.random.Generator) -> np.ndarray:
    """Haar-random unitary (QR of a complex Gaussian matrix with the phases of R removed)."""
    Q, R = np.linalg.qr((rng.standard_normal((m, m)) + 1j * rng.standard_normal((m, m))) / np.sqrt(2))
    d = np.diag(R)
    return Q * (d / np.abs(d))


def decompose(U) -> Mesh:
    U = np.array(U, dtype=complex)
    m = len(U)
    right, left = [], []  # (k, theta, phi) in the order applied
    for i in range(1, m):
        if i % 2:  # column operations U -> U T^-1, nulling U[m-1-j, k]
            for j in range(i):
                r, k = m - 1 - j, i - 1 - j
                theta = 2 * np.arctan2(abs(U[r, k + 1]), abs(U[r, k]))
                phi = np.angle(-U[r, k] * np.conj(U[r, k + 1]))
                U[:, k:k + 2] = U[:, k:k + 2] @ mzi(theta, phi).conj().T
                right.append((k, theta, phi))
        else:  # row operations U -> T U, nulling U[k+1, j-1]
            for j in range(1, i + 1):
                col, k = j - 1, m + j - i - 2
                theta = 2 * np.arctan2(abs(U[k, col]), abs(U[k + 1, col]))
                phi = np.angle(U[k + 1, col] * np.conj(U[k, col]))
                U[k:k + 2] = mzi(theta, phi) @ U[k:k + 2]
                left.append((k, theta, phi))
    # Now L_p..L_1 U0 R_1^-1..R_q^-1 = D. Move each L^-1 through D: T(theta, phi)^H D = D' T(theta, phi').
    d = np.diag(U).copy()
    pushed = []
    for k, theta, phi in reversed(left):
        pushed.append((k, theta, np.angle(d[k] / d[k + 1])))
        d[k], d[k + 1] = -np.exp(-1j * (theta + phi)) * d[k + 1], -np.exp(-1j * theta) * d[k + 1]
    # U0 = D' L'_1..L'_p R_q..R_1: from the input side that is R_1..R_q, then L'_p..L'_1.
    slots = clements_slots(m)
    index = {s: n for n, s in enumerate(slots)}
    th, ph = np.zeros(len(slots)), np.zeros(len(slots))
    last = [-1] * m
    for k, theta, phi in right + pushed:  # earliest column free on both modes, with the right parity
        c = max(last[k], last[k + 1]) + 1
        c += (c - k) % 2
        if (c, k) not in index:
            raise RuntimeError("decomposition does not fit the rectangular mesh")
        th[index[c, k]], ph[index[c, k]] = theta, phi
        last[k] = last[k + 1] = c
    return Mesh(m, slots, th, ph, np.angle(d))


def unitary(mesh: Mesh, induced: dict | None = None) -> np.ndarray:
    """Transfer matrix. `induced` maps (column, stage, mode) to an extra phase, stage in ("ext", "int")."""
    m = mesh.m
    extra = np.zeros((m, 2, m))
    for (c, stage, mode), v in (induced or {}).items():
        extra[c, STAGES.index(stage), mode] += v
    U = np.eye(m, dtype=complex)
    for c in range(m):
        here = [(k, n) for n, (cc, k) in enumerate(mesh.slots) if cc == c]
        for s, field in enumerate((mesh.phi, mesh.theta)):
            phase = extra[c, s].copy()
            for k, n in here:
                phase[k] += field[n]
            U = np.exp(1j * phase)[:, None] * U
            for k, _ in here:
                U[k:k + 2] = BS @ U[k:k + 2]
    return np.exp(1j * mesh.out_phase)[:, None] * U
