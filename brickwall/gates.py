"""Library of 3-qubit target gates (big-endian, |q0 q1 q2>).

Each gate is defined once as a function of a tiny "number backend" so that the
same definition yields (a) a float numpy matrix and (b) a rigorous interval
enclosure (via mpmath's interval arithmetic) for the Krawczyk certification.
"""
from __future__ import annotations

import numpy as np
import mpmath

DIM = 8


class _Float:
    one = 1.0
    zero = 0.0
    i = 1j

    @staticmethod
    def sqrt(x):
        return float(np.sqrt(x))

    @staticmethod
    def cos(x):
        return float(np.cos(x))

    @staticmethod
    def sin(x):
        return float(np.sin(x))

    pi = float(np.pi)


class _Interval:
    one = mpmath.iv.mpf(1)
    zero = mpmath.iv.mpf(0)
    i = mpmath.iv.mpc(0, 1)
    sqrt = staticmethod(mpmath.iv.sqrt)
    cos = staticmethod(mpmath.iv.cos)
    sin = staticmethod(mpmath.iv.sin)
    pi = mpmath.iv.pi


def _basis_index(q0, q1, q2):
    return 4 * q0 + 2 * q1 + q2


def _controlled_controlled(nb, V):
    """CC-V with controls on qubits 0,1 and 2x2 target block V on qubit 2."""
    M = [[nb.zero] * DIM for _ in range(DIM)]
    for k in range(6):
        M[k][k] = nb.one
    M[6][6], M[6][7] = V[0][0], V[0][1]
    M[7][6], M[7][7] = V[1][0], V[1][1]
    return M


def _permutation(nb, perm):
    M = [[nb.zero] * DIM for _ in range(DIM)]
    for src, dst in enumerate(perm):
        M[dst][src] = nb.one
    return M


def _definitions(nb):
    o, z, i = nb.one, nb.zero, nb.i
    X = [[z, o], [o, z]]
    Z = [[o, z], [z, -o]]
    S = [[o, z], [z, i]]
    H = [[o / nb.sqrt(2), o / nb.sqrt(2)], [o / nb.sqrt(2), -o / nb.sqrt(2)]]
    th = nb.pi / 3
    Rx = [[nb.cos(th / 2), -i * nb.sin(th / 2)], [-i * nb.sin(th / 2), nb.cos(th / 2)]]
    iRx = [[i * Rx[0][0], i * Rx[0][1]], [i * Rx[1][0], i * Rx[1][1]]]

    gates = {}
    gates["Toffoli"] = _controlled_controlled(nb, X)
    gates["CCZ"] = _controlled_controlled(nb, Z)
    gates["CCS"] = _controlled_controlled(nb, S)
    gates["CCH"] = _controlled_controlled(nb, H)
    gates["CCRx(pi/3)"] = _controlled_controlled(nb, Rx)
    gates["Deutsch(pi/3)"] = _controlled_controlled(nb, iRx)
    # Fredkin: control 0, swap qubits 1,2  (|101> <-> |110>)
    perm = list(range(DIM))
    perm[_basis_index(1, 0, 1)], perm[_basis_index(1, 1, 0)] = _basis_index(1, 1, 0), _basis_index(1, 0, 1)
    gates["Fredkin"] = _permutation(nb, perm)
    # Peres: Toffoli(0,1 -> 2) followed by CNOT(0 -> 1)
    perm = list(range(DIM))
    for q0 in range(2):
        for q1 in range(2):
            for q2 in range(2):
                t = q2 ^ (q0 & q1)
                c = q1 ^ q0
                perm[_basis_index(q0, q1, q2)] = _basis_index(q0, c, t)
    gates["Peres"] = _permutation(nb, perm)
    # Margolus (relative-phase Toffoli): Toffoli with a -1 phase on |101>
    M = _controlled_controlled(nb, X)
    k = _basis_index(1, 0, 1)
    M[k][k] = -o
    gates["Margolus"] = M
    # Qiskit-style RCCX (another relative-phase Toffoli, 3 CNOTs)
    M = [[z] * DIM for _ in range(DIM)]
    for k in range(DIM):
        M[k][k] = o
    M[_basis_index(1, 0, 1)][_basis_index(1, 0, 1)] = -o
    M[6][6] = z
    M[7][7] = z
    M[6][7] = -i
    M[7][6] = i
    gates["RCCX"] = M
    return gates


GATE_NAMES = list(_definitions(_Float).keys())


def gate_matrix(name: str) -> np.ndarray:
    return np.array(_definitions(_Float)[name], dtype=complex)


def gate_interval_bounds(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(re_lo, re_hi, im_lo, im_hi) float arrays enclosing the exact gate."""
    M = _definitions(_Interval)[name]
    re_lo = np.zeros((DIM, DIM)); re_hi = np.zeros((DIM, DIM))
    im_lo = np.zeros((DIM, DIM)); im_hi = np.zeros((DIM, DIM))
    for r in range(DIM):
        for c in range(DIM):
            v = M[r][c]
            if isinstance(v, mpmath.iv.mpc):
                re, im = v.real, v.imag
            else:
                re, im = v, mpmath.iv.mpf(0)
            re_lo[r, c] = np.nextafter(float(re.a), -np.inf)
            re_hi[r, c] = np.nextafter(float(re.b), np.inf)
            im_lo[r, c] = np.nextafter(float(im.a), -np.inf)
            im_hi[r, c] = np.nextafter(float(im.b), np.inf)
    return re_lo, re_hi, im_lo, im_hi


def random_target(seed: int = 0) -> np.ndarray:
    from ansatz import random_unitary
    return random_unitary(DIM, np.random.default_rng(seed))
