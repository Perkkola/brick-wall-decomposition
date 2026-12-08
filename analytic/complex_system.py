"""Complexified, gauge-fixed polynomial system for the 6-block line.

Over the complex numbers the unitary constraints decouple from the product
equation, so the solution set of  G_5 G_4 G_3 G_2 G_1 G_0 = U  with
G_k in U(4) complexifies to the same equation with G_k in GL(4, C), modulo
the complexified gauge group (GL(2) at every interface and SL(2) for every
single-qubit factor that commutes through a block that does not touch its
qubit: 20 + 12 = 32 complex dimensions).  The gauge is fixed by an affine
slice on the matrix entries, chosen so that every gauge orbit meets it in
exactly 16 points (two choices for each of blocks 2..5):

    block 1       : M_0 = I                               (4 conditions)
    blocks 2..5   : M_0 = I,  M_1 = [[0, *], [1, *]],  (M_2)_{10} = 1   (7 conditions)

where M_i is row i of the 4x4 block written as the 2x2 matrix
M_i[j_a, j_b] = G[i, 2 j_a + j_b].  The remaining 64 free complex entries are
the unknowns and  W(G) - U = 0  gives 64 complex equations: a square system.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "brickwall"))
from ansatz import chain_layout, embed  # noqa: E402

LAYOUT = chain_layout(6)
L = len(LAYOUT)
N_FREE = 64


def slice_conditions() -> dict[int, dict[tuple[int, int], complex]]:
    cond = {1: {(0, 0): 1, (0, 1): 0, (0, 2): 0, (0, 3): 1}}
    for k in range(2, L):
        cond[k] = {(0, 0): 1, (0, 1): 0, (0, 2): 0, (0, 3): 1, (1, 0): 0, (1, 2): 1, (2, 2): 1}
    return cond


COND = slice_conditions()
FREE = [(k, i, j) for k in range(L) for i in range(4) for j in range(4) if (i, j) not in COND.get(k, {})]
assert len(FREE) == N_FREE


def _template():
    T = [np.zeros((4, 4), dtype=complex) for _ in range(L)]
    for k, c in COND.items():
        for (i, j), v in c.items():
            T[k][i, j] = v
    return T


TEMPLATE = _template()
_FREE_IDX = [np.array([(i, j) for (kk, i, j) in FREE if kk == k]) for k in range(L)]


def unpack(z: np.ndarray) -> list[np.ndarray]:
    Gs = [T.copy() for T in TEMPLATE]
    pos = 0
    for k in range(L):
        idx = _FREE_IDX[k]
        Gs[k][idx[:, 0], idx[:, 1]] = z[pos:pos + len(idx)]
        pos += len(idx)
    return Gs


def pack(Gs) -> np.ndarray:
    return np.concatenate([Gs[k][_FREE_IDX[k][:, 0], _FREE_IDX[k][:, 1]] for k in range(L)])


def on_slice(Gs, tol=1e-9) -> bool:
    return all(abs(Gs[k][i, j] - v) < tol for k, c in COND.items() for (i, j), v in c.items())


def random_point(rng: np.random.Generator, eps: float = 0.0) -> np.ndarray:
    """Slice representative (smallest norm of the 16) of a random tuple of
    Haar-unitary blocks, each perturbed by eps times a complex Gaussian matrix.
    eps = 0 gives a unitary product (a real parameter), eps > 0 a generic one."""
    Gs = []
    for _ in range(L):
        A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        Q, R = np.linalg.qr(A)
        Q = Q @ np.diag(np.diag(R) / abs(np.diag(R)))
        Gs.append(Q + eps * (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))) / 2)
    reps = canonicalize(Gs)
    return min((pack(r) for r in reps), key=np.linalg.norm)


_I2 = np.eye(2)


def embed_fast(G, pair):
    """embed() specialised to the chain pairs (0,1) and (1,2) (broadcast Kronecker)."""
    if pair == (0, 1):
        return (G[:, None, :, None] * _I2[None, :, None, :]).reshape(8, 8)
    if pair == (1, 2):
        return (_I2[:, None, :, None] * G[None, :, None, :]).reshape(8, 8)
    return embed(G, pair)


def product(Gs) -> np.ndarray:
    W = np.eye(8, dtype=complex)
    for G, pair in zip(Gs, LAYOUT):
        W = embed_fast(G, pair) @ W
    return W


def prefix_suffix(Gs):
    E = [embed_fast(G, pair) for G, pair in zip(Gs, LAYOUT)]
    P = [np.eye(8, dtype=complex)]
    for k in range(L - 1):
        P.append(E[k] @ P[k])
    S = [np.eye(8, dtype=complex)]
    for k in range(L - 1, 0, -1):
        S.insert(0, S[0] @ E[k])
    return P, S


# sparse structure of embed(E_ij, pair): the two (row, col) positions
def _embed_positions():
    pos = []
    for k in range(L):
        rows, cols = [], []
        for (i, j) in _FREE_IDX[k]:
            E = np.zeros((4, 4)); E[i, j] = 1
            r, c = np.nonzero(embed(E, LAYOUT[k]))
            rows.append(r); cols.append(c)
        pos.append((np.array(rows), np.array(cols)))
    return pos


_POS = _embed_positions()


def F(z: np.ndarray, U: np.ndarray) -> np.ndarray:
    return (product(unpack(z)) - U).reshape(-1)


def jacobian(z: np.ndarray) -> np.ndarray:
    """64 x 64 complex Jacobian of vec(W) with respect to the free entries."""
    Gs = unpack(z)
    P, S = prefix_suffix(Gs)
    cols = []
    for k in range(L):
        R, C = _POS[k]
        Jk = np.einsum("rm,mc->mrc", S[k][:, R[:, 0]], P[k][C[:, 0], :]) \
            + np.einsum("rm,mc->mrc", S[k][:, R[:, 1]], P[k][C[:, 1], :])
        cols.append(Jk.reshape(len(R), 64).T)
    return np.concatenate(cols, axis=1)


# ----------------------------------------------------------------- gauge ---
def _left(G, pos, h):
    return (np.kron(h, np.eye(2)) if pos == 0 else np.kron(np.eye(2), h)) @ G


def _right(G, pos, h):
    return G @ (np.kron(h, np.eye(2)) if pos == 0 else np.kron(np.eye(2), h))


def gauge_transform(Gs, rng: np.random.Generator):
    """Random element of the complex gauge group applied to a block tuple."""
    Gs = [G.copy() for G in Gs]
    for k in range(1, L):
        for pos in (0, 1):
            q = LAYOUT[k][pos]
            prev = [m for m in range(k) if q in LAYOUT[m]]
            if not prev:
                continue
            m = prev[-1]
            h = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
            Gs[k] = _right(Gs[k], pos, h)
            Gs[m] = _left(Gs[m], LAYOUT[m].index(q), np.linalg.inv(h))
    return Gs


def _rows_as_matrices(G):
    return [G[i].reshape(2, 2) for i in range(4)]


def canonicalize(Gs) -> list[list[np.ndarray]]:
    """All 16 slice representatives of the gauge orbit of a block tuple."""
    reps = [[G.copy() for G in Gs]]
    for k in range(L - 1, 0, -1):
        new = []
        for Gt in reps:
            for (A, B) in _block_normalisers(Gt[k], k):
                Gn = [G.copy() for G in Gt]
                Gn[k] = Gn[k] @ np.kron(A, B)
                for pos, h in ((0, A), (1, B)):
                    q = LAYOUT[k][pos]
                    prev = [m for m in range(k) if q in LAYOUT[m]]
                    if prev:
                        m = prev[-1]
                        Gn[m] = _left(Gn[m], LAYOUT[m].index(q), np.linalg.inv(h))
                new.append(Gn)
        reps = new
    return reps


def _block_normalisers(G, k):
    """Pairs (A, B) with G (A kron B) on the slice for block k (one pair for k=1, two for k>=2)."""
    M = _rows_as_matrices(G)
    if k == 1:
        gT = np.linalg.inv(M[0])          # M_0' = g^T M_0 = I
        return [(gT.T, np.eye(2))]
    M0inv = np.linalg.inv(M[0])
    N = M[1] @ M0inv                      # M_1' = X N X^{-1} with X = A^T
    K = M[2] @ M0inv
    detN = np.linalg.det(N)
    out = []
    # X rows: x0 free, x1 = -x0 N / det N ;  condition (X K X^{-1})_{10} = 1
    def rows(x0):
        x1 = -(x0 @ N) / detN
        return x0, x1
    # quadratic in s with x0 = (1, s): num(s) - det(s) = 0
    def val(s):
        x0, x1 = rows(np.array([1.0, s]))
        adj0 = np.array([x1[1], -x1[0]])
        return x1 @ K @ adj0 - (x0[0] * x1[1] - x0[1] * x1[0])
    # fit the quadratic exactly from three samples
    s_pts = np.array([0.0, 1.0, -1.0])
    v = np.array([val(s) for s in s_pts])
    coef = np.linalg.solve(np.vander(s_pts, 3), v)      # a s^2 + b s + c
    for s in np.roots(coef):
        x0, x1 = rows(np.array([1.0, s]))
        X = np.array([x0, x1])
        A = X.T
        B = M0inv @ np.linalg.inv(X)
        out.append((A, B))
    return out


def sigma(Gs):
    """Real structure whose fixed points are the unitary tuples: G -> conj(G)^{-T}."""
    return [np.linalg.inv(G.conj()).T for G in Gs]


def block_invariants(G: np.ndarray) -> np.ndarray:
    """Degree-0 invariants of a block under left/right local GL(2)xGL(2) (complexified Makhlin)."""
    Q = np.array([[1, 0, 0, 1j], [0, 1j, 1, 0], [0, 1j, -1, 0], [1, 0, 0, -1j]]) / np.sqrt(2)
    UB = Q.conj().T @ G @ Q
    m = UB.T @ UB
    d = np.linalg.det(G)
    t1, t2, t3 = np.trace(m), np.trace(m @ m), np.trace(m @ m @ m)
    return np.array([t1 ** 2 / d, t2 / d, t1 * t3 / d ** 2])
