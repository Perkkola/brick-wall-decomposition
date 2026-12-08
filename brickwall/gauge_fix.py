"""Gauge analysis and gauge fixing for the brick-wall parametrisation.

Equations.  W and U are unitary, so instead of the 128 real equations
``W - U = 0`` we use the 64 *reduced* equations on ``M = W U^dag``:

    Re M_ij = Im M_ij = 0  (i > j, 56 equations)   and   Im M_ii = 0 (8 equations).

For a unitary M these imply M = diag(+-1); together with Re M_ii > 0 (checked
on the Krawczyk box) they give M = I exactly.  They are exactly the local
coordinates of U(8) around the identity, so a solution is *regular* iff the
64 x 16L reduced Jacobian has full row rank 64.

Gauge freedom (dimension 4L - 4 for 3 qubits):
  * relative phases between blocks (L - 1 directions), and
  * a single-qubit unitary on the shared qubit between consecutive blocks,
    ``G_k V, V^dag G_{k-1}`` (3 directions per interface, L - 1 interfaces).
Structural gauge fixing freezes, for every block k >= 1, the II coefficient
and the three Pauli coefficients (X, Y, Z) acting on the qubit shared with
block k-1 — these coordinates are transversal to the gauge orbit.  If the
remaining system is still underdetermined (L > 5, or extra continuous
families of solutions), further coordinates are frozen by rank-revealing QR,
leaving a square 64 x 64 system for the Krawczyk test.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import qr

from ansatz import (BASIS, DIM, N_PARAMS_PER_BLOCK, PAULIS, circuit_unitary,
                    embed, equation_indices, param_mask, prefix_suffix, shared_qubit)

DIAG = np.arange(DIM)


def n_equations(sym_qubit=None) -> int:
    """64 without symmetry, 32 with a Z symmetry (M is then block diagonal)."""
    I, _ = equation_indices(sym_qubit)
    return 2 * len(I) + DIM


def reduced_equations(M: np.ndarray, sym_qubit=None) -> np.ndarray:
    I, J = equation_indices(sym_qubit)
    return np.concatenate([M[I, J].real, M[I, J].imag, M[DIAG, DIAG].imag])


def reduced_residual(U, Gs, layout, sym_qubit=None) -> np.ndarray:
    return reduced_equations(circuit_unitary(Gs, layout) @ U.conj().T, sym_qubit)


def reduced_jacobian(U, Gs, layout, sym_qubit=None) -> np.ndarray:
    """Reduced Jacobian; columns outside the symmetry mask are zeroed."""
    L = len(Gs)
    P, S = prefix_suffix(Gs, layout)
    Ud = U.conj().T
    mask = param_mask(layout, sym_qubit)
    J = np.zeros((n_equations(sym_qubit), N_PARAMS_PER_BLOCK * L))
    for k in range(L):
        for j, B in enumerate(BASIS):
            p = N_PARAMS_PER_BLOCK * k + j
            if not mask[p]:
                continue
            dW = S[k] @ embed(Gs[k] @ (1j * B), layout[k]) @ P[k]
            J[:, p] = reduced_equations(dW @ Ud, sym_qubit)
    return J


def param_index(k: int, a: int, b: int) -> int:
    return N_PARAMS_PER_BLOCK * k + 4 * a + b


def structural_gauge_coords(layout) -> list[int]:
    """Coordinates frozen by the structural gauge fix (4L - 4 of them)."""
    frozen = []
    for k in range(1, len(layout)):
        frozen.append(param_index(k, 0, 0))  # II: relative phase
        s = shared_qubit(layout[k - 1], layout[k])
        pos = list(layout[k]).index(s)
        for a in (1, 2, 3):  # X, Y, Z on the shared qubit
            frozen.append(param_index(k, a, 0) if pos == 0 else param_index(k, 0, a))
    return frozen


def _coords(X: np.ndarray) -> np.ndarray:
    """Coefficients x_j with X = sum_j x_j B_j for Hermitian 4x4 X."""
    return np.array([np.trace(B @ X).real for B in BASIS])


def gauge_tangent_vectors(Gs, layout) -> np.ndarray:
    """Columns: tangent directions (in the 16L parameters) of the gauge moves."""
    L = len(Gs)
    cols = []
    for k in range(1, L):
        # relative phase: G_k -> e^{i e} G_k, G_{k-1} -> e^{-i e} G_{k-1}
        v = np.zeros(N_PARAMS_PER_BLOCK * L)
        v[N_PARAMS_PER_BLOCK * k:N_PARAMS_PER_BLOCK * (k + 1)] = _coords(np.eye(4))
        v[N_PARAMS_PER_BLOCK * (k - 1):N_PARAMS_PER_BLOCK * k] = _coords(-np.eye(4))
        cols.append(v)
        s = shared_qubit(layout[k - 1], layout[k])
        for sigma in PAULIS[1:]:
            # V = exp(i e sigma) on the shared qubit: G_k -> G_k V, G_{k-1} -> V^dag G_{k-1}
            pos_k = list(layout[k]).index(s)
            Xk = np.kron(sigma, np.eye(2)) if pos_k == 0 else np.kron(np.eye(2), sigma)
            pos_p = list(layout[k - 1]).index(s)
            Xp = np.kron(sigma, np.eye(2)) if pos_p == 0 else np.kron(np.eye(2), sigma)
            Gp = Gs[k - 1]
            v = np.zeros(N_PARAMS_PER_BLOCK * L)
            v[N_PARAMS_PER_BLOCK * k:N_PARAMS_PER_BLOCK * (k + 1)] = _coords(Xk)
            v[N_PARAMS_PER_BLOCK * (k - 1):N_PARAMS_PER_BLOCK * k] = _coords(-Gp.conj().T @ Xp @ Gp)
            cols.append(v)
    return np.array(cols).T


def _rank(A, rtol):
    s = np.linalg.svd(A, compute_uv=False)
    return int((s > rtol * s[0]).sum()), s


def fix_gauge(U, Gs, layout, rtol=1e-8, sym_qubit=None):
    """Analyse the solution and choose n_eq free coordinates for a square system.

    With ``sym_qubit`` the analysis is done inside the Z-invariant family:
    only the allowed generator coordinates and the 32 non-trivial equations."""
    L = len(Gs)
    n_eq = n_equations(sym_qubit)
    mask = param_mask(layout, sym_qubit)
    allowed = [p for p in range(N_PARAMS_PER_BLOCK * L) if mask[p]]
    P = len(allowed)
    J = reduced_jacobian(U, Gs, layout, sym_qubit)
    rank_full, sv = _rank(J[:, allowed], rtol)
    fiber_dim = P - rank_full
    Gt = gauge_tangent_vectors(Gs, layout)
    # gauge moves that leave the invariant family: drop them
    inside = np.abs(Gt[~mask, :]).max(axis=0) < 1e-10 if (~mask).any() else np.ones(Gt.shape[1], bool)
    Gt = Gt[:, inside]
    gauge_dim = Gt.shape[1]
    gauge_rank, _ = _rank(Gt, rtol)
    gauge_resid = np.linalg.norm(J @ Gt) / max(np.linalg.norm(Gt), 1e-300)
    extra_dim = fiber_dim - gauge_rank  # continuous solution families beyond gauge

    frozen = [p for p in structural_gauge_coords(layout) if mask[p]]
    free = [p for p in allowed if p not in frozen]
    method = "structural"
    Js = J[:, free]
    rank_s, _ = _rank(Js, rtol)
    if rank_s < min(rank_full, len(free)):
        # structural freeze was not transversal: fall back to pivoted QR on everything
        method = "qr_pivot"
        free = list(allowed)
        Js = J[:, free]
    if len(free) > n_eq or method == "qr_pivot":
        _, _, piv = qr(Js, pivoting=True)
        keep = sorted(free[i] for i in piv[:n_eq])
        free = keep
        if method == "structural":
            method = "structural+qr"
    frozen = sorted(set(allowed) - set(free))
    Jsq = J[:, free]
    s_sq = np.linalg.svd(Jsq, compute_uv=False)
    info = {
        "n_params": P, "n_eq": n_eq, "rank_full": rank_full, "fiber_dim": fiber_dim,
        "gauge_dim_expected": gauge_dim, "gauge_rank": gauge_rank,
        "gauge_residual": float(gauge_resid), "extra_dim": extra_dim,
        "regular": rank_full == n_eq, "method": method, "sym_qubit": sym_qubit,
        "free": free, "frozen": frozen,
        "sigma_min_square": float(s_sq[-1]), "sigma_max_square": float(s_sq[0]),
        "cond_square": float(s_sq[0] / s_sq[-1]) if s_sq[-1] > 0 else np.inf,
        "singular_values_full": sv,
    }
    return info
