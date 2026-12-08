"""Newton (Gauss-Newton) polish of a brick-wall circuit.

Linearise W(h) - U = 0 around the current blocks, with the retraction
``G_k <- G_k exp(i sum_j h_j B_j)``.  At h = 0 the derivative of block k in
direction B_j is simply ``G_k (i B_j)``, so the real 128 x 16L Jacobian is

    J[:, (k, j)] = vec( S_k  embed(G_k i B_j)  P_k ),   S_k = G_{L-1}..G_{k+1},  P_k = G_{k-1}..G_0.

The step is the minimum-norm least-squares solution of J d = -(W - U); the
gauge directions lie in the null space of J and are ignored automatically.
Near a regular solution the iteration converges quadratically to machine
precision; at a singular (fold-type) solution it converges only linearly.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from ansatz import (BASIS, DIM, N_PARAMS_PER_BLOCK, circuit_unitary, embed,
                    param_mask, prefix_suffix, project_block)


def _vec(M: np.ndarray) -> np.ndarray:
    return np.concatenate([M.real.reshape(-1), M.imag.reshape(-1)])


def residual(U, Gs, layout) -> np.ndarray:
    return _vec(circuit_unitary(Gs, layout) - U)


def jacobian(Gs, layout) -> np.ndarray:
    """Real Jacobian of vec(W) with respect to the 16L block parameters at h=0."""
    L = len(Gs)
    P, S = prefix_suffix(Gs, layout)
    J = np.zeros((2 * DIM * DIM, N_PARAMS_PER_BLOCK * L))
    for k in range(L):
        for j, B in enumerate(BASIS):
            dW = S[k] @ embed(Gs[k] @ (1j * B), layout[k]) @ P[k]
            J[:, N_PARAMS_PER_BLOCK * k + j] = _vec(dW)
    return J


def apply_step(Gs, d: np.ndarray):
    out = []
    for k, G in enumerate(Gs):
        h = d[N_PARAMS_PER_BLOCK * k:N_PARAMS_PER_BLOCK * (k + 1)]
        H = sum(hj * Bj for hj, Bj in zip(h, BASIS))
        out.append(G @ expm(1j * H))
    return out


def newton_polish(U, Gs, layout, max_iter=60, tol=1e-15, rcond=1e-10, sym_qubit=None, verbose=False):
    """Returns (Gs, info).  info['residuals'] is the Frobenius norm ||W-U|| per iteration.

    With ``sym_qubit`` set, only generator coordinates commuting with Z on that
    qubit are used, so the symmetry of the circuit is preserved exactly."""
    Gs = [project_block(G, pair, sym_qubit) for G, pair in zip(Gs, layout)]
    mask = param_mask(layout, sym_qubit)
    r = residual(U, Gs, layout)
    hist = [np.linalg.norm(r)]
    for it in range(max_iter):
        if hist[-1] < tol:
            break
        J = jacobian(Gs, layout)[:, mask]
        d = np.zeros(mask.size)
        d[mask] = np.linalg.lstsq(J, -r, rcond=rcond)[0]
        # backtracking in case the full step overshoots
        step = 1.0
        for _ in range(12):
            Gs_new = [project_block(G, pair, sym_qubit)
                      for G, pair in zip(apply_step(Gs, step * d), layout)]
            r_new = residual(U, Gs_new, layout)
            if np.linalg.norm(r_new) < hist[-1]:
                break
            step *= 0.5
        else:
            if verbose:
                print(f"  newton it {it}: no decrease, stopping")
            break
        Gs, r = Gs_new, r_new
        hist.append(np.linalg.norm(r))
        if verbose:
            print(f"  newton it {it}: ||W-U||_F = {hist[-1]:.3e} (step {step})")
    info = {"residuals": hist, "iterations": len(hist) - 1,
            "final_residual": hist[-1], "converged": hist[-1] < 1e-13}
    return Gs, info


# ---------------------------------------------------------------------------
# Newton linearisation in the form used in the design discussion:
#   G_k -> G_k exp(i delta_k)  gives, to first order,
#   sum_k P_k^dag embed(delta_k) P_k = -i log(W^dag U),
# i.e. 64 real equations (a Hermitian 8x8 matrix in the Pauli-string basis)
# in 16L real unknowns, solved by minimum-norm least squares.  Near a regular
# solution it is equivalent to the 128-equation Gauss-Newton step above; the
# log form is square at L = 4 and underdetermined beyond, so the gauge is fixed
# by the minimum-norm choice alone.
# ---------------------------------------------------------------------------

from ansatz import PAULIS as _PAULIS

PAULI_STRINGS = [np.kron(np.kron(_PAULIS[a], _PAULIS[b]), _PAULIS[c])
                 for a in range(4) for b in range(4) for c in range(4)]


def pauli_coefficients(H: np.ndarray) -> np.ndarray:
    """Real coordinates c_s = tr(sigma_s H) / 8 of a Hermitian 8x8 matrix."""
    return np.array([np.trace(s @ H).real / DIM for s in PAULI_STRINGS])


def unitary_log(V: np.ndarray) -> np.ndarray:
    """Hermitian H with exp(iH) = V (principal branch), for unitary V."""
    lam, Q = np.linalg.eig(V)
    H = Q @ np.diag(np.angle(lam)) @ np.linalg.inv(Q)
    return (H + H.conj().T) / 2


def log_residual(U, Gs, layout) -> np.ndarray:
    W = circuit_unitary(Gs, layout)
    return pauli_coefficients(unitary_log(W.conj().T @ U))


def log_jacobian(Gs, layout) -> np.ndarray:
    """64 x 16L matrix with column (k, j) = coefficients of P_k^dag embed(B_j) P_k."""
    L = len(Gs)
    P, _ = prefix_suffix(Gs, layout)
    J = np.zeros((DIM * DIM, N_PARAMS_PER_BLOCK * L))
    for k in range(L):
        for j, B in enumerate(BASIS):
            J[:, N_PARAMS_PER_BLOCK * k + j] = pauli_coefficients(
                P[k].conj().T @ embed(B, layout[k]) @ P[k])
    return J


def newton_polish_log(U, Gs, layout, max_iter=60, tol=1e-15, rcond=1e-10, sym_qubit=None, verbose=False):
    """Newton polish using the 64-equation log formulation.  Same return value as newton_polish."""
    Gs = [project_block(G, pair, sym_qubit) for G, pair in zip(Gs, layout)]
    mask = param_mask(layout, sym_qubit)
    hist = [np.linalg.norm(residual(U, Gs, layout))]
    for it in range(max_iter):
        if hist[-1] < tol:
            break
        rhs = log_residual(U, Gs, layout)
        J = log_jacobian(Gs, layout)[:, mask]
        d = np.zeros(mask.size)
        d[mask] = np.linalg.lstsq(J, rhs, rcond=rcond)[0]
        step = 1.0
        for _ in range(12):
            Gs_new = [project_block(G, pair, sym_qubit)
                      for G, pair in zip(apply_step(Gs, step * d), layout)]
            r_new = np.linalg.norm(residual(U, Gs_new, layout))
            if r_new < hist[-1]:
                break
            step *= 0.5
        else:
            if verbose:
                print(f"  newton(log) it {it}: no decrease, stopping")
            break
        Gs = Gs_new
        hist.append(r_new)
        if verbose:
            print(f"  newton(log) it {it}: ||W-U||_F = {hist[-1]:.3e} (step {step})")
    info = {"residuals": hist, "iterations": len(hist) - 1,
            "final_residual": hist[-1], "converged": hist[-1] < 1e-13}
    return Gs, info
