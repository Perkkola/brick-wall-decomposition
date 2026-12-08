"""Alternating ("sweep") optimisation of a brick-wall circuit.

Cost: maximise |tr(U^dag W)| with W = G_{L-1}...G_0.  Keeping all blocks but
G_k fixed, tr(U^dag W) = tr(E_k G_k) for a 4x4 environment E_k, and the optimal
unitary G_k is the polar factor of E_k^dag (SVD).  Sweeping back and forth over
the blocks increases the fidelity monotonically.
"""
from __future__ import annotations

import numpy as np

from ansatz import (DIM, block_index_sets, circuit_unitary, embed, fidelity,
                    partial_trace_to_pair, prefix_suffix, random_block, random_unitary)


def environment(U: np.ndarray, Gs, layout, k: int) -> np.ndarray:
    """E_k such that tr(U^dag W) = tr(E_k G_k)."""
    P, S = prefix_suffix(Gs, layout)
    X = P[k] @ U.conj().T @ S[k]
    return partial_trace_to_pair(X, layout[k])


def optimal_block(E: np.ndarray) -> np.ndarray:
    """Unitary G maximising Re tr(E G): G = W V^dag for E = V s W^dag."""
    V, _, Wh = np.linalg.svd(E)
    return Wh.conj().T @ V.conj().T


def optimal_block_constrained(E: np.ndarray, index_sets) -> np.ndarray:
    """Optimal block that is block-diagonal on the given index sets."""
    G = np.zeros((4, 4), dtype=complex)
    for idx in index_sets:
        G[np.ix_(idx, idx)] = optimal_block(E[np.ix_(idx, idx)])
    return G


def sweep(U, Gs, layout, max_sweeps=500, tol=1e-13, sym_qubit=None, verbose=False):
    """Alternating optimisation. Returns (Gs, fidelity, n_sweeps).

    With ``sym_qubit`` set, every block is kept block-diagonal with respect to
    that qubit (the circuit commutes with Z on it); the per-block optimum is
    then the polar factor of each diagonal sub-block of the environment."""
    L = len(Gs)
    Gs = [G.copy() for G in Gs]
    sets = [block_index_sets(pair, sym_qubit) for pair in layout]
    f_prev = fidelity(U, circuit_unitary(Gs, layout))
    for s in range(max_sweeps):
        order = range(L) if s % 2 == 0 else range(L - 1, -1, -1)
        for k in order:
            Gs[k] = optimal_block_constrained(environment(U, Gs, layout, k), sets[k])
        f = fidelity(U, circuit_unitary(Gs, layout))
        if verbose and s % 50 == 0:
            print(f"  sweep {s}: 1-F = {1 - f:.3e}")
        if f - f_prev < tol:
            f_prev = f
            break
        f_prev = f
    return Gs, f_prev, s + 1


def fix_phase(U, Gs, layout):
    """Absorb the global phase into block 0 so that tr(U^dag W) is real positive."""
    Gs = [G.copy() for G in Gs]
    phi = np.angle(np.trace(U.conj().T @ circuit_unitary(Gs, layout)))
    Gs[0] = Gs[0] * np.exp(-1j * phi)
    return Gs


def sweep_optimize(U, layout, n_restarts=20, max_sweeps=500, tol=1e-13,
                   seed=0, target_infidelity=1e-9, sym_qubit=None, verbose=False):
    """Random-restart sweeps. Returns dict with the best circuit found."""
    rng = np.random.default_rng(seed)
    L = len(layout)
    best = None
    history = []
    for r in range(n_restarts):
        Gs0 = [random_block(pair, sym_qubit, rng) for pair in layout]
        Gs, f, ns = sweep(U, Gs0, layout, max_sweeps=max_sweeps, tol=tol, sym_qubit=sym_qubit)
        history.append(1 - f)
        if verbose:
            print(f"restart {r}: 1-F = {1 - f:.3e} after {ns} sweeps")
        if best is None or f > best["fidelity"]:
            best = {"Gs": fix_phase(U, Gs, layout), "fidelity": f, "sweeps": ns, "restart": r}
        if 1 - f < target_infidelity:
            break
    best["infidelity_history"] = history
    best["layout"] = list(layout)
    return best


if __name__ == "__main__":
    from gates import gate_matrix
    from ansatz import chain_layout
    U = gate_matrix("Toffoli")
    res = sweep_optimize(U, chain_layout(5), n_restarts=10, verbose=True)
    print("best 1-F:", 1 - res["fidelity"])


# ---------------------------------------------------------------------------
# Trotter initial guess (from the design discussion): write H = -i log U in
# Pauli strings, keep the strings that act on a single pair of the layout,
# split each equally among the blocks of that pair and exponentiate.  Strings
# supported on all three qubits cannot be represented and are dropped, so this
# is only a useful starting point when U is close to exp(i(I x K + L x I)).
# ---------------------------------------------------------------------------

def trotter_guess(U, layout, order=1):
    """First-order (``order=1``) Trotter guess for the blocks of ``layout``.

    Returns (Gs, dropped_norm) where ``dropped_norm`` is the Frobenius norm of
    the part of -i log U that has support on all three qubits."""
    from scipy.linalg import expm
    from ansatz import PAULIS, BASIS
    lam, Q = np.linalg.eig(U)
    H = Q @ np.diag(np.angle(lam)) @ np.linalg.inv(Q)
    H = (H + H.conj().T) / 2
    strings = [(a, b, c) for a in range(4) for b in range(4) for c in range(4)]
    coeff = {s: np.trace(np.kron(np.kron(PAULIS[s[0]], PAULIS[s[1]]), PAULIS[s[2]]) @ H).real / DIM
             for s in strings}
    L = len(layout)
    hs = [np.zeros((4, 4), dtype=complex) for _ in range(L)]
    dropped = 0.0
    for s, c in coeff.items():
        if abs(c) < 1e-15:
            continue
        support = [q for q in range(3) if s[q] != 0]
        hosts = [k for k, pair in enumerate(layout) if set(support) <= set(pair)]
        if not hosts:
            dropped += c * c
            continue
        for k in hosts:
            a, b = (s[layout[k][0]], s[layout[k][1]])
            hs[k] += (c / len(hosts)) * 2 * BASIS[4 * a + b]   # BASIS = kron/2
    Gs = [expm(1j * h) for h in hs]
    return Gs, np.sqrt(dropped * DIM)
