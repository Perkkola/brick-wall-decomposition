"""Brick-wall ansatz for 3-qubit unitaries.

A circuit is a list of 4x4 unitaries ``Gs`` and a ``layout`` (list of qubit
pairs).  Block ``Gs[k]`` acts on ``layout[k]``; block 0 is applied first, so the
circuit unitary is ``W = G_{L-1} ... G_1 G_0`` (each embedded into 8x8).

Qubit ordering is big-endian: qubit 0 is the most significant bit of the
computational-basis index, |q0 q1 q2>.

Block parametrisation used by the Newton polish, gauge fixing and Krawczyk
modules: ``G_k(h) = G_k^0 exp(i H_k(h))`` with ``H_k(h) = sum_j h_j B_j`` and
``B_j = (P_a (x) P_b) / 2`` over the 16 two-qubit Pauli strings.  Parameter index
``p = 16 k + 4 a + b``, where ``P_a`` acts on ``layout[k][0]`` and ``P_b`` on
``layout[k][1]``.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm

N_QUBITS = 3
DIM = 2 ** N_QUBITS

PAULIS = [
    np.eye(2, dtype=complex),
    np.array([[0, 1], [1, 0]], dtype=complex),
    np.array([[0, -1j], [1j, 0]], dtype=complex),
    np.array([[1, 0], [0, -1]], dtype=complex),
]
PAULI_NAMES = "IXYZ"

# Hermitian basis of u(4): B_j = (P_a (x) P_b)/2, j = 4a + b
BASIS = [np.kron(PAULIS[a], PAULIS[b]) / 2 for a in range(4) for b in range(4)]
BASIS_NAMES = [PAULI_NAMES[a] + PAULI_NAMES[b] for a in range(4) for b in range(4)]
N_PARAMS_PER_BLOCK = 16


# ---------------------------------------------------------------- layouts
def chain_layout(L: int, start: int = 0) -> list[tuple[int, int]]:
    """Nearest-neighbour brick wall on the line 0-1-2: (0,1),(1,2),(0,1),..."""
    pairs = [(0, 1), (1, 2)]
    return [pairs[(start + k) % 2] for k in range(L)]


def triangle_layout(L: int, reverse: bool = False) -> list[tuple[int, int]]:
    """All-to-all brick wall cycling through (0,1),(1,2),(0,2)."""
    pairs = [(0, 1), (1, 2), (0, 2)]
    if reverse:
        pairs = [(0, 1), (0, 2), (1, 2)]
    return [pairs[k % 3] for k in range(L)]


def barenco_layout() -> list[tuple[int, int]]:
    """Pair sequence of the classic 5-gate Toffoli construction."""
    return [(1, 2), (0, 1), (1, 2), (0, 1), (0, 2)]


def named_layouts(L: int) -> dict[str, list[tuple[int, int]]]:
    lay = {
        "chain01": chain_layout(L, 0),
        "chain12": chain_layout(L, 1),
        "tri": triangle_layout(L, False),
        "tri_rev": triangle_layout(L, True),
    }
    if L == 5:
        lay["barenco"] = barenco_layout()
    return lay


def all_layouts(L: int) -> list[list[tuple[int, int]]]:
    """Every pair sequence of length L with no two consecutive equal pairs."""
    pairs = [(0, 1), (1, 2), (0, 2)]
    out: list[list[tuple[int, int]]] = []

    def rec(seq):
        if len(seq) == L:
            out.append(list(seq))
            return
        for p in pairs:
            if seq and seq[-1] == p:
                continue
            rec(seq + [p])

    rec([])
    return out


def shared_qubit(pair_prev, pair) -> int:
    s = set(pair_prev) & set(pair)
    if len(s) != 1:
        raise ValueError(f"consecutive pairs {pair_prev},{pair} must share exactly one qubit")
    return s.pop()


# ---------------------------------------------------------------- embedding
def _bits(i: int) -> tuple[int, int, int]:
    return ((i >> 2) & 1, (i >> 1) & 1, i & 1)


def embed_index(pair) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Index arrays so that ``embed(G)[ii, jj] = G[gi, gj]`` and zero elsewhere."""
    a, b = pair
    c = ({0, 1, 2} - {a, b}).pop()
    ii, jj, gi, gj = [], [], [], []
    for i in range(DIM):
        bi = _bits(i)
        for j in range(DIM):
            bj = _bits(j)
            if bi[c] != bj[c]:
                continue
            ii.append(i)
            jj.append(j)
            gi.append(2 * bi[a] + bi[b])
            gj.append(2 * bj[a] + bj[b])
    return (np.array(ii), np.array(jj), np.array(gi) * 4 + np.array(gj))


_EMBED_CACHE: dict[tuple[int, int], tuple] = {}


def embed(G: np.ndarray, pair) -> np.ndarray:
    """8x8 matrix of the 4x4 operator G acting on qubits ``pair``."""
    pair = tuple(pair)
    if pair not in _EMBED_CACHE:
        _EMBED_CACHE[pair] = embed_index(pair)
    ii, jj, g = _EMBED_CACHE[pair]
    out = np.zeros((DIM, DIM), dtype=complex)
    out[ii, jj] = G.reshape(-1)[g]
    return out


def partial_trace_to_pair(X: np.ndarray, pair) -> np.ndarray:
    """4x4 matrix E with tr(X embed(G)) = tr(E G) for every 4x4 G."""
    a, b = pair
    c = ({0, 1, 2} - {a, b}).pop()
    T = X.reshape(2, 2, 2, 2, 2, 2)  # (i0 i1 i2, j0 j1 j2)
    # trace over qubit c, keep (i_a i_b, j_a j_b)
    T = np.trace(T, axis1=c, axis2=3 + c)  # shape (2,2,2,2): remaining i's then j's
    # remaining row axes are in increasing qubit order; reorder to (a, b)
    rem = [q for q in range(3) if q != c]
    order = [rem.index(a), rem.index(b)]
    T = T.transpose(order + [2 + o for o in order])
    return T.reshape(4, 4)


# ---------------------------------------------------------------- circuit
def circuit_unitary(Gs, layout) -> np.ndarray:
    W = np.eye(DIM, dtype=complex)
    for G, pair in zip(Gs, layout):
        W = embed(G, pair) @ W
    return W


def prefix_suffix(Gs, layout):
    """P[k] = G_{k-1}...G_0, S[k] = G_{L-1}...G_{k+1} (8x8)."""
    L = len(Gs)
    P = [np.eye(DIM, dtype=complex)]
    for k in range(L - 1):
        P.append(embed(Gs[k], layout[k]) @ P[-1])
    S = [np.eye(DIM, dtype=complex)]
    for k in range(L - 1, 0, -1):
        S.append(S[-1] @ embed(Gs[k], layout[k]))
    S = S[::-1]
    return P, S


def fidelity(U: np.ndarray, W: np.ndarray) -> float:
    """Phase-insensitive gate fidelity |tr(U^dag W)| / 8."""
    return abs(np.trace(U.conj().T @ W)) / DIM


def block_from_params(G0: np.ndarray, h: np.ndarray) -> np.ndarray:
    H = sum(hj * Bj for hj, Bj in zip(h, BASIS))
    return G0 @ expm(1j * H)


def random_unitary(n: int, rng: np.random.Generator) -> np.ndarray:
    Z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    Q, R = np.linalg.qr(Z)
    return Q * (np.diag(R) / np.abs(np.diag(R)))


def polar_unitary(A: np.ndarray) -> np.ndarray:
    """Closest unitary to A (polar factor)."""
    V, _, Wh = np.linalg.svd(A)
    return V @ Wh


# ---------------------------------------------------------------- symmetry reduction
# Restrict the circuit to commute with Z on every qubit in ``sym`` (None, an
# int or a tuple of ints): every block touching such a qubit is block-diagonal
# in that qubit's computational basis.  Targets such as Toffoli, CCZ, Fredkin,
# ... commute with Z on their control qubit(s).

def sym_spec(sym) -> tuple[tuple[int, int], ...]:
    """Normalise a symmetry spec to a tuple of (qubit, pauli) with pauli in 1..3.

    Accepted: None, an int q (meaning Z_q), a tuple of ints, or a tuple of
    (q, pauli) pairs / (q, 'X'|'Y'|'Z') pairs."""
    if sym is None:
        return ()
    if isinstance(sym, (int, np.integer)):
        return ((int(sym), 3),)
    out = []
    for item in sym:
        if isinstance(item, (int, np.integer)):
            out.append((int(item), 3))
        else:
            q, p = item
            if isinstance(p, str):
                p = PAULI_NAMES.index(p.upper())
            out.append((int(q), int(p)))
    return tuple(out)


def sym_qubits(sym) -> tuple[int, ...]:
    return tuple(q for q, _ in sym_spec(sym))


def sym_tuple(sym) -> tuple[int, ...]:  # backwards compatible alias
    return sym_qubits(sym)


def sym_label(sym) -> str:
    t = sym_spec(sym)
    return "-" if not t else "".join(f"{PAULI_NAMES[p]}{q}" for q, p in t)


# local frame change V with V P_q V^dag = Z_q for every (q, P) in the spec
_FRAME = {
    1: np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2),            # H:      H X H = Z
    2: np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2) @ np.diag([1, -1j]),  # H S^dag: (HS^dag) Y (HS^dag)^dag = Z
    3: np.eye(2, dtype=complex),
}


def frame_locals(sym) -> list[np.ndarray]:
    """Per-qubit 2x2 unitaries V_q of the frame change."""
    V = [np.eye(2, dtype=complex) for _ in range(N_QUBITS)]
    for q, p in sym_spec(sym):
        V[q] = _FRAME[p]
    return V


def frame_unitary(sym) -> np.ndarray:
    V = frame_locals(sym)
    return np.kron(np.kron(V[0], V[1]), V[2])


def conjugate_target(U: np.ndarray, sym) -> np.ndarray:
    """U' = V U V^dag commutes with Z_q for every symmetric qubit."""
    V = frame_unitary(sym)
    return V @ U @ V.conj().T


def blocks_to_original_frame(Gs, layout, sym):
    """Blocks of a decomposition of U' mapped back to a decomposition of U."""
    V = frame_locals(sym)
    out = []
    for G, pair in zip(Gs, layout):
        Vp = np.kron(V[pair[0]], V[pair[1]])
        out.append(Vp.conj().T @ G @ Vp)
    return out


def block_mask(pair, sym) -> np.ndarray:
    """Boolean mask (16,) of generator coordinates allowed for a block on ``pair``."""
    mask = np.ones(N_PARAMS_PER_BLOCK, dtype=bool)
    positions = [list(pair).index(q) for q in sym_qubits(sym) if q in pair]
    for a in range(4):
        for b in range(4):
            for q in positions:
                if (a, b)[q] not in (0, 3):  # only I or Z on a symmetric qubit
                    mask[4 * a + b] = False
    return mask


def param_mask(layout, sym) -> np.ndarray:
    return np.concatenate([block_mask(pair, sym) for pair in layout])


def block_index_sets(pair, sym) -> list[list[int]]:
    """Index sets of the diagonal sub-blocks of a constrained 4x4 block."""
    positions = [list(pair).index(q) for q in sym_qubits(sym) if q in pair]
    if not positions:
        return [list(range(4))]
    groups: dict[tuple, list[int]] = {}
    for i in range(4):
        key = tuple(((i >> 1) & 1) if q == 0 else (i & 1) for q in positions)
        groups.setdefault(key, []).append(i)
    return [groups[k] for k in sorted(groups)]


def project_block(G: np.ndarray, pair, sym) -> np.ndarray:
    """Zero (exactly) the entries of G forbidden by the symmetry."""
    G = G.copy()
    sets = block_index_sets(pair, sym)
    if len(sets) == 1:
        return G
    keep = np.zeros((4, 4), dtype=bool)
    for idx in sets:
        keep[np.ix_(idx, idx)] = True
    G[~keep] = 0.0
    return G


def random_block(pair, sym, rng) -> np.ndarray:
    sets = block_index_sets(pair, sym)
    G = np.zeros((4, 4), dtype=complex)
    for idx in sets:
        G[np.ix_(idx, idx)] = random_unitary(len(idx), rng)
    return G


def equation_indices(sym):
    """(rows, cols) of the strictly-lower entries of M = W U^dag that are not
    forced to vanish by the symmetry (M commutes with every Z_q, q in sym)."""
    I, J = np.tril_indices(DIM, k=-1)
    keep = np.ones(len(I), dtype=bool)
    for q in sym_qubits(sym):
        shift = 2 - q
        keep &= ((I >> shift) & 1) == ((J >> shift) & 1)
    return I[keep], J[keep]
