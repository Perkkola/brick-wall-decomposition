"""Krawczyk existence/uniqueness test for a brick-wall decomposition.

Setting.  After the Newton polish we have float blocks Ghat_k (unitary to
roundoff) and a set of 64 free generator coordinates (see gauge_fix).  The
exact mathematical object we certify is

    G_k(h) = polar(Ghat_k) * exp(i sum_{j free} h_j B_j),      W(h) = G_{L-1}(h) ... G_0(h),

which is exactly unitary for all real h.  F(h) in R^64 are the reduced
equations of M(h) = W(h) U^dag.  With x~ = 0, the box X = [-r, r]^64, an
approximate inverse Y of F'(0), and interval enclosures F(0), F'(X), the
Krawczyk operator

    K(X) = x~ - Y F(x~) + (I - Y F'(X)) (X - x~)

satisfies: K(X) strictly inside X  =>  F has exactly one zero in X.
Together with Re M_ii > 0 on X this proves that an *exact* decomposition of U
into L two-qubit unitaries on the given layout exists within distance r (in
the generator coordinates) of the numerical solution.

Rigorous enclosures:
  * polar(Ghat) = Ghat (I + E)^{-1/2}, E = Ghat^dag Ghat - I, via the binomial
    series with remainder ||E||^2 / (1 - ||E||);
  * exp(iH) via the Taylor polynomial of degree N with remainder
    ||H||^{N+1} / (N+1)! * 1/(1 - ||H||) (needs ||H|| < 1), and its derivative
    with remainder ||B_j|| ||H||^N / N! * 1/(1 - ||H||).
All norms are max-row-sum norms, and every entry of a matrix is bounded in
modulus by that norm.  The target U is itself an interval enclosure, so the
certificate covers the exact (possibly irrational) gate.
"""
from __future__ import annotations

import math

import numpy as np

from ansatz import (BASIS, DIM, N_PARAMS_PER_BLOCK, embed_index,  # noqa: F401
                    equation_indices, project_block, sym_spec)
from gauge_fix import DIAG, n_equations
from interval import IC, IR, asIR, dn, inf_norm_bound, up

_EMBED_CACHE: dict = {}


def embed_ic(G: IC, pair) -> IC:
    pair = tuple(pair)
    if pair not in _EMBED_CACHE:
        _EMBED_CACHE[pair] = embed_index(pair)
    ii, jj, g = _EMBED_CACHE[pair]
    out = [np.zeros((DIM, DIM)) for _ in range(4)]
    for arr, src in zip(out, (G.re.lo, G.re.hi, G.im.lo, G.im.hi)):
        arr[ii, jj] = src.reshape(-1)[g]
    return IC.from_bounds(*out)


def reduced_equations_ic(M: IC, sym_qubit=None) -> IR:
    I, J = equation_indices(sym_qubit)
    lo = np.concatenate([M.re.lo[I, J], M.im.lo[I, J], M.im.lo[DIAG, DIAG]])
    hi = np.concatenate([M.re.hi[I, J], M.im.hi[I, J], M.im.hi[DIAG, DIAG]])
    return IR(lo, hi)


def polar_enclosure(Ghat: np.ndarray) -> IC:
    """Interval enclosure of the exact polar factor of the float matrix Ghat."""
    n = Ghat.shape[0]
    G = IC.point(Ghat)
    E = G.H @ G - IC.eye(n)
    eps = inf_norm_bound(E)
    if eps >= 0.5:
        raise ValueError("matrix too far from unitary for the polar series")
    e = IR.point(eps)
    rho = float((e * e / (IR.point(1.0) - e)).hi)
    corr = IC.eye(n) - E * IR.point(0.5) + IC.box(np.zeros((n, n)), rho)
    return G @ corr


def exp_series(H: IC, dirs: list[IC], N: int = 10):
    """Enclosures of exp(iH) and of its derivatives d/dh_j exp(i(H + h_j B_j)) at h=0
    over the whole box represented by H.  Requires ||H||_inf < 1."""
    n = H.shape[0]
    eta = inf_norm_bound(H)
    if eta >= 1.0:
        raise ValueError("||H|| must be < 1 for the Taylor remainder bound")
    A = H.times_i()
    iB = [B.times_i() for B in dirs]
    T = IC.eye(n)
    P = IC.eye(n)
    dT = [IC.zeros((n, n)) for _ in dirs]
    dP = [IC.zeros((n, n)) for _ in dirs]
    for m in range(1, N + 1):
        inv_m = IR(dn(1.0 / m), up(1.0 / m))
        for j in range(len(dirs)):
            dP[j] = (dP[j] @ A + P @ iB[j]) * inv_m
            dT[j] = dT[j] + dP[j]
        P = (P @ A) * inv_m
        T = T + P
    e = IR.point(eta)
    one_minus = IR.point(1.0) - e
    rem = float((e.pow_int(N + 1) / IR.point(float(math.factorial(N + 1))) / one_minus).hi)
    T = T + IC.box(np.zeros((n, n)), rem)
    drem_base = e.pow_int(N) / IR.point(float(math.factorial(N))) / one_minus
    for j, B in enumerate(dirs):
        nb = IR.point(inf_norm_bound(B))
        dT[j] = dT[j] + IC.box(np.zeros((n, n)), float((drem_base * nb).hi))
    return T, dT


def _evaluate(U_iv: IC, Gs, layout, free, rad: float, N: int, sym_qubit=None):
    """Enclosures of F, F' and Re diag M over the box of radius rad."""
    L = len(Gs)
    Udag = U_iv.H
    blocks, dblocks = [], []  # dblocks[k] = list of (p, dG embedded)
    for k in range(L):
        # exact block-diagonal structure is preserved by the polar factor
        Q = polar_enclosure(project_block(Gs[k], layout[k], sym_qubit))
        pk = [p for p in free if p // N_PARAMS_PER_BLOCK == k]
        dirs = [IC.point(BASIS[p % N_PARAMS_PER_BLOCK]) for p in pk]
        H = IC.zeros((4, 4))
        for d in dirs:
            H = H + d * IR.box(0.0, rad)
        T, dT = exp_series(H, dirs, N)
        blocks.append(embed_ic(Q @ T, layout[k]))
        dblocks.append([(p, embed_ic(Q @ d, layout[k])) for p, d in zip(pk, dT)])
    # prefix / suffix products
    P = [IC.eye(DIM)]
    for k in range(L - 1):
        P.append(blocks[k] @ P[-1])
    S = [IC.eye(DIM)]
    for k in range(L - 1, 0, -1):
        S.append(S[-1] @ blocks[k])
    S = S[::-1]
    W = blocks[L - 1] @ P[L - 1]
    M = W @ Udag
    F = reduced_equations_ic(M, sym_qubit)
    cols = {}
    for k in range(L):
        for p, dG in dblocks[k]:
            cols[p] = reduced_equations_ic((S[k] @ dG @ P[k]) @ Udag, sym_qubit)
    J = IR(np.stack([cols[p].lo for p in free], axis=1), np.stack([cols[p].hi for p in free], axis=1))
    re_diag = M.re[DIAG, DIAG]
    return F, J, re_diag


def krawczyk_verify(U_iv: IC, Gs, layout, free, r: float, N: int = 10, sym_qubit=None) -> dict:
    """Run the Krawczyk test on the box of radius r around the numerical solution.

    With ``sym_qubit`` the certificate is for the Z-invariant family: all
    blocks commute exactly with Z on that qubit, so M = W U^dag is block
    diagonal and the 32 remaining equations force M = I."""
    N_EQ = n_equations(sym_qubit)
    if len(free) != N_EQ:
        raise ValueError(f"need exactly {N_EQ} free coordinates, got {len(free)}")
    F0, J0, _ = _evaluate(U_iv, Gs, layout, free, 0.0, N, sym_qubit)
    FX, JX, re_diag = _evaluate(U_iv, Gs, layout, free, r, N, sym_qubit)
    Jmid = J0.mid()
    Y = np.linalg.inv(Jmid)
    Yi = IR.point(Y)
    X = IR.box(np.zeros((N_EQ, 1)), r)
    K = -(Yi @ F0.reshape(N_EQ, 1)) + (IR.eye(N_EQ) - Yi @ JX) @ X
    inside = X.contains_interior(K)
    diag_pos = bool((re_diag.lo > 0).all())
    return {
        "success": inside and diag_pos,
        "K_inside_X": inside,
        "re_diag_positive": diag_pos,
        "r": r,
        "sym_qubit": sym_qubit,
        "n_eq": N_EQ,
        "K_max_abs": float(K.mag().max()),
        "F0_max_abs": float(F0.mag().max()),
        "YF0_max_abs": float((Yi @ F0.reshape(N_EQ, 1)).mag().max()),
        "I_minus_YJ_norm_bound": inf_norm_bound(IC(IR.eye(N_EQ) - Yi @ JX, IR.zeros((N_EQ, N_EQ)))),
        "cond_Jmid": float(np.linalg.cond(Jmid)),
        "re_diag_min": float(re_diag.lo.min()),
    }


def certify(U_iv: IC, Gs, layout, free, radii=(1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5), N: int = 10,
            sym_qubit=None) -> dict:
    """Try several box radii; return the first success (or the last failure)."""
    last = None
    for r in radii:
        res = krawczyk_verify(U_iv, Gs, layout, free, r, N, sym_qubit)
        res["attempts"] = (last["attempts"] + 1) if last else 1
        if res["success"]:
            return res
        last = res
    return last


def frame_interval(sym) -> IC:
    """Rigorous enclosure of the 8x8 frame change V (products of H, S^dag, I)."""
    s = np.sqrt(0.5)
    inv_sqrt2 = IR(np.array(dn(s)), np.array(up(s)))
    H = IC(IR.point(np.array([[1.0, 1.0], [1.0, -1.0]])), IR.zeros((2, 2))) * inv_sqrt2
    Sdag = IC.point(np.diag([1, -1j]))
    frames = {1: H, 2: H @ Sdag, 3: IC.eye(2)}
    V = [IC.eye(2) for _ in range(3)]
    for q, p in sym_spec(sym):
        V[q] = frames[p]

    def kron(A: IC, B: IC) -> IC:
        n, m = A.shape[0], B.shape[0]
        parts = []
        for arr_a, arr_b in ((A.re, B.re), (A.im, B.im), (A.re, B.im), (A.im, B.re)):
            parts.append(IR(arr_a.lo[:, None, :, None], arr_a.hi[:, None, :, None]) *
                         IR(arr_b.lo[None, :, None, :], arr_b.hi[None, :, None, :]))
        re = (parts[0] - parts[1]).reshape(n * m, n * m)
        im = (parts[2] + parts[3]).reshape(n * m, n * m)
        return IC(re, im)

    return kron(kron(V[0], V[1]), V[2])


def conjugate_target_interval(U_iv: IC, sym) -> IC:
    V = frame_interval(sym)
    return V @ U_iv @ V.H


def target_interval(name_or_matrix) -> IC:
    """Interval enclosure of a target: by gate name, or the exact polar factor of a float matrix."""
    if isinstance(name_or_matrix, str):
        from gates import gate_interval_bounds
        return IC.from_bounds(*gate_interval_bounds(name_or_matrix))
    return polar_enclosure(np.asarray(name_or_matrix, dtype=complex))
