"""Continuation of the decompositions of a random unitary toward the Toffoli gate.

Real solutions of U_0 = p0 (the monodromy base point) are found by the real
pipeline, then tracked with the gauge-free complex tracker along the geodesic
U(t) = U_0 exp(t log(U_0^dag T)) in U(8), detoured into the complex domain by
eps t(1-t) R (random complex R) so that real folds are avoided.  At the
stages delta = 1 - t the solutions are tested for reality (invariants of the
sigma-conjugate equal to the invariants of the tuple), for closeness to the
Z_0-symmetric family ((0,1) blocks of controlled type: Weyl c2 = c3 = 0) and
for coalescence (minimum distance between distinct real orbits).
"""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy.linalg import expm, logm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "brickwall"))
from analyze_circuits import invariants_from_weyl  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
import complex_system as cs  # noqa: E402
from gates import gate_matrix  # noqa: E402
from homotopy import F, pack, track, unpack  # noqa: E402
from newton_polish import newton_polish  # noqa: E402
from sweeps import sweep_optimize  # noqa: E402

STAGES = [0.8, 0.6, 0.4, 0.2, 0.1, 0.03, 0.01, 0.003]


def invariants(z):
    return np.concatenate([cs.block_invariants(G) for G in unpack(z)])


def is_real(z, rtol=1e-6):
    a, b = invariants(z), np.concatenate([cs.block_invariants(G) for G in cs.sigma(unpack(z))])
    return np.linalg.norm(a - b) / (1 + np.linalg.norm(a)) < rtol


def weyl_from_block(G):
    """Weyl coordinates from the complexified invariants (valid for real orbits)."""
    i1, i2, _ = cs.block_invariants(G)
    G1, G2 = i1 / 16, (i1 - i2) / 4
    best = None
    rng = np.random.default_rng(0)
    for s in [np.zeros(3), np.array([np.pi / 4, 0, 0]), np.array([np.pi / 8, 0, 0])] + [rng.uniform(0, np.pi / 4, 3) for _ in range(12)]:
        r = minimize(lambda c: abs(invariants_from_weyl(c)[0] - G1) ** 2 + abs(invariants_from_weyl(c)[1] - G2) ** 2,
                     s, method="L-BFGS-B", bounds=[(0, np.pi / 4)] * 2 + [(-np.pi / 4, np.pi / 4)])
        if best is None or r.fun < best.fun:
            best = r
    c = np.sort(np.abs(best.x))[::-1]
    return c


def main():
    st = np.load(os.path.join(HERE, "results", "monodromy_state.npz"), allow_pickle=True)
    U0 = st["p0"]
    T = gate_matrix("Toffoli")
    H = logm(U0.conj().T @ T)
    rng = np.random.default_rng(5)
    R = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))

    def path_point(t, eps=0.15):
        return U0 @ expm(t * H) + eps * t * (1 - t) * R

    layout = cs.LAYOUT
    rng2 = np.random.default_rng(1)
    sols = []
    for r in range(40):
        res = sweep_optimize(U0, layout, n_restarts=1, max_sweeps=500, seed=100 + r, target_infidelity=1e-9)
        Gs, info = newton_polish(U0, res["Gs"], layout)
        if info["final_residual"] < 1e-12:
            z = pack(Gs)
            if all(np.linalg.norm(invariants(z) - invariants(s)) > 1e-6 * (1 + np.linalg.norm(invariants(z))) for s in sols):
                sols.append(z)
    print(f"{len(sols)} distinct real solutions of U_0 from 40 restarts; all real by sigma-test: {all(is_real(z) for z in sols)}", flush=True)
    cur = sols
    t_prev = 0.0
    for delta in STAGES:
        t = 1 - delta
        nxt, ok = [], 0
        for z in cur:
            z1, info = track(z, path_point(t_prev), path_point(t))
            nxt.append(z1 if info["ok"] else None)
            ok += info["ok"]
        cur = [z for z in nxt if z is not None]          # stays on the detoured path
        # copies polished at the exact unitary point of the geodesic, for the reports only
        Ut = U0 @ expm(t * H)
        pol = []
        for z in cur:
            z2, info = track(z, path_point(t), Ut)
            if info["ok"]:
                pol.append(z2)
        sig = [np.linalg.norm(invariants(z) - np.concatenate([cs.block_invariants(G) for G in cs.sigma(unpack(z))])) / (1 + np.linalg.norm(invariants(z))) for z in pol]
        reals = [z for z, sgm in zip(pol, sig) if sgm < 1e-6]
        c01 = [[weyl_from_block(G) for G in (unpack(z)[0], unpack(z)[2], unpack(z)[4])] for z in reals]
        off = [max(max(c[1], abs(c[2])) for c in cs_) for cs_ in c01]
        inv = [invariants(z) for z in reals]
        dmin = min((np.linalg.norm(a - b) / (1 + np.linalg.norm(a)) for i, a in enumerate(inv) for b in inv[i + 1:]), default=float("nan"))
        print(f"delta={delta:6.3f}: tracked {ok}/{len(nxt)}, polished at U(t) {len(pol)}, real {len(reals)}/{len(pol)} "
              f"(sigma-asymmetry: {', '.join(f'{x:.0e}' for x in sorted(sig))}), "
              f"max (c2,|c3|) of the (0,1) blocks over real solutions: {', '.join(f'{x/np.pi:.3f}' for x in sorted(off))} pi; "
              f"min relative invariant distance between real orbits {dmin:.1e}", flush=True)
        t_prev = t
    np.savez(os.path.join(HERE, "results", "to_toffoli.npz"), sols=np.array(cur), U0=U0)


if __name__ == "__main__":
    main()
