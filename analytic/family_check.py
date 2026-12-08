"""Are the non-gauge null directions at the known gates genuine family directions?

For a solution G of a symmetric family: take a null vector v of the masked
Jacobian orthogonal to the gauge vectors, step G exp(i eps v), re-polish with
Newton inside the family and compare the complex canonical forms (16 slice
representatives) of start and end.  A genuine family direction moves the
canonical form by O(eps); a singular (non-integrable) direction brings Newton
back to the start orbit (or to another orbit at distance >> eps).
Also verifies the analytic form of the Toffoli family on the tri layout:
M^dag (x kron y) M is in the CNOT class, x = d_0^dag d_1, y = b_0^dag b_1.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "brickwall"))
from analyze_circuits import weyl_coordinates  # noqa: E402
from ansatz import BASIS, N_PARAMS_PER_BLOCK, block_index_sets, conjugate_target, named_layouts, param_mask, project_block  # noqa: E402
from family_dimension import family_dimension, gauge_vectors  # noqa: E402
from gates import gate_matrix  # noqa: E402
from newton_polish import apply_step, jacobian, newton_polish  # noqa: E402
from patterns import enumerate_solutions  # noqa: E402
import complex_system as cs  # noqa: E402


def canonical_distance(GsA, GsB):
    """min over the 16x16 slice representatives of ||a - b|| (chain layouts only)."""
    rng = np.random.default_rng(123)      # a generic gauge moves symmetric tuples off the slice's bad locus
    GsA = cs.gauge_transform(GsA, rng); GsB = cs.gauge_transform(GsB, np.random.default_rng(123))
    ra = [np.concatenate([G.reshape(-1) for G in r]) for r in cs.canonicalize(GsA)]
    rb = [np.concatenate([G.reshape(-1) for G in r]) for r in cs.canonicalize(GsB)]
    return min(np.linalg.norm(a - b) for a in ra for b in rb) / max(np.linalg.norm(ra[0]), 1)


def integrability(U, Gs, layout, sym, eps=1e-2):
    """For every non-gauge null direction v: step G exp(i eps v) (inside the
    family), re-polish, and return ||correction|| / ||step||.  A genuine family
    direction needs a second-order correction (ratio ~ eps); a singular
    direction needs a first-order one (ratio ~ 1)."""
    mask = param_mask(layout, sym)
    J = jacobian(Gs, layout)[:, mask]
    _, s, Vt = np.linalg.svd(J)
    rank = int((s > 1e-7 * s[0]).sum())
    N = Vt[rank:].conj().T
    V = gauge_vectors(Gs, layout, sym)[:, mask]
    Q, _ = np.linalg.qr(V.T)
    Nng = N - Q @ (Q.T @ N)
    u, sv, _ = np.linalg.svd(Nng, full_matrices=False)
    dirs = u[:, sv > 1e-8]
    ratios = []
    for i in range(dirs.shape[1]):
        d = np.zeros(mask.size); d[mask] = eps * dirs[:, i].real
        G1 = [project_block(G, p, sym) for G, p in zip(apply_step(Gs, d), layout)]
        G2, info = newton_polish(U, G1, layout, sym_qubit=sym)
        step = np.sqrt(sum(np.linalg.norm(a - b) ** 2 for a, b in zip(G1, Gs)))
        corr = np.sqrt(sum(np.linalg.norm(a - b) ** 2 for a, b in zip(G2, G1)))
        ratios.append(corr / step if info["final_residual"] < 1e-12 else np.inf)
    return np.array(ratios)


if __name__ == "__main__":
    cases = [("Toffoli", "tri", 5, ((0, 3),)), ("Fredkin", "tri", 5, ((0, 3),)),
             ("Toffoli", "chain01", 6, ((0, 3),)), ("Fredkin", "chain01", 6, ((0, 3),)),
             ("Margolus", "chain12", 3, None), ("Toffoli", "barenco", 5, ((0, 3), (2, 1)))]
    if len(sys.argv) > 1:
        cases = [c for c in cases if c[1] == sys.argv[1]]
    for gate, family, L, sym in cases:
        layout = named_layouts(L)[family]
        U = conjugate_target(gate_matrix(gate), sym) if sym else gate_matrix(gate)
        sols = enumerate_solutions(U, layout, sym, n_restarts=8, seed=11)
        dims = [family_dimension(Gs, layout, sym)["family"] for Gs in sols]
        print(f"{gate} {family} L={L} sym={sym}: family dim at {len(sols)} random solutions: {dims}")
        r = integrability(U, sols[0], layout, sym)
        print(f"   {len(r)} non-gauge null directions; correction/step ratios (eps = 1e-2): "
              + ", ".join(f"{x:.0e}" for x in r))
        if sym is not None:
            # the same solutions inside the plain (unsymmetric) system, and plain solutions
            plain = [family_dimension(Gs, layout, None)["family"] for Gs in sols[:4]]
            psols = enumerate_solutions(U, layout, None, n_restarts=8, seed=12)
            pdims = [family_dimension(Gs, layout, None)["family"] for Gs in psols]
            print(f"   plain-system family dim: at the symmetric solutions {plain}; at {len(psols)} unsymmetric solutions {pdims}")
    # analytic structure of the Toffoli tri family
    d = np.load(os.path.join(HERE, "..", "brickwall", "results", "circuits_nice", "Toffoli_tri_L5_symZ0.npz"))
    Gs = list(d["Gs"]); layout = [tuple(int(x) for x in p) for p in d["pairs"]]
    def sub(G, pair):
        s0, s1 = block_index_sets(pair, ((0, 3),))
        return G[np.ix_(s0, s0)], G[np.ix_(s1, s1)]
    a0, a1 = sub(Gs[0], layout[0]); M1 = Gs[1]; b0, b1 = sub(Gs[2], layout[2]); d0, d1 = sub(Gs[3], layout[3]); M2 = Gs[4]
    x = d0.conj().T @ d1; y = b0.conj().T @ b1
    K = M1.conj().T @ np.kron(x, y) @ M1
    c, fit = weyl_coordinates(K)
    print("Toffoli tri family: Weyl coords of M1^dag (x kron y) M1 =", np.round(c / np.pi, 6), "pi  (CNOT class = (0.25, 0, 0)), fit", f"{fit:.0e}")
    # and M2 = phase (a0^dag kron I) M1^dag (d0^dag kron b0^dag) up to a phase
    M2_pred = np.kron(a0.conj().T, np.eye(2)) @ M1.conj().T @ np.kron(d0.conj().T, b0.conj().T)
    ph = np.vdot(M2_pred.reshape(-1), M2.reshape(-1)); ph /= abs(ph)
    print("   ||M2 - phase * (a0^dag x I) M1^dag (d0^dag x b0^dag)|| =", f"{np.linalg.norm(M2 - ph * M2_pred):.1e}")
