"""Dimension of the exact solution families at the known gates.

null dim of the (symmetry-masked) Jacobian  -  dimension of the gauge group
inside the family  =  number of genuine continuous parameters of the family.
The gauge group contains the interface moves (phase + single-qubit unitary on
the shared qubit) and the merge moves (single-qubit unitary on a qubit that
the block in between does not touch); inside a Z_q-symmetric family a move
on qubit q is restricted to its diagonal part.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "brickwall"))
from ansatz import BASIS, N_PARAMS_PER_BLOCK, PAULIS, embed, param_mask, sym_qubits  # noqa: E402
from newton_polish import jacobian  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def _coeffs(X):
    """Generator coordinates h with sum_j h_j B_j = X (X Hermitian 4x4)."""
    return np.array([np.trace(B @ X).real for B in BASIS])   # tr(B_i B_j) = delta_ij


def gauge_vectors(Gs, layout, sym):
    """Tangent vectors of all gauge moves in the 16L generator coordinates."""
    L = len(Gs)
    sq = set(sym_qubits(sym))
    vecs = []
    for k in range(1, L):
        for pos in (0, 1):
            q = layout[k][pos]
            prev = [m for m in range(k) if q in layout[m]]
            if not prev:
                continue
            m = prev[-1]
            paulis = [3] if q in sq else [1, 2, 3]
            if pos == 0 and k == 1 or True:
                pass
            for p in paulis + ([0] if pos == 0 else []):   # identity = relative phase, once per block
                sigma = np.kron(PAULIS[p], np.eye(2)) if pos == 0 else np.kron(np.eye(2), PAULIS[p])
                # G_k -> G_k exp(i eps sigma):  d G_k = G_k (i sigma)  -> coordinates of sigma
                v = np.zeros(N_PARAMS_PER_BLOCK * L)
                v[N_PARAMS_PER_BLOCK * k: N_PARAMS_PER_BLOCK * (k + 1)] = _coeffs(sigma)
                # G_m -> exp(-i eps sigma') G_m = G_m exp(-i eps G_m^dag sigma' G_m)
                posm = layout[m].index(q)
                sigma_m = np.kron(PAULIS[p], np.eye(2)) if posm == 0 else np.kron(np.eye(2), PAULIS[p])
                v[N_PARAMS_PER_BLOCK * m: N_PARAMS_PER_BLOCK * (m + 1)] = -_coeffs(Gs[m].conj().T @ sigma_m @ Gs[m])
                vecs.append(v)
    return np.array(vecs)


def family_dimension(Gs, layout, sym, tol=1e-7):
    mask = param_mask(layout, sym)
    J = jacobian(Gs, layout)[:, mask]
    s = np.linalg.svd(J, compute_uv=False)
    null = mask.sum() - int((s > tol * s[0]).sum())
    V = gauge_vectors(Gs, layout, sym)[:, mask]
    gauge = int(np.linalg.matrix_rank(V, tol=1e-9))
    # gauge vectors must lie in the null space
    resid = np.linalg.norm(J @ V.T) / max(np.linalg.norm(V), 1e-300)
    return {"null": null, "gauge": gauge, "family": null - gauge, "gauge_in_null": resid}


if __name__ == "__main__":
    import glob
    rows = []
    for f in sorted(glob.glob(os.path.join(HERE, "..", "brickwall", "results", "circuits_nice", "*.npz"))):
        d = np.load(f)
        Gs, layout = list(d["Gs"]), [tuple(int(x) for x in p) for p in d["pairs"]]
        sym = tuple(tuple(int(x) for x in r) for r in d["sym"]) or None
        r = family_dimension(Gs, layout, sym)
        tag = os.path.basename(f)[:-4]
        rows.append((tag, r))
        print(f"{tag:36s} null {r['null']:3d}  gauge {r['gauge']:3d}  family dim {r['family']:3d}  (gauge in null: {r['gauge_in_null']:.0e})")
    with open(os.path.join(HERE, "results", "family_dimensions.md"), "w") as fh:
        fh.write("| circuit | null dim | gauge dim | family dim |\n|---|---|---|---|\n")
        for tag, r in rows:
            fh.write(f"| {tag} | {r['null']} | {r['gauge']} | {r['family']} |\n")
