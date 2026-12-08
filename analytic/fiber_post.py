"""Post-processing of fiber_at_toffoli.npz: how the generic fiber coalesces
into the positive-dimensional Toffoli fiber.

For every orbit that arrived at U_delta (unitary point at geodesic distance
delta from Toffoli) we report the singular values of the 64 x 96 Jacobian
(the number of singular values that shrink with delta is the dimension of
the Toffoli-fiber component the orbit approaches), the largest block norm
after balancing (escape to infinity = a block leaving GL(4)), the sigma
asymmetry (0 for a unitary decomposition) and the determinant sign block.
Writes results/fiber_post.json.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import complex_system as cs  # noqa: E402
from homotopy import balance, jacobian, unpack  # noqa: E402
from monodromy import invariants  # noqa: E402

NPZ = os.path.join(HERE, "results", "fiber_at_toffoli.npz")
OUT = os.path.join(HERE, "results", "fiber_post.json")
DELTAS = [0.1, 0.01, 0.001]


def sigma_asym(z):
    a = invariants(z)
    b = np.concatenate([cs.block_invariants(G) for G in cs.sigma(unpack(z))])
    return float(np.linalg.norm(a - b) / (1 + np.linalg.norm(a)))


def stage_stats(Z, Ut):
    ok = ~np.isnan(Z[:, 0])
    rows = []
    for z in Z[ok]:
        s = np.linalg.svd(jacobian(z), compute_uv=False)
        s = s / s[0]
        zb = balance(z)
        dets = np.prod([np.linalg.det(G) for G in unpack(z)]) / np.sqrt(np.linalg.det(Ut))
        rows.append(dict(s=s[:64], norm=float(max(np.linalg.norm(G) for G in unpack(zb))),
                         asym=sigma_asym(z), detsign=int(np.sign(dets.real))))
    return ok, rows


def hist_small(rows, thr):
    """Number of orbits by count of singular values (relative) below thr."""
    counts = [int((r["s"] < thr).sum()) for r in rows]
    return {str(k): int(v) for k, v in zip(*np.unique(counts, return_counts=True))}, counts


def main(log=print):
    d = np.load(NPZ, allow_pickle=True)
    U0, sols = d["U0"], d["sols"]
    sys.path.insert(0, os.path.join(HERE, "..", "brickwall"))
    from gates import gate_matrix
    from scipy.linalg import expm, logm
    T = gate_matrix("Toffoli")
    H = logm(U0.conj().T @ T)
    N = sols.shape[0]
    summary = {"N": int(N), "stages": []}
    prev_counts = None
    for si, delta in enumerate(DELTAS):
        Ut = U0 @ expm((1 - delta) * H)
        ok, rows = stage_stats(sols[:, si, :], Ut)
        asym = np.array([r["asym"] for r in rows])
        norms = np.array([r["norm"] for r in rows])
        st = {"delta": delta, "arrived": int(ok.sum()), "failed": int((~ok).sum()),
              "real (asym<1e-6)": int((asym < 1e-6).sum()), "near real (asym<1e-3)": int((asym < 1e-3).sum()),
              "detsign +/-": [int((np.array([r['detsign'] for r in rows]) > 0).sum()),
                              int((np.array([r['detsign'] for r in rows]) < 0).sum())],
              "block norm quantiles (50,90,99,max)": [float(x) for x in np.quantile(norms, [0.5, 0.9, 0.99, 1.0])],
              "orbits with block norm > 100": int((norms > 100).sum()),
              "s64/s1 quantiles (1,10,50,90)": [float(x) for x in np.quantile([r["s"][63] for r in rows], [0.01, 0.1, 0.5, 0.9])]}
        for thr in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3):
            h, counts = hist_small(rows, thr)
            st[f"orbits by number of singular values < {thr:g}"] = h
        summary["stages"].append(st)
        log(f"delta={delta}: arrived {ok.sum()}/{N}, real {(asym < 1e-6).sum()}, near-real {(asym < 1e-3).sum()}, "
            f"block norm max {norms.max():.3g}, >100: {(norms > 100).sum()}")
        for thr in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3):
            log(f"   #sv < {thr:g}: {st[f'orbits by number of singular values < {thr:g}']}")
    json.dump(summary, open(OUT, "w"), indent=1)
    return summary


if __name__ == "__main__":
    main(log=lambda s: print(s, flush=True))
