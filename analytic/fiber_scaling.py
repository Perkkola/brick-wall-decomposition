"""Gauge-robust dimension of the Toffoli-fiber component each generic orbit
approaches: a singular value of the Jacobian that belongs to a tangent
direction of a positive-dimensional component shrinks linearly with delta
(ratio ~0.1 between delta = 0.01 and 0.001), one that belongs to a fold-like
coalescence shrinks like sqrt(delta) (ratio ~0.32), all others stay put.
Counting from the smallest singular value upwards: n_lin = ratios < 0.2,
then n_sqrt = ratios in [0.2, 0.5).  Also records whether the orbit is
unitary (sigma-fixed) at delta = 0.001, whether its (0,1)-blocks have
c2 = c3 = 0 (the Z0-symmetric family), the smallest block determinant after
balancing and the determinant-sign block.  Writes results/fiber_scaling.npz
and .json.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "brickwall"))
import complex_system as cs  # noqa: E402
from homotopy import balance, jacobian, unpack  # noqa: E402
from monodromy import invariants  # noqa: E402
from to_toffoli import weyl_from_block  # noqa: E402

NPZ = os.path.join(HERE, "results", "fiber_at_toffoli.npz")
OUT = os.path.join(HERE, "results", "fiber_scaling")


def _one(args):
    z1, z2, sq = args
    sa = np.linalg.svd(jacobian(z1), compute_uv=False)[:64]
    sb = np.linalg.svd(jacobian(z2), compute_uv=False)[:64]
    ratio = sb / sa
    k = 0
    while k < 64 and ratio[63 - k] < 0.2:
        k += 1
    m = 0
    while k + m < 64 and 0.2 <= ratio[63 - k - m] < 0.5:
        m += 1
    a = invariants(z2)
    b = np.concatenate([cs.block_invariants(G) for G in cs.sigma(unpack(z2))])
    real = np.linalg.norm(a - b) / (1 + np.linalg.norm(a)) < 1e-6
    Gs = unpack(z2)
    sym = max(max(weyl_from_block(G)[1], abs(weyl_from_block(G)[2])) for G in (Gs[0], Gs[2], Gs[4])) / np.pi < 0.02
    mindet = min(abs(np.linalg.det(G)) for G in unpack(balance(z2)))
    dsign = np.sign((np.prod([np.linalg.det(G) for G in Gs]) / sq).real)
    return k, m, int((sb / sb[0] < 1e-3).sum()), bool(real), bool(sym), float(mindet), int(dsign)


def hist(x):
    u, c = np.unique(x, return_counts=True)
    return {int(a): int(b) for a, b in zip(u, c)}


def main(log=print):
    from scipy.linalg import expm, logm
    from gates import gate_matrix
    d = np.load(NPZ, allow_pickle=True)
    U0, sols = d["U0"], d["sols"]
    H = logm(U0.conj().T @ gate_matrix("Toffoli"))
    ok = ~np.isnan(sols[:, 1, 0]) & ~np.isnan(sols[:, 2, 0])
    sq = np.sqrt(np.linalg.det(U0 @ expm((1 - 0.001) * H)))
    with ProcessPoolExecutor(os.cpu_count() or 4) as ex:
        rows = list(ex.map(_one, [(z1, z2, sq) for z1, z2 in zip(sols[ok, 1, :], sols[ok, 2, :])], chunksize=16))
    lin, sqr, thr, real, sym, mindet, dsign = (np.array(c) for c in zip(*rows))
    np.savez(OUT + ".npz", idx=np.where(ok)[0], lin=lin, sqrt=sqr, thr=thr, real=real, sym=sym, mindet=mindet, dsign=dsign)
    res = {
        "orbits": int(ok.sum()),
        "linear dims, all": hist(lin),
        "sqrt-like extra directions, all": hist(sqr),
        "linear dims of orbits with no sqrt directions": hist(lin[sqr == 0]),
        "linear dims of orbits with sqrt directions": hist(lin[sqr > 0]),
        "unitary": int(real.sum()), "linear dims, unitary": hist(lin[real]), "sqrt dirs, unitary": hist(sqr[real]),
        "unitary & Z0-symmetric Weyl": int((real & sym).sum()), "linear dims, unitary & symmetric": hist(lin[real & sym]),
        "linear dims, unitary & unsymmetric": hist(lin[real & ~sym]),
        "symmetric Weyl, all": int(sym.sum()), "linear dims, symmetric": hist(lin[sym]),
        "det sign of unitary (+,-)": [int((real & (dsign > 0)).sum()), int((real & (dsign < 0)).sum())],
        "orbits with min |det G_k| < 1e-3": int((mindet < 1e-3).sum()),
        "linear dims of those": hist(lin[mindet < 1e-3]),
        "min|det| quantiles 1,10,50 %": np.quantile(mindet, [0.01, 0.1, 0.5]).tolist(),
    }
    json.dump(res, open(OUT + ".json", "w"), indent=1)
    for k, v in res.items():
        log(f"{k}: {v}")
    return res


if __name__ == "__main__":
    main(log=lambda s: print(s, flush=True))
