"""All complex decompositions of the random unitary p0, tracked to a point
U_delta of U(8) at geodesic distance delta from the Toffoli gate.

Every solution orbit over p0 is continued along the geodesic from p0 to
Toffoli, detoured into the complex domain (eps t (1-t) R) so that no real fold
is hit, and polished at the unitary point U_delta.  Reported: how many paths
arrive, how many solutions are real there (sigma-fixed orbits), the (0,1)-block
Weyl coordinates of the real ones (c2 = c3 = 0 would be the Z_0-symmetric
family), the smallest singular values of the real Jacobian (approach to the
positive-dimensional Toffoli fiber) and the block norms (escape to infinity).
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.linalg import expm, logm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "brickwall"))
import complex_system as cs  # noqa: E402
from gates import gate_matrix  # noqa: E402
from homotopy import F, balance, jacobian, track, unpack  # noqa: E402
from monodromy import STATE, invariants  # noqa: E402
from to_toffoli import weyl_from_block  # noqa: E402

DELTAS = [0.1, 0.01, 0.001]


def _init(U0, H, R):
    global _U0, _H, _R
    _U0, _H, _R = U0, H, R


def _point(t, eps=0.15):
    return _U0 @ expm(t * _H) + eps * t * (1 - t) * _R


def _work(z):
    out = []
    t_prev = 0.0
    for delta in DELTAS:
        t = 1 - delta
        z, info = track(z, _point(t_prev), _point(t), max_steps=4000)
        if not info["ok"]:
            return out + [None] * (len(DELTAS) - len(out))
        Ut = _U0 @ expm(t * _H)
        zu, info2 = track(z, _point(t), Ut, max_steps=4000)
        out.append(zu if info2["ok"] else None)
        t_prev = t
    return out


def main(limit=None):
    st = np.load(STATE, allow_pickle=True)
    U0, sols = st["p0"], list(st["sols"])
    if limit:
        sols = sols[:limit]
    T = gate_matrix("Toffoli")
    H = logm(U0.conj().T @ T)
    rng = np.random.default_rng(5)
    R = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    # chunked and resumable: partial results are checkpointed in results/fiber_partial.npz
    PART = os.path.join(HERE, "results", "fiber_partial.npz")
    results = []
    if os.path.exists(PART) and not limit:
        d = np.load(PART, allow_pickle=True)
        if int(d["N"]) == len(sols):
            results = list(d["results"])
            print(f"resuming fiber continuation: {len(results)}/{len(sols)} done", flush=True)
    CH = 600
    with ProcessPoolExecutor(os.cpu_count() or 6, initializer=_init, initargs=(U0, H, R)) as ex:
        while len(results) < len(sols):
            a = len(results)
            results += list(ex.map(_work, sols[a:a + CH], chunksize=4))
            if not limit:
                np.savez(PART, N=len(sols), results=np.array(results, dtype=object))
            print(f"  {len(results)}/{len(sols)} continued", flush=True)
    summary = {"N": len(sols), "stages": []}
    for si, delta in enumerate(DELTAS):
        Ut = U0 @ expm((1 - delta) * H)
        zs = [r[si] for r in results if r[si] is not None]
        sig = [np.linalg.norm(invariants(z) - np.concatenate([cs.block_invariants(G) for G in cs.sigma(unpack(z))]))
               / (1 + np.linalg.norm(invariants(z))) for z in zs]
        reals = [z for z, s in zip(zs, sig) if s < 1e-6]
        smin, c01, norms = [], [], []
        for z in reals:
            s = np.linalg.svd(jacobian(z), compute_uv=False)
            smin.append(float(s[63] / s[0]))
            c01.append([weyl_from_block(G).tolist() for G in (unpack(z)[0], unpack(z)[2], unpack(z)[4])])
            zb = balance(z)
            norms.append(float(max(np.linalg.norm(G) for G in unpack(zb))))
        inv = [invariants(z) for z in reals]
        dmin = min((np.linalg.norm(a - b) / (1 + np.linalg.norm(a)) for i, a in enumerate(inv) for b in inv[i + 1:]), default=None)
        stage = {"delta": delta, "arrived": len(zs), "real": len(reals), "sigma_asym_nonreal_min": float(min([s for s in sig if s >= 1e-6], default=np.nan)),
                 "jacobian_s64_over_s1_real": smin, "max_c2_c3_of_01_blocks_real": [float(max(max(c[1], abs(c[2])) for c in cc)) for cc in c01],
                 "max_block_norm_real": norms, "min_invariant_distance_real": dmin}
        summary["stages"].append(stage)
        print(f"delta={delta}: arrived {len(zs)}/{len(sols)}, real {len(reals)}; real Jacobian s64/s1: "
              f"{', '.join(f'{x:.0e}' for x in sorted(smin)[:8])}{' ...' if len(smin) > 8 else ''}; "
              f"max (c2,|c3|)/pi of (0,1) blocks: {', '.join(f'{x/np.pi:.2f}' for x in sorted(stage['max_c2_c3_of_01_blocks_real']))}", flush=True)
    with open(os.path.join(HERE, "results", "fiber_at_toffoli.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    np.savez(os.path.join(HERE, "results", "fiber_at_toffoli.npz"), U0=U0, R=R,
             sols=np.array([[r[si] if r[si] is not None else np.full(96, np.nan) for si in range(len(DELTAS))] for r in results]))


if __name__ == "__main__":
    main(limit=int(sys.argv[1]) if len(sys.argv) > 1 else None)
