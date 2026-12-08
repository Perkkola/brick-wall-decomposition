"""Local monodromy around the branch points nearest to the base point p0.

A small loop U(theta) = p0 + r e^{i theta} V (V a fixed random complex direction)
in the complex line through p0 encloses exactly the branch points of the
discriminant restricted to that line with |t| < r.  det U does not wind around
zero on such a loop, so the loop never swaps the two determinant-sign blocks;
an odd permutation therefore proves that the monodromy group is not contained
in the index-2 subgroup {sign = block swap} of S_7776 wr S_2, i.e. that it is
the full wreath product.  The cycle structure of the permutation is the local
monodromy of the enclosed branch points (a transposition for a simple fold).

Usage: uv run python -I analytic/local_monodromy.py r1 [r2 ...] [--seed k] [--workers w]
Writes results/local_monodromy.json (one entry per radius).
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from homotopy import jacobian, track  # noqa: E402
from monodromy import STATE, invariants, match  # noqa: E402

OUT = os.path.join(HERE, "results", "local_monodromy.json")
TIGHT = dict(dt0=0.005, dt_min=1e-11, dt_max=0.03, max_steps=40000)


def _init(pts):
    global _PTS
    _PTS = pts


def _go(args):
    i, z, tight = args
    kw = TIGHT if tight else dict(max_steps=6000)
    for Ua, Ub in zip(_PTS, _PTS[1:]):
        z, info = track(z, Ua, Ub, **kw)
        if not info["ok"]:
            return i, None
    return i, z


def circle_points(p0, V, r, n=12):
    ts = r * np.exp(2j * np.pi * np.arange(n + 1) / n)
    return [p0] + [p0 + t * V for t in ts] + [p0]


def nontrivial_cycles(perm):
    seen = np.zeros(len(perm), bool)
    out = []
    for i in range(len(perm)):
        if seen[i] or perm[i] < 0:
            continue
        c, j = [], i
        while not seen[j] and perm[j] >= 0:
            seen[j] = True
            c.append(int(j))
            j = perm[j]
        if len(c) > 1:
            out.append(c)
    return out


def run_radius(sols, table, p0, V, r, workers, log):
    N = len(sols)
    pts = circle_points(p0, V, r)
    perm = np.full(N, -1)
    t0 = time.time()
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(pts,)) as ex:
        for i, z in ex.map(_go, [(i, sols[i], False) for i in range(N)], chunksize=8):
            if z is not None:
                perm[i] = match(invariants(z), table)
        todo = [i for i in range(N) if perm[i] < 0]
        log(f"  r={r:g}: first pass {N - len(todo)}/{N} resolved, {time.time() - t0:.0f}s; retrying {len(todo)} tight")
        for i, z in ex.map(_go, [(i, sols[i], True) for i in todo], chunksize=1):
            if z is not None:
                perm[i] = match(invariants(z), table)
    unresolved = [int(i) for i in range(N) if perm[i] < 0]
    valid = perm[perm >= 0]
    collisions = len(valid) - len(set(valid.tolist()))
    cyc = nontrivial_cycles(perm)
    parity = sum(len(c) - 1 for c in cyc) % 2
    return dict(r=r, cycles=cyc, parity=int(parity), unresolved=unresolved,
                collisions=int(collisions), time=time.time() - t0)


def main(radii, seed=0, workers=None, log=print):
    d = np.load(STATE, allow_pickle=True)
    p0, sols = d["p0"], list(d["sols"])
    N = len(sols)
    table = np.array([invariants(z) for z in sols])
    rng = np.random.default_rng(seed)
    V = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    V /= np.linalg.norm(V)
    s = np.array([np.linalg.svd(jacobian(z), compute_uv=False) for z in sols])
    s64 = s[:, 63]
    log(f"N={N}; s64 at p0: min {s64.min():.2e}, median {np.median(s64):.2e}; "
        f"sheets with s64 < 1e-5: {(s64 < 1e-5).sum()}, < 1e-4: {(s64 < 1e-4).sum()}")
    results = []
    if os.path.exists(OUT):
        results = json.load(open(OUT))
    for r in radii:
        res = run_radius(sols, table, p0, V, r, workers or (os.cpu_count() or 4), log)
        res["seed"] = seed
        res["s64_of_moved"] = [[float(s64[i]) for i in c] for c in res["cycles"]]
        log(f"  r={r:g}: cycles {[len(c) for c in res['cycles']]} parity {res['parity']} "
            f"unresolved {len(res['unresolved'])} collisions {res['collisions']} {res['time']:.0f}s")
        for c, ss in zip(res["cycles"], res["s64_of_moved"]):
            log(f"    cycle {c} s64 {['%.1e' % x for x in ss]}")
        results.append(res)
        json.dump(results, open(OUT, "w"), indent=1)
    return results


if __name__ == "__main__":
    args = sys.argv[1:]
    seed, workers = 0, None
    if "--seed" in args:
        k = args.index("--seed"); seed = int(args[k + 1]); del args[k:k + 2]
    if "--workers" in args:
        k = args.index("--workers"); workers = int(args[k + 1]); del args[k:k + 2]
    radii = [float(a) for a in args] or [1e-2]
    main(radii, seed=seed, workers=workers, log=lambda s: print(s, flush=True))
