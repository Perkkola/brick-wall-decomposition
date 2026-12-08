"""Zoom into the disc of local_monodromy.py: track only the sheets moved by the
big loop around smaller circles (centre c, radius r, same line p0 + t V), to
isolate single branch points.  A sheet not moved by the big loop can only be
moved by a sub-loop if two enclosed branch points swap the same pair, which
is negligible at this density.  Any sub-loop with an odd permutation proves
the full wreath product (no sub-loop winds det U).

Usage: uv run python -I analytic/local_monodromy_zoom.py [--seed k] [--workers w] [--big r]
Writes results/local_monodromy_zoom.json.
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
from local_monodromy import OUT as BIG, _go, _init, nontrivial_cycles  # noqa: E402
from monodromy import STATE, invariants, match  # noqa: E402

OUT = os.path.join(HERE, "results", "local_monodromy_zoom.json")


def loop_points(p0, V, c, r, n=12):
    ts = c + r * np.exp(2j * np.pi * np.arange(n + 1) / n)
    return [p0] + [p0 + t * V for t in ts] + [p0]


def run_loop(ex_args, sheets, sols, table, p0, V, c, r):
    pts = loop_points(p0, V, c, r)
    perm = {}
    t0 = time.time()
    with ProcessPoolExecutor(ex_args, initializer=_init, initargs=(pts,)) as ex:
        for i, z in ex.map(_go, [(i, sols[i], False) for i in sheets], chunksize=2):
            perm[i] = -1 if z is None else match(invariants(z), table)
        todo = [i for i in sheets if perm[i] < 0]
        for i, z in ex.map(_go, [(i, sols[i], True) for i in todo], chunksize=1):
            perm[i] = -1 if z is None else match(invariants(z), table)
    full = np.arange(len(sols))
    for i, j in perm.items():
        full[i] = j
    cyc = nontrivial_cycles(full)
    parity = sum(len(k) - 1 for k in cyc) % 2
    outside = sorted(set(j for k in cyc for j in k) - set(sheets))
    return dict(centre=[c.real, c.imag], r=r, cycles=cyc, parity=int(parity),
                unresolved=[int(i) for i, j in perm.items() if j < 0],
                moved_outside_subset=[int(j) for j in outside], time=time.time() - t0)


def main(seed=0, workers=3, big_r=1e-2, log=print):
    d = np.load(STATE, allow_pickle=True)
    p0, sols = d["p0"], list(d["sols"])
    table = np.array([invariants(z) for z in sols])
    rng = np.random.default_rng(seed)
    V = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    V /= np.linalg.norm(V)
    big = [e for e in json.load(open(BIG)) if e["r"] == big_r and e["seed"] == seed]
    sheets = sorted(set(j for c in big[-1]["cycles"] for j in c))
    log(f"{len(sheets)} sheets moved by the loop of radius {big_r:g}")
    loops = [(0j, big_r / 2), (0j, big_r / 4), (0j, big_r / 8), (0j, big_r / 16)]
    for sx in (-1, 1):
        for sy in (-1, 1):
            loops.append(((sx + 1j * sy) * big_r / 2, 0.35 * big_r))
    results = []
    for c, r in loops:
        res = run_loop(workers, sheets, sols, table, p0, V, c, r)
        results.append(res)
        log(f"centre {c:.4g} r {r:.3g}: cycles {res['cycles']} parity {res['parity']} "
            f"unresolved {res['unresolved']} outside {res['moved_outside_subset']} {res['time']:.0f}s")
        json.dump(results, open(OUT, "w"), indent=1)
        if res["parity"] == 1 and not res["unresolved"]:
            log("odd sub-loop found: the monodromy group is the full wreath product")
    return results


if __name__ == "__main__":
    args = sys.argv[1:]
    seed, workers, big_r = 0, 3, 1e-2
    if "--seed" in args:
        k = args.index("--seed"); seed = int(args[k + 1]); del args[k:k + 2]
    if "--workers" in args:
        k = args.index("--workers"); workers = int(args[k + 1]); del args[k:k + 2]
    if "--big" in args:
        k = args.index("--big"); big_r = float(args[k + 1]); del args[k:k + 2]
    main(seed=seed, workers=workers, big_r=big_r, log=lambda s: print(s, flush=True))
