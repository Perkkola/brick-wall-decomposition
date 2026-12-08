"""Complete monodromy permutations for the group analysis.

The counting run tracks every known solution around random loops but loses a
few percent of the paths (tracker breakdowns near close encounters), so none of
its recorded permutations is complete.  Here each loop p0 -> p1 -> p2 -> p0 is
tracked forward with the default tracker, the failed or colliding paths are
retried with a tight tracker, and the still-unresolved sources are matched by
tracking the unreached targets backwards around the loop.  The loop parameters
and the permutations are saved to results/group_perms.npz.

    uv run python -I analytic/group_loops.py [n_loops] [seed]
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import complex_system as cs  # noqa: E402
from homotopy import track  # noqa: E402
from monodromy import STATE, haar_tuple, invariants, match  # noqa: E402

OUT = os.path.join(HERE, "results", "group_perms.npz")
TIGHT = dict(dt0=0.005, dt_min=1e-11, dt_max=0.03, max_steps=40000)


def _init(params):
    global _P
    _P = params


def _go(args):
    i, z, reverse, tight = args
    ps = [_P[0]] + list(_P[1:])[::-1] if reverse else list(_P)   # p0 -> p2 -> p1 -> p0 when reversed
    kw = TIGHT if tight else dict(max_steps=6000)
    for Ua, Ub in zip(ps, ps[1:] + ps[:1]):
        z, info = track(z, Ua, Ub, **kw)
        if not info["ok"]:
            return i, None
    return i, z


def one_loop(ex, sols, table, params, log):
    N = len(sols)
    img = np.full(N, -1)
    stats = {}

    def assign(results, label):
        hits = 0
        for i, z in results:
            if z is None:
                continue
            j = match(invariants(z), table)
            if j < 0:
                stats.setdefault("new_orbits", 0)
                stats["new_orbits"] += 1
                continue
            img[i] = j
            hits += 1
        # collisions: targets hit more than once -> unassign all of them
        tgt, cnt = np.unique(img[img >= 0], return_counts=True)
        bad = set(tgt[cnt > 1].tolist())
        coll = 0
        for i in range(N):
            if img[i] in bad:
                img[i] = -1
                coll += 1
        stats[label] = {"resolved": int((img >= 0).sum()), "collision_paths": coll}
        return hits

    t0 = time.time()
    assign(ex.map(_go, [(i, sols[i], False, False) for i in range(N)], chunksize=4), "forward")
    log(f"  forward: {stats['forward']}, {time.time() - t0:.0f}s")
    todo = np.where(img < 0)[0]
    if len(todo):
        t0 = time.time()
        assign(ex.map(_go, [(i, sols[i], False, True) for i in todo], chunksize=1), "forward_tight")
        log(f"  forward tight ({len(todo)} paths): {stats['forward_tight']}, {time.time() - t0:.0f}s")
    srcs = np.where(img < 0)[0]
    tgts = np.setdiff1d(np.arange(N), img[img >= 0])
    if len(srcs):
        t0 = time.time()
        back = {}
        for tight in (False, True):
            left = [t for t in tgts if t not in back]
            if not left:
                break
            for t, z in ex.map(_go, [(t, sols[t], True, tight) for t in left], chunksize=1):
                if z is None:
                    continue
                s = match(invariants(z), table)
                if s >= 0 and img[s] < 0:
                    back[t] = s
        # accept backward matches that are consistent (one source per target)
        used = {}
        for t, s in back.items():
            used.setdefault(s, []).append(t)
        for s, ts in used.items():
            if len(ts) == 1:
                img[s] = ts[0]
        stats["backward"] = {"targets": int(len(tgts)), "matched": int(len(back)), "resolved": int((img >= 0).sum())}
        log(f"  backward ({len(tgts)} targets): {stats['backward']}, {time.time() - t0:.0f}s")
    srcs = np.where(img < 0)[0]
    tgts = np.setdiff1d(np.arange(N), img[img >= 0])
    if len(srcs) == 1 and len(tgts) == 1:
        img[srcs[0]] = tgts[0]
        stats["forced_last"] = True
    stats["unresolved"] = int((img < 0).sum())
    stats["complete"] = bool((img >= 0).all() and len(set(img.tolist())) == N)
    return img, stats


def main(n_loops=3, seed=11, log=print):
    st = np.load(STATE, allow_pickle=True)
    p0, sols = st["p0"], list(st["sols"])
    N = len(sols)
    table = np.array([invariants(z) for z in sols])
    rng = np.random.default_rng(seed)
    perms, plist, stats_all = [], [], []
    if os.path.exists(OUT):
        d = np.load(OUT, allow_pickle=True)
        if d["N"] == N:
            perms, plist, stats_all = list(d["perms"]), list(d["params"]), list(d["stats"])
            log(f"resuming with {len(perms)} loops done")
            rng = np.random.default_rng(seed + len(perms))
    while len(perms) < n_loops:
        p1 = cs.product(haar_tuple(rng, 0.3))
        p2 = cs.product(haar_tuple(rng, 0.3))
        params = [p0, p1, p2]
        log(f"loop {len(perms) + 1}: N={N}")
        t0 = time.time()
        with ProcessPoolExecutor(os.cpu_count() or 6, initializer=_init, initargs=(params,)) as ex:
            img, stats = one_loop(ex, sols, table, params, log)
        stats["time"] = time.time() - t0
        perms.append(img); plist.append(np.array([p1, p2])); stats_all.append(stats)
        log(f"  -> complete={stats['complete']} unresolved={stats['unresolved']} {stats.get('new_orbits', 0)} new orbits, {stats['time']:.0f}s")
        np.savez(OUT, N=N, perms=np.array(perms), params=np.array(plist), stats=np.array(stats_all, dtype=object))


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    s = int(sys.argv[2]) if len(sys.argv) > 2 else 11
    main(n, s, log=lambda m: print(m, flush=True))
