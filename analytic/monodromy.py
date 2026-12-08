"""Monodromy solver for the complexified 6-block line system.

Start: a random tuple of Haar-unitary blocks z0 and its product p0 (a unitary
matrix, which is a generic parameter for the complex problem).  Loops
p0 -> p1 -> p2 -> p0 with generic complex p1, p2 permute the solutions over
p0; every solution reached is added.  Stops after `patience` loops without a
new solution.  Orbits (solutions modulo the complex gauge group) are
identified by the block invariants of complex_system.block_invariants.
State is saved to results/monodromy_state.npz after every loop.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import complex_system as cs  # noqa: E402
from homotopy import F, newton, pack, track, unpack  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
STATE = os.environ.get("MONODROMY_STATE", os.path.join(OUT, "monodromy_state.npz"))


def haar_tuple(rng, eps=0.0):
    Gs = []
    for _ in range(cs.L):
        A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        Q, R = np.linalg.qr(A)
        Q = Q @ np.diag(np.diag(R) / abs(np.diag(R)))
        Gs.append(Q + eps * (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))) / 2)
    return Gs


def invariants(z):
    return np.concatenate([cs.block_invariants(G) for G in unpack(z)])


def match(inv, table, rtol=1e-6):
    """Index of the orbit in `table` (array of invariant vectors) matching inv, or -1."""
    if len(table) == 0:
        return -1
    d = np.linalg.norm(table - inv, axis=1) / (1 + np.linalg.norm(inv) + np.linalg.norm(table, axis=1))
    i = int(np.argmin(d))
    return i if d[i] < rtol else -1


def _loop_one(args):
    z, params = args
    for Ua, Ub in zip(params, params[1:] + params[:1]):
        z, info = track(z, Ua, Ub)
        if not info["ok"]:
            return None
    return z


def sigma_close(sols, inv_table, p0):
    """Add sigma(z) for every solution whose conjugate orbit is missing (p0 is unitary,
    so sigma maps the solution set to itself). Returns the extended table and the count."""
    n0 = len(sols)
    cand = [pack(cs.sigma(unpack(z))) for z in sols[:n0]]
    cinv = np.array([invariants(z) for z in cand])
    good = []
    for k in range(n0):
        if match(cinv[k], inv_table) >= 0:
            continue
        z = cand[k]
        if np.linalg.norm(F(z, p0)) > 1e-10:
            z, ok, _, _ = newton(z, p0, max_it=6, tol=1e-12)
            if not ok:
                continue
        good.append(z)
    if good:
        sols.extend(good)
        inv_table = np.vstack([inv_table] + [invariants(z)[None] for z in good])
    return inv_table, len(good)


def run(seed=0, patience=3, patience_full=2, sample=500, max_loops=200,
        workers=(os.cpu_count() or 6), log=print):
    """Monodromy loops around p0 -> p1 -> p2 -> p0 with fresh generic p1, p2 each loop.

    Phase "batch": track only the solutions never tracked before plus a random sample
    of `sample` old ones; after each loop close the set under sigma. Quiet loops
    (nothing new) are counted; after `patience` of them switch to
    phase "full": track every solution (complete permutations for the group analysis)
    until `patience_full` consecutive quiet full loops.
    """
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(seed)
    if os.path.exists(STATE):
        d = np.load(STATE, allow_pickle=True)
        p0, sols, perms = d["p0"], list(d["sols"]), list(d["perms"])
        quiet = int(d["quiet"])
        tracked = d["tracked"].astype(bool) if "tracked" in d else np.ones(len(sols), bool)
        mode = str(d["mode"]) if "mode" in d else "batch"
        log(f"resuming: {len(sols)} solutions, {len(perms)} loops recorded, mode {mode}, quiet {quiet}")
    else:
        z0 = pack(haar_tuple(rng))
        p0 = cs.product(unpack(z0))
        sols, perms, quiet, mode = [z0], [], 0, "batch"
        tracked = np.zeros(1, bool)
    inv_table = np.array([invariants(z) for z in sols])
    inv_table, added = sigma_close(sols, inv_table, p0)
    tracked = np.concatenate([tracked, np.zeros(added, bool)])
    if added:
        log(f"sigma closure: +{added} -> {len(sols)} solutions")
    loop = len(perms)
    with ProcessPoolExecutor(workers) as ex:
        while loop < max_loops:
            t0 = time.time()
            p1 = cs.product(haar_tuple(rng, 0.3))
            p2 = cs.product(haar_tuple(rng, 0.3))
            params = [p0, p1, p2]
            n_before = len(sols)
            if mode == "full":
                idx = np.arange(n_before)
            else:
                never = np.where(~tracked)[0]
                old = np.where(tracked)[0]
                pick = rng.choice(old, size=min(sample, len(old)), replace=False) if len(old) else []
                idx = np.concatenate([never, np.asarray(pick, int)]).astype(int)
            results = list(ex.map(_loop_one, [(sols[i], params) for i in idx], chunksize=4))
            perm = np.full(n_before, -2)
            new, failed = 0, 0
            for i, z in zip(idx, results):
                if z is None:
                    perm[i] = -1; failed += 1
                    continue
                inv = invariants(z)
                j = match(inv, inv_table)
                if j < 0:
                    sols.append(z)
                    inv_table = np.vstack([inv_table, inv])
                    j = len(sols) - 1
                    new += 1
                perm[i] = j
            tracked[idx] = True
            valid = perm[perm >= 0]
            jumps = len(valid) - len(set(valid.tolist()))
            inv_table, added = sigma_close(sols, inv_table, p0)
            tracked = np.concatenate([tracked, np.zeros(len(sols) - len(tracked), bool)])
            perms.append(perm)
            quiet = 0 if (new or added) else quiet + 1
            loop += 1
            log(f"loop {loop:3d}: {len(sols):5d} solutions (+{new} tracked, +{added} sigma), "
                f"tracked {len(idx)}, failed paths {failed}, collisions {jumps}, "
                f"quiet {quiet} [{mode}], {time.time() - t0:.0f}s")
            if mode == "batch" and quiet >= patience:
                mode, quiet = "full", 0
                log("switching to full loops")
            elif mode == "full" and quiet >= patience_full:
                np.savez(STATE, p0=p0, sols=np.array(sols), perms=np.array(perms, dtype=object),
                         quiet=quiet, tracked=tracked, mode=mode)
                log("done")
                break
            np.savez(STATE, p0=p0, sols=np.array(sols), perms=np.array(perms, dtype=object),
                     quiet=quiet, tracked=tracked, mode=mode)
    return p0, sols, perms


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    run(seed=seed, log=lambda s: print(s, flush=True))
