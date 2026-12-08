"""Block systems (imprimitivity) of the monodromy group from complete permutations.

For a transitive group, the finest G-invariant partition with alpha ~ beta is
computed by Atkinson's union-find closure (O(N k) per beta).  Scanning beta
gives the minimal block systems; the quotient action on the blocks of the
smallest system is analysed recursively, which yields the imprimitivity
chain N -> N/b1 -> N/(b1 b2) -> ... ending in a primitive quotient, on which
the Jordan test of analysis.py is run.

    uv run python -I analytic/blocks.py [n_beta_sample | all]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "brickwall"))
from analysis import cycle_lengths, group_analysis  # noqa: E402

GP = os.path.join(HERE, "results", "group_perms.npz")


def minimal_block(gens, N, alpha, beta):
    """Finest partition with alpha ~ beta closed under the generators.

    Generators may be partial (entries < 0 or missing = unknown); the result is
    then finer than or equal to the true minimal block, so a block of size N
    proves primitivity while a smaller block is only a candidate.
    """
    parent = np.arange(N)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx == ry:
            return False
        parent[rx] = ry
        return True

    union(alpha, beta)
    queue = [(alpha, beta)]
    while queue:
        u, v = queue.pop()
        for g in gens:
            if u >= len(g) or v >= len(g):
                continue
            gu, gv = int(g[u]), int(g[v])
            if gu < 0 or gv < 0:
                continue
            if union(gu, gv):
                queue.append((gu, gv))
    roots = np.array([find(i) for i in range(N)])
    return roots == roots[alpha], roots


def block_systems(gens, N, betas, alpha=0):
    """Distinct minimal block systems (as the block of alpha) over the sampled betas."""
    found = {}
    for beta in betas:
        if beta == alpha:
            continue
        blk, roots = minimal_block(gens, N, alpha, int(beta))
        key = tuple(np.where(blk)[0].tolist())
        if key not in found:
            sizes = np.unique(np.unique(roots, return_counts=True)[1])
            found[key] = {"size": int(blk.sum()), "uniform": bool(len(sizes) == 1), "roots": roots}
    return found


def quotient(gens, roots):
    """Permutations induced on the blocks (labelled by their root)."""
    labels, inv = np.unique(roots, return_inverse=True)
    out = []
    for g in gens:
        q = np.empty(len(labels), int)
        for b, lab in enumerate(labels):
            i = int(np.where(roots == lab)[0][0])
            q[b] = inv[g[i]]
        out.append(q)
    return out


def restrict_to_block(gens, mask, rng, n_words=12, max_tries=4000):
    """Random words of the group that map the block `mask` to itself, restricted to it."""
    idx = np.where(mask)[0]
    pos = -np.ones(len(mask), int)
    pos[idx] = np.arange(len(idx))
    invs = [np.argsort(g) for g in gens]
    out, tries = [], 0
    while len(out) < n_words and tries < max_tries:
        tries += 1
        w = np.arange(len(mask))
        for _ in range(rng.integers(1, 12)):
            k = int(rng.integers(len(gens)))
            w = (gens[k] if rng.random() < 0.5 else invs[k])[w]
        if mask[w[idx]].all():
            r = pos[w[idx]]
            if not (r == np.arange(len(idx))).all():
                out.append(r)
    return out


def chain(gens, N, n_beta, rng, log=print):
    """Imprimitivity chain by repeatedly quotienting by the smallest block system."""
    steps = []
    while True:
        betas = range(1, N) if n_beta == "all" else rng.choice(np.arange(1, N), size=min(int(n_beta), N - 1), replace=False)
        systems = block_systems(gens, N, betas)
        sizes = sorted({v["size"] for v in systems.values()})
        proper = [v for v in systems.values() if 1 < v["size"] < N]
        log(f"degree {N}: minimal block sizes over {len(list(betas))} betas: {sizes}")
        if not proper:
            ga = group_analysis(gens, N)
            steps.append({"degree": N, "block_sizes": sizes, "primitive": True, "jordan": ga["conclusion"],
                          "prime_cycle": ga.get("prime_cycle_above_half"), "parity": ga.get("generator_parity")})
            log(f"  primitive; {ga['conclusion']}")
            return steps
        smallest = min(proper, key=lambda v: v["size"])
        step = {"degree": N, "block_sizes": sizes, "primitive": False, "quotient_by": smallest["size"]}
        # action of the block stabiliser on the smallest block (recursive)
        mask = smallest["roots"] == smallest["roots"][0]
        sub = restrict_to_block(gens, mask, rng)
        if sub and smallest["size"] > 2:
            log(f"  stabiliser of a block of size {smallest['size']}: {len(sub)} words, analysing its action on the block")
            step["within_block"] = chain(sub, smallest["size"], n_beta, rng, log=lambda m: log("    " + m))
        steps.append(step)
        gens = quotient(gens, smallest["roots"])
        N = len(gens[0])


def main(n_beta="300"):
    d = np.load(GP, allow_pickle=True)
    N = int(d["N"])
    gens = [np.asarray(p, int) for p in d["perms"] if (p >= 0).all() and len(set(p.tolist())) == N]
    print(f"{len(gens)} complete permutations of degree {N}; cycle types (largest 6): "
          f"{[sorted(cycle_lengths(g), reverse=True)[:6] for g in gens]}", flush=True)
    if not gens:
        print("no complete permutation: nothing to analyse")
        return
    rng = np.random.default_rng(0)
    steps = chain(gens, N, n_beta, rng, log=lambda m: print(m, flush=True))
    with open(os.path.join(HERE, "results", "blocks.json"), "w") as fh:
        json.dump(steps, fh, indent=1)


def _selftest():
    # S_2 wr S_3 wr S_4 on 24 points: expect blocks of size 2 and 6, quotient S_4
    rng = np.random.default_rng(0)
    N = 24
    idx = np.arange(N).reshape(4, 3, 2)
    def perm_from(fn):
        p = np.empty(N, int)
        for i in range(4):
            for j in range(3):
                for k in range(2):
                    p[idx[i, j, k]] = idx[fn(i, j, k)]
        return p
    top_cycle = perm_from(lambda i, j, k: ((i + 1) % 4, j, k))
    top_swap = perm_from(lambda i, j, k: ({0: 1, 1: 0}.get(i, i), j, k))
    mid = perm_from(lambda i, j, k: (i, (j + 1) % 3 if i == 0 else j, k))
    mid_swap = perm_from(lambda i, j, k: (i, {0: 1, 1: 0}.get(j, j) if i == 0 else j, k))
    bot = perm_from(lambda i, j, k: (i, j, 1 - k if (i, j) == (0, 0) else k))
    gens = [top_cycle, top_swap, mid, mid_swap, bot]
    steps = chain(gens, N, "all", rng)
    print(json.dumps(steps, indent=1))
    assert steps[0]["quotient_by"] == 2 and steps[1]["quotient_by"] == 3 and steps[2]["primitive"]
    # primitive check: S_7 from random generators
    g = [rng.permutation(7), rng.permutation(7), rng.permutation(7)]
    steps = chain(g, 7, "all", rng)
    assert steps[0]["primitive"]
    print("selftest ok")


def partial_test(n_beta=100):
    """Primitivity from the partial permutations of all recorded loops."""
    from monodromy import STATE
    st = np.load(STATE, allow_pickle=True)
    N = len(st["sols"])
    gens = [np.asarray(p, int) for p in st["perms"]]
    if os.path.exists(GP):
        d = np.load(GP, allow_pickle=True)
        if int(d["N"]) == N:
            gens += [np.asarray(p, int) for p in d["perms"]]
    known = [int((g >= 0).sum()) for g in gens]
    print(f"{len(gens)} partial permutations, known entries: min {min(known)}, max {max(known)} of {N}", flush=True)
    rng = np.random.default_rng(0)
    sizes = {}
    for beta in rng.choice(np.arange(1, N), size=n_beta, replace=False):
        blk, roots = minimal_block(gens, N, 0, int(beta))
        b = int(blk.sum())
        sizes[b] = sizes.get(b, 0) + 1
    print("block sizes of the closure of {0, beta} (size N = primitive, proven):", sizes, flush=True)
    with open(os.path.join(HERE, "results", "blocks_partial.json"), "w") as fh:
        json.dump({"N": N, "generators": len(gens), "closure_sizes": sizes}, fh, indent=1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        _selftest()
    elif len(sys.argv) > 1 and sys.argv[1] == "partial":
        partial_test(int(sys.argv[2]) if len(sys.argv) > 2 else 100)
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else "300")
