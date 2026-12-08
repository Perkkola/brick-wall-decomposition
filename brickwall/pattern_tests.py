"""Structural hypothesis tests on all enumerated solutions of a family.

For every polished solution of a symmetry family (not only the rational ones)
record the controlled angle theta of every symmetry-constrained block and the
Weyl coordinates of every unconstrained block, then test

  H1  the controlled angles are {theta*, theta', theta'}: one special block and
      two blocks with equal angle;
  H2  the unconstrained blocks have pairwise equal Weyl coordinates;

and report which (theta*) values occur and the spread of the rest.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_circuits import weyl_coordinates  # noqa: E402
from ansatz import conjugate_target, named_layouts, sym_label, sym_qubits  # noqa: E402
from gates import gate_matrix  # noqa: E402
from patterns import OUT, configs_from_results, controlled_angle, enumerate_solutions, frac  # noqa: E402


def analyse(cfg, n_restarts=24):
    gate, family, L, sym = cfg
    layout = named_layouts(L)[family]
    U0 = gate_matrix(gate)
    U = conjugate_target(U0, sym) if sym is not None else U0
    sols = enumerate_solutions(U, layout, sym, n_restarts=n_restarts, seed=77 + hash(cfg) % 1000)
    sq = set(sym_qubits(sym))
    ctrl = [k for k, p in enumerate(layout) if sq & set(p)]
    free = [k for k, p in enumerate(layout) if not (sq & set(p))]
    rows = []
    h1 = h2 = 0
    special = []
    for Gs in sols:
        th = [controlled_angle(Gs[k], layout[k], sym) for k in ctrl]
        cs = [weyl_coordinates(Gs[k])[0] for k in free]
        rows.append({"theta": th, "c": [c.tolist() for c in cs]})
        if len(th) == 3:
            d = [abs(th[i] - th[j]) for i, j in ((0, 1), (0, 2), (1, 2))]
            if min(d) < 1e-6:
                h1 += 1
                i, j = ((0, 1), (0, 2), (1, 2))[int(np.argmin(d))]
                special.append(th[3 - i - j])
        if len(cs) == 2 and np.linalg.norm(cs[0] - cs[1]) < 1e-6:
            h2 += 1
    out = {"gate": gate, "family": family, "L": L, "sym": sym_label(sym), "layout": layout,
           "n": len(sols), "ctrl_blocks": ctrl, "free_blocks": free, "H1": h1, "H2": h2,
           "special_theta": sorted(set(round(x, 6) for x in special)),
           "theta_all": sorted(set(round(x, 4) for r in rows for x in r["theta"] if x is not None)),
           "c_min": np.min([r["c"] for r in rows], axis=0).tolist() if free and rows else None,
           "c_max": np.max([r["c"] for r in rows], axis=0).tolist() if free and rows else None}
    sp = ", ".join(frac(x) for x in out["special_theta"])
    print(f"{gate:14s} {family:8s} L={L} sym={sym_label(sym):5s} n={len(sols):2d} H1 {h1:2d} H2 {h2:2d} "
          f"special theta: {sp}", flush=True)
    return out


if __name__ == "__main__":
    cfgs = [c for c in configs_from_results() if c[2] <= 5]
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(analyse, cfgs))
    json.dump(res, open(os.path.join(OUT, "pattern_tests.json"), "w"), indent=1)
