"""Pattern search on the decompositions of known 3-qubit gates.

Two tools:

1. ``enumerate_solutions``: many random restarts inside a symmetry family,
   each polished to machine precision, and the spread of the per-block Weyl
   coordinates across them.  A coordinate that is constant over all restarts
   is rigid (forced by the gate and layout); one that varies belongs to a
   continuous family of solutions.

2. ``nice_descent``: move along the solution manifold (null space of the
   Jacobian, re-polished with Newton after every step) to minimise the
   distance of every block's Makhlin invariants from the nearest point of the
   lattice (k1, k2, k3) pi/48 of the Weyl chamber.  Where the cost reaches
   zero the solution has exactly rational Weyl coordinates, which is what a
   closed-form circuit looks like.

For blocks that are block-diagonal because of the symmetry (controlled
operations) the controlled angle theta, the eigenphase difference of
A_1 A_0^dag, is reported as well: CNOT has theta = pi, controlled-sqrt(X) has
theta = pi/2.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_circuits import invariants_from_weyl, makhlin_invariants, weyl_coordinates  # noqa: E402
from ansatz import (N_PARAMS_PER_BLOCK, block_index_sets, circuit_unitary, conjugate_target,  # noqa: E402
                    named_layouts, param_mask, random_block, sym_label, sym_qubits, sym_spec)
from gates import GATE_NAMES, gate_matrix  # noqa: E402
from newton_polish import apply_step, jacobian, newton_polish, residual  # noqa: E402
from run_known_gates import safe  # noqa: E402
from sweeps import sweep  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
DENOM = 48          # fractions are printed with this denominator
GRIDS = (16, 24)    # lattice = union of the pi/16 grid (Clifford+T angles) and the pi/24 grid (pi/3 gates)


# ---------------------------------------------------------------- lattice ---
def weyl_lattice(grids=GRIDS):
    pts = []
    for denom in grids:
        n = denom // 4
        for k1 in range(n + 1):
            for k2 in range(k1 + 1):
                for k3 in range(-k2, k2 + 1):
                    c = np.array([k1, k2, k3]) * np.pi / denom
                    if k1 == n and k3 < 0:      # (pi/4, c2, -c3) ~ (pi/4, c2, c3)
                        continue
                    if not any(np.allclose(c, q) for q in pts):
                        pts.append(c)
    C = np.array(pts)
    G = np.array([invariants_from_weyl(c) for c in C])
    return C, G[:, 0], G[:, 1].real


LATTICE_C, LATTICE_G1, LATTICE_G2 = weyl_lattice()


def nearest_lattice(G: np.ndarray):
    """(index, distance) of the lattice point closest to the invariants of G."""
    g1, g2 = makhlin_invariants(G)
    d = np.abs(LATTICE_G1 - g1) ** 2 + (LATTICE_G2 - g2) ** 2
    i = int(np.argmin(d))
    return i, float(d[i])


def niceness(Gs) -> float:
    return sum(nearest_lattice(G)[1] for G in Gs)


def simplicity(c) -> int:
    """Sum of the denominators of the coordinates as fractions of pi (lower = simpler)."""
    tot = 0
    for x in c:
        k = round(x / np.pi * DENOM)
        tot += Fraction(k, DENOM).denominator if k else 1
    return tot


def frac(x: float, denom: int = DENOM) -> str:
    k = round(x / np.pi * denom)
    f = Fraction(k, denom)
    if abs(x - k * np.pi / denom) > 1e-5:
        return f"{x / np.pi:.4f}π"
    if f == 0:
        return "0"
    return f"{f.numerator}π/{f.denominator}" if f.denominator > 1 else f"{f.numerator}π"


# -------------------------------------------------------------- invariants ---
def controlled_angle(G: np.ndarray, pair, sym):
    """Eigenphase difference(s) of the sub-blocks of a symmetry-constrained block.

    One symmetric qubit: theta in [0, pi] with A_1 A_0^dag ~ diag(1, e^{i theta}).
    Two symmetric qubits (diagonal block): the ZZ phase phi_00 - phi_01 - phi_10 + phi_11."""
    sets = block_index_sets(pair, sym)
    if len(sets) == 2:
        A0, A1 = (G[np.ix_(s, s)] for s in sets)
        lam = np.angle(np.linalg.eigvals(A1 @ A0.conj().T))
        th = abs(lam[0] - lam[1]) % (2 * np.pi)
        return min(th, 2 * np.pi - th)
    if len(sets) == 4:
        ph = np.angle(np.diag(G))
        th = (ph[0] - ph[1] - ph[2] + ph[3]) % (2 * np.pi)
        return min(th, 2 * np.pi - th)
    return None


def block_report(Gs, layout, sym):
    rows = []
    for k, (G, pair) in enumerate(zip(Gs, layout)):
        c, fit = weyl_coordinates(G)
        i, d = nearest_lattice(G)
        rows.append({"block": k, "pair": tuple(pair), "c": c, "lattice": LATTICE_C[i],
                     "dist": d, "theta": controlled_angle(G, pair, sym)})
    return rows


# ------------------------------------------------------------- enumeration ---
def enumerate_solutions(U, layout, sym, n_restarts=40, seed=0, max_sweeps=300):
    """Polished solutions (in the symmetric frame) found from random restarts."""
    rng = np.random.default_rng(seed)
    sols = []
    for _ in range(n_restarts):
        Gs0 = [random_block(pair, sym, rng) for pair in layout]
        Gs, f, _ = sweep(U, Gs0, layout, max_sweeps=max_sweeps, tol=1e-14, sym_qubit=sym)
        if 1 - f > 1e-5:
            continue
        Gs, info = newton_polish(U, Gs, layout, sym_qubit=sym)
        if info["final_residual"] < 1e-12:
            sols.append(Gs)
    return sols


def coordinate_spread(sols, layout):
    """Per block: min and max of each Weyl coordinate over the solutions."""
    if not sols:
        return []
    C = np.array([[weyl_coordinates(G)[0] for G in Gs] for Gs in sols])   # (n_sol, L, 3)
    return [(C[:, k].min(axis=0), C[:, k].max(axis=0)) for k in range(len(layout))]


# ------------------------------------------------------------ nice descent ---
def null_basis(Gs, layout, sym, tol=1e-7):
    mask = param_mask(layout, sym)
    J = jacobian(Gs, layout)[:, mask]
    _, s, Vt = np.linalg.svd(J, full_matrices=True)
    rank = int((s > tol * s[0]).sum())
    N = np.zeros((mask.size, Vt.shape[0] - rank))
    N[mask] = Vt[rank:].T
    return N


def nice_descent(U, Gs, layout, sym, max_iter=200, step=0.1, fd=1e-4, verbose=False):
    """Projected descent of ``niceness`` along the solution manifold."""
    cost = niceness(Gs)
    hist = [cost]
    for it in range(max_iter):
        if cost < 1e-14:
            break
        N = null_basis(Gs, layout, sym)
        if N.shape[1] == 0:
            break
        g = np.zeros(N.shape[1])
        for i in range(N.shape[1]):
            g[i] = (niceness(apply_step(Gs, fd * N[:, i])) - niceness(apply_step(Gs, -fd * N[:, i]))) / (2 * fd)
        gn = np.linalg.norm(g)
        if gn < 1e-12:
            break
        accepted = False
        while step > 1e-7:
            cand = apply_step(Gs, -step * (N @ g) / gn)
            cand, info = newton_polish(U, cand, layout, sym_qubit=sym, max_iter=20)
            if info["final_residual"] < 1e-12:
                c_new = niceness(cand)
                if c_new < cost:
                    Gs, cost, accepted = cand, c_new, True
                    step *= 1.5
                    break
            step *= 0.5
        hist.append(cost)
        if verbose:
            print(f"  nice it {it}: cost {cost:.3e} step {step:.1e} null dim {N.shape[1]}")
        if not accepted:
            break
    return Gs, {"cost": cost, "iterations": len(hist) - 1, "history": hist}


# ------------------------------------------------------------ snap polish ---
def invariant_residual(Gs, targets):
    out = []
    for k, g1, g2 in targets:
        G1, G2 = makhlin_invariants(Gs[k])
        out += [(G1 - g1).real, (G1 - g1).imag, G2 - g2]
    return np.array(out)


def _invariant_jacobian(Gs, targets, mask, eps=1e-6):
    """Central finite differences of invariant_residual over the masked coordinates."""
    from ansatz import BASIS
    from scipy.linalg import expm
    n = mask.size
    J = np.zeros((3 * len(targets), n))
    rows = {k: i for i, (k, _, _) in enumerate(targets)}
    for p in np.where(mask)[0]:
        k, j = divmod(p, N_PARAMS_PER_BLOCK)
        if k not in rows:
            continue
        i = rows[k]
        vals = []
        for sgn in (1, -1):
            G = Gs[k] @ expm(1j * sgn * eps * BASIS[j])
            G1, G2 = makhlin_invariants(G)
            g1, g2 = targets[i][1], targets[i][2]
            vals.append(np.array([(G1 - g1).real, (G1 - g1).imag, G2 - g2]))
        J[3 * i:3 * i + 3, p] = (vals[0] - vals[1]) / (2 * eps)
    return J


def snap_polish(U, Gs, layout, sym, targets, max_iter=40, tol=1e-13, weight=1.0):
    """Gauss-Newton on W - U = 0 together with the invariants of the blocks in
    ``targets`` ([(k, G1*, G2*)]) pinned to lattice values.  Returns (Gs, residual)."""
    from ansatz import project_block
    mask = param_mask(layout, sym)
    Gs = [project_block(G, pair, sym) for G, pair in zip(Gs, layout)]

    def full(Gs):
        return np.concatenate([residual(U, Gs, layout), weight * invariant_residual(Gs, targets)])

    r = full(Gs)
    for _ in range(max_iter):
        if np.linalg.norm(r) < tol:
            break
        J = np.vstack([jacobian(Gs, layout), weight * _invariant_jacobian(Gs, targets, mask)])[:, mask]
        d = np.zeros(mask.size)
        d[mask] = np.linalg.lstsq(J, -r, rcond=1e-10)[0]
        step = 1.0
        while step > 1e-4:
            cand = [project_block(G, pair, sym) for G, pair in zip(apply_step(Gs, step * d), layout)]
            rc = full(cand)
            if np.linalg.norm(rc) < np.linalg.norm(r):
                Gs, r = cand, rc
                break
            step *= 0.5
        else:
            break
    return Gs, float(np.linalg.norm(r))


def greedy_snap(U, Gs, layout, sym, tol=1e-11):
    """Pin blocks to their nearest lattice point one at a time, closest first,
    keeping each pin that still admits an exact decomposition."""
    order = sorted(range(len(Gs)), key=lambda k: nearest_lattice(Gs[k])[1])
    targets = []
    for k in order:
        i, _ = nearest_lattice(Gs[k])
        cand = targets + [(k, LATTICE_G1[i], LATTICE_G2[i])]
        Gn, res = snap_polish(U, Gs, layout, sym, cand)
        if res < tol:
            Gs, targets = Gn, cand
    return Gs, [k for k, _, _ in targets]


# ------------------------------------------------------------------ driver ---
def parse_sym(s):
    if s is None or s == "-" or s == []:
        return None
    if isinstance(s, str):
        return tuple((int(s[i + 1]), "XYZ".index(s[i]) + 1) for i in range(0, len(s), 2))
    if isinstance(s, (int, np.integer)):
        return int(s)
    return tuple(tuple(x) if isinstance(x, list) else x for x in s)


def configs_from_results():
    """(gate, family, L, sym) for the certified decomposition of minimal depth and,
    where it is shallower, the uncertified exact decomposition of minimal depth."""
    rows = json.load(open(os.path.join(OUT, "results.json")))
    out = []
    for gate in GATE_NAMES:
        for family in ("chain01", "chain12", "tri", "tri_rev", "barenco"):
            rs = [r for r in rows if r["gate"] == gate and r["layout"] == family and r["exact"]]
            cert = [r for r in rs if r["certified"]]
            if cert:
                r = min(cert, key=lambda r: r["L"])
                out.append((gate, family, r["L"], parse_sym(r["sym_qubit"])))
            plain = [r for r in rs if r.get("sym_qubit") in (None, "-", [])]
            if plain:
                r = min(plain, key=lambda r: r["L"])
                if not cert or r["L"] < min(c["L"] for c in cert):
                    out.append((gate, family, r["L"], None))
    return out


def run_config(cfg, n_restarts=40, n_descents=8):
    gate, family, L, sym = cfg
    t0 = time.time()
    layout = named_layouts(L)[family]
    U0 = gate_matrix(gate)
    U = conjugate_target(U0, sym) if sym is not None else U0
    sols = enumerate_solutions(U, layout, sym, n_restarts=n_restarts, seed=hash(cfg) % 10007)
    spread = coordinate_spread(sols, layout)
    best = None
    descents = []
    found = {}          # signature (lattice coords per block) -> (count, Gs)
    for Gs in sols[:n_descents]:
        Gn, info = nice_descent(U, Gs, layout, sym)
        Gn, pinned = greedy_snap(U, Gn, layout, sym)
        info = {"cost": niceness(Gn), "pinned": len(pinned)}
        if info["pinned"] == L:
            sig = tuple(tuple(int(round(x / np.pi * DENOM)) for x in LATTICE_C[nearest_lattice(G)[0]]) for G in Gn)
            info["simplicity"] = sum(simplicity(LATTICE_C[nearest_lattice(G)[0]]) for G in Gn)
            cnt = found.get(sig, (0, None))[0]
            found[sig] = (cnt + 1, Gn)
        else:
            info["simplicity"] = 10 ** 6
        descents.append((info["pinned"], info["cost"]))
        key = (info["pinned"], -info["simplicity"], -info["cost"])
        if best is None or key > best[2]:
            best = (Gn, info, key)
    rep = block_report(best[0], layout, sym) if best else []
    tag = f"{safe(gate)}_{family}_L{L}_sym{sym_label(sym)}"
    if best:
        os.makedirs(os.path.join(OUT, "circuits_nice"), exist_ok=True)
        np.savez(os.path.join(OUT, "circuits_nice", tag + ".npz"), Gs=np.array(best[0]),
                 pairs=np.array(layout), U_frame=U, sym=np.array(sym_spec(sym), dtype=int).reshape(-1, 2))
    res = {"gate": gate, "family": family, "L": L, "sym": sym_label(sym), "layout": layout,
           "n_solutions": len(sols), "n_restarts": n_restarts,
           "spread": [(lo.tolist(), hi.tolist()) for lo, hi in spread],
           "descents": descents, "best_cost": best[1]["cost"] if best else None,
           "pinned": best[1]["pinned"] if best else None,
           "rational_points": [{"signature": [list(b) for b in sig], "count": cnt}
                               for sig, (cnt, _) in sorted(found.items(), key=lambda kv: -kv[1][0])],
           "null_dim": int(null_basis(best[0], layout, sym).shape[1]) if best else None,
           "blocks": [{"block": r["block"], "pair": list(r["pair"]), "c": r["c"].tolist(),
                       "lattice": r["lattice"].tolist(), "dist": r["dist"], "theta": r["theta"]} for r in rep],
           "time_s": time.time() - t0}
    print(f"{gate:14s} {family:8s} L={L} sym={sym_label(sym):5s} sols={len(sols):2d}/{n_restarts} "
          f"pinned {res['pinned']}/{L} cost {res['best_cost'] if best else float('nan'):.1e} null dim {res['null_dim']} [{res['time_s']:.0f}s]", flush=True)
    return res


def to_markdown(results):
    lines = ["# Patterns in the decompositions of known 3-qubit gates (generated)", "",
             "For each gate and layout: number of polished solutions found from random restarts inside the",
             "symmetry family, the dimension of the solution manifold at the nicest point (null space of the",
             "Jacobian, gauge included), the final lattice cost of the nice descent, and the nicest circuit found.",
             "Weyl coordinates (c1, c2, c3) are per block, gauge invariant; `theta` is the controlled angle of a",
             "symmetry-constrained block (eigenphase difference of A1 A0^dag; CNOT = π, controlled-√X = π/2).",
             "A block row is **exact** when its invariants sit on the lattice point to 1e-8.", ""]
    for r in results:
        lines.append(f"## {r['gate']} / {r['family']} / L={r['L']} / sym {r['sym']}")
        lines.append("")
        lines.append(f"solutions {r['n_solutions']}/{r['n_restarts']} restarts, null dim {r['null_dim']}, "
                     f"{r['pinned']}/{r['L']} blocks pinned to the lattice, remaining cost {r['best_cost']:.1e} "
                     f"(descents: {', '.join(f'{p}/{r['L']} @ {c:.0e}' for p, c in r['descents'])})" if r["blocks"]
                     else "no solution found")
        lines.append("")
        if r.get("rational_points"):
            lines.append(f"distinct exact rational points found: {len(r['rational_points'])} "
                         f"(signature = Weyl coordinates per block in units of π/{DENOM}; count = descents that reached it)")
            lines.append("")
            for rp in r["rational_points"]:
                sig = " | ".join("(" + ", ".join(frac(k * np.pi / DENOM) for k in b) + ")" for b in rp["signature"])
                lines.append(f"- ×{rp['count']}: {sig}")
            lines.append("")
        if r["blocks"]:
            lines.append("| block | pair | c1 | c2 | c3 | nearest lattice | dist | theta | spread of c over restarts |")
            lines.append("|---|---|---|---|---|---|---|---|---|")
            for b, (lo, hi) in zip(r["blocks"], r["spread"]):
                c = b["c"]
                lat = ", ".join(frac(x) for x in b["lattice"])
                th = "" if b["theta"] is None else frac(b["theta"])
                sp = ", ".join(f"{(h - l) / np.pi:.3f}π" for l, h in zip(lo, hi))
                flag = " **exact**" if b["dist"] < 1e-8 else ""
                lines.append(f"| {b['block']} | {tuple(b['pair'])} | {frac(c[0])} | {frac(c[1])} | {frac(c[2])} | "
                             f"({lat}){flag} | {b['dist']:.1e} | {th} | {sp} |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    cfgs = configs_from_results()
    if len(sys.argv) > 1:
        cfgs = [c for c in cfgs if any(a in f"{c[0]}_{c[1]}" for a in sys.argv[1:])]
    print(f"{len(cfgs)} configurations", flush=True)
    with ProcessPoolExecutor(6) as ex:
        results = list(ex.map(run_config, cfgs))
    with open(os.path.join(OUT, "patterns.json"), "w") as f:
        json.dump(results, f, indent=1, default=float)
    with open(os.path.join(OUT, "PATTERNS.md"), "w") as f:
        f.write(to_markdown(results))
    print("written results/PATTERNS.md")
