"""Run sweeps -> Newton polish -> gauge fix -> Krawczyk on known 3-qubit gates.

Two passes per gate and layout family:

  A. plain pipeline: increase L until an exact decomposition is found; report
     the reduced-Jacobian rank (regular or singular) and try Krawczyk if regular;
  B. symmetry-reduced pipeline: for every qubit q with [U, Z_q] = 0 restrict
     the circuit to commute with Z_q (blocks touching q are block diagonal),
     find an exact decomposition, fix the gauge inside the invariant family
     and certify with Krawczyk.  Increase L until certified (or L_MAX).

Results: results/results.json, results/results.md, circuits in results/circuits/.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ansatz import (PAULIS, blocks_to_original_frame, circuit_unitary, conjugate_target,  # noqa: E402
                    embed, fidelity, named_layouts, sym_label, sym_spec)
from gates import GATE_NAMES, gate_matrix, random_target  # noqa: E402
from gauge_fix import fix_gauge  # noqa: E402
from krawczyk import certify, conjugate_target_interval, target_interval  # noqa: E402
from newton_polish import newton_polish  # noqa: E402
from sweeps import sweep_optimize  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
L_MIN, L_MAX = 3, 7
N_RESTARTS = 15
MAX_SWEEPS = 500
EXACT_TOL = 1e-12  # Frobenius norm of W - U after polish
LAYOUT_FAMILIES = ["chain01", "chain12", "tri", "tri_rev", "barenco"]


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def pauli_symmetries(U) -> list[tuple[tuple[int, int], ...]]:
    """Candidate symmetry specs: single-qubit Paulis P_q with [U, P_q] = 0,
    then pairs of them on distinct qubits."""
    single = []
    for q in range(3):
        pair = (q, (q + 1) % 3) if q < 2 else (0, 2)
        for p in (3, 1, 2):
            Pq = embed(np.kron(PAULIS[p], np.eye(2)) if pair[0] == q else np.kron(np.eye(2), PAULIS[p]), pair)
            if np.linalg.norm(U @ Pq - Pq @ U) < 1e-12:
                single.append((q, p))
    out = [(s,) for s in single]
    out += [(a, b) for i, a in enumerate(single) for b in single[i + 1:] if a[0] != b[0]]
    return out


def _clean(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, (np.bool_, bool)):
            out[k] = bool(v)
        elif isinstance(v, (np.integer, int)):
            out[k] = int(v)
        elif isinstance(v, (np.floating, float)):
            out[k] = float(v)
        elif isinstance(v, np.ndarray):
            continue
        else:
            out[k] = v
    return out


def solve(gate, family, L, U, U_iv, seed, sym):
    """One (gate, layout, L, symmetry) run. Returns a result row."""
    layout = named_layouts(L).get(family)
    if layout is None:
        return None
    t0 = time.time()
    # work in the frame where every symmetry Pauli is Z
    U0, U0_iv = U, U_iv
    if sym is not None:
        U = conjugate_target(U0, sym)
        U_iv = conjugate_target_interval(U0_iv, sym)
    sw = sweep_optimize(U, layout, n_restarts=N_RESTARTS, max_sweeps=MAX_SWEEPS,
                        seed=seed, target_infidelity=1e-10, sym_qubit=sym)
    Gs, ninfo = newton_polish(U, sw["Gs"], layout, sym_qubit=sym)
    W = circuit_unitary(Gs, layout)
    row = {
        "gate": gate, "layout": family, "L": L, "pairs": layout, "sym_qubit": list(sym_spec(sym)),
        "sweeps_infidelity": float(1 - sw["fidelity"]),
        "polished_residual": float(ninfo["final_residual"]),
        "polished_infidelity": float(1 - fidelity(U, W)),
        "newton_iterations": ninfo["iterations"],
        "exact": bool(ninfo["final_residual"] < EXACT_TOL),
        "certified": False,
    }
    if row["exact"]:
        gf = fix_gauge(U, Gs, layout, sym_qubit=sym)
        row.update({k: v for k, v in _clean(gf).items()
                    if k in ("n_params", "n_eq", "rank_full", "fiber_dim", "gauge_dim_expected",
                             "gauge_rank", "gauge_residual", "extra_dim", "regular", "method",
                             "cond_square", "sigma_min_square")})
        if gf["regular"]:
            kr = certify(U_iv, Gs, layout, gf["free"], sym_qubit=sym)
            row["krawczyk"] = _clean(kr)
            row["certified"] = bool(kr["success"])
        tag = f"{safe(gate)}_{family}_L{L}" + ("" if sym is None else f"_sym{sym_label(sym)}")
        os.makedirs(os.path.join(OUT, "circuits"), exist_ok=True)
        Gs_orig = blocks_to_original_frame(Gs, layout, sym) if sym is not None else Gs
        assert np.linalg.norm(circuit_unitary(Gs_orig, layout) - U0) < 1e-10
        np.savez(os.path.join(OUT, "circuits", tag + ".npz"), Gs=np.array(Gs_orig), pairs=np.array(layout),
                 U=U0, Gs_frame=np.array(Gs), U_frame=U, free=np.array(gf["free"]), frozen=np.array(gf["frozen"]),
                 sym=np.array(sym_spec(sym), dtype=int).reshape(-1, 2))
    row["time_s"] = time.time() - t0
    return row


def log(row, pass_name):
    flag = "CERTIFIED" if row["certified"] else ("exact" if row["exact"] else "")
    sing = ""
    if row["exact"] and not row["regular"]:
        sing = f"(singular, rank {row['rank_full']}/{row['n_eq']})"
    print(f"[{pass_name}] {row['gate']:14s} {row['layout']:8s} L={row['L']} sym={sym_label(row['sym_qubit'])} "
          f"1-F(sweeps)={row['sweeps_infidelity']:.1e} res={row['polished_residual']:.1e} "
          f"{flag} {sing} [{row['time_s']:.1f}s]", flush=True)


def run_gate(gate: str) -> list[dict]:
    U = random_target(1) if gate == "random" else gate_matrix(gate)
    U_iv = target_interval(U) if gate == "random" else target_interval(gate)
    syms = pauli_symmetries(U)
    rows = []
    for fi, family in enumerate(LAYOUT_FAMILIES):
        # pass A: plain
        L_exact = None
        for L in range(L_MIN, L_MAX + 1):
            row = solve(gate, family, L, U, U_iv, 1000 * fi + L, None)
            if row is None:
                continue
            row["pass"] = "plain"
            rows.append(row)
            log(row, "A")
            if row["exact"]:
                L_exact = L
                break
        if L_exact is None:
            continue
        # pass B: symmetry reduced, from the minimal exact depth upwards
        if rows[-1]["certified"]:
            continue
        done = False
        for L in range(L_exact, L_MAX + 1):
            for sym in syms:
                row = solve(gate, family, L, U, U_iv, 5000 + 1000 * fi + 10 * L + hash(sym) % 97, sym)
                if row is None:
                    continue
                row["pass"] = "sym"
                rows.append(row)
                log(row, "B")
                if row["certified"]:
                    done = True
                    break
            if done:
                break
    return rows


def to_markdown(rows: list[dict]) -> str:
    lines = ["| gate | layout | L | sym | 1-F sweeps | residual | exact | rank/eq | fiber | gauge | extra | regular | Krawczyk r | certified |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        kr = r.get("krawczyk") or {}
        sym = sym_label(r["sym_qubit"])
        lines.append(
            f"| {r['gate']} | {r['layout']} | {r['L']} | {sym} | {r['sweeps_infidelity']:.1e} | "
            f"{r['polished_residual']:.1e} | {'yes' if r['exact'] else 'no'} | "
            f"{str(r.get('rank_full', '')) + '/' + str(r.get('n_eq', '')) if r['exact'] else ''} | "
            f"{r.get('fiber_dim', '')} | {r.get('gauge_rank', '')} | {r.get('extra_dim', '')} | "
            f"{'' if 'regular' not in r else ('yes' if r['regular'] else 'no')} | "
            f"{kr.get('r', '')} | {'**yes**' if r['certified'] else 'no'} |")
    return "\n".join(lines)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    gates = GATE_NAMES + ["random"]
    if len(sys.argv) > 1:
        gates = sys.argv[1:]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(6, len(gates))) as ex:
        results = list(ex.map(run_gate, gates))
    rows = [r for rs in results for r in rs]
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(rows, f, indent=1)
    with open(os.path.join(OUT, "results.md"), "w") as f:
        f.write(to_markdown(rows) + "\n")
    print(f"done in {time.time() - t0:.0f}s")
