"""Does the Toffoli gate have isolated (regular) unitary decompositions on the
6-block line?

Candidates: the orbits of the generic fiber whose Jacobian singular values
did not shrink linearly between delta = 0.01 and 0.001 on the way to Toffoli
(`lin == 0` in results/fiber_scaling.npz; 793 orbits, 70 of them unitary at
delta = 0.001).  A regular isolated point of the Toffoli fiber is the limit
of exactly one generic orbit (implicit function theorem), and along that
orbit all 64 non-gauge singular values stay bounded away from zero, so every
isolated regular Toffoli circuit must be among these candidates (up to the
31 paths lost before delta = 0.001, which are retried here from delta = 0.01).

For every candidate (and for controls known to approach the 12- and the
7-dimensional components): continue from U_0.001 along the geodesic to the
unitary points at delta = 1e-4, 1e-5, 1e-6 and to Toffoli itself (straight
segments between consecutive points, `homotopy.track`), polish at the
singular endpoint with a rank-revealing (truncated SVD) Gauss-Newton, record
the 64 singular values of the 64 x 96 Jacobian, the sigma-asymmetry (0 for a
unitary orbit) and the block determinants.  An orbit is *regular* at Toffoli
iff all 64 singular values stay above a gap (s64/s1 > 1e-4 here; the generic
fiber has s64/s1 ~ 1e-3); the number of singular values below 1e-8 is the
dimension of the component it lands on.  Unitary candidates are converted to
a unitary representative (polar factors + real Newton polish of ../brickwall),
analysed with `gauge_fix.fix_gauge` (rank, fiber and extra dimension in the
real pipeline's sense) and, when regular, certified with the plain
64-equation Krawczyk test.  The same conversion + certification is run on a
unitary orbit over the random base point as a control of that path.  Writes
results/toffoli_isolated.json.

`toffoli_isolated.py all` is the completeness sweep: every arrived orbit of
the generic fiber is continued to delta = 1e-4 and 1e-5 and its smallest
singular value recorded (results/toffoli_isolated_all.npz, summary in the
json): an isolated regular limit would show a smallest singular value that
does not shrink with delta.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.linalg import expm, logm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "brickwall"))
import complex_system as cs  # noqa: E402
from analyze_circuits import weyl_coordinates  # noqa: E402
from ansatz import polar_unitary  # noqa: E402
from gates import gate_matrix  # noqa: E402
from gauge_fix import fix_gauge  # noqa: E402
from homotopy import F, balance, jacobian, pack, track, unpack  # noqa: E402
from krawczyk import certify, target_interval  # noqa: E402
from monodromy import STATE, invariants  # noqa: E402
from newton_polish import newton_polish  # noqa: E402

NPZ = os.path.join(HERE, "results", "fiber_at_toffoli.npz")
SCALING = os.path.join(HERE, "results", "fiber_scaling.npz")
OUT = os.path.join(HERE, "results", "toffoli_isolated.json")
OUT_ALL = os.path.join(HERE, "results", "toffoli_isolated_all.npz")
CIRCUITS = os.path.join(HERE, "..", "brickwall", "results", "circuits")
DELTAS = [1e-3, 1e-4, 1e-5, 1e-6, 0.0]
GAP = 1e-4          # s64/s1 above this at Toffoli: regular (generic fiber: median 1.6e-3)
NULL = 1e-8         # s/s1 below this: null direction (tangent of the component)
UNITARY_TOL = 1e-4  # sigma-asymmetry; grows like eps_mach / s64 along the path, ~1e-6 at the limit
LAYOUT = cs.LAYOUT


# ------------------------------------------------------------------ helpers
def sigma_asym(z):
    a = invariants(z)
    b = np.concatenate([cs.block_invariants(G) for G in cs.sigma(unpack(z))])
    return float(np.linalg.norm(a - b) / (1 + np.linalg.norm(a)))


def polish(z, U, rconds=(1e-3, 1e-5, 1e-7, 1e-9, 1e-11), its=8):
    """Gauss-Newton with a truncated-SVD step: converges on a smooth
    positive-dimensional component (where the QR min-norm step of
    homotopy.newton is undefined) and is the full Newton step at a regular
    point.  Returns (z, residual)."""
    scale = 1 + np.linalg.norm(U)
    r = F(z, U)
    nr = np.linalg.norm(r)
    for rc in rconds:
        for _ in range(its):
            if nr < 1e-15 * scale:
                break
            d = np.linalg.lstsq(jacobian(z), -r, rcond=rc)[0]
            step = 1.0
            for _ in range(10):
                zn = z + step * d
                rn = F(zn, U)
                nrn = np.linalg.norm(rn)
                if nrn < nr:
                    break
                step *= 0.5
            else:
                break
            z, r, nr = zn, rn, nrn
    return balance(z), float(nr)


def track_segment(z, Ua, Ub, singular_end):
    """homotopy.track between two nearby points.  At a singular endpoint the
    tracker cannot finish the last 1e-3 of the segment (its corrector needs
    full rank), so the last accepted point is polished with the truncated
    Gauss-Newton instead."""
    zt, info = track(z, Ua, Ub, max_steps=6000, final_newton=False)
    reached = info["t"] >= 1.0 - (1e-3 if singular_end else 1e-12)
    if not reached:
        return None, info
    zp, res = polish(zt, Ub)
    return zp, {"ok": res < 1e-10, "res": res, "t": float(info["t"]), "steps": info["steps"], "fails": info["fails"]}


def spectrum(z):
    s = np.linalg.svd(jacobian(z), compute_uv=False)
    return s / s[0]


def stage_record(z, res):
    s = spectrum(z)
    Gs = unpack(z)
    return {
        "res": res, "asym": sigma_asym(z), "s64": float(s[63]), "s_small": s[52:].tolist(),
        "n_null": int((s < NULL).sum()), "n_below_gap": int((s < GAP).sum()),
        "mindet": float(min(abs(np.linalg.det(G)) for G in Gs)),
        "maxnorm": float(max(np.linalg.norm(G) for G in Gs)),
        "nonunitarity": float(max(np.linalg.norm(G.conj().T @ G - np.eye(4)) for G in Gs)),
    }


def _init(U0, H):
    global _U0, _H, _T
    _U0, _H, _T = U0, H, gate_matrix("Toffoli")


def _geo(delta):
    return _U0 @ expm((1 - delta) * _H) if delta > 0 else _T


def continue_orbit(z, delta_start, deltas):
    """Continue z (a solution at the geodesic point delta_start) through the
    unitary points `deltas` (descending, 0 = Toffoli).  Returns (records, z, last_delta)."""
    out = {}
    Ua = _geo(delta_start)
    z, res = polish(z, Ua)
    out[str(delta_start)] = stage_record(z, res)
    last = delta_start
    for delta in [d for d in deltas if d < delta_start]:
        Ub = _geo(delta)
        if delta == 0.0:
            # the limit point: project the solution at the last unitary point
            # onto the Toffoli fiber (truncated Gauss-Newton, moves it by
            # O(delta)); tracking the last stretch instead lets the RK4
            # predictor drift along the component as its tangent singular
            # values vanish
            zn, res = polish(z, Ub)
            info = {"ok": res < 1e-10, "res": res, "method": "projection"}
            if not info["ok"]:
                zn, info = track_segment(z, Ua, Ub, singular_end=True)
        else:
            zn, info = track_segment(z, Ua, Ub, singular_end=False)
        if zn is None or not info["ok"]:
            out[str(delta)] = {"failed": True, "t": float(info.get("t", 1.0)), "res": info.get("res")}
            break
        z, Ua, last = zn, Ub, delta
        out[str(delta)] = stage_record(z, info["res"])
        if "method" in info:
            out[str(delta)]["method"] = info["method"]
    return out, z, last


# ------------------------------------------------------- real pipeline part
def unitary_representative(z, U):
    """Polar factors of the blocks, then the real Newton polish of ../brickwall
    (with a decreasing rcond, since the solution lies on a positive-dimensional
    component where the untruncated min-norm step is amplified by the
    residual-sized singular values of the component's tangent directions)."""
    Gs = [polar_unitary(G) for G in unpack(z)]
    res = np.inf
    for rc in (1e-3, 1e-5, 1e-7, 1e-9, 1e-10):
        Gs, info = newton_polish(U, Gs, LAYOUT, max_iter=15, rcond=rc)
        res = float(info["final_residual"])
        if res < 1e-14:
            break
    return Gs, res


def real_analysis(Gs, U, U_iv):
    gf = fix_gauge(U, Gs, LAYOUT)
    row = {"rank_full": int(gf["rank_full"]), "fiber_dim": int(gf["fiber_dim"]), "gauge_rank": int(gf["gauge_rank"]),
           "extra_dim": int(gf["extra_dim"]), "regular": bool(gf["regular"]), "cond_square": float(gf["cond_square"])}
    sv = gf["singular_values_full"]
    row["sv_reduced_small"] = (sv[52:] / sv[0]).tolist()
    row["component_dim_real"] = row["extra_dim"] - 12   # extra_dim counts the 12 commuting-local gauge moves too
    row["weyl_over_pi"] = [[round(float(c) / np.pi, 4) for c in weyl_coordinates(G)[0]] for G in Gs]
    w = row["weyl_over_pi"]
    row["Z0_symmetric_weyl"] = bool(max(max(w[k][1], abs(w[k][2])) for k in (0, 2, 4)) < 0.02)
    if gf["regular"]:
        kr = certify(U_iv, Gs, LAYOUT, gf["free"])
        row["krawczyk"] = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in kr.items() if not isinstance(v, np.ndarray)}
        row["certified"] = bool(kr["success"])
    else:
        row["certified"] = False
    return row


def known_circuits():
    out = {}
    for name in ("Toffoli_chain01_L6", "Toffoli_chain01_L6_symZ0"):
        d = np.load(os.path.join(CIRCUITS, name + ".npz"), allow_pickle=True)
        Gs = [np.asarray(G) for G in d["Gs"]]
        s = spectrum(pack(Gs))
        out[name] = {"inv": invariants(pack(Gs)), "Gs": Gs, "component_dim": int((s < NULL).sum()),
                     "s64": float(s[63]), "asym": sigma_asym(pack(Gs))}
    return out


def inv_dist(a, b):
    return float(np.linalg.norm(a - b) / (1 + np.linalg.norm(a) + np.linalg.norm(b)))


# ------------------------------------------------------------------ workers
def _work(args):
    i, z, delta_start, do_real = args
    stages, z, last = continue_orbit(z, delta_start, DELTAS)
    out = {"orbit": int(i), "stages": stages, "last_delta": last, "arrived": last == 0.0}
    if out["arrived"]:
        st = stages["0.0"]
        out["regular_at_T"] = bool(st["s64"] > GAP)
        out["component_dim_at_T"] = int(st["n_null"])
        out["unitary_at_T"] = bool(st["asym"] < UNITARY_TOL)
        out["inv_at_T"] = invariants(z)
    else:
        st = stages[str(last)]
        out["regular_at_T"] = False
        out["last_stage"] = {k: st[k] for k in ("s64", "n_below_gap", "asym", "mindet", "maxnorm")}
    out["s64_by_stage"] = {k: v["s64"] for k, v in stages.items() if "s64" in v}
    if do_real and out["arrived"]:
        Gs, res = unitary_representative(z, _T)
        out["real_newton_residual"] = res
        if res < 1e-11:
            out["real"] = real_analysis(Gs, _T, target_interval("Toffoli"))
            out["real"]["inv_dist_complex_to_unitary_rep"] = inv_dist(out["inv_at_T"], invariants(pack(Gs)))
    return out


def _work_all(args):
    i, z = args
    stages, z, last = continue_orbit(z, 1e-3, [1e-4, 1e-5])
    s = [stages.get(k, {}).get("s64", np.nan) for k in ("0.001", "0.0001", "1e-05")]
    st = stages[str(last)]
    return i, last, s, st["n_below_gap"], st["asym"], st["mindet"]


# ------------------------------------------------------------------- main
def main(log=print, limit=None):
    t_start = time.time()
    d = np.load(NPZ, allow_pickle=True)
    U0, sols = d["U0"], d["sols"]
    fs = np.load(SCALING)
    idx, lin, real, sym, sqr = fs["idx"], fs["lin"], fs["real"], fs["sym"], fs["sqrt"]
    T = gate_matrix("Toffoli")
    H = logm(U0.conj().T @ T)
    pos = {int(i): n for n, i in enumerate(idx)}

    cand_real = idx[(lin == 0) & real]
    cand_other = idx[(lin == 0) & ~real]
    ctrl12 = idx[(lin == 12) & (sqr == 0) & real][:8]
    ctrl7 = idx[(lin == 7) & (sqr == 0) & real][:8]
    lost = np.where(np.isnan(sols[:, 2, 0]) & ~np.isnan(sols[:, 1, 0]))[0]
    groups = {"unitary_lin0": cand_real, "other_lin0": cand_other, "control_lin12": ctrl12, "control_lin7": ctrl7,
              "lost_at_0.001": lost}
    if limit:
        groups = {k: v[:limit] for k, v in groups.items()}
    jobs = []
    for g, ids in groups.items():
        for i in ids:
            if g == "lost_at_0.001":
                jobs.append((g, (int(i), sols[i, 1, :], 0.01, True)))
            else:
                jobs.append((g, (int(i), sols[i, 2, :], 0.001, g == "unitary_lin0")))
    log(f"{len(jobs)} continuations: " + ", ".join(f"{g}: {len(v)}" for g, v in groups.items()))
    with ProcessPoolExecutor(os.cpu_count() or 4, initializer=_init, initargs=(U0, H)) as ex:
        rows = list(ex.map(_work, [j for _, j in jobs], chunksize=2))
    for (g, _), r in zip(jobs, rows):
        r["group"] = g
        n = pos.get(r["orbit"])
        r["lin"], r["sqrt"] = (int(lin[n]), int(sqr[n])) if n is not None else (None, None)
        r["real_at_0.001"], r["sym_at_0.001"] = (bool(real[n]), bool(sym[n])) if n is not None else (None, None)
    log(f"continuation done in {time.time() - t_start:.0f}s")

    # distance to the known Toffoli circuits of ../brickwall and gauge coincidences among the arrivals
    known = known_circuits()
    arr = [r for r in rows if r["arrived"]]
    for r in arr:
        r["inv_dist_known"] = {k: inv_dist(r["inv_at_T"], v["inv"]) for k, v in known.items()}
        r["same_point_as"] = [q["orbit"] for q in arr if q is not r and inv_dist(r["inv_at_T"], q["inv_at_T"]) < 1e-6]
    for r in rows:
        r.pop("inv_at_T", None)

    # control of the certification path: a unitary orbit over the random base point
    st = np.load(STATE, allow_pickle=True)
    p0, base = st["p0"], st["sols"]
    zc = next(z for z in base if sigma_asym(z) < 1e-6)
    Gs, res = unitary_representative(zc, p0)
    ctrl = {"real_newton_residual": res}
    ctrl.update(real_analysis(Gs, p0, target_interval(p0)))
    log(f"certification control (random target): residual {res:.1e}, regular {ctrl['regular']}, certified {ctrl['certified']}")

    def hist(vals):
        out = {}
        for v in vals:
            out[str(v)] = out.get(str(v), 0) + 1
        return dict(sorted(out.items(), key=lambda kv: float(kv[0]) if kv[0] not in ("None", "True", "False") else 0))

    summary = {"parameters": {"deltas": DELTAS, "gap": GAP, "null": NULL, "unitary_tol": UNITARY_TOL},
               "certification_control_random_target": ctrl,
               "known_circuits": {k: {kk: v[kk] for kk in ("component_dim", "s64", "asym")} for k, v in known.items()},
               "groups": {}}
    log("known circuits (complex Jacobian at the circuit): " + json.dumps(summary["known_circuits"]))
    for g in groups:
        rs = [r for r in rows if r["group"] == g]
        arr_g = [r for r in rs if r["arrived"]]
        na = [r for r in rs if not r["arrived"]]
        gs = {
            "n": len(rs), "arrived_at_T": len(arr_g),
            "regular_at_T": sum(r["regular_at_T"] for r in rs),
            "unitary_at_T (asym < tol)": sum(r.get("unitary_at_T", False) for r in rs),
            "component_dim_at_T": hist(r["component_dim_at_T"] for r in arr_g),
            "s64_at_T max": max((r["stages"]["0.0"]["s64"] for r in arr_g), default=None),
            "asym_at_T quantiles 0,50,90,100%": np.quantile([r["stages"]["0.0"]["asym"] for r in arr_g], [0, .5, .9, 1]).tolist() if arr_g else None,
            "s64 ratio 1e-5/1e-4 quantiles 0,50,100%": np.quantile([r["s64_by_stage"]["1e-05"] / r["s64_by_stage"]["0.0001"] for r in rs if "1e-05" in r["s64_by_stage"]], [0, .5, 1]).tolist() if any("1e-05" in r["s64_by_stage"] for r in rs) else None,
            "not_arrived": len(na),
            "not_arrived_last_delta": hist(r["last_delta"] for r in na),
            "not_arrived_n_below_gap_at_last_stage": hist(r["last_stage"]["n_below_gap"] for r in na),
            "not_arrived_mindet<1e-3": sum(r["last_stage"]["mindet"] < 1e-3 for r in na),
            "not_arrived_s64_at_last_stage max": max((r["last_stage"]["s64"] for r in na), default=None),
        }
        if g == "unitary_lin0":
            rr = [r for r in arr_g if "real" in r]
            gs.update({
                "real_newton_converged": len(rr),
                "real_pipeline rank_full": hist(r["real"]["rank_full"] for r in rr),
                "real_pipeline extra_dim": hist(r["real"]["extra_dim"] for r in rr),
                "real_pipeline component_dim (extra - 12 local gauge)": hist(r["real"]["component_dim_real"] for r in rr),
                "inv distance complex arrival -> unitary representative: max": max((r["real"]["inv_dist_complex_to_unitary_rep"] for r in rr), default=None),
                "real_pipeline regular": sum(r["real"]["regular"] for r in rr),
                "Z0_symmetric_weyl_at_T": sum(r["real"]["Z0_symmetric_weyl"] for r in rr),
                "certified": sum(r["real"]["certified"] for r in rr),
                "min inv distance to known circuits": min((min(r["inv_dist_known"].values()) for r in arr_g), default=None),
                "gauge coincidences at T": sum(bool(r["same_point_as"]) for r in arr_g),
            })
        summary["groups"][g] = gs
        log(f"{g}: {json.dumps(gs)}")
    iso = [r["orbit"] for r in rows if r["regular_at_T"]]
    summary["isolated_regular_at_T"] = iso
    summary["isolated_regular_unitary_at_T"] = [r["orbit"] for r in rows if r["regular_at_T"] and r.get("unitary_at_T")]
    summary["certified"] = [r["orbit"] for r in rows if r.get("real", {}).get("certified")]
    log(f"regular at Toffoli: {len(iso)} orbits {iso}; unitary among them: {len(summary['isolated_regular_unitary_at_T'])}; certified: {summary['certified']}")
    summary["orbits"] = rows
    if os.path.exists(OUT_ALL):
        summary["all_orbits_sweep"] = summarize_all(log)
    with open(OUT, "w") as fh:
        json.dump(summary, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    log(f"wrote {OUT} ({time.time() - t_start:.0f}s)")
    return summary


def summarize_all(log=print):
    a = np.load(OUT_ALL)
    s3, s4, s5, last, nb = a["s64_3"], a["s64_4"], a["s64_5"], a["last_delta"], a["n_below_gap"]
    ok5 = last == 1e-5
    ok4 = last <= 1e-4
    r54 = s5[ok5] / s4[ok5]
    r43 = s4[ok4] / s3[ok4]
    res = {
        "orbits": int(len(last)), "reached_1e-4": int(ok4.sum()), "reached_1e-5": int(ok5.sum()),
        "s64/s1 at 1e-5: max, 99.9%, median": [float(s5[ok5].max()), float(np.quantile(s5[ok5], 0.999)), float(np.median(s5[ok5]))],
        "s64 ratio 1e-5/1e-4: max, 99%, median": [float(r54.max()), float(np.quantile(r54, 0.99)), float(np.median(r54))],
        "s64 ratio 1e-4/1e-3: max, 99%, median": [float(r43.max()), float(np.quantile(r43, 0.99)), float(np.median(r43))],
        "orbits with s64 ratio 1e-5/1e-4 > 0.3": int((r54 > 0.3).sum()),
        "orbits with s64/s1 > 1e-4 at 1e-5": int((s5[ok5] > 1e-4).sum()),
        "n_below_gap at 1e-5 (component dimension) histogram": {str(k): int(v) for k, v in zip(*np.unique(nb[ok5], return_counts=True))},
        "not reached 1e-5: n_below_gap at last stage": {str(k): int(v) for k, v in zip(*np.unique(nb[~ok5], return_counts=True))},
        "not reached 1e-5: mindet < 1e-3": int((a["mindet"][~ok5] < 1e-3).sum()),
        "unitary (asym < 1e-4) at last stage": int((a["asym"] < 1e-4).sum()),
    }
    for k, v in res.items():
        log(f"  all-orbit sweep, {k}: {v}")
    return res


def main_all(log=print):
    t0 = time.time()
    d = np.load(NPZ, allow_pickle=True)
    U0, sols = d["U0"], d["sols"]
    T = gate_matrix("Toffoli")
    H = logm(U0.conj().T @ T)
    ok = ~np.isnan(sols[:, 2, 0])
    ids = np.where(ok)[0]
    log(f"all-orbit sweep: {len(ids)} orbits to delta = 1e-4, 1e-5")
    with ProcessPoolExecutor(os.cpu_count() or 4, initializer=_init, initargs=(U0, H)) as ex:
        rows = list(ex.map(_work_all, [(int(i), sols[i, 2, :]) for i in ids], chunksize=8))
    i, last, s, nb, asym, mindet = zip(*rows)
    s = np.array(s)
    np.savez(OUT_ALL, idx=np.array(i), last_delta=np.array(last), s64_3=s[:, 0], s64_4=s[:, 1], s64_5=s[:, 2],
             n_below_gap=np.array(nb), asym=np.array(asym), mindet=np.array(mindet))
    log(f"sweep done in {time.time() - t0:.0f}s, wrote {OUT_ALL}")
    summarize_all(log)


if __name__ == "__main__":
    _log = lambda s: print(s, flush=True)  # noqa: E731
    if len(sys.argv) > 1 and sys.argv[1] == "all":
        main_all(log=_log)
    elif len(sys.argv) > 1 and sys.argv[1] == "summary":
        summarize_all(_log)
    else:
        main(log=_log, limit=int(sys.argv[1]) if len(sys.argv) > 1 else None)
