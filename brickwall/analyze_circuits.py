"""Gauge-invariant summary of the solved circuits (seed for pattern finding).

For every block we compute the Makhlin local invariants (G1 complex, G2 real)
and fit the Weyl-chamber coordinates (c1, c2, c3) of the KAK canonical gate
exp(i (c1 XX + c2 YY + c3 ZZ)), normalised so that CNOT = (pi/4, 0, 0) and
SWAP = (pi/4, pi/4, pi/4).  These are invariant under the gauge moves (local
unitaries on the blocks) and under the Z-conjugation symmetries, so they are
the natural quantities to compare between different solutions.
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")

_Q = np.array([[1, 0, 0, 1j], [0, 1j, 1, 0], [0, 1j, -1, 0], [1, 0, 0, -1j]]) / np.sqrt(2)


def makhlin_invariants(U: np.ndarray) -> tuple[complex, float]:
    UB = _Q.conj().T @ U @ _Q
    m = UB.T @ UB
    det = np.linalg.det(U)
    G1 = np.trace(m) ** 2 / (16 * det)
    G2 = (np.trace(m) ** 2 - np.trace(m @ m)) / (4 * det)
    return complex(G1), float(G2.real)


def invariants_from_weyl(c):
    """Makhlin invariants of exp(i(c1 XX + c2 YY + c3 ZZ))."""
    a = 2 * np.asarray(c)
    cc = np.prod(np.cos(a) ** 2)
    ss = np.prod(np.sin(a) ** 2)
    G1 = cc - ss + 0.25j * np.prod(np.sin(2 * a))
    G2 = 4 * cc - 4 * ss - np.prod(np.cos(2 * a))
    return G1, G2


def weyl_coordinates(U: np.ndarray) -> np.ndarray:
    """Fit (c1, c2, c3) in the Weyl chamber pi/4 >= c1 >= c2 >= |c3| to the invariants."""
    G1, G2 = makhlin_invariants(U)

    def loss(c):
        g1, g2 = invariants_from_weyl(c)
        return abs(g1 - G1) ** 2 + (g2 - G2) ** 2

    best = None
    rng = np.random.default_rng(0)
    starts = [np.zeros(3), np.array([np.pi / 4, 0, 0]), np.array([np.pi / 4, np.pi / 4, 0]),
              np.array([np.pi / 8, 0, 0]), np.array([np.pi / 4, np.pi / 4, np.pi / 4])]
    starts += [rng.uniform(0, np.pi / 4, 3) for _ in range(20)]
    for s in starts:
        r = minimize(loss, s, method="L-BFGS-B", bounds=[(0, np.pi / 4)] * 2 + [(-np.pi / 4, np.pi / 4)])
        if best is None or r.fun < best.fun:
            best = r
    c = np.array(best.x)
    # canonical ordering: the invariants are symmetric under permutations and
    # under flipping the sign of two coordinates, so sort |c| descending and
    # carry the sign parity on the smallest coordinate.
    parity = np.prod(np.sign(c[np.abs(c) > 1e-9])) if (np.abs(c) > 1e-9).any() else 1.0
    c = np.sort(np.abs(c))[::-1]
    if parity < 0:
        c[2] = -c[2]
    return c, float(best.fun)


def nice(x: float, denom: int = 16) -> str:
    """x in units of pi, printed as a fraction if it is close to k*pi/denom."""
    k = round(x / np.pi * denom)
    if abs(x - k * np.pi / denom) < 1e-6:
        if k == 0:
            return "0"
        from fractions import Fraction
        f = Fraction(k, denom)
        return f"{f.numerator}π/{f.denominator}" if f.denominator > 1 else f"{f.numerator}π"
    return f"{x / np.pi:.4f}π"


def analyze_file(path: str) -> list[dict]:
    d = np.load(path)
    Gs, pairs = d["Gs"], d["pairs"]
    sym = [tuple(int(x) for x in row) for row in d["sym"]] if "sym" in d else []
    tag = os.path.basename(path)[:-4]
    rows = []
    for k, (G, pair) in enumerate(zip(Gs, pairs)):
        G1, G2 = makhlin_invariants(G)
        c, fit = weyl_coordinates(G)
        rows.append({"circuit": tag, "block": k, "pair": tuple(int(x) for x in pair),
                     "c": c, "fit": fit, "G1": G1, "G2": G2, "sym": sym})
    return rows


if __name__ == "__main__":
    files = sorted(glob.glob(os.path.join(OUT, "circuits", "*.npz")))
    if len(sys.argv) > 1:
        files = [f for f in files if any(a in os.path.basename(f) for a in sys.argv[1:])]
    lines = ["| circuit | block | pair | c1 | c2 | c3 | G1 | G2 |", "|---|---|---|---|---|---|---|---|"]
    for f in files:
        for r in analyze_file(f):
            c = r["c"]
            lines.append(f"| {r['circuit']} | {r['block']} | {r['pair']} | {nice(c[0])} | {nice(c[1])} | {nice(c[2])} | "
                         f"{r['G1'].real:+.4f}{r['G1'].imag:+.4f}i | {r['G2']:+.4f} |")
    md = "\n".join(lines)
    with open(os.path.join(OUT, "invariants.md"), "w") as fh:
        fh.write(md + "\n")
    print(md)
