"""Gauge-free parameter homotopy tracker for the complexified line system.

Unknowns: all 96 entries of the six 4x4 blocks.  Equations: vec(W - U) = 0
(64).  The Jacobian has a 32-dimensional null space (the complexified gauge
group), so predictor and corrector use minimum-norm steps, exactly as the real
Newton polish does; the tracked tuple is then one representative of the
gauge orbit and orbits are identified afterwards by gauge invariants.  This
avoids any affine slice, whose representatives blow up whenever the gauge
element needed to stay on the slice degenerates.

H(z, t) = F(z, (1-t) U_a + t U_b); predictor RK4 on the Davidenko equation,
corrector Newton; a step is accepted when Newton converges in at most three
iterations with a first correction small compared to the predicted move.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import qr as _qr, solve_triangular as _solve_tri

from complex_system import L, LAYOUT, embed, prefix_suffix, product

_ALL = np.array([(i, j) for i in range(4) for j in range(4)])


def _positions():
    pos = []
    for k in range(L):
        rows, cols = [], []
        for (i, j) in _ALL:
            E = np.zeros((4, 4)); E[i, j] = 1
            r, c = np.nonzero(embed(E, LAYOUT[k]))
            rows.append(r); cols.append(c)
        pos.append((np.array(rows), np.array(cols)))
    return pos


_POS = _positions()


def pack(Gs) -> np.ndarray:
    return np.concatenate([G.reshape(-1) for G in Gs])


def unpack(z: np.ndarray):
    return [z[16 * k:16 * k + 16].reshape(4, 4) for k in range(L)]


def F(z, U):
    return (product(unpack(z)) - U).reshape(-1)


def jacobian(z) -> np.ndarray:
    """64 x 96 complex Jacobian of vec(W) with respect to all block entries."""
    Gs = unpack(z)
    P, S = prefix_suffix(Gs)
    cols = []
    for k in range(L):
        R, C = _POS[k]
        Jk = np.einsum("rm,mc->mrc", S[k][:, R[:, 0]], P[k][C[:, 0], :]) \
            + np.einsum("rm,mc->mrc", S[k][:, R[:, 1]], P[k][C[:, 1], :])
        cols.append(Jk.reshape(16, 64).T)
    return np.concatenate(cols, axis=1)


def _minnorm(J, b, rcond=1e-11):
    """Minimum-norm solution of J x = b (J is 64 x 96 of full row rank).

    QR of J^H: J^H = Q R, x = Q R^{-H} b. Unlike the Gram solve (J J^H) this keeps
    the conditioning of J instead of squaring it, which matters near branch points.
    """
    try:
        Q, R = _qr(J.conj().T, mode="economic")
        y = _solve_tri(R.conj().T, b, lower=True)
        return Q @ y
    except Exception:
        return np.linalg.lstsq(J, b, rcond=rcond)[0]


def balance(z):
    """Scalar gauge: rescale blocks pairwise so that all Frobenius norms are equal."""
    Gs = unpack(z)
    target = np.exp(np.mean([np.log(np.linalg.norm(G)) for G in Gs]))
    carry = 1.0
    for k in range(L):
        Gs[k] = Gs[k] * carry
        s = target / np.linalg.norm(Gs[k])
        if k < L - 1:
            Gs[k] = Gs[k] * s
            carry = 1.0 / s
    return pack(Gs)


def newton(z, U, max_it=4, tol=1e-9):
    """Minimum-norm Newton. Returns (z, converged, first_correction_norm, iterations)."""
    first = None
    for it in range(1, max_it + 1):
        r = F(z, U)
        d = _minnorm(jacobian(z), -r)
        z = z + d
        nd = np.linalg.norm(d)
        if first is None:
            first = nd
        if nd < tol * (1 + np.linalg.norm(z)):
            return z, True, first, it
    r = F(z, U)
    return z, np.linalg.norm(r) < 1e-10 * (1 + np.linalg.norm(U)), first, max_it


def track(z0, Ua, Ub, dt0=0.05, dt_min=1e-8, dt_max=0.25, max_steps=20000, final_newton=True):
    """Track a solution of F(z, Ua) = 0 to one of F(z, Ub) = 0. Returns (z, info).

    final_newton=False skips the full-rank Newton polish at Ub and returns the
    last accepted tracker point (for an endpoint where the Jacobian is
    rank-deficient, where the QR min-norm step would move the point randomly
    along the solution family)."""
    dU = (Ub - Ua).reshape(-1)

    def velocity(z):
        return _minnorm(jacobian(z), dU)

    t, dt, z = 0.0, dt0, z0.copy()
    steps = fails = 0
    while t < 1.0 - 1e-14:
        dt = min(dt, 1.0 - t)
        k1 = velocity(z)
        k2 = velocity(z + 0.5 * dt * k1)
        k3 = velocity(z + 0.5 * dt * k2)
        k4 = velocity(z + dt * k3)
        move = dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        zp = z + move
        t1 = t + dt
        U1 = (1 - t1) * Ua + t1 * Ub
        zc, ok, first, its = newton(zp, U1, max_it=3)
        steps += 1
        if ok and first <= 0.2 * max(np.linalg.norm(move), 1e-6 * (1 + np.linalg.norm(z))) \
                and np.linalg.norm(zc) < 1e6:
            z, t = balance(zc), t1
            if its <= 2:
                dt = min(dt * 2.0, dt_max)
        else:
            fails += 1
            dt *= 0.5
            if dt < dt_min:
                return z, {"ok": False, "t": t, "steps": steps, "fails": fails}
        if steps > max_steps:
            return z, {"ok": False, "t": t, "steps": steps, "fails": fails}
    if not final_newton:
        return z, {"ok": True, "t": 1.0, "steps": steps, "fails": fails}
    z, ok, _, _ = newton(z, Ub, max_it=8, tol=1e-12)
    return z, {"ok": ok, "t": 1.0, "steps": steps, "fails": fails}
