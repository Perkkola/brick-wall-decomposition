"""Minimal rigorous interval arithmetic on numpy arrays.

Real intervals (IR) store lower/upper bound arrays; complex intervals (IC)
are rectangles (independent real and imaginary IR).  Every elementary
operation is a correctly rounded IEEE operation followed by one step of
outward rounding with ``np.nextafter``, which gives a rigorous enclosure.
Sums (and hence matrix products) are accumulated one term at a time so that
each addition is rounded outward individually.
"""
from __future__ import annotations

import numpy as np

_INF = np.inf


def dn(x):
    return np.nextafter(x, -_INF)


def up(x):
    return np.nextafter(x, _INF)


class IR:
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi):
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = np.asarray(hi, dtype=np.float64)
        if self.lo.shape != self.hi.shape:
            raise ValueError("shape mismatch")

    # constructors
    @classmethod
    def point(cls, x):
        x = np.array(x, dtype=np.float64)
        return cls(x.copy(), x.copy())

    @classmethod
    def box(cls, center, radius):
        c = np.array(center, dtype=np.float64)
        return cls(dn(c - radius), up(c + radius))

    @classmethod
    def zeros(cls, shape):
        return cls(np.zeros(shape), np.zeros(shape))

    @classmethod
    def eye(cls, n):
        return cls.point(np.eye(n))

    # structure
    @property
    def shape(self):
        return self.lo.shape

    @property
    def ndim(self):
        return self.lo.ndim

    def __getitem__(self, idx):
        return IR(self.lo[idx], self.hi[idx])

    @property
    def T(self):
        return IR(self.lo.T, self.hi.T)

    def reshape(self, *shape):
        return IR(self.lo.reshape(*shape), self.hi.reshape(*shape))

    # arithmetic
    def __neg__(self):
        return IR(-self.hi, -self.lo)

    def __add__(self, o):
        o = asIR(o)
        return IR(dn(self.lo + o.lo), up(self.hi + o.hi))

    __radd__ = __add__

    def __sub__(self, o):
        o = asIR(o)
        return IR(dn(self.lo - o.hi), up(self.hi - o.lo))

    def __rsub__(self, o):
        return asIR(o) - self

    def __mul__(self, o):
        o = asIR(o)
        P = np.stack([self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi])
        return IR(dn(P.min(axis=0)), up(P.max(axis=0)))

    __rmul__ = __mul__

    def recip(self):
        if not ((self.lo > 0).all() or (self.hi < 0).all()):
            raise ZeroDivisionError("interval contains zero")
        return IR(dn(1.0 / self.hi), up(1.0 / self.lo))

    def __truediv__(self, o):
        return self * asIR(o).recip()

    def __rtruediv__(self, o):
        return asIR(o) * self.recip()

    def pow_int(self, n: int):
        out = IR.point(np.ones(self.shape))
        for _ in range(n):
            out = out * self
        return out

    def sum(self, axis=0):
        lo = np.moveaxis(self.lo, axis, 0)
        hi = np.moveaxis(self.hi, axis, 0)
        acc = IR(lo[0], hi[0])
        for i in range(1, lo.shape[0]):
            acc = acc + IR(lo[i], hi[i])
        return acc

    def __matmul__(self, o):
        o = asIR(o)
        A = IR(self.lo[:, :, None], self.hi[:, :, None])
        B = IR(o.lo[None, :, :], o.hi[None, :, :])
        return (A * B).sum(axis=1)

    # queries
    def mag(self):
        """Upper bound of |x| (float array)."""
        return np.maximum(np.abs(self.lo), np.abs(self.hi))

    def mid(self):
        return 0.5 * (self.lo + self.hi)

    def width(self):
        return up(self.hi - self.lo)

    def contains_interior(self, other) -> bool:
        other = asIR(other)
        return bool((self.lo < other.lo).all() and (other.hi < self.hi).all())

    def contains(self, other) -> bool:
        other = asIR(other)
        return bool((self.lo <= other.lo).all() and (other.hi <= self.hi).all())

    def __repr__(self):
        return f"IR(lo={self.lo}, hi={self.hi})"


def asIR(x):
    if isinstance(x, IR):
        return x
    return IR.point(x)


class IC:
    __slots__ = ("re", "im")

    def __init__(self, re: IR, im: IR):
        self.re = re
        self.im = im

    @classmethod
    def point(cls, z):
        z = np.array(z, dtype=complex)
        return cls(IR.point(z.real), IR.point(z.imag))

    @classmethod
    def from_bounds(cls, re_lo, re_hi, im_lo, im_hi):
        return cls(IR(re_lo, re_hi), IR(im_lo, im_hi))

    @classmethod
    def box(cls, center, radius):
        c = np.array(center, dtype=complex)
        return cls(IR.box(c.real, radius), IR.box(c.imag, radius))

    @classmethod
    def zeros(cls, shape):
        return cls(IR.zeros(shape), IR.zeros(shape))

    @classmethod
    def eye(cls, n):
        return cls(IR.eye(n), IR.zeros((n, n)))

    @property
    def shape(self):
        return self.re.shape

    def __getitem__(self, idx):
        return IC(self.re[idx], self.im[idx])

    @property
    def T(self):
        return IC(self.re.T, self.im.T)

    def conj(self):
        return IC(self.re, -self.im)

    @property
    def H(self):
        return self.conj().T

    def reshape(self, *shape):
        return IC(self.re.reshape(*shape), self.im.reshape(*shape))

    def __neg__(self):
        return IC(-self.re, -self.im)

    def __add__(self, o):
        o = asIC(o)
        return IC(self.re + o.re, self.im + o.im)

    __radd__ = __add__

    def __sub__(self, o):
        o = asIC(o)
        return IC(self.re - o.re, self.im - o.im)

    def __rsub__(self, o):
        return asIC(o) - self

    def __mul__(self, o):
        if isinstance(o, IR) or np.isrealobj(o) and not isinstance(o, IC):
            o = asIR(o)
            return IC(self.re * o, self.im * o)
        o = asIC(o)
        return IC(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)

    __rmul__ = __mul__

    def times_i(self):
        """i * self"""
        return IC(-self.im, self.re)

    def __matmul__(self, o):
        o = asIC(o)
        return IC(self.re @ o.re - self.im @ o.im, self.re @ o.im + self.im @ o.re)

    def mag(self):
        """Upper bound of |z| (float array), using |z| <= |Re z| + |Im z|."""
        return up(self.re.mag() + self.im.mag())

    def mid(self):
        return self.re.mid() + 1j * self.im.mid()

    def width(self):
        return np.maximum(self.re.width(), self.im.width())

    def __repr__(self):
        return f"IC(re={self.re}, im={self.im})"


def asIC(x):
    if isinstance(x, IC):
        return x
    if isinstance(x, IR):
        return IC(x, IR.zeros(x.shape))
    return IC.point(x)


def inf_norm_bound(A: IC) -> float:
    """Rigorous upper bound on the max-row-sum norm of every matrix in A."""
    m = A.mag()
    rows = np.zeros(m.shape[0])
    for j in range(m.shape[1]):
        rows = up(rows + m[:, j])
    return float(rows.max())
