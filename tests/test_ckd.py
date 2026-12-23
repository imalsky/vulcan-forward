"""Correlated-k unit contracts.

These run without exojax: ``vulcan_forward.ckd`` never imports it. The one exojax-backed test (the interpolation
oracle) skips via ``find_spec``, never ``pytest.importorskip("exojax")``, which would break the import-order contract
for every later module in the session.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

import jax
import jax.numpy as jnp

# x64, as in production: without it the 1e-12 oracle agreement below would read ~1e-6.
jax.config.update("jax_enable_x64", True)

HAVE_EXOJAX = importlib.util.find_spec("exojax") is not None
if HAVE_EXOJAX and importlib.util.find_spec("vulcan3") is not None:
    # Import order: vulcan_chem before exojax, in every collection order.
    from vulcan_forward import vulcan_chem  # noqa: F401  # vulcan_chem first: the import order is the contract

from vulcan_forward import ckd

ROUND_TOL = 1e-12  # float64 rounding bar
BIN_TOL = 1e-11  # rounding of a mean over a g bin of width 0.005, taken as a difference of integrals over g


def gauss_legendre(ng):
    """g-ordinates and weights on [0, 1]: a synthetic quadrature for these unit tests (the engine takes the tables')."""
    g, w = np.polynomial.legendre.leggauss(int(ng))
    return 0.5 * (g + 1.0), 0.5 * w


# petitRADTRANS' split quadrature, the ExoMolOP tables': 8 Gauss-Legendre points on [0, 0.9] and 8 on [0.9, 1]
def split_quadrature():
    g, w = gauss_legendre(8)
    return np.concatenate([0.9 * g, 0.9 + 0.1 * g]), np.concatenate([0.9 * w, 0.1 * w])


def test_overlap_keeps_the_transmission_of_a_mixture():
    """Under random overlap a mixture's band-mean transmission is the product of its gases'; the mixed k must keep it.

    Fifteen gases with the narrow high-k peaks of a real table, at column amounts from thin to opaque: 0.022 at worst.
    A mixture that reads the sorted sums at the nodes instead of averaging them loses the weaker gases' peaks and
    reaches 0.16.
    """
    g, w = split_quadrature()
    rng = np.random.default_rng(0)
    n, nl, nb = 15, 2, 12
    ln_k = 8.0 * g[None, None, :, None] ** 3 + rng.normal(-6.0, 2.0, size=(n, nl, 1, nb))
    k = np.exp(ln_k)
    worst = 0.0
    for column in np.logspace(-3, 3, 25):
        exact = np.prod(np.einsum("g,mlgb->mlb", w, np.exp(-column * k)), axis=0)
        mixed = np.asarray(ckd.fold(jnp.asarray(column * k), jnp.asarray(w)))
        worst = max(worst, np.abs(np.einsum("g,lgb->lb", w, np.exp(-mixed)) - exact).max())
    assert worst < 0.05, worst


def test_a_gas_that_is_absent_leaves_the_mixture_alone():
    """A zero operand returns the other gas to rounding, and two of them stay exactly zero.

    The derivative there is the appearing gas's own k for the first operand. For the second, every sum ties at zero and
    the sort cannot tell which ordinate will rise, so only the band mean of its k is kept.
    """
    g, w = split_quadrature()
    gw = jnp.asarray(w)
    a = jnp.asarray(np.exp(12.0 * g**6)[None, :, None])
    zero = jnp.zeros_like(a)
    for mixed in (ckd.overlap(a, zero, gw), ckd.overlap(zero, a, gw)):
        np.testing.assert_allclose(np.asarray(mixed), np.asarray(a), rtol=BIN_TOL)
    empty, slope = jax.jvp(lambda x: ckd.overlap(x * a, zero, gw), (0.0,), (1.0,))
    assert not np.any(np.asarray(empty))
    np.testing.assert_allclose(np.asarray(slope), np.asarray(a), rtol=BIN_TOL)
    slope = jax.jvp(lambda x: ckd.overlap(zero, x * a, gw), (0.0,), (1.0,))[1]
    assert float(jnp.sum(gw * slope[0, :, 0])) == pytest.approx(float(jnp.sum(gw * a[0, :, 0])), rel=ROUND_TOL)


@pytest.mark.parametrize("first", [True, False])
def test_the_derivative_at_an_absent_gas_survives_a_wide_k_range(first):
    """The band transmission's slope as a gas appears is that of the exact product, forward and reverse.

    The other gas spans 34 decades of k within the band, as CO does in the ExoMolOP tables. There the slope of a mean
    of ln tau is lost to cancellation if the sum starts at the low-k end: reverse mode is then off by 1e4.
    """
    g, w = split_quadrature()
    gw = jnp.asarray(w)
    other = jnp.asarray(10.0 ** (-34.0 + 34.5 * g**0.25)[None, :, None])
    gas = jnp.asarray(np.exp(12.0 * g**6)[None, :, None])

    def transmission(tau):
        return jnp.sum(gw[None, :, None] * jnp.exp(-tau))

    def mixture(tau):
        return transmission(ckd.overlap(tau, other, gw) if first else ckd.overlap(other, tau, gw))

    exact = -float(jnp.sum(gw * gas[0, :, 0]) * transmission(other))
    absent = jnp.zeros_like(gas)
    forward = float(jax.jvp(mixture, (absent,), (gas,))[1])
    reverse = float(jnp.vdot(jax.grad(mixture)(absent), gas))
    np.testing.assert_allclose([forward, reverse], exact, rtol=ROUND_TOL)


def test_overlap_returns_a_monotone_g_ordering():
    """k(g) is a sorted distribution by construction; a non-monotone result would break the quadrature."""
    rng = np.random.default_rng(1)
    ng = 16
    _, w = gauss_legendre(ng)
    a = np.sort(rng.lognormal(0.0, 2.0, size=(2, ng, 3)), axis=1)
    b = np.sort(rng.lognormal(0.0, 2.0, size=(2, ng, 3)), axis=1)
    out = np.asarray(ckd.overlap(jnp.asarray(a), jnp.asarray(b), jnp.asarray(w)))
    assert np.all(np.diff(out, axis=1) >= -ROUND_TOL)


def test_overlap_is_differentiable():
    """The Fisher forecast pushes forward-mode tangents through the whole opacity path, so the sort and the rebin
    must carry them.
    """
    ng = 8
    _, w = gauss_legendre(ng)
    gw = jnp.asarray(w)
    a = jnp.asarray(np.sort(np.linspace(0.1, 2.0, ng))[None, :, None])
    b = jnp.asarray(np.sort(np.linspace(0.2, 1.0, ng))[None, :, None])

    def f(scale):
        return jnp.sum(ckd.overlap(a * scale, b, gw))

    val, tan = jax.jvp(f, (1.0,), (1.0,))
    assert np.isfinite(float(val))
    assert np.isfinite(float(tan))
    assert float(tan) > 0.0


def test_fold_wo_is_bit_identical_to_naive_refolds():
    """The prefix-memoized leave-one-out fold is the exact op sequence of a naive left fold per output.

    overlap is a resort-rebin, so it is not associative and a zero operand passes through only to rounding; any
    reordering would move the spectrum. Checked: the full fold and
    every wo row (refolded with the zero operand) equal the naive folds, order matters, and an empty wo_idx returns the
    full fold only.
    """
    rng = np.random.default_rng(3)
    nl, ng, nb, n = 3, 8, 4, 5
    _, w = gauss_legendre(ng)
    gw = jnp.asarray(w)
    dts = [jnp.asarray(np.sort(rng.lognormal(-1.0, 1.0, size=(nl, ng, nb)), axis=1)) for _ in range(n)]
    zero = jnp.zeros((nl, ng, nb))

    def naive(seq):
        tot = None
        for d in seq:
            tot = d if tot is None else ckd.overlap(tot, d, gw)
        return tot

    wo_idx = [0, 2, 4]
    full, wo = ckd._fold_wo(dts, lambda _i: zero, gw, wo_idx, finish=lambda t: t)
    assert np.array_equal(np.asarray(full), np.asarray(naive(dts)))
    assert [i for i, _ in wo] == wo_idx
    for i, got in wo:
        want = naive([zero if j == i else dts[j] for j in range(n)])
        assert np.array_equal(np.asarray(got), np.asarray(want)), i
    # order matters: permuting the operands changes bits
    perm, _ = ckd._fold_wo(dts[::-1], lambda _i: zero, gw, [], finish=lambda t: t)
    assert not np.array_equal(np.asarray(perm), np.asarray(full))
    # empty wo_idx: full only; finish is applied per wo row
    full2, none = ckd._fold_wo(dts, lambda _i: zero, gw, [], finish=lambda t: t)
    assert none == []
    assert np.array_equal(np.asarray(full2), np.asarray(full))
    _, summed = ckd._fold_wo(dts, lambda _i: zero, gw, [1], finish=lambda t: float(jnp.sum(t)))
    assert isinstance(summed[0][1], float)


def test_fold_is_bit_identical_to_the_python_loop_fold():
    """``fold`` under one ``lax.scan`` keeps the naive left fold's op sequence: primal, jvp and vjp bitwise equal.

    Both are jitted, as production runs them, with enough molecules for several scan steps. Bitwise on the CPU; on a GPU
    XLA fuses a scan body and straight-line code differently and rounds inside each fusion, so there the bar is
    rounding.
    """
    rng = np.random.default_rng(4)
    nl, ng, nb, n = 3, 8, 4, 5
    _, w = gauss_legendre(ng)
    gw = jnp.asarray(w)
    dts = jnp.asarray(np.sort(rng.lognormal(-1.0, 1.0, size=(n, nl, ng, nb)), axis=2))
    tan = jnp.asarray(rng.normal(size=dts.shape))
    cot = jnp.asarray(rng.normal(size=(nl, ng, nb)))

    def naive(d):
        tot = d[0]
        for i in range(1, n):
            tot = ckd.overlap(tot, d[i], gw)
        return tot

    def scan(d):
        return ckd.fold(d, gw)

    def jvp_vjp(f):
        p, t = jax.jit(lambda d: jax.jvp(f, (d,), (tan,)))(dts)
        v = jax.jit(lambda d: jax.vjp(f, d)[1](cot)[0])(dts)
        return p, t, v

    rtol = 0.0 if jax.default_backend() == "cpu" else ROUND_TOL
    for got, want in zip(jvp_vjp(scan), jvp_vjp(naive), strict=True):
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=rtol, atol=0.0, equal_nan=False)
    # a single molecule is its own fold
    assert np.array_equal(np.asarray(ckd.fold(dts[:1], gw)), np.asarray(dts[0]))


def test_interp_logk_clamps_outside_the_table_rather_than_extrapolating():
    """Extrapolating log k off a k-table produces nonsense opacity, so it clamps; the caller validates the span."""
    t = jnp.asarray(np.linspace(500.0, 2000.0, 4))
    p = jnp.asarray(np.logspace(-6, 1, 3))
    logk = jnp.asarray(np.arange(4 * 3 * 2 * 1, dtype=float).reshape(4, 3, 2, 1))
    lo = np.asarray(ckd._interp_logk(logk, t, p, jnp.asarray([100.0]), jnp.asarray([1e-9])))
    hi = np.asarray(ckd._interp_logk(logk, t, p, jnp.asarray([9000.0]), jnp.asarray([1e3])))
    assert np.allclose(lo[0], np.asarray(logk)[0, 0])
    assert np.allclose(hi[0], np.asarray(logk)[-1, -1])


@pytest.mark.skipif(not HAVE_EXOJAX, reason="exojax not installed (light CI)")
def test_interp_logk_matches_exojax_interpolate_log_k_2d():
    """Independent implementation of the same algorithm.

    exojax's ``interpolate_log_k_2d`` (opacity/ckd/core.py) is bilinear in (T, log P) on log k with jnp.interp clamping,
    on the same (nT, nP, ng, nband) layout, but interpolates over T per P-column and then over log P, where ours forms
    fractional indices and blends four corners. Agreement is float64 rounding (measured 2.8e-14; the 1e-12 bar is 35x
    that).
    """
    from exojax.opacity.ckd.core import interpolate_log_k_2d

    rng = np.random.default_rng(0)
    t = jnp.asarray(np.linspace(300.0, 3000.0, 6))
    p = jnp.asarray(np.logspace(-5, 2, 5))
    logk = jnp.asarray(rng.normal(-60.0, 20.0, size=(6, 5, 4, 7)))
    T = jnp.asarray([100.0, 350.0, 1234.5, 2999.0, 3000.0, 5000.0])
    P = jnp.asarray([1e-9, 1e-5, 3.3e-3, 0.7, 99.9, 1e3])
    ours = np.asarray(ckd._interp_logk(logk, t, p, T, P))
    ref = np.stack([np.asarray(interpolate_log_k_2d(logk, t, p, T[i], P[i])) for i in range(6)])
    assert ours.dtype == np.float64
    assert np.allclose(ours, ref, rtol=0.0, atol=ROUND_TOL)
