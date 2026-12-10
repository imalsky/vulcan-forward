"""The H- bound-free continuum, against known answers: the cross section of John (1988) and its place in the RT.

The cross section is checked against values of John's eq. 4 evaluated in another form (PICASO's, in x^(1/2) by
Horner's rule) and against the independent polynomial fit of Wishart (1979) that petitRADTRANS uses. In the RT, a band
straddling the 1.6419 um threshold must change only shortward of it, and in one band the term must equal a grey
cloud of the same opacity per gram, which ties its normalisation to the cloud-deck test's analytic solution.
"""

from __future__ import annotations

import importlib.util
import itertools

import numpy as np
import pytest

if importlib.util.find_spec("exojax") is None:
    pytest.skip("exojax not installed (light-CI environment)", allow_module_level=True)
if importlib.util.find_spec("h5py") is None:
    pytest.skip("h5py not installed", allow_module_level=True)

if importlib.util.find_spec("vulcan3") is not None:
    from vulcan_forward import vulcan_chem  # noqa: F401  # vulcan_chem first: the import order is the contract
else:
    import jax as _jax

    _jax.config.update("jax_enable_x64", True)

import jax
import jax.numpy as jnp

from vulcan_forward import _rt_opacity, constants, paths
from vulcan_forward.exojax_rt import build_rt_model
from test_rt_miniature import _write_cia, miniature_root

GASES = ["H2O"]  # the only required absorber of 1.3-1.84 um
MINI_NU0, MINI_BANDS = 1.0e4 / 1.85, 300
LOG10_X = -7.0


def test_cross_section_matches_john_1988():
    """Eq. 4 against the same formula evaluated another way, and against Wishart's fit to 0.5 %; zero past 1.6419 um."""
    wl = np.array([0.5, 0.85, 1.0, 1.5, 1.6, 1.64, 1.6419, 1.7, 2.0])
    # cm^2: sigma = 1e-18 (lambda x)^3 sum_n C_n x^(n-1), x = (1/lambda - 1/1.6419)^(1/2), John (1988) table values
    want = [2.9246773059e-17, 3.9935361777e-17, 3.7862789190e-17, 7.4088688748e-18, 1.2957995473e-18, 1.2711555199e-20]
    want = np.array([*want, 0.0, 0.0, 0.0])
    got = _rt_opacity._hminus_bf_cross_section(wl)
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=0.0)
    # Wishart (1979) as polynomial in Angstrom (Gray, The Observation and Analysis of Stellar Photospheres): another
    # calculation and another fit; measured within 0.16 % of John from 0.5 to 1.5 um
    a = [1.99654, -1.18267e-5, 2.64243e-6, -4.40524e-10, 3.23992e-14, -1.39568e-18, 2.78701e-23]
    wishart = 1e-18 * sum(c * (wl[:4] * 1e4) ** i for i, c in enumerate(a))
    np.testing.assert_allclose(got[:4], wishart, rtol=5e-3)


def test_band_mean_resolves_a_thin_absorbing_part_next_to_the_threshold():
    """A band the threshold cuts near its edge: the mean matches a fine quadrature to 2e-3 wherever the cut falls.

    Subintervals across the whole band put too few nodes in the thin part blueward of the threshold (5.5 % too high
    for one R = 1000 band).
    """
    nu0 = constants.UM_PER_CM / constants.HMINUS_BF_LAMBDA0_UM
    for frac in (1e-3, 0.03, 0.5, 0.97):  # where the threshold sits in the middle band
        edges = nu0 + 6.0 * (np.arange(4.0) - 2.0 + frac)  # cm^-1, about R = 1000
        got = np.asarray(_rt_opacity._hminus_band_xs(edges))
        want = []
        for lo, hi in itertools.pairwise(edges):
            cut = min(max(nu0, lo), hi)
            nu = np.unique(np.concatenate([np.linspace(lo, cut, 2**14), np.linspace(cut, hi, 2**14)]))
            sig = _rt_opacity._hminus_bf_cross_section(constants.UM_PER_CM / nu)
            want.append(np.sum(0.5 * (sig[1:] + sig[:-1]) * np.diff(nu)) / (hi - lo))
        np.testing.assert_allclose(got, want, rtol=2e-3, atol=0.0)


@pytest.fixture(scope="module")
def rt_ins(tmp_path_factory):
    """(rt model, inputs) over a band straddling the threshold: an H2-He column with H2O at 1e-3, isothermal."""
    with miniature_root(tmp_path_factory.mktemp("mini_hminus"), GASES, MINI_BANDS, MINI_NU0):
        _write_cia(paths.cia_h2h2_file(), nu_hi=9000.0)  # the default miniature CIA stops at 5000 cm^-1
        _write_cia(paths.cia_h2he_file(), nu_hi=9000.0)
        rt = build_rt_model(
            {
                "molecules": GASES,
                "nu_min": 1e4 / 1.84,
                "nu_max": 1e4 / 1.3,
                "art_nlayer": 60,
                "art_ptop_bar": 1e-8,
                "art_pbtm_bar": 10.0,
                "rp_cm": 7.0e9,
                "gs_cgs": 1.0e3,
                "rstar_cm": 7.0e10,
                "p_ref_bar": 1.0,
            }
        )
    n = len(rt.p_art_bar)
    ins = {
        "vmr": {"H2O": jnp.full(n, 1e-3)},
        "vmr_h2": jnp.full(n, 0.85),
        "vmr_he": jnp.full(n, 0.15),
        "T_art": jnp.full(n, 1500.0),
        "mmw_art": jnp.full(n, 2.33),
    }
    return rt, ins


def test_term_acts_only_shortward_of_the_threshold(rt_ins):
    """None is the old spectrum, a trace abundance is None to rounding, and a large one leaves the red bands exact.

    The normalisation: in a band shortward of the threshold the term equals the grey cloud of opacity
    X sigma_band / (mu m_u) per gram of atmosphere. A missing 1/mu or a mass fraction read as a number fraction fails.
    """
    rt, ins = rt_ins
    base = np.asarray(rt.transmission_depth(**ins))
    np.testing.assert_array_equal(np.asarray(rt.transmission_depth(hminus=None, **ins)), base)
    np.testing.assert_allclose(np.asarray(rt.transmission_depth(hminus=-30.0, **ins)), base, rtol=1e-13, atol=0.0)

    nu_thr = constants.UM_PER_CM / constants.HMINUS_BF_LAMBDA0_UM
    red, blue = rt.nu_edges[1:] <= nu_thr, rt.nu_edges[:-1] >= nu_thr
    assert min(red.sum(), blue.sum()) > 10
    assert red.sum() + blue.sum() == base.size - 1  # one band straddles the threshold
    got = np.asarray(rt.transmission_depth(hminus=LOG10_X, **ins))
    np.testing.assert_array_equal(got[red], base[red])
    assert np.all(got[blue] > base[blue])

    j = int(np.flatnonzero(blue)[blue.sum() // 2])
    sigma = float(rt._opacities.ckd_pack.hminus_xs[j])
    kappa = 10.0**LOG10_X * sigma / (2.33 * constants.M_U_CGS)
    grey = np.asarray(rt.transmission_depth(cloud=jnp.array([np.log10(kappa), 0.0]), **ins))
    np.testing.assert_allclose(got[j], grey[j], rtol=1e-9)

    slope = jax.jvp(lambda h: rt.transmission_depth(hminus=h, **ins), (LOG10_X,), (1.0,))[1]
    assert np.all(np.asarray(slope)[blue] > 0.0)
    np.testing.assert_array_equal(np.asarray(slope)[red], 0.0)


def test_both_routes_and_the_leave_one_out_rows_carry_the_term(rt_ins):
    """transmission_depth_r and its batched rows agree with transmission_depth, as for the aerosol."""
    rt, ins = rt_ins
    want = np.asarray(rt.transmission_depth(hminus=LOG10_X, **ins))
    np.testing.assert_allclose(np.asarray(rt.transmission_depth_r(lnR0=0.0, hminus=LOG10_X, **ins)), want, rtol=1e-12)
    depth, rows = rt.transmission_depth_r(lnR0=0.0, wo_mols=["H2O"], hminus=LOG10_X, **ins)
    np.testing.assert_allclose(np.asarray(depth), want, rtol=1e-12)
    dry = {**ins, "vmr": {"H2O": jnp.zeros_like(ins["vmr"]["H2O"])}}
    np.testing.assert_allclose(
        np.asarray(rows[0]), np.asarray(rt.transmission_depth(hminus=LOG10_X, **dry)), rtol=1e-12
    )


def test_bad_abundance_is_refused(rt_ins):
    """A non-finite or positive log10 fraction raises when eager and gives a NaN spectrum under jit."""
    rt, ins = rt_ins
    for bad in (np.nan, np.inf, -np.inf, 0.5):
        with pytest.raises(ValueError, match="finite and at most 0"):
            rt.transmission_depth(hminus=bad, **ins)
    jitted = jax.jit(lambda h: rt.transmission_depth(hminus=h, **ins))
    for bad in (np.nan, 0.5):
        assert np.all(np.isnan(np.asarray(jitted(bad))))
    assert np.all(np.isfinite(np.asarray(jitted(0.0))))
