"""The aerosol term, against known answers: the Mie series, the table's two limits, and the power-law cloud.

A sphere's extinction is checked against an independent evaluation with spherical Bessel functions and against the
test cases of the MIEV0 program (Wiscombe 1980, Appl. Opt. 19, 1505). The size-averaged table has closed forms where
the spheres are far smaller or far larger than the wavelength. In the RT, a table that is a power law in wavelength
must give the spectrum of exojax's power-law cloud, which the cloud-deck test ties to an analytic solution.
"""

from __future__ import annotations

import importlib.util
import itertools
from functools import partial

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
from scipy.integrate import trapezoid
from scipy.special import spherical_jn, spherical_yn

from vulcan_forward import _rt_opacity, aerosol, constants, fetch_aerosol, mie, paths
from vulcan_forward.exojax_rt import build_emis_model, build_rt_model
from test_rt_miniature import miniature_root

GASES = ["H2O", "CO2", "CH4", "NH3"]  # the required absorbers of 2.9-4.2 um; the column holds no gas
MINI_NU0, MINI_BANDS = 2370.0, 400
SPECIES = "SiO2_alpha"
# The synthetic table: kappa = K0 (r_med / R0_UM)^-1 (wavelength / 3.5 um)^-SLOPE, cm^2 per gram of condensate.
K0, R0_UM, SLOPE = 3.0e3, 0.1, 2.0
NODES = np.array([-2.0, -1.5, -1.0, -0.5, 0.0])


def _bessel_q_ext(m, x):
    """Q_ext from the Mie coefficients written with spherical Bessel functions (Bohren & Huffman 1983, eq. 4.53)."""
    n = np.arange(1, int(x + 4.0 * x ** (1.0 / 3.0) + 2.0) + 1)
    mx = m * x

    def psi(z):
        return z * spherical_jn(n, z), spherical_jn(n, z) + z * spherical_jn(n, z, derivative=True)

    h = spherical_jn(n, x) + 1j * spherical_yn(n, x)
    dh = spherical_jn(n, x, derivative=True) + 1j * spherical_yn(n, x, derivative=True)
    xi, dxi = x * h, h + x * dh
    (p_x, dp_x), (p_mx, dp_mx) = psi(x), psi(mx)
    a = (m * p_mx * dp_x - p_x * dp_mx) / (m * p_mx * dxi - xi * dp_mx)
    b = (p_mx * dp_x - m * p_x * dp_mx) / (p_mx * dxi - m * xi * dp_mx)
    return 2.0 / x**2 * np.sum((2 * n + 1) * (a + b).real)


def test_extinction_efficiency_matches_the_bessel_form_and_the_reference_values():
    """One sphere: the recurrences agree with the Bessel-function form, with MIEV0, and with the small-sphere series.

    The Bessel form overflows for a large absorbing sphere, where MIEV0's published test cases stand in. The large
    weakly absorbing spheres are the cases a short start of the downward recurrence gets wrong, by 1e-4.
    """
    x = np.array([0.06, 0.3, 1.0, 3.7, 12.0, 57.3, 100.0])
    for m in (1.33 + 1e-5j, 1.5 + 0.0j, 1.7 + 0.03j, 0.4 + 2.0j, 2.5 + 1.2j):
        got = mie.extinction_efficiency(m, x)
        np.testing.assert_allclose(got, [_bessel_q_ext(m, xi) for xi in x], rtol=1e-9)
    for m, xi in ((1.33 + 1e-5j, 1.0e4), (1.45 + 1e-6j, 5.0e3), (1.5 + 0.0j, 1.0e3)):
        with np.errstate(all="ignore"):  # orders far above x underflow in the Bessel form
            want = _bessel_q_ext(m, xi)
        np.testing.assert_allclose(mie.extinction_efficiency(m, np.array([xi]))[0], want, rtol=1e-9)
    # (m, x, Q_ext): test cases of Wiscombe's MIEV0 program, as tabulated to six decimals in miepython's test suite,
    # in the n + ik convention; for the real index Q_ext is the tabulated Q_sca
    miev0 = [
        (1.5 + 1.0j, 100.0, 2.097502),
        (1.5 + 1.0j, 10000.0, 2.004368),
        (0.75 + 0.0j, 10.0, 2.232265),
        (0.75 + 0.0j, 1000.0, 1.997908),
    ]
    for m, xi, ref in miev0:
        np.testing.assert_allclose(mie.extinction_efficiency(m, np.array([xi]))[0], ref, rtol=0.0, atol=1e-6)
    # the two branches meet at the switch
    edge = np.array([constants.MIE_X_SERIES_MIN])
    for m in (1.5 + 0.001j, 2.5 + 1.2j, 1.45 + 1e-6j):
        np.testing.assert_allclose(mie._small_particle(m, edge), mie._series(m, edge), rtol=1e-4)
    with pytest.raises(ValueError, match="k >= 0"):
        mie.extinction_efficiency(1.5 - 0.1j, x)


def test_table_reaches_its_two_closed_forms(monkeypatch):
    """The size average gives 6 pi Im(L) / (rho lambda) for small spheres and 3 Q / (4 rho r_eff), Q -> 2, for large.

    Far below the wavelength Q_ext = 4 x Im(L), L = (m^2 - 1) / (m^2 + 2), so the opacity per gram does not depend on
    the size or on the distribution. Far above it Q_ext -> 2 from above, and r_eff = r_med exp(2.5 ln_sigma^2).
    """
    monkeypatch.setattr(constants, "AEROSOL_RESOLUTION", 4.0)  # a dozen wavelengths: the limits need no more
    m, density, ln_sigma = 1.5 + 0.5j, 2.5, 0.5
    lab_wl = np.array([0.5, 20.0])
    table = aerosol.build_table(lab_wl, np.full(2, m.real), np.full(2, m.imag), density, ln_sigma)
    wl_cm = table["wl_um"] * 1.0e-4
    lorentz = (m * m - 1.0) / (m * m + 2.0)
    np.testing.assert_allclose(table["kappa"][0, -1], 6.0 * np.pi * lorentz.imag / (density * wl_cm[-1]), rtol=1e-3)
    r_eff_cm = 10.0 ** table["log10_r_um"][-1] * 1.0e-4 * np.exp(2.5 * ln_sigma**2)
    q_large = table["kappa"][-1, 0] * 4.0 * density * r_eff_cm / 3.0
    assert 2.0 < q_large < 2.2, q_large
    with pytest.raises(ValueError, match="do not cover"):
        aerosol.build_table(np.array([2.0, 20.0]), np.full(2, 1.5), np.full(2, 0.1), density, ln_sigma)
    with pytest.raises(ValueError, match="not converged for a wider"):
        aerosol.build_table(lab_wl, np.full(2, m.real), np.full(2, m.imag), density, 0.7)


def test_fetch_writes_a_table_the_loader_reads_at_the_case_s_width(tmp_path, monkeypatch):
    """The fetcher's file read back by the loader gives the small-sphere opacity, and only at the width it was built.

    For spheres far below the wavelength kappa = 6 pi Im(L) nu / rho is linear in wavenumber, so its band mean is its
    mid-band value: a known answer through the download's parsing, the file's keys, the wavelength order and the band
    mean.
    """
    monkeypatch.setattr(constants, "AEROSOL_RESOLUTION", 4.0)
    monkeypatch.setattr(paths, "_root_override", paths._root_override)  # restored after the test
    paths.set_data_root(tmp_path)
    m = 1.5 + 0.5j
    dat = (
        f"# synthetic constants; nobody (2000)\n# wavelength n k\n# um\n0.5 {m.real} {m.imag}\n20.0 {m.real} {m.imag}\n"
    )
    monkeypatch.setattr(fetch_aerosol, "_download", lambda name: (f"memory://{name}.dat", dat.encode()))
    assert fetch_aerosol.main(["--species", SPECIES, "--ln-sigma", "0.5"]) == 0
    fetch_aerosol.fetch([SPECIES], 0.5)  # present at this width: left alone

    edges = np.array([1000.0, 1100.0, 1250.0])
    table = aerosol.load_table(SPECIES, 0.5, edges)
    assert (table.name, table.ln_sigma, table.source) == (SPECIES, 0.5, "synthetic constants; nobody (2000)")
    lorentz = (m * m - 1.0) / (m * m + 2.0)
    want = 6.0 * np.pi * lorentz.imag * 0.5 * (edges[1:] + edges[:-1]) / constants.AEROSOL_DENSITY_G_CM3[SPECIES]
    np.testing.assert_allclose(np.exp(table.log_kappa[0]), want, rtol=1e-3)

    with pytest.raises(ValueError, match="--force"):
        fetch_aerosol.fetch([SPECIES], 0.4)
    with pytest.raises(ValueError, match=r"aerosol_ln_sigma=0\.4"):
        aerosol.load_table(SPECIES, 0.4, edges)
    other = "MgSiO3_amorph_sol-gel"  # one species' file under another's name is not that species
    aerosol.table_path(other).write_bytes(aerosol.table_path(SPECIES).read_bytes())
    with pytest.raises(ValueError, match="holds species 'SiO2_alpha'"):
        aerosol.load_table(other, 0.5, edges)
    with pytest.raises(ValueError, match="needs profile"):
        aerosol.load_table(SPECIES, None, edges)
    for width in ("0.5", True):  # read from text, or a flag
        with pytest.raises(ValueError, match=rf"aerosol_ln_sigma={width!r} is not a number"):
            aerosol.load_table(SPECIES, width, edges)
    with pytest.raises(ValueError, match="nothing is extrapolated"):
        aerosol.load_table(SPECIES, 0.5, np.array([500.0, 700.0]))
    with pytest.raises(ValueError, match="unknown species"):
        fetch_aerosol.fetch(["SiO2"], 0.5)
    # a stale table is refused with a command that rebuilds it: fetch leaves a table of this width alone without --force
    path = aerosol.table_path(SPECIES)
    with np.load(path, allow_pickle=False) as z:
        fields = dict(z)
    for change, match in (({"density_g_cm3": 99.0}, "density 99"), ({"format": 1}, "table format 1")):
        np.savez(path, **{**fields, **change})
        with pytest.raises(ValueError, match=match) as err:
            aerosol.load_table(SPECIES, 0.5, edges)
        assert "--ln-sigma 0.5 --force" in str(err.value)
    fetch_aerosol.fetch([SPECIES], 0.5, force=True)
    aerosol.load_table(SPECIES, 0.5, edges)


def test_band_mean_is_the_integral_of_the_piecewise_linear_function():
    """A straight line's band mean is its mid-band value; a kinked one matches the trapezoid rule on the merged grid."""
    nu = np.linspace(1.0, 9.0, 41)
    edges = np.array([1.3, 2.05, 4.0, 4.01, 8.77])
    line = np.stack([2.0 + 3.0 * nu, 5.0 - 0.5 * nu])
    mid_band = 0.5 * (edges[1:] + edges[:-1])
    want_line = np.stack([2.0 + 3.0 * mid_band, 5.0 - 0.5 * mid_band])
    np.testing.assert_allclose(aerosol.band_mean(nu, line, edges), want_line)
    kinked = np.abs(nu - 4.2) ** 1.5
    merged = np.unique(np.concatenate([nu, edges]))
    values = np.interp(merged, nu, kinked)
    want = [
        trapezoid(values[(merged >= lo) & (merged <= hi)], merged[(merged >= lo) & (merged <= hi)]) / (hi - lo)
        for lo, hi in itertools.pairwise(edges)
    ]
    np.testing.assert_allclose(aerosol.band_mean(nu, kinked, edges), want, rtol=1e-11)  # a difference of running sums


@pytest.fixture(scope="module")
def rt_ins(tmp_path_factory):
    """(rt model built with the synthetic table, gas-free isothermal inputs) over a band straddling 3.5 um."""
    wl = np.geomspace(constants.AEROSOL_WL_MIN_UM, constants.AEROSOL_WL_MAX_UM, 5757)
    kappa = K0 * (10.0 ** NODES[:, None] / R0_UM) ** -1.0 * (wl[None, :] / 3.5) ** -SLOPE
    with miniature_root(tmp_path_factory.mktemp("mini_aerosol"), GASES, MINI_BANDS, MINI_NU0) as root:
        (root / "aerosol").mkdir()
        np.savez(
            aerosol.table_path(SPECIES),
            wl_um=wl,
            log10_r_um=NODES,
            kappa=kappa,
            format=aerosol.TABLE_FORMAT,
            species=SPECIES,
            ln_sigma=0.5,
            density_g_cm3=2.648,
            source="synthetic power law",
        )
        profile = {
            "molecules": GASES,
            "nu_min": 1e4 / 4.2,
            "nu_max": 1e4 / 2.9,
            "art_nlayer": 200,
            "art_ptop_bar": 1e-9,
            "art_pbtm_bar": 100.0,
            "rp_cm": 1.0e10,
            "gs_cgs": 1.0e3,  # a low gravity: the cloud's slope moves the depth by parts in a thousand
            "rstar_cm": 6.957e10,
            "p_ref_bar": 1.0,
        }
        cloudy = {**profile, "aerosol": SPECIES, "aerosol_ln_sigma": 0.5}
        rt = build_rt_model(cloudy)
        bare = build_rt_model(profile)
        with pytest.raises(ValueError, match="not a known species"):
            build_rt_model({**cloudy, "aerosol": "SiO2"})
        with pytest.raises(ValueError, match="needs profile"):
            build_rt_model({**profile, "aerosol": SPECIES})
        with pytest.raises(ValueError, match="cannot act"):
            build_rt_model({**profile, "aerosol_ln_sigma": 0.5})
        for transmission in (rt, bare):  # the keys cannot act in emission, on either column
            with pytest.raises(ValueError, match="emission has no aerosol term"):
                build_emis_model(transmission, cloudy)
        aerosol.table_path(SPECIES).unlink()
        with pytest.raises(FileNotFoundError, match="fetch_aerosol"):
            build_rt_model(cloudy)
    z = jnp.zeros(len(rt.p_art_bar))
    ins = {
        "vmr": dict.fromkeys(GASES, z),
        "vmr_h2": z,
        "vmr_he": z,
        "T_art": jnp.full(z.size, 800.0),
        "mmw_art": jnp.full(z.size, 2.33),
    }
    return rt, bare, ins


def test_power_law_table_gives_the_power_law_cloud(rt_ins):
    """A table that is a power law in wavelength and radius reproduces exojax's power-law cloud of the same opacity.

    kappa = X K0 (r / R0)^-1 (lambda / 3.5 um)^-SLOPE is the cloud [log10(X K0 R0 / r), SLOPE] at the cloud's 3.5 um
    reference, at a node and between nodes (ln kappa is linear in log10 r, so the lookup is exact there). It fails if
    the table's wavelength axis is read backwards, the radius lookup is off, or the mixing ratio is misapplied. The
    leave-one-out route carries the term too.
    """
    rt, _bare, ins = rt_ins
    assert constants.UM_PER_CM / constants.CLOUD_NUC0 == pytest.approx(3.5, rel=1e-4)
    assert rt.aerosol.name == SPECIES
    assert rt.aerosol.ln_sigma == 0.5
    for log10_x, log10_r in ((-6.0, -1.0), (-4.5, -1.37), (-7.2, -0.02)):
        got = np.asarray(rt.transmission_depth(aerosol=jnp.array([log10_x, log10_r]), **ins))
        c0 = log10_x + np.log10(K0 * R0_UM) - log10_r + SLOPE * np.log10(3.5 * constants.CLOUD_NUC0 / 1e4)
        want = np.asarray(rt.transmission_depth(cloud=jnp.array([c0, SLOPE]), **ins))
        assert np.ptp(want) > 1e-3 * want.mean()  # the slope shows: the comparison is not between two flat spectra
        np.testing.assert_allclose(got, want, rtol=1e-8, atol=0.0)  # measured 2e-9: band mean against band centre
    par = jnp.array([-6.0, -1.0])
    depth, rows = rt.transmission_depth_r(lnR0=0.0, wo_mols=["H2O"], aerosol=par, **ins)
    np.testing.assert_allclose(np.asarray(depth), np.asarray(rt.transmission_depth(aerosol=par, **ins)), rtol=1e-12)
    np.testing.assert_allclose(np.asarray(rows[0]), np.asarray(depth), rtol=1e-12)


def test_radius_outside_the_table_and_a_missing_table_are_refused(rt_ins):
    """Nothing is clamped: an out-of-table radius raises when eager and gives NaN under jit; no table, no term."""
    rt, bare, ins = rt_ins
    for log10_r in (NODES[0] - 0.01, NODES[-1] + 0.01):
        with pytest.raises(ValueError, match="outside"):
            rt.transmission_depth(aerosol=jnp.array([-6.0, log10_r]), **ins)
    # an eager derivative gets the same refusal, not a tracer conversion failure
    kappa = partial(_rt_opacity._aerosol_kappa, rt.aerosol)
    outside = jnp.asarray(NODES[-1] + 0.01)
    with pytest.raises(ValueError, match="outside"):
        jax.jvp(kappa, (outside,), (jnp.asarray(1.0),))
    with pytest.raises(ValueError, match="outside"):
        jax.grad(lambda r: kappa(r)[0])(outside)
    jitted = jax.jit(lambda par: rt.transmission_depth(aerosol=par, **ins))
    assert np.all(np.isnan(np.asarray(jitted(jnp.array([-6.0, NODES[-1] + 0.01])))))
    for log10_r in (NODES[0], NODES[-1]):  # both ends of the table are inside it
        assert np.all(np.isfinite(np.asarray(jitted(jnp.array([-6.0, log10_r])))))
    # The table is kappa ~ 1 / r, so d ln kappa / d log10 r = -ln 10 everywhere, the two ends included.
    slope = jax.vmap(jax.grad(lambda r: jnp.log(_rt_opacity._aerosol_kappa(rt.aerosol, r)[0])))
    np.testing.assert_allclose(slope(jnp.array([NODES[0], -1.0, NODES[-1]])), -np.log(10.0), rtol=1e-9)
    assert bare.aerosol is None
    with pytest.raises(ValueError, match="built without a condensate"):
        bare.transmission_depth(aerosol=jnp.array([-6.0, -1.0]), **ins)


@pytest.mark.parametrize("vector", [[1.0], [-6.0, -1.0, 9.0]])
@pytest.mark.parametrize("term", ["cloud", "aerosol"])
def test_a_cloud_or_aerosol_vector_of_the_wrong_length_is_refused(rt_ins, term, vector):
    """JAX clamps an index past the end, so a short vector would read its last entry twice and a long one drop one."""
    rt, _bare, ins = rt_ins
    with pytest.raises(ValueError, match=rf"{term} has shape \({len(vector)},\), expected \(2,\)"):
        rt.transmission_depth(**{term: jnp.asarray(vector)}, **ins)


@pytest.mark.parametrize("term", ["cloud", "aerosol"])
def test_a_tuple_of_traced_scalars_is_a_valid_cloud_or_aerosol_vector(rt_ins, term):
    """The length check reads a tuple of tracers' shape without converting it, so jit and grad work."""
    rt, _bare, ins = rt_ins
    a, b = (-6.0, -1.0) if term == "aerosol" else (-4.0, 0.0)
    flat = np.asarray(rt.transmission_depth(**{term: jnp.array([a, b])}, **ins))
    got = jax.jit(lambda x, y: rt.transmission_depth(**{term: (x, y)}, **ins))(a, b)
    np.testing.assert_allclose(np.asarray(got), flat, rtol=1e-12)
    jax.grad(lambda x: rt.transmission_depth(**{term: (x, b)}, **ins).sum())(a)


@pytest.mark.parametrize("ln_sigma", [0.0, -0.1, 0.51, float("nan"), float("inf")])
def test_fetch_refuses_a_width_outside_the_table_before_any_download(monkeypatch, ln_sigma):
    def no_download(*_a, **_k):
        raise AssertionError("the width must be checked before the network is touched")

    monkeypatch.setattr(fetch_aerosol, "_download", no_download)
    with pytest.raises(ValueError, match="ln_sigma="):
        fetch_aerosol.fetch([SPECIES], ln_sigma)
