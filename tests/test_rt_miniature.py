"""The RT builders and observables on miniature k-tables and CIA files, so they run with no data tree.

Each check is an identity of the physics or of the routes, not a value: the pRT comparisons on real tables are in
tests/test_e2e_rt_reference.py.
"""

from __future__ import annotations

import contextlib
import importlib.util

import numpy as np
import pytest

# Import order: vulcan_chem before exojax; find_spec, never importorskip("exojax").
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
from exojax.rt.planck import piBarr
from test_exomolop import _write

from vulcan_forward import _rt_geometry, _rt_opacity, constants, exojax_rt, exomolop, paths

NU0 = 2350.0  # 4.17-4.26 um: H2O and CO2 are the band's required absorbers
NB = 20
NLAYER = 30
ROUND_TOL = 1e-12
PROFILE = {
    "molecules": ["H2O", "CO2"],
    "nu_min": NU0,
    "nu_max": NU0 * np.exp((NB + 0.5) / 1000.0),
    "art_nlayer": NLAYER,
    "art_ptop_bar": 1.0e-5,
    "art_pbtm_bar": 10.0,
    "p_ref_bar": 1.0,
    "rp_cm": 7.1e9,
    "gs_cgs": 1.0e3,
    "rstar_cm": 7.0e10,
}
ZEROS = jnp.zeros(NLAYER)
HALF = jnp.full(NLAYER, 0.5)
T_ISO = jnp.full(NLAYER, 1000.0)
MMW = jnp.full(NLAYER, 2.33)


def _write_cia(path, nu_lo=500.0, nu_hi=5000.0):
    """A miniature HITRAN CIA file: three temperatures, a coefficient that grows with T."""
    nu = np.arange(nu_lo, nu_hi + 1.0, 1.0)
    label = path.name.split("_")[0]
    blocks = []
    for t in (200.0, 1000.0, 3000.0):
        head = f"{label:>20} {nu[0]:9.3f} {nu[-1]:9.3f} {nu.size:6d} {t:6.1f} 1.0E-45 -.999"
        blocks.append(head + "\n" + "\n".join(f"{n:10.4f} {1.0e-45 * t / 1000.0:10.3E}" for n in nu))
    path.write_text("\n".join(blocks) + "\n")


@contextlib.contextmanager
def miniature_root(data, molecules, nb, nu0):
    """Point the engine at a data root holding miniature tables on ``nb`` bands from ``nu0``, and both CIA files."""
    (data / "exomolop").mkdir()
    (data / "opacity_cache").mkdir()
    mp = pytest.MonkeyPatch()
    mp.delenv(paths.ENV_OPACITY_CACHE, raising=False)
    saved = paths._root_override
    paths.set_data_root(data)
    for m in molecules:
        _write(exomolop.table_path(m), nb=nb, nu0=nu0)
    _write_cia(paths.cia_h2h2_file())
    _write_cia(paths.cia_h2he_file())
    try:
        yield data
    finally:
        paths._root_override = saved
        mp.undo()


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    with miniature_root(tmp_path_factory.mktemp("mini_data"), PROFILE["molecules"], NB, NU0) as data:
        yield data


@pytest.fixture(scope="module")
def models(root):  # noqa: ARG001  # the data root must be in place
    rt = exojax_rt.build_rt_model(PROFILE)
    return rt, exojax_rt.build_emis_model(rt, PROFILE)


def _vmr(h2o=1.0e-3, co2=1.0e-4):
    return {"H2O": jnp.full(NLAYER, h2o), "CO2": jnp.full(NLAYER, co2)}


def test_build_reads_the_miniature_grid(models):
    rt, em = models
    assert rt.nu_grid.size == NB
    assert rt.nu_edges.size == NB + 1  # each band value is a mean between two of these
    assert np.all((rt.nu_edges[:-1] < rt.nu_grid) & (rt.nu_grid < rt.nu_edges[1:]))
    assert np.array_equal(em.nu_edges, rt.nu_edges)
    assert rt.molecules == PROFILE["molecules"]
    assert rt.p_art_bar.size == NLAYER
    np.testing.assert_allclose(rt.wl_um, 1.0e4 / rt.nu_grid)
    assert em.p_art_bar.size == NLAYER
    assert float(rt.art_ptop_bar) == PROFILE["art_ptop_bar"]


def test_each_opacity_source_deepens_the_transit(models):
    rt, _ = models
    bare = np.asarray(rt.transmission_depth(_vmr(0.0, 0.0), ZEROS, T_ISO, MMW, vmr_he=ZEROS))
    assert np.all(np.isfinite(bare))
    for vmr, h2, he, name in (
        (_vmr(1.0e-3, 0.0), ZEROS, ZEROS, "H2O"),
        (_vmr(0.0, 1.0e-3), ZEROS, ZEROS, "CO2"),
        (_vmr(0.0, 0.0), HALF, ZEROS, "H2-H2 CIA"),
        (_vmr(0.0, 0.0), HALF, HALF, "H2-He CIA"),
    ):
        got = np.asarray(rt.transmission_depth(vmr, h2, T_ISO, MMW, vmr_he=he))
        assert np.all(got > bare), name
    # H2-He adds to H2-H2 rather than replacing it
    h2_only = np.asarray(rt.transmission_depth(_vmr(0.0, 0.0), HALF, T_ISO, MMW, vmr_he=ZEROS))
    both = np.asarray(rt.transmission_depth(_vmr(0.0, 0.0), HALF, T_ISO, MMW, vmr_he=HALF))
    assert np.all(both > h2_only)


def _every_pair_of_ordinates(model, vmr, T, g_prof, rayleigh_xs=None):
    """The exact random overlap of the two gases: one ordinate per (H2O, CO2) pair, [nlayer, NG^2, nband], and weights.

    No k is sorted or re-binned, so exojax's own solvers on these ordinates are the reference for any mixing rule.
    """
    art, op = model.art, model.opacities
    pressure = jnp.asarray(art.pressure)
    a, b = (_rt_opacity._ckd_dt_one(art, op.ckd_pack, m, op.molmass, vmr[m], T, MMW, g_prof, pressure) for m in vmr)
    cont = _rt_opacity._ckd_continuum(
        art, op.ckd_pack, op.opacia, op.opacia_he, HALF, HALF, T, MMW, g_prof, None, rayleigh_xs
    )
    pairs = (a[:, :, None] + b[:, None]).reshape(NLAYER, -1, NB) + cont[:, None]
    gw = op.ckd_pack.gw
    return pairs, (gw[:, None] * gw[None]).reshape(-1)


@pytest.mark.usefixtures("root")
@pytest.mark.parametrize("integration", ["simpson", "trapezoid"])
def test_a_mixture_transits_as_its_exact_random_overlap(integration):
    """Two overlapping gases give the depth of every pair of their ordinates, to rounding, for both chord schemes."""
    model = exojax_rt.build_rt_model({**PROFILE, "rt_integration": integration}).transmission_depth.__self__
    T, vmr = jnp.linspace(700.0, 1600.0, NLAYER), _vmr(1.0e-4, 1.0e-4)
    r_btm, g_btm = _rt_geometry._anchor_to_grid_bottom(
        model.lnp_art, T, MMW, model.Rp_ref, model.g_ref, model.p_ref_bar
    )
    g_prof = _rt_geometry._gravity_profile_invsq(model.art, T, MMW, r_btm, g_btm)
    pairs, weights = _every_pair_of_ordinates(model, vmr, T, g_prof, model.rayleigh_xs)
    want = model.art.run_ckd(pairs, T, MMW, r_btm, g_btm, weights) * (r_btm / model.rstar_cm) ** 2
    got = model.transmission_depth(vmr, HALF, T, MMW, vmr_he=HALF)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=ROUND_TOL)


def test_a_mixture_emits_close_to_its_exact_random_overlap(models):
    """Emission mixes the k-tables, so it is close to the exact mixture, not equal: 3.2e-4 here."""
    model = models[1].emission_flux.__self__
    T, vmr = jnp.linspace(700.0, 1600.0, NLAYER), _vmr(1.0e-4, 1.0e-4)
    pairs, weights = _every_pair_of_ordinates(model, vmr, T, model._g_layers(T, MMW, 0.0))
    source = _rt_geometry._boundary_temperature(T)
    want = np.asarray(exojax_rt._run_emis_ckd_linsap(model.art, pairs, source, model.nu_grid, weights))
    got = np.asarray(model.emission_flux(vmr, HALF, T, MMW, vmr_he=HALF))
    assert np.abs(got / want - 1.0).max() < 1.0e-3


def test_a_missing_he_profile_is_refused_not_dropped(models):
    rt, _ = models
    with pytest.raises(ValueError, match="vmr_he"):
        rt.transmission_depth(_vmr(), HALF, T_ISO, MMW)


def test_cia_matches_exojax_and_differentiates_at_zero_he(models):
    """The linear-space CIA equals exojax's log-space formula, and stays differentiable where He is exactly 0."""
    rt, _ = models
    model = rt.transmission_depth.__self__  # the bound model holds the ART grid and the CIA tables
    art, op = model.art, model.opacities
    g = jnp.full((NLAYER, 1), PROFILE["gs_cgs"])
    T = jnp.linspace(500.0, 2000.0, NLAYER)
    he = jnp.linspace(0.05, 0.2, NLAYER)
    want = sum(
        art.opacity_profile_cia(o.logacia_matrix(T), T, HALF, v, MMW[:, None], g)
        for o, v in ((op.opacia, HALF), (op.opacia_he, he))
    )
    got = _rt_opacity._ckd_continuum(art, op.ckd_pack, op.opacia, op.opacia_he, HALF, he, T, MMW, g, None, None)
    # 1e-6, not ROUND_TOL: exojax uses the CODATA 2014 k_B and m_u, the engine CODATA 2018 (3.6e-7 apart in dtau)
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1.0e-6)

    def depth(he_, T_):
        return jnp.sum(rt.transmission_depth(_vmr(), HALF, T_, MMW, vmr_he=he_))

    d_he, d_T = jax.grad(depth, argnums=(0, 1))(ZEROS, T_ISO)
    assert np.all(np.isfinite(np.asarray(d_T)))
    assert np.all(np.isfinite(np.asarray(d_he)))
    assert float(jnp.sum(d_he)) > 0.0  # adding He deepens the transit


def test_leave_one_out_rows_are_the_zeroed_solves_bit_for_bit(models):
    rt, _ = models
    vmr = _vmr()
    full, wo = rt.transmission_depth_r(vmr, HALF, T_ISO, MMW, 0.0, vmr_he=HALF, wo_mols=PROFILE["molecules"])
    assert np.array_equal(
        np.asarray(full), np.asarray(rt.transmission_depth_r(vmr, HALF, T_ISO, MMW, 0.0, vmr_he=HALF))
    )
    for i, m in enumerate(PROFILE["molecules"]):
        zeroed = {**vmr, m: jnp.zeros(NLAYER)}
        want = np.asarray(rt.transmission_depth_r(zeroed, HALF, T_ISO, MMW, 0.0, vmr_he=HALF))
        assert np.array_equal(np.asarray(wo[i]), want), m


def test_jit_takes_the_tables_as_an_argument_and_matches_bit_for_bit(models):
    """Baked in as constants, the survey's tables made an executable too large for JAX's persistent cache."""
    rt, _ = models

    def depth(h2o):
        return rt.transmission_depth(_vmr(h2o), HALF, T_ISO, MMW, vmr_he=HALF)

    lifted, h2o = rt.jit(depth), jnp.asarray(1.0e-3)
    assert np.array_equal(np.asarray(lifted(h2o)), np.asarray(jax.jit(depth)(h2o)))
    assert np.array_equal(np.asarray(lifted(h2o=h2o)), np.asarray(lifted(h2o)))  # keywords pass through, as in jax.jit
    tables = {np.shape(v) for v in lifted.args[0].values()}
    consts = lifted.func.trace(*lifted.args, h2o).jaxpr.consts
    assert not [np.shape(c) for c in consts if np.shape(c) in tables]


def test_lnr0_and_lnm_are_the_model_rebuilt_at_that_radius_and_mass(models):
    """lnR0 is a radius change at fixed mass, and lnM a mass change: the same as quoting the planet there."""
    rt, _ = models
    h, m = 1.0e-2, 0.1
    moved = {
        **PROFILE,
        "rp_cm": PROFILE["rp_cm"] * np.exp(h),
        "gs_cgs": PROFILE["gs_cgs"] * np.exp(m - 2.0 * h),
    }
    want = np.asarray(exojax_rt.build_rt_model(moved).transmission_depth(_vmr(), HALF, T_ISO, MMW, vmr_he=HALF))
    got = np.asarray(rt.transmission_depth_r(_vmr(), HALF, T_ISO, MMW, h, vmr_he=HALF, lnM=m))
    np.testing.assert_allclose(got, want, rtol=ROUND_TOL, atol=0.0)


def test_a_deck_and_a_cloud_only_deepen_and_an_opaque_deck_sets_the_depth(models):
    rt, _ = models
    clear = np.asarray(rt.transmission_depth_r(_vmr(), HALF, T_ISO, MMW, 0.0, vmr_he=HALF))
    cloud = np.asarray(
        rt.transmission_depth_r(_vmr(), HALF, T_ISO, MMW, 0.0, vmr_he=HALF, cloud=jnp.asarray([-1.0, 0.0]))
    )
    high = np.asarray(rt.transmission_depth_r(_vmr(), HALF, T_ISO, MMW, 0.0, vmr_he=HALF, deck=-4.0))
    low = np.asarray(rt.transmission_depth_r(_vmr(), HALF, T_ISO, MMW, 0.0, vmr_he=HALF, deck=-1.0))
    assert np.all(cloud > clear)
    assert np.all(low >= clear)
    assert np.all(high > low)
    # a deck this high hides the molecular bands: the spectrum goes flat
    assert np.ptp(high) < np.ptp(clear)


def test_an_isothermal_column_radiates_pi_planck_whatever_its_opacity(models):
    """The source equals the sink everywhere, so k cancels; a unit, weight or boundary slip breaks this at once."""
    _, em = models
    want = np.asarray(piBarr(jnp.asarray([1000.0]), jnp.asarray(em.nu_grid)))[0]
    for vmr in (_vmr(1.0e-2, 1.0e-2), _vmr(1.0e-5, 0.0)):
        f = np.asarray(em.emission_flux(vmr, HALF, T_ISO, MMW, vmr_he=HALF))
        np.testing.assert_allclose(f, want, rtol=1.0e-11, atol=0.0)


def test_emission_routes_agree_and_opacity_sets_the_bottom_optical_depth(models):
    _, em = models
    vmr = _vmr()
    T = jnp.linspace(800.0, 1800.0, NLAYER)
    mols = PROFILE["molecules"]
    f, tau, f_wo, tau_wo = em.emission_flux_tau(vmr, HALF, T, MMW, vmr_he=HALF, wo_mols=mols)
    assert np.array_equal(np.asarray(f), np.asarray(em.emission_flux(vmr, HALF, T, MMW, vmr_he=HALF)))
    assert np.array_equal(np.asarray(tau), np.asarray(em.tau_bottom(vmr, HALF, T, MMW, HALF)))
    for i, m in enumerate(mols):
        zeroed = {**vmr, m: jnp.zeros(NLAYER)}
        assert np.array_equal(np.asarray(f_wo[i]), np.asarray(em.emission_flux(zeroed, HALF, T, MMW, vmr_he=HALF))), m
        assert np.all(np.asarray(tau_wo[i]) < np.asarray(tau)), m
    thick = em.tau_bottom(_vmr(1.0e-1, 1.0e-1), HALF, T, MMW, HALF)
    assert np.all(np.asarray(thick) > np.asarray(tau))
    with pytest.raises(ValueError, match="vmr_he"):
        em.tau_bottom(vmr, HALF, T, MMW)


def test_the_eclipse_flux_at_fixed_mass_is_the_model_rebuilt_there(models):
    rt, em = models
    h = 1.0e-2
    moved = {**PROFILE, "rp_cm": PROFILE["rp_cm"] * np.exp(h), "gs_cgs": PROFILE["gs_cgs"] * np.exp(-2.0 * h)}
    em_h = exojax_rt.build_emis_model(exojax_rt.build_rt_model(moved), moved)
    T = jnp.linspace(800.0, 1800.0, NLAYER)
    got = (*em.eclipse_flux_tau(_vmr(), HALF, T, MMW, vmr_he=HALF, lnR0=h), em.emission_radius(T, MMW, lnR0=h))
    want = (*em_h.eclipse_flux_tau(_vmr(), HALF, T, MMW, vmr_he=HALF), em_h.emission_radius(T, MMW))
    for a, b in zip(got, want, strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=ROUND_TOL, atol=0.0)
    # an eclipse is the flux times the photosphere's area, so a thicker column raises it on an isothermal profile
    assert rt.nu_grid.size == np.asarray(got[0]).size
    thin, _ = em.eclipse_flux_tau(_vmr(1.0e-5, 0.0), HALF, T_ISO, MMW, vmr_he=HALF)
    thick, _ = em.eclipse_flux_tau(_vmr(1.0e-2, 1.0e-2), HALF, T_ISO, MMW, vmr_he=HALF)
    assert np.all(np.asarray(thick) > np.asarray(thin))


def test_the_eclipse_photosphere_accounts_for_the_whole_eclipse_flux(models):
    """Every ordinate's term adds up to its band's eclipse flux, a thicker column emits from higher up, and an opaque
    deck caps the photosphere at the deck.
    """
    _, em = models
    T = jnp.linspace(800.0, 1800.0, NLAYER)
    thin, thick = _vmr(1.0e-5, 0.0), _vmr(1.0e-2, 1.0e-2)
    p_thin, terms = em.eclipse_photosphere(thin, HALF, T, MMW, vmr_he=HALF)
    flux, _ = em.eclipse_flux_tau(thin, HALF, T, MMW, vmr_he=HALF)
    np.testing.assert_allclose(np.asarray(terms).sum(axis=0), np.asarray(flux), rtol=ROUND_TOL, atol=0.0)
    assert np.all(np.asarray(terms) > 0.0)
    p_thick, _ = em.eclipse_photosphere(thick, HALF, T, MMW, vmr_he=HALF)
    assert np.all(np.asarray(p_thick) <= np.asarray(p_thin))
    assert np.any(np.asarray(p_thick) < np.asarray(p_thin))
    p_deck, _ = em.eclipse_photosphere(thin, HALF, T, MMW, vmr_he=HALF, deck=-2.0)
    # tau reaches 2/3 inside the deck's first layer, so within one layer of the deck pressure
    assert np.all(np.asarray(p_deck) <= 1.1e-2)
    assert np.all(np.asarray(p_deck) < np.asarray(p_thin).max())


@pytest.mark.usefixtures("root")
@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"art_ptop_bar": 1.0, "art_pbtm_bar": 0.1}, "need 0 < top < bottom"),
        ({"art_pbtm_bar": 3.0e2}, "deeper than the k-tables' highest pressure"),
        ({"p_ref_bar": 100.0}, "p_ref_bar"),
        ({"not_a_key": 1}, "not_a_key"),
        # Either band reads the same miniature tables, so only the band check can refuse it.
        ({"nu_max": 1.2e4}, "supported band"),
        ({"nu_min": 600.0}, "supported band"),
        # the band needs CO2, and no key leaves it out
        ({"molecules": ["H2O"]}, r"needs core absorbers.*CO2 \(absorbs at 4.1-4.6 um\)"),
        ({"molecules": ["H2O"], "omit_core_molecules": ["CO2"]}, "omit_core_molecules"),
        ({"gs_cgs": 0.0}, "finite and positive"),
        ({"gs_cgs": -1.0e3}, "finite and positive"),
        ({"rp_cm": float("nan")}, "finite and positive"),
        ({"rstar_cm": -7.0e10}, "finite and positive"),
        # one layer builds and gives a NaN spectrum; a fraction or a bool would be truncated without a word
        ({"art_nlayer": 1}, "art_nlayer=1:"),
        ({"art_nlayer": 2.5}, "art_nlayer=2.5:"),
        ({"art_nlayer": True}, "art_nlayer=True:"),
        ({"art_nlayer": 0}, "art_nlayer=0:"),
        # the string 'False' is truthy, so it would turn Rayleigh on
        ({"use_rayleigh": "False"}, "use_rayleigh='False'"),
    ],
)
def test_build_refuses_a_bad_profile(over, match):
    with pytest.raises(ValueError, match=match):
        exojax_rt.build_rt_model({**PROFILE, **over})


@pytest.mark.usefixtures("root")
def test_an_unset_top_pressure_reads_as_absent_in_both_builders():
    """``art_ptop_bar: None`` is the default top, as the chemistry reads it from the same profile."""
    profile = {**PROFILE, "art_ptop_bar": None}
    rt = exojax_rt.build_rt_model(profile)
    assert rt.art_ptop_bar == constants.ART_PTOP_BAR
    assert exojax_rt.build_emis_model(rt, profile).art_ptop_bar == constants.ART_PTOP_BAR


@pytest.mark.parametrize("key", ["rp_cm", "gs_cgs", "rstar_cm", "p_ref_bar", "art_pbtm_bar", "molecules", "nu_min"])
def test_build_refuses_a_missing_setting_that_has_no_default(key):
    """The planet, the reference pressure and the column bottom belong to the caller's case: none is filled in.

    A key set to None is as missing as an absent one, and is named the same way.
    """
    with pytest.raises(ValueError, match=rf"profile is missing \['{key}'\], which have no default"):
        exojax_rt.build_rt_model({k: v for k, v in PROFILE.items() if k != key})
    with pytest.raises(ValueError, match=rf"profile is missing \['{key}'\], which have no default"):
        exojax_rt.build_rt_model({**PROFILE, key: None})


@pytest.mark.parametrize(
    "over",
    [
        {"art_pbtm_bar": 5.0},
        {"molecules": ["H2O"]},
        {"nu_min": NU0 * 1.001},
        {"gs_cgs": 2.0e3},
        {"art_nlayer": NLAYER + 1},
    ],
)
def test_emission_refuses_a_profile_that_names_another_column(models, over):
    """Emission shares the transmission model's column, so a key that names another one is refused, not ignored."""
    rt, _ = models
    with pytest.raises(ValueError, match="disagrees with the transmission model"):
        exojax_rt.build_emis_model(rt, {**PROFILE, **over})


@pytest.mark.usefixtures("root")
def test_rayleigh_is_on_unless_the_profile_turns_it_off(models):
    """H2 and He alone: the default build carries Rayleigh, and it deepens every band."""
    rt, _ = models

    def depth(model):
        return np.asarray(model.transmission_depth(_vmr(0.0, 0.0), HALF, T_ISO, MMW, vmr_he=HALF))

    on = depth(exojax_rt.build_rt_model({**PROFILE, "use_rayleigh": True}))
    off = depth(exojax_rt.build_rt_model({**PROFILE, "use_rayleigh": False}))
    assert np.array_equal(depth(rt), on)
    assert np.all(on > off)


@pytest.mark.parametrize(
    ("what", "value", "match"),
    [
        ("T", 199.0, "opacity window"),
        ("T", 3001.0, "opacity window"),
        ("T", np.nan, "opacity window"),
        ("mmw", 0.5, "mean molecular weight"),
        ("mmw", -2.33, "mean molecular weight"),
        ("mmw", np.inf, "mean molecular weight"),
        ("h2o", -1.0e-3, "H2O mixing ratio"),
        ("h2o", 1.5, "H2O mixing ratio"),
        ("h2", np.nan, "H2 mixing ratio"),
        ("he", 1.1, "He mixing ratio"),
    ],
)
def test_a_column_the_model_does_not_cover_is_refused(models, what, value, match):
    """One bad layer: an error naming the quantity when eager, a NaN spectrum under jit, and no clamp either way.

    Outside 200-3000 K the k-table and CIA interpolations would clamp; a mean molecular weight below atomic hydrogen
    or a mixing ratio outside [0, 1] is not a gas.
    """
    import jax

    rt, em = models
    good = {"T": T_ISO, "mmw": MMW, "h2o": _vmr()["H2O"], "h2": HALF, "he": HALF}

    def depth(c):
        return rt.transmission_depth({**_vmr(), "H2O": c["h2o"]}, c["h2"], c["T"], c["mmw"], vmr_he=c["he"])

    def flux(c):
        return em.emission_flux({**_vmr(), "H2O": c["h2o"]}, c["h2"], c["T"], c["mmw"], vmr_he=c["he"])

    bad = {**good, what: good[what].at[3].set(value)}
    for observable in (depth, flux):
        with pytest.raises(ValueError, match=match):
            observable(bad)
        # an eager jvp: the test is concrete while the values carry tangents, and the refusal is still this one
        with pytest.raises(ValueError, match=match):
            jax.jvp(lambda s, obs=observable: obs({k: v * s for k, v in bad.items()}), (1.0,), (1.0,))
        jitted = jax.jit(observable)
        assert np.all(np.isnan(np.asarray(jitted(bad))))
        assert np.all(np.isfinite(np.asarray(jitted(good))))


@pytest.mark.parametrize(
    ("end", "t_end", "t_next"),
    [(0, 200.0, 1000.0), (0, 300.0, 900.0), (-1, 200.0, 1000.0)],
    ids=["top", "zero", "deep"],
)
def test_an_end_layer_pair_that_extrapolates_to_a_non_positive_source_is_refused(models, end, t_end, t_next):
    """T = [200, 1000] K at the top extrapolates to -200 K, a negative source and a negative finite flux."""
    _, em = models
    step = 1 if end == 0 else -1
    T = T_ISO.at[end].set(t_end).at[end + step].set(t_next)

    def flux(t):
        return em.emission_flux(_vmr(), HALF, t, MMW, vmr_he=HALF)

    with pytest.raises(ValueError, match="source temperature at a layer boundary"):
        flux(T)
    with pytest.raises(ValueError, match="source temperature at a layer boundary"):
        jax.jvp(flux, (T,), (jnp.ones_like(T),))
    assert np.all(np.isnan(np.asarray(jax.jit(flux)(T))))
    assert np.all(np.isfinite(np.asarray(jax.jit(flux)(T_ISO))))


def test_a_column_at_either_edge_of_the_temperature_window_is_modelled(models):
    """The window is closed: a layer at 200 K or at 3000 K, the edges of the opacity data, gives a finite spectrum."""
    rt, em = models
    for edge in (constants.T_OPA_MIN_K, constants.T_OPA_MAX_K):
        T = T_ISO.at[3].set(edge)
        assert np.all(np.isfinite(np.asarray(rt.transmission_depth(_vmr(), HALF, T, MMW, vmr_he=HALF))))
        assert np.all(np.isfinite(np.asarray(em.emission_flux(_vmr(), HALF, T, MMW, vmr_he=HALF))))


def test_build_refuses_a_band_past_a_cia_table_and_a_missing_he_table(root):
    he = paths.cia_h2he_file()
    saved = he.read_text()
    try:
        _write_cia(he, nu_lo=2500.0, nu_hi=5000.0)
        with pytest.raises(ValueError, match="H2-He CIA table covers"):
            exojax_rt.build_rt_model(PROFILE)
        he.unlink()
        with pytest.raises(FileNotFoundError, match="H2-He CIA table missing"):
            exojax_rt.build_rt_model(PROFILE)
    finally:
        he.write_text(saved)
    assert root.is_dir()


@pytest.mark.parametrize("absent", ["cia_h2h2_file", "cia_h2he_file"])
def test_an_absent_cia_table_is_refused_with_its_url(tmp_path, absent):
    """An absent table would be downloaded by exojax, behind a downloader that swallows failures."""
    with miniature_root(tmp_path, PROFILE["molecules"], NB, NU0):
        getattr(paths, absent)().unlink()
        with pytest.raises(FileNotFoundError, match=r"hitran\.org/data/CIA/main/H2-H[2e]_2011\.cia"):
            exojax_rt.build_rt_model(PROFILE)
