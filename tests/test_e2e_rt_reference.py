"""End-to-end RT reference tests against committed petitRADTRANS spectra.

Eleven cases, through ``build_rt_model`` and ``build_emis_model``, compared per band against pRT 3.4.0 reading the
same k-table files. At 1-5 um: three lines-only, and three with the continuum on (CIA in transmission and emission, CIA
and Rayleigh in transmission), where both codes also read the same HITRAN CIA tables. At 5-12 um: H2O lines-only and
CIA in both observables, and the WASP-39b column with the survey's absorbers. Each fixture in tests/data/ records
in its ``meta`` the pRT version, opacity files, case constants, the generating pRT script, the achieved agreement and
the tolerances asserted here (3x achieved). petitRADTRANS is never a test dependency.

Skips without exojax, h5py, the data root or the k-tables of the five required absorbers, never by
``pytest.importorskip("exojax")`` at module scope. The two multi-species cases are in the full tier,
``VULCAN_FORWARD_RUN_FULL=1``.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

if importlib.util.find_spec("exojax") is None:
    pytest.skip("exojax not installed (light-CI environment)", allow_module_level=True)
if importlib.util.find_spec("h5py") is None:
    pytest.skip("h5py not installed", allow_module_level=True)

# Import order: vulcan_chem before exojax; find_spec, never importorskip("exojax").
if importlib.util.find_spec("vulcan3") is not None:
    from vulcan_forward import vulcan_chem  # noqa: F401  # vulcan_chem first: the import order is the contract
else:
    import jax as _jax

    _jax.config.update("jax_enable_x64", True)

from vulcan_forward import paths

try:
    paths.data_root()
except RuntimeError:
    pytest.skip("VULCAN_FORWARD_DATA not configured", allow_module_level=True)

from vulcan_forward import exomolop

# The pRT references hold H2O alone. Each case lists the other required absorbers of its band too, with a zero mixing
# ratio: the build refuses a band without them.
REQUIRED = ["H2O", "CO2", "CO", "CH4", "NH3"]
_ABSENT = [m for m in REQUIRED if not exomolop.table_path(m).exists()]
if _ABSENT:
    pytest.skip(
        f"ExoMolOP k-tables absent for {_ABSENT}; fetch with python -m vulcan_forward.fetch_exomolop "
        f"--molecules {','.join(_ABSENT)}",
        allow_module_level=True,
    )

import jax
import jax.numpy as jnp

from exojax.rt.planck import piBarr

from vulcan_forward import _rt_geometry, constants, exojax_rt

DATA = Path(__file__).parent / "data"
RSTAR_W39 = 0.932 * 6.957e10
# The emission cases' profile. pRT ran constant g = 1e3; a huge rp keeps the hydrostatic g-variation over the column
# below 1e-4 relative (meta records it).
EMIS_PROF = {
    "molecules": REQUIRED,
    "nu_min": 1.0e4 / 5.0,
    "nu_max": 1.0e4 / 3.0,
    "art_nlayer": 80,
    "art_ptop_bar": 1.0e-6,
    "art_pbtm_bar": 1.0e2,
    "p_ref_bar": 1.0e-3,
    "rp_cm": 100 * 7.1492e9,
    "gs_cgs": 1.0e3,
    "rstar_cm": RSTAR_W39,
}
ROUND_TOL = 1e-12  # float64 rounding bar
# Eclipse flux against the grey closed form: _photosphere_lnp interpolates ln P linearly in tau between layer boundaries
# (80 layers); the worst of the three cases measures 1.6e-4, a deterministic discretization error.
ECLIPSE_RTOL = 2e-4


def _h2o_only(h2o):
    """Return the mixing ratios of ``REQUIRED``: ``h2o`` for H2O and zero for the others."""
    return {m: h2o if m == "H2O" else jnp.zeros_like(h2o) for m in REQUIRED}


def _load(name):
    z = np.load(DATA / name)
    meta = json.loads(bytes(np.asarray(z["meta"])))
    return z, meta


def _assert_stats(r, meta, label):
    m = float(np.mean(r))
    rms = float(np.std(r / m - 1.0) * 100.0)
    mx = float(np.max(np.abs(r / m - 1.0)) * 100.0)
    off = float(np.max(np.abs(r - 1.0)) * 100.0)
    tol = meta["tol"]
    msg = (
        f"{label}: mean_ratio {m:.6f} rms {rms:.4f}% max {mx:.4f}% "
        f"(tol: mean 1+/-{tol['mean_ratio_abs']:.2e}, "
        f"rms {tol['rms_pct']:.4f}%, max {tol['max_dev_pct']:.4f}%); max|r-1| {off:.4f}% "
        f"(tol {tol['max_abs_dev_from_unity_pct']:.4f}%). "
        "A tolerance breach means the RT physics moved relative to the "
        "petitRADTRANS verification; if the change is intended, "
        "regenerate the fixture (meta carries the recipe) and say so in "
        "the commit."
    )
    print("\n  " + msg)
    assert abs(m - meta["stats"]["mean_ratio"]) <= tol["mean_ratio_abs"], msg
    assert rms <= tol["rms_pct"], msg
    assert mx <= tol["max_dev_pct"], msg
    assert off <= tol["max_abs_dev_from_unity_pct"], msg


def test_the_profile_pressure_bounds_reach_the_grid():
    """``art_ptop_bar`` reaches the grid through the profile, and a bottom deeper than the k-tables reach is refused.

    The deep clamp would be under-broadened.
    """
    base = {
        "molecules": REQUIRED,
        "nu_min": 2000.0,
        "nu_max": 10000.0,
        "art_nlayer": 20,
        "art_pbtm_bar": 1.0e2,
        "p_ref_bar": 10.0,
        "rp_cm": 7.1492e9,
        "gs_cgs": 1.0e3,
        "rstar_cm": RSTAR_W39,
    }
    a = exojax_rt.build_rt_model({**base, "art_ptop_bar": 1.0e-6})
    b = exojax_rt.build_rt_model({**base, "art_ptop_bar": 1.0e-8})
    assert float(a.art_ptop_bar) == 1.0e-6
    assert float(b.art_ptop_bar) == 1.0e-8
    assert float(np.min(a.p_art_bar)) > float(np.min(b.p_art_bar))
    with pytest.raises(ValueError, match="deeper than the k-tables' highest pressure"):
        exojax_rt.build_rt_model({**base, "art_ptop_bar": 1.0e-6, "art_pbtm_bar": 3.0e2})


def test_transmission_isothermal_h2o_matches_prt():
    z, meta = _load("prt_ref_isothermal_h2o_trans.npz")
    nlay = 100
    trt = exojax_rt.build_rt_model(
        {
            "molecules": REQUIRED,
            "nu_min": 2000.0,
            "nu_max": 10000.0,
            "art_nlayer": nlay,
            "art_ptop_bar": 1.0e-6,
            "art_pbtm_bar": 1.0e2,
            "p_ref_bar": 10.0,
            "rp_cm": 7.1492e9,
            "gs_cgs": 1.0e3,
            "rstar_cm": RSTAR_W39,
        }
    )
    zeros = jnp.zeros(nlay)
    depth = np.asarray(
        trt.transmission_depth(
            _h2o_only(jnp.full(nlay, 1.0e-3)), zeros, jnp.full(nlay, 1000.0), jnp.full(nlay, 2.33), vmr_he=zeros
        )
    )
    o = np.argsort(trt.wl_um)
    wl, radius = trt.wl_um[o], np.sqrt(depth[o]) * RSTAR_W39
    m = (wl > 1.01) & (wl < 4.95)
    r = radius[m] / np.interp(wl[m], z["wl_um"], z["prt_radius_cm"])
    _assert_stats(r, meta, "isothermal H2O radius vs pRT")


FULL = pytest.mark.skipif(
    os.environ.get("VULCAN_FORWARD_RUN_FULL") != "1",
    reason="multi-species case, full tier: set VULCAN_FORWARD_RUN_FULL=1",
)


@FULL
def test_transmission_w39b_8species_matches_prt():
    z, meta = _load("prt_ref_w39b_8species_trans.npz")
    mols = ["H2O", "CH4", "CO", "CO2", "H2S", "SH", "SO", "SO2"]
    rt_mols = [*mols, "NH3"]  # the band's fifth required absorber; the fixture's column holds none
    missing = [m for m in rt_mols if not exomolop.table_path(m).exists()]
    if missing:
        pytest.skip(
            "ExoMolOP tables absent for "
            f"{missing}; python -m vulcan_forward.fetch_exomolop "
            f"--molecules {','.join(missing)}"
        )
    cols = ["P_dyn", "T", "z", "mu", "H2", "H2O", "CH4", "CO", "CO2", "H2S", "S", "S2", "SH", "SO", "SO2"]
    raw = np.genfromtxt(DATA / "wasp39b_10Xsolar_evening_vulcan.txt", skip_header=2)
    c = {k: raw[:, i] for i, k in enumerate(cols)}
    ps = c["P_dyn"] / 1e6
    order = np.argsort(ps)
    ps = ps[order]

    def regrid(ys, pd, log=True):
        if log:
            return 10.0 ** np.interp(np.log10(pd), np.log10(ps), np.log10(np.maximum(ys[order], 1e-300)))
        return np.interp(np.log10(pd), np.log10(ps), ys[order])

    nlay = 80
    trt = exojax_rt.build_rt_model(
        {
            "molecules": rt_mols,
            "nu_min": 1.0e4 / 5.0,
            "nu_max": 1.0e4 / 3.0,
            "art_nlayer": nlay,
            "art_ptop_bar": 1.0e-8,
            # The pRT side ran to 50 bar, where this profile reaches 3507 K, past the k-tables' 3400 K and the engine's
            # opacity window. The layers below 20 bar are opaque in transit: the statistics are those of the 50 bar
            # run to the fourth digit.
            "art_pbtm_bar": 20.0,
            "p_ref_bar": 0.8995,
            "rp_cm": 9.1438268e9,
            "gs_cgs": 426.0,
            "rstar_cm": RSTAR_W39,
        }
    )
    p = trt.p_art_bar
    zeros = jnp.zeros(nlay)
    depth = np.asarray(
        trt.transmission_depth(
            {**{m: jnp.asarray(regrid(c[m], p)) for m in mols}, "NH3": zeros},
            zeros,
            jnp.asarray(regrid(c["T"], p, log=False)),
            jnp.asarray(regrid(c["mu"], p, log=False)),
            vmr_he=zeros,
        )
    )
    o = np.argsort(trt.wl_um)
    wl, dep = trt.wl_um[o], depth[o] * 1e6
    m = (wl > 3.0 * 1.005) & (wl < 5.0 * 0.995)
    r = dep[m] / np.interp(wl[m], z["wl_um"], z["prt_depth_ppm"])
    _assert_stats(r, meta, "Tsai W39b 8-species depth vs pRT")


def test_emission_isothermal_atmosphere_radiates_pi_planck():
    """An isothermal pure-absorption column emits pi*B(T) at every wavenumber, whatever its opacity.

    The source equals the sink everywhere, so k cancels; no reference code is involved. Through the full public path
    with real H2O k-tables: max |ratio-1| = 6.7e-16 at VMR 1e-3 and 1e-5 alike. A g-weight normalization error, a flux
    unit slip or a wrong boundary temperature each break this by orders of magnitude.
    """
    prof = EMIS_PROF
    nlay = prof["art_nlayer"]
    trt = exojax_rt.build_rt_model(prof)
    emod = exojax_rt.build_emis_model(trt, prof)
    T = 1500.0
    zeros = jnp.zeros(nlay)
    want = np.asarray(piBarr(jnp.asarray([T]), jnp.asarray(emod.nu_grid)))[0]
    flux = {
        vmr: np.asarray(
            emod.emission_flux(
                _h2o_only(jnp.full(nlay, vmr)), zeros, jnp.full(nlay, T), jnp.full(nlay, 2.33), vmr_he=zeros
            )
        )
        for vmr in (1.0e-3, 1.0e-5)
    }
    for vmr, f in flux.items():
        dev = np.max(np.abs(f / want - 1.0))
        assert dev < ROUND_TOL, (
            f"isothermal column at VMR {vmr:.0e} deviates from pi*B(T) by "
            f"{dev:.3e}; the emission path has a normalization, unit, or "
            "boundary-source error"
        )
    assert np.max(np.abs(flux[1.0e-3] / flux[1.0e-5] - 1.0)) < ROUND_TOL, (
        "isothermal flux depends on opacity; k must cancel exactly"
    )


def test_wo_batch_is_bit_identical_to_separate_solves():
    """The leave-one-out batch reproduces separate single solves bitwise.

    The full spectrum is the plain call's, and every wo row is a from-scratch solve with that molecule's VMR zeroed. It
    also pins the two fold implementations together: the batch's full spectrum comes from the leave-one-out Python-loop
    prefix, a single solve from ckd.fold's scan, so five molecules make the scan take several steps. Covered:
    transmission full and rows, lnR0 at fixed mass for both observables, emission flux and tau full and rows, and the
    unknown-molecule refusal.
    """
    mols = REQUIRED
    prof = {**EMIS_PROF, "art_nlayer": 40, "rp_cm": 7.1492e9}
    nlay = prof["art_nlayer"]
    trt = exojax_rt.build_rt_model(prof)
    emod = exojax_rt.build_emis_model(trt, prof)
    zeros = jnp.zeros(nlay)
    T = jnp.linspace(900.0, 2200.0, nlay)
    mmw = jnp.full(nlay, 2.33)
    abundance = {"H2O": 1.0e-3, "CO2": 3.0e-4, "CO": 5.0e-4, "CH4": 1.0e-5, "NH3": 2.0e-5}
    vmr = {m: jnp.full(nlay, abundance[m]) for m in mols}

    def wo_vmr(m):
        return {**vmr, m: jnp.zeros_like(vmr[m])}

    d_full, d_wo = trt.transmission_depth_r(vmr, zeros, T, mmw, 0.0, vmr_he=zeros, wo_mols=mols)
    assert np.array_equal(
        np.asarray(d_full), np.asarray(trt.transmission_depth_r(vmr, zeros, T, mmw, 0.0, vmr_he=zeros))
    )
    assert np.array_equal(np.asarray(d_full), np.asarray(trt.transmission_depth(vmr, zeros, T, mmw, vmr_he=zeros)))
    for i, m in enumerate(mols):
        assert np.array_equal(
            np.asarray(d_wo[i]), np.asarray(trt.transmission_depth_r(wo_vmr(m), zeros, T, mmw, 0.0, vmr_he=zeros))
        ), m
    # lnR0 is a radius change at fixed planet mass: the depth of a model quoted at rp_cm e^h with gravity
    # gs_cgs e^(-2h). A fixed-g scaling misses this by the scale-height change, ~2h of the annulus.
    h = 1.0e-2
    d_h = np.asarray(trt.transmission_depth_r(vmr, zeros, T, mmw, h, vmr_he=zeros))
    trt_h = exojax_rt.build_rt_model(
        {**prof, "rp_cm": prof["rp_cm"] * np.exp(h), "gs_cgs": prof["gs_cgs"] * np.exp(-2.0 * h)}
    )
    np.testing.assert_allclose(
        d_h, np.asarray(trt_h.transmission_depth(vmr, zeros, T, mmw, vmr_he=zeros)), rtol=ROUND_TOL, atol=0.0
    )
    # lnM is a mass change at the scaled radius: the depth of a model quoted at rp_cm e^h with gravity
    # gs_cgs e^(m - 2h); lnM = 0 is the lnR0 path bit for bit.
    m = 0.1
    d_hm = np.asarray(trt.transmission_depth_r(vmr, zeros, T, mmw, h, vmr_he=zeros, lnM=m))
    trt_hm = exojax_rt.build_rt_model(
        {**prof, "rp_cm": prof["rp_cm"] * np.exp(h), "gs_cgs": prof["gs_cgs"] * np.exp(m - 2.0 * h)}
    )
    np.testing.assert_allclose(
        d_hm, np.asarray(trt_hm.transmission_depth(vmr, zeros, T, mmw, vmr_he=zeros)), rtol=ROUND_TOL, atol=0.0
    )
    assert np.array_equal(d_h, np.asarray(trt.transmission_depth_r(vmr, zeros, T, mmw, h, vmr_he=zeros, lnM=0.0)))
    # Emission follows the same fixed-mass convention: the eclipse flux, its bottom optical depth and the prefactor
    # radius at lnR0 = h are those of the model built at rp_cm e^h, gs_cgs e^(-2h).
    emod_h = exojax_rt.build_emis_model(
        trt_h, {**prof, "rp_cm": prof["rp_cm"] * np.exp(h), "gs_cgs": prof["gs_cgs"] * np.exp(-2.0 * h)}
    )
    for got, want in zip(
        (*emod.eclipse_flux_tau(vmr, zeros, T, mmw, vmr_he=zeros, lnR0=h), emod.emission_radius(T, mmw, lnR0=h)),
        (*emod_h.eclipse_flux_tau(vmr, zeros, T, mmw, vmr_he=zeros), emod_h.emission_radius(T, mmw)),
        strict=True,
    ):
        np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=ROUND_TOL, atol=0.0)

    f, tau, f_wo, tau_wo = emod.emission_flux_tau(vmr, zeros, T, mmw, vmr_he=zeros, wo_mols=mols)
    assert np.array_equal(np.asarray(f), np.asarray(emod.emission_flux(vmr, zeros, T, mmw, vmr_he=zeros)))
    assert np.array_equal(np.asarray(tau), np.asarray(emod.tau_bottom(vmr, zeros, T, mmw, zeros)))
    for i, m in enumerate(mols):
        assert np.array_equal(
            np.asarray(f_wo[i]), np.asarray(emod.emission_flux(wo_vmr(m), zeros, T, mmw, vmr_he=zeros))
        ), m
        assert np.array_equal(np.asarray(tau_wo[i]), np.asarray(emod.tau_bottom(wo_vmr(m), zeros, T, mmw, zeros))), m

    with pytest.raises(ValueError, match="wo_mols"):
        trt.transmission_depth_r(vmr, zeros, T, mmw, 0.0, vmr_he=zeros, wo_mols=["NOT_A_MOLECULE"])


def test_emission_h2o_matches_prt():
    z, meta = _load("prt_ref_emission_h2o.npz")
    prof = EMIS_PROF
    nlay = prof["art_nlayer"]
    trt = exojax_rt.build_rt_model(prof)
    emod = exojax_rt.build_emis_model(trt, prof)
    p = np.asarray(emod.p_art_bar)
    x = (np.log10(p) + 6.0) / 8.0  # 900 K at 1e-6 bar -> 2200 at 1e2
    zeros = jnp.zeros(nlay)
    flux = np.asarray(
        emod.emission_flux(
            _h2o_only(jnp.full(nlay, 1.0e-3)),
            zeros,
            jnp.asarray(900.0 + 1300.0 * x),
            jnp.full(nlay, 2.33),
            vmr_he=zeros,
        )
    )
    wl = 1.0e4 / np.asarray(emod.nu_grid)
    o = np.argsort(wl)
    wl, flux = wl[o], flux[o]
    m = (wl > 3.0 * 1.01) & (wl < 5.0 * 0.99)
    # the fixture stores the pRT flux already in this engine's per-cm^-1 convention; its meta records the conversion
    r = flux[m] / np.interp(wl[m], z["wl_um"], z["prt_flux_per_cm1"])
    _assert_stats(r, meta, "H2O emission flux vs pRT")


def _prt_ratio(name):
    """Return the engine's spectrum over pRT's per band, on the column and settings the fixture carries.

    The column's absorbers are its ``vmr_<molecule>`` arrays; the case's other molecules sit at zero mixing ratio.
    tools/prt_continuum_reference.py records its statistics through this function.
    """
    z, meta = _load(name)
    cfg = meta["config"]
    lo, hi = cfg["wl_um"]
    mols = cfg.get("molecules", REQUIRED)
    missing = [m for m in mols if not exomolop.table_path(m).exists()]
    if missing:
        pytest.skip(f"k-tables absent for {missing}; python -m vulcan_forward.fetch_exomolop --molecules {missing}")
    prof = {
        "molecules": mols,
        "nu_min": 1.0e4 / hi,
        "nu_max": 1.0e4 / lo,
        "art_nlayer": cfg["nlayer"],
        "art_ptop_bar": cfg["p_top_bar"],
        "art_pbtm_bar": cfg["p_btm_bar"],
        "p_ref_bar": cfg["p_ref_bar"],
        "rp_cm": cfg["rp_cm"],
        "gs_cgs": cfg["gs_cgs"],
        "rstar_cm": cfg["rstar_cm"],
        "use_rayleigh": cfg["use_rayleigh"],
    }
    trt = exojax_rt.build_rt_model(prof)
    zeros = jnp.zeros(cfg["nlayer"])
    vmr = {m: jnp.asarray(z[f"vmr_{m.lower()}"]) if f"vmr_{m.lower()}" in z else zeros for m in mols}
    args = (vmr, *(jnp.asarray(z[k]) for k in ("vmr_h2", "T_K", "mmw")))
    if cfg["observable"] == "transmission":
        model, key = trt, "prt_depth_ppm"
        spec = 1e6 * np.asarray(trt.transmission_depth(*args, vmr_he=jnp.asarray(z["vmr_he"])))
        if cfg.get("ratio_of") == "radius":
            spec = np.sqrt(spec)
            z = {**z, key: np.sqrt(z[key])}
    else:
        model, key = exojax_rt.build_emis_model(trt, prof), "prt_flux_per_cm1"
        spec = np.asarray(model.emission_flux(*args, vmr_he=jnp.asarray(z["vmr_he"])))
    np.testing.assert_allclose(np.asarray(model.p_art_bar), z["p_bar"], rtol=1e-12)  # the column sits on pRT's grid
    wl = 1.0e4 / np.asarray(model.nu_grid)
    o = np.argsort(wl)
    wl, spec = wl[o], spec[o]
    m = (wl > lo * 1.01) & (wl < hi * 0.99)
    return spec[m] / np.interp(wl[m], z["wl_um"], z[key])


@pytest.mark.parametrize(
    "name", ["prt_ref_cont_cia_trans.npz", "prt_ref_cont_cia_rayleigh_trans.npz", "prt_ref_cont_cia_emission.npz"]
)
def test_continuum_matches_prt(name):
    """CIA, and H2 and He Rayleigh in transmission, agree with pRT where the continuum sets the windows.

    The columns carry little H2O (1e-5 in transmission, 1e-4 in emission), and both codes read the same HITRAN 2011 CIA
    tables. Rayleigh is each code's own cross-section, so its case carries the formula difference too.
    """
    _assert_stats(_prt_ratio(name), _load(name)[1], f"{name} vs pRT")


@pytest.mark.parametrize(
    "name",
    [
        "prt_ref_mir_h2o_trans.npz",
        "prt_ref_mir_h2o_emission.npz",
        "prt_ref_mir_cia_trans.npz",
        "prt_ref_mir_cia_emission.npz",
        pytest.param("prt_ref_mir_w39b_trans.npz", marks=FULL),
    ],
)
def test_mid_infrared_matches_prt(name):
    """The 1-5 um cases repeated at 5-12 um, MIRI LRS's band, against pRT on the same k-table and CIA files.

    Lines-only H2O in transmission and emission, CIA on H2O-poor columns, and the WASP-39b column with every survey
    absorber that has a band here, CS2 on its HITRAN-built table. No case carries Rayleigh: scaled as lambda^-4 from the
    1-5 um case, it is under 1 ppm here (an estimate).
    """
    _assert_stats(_prt_ratio(name), _load(name)[1], f"{name} vs pRT")


def test_eclipse_flux_carries_the_tau_two_thirds_photospheric_radius():
    """In a grey isothermal column the eclipse flux is pi*B(T) times (R(P_phot)/R_em)^2.

    The alpha = 0 power-law cloud is the only opacity, so tau(P) = kappa int dP / g(r), with the inverse-square g(r) of
    the hydrostatic integral the anchor uses, and the photosphere sits where it reaches 2/3. The plain emission flux
    stays pi*B(T): the radius enters the eclipse quantity only.
    """
    prof = {**EMIS_PROF, "rp_cm": 1.2 * 7.1492e9, "gs_cgs": 500.0}
    nlay = prof["art_nlayer"]
    trt = exojax_rt.build_rt_model(prof)
    emod = exojax_rt.build_emis_model(trt, prof)
    T, mmw = 1500.0, 2.33
    zeros, Tcol, mcol = jnp.zeros(nlay), jnp.full(nlay, T), jnp.full(nlay, mmw)
    lnp = jnp.log(jnp.asarray(emod.p_art_bar))
    r_em, g_em = _rt_geometry._radius_at(
        lnp, Tcol, mcol, prof["rp_cm"], prof["gs_cgs"], emod.p_ref_bar, emod.p_ref_emission_bar
    )
    # independent reference: the isothermal closed form of the same integral
    C = constants.K_B_CGS * T / (mmw * constants.M_U_CGS * prof["gs_cgs"] * prof["rp_cm"] ** 2)

    def r_iso(p):
        return 1.0 / (1.0 / prof["rp_cm"] + C * np.log(p / emod.p_ref_bar))

    assert float(r_em) == pytest.approx(r_iso(emod.p_ref_emission_bar), rel=ROUND_TOL)
    # tau is zero at the grid's top boundary, half a layer above the first centre (exojax's dParr[0] spans p0 k^0.5 to
    # p0 k^-0.5). The third point lies inside the top half layer, where a clamped integrator would return the top-centre
    # radius.
    p0 = float(emod.p_art_bar[0])
    dl = float(np.log(emod.p_art_bar[1] / emod.p_art_bar[0]))
    p_top = p0 * np.exp(-0.5 * dl)
    pg = np.geomspace(p_top, prof["art_pbtm_bar"], 200001)
    inv_g = r_iso(pg) ** 2 / (prof["gs_cgs"] * prof["rp_cm"] ** 2)  # 1 / g(r)
    int_inv_g = (
        1.0e6
        * np.concatenate(  # bar -> cgs
            [[0.0], np.cumsum(0.5 * (inv_g[1:] + inv_g[:-1]) * np.diff(pg))]
        )
    )
    lk_top = float(np.log10((2.0 / 3.0) * float(g_em) / ((p0 * np.exp(-0.4 * dl) - p_top) * 1.0e6)))
    for log_kappa in (-1.5, -3.0, lk_top):  # ~0.01 bar, ~0.3 bar, top half layer
        cloud = jnp.asarray([log_kappa, 0.0])
        p_phot = np.interp(2.0 / 3.0, 10.0**log_kappa * int_inv_g, pg)
        r_phot = r_iso(p_phot)
        want = np.asarray(piBarr(jnp.asarray([T]), jnp.asarray(emod.nu_grid)))[0] * (float(r_phot) / float(r_em)) ** 2
        flux, _ = emod.eclipse_flux_tau(_h2o_only(zeros), zeros, Tcol, mcol, vmr_he=zeros, cloud=cloud)
        assert np.max(np.abs(np.asarray(flux) / want - 1.0)) < ECLIPSE_RTOL, log_kappa
        plain, _ = emod.emission_flux_tau(_h2o_only(zeros), zeros, Tcol, mcol, vmr_he=zeros, cloud=cloud)
        assert np.max(np.abs(np.asarray(plain) / want * (float(r_phot) / float(r_em)) ** 2 - 1.0)) < ROUND_TOL
    assert (float(r_iso(0.3)) / float(r_em)) ** 2 < 0.99  # a deeper photosphere is smaller

    # and the radius keeps its derivative there: the eclipse flux responds to kappa
    def f(lk):
        return emod.eclipse_flux_tau(_h2o_only(zeros), zeros, Tcol, mcol, vmr_he=zeros, cloud=jnp.asarray([lk, 0.0]))[0]

    dflux = np.asarray(jax.jvp(f, (lk_top,), (1.0,))[1])
    assert np.all(np.isfinite(dflux))
    assert float(np.abs(dflux).max()) > 0.0
