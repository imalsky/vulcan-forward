"""Optical depth for the RT: line opacity from the k-tables plus CIA, Rayleigh, the cloud terms, the aerosol and H-.

Loads the CIA tables. Imports exojax, so it follows ``vulcan_chem`` as ``exojax_rt`` does.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar

import jax
import jax.numpy as jnp
import numpy as np
from exojax.atm.atmconvert import vmr_to_mmr
from exojax.atm.simple_clouds import powerlaw_clouds
from exojax.database.contdb import CdbCIA
from exojax.opacity import OpaCIA

from vulcan_forward import aerosol as _aerosol, ckd, constants, paths

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import SimpleNamespace

    from exojax.rt import ArtEmisPure, ArtTransPure
    from jax import Array

    from vulcan_forward.aerosol import AerosolTable

_Finished = TypeVar("_Finished")

# g/mol, for the Rayleigh mmr conversion
_H2_MOLMASS = 2.0 * constants.ATOMIC_MASSES[constants.ATOM_COLS["H"]]
_HE_MOLMASS = constants.ATOMIC_MASSES[constants.ATOM_COLS["He"]]


def _check_cia_span(cdb: CdbCIA, nu_grid: Array, label: str) -> None:
    """Refuse a CIA table that does not cover the requested wavenumber grid and the engine's temperature window.

    ``CdbCIA`` never checks coverage, so a band or a layer past the file's edge would reuse the edge coefficient.
    """
    lo, hi = float(np.min(cdb.nucia)), float(np.max(cdb.nucia))
    g_lo, g_hi = float(np.min(nu_grid)), float(np.max(nu_grid))
    if g_lo < lo or g_hi > hi:
        raise ValueError(
            f"{label} CIA table covers [{lo:g}, {hi:g}] cm^-1 but the requested "
            f"grid spans [{g_lo:g}, {g_hi:g}] cm^-1. Bands outside the table "
            "would silently reuse its edge coefficient. Narrow nu_min/nu_max "
            "or install a table that covers the band."
        )
    t_lo, t_hi = float(np.min(cdb.tcia)), float(np.max(cdb.tcia))
    if t_lo > constants.T_OPA_MIN_K or t_hi < constants.T_OPA_MAX_K:
        raise ValueError(
            f"{label} CIA table covers [{t_lo:g}, {t_hi:g}] K but the engine accepts columns from "
            f"{constants.T_OPA_MIN_K:g} to {constants.T_OPA_MAX_K:g} K: a layer outside the table would reuse its "
            "edge coefficient. Install a table that covers the window."
        )


def _load_cia(nu_grid: Array) -> tuple[OpaCIA, OpaCIA]:
    """Load the H2-H2 and H2-He CIA tables, refusing a missing one or one that does not cover the band."""
    cia_files = {"H2-H2": paths.cia_h2h2_file(), "H2-He": paths.cia_h2he_file()}
    for label, cia_file in cia_files.items():
        # exojax would fetch an absent table itself, and its downloader swallows failures.
        if not cia_file.exists():
            raise FileNotFoundError(
                f"{label} CIA table missing ({cia_file}). Download "
                f"https://hitran.org/data/CIA/main/{cia_file.name} (the /main/ segment is required) to that path."
            )
    loaded = []
    for label, cia_file in cia_files.items():
        cdb = CdbCIA(str(cia_file), nurange=nu_grid)
        _check_cia_span(cdb, nu_grid, label)
        loaded.append(OpaCIA(cdb, nu_grid=nu_grid))
    return loaded[0], loaded[1]


def _column_ok(T_art: Array, mmw_art: Array, vmr: dict[str, Array]) -> Array:
    """Return whether the column is one the RT can model: a scalar bool, or an error when the call is eager.

    Temperatures inside the opacity window (the k-table and CIA interpolations clamp at their edges), a mean molecular
    weight no lighter than atomic hydrogen, and every mixing ratio in [0, 1]. A NaN fails each test. Nothing can raise
    under jit, so there the caller turns False into a NaN spectrum, which a consumer must check.
    """
    m_h = constants.ATOMIC_MASSES[constants.ATOM_COLS["H"]]
    bounds = {
        "temperature (K, the opacity window)": (T_art, constants.T_OPA_MIN_K, constants.T_OPA_MAX_K),
        "mean molecular weight (amu)": (mmw_art, m_h, jnp.inf),
        **{f"{name} mixing ratio": (v, 0.0, 1.0) for name, v in vmr.items()},
    }
    passed = {name: jnp.all((x >= lo) & (x <= hi)) for name, (x, lo, hi) in bounds.items()}
    ok = jnp.all(jnp.stack(list(passed.values())))
    if not isinstance(ok, jax.core.Tracer) and not bool(ok):

        def span(x: Array) -> str:
            """Return the values found; under an eager jvp they carry tangents and have no float."""
            return "" if isinstance(x, jax.core.Tracer) else f"spans [{float(jnp.min(x)):g}, {float(jnp.max(x)):g}], "

        raise ValueError(
            "the RT column is outside what the model covers: "
            + "; ".join(
                f"{name} {span(bounds[name][0])}allowed [{bounds[name][1]:g}, {bounds[name][2]:g}]"
                for name, good in passed.items()
                if not bool(good)
            )
            + ". Reject the column: nothing is clamped."
        )
    return ok


def _accumulate_dtau_ckd(
    art: ArtTransPure | ArtEmisPure,
    pack: SimpleNamespace,
    mols: list[str],
    molmass: dict[str, float],
    opacia: OpaCIA,
    opacia_he: OpaCIA,
    vmr: dict[str, Array],
    vmr_h2: Array,
    vmr_he: Array,
    T_art: Array,
    mmw_art: Array,
    g_prof: Array,
    cloud: Array | None = None,
    rayleigh_xs: tuple[Array, Array] | None = None,
    deck: Array | float | None = None,
    aerosol: Array | None = None,
    hminus: Array | float | None = None,
) -> Array:
    """Return the optical depth per layer, g-ordinate and band, [nlayer, ng, nband].

    Line opacity comes from each k-table at the layer (T, P), combined by random overlap (``ckd.fold``). The continua
    are smooth across a band, so their band value adds identically to every g-ordinate. Rayleigh is transmission-only:
    it is scattering, and the pure-absorption emission solver must not count it as thermal extinction.
    """
    P = jnp.asarray(art.pressure)
    ok = _column_ok(T_art, mmw_art, {**{key: vmr[key] for key in mols}, "H2": vmr_h2, "He": vmr_he})
    dts = jnp.stack([_ckd_dt_one(art, pack, key, molmass, vmr[key], T_art, mmw_art, g_prof, P) for key in mols])
    cont = _ckd_continuum(
        art, pack, opacia, opacia_he, vmr_h2, vmr_he, T_art, mmw_art, g_prof, cloud, rayleigh_xs, deck, aerosol, hminus
    )
    return ckd.fold(dts, pack.gg, pack.gw) + jnp.where(ok, cont, jnp.nan)[:, None, :]


def _ckd_dt_one(
    art: ArtTransPure | ArtEmisPure,
    pack: SimpleNamespace,
    key: str,
    molmass: dict[str, float],
    vmr_key: Array,
    T_art: Array,
    mmw_art: Array,
    g_prof: Array,
    P: Array,
) -> Array:
    """Return one molecule's optical depth [nlayer, ng, nband]."""
    lk = ckd._interp_logk(pack.logk[key], pack.t_grid, pack.p_grid, T_art, P)  # (nlayer, ng, nb)
    mmr = vmr_to_mmr(vmr_key, molmass[key], mmw_art)
    # layer_optical_depth_ckd multiplies a (nlayer, ng, nband) tensor by dParr[:, None, None] / gravity, so gravity
    # needs the third axis too; the continuum terms stay (nlayer, nband).
    return art.opacity_profile_xs_ckd(jnp.exp(lk), mmr, molmass[key], g_prof[..., None])


def _ckd_continuum(
    art: ArtTransPure | ArtEmisPure,
    pack: SimpleNamespace,
    opacia: OpaCIA,
    opacia_he: OpaCIA,
    vmr_h2: Array,
    vmr_he: Array,
    T_art: Array,
    mmw_art: Array,
    g_prof: Array,
    cloud: Array | None,
    rayleigh_xs: tuple[Array, Array] | None,
    deck: Array | float | None = None,
    aerosol: Array | None = None,
    hminus: Array | float | None = None,
) -> Array:
    """Return the band continuum [nlayer, nband]: CIA, Rayleigh, the cloud terms, the aerosol and H- bound-free.

    ``cloud`` is ``[log10 kappac0 (cm^2/g at constants.CLOUD_NUC0), alphac]`` for exojax's ``powerlaw_clouds``;
    ``rayleigh_xs`` is ``(xs_h2, xs_he)``, each [nband]; ``deck`` is the log10 pressure (bar) below which layers get the
    opaque grey ``constants.CLOUD_DECK_TAU``, through a logistic step in ln P so the deck stays differentiable;
    ``aerosol`` is ``[log10 mass mixing ratio, log10 median radius (um)]`` of the condensate ``pack.aerosol`` holds,
    uniformly mixed; ``hminus`` is the log10 number fraction of H-, the same in every layer, absorbing with the
    band-mean bound-free cross section ``pack.hminus_xs``. A consumer passes any of them, alone or together.
    """

    def _cia(opa_: OpaCIA, va: Array, vb: Array) -> Array:
        """Return one CIA pair's optical depth [nlayer, nband]."""
        return art.opacity_profile_cia(opa_.logacia_matrix(T_art), T_art, va, vb, mmw_art[:, None], g_prof)

    cont = _cia(opacia, vmr_h2, vmr_h2) + _cia(opacia_he, vmr_h2, vmr_he)
    if rayleigh_xs is not None:
        xs_h2, xs_he = rayleigh_xs
        nl, nb = art.pressure.shape[0], xs_h2.shape[0]
        cont = cont + art.opacity_profile_xs(
            jnp.broadcast_to(xs_h2[None, :], (nl, nb)), vmr_to_mmr(vmr_h2, _H2_MOLMASS, mmw_art), _H2_MOLMASS, g_prof
        )
        cont = cont + art.opacity_profile_xs(
            jnp.broadcast_to(xs_he[None, :], (nl, nb)), vmr_to_mmr(vmr_he, _HE_MOLMASS, mmw_art), _HE_MOLMASS, g_prof
        )
    if cloud is not None:
        # kappa is per gram of atmosphere (pRT convention), so dtau = kappa dP_cgs / g with no 1/m_u; exojax folds
        # bar_cgs / m_u into its per-molecule opacity_factor instead.
        kappa_c = powerlaw_clouds(pack.nu_bands_j, kappac0=10.0 ** cloud[0], nuc0=constants.CLOUD_NUC0, alphac=cloud[1])
        cont = cont + kappa_c[None, :] * (jnp.asarray(art.dParr)[:, None] * constants.BAR_CGS / g_prof)
    if aerosol is not None:
        kappa_a = 10.0 ** aerosol[0] * _aerosol_kappa(pack.aerosol, aerosol[1])  # per gram of atmosphere, as kappa_c
        cont = cont + kappa_a[None, :] * (jnp.asarray(art.dParr)[:, None] * constants.BAR_CGS / g_prof)
    if hminus is not None:
        # A number fraction X: dtau = X sigma dP / (mu m_u g), exojax's volume-mixing-ratio form with mass = mu.
        x_hminus = _hminus_fraction(hminus) * jnp.ones_like(mmw_art)
        cont = cont + art.opacity_profile_xs(pack.hminus_xs, x_hminus, mmw_art, g_prof)
    if deck is not None:
        lnp = jnp.log(jnp.asarray(art.pressure))
        step = jax.nn.sigmoid((lnp - jnp.asarray(deck) * jnp.log(10.0)) / constants.CLOUD_DECK_WIDTH_LNP)  # (nlayer,)
        cont = cont + constants.CLOUD_DECK_TAU * step[:, None]
    return cont


def _aerosol_kappa(table: AerosolTable | None, log10_r_um: Array) -> Array:
    """Return the extinction [nband], cm^2 per gram of condensate, at one median radius.

    Linear in log10 r between the table's nodes, on ln kappa. A radius outside the table is an error when the call is
    eager and a NaN spectrum under jit: nothing is clamped.
    """
    if table is None:
        raise ValueError(
            "aerosol parameters were passed, but the RT was built without a condensate: set profile['aerosol'] to a "
            "species of constants.AEROSOL_DENSITY_G_CM3 and rebuild."
        )
    nodes = table.log10_r_um
    inside = (log10_r_um >= nodes[0]) & (log10_r_um <= nodes[-1])  # against the stored ends: both are in the table
    if not isinstance(inside, jax.core.Tracer) and not bool(inside):
        raise ValueError(
            f"aerosol median radius 10^{float(log10_r_um):g} um is outside {table.name}'s table, "
            f"10^[{nodes[0]:g}, {nodes[-1]:g}] um. Reject the draw: nothing is clamped."
        )
    # Not clipped: a clip halves the derivative at the table's two ends, and ``inside`` already masks the outside.
    u = (log10_r_um - nodes[0]) / (nodes[-1] - nodes[0]) * (nodes.size - 1)
    i = jnp.clip(jnp.floor(u).astype(int), 0, nodes.size - 2)
    grid = jnp.asarray(table.log_kappa)
    log_kappa = grid[i] + (u - i) * (grid[i + 1] - grid[i])
    return jnp.where(inside, jnp.exp(log_kappa), jnp.nan)


def _hminus_fraction(log10_x: Array | float) -> Array:
    """Return the H- number fraction 10^log10_x: a non-finite or positive value raises when eager, is NaN under jit."""
    ok = jnp.isfinite(log10_x) & (log10_x <= 0.0)
    if not isinstance(ok, jax.core.Tracer) and not bool(ok):
        raise ValueError(
            f"hminus = {float(log10_x)!r}: the log10 H- number fraction must be finite and at most 0. "
            "Reject the draw: nothing is clamped."
        )
    return jnp.where(ok, 10.0 ** jnp.asarray(log10_x), jnp.nan)


def _hminus_bf_cross_section(wl_um: np.ndarray) -> np.ndarray:
    """Return the H- bound-free cross section of John (1988), eq. 4, cm^2 per ion, at wavelengths in um.

    Zero past the photodetachment threshold, where x = 1/lambda - 1/lambda_0 is clipped to 0.
    """
    wl = np.asarray(wl_um, dtype=np.float64)
    x = np.maximum(1.0 / wl - 1.0 / constants.HMINUS_BF_LAMBDA0_UM, 0.0)
    series = sum(c * x ** (0.5 * n) for n, c in enumerate(constants.HMINUS_BF_COEFFS))  # John's n - 1 = 0..5
    return constants.HMINUS_BF_SCALE_CM2 * wl**3 * x**1.5 * series


def _hminus_band_xs(band_edges_cm: np.ndarray) -> Array:
    """Return the band-mean H- bound-free cross section [nband], cm^2 per ion, over band edges in cm^-1 (ascending)."""
    # the threshold splits its band, and each part gets its own subintervals: sigma rises from 0 there as x^1.5, and
    # subintervals across the whole band leave too few nodes in a thin absorbing part
    nodes = np.unique(np.append(band_edges_cm, constants.UM_PER_CM / constants.HMINUS_BF_LAMBDA0_UM))
    nodes = nodes[(nodes >= band_edges_cm[0]) & (nodes <= band_edges_cm[-1])]
    nu = np.unique(np.linspace(nodes[:-1], nodes[1:], constants.HMINUS_BAND_SUBSTEPS + 1, axis=-1).ravel())
    return jnp.asarray(_aerosol.band_mean(nu, _hminus_bf_cross_section(constants.UM_PER_CM / nu), band_edges_cm))


def _ckd_dtau_batch(
    art: ArtTransPure | ArtEmisPure,
    pack: SimpleNamespace,
    mols: list[str],
    molmass: dict[str, float],
    opacia: OpaCIA,
    opacia_he: OpaCIA,
    vmr: dict[str, Array],
    vmr_h2: Array,
    vmr_he: Array,
    T_art: Array,
    mmw_art: Array,
    g_prof: Array,
    wo_mols: list[str],
    finish: Callable[[Array], _Finished],
    cloud: Array | None = None,
    rayleigh_xs: tuple[Array, Array] | None = None,
    deck: Array | float | None = None,
    aerosol: Array | None = None,
    hminus: Array | float | None = None,
) -> tuple[_Finished, list[_Finished]]:
    """Return the full and leave-one-out observables in one pass over the k-fold.

    ``finish`` maps an optical depth [nlayer, ng, nband] to its observable; returns ``(finish(full), [finish(wo) ...])``
    aligned to ``wo_mols``. The dropped molecule is still folded, as the zero tensor its zeroed VMR produces, so every
    output is bit-identical on the CPU to a from-scratch solve with that VMR zeroed (``ckd._fold_wo``). The per-molecule
    tensors are held for the fold tails, about n x 35 MB at planner defaults.
    """
    bad = [m for m in wo_mols if m not in mols]
    if bad or len(set(wo_mols)) != len(wo_mols):
        raise ValueError(f"wo_mols {list(wo_mols)!r} must be unique members of the RT molecule set {list(mols)!r}")
    P = jnp.asarray(art.pressure)
    ok = _column_ok(T_art, mmw_art, {**{k: vmr[k] for k in mols}, "H2": vmr_h2, "He": vmr_he})
    dts = [_ckd_dt_one(art, pack, k, molmass, vmr[k], T_art, mmw_art, g_prof, P) for k in mols]
    cont = _ckd_continuum(
        art, pack, opacia, opacia_he, vmr_h2, vmr_he, T_art, mmw_art, g_prof, cloud, rayleigh_xs, deck, aerosol, hminus
    )
    cont3 = jnp.where(ok, cont, jnp.nan)[:, None, :]

    def zero_of(i: int) -> Array:
        """Return the optical depth of molecule ``i`` with its VMR zeroed."""
        return _ckd_dt_one(art, pack, mols[i], molmass, jnp.zeros_like(vmr[mols[i]]), T_art, mmw_art, g_prof, P)

    wo_idx = [mols.index(m) for m in wo_mols]
    full_tot, wo = ckd._fold_wo(dts, zero_of, pack.gg, pack.gw, wo_idx, finish=lambda t: finish(t + cont3))
    by_idx = dict(wo)
    return finish(full_tot + cont3), [by_idx[i] for i in wo_idx]
