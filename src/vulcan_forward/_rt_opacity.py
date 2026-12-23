"""Optical depth for the RT: line opacity from the k-tables plus CIA, Rayleigh, the cloud terms and the aerosol.

Loads the CIA tables. Imports exojax, so it follows ``vulcan_chem`` as ``exojax_rt`` does.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any, TypeVar

import jax
import jax.numpy as jnp
import numpy as np
from exojax.atm.atmconvert import vmr_to_mmr
from exojax.atm.simple_clouds import powerlaw_clouds
from exojax.database.contdb import CdbCIA
from exojax.opacity import OpaCIA
from exojax.rt.chord import chord_geometric_matrix, chord_geometric_matrix_lower
from jax.scipy.special import logsumexp

from vulcan_forward import ckd, constants, paths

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

    Temperatures inside the opacity window (the k-table and CIA interpolations clamp at their edges), a finite mean
    molecular weight no lighter than atomic hydrogen, and every mixing ratio in [0, 1]. A NaN or an inf fails each
    test. Nothing can raise under jit, so there the caller turns False into a NaN spectrum, which a consumer must check.
    """
    m_h = constants.ATOMIC_MASSES[constants.ATOM_COLS["H"]]
    bounds = {
        "temperature (K, the opacity window)": (T_art, constants.T_OPA_MIN_K, constants.T_OPA_MAX_K),
        "mean molecular weight (amu, finite)": (mmw_art, m_h, jnp.inf),
        **{f"{name} mixing ratio": (v, 0.0, 1.0) for name, v in vmr.items()},
    }
    passed = {name: jnp.all((x >= lo) & (x <= hi) & jnp.isfinite(x)) for name, (x, lo, hi) in bounds.items()}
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


def _transit_chords(
    art: ArtTransPure, T_art: Array, mmw_art: Array, radius_btm: Array, gravity_btm: Array
) -> tuple[Array, tuple[Array, Array]]:
    """Return the chord matrices of exojax's transit integral, [nchord, nlayer, nlayer], and its last two arguments.

    The chords are tangent at each layer's lower boundary; Simpson's rule adds those tangent at the midpoints, first,
    as ``rtrun_trans_pureabs_simpson`` takes them. Lengths are in units of ``radius_btm``.
    """
    height, radius = art.atmosphere_height(T_art, mmw_art, radius_btm, gravity_btm)
    lower = chord_geometric_matrix_lower(height, radius)
    if art.integration == "trapezoid":
        return lower[None], (radius, radius[0] + height[0])
    return jnp.stack([chord_geometric_matrix(height, radius), lower]), (radius, height)


def _chord_depths(
    art: ArtTransPure,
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
    chords: Array,
    wo_mols: list[str],
    cloud: Array | None,
    rayleigh_xs: tuple[Array, Array] | None,
    deck: Array | float | None,
    aerosol: Array | None,
) -> list[Array]:
    """Return -ln of the band-mean transmission along each chord, [nchord, nlayer, nband]: all gases, then each row.

    ``chords`` [nchord, nlayer, nlayer] holds the geometric matrices. Under random overlap the transmission of a
    mixture is the product of the gases' own band means, sum_g w_g exp(-tau_g), so the logarithms add and no k is mixed
    (docs/method.md "Mixtures"). Row i leaves out ``wo_mols[i]``: the same sum with that gas's term replaced by the one
    its zeroed VMR gives, so it equals a separate call on the zeroed profile bit for bit on the CPU (to one
    ulp when the two are jitted apart).
    """
    _check_wo_mols(wo_mols, mols)
    P = jnp.asarray(art.pressure)
    ok = _column_ok(T_art, mmw_art, {**{key: vmr[key] for key in mols}, "H2": vmr_h2, "He": vmr_he})
    cont = _ckd_continuum(
        art, pack, opacia, opacia_he, vmr_h2, vmr_he, T_art, mmw_art, g_prof, cloud, rayleigh_xs, deck, aerosol
    )

    def gas_term(key: str, vmr_key: Array) -> Array:
        """Return one gas's -ln band-mean transmission, [nchord, nlayer, nband]."""
        dtau = _ckd_dt_one(art, pack, key, molmass, vmr_key, T_art, mmw_art, g_prof, P)
        tau = jnp.tensordot(chords, dtau, axes=1)  # (nchord, nlayer, ng, nband)
        return -logsumexp(-tau, axis=2, b=pack.gw[:, None])  # finite where every ordinate is opaque

    terms = {key: gas_term(key, vmr[key]) for key in mols}
    continuum = jnp.tensordot(chords, jnp.where(ok, cont, jnp.nan), axes=1)
    without = [{**terms, m: gas_term(m, jnp.zeros_like(vmr[m]))} for m in wo_mols]
    return [sum(kept.values(), start=continuum) for kept in (terms, *without)]


def _check_wo_mols(wo_mols: list[str], mols: list[str]) -> None:
    """Refuse a leave-one-out list with a repeat or a molecule the RT does not have."""
    if any(m not in mols for m in wo_mols) or len(set(wo_mols)) != len(wo_mols):
        raise ValueError(f"wo_mols {list(wo_mols)!r} must be unique members of the RT molecule set {list(mols)!r}")


def _accumulate_dtau_ckd(
    art: ArtEmisPure,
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
    cloud: Array | None,
    deck: Array | float | None,
) -> Array:
    """Return the emission optical depth per layer, g-ordinate and band, [nlayer, ng, nband].

    Line opacity comes from each k-table at the layer (T, P), combined by random overlap (``ckd.fold``). The continua
    are smooth across a band, so their band value adds identically to every g-ordinate. Rayleigh is left out: it is
    scattering, and the pure-absorption emission solver must not count it as thermal extinction.
    """
    P = jnp.asarray(art.pressure)
    ok = _column_ok(T_art, mmw_art, {**{key: vmr[key] for key in mols}, "H2": vmr_h2, "He": vmr_he})
    dts = jnp.stack([_ckd_dt_one(art, pack, key, molmass, vmr[key], T_art, mmw_art, g_prof, P) for key in mols])
    cont = _ckd_continuum(art, pack, opacia, opacia_he, vmr_h2, vmr_he, T_art, mmw_art, g_prof, cloud, None, deck)
    return ckd.fold(dts, pack.gw) + jnp.where(ok, cont, jnp.nan)[:, None, :]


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
) -> Array:
    """Return the band continuum [nlayer, nband]: CIA, Rayleigh, the power-law cloud, the grey deck and the aerosol.

    ``cloud`` is ``[log10 kappac0 (cm^2/g at constants.CLOUD_NUC0), alphac]`` for exojax's ``powerlaw_clouds``;
    ``rayleigh_xs`` is ``(xs_h2, xs_he)``, each [nband]; ``deck`` is the log10 pressure (bar) below which layers get the
    opaque grey ``constants.CLOUD_DECK_TAU``, through a logistic step in ln P so the deck stays differentiable;
    ``aerosol`` is ``[log10 mass mixing ratio, log10 median radius (um)]`` of the condensate ``pack.aerosol`` holds,
    uniformly mixed. A consumer passes any of the three, alone or together.
    """

    def _cia(opa_: OpaCIA, va: Array, vb: Array) -> Array:
        """Return one CIA pair's optical depth [nlayer, nband].

        exojax's ``opacity_profile_cia`` formula, written in linear space: exojax takes ``log10(vmr * n)``, whose
        derivative is NaN wherever a mixing ratio is exactly 0, and that NaN spreads to the whole temperature gradient.
        The engine's CODATA 2018 k_B and m_u replace exojax's CODATA 2014 values, a 3.6e-7 relative change in dtau.
        """
        p, t = jnp.asarray(art.pressure)[:, None], T_art[:, None]  # bar, K; g_prof is [nlayer, 1]
        n = p * constants.BAR_CGS / (constants.K_B_CGS * t)  # cm^-3
        dlnp = jnp.asarray(art.dParr)[:, None] / p
        column = constants.K_B_CGS * t / (constants.M_U_CGS * mmw_art[:, None] * g_prof) * dlnp  # cm^5
        return 10.0 ** opa_.logacia_matrix(T_art) * (va[:, None] * n) * (vb[:, None] * n) * column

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
    for name, vec in (("cloud", cloud), ("aerosol", aerosol)):
        # Shapes are static under jit. JAX clamps an index past the end, so a short vector would read a wrong entry.
        if vec is not None and (shape := jnp.asarray(vec).shape) != (2,):  # asarray: a tuple of tracers has no shape
            raise ValueError(
                f"{name} has shape {shape}, expected (2,): "
                + ("[log10 kappac0, alphac]" if name == "cloud" else "[log10 mass mixing ratio, log10 radius (um)]")
            )
    if cloud is not None:
        # kappa is per gram of atmosphere (pRT convention), so dtau = kappa dP_cgs / g with no 1/m_u; exojax folds
        # bar_cgs / m_u into its per-molecule opacity_factor instead.
        kappa_c = powerlaw_clouds(pack.nu_bands_j, kappac0=10.0 ** cloud[0], nuc0=constants.CLOUD_NUC0, alphac=cloud[1])
        cont = cont + kappa_c[None, :] * (jnp.asarray(art.dParr)[:, None] * constants.BAR_CGS / g_prof)
    if aerosol is not None:
        kappa_a = 10.0 ** aerosol[0] * _aerosol_kappa(pack.aerosol, aerosol[1])  # per gram of atmosphere, as kappa_c
        cont = cont + kappa_a[None, :] * (jnp.asarray(art.dParr)[:, None] * constants.BAR_CGS / g_prof)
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
        # Under an eager jvp the radius carries a tangent and has no float.
        r = "" if isinstance(log10_r_um, jax.core.Tracer) else f" 10^{float(log10_r_um):g} um"
        raise ValueError(
            f"aerosol median radius{r} is outside {table.name}'s table, "
            f"10^[{nodes[0]:g}, {nodes[-1]:g}] um. Reject the draw: nothing is clamped."
        )
    # Not clipped: a clip halves the derivative at the table's two ends, and ``inside`` already masks the outside.
    u = (log10_r_um - nodes[0]) / (nodes[-1] - nodes[0]) * (nodes.size - 1)
    i = jnp.clip(jnp.floor(u).astype(int), 0, nodes.size - 2)
    grid = jnp.asarray(table.log_kappa)
    log_kappa = grid[i] + (u - i) * (grid[i + 1] - grid[i])
    return jnp.where(inside, jnp.exp(log_kappa), jnp.nan)


def _ckd_dtau_batch(
    art: ArtEmisPure,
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
    cloud: Array | None,
    deck: Array | float | None,
) -> tuple[_Finished, list[_Finished]]:
    """Return the full and leave-one-out emission observables in one pass over the k-fold.

    ``finish`` maps an optical depth [nlayer, ng, nband] to its observable; returns ``(finish(full), [finish(wo) ...])``
    aligned to ``wo_mols``. The dropped molecule is still folded, as the zero tensor its zeroed VMR produces, so every
    output is bit-identical on the CPU to a from-scratch solve with that VMR zeroed (``ckd._fold_wo``). The per-molecule
    tensors are held for the fold tails, about n x 35 MB at planner defaults.
    """
    _check_wo_mols(wo_mols, mols)
    P = jnp.asarray(art.pressure)
    ok = _column_ok(T_art, mmw_art, {**{k: vmr[k] for k in mols}, "H2": vmr_h2, "He": vmr_he})
    dts = [_ckd_dt_one(art, pack, k, molmass, vmr[k], T_art, mmw_art, g_prof, P) for k in mols]
    cont = _ckd_continuum(art, pack, opacia, opacia_he, vmr_h2, vmr_he, T_art, mmw_art, g_prof, cloud, None, deck)
    cont3 = jnp.where(ok, cont, jnp.nan)[:, None, :]

    def zero_of(i: int) -> Array:
        """Return the optical depth of molecule ``i`` with its VMR zeroed."""
        return _ckd_dt_one(art, pack, mols[i], molmass, jnp.zeros_like(vmr[mols[i]]), T_art, mmw_art, g_prof, P)

    wo_idx = [mols.index(m) for m in wo_mols]
    full_tot, wo = ckd._fold_wo(dts, zero_of, pack.gw, wo_idx, finish=lambda t: finish(t + cont3))
    by_idx = dict(wo)
    return finish(full_tot + cont3), [by_idx[i] for i in wo_idx]


def _jit_with_tables(pack: SimpleNamespace, fn: Callable[..., Any]) -> Callable[..., Any]:
    """Return ``jax.jit(fn)`` with ``pack.logk``, the k-tables, passed in as an argument.

    Closed over, the tables become constants of the compiled program: the survey's fourteen tables make an executable
    over protobuf's 2 GB limit, which JAX's persistent cache cannot write, so every run compiled again (notes "Library
    and data contract"). ``fn`` sees the traced tables in ``pack.logk`` only while it is traced. A function jitted on
    its own that reads the tables must not also be called inside ``fn``: its trace would keep the tracer. The swap is
    not thread-safe: one RT model serves one thread at a time (a process pool is fine).
    """

    def traced(logk: dict[str, Array], *args: Any, **kwargs: Any) -> Any:
        held, pack.logk = pack.logk, logk
        try:
            return fn(*args, **kwargs)
        finally:
            pack.logk = held

    return partial(jax.jit(traced), pack.logk)
