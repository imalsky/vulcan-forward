"""The column elemental map: composition-table checks, the composition masks and the elemental repair.

``_build_elemental`` holds the theta targets, the projection onto them and the warm-start guess; docs/method.md
describes them.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

from vulcan_forward import constants

if TYPE_CHECKING:
    from types import ModuleType

    from jax import Array
    from jax.typing import ArrayLike

logger = logging.getLogger(__name__)


def _assert_composition_tables(composition: ModuleType) -> None:
    """Check ``constants.ATOM_COLS`` and ``constants.ATOMIC_MASSES`` against the table vulcan3 loaded.

    Both are positional mirrors of the package's composition table, whose column order comes from the com_file header at
    import. A reordered table would silently corrupt the masks, the repair matrix and the mean molecular weight.
    """
    atom_list = tuple(composition.atom_list)
    if len(constants.ATOMIC_MASSES) != len(atom_list):
        raise RuntimeError(
            f"constants.ATOMIC_MASSES has {len(constants.ATOMIC_MASSES)} entries but "
            f"vulcan3.composition.atom_list has {len(atom_list)} columns "
            f"{atom_list}: the hardcoded mass table no longer mirrors the "
            "package's composition table."
        )
    for elem, col in constants.ATOM_COLS.items():
        if atom_list[col] != elem:
            raise RuntimeError(
                f"constants.ATOM_COLS[{elem!r}] = {col} but "
                f"vulcan3.composition.atom_list[{col}] is {atom_list[col]!r} "
                f"(full order {atom_list}): the hardcoded element-column map no "
                "longer matches the package's atom order."
            )
    compo, compo_row = composition.compo, composition.compo_row
    compo_arr = np.asarray(composition.compo_array, dtype=np.float64)
    for col, atom in enumerate(atom_list):
        if atom in compo_row:
            table_mass = float(compo[compo_row.index(atom)]["mass"])
            if abs(table_mass - float(constants.ATOMIC_MASSES[col])) > constants.ATOMIC_MASS_TOL_G_MOL:
                raise RuntimeError(
                    f"constants.ATOMIC_MASSES[{col}] = {constants.ATOMIC_MASSES[col]} "
                    f"for {atom!r} but the package composition table's {atom!r} "
                    f"row has mass {table_mass}: the hardcoded mass no longer "
                    "matches the package's mass data."
                )
        elif compo_arr[:, col].sum() != 0.0:
            raise RuntimeError(
                f"composition atom column {col} ({atom!r}) is carried by network "
                "species but has no monatomic table row to verify "
                "constants.ATOMIC_MASSES against; extend the check before trusting "
                "the hardcoded mass."
            )


def bz_margin(y: ArrayLike, n_o: ArrayLike, carbon_mask: ArrayLike, o_only_mask: ArrayLike) -> float:
    """Return ln(1 + OO/OC) on a column: the C/O increase at which its carbon carriers would hold all its oxygen.

    OC is the oxygen in the carbon carriers and OO the oxygen in the O carriers that hold no carbon and no sulfur, both
    layer sums with no dz weight (the convention of the repair's column totals). A consumer uses it to tell how close a
    column is to carbon-rich; the warm guess does not depend on it, because a carbon increase goes in as CH4.

    Parameters
    ----------
    y : array-like [nz, ni]
        The column.
    n_o : array-like [ni]
        O atoms per species.
    carbon_mask : array-like [ni]
        The carbon carriers.
    o_only_mask : array-like [ni]
        The O carriers that hold no carbon and no sulfur.

    Returns
    -------
    float
        ln(1 + OO/OC): 0 where the column has no compensating carriers, NaN where neither group holds oxygen, so gate
        with ``not margin > x``.
    """
    y = np.asarray(y, dtype=np.float64)
    n_o = np.asarray(n_o, dtype=np.float64)
    oc = (y * (n_o * np.asarray(carbon_mask, dtype=np.float64))[None, :]).sum()
    oo = (y * (n_o * np.asarray(o_only_mask, dtype=np.float64))[None, :]).sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.log(1.0 + oo / oc))


def _check_extras_act(chem_extras: tuple[str, ...], elem: SimpleNamespace) -> None:
    """Refuse an optional theta entry that moves no element of the network, which would be a flat dimension."""
    if "s_o" in chem_extras and "S" not in {e for e, _ in elem.pairs}:
        raise ValueError(
            "chem_extras has 's_o' but the network carries no sulfur, so the entry would change nothing: drop 's_o' "
            "or use a sulfur network."
        )


def _build_elemental(compo: np.ndarray, sidx: dict[str, int], y0_np: np.ndarray, ni: int) -> SimpleNamespace:
    """Build the theta targets and the projection for one network, from the baseline column ``y0_np``.

    Targets are ratios to elemental H; absolute densities follow from sum_i n_i = M. Returns a namespace of closures
    that share the tables built here.
    """
    metal_cols = [constants.ATOM_COLS[a] for a in ("O", "C", "N", "S")]
    # Not an exact elemental direction (bound H scales along, 0.6% per e-fold of Z at 10x solar): the repair removes it.
    metal_mask = jnp.asarray((compo[:, metal_cols].sum(axis=1) > 0).astype(np.float64))
    n_o, n_c, n_s = (np.asarray(compo[:, constants.ATOM_COLS[e]], dtype=np.float64) for e in ("O", "C", "S"))
    sulfur_mask = jnp.asarray((n_s > 0).astype(np.float64))
    # The carbon knob moves the C carriers that hold no S, and a decrease gives the oxygen they release to the O
    # carriers that hold no C and no S, so the C/O step never moves sulfur (CS2 can hold most of it).
    nO_per_species = jnp.asarray(n_o)
    o_only_mask = jnp.asarray(((n_o > 0) & (n_c == 0) & (n_s == 0)).astype(np.float64))
    c_no_s_mask = jnp.asarray(((n_c > 0) & (n_s == 0)).astype(np.float64))
    n_s_per_species = jnp.asarray(n_s)
    has_sulfur = bool(n_s.sum() > 0)
    if has_sulfur and "H2S" not in sidx:
        raise ValueError("the network carries sulfur but no H2S, which takes a sulfur increase: use a network with H2S")
    h2s_unit = jnp.zeros(ni, dtype=jnp.float64).at[sidx["H2S"]].set(1.0) if has_sulfur else None
    if "CH4" not in sidx:
        raise ValueError("the network has no CH4, which takes a carbon increase: use a network with CH4")
    ch4_unit = jnp.zeros(ni, dtype=jnp.float64).at[sidx["CH4"]].set(1.0)
    n_c_no_s = jnp.asarray(n_c) * c_no_s_mask
    present = [(e, sps) for e, sps in constants.ELEMENTAL_REPAIR if compo[:, constants.ATOM_COLS[e]].sum() > 0]
    unrepaired = [e for e, sps in present if not any(sp in sidx for sp in sps)]
    if unrepaired:
        raise ValueError(
            f"the network carries {unrepaired} but none of their repair species "
            f"({dict(constants.ELEMENTAL_REPAIR)}), so their theta targets cannot be met. Use a network that has "
            "them, or extend constants.ELEMENTAL_REPAIR."
        )
    if absent := sorted({"C", "O"} - {e for e, _ in present}):
        raise ValueError(f"the network carries no {absent}: c_o is C/O at fixed O; use a network with C and O.")
    elem_pairs = [(e, tuple(sp for sp in sps if sp in sidx)) for e, sps in present]
    _elem_cols = [constants.ATOM_COLS["H"]] + [constants.ATOM_COLS[e] for e, _ in elem_pairs]
    # (ni, 1 + nrep) atoms per molecule, for H and the elements present.
    E_np = np.asarray(compo[:, _elem_cols], dtype=np.float64)
    E_mat = jnp.asarray(E_np)
    # The group totals are explicit adds: a contraction over species would let XLA reorder the sum between routes.
    rep_cols = np.asarray([sidx[sp] for _, sps in elem_pairs for sp in sps], dtype=np.int64)
    rep_group = np.asarray([k for k, (_, sps) in enumerate(elem_pairs) for _ in sps], dtype=np.int64)
    rep_slots = [np.flatnonzero(rep_group == k).tolist() for k in range(len(elem_pairs))]
    A0 = y0_np @ E_np  # (nz, 1 + nrep), layer sums with no dz weight
    A0 = A0.sum(axis=0)
    missing = [sp for _, sps in constants.ELEMENTAL_REPAIR for sp in sps if sp not in sidx]
    R0_ratios = A0[1:] / A0[0]
    # He fixed; O and N x Z; C x Z e^c_o; S x Z e^s_o.
    _zk = np.asarray([0.0 if e == "He" else 1.0 for e, _ in elem_pairs])
    _ck = np.asarray([1.0 if e == "C" else 0.0 for e, _ in elem_pairs])
    _sk = np.asarray([1.0 if e == "S" else 0.0 for e, _ in elem_pairs])
    zscale_kind = jnp.asarray(_zk)
    cscale_kind = jnp.asarray(_ck)
    sscale_kind = jnp.asarray(_sk)
    R0_j = jnp.asarray(R0_ratios)
    _names = [e for e, _ in elem_pairs]

    def _targets(lnZ: Array | float, c_o: Array | float, s_o: Array | float) -> Array:
        """Return the column ratios to H for one composition, [nrep]."""
        return R0_j * jnp.exp(lnZ * zscale_kind + c_o * cscale_kind + s_o * sscale_kind)

    logger.info(
        "[chem] elemental mode: exact column ratios to H via repair species %s%s; baseline C/O = %.4f",
        [sp for _, sp in elem_pairs],
        f" (absent: {missing})" if missing else "",
        A0[1 + _names.index("C")] / A0[1 + _names.index("O")],
    )

    def co_bz_margin(y: ArrayLike) -> float:
        """Return ``bz_margin`` on the column ``y``, over the C carriers the carbon knob moves."""
        return bz_margin(y, nO_per_species, c_no_s_mask, o_only_mask)

    rep_cols_j = jnp.asarray(rep_cols)
    rep_group_j = jnp.asarray(rep_group)

    def _elemental_project(
        y_in: Array, M: Array, lnZ: Array | float, c_o: Array | float, s_o: Array | float
    ) -> tuple[Array, Array]:
        """Renormalize to sum_i n_i = M and repair the column ratios to the theta targets.

        Returns ``(y, min_adj)``: the residual is ~1e-15 relative (``audit_init`` measures it), and ``min_adj`` is the
        smallest repair factor, which must stay > 0 for a physical column.
        """
        targets = _targets(lnZ, c_o, s_o)  # (nrep,)
        y = y_in * (M / jnp.sum(y_in, axis=1))[:, None]
        min_adj = jnp.asarray(1.0, dtype=jnp.float64)
        for _ in range(constants.ELEMENTAL_REPAIR_ITERS):
            A = jnp.einsum("zi,ie->e", y, E_mat)  # [H, e1..] column totals
            col_tot = jnp.sum(y[:, rep_cols_j], axis=0)  # adjuster columns
            Bs = E_mat[rep_cols_j, :].T * col_tot[None, :]  # per adjuster species
            cols = []
            for slots in rep_slots:  # (1+nrep, nrep) per group
                b = Bs[:, slots[0]]
                for j in slots[1:]:
                    b = b + Bs[:, j]
                cols.append(b)
            B = jnp.stack(cols, axis=1)
            Msys = B[1:, :] - targets[:, None] * B[0:1, :]
            rhs = targets * A[0] - A[1:]
            alpha = jnp.linalg.solve(Msys, rhs)  # (nrep,) additive factors
            min_adj = jnp.minimum(min_adj, jnp.min(1.0 + alpha))
            scale_vec = jnp.ones(ni, dtype=jnp.float64).at[rep_cols_j].set(1.0 + alpha[rep_group_j])
            y = y * scale_vec[None, :]
            y = y * (M / jnp.sum(y, axis=1))[:, None]
        return y, min_adj

    def _guess_y0(
        lnZ: Array | float,
        c_o: Array | float,
        s_o: Array | float,
        warm_y: Array,
        lnZ_ref: Array | float,
        c_o_ref: Array | float,
        s_o_ref: Array | float,
    ) -> Array:
        """Return the mask-scaled guess from a converged column, applying only the composition increments.

        A lower S/O scales the S-bearing species; a higher one adds each layer's sulfur increment as H2S, so no carbon
        moves with it. A lower C/O scales the carbon carriers and gives their oxygen to the O-only carriers; a higher
        one adds each layer's carbon increment as CH4, so no oxygen moves and the guess is non-negative at any C/O.
        """
        # A where, not a minimum: at a zero increment the whole tangent goes through the decrease branch.
        c_o_up = jnp.where(c_o - c_o_ref > 0.0, c_o - c_o_ref, 0.0)
        c_o_inc = jnp.where(c_o - c_o_ref > 0.0, 0.0, c_o - c_o_ref)
        s_o_inc = s_o - s_o_ref
        base = warm_y * jnp.exp(jnp.minimum(s_o_inc, 0.0) * sulfur_mask)[None, :]
        # One b for the column keeps its O total (b >= 1); the guard keeps 0/0 out of a column with no O-only carrier.
        o_in_c = (base * (nO_per_species * c_no_s_mask)[None, :]).sum()
        o_free = (base * (nO_per_species * o_only_mask)[None, :]).sum()
        b = 1.0 + (1.0 - jnp.exp(c_o_inc)) * o_in_c / jnp.where(o_free > 0.0, o_free, 1.0)
        cofac = jnp.where(o_only_mask[None, :] > 0, b, jnp.where(c_no_s_mask[None, :] > 0, jnp.exp(c_o_inc), 1.0))
        y = base * cofac
        y = y + ((y * n_c_no_s[None, :]).sum(axis=1) * jnp.expm1(c_o_up))[:, None] * ch4_unit[None, :]
        if h2s_unit is not None:
            s_layer = (y * n_s_per_species[None, :]).sum(axis=1)
            y = y + (s_layer * jnp.expm1(jnp.maximum(s_o_inc, 0.0)))[:, None] * h2s_unit[None, :]
        return y * jnp.exp((lnZ - lnZ_ref) * metal_mask)[None, :]

    return SimpleNamespace(
        targets=_targets,
        project=_elemental_project,
        guess=_guess_y0,
        margin=co_bz_margin,
        pairs=elem_pairs,
        E_np=E_np,
        R0_ratios=R0_ratios,
        names=_names,
        kinds=(_zk, _ck, _sk),
    )
