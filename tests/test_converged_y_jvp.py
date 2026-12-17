"""``converged_y_jvp``: D directions in one stacked tangent, not D calls.

The stacked ``(D, n_theta)`` tangent integrates the primal once for all D; direction d of the stack must be the same
derivative the single-direction call returns.

``count_min = count_max = K`` pins every run at exactly K+1 accepted steps, so the stacked and single runs stop at the
same primal state; otherwise the two derivatives are of different functions. A second model leaves the endpoint free, so
there the tangent certificate decides when the run stops.

Cheap profile: nz=20, photochemistry off. Full tier (``VULCAN_FORWARD_RUN_FULL=1``): compiling the tangent runner takes
2 min per tangent shape. The free-endpoint model runs the production step cap: with ``dt_max`` left at the engine's
1e15 s its warm jvp can run to the cap with a diverged tangent (notes "Convergence certificate").
"""

from __future__ import annotations

import importlib.util
import os

import numpy as np
import pytest

# Import order: skip via find_spec, never importorskip("exojax"); vulcan_chem before jax.
if importlib.util.find_spec("vulcan3") is None:
    pytest.skip("vulcan3 not installed (light-CI environment)", allow_module_level=True)

from vulcan_forward import vulcan_chem

import jax
import jax.numpy as jnp

pytestmark = pytest.mark.skipif(
    os.environ.get("VULCAN_FORWARD_RUN_FULL") != "1", reason="full tier: set VULCAN_FORWARD_RUN_FULL=1"
)

K = 40
# The chemistry every test here solves: the 2025 sulfur network on the WASP-39 b config.
CHEM_ID = {
    "network": "thermo/SNCHO_photo_network_2025.txt",
    "atom_list": ["H", "O", "C", "N", "S"],
    "vulcan_cfg_name": "W39b",
}
PROFILE = {**CHEM_ID, "use_photo": False, "yconv_cri": 1.0e-2, "nz": 20, "count_min": K, "count_max": K}
THETA = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
# [lnZ, c_o, lnKzz, T-offset]: unit directions in lnZ and in the T offset.
DIRS = np.eye(4, dtype=np.float64)[[0, 3]]
MIX_FLOOR = 1.0e-10  # cells below this carry no observable and no certificate
REL_MAX = 6.2e-8  # 10x the measured 6.2e-9
TL_REL_MAX = REL_MAX  # tangent_longdy: 2.9e-10 and 4.3e-9 measured


@pytest.fixture(scope="module")
def runs():
    """One stacked call and one call per direction, same theta, same endpoint."""
    chem = vulcan_chem.build_chem_model(PROFILE)
    th = jnp.asarray(THETA)
    y_s, dy_s, cd_s = chem.converged_y_jvp(th, jnp.asarray(DIRS))
    singles = [chem.converged_y_jvp(th, jnp.asarray(DIRS[d])) for d in range(DIRS.shape[0])]
    return np.asarray(y_s), np.asarray(dy_s), cd_s, singles


def test_stacked_directions_reproduce_the_single_direction_tangents(runs):
    y_s, dy_s, cd_s, singles = runs
    assert dy_s.shape == (DIRS.shape[0], *y_s.shape)

    mix = y_s / y_s.sum(axis=1, keepdims=True)
    obs = mix > MIX_FLOOR
    for d, (y_1, dy_1, cd_1) in enumerate(singles):
        assert np.array_equal(y_s, np.asarray(y_1)), f"direction {d}: the stacked call integrated a different primal"
        assert int(np.asarray(cd_1.accept_count)) == int(np.asarray(cd_s.accept_count)) == K + 1
        b = np.asarray(dy_1)
        rel = np.abs(dy_s[d] - b) / np.maximum(np.abs(b), 1e-300)
        print(
            f"[dir {d}] stacked-vs-single over {int(obs.sum())} cells > "
            f"{MIX_FLOOR:g} VMR: max rel {rel[obs].max():.3e}, median "
            f"{np.median(rel[obs]):.3e}",
            flush=True,
        )
        assert rel[obs].max() < REL_MAX

    tl_s = float(cd_s.tangent_longdy)
    tl_max = max(float(cd_1.tangent_longdy) for _y, _dy, cd_1 in singles)
    print(f"[tangent_longdy] stacked {tl_s:.12g} vs max of the singles {tl_max:.12g}", flush=True)
    assert abs(tl_s - tl_max) / tl_max < TL_REL_MAX


# The endpoint is free here: count_min is low enough that the certificate, not
# the floor, ends a warm continuation, and count_max far above any exit.
SETTLE_PROFILE = {
    **CHEM_ID,
    "use_photo": False,
    "yconv_cri": 1.0e-2,
    "nz": 20,
    "count_min": 10,
    "count_max": 3000,
    "dt_max": 1.0e11,
}
THETA_WARM = np.array([0.3, 0.1, 0.5, 40.0], dtype=np.float64)


@pytest.fixture(scope="module")
def chem_eq():
    return vulcan_chem.build_chem_model(SETTLE_PROFILE)


def test_eq_seed_certifies_and_the_tangent_certificate_ends_the_run(chem_eq):
    """The equilibrium seed lands on the theta targets and certifies; a warm jvp then runs until its tangent settles.

    The elemental projection closes the seed to rounding. From that converged column, a warm continuation to another
    theta: the primal alone certifies at some step; with a tangent along lnZ the solver runs on until the tangent
    settles too and stops there, after the primal's own exit and before the cap, certified (``conv_normal`` carries
    ``tangent_ok``).
    """
    chem = chem_eq
    th0 = jnp.asarray(THETA)
    audit = chem.audit_init(th0)
    print(f"[eq seed] ratio_max_rel_err {audit['ratio_max_rel_err']:.3e}", flush=True)
    assert audit["ratio_max_rel_err"] < 1e-12
    y0, cd0 = chem.converged_y(th0, return_conv_diag=True)
    assert bool(cd0.conv_normal)

    th1 = jnp.asarray(THETA_WARM)
    warm = {"warm_y": y0, "lnZ_ref": float(THETA[0]), "c_o_ref": float(THETA[1])}
    _y, cd_p = chem.converged_y(th1, return_conv_diag=True, **warm)
    _y, dy, cd_j = chem.converged_y_jvp(th1, jnp.asarray(DIRS[0]), **warm)
    acc_p, acc_j = int(cd_p.accept_count), int(cd_j.accept_count)
    print(
        f"[settle] accept_count primal {acc_p} jvp {acc_j} (cap "
        f"{chem.count_max}); tangent_longdy {float(cd_j.tangent_longdy):.3e}",
        flush=True,
    )
    assert bool(cd_p.conv_normal)
    assert bool(cd_j.conv_normal)
    assert np.all(np.isfinite(np.asarray(dy)))
    assert acc_p < acc_j <= chem.count_max


MASS_STEP = 0.01  # the lnM direction, in finite-difference-step units
DLN_MIN = 1.0e-1  # max |d ln n / d lnM| over the observed cells: an order below the measured 1.76


def test_the_mass_tangent_reaches_the_certified_solve():
    """The lnM tangent at an lnM = 0 array entry: the start moves as d ln g_s = 1 and d ln Hp = -1 at the reference
    layer per unit lnM, and the certified jvp returns a finite, nonzero dy.

    Not a derivative-accuracy check: a central difference of CH4 in the mass is unstable here (notes "Geometry and
    anchors").
    """
    chem = vulcan_chem.build_chem_model(SETTLE_PROFILE, chem_extras=("lnM",))
    setup = chem.converged_y.__self__.setup
    th, e_m = jnp.zeros(5), jnp.zeros(5).at[3].set(1.0)
    (init, _atm), (d_init, _d_atm) = jax.jvp(setup.seeded_prep, (th,), (e_m,))
    ref = setup.refresh_static.pref_indx
    np.testing.assert_allclose(d_init.pv.r_gs / init.pv.r_gs, 1.0, rtol=1e-14)
    np.testing.assert_allclose(d_init.Hp[ref] / init.Hp[ref], -1.0, rtol=1e-12)
    y, dy, cd = chem.converged_y_jvp(th, MASS_STEP * e_m)
    y, dy = np.asarray(y), np.asarray(dy) / MASS_STEP
    obs = y / y.sum(axis=1, keepdims=True) > MIX_FLOOR
    dln = float(np.abs(dy[obs] / y[obs]).max())
    print(f"[mass jvp] accept_count {int(cd.accept_count)}; max |d ln n / d lnM| {dln:.3e}", flush=True)
    assert bool(cd.conv_normal)
    assert np.all(np.isfinite(dy))
    assert dln > DLN_MIN
