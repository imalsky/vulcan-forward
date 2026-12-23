"""``T_cross_sp``: the photolysis cross sections follow the proposal's temperature, layer by layer.

vulcan3 builds these arrays once, at the build's own temperatures, and ``_prep`` replaces them for every proposal. The
reference is vulcan3's own per-layer interpolation run at the proposal's temperatures.
"""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest

# Import order: skip via find_spec, never importorskip("exojax"); vulcan_chem before jax.
if importlib.util.find_spec("vulcan3") is None:
    pytest.skip("vulcan3 not installed (light-CI environment)", allow_module_level=True)

from vulcan_forward import vulcan_chem

import jax
import jax.numpy as jnp

HOT = ["CO2", "H2O", "SH"]
PROFILE = {
    "network": "thermo/SNCHO_photo_network_2025.txt",
    "atom_list": ["H", "O", "C", "N", "S"],
    "vulcan_cfg_name": "W39b",
    "use_photo": True,
    "yconv_cri": 1.0e-2,
    "nz": 20,
    "cfg_overrides": {"T_cross_sp": HOT},
}
# K: outside every file, on a CO2, an SH and an H2O file's own temperature (where a value can jump), and between files.
LAYER_T = np.array(
    [100, 150, 160, 299.9, 300, 301, 423, 500, 573, 640, 750, 800, 801, 1000, 1100, 1160, 1540, 2200, 2990, 3500.0]
)


def test_the_arrays_equal_vulcan3s_at_the_proposals_temperatures(monkeypatch):
    """Any layer temperature gets the arrays vulcan3 itself would build there, and a proposal gets its own."""
    from vulcan3 import photo_setup
    from vulcan3.state import _cfg_overlay

    # The reference is taken inside the build, where vulcan3's setup containers are complete.
    kept = {}
    build = vulcan_chem._layer_cross_sections

    def with_reference(cfg, var, static):
        with _cfg_overlay(cfg):
            kept["ref"] = photo_setup._build_photo_static_dense(var, SimpleNamespace(Tco=LAYER_T))
        kept["table"] = build(cfg, var, static)
        return kept["table"]

    monkeypatch.setattr(vulcan_chem, "_layer_cross_sections", with_reference)
    chem = vulcan_chem.build_chem_model(PROFILE)
    ref, table = kept["ref"], kept["table"]
    assert ref.absp_T_sp == tuple(HOT)
    absp, branch = table.at(jnp.asarray(LAYER_T))
    np.testing.assert_allclose(absp, ref.absp_T_cross, rtol=1e-10, atol=1e-60)
    np.testing.assert_allclose(branch, ref.cross_J_T, rtol=1e-10, atol=1e-60)

    # The slope at a file's own temperature is the one of the interval above it.
    T, h = jnp.asarray([300.0, 500.0, 800.0]), 1.0e-4
    (y, _), (dy, _) = jax.jvp(table.at, (T,), (jnp.ones(3),))
    np.testing.assert_allclose(dy, (table.at(T + h)[0] - y) / h, rtol=1e-5, atol=1e-6 * np.abs(y).max() / 100.0)

    at_build, hotter = (chem.prep_pv(jnp.asarray([0.0, 0.0, 0.0, dT])) for dT in (0.0, 150.0))
    want = table.at(jnp.asarray(chem.T_base) + 150.0)
    np.testing.assert_array_equal(hotter.p_absp_T_cross, want[0])
    np.testing.assert_array_equal(hotter.p_cross_J_T, want[1])
    assert not np.allclose(at_build.p_absp_T_cross, want[0], rtol=0.1, atol=0.0)


def test_off_is_the_room_temperature_model_and_photochemistry_off_is_refused():
    """An empty list builds no table and no per-layer array; a list nothing would read is an error."""
    chem = vulcan_chem.build_chem_model({**PROFILE, "cfg_overrides": {"T_cross_sp": []}})
    pv = chem.prep_pv(jnp.asarray([0.0, 0.0, 0.0, 0.0]))
    assert pv.p_absp_T_cross.shape[0] == pv.p_cross_J_T.shape[0] == 0
    with pytest.raises(ValueError, match="has no effect with use_photo=False"):
        vulcan_chem.build_chem_model({**PROFILE, "use_photo": False})
