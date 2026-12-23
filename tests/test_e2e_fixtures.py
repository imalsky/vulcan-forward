"""Checks on the committed pRT reference fixtures, numpy only.

The e2e tests read their tolerances from each fixture's meta, so a fixture regenerated to looser numbers would still
pass them. This file runs in the light CI without exojax and pins the stats recorded in each fixture equal to the
values here (the one permitted duplication), the tolerances at 3x those stats (a [2, 4] ratio, so neither side can
drift), and the arrays finite.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).parent / "data"

# One measurement, recorded in each fixture's meta and duplicated here: the two must agree exactly.
PINNED_STATS = {
    "prt_ref_isothermal_h2o_trans.npz": {
        "n_wl": 1610,
        "arrays": ("wl_um", "prt_radius_cm"),
        "mean_ratio": 1.0000341406917026,
        "rms_pct": 0.0012825771808827554,
        "max_dev_pct": 0.004962960960619434,
    },
    "prt_ref_w39b_8species_trans.npz": {
        "n_wl": 511,
        "arrays": ("wl_um", "prt_depth_ppm"),
        "mean_ratio": 0.9992083689270073,
        "rms_pct": 0.02748532334223371,
        "max_dev_pct": 0.0728327357991887,
    },
    "prt_ref_emission_h2o.npz": {
        "n_wl": 511,
        "arrays": ("wl_um", "prt_flux_per_cm1", "prt_flux_lambda"),
        "mean_ratio": 1.0004052868780968,
        "rms_pct": 0.020925888022426987,
        "max_dev_pct": 0.05851848060187681,
    },
    "prt_ref_cont_cia_trans.npz": {
        "n_wl": 1610,
        "arrays": ("wl_um", "prt_depth_ppm", "prt_depth_lines_ppm"),
        "mean_ratio": 1.0001640857168206,
        "rms_pct": 0.008556764845931937,
        "max_dev_pct": 0.024197258783675846,
    },
    "prt_ref_cont_cia_rayleigh_trans.npz": {
        "n_wl": 1610,
        "arrays": ("wl_um", "prt_depth_ppm", "prt_depth_lines_ppm"),
        "mean_ratio": 1.0001875190146878,
        "rms_pct": 0.012574879561867154,
        "max_dev_pct": 0.03643460992686087,
    },
    "prt_ref_cont_cia_emission.npz": {
        "n_wl": 1610,
        "arrays": ("wl_um", "prt_flux_per_cm1", "prt_flux_lambda", "prt_flux_lines_per_cm1"),
        "mean_ratio": 0.9994702524880127,
        "rms_pct": 0.05154383190118808,
        "max_dev_pct": 0.1781082417189661,
    },
    "prt_ref_mir_h2o_trans.npz": {
        "n_wl": 902,
        "arrays": ("wl_um", "prt_depth_ppm", "prt_radius_cm"),
        "mean_ratio": 1.0000111401387217,
        "rms_pct": 0.0038898353026679063,
        "max_dev_pct": 0.027566231575038014,
    },
    "prt_ref_mir_h2o_emission.npz": {
        "n_wl": 902,
        "arrays": ("wl_um", "prt_flux_per_cm1", "prt_flux_lambda"),
        "mean_ratio": 1.0012389178551089,
        "rms_pct": 0.09968185742899943,
        "max_dev_pct": 0.46406908845892936,
    },
    "prt_ref_mir_cia_trans.npz": {
        "n_wl": 902,
        "arrays": ("wl_um", "prt_depth_ppm", "prt_depth_lines_ppm"),
        "mean_ratio": 0.9997396398732876,
        "rms_pct": 0.031037400876305937,
        "max_dev_pct": 0.1690355577923075,
    },
    "prt_ref_mir_cia_emission.npz": {
        "n_wl": 902,
        "arrays": ("wl_um", "prt_flux_per_cm1", "prt_flux_lambda", "prt_flux_lines_per_cm1"),
        "mean_ratio": 1.0007178269008123,
        "rms_pct": 0.07675550826260716,
        "max_dev_pct": 0.4273097080357724,
    },
    "prt_ref_mir_w39b_trans.npz": {
        "n_wl": 902,
        "arrays": ("wl_um", "prt_depth_ppm"),
        "mean_ratio": 0.9990885001767076,
        "rms_pct": 0.021284801638990065,
        "max_dev_pct": 0.17387212350045145,
    },
}
# The provenance every pRT fixture carries: the generating script (path and text), the configuration, the opacity files
# and the estimator behind it.
META_KEYS = (
    "case",
    "prt_version",
    "generated",
    "opacity",
    "config",
    "estimator",
    "prt_script",
    "prt_script_text",
    "exo_method",
    "bundle_record",
    "stats",
    "tol",
)


@pytest.mark.parametrize("name", sorted(PINNED_STATS))
def test_fixture_is_the_pinned_verification(name):
    pin = PINNED_STATS[name]
    z = np.load(DATA / name)
    meta = json.loads(bytes(np.asarray(z["meta"])))
    missing = [k for k in META_KEYS if k not in meta]
    assert not missing, f"{name}: meta missing {missing}"
    assert meta["prt_version"] == "3.4.0"
    for arr in pin["arrays"]:
        a = np.asarray(z[arr])
        assert a.shape == (pin["n_wl"],), (name, arr, a.shape)
        assert np.all(np.isfinite(a)), (name, arr)
    assert np.all(np.diff(np.asarray(z["wl_um"])) > 0), name
    st, tol = meta["stats"], meta["tol"]
    for key in ("mean_ratio", "rms_pct", "max_dev_pct"):
        assert st[key] == pytest.approx(pin[key], rel=1e-9), (name, key)
    for key in ("rms_pct", "max_dev_pct", "max_abs_dev_from_unity_pct"):
        assert 2.0 <= tol[key] / st[key] <= 4.0, (name, key)


@pytest.mark.parametrize(
    "name",
    [
        "prt_ref_emission_h2o.npz",
        "prt_ref_cont_cia_emission.npz",
        "prt_ref_mir_h2o_emission.npz",
        "prt_ref_mir_cia_emission.npz",
    ],
)
def test_emission_fixture_unit_conversion_is_recorded_and_consistent(name):
    """The pRT flux is stored both ways, and the per-cm^-1 array is the per-cm-wavelength array over nu_tilde^2.

    Dividing by c instead, the unit trap the fixture's meta records, is wrong by ~1e18.
    """
    z = np.load(DATA / name)
    nutilde = 1.0e4 / np.asarray(z["wl_um"])
    want = np.asarray(z["prt_flux_lambda"]) / nutilde**2
    assert np.allclose(np.asarray(z["prt_flux_per_cm1"]), want, rtol=1e-12)
    meta = json.loads(bytes(np.asarray(z["meta"])))
    assert "nu_tilde^2" in meta["units"]


def test_exok_fixture_carries_its_provenance():
    """The exo_k oracle fixture, asserted against the real tables in test_exomolop, keeps its version and script."""
    meta = json.loads(bytes(np.asarray(np.load(DATA / "exok_ref_overlap.npz")["meta"])))
    assert meta["exo_k_version"] == "1.3.1"
    assert meta["script_text"].strip()
    assert "RandOverlap" in meta["script_text"]
    assert meta["molecules"] == ["H2O", "CO2", "CH4"]
    assert set(meta["vmr"]) == set(meta["tables"]) == set(meta["molecules"])
