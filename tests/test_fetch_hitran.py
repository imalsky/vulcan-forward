"""The HITRAN-built k-table, against known answers.

The kernel's band means match a direct Voigt sum on synthetic lines. The installed CS2 table matches HAPI's line-by-line
cross section (tests/data/hitran_cs2_hapi_ref.npz, written by tools/hitran_reference.py), puts its strongest bands where
the laboratory spectrum has them, and passes the engine's loader. The download accepts hitran.org's one known short
stream and no other. The tests that need the installed table skip when it is absent.
"""

from __future__ import annotations

import http.client
import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import pytest

if importlib.util.find_spec("exojax") is None:
    pytest.skip("exojax not installed (light-CI environment)", allow_module_level=True)
if importlib.util.find_spec("h5py") is None:
    pytest.skip("h5py not installed", allow_module_level=True)

from vulcan_forward import vulcan_chem  # noqa: F401  # vulcan_chem first: the import order is the contract

from scipy.special import voigt_profile

from vulcan_forward import constants, exomolop, fetch_hitran

DATA = Path(__file__).parent / "data"
C2_CM_K = 1.4387769  # second radiation constant hc/k, cm K
C_CM_S = 2.99792458e10
K_B, AMU = 1.380649e-16, 1.66053907e-24  # erg/K, g


def _split_quadrature() -> tuple[np.ndarray, np.ndarray]:
    """Return the 8 + 8 Gauss-Legendre split of petitRADTRANS on [0, 0.9] and [0.9, 1]."""
    x, w = np.polynomial.legendre.leggauss(8)
    g = np.concatenate([0.45 * (x + 1.0), 0.9 + 0.05 * (x + 1.0)])
    return g, np.concatenate([0.45 * w, 0.05 * w])


def _record(nu: float, sw: float, gamma_air: float, elower: float, n_air: float) -> str:
    """One HITRAN .par record of the principal CS2 isotopologue (gamma_air is F5.4: no leading zero)."""
    gair = f"{gamma_air:.4f}"[1:]
    return f"{53:2d}1{nu:12.6f}{sw:10.3E}{1.0:10.3E}{gair}{0.1:5.3f}{elower:10.4f}{n_air:4.2f}".ljust(160)


def test_parse_reads_the_fixed_columns_and_refuses_other_records():
    text = _record(2001.25, 3.0e-21, 0.0706, 512.5, 0.74) + "\n" + _record(2002.5, 1.0e-22, 0.08, 10.0, 0.6) + "\n"
    lines = fetch_hitran.parse_par(text, 53, (131, 132))
    assert lines.nu.tolist() == [2001.25, 2002.5]
    assert (lines.sw[0], lines.gamma_air[0], lines.elower[0]) == (3.0e-21, 0.0706, 512.5)
    assert (lines.n_air.tolist(), lines.iso.tolist()) == ([0.74, 0.6], [1, 1])
    with pytest.raises(ValueError, match="not 160 characters"):
        fetch_hitran.parse_par(text + "short\n", 53, (131,))
    with pytest.raises(ValueError, match="molecules"):
        fetch_hitran.parse_par(text, 46, (461,))
    with pytest.raises(ValueError, match="not requested"):
        fetch_hitran.parse_par(text, 53, (132,))


def test_band_means_match_a_direct_voigt_sum():
    """Synthetic lines in and around three bands at 1000 K and 0.1 bar: each band's k(g) equals that of a direct
    per-line Voigt sum with the same strengths, widths and 25 cm^-1 cut, sampled at the same points and sorted the same
    way, so the check is on the cross section, not the quadrature. Tolerance is about 3x the measured gap.
    """
    rng = np.random.default_rng(1)
    edges = 2000.0 * np.exp(np.arange(4) / 1000.0)
    nu0 = rng.uniform(edges[0] - 5.0, edges[-1] + 5.0, 40)
    rows = [
        _record(n, s, ga, el, na)
        for n, s, ga, el, na in zip(
            nu0,
            10.0 ** rng.uniform(-23, -20, 40),
            rng.uniform(0.06, 0.11, 40),
            rng.uniform(0.0, 3000.0, 40),
            rng.uniform(0.6, 0.77, 40),
            strict=True,
        )
    ]
    lines = fetch_hitran.parse_par("\n".join(rows) + "\n", 53, (131,))
    t, p = 1000.0, 0.1
    g, w = _split_quadrature()
    molmass = 75.94414  # 12C32S2, amu
    k = fetch_hitran.k_coefficients(lines, edges, np.array([t]), np.array([p]), g, molmass=molmass)[0, 0]

    qr = fetch_hitran._partition_ratio(lines, t)
    s_t = (
        lines.sw
        / qr
        * np.exp(-C2_CM_K * lines.elower * (1.0 / t - 1.0 / 296.0))
        * (1.0 - np.exp(-C2_CM_K * lines.nu / t))
        / (1.0 - np.exp(-C2_CM_K * lines.nu / 296.0))
    )
    sigma = lines.nu / C_CM_S * np.sqrt(K_B * t / (molmass * AMU))
    gamma = lines.gamma_air * (p / 1.01325) * (296.0 / t) ** lines.n_air + lines.a / (4.0 * np.pi * C_CM_S)
    m = constants.HITRAN_XS_POINTS_PER_BAND
    cum = (np.arange(m) + 0.5) / m
    for b in range(3):
        x = edges[b] * (edges[b + 1] / edges[b]) ** cum
        d = x[:, None] - lines.nu[None, :]
        xs = np.where(np.abs(d) < constants.HITRAN_WING_CM1, voigt_profile(d, sigma, gamma), 0.0) @ s_t
        want = np.interp(g, cum, np.sort(xs))
        assert np.max(np.abs(k[b] / want - 1.0)) < 1e-2, b  # measured 3.2e-3
        assert abs((k[b] @ w) / (want @ w) - 1.0) < 1e-3, b  # measured 2.8e-4
    assert np.all(np.diff(k, axis=-1) >= 0.0)


class _ShortResponse(io.BytesIO):
    """A response that declares ``declared`` bytes and ends early, as http.client reports it."""

    def __init__(self, body: bytes, declared: int) -> None:
        super().__init__(body)
        self.headers = {"Content-Length": str(declared)}

    def read(self, *_a):
        body = super().read()
        raise http.client.IncompleteRead(body, int(self.headers["Content-Length"]) - len(body))

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def test_a_corrupt_provenance_record_is_refused_before_the_build(tmp_path, monkeypatch):
    """The CS2 build takes about 35 minutes: a record that cannot be updated must stop it before the download."""
    (tmp_path / "exomolop").mkdir()
    (tmp_path / "exomolop" / "provenance.json").write_text("{not json")
    monkeypatch.setattr(fetch_hitran.paths, "ensure_layout", lambda: tmp_path)
    monkeypatch.setattr(fetch_hitran.paths, "exomolop_dir", lambda: tmp_path / "exomolop")

    def no_download(*_a, **_k):
        raise AssertionError("the record must be checked before any download")

    monkeypatch.setattr(fetch_hitran, "_download", no_download)
    with pytest.raises(RuntimeError, match="not valid JSON"):
        fetch_hitran.fetch(["CS2"])


def test_the_record_is_read_again_after_the_build_and_a_bare_table_is_flagged(tmp_path, monkeypatch, capsys):
    """A record another fetch writes during the long build survives; a table with no record says so; a damaged peer is
    named.
    """
    from test_exomolop import _write

    root = tmp_path / "exomolop"
    root.mkdir()
    peer = root / "H2O.ktable.h5"
    _write(peer)
    prov = root / "provenance.json"
    prov.write_text(json.dumps({"H2O": {"dataset": "POKAZATEL"}}))
    monkeypatch.setattr(fetch_hitran.paths, "ensure_layout", lambda: tmp_path)
    monkeypatch.setattr(fetch_hitran.paths, "exomolop_dir", lambda: root)

    class Lines:
        nu = np.array([1500.0, 1600.0])
        elower = np.array([1.0, 2.0])

    def build_while_another_fetch_records_co2(_lines, edges, t, p, samples, **_kw):
        record = json.loads(prov.read_text())
        prov.write_text(json.dumps({**record, "CO2": {"dataset": "Dozen"}}))
        return np.zeros((p.size, t.size, edges.size - 1, samples.size))

    monkeypatch.setattr(fetch_hitran, "_download", lambda _m: ("https://hitran/x", "text"))
    monkeypatch.setattr(fetch_hitran, "parse_par", lambda *_a: Lines())
    monkeypatch.setattr(fetch_hitran, "k_coefficients", build_while_another_fetch_records_co2)
    monkeypatch.setattr(fetch_hitran, "_check_built", lambda *_a: None)
    fetch_hitran.fetch(["CS2"])
    assert sorted(json.loads(prov.read_text())) == ["CO2", "CS2", "H2O"]

    prov.write_text(json.dumps({"H2O": {}}))
    capsys.readouterr()
    fetch_hitran.fetch(["CS2"])
    assert "NO provenance record" in capsys.readouterr().out

    peer.write_bytes(b"truncated")
    with pytest.raises(RuntimeError, match=r"installed table .*H2O\.ktable\.h5 cannot be read"):
        fetch_hitran._peer_grid(root, root / "CS2.ktable.h5")


@pytest.mark.parametrize(("extra", "ok"), [(2, True), (5, False)])
def test_download_accepts_only_the_one_byte_per_record_shortfall(monkeypatch, extra, ok):
    body = (_record(2001.0, 1e-21, 0.07, 0.0, 0.7) + "\n" + _record(2002.0, 1e-21, 0.07, 0.0, 0.7) + "\n").encode()
    serve = lambda *_a, **_k: _ShortResponse(body, len(body) + extra)  # noqa: E731  # a one-line stub of urlopen
    monkeypatch.setattr(fetch_hitran.urllib.request, "urlopen", serve)
    if ok:
        assert fetch_hitran._download("CS2")[1] == body.decode()
    else:
        with pytest.raises(RuntimeError, match="shortfall"):
            fetch_hitran._download("CS2")


# Against the installed table, when it is there.


def _need_cs2():
    try:
        path = exomolop.table_path("CS2")
    except RuntimeError:  # no data root configured
        pytest.skip("no $VULCAN_FORWARD_DATA configured")
    if not path.exists():
        pytest.skip(f"no CS2 table at {path} (python -m vulcan_forward.fetch_hitran --molecules CS2)")


def _band_mean(lo: float, hi: float, t: float, p: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the table's band edges and quadrature band-mean cross section over [lo, hi] cm^-1 at a grid node."""
    k, grid = exomolop._read_bands("CS2", lo, hi)
    it, ip = int(np.argmin(np.abs(grid["t"] - t))), int(np.argmin(np.abs(grid["p"] - p)))
    assert grid["t"][it] == t
    assert grid["p"][ip] == pytest.approx(p, rel=1e-12)
    return grid["bin_edges"], k[ip, it] @ grid["weights"]


def test_table_matches_hapi_line_by_line():
    """HAPI's Voigt sum from the same lines, nu3 and nu1 + nu3 windows, 1000 K and 0.1 bar, put through the table's
    k(g) rule and quadrature: the band means agree within about 3x the measured gap (notes "HITRAN-built CS2 table").
    """
    _need_cs2()
    with np.load(DATA / "hitran_cs2_hapi_ref.npz") as f:
        ref = dict(f)
    meta = json.loads(str(ref["meta"]))
    rel = []
    for e, want in zip(ref["edges"], ref["band_mean_quadrature"], strict=True):
        edges, got = _band_mean(e[0], e[-1], meta["t_k"], meta["p_bar"])
        np.testing.assert_allclose(edges, e, rtol=1e-12)
        rel.append(got / want - 1.0)
    rel = np.abs(np.concatenate(rel))
    assert rel.max() < 2.5e-2, rel.max()  # measured 8.4e-3
    assert np.median(rel) < 2e-3, np.median(rel)  # measured 5.4e-4


def test_strongest_bands_sit_where_the_laboratory_spectrum_has_them():
    """At 300 K and 1 mbar the strongest R = 100 band of 1-15 um is nu3 near 1535 cm^-1 (6.5 um), and the strongest
    outside it is nu1 + nu3 near 2185 cm^-1 (4.6 um). Measured: 1536 and 2184 cm^-1. At 1000 K both sit lower, at 1516
    and 2150 cm^-1.
    """
    _need_cs2()
    edges, kbar = _band_mean(constants.WIDE_BAND_NU_MIN, constants.WIDE_BAND_NU_MAX, 300.0, 1.0e-3)
    centres = np.sqrt(edges[:-1] * edges[1:])
    smooth = np.convolve(kbar, np.ones(11) / 11.0, mode="same")
    assert 1515.0 < centres[np.argmax(smooth)] < 1555.0
    away = np.abs(centres - 1535.0) > 200.0
    assert 2165.0 < centres[away][np.argmax(smooth[away])] < 2205.0


def test_table_passes_the_loader_and_records_its_source():
    _need_cs2()
    pack = exomolop.load_tables(["CS2", "CS"], 1400.0, 2400.0, verbose=False)
    assert set(pack.logk) == {"CS2", "CS"}
    rec = exomolop.provenance()["CS2"]
    assert (rec["dataset"], rec["natural_abundance"]) == (fetch_hitran.EDITION, True)
    assert rec["line_list_t_k"] == fetch_hitran.LINE_LIST_T_K
    assert exomolop.table_info("CS2")["grid_sha256"] == exomolop.table_info("CS")["grid_sha256"]
