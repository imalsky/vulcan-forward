"""Build a k-table from HITRAN lines for a species ExoMolOP lacks; an offline step, never run from the RT path.

    python -m vulcan_forward.fetch_hitran --molecules CS2

Downloads every isotopologue's lines from HITRAN's public line-by-line API, computes the cross section on the band,
temperature and pressure grids of the ExoMolOP tables already installed, and writes ``<MOL>.ktable.h5`` in their
petitRADTRANS layout with an entry in ``provenance.json``. HITRAN tabulates lines at 296 K, so the table misses the hot
bands of a hot atmosphere. About 35 minutes for CS2 with 8 workers on 16 CPUs. An existing table is left alone.
docs/method.md "HITRAN-built tables".
"""

from __future__ import annotations

import argparse
import datetime as dt
import functools
import hashlib
import http.client
import json
import multiprocessing
import sys
import time
import urllib.request
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from importlib.metadata import version
from typing import TYPE_CHECKING, Any

import numpy as np

from vulcan_forward import constants, exomolop, paths

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

__all__ = ["HitranLines", "fetch", "k_coefficients", "main", "parse_par"]

_NET_ERRORS = (http.client.HTTPException, OSError)
API = "https://hitran.org/lbl/api"
DOWNLOAD_TIMEOUT_S = 600  # socket timeout while streaming about 160 MB of lines
EDITION = "HITRAN2024"  # the edition hitran.org serves; its paper below
EDITION_DOI = "10.1016/j.jqsrt.2026.109807"  # Gordon et al. 2026, JQSRT, 109807
LINE_LIST_T_K = 296.0  # HITRAN's reference temperature for every intensity
# HITRAN molecule number, global isotopologue ids (all of them, so the intensities, which HITRAN scales by each
# isotopologue's terrestrial abundance, sum to the natural-abundance cross section), and the principal isotopologue.
_SPECIES = {"CS2": (53, (131, 132, 133, 134), "12C-32S2")}
_PAR_CHARS = 160  # one HITRAN .par record

# Column slices of a .par record: molecule, local isotopologue, wavenumber (cm^-1), intensity at 296 K (cm/molecule),
# Einstein A (s^-1), air-broadened and self-broadened half widths (cm^-1/atm), lower-state energy (cm^-1) and the
# temperature exponent of the air width.
_FIELDS = {
    "mol": (0, 2),
    "iso": (2, 3),
    "nu": (3, 15),
    "sw": (15, 25),
    "a": (25, 35),
    "gamma_air": (35, 40),
    "gamma_self": (40, 45),
    "elower": (45, 55),
    "n_air": (55, 59),
}


@dataclass(frozen=True)
class HitranLines:
    """One species' HITRAN lines, every array of shape [n_line].

    Attributes
    ----------
    molecule : int
        HITRAN molecule number.
    iso : numpy.ndarray
        Local isotopologue number, from 1.
    nu : numpy.ndarray
        Line centre, cm^-1.
    sw : numpy.ndarray
        Intensity at 296 K, cm/molecule, scaled by the isotopologue's abundance.
    a : numpy.ndarray
        Einstein A, s^-1.
    gamma_air, gamma_self : numpy.ndarray
        Pressure half widths at 296 K, cm^-1/atm.
    elower : numpy.ndarray
        Lower-state energy, cm^-1.
    n_air : numpy.ndarray
        Temperature exponent of ``gamma_air``.
    """

    molecule: int
    iso: np.ndarray
    nu: np.ndarray
    sw: np.ndarray
    a: np.ndarray
    gamma_air: np.ndarray
    gamma_self: np.ndarray
    elower: np.ndarray
    n_air: np.ndarray

    def select(self, mask: np.ndarray) -> HitranLines:
        """Return the lines where ``mask`` is true."""
        return HitranLines(self.molecule, *(getattr(self, f)[mask] for f in _FIELDS if f != "mol"))


def parse_par(text: str, molecule: int, isotopologues: Iterable[int]) -> HitranLines:
    """Parse HITRAN .par records, refusing a malformed record or a line of another species.

    Parameters
    ----------
    text : str
        The records, one per line.
    molecule : int
        The HITRAN molecule number every record must carry.
    isotopologues : iterable of int
        The global isotopologue ids requested; the local numbers found must be among them.

    Returns
    -------
    HitranLines
        The lines in file order.

    Raises
    ------
    ValueError
        On a record that is not 160 characters, or one of another molecule or an isotopologue not requested.
    """
    rows = text.splitlines()
    bad = [i for i, row in enumerate(rows) if len(row) != _PAR_CHARS]
    if not rows or bad:
        raise ValueError(f"{len(bad)} of {len(rows)} records are not {_PAR_CHARS} characters (first at line {bad[:1]})")
    cols = {k: np.array([row[a:b] for row in rows]) for k, (a, b) in _FIELDS.items()}
    mol = cols.pop("mol").astype(int)
    iso = cols.pop("iso").astype(int)
    if np.any(mol != molecule):
        raise ValueError(f"records of molecules {sorted(set(mol.tolist()) - {molecule})}, not only {molecule}")
    wanted = {g % 10 for g in isotopologues}  # a global id ends in the local number for the first nine
    if not set(iso.tolist()) <= wanted:
        raise ValueError(f"isotopologues {sorted(set(iso.tolist()) - wanted)} were not requested")
    return HitranLines(molecule, iso, **{k: v.astype(np.float64) for k, v in cols.items()})


def _download(mol: str) -> tuple[str, str]:
    """Return ``(url, text)`` of every line of ``mol`` HITRAN holds.

    hitran.org's Content-Length counts two bytes per line ending and sends one, so the stream ends short by exactly the
    record count. That shortfall is accepted, and reported; any other is refused.
    """
    _, isotopologues, _ = _SPECIES[mol]
    url = f"{API}?iso_ids_list={','.join(map(str, isotopologues))}&numin=0&numax=1e5"
    try:
        with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_S) as response:
            declared = int(response.headers["Content-Length"])
            try:
                raw = response.read()
            except http.client.IncompleteRead as e:
                raw = e.partial
    except _NET_ERRORS as e:
        raise RuntimeError(f"failed to fetch {url}: {e}") from e
    n_rec = raw.count(b"\n")
    if len(raw) != declared and declared - len(raw) != n_rec:
        raise RuntimeError(f"{url}: got {len(raw)} of {declared} bytes, a shortfall other than one per record")
    if not raw.endswith(b"\n"):
        raise RuntimeError(f"{url}: the stream ends inside a record")
    if len(raw) != declared:
        print(f"{mol:6s} note  Content-Length {declared} counts CRLF endings; {n_rec} LF records received in full")
    return url, raw.decode("ascii")


def _partition_ratio(lines: HitranLines, t_k: float) -> np.ndarray:
    """Return Q(T) / Q(296 K) per line from HAPI's TIPS-2021 partition sums, HITRAN's current ones, [n_line]."""
    import hapi

    ratio = np.empty(lines.nu.size)
    for local in np.unique(lines.iso):
        q_t, q_ref = hapi.partitionSum(lines.molecule, int(local), [t_k, LINE_LIST_T_K])
        ratio[lines.iso == local] = q_t / q_ref
    return ratio


class _ModitLines:
    """The attribute set exojax's OpaModit reads from a HITRAN database, built from a slice of ``HitranLines``."""

    dbtype = "hitran"
    gpu_transfer = True

    def __init__(self, lines: HitranLines, keep: np.ndarray, molmass: float) -> None:
        import jax.numpy as jnp

        self._lines = lines.select(keep)
        self.nu_lines = jnp.asarray(self._lines.nu)
        self.logsij0 = jnp.log(jnp.asarray(self._lines.sw))
        self.elower = jnp.asarray(self._lines.elower)
        self.n_air = jnp.asarray(self._lines.n_air)
        self.gamma_air = jnp.asarray(self._lines.gamma_air)
        self.gamma_self = jnp.asarray(self._lines.gamma_self)
        self.A = jnp.asarray(self._lines.a)
        self.molmass = molmass

    def qr_interp_lines(self, t_k: float, _tref: float) -> np.ndarray:
        """Return the partition-function ratio per line at ``t_k``."""
        return _partition_ratio(self._lines, float(t_k))


def _chunk_k(
    lines: HitranLines,
    edges: np.ndarray,
    b0: int,
    b1: int,
    t_k: np.ndarray,
    p_bar: np.ndarray,
    samples: np.ndarray,
    molmass: float,
) -> np.ndarray | None:
    """Return k [n_p, n_t, b1 - b0, n_g] for bands ``b0:b1`` of ``edges``, or None when no line is near them."""
    from vulcan_forward import vulcan_chem  # noqa: F401, I001  # jax x64 before exojax
    from exojax.opacity.modit.api import OpaModit

    m = constants.HITRAN_XS_POINTS_PER_BAND
    dln = float(np.log(edges[1] / edges[0]))
    # The line cut, and the grid's margin beyond the bands, in grid points: the wing at the chunk's lower edge.
    cut = int(np.ceil(np.log1p(constants.HITRAN_WING_CM1 / edges[b0]) / dln * m))
    nu = edges[b0] * np.exp((np.arange((b1 - b0) * m + 2 * cut) + 0.5 - cut) * dln / m)
    keep = (lines.nu >= nu[0]) & (lines.nu <= nu[-1])
    if not keep.any():
        return None
    # The open form convolves with the profile sampled out to filter_length_oneside points and no farther.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Tarr_list/Parr are needed for xsmatrix", UserWarning)  # xsvector is used
        opa = OpaModit(_ModitLines(lines, keep, molmass), nu, alias="open", cutwing=(cut + 0.5) / nu.size)
    if opa.filter_length_oneside != cut:
        raise RuntimeError(f"exojax set a {opa.filter_length_oneside}-point line cut, not {cut}")
    pos = np.clip(samples * m - 0.5, 0.0, m - 1.0)  # sample position on the midpoint coordinate (j + 0.5) / m
    lo = np.minimum(pos.astype(int), m - 2)
    frac = pos - lo
    out = np.empty((p_bar.size, t_k.size, b1 - b0, samples.size))
    for it, t in enumerate(t_k):
        for ip, p in enumerate(p_bar):
            # the open output runs cut points beyond the grid on each side
            xs = np.asarray(opa.xsvector(float(t), float(p)))[2 * cut : 2 * cut + (b1 - b0) * m]
            srt = np.sort(np.maximum(xs, 0.0).reshape(b1 - b0, m), axis=1)
            out[ip, it] = srt[:, lo] * (1.0 - frac) + srt[:, lo + 1] * frac
    return out


def k_coefficients(
    lines: HitranLines,
    edges: np.ndarray,
    t_k: np.ndarray,
    p_bar: np.ndarray,
    samples: np.ndarray,
    *,
    molmass: float,
    workers: int = 1,
    log: Callable[[str], None] | None = None,
) -> np.ndarray:
    """Compute k-coefficients per band from line data.

    exojax's MODIT, in its open form, gives the Voigt cross section on a grid of ``constants.HITRAN_XS_POINTS_PER_BAND``
    log-spaced points per band, each line cut at ``constants.HITRAN_WING_CM1`` from its centre (up to 6.6 % farther, as
    the cut is a fixed number of grid points across a chunk of ``constants.HITRAN_BANDS_PER_CHUNK`` bands), with air
    broadening (Pself = 0) and the principal isotopologue's mass in the Doppler width. Each band's values are sorted,
    given the midpoint cumulative coordinate, and interpolated at ``samples``. A band with no line that near is zero.

    Parameters
    ----------
    lines : HitranLines
        The lines.
    edges : numpy.ndarray [n_band + 1]
        Band edges, cm^-1, log-spaced.
    t_k : numpy.ndarray [n_t]
        Temperatures, K.
    p_bar : numpy.ndarray [n_p]
        Pressures, bar.
    samples : numpy.ndarray [n_g]
        Cumulative-distribution ordinates, in (0, 1).
    molmass : float
        Mass in the Doppler width, amu.
    workers : int, optional
        Processes computing chunks at once; cost only.
    log : callable, optional
        Called with a progress message after each chunk.

    Returns
    -------
    numpy.ndarray [n_p, n_t, n_band, n_g]
        k, cm^2 per molecule, non-decreasing along g.

    Raises
    ------
    ValueError
        On band edges that are not log-spaced, or fewer than one worker.
    """
    dln = np.diff(np.log(edges))
    if not np.allclose(dln, dln[0], rtol=constants.GRID_RTOL * 1e3, atol=0.0):
        raise ValueError("band edges are not log-spaced; the cross-section grid is built per band in log wavenumber")
    if workers < 1:
        raise ValueError(f"workers={workers}: need at least 1")
    n_band = edges.size - 1
    out = np.zeros((p_bar.size, t_k.size, n_band, samples.size))
    step = constants.HITRAN_BANDS_PER_CHUNK
    chunks = [(b0, min(b0 + step, n_band)) for b0 in range(0, n_band, step)]
    # Each task gets only the lines that can reach it: the grid reaches at most one wing and one band past its bands.
    reach = 2.0 * constants.HITRAN_WING_CM1 + edges[-1] * dln[0]

    tasks = []
    for b0, b1 in chunks:
        near = (lines.nu >= edges[b0] - reach) & (lines.nu <= edges[b1] + reach)
        if near.any():
            tasks.append((b0, b1, lines.select(near)))
    t0 = time.time()

    def store(done: int, b0: int, b1: int, k: np.ndarray | None) -> None:
        if k is not None:
            out[:, :, b0:b1] = k
        if log is not None:
            log(f"chunk {done} of {len(tasks)} (bands {b0}-{b1 - 1}), {time.time() - t0:.0f} s")

    if workers == 1:
        for done, (b0, b1, near) in enumerate(tasks, 1):
            store(done, b0, b1, _chunk_k(near, edges, b0, b1, t_k, p_bar, samples, molmass))
        return out
    # spawn, not fork: a forked child inherits jax's threads
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {
            pool.submit(_chunk_k, near, edges, b0, b1, t_k, p_bar, samples, molmass): (b0, b1) for b0, b1, near in tasks
        }
        for done, future in enumerate(as_completed(futures), 1):
            store(done, *futures[future], future.result())
    return out


def _write(dest: Path, k: np.ndarray, grid: dict[str, np.ndarray], mol: str, mol_mass: float) -> None:
    """Write ``k`` in the petitRADTRANS layout of the ExoMolOP tables."""
    import h5py

    edges = grid["bin_edges"]
    strings = {"DOI": EDITION_DOI, "Date_ID": f"{EDITION}_{dt.date.today():%d%m%y}", "method": exomolop.METHOD}
    with h5py.File(dest, "w") as f:
        f["kcoeff"] = k
        f["kcoeff"].attrs["units"] = exomolop.KCOEFF_UNITS
        f["bin_edges"] = edges
        f["bin_centers"] = 0.5 * (edges[:-1] + edges[1:])
        f["t"] = grid["t"]
        f["p"] = grid["p"]
        f["p"].attrs["units"] = exomolop.P_UNITS
        f["samples"] = grid["samples"]
        f["weights"] = grid["weights"]
        f["ngauss"] = grid["samples"].size
        f["mol_mass"] = np.array([round(mol_mass)])
        f["wnrange"] = np.array([edges[0], edges[-1]])
        f["wlrange"] = constants.UM_PER_CM / np.array([edges[-1], edges[0]])
        for key, value in {**strings, "mol_name": mol}.items():
            f.create_dataset(key, data=np.array([value], dtype=h5py.string_dtype()))


def _peer_grid(dest_dir: Path, dest: Path) -> tuple[Path, dict[str, np.ndarray]]:
    """Return an installed ExoMolOP table and its grid, the grid the new table must share."""
    import h5py

    peers = sorted(p for p in dest_dir.glob("*.ktable.h5") if p != dest)
    if not peers:
        raise RuntimeError(
            f"no ExoMolOP table in {dest_dir} to take the grid from. Fetch one first:\n"
            "  python -m vulcan_forward.fetch_exomolop --molecules H2O"
        )
    try:
        with h5py.File(peers[0], "r") as f:
            return peers[0], exomolop._validated_layout(f, peers[0])
    except (OSError, ValueError) as e:
        raise RuntimeError(
            f"the installed table {peers[0]} cannot be read ({e}). Re-fetch it with fetch_exomolop --force, then rerun."
        ) from e


def _read_provenance(prov_path: Path) -> dict[str, dict[str, Any]]:
    """Return the provenance record, empty if the file is absent; refuse a file that is not valid JSON."""
    try:
        return json.loads(prov_path.read_text()) if prov_path.exists() else {}
    except ValueError as e:
        raise RuntimeError(
            f"{prov_path} is not valid JSON ({e}); refusing to overwrite the provenance record. Repair or move it, "
            "then rerun."
        ) from e


def _progress(mol: str, msg: str) -> None:
    print(f"{mol:6s} {msg}", flush=True)


def _check_built(tmp: Path, grid: dict[str, np.ndarray], peer: Path) -> None:
    """Run the reader's layout and header checks and the band read's value checks on ``tmp``; delete it on failure."""
    import h5py

    try:
        with h5py.File(tmp, "r") as f:
            got = exomolop._validated_layout(f, tmp)
            exomolop._header(f, tmp)
            k = np.asarray(f["kcoeff"])
        bad = exomolop._grid_mismatch(got, grid)
    except (OSError, ValueError) as e:
        tmp.unlink()
        raise RuntimeError(f"{tmp.name}: the built table does not validate ({e}); deleted") from e
    problems = [f"the {bad} differs from {peer.name}"] if bad is not None else []
    if not np.all(np.isfinite(k)) or np.any(k < 0.0) or np.any(np.diff(k, axis=-1) < 0.0):
        problems.append("kcoeff is not finite, non-negative and non-decreasing in g")
    if problems:
        tmp.unlink()
        raise RuntimeError(f"{tmp.name}: " + "; ".join(problems) + "; deleted")


def fetch(molecules: Iterable[str], force: bool = False, workers: int = 1) -> None:
    """Build the tables of ``molecules`` and update provenance.json.

    A failed download, no installed table to take the grid from, an unreadable one, a provenance.json that is not valid
    JSON, or a built table that does not validate raises a RuntimeError.

    Parameters
    ----------
    molecules : iterable of str
        Species in ``_SPECIES``.
    force : bool, optional
        Rebuild a table even if it is present.
    workers : int, optional
        Processes computing at once; cost only.

    Raises
    ------
    ValueError
        On a species HITRAN is not set up for here.
    """
    import hapi

    names = list(molecules)
    unknown = sorted(set(names) - set(_SPECIES))
    if unknown:
        raise ValueError(f"no HITRAN set-up for {unknown}: one of {sorted(_SPECIES)}")
    dest_dir = paths.ensure_layout() / "exomolop"
    prov_path = dest_dir / "provenance.json"
    prov = _read_provenance(prov_path)  # before the long build: a corrupt record found after it would leave no entry
    for mol in names:
        dest = exomolop.table_path(mol)
        if dest.exists() and not force:
            note = "" if mol in prov else "  (NO provenance record: --force rebuilds the table and writes it)"
            print(f"{mol:6s} have  {dest.stat().st_size / 1e6:7.1f} MB{note}")
            continue
        peer, grid = _peer_grid(dest_dir, dest)
        url, text = _download(mol)
        number, isotopologues, principal = _SPECIES[mol]
        lines = parse_par(text, number, isotopologues)
        molmass = float(hapi.ISO[(number, 1)][3])
        print(f"{mol:6s} {lines.nu.size} lines, {lines.nu.min():.1f}-{lines.nu.max():.1f} cm^-1; grid of {peer.name}")
        t0 = time.time()
        k = k_coefficients(
            lines,
            grid["bin_edges"],
            grid["t"],
            grid["p"],
            grid["samples"],
            molmass=molmass,
            workers=workers,
            log=functools.partial(_progress, mol),
        )
        tmp = dest.with_name(dest.name + ".part")
        _write(tmp, k, grid, mol, constants.MOLECULES[mol]["molmass"])
        _check_built(tmp, grid, peer)
        prov = _read_provenance(prov_path)  # again: another fetch may have written a record during the build
        tmp.replace(dest)
        prov[mol] = {
            "dataset": EDITION,
            "doi": EDITION_DOI,
            "url": url,
            "file": dest.name,
            "iso": principal,
            "natural_abundance": True,
            "source": "HITRAN line-by-line, built here",
            "isotopologue_ids": list(isotopologues),
            "line_count": int(lines.nu.size),
            "line_sha256": hashlib.sha256(text.encode("ascii")).hexdigest(),
            "line_range_cm1": [float(lines.nu.min()), float(lines.nu.max())],
            "elower_max_cm1": float(lines.elower.max()),
            "line_list_t_k": LINE_LIST_T_K,
            "broadening": "HITRAN air widths and exponents; HITRAN has no H2 or He widths for this species",
            "method": (
                f"exojax {version('exojax')} MODIT, {constants.HITRAN_XS_POINTS_PER_BAND} points per band, lines "
                f"within {constants.HITRAN_WING_CM1:g} cm^-1, sorted per band at the table's g samples"
            ),
            "retrieved": f"{dt.date.today():%Y-%m-%d}",
            "validity": "296 K line list: hot bands missing, so a lower bound on the opacity of a hot atmosphere",
        }
        prov_path.write_text(json.dumps(prov, indent=1, sort_keys=True))
        print(f"{mol:6s} BUILT {dest.stat().st_size / 1e6:7.1f} MB  {time.time() - t0:7.0f}s  -> {prov_path}")


def main(argv: list[str] | None = None) -> int:
    """Run the command line.

    Parameters
    ----------
    argv : list of str, optional
        The arguments; default ``sys.argv``.

    Returns
    -------
    int
        The exit status.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--molecules", required=True, help=f"comma-separated, from {sorted(_SPECIES)}")
    ap.add_argument("--force", action="store_true", help="rebuild even if the table is present")
    ap.add_argument("--workers", type=int, default=1, help="processes computing at once (each uses about 2 CPUs)")
    a = ap.parse_args(argv)
    fetch([m.strip() for m in a.molecules.split(",") if m.strip()], force=a.force, workers=a.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
