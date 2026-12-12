"""Build condensate extinction tables from published optical constants; an offline step, never run from the RT path.

    python -m vulcan_forward.fetch_aerosol --species SiO2_alpha,MgSiO3_amorph_sol-gel --ln-sigma 0.5

Downloads each species' refractive index from the compilation of Kitzmann & Heng (2018), computes the Mie extinction
per gram over a log-normal size distribution of that width, and writes ``$VULCAN_FORWARD_DATA/aerosol/<species>.npz``
with its source inside. About two minutes a species. An existing table is left alone. docs/method.md "Aerosol".
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import sys
import time
import urllib.request
from typing import TYPE_CHECKING

import numpy as np

from vulcan_forward import aerosol, constants, paths

if TYPE_CHECKING:
    from collections.abc import Iterable

__all__ = ["fetch", "main"]

_NET_ERRORS = (http.client.HTTPException, OSError)
# The compilation at one commit of its repository, so that a table can be rebuilt from the same file.
SOURCE = "https://raw.githubusercontent.com/exoclime/LX-MIE/124f59e647c87e57e5663fb0b2bf5d9148db9d0b/compilation"
DOWNLOAD_TIMEOUT_S = 90  # one text file of at most 0.2 MB
# SHA-256 of each file at that commit: a changed or truncated download is refused.
_SOURCE_SHA256 = {
    "SiO2_alpha": "93d94e2bc379e7fdc3799d4bdf4d52df77d8600c2d719bbbf51ccfcdb0894372",
    "MgSiO3_amorph_sol-gel": "5173375d846550a6f16d1435f975bb7a1f71d5e3439519db4d9b2fa3d1ae4885",
    "Mg2SiO4_amorph_sol-gel": "a43d15d93f92a22e74d62354b52608298964482b7f0c293200ca826fdbd36c23",
    "SiO": "95b81954dad216e9aebde98863c05ff1f5303da60a6afdbecdec4bc389f7dfec",
}


def _download(name: str) -> tuple[str, bytes]:
    """Return ``(url, bytes)`` of species ``name``'s optical constants, checked against the recorded hash."""
    url = f"{SOURCE}/{name}.dat"
    try:
        with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_S) as response:
            raw = response.read()
    except _NET_ERRORS as e:
        raise RuntimeError(f"failed to fetch {url}: {e}") from e
    digest = hashlib.sha256(raw).hexdigest()
    if digest != _SOURCE_SHA256[name]:
        raise RuntimeError(f"{url} has SHA-256 {digest}, not the recorded {_SOURCE_SHA256[name]}: not used.")
    return url, raw


def fetch(species: Iterable[str], ln_sigma: float, force: bool = False) -> None:
    """Build the tables of ``species`` at one size-distribution width.

    A download that fails or does not match its recorded hash stops the build with a RuntimeError.

    Parameters
    ----------
    species : iterable of str
        Names in ``constants.AEROSOL_DENSITY_G_CM3``.
    ln_sigma : float
        Width of the log-normal size distribution in ln r.
    force : bool, optional
        Rebuild a table even if it is present.

    Raises
    ------
    ValueError
        On an unknown species, or an installed table built at another width.
    """
    names = list(species)
    unknown = sorted(set(names) - set(constants.AEROSOL_DENSITY_G_CM3))
    if unknown:
        raise ValueError(f"unknown species {unknown}: one of {sorted(constants.AEROSOL_DENSITY_G_CM3)}")
    if not 0.0 < ln_sigma <= constants.AEROSOL_LN_SIGMA_MAX:  # before any download; build_table repeats it
        raise ValueError(
            f"ln_sigma={ln_sigma!r} must be in (0, {constants.AEROSOL_LN_SIGMA_MAX:g}]: the size window is not "
            "converged for a wider distribution. Pass a width in that range."
        )
    dest_dir = paths.ensure_layout() / "aerosol"
    dest_dir.mkdir(exist_ok=True)
    for name in names:
        dest = aerosol.table_path(name)
        if dest.exists() and not force:
            with np.load(dest, allow_pickle=False) as data:
                have = float(data["ln_sigma"])
            if have != ln_sigma:
                raise ValueError(f"{dest} was built with ln_sigma={have:g}, not {ln_sigma:g}: pass --force to rebuild")
            print(f"{name:24s} have  ln_sigma={have:g}")
            continue
        url, raw = _download(name)
        text = raw.decode("utf-8")
        wl_um, n, k = np.loadtxt(io.StringIO(text), comments="#", unpack=True)
        t0 = time.time()
        density = constants.AEROSOL_DENSITY_G_CM3[name]
        table = aerosol.build_table(wl_um, n, k, density, ln_sigma)
        tmp = dest.with_name(dest.name + ".part.npz")
        np.savez(
            tmp,
            wl_um=table["wl_um"],
            log10_r_um=table["log10_r_um"],
            kappa=table["kappa"],
            format=aerosol.TABLE_FORMAT,
            species=name,
            ln_sigma=ln_sigma,
            density_g_cm3=density,
            source=text.splitlines()[0].lstrip("#").strip(),
            source_url=url,
            source_sha256=_SOURCE_SHA256[name],
        )
        tmp.replace(dest)
        print(f"{name:24s} BUILT {dest.stat().st_size / 1e6:5.1f} MB  {time.time() - t0:5.1f}s  ln_sigma={ln_sigma:g}")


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
    ap.add_argument("--species", required=True, help=f"comma-separated, from {sorted(constants.AEROSOL_DENSITY_G_CM3)}")
    ap.add_argument("--ln-sigma", required=True, type=float, help="width of the log-normal size distribution in ln r")
    ap.add_argument("--force", action="store_true", help="rebuild even if the table is present")
    a = ap.parse_args(argv)
    fetch([s.strip() for s in a.species.split(",") if s.strip()], a.ln_sigma, force=a.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
