"""Condensate extinction tables: laboratory optical constants to Mie extinction per gram of condensate.

``build_table`` averages the sphere's extinction over a log-normal size distribution on a grid of median radii and
wavelengths; ``fetch_aerosol`` writes it under ``$VULCAN_FORWARD_DATA/aerosol/`` and ``load_table`` reads it back as
band means on the RT's grid. Numpy only: the in-graph lookup is in ``_rt_opacity``. docs/method.md "Aerosol".
"""

from __future__ import annotations

import numbers
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from vulcan_forward import constants, paths
from vulcan_forward.mie import extinction_efficiency

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["AerosolTable", "band_mean", "build_table", "load_table", "table_path"]

# Spheres are evaluated in this many blocks of similar size, so that the small ones stop at their own series length:
# it sets the build's cost, not the table.
RADIUS_BLOCKS = 8
TABLE_FORMAT = 2  # the file layout's version, checked at load


class AerosolTable(NamedTuple):
    """One species on the RT's bands: extinction per gram of condensate against the median radius."""

    name: str
    log10_r_um: np.ndarray  # [nr], uniform
    log_kappa: np.ndarray  # [nr, nband], ln of cm^2 per gram of condensate
    ln_sigma: float  # width of the log-normal in ln r
    density_g_cm3: float
    source: str  # the optical-constant file's own first line


def table_path(name: str) -> Path:
    """Return the table file of species ``name`` under the data root, unchecked."""
    return paths.data_root() / "aerosol" / f"{name}.npz"


def build_table(
    wl_um: np.ndarray, n: np.ndarray, k: np.ndarray, density_g_cm3: float, ln_sigma: float
) -> dict[str, np.ndarray]:
    """Return the extinction per gram of condensate on the table's median-radius and wavelength grids.

    For a number distribution dN/dln r = exp(-ln^2(r / r_med) / (2 ln_sigma^2)) of spheres,
    kappa = 3 <r^2 Q_ext> / (4 density <r^3>), each average over that distribution.

    Parameters
    ----------
    wl_um : numpy.ndarray [n_lab]
        Wavelengths of the optical constants, um, ascending.
    n : numpy.ndarray [n_lab]
        Real part of the refractive index.
    k : numpy.ndarray [n_lab]
        Imaginary part of the refractive index, positive for absorption.
    density_g_cm3 : float
        Bulk density of the condensate, g cm^-3.
    ln_sigma : float
        Width of the log-normal in ln r, positive.

    Returns
    -------
    dict of str to numpy.ndarray
        ``wl_um`` [nw], ``log10_r_um`` [nr] and ``kappa`` [nr, nw], cm^2 per gram of condensate.

    Raises
    ------
    ValueError
        If the optical constants do not cover the table's wavelength range, or an input is out of range.
    """
    wl_um, n, k = (np.asarray(a, dtype=np.float64) for a in (wl_um, n, k))
    if not (wl_um.ndim == 1 and wl_um.shape == n.shape == k.shape and np.all(np.diff(wl_um) > 0.0)):
        raise ValueError("optical constants need three 1-D arrays of one length, wavelength ascending")
    if not (np.all(np.isfinite(n)) and np.all(np.isfinite(k)) and np.all(n > 0.0) and np.all(k >= 0.0)):
        raise ValueError("optical constants need finite n > 0 and k >= 0")
    wl_lo, wl_hi = constants.AEROSOL_WL_MIN_UM, constants.AEROSOL_WL_MAX_UM
    if wl_um[0] > wl_lo or wl_um[-1] < wl_hi:
        raise ValueError(
            f"optical constants span {wl_um[0]:g}-{wl_um[-1]:g} um and do not cover the table's "
            f"{wl_lo:g}-{wl_hi:g} um: nothing is extrapolated."
        )
    if not (density_g_cm3 > 0.0 and 0.0 < ln_sigma <= constants.AEROSOL_LN_SIGMA_MAX):
        raise ValueError(
            f"density_g_cm3={density_g_cm3!r} must be positive and ln_sigma={ln_sigma!r} in "
            f"(0, {constants.AEROSOL_LN_SIGMA_MAX:g}]: the size window is not converged for a wider distribution."
        )
    wl = np.geomspace(wl_lo, wl_hi, int(np.ceil(np.log(wl_hi / wl_lo) * constants.AEROSOL_RESOLUTION)) + 1)
    m = np.interp(np.log(wl), np.log(wl_um), n) + 1j * np.interp(np.log(wl), np.log(wl_um), k)

    r_lo, r_step = constants.AEROSOL_LOG10_R_MIN_UM, constants.AEROSOL_LOG10_R_STEP
    substeps = constants.AEROSOL_RADIUS_SUBSTEPS
    n_med = round((constants.AEROSOL_LOG10_R_MAX_UM - r_lo) / r_step) + 1
    log10_r = r_lo + r_step * np.arange(n_med)
    sub = r_step / substeps  # dex between the spheres
    half = int(np.ceil(constants.AEROSOL_WINDOW_SIGMA * ln_sigma / (sub * np.log(10.0))))
    r_um = 10.0 ** (r_lo + sub * np.arange(-half, (n_med - 1) * substeps + half + 1))
    u = sub * np.log(10.0) * np.arange(-half, half + 1)  # ln(r / r_med) across one window
    weight = np.exp(-(u**2) / (2.0 * ln_sigma**2))

    def medians(per_sphere: np.ndarray) -> np.ndarray:
        """Return the distribution-weighted sum of a per-sphere quantity at every median radius, [n_med]."""
        return np.lib.stride_tricks.sliding_window_view(per_sphere, weight.size)[::substeps] @ weight

    r_cm = r_um / constants.UM_PER_CM
    mass = 4.0 / 3.0 * density_g_cm3 * medians(r_cm**3)  # per pi, as the cross section below
    kappa = np.empty((n_med, wl.size))
    blocks = np.array_split(r_um, RADIUS_BLOCKS)
    for j in range(wl.size):
        q_ext = np.concatenate([extinction_efficiency(m[j], 2.0 * np.pi * block / wl[j]) for block in blocks])
        kappa[:, j] = medians(r_cm**2 * q_ext) / mass
    return {"wl_um": wl, "log10_r_um": log10_r, "kappa": kappa}


def band_mean(nu: np.ndarray, values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Return the mean over each band of ``values``, taken as piecewise linear in ``nu``.

    Parameters
    ----------
    nu : numpy.ndarray [n]
        Abscissa, ascending.
    values : numpy.ndarray [..., n]
        Samples along the last axis.
    edges : numpy.ndarray [nband + 1]
        Band edges, ascending, inside ``nu``'s span.

    Returns
    -------
    numpy.ndarray [..., nband]
        The band means.
    """
    cumulative = np.concatenate(
        [np.zeros((*values.shape[:-1], 1)), np.cumsum(0.5 * (values[..., 1:] + values[..., :-1]) * np.diff(nu), -1)], -1
    )
    left = np.clip(np.searchsorted(nu, edges, side="right") - 1, 0, nu.size - 2)
    frac = (edges - nu[left]) / (nu[left + 1] - nu[left])
    at_edge = values[..., left] + frac * (values[..., left + 1] - values[..., left])
    integral = cumulative[..., left] + 0.5 * (values[..., left] + at_edge) * (edges - nu[left])
    return np.diff(integral, axis=-1) / np.diff(edges)


def load_table(name: str, ln_sigma: object, band_edges_cm: np.ndarray) -> AerosolTable:
    """Read species ``name``'s table and average it onto the RT's bands.

    Parameters
    ----------
    name : str
        A species of ``constants.AEROSOL_DENSITY_G_CM3``.
    ln_sigma : float or None
        The case's width of the log-normal size distribution in ln r; the installed table must have been built with
        it. None is refused: the case states the width.
    band_edges_cm : numpy.ndarray [nband + 1]
        Band edges, cm^-1, ascending.

    Returns
    -------
    AerosolTable
        The band-mean extinction per gram of condensate, as its natural log.

    Raises
    ------
    ValueError
        On an unknown species, an unstated or non-numeric width, a table of another format, species, width or density, a
        radius grid that is not uniform, or bands outside the table's wavelengths.
    FileNotFoundError
        If the table is not installed; the message gives the fetch command.
    """
    if name not in constants.AEROSOL_DENSITY_G_CM3:
        raise ValueError(f"aerosol={name!r} is not a known species: one of {sorted(constants.AEROSOL_DENSITY_G_CM3)}")
    if ln_sigma is None:
        raise ValueError(
            f"profile['aerosol']={name!r} needs profile['aerosol_ln_sigma'], the width in ln r of the log-normal size "
            "distribution: a table is built at one width, and the case states which."
        )
    if isinstance(ln_sigma, bool) or not isinstance(ln_sigma, numbers.Real):
        raise ValueError(  # noqa: TRY004 (a bad profile value, refused as the other profile checks are)
            f"aerosol_ln_sigma={ln_sigma!r} is not a number: state the width as a float, e.g. 0.5."
        )
    path = table_path(name)
    # --force: fetch_aerosol leaves an installed table of the right width alone, so the plain command would do nothing.
    build = f"python -m vulcan_forward.fetch_aerosol --species {name} --ln-sigma {ln_sigma:g}"
    rebuild = f"{build} --force"
    if not path.is_file():
        raise FileNotFoundError(f"no aerosol table at {path}. Build it once, offline: {build}")
    with np.load(path, allow_pickle=False) as data:
        if float(data["format"]) != TABLE_FORMAT:
            raise ValueError(
                f"{path} has table format {float(data['format']):g}, not {TABLE_FORMAT}: rebuild it with {rebuild}"
            )
        if str(data["species"]) != name:
            raise ValueError(f"{path} holds species {str(data['species'])!r}, not {name!r}: rebuild it with {rebuild}")
        wl, log10_r, kappa = data["wl_um"], data["log10_r_um"], data["kappa"]
        have, density, source = float(data["ln_sigma"]), float(data["density_g_cm3"]), str(data["source"])
    if have != ln_sigma:
        raise ValueError(
            f"{path} was built with ln_sigma={have:g}, and the case states aerosol_ln_sigma={ln_sigma:g}: state the "
            f"table's width, or rebuild it with {rebuild}"
        )
    if density != constants.AEROSOL_DENSITY_G_CM3[name]:
        raise ValueError(
            f"{path} was built with density {density:g} g/cm^3, and constants.AEROSOL_DENSITY_G_CM3 has "
            f"{constants.AEROSOL_DENSITY_G_CM3[name]:g}: the fitted mixing ratio would be scaled by the ratio without "
            f"a message. Rebuild it with {rebuild}"
        )
    steps = np.diff(log10_r)
    if log10_r.size < 2 or not np.allclose(steps, steps[0], rtol=1e-9, atol=0.0) or steps[0] <= 0.0:
        raise ValueError(f"{path}: log10_r_um is not an ascending uniform grid, which the in-graph lookup needs")
    nu = constants.UM_PER_CM / wl[::-1]
    edges = np.asarray(band_edges_cm, dtype=np.float64)
    if edges[0] < nu[0] or edges[-1] > nu[-1]:
        raise ValueError(
            f"bands {edges[0]:g}-{edges[-1]:g} cm^-1 leave {path.name}'s span {nu[0]:g}-{nu[-1]:g} cm^-1: "
            "nothing is extrapolated."
        )
    return AerosolTable(name, log10_r, np.log(band_mean(nu, kappa[:, ::-1], edges)), have, density, source)
