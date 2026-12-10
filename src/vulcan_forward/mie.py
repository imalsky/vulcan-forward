"""Extinction efficiency of a homogeneous sphere (Lorenz-Mie theory), in numpy, for the aerosol table builder.

The series and its recurrences follow Bohren & Huffman (1983), chapter 4 and the BHMIE program of appendix A; a
sphere much smaller than the wavelength uses their small-particle expansion (chapter 5). docs/method.md "Aerosol".
"""

from __future__ import annotations

import numpy as np

from vulcan_forward import constants

__all__ = ["extinction_efficiency"]


def _small_particle(m: complex, x: np.ndarray) -> np.ndarray:
    """Return Q_ext to fourth order in x (Bohren & Huffman 1983, chapter 5)."""
    m2 = m * m
    lorentz = (m2 - 1.0) / (m2 + 2.0)
    absorption = 4.0 * x * (lorentz * (1.0 + x**2 / 15.0 * lorentz * (m2 * m2 + 27.0 * m2 + 38.0) / (2.0 * m2 + 3.0)))
    return absorption.imag + 8.0 / 3.0 * x**4 * (lorentz * lorentz).real


def _series(m: complex, x: np.ndarray) -> np.ndarray:
    """Return Q_ext = (2 / x^2) sum_n (2n + 1) Re(a_n + b_n), each x summed to its own last order."""
    n_stop = (x + 4.0 * np.cbrt(x) + 2.0).astype(int)
    n_max = int(n_stop.max())
    mx = m * x
    # D_n(mx), the logarithmic derivative of psi_n, by downward recurrence (stable for any m).
    mx_max = float(abs(mx).max())
    margin = constants.MIE_START_MARGIN + int(constants.MIE_START_MARGIN_CBRT * np.cbrt(mx_max))
    n_start = max(n_max, int(mx_max)) + margin
    d_log = np.zeros((n_start + 1, x.size), dtype=complex)
    for n in range(d_log.shape[0] - 1, 0, -1):
        d_log[n - 1] = n / mx - 1.0 / (d_log[n] + n / mx)
    psi_prev, psi = np.cos(x), np.sin(x)
    chi_prev, chi = -np.sin(x), np.cos(x)
    total = np.zeros(x.size)
    # Past its own n_stop an x's upward recurrence overflows; those orders are masked out of the sum.
    with np.errstate(all="ignore"):
        for n in range(1, n_max + 1):
            psi_prev, psi = psi, (2 * n - 1) / x * psi - psi_prev
            chi_prev, chi = chi, (2 * n - 1) / x * chi - chi_prev
            xi, xi_prev = psi - 1j * chi, psi_prev - 1j * chi_prev
            a_term = d_log[n] / m + n / x
            b_term = m * d_log[n] + n / x
            a_n = (a_term * psi - psi_prev) / (a_term * xi - xi_prev)
            b_n = (b_term * psi - psi_prev) / (b_term * xi - xi_prev)
            total += np.where(n <= n_stop, (2 * n + 1) * (a_n + b_n).real, 0.0)
    return 2.0 / x**2 * total


def extinction_efficiency(m: complex, x: np.ndarray) -> np.ndarray:
    """Return the extinction efficiency Q_ext of a sphere: its extinction cross section over pi r^2.

    Parameters
    ----------
    m : complex
        Refractive index n + ik of the sphere relative to its surroundings, k >= 0.
    x : numpy.ndarray [nx]
        Size parameter 2 pi r / wavelength, positive.

    Returns
    -------
    numpy.ndarray [nx]
        Q_ext, dimensionless.

    Raises
    ------
    ValueError
        On a non-positive or non-finite size parameter, or a refractive index with k < 0 or n <= 0.
    """
    x = np.asarray(x, dtype=np.float64)
    m = complex(m)
    if x.ndim != 1 or not np.all(np.isfinite(x)) or np.any(x <= 0.0):
        raise ValueError("size parameter x must be a 1-D array of positive finite numbers")
    if not (np.isfinite(m.real) and np.isfinite(m.imag)) or m.real <= 0.0 or m.imag < 0.0:
        raise ValueError(f"refractive index m={m!r}: need n > 0 and k >= 0 (the n + ik convention)")
    q_ext = np.empty_like(x)
    small = x < constants.MIE_X_SERIES_MIN
    q_ext[small] = _small_particle(m, x[small])
    if not small.all():
        q_ext[~small] = _series(m, x[~small])
    return q_ext
