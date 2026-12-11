"""Write the HAPI reference for the HITRAN-built CS2 table: tests/data/hitran_cs2_hapi_ref.npz.

HAPI (Kochanov et al. 2016), HITRAN's own line-by-line code, computes the CS2 cross section from the same lines as
``fetch_hitran``, at one temperature and pressure, in two windows of the table's bands: the nu3 band and the nu1 + nu3
band. Its per-line Voigt sum is independent of exojax's MODIT; the settings match the table's (air broadening, no line
shift, lines cut at 25 cm^-1). The fixture stores each band's mean cross section, the same mean through the table's
k(g) rule and 16-point quadrature, and the provenance. From the repository root, with the lines ``fetch_hitran``
downloads saved as one or more .par files:

    python tools/hitran_reference.py <work-dir> <lines.par> [<lines.par> ...]

HAPI keeps its line table in <work-dir>. About ten minutes.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "tests" / "data" / "hitran_cs2_hapi_ref.npz"
T_K, P_BAR = 1000.0, 0.1  # nodes of the table's grids
ATM_PER_BAR = 1.0 / 1.01325
WINDOWS_CM1 = ((1525.0, 16), (2170.0, 16))  # (lower edge, bands): nu3 and nu1 + nu3
STEP_CM1 = 5.0e-4  # HAPI's grid step: a tenth of the Voigt half width at 1000 K and 0.1 bar


def main(argv: list[str]) -> int:
    """Compute the reference band means and write the fixture."""
    import h5py
    import hapi

    from vulcan_forward import constants, exomolop, fetch_hitran

    work, pars = Path(argv[0]), [Path(a) for a in argv[1:]]
    text = "".join(p.read_text() for p in pars)
    number, isotopologues, _ = fetch_hitran._SPECIES["CS2"]
    lines = fetch_hitran.parse_par(text, number, isotopologues)
    table = exomolop.table_path(exomolop.available()[0])  # the band grid every installed table shares
    with h5py.File(table, "r") as f:
        grid, samples, weights = (np.asarray(f[k]) for k in ("bin_edges", "samples", "weights"))
    edges, means, quad_means = [], [], []
    work.mkdir(parents=True, exist_ok=True)
    rows = np.array(text.splitlines())
    for lo, n in WINDOWS_CM1:
        b0 = int(np.searchsorted(grid, lo))
        e = grid[b0 : b0 + n + 1]
        near = (lines.nu > e[0] - constants.HITRAN_WING_CM1) & (lines.nu < e[-1] + constants.HITRAN_WING_CM1)
        (work / "CS2.data").write_text("\n".join(rows[near]) + "\n")
        header = hapi.prepareHeader(hapi.prepareParlist(dotpar=True))
        header["table_name"] = "CS2"
        (work / "CS2.header").write_text(json.dumps(header, indent=2))
        hapi.db_begin(str(work))
        nu, xs = hapi.absorptionCoefficient_Voigt(
            SourceTables="CS2",
            Environment={"T": T_K, "p": P_BAR * ATM_PER_BAR},
            WavenumberRange=[e[0], e[-1]],
            WavenumberStep=STEP_CM1,
            WavenumberWing=constants.HITRAN_WING_CM1,
            Diluent={"air": 1.0},
            LineShift=False,
            HITRAN_units=True,
        )
        band = np.searchsorted(e, nu, side="right") - 1
        edges.append(e)
        means.append([xs[band == b].mean() for b in range(n)])
        # the table's k(g) rule on HAPI's grid: sort each band, midpoint coordinate, interpolate at the samples
        kg = []
        for b in range(n):
            srt = np.sort(xs[band == b])
            kg.append(np.interp(samples, (np.arange(srt.size) + 0.5) / srt.size, srt))
        quad_means.append(np.array(kg) @ weights)
    meta = {
        "script": "tools/hitran_reference.py",
        "hapi": version("hitran-api"),
        "t_k": T_K,
        "p_bar": P_BAR,
        "step_cm1": STEP_CM1,
        "wing_cm1": constants.HITRAN_WING_CM1,
        "line_sha256": hashlib.sha256(text.encode("ascii")).hexdigest(),
        "line_count": int(lines.nu.size),
        "band_grid_from": table.name,
        "made": f"{dt.date.today():%Y-%m-%d}",
    }
    np.savez(
        OUT,
        edges=np.array(edges),
        band_mean=np.array(means),
        band_mean_quadrature=np.array(quad_means),
        meta=json.dumps(meta),
    )
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
