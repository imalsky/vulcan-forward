# Method

How the engine goes from chemistry parameters to a spectrum, with the source of each method. Results and the evidence
behind the rules are in `notes.md`.

## Modules

| Module | Job |
|---|---|
| `constants` | Every fixed number, under four headings (physical constants, fixed model choices, numerical tolerances, defaults a caller may override), the default molecule table, the profile-key check |
| `paths` | The data root: k-tables and CIA tables |
| `exomolop` | ExoMolOP k-table ingestion, header checks, provenance |
| `fetch_exomolop` | The offline fetcher |
| `fetch_hitran` | The offline builder of a k-table from HITRAN lines, for CS2, which ExoMolOP lacks |
| `ckd` | (T, P) interpolation of log k, and the random-overlap mixture for emission |
| `vulcan_chem` | The import-order preamble, `select_network` and `build_chem_model`, the chemistry driver's setup |
| `_chem_model` | Theta to the converged column, forward-mode differentiable: `_ChemSetup` (what a build fixes, a proposal's initial state and exit report), `_ChemSolves` (every solve entry point) |
| `_chem_layout` | `ChemParams`, the positional layout, `ConvDiag` |
| `_elemental` | The composition masks, the elemental repair, the C/O margin |
| `interp_map` | Chemistry grid to RT grid |
| `exojax_rt` | The transmission and emission models |
| `_rt_geometry` | Radius and gravity anchors, layer boundaries, the tau = 2/3 level |
| `_rt_opacity` | The optical depth: lines, CIA, Rayleigh, clouds, the aerosol |
| `mie` | The extinction efficiency of a homogeneous sphere |
| `aerosol` | Condensate extinction tables: the size average, the band mean, the loader |
| `fetch_aerosol` | The offline builder of those tables |

## Chemistry

`build_chem_model` runs VULCAN 3 (a JAX port of VULCAN; Tsai et al. 2021) once for its pre-loop, then re-converges the
column per proposal. Rate constants and the T- and composition-dependent structure ($D_{zz}$, $v_m$, $v_s$, $K_{zz}$, the
initial carry geometry) are rebuilt on-graph, and so are the cross sections of the gases in `T_cross_sp`. With
photochemistry on, the case's own config file states the star
the photolysis reads (`r_star`, `orbit_radius`, `sflux_file`; `cfg_overrides` may replace a value, not supply a missing
key), and `r_star` must be the RT's `rstar_cm`.

### Parameter vector

`ChemParams(lnZ, c_o, lnKzz, tp, s_o, lnM)` is the named form. `params_from_vector` and `ChemParams.to_vector` convert
to and from the positional layout `[lnZ, c_o, lnKzz, *extras, *tp]`, where the extras are the `chem_extras` the model was
built with (a subset of `CHEM_EXTRAS`; none by default). Without a `tp_eval` hook the tail is one entry, a
uniform temperature offset in K. A warm continuation carries three references: `lnZ_ref`, `c_o_ref`, `s_o_ref`.

`lnM` is the planet mass: the chemistry's gravity at the reference level, $g_s = G M_p / R_p^2$ from the vulcan3 config,
becomes $g_s e^{\ln M}$ at the config's $R_p$. `_prep` gives the scaled $g_s$
to the start geometry (vulcan3's `update_mu_dz_jax`, hence g, Hp, dz, the diffusion and the element-budget reference)
and to the carry's `r_gs`, which the runner's in-loop refresh reads; with only one of the two the first refresh would
put the column back at the config's mass. The temperature is not rebuilt: it is the build's profile or the `tp_eval`
hook's. A warm start needs no mass reference, because the composition guess does not depend on gravity. With no mass
given (`ChemParams`' Python default 0.0), `_prep` keeps the build's gravity as the Python float vulcan3 built: the same
value as a jax scalar moves the eager refresh scan by an ulp.

The RT takes the same multiple separately (`transmission_depth_r(..., lnM=)`), and the caller passes the same value to
both, so both scale GM by $e^{\ln M}$. The radius anchors differ: the chemistry puts the config's $R_p$ and $g_s$ at the
interface nearest 1 bar on a gas giant (vulcan3 `_transport_setup.py`, `_RP_REF_PRESSURE` and `pref_indx`), the RT puts
$R_{\rm ref} e^{\ln R_0}$ and $g_{\rm ref} e^{\ln M - 2 \ln R_0}$ at `p_ref_bar` (`transmission_depth_r`, through
`_anchor_to_grid_bottom`), and the chemistry radius does not follow `lnR0`. Equal `lnM` therefore gives equal GM, not
equal $g(P)$; the gravity ratio is $e^{-2 \ln R_0}$.

### Hot cross sections

For a gas in `T_cross_sp`, vulcan3 interpolates $\log_{10}\sigma$ linearly in temperature between that gas's two nearest
files, the room-temperature file (300 K) being one of them. It holds the end file outside their range, and it keeps the
room-temperature value at a wavelength that either file lacks (`photo_setup._bin_T_dependent`, after VULCAN 2's
`op.py`). vulcan3 does this once, at the build's temperatures. `_layer_cross_sections` runs the same function at both
ends of every interval between file temperatures, and `_LayerCrossSections.at` interpolates between those ends at the
proposal's temperatures, so the arrays equal vulcan3's to rounding (`tests/test_layer_cross_sections.py`). A proposal
carries $(n_{gas} + n_{branch}) \times n_z \times n_\lambda$ float64 values more.

A cross section jumps at a file's temperature wherever two neighbouring files cover different wavelengths, for example
water's at 573 K, so the converged column has small steps in temperature. A derivative from `converged_y_jvp` is the slope
between the steps and leaves them out.

### Composition map

The theta targets are column ratios to elemental H: He fixed, O and N times $Z$, C times $Z e^{c_o}$, S times
$Z e^{s_o}$. A cold solve starts from the network's Gibbs equilibrium at the proposal's T-P and ratios; a warm solve from
a converged column with only the composition increments applied through masks. Either way the guess goes through the
repair: renormalize to $\sum_i n_i = M$ per layer, solve the linear system for one common factor per element's adjuster
species (He; H2O; CO and CH4; N2; H2S and CS2), and repeat. The residual is about $10^{-15}$ relative; `audit_init` measures it.
N rides on $Z$, so N/O stays at the baseline: a free N would add a parameter that NH3 and HCN, weak on hot planets,
barely constrain (a decision of vulcan-retrieval's maintainer; VULCAN 2 sets each element's ratio separately).

### Warm C/O guess

A warm guess moves carbon by the sign of the step $c$. A lower C/O scales every carbon carrier that holds no sulfur by
$e^c$ and gives the oxygen they release to the oxygen carriers that hold no carbon and no sulfur (H2O, OH, O, NO, ...)
through one factor for the column, $b = 1 + (1 - e^c) O^C / O^O \ge 1$, with $O^C$ and $O^O$ the oxygen in each group
summed over layers without a thickness weight, the convention of the repair's totals. A higher C/O adds each layer's
carbon increment, $(e^c - 1)$ times the carbon in those carriers, as CH4 (the network must hold CH4; the build
refuses one that does not): no oxygen moves, so the guess is non-negative at any C/O, above 1 included, and each
layer's carbon in those carriers rises by the same factor. The repair that follows can still give no physical
column, from a column short of H2O for one, and the start is then refused as any other (`warm_start_ok`). Scaling the carriers on the way up instead
needs $b > 0$, which fails once $c \ge \ln(1 + O^O / O^C)$, near C/O = 1 on a hot column; `co_bz_bound` and
`co_bz_margin` still report that number, as a measure of how close a column is to carbon-rich. The solve then relaxes
the added CH4 to the column's own carriers. The chemistry is gas-phase: it holds no graphite, which at C/O above 1
would take carbon out of the gas on cooler columns (Tsai et al. 2017, ApJS 228, 20; Moses et al. 2013, ApJ 763, 25), so a
C/O above 1 is the gas's.

Sulfur carriers move with neither group (CS2 and OCS do not move with $c$, SO and SO2 take no oxygen), so the C/O step
never moves sulfur. A higher S/O adds each
layer's sulfur increment as H2S, so no carbon or oxygen moves with sulfur; a lower one scales every sulfur carrier
down. The repair then fixes each element on its group, sulfur on H2S and CS2 (on cold columns CS2 can hold most of
the sulfur).

### Kzz

$e^{\ln K_{zz}}$ multiplies the config's profile.

### Condensation

Condensation follows the live T(P): `_prep` rebuilds every T-dependent condensation array per proposal. The cold-trap
index and the active-layer set are discrete, so a jvp through a condensing state is valid only away from those switches.
A condensing model does not reduce to a condensation-free one when nothing condenses: the `fix_species` pin freezes the
reservoirs at their `stop_conden_time` state. Enable it only where the species condenses.

### Derivatives

The runner's `lax.while_loop` supports jvp, not vjp, so forward mode is the end-to-end route. `converged_y_jvp` holds the
tangent to the same change-over-lookback tolerance as the column.

## Opacity

ExoMolOP (Chubb et al. 2021) publishes k-tables built from the ExoMol and HITEMP high-temperature line lists with H2/He
broadening applied; HITRAN's 296 K tabulation and air broadening read window opacity low in a hot hydrogen atmosphere. Its
petitRADTRANS-format tables (Mollière et al. 2019), about 389 MB per species, are read as they are:

- The quadrature is petitRADTRANS' split scheme, 8 Gauss-Legendre points on [0, 0.9] plus 8 on [0.9, 1]. Nodes and weights
  come from the file; nothing downstream assumes 16-point Gauss-Legendre.
- The pressure grid stops at $10^{-5}$ bar while the RT column runs to $10^{-9}$ bar. Layers above reuse the $10^{-5}$ bar
  entry (lines are Doppler-dominated there; petitRADTRANS does the same). `load_tables` logs this.
- `kcoeff` is cm$^2$ per molecule, the convention `opacity_profile_xs_ckd` consumes. `_header` refuses other units.

exojax (Kawahara et al. 2022) computes cross sections directly on the output grid and warns below $R = 700\,000$, so a
JWST-band model at $R$ near 1500 is biased; correlated-k integrates once, offline.

### Mixtures

exojax's `opacity_profile_xs_ckd` takes one species. Tables are per species because the composition changes every run, so
they are combined under random overlap (Lacis & Oinas 1991; Amundsen et al. 2017): the absorbers' line positions are taken
as uncorrelated within a band. Both forms are written in JAX, so tangents pass through.

**Transmission** needs no mixed table. Uncorrelated gases multiply their band-mean transmissions along a chord, so

$$\mathcal{T}(b) = e^{-\tau_c(b)} \prod_m \sum_i w_i\, e^{-\tau_{m,i}(b)},$$

with $\tau_{m,i}$ gas $m$'s chord optical depth at ordinate $i$ and $\tau_c$ the continua's (`_rt_opacity._chord_depths`).
This is the exact random overlap at the tables' quadrature, whatever the number or the order of the gases.

**Emission** has a source at every layer, so it needs one $k$-distribution for the mixture. `ckd.overlap` forms every
pairwise sum with weight $w_i w_j$, sorts them, and averages the sorted distribution over each ordinate's bin of $g$, whose
widths are the weights; `ckd.fold` adds one gas at a time. The mean is of $\ln k$, which Amundsen et al. (2017, section
3.2.2) name as the more accurate choice; they average $k$ to save time. On a 15-gas column against the exact combination,
the emitted flux is then off by 0.07 % on average and 0.2 % at most, against 0.19 % and 0.9 % for the mean of $k$; an
inverted temperature profile reaches 0.5 %, against 2.7 %. The mean taken is of $\ln(\tau + 2^{-40})$, with $\tau$ the
layer's optical depth (`constants.TAU_THIN_LAYER`), so an absent gas needs no special case and has a derivative.

Reading the sorted distribution at the nodes instead of averaging it over the bins is wrong for both. A trace gas's strong
lines fill a narrow range of $g$ near 1, which the nodes miss, so each fold drops part of the weaker gas.

### Continua

CIA (H2-H2, H2-He, always on), H2 and He Rayleigh in transmission only (on unless `use_rayleigh` is `False`, a bool:
any other value is refused; it is scattering, and the emission solver is pure absorption), exojax's `powerlaw_clouds`, $\kappa(\nu) = \kappa_0 (\nu / \nu_0)^\alpha$ per gram of atmosphere, and a grey deck below a free
pressure, in transmission and in emission (in emission the opaque layers radiate at the temperature of the level they
sit at). The power law is a uniformly mixed nuisance, not a physical cloud. All are smooth across a band, so their band
value adds identically to every g-ordinate.

### Aerosol

A fourth continuum, in transmission only: the extinction of one named condensate, uniformly mixed, with two free
numbers, `aerosol = [log10 X, log10 r_med]`. $X$ is the condensate's mass mixing ratio (grams per gram of atmosphere)
and $r_\mathrm{med}$ the median grain radius in um. Like the power law it is an opacity, not a cloud model: it has no
top, no base and no formation physics, only a material's spectral shape. It is absent from emission, where the solver
is pure absorption and a grain's extinction is partly scattering: `build_emis_model` refuses a transmission model that
carries one, and a profile that states the aerosol keys.

The grains are homogeneous spheres with a log-normal number distribution in radius,
$dN/d\ln r \propto \exp[-\ln^2(r/r_\mathrm{med}) / (2\sigma^2)]$, and the opacity per gram of condensate is

$$\kappa(\lambda, r_\mathrm{med}) = \frac{3 \langle r^2 Q_\mathrm{ext}(m, 2\pi r/\lambda) \rangle}{4 \rho \langle r^3 \rangle},$$

each average over that distribution, $\rho$ the bulk density and $m = n + ik$ the refractive index. The layer optical
depth is $X \kappa\, \Delta P / g$, as for the power law. The width $\sigma$ (`aerosol_ln_sigma`, in ln r) is the case's:
a table is built at one width and the build refuses a table of another. The file names its species, and a file of
one species under another's name is refused.

$Q_\mathrm{ext}$ is the Mie series (Bohren & Huffman 1983, chapter 4 and appendix A): the logarithmic derivative of
$\psi_n(mx)$ by downward recurrence, started $16 + 8 |mx|^{1/3}$ orders above the larger of $|mx|$ and the last order
$x + 4x^{1/3} + 2$ (Wiscombe 1980), and the Riccati-Bessel functions of $x$ by upward recurrence. Below $x = 0.05$,
where the series cancels, the expansion in powers of $x$ replaces it (Bohren & Huffman 1983, chapter 5).

`fetch_aerosol` builds one table per species, offline: 81 median radii from 0.001 to 10 um, wavelengths from 0.9 to
16 um at R = 2000, the size average taken over 7 $\sigma$ either side of the median (small grains at short wavelengths
weight the integrand by $r^6$, which puts its peak $6\sigma^2$ above the median; a width above 0.5 would move that
peak toward the window's edge, so no wider table is built). The refractive indices are the
compilation of Kitzmann & Heng (2018), read at one pinned commit of its repository and checked against a recorded
hash; a species' name is the compilation's file stem, which states the polymorph:

| Species | Material | Laboratory source | Density (g cm$^{-3}$) |
|---|---|---|---|
| `SiO2_alpha` | crystalline alpha quartz, measured at 928 K | Zeidler et al. (2013); Philipp, in Palik (1985) | 2.648 |
| `MgSiO3_amorph_sol-gel` | amorphous enstatite | Jäger et al. (2003) | 3.194 |
| `Mg2SiO4_amorph_sol-gel` | amorphous forsterite | Jäger et al. (2003) | 3.214 |
| `SiO` | amorphous silicon monoxide | Wetzel et al. (2013); Philipp, in Palik (1985) | 2.18 |

The densities are exojax's, and the crystal's stands in for the glass; SiO, which exojax lacks, takes the bulk value
Wetzel et al. (2013) use (Hass & Salzberg 1954): $\kappa \propto 1/\rho$, so another density only
rescales the fitted $X$. At the build the RT reads the table named by the profile's `aerosol`, averages it over each
band (the exact mean of the table's piecewise-linear $\kappa$ in wavenumber) and keeps $\ln \kappa$. A call
interpolates $\ln \kappa$ linearly in $\log_{10} r_\mathrm{med}$. A radius outside the table raises when the call is
eager and gives a NaN spectrum under `jax.jit`: nothing is clamped.

### Bounds

The band must lie inside 1-15 um (`constants.WIDE_BAND_NU_MIN`, `WIDE_BAND_NU_MAX`): shortward of 1 um the Na and K
resonance lines and hazes set the spectrum, and the model has neither. Every RT temperature must lie inside
`constants.T_OPA_MIN_K` to `T_OPA_MAX_K` (200-3000 K, the span both CIA tables cover; the build refuses installed
tables that do not), because the k-table and CIA interpolations clamp at their edges. This window bounds the opacity
only: the chemistry's equilibrium start is known to break down below about 225 K, where a solve raises or comes back
uncertified. A column
outside the window raises when the call is eager; under `jax.jit` nothing can raise, so the spectrum comes back NaN and
the caller checks it. The same holds for a mean molecular weight below that of atomic hydrogen and for a mixing ratio
outside [0, 1]. Planet radius, gravity, stellar radius, the grid bottom `art_pbtm_bar` and the reference pressure
`p_ref_bar` have no default and must be finite and positive. The grid bottom may not lie
below the k-table pressure ceiling; layers above the tables' lowest pressure reuse its entry, as petitRADTRANS does.

The core absorbers are H2O, CO2, CO, CH4, NH3, HCN, H2S and SO2, the main carriers of oxygen, carbon, nitrogen and
sulfur in a hydrogen-dominated atmosphere (Moses et al. 2013), seven of them measured in transmission with JWST
(Rustamkulov et al. 2023; Bell et al. 2023; Welbanks et al. 2024; Fu et al. 2024), and C2H2, OCS and SO, which reach
tens to hundreds of ppm in this model's own columns. `constants.CORE_MOLECULE_BANDS_UM`
lists where each absorbs: H2O everywhere, the others where the table's R = 100 band-mean cross-section at 1000 K and
1 mbar is at least 1 % of its peak. Where the band overlaps a molecule's range and the molecule is not in the RT, the
build refuses H2O, CO2, CO, CH4 and NH3 (`constants.REQUIRED_MOLECULES`) and warns for the other six, which depend
on the planet; the warned names come back as `unlisted_core_molecules` for the consumer to report. No setting leaves
a required one out: a column that holds none of it lists the molecule at zero mixing ratio. A molecule outside the
core set may be left out freely.

### Fetching tables

`fetch_exomolop` resolves URLs by walking ExoMolOP's three levels of pages, because filenames follow no one pattern. The
isotopologue must be the principal one, and an unknown naming form raises. The dataset ExoMol marks recommended wins;
with none marked, or several, the last one listed wins. Within it the natural-abundance file wins over the principal
isotopologue, because VULCAN tracks a total molecular VMR. Only the R1000 0.3-50 um product is accepted, since all
tables in a mixture must share a band grid.

### HITRAN-built tables

ExoMol has no CS2 line list, so `fetch_hitran` builds `CS2.ktable.h5` from HITRAN (Gordon et al. 2026), offline, in the
layout and on the band, temperature, pressure and quadrature grids of the installed ExoMolOP tables:

- Lines: every CS2 isotopologue HITRAN holds, from its public line-by-line API. HITRAN scales each intensity by the
  isotopologue's terrestrial abundance, so their sum is the natural-abundance cross section that a total CS2 VMR needs.
  The download's line count and SHA-256 go to `provenance.json`.
- Broadening: HITRAN's air half widths and temperature exponents, with no self broadening. HITRAN has no H2 or He widths
  for CS2; the table says so in its provenance.
- Cross section: exojax's MODIT in its open form, on 4000 log-spaced points per R = 1000 band, with each line cut 25
  cm$^{-1}$ from its centre. The cut is a fixed number of grid points across a chunk of 64 bands, so it grows by up to
  6.6 % toward the chunk's upper edge. The open form sums every line within the cut and none beyond it, so a band's
  value barely depends on how the bands are grouped into chunks: band means agree to 9.3e-4 across a seam. Partition
  functions are HAPI's TIPS-2021 sums, HITRAN's current
  ones, per isotopologue; the Doppler width uses the principal isotopologue's mass (the others are within 1.3 % in
  width).
- k-coefficients: each band's 4000 values are sorted, given the midpoint cumulative coordinate $(j + 1/2)/4000$, and
  interpolated at the file's 16 g-ordinates.

HITRAN tabulates lines for 296 K with an intensity cut there, so the hot bands that a 1000-2000 K atmosphere populates
are missing: the table is a lower bound on the CS2 opacity of a hot atmosphere. `tools/hitran_reference.py` writes
HAPI's line-by-line cross section (Kochanov et al. 2016) from the same lines, which `tests/test_fetch_hitran.py`
compares with the table.

## Grid map

`interp_map` interpolates linearly in log pressure with `jnp.interp`, so tangents pass. It is not column- or
mass-conservative and can smear photochemical transitions sharper than the ART layer spacing. The consumers' vertical-grid
ladders refine both grids under this one rule, so they do not measure its own error.

## Geometry

exojax defines `radius_btm` and `gravity_btm` at the lower boundary of the bottom layer, half a log-layer below the deepest
centre. A published planet radius is the transit radius, near the millibar photosphere. Handing exojax the literature pair
stacks the whole column on top of a radius that already is the photospheric one.

Hydrostatic equilibrium at fixed GM, with $g(r) = g_{\rm ref} (r_{\rm ref} / r)^2$, is

$$\frac{dr}{d\ln P} = -C(P) r^2, \qquad C = \frac{k T}{\mu m_u g_{\rm ref} r_{\rm ref}^2},$$

and $u = 1/r$ linearizes it: $u(P) = u_{\rm ref} + \int_{\ln P_{\rm ref}}^{\ln P} C \, d\ln P$. No ODE solve is needed and the
result stays differentiable. The integration nodes extend half a layer past both end centres, holding the end layer's T
and mean molecular weight.

Gravity inside the column is inverse-square at layer midpoints, the law exojax's height integrator uses, so opacity columns
and heights share one gravity.

### Emission anchor

The slant path through a hot Jupiter's limb is 35-90 times the vertical one (Fortney 2005), so transmission sees near a
millibar while the dayside photosphere sits near 0.1 bar. Using the transit radius and gravity for emission biases
planet-to-star flux ratios by 5% typically and 10-25% for low-gravity hot Jupiters (Fortney et al. 2019). 0.1 bar is HyDRA's
convention (Gandhi & Madhusudhan 2018). `eclipse_flux_tau` goes further and applies the radius at vertical
$\tau = 2/3$ per k-ordinate.

## Emission solver

`ArtEmisPure.run_ckd` hard-codes `rtrun_emis_pureabs_ibased`, which has no bottom-boundary term, so every photon entering
the grid from below is lost. `_run_emis_ckd_linsap` is upstream's flatten-solve-reweight with `ibased_linsap` in its place.
The flatten is g-major and band-minor, matching `jnp.tile`'s tiling of the source: element $(g, b)$ lands at flat index
$g n_b + b$ on both sides. The g-weights multiply the flux, because the k-distribution reorders wavenumber within a band.

The source lives at the layer boundaries (`_boundary_temperature`): midpoints of the layer centres, and the two ends
extrapolate linearly. A boundary at or below 0 K (adjacent end layers more than 3x apart) is a negative source and is
refused: an error when eager, a NaN flux under `jax.jit`.

## Glossary

| Symbol | Meaning |
|---|---|
| `lnZ`, `c_o`, `s_o` | ln of the metallicity, C/O and S/O multiples of the baseline |
| `lnKzz` | ln of the eddy-diffusion multiple |
| `Dzz` | Molecular diffusion coefficient |
| `T`, `T_art`, `Ti` | Temperature on the chemistry grid, on the ART grid, at interfaces |
| `P`, `logP_*`, `lnp_*` | Pressure, log10 pressure, natural-log pressure |
| `M`, `Mn` | Total number density per layer |
| `Hp_i`, `Hpi_i` | Scale height at cells and at interfaces |
| `A0`, `A`, `B`, `Bs`, `E_np`, `Msys` | Column element totals and the matrices of the elemental repair |
| `R0_*` | Baseline column ratios to H |
| `lnR0`, `lnM` | ln of the radius multiple (RT-only) and of the mass multiple (RT, and the chemistry when the caller passes it) |
| `Rp*` | Planet radius |

## References

- Amundsen, D. S., et al. 2017, A&A, 598, A97, doi:10.1051/0004-6361/201629322
- Bohren, C. F., & Huffman, D. R. 1983, Absorption and Scattering of Light by Small Particles (Wiley)
- Chubb, K. L., et al. 2021, A&A, 646, A21, doi:10.1051/0004-6361/202038350
- Fortney, J. J. 2005, MNRAS, 364, 649, doi:10.1111/j.1365-2966.2005.09587.x
- Fortney, J. J., Lupu, R. E., Morley, C. V., Freedman, R. S., & Hood, C. 2019, ApJL, 880, L16, arXiv:1904.00025
- Gandhi, S., & Madhusudhan, N. 2018, MNRAS, 474, 271, arXiv:1710.06433
- Gordon, I. E., et al. 2026, JQSRT, 109807, doi:10.1016/j.jqsrt.2026.109807 (HITRAN2024)
- Heng, K., & Kitzmann, D. 2017, MNRAS, 470, 2972, doi:10.1093/mnras/stx1453 (the test of the cloud deck)
- Jäger, C., et al. 2003, A&A, 408, 193, doi:10.1051/0004-6361:20030916
- Kochanov, R. V., et al. 2016, JQSRT, 177, 15, doi:10.1016/j.jqsrt.2016.03.005 (HAPI)
- Kawahara, H., et al. 2022, ApJS, 258, 31
- Kitzmann, D., & Heng, K. 2018, MNRAS, 475, 94, doi:10.1093/mnras/stx3141
- Lacis, A. A., & Oinas, V. 1991, J. Geophys. Res., 96, 9027, doi:10.1029/90JD01945
- Mollière, P., et al. 2019, A&A, 627, A67
- Tsai, S.-M., et al. 2021, ApJ, 923, 264
- Wiscombe, W. J. 1980, Appl. Opt., 19, 1505, doi:10.1364/AO.19.001505
- Zeidler, S., Posch, Th., & Mutschke, H. 2013, A&A, 553, A81, doi:10.1051/0004-6361/201220459
