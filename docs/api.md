# API

The Python entry points of `vulcan_forward`, in the order a consumer calls them. Names that start with `_` are
internal. The method behind each step is in [method.md](method.md). The profile keys and their units are in
[settings.md](settings.md). How the parts fit is in [architecture.md](architecture.md).

Rules that hold for every function below:

- A bad input raises when the problem is first visible, with the value and the remedy. Nothing is clipped or
  defaulted silently. Settings raise `ValueError`. Missing data raises `FileNotFoundError` and names the fetch
  command.
- Under `jax.jit` nothing can raise. A column outside the model's range comes back as a NaN spectrum, and an
  uncertified solve comes back as a NaN column. The caller checks for both.
- Shapes are written `[nz, ni]`: `nz` chemistry layers, `ni` species, `nlayer` RT layers, `nband` bands, `ng`
  g-ordinates, `N` lanes or jobs, `D` tangent directions.
- Import `vulcan_chem` before `exojax_rt` ([architecture.md](architecture.md), section "Import order").

## Chemistry

| Function | Arguments | Returns |
|---|---|---|
| `vulcan_chem.select_network(network, atom_list)` | network file (a path vulcan3 resolves); elements, comma-separated or a sequence | `None`. Sets `VULCAN3_NETWORK` and `VULCAN3_ATOM_LIST`. Raises `RuntimeError` if the environment, or a vulcan3 already imported, holds another pair. `build_chem_model` calls it. |
| `vulcan_chem.build_chem_model(profile, tp_eval=None, n_tp_params=0, chem_extras=())` | `profile`: [settings.md](settings.md). `tp_eval(tp, p_bar)`: T(P) in K on the bar grid, from the temperature block `tp`. `n_tp_params`: entries `tp_eval` takes. `chem_extras`: subset of `CHEM_EXTRAS` | The chemistry model, a namespace (below). |

`build_chem_model` raises `ValueError` for any of these:

- an unknown profile key
- a missing `network`, `atom_list`, `vulcan_cfg_name`, `use_photo` or `yconv_cri`
- a `yconv_cri` that is not finite and positive
- a fractional `nz`, `count_min` or `count_max`
- `tp_eval` and `n_tp_params` that disagree
- unknown or repeated `chem_extras`, or `s_o` on a network with no sulfur
- a `cfg_overrides` key that `vulcan3.validate_overrides` refuses, that the profile also sets, or that cannot act
  (section "cfg_overrides" of [settings.md](settings.md))
- a non-empty `T_cross_sp` (hot UV cross sections) with photochemistry off
- a condensing species with no reaction
- a chemistry planet whose G Mp disagrees with `gs_cgs rp_cm^2`
- with photochemistry on, a stellar radius that disagrees with `rstar_cm`, or a stellar spectrum that does not cover
  the network's photolysis thresholds

Condensation together with `use_sat_surfaceH2O` raises `NotImplementedError`. A network with no `NASA9/` folder
beside it raises `FileNotFoundError`.

The chemistry model holds:

| Field | Meaning |
|---|---|
| `converged_y`, `converged_y_batch`, `converged_y_queue`, `converged_y_jvp`, `run_diag` | The solves (section "Solves"). |
| `conv_normal_at_exit(final)` | The certificate of a raw `run_diag` final carry, bool. |
| `audit_init(theta, warm_y=None, lnZ_ref=0.0, c_o_ref=0.0, s_o_ref=0.0)` | A host-side audit of the start column, as a dict: `density_closure_max_rel`, `ratios_to_H`, `baseline_ratios_to_H`, `target_ratios_to_H`, `dln_CO_achieved`, `dln_SO_achieved` (with sulfur), `ratio_max_rel_err`, `min_repair_factor`, `atom_ini_max_rel_err`. |
| `warm_start_ok(theta, warm_y, lnZ_ref=0.0, c_o_ref=0.0, s_o_ref=0.0)` | Scalar bool: whether a solve from `warm_y` has a physical start. It runs no solve, and it works under jit and vmap. |
| `prep_pv(theta)` | The start state's `ProfileVars`, without a solve. For tests and diagnostics. |
| `co_bz_bound` | `co_bz_margin(y0)`: the C/O margin of the build's column. |
| `co_bz_margin(y)` | ln(1 + O^O / O^C) on the column `y`: the `c_o` step at which its sulfur-free carbon carriers would hold all the oxygen of its O-only carriers. No solve depends on it ([method.md](method.md), section "Warm C/O guess"). |
| `y0` | The build's column `[nz, ni]`, cm^-3. |
| `T_base`, `p_bar`, `dz` | The baseline temperature `[nz]` in K, the pressure `[nz]` in bar, the build's layer thickness `[nz]` in cm (at the config's mass: a solve at `lnM` != 0 builds its own). |
| `sidx`, `species_masses`, `compo_array`, `atom_list` | Species name to column index; molar mass per species `[ni]` in g/mol; atoms per species `[ni, n_atoms]`; the element of each `compo_array` column (all of vulcan3's composition table, not only the network's). |
| `nz`, `ni`, `chem_extras`, `count_max`, `yconv_min`, `conden_spec` | Sizes, the layout's extras, the step cap, the loose-branch tolerance, and the condensation metadata (`None` when condensation is off). |

`vulcan_chem.bz_margin(y, n_o, carbon_mask, o_only_mask)` is the margin itself, for any masks. It returns a float.

## Parameter vector

| Name | Meaning |
|---|---|
| `ChemParams(lnZ=0.0, c_o=0.0, lnKzz=0.0, tp=(), s_o=0.0, lnM=0.0)` | The named form, a JAX pytree. `lnZ`, `c_o`, `lnKzz`, `s_o` are natural logs of multiples of the baseline. `lnM` is the natural log of the planet-mass multiple: the chemistry's gravity at the config's reference level scales by e^lnM at the config's radius. `tp` is the `tp_eval` block, or one uniform temperature offset in K when there is no hook. A `tp` of the wrong length is refused by the first solve. |
| `ChemParams.to_vector(extras=())` | The vector `[lnZ, c_o, lnKzz, *extras, *tp]`, float64. Pass the model's `chem_extras`. The optional layout governs only the vector form: a solve given `ChemParams` reads `s_o` and `lnM` directly, whatever `chem_extras` the model was built with. |
| `params_from_vector(theta, n_tp_params, *, has_tp_eval, extras=())` | `ChemParams` from a vector. Raises `ValueError` if `theta` is not one vector of exactly this layout's length. |
| `CHEM_EXTRAS` | `("s_o", "lnM")`: the optional entries, in their positional order. |

## Solves

Every solve takes `theta` as `ChemParams` or a vector. A cold solve starts from the network's Gibbs equilibrium at
the proposal's T-P and element ratios. A warm solve starts from `warm_y`, a converged column, together with the
composition it was converged at (`lnZ_ref`, `c_o_ref`, `s_o_ref`). To start from the build's column, pass
`warm_y=chem.y0` with the references at 0. Densities are in cm^-3.

| Function | Returns |
|---|---|
| `converged_y(theta, warm_y=None, lnZ_ref=0.0, c_o_ref=0.0, return_conv_diag=False, s_o_ref=0.0, allow_uncertified=False)` | `y [nz, ni]`. Without `return_conv_diag`, an uncertified column raises `RuntimeError` when the call is eager and comes back NaN under jit. `allow_uncertified=True` returns the column as it is. With `return_conv_diag`, the result is `(y, ConvDiag)`. |
| `converged_y_batch(thetas, warm_y=None, lnZ_ref=0.0, c_o_ref=0.0, return_conv_diag=False, s_o_ref=0.0, allow_uncertified=False)` | `y [N, nz, ni]` from `thetas [N, n_theta]` on vulcan3's batched runner. `warm_y` is `[N, nz, ni]`. A reference is a scalar or `[N]`. The certificate rule is `converged_y`'s, applied per lane. A lane matches its solo solve at the convergence scale, not bitwise. |
| `converged_y_queue(thetas, n_lanes, *, chunk=None, warm_y=None, lnZ_ref=0.0, c_o_ref=0.0, active=None, s_o_ref=0.0)` | `(y [N, nz, ni], ConvDiag stacked over N)`. `n_lanes` lanes run at once, and each takes the next job when its column certifies. `active [N]` bool marks padding jobs, which take no steps; it raises `ValueError` if it has another shape. The result is not bitwise the batch's: compare certificates, not bytes. |
| `converged_y_jvp(theta, tangent, warm_y=None, lnZ_ref=0.0, c_o_ref=0.0, s_o_ref=0.0)` | `(y, dy, ConvDiag)`. The solve stops only when both the column and its tangent certify. `tangent` is `[n_theta]`, or `[D, n_theta]` for D directions on one primal solve. `dy` is `[nz, ni]` or `[D, nz, ni]`. Pass the direction in finite-difference-step units and divide `dy` by the step. Raises `ValueError` when one of `theta` and `tangent` is `ChemParams` and the other an array, or for an empty stack. Use this, not `jax.jvp(converged_y)`, and not a `jax.vmap` over directions. |
| `run_diag(theta, return_atm=False, warm_y=None, lnZ_ref=0.0, c_o_ref=0.0, s_o_ref=0.0)` | `(final carry, initial state)`, plus the theta-dependent `AtmStatic` when `return_atm=True`. For diagnostics and adjoint work. |

Every solve refuses a `warm_y` of another shape than the model's `(nz, ni)`. It also refuses a start column that is
not physical (a repair factor at or below 0, or a negative or non-finite density): an error when eager, a NaN column
under jit.

### ConvDiag

The per-solve diagnostics, a `NamedTuple` read from the runner's final state. In a batch or queue each field has a
leading `[N]`.

| Field | Meaning |
|---|---|
| `conv_normal` | bool: the certificate, `vulcan3.conv_normal` at the exit state. On the jvp route it is ANDed with the tangent certificate. |
| `conv_branch` | int32: 1 tight, 2 loose, 0 not certified. It is the column's own branch, even on the jvp route. |
| `accept_count` | int32: accepted steps. On its own it does not show convergence. |
| `longdy`, `longdydt` | The runner's convergence metric at exit, and that metric per lookback time. Both carry a tangent: a caller on a derivative path stops the gradient. |
| `aflux_change` | The largest relative change of the actinic flux at exit. |
| `cell_species`, `cell_layer`, `cell_vmr` | The cell that sets `longdy`: species index, layer index (0 at the bottom), mixing ratio. |
| `t`, `dt` | Integration time and step size at exit, s. |
| `tangent_longdy` | `converged_y_jvp` only: the worst direction's tangent metric. NaN elsewhere. |
| `termination_reason` | int32: a `vulcan3.state.TERM_*` code. 4 is a column frozen at `dt_min`. Under jit, check it with `vulcan3.raise_if_frozen`. |
| `last_delta` | The last trial step's error ratio, to compare with `rtol`. |

## Grid map

| Function | Arguments | Returns |
|---|---|---|
| `interp_map.make_to_art(p_bar_vulcan, p_bar_art)` | chemistry pressures `[nz]` and RT pressures `[nlayer]`, bar | `to_art(profile)`: maps `[nz]` to `[nlayer]`, linear in log pressure. Raises `ValueError` if the RT grid reaches past either end of the chemistry grid, or if `to_art` gets an array of another shape. |

## Transmission

`exojax_rt.build_rt_model(profile)` returns the transmission model. It raises `ValueError` for any of these:

- an unknown key
- a missing or non-positive `rp_cm`, `gs_cgs`, `rstar_cm`, `p_ref_bar` or `art_pbtm_bar`
- a missing `molecules`, `nu_min`, `nu_max` or `art_nlayer`
- a band outside 1-15 um, or a band that needs a required core absorber that is not in `molecules`
- `art_pbtm_bar` deeper than the k-table pressure ceiling, an `art_ptop_bar` not between 0 and `art_pbtm_bar`, or a
  `p_ref_bar` outside the grid
- a bad `art_nlayer`, `rt_integration` or `use_rayleigh`
- `aerosol_ln_sigma` without `aerosol`

A missing k-table or CIA table raises `FileNotFoundError`. A molecule with no entry in the molecule table raises
`KeyError`.

| Field | Meaning |
|---|---|
| `transmission_depth(vmr, vmr_h2, T_art, mmw_art, vmr_he=None, cloud=None, deck=None, aerosol=None)` | Transit depth (R_p(lambda)/R_star)^2, `[nband]`. |
| `transmission_depth_r(vmr, vmr_h2, T_art, mmw_art, lnR0, vmr_he=None, cloud=None, wo_mols=None, lnM=0.0, deck=None, aerosol=None)` | The same depth, with the radius at `p_ref_bar` scaled by e^lnR0 at fixed GM, and GM scaled by e^lnM (pass the same `lnM` to the chemistry: [method.md](method.md) "Parameter vector"). With `wo_mols`, it returns `(depth, depth_wo)`, where `depth_wo [len(wo_mols), nband]` has one molecule left out per row. |
| `jit(fn)` | `jax.jit(fn)` with the k-tables passed as an argument ([architecture.md](architecture.md), section "State"). |
| `nu_grid`, `nu_edges`, `wl_um` | Band centres in cm^-1 `[nband]`, band edges in cm^-1 `[nband + 1]`, band centres in um. A band value is a mean over its band. |
| `p_art_bar` | RT layer pressures `[nlayer]`, bar, from top to bottom. |
| `molecules`, `unlisted_core_molecules` | The RT molecules. The core absorbers of the band that are not among them: a warning for the consumer to report. |
| `aerosol` | The `aerosol.AerosolTable` loaded for the band, or `None`. |
| `art_ptop_bar`, `art_pbtm_bar`, `p_ref_bar`, `rt_integration` | Echoes of the resolved settings. |

The arguments of the spectrum functions, all on the RT grid:

- `vmr`: dict from molecule to `[nlayer]` mixing ratio, one entry per name in `molecules`.
- `vmr_h2`, `vmr_he`: `[nlayer]` mixing ratios of the CIA partners. `vmr_he` is required; `None` raises.
- `T_art` `[nlayer]` in K. `mmw_art` `[nlayer]` in amu.
- `cloud`: `[log10 kappac0, alphac]` for the power law, kappa0 in cm^2 per gram of atmosphere at 3.5 um.
- `deck`: log10 pressure (bar) of an opaque grey deck.
- `aerosol`: `[log10 mass mixing ratio, log10 median radius (um)]` of the profile's condensate.

A `cloud` or `aerosol` of a shape other than `(2,)` raises `ValueError`. So do aerosol values on a model built
without `aerosol`. A column outside the opacity window (T, mean molecular weight, a mixing ratio outside [0, 1]), or
an aerosol radius outside the table, raises when eager and gives a NaN spectrum under jit.

## Emission

`exojax_rt.build_emis_model(trt, profile)` takes the transmission model and the same profile. It reuses the
transmission model's opacities without Rayleigh. It raises `ValueError` for any of these: a missing `gs_cgs` or
`rp_cm`; a stated setting that differs from `trt`'s; any aerosol key, or a `trt` that has an aerosol; a grid that does
not reach `constants.P_REF_EMISSION_BAR`.

Each spectrum function takes the transmission arguments listed above, except `aerosol`, plus `lnR0=0.0`. Fluxes are
in erg s^-1 cm^-2 / cm^-1.

| Field | Returns |
|---|---|
| `emission_flux(vmr, vmr_h2, T_art, mmw_art, vmr_he=None, cloud=None, lnR0=0.0, deck=None)` | Emergent flux at the top of the atmosphere, `[nband]`. |
| `tau_bottom(...)` (same arguments) | The minimum over g of the vertical optical depth at the column bottom, `[nband]`. The consumer checks it and refuses a see-through column. |
| `emission_flux_tau(vmr, vmr_h2, T_art, mmw_art, vmr_he=None, cloud=None, wo_mols=None, lnR0=0.0, deck=None)` | `(flux, tau_bottom)` from one optical-depth build. With `wo_mols`: `(flux, tau_bottom, flux_wo, tau_wo)`, `flux_wo` and `tau_wo` of shape `[len(wo_mols), nband]`. |
| `eclipse_flux_tau(...)` (same arguments) | As `emission_flux_tau`, but each k-ordinate's flux is weighted by (R_phot,g / R_em)^2, where R_phot,g is the radius at tau = 2/3. The eclipse depth is flux / F_star x (R_em / R_star)^2. |
| `eclipse_photosphere(vmr, vmr_h2, T_art, mmw_art, vmr_he=None, cloud=None, lnR0=0.0, deck=None)` | `(p_phot, term)`, each `[ng, nband]`: the pressure in bar where tau reaches 2/3, and each ordinate's term of the eclipse flux. |
| `emission_radius(T_art, mmw_art, lnR0=0.0)` | R_em, the radius at `p_ref_emission_bar`, cm. |
| `nu_grid`, `nu_edges`, `wl_um`, `p_art_bar`, `art_ptop_bar`, `art_pbtm_bar`, `molecules` | As for transmission. |
| `art_nlayer` | RT layers, an int. |
| `p_ref_emission_bar`, `p_ref_bar` | The emission anchor pressure and the transmission one, bar. |

## Tables, data root and provenance

| Function | Returns |
|---|---|
| `paths.set_data_root(root)` | `None`. Sets the data root for this process; it takes precedence over `$VULCAN_FORWARD_DATA`. Raises `ValueError` on an empty path. |
| `paths.data_root()`, `paths.exomolop_dir()`, `paths.opacity_cache_dir()` | `Path`s. Raise `RuntimeError` when no root is set, or when the root or the cache does not exist. |
| `paths.cia_h2h2_file()`, `paths.cia_h2he_file()`, `paths.ensure_layout()` | The two CIA paths; `ensure_layout` creates the root, the cache and `exomolop/`, and returns the root. |
| `exomolop.table_path(molecule)`, `exomolop.available()` | One table's path, which need not exist; the sorted molecules that have a table. |
| `exomolop.provenance()` | `{molecule: {dataset, iso, file, natural_abundance, url, ...}}` from `provenance.json`. Raises `FileNotFoundError` if the record is absent. |
| `exomolop.table_info(molecule)` | A table's header as JSON values: `doi`, `ngauss`, `n_bands`, `t_range_k`, `p_range_bar`, `wl_range_um`, `grid_sha256`, `band_resolution` and more. Raises `FileNotFoundError`. |
| `exomolop.load_tables(molecules, nu_min, nu_max, *, molecule_table=None, verbose=True)` | `logk` per molecule `[nT, nP, ng, nband]`, plus `band_edges`, `nu_bands`, `t_grid`, `p_grid`, `gg`, `gw`, `ng`. `build_rt_model` calls it. |
| `aerosol.load_table(name, ln_sigma, band_edges_cm)` | An `AerosolTable(name, log10_r_um, log_kappa, ln_sigma, density_g_cm3, source)`: ln of the band-mean extinction, cm^2 per gram of condensate, `[nr, nband]`. |
| `aerosol.build_table(wl_um, n, k, density_g_cm3, ln_sigma)`, `aerosol.band_mean(nu, values, edges)`, `aerosol.table_path(name)` | The offline table build, the band mean of a piecewise-linear curve, and a table's path. |
| `constants.fixed_values()` | Every fixed number in `constants` by name, for a run record ([settings.md](settings.md), section "Fixed numbers"). |
| `constants.check_profile_keys(profile)`, `check_band(nu_min, nu_max)`, `check_layer_count(nlayer)`, `check_flag(key, value)`, `check_core_molecules(molecules, nu_min, nu_max)` | The builders' refusals, which a consumer can also run early. |
| `ckd.overlap(a, b, gw)`, `ckd.fold(dts, gw)` | The random-overlap mixture of two g-tables, for emission, and its left fold over a stack. |
| `mie.extinction_efficiency(m, x)` | Q_ext of a homogeneous sphere, `[nx]`. |

## Offline fetch commands

These run once, offline, after the data root is set. Nothing on the model path downloads anything.

| Command | Arguments | Does |
|---|---|---|
| `python -m vulcan_forward.fetch_exomolop` | `--molecules H2O,CO2,...`, `--force` | Downloads the ExoMolOP k-tables and updates `provenance.json`. Python: `fetch_exomolop.fetch(molecules, force=False)`; `fetch_exomolop.resolve(mol)` returns `(url, dataset, iso, natural_abundance)` or `None`. |
| `python -m vulcan_forward.fetch_hitran` | `--molecules CS2`, `--force`, `--workers <n>` | Builds CS2's table from HITRAN lines on the grid of an installed ExoMolOP table. Python: `fetch_hitran.fetch(molecules, force=False, workers=1)`, plus `parse_par`, `k_coefficients` and `HitranLines`. |
| `python -m vulcan_forward.fetch_aerosol` | `--species SiO2_alpha,...`, `--ln-sigma <width>`, `--force` | Builds one condensate table per species at one width. Python: `fetch_aerosol.fetch(species, ln_sigma, force=False)`. |

## Example

```python
from vulcan_forward import vulcan_chem  # first: sets jax x64 and checks exojax is not loaded
from vulcan_forward import constants, exojax_rt, interp_map
import jax.numpy as jnp

profile = {
    "network": "thermo/SNCHO_photo_network_2025.txt",
    "atom_list": ["H", "O", "C", "N", "S"],
    "vulcan_cfg_name": "W39b",  # vulcan3's packaged WASP-39 b config
    "use_photo": False,
    "yconv_cri": 0.01,
    "nz": 20,
    "molecules": ["H2O", "CO2", "CO", "CH4", "NH3", "SO2", "H2S"],
    "nu_min": 1923.0,
    "nu_max": 3571.0,  # 2.8-5.2 um
    "art_nlayer": 30,
    "art_pbtm_bar": 7.0,
    "p_ref_bar": 1.0e-3,
    "rp_cm": 9.1438e9,
    "gs_cgs": 422.0,
    "rstar_cm": 6.484e10,
}
chem = vulcan_chem.build_chem_model(profile)
trt = exojax_rt.build_rt_model(profile)
to_art = interp_map.make_to_art(chem.p_bar, trt.p_art_bar)

theta = vulcan_chem.ChemParams(lnZ=0.0, c_o=0.0, lnKzz=0.0, tp=(0.0,))
y = chem.converged_y(theta)  # [nz, ni], cm^-3; raises if uncertified
x = y / y.sum(axis=1, keepdims=True)  # mixing ratios
col = lambda name: to_art(x[:, chem.sidx[name]])
vmr = {m: col(constants.MOLECULES[m]["vulcan"]) for m in trt.molecules}
depth = trt.transmission_depth_r(
    vmr,
    col("H2"),
    to_art(jnp.asarray(chem.T_base)),
    to_art(x @ chem.species_masses),
    0.0,
    vmr_he=col("He"),
)  # [nband], on trt.wl_um
```

The case is kept small so that it runs quickly on a CPU: 20 chemistry layers and photochemistry off. A science run
states its own layer count and turns photochemistry on. The band holds HCN, C2H2, OCS and SO lines that the RT leaves
out, so the build logs a warning and lists them in `trt.unlisted_core_molecules`. `rp_cm` and `gs_cgs` give the config's G Mp to
within `constants.GM_MATCH_RTOL`, and `art_pbtm_bar` sits above the config's 7.6 bar bottom. `T_base` is the right
temperature only because `tp` is a zero offset.
