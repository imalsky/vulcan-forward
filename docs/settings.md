# Settings

This page lists every setting the engine reads: where it is set, its unit and what the code accepts. A value out of
range is refused with the value and the remedy. It is never clipped. A key the engine does not read is refused by
name.

Where a setting is set:

- **Profile**: a key of the one dict passed to `build_chem_model`, `build_rt_model` and `build_emis_model`. Each
  builder calls `constants.check_profile_keys`, which refuses any key outside `constants.PROFILE_KEYS`.
- **vulcan3 config**: the case's config file, named by `vulcan_cfg_name`. It holds the planet, the star, the T-P and
  Kzz profiles and the solver settings. vulcan3 refuses a file that leaves out a key. `cfg_overrides` replaces a value
  in it.
- **Environment**: a process environment variable.

The case owns its settings. The network, the config, the planet geometry and the column bottom have no default.

## Profile keys

"Required" means the builder raises when the key is missing. "Default" is the value used when an optional key is
missing.

| Key | Required by | Unit | Meaning | Default | Read by |
|---|---|---|---|---|---|
| `network` | `build_chem_model` | | The kinetics network file, a path vulcan3 resolves, e.g. `thermo/SNCHO_photo_network_2025.txt`. A `NASA9/` folder must sit beside it. | none | `select_network`, the config |
| `atom_list` | `build_chem_model` | | The network's elements, a sequence or a comma-separated string. | none | `select_network`, the config |
| `vulcan_cfg_name` | `build_chem_model` | | The case's vulcan3 config, a name or a path. | none | `vulcan3.load_config` |
| `use_photo` | `build_chem_model` | | Photochemistry on. A flag as vulcan3 reads one: 0 and 1 become bools, and the string "False" is refused. | none | `build_chem_model` |
| `yconv_cri` | `build_chem_model` | | Tolerance of the tight convergence branch, on the relative change of the column. Finite and above 0. | none | `build_chem_model` |
| `yconv_min` | | | Tolerance of the loose branch. | the config's | `build_chem_model` |
| `nz` | | count | Chemistry layers. A whole number. | the config's | `build_chem_model` |
| `count_min` | | count | Accepted steps a column must pass before the steady-state test can stop the run. A whole number. | the config's | `build_chem_model` |
| `count_max` | | count | Most steps a run may take. A whole number. | the config's | `build_chem_model` |
| `dt_max` | | s | Largest time step. | the config's | `build_chem_model` |
| `cfg_overrides` | | | Dict of vulcan3 config keys to replace (section "cfg_overrides"). | `{}` | `build_chem_model` |
| `molecules` | `build_rt_model` | | RT absorbers, each once, each with a k-table. They must include every `constants.REQUIRED_MOLECULES` member whose ranges the band overlaps. | none | `build_rt_model` |
| `molecule_table` | | | Replaces `constants.MOLECULES`: `{name: {"vulcan": species, "molmass": g/mol}}`. | `constants.MOLECULES` | `build_rt_model`, `exomolop.load_tables` |
| `aerosol` | | | The condensate species, one of `constants.AEROSOL_DENSITY_G_CM3`. Transmission only. | none (no aerosol) | `build_rt_model`; refused by `build_emis_model` |
| `aerosol_ln_sigma` | `build_rt_model` when `aerosol` is set | ln r | Width of the log-normal size distribution. It must equal the installed table's width. Refused without `aerosol`. | none | `aerosol.load_table` |
| `nu_min` | `build_rt_model` | cm^-1 | Lower band edge, at least `constants.WIDE_BAND_NU_MIN` (15 um). | none | `build_rt_model` |
| `nu_max` | `build_rt_model` | cm^-1 | Upper band edge, at most `constants.WIDE_BAND_NU_MAX` (1 um), above `nu_min`. | none | `build_rt_model` |
| `art_nlayer` | `build_rt_model` | count | RT layers, an integer of at least `constants.ART_NLAYER_MIN`. | none | `build_rt_model` |
| `art_ptop_bar` | | bar | Model top, shared by the RT and the chemistry. The chemistry's `P_t` follows it unless `cfg_overrides` sets `P_t`. | `constants.ART_PTOP_BAR` | `build_rt_model`, `build_chem_model` |
| `art_pbtm_bar` | `build_rt_model` | bar | RT grid bottom. Below the top, no deeper than the k-table pressure ceiling, and inside the chemistry grid (`make_to_art`). | none | `build_rt_model` |
| `rt_integration` | | | Chord integration: `simpson` or `trapezoid`. | `simpson` | `build_rt_model` |
| `use_rayleigh` | | | H2 and He Rayleigh scattering in transmission. A bool only. | `True` | `build_rt_model` |
| `rp_cm` | `build_rt_model`, `build_emis_model` | cm | Planet radius at `p_ref_bar`. | none | the RT; `build_chem_model` checks G Mp against `gs_cgs rp_cm^2` |
| `gs_cgs` | `build_rt_model`, `build_emis_model` | cm s^-2 | Gravity at `p_ref_bar`. | none | as `rp_cm` |
| `rstar_cm` | `build_rt_model` | cm | Stellar radius. | none | the RT; with photochemistry on, `build_chem_model` checks the config's `r_star` against it |
| `p_ref_bar` | `build_rt_model` | bar | Pressure at which `rp_cm` and `gs_cgs` apply. It must lie inside the RT grid. | none | `build_rt_model` |

`rp_cm`, `gs_cgs` and `rstar_cm` must be finite and positive. So must `p_ref_bar` and `art_pbtm_bar`. The chemistry
checks run only when the profile states those keys: G Mp must match within `constants.GM_MATCH_RTOL`, and the stellar
radius within `constants.RSTAR_MATCH_RTOL`.

### Required keys per builder

- `build_chem_model`: `network`, `atom_list`, `vulcan_cfg_name`, `use_photo`, `yconv_cri`.
- `build_rt_model`: `molecules`, `nu_min`, `nu_max`, `art_nlayer`, `rp_cm`, `gs_cgs`, `rstar_cm`, `p_ref_bar`,
  `art_pbtm_bar`. `aerosol_ln_sigma` too when `aerosol` is set.
- `build_emis_model(trt, profile)`: `gs_cgs` and `rp_cm`. Any other key it shares with `trt` must equal the value
  `trt` was built with: `molecules`, `nu_min`, `nu_max`, `art_nlayer`, `art_ptop_bar`, `art_pbtm_bar`, `p_ref_bar`,
  `rt_integration`, `rp_cm`, `gs_cgs`, `rstar_cm`. `aerosol` and `aerosol_ln_sigma` are refused.

### cfg_overrides

A dict of vulcan3 config keys, applied to the loaded config after the profile. `vulcan3.validate_overrides` checks it
first. It raises `ValueError` on a display-only, removed or unknown key, or on a flag that is neither a bool nor 0
or 1, and it reads a 0 or 1 flag as a bool. `build_chem_model` then refuses:

- `network` or `atom_list`: vulcan3 freezes them at import, so they go at the top level.
- a key also set at the top level: `use_photo`, `yconv_cri`, `nz`, `count_min`, `count_max`, `dt_max`, `yconv_min`.
- `runtime` with no `dt_max` in `cfg_overrides` or at the top level, and `para_warm` without `para_anaTP`. vulcan3
  derives the second from the first when it loads the file, so the second would not follow.
- a non-empty `T_cross_sp`, through the config or the overrides, with `use_photo` off: nothing would read it.

`T_cross_sp` turns the hot UV cross sections on and off. `[]` keeps every gas at room temperature. A list, such as
`[CO2, H2O, SH]`, gives those gases the cross section at each layer's own temperature, for every proposal
([method.md](method.md), "Hot cross sections"). vulcan3 refuses a gas that the network does not photodissociate or
that has no temperature-dependent file.

An explicit `P_t` in `cfg_overrides` takes precedence over `art_ptop_bar` for the chemistry top. Leave the photolysis
refresh cadence to the config file, and set it per case through `cfg_overrides`.

## Environment

| Name | Meaning | Default | Read by |
|---|---|---|---|
| `VULCAN_FORWARD_DATA` | The data root ([architecture.md](architecture.md), section "Data root"). `paths.set_data_root` takes precedence. | None. Access without it raises `RuntimeError`. | `paths` |
| `VULCAN_FORWARD_OPACITY_CACHE` | Moves the CIA cache, and only the cache. | `<root>/opacity_cache` | `paths` |
| `VULCAN3_NETWORK`, `VULCAN3_ATOM_LIST` | The network and atom list vulcan3 freezes at its first import. `select_network` sets them from the profile. A different value already set is refused: unset it. | Unset. | `vulcan_chem.select_network`, vulcan3 |
| `OMP_NUM_THREADS` | Set to 1 when `vulcan_chem` is imported, unless already set. | 1 | `vulcan_chem` |
| `VULCAN_FORWARD_RUN_FULL` | Set to `1` to run the full test tier. | Unset. | tests |

## Fixed numbers

These are constants, not settings. Each has its unit and reason beside it in `constants.py`, under the file's four
headings. `constants.fixed_values()` returns all of them for a run's record, except `MOLECULES` and
`PROFILE_KEYS`.

1. **Physical constants and unit factors**: `K_B_CGS`, `M_U_CGS`, `BAR_CGS`, `UM_PER_CM`, and the composition
   tables `ATOM_COLS` and `ATOMIC_MASSES`. The build checks the last two against vulcan3's.
2. **Fixed model choices**: the band `WIDE_BAND_NU_MIN` and `WIDE_BAND_NU_MAX`; the opacity temperature window
   `T_OPA_MIN_K` and `T_OPA_MAX_K`; `ART_NLAYER_MIN`; the emission anchor `P_REF_EMISSION_BAR`, `TAU_PHOTOSPHERE`
   and `EMISSION_NSTREAM`; `RAYLEIGH_KING_FACTOR`; the cloud terms `CLOUD_NUC0`, `CLOUD_DECK_TAU` and
   `CLOUD_DECK_WIDTH_LNP`; `K_FLOOR`; the table names `CIA_H2H2_FILE`, `CIA_H2HE_FILE` and `EXOMOLOP_GRID_TOKEN`;
   the HITRAN build `HITRAN_XS_POINTS_PER_BAND`, `HITRAN_WING_CM1` and `HITRAN_BANDS_PER_CHUNK`; the elemental repair
   `ELEMENTAL_REPAIR` and `ELEMENTAL_REPAIR_ITERS`; and the aerosol `AEROSOL_DENSITY_G_CM3`, `AEROSOL_WL_MIN_UM`,
   `AEROSOL_WL_MAX_UM`, `AEROSOL_RESOLUTION`, `AEROSOL_LOG10_R_MIN_UM`, `AEROSOL_LOG10_R_MAX_UM`,
   `AEROSOL_LOG10_R_STEP`, `AEROSOL_RADIUS_SUBSTEPS`, `AEROSOL_WINDOW_SIGMA` and `AEROSOL_LN_SIGMA_MAX`.
3. **Numerical tolerances**: `GRID_RTOL`, `WEIGHT_SUM_RTOL`, `WEIGHT_SUM_ATOL`, `TOP_MATCH_RTOL`, `GM_MATCH_RTOL`,
   `RSTAR_MATCH_RTOL`, `ATOMIC_MASS_TOL_G_MOL`, `MIE_X_SERIES_MIN`, `MIE_START_MARGIN`, `MIE_START_MARGIN_CBRT`.
4. **Defaults a caller may override through the profile**: `ART_PTOP_BAR` (`art_ptop_bar`) and `MOLECULES`
   (`molecule_table`). The same heading also holds `KZZ_P_REF_BAR`, `CORE_MOLECULE_BANDS_UM`, `REQUIRED_MOLECULES`,
   `BULK_H2_VULCAN` and `PROFILE_KEYS`, which no profile key changes.

A few module constants sit outside `constants.py` because they belong to one offline step: the fetchers'
network timeouts (`fetch_exomolop.PAGE_TIMEOUT_S`, `DOWNLOAD_TIMEOUT_S` in each fetcher) and the aerosol file
version `aerosol.TABLE_FORMAT`.
