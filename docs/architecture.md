# Architecture

This page shows how the parts of `vulcan_forward` fit together and follows one call through them. It does not
explain how each stage works: see [method.md](method.md). The module table is in [method.md](method.md), section
"Modules".

## Where the engine sits

The packages form one chain: `vulcan3 <- vulcan-forward <- {vulcan-retrieval, jwst-transit-authority}`.

- vulcan3 provides the chemistry: the network, the config loader, the pre-loop setup and the outer-loop runner.
- vulcan-forward turns a parameter vector into a converged column and the column into a spectrum. Every step stays
  differentiable in forward mode.
- A consumer owns the case. It supplies the profile dict, the vulcan3 config file, the parameter values and the
  checks on the result.

The engine is a library. It sets no default planet, network or column. It never downloads data at run time.

## Data flow of one call

1. **Profile.** The consumer builds one dict and passes it to every builder ([settings.md](settings.md)). Each
   builder calls `constants.check_profile_keys` first, which refuses a key that is not in `constants.PROFILE_KEYS`.
2. **Chemistry build.** `vulcan_chem.build_chem_model(profile)` passes `network` and `atom_list` to vulcan3
   (`select_network`). It loads the config file named by `vulcan_cfg_name`, applies the profile and `cfg_overrides`,
   and runs vulcan3's pre-loop once. It returns a namespace that holds the solves and the build's grids
   ([api.md](api.md), section "Chemistry").
3. **Parameters.** A proposal is a `ChemParams` or the vector `[lnZ, c_o, lnKzz, *extras, *tp]`
   ([method.md](method.md), section "Parameter vector"). Every solve accepts both forms. Each call converts its input
   with `_as_params`, the one place where that happens.
4. **Solve.** `converged_y(theta)` rebuilds the temperature, the density, the rates, Kzz, the diffusion and the start
   column for this proposal, all in the graph. It then runs vulcan3's runner until the column certifies. It returns
   number densities `[nz, ni]` in cm^-3. The batched and tangent routes are in [api.md](api.md), section "Solves".
5. **Grid map.** The consumer forms the mixing ratios, the temperature and the mean molecular weight on the
   chemistry grid. It maps each of them to the RT grid with `interp_map.make_to_art(chem.p_bar, trt.p_art_bar)`.
6. **Transmission.** `exojax_rt.build_rt_model(profile)` loads the k-tables, the two CIA tables and exojax's
   `ArtTransPure` once. `transmission_depth_r` returns the transit depth `[nband]`.
7. **Emission.** `exojax_rt.build_emis_model(trt, profile)` reuses the opacities and the band grid of the
   transmission model. `emission_flux` and the related functions return the planet's emergent flux. Turning the flux
   into an eclipse depth is the consumer's job.

Steps 2 and 6 run once per case. Steps 3 to 5 and the spectrum calls in 6 and 7 run once per proposal. They are pure
JAX in float64, so a forward-mode tangent passes from theta to the spectrum.

## Import order

The import order matters. Get it wrong and the engine raises, or it would compute the wrong answer.

- `vulcan_chem` must load before exojax. On import it raises `RuntimeError` if exojax is already in `sys.modules`.
  It also sets `OMP_NUM_THREADS` to 1 when that variable is unset, and turns on jax x64. Import it first:
  `from vulcan_forward import vulcan_chem`, then `exojax_rt`.
- `exojax_rt` also turns on x64 before it imports exojax: the k-tables are float64. `exomolop.load_tables` refuses
  to run with x64 off.
- vulcan3 reads the network and atom list from `VULCAN3_NETWORK` and `VULCAN3_ATOM_LIST` and freezes both at its
  first import. Importing `vulcan_chem` does not import vulcan3. `_chem_model`, which does import it, is imported
  inside `build_chem_model`. `select_network` writes the two variables first. It refuses a different value already
  in the environment, and a vulcan3 already imported with another pair. One process runs one network.

## State

- Import reads no data. `paths` resolves the data root when it is first used, not at import, so the package imports
  on a machine with no data.
- `paths.set_data_root` holds one data root for the process. An environment path is made absolute at its first use,
  so a later `chdir` cannot move it.
- Each builder's result holds its own arrays, opacities and compiled programs. The engine keeps no cache of models
  between builds.
- `trt.jit(fn)` jits `fn` with the k-tables passed as an argument. If the tables were closed over instead, they would
  become constants inside the compiled program. The swap is not thread-safe: one RT model serves one thread at a
  time. A pool of processes is fine.

## Data root

The data root is `$VULCAN_FORWARD_DATA` or the path given to `paths.set_data_root`. It is never bundled with the
package. `paths.ensure_layout` creates the root, `opacity_cache/` and `exomolop/`.

| Path under the root | Holds | Written by | Read by |
|---|---|---|---|
| `exomolop/<MOL>.ktable.h5` | One ExoMolOP k-table per molecule | `fetch_exomolop`; `fetch_hitran` for CS2 | `exomolop.load_tables`, `exomolop.table_info` |
| `exomolop/provenance.json` | What each table is: dataset, isotopologue, URL, DOI | the two fetchers | `exomolop.provenance` |
| `opacity_cache/H2-H2_2011.cia`, `opacity_cache/H2-He_2011.cia` | The HITRAN CIA tables | downloaded by hand from hitran.org/data/CIA/main/ | `build_rt_model`, through `paths.cia_h2h2_file` and `paths.cia_h2he_file` |
| `aerosol/<species>.npz` | One condensate extinction table per species | `fetch_aerosol` | `aerosol.load_table` |

`$VULCAN_FORWARD_OPACITY_CACHE` moves `opacity_cache/` elsewhere and leaves the rest of the root where it is. A
missing table raises `FileNotFoundError`, and the message gives the command that installs it.
