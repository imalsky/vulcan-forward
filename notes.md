# vulcan-forward notes

What is true about the forward engine and why: the evidence behind each rule in
`CLAUDE.md`, the design records that still govern the code, retired designs and the
do-not-retry register. Open, owed and undecided work is in `todo.md`. Retrieval-side
studies are in vulcan-retrieval's notes; solver findings in VULCAN3's notes.
Tags: [M] measured, [E] estimated, [I] inferred.

## Current state

- Version 0.43.0 on `main`, unreleased: `T_cross_sp` turns hot UV cross sections on ("Hot cross sections"); empty, as in
  every shipped case, it changes nothing. 0.42.0: gases combine exactly in transmission and by the bin mean of ln k in emission; every
  multi-gas spectrum moves ("Opacity: correlated-k on ExoMolOP"). 0.41.0: a warm carbon increase goes in as CH4, so a warm start no longer fails near C/O = 1
  ("Cold start, abundance map, carbon repair"); 0.40.0: the chemistry takes the planet mass as the optional entry `lnM`, so
  `CHEM_EXTRAS` is `("s_o", "lnM")` ("Geometry and anchors"); 0.39.0 added `build_rt_model(...).jit`, which jits a
  consumer's function with the k-tables as an argument ("Library and data contract"). The last tag is `v0.34.0`
  (`f0748ae`, on TestPyPI); later versions sit on
  `main` untagged. Since 0.34.0 the engine has no `hminus` argument and no `HMINUS_*` constants ("Superseded designs"),
  the corrected composition shift changes warm and stage-2 starts ("Cold start, abundance map, carbon repair"), and a CS2
  k-table built offline from HITRAN lines is the one table not from ExoMolOP ("HITRAN-built CS2 table"). Earlier changes
  are in the topic sections and in git.
- Floors (`pyproject.toml`): `exojax==2.6.0`, `radis<0.17`, `vulcan3>=0.21.0` (the loader that refuses a config file
  that omits a key), `jax>=0.6.2`, `numpy>=1.26`, `h5py>=3.9`; Python `>=3.10`.
- Consumers: vulcan-retrieval floors `>=0.42.0` and its `requirements-hpc.txt` pins a commit of this repo;
  jwst-transit-authority floors `>=0.42.0` and pins a commit in `deploy/pins.env`. The planner sends no
  `omit_core_molecules`, so it runs on either engine.
- Production: the WASP-39b baseline v2 nautilus run used `d26e9d3` (0.28.0, tag `w39b-baseline-v2`). All three W39b
  production runs carry the 0.27.2 carbon repair (`a6a1094`).
- The engine has no default network: a profile names it. The consumers' cases name
  `thermo/SNCHO_photo_network_2025.txt` (93 species), upstream's WASP-39b network. Runs before 0.30.0, v5 included,
  solved the 2021 `SNCHO_photo_network.txt` (89 species).
- CI (`.github/workflows/tests.yml`): a lint job (pre-commit and the size limits); the normal tier serially on Python
  3.10, 3.11 and 3.12 with single-threaded XLA, numpy<2, vulcan3 from `imalsky/VULCAN3@main` and no exojax (the RT tests
  skip); and a coverage job (exojax, no data tree, `fail_under` 80).
- Normal tier, plain `pytest tests`, on daw with single-threaded XLA and the data root set, at `-n 6`: 293 passed, 11
  skipped in 7 min 21 s [M, 0.43.0].
- Full tier (`VULCAN_FORWARD_RUN_FULL=1`): the `converged_y_jvp` tests, the six `@FULL` queue, gradient and
  mixed-mass tests and the
  two multi-species pRT cases (8 species at 3-5 um, the WASP-39b survey column at 5-12 um). Last run, at `-n 6 --dist
  worksteal`, single-threaded XLA, on daw: 0.43.0, 304 passed in 59.5 min beside other jobs [M]. On the 0.29.0 tree two tests
  failed on the queue-vs-batch knife edge at the recorded 6.874e-2 ("Batched routes").

## Library and data contract

- The k-tables are an argument of a consumer's jitted function (`build_rt_model(...).jit`), never closed-over
  constants: with fourteen tables baked in, the survey evaluator's executable was 2.76 GB, over protobuf's 2 GB limit,
  so JAX's persistent cache logged a write error and every run compiled again (about 350 s cold and 215 s at the first
  warm batch on a GH200); passed in, the entry is 44.5 MB and the spectrum is bit for bit the same [M, CPU, 4 rows].
- No data at import, no writes to the caller's cwd, no paths from `__file__`: each has a
  test in `tests/test_contract.py` (imports only). A `__file__`-relative path
  (`parents[3]` plus a `data/cm24_wasp39b` marker) made the package un-importable
  elsewhere. A build is cwd-clean because vulcan3 dropped the pre-loop `Output()`
  (VULCAN-JAX `d8856c6`, in the 0.18.0 floor): a build plus one solve in an empty
  directory left it empty, so the engine carries no `output_dir` redirect [M].
- `exomolop`'s path helpers and `provenance()` import without jax or h5py (a subprocess
  test). The planner's `datacheck.exomolop_table_path` re-derives the path; a data-gated
  planner test pins that the two agree.
- `$VULCAN_FORWARD_DATA` / `paths.set_data_root`, resolved on use: no measurement. A
  library cannot know a data path, and a guessed one fails late or reads other data [I]. A relative root (or cache
  override) is made absolute at its first read, so a later `chdir` cannot point the engine at another tree [M].
- Planet geometry is required: `build_rt_model` needs `rp_cm`, `gs_cgs`, `rstar_cm`;
  `build_emis_model` needs `rp_cm`, `gs_cgs` (`_require_positive`). The retired WASP-39 b
  fallback let a forgotten key silently model another planet.
- Injectable molecule table (`profile['molecule_table']`, passed to
  `exomolop.load_tables`): no measurement; consumers choose their own absorber menus
  (the planner's `EXTRA_MOLECULES_DEFAULT`). `constants.MOLECULES` carries only
  `vulcan` and `molmass`; the mass cancels out of dtau (a 10x-wrong H2S mass left the pRT
  fixtures bit-unchanged [M]).
- Bit-identical gate: the extraction of `vulcan_chem`, `exojax_rt` and `interp_map` from
  vulcan-retrieval reproduced the planner's default WASP-39 b case at max|diff| = 0 [M].
  The deliberate physics changes since (model top, eclipse radius, emission g(r), lnR0)
  carried new fixtures.
- The three builders return a `SimpleNamespace` whose functions are bound methods of
  frozen, `eq=False` classes (`_ChemSetup`, `_ChemSolves`, `_Transmission`, `_Emission`;
  the last two share `_Opacities`): jwst-transit-authority's
  contract test reads the record's keywords off the source, and each attribute stays one
  function object for a `jax.jit` of it. `_ChemSetup` must not reach the runner:
  `OuterLoop.run_queue` compiles its methods into a program the runner holds, and JAX's
  trace caches keep them until that program dies; with `_conv_diag` on the runner's side a
  dropped model stayed alive through `gc.collect()`, where the base freed it [M].
- Why a separate distribution: the exact exojax pin is load-bearing, and VULCAN3 is
  standalone with vendored data; an RT stack and an external data path there would widen
  its blast radius. DAG: `vulcan3 <- vulcan-forward <- {vulcan-retrieval,
  jwst-transit-authority}`.

## Import order, profile keys and refusals

- The network is the caller's: `vulcan_chem.select_network(network, atom_list)` writes `VULCAN3_NETWORK` /
  `VULCAN3_ATOM_LIST`, which vulcan3 freezes at its first import, and `build_chem_model` calls it with the profile's
  pair. Importing the engine selects nothing. A disagreeing environment is refused (the caller's settings decide), and
  once vulcan3 is imported another network or atom list is refused against what vulcan3 built at import
  (`chem_funs.NETWORK.network_path`, `jax_step.IMPORT_ATOM_LIST`): one process, one network. The build also sets the
  loaded config's network and atoms to the profile's, so vulcan3's own pre-loop check compares the profile's pair. Before 0.31.0 the engine set the 2025 sulfur network with `setdefault` at
  import and the environment silently beat the network a config named.
  `test_the_network_is_selected_before_vulcan3_is_imported_and_only_once` pins it in a fresh interpreter. The suite's
  own conftest names its one network, because a few tests reach vulcan3 through a helper before any model is built.
- `vulcan_chem` sets jax x64 before any exojax import, and a late arrival raises
  (`test_import_order_guard_is_documented_and_live`).
- No default stands in for a case (0.31.0): `build_chem_model` requires `network`, `atom_list` and `vulcan_cfg_name` (it
  loaded the WASP-39 b config when none was named); `build_rt_model` requires `art_pbtm_bar` and `p_ref_bar` beside the
  planet geometry (7 bar and 1 mbar were WASP-39 b's). A profile also states `use_photo`, `yconv_cri`, `molecules`,
  `nu_min`, `nu_max` and `art_nlayer`: each is refused by name when absent or None. In-range outputs are bitwise unchanged with
  the keys stated: 29 arrays (four chemistry columns with and without photochemistry, transmission with and without
  Rayleigh, cloud and deck, leave-one-out, a T jvp, emission and eclipse flux) on the real tables [M, daw CPU].
- A setting stated twice or where it cannot act is refused: a top-level key repeated in `cfg_overrides` (the override
  won silently), `network` or `atom_list` in `cfg_overrides` (frozen at import), `runtime` there without `dt_max` and
  `para_warm` there without `para_anaTP` (vulcan3 derives `dt_max` from the file's `runtime` and `para_anaTP` from its
  `para_warm` at load, so neither follows an override). A `yconv_min` override still leaves vulcan3's derived
  photolysis-switch threshold unchanged ("Known and deliberately untracked"): jwst-transit-authority relies on it.
  `vulcan3.validate_overrides` returns the overrides with 0/1 flags as bools (and refuses other non-bool flags); the
  build applies that copy, so `use_solar: 1` means on, as in a config file; the profile's `use_photo` goes through the
  same call, so the string "False" is refused, not read as true. The cold seed takes the run's config (`use_photo`,
  `sequestered_frac`), not vulcan3's process default. Its ratios are gas-phase (the targets scale the already
  sequestered baseline column), so `_eq_seed` divides out the factor vulcan3's `element_vector` applies, or a sequestered
  element would enter the seed at (1 - f)^2 of its target (`test_the_cold_seed_takes_its_ratios_as_gas_phase`).
- One planet: `G Mp` of the vulcan3 config (after overrides) and `gs_cgs rp_cm^2` of the profile must agree to
  `constants.GM_MATCH_RTOL`, 2 % (the maintainer decided). The shipped WASP-39 b pair agrees to 3e-6 [M]. A retrieval
  that samples the RT mass is checked at its base values only.
- One star, with photochemistry on: the case's vulcan3 config file states `r_star`, `orbit_radius` and `sflux_file`, as
  it states every key (vulcan3 refuses a file that omits one; `cfg_overrides` replaces a value, it does not supply a
  missing key). `r_star` times vulcan3's `r_sun` (6.957e10 cm, the factor in the photolysis flux) must agree with
  `rstar_cm` to `constants.RSTAR_MATCH_RTOL`, 1 %; a profile with no `rstar_cm` is not compared. With photochemistry off
  vulcan3 reads none of the three (`load_stellar_flux` and `read_sflux` sit behind `use_photo`), so nothing is required.
  Every shipped case agrees exactly: the WASP-39 b retrieval runs (0.932), the fifteen survey cases and the tool [M]. 1 %
  cannot separate two published radii of one star (WASP-39: 0.932 and 0.939 R_Sun, 0.75 % apart) [I].
- The start column is checked after the elemental repair (`_chem_model._physical_start`): a repair factor at or below
  zero, or a negative or non-finite density, is an error when eager and a NaN column under jit, which comes back
  uncertified. Without the check a warm start with one negative density froze vulcan3 at `dt_min` in 132 s
  (`DtMinFrozenError`) [M].
- The Gibbs data comes from the network's own tree: a network with no `NASA9` folder beside it is refused before the
  pre-loop setup. It fell back to vulcan3's packaged data without a message.
- `build_emis_model` refuses a profile whose molecules, band, grid, anchor, geometry or integration rule differ from
  its transmission model's. It ignored most of those keys.
- `pytest.importorskip("exojax")` imports exojax ahead of `vulcan_chem` for every later
  test module, so test modules use `importlib.util.find_spec`. A `conftest.py` moved
  `vulcan_chem` ahead of the jax-free contract test, so the preamble repeats per module.
- Ruff's import sorting would reorder those preambles, so `tests/**` ignores `I` and `E402`.
- `PROFILE_KEYS` is the union of the keys the three builders read (consumers pass one
  dict to all three); `check_profile_keys` refuses anything else (`affaecf`, 0.26.0).
  Before it, deleting a reader turned a set key into a silent no-op. `cfg_overrides` pass
  `vulcan3.validate_overrides` first (0.27.0).
- Every build-time refusal names the remedy: missing table (fetch command), missing
  geometry, out-of-grid anchor, clamped chemistry top or bottom, an absent CIA table (exojax would fetch it behind a
  downloader that swallows failures), CIA span, `art_pbtm_bar`
  deeper than the table's 100 bar ceiling, unknown profile key,
  repeated molecule, a mismatched star, a `T_cross_sp` with photochemistry off.
  (`use_fix_all_bot`, dead in upstream master, is no longer a vulcan3 key.)
- A non-finite `lnR0`, `lnM`, `cloud` or `deck` gives an all-NaN spectrum with no error when eager, while a NaN in the
  column raises; `lnR0` of -50 or +inf does the same [M]. The maintainer decided to leave it, because the sampler never
  draws a non-finite value (priors bound them) and an exception would stop a sampler that today scores a NaN draw as a
  rejected point. No shipped path passes one. If a path ever does, extend `_rt_opacity._column_ok`'s eager check.
- A value of the wrong type or range is refused, not coerced: `art_nlayer` must be an integer of at least
  `constants.ART_NLAYER_MIN` (one layer built and returned a NaN spectrum in transmission and emission, two is finite on
  the miniature tables [M]; 2.5 was truncated to 2 and True read as 1), `use_rayleigh` a bool (the string 'False'
  turned Rayleigh on) and `aerosol_ln_sigma` a number; `set_data_root('')`, the working directory, is refused.
  `art_ptop_bar: None` reads as unset in both RT builders, as the chemistry reads it. `warm_start_ok` refuses a warm
  column of another shape, as the solve does (a single row broadcast over every layer and gave True).
  `converged_y_jvp` refuses a `ChemParams` theta with an array tangent or the reverse (jax.jvp needs one tree
  structure). A network with no carbon or no oxygen is refused at the build: `c_o` is C/O at fixed oxygen. In the RT
  column check an infinite mean molecular weight fails, and an out-of-table aerosol radius under an eager jvp or grad
  gets the `ValueError`, not a tracer error. A `ChemParams` theta gets the vector form's length check on `tp`, and
  `tp_eval` with `n_tp_params` of 0, or `n_tp_params` above 0 with no hook, is refused at the build (a hook given no
  entries read an empty block, and an unused count was ignored). `nz`, `count_min` and `count_max` must be whole numbers, not bools
  (20.9 built 20 layers; True built 1), `yconv_cri` finite and above 0, and `chem_extras` with `s_o` on a network with no sulfur is
  refused (the entry changed nothing). A `cloud` or `aerosol` vector must have two entries: JAX clamps an index past the
  end, so a length-1 `cloud` read `alphac` as `log10 kappac0` (a tuple of traced scalars is fine: the check reads
  the shape through `jnp.asarray`). `converged_y_jvp` refuses a stacked tangent with no
  directions.

## Opacity: correlated-k on ExoMolOP

- Sampled line-by-line is wrong below R = 700,000 (exojax evaluates cross sections on the
  grid it is given; `warn_resolution` critical R 700,000). W39b vs PRISM: an R = 1477
  sample gave 2.80x the data's 448 ppm amplitude; R = 700,000 is 5.1 M points over 1-15 um,
  about 20 min per spectrum. Emission is hit harder: at R = 1477, 45% of the 3-5 um band
  flux and 58.7% rms per bin; correlated-k gives 100.5% and 1.9% [M].
- HITRAN lowers window opacity in a hot hydrogen atmosphere three ways: 296 K tabulation
  (H2O band mean 0.01-0.85 dex low vs POKAZATEL at 1200 K), air broadening (H2O has 0%
  H2/He coverage), 5 species. W39b amplitude vs the data's 448 ppm: R = 700,000 HITRAN 870
  (1.94x), ExoMolOP 5 species 695 (1.55x), + H2S 663 (1.48x), published gCMCRT 622
  (1.39x) [M].
- ExoMolOP (Chubb et al. 2021): natural-abundance files (VULCAN tracks a total VMR); split
  8+8 quadrature, nodes and weights from the file; cm^2 per molecule; pressure grid 1e-5
  to 100 bar. Layers above 1e-5 bar reuse the top entry, as pRT does (logged at load). A
  deeper grid bottom would reuse an under-broadened entry, so it is refused. 25 usable
  tables, ngauss 16, plus the HITRAN-built CS2 table on the same grids.
- Header metadata is not trusted: the CH4, N2O, OCS and CO2 header DOIs are placeholders
  (the real ones are in `fetch_exomolop._DATASET_DOI` and go to `provenance.json` as
  `doi`); NO's header says XABC, the table is HITEMP, and its `mol_mass = 46` is inert (NO
  identity checked from the data: peak at 1924 cm^-1). The engine never reads `mol_mass`.
- Fetcher: the first sorted isotopologue gave a rare N2O isotopologue (~1e2 low) and the
  first `.h5` gave a wrong O2 product (another band grid, 11.8 GB). Hence `_is_principal()`
  (unknown naming raises), the grid-token filter, and `_assert_grid_matches()` on the
  `.part` download before `os.replace`, so `--force` cannot destroy a good table. The record is written after each
  replaced table, so a later failure keeps it, and `fetch_hitran` refuses a corrupt `provenance.json` before its
  35-minute build. The missing-table, missing-record and bad-header hints name `fetch_hitran`, not `fetch_exomolop`, for CS2,
  and the backfill list leaves CS2 out. `fetch_hitran` reads the
  record again just before it writes, so a record another fetch added during the build survives; it prints "have" with
  a "NO provenance record" note for an installed CS2 table that has none (`--force` rebuilds it; nothing else can
  backfill it). A damaged installed table is named in the refusal of both fetchers, and `fetch_aerosol` checks
  `ln_sigma` against `(0, AEROSOL_LN_SIGMA_MAX]` before it downloads. Two fetches at once are not supported:
  `fetch_exomolop` still holds the record for the whole run and can overwrite an entry another fetch wrote meanwhile.
- The species menu is complete: every IR-active SNCHO species was swept against ExoMolOP.
  Cannot be added: O2 (only R15000, another band grid); CH3OH, CH3CN, HC3N, NO2, C6H6,
  CH3CHO, HO2 (no petitRADTRANS file); C2H6 (no pRT-format table); ~19 radicals and
  nitriles (absent). S2 is homonuclear; HSO has no published list. CS2 is not in the
  ExoMol molecule index [M], so its table is built from HITRAN ("HITRAN-built CS2 table",
  below).
- Oracles (neither replaces the JAX code): `ckd._interp_logk` vs exojax
  `interpolate_log_k_2d` max |dlogk| 2.8e-14 (asserted 1e-12); exo_k 1.3.1 fixture
  `exok_ref_overlap.npz`: reader bitwise, interpolation 2.1e-14 [M]. exo_k is no oracle for the mixture: it reads the
  sorted sums at the nodes, as the engine did until 0.42.0, so the two agreed on a wrong value.
- Mixtures (0.42.0; method: `docs/method.md` "Mixtures"). Until then every observable used one mixed k-table whose sorted
  sums were read at the g nodes. That drops the narrow high-k tail of a weaker gas, a little at each gas added. Oracle:
  under random overlap the mixture's band-mean transmission is the product of its gases'. Measured [M]:
  - Two real tables, worst transmission error over 58 bands: node reading 0.032 (exo_k 0.035), bin mean of ln k 0.0059.
  - Transit depth, old minus exact, posterior mean per data bin over seven survey posteriors with 14 to
    18 gases: -0.8 to -10.6 ppm on average, -77 ppm at worst (WASP-39b, 14 gases). The transit product is exact to
    rounding: 1.7e-11 ppm against a separate implementation.
  - Emission, 15 gases, error in flux against the exact combination: node reading +0.9 % mean, 3.3 % max; mean of k
    -0.19 %, 0.9 %; mean of ln k +0.07 %, 0.2 %. Three gases, 24 cases (three bands, normal and inverted T-P, abundances
    x1e-6 to x100), worst band: 3.4 %, 2.7 % and 0.47 %. In thin inverted columns the mean of k is slightly better (0.15 %
    against 0.34 %).
  - Emission derivative at a gas of exactly zero abundance: the slope of a plain mean of ln tau is 1/tau, over 34 decades
    in a CO band; summed from the low-k end it cancels (reverse mode off by up to 200 times). The shift
    (`constants.TAU_THIN_LAYER`) and the sum from the high-k end make forward and reverse agree, 1e-14 from the exact
    slope of one mixing step on the real tables. Limit: where every gas folded so far is also absent, the sort cannot
    order the new gas's k and only its band mean is kept: 2-7 % in d flux / d VMR with H2O and CO2 both at zero.
    Transmission has no such limit.
  - petitRADTRANS, multi-gas cases: the residual fell 3 to 5 times ("RT validation and the exojax pin").
- Leave-one-out: emission's resort-rebin is not associative, so `ckd._fold_wo` gives each wo output
  the exact op sequence of a naive refold with the zero operand; transmission replaces the dropped gas's term by the one
  its zeroed mixing ratio gives. Consumers gate max|diff| = 0.
- `ckd.fold` (0.25.0) runs the molecule fold under one `lax.scan`, bitwise the Python loop
  on the CPU (rtol 1e-12 elsewhere: a GH200 differed in the last bits). RT vjp per lane,
  12 absorbers, 1650 bands, 67 layers, CPU: loop 13.49 GiB / 11.9 s, scan 4.56 GiB /
  9.8 s [M].
- H2 and He Rayleigh is on unless the profile sets `use_rayleigh` false (it was off by default before; both
  consumers always passed true). Callers that did not name the key, so ran without it and now change: the profiles jax_paper's
  `scripts/retrieval/run_figs.py`, `sensitivity.py`, `scripts/zco_information/build_zco_jacobians.py` and
  `build_zco_walk.py` build and jwst-transit-authority's
  `validation/scripts/rtcase.py` (a grep of every `build_rt_model(` caller in the workspace). On minus off on a W39b-like test column (40 layers, 700-1600 K, H2O 1e-3, CO 5e-4,
  CO2 1e-5, SO2 3e-6, CH4 1e-7, no cloud) [M, daw CPU]: mean 10.6 ppm (max 29.4) at 1.0-1.2 um, 1.1 (6.0) at
  1.2-2.0 um, 0.07 (0.27) at 2-3 um, 0.01 (0.03) at 3-5.3 um.
- Bounds refused in the engine: a band outside 1-15 um (`constants.check_band`; below 1 um Na, K and hazes set the spectrum),
  and a column the model does not cover (`_rt_opacity._column_ok`: a temperature outside 200-3000 K, a mean
  molecular weight below atomic hydrogen's, a mixing ratio outside [0, 1]; an error when eager, a NaN spectrum under
  jit). Planet radius, gravity, stellar radius, the column bottom and the reference pressure must be finite and
  positive (`_require_positive`). The window is the opacity data's: both CIA files start at 200 K, the H2-H2 file ends
  at 3000 K, and the k-tables span 100-3400 K; the build refuses installed tables that do not cover it. It was
  300-3000 K with no reason for the lower edge. It bounds the RT only: vulcan3's equilibrium start breaks down below
  about 225 K (VULCAN-JAX notes), where an eager solve raises and a jitted one comes back uncertified. exojax's CIA interpolation is `jnp.interp` in T, so it clamps like the k-tables; the H2-H2 file spans
  200-3000 K and the H2-He file 200-9900 K. In-window outputs are bitwise unchanged by the guard: 12 arrays
  (transmission with and without Rayleigh, leave-one-out, a T jvp, emission flux, tau and eclipse flux) on the real
  tables [M].
- Core absorbers (`constants.CORE_MOLECULE_BANDS_UM`, checked by `constants.check_core_molecules`): H2O, CO2, CO,
  CH4, NH3, HCN, H2S, SO2, C2H2, OCS, SO. Left out of a band it absorbs in, one
  of the first five is refused (`REQUIRED_MOLECULES`) and one of the others is warned about and echoed as
  `unlisted_core_molecules` (the maintainer decided: HCN and the sulfur gases depend on the planet, though on WASP-39 b
  SO2 is the third largest effect, 1030 ppm, and HCN the fourth, 742). The first eight are the largest leave-one-out
  effects in jwst-transit-authority's record (its notes "Opacity and radiative transfer": on WASP-39 b each is 134 ppm
  or more over 1-15 um), and the carriers Moses et al. 2013 name. The last three are warned about because they reach
  tens to hundreds of ppm in the same record: OCS 58.5 and SO 47.7 ppm on WASP-39 b, C2H2 1434 ppm on its carbon-rich
  column. C2H4 (949 ppm there) matters only at C/O above 1 and is left to a case's own absorber screen. The ranges follow one rule (R = 100 band-mean cross-section at 1000 K, 1 mbar, at
  least 1 % of the 1-15 um peak), checked against the installed tables by `tests/test_exomolop.py`; H2O is the whole
  band, because its own peak rule would drop the 1.0-1.3 um bands where it is the main absorber. Against the callers
  [M]: both retrieval base specs pass (12 molecules); jwst-transit-authority always radiates H2O, CO2, CO, CH4, SO2
  and NH3, so its defaults pass, and its sulfur-free network passes with a warning for the sulfur gases, which the
  tool does not report. No profile key leaves a required absorber out: `omit_core_molecules` did that until 0.35.0, and
  nothing held it to the single-molecule cases it was meant for. A reference case with one gas lists the other
  required absorbers at zero mixing ratio. On the installed ExoMolOP tables that changes nothing [M]: the six pRT
  statistics are the same to the printed digit, and the isothermal H2O depth is bitwise the same with CO2, CO, CH4
  and NH3 folded in at zero; an outside review found the same in non-isothermal transmission, emission and eclipse,
  with the zeros first, between or last. In `ckd.overlap` a zero operand is an identity to rounding since the bin mean
  (0.42.0).
- A bare `converged_y` or `converged_y_batch` returns a column only if it certified (`_chem_model._certified`: an
  error when eager, NaN under jit); `return_conv_diag=True` hands the caller the certificate instead, and
  `allow_uncertified=True` is the opt-out vulcan-retrieval's ungated stage 1 passes. Before this a caller that did
  not ask for the diagnostics got a column that may have stopped on its step cap.
- `build_chem_model` refuses a stellar spectrum that does not cover every photolysis threshold of the network
  (`vulcan_chem._check_stellar_span`): vulcan3 cuts its photolysis grid to the file's span, as VULCAN 2 does. For the
  2025 SNCHO network the thresholds reach 655.5 nm (HCO). Of vulcan3's packaged files and the survey's, only
  `sflux-epseri.txt` (115-283 nm) is refused; the others start at 2 nm or below and reach 700 nm or more [M].
- Grey deck (`deck`, log10 P_deck in bar, independent of the power-law `cloud`): every
  layer deeper than the deck gets dtau = `CLOUD_DECK_TAU` (1e3) through a logistic step in
  ln P of width `CLOUD_DECK_WIDTH_LNP` (0.02, a sixteenth of a production RT layer). Along
  the chord the deck is ~1e5 optical depths thick, so the effective boundary sits ~13
  widths (0.26 in ln P, 0.1 dex) above P_deck. `tests/test_cloud_deck.py`: in a gas-free
  isothermal column the transit radius is within 0.5 H of R(P_deck), band-independent to
  the last bit, and a deck three decades below the grid reproduces the deck-free spectrum
  bitwise.

## HITRAN-built CS2 table

- Why: the 2025 sulfur network makes CS2, and ExoMol has no CS2 line list (not in its
  molecule index; the ExoMolOP CS2 page 404s) [M]. `fetch_hitran` builds `CS2.ktable.h5`
  from HITRAN lines in the ExoMolOP format, on the same p, T, band and g grids
  (`docs/method.md` "HITRAN-built tables").
- Lines: HITRAN2024 through the public line-by-line API, no account; all four
  isotopologues (global ids 131-134), so the table is natural abundance as HITRAN's
  abundance-weighted intensities sum. 1,011,284 lines, 64.7-7549.2 cm^-1, E'' up to
  5427 cm^-1, none weaker than 1.0e-28 cm/molecule at 296 K [M], so an intensity cut there [I]. The server's Content-Length counts CRLF endings but it sends LF, so
  every download ends short by exactly its line count; only that shortfall is accepted [M].
- Broadening: HITRAN has no H2 or He widths for CS2 (the API returns none) [M], so air
  widths and exponents are used with no self part. An H2/He atmosphere's true widths
  differ; the size is not measured [I].
- Cross section: exojax MODIT, open form, 4000 points per R = 1000 band (R = 4e6), a
  sharp per-line cut at 25 cm^-1, partition sums from HAPI's TIPS-2021. Single-layer
  transmittance with band-mean tau ~ 1 in the nu3 window, against 8000 points per band:
  max |dT| 1.3e-3 at 4000, 4e-3 at 2000, 2.1e-2 at 1000 [M]. Chunk seams, open form:
  band means agree to 9.3e-4 across a seam [M].
- k(g): each band's sampled cross section sorted, midpoint cumulative coordinate,
  interpolated at the table's 16 samples. The 16-point quadrature mean of a spiky band
  differs from its arithmetic mean: up to 11 % at 100 K and 1e-5 bar, at most 0.57 % in
  the HAPI windows at 1000 K and 0.1 bar [M]. That is the format's limit, shared by every
  ExoMolOP table [I].
- Validation (`tests/test_fetch_hitran.py`):
  - Direct Voigt sum, 40 synthetic lines over three bands at 1000 K and 0.1 bar: k(g)
    within 3.2e-3, band means within 2.8e-4 [M]. A 0.5 % strength error in the kernel
    fails the test [M].
  - HAPI 1.3.0.0 (an independent per-line Voigt code) from the same lines, nu3 and
    nu1 + nu3 windows, 32 bands at 1000 K and 0.1 bar, through the same k(g) rule:
    band means within 8.4e-3, median 5.4e-4 [M]. The TIPS-2017 build (below) was 7.8 % off
    in one band, so it would fail this test [I]. HAPI uses the same TIPS-2021 sums as the
    builder, and the direct-Voigt test calls the builder's partition ratio, so no test
    checks the partition sums independently [I]. The HAPI and table tests skip in CI,
    which has no table.
  - HAPI read four range downloads, the build one download of the whole list: the byte
    streams differ in order (hashes differ), and the sorted records are identical [M].
  - Band positions, R = 100 smoothing at 1 mbar: at 300 K the strongest band is nu3 at
    1536 cm^-1 and the strongest outside it nu1 + nu3 at 2184 cm^-1, the laboratory
    positions; at 1000 K they sit at 1516 and 2150 cm^-1, at 2000 K at 1504 and 2120 cm^-1
    [M], presumably as hot P branches fill [I].
  - Engine: one transmission spectrum (1000 K, H2/He, 1e-4 H2O, 80 layers, a test planet)
    with 1e-5 CS2 added peaks 1135 ppm higher at 6.61 um, 593 ppm mean over 6.3-6.8 um,
    420 ppm over 4.5-4.7 um [M].
- Partition sums: the first build used HAPI's older TIPS-2017 tables. Against HAPI
  (TIPS-2021) its band means were 0.9 % low, and 6-8 % high in the two weakest bands of
  the nu1 + nu3 window [M], matching the two tables' gap at 1000 K: -1.0 % for 12C32S2 and
  +8.9 % for the fourth isotopologue (+19 % at 2000 K) [M]. Rebuilt with TIPS-2021.
- Limitation: the list is HITRAN's 296 K one. Hot bands with large E'' are missing, so
  at 800-2000 K the table is a lower bound on CS2's opacity. Its size is not measured:
  there is no hot CS2 line list to compare with [I]. `provenance.json` records it as
  `validity`.
- Build: 2125 s on 8 CPU workers, 389 MB; the table spans 668-7678 cm^-1, zero outside [M].

## Aerosol

- What it is: one condensate's Mie extinction as a band continuum, two free numbers (log10 mass mixing ratio, log10
  median radius), uniformly mixed, transmission only (`docs/method.md` "Aerosol"). The maintainer decided it, for the
  8-12 um silicate and quartz features of MIRI spectra, which a power law or a grey deck cannot draw. It replaces
  nothing: the power law and the deck stay.
- Why a table and not the removed Mie deck: that deck computed Mie inside exojax on the sampled line-by-line grid and
  was refused under correlated-k ("Superseded designs"). A condensate's extinction is smooth across an R = 1000 band,
  so a band mean adds to every g-ordinate exactly as the power law does, with no new RT path.
- Band centre against band mean, on the installed tables and the engine's 2706 bands, maximum over the 81 median
  radii [M]: SiO2_alpha 1.15e-2 (in 5.3-8 um; 4.7e-4 in 8-12 um), MgSiO3 5.9e-3 (in 1-5.3 um), Mg2SiO4 2.7e-3;
  medians 7e-7 to 1e-6. The band mean is used, so this error is not in the model.
- The Mie series: against an independent evaluation with scipy's spherical Bessel functions, 1e-9 or better for
  x from 0.06 to 1e4 at five refractive indices, weakly absorbing large spheres included; against four MIEV0 test
  cases, within their six decimals [M] (`tests/test_aerosol.py`). The start of the downward recurrence matters: BHMIE's
  fixed 15 orders above max(x, |mx|) left 2.4e-5 to 1.3e-4 in Q_ext for m = 1.33 + 1e-5i at x = 100 to 1e4 [M]; the
  margin 16 + 8 |mx|^(1/3) removes it. Series against the small-x expansion at the switch x = 0.05: 2e-6 to 7e-5,
  largest for m = 1.45 + 1e-6i [M].
- Table grid, measured on SiO2_alpha at ln_sigma 0.5 [M]: 16 against 8 radius substeps per node, 2.5e-3 maximum
  (median 1e-5); wavelength resolution 6000 against 2000, 2.2e-3 maximum (median 2e-7); the size average over 5 sigma
  against 7 sigma, 2.1e-2 (grains of 0.001 um at 1 um, where Rayleigh scattering weights the integrand by r^6 and its
  peak sits 6 sigma^2 above the median); 7 sigma against 10 sigma, 2.1e-5. The table uses 8 substeps, R = 2000 and
  7 sigma. The window was measured only at a width of 0.5, so `AEROSOL_LN_SIGMA_MAX` = 0.5 is the widest width
  `build_table` accepts: at a width of 1 the r^6 peak sits 6 sigma out, and an outside review computed a 1.9 % loss
  there [I, not re-measured here]. A wider table needs a window of 7 sigma + 6 sigma^2 first.
- The radius lookup is not clipped: a clip of the normalised coordinate halved d ln kappa / d log10 r at the table's
  two ends (an outside review's finding [I]); `tests/test_aerosol.py` holds the slope at both ends and inside [M].
- A table file names its species (format 2), and the loader refuses a file whose species is not the one asked for.
  The file carries its own radius and wavelength grids: the loader checks that the radius grid is uniform and that
  the bands lie inside the wavelengths, not that the grids are the constants' (the power-law test table has its own).
- In the RT [M]: a synthetic table that is a power law in wavelength and radius gives the spectrum of exojax's
  power-law cloud to 2.2e-9 in depth, against a 4.3e-3 slope signal, at a node and between nodes; the test fails
  with the table's wavelength axis unreversed and with the radius interpolation removed.
- On the real tables to 12 um (isothermal 1100 K column, 14 gases, ln_sigma 0.5, X = 1e-5) [M]: with 0.01 um grains
  SiO2_alpha adds 688 ppm at 8.3-9.0 um and 12 ppm at 6-7.5 um; MgSiO3 adds 488 ppm and Mg2SiO4 591 ppm at
  9.3-10.5 um. With 3.2 um grains all three are grey, 120 to 670 ppm between 3 and 12 um. A band to 12 um with those
  14 gases builds in 5 s and peaks at 6.2 GiB on a laptop CPU [M].
- Against another code [M]: for MgSiO3 with Virga's own refractive index and single radii, this series is within
  2.5e-4 of Virga's `.mieff` for r <= 0.005 um and within 9e-4 (median) for r >= 3.7 um; Virga is 2-3 % higher at
  0.07-0.27 um, which its 6-point average over each radius bin would give [I].
- Sources and choices. Refractive indices: the compilation of Kitzmann & Heng (2018) at one pinned commit, each file
  hash-checked. Virga's archive has no SiO2 and 196 wavelengths, too coarse for a band mean. PyMieScatt, which exojax
  would use, does not import on scipy 1.17 (`scipy.integrate.trapz` is gone), so the series is the engine's own,
  numpy only. The quartz file is the 928 K measurement of Zeidler et al. (2013), the temperature nearest the
  atmospheres fitted; the amorphous sol-gel silicates are Jäger et al. (2003). Another polymorph is another species
  name and another table. Densities are exojax 2.6.0's (`condensate_substance_density`, citing Lodders & Fegley 1998)
  [I: the cited table was not opened]; kappa scales as 1 / density, so a density only rescales the fitted amount. `load_table` refuses a table whose stored density is not the constant's (fetch leaves an installed table
  of the right width alone, so a changed constant never reached it), and every table refusal prints the rebuild command with
  `--force`, the only form that rewrites an installed table.
- The width `aerosol_ln_sigma` is the case's and has no default: the build refuses a table of another width. 0.5 is
  the width of the installed tables; no measurement here prefers a value.
- Build time [M]: 89 to 105 s a species on a laptop CPU, 3.8 MB each. Two builds of one table need not be bitwise
  equal: two builds of the same code differ in a few entries (under 0.05 %) by at most 4.4e-16 relative, and a rebuild
  after `r * 1e-4` became `r / UM_PER_CM` differs by at most 1.1e-15, in 64 % of the entries [M, three species]. The
  cause of the first is not established; a threaded sum is likely [I]. A consumer that hashes the file (vulcan-retrieval's run target) binds a run to one built file.
- The table's grids, the densities and the two Mie settings are constants (`constants.py`), so `fixed_values()` hands
  them to a consumer's run record; the table file itself is outside git, and a consumer that binds its run to the
  data hashes the file (vulcan-retrieval does).
- Not done: the term in emission (the solver is pure absorption, so `build_emis_model` refuses a column that carries
  an aerosol); a cloud top or base; a second material in one run.

## RT speed (speed2_rt)

- GH200, `ckd.overlap`: XLA's argsort along the middle axis was 82% of the RT stage,
  107.4 ms per spectrum [M].
- Adopted (`5e8d43a`): sums on the last axis, one stable two-operand `lax.sort` with the
  weights as payload. 25.3 ms per spectrum (4.25x); a 2376-row RT pass 256.0 -> 60.2 s.
  Depths bitwise on all 3,920,400 values, log L bitwise on 2376/2376, jvp bitwise, vjp
  within 1.6e-14 relative [M]. The sort is then still 51% of the stage (11.7 ms per
  spectrum); the alternatives measured against it are under "Approaches tried".
- Transmission has not sorted since 0.42.0: it multiplies the gases' transmissions. Per spectrum on an RTX 6000 Ada,
  float64 [M]: 18 gases, 1650 bands, batch 32, 198 to 26.7 ms and 24.2 to 12.0 GiB peak; 14 gases, 2483 bands, batch 10,
  228 to 29.4 ms and 20.4 to 4.7 GiB. The GH200 and the reverse-mode memory are not measured. The entries above are the
  emission path's now.

## Geometry and anchors

- `p_ref_bar = 1e-3`: `rp_cm`/`gs_cgs` apply there and convert hydrostatically to
  exojax's `radius_btm`, the bottom layer's lower boundary (`p[-1] k^-0.5`), which is
  why `_radius_at` carries a half-layer node. Re-anchoring at 1 mbar reproduced the JWST
  ERS WASP-39 b 3.0-5.5 um median depth to 0.4% (21,299 vs 21,381 ppm). Depth moves about
  4.6 H/Rp per decade of `p_ref_bar` [M].
- lnR0 at fixed GM: transmission (0.28.0) and emission (0.29.0) scale (rp_cm, gs_cgs) at
  p_ref to (rp_cm e^lnR0, gs_cgs e^(-2 lnR0)). Before 0.28.0 transmission scaled the
  bottom radius at fixed g, so the planet was e^(2 lnR0) too light (0.83 in
  vulcan-retrieval run 90302) [M]. At lnR0 = 0 the outputs are bitwise the old ones;
  `test_e2e_rt_reference.py` pins lnR0 against a model rebuilt at the scaled radius and
  gravity to 1e-12.
- Emission anchors radius and gravity at the constant `constants.P_REF_EMISSION_BAR`
  (0.1 bar), not a profile key; the emission model still carries the value as
  `p_ref_emission_bar`. A transit radius with emission gravity puts GM 8.9% off.
  `emission_radius()` gives the prefactor radius.
- Eclipse prefactor: the tau = 2/3 radius per k-ordinate (`eclipse_flux_tau`; Fortney et
  al. 2019). A single radius reads low on W39b's dayside by 7% median, 13% in the CO2
  core; under 2.5% on HD 189733 b [M]. Pinned against a numpy loop to 9e-16 and a
  gray-cloud analytic photosphere.
- Model top: clamping chemistry VMRs above a 1e-7 bar chemistry top cost 73.47 ppm at
  3.0 um; truncating the RT grid instead cost 80.82 ppm [M]. So the chemistry `P_t`
  follows `art_ptop_bar` and a clamped top raises. Top 1e-8 vs 1e-9 bar moved 14.65 ppm
  (fails the 5 ppm gate); 1e-9 vs 1e-10 moved 1.14 ppm, hence `ART_PTOP_BAR = 1e-9` [M].
- `_check_cia_span`: production caps `nu_max` at the H2-H2 edge (10000 cm^-1); worst case
  +3.30 ppm, unreachable in shipped consumers [M].
- `lnM` (`transmission_depth_r`, default 0): the gravity at `p_ref_bar` scales e^lnM at
  the unchanged scaled radius, so GM scales e^lnM while lnR0 keeps its fixed-GM meaning.
  Pinned against a model rebuilt at the scaled gravity (`tests/test_e2e_rt_reference.py`);
  lnM = 0 is the lnR0 path bit for bit. Transmission only; the emission functions take lnR0
  alone. A consumer's T-P tau keeps M0.
- `lnM` in the chemistry (0.40.0, the optional entry after `s_o` in `CHEM_EXTRAS`; a named
  `ChemParams.lnM` acts whatever the layout): `_prep` scales vulcan3's reference gravity
  G Mp / Rp^2 by e^lnM at the config's Rp, in both the start geometry and the carry's `r_gs`.
  The in-loop refresh reads `r_gs`; a solo solve refreshes on its first accepted step (W39b
  `update_frq` 100), so a gravity in the start alone would be undone there. A queued job that
  enters between the batch's refresh ticks waits for the next tick instead.
- Neutral without a mass: with `lnM` not given (the Python default 0.0) `_prep` runs the 0.39.0
  arithmetic, because a jax-scalar gravity of the same value moves the eager refresh scan by an
  ulp (up to 3.0e-16 in Hp, dz, zco, dzi, Hpi and `budget_ref` on one of three cases) [M].
  Against 0.39.0 all 527 arrays of the prep snapshot (eager, jitted, vmapped, warm) and one cold
  W39b solve are bitwise, and jwst-transit-authority's default WASP-39 b reference
  (`oracle.md` "Neutral changes are exact") is max|diff| = 0 on all 21 result arrays [M]. A
  supplied lnM = 0 matches the model without the entry to 1e-13, not bitwise.
- Gates: `tests/test_converged_y_batch.py` (start at lnM = x against a model built with Mp e^x
  to 1e-12 on every leaf, named lnM on a model without the entry, the runner's refresh kernel
  reproducing the start g, Hp, dz bitwise); full tier `tests/test_converged_y_queue.py`
  (photolysis on, solo at lnM = 0.25 against the Mp e^0.25 build 3.2e-8 and 3.7e-8 on two runs,
  812 steps each, a three-mass batch and a refilled two-lane queue against their solo solves up
  to 8.7e-3, while the lnM = 0.25 column differs from lnM = 0 by up to 67 relative) and
  `tests/test_converged_y_jvp.py` (the mass tangent: d ln g_s = 1, d ln Hp = -1 at the reference
  layer, certified jvp at 114 steps with
  max |d ln n / d lnM| 1.76) [M]. The jvp is not checked against a finite difference: a central
  difference of CH4 at h = 0.01 and 0.005 gave -0.103 and -0.085 against the jvp's -0.120, the two
  arms stopping a step apart, while CO2 and H2O agreed within 1% [M, an outside check].
- Photolysis start: the first photo update recomputes the optical depth from the lane's dz
  (2e-16 from the heavier build) but uses the build's previous diffuse flux, so the first
  actinic flux differs from the heavier build's by 6.3e-3; the certified column ends within
  1.3e-8 (727 steps each) and 2.05e-8 in an independent run [M, checks outside the test suite;
  the full-tier queue test above holds the same bound].
- The start `top_flux` is the prescribed file value or zero, not an escape flux: no shipped
  vulcan3 config lists `diff_esc` (a listed species would escape whether or not `use_topflux` is
  on) [I: code]. Every leaf of the start carry and atmosphere at lnM = 0.25 agrees with
  the Mp e^0.25 build to 7.3e-16 (photolysis off); of the build-time statics only `phys0.gs`
  keeps M0, and `mol_diff` does not read it [M]. Not rebuilt per lnM: the T-P (the build's or
  the `tp_eval` hook's), the Kzz profile and the build's `chem.dz`.
- Radius anchors: the chemistry holds the config's Rp at the interface nearest 1 bar on a gas
  giant (1.26 bar at nz 20 [M]) and does not follow lnR0; the RT holds Rp_ref e^lnR0 at
  `p_ref_bar`. One lnM gives both the same GM, not the same g(P); in a retrieval the data pin
  lnR0 to a few percent, so the gap is under 0.1 sigma of lnKzz (vulcan-retrieval notes "Physics
  assumptions and limitations").

## Emission solver and gravity

- `ArtEmisPure.run_ckd` hard-codes `ibased` (no interior source): 22-99% less flux on a
  thin column. `ibased` loses 12-52% of the flux at admitted optical depths; at 60
  layers, bottom tau 10, `ibased_linsap` sits 0.13-0.40% from its converged answer vs
  2.9-5.3% [M]. The deep `_boundary_temperature` entry is the interior source. Pinned:
  degenerate-g identity 3.3e-16, blackbody limit 6.7e-16.
- Gravity, isothermal gray W39b-like column at 60 layers vs an independent chord
  quadrature: constant g -102 ppm, exojax's `gravity_profile` (linear in 1/r) -51 ppm,
  inverse-square at layer midpoints +1.5 ppm [M]. The engine keeps its own
  `_gravity_profile_invsq` so an exojax change cannot move it.
- Stream count: `constants.EMISSION_NSTREAM` is 8, exojax's default. Against 32 streams the eclipse flux over
  1-15 um differs by at most 1.8e-4 (rms 1.1e-4) on two rising profiles and 1.3e-3 (rms 3.3e-4) on a 2400-1200 K
  inversion; 16 streams differ by 9e-6 and 1.3e-4. An isothermal column agrees to 1e-14 [M, daw CPU, 80 layers,
  H2O, CO2, CO, CH4, SO2].
- `eclipse_photosphere` returns, per k-ordinate and band, the tau = 2/3 pressure and the ordinate's term of the
  eclipse flux (w_g F_g (R_phot,g / R_em)^2; a band's terms add up to its `eclipse_flux_tau` value), so a consumer can
  ask which pressures an eclipse probes without reading the engine's internals.
- A grey deck is available in emission (`deck=`, the transmission deck's meaning): the opaque layers emit at the
  temperature of the level they sit at. On a gas-free column the flux is pi B(T) at a level within 0.2 dex above the
  deck pressure and does not see the temperature below it (`tests/test_cloud_deck.py`).
- The emission optical depth uses the same g(r) (`c63815c`). A single gravity at the
  0.1 bar emission anchor put the eclipse flux 0.5-1% high on a W39b-like column, 0.9-2%
  on a WASP-107b-like one [M]. The pRT emission gate did not move (its large rp holds g
  constant).
- A source temperature at or below 0 K at a layer boundary is refused (`_boundary_temperature`): an error when eager, a
  NaN flux under jit. Each end boundary extrapolates linearly, 1.5 T[0] - 0.5 T[1] and the same at the deep end, so
  adjacent end layers more than 3x apart give a negative source. Before the refusal, `art_nlayer` 2 with T = [200, 1000]
  K (top boundary -200 K) returned a finite flux of about -3e5 per band [M]. The maintainer decided to refuse it, because
  a negative flux that is finite scores as a valid draw. No shipped profile, spec or consumer test has such a pair (grep
  of the emission callers in vulcan-retrieval and vulcan-jwst-tool, their emission tests passing). Pinned by
  `test_an_end_layer_pair_that_extrapolates_to_a_non_positive_source_is_refused`; the deep end is checked the same way.

## RT validation and the exojax pin

- Committed fixtures `tests/data/prt_ref_*.npz` gate the RT in
  `tests/test_e2e_rt_reference.py`. Meta holds the pRT version (3.4.0, pinned in
  `tests/test_e2e_fixtures.py`), opacity files, constants, generating script and achieved
  agreement; tolerances are 3x achieved; pRT ran in a throwaway venv. Both codes read the
  same k-table file [M]:
  - transmission, isothermal H2O: mean ratio 1.00003, rms 0.0013%; 6 species 1.0010 /
    0.021%; W39b 8 species (Tsai et al. 2023 inputs), depth: mean ratio 0.99921, rms 0.027 %, max 0.073 %; with the
    node-read mixture before 0.42.0, 0.99829, 0.096 %, 0.34 %.
  - emission, H2O, 900-2200 K, 3-5 um: bias +0.034%, rms 0.020%, worst band 0.091%.
  - transmission vs the analytic grey solution: 0.012-0.016 scale heights over 5-7
    decades.
- The continuum fixtures `tests/data/prt_ref_cont_*.npz` (`tools/prt_continuum_reference.py`, pRT 3.4.0, normal
  tier) cover CIA and Rayleigh, on H2O-poor columns where the continuum sets the windows: 1-5 um, H2O 1e-5,
  800-1800 K, W39b geometry, in transmission; H2O 1e-4, 900-2200 K, in emission; He/H2 0.19384. Both codes read the
  engine's ExoMolOP H2O table and its HITRAN 2011 CIA files (`H2-H2_2011.cia`, `H2-He_2011.cia`, Richard et al.
  2012), which the script converts into pRT's CIA format in a private input tree; the CIA tables pRT ships (its
  `BoRi` files) are not installed on daw, so that data difference is unmeasured. Rayleigh is each code's own: pRT's
  H2 cross-section is Dalgarno & Williams 1962, and exojax's polarizability form with King factor 1.0 is 2.1-3.6 %
  above it for H2 and 5.6 % for He. Measured, engine over pRT over 1.01-4.95 um [M, daw CPU]:
  - CIA, transmission: mean ratio 1.000164, rms 0.0086 %, max 0.024 %; depth difference rms 1.8 ppm, max 7.3 ppm.
    Lines-only on the same column: 1.000166, rms 0.0103 %, so the residual is the lines'. The CIA term itself
    (with minus without) is 297.2 ppm mean in the engine against 297.1 in pRT, differing by rms 1.0 ppm, max 4.5.
  - CIA and Rayleigh, transmission: mean ratio 1.000188, rms 0.0126 %, max 0.036 %; depth difference rms 2.6 ppm,
    max 11.3 ppm, on a Rayleigh term of 161 ppm mean at 1.0-1.2 um. With pRT's cross-sections swapped into the
    engine: rms 0.0081 %, max 0.024 %, the CIA case's numbers, so the extra residual is the cross-section formula,
    not the method.
  - CIA, emission: mean ratio 0.99947, rms 0.052 %, max 0.178 %. Lines-only on the same column: 0.999465, rms
    0.056 %, larger at 1-2 um (0.05-0.07 %) than at 3-5 um (0.014 %). The CIA term (flux change) is -1.829 % mean in
    the engine against -1.830 % in pRT, differing by rms 0.010 %, max 0.066 %.
  - exojax takes the CIA table node at `digitize(nu)` where pRT interpolates linearly; at the band centres the two
    differ by rms 0.11-0.13 %, max 0.57 %, in the CIA coefficient, inside the term agreement above.
  - With the term off in the engine call, each case fails its bars: CIA off gives max 4.4 % (transmission) and
    10.2 % (emission) against bars of 0.073 % and 0.53 %; the H2-He pair alone off gives max 0.175 % and 0.88 %;
    Rayleigh off gives max 1.36 % against 0.109 %. He is about 1 % of the Rayleigh term, too small to gate alone.
- The mid-infrared fixtures `tests/data/prt_ref_mir_*.npz` (same tool, pRT 3.4.0) repeat the H2O lines-only and CIA
  cases at 4.95-12.2 um (mask 5.0-12.08 um, past MIRI LRS's last bin at 12.05 um) on the same columns, and add the
  WASP-39b column (Tsai et al. 2023, lines only, to 20 bar) with NH3, HCN, C2H2, OCS, CS, H2CO and CS2 at 1e-5 each.
  Bars are 3x achieved; the WASP-39b case is in the full tier. Engine over pRT, rms / max dev from mean / max |r-1|,
  in % [M, daw CPU]:
  - H2O isothermal transmission (radius): 0.0039 / 0.028 / 0.026; depth difference worst 6.9 ppm, median 0.7.
  - H2O emission: 0.100 / 0.46 / 0.59; the engine is brighter by 0.02 % at 5-6 um, rising to 0.27 % at 11-12 um.
  - CIA transmission: 0.031 / 0.17 / 0.20; depth difference worst 43 ppm, median 4.8. The CIA term is 137.8 ppm in
    the engine against 137.3 in pRT, differing by rms 1.4 ppm, max 6.7.
  - CIA emission: 0.077 / 0.43 / 0.50; the CIA term agrees to rms 0.0009 %.
  - WASP-39b, 15 gases: mean ratio 0.9991, 0.021 / 0.17 / 0.26; depth difference worst 64 ppm, median 21. With the
    node-read mixture before 0.42.0: 0.9974, 0.113 / 0.36 / 0.62, 150 ppm, 60.
- The three H2O-only 5-12 um cases sit above the 1-5 um bars (H2O emission max dev 0.46 % against 0.18 %). The cause
  is the k-table interpolation rule, not the RT. pRT 3.4.0 interpolates k linearly in T and in P: a probe of its
  Fortran `interpolate_line_opacities` matches k bilinear in (T, P) to 1e-10. The engine interpolates ln k linearly in
  T and ln P, as exojax's `interpolate_log_k_2d` (`tests/test_ckd.py`). Evidence [M]:
  - Set-up: a 1e-8 bar top or twice the layers gives H2O transmission rms 0.0030 / 0.0038 % (from 0.0039) and CIA
    transmission 0.037 / 0.032 % (from 0.031).
  - Nodes: H2O isothermal transmission on the table's T nodes, 1000 and 1500 K, rms 0.0039 / 0.0045 %, max dev
    0.028 / 0.025 %; off them, 1050 and 1550 K, rms 0.021 / 0.024 %, max dev 0.17 / 0.22 %.
  - Swap: pRT's rule in the engine gives, at 5-12 um, H2O transmission 0.0013 / 0.0092 / 0.011, H2O emission
    0.011 / 0.086 / 0.12, CIA transmission 0.0028 / 0.0083 / 0.025, CIA emission 0.0045 / 0.025 / 0.053, all inside
    the 1-5 um bars, and WASP-39b 0.109 / 0.35 / 0.56 with the old mixture, whose error that case's residual was. The 1-5 um
    cases tighten as well (H2O emission rms 0.020 to 0.008 %).
  - Held-out nodes of the H2O table at 4.95-12.2 um, the middle node predicted from neighbours two apart: in T, ln k
    errs by a median 7.2-7.4 % against 7.5-13.6 % for linear k (90th percentile 51-58 % against 55-101 %); in P at
    1000 K the two are even at 1e-3 to 1e-1 bar and ln k is better at 1 bar (5.7 % against 8.7 %). The engine's rule
    stays.
  - Size against the data: the WASP-39b MIRI LRS bins (0.25 um) carry depth errors of 106-1117 ppm, median 239,
    median 630 at 10-12 um; the H2O and CIA transmission differences average -0.7 and -12 ppm over 10-12 um.
- Not covered at 5-12 um: CH4's 7.7 um band and SH (the WASP-39b column holds little of either: leave-one-out terms
  peak at 0.8 and 0 ppm) [M]. CS2 is checked through the RT only: pRT read the engine's HITRAN-built table and has
  no CS2 opacity of its own. No case carries Rayleigh: scaled as lambda^-4 from the 1-5 um term it is under 1 ppm
  [E]. The other absorbers' terms peak between 19 ppm (H2S) and 1368 ppm (CS2, 6.61 um) [M]. Every k-table the survey
  uses, CS2 included, is finite with no all-zero band over 4.95-12.2 um at every p, T and g [M].
- The W39b 8-species case builds its grid to 20 bar, not the fixture's 50 bar: the Tsai et al. 2023 profile reaches
  3507 K at 50 bar (3000 K at 23 bar, 3400 K at 43 bar), outside the opacity window, so the engine refuses it. Those
  layers are opaque in transit: with the mixture of 0.41.0, 20 bar gave mean ratio 0.998289, rms 0.0960 %, max 0.342 %
  against the 50 bar run's 0.998288, 0.0958 %, 0.341 % [M, daw CPU].
- Unit trap: exojax flux is per cm^-1; pRT's wavelength-mode flux is per cm of
  wavelength, so `F_lambda = F_nu_tilde * nu_tilde^2`.
- Published gCMCRT spectra decode as `depth = (H(1)^2 + 2*col2)/Rstar^2` with each file's
  own header H(1) (`exp_3D_sph_atm_trans.f90`).
- exojax 2.2.3 -> 2.6.0 (0.27.1, daw, same inputs): every optical depth bit-identical;
  transmission depth <= 1.5e-10 absolute, emission flux <= 4.9e-10 relative, RT jvps
  <= 4.7e-8; the 8-species pRT case passes (mean ratio 0.998288) [M]. Causes, from the
  source diff: `m_u` CODATA 2014 -> 2022 and `piBarr` rewritten with `expm1`. Floor
  reason: forward-mode AD through exojax was NaN-poisoned before `safe_sqrt` (2.1). The
  chemistry never imports exojax.

## Convergence certificate (`ConvDiag`)

- `conv_normal` is `vulcan3.conv_normal(final, cfg)` (0.27.0, `dfa2a0f`): tight or loose
  branch, the flux gate, the geometry term and the element-budget term, ANDed with
  `tangent_ok` on the `converged_y_jvp` path only (`_conv_diag`). The switch from the
  local copy was exact: 175 arrays (every ConvDiag field, y, dy) array_equal on the
  batch, queue and jvp test profiles [M]. `conv_branch` stays the column's, so an
  unsettled tangent is distinguishable from an uncertified column.
- Per-theta init: `_prep` seeds the element-budget reference on this theta's column and
  grid (`budget_ref`, zeroed `budget_err`/`budget_drift`, `y_prev = y0p`), so the
  certificate charges the solver, not the geometry refresh. Retrieval smoke (nz 30, 6
  draws): `budget_drift_max` 0.13-12.9 (6/6 uncertified) without the `y_prev` seed,
  2.5e-8 to 1.3e-3 with it [M]. The maintainer decided the seed stays.
- On the planner's W39b default (C/O 0.55) the loose-branch exit is set by N2O at
  3.5 mbar, VMR 6e-18: one ultratrace cell decides when the solve stops [M].
- `converged_y_jvp` runs `OuterLoop.run_jvp` and stops only when the column and the
  carried tangent both certify, per cell in the tangent's units. A plain
  `jax.jvp(converged_y)` stops when the column certifies, which from a converged warm
  start is `count_min` with the tangent unrelaxed. A stacked `(D, n_theta)` tangent rides
  one primal: stacked vs single 6.2e-9; a vmap of the call 2.8e-3 (the two stopping
  rules) and D primal integrations; 3 directions 2.4 s stacked vs 3.4 s vmap [M]. The
  planner's AD rows call it.
- A warm tangent blowing up after the primal converged, dt uncapped, is the settled
  uncapped-dt case in VULCAN3's notes, not a new defect. The free-endpoint jvp test hit it
  once VULCAN3's collision limit counted M: at `dt_max` 1e15 the warm jvp ran to its
  3000-step cap, `tangent_longdy` 1.2e154 (81 steps, 0.070 before that change); at the
  production cap 1e11 it settles in 252 steps, 0.038 (81, 0.070 before) [M, daw CPU]. So
  that test's profile runs 1e11, as the queue profile does.

## Batched routes (`converged_y_batch`, `converged_y_queue`)

- Both agree with the solo solve at the convergence scale only (batch vs per-lane vmap max
  rel 7.2e-3) [M]. A lane is bitwise independent of its neighbours and its position:
  theta 1 of `test_converged_y_batch` at widths 2, 3, 4 and 8, beside itself or theta 0,
  2025 network, arm64 [M] (before VULCAN-JAX `dd2c7a0` a lane's eq seed moved ~4e-15 with
  the width). A batch of ONE is a different XLA program: on arm64 it splits from width 2
  by one ulp in three H2S cells at accept 115 and ends 1758 cells apart, at the
  convergence scale; with the geometry refresh off (`update_frq` 1e6) the two stay bitwise
  for 400 steps [M]. The op is not identified (not the refresh's mu sum, not the
  stage-repair defect sum, each tried as a fixed-order sum). Which CPUs show the split
  varies (arm64 and one CI x86 runner do, daw does not): tests compare a lane against the
  same theta at the batch's width, never a batch of one.
- The cold queue is not bitwise the batch: `run_queue` builds the seed inside its jitted
  loop, and the two compilations of `_prep` differ by 1.1e-15 in `y_ini`, amplified until
  accept counts split (queue [121,122,121,121] vs batch [121,121,121,166]) [M]. Started
  both from `y0` they still split (queue [121,127,122,148] vs batch [123,...]) since the
  carbon repair, and a 1e-12 lnZ nudge moves the queue-vs-batch max rel from 0.4e-2 to
  7e-2 on every job [M]: tests compare `conv_normal` (not `conv_branch`: an S4 cell at
  1e-20 certifies tight in one compilation, loose in another) and the convergence scale
  (bar 0.1, `yconv_min`), and a plain-jvp tangent only at `dt_max` 1e7 (below).
- `converged_y_queue(active=)` (`39c2c45`) lets the retrieval mask padding rows. A masked
  job's lane starts done and takes no step; the active jobs keep the unmasked schedule
  (bitwise on the GPU per the retrieval's check; the CPU test bar is 1e-9).
- Warm-started stage 2: every theta certifies in both arms at different relaxation
  depths; the worst cells are floor sulfur; H2O, CO, H2, He <= 2.8e-4 rel, CO2 and CH4 up
  to 2.0e-2 [M]. The transit-depth effect is unmeasured.
- The queue test profile runs the production cap `dt_max` 1e11 s. Uncapped, queue-vs-batch
  CO read 1.06e-3 (over the 1e-3 bar); capped, 1.26e-4. A tight capped reference puts
  every route 1.2e-3 to 8.4e-3 off in CO: the routes differ by less than their
  convergence error [M].
- A plain tangent at the production cap has no stable value [M, 41 draws, lnZ nudged by
  1e-15 to 7e-12, daw, `run_queue` deterministic on repeats]: queue-vs-batch median 6.7e-5 /
  2.1e-3 / 2.5e-4 / 2.0e-2 on jobs 0-3, max 3.3e-1 / 4.0 / 1.0 / 5.4; the batch moves
  against itself as much (job 1 5.1e-1 under 1e-14), stop counts scatter (121 to 245 on a
  job), and vulcan3 `e91db66`, before the data fixes, shows the same tail, so its earlier
  pass was its bit pattern. CPU count picks the pattern: job 0 reads 8.1e-2 on three CPUs, and
  job 3 reads 2.1e-2 with job 0 at 5.7e-5 on two. At that 8.1e-2 draw the certified tangent
  (1.4e-5) and central FD (2.6e-4 at h 1e-2) side with the batch; the gap is layer 0 (H, H2,
  H2S, SH). `dt_max` 1e9 still reads up to 1.4e-1; `yconv_min` 1e-2 does not help (up to
  3e7). At `dt_max` 1e7, 19 draws read <= 1.5e-5, stops fixed at 146, 127, 155, 124 (the
  queue's refilled jobs 156, 125) [M]. The AD path is capped lower (the planner's
  `AD_BUILD_OVERRIDES`, 1e5 s).
- A plain `jax.jvp` runs through both (batch jvp vs per-theta `jax.jvp(converged_y)`
  1.0e-4). The gradient tests assert column max rel 4e-1, median 1e-3, tangent
  stack-relative 2e-4; measured cold 1.70e-1 / 2.08e-4 / 1.73e-5, warm 1.16e-1 /
  5.74e-5 / 2.56e-5 [M].
- Per-lane `lnZ_ref` / `c_o_ref` against the scalar path: bitwise on x86-64 [M, daw]; on arm64 bitwise until vulcan3's
  seed scan was turned to start at the hot bottom (`171e5e6`), since then lane 1 splits as a batch of one does
  (first bullet above), 195 against 125 accepted steps and max rel 1.005e-1 [M, laptop].
- Test bars, calibrated on daw (Xeon 8462Y+): queue-vs-batch primal 0.1 (`REL_MAX`);
  batch-vs-solo 0.2 (6e-2 and 8e-2 measured across Python 3.10-3.12 and numpy
  1.26-2.x on x86-64, 1.005e-1 on arm64; it was 0.1 until that arm64 value); queued tangent 1e-2 on every job at `dt_max` 1e7 (<= 1.5e-5 measured; a refill
  that drops a job's tangent reads 1.0, one that takes the next job's 3.9e-1) [M]. GitHub
  runner run 36254404095 (`bdbf2d1`): queue-vs-batch primal 6.87e-2, and the eq-seed warm jvp
  ran to its 3001 cap with the tangent diverged; those tests are in the full tier. GH200 is unverified; the
  maintainer decided no run is planned (nautilus is primal-only).

## Cold start, abundance map, carbon repair

- The only cold start is vulcan3's in-graph Gibbs `eq_seed` at the proposal's own T-P and
  column ratios (0.27.0). The build column as a continuation (`warm_y=chem.y0,
  lnZ_ref=0, c_o_ref=0`) is bitwise the retired `cold_seed="baseline"` on
  vulcan-retrieval's condensation recipe [M]. Baseline vs eq, jwst-like W39b column: at
  the file T-P identical step counts and 6.9e-7 ppm in depth; on a Guillot profile 1617
  vs 1497 steps and 0.034 ppm at R = 100 [M].
- One abundance map: every initial column is renormalized to sum n_i = M, repaired onto
  the exact theta column ratios, and `atom_ini` is rebuilt from it. The retired masks map
  was not an exact elemental direction (sum n != M at init).
- Repair groups (0.27.2, `constants.ELEMENTAL_REPAIR`): each element is repaired by one common
  factor on a group of carriers, carbon on (CO, CH4). CO alone needed factors down to -21
  on a cool CH4-dominated column and the solve died at step 1 (NaN). On a 7x7 (lnZ, c_o)
  box over six W39b profiles: CO-only minimum factor <= 0 at 10-26 of 49 points; with the
  group 0/49, smallest factor 0.94, ratios exact to 3.0e-15 at 3 passes (4-6 passes no
  better) [M]. Every negative point sat where stage 1 already exhausted `count_max`, so
  the fix rescued no draw there. A network that carries an element with none of its repair species is refused at the
  build.
- `co_bz_margin(y)` is ln(1 + O^O / O^C) of a column, the step at which scaling its carbon carriers would use up its
  O-only carriers; the planner gates its AD dlnCO on it. The warm guess does not depend on it (next entry).
- A carbon increase goes in as CH4 (0.41.0, the maintainer decided; docs/method.md "Warm C/O guess"), so the warm guess
  is non-negative at any C/O; a decrease keeps the fixed-O rescale. A network without CH4 is refused at the build. Before, an increase scaled the carbon carriers and
  took the oxygen from the O-only carriers, which is no state once the step passes `co_bz_margin`: from a certified
  solar-C/O column that start failed on 14 of 29 rows at C/O 1.05 and 19 of 28 at 1.20, and the CH4 step on none of 86
  (0.95, 1.05, 1.20; 24 prior draws each of HD 209458b and WASP-107b) [M, vulcan-retrieval `scratch/co_wide/`]. From
  the solar-C/O column the CH4 step certifies 28/29, 27/29 and 26/28 rows at 0.95, 1.05 and 1.20, a one-stage cold
  solve from equilibrium 26/29, 27/29 and 24/28, in a median 1117 against 1190 accepted steps at 1.20 [M]. Where both
  certify, 67 of 75 pairs agree within 0.1 dex (most within 0.03 dex, 0.1 ppm in the binned spectrum) over species
  above 1e-8 between 1e-5 and 1 bar; at 1.20 it is 21 of 23 [M]. The pairs that differ are start dependence of the
  certificate, not of this step: on the HD 209458b draw at 158 times solar metallicity the fixed-O rescale, where it
  still starts, lands 7 to 39 ppm from the cold column and the CH4 step 20 to 39 ppm, the columns differing above
  0.1 mbar (a CH4-rich top against a photolysed one), all certified on the slope branch at 2e6 to 3e6 s [M]. Scaling
  CH4 alone by one column factor was also tried on that draw and agrees no better (3.8 dex at 0.95) [M]. The cold
  start itself is valid at any C/O: equilibrium at the draw's own ratios, repair factor 1.0000 and ratio error 2e-15
  at C/O 0.1 to 1.5 on WASP-39b [M]. The repair after the guess can still refuse a start: between certified columns
  at C/O 0.1 to 1.5 (same draw and across draws, HD 209458b and WASP-107b) 2004 of 2010 starts are physical, the six
  refusals all on HD 209458b towards C/O 1.2 or 1.5 [M]. The repaired ratios are exact to 3e-14 after a carbon
  increase alone; three repair passes leave up to 5e-7 after a carbon decrease and up to 3e-5 after a step of more
  than 3 in lnZ between draws (334 starts audited) [M]: the per-layer renormalisation moves the ratios the linear
  solve just fixed, and nothing gates the residual (`audit_init` reports it).
- The corrected composition shift (0.37.0, the maintainer decided): one C/O compensation factor for the column instead
  of one per layer, carbon carriers holding sulfur left out of the carbon knob, a sulfur increase added as H2S, and
  sulfur repaired on (H2S, CS2). Over 2000 retrieval draws per column on four survey planets the stage-2 start failures
  fall from 5.5% to 2.8% at C/O <= 0.70 and from 3.0% to 0.02% at lnZ <= 3.4; on paired draws certification is 80.6%
  against 79.0% before, the certified columns agree within 5.5e-3 dex and step counts are unchanged [M,
  vulcan-retrieval `scratch/co_fix/`]. On the 100 bar survey columns (16 per planet, 2000 prior compositions each) the
  start failures fall from 16.4% to 5.4% (TOI-1130b), 3.0% to 1.7% (WASP-39b) and 9.3% to 2.2% (WASP-17b) [M]. The
  per-layer factor failed in top layers that photolysis leaves short of O-only carriers; the sulfur step failed where
  CS2 carried the sulfur and scaling it moved carbon. SO and SO2 are left out of the compensating carriers, so the C/O
  step moves no sulfur and the margin is exact under a lower S/O; this flipped no start on those 96 000 draws [M].
- `s_o`, ln of the S/O multiple, is an optional entry of the positional layout
  (`CHEM_EXTRAS`; `build_chem_model(chem_extras=...)`, `params_from_vector(extras=...)`):
  sulfur's target ratio scales by e^(lnZ + s_o) while O and N keep e^lnZ, the warm guess
  scales the S-bearing species down by a negative s_o increment and adds a positive one as H2S, and the projection repairs the oxygen
  they carry (SO, SO2, OCS, HSO) through H2O; a continuation carries `s_o_ref` beside
  `lnZ_ref` / `c_o_ref`. Without the entry every layout and consumer is unchanged (the
  planner's `ChemParams` has s_o = 0). Gate: `tests/test_converged_y_batch.py`, the
  built column's ratios exact to 1e-9 with positive repair factors from the seed and from a
  warm guess at another sulfur reference. How solves behave at |s_o| = ln 10 is
  unmeasured; the retrieval's v5 smoke is the first measurement [I].

## Warm starts

- Every warm start begins from the build's pre-loop photo carry, not the warm column's
  own field: `state0` is packed from the build's RunState and `_prep`'s
  `state0._replace` does not touch the photo flux fields [I: code]. Whether that
  pre-loop `dflux_u` is zero was not verified [I]. ad_advice sample: for 27 of 98
  certified lanes the photo carry was the last gate to clear [M].
- Weighted vs unweighted inventory: the projection fixes each layer's total and the
  unweighted (layer-summed) column ratios to H; the element budget tracks the
  operator-weighted column (`vulcan3.ini_abun.column_atoms`; `budget_ref`, "Convergence certificate"). So two starts at one
  theta can carry different weighted inventories: algebraically real. On the shipped
  HD209 column the weighted and unweighted column ratios agree to 1e-11..2e-10,
  because the column's atoms sit in the bottom scale heights [M, one column, external
  review]; on vulcan3's converged W39b adjoint fixture (`tests/data/adj_state_w39b.npz`) they agree to 1.7e-7 (S/H),
  HD189's to 5e-10 [M]. A low-Kzz, strongly stratified column is unchecked. vulcan-retrieval's 97 of 1320 warm-certify, cold-fail
  rows (baseline_v2) are fixed-point path dependence, a different effect.

## Kzz shape

- e^lnKzz multiplies the config's Kzz profile, the only shape. The power-law mode (`kzz_mode`, `kzz_p_ref_bar`, the
  `kzz_slope` layout entry) is removed: its one consumer, a WASP-39b sensitivity run, was dropped unrun (the maintainer
  decided), and a profile that names either key is refused as unknown. Pinned by `tests/test_converged_y_batch.py` on
  the prepped `pv.Kzz` (no solve).

## Hot cross sections

- `T_cross_sp` lists the gases whose UV cross section follows each layer's temperature (0.43.0; method: `docs/method.md`
  "Hot cross sections"). Until then a non-empty list was refused, because `_prep` kept the build's temperatures, and
  every result used room-temperature cross sections, as VULCAN 2's hot-Jupiter configs do (`T_cross_sp = []` in
  `vulcan_cfg.py`, `cfg_examples/vulcan_cfg_HD189.py`, `cfg_HD189.txt`, `cfg_HD209.txt`; only the Earth example sets a
  list). The survey keeps it empty (the maintainer decided); why, and what hot
  files would do to its planets: vulcan-retrieval notes "Physics assumptions and limitations".
- Off is bit for bit the engine before it: a two-column batch and a solo solve with photochemistry, nz 40, max|diff| = 0
  in the columns and the step counts, and jwst-transit-authority's default WASP-39 b case, solved fresh, is max|diff| = 0
  in every array of the result (`oracle.md` "Neutral changes are exact") [M].
- The arrays equal vulcan3's own per-layer build to 3e-14 for all nine gases the 2025 network can use hot, at 247
  temperatures from 60 to 5000 K, file temperatures and one float either side included [M].
- On, [CO2, H2O, SH], WASP-39b case, nz 40, a proposal 120 K below the build [M]: batch and queue agree with the solo
  solve to 0.0012 dex. `converged_y_jvp` along temperature agrees with a central difference to 2e-4 in dln y per 5 K when
  each layer keeps its pair of files (`yconv_cri` 1e-4, 1 K step). Without that the difference reaches 0.008, because the
  model itself steps where a layer crosses a file's temperature (next entry).
- GPU memory, WASP-39b survey case (nz 100, 0.1 nm to 360 nm), 142 lanes, cold batch on an RTX 6000 Ada: peak 21.9 GiB
  off, 25.45 GiB with [CO2, H2O, SH], so 25.6 MiB a lane, as (gases + branches) x nz x 3727 bins x 8 bytes gives [M]. All
  eight gases of the survey network with hot files would add 60 MiB a lane [E]. The second call took 130 s against 126 s
  [M].
- Steps at a file's temperature, as the change in the photolysis rate under the unattenuated WASP-39 star [M]: H2O +20 %
  at 573 K in its main branch and about +40 % in the two others, +7 % at 1630 K, -6.5 % at 1773 K; CO2 +41 % at 585 K in
  its minor branch, at most 0.5 % in its main one; CS2 +43 % at 573 K; SH, NH3 and SO2 none; COS and H2S at most 0.4 %.
  They are vulcan3's interpolation, which a derivative does not see.

## Photolysis refresh cadence

- Config policy, never engine policy: `vulcan_chem` sets neither `ini_update_photo_frq`
  nor `final_update_photo_frq`. The YAML decides (W39b 5/5, other configs 100/5, as
  upstream VULCAN 2); a caller overrides per column through `cfg_overrides`.
- Cadence 1 fixes the planner's TOI-7169 b stall (at cadence 5 one step is rejected 23
  times every cycle against a stale water column; cadence 1 certified at 3422 steps) and
  moves the planner's six presets by <= 3.8 ppm native [M]. Engine-wide cadence 1 was
  reverted: the planner's transmission FD/FD and emission AD/FD closure tests pass at
  cadence 5 and fail at cadence 1 (emission warm AD row corr 0.9976 -> 0.558;
  transmission Tirr row corr 0.998 -> 0.981 against a 0.99 gate) [M]. The consumer
  escalates per column via `cfg_overrides` and records it; vulcan-retrieval sets both keys to 1
  (each survey planet's `data/survey/<planet>/<planet>_survey.yaml`, `data/w39b_smc_retrieval/W39b_test1.yaml`). So "all derivatives are validated" is not a claim this repo can make.
- At cadence 1 the actinic-flux term of the certificate (`aflux_change < flux_cri`, 0.1, as VULCAN 2) compares
  consecutive steps rather than updates 5 or 100 steps apart, so the same threshold is a looser test. It stays (the
  maintainer decided): the cadence has the measured reason above, a tighter gate would mainly add steps, and the
  other certificate terms are unchanged. Whether it certifies a column VULCAN 2's cadence would not is not measured.

## Test tiers and CI

- XLA compile, not the solve, sets the chemistry tests' cost: the tangent runner (nz 20,
  photo off) compiles in 112-148 s, the primal in ~18 s, a 41-step run takes ~1.5 s. One
  photo-on route of the cold gradient map is ~325 s compile + ~117 s run at ~16 GB [M].
- A model keeps every program compiled on it: the single cold three-route test took
  1362 s and peaked at 35.4 GB; split by route with a per-test model, each peaks ~21 GB
  [M]. That is above a hosted runner's 16 GB, so CI runs the normal tier only.
- Walls at `2ab2049` (12 CPUs, `-n 6`): normal 3.3-3.6 min, 4.7 GB peak; full 22.5 min
  with `--dist worksteal`, 29.7 min with the default `load` scheduler, which queued the
  heavy tests on one worker [M]. A CI job takes ~6-8 min with its install [E].
- Without single-threaded XLA, `test_converged_y_batch` fails its bitwise lane check on
  daw [M]. With the workspace env's CUDA jax and a busy GPU the suite runs out of memory
  [M].

## Provenance audit

The commits that moved the engine away from VULCAN 2's defaults, each live at HEAD and
on by default unless noted. The maintainer decided the certificate terms and the
per-theta re-anchoring stay; the other items stay live as model choices.

- `b8cae5c`, `b72b0d2`, `3bb7cab`, `aa79f25`, `dfa2a0f`: `conv_normal` adds geometry and
  element-budget certificate terms and per-theta re-anchoring. This decides which draws
  are rejected and goes beyond VULCAN's original criteria. The terms live in vulcan3
  (VULCAN3 notes "Decided by the maintainer, not to be re-opened").
- `0ee65a4` + `fb244c7`: chemistry top `P_t` forced to the RT top, now 1e-9 bar
  (`build_chem_model` sets `cfg.P_t` from `art_ptop_bar`; `constants.ART_PTOP_BAR`). A
  model choice, not a parity item (evidence: "Geometry and anchors").
- `3b7654b`, `2838121`, `5018e4d`, `d40211d`: cold start is in-graph equilibrium at the
  proposal's T-P; the 'baseline' start was deleted.
- `a6a1094`: carbon repaired through CO+CH4 (used in all three W39b production runs).
- `2807b9a`, `0250ce0`: elemental abundance map only.
- `4446e6e`, `e2aacba`: transit radius anchored at 1 mbar (`constants.P_REF_BAR`, a model
  choice: "Geometry and anchors"); bottom boundary; emission solver linsap.
- `d26e9d3`, `801f7e7`: fixed planet mass under lnR0; the emission half (0.29.0) is the
  maintainer's choice.
- `773837e`: hand-written correlated-k random overlap, T/P clamps, `K_FLOOR` 1e-60.
- `db94d6e`: line-by-line and Mie paths removed (also removed a runtime overwrite of
  MdbHitran gamma_air/n_air; ExoJAX source itself was never modified).
- `aedbcbc`: 12 of 27 molecular masses changed. The mass cancels in the line-opacity
  conversion ("Library and data contract"), so the edit moves no spectrum beyond
  rounding.
- `6aa0cb8`: `warm_count_max` defaults to `count_max` (the cap is since removed,
  "Superseded designs"). `c63815c`: emission uses g(r). `ccdf92f`: exojax 2.6.0.
  `879a99c`: the jvp path also needs a tangent certificate. `55613bc`: `eclipse_flux_tau`
  (opt-in).
- `5e8d43a`, `39c2c45`: the last-axis overlap sort and the queue `active=` mask, both
  bitwise ("RT speed (speed2_rt)", "Batched routes").

## Known and deliberately untracked

- Versions after `v0.34.0` have no tag or TestPyPI release (not tracked, the maintainer decided): the consumers install
  the commit they pin.
- Where the vertical optical depth never reaches 2/3, `eclipse_flux_tau` takes the grid-bottom radius for that
  ordinate. The engine does not refuse it: a consumer checks `tau_bottom` and refuses a see-through column. On four
  W39b-like columns over 1-15 um with the bottom at 7 bar the least bottom optical depth is 3.4, so no ordinate is
  clamped [M].
- The Planck source, the CIA, Rayleigh and the power-law cloud are evaluated at band centres, not band-averaged: at
  R = 1000 each is smooth across a band [E].
- The 151 commits dated before 2026-10-13 were made on other machines; NAS holds no
  provenance for them beyond "Provenance audit" [M: `git log`].
- The photolysis-cadence switch threshold stays at VULCAN3's derived 1.0 when a profile
  overrides `yconv_min`: only the refresh timing moves, the certificate does not.
- The warm C/O guess is the one in docs/method.md "Warm C/O guess" only: `co_mode` and its unused `proxy` mode are removed (no test, spec or
  consumer set `proxy`); a profile that still names `co_mode` is refused as an unknown key.
- `transmission_depth`, `emission_flux` and `tau_bottom` have no production caller (grep
  of vulcan-retrieval/src and vulcan-jwst-tool/src).
- Importing `vulcan_chem` sets `OMP_NUM_THREADS=1` (`setdefault`, undocumented).
- No engine test sets `run_diag` or `rt_integration` (consumers use both).
  `test_contract.py`'s docstring says the planner's datacheck reads the path helpers; it
  re-derives the path.
- The eq seed reads vulcan3's process-default config at trace time
  (`ini_abun.element_vector`; solver controls from `ini_abun._CFG`), not the model's.
  Harmless while the elemental ratios set every seed element but H and the seed controls
  agree [I].
- `constants.ATOMIC_MASSES` / `ATOM_COLS` duplicate vulcan3's composition data (checked
  at build by `_assert_composition_tables`); they stay because the planner's
  `tests/unit/test_engine_api_contract.py` pins the names.
- The observed-cell comparison (mix floor, max rel) is written out in each converged_y
  test module; one shared copy needs a shared test file.
- An RT model is for one thread at a time: `_jit_with_tables` swaps `pack.logk` for a tracer while it traces, with no
  lock, so two threads tracing or calling one model can leave a dead tracer in it [M: a two-thread run on a stand-in
  pack]. Consumers use process pools. The contract is in the function's docstring.

## Superseded designs

- Sampled line-by-line opacity and the Mie cloud deck: wrong contrast below
  R = 700,000 ("Opacity: correlated-k on ExoMolOP"). Removed in 0.11.0, `db94d6e`. The deck computed Mie
  inside exojax on the sampled grid; the aerosol continuum of 0.36.0 is a different design, a band-mean table
  ("Aerosol").
- Interim HITRAN-built correlated-k mode (`opacity_mode="ckd"`, 0.6.0-0.7.x): right
  machinery (32 ppm rms vs R = 700,000), wrong line data. Removed in 0.8.0, `773837e`.
- Radius anchored at the 7 bar RT grid bottom: depth 26,754 vs 21,381 ppm on W39b.
  Replaced by `p_ref_bar`, `4446e6e` / `e2aacba`.
- `cold_seed` (baseline / eq) and the masks abundance map with `reanchor_atom_ini`: one
  cold start and one exact elemental map replaced them ("Cold start, abundance map,
  carbon repair"). Removed in 0.27.0, `5018e4d`, `d40211d`, `2807b9a`.
- A local copy of the runner's certificate terms in `ConvDiag`: replaced by
  `vulcan3.conv_normal` with an exact switch, `dfa2a0f`.
- `warm_dt`, an exit-dt step seed for warm solves: a wash (stage-2 steps 756 -> 750,
  977 -> 1316, 876 -> 653) [M]. Added `3d43367`, reverted exactly in `7e5ea47`.
- Band tiling of the correlated-k fold (`rt_band_tiles`): 2.5% of the per-lane gradient
  peak; the unrolled molecule loop held the memory. Added `faa580a`, removed in 0.25.0
  `fd88866` for `ckd.fold`'s scan; `integ_warm` went in the same commit.
- `converged_ymix`: no caller. Deleted `a5d2190`.
- `warm_cap` / `warm_count_max`, a step cap for the SMC sampler's mutation solves (it
  rode the carry's `count_max_dyn`): no caller after the SMC removal, both retrieval call
  sites passed `warm_cap=False`. Removed in `19fa8a9` with the unread `ConvDiag` fields
  (`count_since_new_min`, `budget_drift_max`, `budget_drift_atom`) and `atom_order`.
- One gravity in the emission optical depth: replaced by g(r), `c63815c`.
- Consumer-side e^(2 lnR0) eclipse prefactor at fixed g: replaced by lnR0 at fixed GM in
  the engine, `d26e9d3` (transmission) and `801f7e7` (emission).
- CO-only carbon repair: replaced by the (CO, CH4) group, `a6a1094`.
- Middle-axis argsort in `ckd.overlap`: replaced by the last-axis two-operand sort,
  `5e8d43a`.
- The `speed` branch (0.21.0-0.27.0, from `43e895d`): merged; `main` is the only line.
- The build-time warm-up solve (`baseline_conv_normal`, `skip_warmup`): a full solve at
  build whose column was never the returned seed and whose bit nothing gated on (every
  solve certifies itself). Removed in 0.29.0 (`1c68022`); the first real solve compiles
  the runner. `p_ref_emission_bar` as a profile key went in the same commit.
- The H- bound-free continuum (0.36.0-0.37.0): the `hminus` argument of the transmission functions, a free
  constant H- number fraction with the John (1988) cross section, transmission only. Dropped because the maintainer
  decided to remove it (the oracle scopes H- out). Last in `c1982c6`.

## Ideas not adopted

- Sodium and potassium below 1 um: `constants.check_band` refuses the band, so the omission is an error, never a wrong
  spectrum. It would need the ExoMolOP Na and K k-tables (Chubb et al. 2021), an H2-H2 CIA table past 10000 cm^-1, an
  abundance source (the C-H-N-O-S networks carry neither atom), a haze model and a petitRADTRANS reference with the
  alkalis. The size of the K line's red wing inside the current band is not measured.

## Approaches tried

- RT-stage sort alternatives on the GH200, against the adopted 25.3 ms per spectrum: an
  unrolled searchsorted (24.4 ms, bitwise), index gather (26.9-36.8 ms), compare_all (not
  bitwise), rt_chunk 8-64 (no gain), a CUDA fold prototype (8.2 ms for the fold) [M].
- `jit(overlap)`: 2-7%, below the 10% adoption bar. The last-axis sort layout reads ~10%
  on the CPU and was set aside on that reading; its GH200 gain (4.25x) adopted it.
- A checkpointed body for `ckd.fold`'s scan: 3.48 vs 4.56 GiB per lane but 14.4 vs 9.8 s
  per RT vjp. Take it only if GPU memory, not time, binds.
- Sharing the opacity tables across CPU lanes: the W39b tables are 1.4 GiB against
  ~17.4 GiB per gradient lane, so ~10%; production runs on the GPU.

- Sampled line-by-line below R = 700,000: wrong contrast, non-convergent with more points
  ("Opacity: correlated-k on ExoMolOP"); its keys (`nu_pts`, `broadening`,
  `dit_grid_resolution`, `mie_*`) raise. This does not cover the aerosol continuum ("Aerosol").
- exojax MODIT in closed form for the CS2 table: each chunk's lines carry wings across the
  whole chunk, so band means jumped up to 2.7x at chunk seams [M]. PreMODIT: its xsmatrix
  asked for 975 GB [M].
- HITRAN line data in any mode where ExoMolOP has a table; `broadening="h2he"` cannot fix H2O (no H2/He
  widths). CS2, which ExoMol lacks, is the one HITRAN-built table ("HITRAN-built CS2 table").
- Guessing ExoMolOP URLs: 404s; walk the page levels (the site also 403s a default urllib
  user agent).
- First sorted isotopologue or first `.h5` on a page: wrong products.
- Trusting header DOIs or `mol_mass`: placeholders and an inert mass.
- A network error printed as SKIP: SKIP means a page with no k-table link, nothing else.
- `ArtEmisPure.run_ckd` or `ibased`: they lose the interior source or flux at admitted
  depths ("Emission solver and gravity").
- exojax `gravity_profile` or constant g: biased depths ("Emission solver and gravity").
- Anchoring at the bottom layer centre: depth depends on `art_nlayer` (+1.02% at 20
  layers).
- A transit radius with emission gravity, or a single eclipse radius for the whole band
  ("Geometry and anchors").
- The `R_ref^2 + col2` gCMCRT decode: halves the amplitude, a fake 2.2x discrepancy.
- Dividing pRT flux by c: wrong by ~1e18.
- Separate `emission_flux` / `tau_bottom` calls: dtau built twice; `emission_flux_tau`
  builds it once.
- Skipping the dropped molecule instead of folding its zero: not guaranteed bitwise.
- Reading the sorted sums at the g nodes in `ckd.overlap`, kept once by decision because its sort-crossing jumps are
  <= 0.06 ppm at R = 100: the jumps were the small symptom. The same rule biases every multi-gas spectrum by up to tens
  of ppm ("Opacity: correlated-k on ExoMolOP"), and exo_k, the check it passed, shares it. Replaced in 0.42.0.
- The mean of k instead of ln k in each g bin: three times the emission error (same section).
- One mixed table for transmission with the bin mean: not exact, where the product of the gases is.
- Truncating the RT grid at the chemistry top: worse than the clamp it replaced
  ("Geometry and anchors").
- `art.change_temperature_range`: dead in both modes (exojax reads Tlow/Thigh only in its
  own T-P constructors).
- A `conftest.py` for the test preamble: reorders `vulcan_chem` ahead of the jax-free
  contract test.
- Comparing the ERS CO2 model-grid case without the bundle's exact inputs (T-P source,
  radius anchor, v30 grid): rms 155/199 vs 106/149, not reproducible; the inputs are not
  on daw.
- `np.trapezoid` on numpy 1.x or `np.trapz` on 2.x: use
  `getattr(np, "trapezoid", None) or np.trapz`.
- Photolysis cadence 1 as the engine default: the planner's closure tests fail
  ("Photolysis refresh cadence"). Reconsider only with both closures and the
  reference-accuracy gate satisfied.
- Comparing plain tangents at `dt_max` 1e11, on the same accept count or not: bit-level
  noise reaches O(1) ("Batched routes").
- Queue tests uncapped ("Batched routes"), or an uncapped tight reference: the
  40000-step one never certified (element-budget drift 13-55%).
- An exact accept-count check between the cold queue and the cold batch: each builds its
  own seed ("Batched routes"); start both from one column.
- Shrinking the photo-on gradient tests by nz, directions or thetas: still 362-406 s and
  15.9-18 GB, since compile is ~3/4 of it; split by route instead.
- A tangent-tail mode for `converged_y_jvp`: VULCAN3 rejected the tail; the derivative
  stays `run_jvp`.
