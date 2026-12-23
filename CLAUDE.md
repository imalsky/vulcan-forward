# CLAUDE.md — vulcan-forward (vulcan-forward / vulcan_forward)

The shared forward engine: it solves vulcan3 chemistry for a parameter vector and turns the converged column into a
transmission or emission spectrum with ExoJAX correlated-k radiative transfer, differentiably. vulcan-retrieval and
jwst-transit-authority both build on it, in the chain `vulcan3 <- vulcan-forward <- {vulcan-retrieval,
jwst-transit-authority}`. A forward-model change usually belongs here, not in a consumer (notes "Library and data
contract").

Generic rules (code, docs, git, reviews, jobs) are in the maintainer's global rules, and the shared policy is in the
project-root `CLAUDE.md`. This file holds only what is unique to this repo.

## Maintainer rules

Layout, Figures, Branches, Behind main and Tests are in the project-root `CLAUDE.md`, under "Maintainer rules".

## Docs

Five root docs: `oracle.md` (the maintainer's goal for this repo and what success and failure are: read it before
planning work and compare a result with it before calling work done; never edit it unasked), `README.md` (the
maintainer's; never edit it unasked), `notes.md` (the results and the evidence behind
the rules below, by topic section, never a dated history), `todo.md` (open work: read it first; open or close items in
the same pass) and this file (directions only). Any other hand-written `.md` file goes in `docs/`. Name a notes section
by its heading. Record a rejected approach in notes "Approaches tried" in the same pass. Format: the `doc-upkeep` skill;
policy: the project-root `CLAUDE.md`.

## Setup and commands

- Install editable: as a root uv workspace member (`uv sync` in `VULCAN_Project/`) or standalone with `pip install
  --no-deps -e .`.
- Data: set `$VULCAN_FORWARD_DATA` (or call `paths.set_data_root`). Fetch k-tables once, offline: `python -m
  vulcan_forward.fetch_exomolop --molecules H2O,CO2,...`; build CS2's from HITRAN lines once, offline, after one
  ExoMolOP table is in place: `python -m vulcan_forward.fetch_hitran --molecules CS2 --workers <n>`. Build a
  condensate table once, offline: `python -m vulcan_forward.fetch_aerosol --species SiO2_alpha,... --ln-sigma <width>`.
- Use: pass one profile dict to `build_chem_model`, `build_rt_model` and `build_emis_model` (import order under Rules).
  The profile names the chemistry (`network`, `atom_list`, `vulcan_cfg_name`) and the column (`art_pbtm_bar`,
  `p_ref_bar`, the planet geometry): none has a default.
- Normal tier, inside the CPU cap:
  `JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1" OMP_NUM_THREADS=1 taskset -c <CPUs> uv run python -m pytest tests -q -n 6`
- Full tier: add `VULCAN_FORWARD_RUN_FULL=1` and `--dist worksteal`. It is long and memory-heavy (cost in notes "Test
  tiers and CI"): run it before a release or when the maintainer asks, and name it as owed after a change to the solve
  or its batched routes.
- Both tiers need single-threaded XLA as above: multi-threaded Eigen breaks the bitwise lane checks. Run them on the CPU
  (`tests/conftest.py` defaults `JAX_PLATFORMS=cpu`): on a GPU in use the suite runs out of memory.
- Lint and types: `uvx pre-commit run --all-files`; size limits: `python3 tools/check_size_limits.py`.
- CI (`.github/workflows/tests.yml`; its jobs: notes "Current state") installs vulcan3 from `imalsky/VULCAN3@main`:
  push VULCAN3 `main` first when a change here needs a newer vulcan3.
- Releases: the `vulcan-release` skill; the version is in `src/vulcan_forward/_version.py`.

## Rules

### Library and data contract

- A check that cannot run says so.
- Stay a library (`oracle.md` "A well-behaved library"). `exomolop`'s path helpers and `provenance()` import without
  jax or h5py. Each property has a test in `tests/test_contract.py`; keep them.
- Data root: `$VULCAN_FORWARD_DATA` or `paths.set_data_root`, resolved on use, never at import. `<root>/exomolop/` holds
  the k-tables and `provenance.json`; `<root>/opacity_cache` holds the CIA tables (`$VULCAN_FORWARD_OPACITY_CACHE`
  overrides it). Never fetch tables at run time (`oracle.md` "A well-behaved library").
- `constants.MOLECULES` carries only `vulcan` and `molmass`. What a table is comes from `exomolop.provenance()` (written
  by the fetcher), its header from `exomolop.table_info()`: provenance is recorded, never asked of the caller.
- The molecule table is injectable (`profile['molecule_table']`): never tell a consumer to edit a constant inside the
  engine.
- A case states its own settings (`oracle.md` "A well-behaved library"): `build_chem_model` needs `network`,
  `atom_list`, `vulcan_cfg_name`, `use_photo` and `yconv_cri`; `build_rt_model` needs `molecules`, `nu_min`, `nu_max`,
  `art_nlayer`, `rp_cm`, `gs_cgs`, `rstar_cm`, `p_ref_bar` and `art_pbtm_bar`. Never add a default planet, network or
  column. A fixed number is a named constant in
  `constants.py` with its unit and reason, under that file's four headings; a setting stated twice, or where it cannot
  act, is refused (notes "Import order, profile keys and refusals").
- A case's vulcan3 config file is complete: vulcan3 refuses a file that omits a key, so no planet, star or solver
  setting comes from another file. Never read a missing key from a default here either. With photochemistry on, keep
  the star refusal in `vulcan_chem`: `r_star` matches `rstar_cm` (notes "Import order, profile keys and refusals").
- Every builder calls `constants.check_profile_keys`, which refuses any key outside `constants.PROFILE_KEYS`. A new
  profile reader adds its key there; deleting a reader removes it. `cfg_overrides` keys pass
  `vulcan3.validate_overrides` before they apply (notes "Import order, profile keys and refusals").
- Import order is load-bearing: `vulcan_chem` sets jax x64, so it precedes any exojax import; keep its raise on a
  late arrival. The network is the caller's: `vulcan_chem.select_network` hands the profile's `network` and `atom_list`
  to vulcan3, which freezes both at its first import. Importing the engine selects nothing; keep the refusals of a
  disagreeing environment and of a second network in one process.
- `exojax` is pinned exactly in `pyproject.toml`. Moving it needs the RT and derivative tests plus a spectrum diff
  against the old version on fixed inputs (notes "RT validation and the exojax pin").

### Chemistry solve and derivatives

- `ChemParams` is the primitive, and every entry point also accepts its positional vector (layout: `docs/method.md`
  "Parameter vector"). Keep the vector path: consumers pass and differentiate that array. `_as_params` is the single
  normalization point; `_prep` reads fields by name.
- Every cold solve starts from vulcan3's in-graph equilibrium seed at the proposal's own T-P and column ratios. To start
  from the build's column, pass it as a continuation: `warm_y=chem.y0, lnZ_ref=0, c_o_ref=0` (`run_diag` takes the same
  arguments) (notes "Cold start, abundance map, carbon repair").
- `ConvDiag.conv_normal` is `vulcan3.conv_normal(final, cfg)`, ANDed with the tangent certificate on the jvp path. Never
  re-implement the runner's certificate terms here (notes "Convergence certificate"). A solve that returns no
  `ConvDiag` returns only a certified column (`_certified`); keep that, and keep `allow_uncertified` an explicit
  opt-out.
- Keep `_check_stellar_span`: a stellar spectrum shorter than the network's photolysis thresholds is refused at the
  build (notes "Opacity: correlated-k on ExoMolOP").
- Under an outer jit nothing can raise: a column frozen at `dt_min` comes back as `ConvDiag.termination_reason` 4, with
  `last_delta`, and a caller that jits a solve checks it (`vulcan3.raise_if_frozen`).
- A forward-mode derivative of the solve goes through `converged_y_jvp`, never `jax.jvp(converged_y)` (it stops when the
  column certifies and leaves a warm start's tangent unrelaxed) and never a step floor. Pass the direction in
  finite-difference-step units and divide `dy` by the step. Several directions go in as one stacked `(D, n_theta)`
  tangent (`dy` comes back `(D, nz, ni)`), never a `jax.vmap` of the call (notes "Convergence certificate").
- The batched primal is `converged_y_batch` or `converged_y_queue` (lanes refilled from a theta queue; `active=` masks
  padding jobs). Both agree with the solo solve at the convergence scale only, and the queue is not bitwise the batch:
  compare certificates (`conv_normal`) and the convergence scale, never bytes or accept counts. A plain `jax.jvp`
  through either is supported, but at the production `dt_max` its tangent has no stable value, so compare tangents only
  at the lower cap the queue test uses; a tangent-certified derivative stays on `converged_y_jvp` (notes "Batched
  routes").
- Set no photolysis refresh cadence in the engine: the config YAML decides, and a consumer overrides per column through
  `cfg_overrides` (notes "Photolysis refresh cadence").

### Geometry and anchors

- `rp_cm`/`gs_cgs` apply at `p_ref_bar` (required), not at the RT grid bottom. exojax's
  `radius_btm` is the bottom layer's lower boundary, so `_radius_at` carries an extra half-layer node: keep it, or the
  depth depends on `art_nlayer` (notes "Geometry and anchors").
- Emission anchors radius and gravity at the constant `constants.P_REF_EMISSION_BAR` (not a profile key);
  `emission_radius()` gives the consumer's prefactor radius. The eclipse prefactor is the tau = 2/3 radius per
  k-ordinate (`eclipse_flux_tau`); `eclipse_photosphere` gives a consumer each ordinate's photospheric pressure and
  flux term.
- lnR0 is a radius change at fixed GM in both observables: `transmission_depth_r` and every emission function take
  `lnR0` and re-anchor. A consumer passes it through and never multiplies a depth by e^(2 lnR0).
- Validate every anchor pressure against the grid span (`jnp.interp` clamps silently). A clamped chemistry top or bottom
  raises. The chemistry `P_t` follows `art_ptop_bar` (default `constants.ART_PTOP_BAR`) unless `cfg_overrides` sets
  `P_t`. `_check_cia_span` validates the CIA tables.

### Opacity and radiative transfer

- Opacity is correlated-k over the published ExoMolOP tables, the only path: there is no opacity-mode key, and the
  removed line-by-line and `mie_*` keys raise (notes "Opacity: correlated-k on ExoMolOP"). The one exception is CS2,
  which ExoMol lacks: `fetch_hitran` builds its table offline from HITRAN lines, in the same format and on the same
  grids (`docs/method.md` "HITRAN-built tables"). Add another species that way only with the maintainer's decision.
- The aerosol is a band-mean continuum from a table built offline, in transmission only (`docs/method.md` "Aerosol";
  notes "Aerosol"). `<root>/aerosol/` holds the tables. The case states the species and the size-distribution width
  (`aerosol`, `aerosol_ln_sigma`): never read the width from the table alone, never build a table at run time, and
  never clamp a radius to the table. A width above `constants.AEROSOL_LN_SIGMA_MAX` needs a wider size window
  first. Do not add a vertical cloud structure or a second table format without the
  maintainer's decision: the term is a nuisance opacity (`oracle.md`).
- exojax and exo_k are oracles only (`tests/test_ckd.py`, `tests/test_exomolop.py`); run exo_k in a throwaway venv,
  never the jax env.
- The fetcher takes the principal isotopologue, its natural-abundance file where one exists, on the engine's band grid
  only, and checks the `.part` grid before it replaces a table. Curated DOIs live in the fetcher record
  (`fetch_exomolop._DATASET_DOI`), never in header echoes.
- Quadrature nodes and weights come from the file. Keep the refusals in `load_tables`, `build_rt_model` (`art_pbtm_bar`
  deeper than the table's pressure ceiling, a band outside 1-15 um) and `_validated_layout`, and the temperature-window
  refusals in `_rt_opacity._column_ok` (an error when eager, a NaN spectrum under jit). Rayleigh is on unless the
  profile turns it off (notes "Opacity: correlated-k on ExoMolOP").
- A core absorber (`constants.CORE_MOLECULE_BANDS_UM`) is in the RT wherever the band overlaps its ranges: a missing
  `REQUIRED_MOLECULES` member is refused, the others warned about and echoed. No profile key leaves one out: a column
  without a required gas lists it at zero mixing ratio. Never make the engine fill that list in, and change a set or a
  range only with the table test and a measured reason (notes "Opacity: correlated-k on ExoMolOP").
- Transmission multiplies the gases' band-mean transmissions (`_rt_opacity._chord_depths`), which is exact: never mix
  k-tables for it. Emission mixes them in `ckd.overlap`, which averages over each g bin: never read the sorted sums at the
  nodes (`docs/method.md` "Mixtures"; notes "Approaches tried"). It is non-associative, so `_fold_wo` keeps the zero
  folded in the exact naive order.
- Emission runs `_run_emis_ckd_linsap`, never `ArtEmisPure.run_ckd`, and `ibased_linsap`, never `ibased`. The
  g-major/band-minor flatten and flux-side g-weighting are pinned (`tests/test_emission_solver.py`); the linsap source
  lives at the layer boundaries via `_boundary_temperature`, which refuses a boundary at or below 0 K (notes "Emission
  solver and gravity").
- Consumers check `tau_bottom` and refuse a see-through column; the fix is a deeper `art_pbtm_bar`, never a wider
  tolerance. `emission_flux_tau` builds dtau once for the flux and `tau_bottom`.
- Gravity is the inverse-square profile at layer midpoints in transmission (`_gravity_profile_invsq`, the engine's own
  copy; `tests/test_gravity_profile.py`) and in emission (`_g_layers`, from `_radius_at`).
- The RT is verified against petitRADTRANS, transmission and emission, both codes reading the same k-table file (the pRT
  version is pinned in `tests/test_e2e_fixtures.py`). Do not re-open "is our RT wrong" without new evidence.
  `tests/data/prt_ref_*.npz` and `tests/test_e2e_rt_reference.py` gate the RT physics; pRT is never a test dependency.
  Before comparing with external spectra, read the pRT flux-unit and gCMCRT-decode entries in notes "RT validation and
  the exojax pin".

### Changes and tests

- Bit-identical gate: a refactor claiming to be behavior-neutral runs the reference `oracle.md` "Neutral changes are
  exact" names, forcing a fresh solve, and compares `wl_um`, `depth`, `depth_wo`, `T` and `p_bar` at max|diff| = 0.
  jwst's e2e reference test is a tolerance band, not this gate. Deliberate physics changes carry new fixtures (notes
  "Library and data contract").
- A test that compiles a tangent runner or takes minutes goes in the full tier (`skipif` on `VULCAN_FORWARD_RUN_FULL`).
- Never `pytest.importorskip("exojax")` in a test module (it breaks the import-order contract for every later module):
  use `importlib.util.find_spec` and import `vulcan_chem` first. The repeated test-module preamble is deliberate: never
  move the `vulcan_chem` import into a conftest (it would reorder the contract test). Ruff's import sorting would reorder
  those preambles, so `tests/**` has a per-file ignore for `I`.
- jwst-transit-authority's `tests/unit/test_engine_api_contract.py` reads `vulcan_chem.py` and `exojax_rt.py` as text for
  the profile keys and the namespace fields: keep those in these two files.

## Where things live

- Module map: `docs/method.md` "Modules"; the methods, their sources and the glossary are in the same file.
- Architecture, API and settings: `docs/architecture.md`, `docs/api.md`, `docs/settings.md`.
- `tests/test_contract.py`: the library contract. `tests/test_e2e_rt_reference.py`: the pRT gate.
