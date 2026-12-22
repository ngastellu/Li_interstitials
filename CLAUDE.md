# CLAUDE.md

Project goal: for a given **host solid-state electrolyte** (SSE for Li-ion batteries), build
supercells with **one neutral interstitial Li atom** (Li_i), relax them with **QuantumATK**
(LCAO, PseudoDojo pseudopotentials + basis, **HSE06**, spin-polarized), and compute their
**projected DOS**. The question to answer is where the **Li 2s states of the interstitial**
land relative to the host band edges (VBM/CBM, gap states, resonance in a band).

Each host material is a **host** (e.g. `LiPON` = SD-Li₂PO₂N, `LPO` = γ-Li₃PO₄), with its own
`results/<host>/` folder in every step. Use the same host labels as the sister project
`../ESW_scripts` (ESW of the same SSEs), so structures and settings can be traced between them.

The user is a condensed-matter postdoc. Assume fluency in DFT, hybrid functionals, point
defects and solid-state chemistry: skip tutorials on what a supercell or a PDOS is. Do explain
*QuantumATK/pymatgen-specific* conventions, since those are library quirks, not physics.

---

## Where the code lives and where it runs

- **This folder (macOS workstation) is where code is written and read.** Nothing
  QuantumATK-side runs here: `run` subcommands need `atkpython` + SLURM, and nothing here
  calls `sbatch`.
- **Production runs on the DRAC cluster Rorqual, in `~/scratch/Li_interstitials`.** The user
  copies the code there. The cluster copy is where `results/` and the job history live.
- **This folder is a git repo** (branch `master`, remote `origin` =
  `github.com/ngastellu/Li_interstitials`, since 2026-12-17). Commit or push only when the user
  asks; otherwise leave changes in the working tree. At the end of a session, list the files
  you changed (or point to `git status`/`git diff`) so the user knows what to sync to the
  cluster, whether by `git pull` there or by `rsync -a`/`scp -r` (the project uses no
  symlinks, so either copy works).
- **What git tracks: code, `references/`, `CLAUDE.md`, `RUN_LOG.md`, and the small input
  structures in `01_generate_structures/hosts/`.** Never commit anything under `*/results/`
  (calculation outputs, HDF5, SLURM logs): those live on the cluster only. Empty folders such
  as `results/` are not tracked; the scripts create what they write (`utils.write_json`
  makes parent folders).
- `RUN_LOG.md` is rewritten by `update_run_log.py` on the cluster, so the cluster copy is the
  current one. Don't edit it locally unless the user copied it back; a local edit and a
  cluster refresh will conflict.
- `results/` folders here are empty placeholders unless the user copies results back. Every
  number quoted from `results/` exists only on the cluster unless stated otherwise. Don't
  fabricate or recreate results locally: scripts that write into `results/` run on the cluster.

---

## Python environments

- **Rorqual, login node, anything importing pymatgen** (step 1 structure generation, any
  pymatgen analysis): the venv **`~/esw_env`** (`~/esw_env/bin/python <script>`; built for
  the ESW project from the Alliance wheelhouse, Python 3.11; package table in
  `../ESW_scripts/CLAUDE.md`). Step 1 needs `pymatgen-analysis-defects`, which that table
  does not list: **check `~/esw_env/bin/python -c "import pymatgen.analysis.defects"` before
  the first step-1 run**, and ask the user before installing anything into the venv (it is
  shared with the ESW project).
- **Rorqual, `prepare`/`submit`/`check` of the QuantumATK drivers and `update_run_log.py`**:
  plain `python3` or `~/esw_env/bin/python`, both fine, since those code paths and `utils.py`
  are standard-library only. Keep them that way.
- **Rorqual, `run` (compute nodes)**: `atkpython`, which ships its own interpreter. Never mix a
  venv/conda into it: the job script in `utils.SLURM_TEMPLATE` strips venvs from `PATH` and
  unsets `PYTHONPATH`/`PYTHONHOME`. An ATK driver must not import pymatgen; split such work
  into a login-node step.
- **macOS workstation**: `~/miniconda3/envs/ase` (Python 3.11.13, `pymatgen-analysis-defects`
  2026.10.24, verified 2026-12-17) for local testing of pymatgen code only. Shared with other
  projects, versions pinned against each other: ask before installing or upgrading anything.
  The system `python3` here is 3.9: keep stdlib code 3.9-compatible (no `match`, no `X | Y`
  annotations) so it can be tested locally.

---

## Folder layout and output rules

```
Li_interstitials/                          # on Rorqual: ~/scratch/Li_interstitials
├── CLAUDE.md, RUN_LOG.md, update_run_log.py
├── utils.py                               # shared plumbing, imported by every step's scripts
├── references/                            # level-of-theory JSONs (lcao_hse06, lcao_pbe)
├── 01_generate_structures/                # step 1: host relax, then interstitial supercells
│   ├── relax_host.py                      # 1a: HSE06 host relaxation (QuantumATK driver)
│   ├── generate_interstitials.py          # 1b: sites + 3x3x3 supercells (pymatgen)
│   ├── rank_interstitials.py              # ranks sites by volume (--volume-type)
│   ├── structures.py                      # step-1 structure I/O (lazy pymatgen)
│   ├── interstitial_volume.py             # geometric site descriptors (pymatgen)
│   ├── export_site_cell.py                # unit cell + one site, .extxyz for OVITO (local)
│   ├── hosts/<host>.{cif,extxyz}          # input host structures
│   └── results/<host>/                    # host_relax/ + the whole structure set
├── 02_kpoint_convergence/                 # step 2 (optional): HSE06 k-scan on a supercell
│   ├── kpoint_scan.py                     # driver: prepare|submit|check|run --defect NAME
│   └── results/<host>/                    # <name>[_admm]/k_<grid>/ points + kpoints.json
└── 03_relax_pdos/                         # steps 3+4 combined: relax, then PDOS, one job
    ├── relax_pdos.py                      # driver: prepare|submit|check|run --defect ...
    └── results/<host>/<defect>/           # one folder per defected structure (+ pristine/)
```

**Order of work** for a host (the step numbers are labels, not the order):

1. `01`, part a: HSE06 relaxation of the host bulk (positions + cell) → `host_relax/`, at the
   reference's default k-spacing.
2. `01`, part b: interstitial sites + 3×3×3 supercells built on the relaxed host.
3. `02` (optional): HSE06 k-point scan on one step-1b supercell (a Li_i cell) →
   `kpoints.json` (a k-spacing).
4. `03`: per defect (and `pristine/`), HSE06 relaxation then PDOS.

Without step 2, step 4 uses the reference's default k-spacing.

Steps 3 (relaxation) and 4 (PDOS) are **combined into one job** (see "Pipeline" for why that
costs no accuracy). If that ever has to be split, the PDOS step gets its own
`04_pdos/results/<host>/<defect>/` and reads `03_.../relaxed.hdf5`.

- **Put each script where it belongs**: in its step folder. Only `CLAUDE.md`, `RUN_LOG.md`,
  `update_run_log.py`, `utils.py` and `references/` live at the top level. `test_voronoi.py`
  at the top level is a pre-layout scratch test, not part of the pipeline.
- **Every output belongs to a host.** Every user-facing script takes `--host <label>` and
  writes only under `<step>/results/<host>/` (`utils.host_dir`). An explicit `--out` must lie
  inside that folder, or the script refuses (`utils.resolve_out`).
- **Step 1**: `results/<host>/` holds `host_relax/` (a QuantumATK calculation folder, rules
  below) and the structure set directly, with no per-defect sub-folders: the relaxed host +
  sha256, the pristine supercell, one structure file per interstitial (`Li_i_00`, `Li_i_01`,
  …, symmetry-inequivalent sites) and `generation.json`.
- **Step 2**: `results/<host>/<name>[_admm]/` holds the scan of one step-1b structure, one
  sub-folder per k-grid (`k_<n1>x<n2>x<n3>/`) plus `convergence.json`; the published
  `kpoints.json` sits in `results/<host>/`.
- **Step 3**: `results/<host>/<defect>/` per defected structure, named after the step-1 file
  (`Li_i_03`), plus `results/<host>/pristine/` (the reference for band alignment, see "Physics").
- **Each calculation folder holds all its outputs and its SLURM logs**: `#SBATCH
  --output/--error` point into it (`utils.write_jobfile` does this), never a shared `logs/`.
  Also save what reproduces the run: `plan.json` (level of theory, k-grid, resources), the
  input structure's path + sha256, the reference/convergence files' sha256, and the receipt
  (`submissions.json`, below).
- **Never overwrite a previous calculation's outputs** unless the user explicitly says so.
  Drivers refuse to start in a folder that already holds completed outputs
  (`utils.refuse_completed`). A rerun with different settings goes to a sibling folder with a
  suffix (`Li_i_03_admm`, `Li_i_03_kfine`). A new structure set for the same host (other
  generator settings) is a user decision: ask before creating it. Resuming the *same* run
  after a walltime kill is fine.
- Scratch/exploratory scripts and throwaway outputs go in the session scratchpad, not here.

---

## Shared code: `utils.py`

Anything used by more than one step goes in `utils.py` at the project root (user decision
2026-12-17). Step scripts import it with

```python
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root: utils.py
import utils
```

which works the same under `python3`, `~/esw_env` and `atkpython` (the job script calls the
driver by absolute path). Chosen over symlinks in each step folder because `scp -r`
dereferences symlinks, silently turning them into diverging copies on the cluster.

Rules: **standard library only at import** (it is imported by atkpython and by plain
`python3`); ATK helpers take the QuantumATK module `q` as an argument. A pymatgen helper used
by several steps goes in a separate `utils_pmg.py`, never in `utils.py`. What it holds:

- files and layout: `digest`, `read_json`, `write_json`, `host_dir`, `resolve_out`,
  `refuse_completed`;
- step-1b structure set (used by steps 2 and 3): `structure_set`, `step1_structure` (sha256
  check, Li_i index), `neighbours`, `level_mismatches` (vs the host-relax `plan.json`);
- structures (the dict `{species, cell_vectors_A, fractional_coordinates}` that plans freeze
  and summaries return): `read_extxyz` (last frame, needs `Lattice=`), `write_extxyz`,
  `frac_to_cart`/`cart_to_frac`, `lattice_parameters`, `min_image_distance`, `formula`;
- level of theory: `load_level(functional, admm)`, `add_level_arguments` (`--admm`);
- k-points: `k_grid` (Γ-centred, n_i = ceil(|b_i|/s), |b_i| with 2π), `kspacing(host, settings)`
  (the published `kpoints.json`, else the reference default);
- Slurm: `SLURM_TEMPLATE`, `write_jobfile`, `add_submit_arguments` (`--account`/`--sacct`,
  `--objective`, resources), `resources_from`, `submit` (sbatch + receipt), `check_objective`,
  `active_jobs`, `sacct_states`, `refresh_run_log`;
- QuantumATK side: `atk_object`, `attach_calculator` (LCAO, optional spin), `status_writer`.

Several of these are copied from `../ESW_scripts/qatk_calculations/` (`hull_phases.py`,
`qatk_bulk.py`), where they ran in production. The k rule reproduces the ESW grid (5×9×10 on
the SD-Li₂PO₂N CIF cell at 1/7 1/Å).

---

## Job receipts and `RUN_LOG.md`

`RUN_LOG.md` is the project's ledger of submitted jobs: **date, objective, folder/files,
status**. Keep it current.

- **Every `submit` goes through `utils.submit`**, which appends one entry to
  `submissions.json` (a JSON list) in the calculation folder: `job_id`, `submitted_utc`,
  `account`, `objective`, `submitted_by`, `plan_sha256`, `driver_sha256`,
  `resumes_trajectory`. `submitted_by` is `"claude"` when the shell has `CLAUDECODE=1` (set
  by Claude Code), else `"user"`. `--objective` (one sentence: *why* this job exists, e.g.
  "HSE06 relax + PDOS of Li_i_03 at the converged k-spacing") is **required when a Claude agent
  submits**. An array job is one entry with the array's job ID.
- **Step 1b** submits no job; its driver writes `results/<host>/generation.json` with
  `created_utc`, `objective`, `submitted_by`, `n_structures` and the generator settings.
- **Drivers call `utils.refresh_run_log()` once after their submissions.** Also run
  `python3 update_run_log.py` (on the cluster, where it can query `sacct`) when checking on
  jobs: it updates statuses and lists outputs written since its last run. Report job IDs to
  the user.
- `update_run_log.py` rewrites only the blocks between the `<!-- run-log:... -->` markers in
  `RUN_LOG.md`. It keeps any objective already in the table (fill in a missing one by hand,
  the next update keeps it). Anything outside the markers (e.g. "Notes") is never touched:
  put free-text context there (smoke tests, cancellations and why).
- A job found without a receipt (a `slurm-<id>.out` but no `submissions.json` entry) is
  logged as `unknown (no receipt)`: ask the user what it was and fill in the objective.

---

## Machine: Rorqual (DRAC / Calcul Québec), SLURM

- **Run every computationally intensive task on compute nodes via `sbatch`**: every DFT
  calculation (relax, SCF, PDOS, k-scan), and anything else longer than a few minutes or using
  more than one core. The login node is for editing, step 1b, `prepare`/`check`,
  `squeue`/`sacct`, `update_run_log.py` and light Python.
- **SLURM account**: `rrg-bevankir-ad` by default. Every submitting script takes
  `--account` (alias `--sacct`) to use another one.
- `module load StdEnv/2023 quantumatk/2026.03`; launch with
  `mpiexec -n $SLURM_NTASKS atkpython <driver>.py run --plan plan.json`. **Do not use `srun`**
  (the module warns against it). `OMP_NUM_THREADS`/`MKL_NUM_THREADS` = `$SLURM_CPUS_PER_TASK`.
- Rorqual CPU nodes have 192 cores (check `sinfo` for partitions and memory). `job.sh`
  supports multi-node jobs (`--nodes`), which the 3×3×3 HSE06 cells will need.
- Compute nodes have **no outbound internet**. There is no display: save figures to files,
  never call a blocking `show()`.
- **Don't submit, cancel, or resubmit jobs without telling the user.** Propose a campaign
  (number of jobs, resources, settings) before submitting it. Report job IDs when you do
  submit, and log them (above).

---

## Pipeline

### Driver-script pattern (as in `../ESW_scripts/qatk_calculations/`)

Each QuantumATK step is one self-contained Python driver, run on the login node:

```
python3 <driver>.py prepare --host H ... [--admm]                  # plan.json + job.sh
python3 <driver>.py submit  --host H ... --objective "..." [--account A]   # + sbatch, receipt
python3 <driver>.py check   --host H ...                           # sacct + status files
```

Only `run` imports QuantumATK, and only the generated `job.sh` calls it. Each run writes
`protocol.json`, `stage.status` (one line, starting `RUNNING:` / `COMPLETED:` / `FAILED:`),
`summary.json` (with `"completed": true`) on success and `failure.json` on error. Input files
are recorded by sha256. `update_run_log.py` relies on these names: keep them.

### Step 1: `01_generate_structures/`

**1a. Host relaxation: `relax_host.py prepare|submit|check|run --host H [--structure F]
[--admm]`** (QuantumATK, compute node) → `results/<host>/host_relax/` (`host_relax_admm/`
with `--admm`). HSE06 at the level of record (below), **positions + cell** (Bravais lattice
kept), spin-unpolarized (closed-shell host), k-grid from `utils.kspacing`. Input
`hosts/<host>.*`: `.extxyz` is read with the stdlib (plain `python3` is enough), `.cif` needs
pymatgen (`~/esw_env/bin/python relax_host.py ...`). The relaxed cell + fractional
coordinates go into `summary.json` (what step 1b reads) and `relaxed.extxyz`. Default
resources (1 node, 48×4 cores, 500G, 48 h) are a guess until a smoke test. User decision
2026-12-17: the supercells are built on the HSE06-relaxed host, so the pristine and defect
cells are at the HSE06 lattice.

**1b. Interstitial supercells: `~/esw_env/bin/python generate_interstitials.py --host H
--objective "..." [--dry-run] [generator flags]`** (pymatgen, login node), from
`host_relax/summary.json`. Refuses if the host's set already exists. `--dry-run` prints the
site table only.

- Sites from `pymatgen.analysis.defects.generators.VoronoiInterstitialGenerator`
  (`clustering_tol`, `min_dist`, `stol` recorded in `generation.json`); one representative per
  symmetry-inequivalent site, with its multiplicity.
- **Supercell: 3×3×3 of the host cell as relaxed** (`utils.SUPERCELL`; user decision
  2026-12-17), with the interstitial placed **in the central cell** (fractional coordinates
  (x + 1)/3 in each direction). Under periodic boundary conditions any image is equivalent;
  the central placement keeps the defect away from the cell boundary for visualization and
  for real-space analysis around it. All defects and `pristine` share the same supercell. The
  "host cell" is the cell of the input file, so a conventional cell gives a much bigger
  supercell than a primitive one; record the atom count and the minimum image distance.
- Per site, also record the descriptors from `interstitial_volume.py` (free-sphere radius,
  Voronoi volume, anion-cage volume, all on the unrelaxed host) and the shortest Li_i–host
  distances: useful to rank sites and to spot ones that will relax into another.
- Output: `host.extxyz`, `pristine.{extxyz,cif}`, `Li_i_NN.{extxyz,cif}`, `generation.json`
  (see receipts). The **Li_i is the last atom** (`interstitial_index` = number of host atoms)
  of each `.extxyz`, so atom i of a defect cell is atom i of `pristine`. Step 3 reads the
  `.extxyz` (stdlib). The `.cif` files are for viewing only: CifWriter groups atoms by
  element, so the order differs there.
- Sites closer than 1 Å to another site get a note: they will likely relax to the same
  minimum (SD-Li₂PO₂N has such a pair at ~0.7 Å with the default generator settings).

**Ranking: `~/esw_env/bin/python rank_interstitials.py (--host H | --structure F)
--volume-type {free_sphere,voronoi,cage}`**. With `--host`, it ranks the volumes stored in
`generation.json` (largest first) and writes `ranking_<type>.json`. With `--structure`, it
is a preview on any host file (e.g. before step 1a) and writes nothing. The three measures
disagree, by construction: `free_sphere` = room actually free given Shannon ionic radii (only
Li, P, O, N in `SHANNON_IV` so far: extend it for other chemistries); `voronoi` = plain
Voronoi cell (ignores ion sizes); `cage` = hull of the coordinating anions. `cage` is n/a for
many sites because CrystalNN also counts cations (Li, P) as neighbours, leaving fewer than 4
anions. The anions are picked from pymatgen's oxidation-state guess.

**Viewing a site: `python3 export_site_cell.py --host H --site Li_i_NN ...|all
[--set-dir DIR]`** (stdlib, run on the workstation on a copy of the step-1b set). Writes the
host unit cell + the site (last atom, integer column `interstitial`=1, cell origin shifted so
the site is at the centre unless `--no-center`) to
`~/Desktop/simulation_outputs/Li_interstitials/01_generate_structures/<host>/`: outside the
repo by user decision (2026-12-22), as are the OVITO renders. The docstring holds the OVITO
recipe for the Li_i Voronoi polyhedron (plain Voronoi, same as `voronoi_volume_A3`).

### Step 2 (optional): `02_kpoint_convergence/`, on a defect supercell at HSE06

**Driver: `kpoint_scan.py prepare|submit|check|run --host H --defect NAME [--admm]
[--kspacings S ...] [--allow-level-mismatch]`**, `check ... [--publish]`. User decision
2026-12-22 (replaces the 2026-12-17 plan of a PBE scan on the input host cell):

- **Cell: a step-1b supercell** (`Li_i_NN`, or `pristine`), unrelaxed, fixed geometry. It is
  the cell steps 3+4 run on: if the neutral Li_i electron delocalizes into the host CB, the
  defect cell has a partly filled band and needs a denser grid than the insulating host, which
  a host-cell scan cannot see.
- **Level: the one of step 3** (`lcao_hse06.json`, full exact exchange or `--admm`;
  spin-polarized with the initial spin on Li_i for a defect cell). Not PBE: PBE's stronger
  self-interaction bias toward delocalization could change the very state that sets the
  k-sensitivity. `prepare` refuses a structure set built on a host relaxed at another level,
  as `relax_pdos.py` does (the k-spacing excepted). `lcao_pbe.json` is no longer used by step 2.
- One job per grid, `results/<host>/<name>[_admm]/k_<grid>/`. Points are given as k-spacings;
  spacings giving the same grid on the cell are merged. Defaults 0.5, 0.25, 0.2, 1/7, 0.12 1/Å
  (LPO: 1×1×1 … 4×3×2): every point is a full hybrid SCF of the supercell, so denser points
  only once the coarse ones have given time and memory numbers. The Γ point alone
  (`--kspacings 0.5`) is the smoke test.
- Criteria vs the densest point (`CRITERIA` in the driver): total energy within 1 meV/atom
  (~0.9 eV total on 865 atoms, so weak here; ΔE_total is reported too) and HOMO/LUMO
  (absolute) and gap per spin channel within 0.02 eV. No forces are computed, and the moments
  are shown but not tested (user decision 2026-12-22). A point is converged when it and every
  denser point pass.
  `check` writes `convergence.json` once all points are done; it also shows the Li_i moment
  and its shell fraction (localized vs delocalized electron).
- `check --publish` writes the converged **k-spacing** (`kspacing_inv_A`, not a grid) to
  `results/<host>/kpoints.json` with `fixed_settings`; it refuses if the file exists (a
  published `kpoints.json` is not replaced without the user's go-ahead) or if only the
  reference passes. `utils.kspacing` checks basis/mesh/smearing against the level it is
  applied to, not exact exchange: an ADMM scan serves ADMM runs.
- **The host relaxation precedes the scan**, so it ran at the default spacing. A published
  spacing other than that makes `relax_pdos.py` report a k-spacing level mismatch
  (`--allow-level-mismatch`, recorded in `plan.json`). If the default spacing is itself
  converged in the scan, not publishing keeps every run of the host at one spacing.

### Steps 3+4: `03_relax_pdos/`, relax then PDOS in one job

**Driver: `relax_pdos.py prepare|submit|check|run --host H --defect (pristine|Li_i_NN ...|all)
[--admm] [--smoke] [--pdos-kspacing S] [--allow-level-mismatch]`** (plain `python3` for
prepare/submit/check). One folder + job per name: `results/<host>/<name>[_admm|_smoke]/`.
Input = the step-1b `.extxyz`, checked against the sha256 in `generation.json`. `prepare`
**refuses a structure set built on a host relaxed at another level** (functional, exact
exchange, basis, mesh, smearing, k-spacing, compared with the host-relax `plan.json`) unless
`--allow-level-mismatch` (recorded in `plan.json`): e.g. a set built on `host_relax_admm/`
needs `--admm`. `--smoke` = PBE, Γ only, SCF tol 1e-4, one LBFGS step, into `<name>_smoke/`,
to test the run path. Default resources (2 nodes, 48×8 cores, whole-node memory, 7 days) are
a guess until the pristine smoke test.

Outputs besides the standard ones: `relax_summary.json` (residual force, Li_i displacement and
final neighbours, max host displacement), `relaxed.{hdf5,extxyz}`, `pdos.{hdf5,json}`,
`eigenvalues.json` (KS levels per spin on the SCF grid within ±10 eV of E_F, HOMO/LUMO per
spin), `mulliken.json` (per-atom moments, Li_i moment, fraction of |moment| on Li_i + its
3 Å shell), `site_potentials.json` (electrostatic difference potential, V, at every nucleus,
for defect/pristine alignment: electron levels shift by −ΔV). Each stage-2 JSON is skipped
if present, so a resubmission redoes only what is missing.

API status (QuantumATK manual, checked 2026-12-20): `ProjectedDensityOfStates` takes a list of
`Projection(spin=, atoms=, l_quantum_numbers=)` (one row per projection in `evaluate()`; spin
via the projection, not a `ProjectionList`); `Eigenvalues.eigenvalues(spin=Spin.All)`;
`MullikenPopulation.atoms(spin=)`; `ElectrostaticDifferencePotential.evaluate(x, y, z,
spin=Spin.Sum)` in volts (= −V_Hartree/e); `OptimizeGeometry` restarts from
`trajectory_filename` by default (`RestartFromTrajectory`). **Not documented**: a non-SCF PDOS
k-grid for hybrids (the default PDOS grid is the SCF grid), and the `GaussianBroadening`
signature (manual page unreachable), so the PDOS uses the library's default spectrum method.

**Spin**: defect cells are **spin-polarized** (`HybridSGGA.HSE06`; neutral Li_i, odd electron
count), with an initial scaled spin on Li_i only. `pristine/` is spin-unpolarized: the host is
closed-shell, and a spin-polarized run started without a moment would converge to the same
state. **Cell**: fixed to the pristine supercell (`optimize_cell` overridden to false), i.e.
the dilute limit at the HSE06 host lattice.

One job per folder, two stages:

1. **Relaxation**: LBFGS, positions only, f_max 0.01 eV/Å. `relaxed.hdf5` is written and its
   forces checked *before* stage 2 starts. `trajectory.hdf5` lets a walltime-killed job resume.
2. **PDOS** on the relaxed configuration with the converged calculator:
   `ProjectedDensityOfStates`, projected onto the interstitial Li (angular momentum s; the
   PseudoDojo Li has 1s in the valence, but 1s sits ~45 eV deeper, so the 2s-derived weight is
   separable by energy), on all Li, and per element, for both spin channels. Saved as
   `pdos.hdf5` **and** exported to `pdos.json` (energies, projected DOS per spin, Fermi level,
   band edges, magnetic moment), since plain Python can't read ATK HDF5 objects.

`stage.status` distinguishes the stages: a job that dies during PDOS is resubmitted for the
PDOS stage only, from `relaxed.hdf5`.

Why combining costs no accuracy: the PDOS uses exactly the relaxed geometry and its converged
self-consistent state (no restart from file, no second HSE06 SCF). The PDOS k-grid can still
be denser than the relaxation grid, through the analysis object's own `kpoints` argument
(non-self-consistent on the converged density). **Verify before relying on it** that
QuantumATK 2026.03 supports a denser non-SCF k-grid for a hybrid LCAO calculation; otherwise
the PDOS runs on the SCF grid and `summary.json` says so. Broadening for the PDOS is an
analysis parameter, independent of the SCF smearing.

---

## Level of theory

Decided by the user (2026-12-17). Files in `references/`, same reference format as
`../ESW_scripts` (see its CLAUDE.md, "Levels of theory"), loaded by `utils.load_level`:

- **`lcao_hse06.json`, the level of record**: `LCAOCalculator`,
  `BasisGGAPseudoDojo.Medium`, `HybridGGA.HSE06` (`HybridSGGA.HSE06` when spin-polarized),
  **full exact exchange** (no ADMM), **100 K** Fermi-Dirac smearing, 400 Ry density mesh, SCF
  tol 1e-6, LBFGS, f_max 0.01 eV/Å, σ_max 0.05 GPa (host relax only), default k-spacing 1/7
  1/Å (≡ `KpointDensity` 7 Å). Taken from the ESW `reference_lcao_hse06_noadmm.json`.
  PseudoDojo is PBE-generated: the core stays PBE, the valence sees HSE06.
- **`--admm`** (flag of every DFT driver, `action='store_true'`): exact exchange through ADMM
  with `BasisGGAPseudoDojo.ADMM` instead. Off by default. An ADMM run is a different level of
  theory: it goes to a suffixed folder (`_admm`) and is never mixed with full-exchange runs of
  the same host.
- **`lcao_pbe.json`**: the same with `GGA.PBE`; was meant for step-2 k-scans, unused since the 2026-12-22 decision to scan at HSE06 (step 2).

**Every calculation of a host (host relax, pristine, all defects) must share identical
functional / basis / exact-exchange treatment / mesh cutoff / smearing and the same
k-spacing.** Otherwise PDOS alignments and relaxation energies can't be compared. Changing
any of them is a modelling choice to raise with the user, not something to tune silently.

### Decisions on record (2026-12-17)

Full exact exchange by default, ADMM via `--admm`; smearing 100 K; neutral Li_i,
spin-polarized; host pre-relaxed at HSE06; 3×3×3 supercell with the defect in the central
cell; k-point scan at PBE (replaced 2026-12-22: HSE06 on a defect supercell, step 2); pymatgen work in `~/esw_env`; account `rrg-bevankir-ad` unless
`--account`/`--sacct`.

### Cost warning: raise with the user before the first defect campaign

3×3×3 supercells at full-exchange HSE06 are very large: **649 atoms** for SD-Li₂PO₂N (24-atom
conventional cell) and **865** for γ-Li₃PO₄ (32 atoms). Relaxations take tens of LBFGS steps,
each a full hybrid SCF, spin-polarized. That may need several nodes and days per defect, or
not fit in memory at all. Before a campaign: smoke-test one SCF step on the pristine 3×3×3
cell (memory, time per SCF iteration), and compare with `--admm` on the same cell. Report the
numbers to the user. Options to put to them if it is out of reach: `--admm`, a smaller
supercell built from the primitive cell (12 atoms for SD-Li₂PO₂N), or PBE pre-relaxation
followed by HSE06 for the last steps and the PDOS.

---

## Physics: what is computed and how to report it

- **Band alignment.** Report Li_i-projected states relative to the **host VBM/CBM from the
  pristine supercell**, aligned between the defect and pristine cells by a reference far from
  the defect (e.g. a deep semicore state or the average electrostatic potential at a host atom
  far from Li_i), not by the two Fermi levels. The Fermi level of a defect cell sits wherever
  the defect's electron goes and says nothing about the alignment.
- **Localized vs. delocalized.** Neutral Li_i brings one electron. Check whether it sits in a
  localized state (Li 2s weight concentrated on Li_i and its neighbours, a flat in-gap level,
  moment ~1 μ_B on the site) or in the host CBM (weight and spin density spread over the cell,
  level at the CBM, supercell-size dependent). Don't report "Li 2s in the gap" without that
  check. HSE06 reduces, but does not remove, the self-interaction bias toward delocalization.
- **Report together**: the host gap (HSE06, pristine supercell) against the literature gap
  (flagged as approximate); the Li_i-2s peak or band position(s) relative to VBM and CBM, per
  spin channel; the total magnetic moment; the site (Li_i_NN with multiplicity); the SCF and
  PDOS k-grids; and whether the site relaxed into another one.
- **Caveats to state, not ignore**: HSE06 (α = 0.25) gaps are still typically below
  experiment for wide-gap oxides/phosphates; a PDOS is Mulliken-like (basis-set projection), so
  absolute weights are basis-dependent while peak positions are robust; crystalline hosts
  (e.g. SD-Li₂PO₂N) are proxies for amorphous films (LiPON); results are 0 K, static lattice;
  the neutral Li_i is one charge state (Li_i⁺, the mobile-ion state, would have an empty 2s).

---

## Code conventions

- Plain scripts, run directly. No package scaffolding or test framework. Drivers use the
  `prepare/submit/check/run` subcommands; don't add other CLI machinery unless asked.
- Shared code goes in `utils.py` (rules above). Reuse what works in
  `../ESW_scripts/qatk_calculations/` by copying it, saying which file it came from; never
  import across projects.
- Module-level flow, short comments that explain the *physics* of a step, not the syntax.
- Moving ATK structures/data to plain Python: export from `relaxed.hdf5`/`pdos.hdf5` inside
  the atkpython job (JSON, extxyz). Plain Python can't read the ATK HDF5 objects.

## Working style

- **Verify QuantumATK API signatures before writing code against them** (Reference Manual for
  2026.03): e.g. `optimizer_method` must be an *instance* such as `LBFGS()` (that killed an
  ESW job), and the `ProjectedDensityOfStates` / `ProjectionList` / `InitialSpin` /
  exact-exchange arguments change between releases. Same for pymatgen-analysis-defects.
- Smoke-test every new `run` path with cheap settings (small k, loose tolerances, PBE, a
  small cell) before a production submission, then delete those outputs and note the test in
  the "Notes" of `RUN_LOG.md`.
- When a number comes out, sanity-check it against the literature before presenting it, and
  flag the comparison as approximate.
- If a result depends on a modelling choice (supercell, k-grid, ADMM, host geometry), state
  the choice next to the number.
