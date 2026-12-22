"""Shared plumbing of the Li-interstitial drivers.

Standard library only at import, so the same module serves the plain python3 of the login
node (prepare/submit/check), ~/esw_env (pymatgen steps) and atkpython (run). The ATK-side
helpers take the QuantumATK module as an argument instead of importing it.

A step script reaches it with (robust to scp/rsync, unlike a symlink in every step folder):

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root: utils.py
    import utils

Several helpers are copied from ../ESW_scripts/qatk_calculations/hull_phases.py and
qatk_bulk.py (digest/read_json/write_json, the k-point rule, the Slurm template, the LCAO
calculator construction), trimmed to LCAO + PseudoDojo.
"""
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REFERENCES = ROOT/'references'
STEPS = {'structures': ROOT/'01_generate_structures',
         'kpoints': ROOT/'02_kpoint_convergence',
         'relax_pdos': ROOT/'03_relax_pdos'}
DEFAULT_ACCOUNT = 'rrg-bevankir-ad'
ATK_MODULES = 'StdEnv/2023 quantumatk/2026.03'
ADMM_BASIS = 'BasisGGAPseudoDojo.ADMM'   # ADMM exchange basis fitted for PseudoDojo Medium
SUPERCELL = (3, 3, 3)                    # user decision 2026-12-17; Li_i in the central cell

# --functional -> reference file. HSE06 is the level of theory; PBE only for k-point scans.
REFERENCE_FILES = {'HSE06': 'lcao_hse06.json', 'PBE': 'lcao_pbe.json'}
REFERENCE_KEYS = ('engine', 'basis_set', 'functional', 'density_mesh_cutoff_Ry',
                  'electronic_smearing_K', 'SCF_tolerance', 'SCF_max_steps',
                  'SCF_stop_on_nonconvergence', 'max_forces_eV_A', 'max_stress_GPa',
                  'max_optimizer_steps', 'optimizer', 'optimize_cell',
                  'constrain_bravais_lattice', 'target_stress_GPa', 'charge', 'kspacing_inv_A')
# QuantumATK exchange-correlation names: (spin-unpolarized, spin-polarized)
FUNCTIONALS = {'GGA.PBE': ('GGA.PBE', 'SGGA.PBE'),
               'HybridGGA.HSE06': ('HybridGGA.HSE06', 'HybridSGGA.HSE06')}
# Settings a published kpoints.json must share with the level it is applied to. The
# functional is deliberately not among them: the scan runs at PBE (CLAUDE.md, step 2).
KPOINT_INVARIANTS = ('engine', 'basis_set', 'density_mesh_cutoff_Ry', 'electronic_smearing_K')


# ---------------------------------------------------------------- files

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------- results layout

def host_dir(step, host):
    """<step>/results/<host>/ for a step key of STEPS."""
    if not host or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.+-]*', host):
        raise ValueError(f'--host {host!r}: use a plain folder name, e.g. LiPON.')
    return STEPS[step]/'results'/host


def resolve_out(path, base):
    """--out: a bare name is a folder of `base`; any path must lie inside `base`."""
    base = Path(base).resolve()
    path = Path(path)
    path = (base/path if len(path.parts) == 1 and not path.is_absolute() else path).resolve()
    if path != base and base not in path.parents:
        raise ValueError(f'{path} is outside {base}; this host\'s outputs go there.')
    return path


def refuse_completed(out):
    """Never overwrite a finished calculation (CLAUDE.md, output rules)."""
    summary = Path(out)/'summary.json'
    if summary.is_file() and read_json(summary).get('completed'):
        raise RuntimeError(f'{out} already holds a completed calculation; use a new folder.')


# ---------------------------------------------------------------- level of theory

def load_level(functional='HSE06', admm=False):
    """Settings of a reference file, with --admm applied. Returns the plan's level record."""
    if functional not in REFERENCE_FILES:
        raise ValueError(f'functional {functional!r}; known: {sorted(REFERENCE_FILES)}')
    path = REFERENCES/REFERENCE_FILES[functional]
    settings = read_json(path)
    settings.pop('provenance', None)
    missing = [k for k in REFERENCE_KEYS if k not in settings]
    unknown = sorted(set(settings) - set(REFERENCE_KEYS) - {'exact_exchange'})
    if missing or unknown:
        raise ValueError(f'{path}: missing {missing}, unknown {unknown}')
    hybrid = settings['functional'].startswith('Hybrid')
    if hybrid != ('exact_exchange' in settings):
        raise ValueError(f'{path}: exact_exchange is required for hybrids and only for them')
    if admm:
        if not hybrid:
            raise ValueError('--admm only applies to a hybrid functional')
        # Default is full exact exchange; ADMM only on request (user decision 2026-12-17)
        settings['exact_exchange'] = dict(use_admm=True, basis_set_admm=ADMM_BASIS)
    return dict(settings=settings, reference=str(path), reference_sha256=digest(path),
                admm=bool(admm))


def add_level_arguments(parser):
    parser.add_argument('--admm', action='store_true',
                        help=f'exact exchange via ADMM ({ADMM_BASIS}) instead of full exact '
                             'exchange (the default)')


# ---------------------------------------------------------------- k-points

def cross(u, v):
    return [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]]


def reciprocal_lengths(cell):
    """|b_i| in 1/Angstrom, 2pi included, for real-space row vectors a_i."""
    a1, a2, a3 = cell
    volume = sum(x*y for x, y in zip(a1, cross(a2, a3)))
    return [2*math.pi*math.sqrt(sum(x*x for x in cross(u, v)))/abs(volume)
            for u, v in ((a2, a3), (a3, a1), (a1, a2))]


def k_grid(cell, spacing):
    """Gamma-centred grid n_i = ceil(|b_i| / spacing) (== QuantumATK KpointDensity 1/spacing)."""
    return [max(1, math.ceil(b/spacing - 1e-6)) for b in reciprocal_lengths(cell)]


def kspacing(host, settings):
    """(spacing in 1/A, provenance dict): the host's published kpoints.json if any, else the
    reference default."""
    published = host_dir('kpoints', host)/'kpoints.json'
    if not published.is_file():
        return settings['kspacing_inv_A'], dict(source='reference default')
    data = read_json(published)
    fixed = data.get('fixed_settings', {})
    clash = [k for k in KPOINT_INVARIANTS if fixed.get(k) != settings[k]]
    if clash:
        raise ValueError(f'{published} was converged with different {clash}; rerun the scan '
                         'or ask the user.')
    return data['kspacing_inv_A'], dict(source=str(published), sha256=digest(published),
                                        scan_functional=fixed.get('functional'))


# ---------------------------------------------------------------- structures (stdlib)
# A structure travels between steps as a dict {species, cell_vectors_A (rows),
# fractional_coordinates}: what plan.json freezes and what summary.json returns. On disk it
# is an extended XYZ file (Lattice= header, Cartesian positions), readable without pymatgen.

def inverse3(m):
    a, b, c = m
    det = sum(x*y for x, y in zip(a, cross(b, c)))
    if abs(det) < 1e-12:
        raise ValueError('singular cell')
    # rows of the inverse transpose are the cofactor rows; transpose back
    cof = [cross(b, c), cross(c, a), cross(a, b)]
    return [[cof[j][i]/det for j in range(3)] for i in range(3)]


def frac_to_cart(frac, cell):
    return [[sum(f[k]*cell[k][i] for k in range(3)) for i in range(3)] for f in frac]


def cart_to_frac(cart, cell):
    inv = inverse3(cell)
    return [[sum(r[k]*inv[k][i] for k in range(3)) for i in range(3)] for r in cart]


def lattice_parameters(cell):
    lengths = [math.sqrt(sum(x*x for x in row)) for row in cell]
    angles = [math.degrees(math.acos(sum(x*y for x, y in zip(cell[i], cell[j]))
                                     / (lengths[i]*lengths[j])))
              for i, j in ((1, 2), (0, 2), (0, 1))]
    volume = abs(sum(x*y for x, y in zip(cell[0], cross(cell[1], cell[2]))))
    return dict(a=lengths[0], b=lengths[1], c=lengths[2], alpha=angles[0], beta=angles[1],
                gamma=angles[2], volume_A3=volume)


def min_image_distance(cell):
    """Shortest non-zero lattice vector (A): distance between a defect and its nearest image.
    Searched over -2..2 combinations, exact for any reasonably reduced cell."""
    r = range(-2, 3)
    return min(math.sqrt(sum(sum(n[k]*cell[k][i] for k in range(3))**2 for i in range(3)))
               for n in ((i, j, k) for i in r for j in r for k in r) if any(n))


def formula(species):
    """Reduced formula in order of first appearance, plus the number of formula units."""
    counts = {}
    for sym in species:
        counts[sym] = counts.get(sym, 0)+1
    units = 0
    for n in counts.values():
        units = math.gcd(units, n)
    return ''.join(el+(str(n//units) if n//units > 1 else '') for el, n in counts.items()), units


def read_extxyz(path):
    """Last frame of an extended XYZ file with a Lattice= header, as a structure dict."""
    lines = Path(path).read_text().splitlines()
    frames, i = [], 0
    while i < len(lines) and lines[i].strip():
        n = int(lines[i].split()[0])
        frames.append((lines[i+1], lines[i+2:i+2+n]))
        i += n+2
    if not frames:
        raise ValueError(f'{path}: no XYZ frame found')
    header, atoms = frames[-1]
    lattice = re.search(r'Lattice="([^"]+)"', header)
    if not lattice:
        raise ValueError(f'{path}: no Lattice="..." in the comment line; a plain XYZ has no cell')
    values = [float(x) for x in lattice.group(1).split()]
    cell = [values[0:3], values[3:6], values[6:9]]
    # Columns from Properties=name:type:ncols:... (default species:S:1:pos:R:3)
    props = re.search(r'Properties=(\S+)', header)
    fields = (props.group(1) if props else 'species:S:1:pos:R:3').split(':')
    columns, start = {}, 0
    for name, _, width in zip(fields[0::3], fields[1::3], fields[2::3]):
        columns[name] = (start, start+int(width))
        start += int(width)
    if 'species' not in columns or 'pos' not in columns:
        raise ValueError(f'{path}: Properties lacks species or pos')
    species, cart = [], []
    for line in atoms:
        parts = line.split()
        species.append(parts[columns['species'][0]])
        cart.append([float(x) for x in parts[slice(*columns['pos'])]])
    return dict(species=species, cell_vectors_A=cell,
                fractional_coordinates=cart_to_frac(cart, cell))


def neighbours(structure, index, cutoff):
    """[(atom, distance in A)] within `cutoff` of atom `index` (minimum image), nearest first.
    (Moved from 03_relax_pdos/relax_pdos.py when step 2 started using it.)"""
    cell, frac = structure['cell_vectors_A'], structure['fractional_coordinates']
    found = []
    for j, f in enumerate(frac):
        if j == index:
            continue
        d = [(a - b) - round(a - b) for a, b in zip(f, frac[index])]
        best = min(math.sqrt(sum(x*x for x in v)) for v in frac_to_cart(
            [[d[0]+i, d[1]+k, d[2]+l] for i in (-1, 0, 1) for k in (-1, 0, 1)
             for l in (-1, 0, 1)], cell))
        if best <= cutoff:
            found.append((j, best))
    return sorted(found, key=lambda x: x[1])


# ---------------------------------------------------------------- step-1b structure set

def structure_set(host):
    """(folder, generation.json) of the host's step-1b structure set."""
    sdir = host_dir('structures', host)
    path = sdir/'generation.json'
    if not path.is_file():
        raise SystemExit(f'{path.relative_to(ROOT)} is missing: run step 1b first.')
    return sdir, read_json(path)


def step1_structure(sdir, gen, name):
    """One structure of the set ('pristine' or 'Li_i_NN'), checked against its sha256.
    Returns (structure dict, generation record, Li_i index or None, source path)."""
    if name == 'pristine':
        record, li_index = gen['pristine'], None
    else:
        known = ['pristine'] + [s['name'] for s in gen['structures']]
        if name not in known:
            raise SystemExit(f'Unknown structure {name!r}; generation.json has {known}.')
        record = next(s for s in gen['structures'] if s['name'] == name)
        li_index = record['interstitial_index']
    source = sdir/record['file']
    if digest(source) != record['sha256']:
        raise SystemExit(f'{source.relative_to(ROOT)} does not match the sha256 in '
                         'generation.json; the structure set was modified.')
    structure = read_extxyz(source)
    species = structure['species']
    if li_index is not None and (li_index != len(species)-1 or species[li_index] != 'Li'):
        raise SystemExit(f'{source.name}: atom {li_index} is not the last atom / not Li.')
    return structure, record, li_index, source


# Level fields that must match between the host relaxation and a run on its structure set
LEVEL_KEYS = ('functional', 'basis_set', 'density_mesh_cutoff_Ry', 'electronic_smearing_K',
              'exact_exchange')


def level_mismatches(gen, settings, spacing):
    """Differences between the host relaxation behind the structure set and this level."""
    host = gen['host_structure']
    plan_path = ROOT/host['relax_folder']/'plan.json'
    if plan_path.is_file():
        host_plan = read_json(plan_path)
        theirs = dict(host_plan['settings'], kspacing=host_plan['kspacing_inv_A'])
    else:
        print(f'WARNING: {plan_path.relative_to(ROOT)} not found; comparing the functional '
              'and exact exchange recorded in generation.json only.')
        theirs = dict(functional=host['functional'], exact_exchange=host['exact_exchange'])
    ours = dict(settings, kspacing=spacing)
    diff = {}
    for k in LEVEL_KEYS + ('kspacing',):
        if k not in theirs:
            continue
        same = (math.isclose(theirs[k], ours[k], rel_tol=1e-9) if k == 'kspacing'
                else theirs[k] == ours[k])
        if not same:
            diff[k] = dict(host_relax=theirs[k], this_run=ours[k])
    return diff


def write_extxyz(path, structure, info=None):
    """Structure dict -> extended XYZ; `info` adds key=value pairs to the comment line."""
    cell = structure['cell_vectors_A']
    cart = frac_to_cart(structure['fractional_coordinates'], cell)
    extra = ''.join(f' {k}="{v}"' if isinstance(v, str) else f' {k}={v}'
                    for k, v in (info or {}).items())
    lines = [str(len(cart)),
             'Lattice="'+' '.join(f'{x:.10f}' for row in cell for x in row)+'" '
             'Properties=species:S:1:pos:R:3 pbc="T T T"'+extra]
    lines += [f'{sym:2s} {x:16.10f} {y:16.10f} {z:16.10f}'
              for sym, (x, y, z) in zip(structure['species'], cart)]
    Path(path).write_text('\n'.join(lines)+'\n')


# ---------------------------------------------------------------- Slurm

SLURM_TEMPLATE = '''#!/bin/bash
#SBATCH --job-name=@JOBNAME@
#SBATCH --nodes=@NODES@
#SBATCH --ntasks=@NTASKS@
#SBATCH --cpus-per-task=@CPUS@
#SBATCH --mem=@MEM@
#SBATCH --time=@TIME@
#SBATCH --output=@CDIR@/slurm-%j.out
#SBATCH --error=@CDIR@/slurm-%j.err
set -euo pipefail
CDIR=@CDIR@
on_exit() {
    rc=$?
    if [ "$rc" -eq 0 ]; then
        printf 'COMPLETED: launcher; job %s\\n' "$SLURM_JOB_ID" > "$CDIR/pipeline.status"
    else
        printf 'FAILED: launcher exit %s; job %s\\n' "$rc" "$SLURM_JOB_ID" > "$CDIR/pipeline.status"
    fi
}
trap on_exit EXIT
# atkpython ships its own interpreter; an active conda/venv on PATH shadows it.
if declare -F deactivate >/dev/null; then deactivate; fi
for SSE_PREFIX in "${VIRTUAL_ENV:-}" "${CONDA_PREFIX:-}"; do
    if [ -n "$SSE_PREFIX" ]; then
        IFS=: read -r -a SSE_PATH_PARTS <<< "$PATH"
        SSE_CLEAN_PATH=""
        for SSE_PART in "${SSE_PATH_PARTS[@]}"; do
            if [ "$SSE_PART" != "$SSE_PREFIX/bin" ]; then
                SSE_CLEAN_PATH="${SSE_CLEAN_PATH:+$SSE_CLEAN_PATH:}$SSE_PART"
            fi
        done
        export PATH="$SSE_CLEAN_PATH"
    fi
done
unset VIRTUAL_ENV CONDA_PREFIX CONDA_DEFAULT_ENV PYTHONPATH PYTHONHOME PYTHONUSERBASE
export PYTHONNOUSERSITE=1
module purge
module load @MODULES@
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
printf 'RUNNING: launcher; job %s\\n' "$SLURM_JOB_ID" > "$CDIR/pipeline.status"
mpiexec -n "$SLURM_NTASKS" atkpython @SCRIPT@ run --plan "$CDIR/plan.json"
'''


def write_jobfile(out, script, job_name, resources):
    """job.sh in `out`, running `script` (a driver path) on out/plan.json under atkpython."""
    r = resources
    text = (SLURM_TEMPLATE.replace('@JOBNAME@', job_name[:40])
            .replace('@NODES@', str(r.get('nodes', 1))).replace('@NTASKS@', str(r['ntasks']))
            .replace('@CPUS@', str(r['cpus_per_task'])).replace('@MEM@', r['mem'])
            .replace('@TIME@', r['time']).replace('@MODULES@', ATK_MODULES)
            .replace('@CDIR@', shlex.quote(str(Path(out).resolve())))
            .replace('@SCRIPT@', shlex.quote(str(Path(script).resolve()))))
    (Path(out)/'job.sh').write_text(text)


def add_submit_arguments(parser):
    """Flags of every subcommand that submits compute-node work."""
    parser.add_argument('--account', '--sacct', dest='account', default=DEFAULT_ACCOUNT,
                        help=f'Slurm account (default {DEFAULT_ACCOUNT})')
    parser.add_argument('--objective', help='one sentence: why this job exists (RUN_LOG.md)')
    parser.add_argument('--nodes', type=int)
    parser.add_argument('--ntasks', type=int)
    parser.add_argument('--cpus-per-task', type=int)
    parser.add_argument('--mem')
    parser.add_argument('--time')


def resources_from(args, defaults):
    """`defaults` (a driver's size-based estimate) overridden by any resource flag given."""
    flags = dict(nodes=args.nodes, ntasks=args.ntasks, cpus_per_task=args.cpus_per_task,
                 mem=args.mem, time=args.time)
    return dict(defaults, **{k: v for k, v in flags.items() if v is not None})


def submitted_by():
    """'claude' inside a Claude Code session (it sets CLAUDECODE=1 in its shells), else 'user'."""
    return 'claude' if os.environ.get('CLAUDECODE') == '1' else 'user'


def check_objective(objective):
    """The submitter; --objective is required from a Claude agent (CLAUDE.md, receipts)."""
    by = submitted_by()
    if not (objective or '').strip():
        if by == 'claude':
            raise ValueError('--objective is required when a Claude agent runs this.')
        print('WARNING: no --objective; fill it in RUN_LOG.md.')
    return by


def active_jobs(job_ids):
    """Job IDs still in the queue (pending or running)."""
    if not job_ids or not shutil.which('squeue'):
        return set()
    result = subprocess.run(['squeue', '-h', '-o', '%i', '-j', ','.join(job_ids)],
                            text=True, capture_output=True)
    # array tasks print as 123_4: reduce to the array's ID
    return {j.split('_')[0] for j in result.stdout.split()}


def sacct_states(job_ids):
    """{job id: [state of each allocation/array task]}, or None when sacct is unavailable."""
    if not job_ids or not shutil.which('sacct'):
        return None
    result = subprocess.run(['sacct', '-X', '-n', '-P', '-j', ','.join(sorted(job_ids)),
                             '--format=JobID,State'], text=True, capture_output=True)
    if result.returncode:
        print('WARNING: sacct failed: '+result.stderr.strip())
        return None
    states = defaultdict(list)
    for line in result.stdout.splitlines():
        if '|' in line:
            job, state = line.split('|', 1)
            # array tasks come back as 123_4 or 123_[5-9]; 'CANCELLED by 42' -> CANCELLED
            states[job.split('_')[0].split('.')[0]].append(state.split()[0] if state else '')
    return states


def submit(out, account, objective, driver, extra_sbatch=()):
    """sbatch out/job.sh and append the receipt to out/submissions.json (CLAUDE.md, "Job
    receipts"). Returns the job ID."""
    out = Path(out).resolve()
    by = check_objective(objective)
    receipts = out/'submissions.json'
    history = read_json(receipts) if receipts.is_file() else []
    queued = active_jobs([j['job_id'] for j in history])
    if queued:
        raise RuntimeError(f'Job {",".join(sorted(queued))} is still queued for {out}.')
    result = subprocess.run(['sbatch', '--parsable', '--account='+account, '--chdir='+str(out),
                             *extra_sbatch, str(out/'job.sh')],
                            cwd=out, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError('sbatch rejected this job:\n'+result.stderr.strip())
    job = result.stdout.strip().split(';')[0]
    if not job.isdigit():
        raise RuntimeError('Unexpected sbatch response; inspect the queue first: '+result.stdout)
    history.append(dict(job_id=job, submitted_utc=utc_now(), account=account,
                        objective=(objective or '').strip(), submitted_by=by,
                        plan_sha256=digest(out/'plan.json'), driver_sha256=digest(driver),
                        resumes_trajectory=(out/'trajectory.hdf5').exists()))
    write_json(receipts, history)
    print(f'Submitted job {job} (account {account}) for {out.relative_to(ROOT)}.')
    return job


def refresh_run_log():
    """Run update_run_log.py once, after a driver's submissions."""
    sys.stdout.flush()   # keep the driver's own output ahead of the child's
    subprocess.run([sys.executable, str(ROOT/'update_run_log.py')], check=False)


# ---------------------------------------------------------------- QuantumATK side (q = QuantumATK)

def atk_object(q, dotted):
    """'HybridGGA.HSE06' -> q.HybridGGA.HSE06."""
    obj = q
    for part in dotted.split('.'):
        obj = getattr(obj, part)
    return obj


def attach_calculator(q, configuration, settings, grid, spin=False, initial_scaled_spins=None):
    """LCAO calculator of a level of theory on `configuration` (spin-polarized with the given
    per-atom initial scaled spins if `spin`)."""
    s = settings
    xc = atk_object(q, FUNCTIONALS[s['functional']][1 if spin else 0])
    accuracy = dict(density_mesh_cutoff=s['density_mesh_cutoff_Ry']*q.Rydberg,
                    k_point_sampling=q.MonkhorstPackGrid(*grid, shift_to_gamma=True),
                    occupation_method=q.FermiDirac(s['electronic_smearing_K']*q.Kelvin))
    xx = s.get('exact_exchange')
    if xx:
        accuracy['exact_exchange_parameters'] = (
            q.ExactExchangeParameters(use_admm=True,
                                      basis_set_admm=atk_object(q, xx['basis_set_admm']))
            if xx['use_admm'] else q.ExactExchangeParameters(use_admm=False))
    scf = dict(tolerance=s['SCF_tolerance'], max_steps=s['SCF_max_steps'])
    if s['SCF_stop_on_nonconvergence']:
        scf['non_convergence_behavior'] = q.StopCalculation()
    calculator = q.LCAOCalculator(
        basis_set=atk_object(q, s['basis_set']), exchange_correlation=xc,
        charge=float(s['charge']),
        numerical_accuracy_parameters=q.NumericalAccuracyParameters(**accuracy),
        iteration_control_parameters=q.IterationControlParameters(**scf))
    if spin:
        configuration.setCalculator(
            calculator, initial_spin=q.InitialSpin(scaled_spins=initial_scaled_spins))
    else:
        configuration.setCalculator(calculator)
    return calculator


def status_writer(q, out):
    """status(message): one line in out/stage.status (master rank only) and on stdout."""
    def status(message):
        if q.isMainProcess():
            (Path(out)/'stage.status').write_text(message+'\n')
        print(message, flush=True)
    return status
