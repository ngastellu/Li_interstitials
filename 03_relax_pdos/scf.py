"""Single-point SCF (no relaxation, no PDOS) of step-3 structures, with per-rank memory logging.

    python3 scf.py prepare --host LPO --defect Li_i_05 [... | all] [--admm] [--tag T] [resources]
    python3 scf.py submit  --host LPO --defect ... --objective "..." [--account A] [...]
    python3 scf.py check   --host LPO [--defect ...] [--admm]
    (job.sh) atkpython scf.py run --plan .../plan.json

Purpose: measure what one HSE06 SCF of a 3x3x3 supercell costs (memory per MPI rank and per
node, wall time) before committing to relax_pdos.py runs, and get the starting point's energy,
forces, band edges and Li_i moment on the way. Same structures, level of theory, k-grid and
spin setup as relax_pdos.py (its helpers are imported, not copied), on the *unrelaxed* step-1b
geometry. One folder per name: 03_relax_pdos/results/<host>/<name>[_admm]_scf[_<tag>]/, a
sibling of the relax_pdos folder, never inside it. --tag gives a second run of the same
structure its own folder (e.g. the same SCF at other resources, to separate per-rank memory
that is copied on every rank from memory split across ranks).

Stages of `run` (stage.status):
1. SCF via TotalEnergy -> scf.hdf5 (configuration + converged calculator). A resubmitted job
   loads scf.hdf5 instead of redoing the SCF.
2. forces.json (|F| per atom, max), eigenvalues.json (HOMO/LUMO per spin on the SCF grid),
   mulliken.json (moments; Li_i and its shell), each skipped if present; then summary.json.

Memory: every MPI rank runs a background thread that rewrites memory/rank_<NNNN>.json every
MEMORY_INTERVAL_S with its current (VmRSS) and peak (VmHWM) resident memory from /proc, the
host name and the time. The files survive an OOM kill (last sample before it). `check` sums
them per node. Caveat: the thread needs the Python GIL; if QuantumATK holds it during a long
native call, samples are missed during that call, so the last sample before a kill can
under-report. VmHWM is exact whenever a sample is taken. Rank = PMI_RANK (Intel MPI, used by
the QuantumATK mpiexec), else OMPI_COMM_WORLD_RANK, else the PID.
"""
import argparse
import os
import re
import resource
import socket
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root: utils.py
sys.path.insert(0, str(Path(__file__).resolve().parent))       # this folder: relax_pdos.py
import utils  # noqa: E402
import relax_pdos as rp  # noqa: E402   step-3 helpers: structure set, level check, neighbours

DRIVER = Path(__file__).resolve()
HELPERS = Path(rp.__file__).resolve()
IDENTITY_KEYS = ('task', 'host', 'name', 'settings', 'k_grid', 'structure', 'source_sha256',
                 'reference_sha256', 'spin_polarized', 'initial_scaled_spins')
EIGENVALUE_WINDOW_EV = 10.0
MEMORY_INTERVAL_S = 60
# 8 ranks x 24 threads per node, whole node (~750 GB): fewer copies of the per-rank data than
# 32-48 ranks per node (Li_i_05_admm, 32 ranks on one node, was OOM-killed at 500G during the
# first exchange-matrix build, job 29938706). A guess: replace with this script's numbers.
DEFAULT_RESOURCES = dict(nodes=2, ntasks=16, cpus_per_task=24, mem='0', time='24:00:00')


def folder_name(name, admm, tag=None):
    """<name>[_admm]_scf[_<tag>]: a tag separates runs of one structure at other resources."""
    if tag is not None and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.+-]*', tag):
        raise SystemExit(f'--tag {tag!r}: letters, digits, . + - only (no _ or /).')
    return name + ('_admm' if admm else '') + '_scf' + (f'_{tag}' if tag else '')


def prepare_one(args, name, sdir, gen):
    level = utils.load_level('HSE06', args.admm)
    settings = dict(level['settings'], optimize_cell=False)   # as relax_pdos: supercell fixed

    if name == 'pristine':
        record, li_index = gen['pristine'], None
    else:
        record = next(s for s in gen['structures'] if s['name'] == name)
        li_index = record['interstitial_index']
    source = sdir/record['file']
    if utils.digest(source) != record['sha256']:
        raise SystemExit(f'{source.relative_to(utils.ROOT)} does not match the sha256 in '
                         'generation.json; the structure set was modified.')
    structure = utils.read_extxyz(source)
    species, cell = structure['species'], structure['cell_vectors_A']
    if li_index is not None and (li_index != len(species)-1 or species[li_index] != 'Li'):
        raise SystemExit(f'{source.name}: atom {li_index} is not the last atom / not Li.')

    spacing, kpoint_source = utils.kspacing(args.host, settings)
    grid = utils.k_grid(cell, spacing)
    mismatch = rp.level_mismatches(gen, settings, spacing)
    if mismatch and not args.allow_level_mismatch:
        raise SystemExit(
            f'The structure set was built on {gen["host_structure"]["relax_folder"]}, at another '
            f'level than this run: {mismatch}. Use the matching flags (e.g. --admm), or '
            '--allow-level-mismatch if this is intended.')

    shell = [] if li_index is None else rp.neighbours(structure, li_index, rp.NEIGHBOUR_SHELL_A)
    spin = li_index is not None
    out = utils.host_dir('relax_pdos', args.host)/folder_name(name, args.admm, args.tag)
    utils.refuse_completed(out)
    old = utils.read_json(out/'plan.json') if (out/'plan.json').is_file() else None
    formula, units = utils.formula(species)
    plan = dict(
        task='scf', host=args.host, name=name, tag=args.tag, settings=settings, admm=level['admm'],
        reference=level['reference'], reference_sha256=level['reference_sha256'],
        level_mismatches=mismatch, k_grid=grid, kspacing_inv_A=spacing,
        kpoint_source=kpoint_source,
        kspacing_rule='n_i = ceil(|b_i| / spacing), |b_i| with 2pi, Gamma-centred (utils.k_grid)',
        spin_polarized=spin,
        initial_scaled_spins=[0.0]*(len(species)-1)+[1.0] if spin else None,
        interstitial_index=li_index,
        li_shell=[dict(atom=j, species=species[j], distance_A=round(d, 4)) for j, d in shell],
        eigenvalue_window_eV=EIGENVALUE_WINDOW_EV, memory_interval_s=MEMORY_INTERVAL_S,
        source=str(source), source_sha256=record['sha256'],
        generation_sha256=utils.digest(sdir/'generation.json'),
        host_structure=gen['host_structure'], site=None if li_index is None else record,
        formula=formula, formula_units=units, n_atoms=len(species), structure=structure,
        min_image_distance_A=utils.min_image_distance(cell),
        resources=utils.resources_from(args, old['resources'] if old else DEFAULT_RESOURCES),
        driver=str(DRIVER), helpers=str(HELPERS), helpers_sha256=utils.digest(HELPERS))
    if old:
        changed = [k for k in IDENTITY_KEYS if old.get(k) != plan[k]]
        if changed:
            raise RuntimeError(f'{out} was prepared with different {changed}; a rerun with other '
                               'settings goes to a new folder (CLAUDE.md, output rules).')
        plan['prepared_utc'] = old['prepared_utc']
    elif out.exists() and any(out.iterdir()):
        raise RuntimeError(f'{out} is not empty but has no plan.json; refusing to touch it.')
    else:
        plan['prepared_utc'] = utils.utc_now()
    utils.write_json(out/'plan.json', plan)
    utils.write_jobfile(out, DRIVER, f'SCF_{args.host}_{folder_name(name, args.admm, args.tag)}',
                        plan['resources'])
    print(f'{out.name}: {len(species)} atoms, k {"x".join(map(str, grid))}, '
          f'{"spin-polarized, Li_i = atom %d" % li_index if spin else "unpolarized"}')
    if mismatch:
        print(f'  WARNING: level differs from the host relaxation: {mismatch}')
    if (out/'scf.hdf5').exists():
        print('  Existing scf.hdf5: the next run skips the SCF and finishes the analysis.')
    return out, plan


def prepare(args):
    sdir, gen = rp.structure_set(args.host)
    prepared = [prepare_one(args, name, sdir, gen) for name in rp.names_of(args, gen)]
    p = prepared[0][1]
    s, r = p['settings'], p['resources']
    print(f'\nLevel: {s["functional"]}, {s["basis_set"]}, '
          f'{"ADMM" if args.admm else "full exact exchange"}, {s["electronic_smearing_K"]} K, '
          f'SCF tol {s["SCF_tolerance"]}; k-spacing {p["kspacing_inv_A"]:.4f} 1/A '
          f'({p["kpoint_source"]["source"]}); single point on the unrelaxed geometry')
    print(f'Resources per job: {r["nodes"]} node(s), {r["ntasks"]} ranks x {r["cpus_per_task"]} '
          f'threads, mem {r["mem"]}, {r["time"]}; {len(prepared)} job(s)')
    return [out for out, _ in prepared]


def submit(args):
    for out in prepare(args):
        utils.submit(out, args.account, args.objective, DRIVER)
    utils.refresh_run_log()


def memory_report(folder):
    """Per-node sums of the rank files: (latest RSS, sum of peaks) in GB, ranks, last sample."""
    nodes = {}
    for f in sorted((folder/'memory').glob('rank_*.json')):
        try:
            m = utils.read_json(f)
        except ValueError:      # caught mid-write
            continue
        n = nodes.setdefault(m['host'], dict(ranks=0, rss_GB=0.0, peak_GB=0.0, max_rank_GB=0.0,
                                             last=''))
        n['ranks'] += 1
        n['rss_GB'] += m['rss_kB']/1048576
        n['peak_GB'] += m['peak_kB']/1048576
        n['max_rank_GB'] = max(n['max_rank_GB'], m['peak_kB']/1048576)
        n['last'] = max(n['last'], m['utc'])
    return nodes


def check(args):
    base = utils.host_dir('relax_pdos', args.host)
    if args.defect:
        _, gen = rp.structure_set(args.host)
        folders = [base/folder_name(n, args.admm, args.tag) for n in rp.names_of(args, gen)]
    else:
        folders = sorted(p for p in base.glob('*_scf*') if (p/'plan.json').is_file()) \
            if base.is_dir() else []
    if not folders:
        print(f'No prepared SCF folders under {base.relative_to(utils.ROOT)}.')
    receipts = {f: utils.read_json(f/'submissions.json') if (f/'submissions.json').is_file()
                else [] for f in folders}
    states = utils.sacct_states({j['job_id'] for h in receipts.values() for j in h}) or {}
    for f in folders:
        last = receipts[f][-1] if receipts[f] else None
        slurm = ','.join(states.get(last['job_id'], [])) if last else ''
        stage = (f/'stage.status').read_text().strip() if (f/'stage.status').is_file() else ''
        print(f'{f.name:24s} job {last["job_id"] if last else "-":>9s} {slurm or "-":10s} '
              f'{stage or "(not started)"}')
        for host, n in sorted(memory_report(f).items()):
            print(f'{"":24s} {host}: {n["ranks"]} ranks, RSS now {n["rss_GB"]:.1f} GB, '
                  f'sum of rank peaks {n["peak_GB"]:.1f} GB (max rank {n["max_rank_GB"]:.1f} GB),'
                  f' last sample {n["last"][:19]}')
        if (f/'summary.json').is_file():
            s = utils.read_json(f/'summary.json')
            print(f'{"":24s} SCF {s["scf_wall_s"]/3600:.2f} h, |F|max {s["max_force_eV_A"]:.3f} '
                  f'eV/A, moment {s["total_moment_muB"]:+.3f} muB, gap {s["gap_eV"]:.3f} eV')
    print('\nSum of rank peaks is an upper bound on the node peak (ranks need not peak together);'
          ' sacct MaxRSS of step .0 gives the node total.')


# ---------------------------------------------------------------- compute node (atkpython)

def rank_label():
    for key in ('PMI_RANK', 'OMPI_COMM_WORLD_RANK'):
        if os.environ.get(key, '').isdigit():
            return f'{int(os.environ[key]):04d}'
    return f'pid{os.getpid()}'


def proc_memory_kB():
    """(VmRSS, VmHWM) of this process in kB, from /proc/self/status."""
    values = {}
    with open('/proc/self/status') as fh:
        for line in fh:
            if line.startswith(('VmRSS:', 'VmHWM:')):
                key, value = line.split(':', 1)
                values[key] = int(value.split()[0])
    return values.get('VmRSS', 0), values.get('VmHWM', 0)


def start_memory_logger(out, interval):
    """Daemon thread: this rank's memory to out/memory/rank_<r>.json every `interval` s."""
    path = out/'memory'/f'rank_{rank_label()}.json'
    host = socket.gethostname()
    t0 = time.time()

    def sample(label):
        rss, hwm = proc_memory_kB()
        utils.write_json(path, dict(rank=rank_label(), host=host, pid=os.getpid(), rss_kB=rss,
                                    peak_kB=hwm, elapsed_s=round(time.time()-t0, 1),
                                    utc=utils.utc_now(), label=label,
                                    ru_maxrss_kB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

    def loop():
        while True:
            try:
                sample('periodic')
            except OSError:
                pass
            time.sleep(interval)

    threading.Thread(target=loop, daemon=True).start()
    return sample


def run_native(plan_path):
    import numpy as np
    import QuantumATK as q

    plan_path = Path(plan_path).resolve()
    out = plan_path.parent
    plan = utils.read_json(plan_path)
    s = plan['settings']
    species = plan['structure']['species']
    li = plan['interstitial_index']
    status = utils.status_writer(q, out)
    sample = start_memory_logger(out, plan['memory_interval_s'])
    elements = {sym: getattr(q.PeriodicTable, sym) for sym in set(species)}
    spins = (('up', q.Spin.Up), ('down', q.Spin.Down))

    def save_json(name, data):
        if q.isMainProcess():
            utils.write_json(out/name, data)

    try:
        utils.refuse_completed(out)
        save_json('protocol.json', dict(plan, job_id=os.environ.get('SLURM_JOB_ID'),
                                        started_utc=utils.utc_now()))
        cell = np.asarray(plan['structure']['cell_vectors_A'])

        # ---- stage 1: SCF (skipped if a previous job saved it)
        timing_path = out/'scf_timing.json'
        if (out/'scf.hdf5').is_file() and timing_path.is_file():
            status('RUNNING: SCF already done; loading scf.hdf5')
            config = q.nlread(str(out/'scf.hdf5'), object_id='scf')[0]
        else:
            config = q.BulkConfiguration(
                bravais_lattice=q.UnitCell(*(row*q.Angstrom for row in cell)),
                elements=[elements[sym] for sym in species],
                fractional_coordinates=np.asarray(plan['structure']['fractional_coordinates']))
            utils.attach_calculator(q, config, s, plan['k_grid'], spin=plan['spin_polarized'],
                                    initial_scaled_spins=plan['initial_scaled_spins'])
            status(f'RUNNING: SCF of {plan["name"]} (unrelaxed)')
            t0 = time.time()
            q.TotalEnergy(config).evaluate()          # runs the SCF
            wall = time.time() - t0
            sample('after SCF')
            q.nlsave(str(out/'scf.hdf5'), config, object_id='scf')
            save_json('scf_timing.json', dict(scf_wall_s=wall,
                                              job_id=os.environ.get('SLURM_JOB_ID'),
                                              finished_utc=utils.utc_now()))
        timing = utils.read_json(timing_path)

        # ---- stage 2: what the converged state says about the starting geometry
        if not (out/'forces.json').is_file():
            status('RUNNING: forces')
            t0 = time.time()
            forces = np.asarray(q.Forces(config).evaluate().inUnitsOf(q.eV/q.Angstrom))
            norms = np.linalg.norm(forces, axis=1)
            sample('after forces')
            save_json('forces.json', dict(
                forces_eV_A=forces.tolist(), max_force_eV_A=float(norms.max()),
                max_force_atom=[species[int(norms.argmax())], int(norms.argmax())],
                li_i_force_eV_A=float(norms[li]) if li is not None else None,
                wall_s=time.time()-t0))

        if not (out/'eigenvalues.json').is_file():
            status('RUNNING: eigenvalues on the SCF grid')
            eig = q.Eigenvalues(config)
            levels = np.asarray(eig.eigenvalues(spin=q.Spin.All).inUnitsOf(q.eV))
            if levels.ndim == 2:   # one spin
                levels = levels[None]
            window = plan['eigenvalue_window_eV']
            channels = {}
            for (spin_name, _), e in zip(spins if plan['spin_polarized'] else (('both', None),),
                                         levels):
                below, above = e[e < 0], e[e > 0]
                channels[spin_name] = dict(
                    homo_eV=float(below.max()), lumo_eV=float(above.min()),
                    levels_eV=[[float(x) for x in k[np.abs(k) <= window]] for k in e])
            save_json('eigenvalues.json', dict(
                energy_zero='Fermi level',
                fermi_level_absolute_eV=float(eig.energyZero().inUnitsOf(q.eV)),
                kpoints=np.asarray(eig.irreducibleKpoints()).tolist(),
                weights=np.asarray(eig.irreducibleWeights()).tolist(),
                window_eV=window, channels=channels))

        if not (out/'mulliken.json').is_file():
            status('RUNNING: Mulliken populations')
            m = q.MullikenPopulation(config)
            if plan['spin_polarized']:
                up, down = (np.asarray(m.atoms(spin=sp), dtype=float) for _, sp in spins)
            else:
                up = down = np.asarray(m.atoms(spin=q.Spin.Sum), dtype=float)/2
            moment = up - down
            record = dict(up=up.tolist(), down=down.tolist(), moment_muB=moment.tolist(),
                          total_moment_muB=float(moment.sum()))
            if li is not None:
                shell = [li] + [a['atom'] for a in plan['li_shell']]
                total_abs = float(np.abs(moment).sum())
                record.update(li_i_moment_muB=float(moment[li]),
                              shell_moment_muB=float(moment[shell].sum()),
                              moment_fraction_in_shell=(float(np.abs(moment[shell]).sum())
                                                        / total_abs if total_abs > 1e-6 else None))
            save_json('mulliken.json', record)

        status('RUNNING: summary')
        energy = q.TotalEnergy(config)
        e_total = float(energy.evaluate().inUnitsOf(q.eV))
        e_zero_q = energy.alternativeEnergies().get('Zero-Broadening-Energy')
        e_zero = float(e_zero_q.inUnitsOf(q.eV)) if e_zero_q is not None else e_total
        frc = utils.read_json(out/'forces.json')
        eig, mull = utils.read_json(out/'eigenvalues.json'), utils.read_json(out/'mulliken.json')
        edges = {k: dict(homo_eV=c['homo_eV'], lumo_eV=c['lumo_eV'])
                 for k, c in eig['channels'].items()}
        sample('end')
        save_json('summary.json', dict(
            completed=True, task=plan['task'], host=plan['host'], name=plan['name'],
            geometry='unrelaxed step-1b structure', formula=plan['formula'], n_atoms=len(species),
            interstitial_index=li, spin_polarized=plan['spin_polarized'],
            E_total_eV=e_total, E_zero_eV=e_zero, scf_wall_s=timing['scf_wall_s'],
            max_force_eV_A=frc['max_force_eV_A'], li_i_force_eV_A=frc['li_i_force_eV_A'],
            fermi_level_absolute_eV=eig['fermi_level_absolute_eV'],
            band_edges_vs_fermi=edges,
            gap_eV=(min(e['lumo_eV'] for e in edges.values())
                    - max(e['homo_eV'] for e in edges.values())),
            total_moment_muB=mull['total_moment_muB'],
            li_i_moment_muB=mull.get('li_i_moment_muB'),
            moment_fraction_in_shell=mull.get('moment_fraction_in_shell'),
            k_grid=plan['k_grid'], settings=s, resources=plan['resources'],
            level_mismatches=plan['level_mismatches'], plan_sha256=utils.digest(plan_path),
            job_id=os.environ.get('SLURM_JOB_ID'), finished_utc=utils.utc_now()))
        status(f'COMPLETED: SCF {timing["scf_wall_s"]/3600:.2f} h, |F|max '
               f'{frc["max_force_eV_A"]:.3f} eV/A, moment {mull["total_moment_muB"]:+.3f} muB')
    except Exception as error:
        save_json('failure.json', dict(completed=False, error=str(error),
                                       job_id=os.environ.get('SLURM_JOB_ID'), utc=utils.utc_now()))
        status('FAILED: '+str(error))
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['prepare', 'submit', 'check', 'run'])
    ap.add_argument('--host', help='host label, e.g. LPO (required except for run)')
    ap.add_argument('--defect', nargs='+',
                    help='pristine, Li_i_NN ..., or all (check: default every *_scf folder)')
    ap.add_argument('--plan', help='run: the plan.json to execute (job.sh passes it)')
    ap.add_argument('--tag', help='suffix of the folder, <name>[_admm]_scf_<tag>: a second run '
                    'of the same structure, e.g. at other resources (1node)')
    ap.add_argument('--allow-level-mismatch', action='store_true',
                    help='accept a structure set built on a host relaxed at another level')
    utils.add_level_arguments(ap)
    utils.add_submit_arguments(ap)
    args = ap.parse_args()
    if args.command == 'run':
        if not args.plan:
            ap.error('run needs --plan')
        run_native(args.plan)
        return
    if not args.host:
        ap.error('--host is required')
    if args.command != 'check' and not args.defect:
        ap.error('--defect is required (pristine, Li_i_NN ..., or all)')
    {'prepare': prepare, 'submit': submit, 'check': check}[args.command](args)


if __name__ == '__main__':
    main()
