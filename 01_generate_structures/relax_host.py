"""Step 1a: HSE06 relaxation of a host bulk structure (positions + cell), QuantumATK LCAO.

    python3 relax_host.py prepare --host LPO [--structure FILE] [--admm]   # plan.json + job.sh
    python3 relax_host.py submit  --host LPO --objective "..." [--account A] [--ntasks N ...]
    python3 relax_host.py check   --host LPO [--admm]
    (job.sh) atkpython relax_host.py run --plan .../plan.json

Input: hosts/<host>.{cif,extxyz,xyz} (the only such file, or --structure). An .extxyz/.xyz
needs a Lattice= header and is read with the standard library; a .cif is read with pymatgen,
so prepare/submit must then run under ~/esw_env/bin/python. The geometry is frozen into
plan.json: `run` (atkpython) never reads the input file.

Level of theory: references/lcao_hse06.json (full exact exchange; --admm for ADMM), spin-
unpolarized (closed-shell host), Bravais-lattice-constrained cell relaxation. k-grid from the
host's published 02_kpoint_convergence/results/<host>/kpoints.json, else the reference
default spacing.

Output: 01_generate_structures/results/<host>/host_relax/ (host_relax_admm/ with --admm):
plan.json, job.sh, submissions.json, protocol.json, trajectory.hdf5 (a resubmitted job
continues from it), relaxed.hdf5, relaxed.extxyz, summary.json (relaxed cell + fractional
coordinates, read by generate_interstitials.py), stage.status, slurm-<job>.out/err.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root: utils.py
import utils  # noqa: E402
from structures import default_host_file, read_structure_file  # noqa: E402

DRIVER = Path(__file__).resolve()
# Fields that define the calculation: a prepared folder only accepts a plan that matches them
IDENTITY_KEYS = ('task', 'host', 'settings', 'k_grid', 'structure', 'source_sha256',
                 'reference_sha256')
# A first guess for a 20-40 atom cell at full-exchange HSE06; replace it with numbers from a
# smoke test (--nodes/--ntasks/--cpus-per-task/--mem/--time override it).
DEFAULT_RESOURCES = dict(nodes=1, ntasks=48, cpus_per_task=4, mem='500G', time='48:00:00')


def out_dir(host, admm):
    return utils.host_dir('structures', host)/('host_relax_admm' if admm else 'host_relax')


def prepare(args):
    level = utils.load_level('HSE06', args.admm)
    settings = dict(level['settings'], optimize_cell=True)   # the host relaxes its cell
    source = Path(args.structure).resolve() if args.structure else default_host_file(args.host)
    structure = read_structure_file(source)
    formula, units = utils.formula(structure['species'])
    spacing, kpoint_source = utils.kspacing(args.host, settings)
    grid = utils.k_grid(structure['cell_vectors_A'], spacing)
    out = out_dir(args.host, args.admm)

    utils.refuse_completed(out)
    old = utils.read_json(out/'plan.json') if (out/'plan.json').is_file() else None
    plan = dict(
        task='host_relax', host=args.host, settings=settings, admm=level['admm'],
        reference=level['reference'], reference_sha256=level['reference_sha256'],
        k_grid=grid, kspacing_inv_A=spacing, kpoint_source=kpoint_source,
        kspacing_rule='n_i = ceil(|b_i| / spacing), |b_i| with 2pi, Gamma-centred (utils.k_grid)',
        spin_polarized=False, source=str(source), source_sha256=utils.digest(source),
        formula=formula, formula_units=units, n_atoms=len(structure['species']),
        structure=structure, initial_lattice=utils.lattice_parameters(structure['cell_vectors_A']),
        resources=utils.resources_from(args, old['resources'] if old else DEFAULT_RESOURCES),
        driver=str(DRIVER))
    if old:
        changed = [k for k in IDENTITY_KEYS if old.get(k) != plan[k]]
        if changed:
            raise RuntimeError(f'{out} was prepared with different {changed}; a different host '
                               'relaxation is a user decision (CLAUDE.md, output rules).')
        plan['prepared_utc'] = old['prepared_utc']
    elif out.exists() and any(out.iterdir()):
        raise RuntimeError(f'{out} is not empty but has no plan.json; refusing to touch it.')
    else:
        plan['prepared_utc'] = utils.utc_now()
    utils.write_json(out/'plan.json', plan)
    utils.write_jobfile(out, DRIVER, f'HOSTRELAX_{args.host}', plan['resources'])

    lat = plan['initial_lattice']
    r = plan['resources']
    print(f'Host {args.host}: {source.name}, {plan["n_atoms"]} atoms, {formula} x {units}')
    print(f'Cell a, b, c = {lat["a"]:.4f}, {lat["b"]:.4f}, {lat["c"]:.4f} A; '
          f'alpha, beta, gamma = {lat["alpha"]:.2f}, {lat["beta"]:.2f}, {lat["gamma"]:.2f}')
    print(f'Level: {settings["functional"]}, {settings["basis_set"]}, '
          f'{"ADMM" if level["admm"] else "full exact exchange"}, '
          f'{settings["electronic_smearing_K"]} K, spin-unpolarized; positions + cell')
    print(f'k-grid {"x".join(map(str, grid))} (spacing {spacing:.4f} 1/A, '
          f'{kpoint_source["source"]})')
    print(f'Resources: {r["nodes"]} node(s), {r["ntasks"]} x {r["cpus_per_task"]} cores, '
          f'{r["mem"]}, {r["time"]}')
    print(f'Folder: {out.relative_to(utils.ROOT)}')
    print('WARNING: the stress of a full-exchange hybrid (needed for the cell relaxation) is '
          'not documented in the QuantumATK 2026.03 manual; smoke-test before relying on it.')
    if (out/'trajectory.hdf5').exists():
        print('Existing trajectory.hdf5: the next run continues from its last step.')
    return out


def submit(args):
    out = prepare(args)
    utils.submit(out, args.account, args.objective, DRIVER)
    utils.refresh_run_log()


def check(args):
    out = out_dir(args.host, args.admm)
    receipts = out/'submissions.json'
    history = utils.read_json(receipts) if receipts.is_file() else []
    if not history:
        print('No submissions.json: nothing submitted from this folder.')
    else:
        states = utils.sacct_states({j['job_id'] for j in history}) or {}
        for j in history:
            print(f'job {j["job_id"]}  {j["submitted_utc"][:16]}  '
                  f'{",".join(states.get(j["job_id"], [])) or "(no sacct)"}  {j["objective"]}')
    for name in ('pipeline.status', 'stage.status', 'failure.json'):
        if (out/name).is_file():
            print(f'\n{name}: '+(out/name).read_text().strip())
    if (out/'summary.json').is_file():
        s = utils.read_json(out/'summary.json')
        lat = s['relaxed_lattice']
        print(f'\nsummary.json: a, b, c = {lat["a"]:.4f}, {lat["b"]:.4f}, {lat["c"]:.4f} A, '
              f'V {lat["volume_A3"]:.3f} A^3 ({s["lattice_change_percent"]["volume_A3"]:+.2f} %); '
              f'E_zero {s["E_zero_eV_per_atom"]:.6f} eV/atom; residuals |F| '
              f'{s["max_force_eV_A"]:.4f} eV/A, |sigma| {s["max_abs_stress_GPa"]:.4f} GPa')
    print('\nA Slurm FAILED/TIMEOUT/CANCELLED state overrides stale status files. After a '
          'TIMEOUT, `submit` again: the relaxation continues from trajectory.hdf5.')


# ---------------------------------------------------------------- compute node (atkpython)

def run_native(plan_path):
    import numpy as np
    import QuantumATK as q

    plan_path = Path(plan_path).resolve()
    out = plan_path.parent
    plan = utils.read_json(plan_path)
    s = plan['settings']
    species = plan['structure']['species']
    status = utils.status_writer(q, out)

    def save_json(name, data):
        if q.isMainProcess():
            utils.write_json(out/name, data)

    def cell_of(configuration):
        return np.asarray(configuration.bravaisLattice().primitiveVectors().inUnitsOf(q.Angstrom))

    def residuals(configuration):
        forces = np.asarray(q.Forces(configuration).evaluate().inUnitsOf(q.eV/q.Angstrom))
        stress = np.asarray(q.Stress(configuration).evaluate().inUnitsOf(q.GPa))
        return float(np.max(np.linalg.norm(forces, axis=1))), float(np.max(np.abs(stress)))

    try:
        utils.refuse_completed(out)
        save_json('protocol.json', dict(plan, job_id=os.environ.get('SLURM_JOB_ID'),
                                        started_utc=utils.utc_now()))
        # Resolve by symbol: ATK spells some names differently from pymatgen (Aluminium)
        elements = {sym: getattr(q.PeriodicTable, sym) for sym in set(species)}
        start = q.BulkConfiguration(
            bravais_lattice=q.UnitCell(*(row*q.Angstrom
                                         for row in np.asarray(plan['structure']['cell_vectors_A']))),
            elements=[elements[sym] for sym in species],
            fractional_coordinates=np.asarray(plan['structure']['fractional_coordinates']))
        utils.attach_calculator(q, start, s, plan['k_grid'])

        status('RUNNING: HSE06 relaxation of the host (positions + cell)')
        # With an existing trajectory.hdf5, OptimizeGeometry's default restart strategy picks
        # up its last step (as in ../ESW_scripts qatk_bulk.py), so a resubmission continues.
        relaxed = q.OptimizeGeometry(
            start,
            max_forces=s['max_forces_eV_A']*q.eV/q.Angstrom,
            max_stress=s['max_stress_GPa']*q.GPa,
            max_steps=s['max_optimizer_steps'],
            optimize_cell=True,
            constrain_bravais_lattice=s['constrain_bravais_lattice'],
            target_stress=s['target_stress_GPa']*q.GPa,
            optimizer_method=getattr(q, s['optimizer'])(),   # an instance, not the class
            trajectory_filename=str(out/'trajectory.hdf5'),
            trajectory_object_id='relaxation')
        max_force, max_stress = residuals(relaxed)
        if max_force > s['max_forces_eV_A'] or max_stress > s['max_stress_GPa']:
            raise RuntimeError(f'relaxation stopped at |F| = {max_force:.4f} eV/A, |sigma| = '
                               f'{max_stress:.4f} GPa; resubmit to continue from trajectory.hdf5')
        q.nlsave(str(out/'relaxed.hdf5'), relaxed, object_id='relaxed')

        energy = q.TotalEnergy(relaxed)
        e_total = float(energy.evaluate().inUnitsOf(q.eV))
        e_zero_q = energy.alternativeEnergies().get('Zero-Broadening-Energy')
        e_zero = float(e_zero_q.inUnitsOf(q.eV)) if e_zero_q is not None else e_total
        cell = cell_of(relaxed).tolist()
        fractional = (np.asarray(relaxed.fractionalCoordinates()) % 1.0).tolist()
        relaxed_structure = dict(species=species, cell_vectors_A=cell,
                                 fractional_coordinates=fractional)
        initial, final = plan['initial_lattice'], utils.lattice_parameters(cell)
        n = len(species)
        if q.isMainProcess():
            utils.write_extxyz(out/'relaxed.extxyz', relaxed_structure,
                               dict(host=plan['host'], source='relax_host.py'))
        save_json('summary.json', dict(
            completed=True, task=plan['task'], host=plan['host'], formula=plan['formula'],
            formula_units=plan['formula_units'], n_atoms=n,
            E_total_eV=e_total, E_zero_eV=e_zero, E_zero_eV_per_atom=e_zero/n,
            max_force_eV_A=max_force, max_abs_stress_GPa=max_stress,
            initial_lattice=initial, relaxed_lattice=final,
            lattice_change_percent={k: 100*(final[k]-initial[k])/initial[k]
                                    for k in ('a', 'b', 'c', 'volume_A3')},
            **relaxed_structure,
            k_grid=plan['k_grid'], settings=s, plan_sha256=utils.digest(plan_path),
            job_id=os.environ.get('SLURM_JOB_ID'), finished_utc=utils.utc_now()))
        status(f'COMPLETED: V {final["volume_A3"]:.3f} A^3 '
               f'({100*(final["volume_A3"]/initial["volume_A3"]-1):+.2f} %), E_zero '
               f'{e_zero/n:.6f} eV/atom; |F| {max_force:.4f} eV/A, |sigma| {max_stress:.4f} GPa')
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
    ap.add_argument('--structure', help='input structure (default: hosts/<host>.*)')
    ap.add_argument('--plan', help='run: the plan.json to execute (job.sh passes it)')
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
    {'prepare': prepare, 'submit': submit, 'check': check}[args.command](args)


if __name__ == '__main__':
    main()
