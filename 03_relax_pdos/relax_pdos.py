"""Steps 3+4: relaxation of a defect (or pristine) supercell, then its PDOS, in one job.

    python3 relax_pdos.py prepare --host LPO --defect Li_i_03 [Li_i_04 ...|all] [--admm] [--smoke]
    python3 relax_pdos.py submit  --host LPO --defect ... --objective "..." [--account A] [--nodes N ...]
    python3 relax_pdos.py check   --host LPO [--defect ...] [--admm] [--smoke]
    (job.sh) atkpython relax_pdos.py run --plan .../plan.json

--defect takes names of the step-1b structure set (01_generate_structures/results/<host>/
generation.json): `pristine`, `Li_i_NN`, or `all` (pristine + every site). One folder and one
Slurm job per name: 03_relax_pdos/results/<host>/<name>[_admm|_smoke]/. The input .extxyz is
checked against the sha256 recorded in generation.json and frozen into plan.json; `run`
(atkpython) never reads it.

Level of theory: references/lcao_hse06.json (full exact exchange; --admm for ADMM), cell fixed
to the supercell (dilute limit at the host's HSE06 lattice), positions relaxed with LBFGS.
Defect cells are spin-polarized (HybridSGGA.HSE06) with an initial scaled spin of 1 on Li_i
and 0 elsewhere; pristine is spin-unpolarized. prepare refuses a structure set built on a host
relaxed at another level (functional, exact exchange, basis, mesh, smearing, k-spacing)
unless --allow-level-mismatch, which is then recorded in plan.json.

--smoke: cheap test of the whole run path (PBE, Gamma only, SCF tol 1e-4, the relaxation
stops at the first step, coarse PDOS) into <name>_smoke/. Delete those outputs afterwards and
note the test in RUN_LOG.md (CLAUDE.md, working style).

Stages of `run` (stage.status says which one is running):
1. Relaxation -> trajectory.hdf5 (a resubmitted job continues from it), relax_summary.json,
   relaxed.hdf5 (configuration + converged calculator), relaxed.extxyz. Skipped when
   relax_summary.json says converged: a job killed during stage 2 resumes from relaxed.hdf5.
2. Analysis on the relaxed configuration, each skipped if its JSON already exists:
   - pdos.json + pdos.hdf5: ProjectedDensityOfStates, both spin channels, on: total, Li_i
     (all l, s, p), Li_i + its neighbours within NEIGHBOUR_SHELL_A, host Li, each element.
     Energies relative to the Fermi level; the absolute Fermi level is recorded.
     The PseudoDojo Li has 1s in the valence, ~45 eV down: outside the window, so the Li_i s
     projection in the window is 2s-derived.
   - eigenvalues.json (+ in pdos.hdf5): Kohn-Sham levels on the SCF grid per spin within
     EIGENVALUE_WINDOW_EV of the Fermi level, and HOMO/LUMO per spin. Exact level positions,
     independent of the PDOS broadening.
   - mulliken.json: per-atom Mulliken populations and moments (up - down): localization check
     (moment on Li_i and its shell vs spread over the cell).
   - site_potentials.json: electrostatic difference potential (V, Spin.Sum) at every nucleus,
     to align defect and pristine levels by atoms far from Li_i (CLAUDE.md, physics). For an
     electron level the shift is dE = -(V_defect - V_pristine) [eV per V].
   - summary.json (completed: true).

Not verified in the QuantumATK 2026.03 manual (it says nothing about hybrids here): a PDOS
k-grid denser than the SCF grid (--pdos-kspacing) for a hybrid LCAO calculation. The default
is the SCF grid; smoke-test before using another one. The PDOS uses the library's default
spectrum method (Gaussian below 10 k-points per direction); its broadening is recorded as
'library default'.
"""
import argparse
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root: utils.py
import utils  # noqa: E402

DRIVER = Path(__file__).resolve()
# Fields that define the calculation: a prepared folder only accepts a plan that matches them
IDENTITY_KEYS = ('task', 'host', 'name', 'settings', 'k_grid', 'structure', 'source_sha256',
                 'reference_sha256', 'spin_polarized', 'initial_scaled_spins', 'pdos')
NEIGHBOUR_SHELL_A = 3.0          # Li_i "shell" for the PDOS and the localization check
PDOS_WINDOW_EV = (-25.0, 15.0)   # relative to the Fermi level: O/N 2s bands up to high CB
PDOS_STEP_EV = 0.01
EIGENVALUE_WINDOW_EV = 10.0
# Level fields that must match between the host relaxation and this run (CLAUDE.md)
LEVEL_KEYS = ('functional', 'basis_set', 'density_mesh_cutoff_Ry', 'electronic_smearing_K',
              'exact_exchange')
# A guess for ~650-870 atoms at full-exchange HSE06, spin-polarized; replace it with numbers
# from a smoke test of one SCF step (CLAUDE.md, cost warning). 7 days is Rorqual's maximum.
DEFAULT_RESOURCES = dict(nodes=2, ntasks=48, cpus_per_task=8, mem='0', time='7-00:00:00')
SMOKE_RESOURCES = dict(nodes=1, ntasks=48, cpus_per_task=4, mem='0', time='12:00:00')


def suffix(args):
    if args.smoke and args.admm:
        raise ValueError('--smoke runs at PBE; it does not combine with --admm')
    return '_smoke' if args.smoke else '_admm' if args.admm else ''


def structure_set(host):
    sdir = utils.host_dir('structures', host)
    path = sdir/'generation.json'
    if not path.is_file():
        raise SystemExit(f'{path.relative_to(utils.ROOT)} is missing: run step 1b first.')
    return sdir, utils.read_json(path)


def names_of(args, gen):
    known = ['pristine'] + [s['name'] for s in gen['structures']]
    names = known if args.defect == ['all'] else args.defect
    unknown = [n for n in names if n not in known]
    if unknown:
        raise SystemExit(f'Unknown structure(s) {unknown}; generation.json has {known}.')
    return names


def neighbours(structure, index, cutoff):
    """[(atom, distance in A)] within `cutoff` of atom `index` (minimum image), nearest first."""
    cell, frac = structure['cell_vectors_A'], structure['fractional_coordinates']
    found = []
    for j, f in enumerate(frac):
        if j == index:
            continue
        d = [(a - b) - round(a - b) for a, b in zip(f, frac[index])]
        best = min(math.sqrt(sum(x*x for x in v)) for v in utils.frac_to_cart(
            [[d[0]+i, d[1]+k, d[2]+l] for i in (-1, 0, 1) for k in (-1, 0, 1)
             for l in (-1, 0, 1)], cell))
        if best <= cutoff:
            found.append((j, best))
    return sorted(found, key=lambda x: x[1])


def level_mismatches(gen, settings, spacing):
    """Differences between the host relaxation behind the structure set and this level."""
    host = gen['host_structure']
    plan_path = utils.ROOT/host['relax_folder']/'plan.json'
    if plan_path.is_file():
        host_plan = utils.read_json(plan_path)
        theirs = dict(host_plan['settings'], kspacing=host_plan['kspacing_inv_A'])
    else:
        print(f'WARNING: {plan_path.relative_to(utils.ROOT)} not found; comparing the functional '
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


def pdos_projections(species, li_index, shell):
    """Projection specs (data; turned into QuantumATK Projection objects in `run`)."""
    specs = [dict(label='total', atoms='all', l=None)]
    if li_index is not None:
        host_li = [i for i, s in enumerate(species) if s == 'Li' and i != li_index]
        specs += [dict(label='Li_i', atoms=[li_index], l=None),
                  dict(label='Li_i_s', atoms=[li_index], l=[0]),
                  dict(label='Li_i_p', atoms=[li_index], l=[1]),
                  dict(label='Li_i_shell', atoms=[li_index]+shell, l=None),
                  dict(label='host_Li', atoms=host_li, l=None)]
    specs += [dict(label=el, atoms=[el], l=None) for el in dict.fromkeys(species)]
    return specs


def prepare_one(args, name, sdir, gen):
    sfx = suffix(args)
    if args.smoke:
        level = utils.load_level('PBE')
        # Exercise every line of `run` cheaply: one LBFGS step "converges" at 100 eV/A
        level['settings'].update(SCF_tolerance=1e-4, max_forces_eV_A=100.0, max_optimizer_steps=1)
    else:
        level = utils.load_level('HSE06', args.admm)
    settings = dict(level['settings'], optimize_cell=False)   # cell of the pristine supercell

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
    grid = [1, 1, 1] if args.smoke else utils.k_grid(cell, spacing)
    pdos_grid = grid if args.pdos_kspacing is None else utils.k_grid(cell, args.pdos_kspacing)
    mismatch = {} if args.smoke else level_mismatches(gen, settings, spacing)
    if mismatch and not args.allow_level_mismatch:
        raise SystemExit(
            f'The structure set was built on {gen["host_structure"]["relax_folder"]}, at another '
            f'level than this run: {mismatch}. Use the matching flags (e.g. --admm), or '
            '--allow-level-mismatch if this is intended (CLAUDE.md: every calculation of a host '
            'shares one level of theory).')

    shell = [] if li_index is None else neighbours(structure, li_index, NEIGHBOUR_SHELL_A)
    spin = li_index is not None
    out = utils.host_dir('relax_pdos', args.host)/(name+sfx)
    utils.refuse_completed(out)
    old = utils.read_json(out/'plan.json') if (out/'plan.json').is_file() else None
    formula, units = utils.formula(species)
    plan = dict(
        task='relax_pdos', host=args.host, name=name, smoke=bool(args.smoke),
        settings=settings, admm=level['admm'], reference=level['reference'],
        reference_sha256=level['reference_sha256'], level_mismatches=mismatch,
        k_grid=grid, kspacing_inv_A=spacing, kpoint_source=kpoint_source,
        kspacing_rule='n_i = ceil(|b_i| / spacing), |b_i| with 2pi, Gamma-centred (utils.k_grid)',
        spin_polarized=spin,
        initial_scaled_spins=[0.0]*(len(species)-1)+[1.0] if spin else None,
        interstitial_index=li_index,
        li_shell=[dict(atom=j, species=species[j], distance_A=round(d, 4)) for j, d in shell],
        pdos=dict(k_grid=pdos_grid, k_grid_is_scf_grid=pdos_grid == grid,
                  energy_min_eV=PDOS_WINDOW_EV[0], energy_max_eV=PDOS_WINDOW_EV[1],
                  energy_step_eV=PDOS_STEP_EV, energy_zero='Fermi level',
                  spectrum_method='library default (Automatic)',
                  projections=pdos_projections(species, li_index, [j for j, _ in shell])),
        eigenvalue_window_eV=EIGENVALUE_WINDOW_EV,
        source=str(source), source_sha256=record['sha256'],
        generation_sha256=utils.digest(sdir/'generation.json'),
        host_structure=gen['host_structure'], site=None if li_index is None else record,
        formula=formula, formula_units=units, n_atoms=len(species), structure=structure,
        min_image_distance_A=utils.min_image_distance(cell),
        resources=utils.resources_from(args, old['resources'] if old else
                                       SMOKE_RESOURCES if args.smoke else DEFAULT_RESOURCES),
        driver=str(DRIVER))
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
    utils.write_jobfile(out, DRIVER, f'RPDOS_{args.host}_{name}{sfx}', plan['resources'])

    near = ', '.join(f'{species[j]}{j} {d:.2f}' for j, d in shell[:6])
    print(f'{name+sfx}: {len(species)} atoms, k {"x".join(map(str, grid))}, PDOS k '
          f'{"x".join(map(str, pdos_grid))}, {"spin-polarized" if spin else "unpolarized"}'
          + (f'; Li_i = atom {li_index}, shell: {near}' if spin else ''))
    if mismatch:
        print(f'  WARNING: level differs from the host relaxation: {mismatch}')
    if (out/'trajectory.hdf5').exists():
        print('  Existing trajectory.hdf5: the next run continues from its last step.')
    return out, plan


def prepare(args):
    sdir, gen = structure_set(args.host)
    prepared = [prepare_one(args, name, sdir, gen) for name in names_of(args, gen)]
    s, r = prepared[0][1]['settings'], prepared[0][1]['resources']
    print(f'\nLevel: {s["functional"]}, {s["basis_set"]}, '
          f'{"ADMM" if args.admm else "PBE smoke test" if args.smoke else "full exact exchange"}'
          f', {s["electronic_smearing_K"]} K; positions only, f_max {s["max_forces_eV_A"]} eV/A; '
          f'k-spacing {prepared[0][1]["kspacing_inv_A"]:.4f} 1/A '
          f'({prepared[0][1]["kpoint_source"]["source"]})')
    print(f'Resources per job: {r["nodes"]} node(s), {r["ntasks"]} x {r["cpus_per_task"]} cores, '
          f'mem {r["mem"]}, {r["time"]}; {len(prepared)} job(s)')
    if args.pdos_kspacing is not None:
        print('WARNING: a PDOS k-grid other than the SCF grid is not documented for hybrid LCAO '
              'in QuantumATK 2026.03; smoke-test it first.')
    if not args.smoke:
        print('NOTE: default resources are a guess. Before a campaign, smoke-test one SCF step '
              'on the pristine cell (memory, time per SCF iteration) and compare with --admm '
              '(CLAUDE.md, cost warning).')
    return [out for out, _ in prepared]


def submit(args):
    for out in prepare(args):
        utils.submit(out, args.account, args.objective, DRIVER)
    utils.refresh_run_log()


def check(args):
    base = utils.host_dir('relax_pdos', args.host)
    if args.defect:
        _, gen = structure_set(args.host)
        folders = [base/(n+suffix(args)) for n in names_of(args, gen)]
    else:
        folders = sorted(p for p in base.iterdir() if (p/'plan.json').is_file()) \
            if base.is_dir() else []
    if not folders:
        print(f'No prepared folders under {base.relative_to(utils.ROOT)}.')
    receipts = {f: utils.read_json(f/'submissions.json') if (f/'submissions.json').is_file()
                else [] for f in folders}
    states = utils.sacct_states({j['job_id'] for h in receipts.values() for j in h}) or {}
    for f in folders:
        last = receipts[f][-1] if receipts[f] else None
        slurm = ','.join(states.get(last['job_id'], [])) if last else ''
        stage = (f/'stage.status').read_text().strip() if (f/'stage.status').is_file() else ''
        print(f'{f.name:16s} job {last["job_id"] if last else "-":>9s} {slurm or "-":10s} '
              f'{stage or "(not started)"}')
        if (f/'summary.json').is_file():
            s = utils.read_json(f/'summary.json')
            edges = ', '.join(f'{sp}: HOMO {e["homo_eV"]:+.3f} LUMO {e["lumo_eV"]:+.3f}'
                              for sp, e in s['band_edges_vs_fermi'].items())
            print(f'{"":16s} |F| {s["max_force_eV_A"]:.4f} eV/A, moment '
                  f'{s["total_moment_muB"]:+.3f} muB'
                  + (f' (Li_i {s["li_i_moment_muB"]:+.3f}, shell fraction '
                     f'{s["moment_fraction_in_shell"]:.2f})' if s.get('li_i_moment_muB')
                     is not None else '')
                  + f'; vs E_F: {edges}')
    print('\nA Slurm FAILED/TIMEOUT/CANCELLED state overrides stale status files. After a '
          'TIMEOUT, `submit` again: the relaxation continues from trajectory.hdf5, and a job '
          'past stage 1 restarts from relaxed.hdf5.')


# ---------------------------------------------------------------- compute node (atkpython)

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
    # Resolve by symbol: ATK spells some names differently from pymatgen (Aluminium)
    elements = {sym: getattr(q.PeriodicTable, sym) for sym in set(species)}
    spins = (('up', q.Spin.Up), ('down', q.Spin.Down))

    def save_json(name, data):
        if q.isMainProcess():
            utils.write_json(out/name, data)

    def max_force(configuration):
        forces = np.asarray(q.Forces(configuration).evaluate().inUnitsOf(q.eV/q.Angstrom))
        return float(np.max(np.linalg.norm(forces, axis=1)))

    def cart_of(configuration):
        return np.asarray(configuration.cartesianCoordinates().inUnitsOf(q.Angstrom))

    def min_image(vectors, cell):
        """Shortest periodic images of Cartesian difference vectors (rows), in A."""
        frac = vectors @ np.linalg.inv(cell)
        frac -= np.round(frac)
        shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
        cand = (frac[:, None, :] + shifts[None]) @ cell
        return np.min(np.linalg.norm(cand, axis=2), axis=1)

    try:
        utils.refuse_completed(out)
        save_json('protocol.json', dict(plan, job_id=os.environ.get('SLURM_JOB_ID'),
                                        started_utc=utils.utc_now()))
        cell = np.asarray(plan['structure']['cell_vectors_A'])

        # ---- stage 1: relaxation (skipped if a previous job converged it)
        relax_summary = out/'relax_summary.json'
        if relax_summary.is_file() and utils.read_json(relax_summary).get('converged'):
            status('RUNNING: relaxation already converged; loading relaxed.hdf5')
            relaxed = q.nlread(str(out/'relaxed.hdf5'), object_id='relaxed')[0]
        else:
            start = q.BulkConfiguration(
                bravais_lattice=q.UnitCell(*(row*q.Angstrom for row in cell)),
                elements=[elements[sym] for sym in species],
                fractional_coordinates=np.asarray(plan['structure']['fractional_coordinates']))
            utils.attach_calculator(q, start, s, plan['k_grid'], spin=plan['spin_polarized'],
                                    initial_scaled_spins=plan['initial_scaled_spins'])
            start_cart = cart_of(start)
            status(f'RUNNING: relaxation (positions only) of {plan["name"]}')
            # With an existing trajectory.hdf5, OptimizeGeometry's default restart strategy
            # (RestartFromTrajectory) continues from its last step.
            relaxed = q.OptimizeGeometry(
                start,
                max_forces=s['max_forces_eV_A']*q.eV/q.Angstrom,
                max_steps=s['max_optimizer_steps'],
                optimize_cell=False,
                optimizer_method=getattr(q, s['optimizer'])(),   # an instance, not the class
                trajectory_filename=str(out/'trajectory.hdf5'),
                trajectory_object_id='relaxation')
            f_max = max_force(relaxed)
            final = cart_of(relaxed)
            shift = min_image(final - start_cart, cell)
            host_atoms = [i for i in range(len(species)) if i != li]
            record = dict(converged=f_max <= s['max_forces_eV_A'], max_force_eV_A=f_max,
                          max_host_displacement_A=float(np.max(shift[host_atoms])),
                          job_id=os.environ.get('SLURM_JOB_ID'), finished_utc=utils.utc_now())
            if li is not None:
                d = min_image(final - final[li], cell)
                d[li] = np.inf
                order = np.argsort(d)[:8]
                record.update(
                    li_i_displacement_A=float(shift[li]),
                    li_i_final_fractional=(np.asarray(relaxed.fractionalCoordinates())[li]
                                           % 1.0).tolist(),
                    li_i_neighbours_final=[[species[j], int(j), round(float(d[j]), 4)]
                                           for j in order])
            save_json('relax_summary.json', record)
            if not record['converged']:
                raise RuntimeError(f'relaxation stopped at |F| = {f_max:.4f} eV/A; resubmit to '
                                   'continue from trajectory.hdf5')
            q.nlsave(str(out/'relaxed.hdf5'), relaxed, object_id='relaxed')
            if q.isMainProcess():
                utils.write_extxyz(out/'relaxed.extxyz', dict(
                    species=species, cell_vectors_A=cell.tolist(),
                    fractional_coordinates=(np.asarray(relaxed.fractionalCoordinates())
                                            % 1.0).tolist()),
                    dict(host=plan['host'], defect=plan['name'], source='relax_pdos.py',
                         **({'interstitial_index': li} if li is not None else {})))
        relax = utils.read_json(relax_summary)

        # ---- stage 2: analysis on the relaxed configuration and its converged SCF state
        p = plan['pdos']
        if not (out/'pdos.json').is_file():
            status('RUNNING: projected DOS')
            projections, rows = [], []
            for spec in p['projections']:
                atoms = (None if spec['atoms'] == 'all' else
                         [elements[a] if isinstance(a, str) else a for a in spec['atoms']])
                for spin_name, spin in spins:
                    kw = dict(spin=spin)
                    if atoms is not None:
                        kw['atoms'] = atoms
                    if spec['l'] is not None:
                        kw['l_quantum_numbers'] = spec['l']
                    projections.append(q.Projection(**kw))
                    rows.append(dict(spec, spin=spin_name))
            energies = np.arange(p['energy_min_eV'], p['energy_max_eV']+1e-9, p['energy_step_eV'])
            pdos = q.ProjectedDensityOfStates(
                relaxed,
                kpoints=(None if p['k_grid_is_scf_grid']
                         else q.MonkhorstPackGrid(*p['k_grid'], shift_to_gamma=True)),
                projections=projections, energies=energies*q.eV)
            q.nlsave(str(out/'pdos.hdf5'), pdos, object_id='pdos')
            values = np.asarray(pdos.evaluate().inUnitsOf(q.eV**-1))
            for row, v in zip(rows, values):
                row['dos_per_eV'] = [float(x) for x in v]
            save_json('pdos.json', dict(
                host=plan['host'], name=plan['name'], interstitial_index=li,
                energies_eV=[float(x) for x in np.asarray(pdos.energies().inUnitsOf(q.eV))],
                energy_zero='Fermi level',
                fermi_level_absolute_eV=float(pdos.energyZero().inUnitsOf(q.eV)),
                k_grid=p['k_grid'], k_grid_is_scf_grid=p['k_grid_is_scf_grid'],
                spectrum_method=p['spectrum_method'], units='states/eV per supercell',
                projections=rows))

        if not (out/'eigenvalues.json').is_file():
            status('RUNNING: eigenvalues on the SCF grid')
            eig = q.Eigenvalues(relaxed)
            q.nlsave(str(out/'pdos.hdf5'), eig, object_id='eigenvalues')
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
            m = q.MullikenPopulation(relaxed)
            if plan['spin_polarized']:
                up, down = (np.asarray(m.atoms(spin=sp), dtype=float) for _, sp in spins)
            else:   # closed shell: split the total evenly
                up = down = np.asarray(m.atoms(spin=q.Spin.Sum), dtype=float)/2
            moment = up - down
            record = dict(up=up.tolist(), down=down.tolist(), moment_muB=moment.tolist(),
                          total_moment_muB=float(moment.sum()),
                          largest=[[species[j], int(j), float(moment[j])]
                                   for j in np.argsort(-np.abs(moment))[:10]])
            if li is not None:
                shell = [li] + [a['atom'] for a in plan['li_shell']]
                total_abs = float(np.abs(moment).sum())
                record.update(li_i_moment_muB=float(moment[li]),
                              shell_moment_muB=float(moment[shell].sum()),
                              moment_fraction_in_shell=(float(np.abs(moment[shell]).sum())
                                                        / total_abs if total_abs > 1e-6 else None))
            save_json('mulliken.json', record)

        if not (out/'site_potentials.json').is_file():
            status('RUNNING: electrostatic difference potential at the nuclei')
            potential = q.ElectrostaticDifferencePotential(relaxed)
            values = []
            for x, y, z in cart_of(relaxed):
                v = potential.evaluate(x*q.Angstrom, y*q.Angstrom, z*q.Angstrom, spin=q.Spin.Sum)
                values.append(float(v.inUnitsOf(q.Volt)))
            dist = (min_image(cart_of(relaxed) - cart_of(relaxed)[li], cell).tolist()
                    if li is not None else None)
            save_json('site_potentials.json', dict(
                quantity='ElectrostaticDifferencePotential (Spin.Sum) at each nucleus, in V',
                alignment='electron levels shift by -(V_defect - V_pristine) eV per V, averaged '
                          'over atoms far from Li_i (atom i is the same atom in both cells)',
                species=species, potential_V=values, distance_to_li_i_A=dist))

        status('RUNNING: total energy and summary')
        energy = q.TotalEnergy(relaxed)
        e_total = float(energy.evaluate().inUnitsOf(q.eV))
        e_zero_q = energy.alternativeEnergies().get('Zero-Broadening-Energy')
        e_zero = float(e_zero_q.inUnitsOf(q.eV)) if e_zero_q is not None else e_total
        eig, mull = utils.read_json(out/'eigenvalues.json'), utils.read_json(out/'mulliken.json')
        edges = {k: dict(homo_eV=c['homo_eV'], lumo_eV=c['lumo_eV'])
                 for k, c in eig['channels'].items()}
        save_json('summary.json', dict(
            completed=True, task=plan['task'], host=plan['host'], name=plan['name'],
            smoke=plan['smoke'], formula=plan['formula'], n_atoms=len(species),
            interstitial_index=li, spin_polarized=plan['spin_polarized'],
            E_total_eV=e_total, E_zero_eV=e_zero,
            max_force_eV_A=relax['max_force_eV_A'],
            li_i_displacement_A=relax.get('li_i_displacement_A'),
            fermi_level_absolute_eV=eig['fermi_level_absolute_eV'],
            band_edges_vs_fermi=edges,
            gap_eV=(min(e['lumo_eV'] for e in edges.values())
                    - max(e['homo_eV'] for e in edges.values())),
            total_moment_muB=mull['total_moment_muB'],
            li_i_moment_muB=mull.get('li_i_moment_muB'),
            moment_fraction_in_shell=mull.get('moment_fraction_in_shell'),
            k_grid=plan['k_grid'], pdos_k_grid=p['k_grid'], settings=s,
            level_mismatches=plan['level_mismatches'], plan_sha256=utils.digest(plan_path),
            job_id=os.environ.get('SLURM_JOB_ID'), finished_utc=utils.utc_now()))
        status(f'COMPLETED: |F| {relax["max_force_eV_A"]:.4f} eV/A, moment '
               f'{mull["total_moment_muB"]:+.3f} muB; '
               + ', '.join(f'{k} HOMO {e["homo_eV"]:+.3f} LUMO {e["lumo_eV"]:+.3f} eV vs E_F'
                           for k, e in edges.items()))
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
                    help='pristine, Li_i_NN ..., or all (check: default every prepared folder)')
    ap.add_argument('--plan', help='run: the plan.json to execute (job.sh passes it)')
    ap.add_argument('--smoke', action='store_true',
                    help='cheap PBE/Gamma test of the run path, into <name>_smoke/')
    ap.add_argument('--pdos-kspacing', type=float,
                    help='k-spacing (1/A) of the PDOS grid (default: the SCF grid; unverified '
                         'for hybrids)')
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
