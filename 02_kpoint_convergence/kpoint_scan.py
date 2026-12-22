"""Step 2: k-point convergence scan on a step-1b supercell (a Li_i defect cell, or pristine),
at the level of theory of the step-3 relaxations/PDOS (HSE06).

    python3 kpoint_scan.py prepare --host LPO --defect Li_i_05 [--admm] [--kspacings 0.5 ...] [resources]
    python3 kpoint_scan.py submit  --host LPO --defect Li_i_05 [--admm] [...] --objective "..."
    python3 kpoint_scan.py check   --host LPO --defect Li_i_05 [--admm] [--publish]
    (job.sh) atkpython kpoint_scan.py run --plan .../plan.json

Why the defect supercell (user decision 2026-12-22): it is the cell the step-3 relaxations and
PDOS run on. If the neutral Li_i electron delocalizes into the host conduction band, the defect
cell has a partly filled band and needs a denser grid than the insulating host; a scan on the
pristine host cannot see that.

Level of theory (user decision 2026-12-22): the one of 03_relax_pdos, references/
lcao_hse06.json, full exact exchange or --admm, so the scan sees the same localization as the
runs it serves (PBE would favour delocalization more). prepare refuses a structure set built on
a host relaxed at another level (functional, exact exchange, basis, mesh, smearing) unless
--allow-level-mismatch; the k-spacing is what the scan varies, so it is not compared. One
single point (no relaxation) per k-grid, on the unrelaxed step-1b geometry. Defect cells
spin-polarized (HybridSGGA.HSE06, initial scaled spin 1 on Li_i, as in step 3), pristine
unpolarized. Points are given as k-spacings (1/A, n_i = ceil(|b_i|/s), utils.k_grid); spacings
that give the same grid on this cell are merged (the largest spacing is kept). Layout:

    02_kpoint_convergence/results/<host>/<name>[_admm]/k_<n1>x<n2>x<n3>/   one job per grid
    02_kpoint_convergence/results/<host>/<name>[_admm]/convergence.json    written by check
    02_kpoint_convergence/results/<host>/kpoints.json                      check --publish

Each point writes summary.json: total energy, HOMO/LUMO per spin channel (absolute and vs
E_F), and the Mulliken moments (total, on Li_i, fraction on Li_i + shell). No forces (user
decision 2026-12-22). `check` compares every completed point with the densest one (the
reference) against CRITERIA (energy and band edges only; the moments are shown as a
localization diagnostic, not tested), and writes convergence.json once all prepared points are
complete. A point is converged when it and every denser point pass all criteria;
`--publish` writes the coarsest converged point's spacing to kpoints.json (read by
utils.kspacing for every later HSE06 run of the host). It refuses if kpoints.json exists
(replacing it is the user's call) or if only the reference passes (extend the scan).

The energy criterion is per atom (CLAUDE.md, 1 meV/atom); on a ~650-870 atom cell that is
~0.7-0.9 eV of total energy, so the band-edge criterion does the real work. The
total-energy difference is also reported.

Cost: every point is a full hybrid SCF of the whole supercell, and the exchange cost grows
with the number of k-points (pairs of k and q). The default scan stops at 4x3x2 on the LPO
cell; denser points only after the cheaper ones have given time and memory numbers. Submit
the Gamma point alone first (--kspacings 0.5) as the smoke test: it is a real point of the
scan, so nothing has to be deleted afterwards.
"""
import argparse
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root: utils.py
import utils  # noqa: E402

DRIVER = Path(__file__).resolve()
IDENTITY_KEYS = ('task', 'host', 'name', 'settings', 'k_grid', 'structure', 'source_sha256',
                 'reference_sha256', 'spin_polarized', 'initial_scaled_spins')
# Coarse -> dense. On the LPO 3x3x3 cell (|b| = 0.43, 0.35, 0.20 1/A): 1x1x1, 2x2x1, 3x2x2,
# 3x3x2 (1/7, the reference default), 4x3x2. Kept short: every point is a hybrid SCF.
DEFAULT_KSPACINGS = (0.5, 0.25, 0.2, 1/7, 0.12)
CRITERIA = dict(energy_meV_per_atom=1.0,   # |E - E_ref| / N_atoms
                band_edge_eV=0.02)         # HOMO, LUMO (absolute) and gap, per spin channel
NEIGHBOUR_SHELL_A = 3.0                    # Li_i shell for the localization numbers (as step 3)
# A guess, from the layout of the scf.py memory probes (8 ranks x 24 threads per node, whole
# node: few per-rank copies of the exchange data, after the 500G OOM of job 29938706).
# Replace with the Gamma point's numbers; denser grids will need more time.
DEFAULT_RESOURCES = dict(nodes=2, ntasks=16, cpus_per_task=24, mem='0', time='3-00:00:00')


def grid_label(grid):
    return 'k_' + 'x'.join(map(str, grid))


def scan_dir(host, name, admm):
    return utils.host_dir('kpoints', host)/(name + ('_admm' if admm else ''))


def points_for(cell, spacings):
    """[(spacing, grid)] coarse -> dense, one per distinct grid (largest spacing kept)."""
    points = {}
    for s in sorted(spacings, reverse=True):
        if s <= 0:
            raise SystemExit(f'--kspacings: {s} is not a positive spacing (1/A).')
        points.setdefault(tuple(utils.k_grid(cell, s)), s)
    return [(s, list(g)) for g, s in points.items()]


def prepare(args):
    level = utils.load_level('HSE06', args.admm)
    settings = dict(level['settings'], optimize_cell=False)   # as relax_pdos: supercell fixed
    sdir, gen = utils.structure_set(args.host)
    name = args.defect
    structure, record, li_index, source = utils.step1_structure(sdir, gen, name)
    species, cell = structure['species'], structure['cell_vectors_A']
    # Same level as the host relaxation, except the k-spacing (what the scan varies)
    mismatch = utils.level_mismatches(gen, settings, settings['kspacing_inv_A'])
    mismatch.pop('kspacing', None)
    if mismatch and not args.allow_level_mismatch:
        raise SystemExit(
            f'The structure set was built on {gen["host_structure"]["relax_folder"]}, at another '
            f'level than this scan: {mismatch}. Use the matching flags (e.g. --admm), or '
            '--allow-level-mismatch if this is intended.')
    spin = li_index is not None
    shell = [] if li_index is None else utils.neighbours(structure, li_index, NEIGHBOUR_SHELL_A)
    formula, units = utils.formula(species)
    base = scan_dir(args.host, name, args.admm)

    prepared = []
    for spacing, grid in points_for(cell, args.kspacings or DEFAULT_KSPACINGS):
        out = base/grid_label(grid)
        if (out/'summary.json').is_file() and utils.read_json(out/'summary.json').get('completed'):
            print(f'{grid_label(grid):12s} spacing {spacing:.4f} 1/A: already completed, skipped')
            continue
        old = utils.read_json(out/'plan.json') if (out/'plan.json').is_file() else None
        plan = dict(
            task='kpoint_scan', host=args.host, name=name, settings=settings,
            admm=level['admm'], reference=level['reference'],
            reference_sha256=level['reference_sha256'], level_mismatches=mismatch,
            k_grid=grid, n_kpoints=math.prod(grid), kspacing_inv_A=spacing,
            kspacing_rule='n_i = ceil(|b_i| / spacing), |b_i| with 2pi, Gamma-centred '
                          '(utils.k_grid)',
            reciprocal_lengths_inv_A=utils.reciprocal_lengths(cell),
            spin_polarized=spin,
            initial_scaled_spins=[0.0]*(len(species)-1)+[1.0] if spin else None,
            interstitial_index=li_index,
            li_shell=[dict(atom=j, species=species[j], distance_A=round(d, 4)) for j, d in shell],
            geometry='unrelaxed step-1b structure (fixed)',
            source=str(source), source_sha256=record['sha256'],
            generation_sha256=utils.digest(sdir/'generation.json'),
            host_structure=gen['host_structure'], site=record if spin else None,
            formula=formula, formula_units=units, n_atoms=len(species), structure=structure,
            min_image_distance_A=utils.min_image_distance(cell),
            resources=utils.resources_from(args, old['resources'] if old else DEFAULT_RESOURCES),
            driver=str(DRIVER))
        if old:
            changed = [k for k in IDENTITY_KEYS if old.get(k) != plan[k]]
            if changed:
                raise RuntimeError(f'{out} was prepared with different {changed}; a scan with '
                                   'other settings goes to a new folder (CLAUDE.md).')
            plan['prepared_utc'] = old['prepared_utc']
        elif out.exists() and any(out.iterdir()):
            raise RuntimeError(f'{out} is not empty but has no plan.json; refusing to touch it.')
        else:
            plan['prepared_utc'] = utils.utc_now()
        utils.write_json(out/'plan.json', plan)
        utils.write_jobfile(out, DRIVER, f'KPT_{args.host}_{base.name}_{grid_label(grid)}',
                            plan['resources'])
        prepared.append(out)
        print(f'{grid_label(grid):12s} spacing {spacing:.4f} 1/A, {plan["n_kpoints"]:4d} k-points'
              f' (full grid)')

    if not prepared:
        print('Every point is already completed; run check.')
        return prepared
    r = utils.read_json(prepared[0]/'plan.json')['resources']
    print(f'\n{name}: {len(species)} atoms, '
          + (f'spin-polarized, Li_i = atom {li_index}' if spin else 'spin-unpolarized')
          + f'; {settings["functional"]}, {settings["basis_set"]}, '
            f'{"ADMM" if args.admm else "full exact exchange"}, '
            f'{settings["electronic_smearing_K"]} K, SCF tol {settings["SCF_tolerance"]}; '
            f'fixed unrelaxed geometry')
    if mismatch:
        print(f'WARNING: level differs from the host relaxation: {mismatch}')
    print(f'Resources per job: {r["nodes"]} node(s), {r["ntasks"]} ranks x {r["cpus_per_task"]} '
          f'threads, mem {r["mem"]}, {r["time"]}; {len(prepared)} job(s) in '
          f'{base.relative_to(utils.ROOT)}')
    return prepared


def submit(args):
    for out in prepare(args):
        utils.submit(out, args.account, args.objective, DRIVER)
    utils.refresh_run_log()


# ---------------------------------------------------------------- convergence (stdlib)

def load_points(base):
    """[(folder, plan, summary or None)] of the prepared points, coarse -> dense."""
    points = []
    for f in sorted(base.glob('k_*')):
        if (f/'plan.json').is_file():
            summary = f/'summary.json'
            s = utils.read_json(summary) if summary.is_file() else None
            points.append((f, utils.read_json(f/'plan.json'),
                           s if s and s.get('completed') else None))
    if not points:
        raise SystemExit(f'No prepared points in {base.relative_to(utils.ROOT)}.')
    first = points[0][1]
    for f, plan, _ in points[1:]:
        diff = [k for k in ('settings', 'source_sha256', 'reference_sha256', 'spin_polarized',
                            'initial_scaled_spins') if plan[k] != first[k]]
        if diff:
            raise SystemExit(f'{f.name} differs from {points[0][0].name} in {diff}: not one scan.')
    # spacing decreasing == every n_i non-decreasing (one cell, one rounding rule)
    return sorted(points, key=lambda p: (-p[1]['kspacing_inv_A'], p[1]['n_kpoints']))


def edge_values(summary):
    """{(channel, quantity): eV} compared between points: absolute HOMO, LUMO, and gap."""
    values = {}
    for ch, e in summary['band_edges'].items():
        values[(ch, 'homo_abs_eV')] = e['homo_abs_eV']
        values[(ch, 'lumo_abs_eV')] = e['lumo_abs_eV']
        values[(ch, 'gap_eV')] = e['lumo_abs_eV'] - e['homo_abs_eV']
    return values


def analyse(points):
    """Differences of every completed point from the densest one, and the verdict."""
    done = [(f, p, s) for f, p, s in points if s]
    ref = done[-1][2]
    n = ref['n_atoms']
    ref_edges = edge_values(ref)
    rows = []
    for f, p, s in done:
        edges = edge_values(s)
        d_edge = {f'{ch}:{q}': edges[(ch, q)] - v for (ch, q), v in ref_edges.items()}
        row = dict(folder=f.name, k_grid=p['k_grid'], kspacing_inv_A=p['kspacing_inv_A'],
                   n_kpoints=p['n_kpoints'], n_irreducible_kpoints=s['n_irreducible_kpoints'],
                   E_total_eV=s['E_total_eV'],
                   dE_total_eV=s['E_total_eV']-ref['E_total_eV'],
                   dE_meV_per_atom=1000*abs(s['E_total_eV']-ref['E_total_eV'])/n,
                   band_edge_differences_eV=d_edge,
                   max_band_edge_difference_eV=max(abs(x) for x in d_edge.values()),
                   total_moment_muB=s['total_moment_muB'],
                   li_i_moment_muB=s.get('li_i_moment_muB'),
                   moment_fraction_in_shell=s.get('moment_fraction_in_shell'),
                   scf_wall_s=s['scf_wall_s'])
        passes = dict(energy=row['dE_meV_per_atom'] <= CRITERIA['energy_meV_per_atom'],
                      band_edges=row['max_band_edge_difference_eV'] <= CRITERIA['band_edge_eV'])
        row.update(passes=passes, all_pass=all(passes.values()))
        rows.append(row)
    # coarsest point from which every denser point passes; the reference passes trivially
    converged = None
    for i in range(len(rows)-1, -1, -1):
        if not rows[i]['all_pass']:
            break
        converged = i
    return rows, (None if converged is None or converged == len(rows)-1 else rows[converged])


def check(args):
    base = scan_dir(args.host, args.defect, args.admm)
    points = load_points(base)
    receipts = {f: utils.read_json(f/'submissions.json') if (f/'submissions.json').is_file()
                else [] for f, _, _ in points}
    states = utils.sacct_states({j['job_id'] for h in receipts.values() for j in h}) or {}
    for f, plan, s in points:
        last = receipts[f][-1] if receipts[f] else None
        slurm = ','.join(states.get(last['job_id'], [])) if last else ''
        stage = (f/'stage.status').read_text().strip() if (f/'stage.status').is_file() else ''
        print(f'{f.name:12s} job {last["job_id"] if last else "-":>9s} {slurm or "-":10s} '
              f'{stage or "(not started)"}')

    complete = [p for p in points if p[2]]
    if len(complete) < 2:
        print('\nFewer than two completed points: nothing to compare yet.')
        return
    rows, converged = analyse(points)
    spin = points[0][1]['spin_polarized']
    print(f'\nDifferences from the densest completed point, {rows[-1]["folder"]} '
          f'(criteria: {CRITERIA}):')
    print(f'{"grid":12s} {"s (1/A)":>8s} {"nk_irr":>6s} {"dE/atom meV":>11s} {"dE tot eV":>10s} '
          f'{"max dEdge eV":>12s} {"moment":>7s} '
          f'{"Li_i mu":>7s} {"shell":>5s} {"SCF h":>6s}  pass')
    for r in rows:
        li = r['li_i_moment_muB']
        sh = r['moment_fraction_in_shell']
        print(f'{r["folder"]:12s} {r["kspacing_inv_A"]:8.4f} {r["n_irreducible_kpoints"]:6d} '
              f'{r["dE_meV_per_atom"]:11.3f} {r["dE_total_eV"]:+10.4f} '
              f'{r["max_band_edge_difference_eV"]:12.4f} {r["total_moment_muB"]:+7.3f} '
              f'{"" if li is None else f"{li:+.3f}":>7s} {"" if sh is None else f"{sh:.2f}":>5s} '
              f'{r["scf_wall_s"]/3600:6.2f}  '
              + ('ref' if r is rows[-1] else 'ok' if r['all_pass'] else
                 'fails: '+', '.join(k for k, ok in r['passes'].items() if not ok)))
    if spin:
        print('Moments (shown, not a criterion): ~1 muB with most of it on Li_i + shell = localized electron; a moment '
              'spread over the cell (small shell fraction) = electron in the host CB, which is '
              'what makes the k-grid matter.')

    pending = [f.name for f, _, s in points if not s]
    if pending:
        print(f'\nStill to complete: {", ".join(pending)}. convergence.json is written once '
              'every prepared point is done.')
        return
    verdict = (f'{converged["folder"]} (spacing {converged["kspacing_inv_A"]:.4f} 1/A)'
               if converged else 'no point coarser than the reference; extend the scan to '
                                 'denser grids')
    record = dict(
        host=args.host, name=args.defect, admm=bool(args.admm), analysed_utc=utils.utc_now(),
        criteria=CRITERIA,
        reference_point=rows[-1]['folder'], spin_polarized=spin,
        source=points[0][1]['source'], source_sha256=points[0][1]['source_sha256'],
        fixed_settings=points[0][1]['settings'], points=rows,
        converged_point=converged['folder'] if converged else None,
        converged_kspacing_inv_A=converged['kspacing_inv_A'] if converged else None,
        rule='coarsest point from which every denser point meets all criteria vs the densest')
    # derived from the points' summaries, so rewritten by every check (not a calculation output)
    conv_path = base/'convergence.json'
    utils.write_json(conv_path, record)
    print(f'\nWrote {conv_path.relative_to(utils.ROOT)}. Converged: {verdict}.')
    if args.publish:
        publish(args, record, conv_path)


def publish(args, record, conv_path):
    target = utils.host_dir('kpoints', args.host)/'kpoints.json'
    if target.is_file():
        raise SystemExit(f'{target.relative_to(utils.ROOT)} already exists; replacing a '
                         'published k-spacing is the user\'s decision (CLAUDE.md).')
    if not record['converged_point']:
        raise SystemExit('Nothing to publish: only the densest point passes.')
    spacing = record['converged_kspacing_inv_A']
    # utils.kspacing compares basis, mesh and smearing only, not exact exchange: an ADMM scan
    # is recorded as such in fixed_settings, and the published spacing is meant for that level.
    point = next(r for r in record['points'] if r['folder'] == record['converged_point'])
    utils.write_json(target, dict(
        kspacing_inv_A=spacing,
        fixed_settings={k: v for k, v in record['fixed_settings'].items() if k != 'kspacing_inv_A'},
        scan=dict(cell=f'{args.defect} (step-1b supercell, unrelaxed)', host=args.host,
                  name=args.defect, source=record['source'], source_sha256=record['source_sha256'],
                  k_grid_on_scan_cell=point['k_grid'], reference_point=record['reference_point'],
                  convergence=str(conv_path.relative_to(utils.ROOT)),
                  convergence_sha256=utils.digest(conv_path)),
        criteria=record['criteria'], published_utc=utils.utc_now(),
        published_by=utils.submitted_by()))
    print(f'Published {spacing:.4f} 1/A to {target.relative_to(utils.ROOT)}.')
    _, gen = utils.structure_set(args.host)
    host_plan = utils.ROOT/gen['host_structure']['relax_folder']/'plan.json'
    if host_plan.is_file():
        host_s = utils.read_json(host_plan)['kspacing_inv_A']
        if not math.isclose(host_s, spacing, rel_tol=1e-9):
            print(f'NOTE: the host relaxation behind this structure set used {host_s:.4f} 1/A. '
                  'relax_pdos.py will flag the k-spacing as a level mismatch (it requires '
                  '--allow-level-mismatch). If that spacing is also converged in this scan, '
                  'not publishing keeps every run at it.')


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
        config = q.BulkConfiguration(
            bravais_lattice=q.UnitCell(*(row*q.Angstrom for row in cell)),
            elements=[elements[sym] for sym in species],
            fractional_coordinates=np.asarray(plan['structure']['fractional_coordinates']))
        utils.attach_calculator(q, config, s, plan['k_grid'], spin=plan['spin_polarized'],
                                initial_scaled_spins=plan['initial_scaled_spins'])

        status(f'RUNNING: SCF of {plan["name"]}, k {"x".join(map(str, plan["k_grid"]))}')
        t0 = time.time()
        energy = q.TotalEnergy(config)
        e_total = float(energy.evaluate().inUnitsOf(q.eV))     # runs the SCF
        scf_wall = time.time() - t0
        e_zero_q = energy.alternativeEnergies().get('Zero-Broadening-Energy')
        e_zero = float(e_zero_q.inUnitsOf(q.eV)) if e_zero_q is not None else e_total

        # Band edges per spin channel from the KS levels on the SCF grid
        status('RUNNING: eigenvalues')
        eig = q.Eigenvalues(config)
        levels = np.asarray(eig.eigenvalues(spin=q.Spin.All).inUnitsOf(q.eV))
        if levels.ndim == 2:   # one spin
            levels = levels[None]
        fermi = float(eig.energyZero().inUnitsOf(q.eV))
        channels = spins if plan['spin_polarized'] else (('both', None),)
        edges = {}
        for (ch, _), e in zip(channels, levels):
            homo, lumo = float(e[e < 0].max()), float(e[e > 0].min())
            edges[ch] = dict(homo_vs_fermi_eV=homo, lumo_vs_fermi_eV=lumo,
                             homo_abs_eV=homo+fermi, lumo_abs_eV=lumo+fermi)
        n_irr = len(np.asarray(eig.irreducibleKpoints()))

        status('RUNNING: Mulliken populations')
        m = q.MullikenPopulation(config)
        if plan['spin_polarized']:
            up, down = (np.asarray(m.atoms(spin=sp), dtype=float) for _, sp in spins)
        else:
            up = down = np.asarray(m.atoms(spin=q.Spin.Sum), dtype=float)/2
        moment = up - down
        localization = {}
        if li is not None:
            shell = [li] + [a['atom'] for a in plan['li_shell']]
            total_abs = float(np.abs(moment).sum())
            localization = dict(
                li_i_moment_muB=float(moment[li]), shell_moment_muB=float(moment[shell].sum()),
                moment_fraction_in_shell=(float(np.abs(moment[shell]).sum())/total_abs
                                          if total_abs > 1e-6 else None))

        save_json('summary.json', dict(
            completed=True, task=plan['task'], host=plan['host'], name=plan['name'],
            geometry=plan['geometry'], n_atoms=len(species), interstitial_index=li,
            spin_polarized=plan['spin_polarized'], k_grid=plan['k_grid'],
            kspacing_inv_A=plan['kspacing_inv_A'], n_irreducible_kpoints=n_irr,
            E_total_eV=e_total, E_zero_eV=e_zero,
            fermi_level_absolute_eV=fermi, band_edges=edges,
            total_moment_muB=float(moment.sum()), moment_muB=moment.tolist(), **localization,
            scf_wall_s=scf_wall, total_wall_s=time.time()-t0, settings=s,
            resources=plan['resources'], plan_sha256=utils.digest(plan_path),
            job_id=os.environ.get('SLURM_JOB_ID'), finished_utc=utils.utc_now()))
        status(f'COMPLETED: E {e_total:.6f} eV, SCF {scf_wall/3600:.2f} h, '
               f'moment {float(moment.sum()):+.3f} muB')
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
    ap.add_argument('--defect', help='one structure of the step-1b set: Li_i_NN or pristine')
    ap.add_argument('--kspacings', type=float, nargs='+',
                    help='k-spacings in 1/A (default: '
                         + ' '.join(f'{s:.4g}' for s in DEFAULT_KSPACINGS) + ')')
    ap.add_argument('--publish', action='store_true',
                    help='check: write the converged spacing to results/<host>/kpoints.json')
    ap.add_argument('--plan', help='run: the plan.json to execute (job.sh passes it)')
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
    if not args.host or not args.defect:
        ap.error('--host and --defect are required')
    {'prepare': prepare, 'submit': submit, 'check': check}[args.command](args)


if __name__ == '__main__':
    main()
