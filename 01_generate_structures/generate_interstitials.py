"""Step 1b: interstitial Li sites of a relaxed host and their 3x3x3 supercells (pymatgen).

    ~/esw_env/bin/python generate_interstitials.py --host LPO --objective "..." [--dry-run]
        [--relax-folder host_relax] [--species Li]
        [--clustering-tol 0.5] [--min-dist 0.9] [--ltol 0.2] [--stol 0.3] [--angle-tol 5]

Reads the host from results/<host>/<relax-folder>/summary.json (step 1a, relax_host.py) and
finds the symmetry-inequivalent interstitial sites with
pymatgen.analysis.defects.generators.VoronoiInterstitialGenerator (the flags are its
arguments; defaults are the library's). Each site becomes a utils.SUPERCELL (3x3x3) supercell
of the relaxed host with one Li in the central cell, appended after the host atoms, so atom i
of a defect cell is atom i of the pristine cell.

Writes into 01_generate_structures/results/<host>/ (refuses if a set is already there):
host.extxyz (the relaxed unit cell used), pristine.{extxyz,cif}, Li_i_NN.{extxyz,cif} per
site (.extxyz is what step 3 reads; .cif is for viewing only: CifWriter groups atoms by
element, so the interstitial is not last there), and generation.json: provenance,
generator settings, supercell, and per site the multiplicity, coordinates, nearest host atoms,
distance to the nearest other site, and the geometric volumes of interstitial_volume.py (on
the unrelaxed host unit cell). --dry-run prints the site table and writes nothing.
rank_interstitials.py ranks the sites by one of those volumes.
"""
import argparse
import importlib.metadata
import math
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root: utils.py
import utils  # noqa: E402
from structures import from_pymatgen, relaxed_host, to_pymatgen  # noqa: E402

# Library noise, dozens of lines per site: interstitial_volume.py strips oxidation states on
# purpose, so CrystalNN falls back to covalent radii (its documented behaviour); pymatgen's
# own gcd deprecation.
for pattern in ('CrystalNN: cannot locate', 'No oxidation states specified', 'gcd is deprecated'):
    warnings.filterwarnings('ignore', message=pattern)

DRIVER = Path(__file__).resolve()
NEIGHBOUR_CUTOFF_A = 3.5     # nearest host atoms listed per site
CLOSE_SITES_A = 1.0          # sites closer than this will most likely relax to one minimum
VOLUME_KEYS = {'free_sphere': 'free_sphere_volume_A3', 'voronoi': 'voronoi_volume_A3',
               'cage': 'cage_volume_A3'}


def add_generator_arguments(ap):
    """VoronoiInterstitialGenerator settings; None = the library default."""
    ap.add_argument('--species', default='Li', help='inserted species (default Li)')
    ap.add_argument('--clustering-tol', type=float, help='Voronoi-node clustering tolerance (A)')
    ap.add_argument('--min-dist', type=float, help='minimum distance to host atoms (A)')
    ap.add_argument('--ltol', type=float, help='StructureMatcher lattice tolerance')
    ap.add_argument('--stol', type=float, help='StructureMatcher site tolerance')
    ap.add_argument('--angle-tol', type=float, help='StructureMatcher angle tolerance (deg)')


def generator_settings(args):
    from pymatgen.analysis.defects.generators import VoronoiInterstitialGenerator
    import inspect
    defaults = {k: p.default for k, p in
                inspect.signature(VoronoiInterstitialGenerator.__init__).parameters.items()
                if p.default is not inspect.Parameter.empty}
    given = dict(clustering_tol=args.clustering_tol, min_dist=args.min_dist, ltol=args.ltol,
                 stol=args.stol, angle_tol=args.angle_tol)
    return {k: (v if v is not None else defaults[k]) for k, v in given.items()}


def find_sites(host, species, settings):
    """Symmetry-inequivalent interstitial sites (pymatgen Interstitial objects)."""
    from pymatgen.analysis.defects.generators import VoronoiInterstitialGenerator
    return list(VoronoiInterstitialGenerator(**settings).generate(host, [species]))


def host_anions(host):
    """Elements with a negative oxidation state in the most likely assignment (e.g. O, N in
    Li2PO2N): the ions that build the coordination cage of an interstitial cation."""
    guesses = host.composition.reduced_composition.oxi_state_guesses(max_sites=-1)
    if not guesses:
        raise ValueError('no charge-balanced oxidation states for the host; cannot pick anions')
    return tuple(sorted(el for el, ox in guesses[0].items() if ox < 0))


def describe_sites(host, sites):
    """Per-site descriptors on the unrelaxed host unit cell (JSON-ready, None for n/a)."""
    from interstitial_volume import (SHANNON_IV, cage_volume, free_sphere_radius,
                                     free_sphere_volume, voronoi_volume)
    anions = host_anions(host)
    rows = []
    for i, d in enumerate(sites):
        site = d.site
        notes = []
        try:
            radius = free_sphere_radius(host, site)
            sphere = free_sphere_volume(host, site)
        except KeyError as error:   # an element without a Shannon radius in SHANNON_IV
            radius = sphere = None
            notes.append(f'free sphere: {error.args[0]}')
        cage = cage_volume(host, site, anions=anions)
        neighbours = sorted(host.get_sites_in_sphere(site.coords, NEIGHBOUR_CUTOFF_A),
                            key=lambda n: n.nn_distance)
        others = [min(host.lattice.get_all_distances(
                      site.frac_coords, [e.frac_coords for e in o.equivalent_sites])[0])
                  for j, o in enumerate(sites) if j != i]
        nearest_other = min(others) if others else None
        if nearest_other is not None and nearest_other < CLOSE_SITES_A:
            notes.append(f'another site lies {nearest_other:.2f} A away: they will likely relax '
                         'to the same minimum')
        rows.append(dict(
            name=f'{d.site.specie.symbol}_i_{i:02d}',
            unitcell_frac_coords=[float(x) for x in site.frac_coords % 1.0],
            multiplicity=int(d.multiplicity),
            min_host_distance_A=float(neighbours[0].nn_distance) if neighbours else None,
            neighbours=[[n.specie.symbol, round(float(n.nn_distance), 4)] for n in neighbours],
            nearest_other_site_A=nearest_other,
            free_sphere_radius_A=radius, free_sphere_volume_A3=sphere,
            voronoi_volume_A3=float(voronoi_volume(host, site)),
            cage_volume_A3=None if math.isnan(cage) else float(cage),
            notes=notes))
    meta = dict(cage_anions=list(anions), shannon_radii_A=SHANNON_IV,
                neighbour_cutoff_A=NEIGHBOUR_CUTOFF_A)
    return rows, meta


def fmt(value, spec='.2f'):
    return 'n/a' if value is None else format(value, spec)


def print_sites(rows):
    print(f'{"site":9s} {"mult":>4s} {"d_min":>6s} {"r_free":>6s} {"V_free":>7s} {"V_vor":>7s} '
          f'{"V_cage":>7s} {"d_site":>6s}  nearest host atoms')
    for r in rows:
        near = ', '.join(f'{s} {d:.2f}' for s, d in r['neighbours'][:4])
        print(f'{r["name"]:9s} {r["multiplicity"]:4d} {fmt(r["min_host_distance_A"]):>6s} '
              f'{fmt(r["free_sphere_radius_A"]):>6s} {fmt(r["free_sphere_volume_A3"]):>7s} '
              f'{fmt(r["voronoi_volume_A3"]):>7s} {fmt(r["cage_volume_A3"]):>7s} '
              f'{fmt(r["nearest_other_site_A"]):>6s}  {near}')
        for note in r['notes']:
            print(f'{"":9s} note: {note}')
    print('Distances in A, volumes in A^3 (unrelaxed host). d_site: nearest other site.')


def central(frac, sc):
    """Fractional coordinates in a sc supercell of a unit-cell point, in the central cell."""
    wrapped = [f % 1.0 for f in frac]
    wrapped = [0.0 if f > 1-1e-6 else f for f in wrapped]   # 0.9999999 is the cell boundary
    return [(f + n//2)/n for f, n in zip(wrapped, sc)]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--host', required=True, help='host label, e.g. LPO')
    ap.add_argument('--relax-folder', default='host_relax',
                    help='step-1a folder in results/<host>/ (default host_relax)')
    ap.add_argument('--objective', help='one sentence: why this structure set (RUN_LOG.md)')
    ap.add_argument('--dry-run', action='store_true', help='print the sites, write nothing')
    add_generator_arguments(ap)
    args = ap.parse_args()

    from pymatgen.io.cif import CifWriter

    out = utils.host_dir('structures', args.host)
    structure, provenance = relaxed_host(args.host, args.relax_folder)
    host = to_pymatgen(structure)
    settings = generator_settings(args)
    sites = find_sites(host, args.species, settings)
    if not sites:
        raise SystemExit('The generator found no interstitial site; loosen --min-dist?')
    rows, meta = describe_sites(host, sites)
    sc = list(utils.SUPERCELL)
    supercell = host*sc
    n_host = len(supercell)
    sc_cell = supercell.lattice.matrix.tolist()
    print(f'Host {args.host}: {host.composition.reduced_formula}, {len(host)} atoms/cell, from '
          f'{provenance["relax_folder"]}; {len(sites)} inequivalent {args.species} sites')
    print(f'Supercell {"x".join(map(str, sc))}: {n_host}+1 atoms, minimum image distance '
          f'{utils.min_image_distance(sc_cell):.2f} A')
    print_sites(rows)
    if args.dry_run:
        print('\n--dry-run: nothing written.')
        return

    by = utils.check_objective(args.objective)
    clash = [p.name for p in (out/'generation.json', out/'pristine.extxyz') if p.exists()]
    clash += [p.name for p in out.glob(f'{args.species}_i_*')]
    if clash:
        raise SystemExit(f'{out.relative_to(utils.ROOT)} already holds a structure set '
                         f'({", ".join(sorted(clash)[:4])}...). A new set for this host is a user '
                         'decision (CLAUDE.md, output rules).')

    utils.write_extxyz(out/'host.extxyz', structure, dict(host=args.host))
    pristine = from_pymatgen(supercell)
    utils.write_extxyz(out/'pristine.extxyz', pristine,
                       dict(host=args.host, supercell='x'.join(map(str, sc))))
    CifWriter(supercell).write_file(str(out/'pristine.cif'))
    for r in rows:
        frac = central(r['unitcell_frac_coords'], sc)
        defect = supercell.copy()
        defect.append(args.species, frac)
        utils.write_extxyz(out/(r['name']+'.extxyz'), from_pymatgen(defect),
                           dict(host=args.host, defect=r['name'], interstitial_index=n_host))
        CifWriter(defect).write_file(str(out/(r['name']+'.cif')))
        r.update(file=r['name']+'.extxyz', sha256=utils.digest(out/(r['name']+'.extxyz')),
                 interstitial_index=n_host, supercell_frac_coords=frac)

    utils.write_json(out/'generation.json', dict(
        created_utc=utils.utc_now(), objective=(args.objective or '').strip(), submitted_by=by,
        host=args.host, host_structure=dict(
            provenance, file='host.extxyz', formula=host.composition.reduced_formula,
            n_atoms=len(host), lattice=utils.lattice_parameters(structure['cell_vectors_A'])),
        generator=dict(name='VoronoiInterstitialGenerator', species=args.species,
                       package='pymatgen-analysis-defects '
                               + importlib.metadata.version('pymatgen-analysis-defects'),
                       **settings),
        supercell=dict(matrix=sc, placement='central cell: f_sc = (f + n//2)/n',
                       n_host_atoms=n_host, n_atoms_defect=n_host+1,
                       min_image_distance_A=utils.min_image_distance(sc_cell),
                       lattice=utils.lattice_parameters(sc_cell)),
        pristine=dict(file='pristine.extxyz', sha256=utils.digest(out/'pristine.extxyz')),
        descriptors=dict(meta, on='unrelaxed host unit cell (interstitial_volume.py)'),
        n_structures=len(rows), structures=rows,
        driver=str(DRIVER), driver_sha256=utils.digest(DRIVER)))
    print(f'\nWrote {len(rows)} defect cells + pristine to {out.relative_to(utils.ROOT)}.')
    utils.refresh_run_log()


if __name__ == '__main__':
    main()
