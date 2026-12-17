"""Structure input/output shared by the step-1 scripts.

Structures are utils structure dicts {species, cell_vectors_A, fractional_coordinates}.
pymatgen is imported only inside the functions that need it (CIF input, conversion), so
relax_host.py can use this module under plain python3 for .extxyz input.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root: utils.py
import utils  # noqa: E402

HERE = Path(__file__).resolve().parent
HOSTS = HERE/'hosts'
SUFFIXES = ('.cif', '.extxyz', '.xyz')


def default_host_file(host):
    """hosts/<host>.{cif,extxyz,xyz}: the only such file, else ask for --structure."""
    found = [HOSTS/(host+s) for s in SUFFIXES if (HOSTS/(host+s)).is_file()]
    if len(found) != 1:
        raise ValueError(f'{"No" if not found else "Several"} hosts/{host}.{{cif,extxyz,xyz}} '
                         f'found{": "+", ".join(p.name for p in found) if found else ""}; '
                         'pass --structure.')
    return found[0]


def read_structure_file(path):
    """Structure dict from .extxyz/.xyz (stdlib; needs a Lattice= header) or .cif (pymatgen)."""
    path = Path(path)
    if path.suffix.lower() in ('.extxyz', '.xyz'):
        return utils.read_extxyz(path)
    if path.suffix.lower() == '.cif':
        try:
            from pymatgen.core import Structure
        except ImportError:
            raise SystemExit('Reading a CIF needs pymatgen: run this with ~/esw_env/bin/python.')
        return from_pymatgen(Structure.from_file(str(path)))
    raise ValueError(f'{path}: unsupported format; use {", ".join(SUFFIXES)}')


def from_pymatgen(structure):
    if not structure.is_ordered:
        raise ValueError('disordered structure (partial occupancies); order it first')
    return dict(species=[site.specie.symbol for site in structure],
                cell_vectors_A=structure.lattice.matrix.tolist(),
                fractional_coordinates=structure.frac_coords.tolist())


def to_pymatgen(d):
    from pymatgen.core import Lattice, Structure
    return Structure(Lattice(d['cell_vectors_A']), d['species'], d['fractional_coordinates'])


def relaxed_host(host, folder='host_relax'):
    """(structure dict, provenance) of a completed relax_host.py run."""
    rdir = utils.host_dir('structures', host)/folder
    summary_path = rdir/'summary.json'
    if not summary_path.is_file() or not utils.read_json(summary_path).get('completed'):
        raise SystemExit(f'{summary_path.relative_to(utils.ROOT)} is missing or not completed: '
                         'run relax_host.py (step 1a) first.')
    summary = utils.read_json(summary_path)
    structure = dict(species=summary['species'], cell_vectors_A=summary['cell_vectors_A'],
                     fractional_coordinates=summary['fractional_coordinates'])
    plan = utils.read_json(rdir/'plan.json')
    provenance = dict(relax_folder=str(rdir.relative_to(utils.ROOT)),
                      summary_sha256=utils.digest(summary_path),
                      functional=plan['settings']['functional'],
                      exact_exchange=plan['settings'].get('exact_exchange'),
                      k_grid=plan['k_grid'], job_id=summary.get('job_id'),
                      input_structure=plan['source'], input_sha256=plan['source_sha256'])
    return structure, provenance
