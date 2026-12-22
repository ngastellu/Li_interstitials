"""Unit cell of a host + one interstitial site, as an extended XYZ for viewing in OVITO.

    python3 export_site_cell.py --host LPO --site Li_i_05 [Li_i_02 ...|all]
        [--set-dir DIR] [--out DIR] [--no-center]

Standard library only: runs on the workstation, on a copy of the step-1b set (the folder
holding host.extxyz + generation.json; --set-dir, default results/<host>/). The unit cell is
host.extxyz (the relaxed host the sites were found on) and the site is the row's
unitcell_frac_coords in generation.json, so both are consistent. The Li_i is the last atom
and carries the integer column `interstitial` (1 on it, 0 elsewhere).

By default the whole cell is translated (fractional coordinates, modulo 1) so the Li_i sits
at the cell centre (0.5, 0.5, 0.5): sites on a cell face (e.g. LPO Li_i_00, Li_i_08) would
otherwise have their Voronoi polyhedron cut in pieces by the periodic wrapping. Only the cell
origin moves; --no-center keeps the original origin. The shift is in the comment line.

Writes <out>/<site>_unitcell.extxyz (default
~/Desktop/simulation_outputs/Li_interstitials/01_generate_structures/<host>/, user decision
2026-12-22: visualization runs locally, outside the repo). Rewriting is harmless: the files
are derived from generation.json + host.extxyz, whose sha256 are in the comment line.

OVITO recipe (OVITO 3.x GUI; option names from the 3.18 manual)
1. File > Load File: the .extxyz. Lattice= and pbc= set a periodic cell; `interstitial`
   becomes a particle property of that name.
2. Add modification > Voronoi analysis. Leave "Use particle radii" OFF: plain Voronoi, the
   same construction as voronoi_volume in interstitial_volume.py. Tick "Voronoi polyhedra"
   (output). Periodicity comes from the cell. The per-particle "Atomic Volume" of the Li_i
   (Data inspector > Particles, last row) should equal voronoi_volume_A3 in the comment line.
3. Keep only the Li_i's polyhedron: Expression selection, operating on the Voronoi
   polyhedra's mesh regions, expression `Particle.interstitial == 0` (regions reference
   their particle through `Particle`; check the variable list the modifier shows), then
   Delete selected on the same element type.
4. Looks: in the Voronoi polyhedra visual element set "Transparency" (~0.5), "Highlight mesh
   edges"; keep "Wrap at periodic boundaries" on (the manual warns against turning it off).
   Expression selection `interstitial == 1` (particles) > Assign color to mark the Li_i.
   PO4 tetrahedra: Create bonds (pair cutoff P-O ~1.8 A), Select type (P), Coordination
   polyhedra.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root: utils.py
import utils  # noqa: E402

LOCAL_OUTPUTS = Path.home()/'Desktop'/'simulation_outputs'/'Li_interstitials'/'01_generate_structures'


def site_cell(host, row, center=True):
    """(structure dict with the site appended last, fractional shift applied)."""
    site = [f % 1.0 for f in row['unitcell_frac_coords']]
    shift = [0.5 - f for f in site] if center else [0.0, 0.0, 0.0]
    frac = [[(f + s) % 1.0 for f, s in zip(x, shift)]
            for x in host['fractional_coordinates'] + [site]]
    return dict(species=host['species'] + [row['name'].split('_i_')[0]],
                cell_vectors_A=host['cell_vectors_A'], fractional_coordinates=frac), shift


def write_flagged_extxyz(path, structure, info):
    """utils.write_extxyz plus an integer `interstitial` column (1 on the last atom)."""
    cell = structure['cell_vectors_A']
    cart = utils.frac_to_cart(structure['fractional_coordinates'], cell)
    extra = ''.join(f' {k}="{v}"' if isinstance(v, str) else f' {k}={v}' for k, v in info.items())
    lines = [str(len(cart)),
             'Lattice="' + ' '.join(f'{x:.10f}' for row in cell for x in row) + '" '
             'Properties=species:S:1:pos:R:3:interstitial:I:1 pbc="T T T"' + extra]
    last = len(cart) - 1
    lines += [f'{sym:2s} {x:16.10f} {y:16.10f} {z:16.10f} {int(i == last)}'
              for i, (sym, (x, y, z)) in enumerate(zip(structure['species'], cart))]
    Path(path).write_text('\n'.join(lines) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--host', required=True, help='host label, e.g. LPO')
    ap.add_argument('--site', nargs='+', required=True, help='site names (Li_i_NN) or all')
    ap.add_argument('--set-dir', help='folder with host.extxyz + generation.json '
                                      '(default 01_generate_structures/results/<host>/)')
    ap.add_argument('--out', help='output folder (default '
                                  '~/Desktop/simulation_outputs/Li_interstitials/'
                                  '01_generate_structures/<host>/)')
    ap.add_argument('--no-center', action='store_true',
                    help='keep the original cell origin (no shift putting the site at 0.5)')
    args = ap.parse_args()

    set_dir = Path(args.set_dir).expanduser() if args.set_dir else utils.host_dir('structures',
                                                                                  args.host)
    gen_path, host_path = set_dir/'generation.json', set_dir/'host.extxyz'
    for p in (gen_path, host_path):
        if not p.is_file():
            raise SystemExit(f'No {p}: pass --set-dir, the folder of the step-1b set.')
    gen = utils.read_json(gen_path)
    if gen.get('host') != args.host:
        raise SystemExit(f'{gen_path} is the set of host {gen.get("host")!r}, not {args.host!r}.')
    host = utils.read_extxyz(host_path)
    if len(host['species']) != gen['host_structure']['n_atoms']:
        raise SystemExit(f'{host_path}: {len(host["species"])} atoms, generation.json says '
                         f'{gen["host_structure"]["n_atoms"]}.')

    rows = {r['name']: r for r in gen['structures']}
    names = sorted(rows) if args.site == ['all'] else args.site
    unknown = [n for n in names if n not in rows]
    if unknown:
        raise SystemExit(f'Unknown site(s) {", ".join(unknown)}; the set has {", ".join(rows)}.')

    out = Path(args.out).expanduser() if args.out else LOCAL_OUTPUTS/args.host
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        row = rows[name]
        cell, shift = site_cell(host, row, center=not args.no_center)
        path = out/f'{name}_unitcell.extxyz'
        write_flagged_extxyz(path, cell, dict(
            host=args.host, site=name, multiplicity=row['multiplicity'],
            voronoi_volume_A3=round(row['voronoi_volume_A3'], 4),
            frac_shift=' '.join(f'{s:.6f}' for s in shift),
            host_extxyz_sha256=utils.digest(host_path),
            generation_sha256=utils.digest(gen_path)))
        print(f'{name}: mult {row["multiplicity"]}, V_voronoi {row["voronoi_volume_A3"]:.2f} A^3 '
              f'-> {path}')


if __name__ == '__main__':
    main()
