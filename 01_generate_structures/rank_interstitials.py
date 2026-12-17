"""Rank the interstitial sites of a host by the size of their cavity, largest first.

    ~/esw_env/bin/python rank_interstitials.py --host LPO --volume-type voronoi
    ~/esw_env/bin/python rank_interstitials.py --structure hosts/LPO.cif --volume-type cage

--volume-type (definitions in interstitial_volume.py; all on the unrelaxed host):
  free_sphere  volume of the largest sphere centred on the site that touches no host ion
               (Shannon radii): the room actually free for the Li. n/a for elements without a
               radius in SHANNON_IV.
  voronoi      Voronoi cell of the inserted atom. Plain (not radical) Voronoi, so it ignores
               ion sizes: a ranking measure, not a physical volume.
  cage         convex hull of the anions coordinating the site (CrystalNN). n/a when fewer
               than 4 anions coordinate it or they are coplanar.

With --host: ranks the set of results/<host>/generation.json, whose volumes were computed by
generate_interstitials.py on the HSE06-relaxed host, and writes
results/<host>/ranking_<volume-type>.json (derived from generation.json only, so rewriting it
is harmless). With --structure: a preview on any host structure (e.g. hosts/<host>.cif
before step 1a), finding the sites with the same generator flags as
generate_interstitials.py. It prints and writes nothing.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root: utils.py
import utils  # noqa: E402
from generate_interstitials import (VOLUME_KEYS, add_generator_arguments,  # noqa: E402
                                    describe_sites, find_sites, fmt, generator_settings)
from structures import read_structure_file, to_pymatgen  # noqa: E402


def rank(rows, key):
    """(ranked rows, names without a value): descending volume, ties by name."""
    valued = sorted((r for r in rows if r[key] is not None), key=lambda r: (-r[key], r['name']))
    return valued, [r['name'] for r in rows if r[key] is None]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument('--host', help='rank the generated set of this host')
    source.add_argument('--structure', help='preview: find and rank sites on this structure')
    ap.add_argument('--volume-type', required=True, choices=sorted(VOLUME_KEYS),
                    help='how to estimate the volume of each site (see above)')
    add_generator_arguments(ap)
    args = ap.parse_args()
    key = VOLUME_KEYS[args.volume_type]

    if args.host:
        out = utils.host_dir('structures', args.host)
        gen_path = out/'generation.json'
        if not gen_path.is_file():
            raise SystemExit(f'No {gen_path.relative_to(utils.ROOT)}: run '
                             'generate_interstitials.py first, or preview with --structure.')
        generation = utils.read_json(gen_path)
        rows = generation['structures']
        print(f'Host {args.host}: {len(rows)} sites from generation.json '
              f'(relaxed host, {generation["host_structure"]["relax_folder"]})')
    else:
        path = Path(args.structure)
        host = to_pymatgen(read_structure_file(path))
        rows, _ = describe_sites(host, find_sites(host, args.species, generator_settings(args)))
        print(f'Preview on {path.name}: {host.composition.reduced_formula}, {len(host)} atoms; '
              f'{len(rows)} sites (names as generate_interstitials.py would give them on this '
              'structure; nothing is written)')

    ranked, unranked = rank(rows, key)
    others = [k for k in VOLUME_KEYS if k != args.volume_type]
    print(f'\nRanked by {args.volume_type} volume (A^3), largest first:')
    print(f'{"rank":>4s}  {"site":9s} {args.volume_type:>11s}  '
          + '  '.join(f'{k:>11s}' for k in others) + f'  {"mult":>4s} {"d_min":>6s}')
    for i, r in enumerate(ranked, 1):
        print(f'{i:4d}  {r["name"]:9s} {fmt(r[key]):>11s}  '
              + '  '.join(f'{fmt(r[VOLUME_KEYS[k]]):>11s}' for k in others)
              + f'  {r["multiplicity"]:4d} {fmt(r["min_host_distance_A"]):>6s}')
    if unranked:
        print(f'No {args.volume_type} volume (n/a): {", ".join(unranked)}')

    if args.host:
        path = out/f'ranking_{args.volume_type}.json'
        utils.write_json(path, dict(
            host=args.host, volume_type=args.volume_type, key=key,
            generation_sha256=utils.digest(gen_path), created_utc=utils.utc_now(),
            ranking=[dict(rank=i, name=r['name'], file=r['file'], volume_A3=r[key],
                          multiplicity=r['multiplicity']) for i, r in enumerate(ranked, 1)],
            unranked=unranked))
        print(f'\nWrote {path.relative_to(utils.ROOT)}.')


if __name__ == '__main__':
    main()
