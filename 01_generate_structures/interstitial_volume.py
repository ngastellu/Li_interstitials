"""Geometric size of an interstitial site in a host structure, three ways.

Each function takes the host Structure and the interstitial PeriodicSite (e.g. the `.site`
of an Interstitial from VoronoiInterstitialGenerator, which lies on the host lattice). The
host is copied, stripped of oxidation states and gets the site's species inserted at index 0;
the caller's structure is never modified.

- free_sphere_radius / free_sphere_volume: largest sphere centred on the site that touches
  no host ion, min(d_j - r_j) over neighbours j with ionic radii r_j.
- voronoi_volume: Voronoi cell of the inserted atom (plain, not radical: faces bisect the
  bonds, so it ignores the anion size; use it to rank sites, not as a physical volume).
- cage_volume: convex hull of the coordinating anions found by CrystalNN.

All three are taken on the unrelaxed host.

    from interstitial_volume import free_sphere_volume, voronoi_volume, cage_volume
"""
import math

import numpy as np
from pymatgen.analysis.local_env import CrystalNN, VoronoiNN
from scipy.spatial import ConvexHull, QhullError

# Shannon ionic radii (Å) for 4-fold coordination, Li-P-O-N chemistry
SHANNON_IV = {'Li': 0.59, 'P': 0.17, 'O': 1.38, 'N': 1.46}


def _with_site(structure, site):
    """Copy of the host with the interstitial species inserted at index 0."""
    s = structure.copy()
    s.remove_oxidation_states()
    s.insert(0, site.specie.symbol, site.frac_coords)
    return s


def free_sphere_radius(structure, site, radii=SHANNON_IV, cutoff=4.0):
    """Radius (Å) of the largest sphere centred on the site that overlaps no host ion.

    Negative when the site already lies inside an ion's radius.
    """
    s = _with_site(structure, site)
    nbrs = s.get_neighbors(s[0], cutoff)
    if not nbrs:
        raise ValueError(f'no host atom within {cutoff} Å of the site; raise cutoff')
    missing = {n.specie.symbol for n in nbrs} - set(radii)
    if missing:
        raise KeyError(f'no ionic radius for {sorted(missing)}; pass radii=')
    return min(n.nn_distance - radii[n.specie.symbol] for n in nbrs)


def free_sphere_volume(structure, site, radii=SHANNON_IV, cutoff=4.0):
    """Volume (Å³) of the free sphere; 0 if the site overlaps a host ion."""
    r = free_sphere_radius(structure, site, radii, cutoff)
    return 4/3*math.pi*max(r, 0.0)**3


def voronoi_volume(structure, site):
    """Volume (Å³) of the Voronoi cell of the inserted atom, summed over its face pyramids."""
    s = _with_site(structure, site)
    poly = VoronoiNN(compute_adj_neighbors=False).get_voronoi_polyhedra(s, 0)
    return sum(face['volume'] for face in poly.values())


def cage_volume(structure, site, anions=('O', 'N')):
    """Volume (Å³) of the polyhedron spanned by the anions coordinating the site (CrystalNN).

    NaN when fewer than 4 anions coordinate the site, or when they are coplanar (no enclosed
    volume, e.g. a trigonal-planar site).
    """
    s = _with_site(structure, site)
    pts = np.array([n['site'].coords for n in CrystalNN().get_nn_info(s, 0)
                    if n['site'].specie.symbol in anions])
    if len(pts) < 4:
        return math.nan
    try:
        return ConvexHull(pts).volume
    except QhullError:
        return math.nan
