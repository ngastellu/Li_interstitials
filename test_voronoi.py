from pymatgen.core import Structure
from pymatgen.analysis.defects.generators import VoronoiInterstitialGenerator

# 1. Load your bulk host structure
structure = Structure.from_file("SD_Li2PO2N_Table1.cif")

# 2. Initialize the generator (optional tolerance parameters)
generator = VoronoiInterstitialGenerator(
    clustering_tol=0.55,  # Tolerance for clustering nearby Voronoi vertices (Å)
    min_dist=0.9,         # Minimum allowed distance to host atoms (Å)
    stol=0.32             # Site tolerance for symmetry equivalence
)

# 3. Generate Interstitial defect objects for a specific species (e.g., "Li" or ["Li"])
interstitials = list(generator.generate(structure, ["Li"]))

for defect in interstitials:
    print(f"Defect name: {defect.name}")
    print(f"Fractional coords: {defect.site.frac_coords}")
    
    # Generate a supercell containing the defect (e.g., 2x2x2)
    defect_supercell = defect.get_supercell_structure(sc_mat=[[2, 0, 0], [0, 2, 0], [0, 0, 2]])

print(type(defect))
