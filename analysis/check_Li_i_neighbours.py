from pathlib import Path
import json


DATADIR = Path('~/Desktop/simulation_outputs/Li_interstitials').expanduser()
HOST = 'LPO'

generation_json = DATADIR / '01_generate_structures' / HOST / 'supercells_with_Li_i' / 'generation.json'
generation_data = json.load(generation_json.open('r'))

defects = generation_data['structures']

for d in defects:
    print(f"{d['name']}: {len(d['neighbours'])}")