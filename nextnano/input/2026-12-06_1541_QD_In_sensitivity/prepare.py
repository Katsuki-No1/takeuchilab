"""Change only the QD alloy of the verified 1541 22% input."""

from copy import deepcopy
import csv
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / '2026-12-05_1541_deep_valence'
sys.path.insert(0, str(HERE.parent / '2026-12-03_InGaN_QD_preliminary'))
import prepare as model


parent = json.loads((PARENT / 'variants.json').read_text(encoding='utf-8'))
control = parent['cases']['1541_qd_in22']
source = PARENT / '1541_qd_in22.nnp'
source_text = source.read_text(encoding='utf-8')
assert model.digest(source) == control['sha256']
material_csv = HERE.parent / '2026-11-03_III-N_material_params' / 'params.csv'
assert model.digest(material_csv) == parent['params_sha256']
snapshot = HERE / 'params_snapshot.csv'
snapshot.write_bytes(material_csv.read_bytes())
with snapshot.open(encoding='utf-8-sig') as stream:
    rows = {row['record_id']: row for row in csv.DictReader(stream)}

model.WL_X = control['geometry']['WL_x']
model.QD_X = control['geometry']['QD_x']
used = set()
original_materials = model.make_materials(rows, used)
assert sorted(used) == control['record_ids']
assert {key: model.derive(value) for key, value in original_materials.items()
        if key != 'Barrier_Al20'} == control['materials']
old_block = model.material_block('QD_In25', control['materials']['QD_In25'])
assert source_text.count(old_block) == 1

cases = {}
for x in (.20, .15, .183):
    label = f'{x * 100:g}'.replace('.', 'p')
    case_name = f'1541_qd_in{label}'
    material_name = f'QD_In{label}'
    model.QD_X = x
    new_materials = model.make_materials(rows, used)
    assert all(new_materials[key] == value for key, value in original_materials.items()
               if key != 'QD_In25')
    changed = model.derive(new_materials['QD_In25'])
    new_block = model.material_block(material_name, changed)
    input_text = source_text.replace(old_block, new_block).replace('QD_In25', material_name)
    assert input_text.replace(new_block, old_block).replace(
        f'binary {{ name = "{material_name}" }}', 'binary { name = "QD_In25" }') == source_text
    path = HERE / f'{case_name}.nnp'
    path.write_text(input_text, encoding='utf-8')
    geometry = dict(control['geometry'], QD_x=x)
    materials = deepcopy(control['materials'])
    del materials['QD_In25']
    materials[material_name] = changed
    cases[case_name] = {'geometry': geometry, 'materials': materials,
                        'record_ids': sorted(used), 'sha256': model.digest(path)}

record = {'source_input': str(source.relative_to(HERE.parent)), 'source_sha256': model.digest(source),
          'params_sha256': model.digest(snapshot), 'temperature_K': 15, 'gamma_states': 6,
          'valence_states': 12, 'composition_source': 'User hypothesis for endpoints, cation mole fraction. No EDS composition used.',
          'interior_trial': {'composition': 0.183, 'PL_eV': 2.338823525,
                             'corrected_endpoint_eV': {'0.15': 2.472095674479811, '0.20': 2.271422899898479},
                             'selection': 'Linear interpolation of the corrected endpoint transitions, rounded to 0.1 percentage point.'},
          'parent_conversion_rules': parent['parent_conversion_rules'], 'cases': cases}
(HERE / 'variants.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
