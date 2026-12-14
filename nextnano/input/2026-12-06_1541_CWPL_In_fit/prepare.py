"""Prepare 25 K nextnano inputs for the 1541 CWPL peak."""

import argparse
import csv
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PARENT_ID = '2026-12-06_1541_QD_In_sensitivity'
PARENT = HERE.parent / PARENT_ID
sys.path.insert(0, str(HERE.parent / '2026-12-03_InGaN_QD_preliminary'))
import prepare as model


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--percent', type=float, help='Additional trial composition in cation percent')
    cli.add_argument('--reason', help='Reason for selecting an additional composition')
    args = cli.parse_args()
    if (args.percent is None) != (args.reason is None):
        cli.error('Provide both --percent and --reason for an additional trial.')
    reference_file = ROOT / 'data_PL/output/2026-12-06_1541_CWPL_reference/comparison.json'
    cwpl = json.loads(reference_file.read_text())
    assert cwpl['sample'] == '1541'
    assert model.digest(ROOT / cwpl['CWPL_source']['file']) == cwpl['CWPL_source']['sha256']
    target = cwpl['lowest_CWPL_point']
    previous = json.loads((PARENT / 'variants.json').read_text())
    control = previous['cases']['1541_qd_in18p3']
    source = PARENT / '1541_qd_in18p3.nnp'
    source_text = source.read_text()
    assert model.digest(source) == control['sha256']
    material_csv = HERE.parent / '2026-11-03_III-N_material_params/params.csv'
    assert model.digest(material_csv) == previous['params_sha256']
    snapshot = HERE / 'params_snapshot.csv'
    snapshot.write_bytes(material_csv.read_bytes())
    with snapshot.open(encoding='utf-8-sig') as stream:
        rows = {row['record_id']: row for row in csv.DictReader(stream)}

    model.WL_X = control['geometry']['WL_x']
    model.QD_X = control['geometry']['QD_x']
    model.TEMP_K = float(previous['temperature_K'])
    used = set()
    parent_materials = model.make_materials(rows, used)
    old_material = 'QD_In18p3'
    old_block = model.material_block(old_material, control['materials'][old_material])
    assert source_text.count(old_block) == 1
    for name, values in control['materials'].items():
        assert values == model.derive(parent_materials['QD_In25' if name == old_material else name])
    assert sorted(used) == control['record_ids']
    assert {rows[key]['usage_status'] for key in used} <= {
        'baseline_reference', 'requires_conversion', 'baseline_requires_energy_reference_mapping'}

    sensitivity_file = ROOT / 'nextnano/output' / PARENT_ID / 'comparison.json'
    sensitivity = json.loads(sensitivity_file.read_text())
    priors = {r['x_QD']: r['ground_pair']['corrected_eV'] for r in sensitivity['results']}
    slope = (priors[.183] - priors[.15]) / (.183 - .15)
    guess_at_15K = .15 + (target['peak_eV'] - priors[.15]) / slope
    model.QD_X = guess_at_15K
    guess_material = model.make_materials(rows, used)['QD_In25']
    old_gap = model.derive(guess_material)['gap_at_T']
    old_temperature = f'    temperature = {model.TEMP_K}'
    model.TEMP_K = float(target['temperature_K'])
    estimated_shift = model.derive(guess_material)['gap_at_T'] - old_gap
    initial_percent = round(100 * (guess_at_15K - estimated_shift / slope), 2)
    percent = initial_percent if args.percent is None else args.percent
    assert 15 <= percent <= 20
    model.QD_X = percent / 100
    label = f'{percent:g}'.replace('.', 'p')
    case = f'1541_qd_in{label}_25K'
    name = f'QD_In{label}'
    materials = {key: model.derive(v) for key, v in model.make_materials(rows, used).items() if key != 'Barrier_Al20'}
    materials[name] = materials.pop('QD_In25')
    new_block = model.material_block(name, materials[name])
    new_temperature = f'    temperature = {model.TEMP_K}'
    input_text = source_text.replace(old_block, new_block).replace(old_material, name).replace(old_temperature, new_temperature)
    assert input_text.replace(new_temperature, old_temperature).replace(new_block, old_block).replace(
        f'binary {{ name = "{name}" }}', f'binary {{ name = "{old_material}" }}') == source_text
    path = HERE / f'{case}.nnp'
    path.write_text(input_text, encoding='utf-8')
    record_path = HERE / 'variants.json'
    cases = json.loads(record_path.read_text())['cases'] if record_path.exists() else {}
    cases[case] = {'geometry': dict(control['geometry'], QD_x=model.QD_X), 'materials': materials,
                   'record_ids': sorted(used), 'sha256': model.digest(path), 'reason': args.reason or
                   'Round the 15 K two-point composition estimate after a Varshni temperature starting correction.'}
    record = {'target': target, 'target_source': cwpl['CWPL_source'], 'source_input': str(source.relative_to(HERE.parent)),
              'source_sha256': model.digest(source), 'params_sha256': model.digest(snapshot),
              'temperature_K': model.TEMP_K, 'gamma_states': 6, 'valence_states': 12,
              'parent_conversion_rules': previous['parent_conversion_rules'],
              'initial_guess': {'fifteen_K_compositions': [.15, .183], 'energies_eV': [priors[.15], priors[.183]],
                                'Varshni_starting_shift_eV': estimated_shift, 'composition_percent': initial_percent},
              'cases': cases}
    record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(case)


if __name__ == '__main__':
    main()
