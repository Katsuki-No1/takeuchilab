"""Prepare 1541 inputs with a lower In fraction in the WL than in the QD."""

import argparse
import csv
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREVIOUS_ID = '2026-12-06_1541_CWPL_In_fit'
PREVIOUS = HERE.parent / PREVIOUS_ID
sys.path.insert(0, str(HERE.parent / '2026-12-03_InGaN_QD_preliminary'))
import prepare as model


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--trial', type=float, nargs=2, action='append', metavar=('WL_PERCENT', 'QD_PERCENT'))
    cli.add_argument('--reason', help='Reason for adding explicit trial compositions')
    args = cli.parse_args()
    if bool(args.trial) != bool(args.reason):
        cli.error('Supply --trial and --reason together, or use the initial estimates.')

    initial_spec = json.loads((PREVIOUS / 'variants.json').read_text())
    source_case = '1541_qd_in16p59_25K'
    baseline = initial_spec['cases'][source_case]
    source = PREVIOUS / (source_case + '.nnp')
    original = source.read_text()
    assert model.digest(source) == baseline['sha256']
    assert model.digest(ROOT / initial_spec['target_source']['file']) == initial_spec['target_source']['sha256']
    materials_csv = HERE.parent / '2026-11-03_III-N_material_params/params.csv'
    assert model.digest(materials_csv) == initial_spec['params_sha256']
    snapshot = HERE / 'params_snapshot.csv'
    snapshot.write_bytes(materials_csv.read_bytes())
    with snapshot.open(encoding='utf-8-sig') as stream:
        rows = {row['record_id']: row for row in csv.DictReader(stream)}

    model.TEMP_K = initial_spec['temperature_K']
    model.WL_X = baseline['geometry']['WL_x']
    model.QD_X = baseline['geometry']['QD_x']
    used = set()
    previous_materials = model.make_materials(rows, used)
    keys = {'WL_In20': 'WL_In20', 'QD_In25': 'QD_In16p59'}
    for key, values in previous_materials.items():
        if key != 'Barrier_Al20':
            assert model.derive(values) == baseline['materials'][keys.get(key, key)]
    assert sorted(used) == baseline['record_ids']
    assert {rows[key]['usage_status'] for key in used} <= {
        'baseline_reference', 'requires_conversion', 'baseline_requires_energy_reference_mapping'}

    qd_history = ROOT / 'nextnano/output/2026-12-06_1541_QD_In_sensitivity/comparison.json'
    qd_sensitivity = json.loads(qd_history.read_text())['results']
    prior_energies = {item['x_QD']: item['ground_pair'] for item in qd_sensitivity}
    qd_slope = (prior_energies[.183]['corrected_eV'] - prior_energies[.15]['corrected_eV']) * 1000 / 3.3
    wl_history = ROOT / 'nextnano/output/2026-12-05_1541_deep_valence/1541_wl_in17_native.json'
    wl_sensitivity = json.loads(wl_history.read_text())['baseline_pair']['E_eV']
    wl_slope = (wl_sensitivity - prior_energies[.25]['E_eV']) * 1000 / -3
    initial_guesses = [[wl, round(16.59 - wl_slope * (wl - 20) / qd_slope, 2)] for wl in (17, 15)]

    variants = HERE / 'variants.json'
    cases = json.loads(variants.read_text())['cases'] if variants.exists() else {}
    for wl, qd in args.trial or initial_guesses:
        assert 0 < wl < qd <= 20 and qd >= 15, (wl, qd)
        wl_label, qd_label = [f'{p:g}'.replace('.', 'p') for p in (wl, qd)]
        name = f'1541_wl{wl_label}_qd{qd_label}_25K'
        model.WL_X, model.QD_X = wl / 100, qd / 100
        new_values = model.make_materials(rows, used)
        assert sorted(used) == baseline['record_ids']
        materials = {key: model.derive(new_values[key]) for key in ('GaN', 'Barrier_Al10')}
        expected_input = original
        for alloy_key, updated_name in (('WL_In20', f'WL_In{wl_label}'), ('QD_In25', f'QD_In{qd_label}')):
            original_name = keys[alloy_key]
            original_block = model.material_block(original_name, baseline['materials'][original_name])
            assert original.count(original_block) == 1
            materials[updated_name] = model.derive(new_values[alloy_key])
            new_block = model.material_block(updated_name, materials[updated_name])
            expected_input = expected_input.replace(original_block, new_block).replace(original_name, updated_name)
        path = HERE / (name + '.nnp')
        path.write_text(expected_input, encoding='utf-8')
        cases[name] = {'geometry': dict(baseline['geometry'], WL_x=model.WL_X, QD_x=model.QD_X),
                       'materials': materials, 'record_ids': sorted(used), 'sha256': model.digest(path),
                       'reason': args.reason or 'Initial estimate from earlier 15 K composition sensitivities.'}
        print(name)
    record = {'target': initial_spec['target'], 'target_source': initial_spec['target_source'],
              'temperature_K': model.TEMP_K, 'gamma_states': 6, 'valence_states': 12,
              'constraint': 'WL In cation percent < QD In cation percent; QD hypothesis range 15–20%.',
              'reference_input': str(source.relative_to(HERE.parent)), 'reference_sha256': model.digest(source),
              'params_sha256': model.digest(snapshot), 'parent_conversion_rules': initial_spec['parent_conversion_rules'],
              'initial_guesses_WL_QD_percent': initial_guesses,
              'initial_slopes_meV_per_percentage_point': {'QD': qd_slope, 'WL': wl_slope},
              'initial_slope_sources': [str(p.relative_to(ROOT)) for p in (qd_history, wl_history)], 'cases': cases}
    variants.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
