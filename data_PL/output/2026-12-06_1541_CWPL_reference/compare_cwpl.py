"""Plot the saved CWPL peak energies and identify the low-temperature comparison."""

from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from openpyxl import load_workbook


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CWPL = ROOT / 'data_PL/2026/CWPL/AlGaN_temperature/1541_CWPL_Arrhenius_Summary_2026.xlsx'
SIM = ROOT / 'nextnano/output/2026-12-06_1541_QD_In_sensitivity/comparison.json'


def main():
    with CWPL.open('rb') as source:
        workbook = load_workbook(source, read_only=True, data_only=True)
        sheet = workbook.active
        assert sheet['B2'].value.startswith('Sample 1541 ')
        assert tuple(sheet.cell(16, col).value for col in (2, 4, 5)) == (
            '絶対温度 T (K)', '発光ピーク波長 (nm)', 'ピークエネルギー (eV)')
        observed = [{'row': row, 'temperature_K': temp, 'peak_nm': wavelength, 'peak_eV': energy}
                    for row, (temp, _, wavelength, energy) in enumerate(
                        sheet.iter_rows(min_row=17, max_row=28, min_col=2, max_col=5, values_only=True), 17)]
        metadata = {'file': str(CWPL.relative_to(ROOT)), 'sha256': sha256(CWPL.read_bytes()).hexdigest(),
                    'sheet': sheet.title, 'peak_cells': 'B17:E28', 'measurement': sheet['B3'].value,
                    'measurement_date_text': sheet['B4'].value, 'Arrhenius_fit_reported_meV': [sheet['B8'].value, sheet['B10'].value]}
        workbook.close()
    simulation = json.loads(SIM.read_text())
    assert simulation['sample'] == '1541'
    model, = [row for row in simulation['results'] if row['x_QD'] == .183]
    low = min(observed, key=lambda point: point['temperature_K'])
    assert not any(point['temperature_K'] == simulation['temperature_K'] for point in observed)
    trpl = {'temperature_K': simulation['temperature_K'], 'peak_eV': simulation['TRPL_eV'],
            'source': simulation['TRPL_reference']}
    result = {'sample': '1541', 'CWPL_source': metadata, 'CWPL_peak_series': observed,
              'lowest_CWPL_point': low, 'TRPL': trpl, 'nextnano': {'source': str(SIM.relative_to(ROOT)),
              'temperature_K': simulation['temperature_K'], 'case': model['case'],
              'corrected_eV': model['ground_pair']['corrected_eV']},
              'selection': 'All 12 stored CWPL peak energies; lowest recorded temperature for cross-comparison.',
              'processing': 'No peak extraction, smoothing, normalization, wavelength conversion, fitting, or temperature adjustment.'}
    result['nextnano_minus_CWPL_meV'] = 1000 * (result['nextnano']['corrected_eV'] - low['peak_eV'])
    result['TRPL_minus_CWPL_meV'] = 1000 * (trpl['peak_eV'] - low['peak_eV'])
    (HERE / 'comparison.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    fig, (left, right) = plt.subplots(1, 2, figsize=(10.8, 4.6), layout='constrained',
                                     gridspec_kw={'width_ratios': [1.45, 1]})
    left.scatter([p['temperature_K'] for p in observed], [p['peak_eV'] for p in observed], color='#27638b')
    left.set(xlabel='Measurement temperature (K)', ylabel='Photon energy (eV)',
             title='A  CWPL peak energies from the summary')
    points = [low['peak_eV'], trpl['peak_eV'], result['nextnano']['corrected_eV']]
    right.scatter(range(3), points, color=['#27638b', '#7a5494', '#2d795b'], s=48)
    for index, point in enumerate(points):
        label = f'{point:.3f}' if index == 0 else f'{point:.4f}'
        right.annotate(label, (index, point), xytext=(0, 9), textcoords='offset points', ha='center')
    right.axhline(low['peak_eV'], ls='--', color='#27638b', alpha=.6)
    right.set(xlim=(-.45, 2.45), ylim=(2.31, 2.435), title='B  Low-temperature comparison',
              ylabel='Photon energy (eV)', xticks=range(3),
              xticklabels=['CWPL\n25 K', 'TRPL\n15 K', 'nextnano\n15 K'])
    for ax in (left, right):
        ax.grid(axis='y', alpha=.25)
        ax.set_axisbelow(True)
    fig.suptitle('Sample 1541 · 2026 CWPL and the existing 18.3% In QD calculation')
    fig.savefig(HERE / 'visualize/01_peak_comparison.png', dpi=165)


if __name__ == '__main__':
    main()
