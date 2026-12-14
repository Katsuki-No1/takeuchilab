"""Compare QD composition with fixed geometry and first-order direct Coulomb energy."""

from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / '2026-12-05_1541_deep_valence'
FULL = HERE.parent / '2026-12-05_InGaN_PLE_optical_edges'
INPUT = HERE.parents[1] / 'input' / HERE.name
PLOTS = HERE / 'visualize'
SPEC = json.loads((INPUT / 'variants.json').read_text())
sys.path.insert(0, str(PARENT))
import analyze_native as native
sys.path.insert(0, str(FULL))
from compare_ple import frozen_coulomb


pl = native.REFERENCE
reader = native.previous
prior_spec = native.SPEC
native.HERE = HERE
native.SPEC = SPEC
gap_window = .025
fine_step = .22
coarse_step = .30


def verified_qd_values(output, name, expected, temperature_K=15):
    db = (output / 'simulation_database.txt').read_text()
    block, = (part for part in re.split(r'\bbinary_wz\s*\{', db)
              if re.search(rf'\bname\s*=\s*"{name}"', part))
    fields = {'a': 'lattice_a', 'c': 'lattice_c', 'static_a': 'epsilon_perpendicular',
              'static_c': 'epsilon_parallel', 'c11': 'C11', 'c12': 'C12', 'c13': 'C13',
              'c33': 'C33', 'c44': 'C44', 'e31': 'e31', 'e33': 'e33', 'e15': 'e15',
              'p1': 'Psp', 'bandoffset': 'bandoffset', 'bandgap': 'Eg_0K',
              'bandgap_alpha': 'varshni_alpha_eV_per_K', 'bandgap_beta': 'varshni_beta',
              'defpot_absolute_l': 'ac_l', 'defpot_absolute_t': 'ac_t'}
    fields.update({f'A{i}': f'A{i}' for i in range(1, 7)})
    expected = dict(expected, varshni_alpha_eV_per_K=expected['varshni_alpha'] * 1e-3)
    actual = {}
    for output_name, field in fields.items():
        actual[field] = float(re.search(rf'^\s*{output_name}\s*=\s*([.\deE+-]+)', block, re.M)[1])
        np.testing.assert_allclose(actual[field], expected[field], atol=1e-8, rtol=1e-8)
    gamma = re.search(r'\bGamma\s*\{([^}]+)', block)[1]
    for output_name, field in (('mass_l', 'me_parallel'), ('mass_t', 'me_perpendicular')):
        actual[field] = float(re.search(rf'\b{output_name}\s*=\s*([.\deE+-]+)', gamma)[1])
        np.testing.assert_allclose(actual[field], expected[field], atol=1e-8)
    for field, values in (('delta', expected['delta']), ('defpotentials', [expected[f'D{i}'] for i in range(1, 7)])):
        actual[field] = [float(v) for v in re.search(rf'^\s*{field}\s*=\s*\[([^]]+)\]', block, re.M)[1].split(',')]
        np.testing.assert_allclose(actual[field], values, atol=1e-8)
    gap_key = f'gap_at_{temperature_K:g}K'
    actual[gap_key] = actual['Eg_0K'] - actual['varshni_alpha_eV_per_K'] * temperature_K**2 / (temperature_K + actual['varshni_beta'])
    np.testing.assert_allclose(actual[gap_key], expected['gap_at_T'], atol=1e-8)
    return actual


def load_case(name, model, source, catalogue):
    g = model['geometry']
    assert (source / 'job_done.txt').is_file()
    q = source / 'bias_00000' / 'Quantum' / 'active'
    e_band = q / 'Gamma'
    h_band = q / 'kp6'
    ec = reader.table(e_band / 'energy_spectrum_k00000.dat')
    ev = reader.table(h_band / 'energy_spectrum_k00000.dat')
    axes, volume, mask, pe, ground_e = reader.get_state(e_band, 1, g)
    x, y, z = axes
    wl = model['materials']['WL_In20']
    epsilon = (wl['epsilon_parallel'] * wl['epsilon_perpendicular']**2)**(1 / 3)
    if catalogue is None:
        rows = [{'e': 1, 'h': 1, 'E_eV': float(ec[0, 1] - ev[0, 1]),
                 'inplane_M2': None, 'mz2': None}]
    else:
        rows = [pair for pair in catalogue['pairs'] if pair['e'] == 1]
        assert len(ec) == 6 and len(ev) == len(rows) == 12
    pairs = []
    projections = {'x': x, 'z': z, 'QD': mask[:, np.argmin(abs(y)), :] == 3,
                   'WL': mask[:, np.argmin(abs(y)), :] == 2,
                   'electron': np.sum(pe * reader.weights(y)[None, :, None], axis=1)}
    for pair in rows:
        h_axes, _, _, ph, hole = reader.get_state(h_band, pair['h'], g)
        for axis, match in zip(axes, h_axes):
            np.testing.assert_array_equal(axis, match)
        direct = frozen_coulomb(axes, pe, ph, epsilon, fine_step)
        corrected = pair['E_eV'] - direct
        record = dict(pair, corrected_eV=corrected, residual_eV=corrected - pl,
                      frozen_direct_eV=direct, hole=hole)
        assert direct > 0
        if pair['h'] == 1:
            record['frozen_direct_coarse_eV'] = frozen_coulomb(axes, pe, ph, epsilon, coarse_step)
            projections['hole'] = np.sum(ph * reader.weights(y)[None, :, None], axis=1)
            ground_separation = abs(float(np.sum((pe / ground_e['norm'] - ph / hole['norm']) * volume * z[:, None, None])))
        pairs.append(record)
    near = [pair for pair in pairs if abs(pair['residual_eV']) <= gap_window and pair['inplane_M2'] is not None]
    result = {'case': name, 'source': str(source.relative_to(HERE.parent)), 'x_QD': g['QD_x'], 'epsilon': epsilon,
              'e_states_available': len(ec), 'h_states_available': len(ev), 'E_e1': float(ec[0, 1]),
              'EV1': float(ev[0, 1]), 'electron_ground': ground_e, 'e_h_mean_z_separation_nm': ground_separation,
              'ground_pair': pairs[0], 'e1_pairs': pairs, 'near_count': len(near),
              'closest_e1': min(pairs, key=lambda pair: abs(pair['residual_eV'])),
              'strongest_inplane_near': max(near, key=lambda pair: pair['inplane_M2'], default=None)}
    if catalogue is not None:
        result['max_raw_all_eV'] = max(pair['E_eV'] for pair in catalogue['pairs'])
        result['material_checks'] = catalogue['material_checks']
    return result, projections


def plot_summary(rows):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.4, 4.7), layout='constrained')
    x = np.array([100 * row['x_QD'] for row in rows])
    ground = [row['ground_pair'] for row in rows]
    a.plot(x, [p['E_eV'] for p in ground], 'o', color='#305f83', label='Single-particle e1–h1')
    a.plot(x, [p['corrected_eV'] for p in ground], 'D', color='#19745a', label='With direct Coulomb estimate')
    for xi, pair in zip(x, ground):
        a.vlines(xi, pair['corrected_eV'], pair['E_eV'], color='#777', lw=1)
    a.axhline(pl, ls='--', color='#ac413d', label='Measured TRPL maximum')
    a.set(ylabel='Photon energy (eV)', title='A  Ground-state transition')
    a.legend(fontsize=9)
    b.plot(x, [100 * row['electron_ground']['weight_QD'] for row in rows], 'o', color='#305f83', label='Electron in QD')
    b.plot(x, [100 * row['electron_ground']['weight_WL'] for row in rows], 'D', color='#307385', label='Electron in WL')
    b.plot(x, [100 * p['hole']['weight_QD'] for p in ground], 's', color='#ac413d', label='Hole in QD')
    b.plot(x, [100 * p['hole']['weight_WL'] for p in ground], '^', color='#ac6b38', label='Hole in WL')
    b.set(ylabel='Integrated probability (%)', ylim=(-4, 104), title='B  Ground-state localization')
    b.legend(fontsize=9, ncol=2)
    for ax in (a, b):
        ax.set(xlabel='QD In cation mole fraction (%)', xticks=x)
        ax.grid(alpha=.2)
    fig.suptitle('Sample 1541 at 15 K · fixed QD geometry and 20% In wetting layer')
    fig.savefig(PLOTS / '01_QD_In_energy_and_localization.png', dpi=165)
    plt.close(fig)


def plot_maps(rows, maps):
    fig, axs = plt.subplots(2, len(rows), figsize=(13.2, 5.9), sharex=True, sharey=True, layout='constrained')
    for side, axes in zip(('electron', 'hole'), axs):
        vmax = max(panel[side].max() for panel in maps)
        for ax, row, panel in zip(axes, rows, maps):
            x, z = panel['x'], panel['z']
            mesh = ax.pcolormesh(x, z, panel[side], shading='auto', cmap='magma', vmin=0, vmax=vmax)
            ax.contour(x, z, panel['QD'], levels=[.5], colors='white', linewidths=.8)
            ax.contour(x, z, panel['WL'], levels=[.5], colors='#69d5c7', linewidths=.8)
            if side == 'electron':
                ax.set_title(f"QD In {100 * row['x_QD']:g}%")
            else:
                ax.set_xlabel('Lateral x (nm)')
        axes[0].set_ylabel(f'{side.capitalize()} ground state\nGrowth z (nm)')
        fig.colorbar(mesh, ax=axes, label='y-integrated density (nm⁻²)')
    fig.suptitle('Ground-state distributions · QD outline (white) and WL edges (cyan)')
    fig.savefig(PLOTS / '02_ground_state_wavefunctions.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    PLOTS.mkdir(exist_ok=True)
    assert sha256((INPUT / 'params_snapshot.csv').read_bytes()).hexdigest() == SPEC['params_sha256']
    results, maps = [], []
    for name in ('1541_qd_in15', '1541_qd_in18p3', '1541_qd_in20', '1541_qd_in22', '1541_QD_48'):
        if name in SPEC['cases']:
            model = SPEC['cases'][name]
            source = HERE / name
            assert (HERE / f'{name}.log').read_text(encoding='utf-8-sig').startswith('Exit code: 0')
            catalogue = native.catalogue(name)
        elif name == '1541_qd_in22':
            model = prior_spec['cases'][name]
            source = PARENT / name
            catalogue = json.loads((PARENT / f'{name}_native.json').read_text())
            assert catalogue['input_checksum'] == model['sha256']
        else:
            model = prior_spec['native_deep']
            source = FULL / name
            catalogue = None
        print(f'Analyzing {name}', flush=True)
        row, panel = load_case(name, model, source, catalogue)
        if name in SPEC['cases']:
            material, = [key for key in model['materials'] if key.startswith('QD_In')]
            row['QD_database_values'] = verified_qd_values(source, material, model['materials'][material])
        results.append(row)
        maps.append(panel)
    for panel in maps[1:]:
        for axis in ('x', 'z', 'QD', 'WL'):
            np.testing.assert_array_equal(panel[axis], maps[0][axis])
    summary = {'sample': '1541', 'temperature_K': 15, 'TRPL_eV': pl,
               'TRPL_reference': 'data_PL/output/2026-12-05_1541_PLE_PL_reference/README.md',
               'comparison_window_eV': [pl - gap_window, pl + gap_window],
               'coulomb_resampling_step_nm': {'e1_pairs': fine_step, 'ground_pair_check': coarse_step},
               'results': results}
    (HERE / 'comparison.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    np.savez_compressed(HERE / 'wavefunction_plot_data.npz',
                        **{f"{100 * row['x_QD']:g}_{key}": value for row, panel in zip(results, maps)
                           for key, value in panel.items()})
    plot_summary(results)
    plot_maps(results, maps)
