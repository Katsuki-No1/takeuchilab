"""Compare the 25 K nextnano ground transition with the saved 1541 CWPL series."""

from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INPUT = ROOT / 'nextnano/input' / HERE.name
CWPL = ROOT / 'data_PL/output/2026-12-06_1541_CWPL_reference/comparison.json'
prior = run_path(str(HERE.parent / '2026-12-06_1541_QD_In_sensitivity/analyze.py'))
frozen_coulomb = prior['frozen_coulomb']
reader = prior['reader']
verified_qd_values = prior['verified_qd_values']


def assess(case, parameters, temperature, observed_eV, *, result_dir=HERE, input_dir=INPUT):
    dest = result_dir / case
    input_file = input_dir / (case + '.nnp')
    contents = input_file.read_bytes()
    assert sha256(contents).hexdigest() == parameters['sha256']
    assert contents == (dest / input_file.name).read_bytes()
    assert f'    temperature = {temperature}'.encode() in contents
    assert (dest / 'job_done.txt').is_file()
    assert (result_dir / f'{case}.log').read_text(encoding='utf-8-sig').startswith('Exit code: 0')
    q = dest / 'bias_00000' / 'Quantum' / 'active'
    g = parameters['geometry']
    ec = reader.table(q / 'Gamma' / 'energy_spectrum_k00000.dat')
    ev = reader.table(q / 'kp6' / 'energy_spectrum_k00000.dat')
    assert len(ec) == 6 and len(ev) == 12 and ec[0, 0] == ev[0, 0] == 1
    e_energy, v_energy = float(ec[0, 1]), float(ev[0, 1])
    single = e_energy - v_energy
    native_delta = reader.table(q / 'Gamma_kp6' / 'transition_energies_k00000.txt')[0]
    assert native_delta[0] == native_delta[1] == 1
    np.testing.assert_allclose(native_delta[2], single, atol=5.1e-6, rtol=0)
    axes, _, _, pe, e = reader.get_state(q / 'Gamma', 1, g)
    axes_h, _, _, ph, h = reader.get_state(q / 'kp6', 1, g)
    for ax_e, ax_h in zip(axes, axes_h):
        np.testing.assert_array_equal(ax_e, ax_h)
    eps, = (values for material, values in parameters['materials'].items() if material.startswith('WL_In'))
    effective_eps = (eps['epsilon_parallel'] * eps['epsilon_perpendicular']**2)**(1/3)
    coarse = frozen_coulomb(axes, pe, ph, effective_eps, .30)
    fine = frozen_coulomb(axes, pe, ph, effective_eps, .22)
    assert 0 < coarse and 0 < fine
    corrected = single - fine
    optics = reader.transition(q, dict(e, energy_eV=e_energy), dict(h, energy_eV=v_energy), g)
    return {'case': case, 'QD_In_percent': 100 * g['QD_x'], 'WL_In_percent': 100 * g['WL_x'],
            'temperature_K': temperature,
            'E_e1_eV': e_energy, 'E_v1_eV': v_energy, 'single_particle_eV': single,
            'uniform_static_relative_permittivity': effective_eps,
            'direct_coulomb_eV': {'0.30_nm': coarse, '0.22_nm': fine},
            'corrected_eV': corrected, 'residual_meV': (corrected - observed_eV) * 1000,
            'electron_ground_state': e, 'hole_ground_state': h,
            'inplane_matrix_element_squared_eV2_nm2': optics['in_plane_mean_abs_M2_eV2_nm2'],
            'material_database_comparison': {name: verified_qd_values(dest, name, values, temperature)
                                            for name, values in parameters['materials'].items()}}


def plot(cwpl, target, best):
    cwpl_color = '#255a84'
    sim_color = '#c24e26'
    sim_label = f"nextnano, QD In {best['QD_In_percent']:g}%"
    fig, (ax, zoom) = plt.subplots(1, 2, figsize=(11.2, 4.7), layout='constrained',
                                   gridspec_kw={'width_ratios': [1.65, 1]})
    ax.scatter([p['temperature_K'] for p in cwpl], [p['peak_eV'] for p in cwpl], color=cwpl_color,
               s=35, label='CWPL peaks (12 temperatures)', zorder=3)
    ax.scatter([target['temperature_K']], [best['corrected_eV']], marker='D',
               facecolors='none', edgecolors=sim_color, s=150, linewidths=1.8, label=sim_label, zorder=4)
    ticks = sorted({target['temperature_K'], 50, 100, 150, 200, 250, 300})
    ax.set(xlabel='Temperature (K)', ylabel='Photon energy (eV)', xticks=ticks,
           title='A  CWPL peak energy versus temperature')
    ax.legend(loc='upper right')

    delta = best['residual_meV']
    zoom.axhline(0, color=cwpl_color, linestyle='--', linewidth=1)
    zoom.scatter(0, 0, color=cwpl_color, s=55, zorder=3)
    zoom.scatter(1, delta, marker='D', facecolors='none', edgecolors=sim_color,
                 linewidths=1.8, s=105, zorder=3)
    zoom.annotate(f"{target['peak_eV']:.3f} eV", (0, 0), xytext=(0, 12), textcoords='offset points', ha='center')
    zoom.annotate(f"{best['corrected_eV']:.5f} eV\n{delta:+.2f} meV", (1, delta), xytext=(0, 11),
                  textcoords='offset points', ha='center', color=sim_color)
    span = max(.60, abs(delta) * 1.8)
    zoom.set(xlim=(-.47, 1.47), ylim=(-span, span * 1.32), xticks=[0, 1],
             xticklabels=['CWPL peak', 'nextnano (corrected)'],
             ylabel='Difference from 25 K CWPL peak (meV)', title='B  Comparison at 25 K')
    for axis in (ax, zoom):
        axis.grid(axis='y', alpha=.2)
        axis.set_axisbelow(True)
    fig.suptitle('Sample 1541 · CWPL and nextnano at the same temperature')
    fig.savefig(HERE / 'visualize/01_CWPL_nextnano_overlay.png', dpi=175)
    plt.close(fig)


def main():
    spec = json.loads((INPUT / 'variants.json').read_text())
    assert sha256((INPUT / 'params_snapshot.csv').read_bytes()).hexdigest() == spec['params_sha256']
    experiment = json.loads(CWPL.read_text())
    target = spec['target']
    assert target == experiment['lowest_CWPL_point']
    assert target['temperature_K'] == spec['temperature_K'] == 25
    cases = [assess(case, settings, spec['temperature_K'], target['peak_eV'])
             for case, settings in spec['cases'].items()]
    best = min(cases, key=lambda run: abs(run['residual_meV']))
    observed = experiment['CWPL_peak_series']
    result = {'sample': '1541', 'measurement_source': experiment['CWPL_source'],
              'CWPL_peak_series': observed, 'target': target,
              'trial_selection': 'Smallest absolute energy residual among the executed 25 K cases.',
              'selected_case': best['case'], 'trials': cases,
              'residual_definition': 'Corrected transition minus the CWPL peak energy in the worksheet.',
              'correction': 'Frozen single-particle densities, screened direct Coulomb attraction, no state mixing.'}
    (HERE / 'comparison.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    plot(observed, target, best)
    print(f"{best['case']}: {best['corrected_eV']:.9f} eV, residual {best['residual_meV']:+.6f} meV")


if __name__ == '__main__':
    main()
