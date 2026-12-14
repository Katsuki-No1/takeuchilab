"""Evaluate the CWPL peak residual under the WL < QD constraint."""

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
PREVIOUS = HERE.parent / '2026-12-06_1541_CWPL_In_fit'
prior = run_path(str(PREVIOUS / 'compare.py'))
assess = prior['assess']
reader = prior['reader']


def compute(spec):
    snapshot = INPUT / 'params_snapshot.csv'
    assert sha256(snapshot.read_bytes()).hexdigest() == spec['params_sha256']
    assert spec['temperature_K'] == spec['target']['temperature_K'] == 25
    target = spec['target']['peak_eV']
    results = []
    for case, settings in spec['cases'].items():
        row = assess(case, settings, spec['temperature_K'], target, result_dir=HERE, input_dir=INPUT)
        assert row['WL_In_percent'] < row['QD_In_percent']
        results.append(row)
        print(case, f"{row['corrected_eV']:.8f} eV  {row['residual_meV']:+.4f} meV", flush=True)
    return results


def choose_trials(spec, trials):
    target = spec['target']['peak_eV']
    groups = {wl: [row for row in trials if row['WL_In_percent'] == wl]
              for wl in sorted({row['WL_In_percent'] for row in trials})}
    best = [min(group, key=lambda row: abs(row['residual_meV'])) for group in groups.values()]
    matching = [row for row in best if round(row['corrected_eV'], 3) == target]
    guess = []
    for row in best:
        if row in matching:
            continue
        wl = row['WL_In_percent']
        group = groups[wl]
        slope = spec['initial_slopes_meV_per_percentage_point']['QD']
        if len(group) > 1:
            other = min([run for run in group if run is not row], key=lambda run: abs(run['residual_meV']))
            slope = (row['residual_meV'] - other['residual_meV']) / (row['QD_In_percent'] - other['QD_In_percent'])
        guess.append({'WL_In_percent': wl,
                      'QD_In_percent': round(row['QD_In_percent'] - row['residual_meV'] / slope, 2),
                      'slope_meV_per_percentage_point': slope})
    return groups, best, matching, guess


def plot_residuals(groups, best, previous):
    fig, (all_ax, zoom_ax) = plt.subplots(1, 2, figsize=(11.5, 4.6), layout='constrained')
    for (wl, trials), chosen, color in zip(groups.items(), best, ('#285d8b', '#a94725')):
        x = [r['QD_In_percent'] for r in trials]
        y = [r['residual_meV'] for r in trials]
        all_ax.scatter(x, y, color=color, s=45, label=f'WL In {wl:g}%')
        best_x, best_y = chosen['QD_In_percent'], chosen['residual_meV']
        zoom_ax.scatter([best_x], [best_y], color=color, s=60)
        zoom_ax.annotate(f"WL {wl:g}% · QD {best_x:g}%\n{best_y:+.2f} meV", (best_x, best_y),
                         xytext=(best_x, max(.06, best_y + .11)), textcoords='data',
                         ha='center', va='bottom', color=color, fontsize=9)
    all_ax.scatter([previous['QD_In_percent']], [previous['residual_meV']], marker='x', s=68,
                   color='#777', label='Previous pair (WL > QD)')
    x0 = min(r['QD_In_percent'] for r in best) - .36
    x1 = max(r['QD_In_percent'] for r in best) + .36
    limit = max(.7, 1.9 * max(abs(r['residual_meV']) for r in best))
    zoom_ax.set(xlim=(x0, x1), ylim=(-limit, 1.3 * limit), title='B  Closest match at each fixed WL fraction')
    all_ax.set(title='A  All simulated composition pairs')
    all_ax.legend(loc='best', fontsize=9)
    for ax in (all_ax, zoom_ax):
        ax.axhline(0, color='#4b4b4b', ls='--', lw=1)
        ax.set(xlabel='QD In cation mole fraction (%)', ylabel='Calculated minus CWPL peak (meV)')
        ax.grid(alpha=.18)
        ax.set_axisbelow(True)
    fig.suptitle('Sample 1541 at 25 K · target CWPL peak 2.408 eV')
    fig.savefig(HERE / 'visualize/01_CWPL_residuals.png', dpi=175)
    plt.close(fig)


def plot_wavefunctions(spec, choices):
    panels = []
    for row in choices:
        name = row['case']
        g = spec['cases'][name]['geometry']
        q = HERE / name / 'bias_00000' / 'Quantum' / 'active'
        axes, _, mask, e, _ = reader.get_state(q / 'Gamma', 1, g)
        _, _, _, h, _ = reader.get_state(q / 'kp6', 1, g)
        x, y, z = axes
        yw = reader.weights(y)[None, :, None]
        centre = mask[:, np.argmin(abs(y)), :]
        panels.append({'x': x, 'z': z, 'QD': centre == 3, 'WL': centre == 2,
                       'electron': np.sum(e * yw, axis=1), 'hole': np.sum(h * yw, axis=1)})
    fig, axs = plt.subplots(2, len(choices), figsize=(8.4, 6.2), layout='constrained',
                            sharex=True, sharey=True, squeeze=False)
    for state, axes in zip(('electron', 'hole'), axs):
        vmax = max(panel[state].max() for panel in panels)
        for ax, row, panel in zip(axes, choices, panels):
            x, z = panel['x'], panel['z']
            mesh = ax.pcolormesh(x, z, panel[state], shading='auto', cmap='magma', vmin=0, vmax=vmax)
            ax.contour(x, z, panel['QD'], levels=[.5], colors='white', linewidths=.8)
            ax.contour(x, z, panel['WL'], levels=[.5], colors='#72d4cd', linewidths=.8)
            if state == 'electron':
                ax.set_title(f"WL In {row['WL_In_percent']:g}% · QD In {row['QD_In_percent']:g}%")
            else:
                ax.set_xlabel('Lateral x (nm)')
        axes[0].set_ylabel(f'{state.capitalize()} ground state\nGrowth z (nm)')
        fig.colorbar(mesh, ax=axes, label='y-integrated density (nm⁻²)')
    fig.suptitle('Sample 1541 · QD outline (white) and WL edges (cyan)')
    fig.savefig(HERE / 'visualize/02_ground_state_profiles.png', dpi=165)
    plt.close(fig)
    np.savez_compressed(HERE / 'wavefunction_plot_data.npz',
                        **{f"{row['case']}_{key}": values for row, panel in zip(choices, panels)
                           for key, values in panel.items()})


def main():
    spec = json.loads((INPUT / 'variants.json').read_text())
    trials = compute(spec)
    groups, best, matching, guess = choose_trials(spec, trials)
    previous = json.loads((PREVIOUS / 'comparison.json').read_text())['trials'][0]
    result = {'sample': '1541', 'target': spec['target'], 'source': spec['target_source'], 'trials': trials,
              'previous_model': {'WL_In_percent': 20, 'QD_In_percent': previous['QD_In_percent'],
                                 'corrected_eV': previous['corrected_eV'], 'residual_meV': previous['residual_meV']},
              'group_selection': 'Choose smallest absolute residual at each fixed WL composition.',
              'display_match_rule': 'Round calculated energy to three decimals, as stored for the CWPL peak.',
              'matches_at_display_precision': [row['case'] for row in matching],
              'closest_at_each_WL': [row['case'] for row in best], 'next_trial_guesses': guess,
              'smallest_residual_case': min(trials, key=lambda row: abs(row['residual_meV']))['case'],
              'comparison_method': 'Single-particle ground transition minus frozen-density direct Coulomb attraction.'}
    (HERE / 'comparison.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print('Refinement estimates:', guess, flush=True)
    plot_residuals(groups, best, result['previous_model'])
    plot_wavefunctions(spec, best)


if __name__ == '__main__':
    main()
