import numpy as np
from scipy.integrate import quad

from tlab_analysis import escape_rates as rates


def test_two_state_steady_cw_and_conservation():
    matrix, _, removal = rates.population_matrix(
        ("B", "W"), {"B": .05, "W": .08}, {"B:W": .15, "W:B": .27}
    )
    generation = np.array([.4, .8])
    calculated = rates.LinearResponse(matrix).steady(generation)
    expected_b = (.4 + .27*.8/(.27+.08)) / (.05 + .15*.08/(.27+.08))
    np.testing.assert_allclose(calculated[0], expected_b)
    np.testing.assert_allclose(calculated @ removal, generation.sum())


def test_periodic_square_pulse_integrates_across_time_zero():
    response = rates.LinearResponse(np.array([[-.2]]))
    pulse = response.pulse([3], width_ns=2, period_ns=10)
    edges = np.array([-3.0, 1., 4., 7.])
    result = np.diff(pulse(edges, integrated=True), axis=0).ravel()
    expected = [quad(lambda t: pulse(t)[0], a, b, points=[t for t in (0, 2) if a < t < b])[0]
                for a, b in zip(edges[:-1], edges[1:])]
    np.testing.assert_allclose(result, expected, atol=1e-10)
    # Population balance across a full cycle: loss equals the injected population.
    np.testing.assert_allclose(.2 * result.sum(), 3.)


def test_pulse_bin_integrals_resolve_shifted_channels_with_irf():
    pulse = rates.LinearResponse(np.array([[-1.]])).pulse([1])
    weights = np.array([[1.], [2.]])
    edges = np.array([-1., 0., 1., 2.])
    irf = {"per_channel": [{"mode": "delta"}, {
        "mode": "measured", "delay_ns": [-1, 0, 1], "density": [0, 0, 1]
    }]}
    values = rates.observe_pulse(pulse, edges, weights, [0., 0.], irf)
    np.testing.assert_allclose(values[:, 0], [0, 1-np.exp(-1), np.exp(-1)-np.exp(-2)])
    np.testing.assert_allclose(values[:, 1], [0, 0, 2*(1-np.exp(-1))])


def test_degenerate_transfer_uses_finite_response():
    matrix, _, _ = rates.population_matrix(
        ("B", "W"), {"B": 0., "W": .1}, {"B:W": .1}
    )
    result = rates.LinearResponse(matrix).apply([0., 10., 20.], [1., 0.])
    t = np.array([0., 1., 2.])
    np.testing.assert_allclose(result, np.column_stack((np.exp(-t), t*np.exp(-t))))
