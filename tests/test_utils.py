import numpy as np
import pandas as pd
import pytest
from scipy import optimize

from tlab_analysis import utils


@pytest.mark.parametrize(
    "invalid_xdata_and_ydata",
    [([0.0], [0.0, 0.0]), ([], [])],
    ids=["length_not_equal", "empty"],
)
def test_validate_xdata_and_ydata_invalid(
    invalid_xdata_and_ydata: tuple[list[float], list[float]],
) -> None:
    xdata, ydata = invalid_xdata_and_ydata
    with pytest.raises(ValueError):
        utils.validate_xdata_and_ydata(xdata, ydata)


@pytest.mark.parametrize("window", [3, 5, 7])
def test_smooth_when_window_is_int(window: int) -> None:
    x = list(range(100))
    smoothed = utils.smooth(x, window)
    assert (
        smoothed
        == pd.Series(x).rolling(window, center=True, min_periods=1).mean().to_list()
    )


@pytest.mark.parametrize("window", [0.3, 0.5, 0.7])
def test_smooth_when_window_is_float(window: float) -> None:
    x = list(range(100))
    smoothed = utils.smooth(x, window)
    _window = int(len(x) * window)
    assert (
        smoothed
        == pd.Series(x).rolling(_window, center=True, min_periods=1).mean().to_list()
    )


@pytest.mark.parametrize("window", [-0.3, -3])
def test_smooth_when_window_is_negative(window: int | float) -> None:
    x = list(range(100))
    with pytest.raises(ValueError):
        utils.smooth(x, window)


def describe_peak() -> None:
    @pytest.mark.parametrize(
        "peak",
        [
            utils.Peak(x=0, y=1, x0=-0.5, x1=0.5, y0=0.5),
            utils.Peak(x=0, y=1, x0=-0.2, x1=0.2, y0=0.8),
            utils.Peak(x=0.2, y=1, x0=-0.2, x1=0.5, y0=0.5),
        ],
    )
    def test_width(peak: utils.Peak) -> None:
        assert peak.width == peak.x1 - peak.x0


@pytest.mark.parametrize("mu", [-0.5, 0.1, 0.5])
@pytest.mark.parametrize("sigma", [0.1, 0.2, 0.3])
@pytest.mark.parametrize("y_max", [1.0, 3.0, 5.0])
def test_find_peaks(
    mu: float,
    sigma: float,
    y_max: float,
) -> None:
    x = np.linspace(-1.0, 1.0, 200)
    y = y_max * np.exp(-((x - mu) ** 2) / (2 * sigma**2))
    peaks = utils.find_peaks(x.tolist(), y.tolist())
    assert len(peaks) == 1, f"too many peaks found: {len(peaks)}"
    # For peak
    x_width = x.max() - x.min()
    y_width = y.max() - y.min()
    x_err = abs((peaks[0].x - mu) / x_width)
    y_err = abs((peaks[0].y - y_max) / y_width)
    eps = 1e-2
    assert x_err < eps, f"x_err is too large: {x_err:.6g}"
    assert y_err < eps, f"y_err is too large: {y_err:.6g}"
    # For peak width
    HWHM = np.sqrt(2 * np.log(2)) * sigma
    x0_acc = max(-HWHM + mu, x.min())
    x1_acc = min(HWHM + mu, x.max())
    x0_err = abs((peaks[0].x0 - x0_acc) / x_width)
    x1_err = abs((peaks[0].x1 - x1_acc) / x_width)
    assert x0_err < eps, f"x0_err is too large: {x0_err:.6g}"
    assert x1_err < eps, f"x1_err is too large: {x1_err:.6g}"


@pytest.mark.parametrize(
    "x",
    [
        [0, 0, 4, 12, 9, 6, 4, 3, 2, 2, 1, 1, 0, 0],
        [0, 0, 4, 12, 10, 8, 7, 6, 5, 4, 4, 3, 3, 3],
        [0, 0, 4, 12, 9, 5, 6, 3, 2, 2, 1, 1, 1, 0],
    ],
)
@pytest.mark.parametrize("high", [0.9, 0.8, 0.7])
@pytest.mark.parametrize("low", [0.1, 0.2, 0.3])
def test_find_decay_range(x: list[int], high: float, low: float) -> None:
    left, right = utils.find_decay_range(x, high, low)
    max_x = max(x)
    argmax = x.index(max_x)
    assert left >= argmax
    assert right >= argmax
    assert all(map(lambda a: a > max_x * high, x[argmax:left]))
    assert all(map(lambda a: a > max_x * low, x[argmax:right]))


@pytest.mark.parametrize("x0", [0.1, 0.2])
@pytest.mark.parametrize("y0", [0.1, 0.2, 0.3])
@pytest.mark.parametrize("tau", [0.1, 0.2, 0.3])
@pytest.mark.parametrize("seed", [0, 1])
def test_find_scdc(x0: float, y0: float, tau: float, seed: int) -> None:
    x = np.linspace(0, 1, 500)
    np.random.seed(seed)
    noise = np.random.normal(y0, 1e-2, size=x.size)
    y = np.where(x - x0 > 0, np.exp(-(x - x0) / tau), 0) + noise
    scdc = utils.find_scdc(list(x), list(y))
    x_err = abs((scdc[0] - x0) / (x.max() - x.min()))
    y_err = abs((scdc[1] - y0) / y.max())
    eps = 1e-2
    assert x_err < eps, f"x_err is too large: {x_err:.6g}"
    assert y_err < eps, f"y_err is too large: {y_err:.6g}"


def _make_rising_signal(
    *,
    start_index: int,
    peak_index: int,
    baseline: float,
    amplitude: float,
    background: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.arange(60, dtype=float)
    y = np.full(x.size, baseline, dtype=float)
    if background is not None:
        y[: len(background)] += background

    rise = np.linspace(
        amplitude / (peak_index - start_index + 1),
        amplitude,
        peak_index - start_index + 1,
    )
    y[start_index : peak_index + 1] = baseline + rise
    if peak_index + 1 < len(y):
        y[peak_index + 1 :] = baseline + np.linspace(
            amplitude * 0.9,
            amplitude * 0.5,
            len(y) - peak_index - 1,
        )
    return x, y


def test_find_rise_start_detects_known_start() -> None:
    rng = np.random.default_rng(0)
    background = rng.normal(0.0, 0.01, size=20)
    x, y = _make_rising_signal(
        start_index=20,
        peak_index=35,
        baseline=0.2,
        amplitude=10.0,
        background=background,
    )
    rise_start = utils.find_rise_start(list(x), list(y))

    assert rise_start.is_fallback is False
    assert rise_start.x == pytest.approx(x[19])
    assert rise_start.y == pytest.approx(y[19])
    assert rise_start.peak_x == pytest.approx(x[35])
    assert rise_start.peak_y == pytest.approx(y[35])


def test_find_rise_start_uses_minimum_before_peak_after_background() -> None:
    background = np.array([0.0, 1.0, -1.0, 1.0, -1.0] * 4, dtype=float)
    x, y = _make_rising_signal(
        start_index=25,
        peak_index=35,
        baseline=10.0,
        amplitude=40.0,
        background=background,
    )
    rise_start = utils.find_rise_start(list(x), list(y))

    assert rise_start.is_fallback is False
    assert rise_start.x == pytest.approx(x[24])
    assert rise_start.y == pytest.approx(y[24])


def test_find_rise_start_ignores_early_noise_minimum() -> None:
    rng = np.random.default_rng(1)
    background = rng.normal(0.0, 0.01, size=20)
    x, y = _make_rising_signal(
        start_index=20,
        peak_index=35,
        baseline=5.0,
        amplitude=100.0,
        background=background,
    )
    rise_start = utils.find_rise_start(list(x), list(y))

    assert rise_start.is_fallback is False
    assert rise_start.x == pytest.approx(x[19])
    assert rise_start.y == pytest.approx(y[19])


def test_find_rise_start_rejects_single_spike() -> None:
    x = np.arange(60, dtype=float)
    y = np.zeros_like(x)
    y[20] = 1.0
    y[30:41] = np.linspace(2.0, 20.0, 11)
    y[41:] = np.linspace(18.0, 10.0, len(y) - 41)

    rise_start = utils.find_rise_start(list(x), list(y))

    assert rise_start.is_fallback is False
    assert rise_start.x == pytest.approx(x[29])
    assert rise_start.y == pytest.approx(y[29])


def test_find_rise_start_uses_minimum_before_single_peak() -> None:
    x = np.arange(40, dtype=float)
    y = np.zeros_like(x)
    y[25] = 10.0

    rise_start = utils.find_rise_start(list(x), list(y))

    assert rise_start.is_fallback is False
    assert rise_start.x == pytest.approx(x[24])
    assert rise_start.y == pytest.approx(y[24])
    assert rise_start.peak_x == pytest.approx(x[25])
    assert rise_start.peak_y == pytest.approx(y[25])


def test_estimate_pl_envelope_handles_unsorted_input() -> None:
    wavelength = np.array([500.0, 490.0, 510.0, 480.0, 520.0])
    intensity = np.array([10.0, 8.0, 9.0, 7.0, 6.0])

    envelope = utils.estimate_pl_envelope(
        wavelength,
        intensity,
        window_length=9,
        polyorder=2,
    )

    assert len(envelope) == len(wavelength)
    assert np.all(envelope > 0)


def test_fabry_prefit_estimates_synthetic_phase_and_finesse() -> None:
    rng = np.random.default_rng(42)
    wavelength = np.linspace(470.0, 560.0, 640)
    pl_envelope = 10000.0 * np.exp(-0.5 * ((wavelength - 515.0) / 20.0) ** 2) + 200
    phase_true = 98000.0
    finesse_true = 0.1
    denominator = 0.5 + finesse_true * np.sin(phase_true / wavelength) ** 2
    intensity = pl_envelope / denominator + rng.normal(0.0, 20.0, wavelength.size)

    envelope = utils.estimate_pl_envelope(
        wavelength,
        intensity,
        window_length=151,
        polyorder=3,
    )
    wavelength_out, _, fringe, _ = utils.extract_fabry_fringe(
        wavelength,
        intensity,
        envelope=envelope,
    )
    phase_fft, _, _ = utils.estimate_fabry_phase_fft(
        wavelength_out,
        fringe,
        freq_min=10000,
        freq_max=60000,
    )
    phase_est, finesse_est, fit_params, fit_curve = utils.fit_fabry_fringe_u_space(
        wavelength_out,
        fringe,
        phase0=phase_fft,
        finesse0=finesse_true,
        phase_bounds=(80000, 120000),
        finesse_bounds=(0, 0.5),
    )

    assert phase_est == pytest.approx(phase_true, rel=0.02)
    assert finesse_est == pytest.approx(finesse_true, abs=0.03)
    assert fit_params.shape == (4,)
    assert fit_curve.shape == wavelength.shape


@pytest.mark.skip("deprecated on version 0.6.0")
@pytest.mark.parametrize("x0", [0.1, 0.2])
@pytest.mark.parametrize("tau", [0.1, 0.2, 0.3, 0.4])
@pytest.mark.parametrize("seed", [0, 1])
def test_determine_fit_range_dc(x0: float, tau: float, seed: int) -> None:
    x = np.linspace(0, 1, 500)
    np.random.seed(seed)
    noise = np.random.normal(0, 1e-2, size=x.size)
    y = np.where(x - x0 > 0, np.exp(-(x - x0) / tau), 0) + noise
    fit_range = utils.determine_fit_range_dc(list(x), list(y))
    index = (x > fit_range[0]) & (x < fit_range[1])
    params, _ = optimize.curve_fit(
        lambda x, a, tau: a * np.exp(-(x - x0) / tau),
        x[index],
        y[index],
        bounds=(0, np.inf),
    )
    a_err = abs((params[0] - 1.0) / (y.max() - y.min()))
    tau_err = abs((params[1] - tau) / (x.max() - x.min()))
    eps = 1e-2
    assert a_err < eps, f"a_err is too large: {a_err:.6g}, {params[0]:.6g}"
    assert tau_err < eps, f"tau_err is too large: {tau_err:.6g}"


@pytest.mark.parametrize("a", [0.1, 1.0, 5.0])
@pytest.mark.parametrize("x0", [-0.5, -0.25, 0.0, 0.25, 0.5])
@pytest.mark.parametrize("seed", [0, 1])
def test_curve_fit(a: float, x0: float, seed: int) -> None:
    x0 = x0 * np.pi
    x = np.linspace(0, 2 * np.pi, 100)
    np.random.seed(seed)
    noise = np.random.uniform(-a * 0.1, a * 0.1, size=x.size)
    y = a * np.sin(x - x0) + noise
    params, cov = utils.curve_fit(
        lambda x, a, x0: a * np.sin(x - x0),
        list(x),
        list(y),
        bounds=[(0, -np.inf), (np.inf, np.inf)],
    )
    a_err = abs((params[0] - a) / (2 * a))
    x0_err = abs((params[1] - x0) / (x.max() - x.min()))
    eps = 1e-2
    assert a_err < eps, f"a_err is too large: {a_err:.6g},  {a:.6g}, {params[0]:.6g}"
    assert x0_err < eps, f"x0_err is too large: {x0_err:.6g}, {x0:.6g}, {params[1]:.6g}"
