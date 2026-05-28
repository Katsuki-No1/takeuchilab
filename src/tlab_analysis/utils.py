from __future__ import annotations

import bisect
import dataclasses
import typing as t
from collections import abc

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import interpolate, optimize, signal


def validate_xdata_and_ydata(
    xdata: abc.Collection[float], ydata: abc.Collection[float]
) -> None:
    """
    Validates `xdata` and `ydata`.

    Parameters
    ----------
    xdata : collections.abc.Collection[float]
        The independent data for x axis.
    ydata : collections.abc.Collection[float]
        The dependent data for y axis.

    Raises
    ------
    ValueError
        If either `xdata` or `ydata` is invalid.

    Notes
    -----
    Validation List
        - `xdata` and `ydata` must be the same length.
        - Both `xdata` and `ydata` must not be empty.
    """
    if not len(xdata) == len(ydata):
        raise ValueError("The length of `xdata` and `ydata` must be the same")
    if len(xdata) == 0 or len(ydata) == 0:
        raise ValueError("`xdata` and `ydata` must not be empty")


def smooth(x: abc.Collection[float], window: int | float = 3) -> list[float]:
    """
    Smooths an array by mean filtering.

    Parameters
    ----------
    x : collections.abc.Collection[float]
        A sequence of numbers to be smoothed.
    window : int | float
        The window size for mean filtering.
        if `window` < 1, the value will be interpreted
        as the ratio to the length of `x`.

    Returns
    -------
    list[float]
        A list of smoothed values.

    Examples
    --------
    >>> x = np.arange(10)
    >>> smooth(x)
    [0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 8.5]
    >>> smooth(x, window=3)
    [0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 8.5]
    >>> smooth(x, window=0.3)
    [0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 8.5]
    """
    if window < 0:
        raise ValueError(f"`window` must be a positive number: {window}")
    elif 0 < window <= 1:
        _window = int(len(x) * window)
    else:
        _window = int(window)
    return (
        pd.Series(list(x)).rolling(_window, center=True, min_periods=1).mean().to_list()
    )


def _as_sorted_arrays(
    xdata: abc.Collection[float],
    ydata: abc.Collection[float],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    validate_xdata_and_ydata(xdata, ydata)
    x = np.asarray(list(xdata), dtype=float)
    y = np.asarray(list(ydata), dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    if not finite.any():
        raise ValueError("`xdata` and `ydata` must contain finite values")
    x = x[finite]
    y = y[finite]
    order = np.argsort(x)
    return x[order], y[order]


def _odd_window_length(n: int, window_length: int, polyorder: int) -> int:
    window = min(max(int(window_length), polyorder + 2), n)
    if window % 2 == 0:
        window -= 1
    if window <= polyorder:
        window = polyorder + 1
        if window % 2 == 0:
            window += 1
    return min(window, n if n % 2 == 1 else n - 1)


def estimate_pl_envelope(
    wavelength: abc.Collection[float],
    intensity: abc.Collection[float],
    *,
    method: str = "savgol",
    window_length: int = 101,
    polyorder: int = 3,
    floor: float | None = None,
) -> npt.NDArray[np.float64]:
    """
    Estimates a smooth PL envelope from a wavelength spectrum.

    Parameters
    ----------
    wavelength : collections.abc.Collection[float]
        Wavelength values in nanometers.
    intensity : collections.abc.Collection[float]
        Observed PL intensity.
    method : str
        Envelope method. Currently only ``"savgol"`` is supported.
    window_length : int
        Savitzky-Golay window length. It is clipped to the data size and forced
        to be odd.
    polyorder : int
        Polynomial order for the Savitzky-Golay filter.
    floor : float | None
        Minimum allowed envelope value. If omitted, a small positive value is
        estimated from the data.

    Returns
    -------
    numpy.ndarray
        Estimated envelope aligned with wavelength sorted in ascending order.
    """
    wavelength_array, intensity_array = _as_sorted_arrays(wavelength, intensity)
    if method != "savgol":
        raise ValueError(f"Unsupported envelope method: {method}")

    data_floor = (
        float(floor)
        if floor is not None
        else max(float(np.nanmax(np.abs(intensity_array))) * 1e-9, 1e-12)
    )
    if len(wavelength_array) <= polyorder + 2:
        return np.maximum(intensity_array, data_floor)

    window = _odd_window_length(len(wavelength_array), window_length, polyorder)
    envelope = signal.savgol_filter(
        intensity_array,
        window_length=window,
        polyorder=min(polyorder, window - 1),
        mode="interp",
    )
    return np.maximum(envelope, data_floor)


def extract_fabry_fringe(
    wavelength: abc.Collection[float],
    intensity: abc.Collection[float],
    *,
    envelope: abc.Collection[float] | None = None,
    mode: str = "denominator",
    epsilon: float = 1e-12,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """
    Extracts the Fabry-Perot fringe from an observed PL spectrum.

    The assumed observation model is
    ``I_obs(lambda) = I_PL(lambda) / D(lambda)`` where lambda is wavelength in nm.
    In ``mode="denominator"``, the extracted fringe is
    ``R(lambda) = I_env(lambda) / I_obs(lambda)`` and ``u = 1 / lambda``.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]
        ``wavelength``, ``u``, ``fringe``, and ``envelope`` arrays aligned with
        wavelength sorted in ascending order.
    """
    if mode != "denominator":
        raise ValueError(f"Unsupported fringe extraction mode: {mode}")

    wavelength_array, intensity_array = _as_sorted_arrays(wavelength, intensity)
    if envelope is None:
        envelope_array = estimate_pl_envelope(wavelength_array, intensity_array)
    else:
        _, envelope_array = _as_sorted_arrays(wavelength, envelope)

    denominator = np.where(
        np.abs(intensity_array) < epsilon,
        np.sign(intensity_array) * epsilon + (intensity_array == 0) * epsilon,
        intensity_array,
    )
    fringe = envelope_array / denominator
    u = 1.0 / wavelength_array
    return wavelength_array, u, fringe, envelope_array


def estimate_fabry_phase_fft(
    wavelength: abc.Collection[float],
    fringe: abc.Collection[float],
    *,
    freq_min: float = 5000.0,
    freq_max: float = 80000.0,
    n_grid: int | None = None,
    apply_window: bool = True,
    fallback_phase: float = 97919.534816,
) -> tuple[float, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Estimates Fabry-Perot phase from a fringe in inverse-wavelength space.

    The denominator model is ``D(lambda) = 0.5 + F sin^2(P / lambda)``.
    With ``u = 1 / lambda``, this becomes
    ``D(u) = 0.5 + F / 2 - F / 2 cos(2 P u)``. Comparing with
    ``cos(2 pi f u)`` gives ``P = pi f``.

    Returns
    -------
    tuple[float, numpy.ndarray, numpy.ndarray]
        Estimated ``fp_phase`` in nm, FFT frequency in u-space, and FFT
        amplitude spectrum.
    """
    import warnings

    wavelength_array, fringe_array = _as_sorted_arrays(wavelength, fringe)
    u = 1.0 / wavelength_array
    order = np.argsort(u)
    u = u[order]
    fringe_array = fringe_array[order]

    if len(u) < 4 or u.max() <= u.min():
        warnings.warn("FFT phase estimate needs at least four distinct points")
        return fallback_phase, np.array([], dtype=float), np.array([], dtype=float)

    grid_size = int(n_grid or max(256, min(4096, len(u) * 4)))
    u_grid = np.linspace(float(u.min()), float(u.max()), grid_size)
    fringe_grid = np.interp(u_grid, u, fringe_array)
    signal_for_fft = fringe_grid - np.mean(fringe_grid)
    if apply_window:
        signal_for_fft = signal_for_fft * np.hanning(len(signal_for_fft))

    spacing = float(u_grid[1] - u_grid[0])
    freq = np.fft.rfftfreq(len(u_grid), d=spacing)
    spectrum = np.abs(np.fft.rfft(signal_for_fft))
    mask = (freq >= freq_min) & (freq <= freq_max)
    if not mask.any() or np.nanmax(spectrum[mask]) <= 0:
        warnings.warn("No clear FFT peak was found; using fallback phase")
        return fallback_phase, freq, spectrum

    peak_index = np.flatnonzero(mask)[int(np.argmax(spectrum[mask]))]
    return float(np.pi * freq[peak_index]), freq, spectrum


def fit_fabry_fringe_u_space(
    wavelength: abc.Collection[float],
    fringe: abc.Collection[float],
    *,
    phase0: float | None = None,
    finesse0: float | None = None,
    phase_bounds: tuple[float, float] = (1.0, 200000.0),
    finesse_bounds: tuple[float, float] = (0.0, 1.0),
    loss: str = "soft_l1",
    max_nfev: int = 5000,
) -> tuple[
    float,
    float,
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """
    Fits an extracted Fabry-Perot fringe in inverse-wavelength space.

    The fitted helper model is ``fringe(u) = C + A sin^2(P u + phi)`` where
    ``u = 1 / wavelength`` in 1/nm. ``P`` is returned as the initial
    ``fp_phase`` for the final PL fit. ``C`` and ``phi`` are nuisance parameters
    used only for this prefit. The returned ``fp_finesse`` rescales ``A`` to the
    final denominator baseline of 0.5, so envelope-scale errors do not directly
    bias the final initial value.
    """
    wavelength_array, fringe_array = _as_sorted_arrays(wavelength, fringe)
    u = 1.0 / wavelength_array
    order = np.argsort(u)
    u_fit = u[order]
    fringe_fit = fringe_array[order]

    if phase0 is None:
        phase0 = estimate_fabry_phase_fft(wavelength_array, fringe_array)[0]
    amplitude0 = float(np.nanpercentile(fringe_fit, 95) - np.nanpercentile(fringe_fit, 5))
    amplitude0 = max(amplitude0, 1e-6)
    if finesse0 is None:
        finesse0 = amplitude0
    c0 = float(np.nanmedian(fringe_fit))
    initial = np.array([c0, finesse0, phase0, 0.0], dtype=float)
    lower = np.array([-np.inf, finesse_bounds[0], phase_bounds[0], -2 * np.pi])
    upper = np.array([np.inf, finesse_bounds[1], phase_bounds[1], 2 * np.pi])
    initial = np.clip(initial, lower, upper)

    def fringe_model(
        params: npt.NDArray[np.float64],
        x: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        c, amplitude, phase, phi = params
        return c + amplitude * np.sin(phase * x + phi) ** 2

    scale = max(float(np.nanstd(fringe_fit)), 1e-12)
    result = optimize.least_squares(
        lambda params: (fringe_model(params, u_fit) - fringe_fit) / scale,
        initial,
        bounds=(lower, upper),
        loss=loss,
        max_nfev=max_nfev,
        x_scale="jac",
    )
    fit_params = result.x
    fit_curve = fringe_model(fit_params, u)
    c, amplitude = float(fit_params[0]), float(fit_params[1])
    finesse_est = amplitude if c <= 0 or not np.isfinite(c) else amplitude * 0.5 / c
    finesse_est = float(np.clip(finesse_est, finesse_bounds[0], finesse_bounds[1]))
    return float(fit_params[2]), finesse_est, fit_params, fit_curve


@dataclasses.dataclass(frozen=True)
class Peak:
    x: float
    """The horizontal value of the peak point."""
    y: float
    """The vertical value of the peak point."""
    x0: float = dataclasses.field(repr=False)
    """The left end of the peak witdh."""
    x1: float = dataclasses.field(repr=False)
    """The right end of the peak width."""
    y0: float = dataclasses.field(repr=False)
    """The peak width height."""

    @property
    def width(self) -> float:
        """The full width at half maximum."""
        return self.x1 - self.x0


@dataclasses.dataclass(frozen=True)
class RiseStart:
    """Diagnostics for the detected start point of a rising curve."""

    x: float
    y: float
    peak_x: float
    peak_y: float
    is_fallback: bool


@dataclasses.dataclass(frozen=True)
class _BackgroundSignal:
    values: pd.Series
    end_index: int


def _find_background_signal(
    df: pd.DataFrame,
    *,
    window: int,
    k: int,
) -> _BackgroundSignal:
    rolling = df["y"].rolling(window)
    sup_noise = rolling.mean().to_numpy() + k * rolling.std().to_numpy()
    mask = df["y"].gt(sup_noise).shift(-1, fill_value=False)
    background_end_index = np.flatnonzero(mask.to_numpy())
    if len(background_end_index) == 0:
        return _BackgroundSignal(pd.Series(dtype=float), 0)
    end_index = int(background_end_index[0])
    background = df["y"][df["x"].le(float(df["x"].iloc[end_index]))]
    return _BackgroundSignal(background, end_index)


def _trim_background_signal(background: pd.Series) -> pd.Series:
    if background.empty:
        return background
    lower = background.quantile(0.05)
    upper = background.quantile(0.95)
    return background[background.between(lower, upper)]


def _get_background_stats(
    background: pd.Series,
    *,
    fallback_zero: bool,
) -> tuple[float, float]:
    trimmed = _trim_background_signal(background)
    baseline = float(trimmed.mean())
    noise_std = float(trimmed.std(ddof=0))
    if fallback_zero:
        baseline = baseline if np.isfinite(baseline) else 0.0
        noise_std = noise_std if np.isfinite(noise_std) else 0.0
    return baseline, noise_std


def find_peaks(
    xdata: abc.Collection[float],
    ydata: abc.Collection[float],
    *,
    spline_size: int = 1000,
    width: int = 50,
    width_height_ratio: float = 0.5,
    **kwargs: t.Any,
) -> list[Peak]:
    """
    Finds peaks of a curve.

    Parameters
    ----------
    xdata : collections.abc.Collection[float]
        The independent data for x axis.
    ydata : collections.abc.Collection[float]
        The dependent data for y axis.
    spline_size : int
        The number of points for spline interpolation.
    width : int
        Required width of peaks in samples.
        See https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.find_peaks.html
        for detail.
    width_height_ratio : float
        The ratio of peak width height to peak height.
    kwargs : Any
        The keyword arguments for `scipy.signal.find_peaks`.
        See https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.find_peaks.html
        for detail.

    Returns
    -------
    list[Peak]
        A list of Peak object found in the curve.

    Examples
    --------
    >>> x = np.linspace(-2, 2, 11)
    >>> x
    array([-2. , -1.6, -1.2, -0.8, -0.4,  0. ,  0.4,  0.8,  1.2,  1.6,  2. ])
    >>> y = np.exp(-x**2)
    >>> y
    array([0.01831564, 0.07730474, 0.23692776, 0.52729242, 0.85214379,
           1.        , 0.85214379, 0.52729242, 0.23692776, 0.07730474,
           0.01831564])
    >>> find_peaks(x, y)
    [Peak(x=-0.002002002002001957, y=0.9999676167328615)]
    """
    # Create a B-spline curve
    spl = interpolate.make_smoothing_spline(xdata, ydata)
    x = np.linspace(min(xdata), max(xdata), spline_size)
    y = spl(x)
    # Extract peaks from the B-spline curve
    peaks, props = signal.find_peaks(y, width=width, **kwargs)
    # Create a list of Peak objects
    results: list[Peak] = list()
    for peak in peaks:
        # Finds peak half
        _spl = interpolate.UnivariateSpline(x, y - y[peak] * width_height_ratio, s=0)
        _roots = _spl.roots()
        _idx = bisect.bisect_left(_roots, x[peak])
        results.append(
            Peak(
                x=float(x[peak]),
                y=float(y[peak]),
                x0=float(_roots[_idx - 1] if _idx > 0 else x[0]),
                x1=float(_roots[_idx] if _idx < len(_roots) else x[-1]),
                y0=float(y[peak] * width_height_ratio),
            )
        )
    return results


def find_decay_range(
    x: abc.Collection[float],
    high: float = 0.9,
    low: float = 0.1,
) -> tuple[int, int]:
    """
    Finds the range of decay.

    Parameters
    ----------
    x : collections.abc.Collection[float]
        A sequence of numbers to find the decay range.
    high : float
        The ratio of the upper end to the maximum of `x`.
    low : float
        The ratio of the lower end to the maximum of `x`.

    Returns
    -------
    tuple[int, int]
        The indices of the decay range.

    Examples
    --------
    >>> x = [0, 0, 4, 12, 9, 6, 4, 3, 2, 2, 1, 0, 0]
    >>> find_decay_range(x)
    (4, 10)
    >>> x[4:10]
    [9, 6, 4, 3, 2, 2]
    >>> find_decay_range(x, high=0.7)
    (5, 10)
    >>> find_decay_range(x, low=0.2)
    (4, 8)
    """
    _x = np.array(x)
    max_index = _x.argmax()
    max_x = _x.max()
    left = (
        bisect.bisect_left(np.array(_x[max_index:] <= max_x * high), True) + max_index
    )
    right = (
        bisect.bisect_left(np.array(_x[max_index:] <= max_x * low), True) + max_index
    )
    return int(left), int(right)


def find_scdc(  # SCDC: the Start Coordinates of a Decay Curve
    xdata: abc.Collection[float],
    ydata: abc.Collection[float],
    *,
    _window: int = 10,
    _k: int = 2,
) -> tuple[float, float]:
    """
    Finds the start coordinates of a decay curve.

    Parameters
    ----------
    xdata : collections.abc.Collection[float]
        The independent data for x axis.
    ydata : collections.abc.Collection[float]
        The dependent data for y axis.

    Returns
    -------
    tuple[float, float]
        Coordinates of a start point of rising curve: (x, y).

    Examples
    --------
    >>> x = np.linspace(-5, 5, 1000)
    >>> np.random.seed(222)
    >>> x0, y0 = -2, 0.1
    >>> noise = np.random.normal(y0, 1e-3, size=len(x))
    >>> y = np.where(x - x0 > 0, np.exp(- (x - x0)), 0) + noise
    >>> find_scdc(x, y)
    (-2.017017017017017, 0.09983161220321969)

    See Also
    --------
    https://github.com/wasedatakeuchilab/tlab-analysis/blob/master/resources/images/utils/find_scdc.svg
    """
    validate_xdata_and_ydata(xdata, ydata)
    # Determine a range of the background signal
    window, k = _window, _k
    df = pd.DataFrame(dict(x=xdata, y=ydata))
    background = _find_background_signal(df, window=window, k=k)
    baseline, _ = _get_background_stats(background.values, fallback_zero=False)
    # Determine (x, y) coordinates of a start point
    index = np.arange(len(xdata))[
        (df.index < df["y"].argmax()) & (df["y"] < baseline)
    ].max()
    return (float(df["x"][index]), float(df["y"][index]))


def find_rise_start(
    xdata: abc.Collection[float],
    ydata: abc.Collection[float],
    *,
    _window: int = 10,
    _k: int = 2,
) -> RiseStart:
    """
    Finds the start point of a rising curve.

    The primary start point is the local minimum immediately before the peak,
    searched after the estimated background region.

    Parameters
    ----------
    xdata : collections.abc.Collection[float]
        The independent data for x axis.
    ydata : collections.abc.Collection[float]
        The dependent data for y axis.

    Returns
    -------
    RiseStart
        Diagnostics for the detected rise start.
    """
    validate_xdata_and_ydata(xdata, ydata)

    df = pd.DataFrame(dict(x=xdata, y=ydata))
    background = _find_background_signal(df, window=_window, k=_k)
    peak_index = int(df["y"].argmax())
    peak_x = float(df["x"].iloc[peak_index])
    peak_y = float(df["y"].iloc[peak_index])

    if peak_index > 0:
        y_values = df["y"].to_numpy(dtype=float)
        search_start_index = min(max(background.end_index, 0), peak_index - 1)
        pre_peak_y = y_values[search_start_index:peak_index]
        start_index = None
        for index in range(peak_index - 1, search_start_index, -1):
            if (
                y_values[index] <= y_values[index - 1]
                and y_values[index] < y_values[index + 1]
            ):
                start_index = index
                break
        if start_index is None:
            min_y = float(pre_peak_y.min())
            start_index = (
                int(np.flatnonzero(pre_peak_y == min_y)[-1]) + search_start_index
            )
        start_y = float(y_values[start_index])
        return RiseStart(
            x=float(df["x"].iloc[start_index]),
            y=start_y,
            peak_x=peak_x,
            peak_y=peak_y,
            is_fallback=False,
        )

    return RiseStart(
        x=peak_x,
        y=peak_y,
        peak_x=peak_x,
        peak_y=peak_y,
        is_fallback=True,
    )


def determine_fit_range_dc(
    xdata: abc.Collection[float],
    ydata: abc.Collection[float],
    *,
    spline_size: int = 1000,
    _decay_ratio: float = 0.10,
) -> tuple[float, float]:  # pragma: no cover
    """
    Determines a range of x axis for fitting to a decay curve.

    Parameters
    ----------
    xdata : collections.abc.Collection[float]
        The independent data for x axis.
    ydata : collections.abc.Collection[float]
        The dependent data for y axis.
    spline_size : int
        The number of points for spline interpolation.
    _decay_ratio : float
        ToDo: Add description.

    Returns
    -------
    tuple[float, float]
        A range of x.

    Examples
    --------
    >>> x = np.linspace(-5, 5, 1000)
    >>> x0 = -2
    >>> y = np.where(x - x0 > 0, np.exp(- (x - x0)), 0)
    >>> determine_fit_range_dc(x, y)
    (-1.9369369369369371, 0.3053053053053052)

    See Also
    --------
    https://github.com/wasedatakeuchilab/tlab-analysis/blob/master/resources/images/utils/determine_fit_range_dc.svg
    """
    import warnings

    warnings.warn(
        f"{determine_fit_range_dc.__name__} is deprecated "
        "and will be removed after version 0.6.0. "
        f"Use {find_decay_range.__name__} instead.",
        category=FutureWarning,
        stacklevel=2,
    )
    validate_xdata_and_ydata(xdata, ydata)
    # Create a B-Spline curve
    spl = interpolate.make_smoothing_spline(xdata, ydata)
    _x = np.linspace(min(xdata), max(xdata), spline_size)
    _y = spl(_x)
    # Find the fitting range
    df = pd.DataFrame(dict(x=_x, y=_y))
    left = df["x"][int(df["y"].shift(2).argmax())]
    right = df["x"][
        (df.index > df["y"].argmax()) & (df["y"].ge(_decay_ratio * df["y"].max()))
    ].max()
    return float(left), float(right)


def curve_fit(
    func: t.Any,
    xdata: abc.Collection[float],
    ydata: abc.Collection[float],
    *,
    spline_size: int = 1000,
    **kwargs: t.Any,
) -> t.Any:
    """
    Fits a non-linear function to data.

    Parameters
    ----------
    func : Any
        The model function, f(x, ...).
    xdata : collections.abc.Collection[float]
        The independent data for x axis.
    ydata : collections.abc.Collection[float]
        The dependent data for y axis.
    spline_size : int
        The number of points for spline interpolation.
    kwargs : Any
        The keyword arguments for `scipy.optimize.curve_fit`.
        See https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.curve_fit.html
        for detail.

    Returns
    -------
    Any
        The same as what `scipy.optimize.curve_fit` returns.
        See https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.curve_fit.html
        for detail.

    Examples
    --------
    >>> a = 1.0
    >>> x0 = np.pi / 4
    >>> x = np.linspace(0, 2 * np.pi, 100)
    >>> noise = np.random.uniform(-a * 0.1, a * 0.1, size=x.size)
    >>> y = a * np.sin(x - x0) + noise
    >>> f = lambda x, a, x0: a * np.sin(x - x0)
    >>> params, cov = curve_fit(f, x, y)
    >>> params
    array([1.00244564, 0.7667709 ])

    See also
    --------
    https://github.com/wasedatakeuchilab/tlab-analysis/blob/master/resources/images/utils/curve_fit.svg
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.curve_fit.html.
    """
    validate_xdata_and_ydata(xdata, ydata)
    # Create a B-Spline curve
    spl = interpolate.make_smoothing_spline(xdata, ydata)
    _x = np.linspace(min(xdata), max(xdata), spline_size)
    _y = spl(_x)
    return optimize.curve_fit(
        func,
        xdata=_x,
        ydata=_y,
        **kwargs,
    )
