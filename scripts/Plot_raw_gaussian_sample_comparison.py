from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import integrate, optimize, signal

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
SRC = ROOT / "src"
for import_path in (SCRIPTS_DIR, SRC):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from Gaussian_integral import read_integrals_from_excel  # noqa: E402
from Integral import (  # noqa: E402
    AnalysisConditions,
    analyze_file,
    collect_input_files,
)
from tlab_analysis import trpl  # noqa: E402


DEFAULT_SAMPLE_DIRS = {
    "1537": (
        ROOT
        / "data"
        / "2026"
        / "2026-07-1537"
        / "2026.7.16(1537温度依存)"
    ),
    "1541": ROOT / "data" / "2026" / "2026-07-27-1541" / "温度依存性",
    "1542": ROOT / "data" / "2026" / "2026-07-30-1542",
}
DEFAULT_WORKBOOKS: dict[str, Path | None] = {
    "1537": DEFAULT_SAMPLE_DIRS["1537"]
    / "h-analysis_1537(温度依存0716)_kimura.xlsx",
    "1541": DEFAULT_SAMPLE_DIRS["1541"]
    / "h-analysis_1541(温度依存)_kimura.xlsx",
    "1542": None,
}
DEFAULT_OUTPUT_DIR = ROOT / "results" / "2026"
DEFAULT_OUTPUT_CSV = (
    DEFAULT_OUTPUT_DIR / "raw_vs_gaussian_sample_comparison_plot.csv"
)
DEFAULT_OUTPUT_PNG = (
    DEFAULT_OUTPUT_DIR / "raw_vs_gaussian_sample_comparison.png"
)


def double_gaussian(
    wavelength: npt.NDArray[np.float64],
    amplitude1: float,
    center1: float,
    sigma1: float,
    amplitude2: float,
    center2: float,
    sigma2: float,
) -> npt.NDArray[np.float64]:
    """Return the sum of two Gaussian components without a baseline."""
    component1 = amplitude1 * np.exp(
        -0.5 * ((wavelength - center1) / sigma1) ** 2
    )
    component2 = amplitude2 * np.exp(
        -0.5 * ((wavelength - center2) / sigma2) ** 2
    )
    return np.asarray(component1 + component2, dtype=np.float64)


def fit_double_gaussian_integral(
    wavelength: npt.NDArray[np.float64],
    intensity: npt.NDArray[np.float64],
) -> dict[str, float]:
    """Fit two Gaussians and return measured/full integrals and diagnostics."""
    x = np.asarray(wavelength, dtype=np.float64)
    y = np.asarray(intensity, dtype=np.float64)
    if (
        x.ndim != 1
        or y.ndim != 1
        or len(x) != len(y)
        or len(x) < 7
        or not np.all(np.isfinite(x))
        or not np.all(np.isfinite(y))
        or np.any(np.diff(x) <= 0)
        or np.any(y < 0)
    ):
        raise ValueError("Gaussian fit requires finite ordered 1D non-negative data.")
    if float(y.max()) <= 0:
        raise ValueError("Gaussian fit requires a positive spectrum.")

    peak_indices, _ = signal.find_peaks(
        y,
        distance=max(1, len(y) // 8),
        prominence=max(float(y.max()) * 0.02, 1.0),
    )
    if len(peak_indices) >= 2:
        initial_indices = peak_indices[
            np.argsort(y[peak_indices], kind="stable")[-2:]
        ]
    else:
        strongest = int(np.argmax(y))
        second = min(len(y) - 1, strongest + max(1, len(y) // 8))
        if second == strongest:
            second = max(0, strongest - max(1, len(y) // 8))
        initial_indices = np.array([strongest, second])
    initial_indices = np.sort(initial_indices)

    spacing = float(np.median(np.diff(x)))
    span = float(x[-1] - x[0])
    minimum_sigma = max(3.0 * spacing, 0.5)
    initial_sigma = max(span / 12.0, minimum_sigma)
    initial = [
        max(float(y[initial_indices[0]]), 1.0),
        float(x[initial_indices[0]]),
        initial_sigma,
        max(float(y[initial_indices[1]]), 1.0),
        float(x[initial_indices[1]]),
        initial_sigma,
    ]
    lower = [0.0, x[0], minimum_sigma, 0.0, x[0], minimum_sigma]
    upper = [
        np.inf,
        x[-1],
        span / 2.0,
        np.inf,
        x[-1],
        span / 2.0,
    ]
    parameters, _ = optimize.curve_fit(
        double_gaussian,
        x,
        y,
        p0=initial,
        bounds=(lower, upper),
        maxfev=200_000,
    )
    if parameters[1] > parameters[4]:
        parameters = parameters[[3, 4, 5, 0, 1, 2]]
    fitted = double_gaussian(x, *parameters)
    residual_sum = float(np.square(y - fitted).sum())
    total_sum = float(np.square(y - y.mean()).sum())
    r_squared = 1.0 - residual_sum / total_sum if total_sum > 0 else 1.0
    measured_integral = float(integrate.trapezoid(fitted, x))
    full_integral = math.sqrt(2.0 * math.pi) * (
        parameters[0] * parameters[2] + parameters[3] * parameters[5]
    )
    return {
        "gaussian_integral_counts_nm": measured_integral,
        "gaussian_full_integral_counts_nm": float(full_integral),
        "gaussian_fit_r_squared": r_squared,
        "gaussian1_amplitude": float(parameters[0]),
        "gaussian1_center_nm": float(parameters[1]),
        "gaussian1_sigma_nm": float(parameters[2]),
        "gaussian2_amplitude": float(parameters[3]),
        "gaussian2_center_nm": float(parameters[4]),
        "gaussian2_sigma_nm": float(parameters[5]),
    }


def _raw_peak_spectrum(
    filepath: Path,
    conditions: AnalysisConditions,
    wavelength_scale: float,
) -> tuple[float, float, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    metadata, result = analyze_file(filepath, conditions)
    if metadata.temperature_K is None:
        raise ValueError(f"Temperature was not found in filename: {filepath}")
    data = trpl.read_file(filepath)
    times = np.sort(data.time.unique()).astype(np.float64)
    image = data.to_streak_image().astype(np.float64)
    background_mask = (times >= conditions.background_start) & (
        times <= conditions.background_end
    )
    background_mean = image[background_mask].mean(axis=0)
    spectrum = np.maximum(image[result.peak_index] - background_mean, 0.0)
    wavelength = (
        np.sort(data.wavelength.unique()).astype(np.float64)
        * wavelength_scale
    )
    return (
        float(metadata.temperature_K),
        result.integrated_emission_intensity,
        wavelength,
        spectrum,
    )


def build_raw_gaussian_comparison_table(
    sample_files: dict[str, list[Path]],
    workbooks: dict[str, Path | None],
    conditions: AnalysisConditions,
    wavelength_scale: float = 4.0,
    reference_temperature: float = 10.0,
) -> pd.DataFrame:
    """Build raw totals and Gaussian integrals for multiple sample series."""
    rows: list[dict[str, object]] = []
    for sample_id, input_files in sample_files.items():
        workbook = workbooks.get(sample_id)
        workbook_integrals = (
            {
                item.temperature_K: item
                for item in read_integrals_from_excel(workbook)
            }
            if workbook is not None
            else {}
        )
        for filepath in input_files:
            temperature, raw_total, wavelength, spectrum = _raw_peak_spectrum(
                filepath,
                conditions,
                wavelength_scale,
            )
            if workbook is not None:
                if temperature not in workbook_integrals:
                    raise ValueError(
                        f"Workbook lacks {temperature:g} K for {sample_id}."
                    )
                integral = workbook_integrals[temperature]
                gaussian_values = {
                    "gaussian_integral_counts_nm": (
                        integral.gaussian_sum_integral_counts_nm
                    ),
                    "gaussian_full_integral_counts_nm": (
                        integral.gaussian_sum_full_integral_counts_nm
                    ),
                    "gaussian_fit_r_squared": np.nan,
                    "gaussian1_amplitude": np.nan,
                    "gaussian1_center_nm": np.nan,
                    "gaussian1_sigma_nm": np.nan,
                    "gaussian2_amplitude": np.nan,
                    "gaussian2_center_nm": np.nan,
                    "gaussian2_sigma_nm": np.nan,
                }
                gaussian_source = f"h-analysis workbook: {workbook}"
            else:
                gaussian_values = fit_double_gaussian_integral(
                    wavelength,
                    spectrum,
                )
                gaussian_source = "double-Gaussian fit to raw peak spectrum"
            rows.append(
                {
                    "sample_id": sample_id,
                    "source_file": str(filepath),
                    "temperature_K": temperature,
                    "raw_total_emission_amount": raw_total,
                    "normalized_raw_total_emission": np.nan,
                    **gaussian_values,
                    "normalized_gaussian_integral": np.nan,
                    "gaussian_source": gaussian_source,
                    "background_start": conditions.background_start,
                    "background_end": conditions.background_end,
                    "wavelength_scale": wavelength_scale,
                }
            )

    table = pd.DataFrame(rows)
    for grouped_sample_id, indices in table.groupby("sample_id").groups.items():
        sample = table.loc[indices]
        reference = sample[
            np.isclose(
                sample["temperature_K"],
                reference_temperature,
                rtol=0.0,
                atol=1e-9,
            )
        ]
        if len(reference) != 1:
            raise ValueError(
                f"Sample {grouped_sample_id} must contain one "
                f"{reference_temperature:g} K reference."
            )
        raw_reference = float(reference["raw_total_emission_amount"].iloc[0])
        gaussian_reference = float(
            reference["gaussian_integral_counts_nm"].iloc[0]
        )
        table.loc[indices, "normalized_raw_total_emission"] = (
            sample["raw_total_emission_amount"] / raw_reference
        )
        table.loc[indices, "normalized_gaussian_integral"] = (
            sample["gaussian_integral_counts_nm"] / gaussian_reference
        )

    table = table.sort_values(
        ["sample_id", "temperature_K"], kind="stable"
    ).reset_index(drop=True)
    required_numeric = table[
        [
            "temperature_K",
            "raw_total_emission_amount",
            "normalized_raw_total_emission",
            "gaussian_integral_counts_nm",
            "gaussian_full_integral_counts_nm",
            "normalized_gaussian_integral",
            "background_start",
            "background_end",
            "wavelength_scale",
        ]
    ].to_numpy(dtype=float)
    if not np.all(np.isfinite(required_numeric)):
        raise ValueError("Raw/Gaussian comparison contains non-finite values.")
    return table


def write_raw_gaussian_comparison_outputs(
    table: pd.DataFrame,
    output_csv: Path,
    output_png: Path,
) -> None:
    """Write exact comparison values and one normalized panel per sample."""
    required_columns = {
        "sample_id",
        "temperature_K",
        "normalized_raw_total_emission",
        "normalized_gaussian_integral",
    }
    if not required_columns.issubset(table.columns):
        raise ValueError("Raw/Gaussian table is missing plot columns.")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_csv, index=False)

    samples = sorted(table["sample_id"].astype(str).unique())
    figure, axes = plt.subplots(
        1,
        len(samples),
        figsize=(5.0 * len(samples), 4.8),
        sharey=True,
        squeeze=False,
    )
    for axis, sample_id in zip(axes.flat, samples, strict=True):
        sample = table[table["sample_id"].astype(str) == sample_id]
        axis.plot(
            sample["temperature_K"],
            sample["normalized_raw_total_emission"],
            color="#1f77b4",
            marker="o",
            linewidth=2,
            label="Raw: time × wavelength total",
        )
        axis.plot(
            sample["temperature_K"],
            sample["normalized_gaussian_integral"],
            color="#ff7f0e",
            marker="s",
            linewidth=2,
            label="Two-Gaussian wavelength integral",
        )
        axis.set_yscale("log")
        axis.set_xlabel("Temperature (K)")
        axis.set_title(sample_id)
        axis.grid(True, which="both", alpha=0.3)
    axes.flat[0].set_ylabel("Normalized emission metric (10 K = 1)")
    axes.flat[-1].legend(loc="best")
    figure.suptitle("Raw-data total emission versus Gaussian wavelength integral")
    figure.tight_layout()
    figure.savefig(output_png, dpi=200, bbox_inches="tight")
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare raw time-and-wavelength totals with two-Gaussian "
            "wavelength integrals for 1537, 1541, and 1542."
        )
    )
    parser.add_argument("--background-start", type=float, default=400.0)
    parser.add_argument("--background-end", type=float, default=490.0)
    parser.add_argument("--wavelength-scale", type=float, default=4.0)
    parser.add_argument("--reference-temperature", type=float, default=10.0)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--output-png", type=Path, default=DEFAULT_OUTPUT_PNG)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sample_files = {
        sample_id: collect_input_files(input_dir)
        for sample_id, input_dir in DEFAULT_SAMPLE_DIRS.items()
    }
    conditions = AnalysisConditions(
        background_start=args.background_start,
        background_end=args.background_end,
        threshold_sigma=3.0,
        min_consecutive_pixels=3,
    )
    table = build_raw_gaussian_comparison_table(
        sample_files,
        DEFAULT_WORKBOOKS,
        conditions,
        wavelength_scale=args.wavelength_scale,
        reference_temperature=args.reference_temperature,
    )
    write_raw_gaussian_comparison_outputs(
        table,
        args.output_csv,
        args.output_png,
    )
    print(f"samples: {table['sample_id'].nunique()}")
    print(f"measurements: {len(table)}")
    print(f"plot CSV: {args.output_csv}")
    print(f"graph: {args.output_png}")


if __name__ == "__main__":
    main()
