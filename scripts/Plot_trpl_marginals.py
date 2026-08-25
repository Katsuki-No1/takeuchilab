from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from Integral import AnalysisConditions, analyze_file, collect_input_files  # noqa: E402


TIME_INTEGRATED_SPECTRUM = "time_integrated_spectrum"
WAVELENGTH_INTEGRATED_TRACE = "wavelength_integrated_time_trace"
DEFAULT_DATA_DIR = (
    ROOT / "data" / "2026" / "2026-07-27-1541" / "温度依存性"
)
DEFAULT_OUTPUT_DIR = ROOT / "results" / "2026" / "2026-07-27-1541"
DEFAULT_OUTPUT_CSV = (
    DEFAULT_OUTPUT_DIR / "trpl_time_and_wavelength_integrated_plot.csv"
)
DEFAULT_OUTPUT_PNG = (
    DEFAULT_OUTPUT_DIR / "trpl_time_and_wavelength_integrated_intensity.png"
)


def build_plot_table(
    input_files: list[Path],
    conditions: AnalysisConditions,
    wavelength_scale: float = 4.0,
) -> pd.DataFrame:
    """Build long-form time- and wavelength-integrated TRPL plot data."""
    if not input_files:
        raise ValueError("No raw .img files were provided.")
    if not np.isfinite(wavelength_scale) or wavelength_scale <= 0:
        raise ValueError("wavelength_scale must be a finite positive number.")

    tables: list[pd.DataFrame] = []
    for filepath in input_files:
        metadata, result = analyze_file(filepath, conditions)
        if metadata.temperature_K is None:
            raise ValueError(f"Temperature was not found in filename: {filepath}")

        spectrum = result.to_time_integrated_dataframe().rename(
            columns={
                "wavelength": "coordinate",
                "time_integrated_intensity": "integrated_intensity",
            }
        )
        spectrum["coordinate"] *= wavelength_scale
        spectrum.insert(0, "source_file", str(filepath))
        spectrum.insert(1, "temperature_K", metadata.temperature_K)
        spectrum.insert(2, "projection", TIME_INTEGRATED_SPECTRUM)
        spectrum.insert(4, "coordinate_unit", "nm")
        spectrum.insert(5, "peak_time", result.peak_time)
        spectrum["background_start"] = conditions.background_start
        spectrum["background_end"] = conditions.background_end
        spectrum["threshold_sigma"] = conditions.threshold_sigma
        spectrum["min_consecutive_pixels"] = (
            conditions.min_consecutive_pixels
        )
        spectrum["selection_rule"] = (
            "per_pixel_3sigma_and_3pixel_continuity"
        )
        tables.append(spectrum)

        trace = result.to_wavelength_integrated_dataframe().rename(
            columns={
                "time": "coordinate",
                "wavelength_integrated_intensity": "integrated_intensity",
            }
        )
        trace["coordinate"] -= result.peak_time
        trace.insert(0, "source_file", str(filepath))
        trace.insert(1, "temperature_K", metadata.temperature_K)
        trace.insert(2, "projection", WAVELENGTH_INTEGRATED_TRACE)
        trace.insert(4, "coordinate_unit", "ns")
        trace.insert(5, "peak_time", result.peak_time)
        trace["background_start"] = conditions.background_start
        trace["background_end"] = conditions.background_end
        trace["threshold_sigma"] = conditions.threshold_sigma
        trace["min_consecutive_pixels"] = conditions.min_consecutive_pixels
        trace["selection_rule"] = (
            "wavelength_sum_minus_tail_background_clipped_at_zero"
        )
        tables.append(trace)

    table = pd.concat(tables, ignore_index=True)
    numeric = table[
        ["temperature_K", "coordinate", "peak_time", "integrated_intensity"]
    ].to_numpy(dtype=float)
    if not np.all(np.isfinite(numeric)):
        raise ValueError("TRPL marginal plot data contain non-finite values.")
    if (table["integrated_intensity"] < 0).any():
        raise ValueError("TRPL marginal intensities must be non-negative.")

    projection_order = {
        TIME_INTEGRATED_SPECTRUM: 0,
        WAVELENGTH_INTEGRATED_TRACE: 1,
    }
    table["_projection_order"] = table["projection"].map(projection_order)
    return (
        table.sort_values(
            ["temperature_K", "_projection_order", "coordinate"],
            kind="stable",
        )
        .drop(columns="_projection_order")
        .reset_index(drop=True)
    )


def write_plot_outputs(
    table: pd.DataFrame,
    output_csv: Path,
    output_png: Path,
) -> None:
    """Write the long-form CSV and two-panel TRPL marginal graph."""
    required_columns = {
        "temperature_K",
        "projection",
        "coordinate",
        "integrated_intensity",
    }
    if not required_columns.issubset(table.columns):
        raise ValueError("TRPL marginal table is missing plot columns.")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_csv, index=False)

    figure, (spectrum_axis, time_axis) = plt.subplots(
        1,
        2,
        figsize=(13.2, 5.2),
    )
    temperatures = sorted(table["temperature_K"].unique())
    colors = plt.get_cmap("viridis")(
        np.linspace(0.05, 0.95, len(temperatures))
    )
    for temperature, color in zip(temperatures, colors, strict=True):
        temperature_data = table[table["temperature_K"] == temperature]
        spectrum = temperature_data[
            temperature_data["projection"] == TIME_INTEGRATED_SPECTRUM
        ]
        trace = temperature_data[
            temperature_data["projection"] == WAVELENGTH_INTEGRATED_TRACE
        ]
        spectrum_intensity = spectrum["integrated_intensity"].to_numpy(
            dtype=float, copy=True
        )
        trace_intensity = trace["integrated_intensity"].to_numpy(
            dtype=float, copy=True
        )
        spectrum_intensity[spectrum_intensity <= 0] = np.nan
        label = f"{temperature:g} K"
        spectrum_axis.plot(
            spectrum["coordinate"],
            spectrum_intensity,
            color=color,
            linewidth=1.6,
            label=label,
        )
        time_axis.plot(
            trace["coordinate"],
            trace_intensity,
            color=color,
            linewidth=1.6,
            label=label,
        )

    spectrum_axis.set_yscale("log")
    spectrum_axis.set_xlabel("Wavelength (nm)")
    spectrum_axis.set_ylabel("Time-integrated intensity (counts)")
    spectrum_axis.set_title("Integrated over time after the peak")
    spectrum_axis.grid(True, which="both", alpha=0.25)

    time_axis.set_yscale("symlog", linthresh=1.0)
    time_axis.set_xlabel("Time after peak (ns)")
    time_axis.set_ylabel("Background-corrected wavelength sum (counts)")
    time_axis.set_title("Wavelength sum above tail background")
    time_axis.grid(True, which="both", alpha=0.25)
    time_axis.legend(
        title="Temperature",
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
    )

    condition_columns = [
        "background_start",
        "background_end",
        "threshold_sigma",
        "min_consecutive_pixels",
    ]
    if all(column in table.columns for column in condition_columns):
        for column in condition_columns:
            if table[column].nunique(dropna=False) != 1:
                raise ValueError(f"TRPL marginal table contains mixed {column}.")
        subtitle = (
            f"tail background {table['background_start'].iloc[0]:g}–"
            f"{table['background_end'].iloc[0]:g} ns"
        )
    else:
        subtitle = "significant post-peak signal"
    figure.suptitle(f"TRPL marginal intensities ({subtitle})")
    figure.tight_layout()
    figure.savefig(output_png, dpi=200, bbox_inches="tight")
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot time-integrated spectra and wavelength-integrated time "
            "traces from the same raw TRPL measurements."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing temperature-dependent raw .img files.",
    )
    parser.add_argument(
        "--background-start",
        type=float,
        default=400.0,
        help="Inclusive common decayed-tail background start.",
    )
    parser.add_argument(
        "--background-end",
        type=float,
        default=490.0,
        help="Inclusive common decayed-tail background end before the invalid edge.",
    )
    parser.add_argument(
        "--threshold-sigma",
        type=float,
        default=3.0,
        help="Background-noise multiplier for signal pixels.",
    )
    parser.add_argument(
        "--min-consecutive-pixels",
        type=int,
        default=3,
        help="Minimum signal run along time or wavelength.",
    )
    parser.add_argument(
        "--wavelength-scale",
        type=float,
        default=4.0,
        help="Scale converting the stored wavelength axis to calibrated nm.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="Destination for the exact long-form plot data.",
    )
    parser.add_argument(
        "--output-png",
        type=Path,
        default=DEFAULT_OUTPUT_PNG,
        help="Destination for the two-panel graph.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_files = collect_input_files(args.input_dir)
    conditions = AnalysisConditions(
        background_start=args.background_start,
        background_end=args.background_end,
        threshold_sigma=args.threshold_sigma,
        min_consecutive_pixels=args.min_consecutive_pixels,
    )
    table = build_plot_table(
        input_files,
        conditions,
        wavelength_scale=args.wavelength_scale,
    )
    write_plot_outputs(table, args.output_csv, args.output_png)
    print(f"measurements: {table['temperature_K'].nunique()}")
    print(f"plot rows: {len(table)}")
    print(f"plot CSV: {args.output_csv}")
    print(f"graph: {args.output_png}")


if __name__ == "__main__":
    main()
