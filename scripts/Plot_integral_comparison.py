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

from Gaussian_integral import (  # noqa: E402
    build_result_table as build_gaussian_result_table,
)
from Gaussian_integral import read_integrals_from_excel  # noqa: E402
from Integral import AnalysisConditions  # noqa: E402
from Integral import build_result_table as build_raw_result_table  # noqa: E402
from Integral import collect_input_files  # noqa: E402


DEFAULT_DATA_DIR = (
    ROOT / "data" / "2026" / "2026-07-27-1541" / "温度依存性"
)
DEFAULT_GAUSSIAN_EXCEL = DEFAULT_DATA_DIR / (
    "h-analysis_1541(温度依存)_kimura.xlsx"
)
DEFAULT_RAW_REFERENCE = DEFAULT_DATA_DIR / (
    "1541_10K_Trigger0.5mW_1mW_1us_slit100um_15000frames_"
    "420LPF_grating500nm_center130nm_gain10__49counts.img"
)
DEFAULT_OUTPUT_DIR = ROOT / "results" / "2026" / "2026-07-27-1541"
DEFAULT_OUTPUT_CSV = (
    DEFAULT_OUTPUT_DIR / "integrated_intensity_method_comparison_plot.csv"
)
DEFAULT_OUTPUT_PNG = (
    DEFAULT_OUTPUT_DIR / "integrated_intensity_method_comparison.png"
)


def build_plot_table(
    raw_table: pd.DataFrame,
    gaussian_table: pd.DataFrame,
) -> pd.DataFrame:
    """Join raw and Gaussian metrics by temperature for plotting."""
    raw_columns = {
        "temperature_K",
        "integrated_emission_intensity",
        "normalized_integrated_emission_intensity",
    }
    gaussian_columns = {
        "temperature_K",
        "gaussian_sum_integral_counts_nm",
        "normalized_gaussian_sum_integral",
    }
    if not raw_columns.issubset(raw_table.columns):
        raise ValueError("Raw result table is missing comparison columns.")
    if not gaussian_columns.issubset(gaussian_table.columns):
        raise ValueError("Gaussian result table is missing comparison columns.")

    condition_columns = [
        "background_start",
        "background_end",
        "threshold_sigma",
        "min_consecutive_pixels",
    ]
    present_condition_columns = [
        column for column in condition_columns if column in raw_table.columns
    ]
    if present_condition_columns and len(present_condition_columns) != len(
        condition_columns
    ):
        raise ValueError("Raw result table has incomplete analysis conditions.")
    raw = raw_table[
        [
            "temperature_K",
            "integrated_emission_intensity",
            "normalized_integrated_emission_intensity",
            *present_condition_columns,
        ]
    ].rename(
        columns={
            "integrated_emission_intensity": (
                "raw_integrated_emission_intensity"
            ),
            "normalized_integrated_emission_intensity": (
                "raw_normalized_integrated_intensity"
            ),
        }
    )
    gaussian = gaussian_table[list(gaussian_columns)].rename(
        columns={
            "gaussian_sum_integral_counts_nm": "gaussian_integral_counts_nm",
            "normalized_gaussian_sum_integral": (
                "gaussian_normalized_integrated_intensity"
            ),
        }
    )
    if raw["temperature_K"].duplicated().any():
        raise ValueError("Raw result table contains duplicate temperatures.")
    if gaussian["temperature_K"].duplicated().any():
        raise ValueError("Gaussian result table contains duplicate temperatures.")

    raw_temperatures = set(raw["temperature_K"])
    gaussian_temperatures = set(gaussian["temperature_K"])
    if raw_temperatures != gaussian_temperatures:
        raise ValueError(
            "Raw and Gaussian result tables must contain identical temperatures."
        )

    table = raw.merge(
        gaussian,
        on="temperature_K",
        how="inner",
        validate="one_to_one",
    ).sort_values("temperature_K")
    table = table[
        [
            "temperature_K",
            "raw_integrated_emission_intensity",
            "gaussian_integral_counts_nm",
            "raw_normalized_integrated_intensity",
            "gaussian_normalized_integrated_intensity",
            *present_condition_columns,
        ]
    ].reset_index(drop=True)

    numeric = table.select_dtypes(include="number").to_numpy(dtype=float)
    if not np.all(np.isfinite(numeric)):
        raise ValueError("Plot table contains non-finite values.")
    normalized = table[
        [
            "raw_normalized_integrated_intensity",
            "gaussian_normalized_integrated_intensity",
        ]
    ]
    if (normalized <= 0).any(axis=None):
        raise ValueError("Normalized plot values must be positive for a log axis.")
    return table


def write_plot_outputs(
    table: pd.DataFrame,
    output_csv: Path,
    output_png: Path,
) -> None:
    """Write the plot data and the normalized comparison graph."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_csv, index=False)

    figure, axis = plt.subplots(figsize=(7.2, 4.8))
    axis.plot(
        table["temperature_K"],
        table["raw_normalized_integrated_intensity"],
        marker="o",
        linewidth=2,
        markersize=5,
        label="Raw data: post-peak wavelength sum above tail baseline",
    )
    axis.plot(
        table["temperature_K"],
        table["gaussian_normalized_integrated_intensity"],
        marker="s",
        linewidth=2,
        markersize=5,
        label="Gaussian fit: integral of E + F",
    )
    axis.set_yscale("log")
    axis.set_xlabel("Temperature (K)")
    axis.set_ylabel("Normalized integrated intensity (10 K = 1)")
    title = "Integrated intensity: raw data vs Gaussian fit"
    if present_condition_columns := [
        column
        for column in (
            "background_start",
            "background_end",
            "threshold_sigma",
            "min_consecutive_pixels",
        )
        if column in table.columns
    ]:
        for column in present_condition_columns:
            if table[column].nunique(dropna=False) != 1:
                raise ValueError(f"Plot table contains mixed {column} values.")
        title += (
            "\nTail background "
            f"{table['background_start'].iloc[0]:g}–"
            f"{table['background_end'].iloc[0]:g} ns; clipped at zero"
        )
    axis.set_title(title)
    axis.grid(True, which="both", alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_png, dpi=200)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare normalized raw-data and Gaussian-fitted integrated "
            "intensities as a function of temperature."
        )
    )
    parser.add_argument(
        "--raw-input-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing the raw temperature-dependent .img files.",
    )
    parser.add_argument(
        "--gaussian-excel",
        type=Path,
        default=DEFAULT_GAUSSIAN_EXCEL,
        help="h-analysis workbook containing B/E/F/G curve columns.",
    )
    parser.add_argument(
        "--raw-reference",
        type=Path,
        default=DEFAULT_RAW_REFERENCE,
        help="Raw .img measurement normalized to 1.",
    )
    parser.add_argument(
        "--reference-temperature",
        type=float,
        default=10.0,
        help="Gaussian worksheet temperature normalized to 1.",
    )
    parser.add_argument(
        "--background-start",
        type=float,
        default=400.0,
        help="Inclusive decayed-tail background start for this measurement series.",
    )
    parser.add_argument(
        "--background-end",
        type=float,
        default=490.0,
        help="Inclusive decayed-tail background end before the invalid edge.",
    )
    parser.add_argument(
        "--threshold-sigma",
        type=float,
        default=3.0,
        help="Raw-data background-noise multiplier.",
    )
    parser.add_argument(
        "--min-consecutive-pixels",
        type=int,
        default=3,
        help="Raw-data minimum run along time or wavelength.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="Destination for the exact data plotted in the graph.",
    )
    parser.add_argument(
        "--output-png",
        type=Path,
        default=DEFAULT_OUTPUT_PNG,
        help="Destination for the comparison graph.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_files = collect_input_files(args.raw_input_dir)
    if not raw_files:
        raise ValueError(f"No raw .img files found: {args.raw_input_dir}")

    conditions = AnalysisConditions(
        background_start=args.background_start,
        background_end=args.background_end,
        threshold_sigma=args.threshold_sigma,
        min_consecutive_pixels=args.min_consecutive_pixels,
    )
    raw_table = build_raw_result_table(
        raw_files,
        conditions,
        reference=args.raw_reference,
    )
    gaussian_integrals = read_integrals_from_excel(args.gaussian_excel)
    gaussian_table = build_gaussian_result_table(
        gaussian_integrals,
        args.gaussian_excel,
        reference_temperature=args.reference_temperature,
    )
    plot_table = build_plot_table(raw_table, gaussian_table)
    write_plot_outputs(plot_table, args.output_csv, args.output_png)
    print(f"plot rows: {len(plot_table)}")
    print(f"plot CSV: {args.output_csv}")
    print(f"graph: {args.output_png}")


if __name__ == "__main__":
    main()
