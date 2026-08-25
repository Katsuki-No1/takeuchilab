from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from Integral import AnalysisConditions, collect_input_files  # noqa: E402
from Plot_wavelength_emission_spectra import (  # noqa: E402
    PEAK_SPECTRUM,
    build_wavelength_spectra_table,
)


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
DEFAULT_OUTPUT_DIR = ROOT / "results" / "2026"
DEFAULT_OUTPUT_CSV = (
    DEFAULT_OUTPUT_DIR / "sample_wavelength_vs_intensity_comparison_plot.csv"
)
DEFAULT_OUTPUT_PNG = (
    DEFAULT_OUTPUT_DIR / "sample_wavelength_vs_intensity_comparison.png"
)
SAMPLE_COLORS = {
    "1537": "#0072B2",
    "1541": "#D55E00",
    "1542": "#009E73",
}


def build_sample_wavelength_comparison_table(
    sample_files: dict[str, list[Path]],
    conditions: AnalysisConditions,
    wavelength_scale: float = 4.0,
) -> pd.DataFrame:
    """Build raw peak spectra for samples sharing the same temperatures."""
    if not sample_files:
        raise ValueError("No sample series were provided.")
    if not np.isfinite(wavelength_scale) or wavelength_scale <= 0:
        raise ValueError("wavelength_scale must be finite and positive.")

    spectra: list[pd.DataFrame] = []
    expected_temperatures: set[float] | None = None
    for sample_id, input_files in sample_files.items():
        if not input_files:
            raise ValueError(
                f"No raw .img files were provided for sample {sample_id}."
            )
        sample_table = build_wavelength_spectra_table(
            input_files,
            conditions,
            wavelength_scale=wavelength_scale,
        )
        peak = sample_table[
            sample_table["spectrum_type"] == PEAK_SPECTRUM
        ].copy()
        if peak.empty:
            raise ValueError(f"No peak spectra were calculated for {sample_id}.")

        source_sample_ids = set(peak["sample_id"].astype(str).unique())
        if len(source_sample_ids) != 1 or source_sample_ids != {sample_id}:
            raise ValueError(
                f"Filename sample ID does not match series {sample_id}: "
                f"{sorted(source_sample_ids)}"
            )
        temperatures = set(peak["temperature_K"].astype(float).unique())
        measurement_count = peak["source_file"].nunique()
        if measurement_count != len(temperatures):
            raise ValueError(
                f"Sample {sample_id} contains duplicate temperature measurements."
            )
        if expected_temperatures is None:
            expected_temperatures = temperatures
        elif temperatures != expected_temperatures:
            raise ValueError(
                "All samples must contain identical temperature points."
            )

        peak = peak.rename(columns={"emission_amount": "peak_emission_intensity"})
        group_maximum = peak.groupby(
            ["sample_id", "temperature_K"]
        )["peak_emission_intensity"].transform("max")
        if (group_maximum <= 0).any():
            raise ValueError(
                f"Peak spectrum maximum must be positive for sample {sample_id}."
            )
        peak["normalized_peak_emission_intensity"] = (
            peak["peak_emission_intensity"] / group_maximum
        )
        spectra.append(peak)

    table = pd.concat(spectra, ignore_index=True)
    table = table[
        [
            "source_file",
            "sample_id",
            "temperature_K",
            "wavelength_nm",
            "peak_emission_intensity",
            "normalized_peak_emission_intensity",
            "peak_time",
            "background_start",
            "background_end",
            "wavelength_scale",
            "calculation_rule",
        ]
    ].sort_values(
        ["temperature_K", "sample_id", "wavelength_nm"],
        kind="stable",
    )
    numeric = table[
        [
            "temperature_K",
            "wavelength_nm",
            "peak_emission_intensity",
            "normalized_peak_emission_intensity",
            "peak_time",
            "background_start",
            "background_end",
            "wavelength_scale",
        ]
    ].to_numpy(dtype=float)
    if not np.all(np.isfinite(numeric)):
        raise ValueError("Sample wavelength-comparison data contain non-finite values.")
    if (table["peak_emission_intensity"] < 0).any():
        raise ValueError("Peak emission intensity must be non-negative.")
    return table.reset_index(drop=True)


def write_sample_wavelength_comparison_outputs(
    table: pd.DataFrame,
    output_csv: Path,
    output_png: Path,
) -> None:
    """Write exact spectra and a temperature-panel sample comparison."""
    required_columns = {
        "sample_id",
        "temperature_K",
        "wavelength_nm",
        "peak_emission_intensity",
        "background_start",
        "background_end",
    }
    if not required_columns.issubset(table.columns):
        raise ValueError("Sample wavelength-comparison table is missing plot columns.")
    if table.empty:
        raise ValueError("Sample wavelength-comparison table is empty.")
    if (table["peak_emission_intensity"] < 0).any():
        raise ValueError("Peak emission intensity must be non-negative.")

    temperatures = sorted(table["temperature_K"].astype(float).unique())
    sample_ids = sorted(table["sample_id"].astype(str).unique())
    if not temperatures or not sample_ids:
        raise ValueError("No temperatures or samples are available for plotting.")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_csv, index=False)

    column_count = 2
    row_count = int(np.ceil(len(temperatures) / column_count))
    figure, axes = plt.subplots(
        row_count,
        column_count,
        figsize=(13.0, 3.0 * row_count),
        sharex=True,
        squeeze=False,
    )
    flattened_axes = axes.ravel()
    fallback_colors = plt.get_cmap("tab10")(
        np.linspace(0.0, 0.8, len(sample_ids))
    )
    colors = {
        sample_id: SAMPLE_COLORS.get(sample_id, fallback_colors[index])
        for index, sample_id in enumerate(sample_ids)
    }

    for axis, temperature in zip(
        flattened_axes,
        temperatures,
        strict=False,
    ):
        temperature_table = table[
            np.isclose(
                table["temperature_K"],
                temperature,
                rtol=0.0,
                atol=1e-9,
            )
        ]
        for sample_id in sample_ids:
            spectrum = temperature_table[
                temperature_table["sample_id"].astype(str) == sample_id
            ].sort_values("wavelength_nm", kind="stable")
            if spectrum.empty:
                raise ValueError(
                    f"Missing {temperature:g} K spectrum for sample {sample_id}."
                )
            axis.plot(
                spectrum["wavelength_nm"],
                spectrum["peak_emission_intensity"],
                color=colors[sample_id],
                linewidth=1.15,
                label=sample_id,
            )
        axis.set_ylim(bottom=0.0)
        axis.set_title(f"{temperature:g} K")
        axis.grid(True, which="both", alpha=0.25)
        axis.set_ylabel("Peak intensity (counts)")

    for axis in flattened_axes[len(temperatures) :]:
        axis.set_visible(False)
    for axis in axes[-1]:
        if axis.get_visible():
            axis.set_xlabel("Wavelength (nm)")

    background_start_values = table["background_start"].astype(float).unique()
    background_end_values = table["background_end"].astype(float).unique()
    if len(background_start_values) != 1 or len(background_end_values) != 1:
        raise ValueError("All plotted spectra must use the same background range.")
    background_start = background_start_values[0]
    background_end = background_end_values[0]
    handles = [
        Line2D([0], [0], color=colors[sample_id], linewidth=2)
        for sample_id in sample_ids
    ]
    figure.legend(
        handles,
        sample_ids,
        title="Sample",
        loc="upper center",
        ncol=len(sample_ids),
        bbox_to_anchor=(0.5, 0.978),
    )
    figure.suptitle(
        "Raw TRPL wavelength–intensity comparison at the emission peak"
        f"\nPer-wavelength tail background: "
        f"{background_start:g}–{background_end:g} ns",
        y=1.005,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    figure.savefig(output_png, dpi=200, bbox_inches="tight")
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare raw background-corrected wavelength spectra for the "
            "1537, 1541, and 1542 temperature series."
        )
    )
    parser.add_argument(
        "--sample-1537-dir",
        type=Path,
        default=DEFAULT_SAMPLE_DIRS["1537"],
    )
    parser.add_argument(
        "--sample-1541-dir",
        type=Path,
        default=DEFAULT_SAMPLE_DIRS["1541"],
    )
    parser.add_argument(
        "--sample-1542-dir",
        type=Path,
        default=DEFAULT_SAMPLE_DIRS["1542"],
    )
    parser.add_argument("--background-start", type=float, default=400.0)
    parser.add_argument("--background-end", type=float, default=490.0)
    parser.add_argument("--wavelength-scale", type=float, default=4.0)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--output-png", type=Path, default=DEFAULT_OUTPUT_PNG)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    conditions = AnalysisConditions(
        background_start=args.background_start,
        background_end=args.background_end,
        threshold_sigma=3.0,
        min_consecutive_pixels=3,
    )
    sample_files = {
        "1537": collect_input_files(args.sample_1537_dir),
        "1541": collect_input_files(args.sample_1541_dir),
        "1542": collect_input_files(args.sample_1542_dir),
    }
    table = build_sample_wavelength_comparison_table(
        sample_files,
        conditions,
        wavelength_scale=args.wavelength_scale,
    )
    write_sample_wavelength_comparison_outputs(
        table,
        args.output_csv,
        args.output_png,
    )
    print(f"samples: {table['sample_id'].nunique()}")
    print(f"temperatures: {table['temperature_K'].nunique()}")
    print(f"plot CSV: {args.output_csv}")
    print(f"graph: {args.output_png}")


if __name__ == "__main__":
    main()
