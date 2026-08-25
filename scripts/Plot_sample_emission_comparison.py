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
from Plot_total_emission_vs_temperature import INTEGRATION_RULE  # noqa: E402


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
DEFAULT_OUTPUT_CSV = DEFAULT_OUTPUT_DIR / "sample_emission_comparison_plot.csv"
DEFAULT_OUTPUT_PNG = DEFAULT_OUTPUT_DIR / "sample_emission_comparison.png"
WAVELENGTH_PEAK_RULE = (
    "max_time_after_tail_subtraction("
    "max(sum_wavelength(raw_intensity)-mean_tail,0))"
)


def build_sample_comparison_table(
    sample_files: dict[str, list[Path]],
    conditions: AnalysisConditions,
    reference_temperature: float = 10.0,
) -> pd.DataFrame:
    """Build total and wavelength-integrated peak metrics for each sample."""
    if not sample_files:
        raise ValueError("No sample series were provided.")
    if not np.isfinite(reference_temperature):
        raise ValueError("reference_temperature must be finite.")

    rows: list[dict[str, object]] = []
    expected_temperatures: set[float] | None = None
    for sample_id, input_files in sample_files.items():
        if not input_files:
            raise ValueError(f"No raw .img files were provided for sample {sample_id}.")
        sample_temperatures: set[float] = set()
        for filepath in input_files:
            metadata, result = analyze_file(filepath, conditions)
            if metadata.temperature_K is None:
                raise ValueError(
                    f"Temperature was not found in filename: {filepath}"
                )
            temperature = float(metadata.temperature_K)
            if temperature in sample_temperatures:
                raise ValueError(
                    f"Duplicate temperature for sample {sample_id}: {temperature:g} K"
                )
            sample_temperatures.add(temperature)

            time_trace = result.wavelength_integrated_intensity
            if len(time_trace) == 0:
                raise ValueError(f"Empty post-peak time trace: {filepath}")
            total_emission = float(time_trace.sum())
            wavelength_integrated_peak = float(time_trace[0])
            if total_emission <= 0 or wavelength_integrated_peak <= 0:
                raise ValueError(
                    f"Emission metrics must be positive: {filepath}"
                )
            rows.append(
                {
                    "sample_id": sample_id,
                    "source_file": str(filepath),
                    "temperature_K": temperature,
                    "peak_time": result.peak_time,
                    "total_emission_amount": total_emission,
                    "wavelength_integrated_peak_emission": (
                        wavelength_integrated_peak
                    ),
                    "normalized_total_emission": np.nan,
                    "normalized_wavelength_integrated_peak_emission": np.nan,
                    "background_start": conditions.background_start,
                    "background_end": conditions.background_end,
                    "total_integration_rule": INTEGRATION_RULE,
                    "wavelength_peak_rule": WAVELENGTH_PEAK_RULE,
                }
            )

        if expected_temperatures is None:
            expected_temperatures = sample_temperatures
        elif sample_temperatures != expected_temperatures:
            raise ValueError(
                "All samples must contain identical temperature points."
            )

    table = pd.DataFrame(rows)
    for grouped_sample_id, indices in table.groupby("sample_id").groups.items():
        normalized_sample_id = str(grouped_sample_id)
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
                f"Sample {normalized_sample_id} must contain one "
                f"{reference_temperature:g} K reference."
            )
        total_reference = float(reference["total_emission_amount"].iloc[0])
        wavelength_reference = float(
            reference["wavelength_integrated_peak_emission"].iloc[0]
        )
        table.loc[indices, "normalized_total_emission"] = (
            sample["total_emission_amount"] / total_reference
        )
        table.loc[
            indices,
            "normalized_wavelength_integrated_peak_emission",
        ] = (
            sample["wavelength_integrated_peak_emission"]
            / wavelength_reference
        )

    table = table.sort_values(
        ["sample_id", "temperature_K"], kind="stable"
    ).reset_index(drop=True)
    numeric = table[
        [
            "temperature_K",
            "peak_time",
            "total_emission_amount",
            "wavelength_integrated_peak_emission",
            "normalized_total_emission",
            "normalized_wavelength_integrated_peak_emission",
            "background_start",
            "background_end",
        ]
    ].to_numpy(dtype=float)
    if not np.all(np.isfinite(numeric)):
        raise ValueError("Sample-comparison data contain non-finite values.")
    return table


def write_sample_comparison_outputs(
    table: pd.DataFrame,
    output_csv: Path,
    output_png: Path,
) -> None:
    """Write comparison data and two absolute-emission temperature panels."""
    required_columns = {
        "sample_id",
        "temperature_K",
        "total_emission_amount",
        "wavelength_integrated_peak_emission",
        "background_start",
        "background_end",
    }
    if not required_columns.issubset(table.columns):
        raise ValueError("Sample-comparison table is missing plot columns.")
    for metric in (
        "total_emission_amount",
        "wavelength_integrated_peak_emission",
    ):
        if (table[metric] <= 0).any():
            raise ValueError(f"{metric} must be positive for a log axis.")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_csv, index=False)

    figure, (total_axis, wavelength_axis) = plt.subplots(
        1,
        2,
        figsize=(12.8, 5.0),
    )
    colors = plt.get_cmap("tab10")(
        np.linspace(0.0, 0.6, table["sample_id"].nunique())
    )
    for (sample_id, sample), color in zip(
        table.groupby("sample_id", sort=True),
        colors,
        strict=True,
    ):
        total_axis.plot(
            sample["temperature_K"],
            sample["total_emission_amount"],
            color=color,
            marker="o",
            linewidth=2,
            label=str(sample_id),
        )
        wavelength_axis.plot(
            sample["temperature_K"],
            sample["wavelength_integrated_peak_emission"],
            color=color,
            marker="o",
            linewidth=2,
            label=str(sample_id),
        )

    total_axis.set_yscale("log")
    total_axis.set_xlabel("Temperature (K)")
    total_axis.set_ylabel("Total emission amount (counts)")
    total_axis.set_title("Integrated over wavelength and post-peak time")
    total_axis.grid(True, which="both", alpha=0.3)

    wavelength_axis.set_yscale("log")
    wavelength_axis.set_xlabel("Temperature (K)")
    wavelength_axis.set_ylabel("Peak wavelength-integrated emission (counts)")
    wavelength_axis.set_title("Integrated over wavelength at the emission peak")
    wavelength_axis.grid(True, which="both", alpha=0.3)
    wavelength_axis.legend(title="Sample")

    background_start = float(table["background_start"].iloc[0])
    background_end = float(table["background_end"].iloc[0])
    figure.suptitle(
        "TRPL emission comparison between samples"
        f" (tail background {background_start:g}–{background_end:g} ns)"
    )
    figure.tight_layout()
    figure.savefig(output_png, dpi=200, bbox_inches="tight")
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare total emission and peak wavelength-integrated emission "
            "for the 1537, 1541, and 1542 temperature series."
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
    parser.add_argument(
        "--reference-temperature",
        type=float,
        default=10.0,
        help="Per-sample reference temperature used for normalized CSV columns.",
    )
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--output-png", type=Path, default=DEFAULT_OUTPUT_PNG)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sample_files = {
        "1537": collect_input_files(args.sample_1537_dir),
        "1541": collect_input_files(args.sample_1541_dir),
        "1542": collect_input_files(args.sample_1542_dir),
    }
    conditions = AnalysisConditions(
        background_start=args.background_start,
        background_end=args.background_end,
        threshold_sigma=3.0,
        min_consecutive_pixels=3,
    )
    table = build_sample_comparison_table(
        sample_files,
        conditions,
        reference_temperature=args.reference_temperature,
    )
    write_sample_comparison_outputs(table, args.output_csv, args.output_png)
    print(f"samples: {table['sample_id'].nunique()}")
    print(f"measurements: {len(table)}")
    print(f"plot CSV: {args.output_csv}")
    print(f"graph: {args.output_png}")


if __name__ == "__main__":
    main()
