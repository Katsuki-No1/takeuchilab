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
SRC = ROOT / "src"
for import_path in (SCRIPTS_DIR, SRC):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from Integral import collect_input_files, parse_filename_metadata  # noqa: E402
from tlab_analysis import trpl  # noqa: E402


DEFAULT_DATA_DIR = (
    ROOT / "data" / "2026" / "2026-07-27-1541" / "温度依存性"
)
DEFAULT_OUTPUT_DIR = ROOT / "results" / "2026" / "2026-07-27-1541"
DEFAULT_OUTPUT_CSV = DEFAULT_OUTPUT_DIR / "trpl_background_diagnostics_plot.csv"
DEFAULT_OUTPUT_PNG = DEFAULT_OUTPUT_DIR / "trpl_background_diagnostics.png"


def build_background_diagnostic_table(
    input_files: list[Path],
    background_start: float,
    background_end: float,
) -> pd.DataFrame:
    """Build raw wavelength-summed traces with selected background points."""
    if not input_files:
        raise ValueError("No raw .img files were provided.")
    if not (
        np.isfinite(background_start)
        and np.isfinite(background_end)
        and background_start < background_end
    ):
        raise ValueError("The background range must be finite and increasing.")

    tables: list[pd.DataFrame] = []
    for filepath in input_files:
        metadata = parse_filename_metadata(filepath)
        if metadata.temperature_K is None:
            raise ValueError(f"Temperature was not found in filename: {filepath}")

        data = trpl.read_file(filepath)
        times = np.sort(data.time.unique()).astype(np.float64)
        raw_wavelength_sum = data.to_streak_image().sum(axis=1).astype(np.float64)
        background_mask = (times >= background_start) & (times <= background_end)
        if int(background_mask.sum()) < 2:
            raise ValueError(
                f"Background range contains fewer than two time points: {filepath}"
            )

        background_values = raw_wavelength_sum[background_mask]
        background_mean = float(background_values.mean())
        background_std = float(background_values.std(ddof=0))
        corrected_wavelength_sum = raw_wavelength_sum - background_mean
        peak_index = int(np.argmax(corrected_wavelength_sum))
        peak_time = float(times[peak_index])
        if background_start <= peak_time <= background_end:
            raise ValueError(
                f"Background range contains the detected peak: {filepath}"
            )

        tables.append(
            pd.DataFrame(
                {
                    "source_file": str(filepath),
                    "temperature_K": metadata.temperature_K,
                    "time": times,
                    "raw_wavelength_sum": raw_wavelength_sum,
                    "background_corrected_wavelength_sum": (
                        corrected_wavelength_sum
                    ),
                    "background_mean": background_mean,
                    "background_std": background_std,
                    "background_lower_3sigma": (
                        background_mean - 3.0 * background_std
                    ),
                    "background_upper_3sigma": (
                        background_mean + 3.0 * background_std
                    ),
                    "is_background_point": background_mask,
                    "is_peak_point": np.arange(len(times)) == peak_index,
                    "peak_time": peak_time,
                    "background_start": background_start,
                    "background_end": background_end,
                }
            )
        )

    return (
        pd.concat(tables, ignore_index=True)
        .sort_values(["temperature_K", "time"], kind="stable")
        .reset_index(drop=True)
    )


def write_background_diagnostic_outputs(
    table: pd.DataFrame,
    output_csv: Path,
    output_png: Path,
) -> None:
    """Write exact plot data and a panel plot of raw traces/background points."""
    required_columns = {
        "temperature_K",
        "time",
        "raw_wavelength_sum",
        "background_mean",
        "background_std",
        "is_background_point",
        "is_peak_point",
    }
    if not required_columns.issubset(table.columns):
        raise ValueError("Background diagnostic table is missing plot columns.")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_csv, index=False)

    temperatures = sorted(table["temperature_K"].unique())
    column_count = 2
    row_count = int(np.ceil(len(temperatures) / column_count))
    figure, axes = plt.subplots(
        row_count,
        column_count,
        figsize=(13.0, 2.75 * row_count),
        sharex=True,
        squeeze=False,
    )

    for axis, temperature in zip(axes.flat, temperatures, strict=False):
        measurement = table[table["temperature_K"] == temperature]
        background = measurement[measurement["is_background_point"]]
        peak = measurement[measurement["is_peak_point"]]
        background_mean = float(measurement["background_mean"].iloc[0])
        background_std = float(measurement["background_std"].iloc[0])

        axis.plot(
            measurement["time"],
            measurement["raw_wavelength_sum"],
            color="0.25",
            linewidth=0.9,
            label="Raw wavelength sum",
            zorder=1,
        )
        axis.scatter(
            background["time"],
            background["raw_wavelength_sum"],
            color="#d95f02",
            s=7,
            alpha=0.65,
            linewidths=0,
            label="Selected background points",
            zorder=2,
        )
        axis.axhline(
            background_mean,
            color="#d95f02",
            linestyle="--",
            linewidth=1.2,
            label="Background mean",
            zorder=3,
        )
        axis.axhspan(
            background_mean - 3.0 * background_std,
            background_mean + 3.0 * background_std,
            color="#d95f02",
            alpha=0.10,
            label="Background mean ± 3σ",
            zorder=0,
        )
        axis.axvline(
            float(peak["time"].iloc[0]),
            color="#1f78b4",
            linestyle=":",
            linewidth=1.4,
            label="Detected peak",
            zorder=3,
        )
        axis.scatter(
            peak["time"],
            peak["raw_wavelength_sum"],
            color="#1f78b4",
            marker="x",
            s=35,
            linewidths=1.4,
            zorder=4,
        )
        axis.set_title(f"{temperature:g} K")
        axis.set_ylabel("Raw wavelength sum (counts)")
        axis.grid(True, alpha=0.20)
        axis.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

    for axis in axes.flat[len(temperatures) :]:
        axis.set_visible(False)
    for axis in axes[-1]:
        if axis.get_visible():
            axis.set_xlabel("Time (ns)")

    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.985),
    )
    background_start = float(table["background_start"].iloc[0])
    background_end = float(table["background_end"].iloc[0])
    figure.suptitle(
        "Raw TRPL traces and time points selected for background estimation"
        f" ({background_start:g}–{background_end:g} ns)",
        y=1.015,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.965))
    figure.savefig(output_png, dpi=200, bbox_inches="tight")
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot raw wavelength-summed TRPL traces, selected background "
            "points, their mean and 3-sigma band, and the detected peak."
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
        help="Inclusive background start on the stored time axis.",
    )
    parser.add_argument(
        "--background-end",
        type=float,
        default=490.0,
        help="Inclusive background end on the stored time axis.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="Destination for the exact diagnostic plot data.",
    )
    parser.add_argument(
        "--output-png",
        type=Path,
        default=DEFAULT_OUTPUT_PNG,
        help="Destination for the diagnostic graph.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    table = build_background_diagnostic_table(
        collect_input_files(args.input_dir),
        background_start=args.background_start,
        background_end=args.background_end,
    )
    write_background_diagnostic_outputs(table, args.output_csv, args.output_png)
    print(f"measurements: {table['source_file'].nunique()}")
    print(f"plot data: {args.output_csv}")
    print(f"graph: {args.output_png}")


if __name__ == "__main__":
    main()
