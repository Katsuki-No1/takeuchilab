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


DEFAULT_DATA_DIR = (
    ROOT / "data" / "2026" / "2026-07-27-1541" / "温度依存性"
)
DEFAULT_OUTPUT_DIR = ROOT / "results" / "2026" / "2026-07-27-1541"
DEFAULT_OUTPUT_CSV = DEFAULT_OUTPUT_DIR / "total_emission_vs_temperature_plot.csv"
DEFAULT_OUTPUT_PNG = DEFAULT_OUTPUT_DIR / "total_emission_vs_temperature.png"
INTEGRATION_RULE = (
    "sum_time_after_peak(max(sum_wavelength(raw_intensity)"
    "-mean_tail(sum_wavelength(raw_intensity)),0))"
)


def build_total_emission_table(
    input_files: list[Path],
    conditions: AnalysisConditions,
) -> pd.DataFrame:
    """Calculate one time-and-wavelength integrated value per measurement."""
    if not input_files:
        raise ValueError("No raw .img files were provided.")

    rows: list[dict[str, object]] = []
    for filepath in input_files:
        metadata, result = analyze_file(filepath, conditions)
        if metadata.temperature_K is None:
            raise ValueError(f"Temperature was not found in filename: {filepath}")
        sample_id = getattr(metadata, "sample_id", None) or filepath.stem.split(
            "_", maxsplit=1
        )[0]

        total_emission_amount = float(
            result.wavelength_integrated_intensity.sum()
        )
        if not np.isclose(
            total_emission_amount,
            result.integrated_emission_intensity,
            rtol=0.0,
            atol=1e-8,
        ):
            raise ValueError(
                f"Time-trace sum does not match the integrated result: {filepath}"
            )
        if total_emission_amount <= 0:
            raise ValueError(
                f"Total emission must be positive for logarithmic plotting: {filepath}"
            )

        rows.append(
            {
                "source_file": str(filepath),
                "sample_id": sample_id,
                "temperature_K": metadata.temperature_K,
                "peak_time": result.peak_time,
                "total_emission_amount": total_emission_amount,
                "post_peak_time_pixel_count": len(
                    result.wavelength_integrated_time
                ),
                "wavelength_pixel_count": len(
                    result.time_integrated_wavelength
                ),
                "background_start": conditions.background_start,
                "background_end": conditions.background_end,
                "integration_rule": INTEGRATION_RULE,
            }
        )

    table = (
        pd.DataFrame(rows)
        .sort_values("temperature_K", kind="stable")
        .reset_index(drop=True)
    )
    if table["temperature_K"].duplicated().any():
        raise ValueError("Temperature-dependent data contain duplicate temperatures.")
    if table["sample_id"].nunique(dropna=False) != 1:
        raise ValueError("Input files must belong to one sample.")
    numeric = table[
        [
            "temperature_K",
            "peak_time",
            "total_emission_amount",
            "post_peak_time_pixel_count",
            "wavelength_pixel_count",
            "background_start",
            "background_end",
        ]
    ].to_numpy(dtype=float)
    if not np.all(np.isfinite(numeric)):
        raise ValueError("Total-emission plot data contain non-finite values.")
    return table


def write_total_emission_outputs(
    table: pd.DataFrame,
    output_csv: Path,
    output_png: Path,
) -> None:
    """Write exact plot data and total emission amount versus temperature."""
    required_columns = {
        "temperature_K",
        "total_emission_amount",
        "background_start",
        "background_end",
    }
    if not required_columns.issubset(table.columns):
        raise ValueError("Total-emission table is missing plot columns.")
    if (table["total_emission_amount"] <= 0).any():
        raise ValueError("Total emission must be positive for logarithmic plotting.")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_csv, index=False)

    background_start = float(table["background_start"].iloc[0])
    background_end = float(table["background_end"].iloc[0])
    sample_id = str(table["sample_id"].iloc[0]) if "sample_id" in table else ""
    figure, axis = plt.subplots(figsize=(7.4, 5.0))
    axis.plot(
        table["temperature_K"],
        table["total_emission_amount"],
        color="#1f77b4",
        marker="o",
        markersize=6,
        linewidth=2,
    )
    axis.set_yscale("log")
    axis.set_xlabel("Temperature (K)")
    axis.set_ylabel("Total emission amount (counts; time × wavelength sum)")
    axis.set_title(
        f"{sample_id}: total TRPL emission versus temperature"
        f"\nTail background: {background_start:g}–{background_end:g} ns"
    )
    axis.grid(True, which="both", alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_png, dpi=200)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sum raw TRPL emission over wavelength and post-peak time, then "
            "plot the resulting total emission amount versus temperature."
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
        help="Inclusive start of the fully decayed tail background.",
    )
    parser.add_argument(
        "--background-end",
        type=float,
        default=490.0,
        help="Inclusive end of the tail background before the invalid edge.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="Destination for the exact plot data.",
    )
    parser.add_argument(
        "--output-png",
        type=Path,
        default=DEFAULT_OUTPUT_PNG,
        help="Destination for the total-emission graph.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    conditions = AnalysisConditions(
        background_start=args.background_start,
        background_end=args.background_end,
        threshold_sigma=3.0,
        min_consecutive_pixels=3,
    )
    table = build_total_emission_table(
        collect_input_files(args.input_dir),
        conditions,
    )
    write_total_emission_outputs(table, args.output_csv, args.output_png)
    print(f"measurements: {len(table)}")
    print(f"plot CSV: {args.output_csv}")
    print(f"graph: {args.output_png}")


if __name__ == "__main__":
    main()
