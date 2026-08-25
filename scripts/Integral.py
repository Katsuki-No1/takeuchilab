from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tlab_analysis import trpl  # noqa: E402


DEFAULT_INPUT_DIR = ROOT / "data" / "2026" / "1542温度依存性"
DEFAULT_OUTPUT_CSV = ROOT / "results" / "integrated_emission_summary.csv"


@dataclass(frozen=True)
class AnalysisConditions:
    """Conditions applied uniformly to every input and reference file."""

    background_start: float = 0.0
    background_end: float = 0.4
    threshold_sigma: float = 3.0
    min_consecutive_pixels: int = 3

    @property
    def background_time_range(self) -> tuple[float, float]:
        return self.background_start, self.background_end


@dataclass(frozen=True)
class FilenameMetadata:
    """Experimental conditions parsed from a measurement filename."""

    sample_id: str | None
    temperature_K: float | None
    excitation_uW: float | None


def collect_input_files(input_dir: Path) -> list[Path]:
    """Collect direct child ``.img`` files in stable filename order."""
    return sorted(path for path in input_dir.glob("*.img") if path.is_file())


def wavelength_trace_output_path(filepath: Path, output_dir: Path) -> Path:
    """Return the per-measurement wavelength-integrated trace destination."""
    return output_dir / f"{filepath.stem}_wavelength_integrated.csv"


def wavelength_trace_output_paths(
    input_files: list[Path],
    output_dir: Path,
) -> list[Path]:
    """Resolve trace destinations without allowing duplicate or existing files."""
    destinations: list[Path] = []
    seen: set[Path] = set()
    for filepath in input_files:
        destination = wavelength_trace_output_path(filepath, output_dir)
        if destination in seen:
            raise ValueError(
                f"Multiple input files map to the same trace output: {destination}"
            )
        if destination.exists():
            raise ValueError(f"Trace output already exists: {destination}")
        seen.add(destination)
        destinations.append(destination)
    return destinations


def parse_filename_metadata(filepath: Path) -> FilenameMetadata:
    """Parse sample, temperature, and excitation power from known filenames."""
    stem = filepath.stem
    sample_match = re.match(r"([^_-]+)", stem)
    temperature_match = re.search(
        r"(?:^|[_-])([0-9]+(?:\.[0-9]+)?)K(?=[_-]|$)", stem
    )
    excitation_match = re.search(
        r"(?:^|[_-])(?:sample)?([0-9]+(?:\.[0-9]+)?)uW(?=[_-]|$)", stem
    )
    return FilenameMetadata(
        sample_id=sample_match.group(1) if sample_match is not None else None,
        temperature_K=(
            float(temperature_match.group(1))
            if temperature_match is not None
            else None
        ),
        excitation_uW=(
            float(excitation_match.group(1))
            if excitation_match is not None
            else None
        ),
    )


def analyze_file(
    filepath: Path,
    conditions: AnalysisConditions,
) -> tuple[FilenameMetadata, trpl.IntegratedEmissionResult]:
    """Analyze one raw TRPL file with the supplied common conditions."""
    metadata = parse_filename_metadata(filepath)
    result = trpl.read_file(filepath).calculate_integrated_emission(
        background_time_range=conditions.background_time_range,
        threshold_sigma=conditions.threshold_sigma,
        min_consecutive_pixels=conditions.min_consecutive_pixels,
    )
    return metadata, result


def build_result_table(
    input_files: list[Path],
    conditions: AnalysisConditions,
    reference: Path | None = None,
    trace_output_dir: Path | None = None,
) -> pd.DataFrame:
    """Analyze files and build a comparison table with optional normalization."""
    if not input_files:
        raise ValueError("No input .img files were provided.")

    trace_destinations: list[Path | None]
    if trace_output_dir is None:
        trace_destinations = [None] * len(input_files)
    else:
        trace_destinations = list(
            wavelength_trace_output_paths(input_files, trace_output_dir)
        )

    analyzed: dict[Path, tuple[FilenameMetadata, trpl.IntegratedEmissionResult]] = {}
    traces_to_write: list[tuple[trpl.IntegratedEmissionResult, Path]] = []
    rows: list[dict[str, object]] = []
    for filepath, trace_destination in zip(
        input_files, trace_destinations, strict=True
    ):
        resolved_path = filepath.resolve()
        analysis = analyze_file(filepath, conditions)
        analyzed[resolved_path] = analysis
        metadata, result = analysis
        if trace_destination is not None:
            traces_to_write.append((result, trace_destination))
        rows.append(
            {
                "input_path": str(filepath),
                "filename": filepath.name,
                "sample_id": metadata.sample_id,
                "temperature_K": metadata.temperature_K,
                "excitation_uW": metadata.excitation_uW,
                "peak_time": result.peak_time,
                "peak_index": result.peak_index,
                "integrated_emission_intensity": (
                    result.integrated_emission_intensity
                ),
                "integrated_emission_rule": (
                    "post_peak_wavelength_sum_minus_background_sum_"
                    "clipped_at_zero"
                ),
                "normalized_integrated_emission_intensity": None,
                "background_time_pixel_count": result.background_time_pixel_count,
                "background_pixel_count": result.background_pixel_count,
                "candidate_pixel_count": result.candidate_pixel_count,
                "signal_pixel_count": result.signal_pixel_count,
                "background_start": conditions.background_start,
                "background_end": conditions.background_end,
                "threshold_sigma": conditions.threshold_sigma,
                "min_consecutive_pixels": conditions.min_consecutive_pixels,
                "continuity_rule": "time_or_wavelength",
                "wavelength_integrated_trace_csv": (
                    str(trace_destination)
                    if trace_destination is not None
                    else None
                ),
                "normalization_reference": (
                    str(reference) if reference is not None else None
                ),
            }
        )

    table = pd.DataFrame(rows)
    if reference is not None:
        reference_path = reference.resolve()
        if reference_path in analyzed:
            reference_result = analyzed[reference_path][1]
        else:
            _, reference_result = analyze_file(reference, conditions)
        reference_value = reference_result.integrated_emission_intensity
        if reference_value == 0:
            raise ValueError("Reference integrated emission intensity is zero.")
        table["normalized_integrated_emission_intensity"] = (
            table["integrated_emission_intensity"] / reference_value
        )

    if traces_to_write:
        assert trace_output_dir is not None
        trace_output_dir.mkdir(parents=True, exist_ok=True)
        for result, destination in traces_to_write:
            result.to_wavelength_integrated_dataframe().to_csv(
                destination, index=False
            )

    return table.sort_values(
        ["sample_id", "temperature_K", "excitation_uW", "filename"],
        na_position="last",
        kind="stable",
    ).reset_index(drop=True)


def write_result_table(table: pd.DataFrame, output_csv: Path) -> None:
    """Write the batch comparison table."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_csv, index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate comparative integrated emission intensities directly "
            "from raw TRPL .img files."
        )
    )
    parser.add_argument(
        "input_files",
        type=Path,
        nargs="*",
        help=(
            "Input .img files. If omitted, direct child .img files in "
            "--input-dir are analyzed."
        ),
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory used when input_files are omitted.",
    )
    parser.add_argument(
        "--background-start",
        type=float,
        default=0.0,
        help="Inclusive start of the common pre-pulse background range.",
    )
    parser.add_argument(
        "--background-end",
        type=float,
        default=0.4,
        help="Inclusive end of the common pre-pulse background range.",
    )
    parser.add_argument(
        "--threshold-sigma",
        type=float,
        default=3.0,
        help="Positive background-noise multiplier used as the signal threshold.",
    )
    parser.add_argument(
        "--min-consecutive-pixels",
        type=int,
        default=3,
        help="Minimum threshold-exceeding run along time or wavelength.",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        help="Optional .img file whose integrated metric is used as 1.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="Destination for the comparison table.",
    )
    parser.add_argument(
        "--trace-output-dir",
        type=Path,
        help=(
            "Directory for per-file wavelength-integrated traces. Defaults to "
            "<output-csv parent>/wavelength_integrated_traces."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_files = args.input_files or collect_input_files(args.input_dir)
    if not input_files:
        raise ValueError(f"No input .img files found: {args.input_dir}")

    conditions = AnalysisConditions(
        background_start=args.background_start,
        background_end=args.background_end,
        threshold_sigma=args.threshold_sigma,
        min_consecutive_pixels=args.min_consecutive_pixels,
    )
    trace_output_dir = args.trace_output_dir or (
        args.output_csv.parent / "wavelength_integrated_traces"
    )
    table = build_result_table(
        input_files,
        conditions,
        reference=args.reference,
        trace_output_dir=trace_output_dir,
    )
    write_result_table(table, args.output_csv)

    print(f"analyzed files: {len(table)}")
    print(f"output: {args.output_csv}")
    print(f"wavelength-integrated traces: {trace_output_dir}")
    if args.reference is not None:
        print(f"normalization reference: {args.reference}")


if __name__ == "__main__":
    main()
