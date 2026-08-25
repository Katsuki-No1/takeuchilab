from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tlab_analysis import trpl


def load_script_module() -> types.ModuleType:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "Integral.py"
    spec = importlib.util.spec_from_file_location("Integral", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def integrated_result(value: float) -> trpl.IntegratedEmissionResult:
    return trpl.IntegratedEmissionResult(
        integrated_emission_intensity=value,
        peak_time=0.5,
        peak_index=2,
        background_time_pixel_count=2,
        background_pixel_count=8,
        candidate_pixel_count=6,
        signal_pixel_count=5,
        background_mean=np.zeros(4),
        background_noise_std=np.ones(4),
        signal_mask=np.zeros((5, 4), dtype=bool),
        wavelength_integrated_time=np.array([0.5, 0.6]),
        wavelength_integrated_intensity=np.array([value, 0.0]),
        time_integrated_wavelength=np.array([500.0, 510.0]),
        time_integrated_intensity=np.array([value, 0.0]),
    )


@pytest.mark.parametrize(
    ("filename", "sample", "temperature", "excitation"),
    [
        (
            "1542_15K_Trigger0.5mW_1000uW_1us_slit100um.img",
            "1542",
            15.0,
            1000.0,
        ),
        (
            "1537-10K-Trigger0.5mW-sample500uW-1us.img",
            "1537",
            10.0,
            500.0,
        ),
        ("sample_without_conditions.img", "sample", None, None),
    ],
)
def test_parse_filename_metadata(
    filename: str,
    sample: str,
    temperature: float | None,
    excitation: float | None,
) -> None:
    module = load_script_module()

    actual = module.parse_filename_metadata(Path(filename))

    assert actual.sample_id == sample
    assert actual.temperature_K == temperature
    assert actual.excitation_uW == excitation


def test_collect_input_files_uses_only_direct_img_children(tmp_path: Path) -> None:
    module = load_script_module()
    first = tmp_path / "a.img"
    second = tmp_path / "b.img"
    first.touch()
    second.touch()
    (tmp_path / "b.img:Zone.Identifier").touch()
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "c.img").touch()

    assert module.collect_input_files(tmp_path) == [first, second]


def test_build_result_table_extracts_metadata_and_normalizes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load_script_module()
    low = Path("1542_15K_Trigger0.5mW_100uW_1us.img")
    high = Path("1542_15K_Trigger0.5mW_500uW_1us.img")
    values = {low: 10.0, high: 50.0}

    def fake_analyze_file(
        filepath: Path,
        conditions: object,
    ) -> tuple[object, trpl.IntegratedEmissionResult]:
        del conditions
        return (
            module.parse_filename_metadata(filepath),
            integrated_result(values[filepath]),
        )

    monkeypatch.setattr(module, "analyze_file", fake_analyze_file)
    conditions = module.AnalysisConditions()

    actual = module.build_result_table(
        [high, low], conditions, reference=low
    )

    assert actual["filename"].to_list() == [low.name, high.name]
    assert actual["sample_id"].to_list() == ["1542", "1542"]
    assert actual["temperature_K"].to_list() == [15.0, 15.0]
    assert actual["excitation_uW"].to_list() == [100.0, 500.0]
    assert actual["integrated_emission_intensity"].to_list() == [10.0, 50.0]
    assert actual["normalized_integrated_emission_intensity"].to_list() == [
        1.0,
        5.0,
    ]
    assert actual["background_start"].to_list() == [0.0, 0.0]
    assert actual["background_end"].to_list() == [0.4, 0.4]
    assert actual["threshold_sigma"].to_list() == [3.0, 3.0]
    assert actual["min_consecutive_pixels"].to_list() == [3, 3]
    assert actual["continuity_rule"].to_list() == [
        "time_or_wavelength",
        "time_or_wavelength",
    ]


def test_build_result_table_leaves_normalized_value_empty_without_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load_script_module()
    filepath = Path("1542_15K_100uW.img")
    monkeypatch.setattr(
        module,
        "analyze_file",
        lambda path, conditions: (
            module.parse_filename_metadata(path),
            integrated_result(10.0),
        ),
    )

    actual = module.build_result_table([filepath], module.AnalysisConditions())

    assert pd.isna(actual.loc[0, "normalized_integrated_emission_intensity"])
    assert pd.isna(actual.loc[0, "normalization_reference"])


def test_build_result_table_rejects_zero_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load_script_module()
    filepath = Path("1542_15K_100uW.img")
    monkeypatch.setattr(
        module,
        "analyze_file",
        lambda path, conditions: (
            module.parse_filename_metadata(path),
            integrated_result(0.0),
        ),
    )

    with pytest.raises(ValueError, match="Reference integrated"):
        module.build_result_table(
            [filepath], module.AnalysisConditions(), reference=filepath
        )


def test_write_result_table_creates_parent_directory(tmp_path: Path) -> None:
    module = load_script_module()
    table = pd.DataFrame({"integrated_emission_intensity": [10.0]})
    output = tmp_path / "nested" / "summary.csv"

    module.write_result_table(table, output)

    pd.testing.assert_frame_equal(pd.read_csv(output), table)


def test_build_result_table_writes_wavelength_integrated_traces(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    module = load_script_module()
    first = Path("1542_15K_100uW.img")
    second = Path("1542_15K_500uW.img")
    values = {first: 10.0, second: 50.0}

    def fake_analyze_file(
        filepath: Path,
        conditions: object,
    ) -> tuple[object, trpl.IntegratedEmissionResult]:
        del conditions
        return (
            module.parse_filename_metadata(filepath),
            integrated_result(values[filepath]),
        )

    monkeypatch.setattr(module, "analyze_file", fake_analyze_file)
    trace_output_dir = tmp_path / "traces"

    table = module.build_result_table(
        [first, second],
        module.AnalysisConditions(),
        trace_output_dir=trace_output_dir,
    )

    expected_paths = [
        trace_output_dir / "1542_15K_100uW_wavelength_integrated.csv",
        trace_output_dir / "1542_15K_500uW_wavelength_integrated.csv",
    ]
    assert table["wavelength_integrated_trace_csv"].to_list() == list(
        map(str, expected_paths)
    )
    for filepath, value in zip(expected_paths, [10.0, 50.0], strict=True):
        pd.testing.assert_frame_equal(
            pd.read_csv(filepath),
            pd.DataFrame(
                {
                    "time": [0.5, 0.6],
                    "wavelength_integrated_intensity": [value, 0.0],
                }
            ),
        )


def test_wavelength_trace_output_paths_rejects_duplicate_names(
    tmp_path: Path,
) -> None:
    module = load_script_module()
    input_files = [Path("first/sample.img"), Path("second/sample.img")]

    with pytest.raises(ValueError, match="same trace output"):
        module.wavelength_trace_output_paths(input_files, tmp_path)


def test_wavelength_trace_output_paths_rejects_existing_file(
    tmp_path: Path,
) -> None:
    module = load_script_module()
    existing = tmp_path / "sample_wavelength_integrated.csv"
    existing.touch()

    with pytest.raises(ValueError, match="already exists"):
        module.wavelength_trace_output_paths([Path("sample.img")], tmp_path)
