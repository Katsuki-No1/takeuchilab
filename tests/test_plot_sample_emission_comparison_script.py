from __future__ import annotations

import importlib.util
import re
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tlab_analysis import trpl


def load_script_module() -> types.ModuleType:
    script_path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "Plot_sample_emission_comparison.py"
    )
    spec = importlib.util.spec_from_file_location(
        "Plot_sample_emission_comparison", script_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def integrated_result(total: float, peak: float) -> trpl.IntegratedEmissionResult:
    return trpl.IntegratedEmissionResult(
        integrated_emission_intensity=total,
        peak_time=200.0,
        peak_index=2,
        background_time_pixel_count=2,
        background_pixel_count=4,
        candidate_pixel_count=0,
        signal_pixel_count=0,
        background_mean=np.zeros(2),
        background_noise_std=np.ones(2),
        signal_mask=np.zeros((4, 2), dtype=bool),
        wavelength_integrated_time=np.array([200.0, 201.0]),
        wavelength_integrated_intensity=np.array([peak, total - peak]),
        time_integrated_wavelength=np.array([500.0, 510.0]),
        time_integrated_intensity=np.zeros(2),
    )


def test_build_sample_comparison_table_calculates_both_metrics_and_normalizes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load_script_module()
    sample_files = {
        "A": [Path("A_10K.img"), Path("A_20K.img")],
        "B": [Path("B_10K.img"), Path("B_20K.img")],
    }

    def fake_analyze_file(
        filepath: Path,
        conditions: object,
    ) -> tuple[object, trpl.IntegratedEmissionResult]:
        del conditions
        match = re.search(r"_(\d+)K", filepath.name)
        assert match is not None
        temperature = float(match.group(1))
        sample_scale = 2.0 if filepath.name.startswith("B") else 1.0
        temperature_scale = 0.5 if temperature == 20.0 else 1.0
        total = 100.0 * sample_scale * temperature_scale
        peak = 40.0 * sample_scale * temperature_scale
        return (
            types.SimpleNamespace(temperature_K=temperature),
            integrated_result(total, peak),
        )

    monkeypatch.setattr(module, "analyze_file", fake_analyze_file)

    actual = module.build_sample_comparison_table(
        sample_files,
        module.AnalysisConditions(400.0, 490.0),
        reference_temperature=10.0,
    )

    assert actual["sample_id"].to_list() == ["A", "A", "B", "B"]
    assert actual["total_emission_amount"].to_list() == [
        100.0,
        50.0,
        200.0,
        100.0,
    ]
    assert actual["wavelength_integrated_peak_emission"].to_list() == [
        40.0,
        20.0,
        80.0,
        40.0,
    ]
    assert actual["normalized_total_emission"].to_list() == [
        1.0,
        0.5,
        1.0,
        0.5,
    ]
    assert actual[
        "normalized_wavelength_integrated_peak_emission"
    ].to_list() == [1.0, 0.5, 1.0, 0.5]


def test_build_sample_comparison_table_requires_identical_temperatures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load_script_module()

    def fake_analyze_file(
        filepath: Path,
        conditions: object,
    ) -> tuple[object, trpl.IntegratedEmissionResult]:
        del conditions
        temperature = 10.0 if "10K" in filepath.name else 20.0
        return (
            types.SimpleNamespace(temperature_K=temperature),
            integrated_result(100.0, 40.0),
        )

    monkeypatch.setattr(module, "analyze_file", fake_analyze_file)

    with pytest.raises(ValueError, match="identical temperature"):
        module.build_sample_comparison_table(
            {
                "A": [Path("A_10K.img"), Path("A_20K.img")],
                "B": [Path("B_10K.img")],
            },
            module.AnalysisConditions(400.0, 490.0),
        )


def test_write_sample_comparison_outputs_creates_csv_and_png(
    tmp_path: Path,
) -> None:
    module = load_script_module()
    table = pd.DataFrame(
        {
            "sample_id": ["A", "A", "B", "B"],
            "temperature_K": [10.0, 20.0, 10.0, 20.0],
            "total_emission_amount": [100.0, 50.0, 200.0, 100.0],
            "wavelength_integrated_peak_emission": [40.0, 20.0, 80.0, 40.0],
            "background_start": [400.0] * 4,
            "background_end": [490.0] * 4,
        }
    )
    output_csv = tmp_path / "nested" / "comparison.csv"
    output_png = tmp_path / "nested" / "comparison.png"

    module.write_sample_comparison_outputs(table, output_csv, output_png)

    pd.testing.assert_frame_equal(pd.read_csv(output_csv), table)
    assert output_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert output_png.stat().st_size > 10_000
