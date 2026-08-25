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
    script_path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "Plot_total_emission_vs_temperature.py"
    )
    spec = importlib.util.spec_from_file_location(
        "Plot_total_emission_vs_temperature", script_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def integrated_result(value: float) -> trpl.IntegratedEmissionResult:
    return trpl.IntegratedEmissionResult(
        integrated_emission_intensity=value,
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
        wavelength_integrated_intensity=np.array([0.75, 0.25]) * value,
        time_integrated_wavelength=np.array([500.0, 510.0]),
        time_integrated_intensity=np.zeros(2),
    )


def test_build_total_emission_table_orders_temperature_and_sums_trace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load_script_module()
    files = [Path("sample_20K.img"), Path("sample_10K.img")]

    def fake_analyze_file(
        filepath: Path,
        conditions: object,
    ) -> tuple[object, trpl.IntegratedEmissionResult]:
        del conditions
        temperature = 20.0 if "20K" in filepath.name else 10.0
        value = 50.0 if temperature == 20.0 else 100.0
        metadata = types.SimpleNamespace(temperature_K=temperature)
        return metadata, integrated_result(value)

    monkeypatch.setattr(module, "analyze_file", fake_analyze_file)
    conditions = module.AnalysisConditions(
        background_start=400.0,
        background_end=490.0,
    )

    actual = module.build_total_emission_table(files, conditions)

    assert actual["temperature_K"].to_list() == [10.0, 20.0]
    assert actual["sample_id"].to_list() == ["sample", "sample"]
    assert actual["total_emission_amount"].to_list() == [100.0, 50.0]
    assert actual["background_start"].to_list() == [400.0, 400.0]
    assert actual["background_end"].to_list() == [490.0, 490.0]
    assert actual["post_peak_time_pixel_count"].to_list() == [2, 2]
    assert actual["wavelength_pixel_count"].to_list() == [2, 2]


def test_build_total_emission_table_rejects_trace_sum_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load_script_module()
    result = integrated_result(100.0)
    result.wavelength_integrated_intensity[0] = 1.0
    monkeypatch.setattr(
        module,
        "analyze_file",
        lambda *_: (
            types.SimpleNamespace(temperature_K=10.0),
            result,
        ),
    )

    with pytest.raises(ValueError, match="does not match"):
        module.build_total_emission_table(
            [Path("sample_10K.img")],
            module.AnalysisConditions(400.0, 490.0),
        )


def test_write_total_emission_outputs_creates_csv_and_png(
    tmp_path: Path,
) -> None:
    module = load_script_module()
    table = pd.DataFrame(
        {
            "source_file": ["sample_10K.img", "sample_20K.img"],
            "sample_id": ["sample", "sample"],
            "temperature_K": [10.0, 20.0],
            "peak_time": [200.0, 201.0],
            "total_emission_amount": [100.0, 50.0],
            "post_peak_time_pixel_count": [2, 2],
            "wavelength_pixel_count": [2, 2],
            "background_start": [400.0, 400.0],
            "background_end": [490.0, 490.0],
            "integration_rule": [module.INTEGRATION_RULE] * 2,
        }
    )
    output_csv = tmp_path / "nested" / "total.csv"
    output_png = tmp_path / "nested" / "total.png"

    module.write_total_emission_outputs(table, output_csv, output_png)

    pd.testing.assert_frame_equal(pd.read_csv(output_csv), table)
    assert output_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert output_png.stat().st_size > 10_000
