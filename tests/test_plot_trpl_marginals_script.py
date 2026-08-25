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
        Path(__file__).resolve().parents[1] / "scripts" / "Plot_trpl_marginals.py"
    )
    spec = importlib.util.spec_from_file_location(
        "Plot_trpl_marginals", script_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def integrated_result(scale: float) -> trpl.IntegratedEmissionResult:
    return trpl.IntegratedEmissionResult(
        integrated_emission_intensity=15.0 * scale,
        peak_time=200.0,
        peak_index=2,
        background_time_pixel_count=2,
        background_pixel_count=4,
        candidate_pixel_count=3,
        signal_pixel_count=3,
        background_mean=np.zeros(2),
        background_noise_std=np.ones(2),
        signal_mask=np.zeros((5, 2), dtype=bool),
        wavelength_integrated_time=np.array([200.0, 201.0, 202.0]),
        wavelength_integrated_intensity=np.array([10.0, 5.0, 0.0]) * scale,
        time_integrated_wavelength=np.array([120.0, 121.0]),
        time_integrated_intensity=np.array([7.0, 8.0]) * scale,
    )


def test_build_plot_table_contains_both_marginal_projections(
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
        metadata = types.SimpleNamespace(temperature_K=temperature)
        return metadata, integrated_result(temperature / 10.0)

    monkeypatch.setattr(module, "analyze_file", fake_analyze_file)

    actual = module.build_plot_table(
        files,
        module.AnalysisConditions(),
        wavelength_scale=4.0,
    )

    assert len(actual) == 10
    assert actual["temperature_K"].drop_duplicates().to_list() == [10.0, 20.0]
    ten_kelvin = actual[actual["temperature_K"] == 10.0]
    spectrum = ten_kelvin[
        ten_kelvin["projection"] == module.TIME_INTEGRATED_SPECTRUM
    ]
    trace = ten_kelvin[
        ten_kelvin["projection"] == module.WAVELENGTH_INTEGRATED_TRACE
    ]
    assert spectrum["coordinate"].to_list() == [480.0, 484.0]
    assert spectrum["coordinate_unit"].to_list() == ["nm", "nm"]
    assert spectrum["integrated_intensity"].to_list() == [7.0, 8.0]
    assert trace["coordinate"].to_list() == [0.0, 1.0, 2.0]
    assert trace["coordinate_unit"].to_list() == ["ns", "ns", "ns"]
    assert trace["integrated_intensity"].to_list() == [10.0, 5.0, 0.0]


def test_build_plot_table_validates_wavelength_scale() -> None:
    module = load_script_module()

    with pytest.raises(ValueError, match="finite positive"):
        module.build_plot_table(
            [Path("sample_10K.img")],
            module.AnalysisConditions(),
            wavelength_scale=0.0,
        )


def test_write_plot_outputs_creates_long_csv_and_png(tmp_path: Path) -> None:
    module = load_script_module()
    rows = []
    for temperature, scale in [(10.0, 1.0), (20.0, 0.5)]:
        for projection, unit, coordinates, intensities in [
            (
                module.TIME_INTEGRATED_SPECTRUM,
                "nm",
                [480.0, 484.0],
                [7.0 * scale, 8.0 * scale],
            ),
            (
                module.WAVELENGTH_INTEGRATED_TRACE,
                "ns",
                [0.0, 1.0],
                [10.0 * scale, 5.0 * scale],
            ),
        ]:
            for coordinate, intensity in zip(
                coordinates, intensities, strict=True
            ):
                rows.append(
                    {
                        "source_file": f"sample_{temperature:g}K.img",
                        "temperature_K": temperature,
                        "projection": projection,
                        "coordinate": coordinate,
                        "coordinate_unit": unit,
                        "peak_time": 200.0,
                        "integrated_intensity": intensity,
                    }
                )
    table = pd.DataFrame(rows)
    output_csv = tmp_path / "nested" / "marginals.csv"
    output_png = tmp_path / "nested" / "marginals.png"

    module.write_plot_outputs(table, output_csv, output_png)

    pd.testing.assert_frame_equal(pd.read_csv(output_csv), table)
    assert output_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert output_png.stat().st_size > 10_000
