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
        / "Plot_wavelength_emission_spectra.py"
    )
    spec = importlib.util.spec_from_file_location(
        "Plot_wavelength_emission_spectra", script_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def synthetic_data() -> trpl.TRPLData:
    times = np.arange(4, dtype=float)
    wavelengths = np.array([100.0, 101.0])
    baseline = np.array([10.0, 20.0])
    corrected = np.array(
        [
            [0.0, 0.0],
            [5.0, -1.0],
            [-1.0, -1.0],
            [1.0, 1.0],
        ]
    )
    image = baseline + corrected
    return trpl.TRPLData(
        pd.DataFrame(
            {
                "time": np.repeat(times, len(wavelengths)),
                "wavelength": np.tile(wavelengths, len(times)),
                "intensity": image.ravel(),
            }
        )
    )


def integrated_result() -> trpl.IntegratedEmissionResult:
    return trpl.IntegratedEmissionResult(
        integrated_emission_intensity=6.0,
        peak_time=1.0,
        peak_index=1,
        background_time_pixel_count=2,
        background_pixel_count=4,
        candidate_pixel_count=0,
        signal_pixel_count=0,
        background_mean=np.array([10.0, 20.0]),
        background_noise_std=np.ones(2),
        signal_mask=np.zeros((4, 2), dtype=bool),
        wavelength_integrated_time=np.array([1.0, 2.0, 3.0]),
        wavelength_integrated_intensity=np.array([4.0, 0.0, 2.0]),
        time_integrated_wavelength=np.array([100.0, 101.0]),
        time_integrated_intensity=np.zeros(2),
    )


def test_build_wavelength_spectra_table_returns_peak_and_time_integral(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load_script_module()
    monkeypatch.setattr(module.trpl, "read_file", lambda _: synthetic_data())
    monkeypatch.setattr(
        module,
        "analyze_file",
        lambda *_: (
            types.SimpleNamespace(sample_id="A", temperature_K=10.0),
            integrated_result(),
        ),
    )

    actual = module.build_wavelength_spectra_table(
        [Path("A_10K.img")],
        module.AnalysisConditions(2.0, 3.0),
        wavelength_scale=4.0,
    )

    peak = actual[actual["spectrum_type"] == module.PEAK_SPECTRUM]
    integrated = actual[
        actual["spectrum_type"] == module.TIME_INTEGRATED_SPECTRUM
    ]
    assert peak["wavelength_nm"].to_list() == [400.0, 404.0]
    assert peak["emission_amount"].to_list() == [5.0, 0.0]
    assert integrated["emission_amount"].to_list() == [5.0, 0.0]


def test_write_wavelength_spectra_outputs_creates_csv_and_png(
    tmp_path: Path,
) -> None:
    module = load_script_module()
    rows = []
    for spectrum_type in (module.PEAK_SPECTRUM, module.TIME_INTEGRATED_SPECTRUM):
        for wavelength, value in [(400.0, 5.0), (404.0, 0.0)]:
            rows.append(
                {
                    "sample_id": "A",
                    "temperature_K": 10.0,
                    "spectrum_type": spectrum_type,
                    "wavelength_nm": wavelength,
                    "emission_amount": value,
                    "background_start": 2.0,
                    "background_end": 3.0,
                }
            )
    table = pd.DataFrame(rows)
    output_csv = tmp_path / "nested" / "spectra.csv"
    output_png = tmp_path / "nested" / "spectra.png"

    module.write_wavelength_spectra_outputs(table, output_csv, output_png)

    pd.testing.assert_frame_equal(pd.read_csv(output_csv), table)
    assert output_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert output_png.stat().st_size > 10_000
