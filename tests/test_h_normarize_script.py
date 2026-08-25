from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd


def load_script_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "h_normarize.py"
    spec = importlib.util.spec_from_file_location("h_normarize", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_normalize_h_figure_multiplies_wavelength_and_divides_intensity(
    monkeypatch,
    tmp_path,
) -> None:
    module = load_script_module()
    input_file = tmp_path / "sample.img"
    input_file.touch()
    h_figure = pd.DataFrame(
        {
            "wavelength": [100.0, 125.0],
            "intensity": [20.0, 50.0],
        }
    )
    monkeypatch.setattr(module, "load_h_figure", lambda _: h_figure)

    actual = module.normalize_h_figure(input_file, norm_value=100.0)

    expected = pd.DataFrame(
        {
            "wavelength": [400.0, 500.0],
            "intensity": [0.2, 0.5],
        }
    )
    pd.testing.assert_frame_equal(actual, expected)


def test_reference_peak_intensity_uses_maximum_intensity(monkeypatch, tmp_path) -> None:
    module = load_script_module()
    reference = tmp_path / "reference.img"
    reference.touch()
    h_figure = pd.DataFrame(
        {
            "wavelength": [100.0, 125.0],
            "intensity": [20.0, 50.0],
        }
    )
    monkeypatch.setattr(module, "load_h_figure", lambda _: h_figure)

    assert module.reference_peak_intensity(reference) == 50.0
