"""Analytic identities for artificial rates. No measurement or fitted parameters."""
import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pytest

from tlab_analysis import escape_rates as rates

ROOT = Path(__file__).resolve().parents[1]
cli = runpy.run_path(str(ROOT / "scripts/qd_escape_rates.py"))


def test_sheet_counts_and_thermal_balance():
    model = json.loads((ROOT / "data_PL/escape_rates/QWM.model.template.json").read_text())
    groups = model["partitions"]
    groups["B"].update(dot_density_cm2=1e11, degeneracy=2)
    groups["W"].update(dos_mass_m0=.5, energy_eV=0, degeneracy=2)
    groups["M"].update(dos_mass_m0=.5, energy_eV=0, degeneracy=2, thickness_nm=10)
    z1, z2 = [np.exp(list(cli["partition_logs"](model, t).values())) for t in (100, 200)]
    np.testing.assert_allclose(z2/z1, [1, 2, 2**1.5])
    np.testing.assert_allclose(z1[0], 2e11)
    np.testing.assert_allclose(z1[2], 2*(z1[1]/2)**1.5*1e-6)
    groups["W"]["energy_eV"] = .02
    model["rates_ns_inv"].update({"W:B": .12, "M:W": .6})
    for name in ("radiative_ns_inv", "nonradiative_ns_inv", "outflow_ns_inv"):
        model[name] = {}
    states, g, _, _, _ = cli["kinetic_model"](model, {"temperature_K": 100})
    logs = cli["partition_logs"](model, 100)
    equilibrium = np.exp([logs[k] for k in states])
    np.testing.assert_allclose(g @ (equilibrium / equilibrium.sum()), 0., atol=1e-14)
    np.testing.assert_allclose(g.sum(axis=0), 0., atol=1e-14)
    groups["W"]["thickness_nm"] = 1
    with pytest.raises(ValueError, match="incorrect fields"):
        cli["partition_logs"](model, 100)
    groups["W"] = {"state_count": 1, "energy_eV": 0}
    with pytest.raises(ValueError, match="mix"):
        cli["partition_logs"](model, 100)


def test_first_arrival_return_and_emission_are_distinct():
    # W -> B and B -> W each with probability 1/2. First hit 1/2,
    # first escape 1/4, first return 1/8, eventual B emission 1/3.
    model = dict(topology="two_state", arrival_budget=True, qd_only=True,
                 rates_ns_inv={"B:W": 1, "W:B": 1},
                 radiative_ns_inv={"B": 1, "W": .5},
                 nonradiative_ns_inv={"W": .25}, outflow_ns_inv={"W": .25})
    wl = np.array([530.])
    item = SimpleNamespace(wavelength=wl, all_wavelengths=wl,
        spec=dict(id="unit", kind="cwpl", optics={"weights": {"B": [1], "W": [.5]}},
                  temperature_K=100, generation={"W": 1}, gain=1, background={}))
    predict = cli["predict"]
    signal, d = predict(model, item, {}, details=True)
    np.testing.assert_allclose(signal, [1/3])
    np.testing.assert_allclose(predict(dict(model, qd_only=False), item, {}), [2/3])
    for key, target in dict(first_qd_fraction=.5, never_qd_fraction=.5, recaptured_fraction=.125,
                            recapture_given_exit=.5, qd_photon_yield=1/3,
                            total_photon_yield=2/3, qd_yield_given_arrival=2/3).items():
        np.testing.assert_allclose(d[key], target)
    np.testing.assert_allclose(d["never_qd_radiative"], [0, .25])
    np.testing.assert_allclose(d["never_qd_nonradiative"], [0, .125])
    np.testing.assert_allclose(d["never_qd_outflow"], [0, .125])
    with pytest.raises(ValueError, match="not both"):
        predict(dict(model, removal_ns_inv={"B": 1, "W": 1}), item, {})


def test_direct_transfer_within_qd_set_is_not_recapture():
    g, _, _ = rates.population_matrix(("H", "L", "W"), {"H": 0, "L": 1, "W": 1}, {"H:L": 1})
    d = rates.arrival_budget(g, [1, 0, 3], [True, True, False], [0, 1, 0], [0, 0, 1])
    np.testing.assert_allclose(d["first_qd_by_state"], [.25, 0, 0])
    np.testing.assert_allclose(d["emitted_by_state"], [0, .25, 0])
    assert d["recaptured_fraction"] == 0 and "recapture_given_exit" not in d
    assert d["never_qd_fraction"] == .75


def test_legacy_total_loss_and_trpl_injection():
    wl = np.array([530.])
    item = SimpleNamespace(wavelength=wl, all_wavelengths=wl, edges=np.arange(4.),
        time=np.arange(3.)+.5, spec=dict(id="test", kind="trpl", optics={"weights": {"B": [1]}},
            temperature_K=100, gain=1, background={}, time_bin_signal="integral",
            excitation={"injection": {"W": 2}, "pulse_width_ns": 0, "time_zero_ns": 0},
            irf={"mode": "delta"}))
    model = dict(topology="two_state", removal_ns_inv={"B": 1, "W": 2},
                 radiative_ns_inv={"B": 1}, rates_ns_inv={}, arrival_budget=True)
    _, d = cli["predict"](model, item, {}, details=True)
    assert d["never_qd_fraction"] == 1 and "qd_yield_given_arrival" not in d
    assert d["total_photon_yield"] == 0
