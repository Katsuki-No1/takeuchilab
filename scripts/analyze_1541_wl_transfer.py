"""Quantify hole escape and first arrival in the other QD emission group."""

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tlab_analysis import escape_rates as rates

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "nextnano/output/2026-12-10_1541_Al_directional"
COLORS = ("#637380", "#256589", "#b2512a")
AL = (0, 10, 20)
DIRECTIONS = (("H", "L"), ("L", "H"))


def arrival_limit(origin, destination, removal, routes, upper, lower):
    """First-arrival probability; collapse returns to WL at infinite time."""
    leave_origin = routes[f"{origin}:W"]
    wl_from_origin = leave_origin / (leave_origin + removal[origin])
    wl_to_destination = routes[f"W:{destination}"]
    wl_back_to_origin = routes[f"W:{origin}"]
    irreversible_to_gan = sum(
        forward * removal[side] / (removal[side] + routes[f"{side}:W"])
        for side, forward in (("M+", upper), ("M-", lower))
    )
    return wl_from_origin * wl_to_destination / (
        wl_to_destination + wl_back_to_origin * (1 - wl_from_origin)
        + removal["W"] + irreversible_to_gan
    )


def arrival_curve(origin, destination, removal, routes, upper, lower, time):
    """Make first arrival absorbing, keeping physical loss in tracked states."""
    states = tuple(s for s in removal if s != destination)
    outgoing_to_target = routes[f"W:{destination}"]
    tracked_losses = {s: removal[s] for s in states}
    tracked_losses["W"] += outgoing_to_target
    tracked_routes = {
        edge: value for edge, value in routes.items()
        if destination not in edge.split(":")
    }
    matrix, _, losses = rates.population_matrix(
        states, tracked_losses, {**tracked_routes, "W:M+": upper, "W:M-": lower}
    )
    response = rates.LinearResponse(matrix)
    initial = np.array([float(s == origin) for s in states])
    wl = states.index("W")
    limit = response.steady(initial)
    np.testing.assert_allclose(losses @ limit, 1)
    cdf = response.apply(time, initial, order=1)[:, wl] * outgoing_to_target
    np.testing.assert_allclose(cdf[0], 0, atol=1e-12)
    assert np.all(np.diff(cdf) >= -1e-12) and np.all(cdf <= outgoing_to_target * limit[wl] + 1e-12)
    return cdf, outgoing_to_target * limit[wl]


def main():
    source = OUTPUT / "directional_summary.json"
    source_data = source.read_bytes()
    data = json.loads(source_data)
    cfg = data["rates_assumptions"]
    assert cfg["frozen_band_temperature_K"] == 25
    temperature = np.arange(100., 301.)
    time = np.linspace(0, 35, 351)
    prefactor = cfg["prefactor_over_capture"]
    sensitivities = np.asarray(cfg["sensitivity"])
    removal = cfg["terminal_removal_over_capture"]
    routes = cfg["common_rates_over_capture"]

    barriers = {
        int(round(100 * case["al_fraction"])): np.array([
            case["carrier"]["hole"]["routes"][d]["barrier_eV"] for d in ("plus", "minus")
        ])
        for case in data["cases"].values()
    }
    boltzmann = {al: np.exp(-e[:, None] / (rates.KB_EV_K * temperature)) for al, e in barriers.items()}
    summary = {
        "directional_source_sha256": hashlib.sha256(source_data).hexdigest(),
        "temperature_K": temperature.tolist(),
        "time_times_total_WL_capture": time.tolist(),
        "time_curve_temperature_K": float(temperature[-1]),
        "kinetics": cfg,
        "cases": {},
    }

    fig, (ax_rate, ax_hit, ax_time) = plt.subplots(
        1, 3, figsize=(14, 4.9), layout="constrained"
    )
    for al, color in zip(AL, COLORS):
        factors = boltzmann[al]
        upper, lower = prefactor * factors
        relative_rate = factors[1] / boltzmann[0][1]
        ax_rate.semilogy(temperature, relative_rate, color=color, label=f"{al}% Al")
        readings = {
            "hole_barrier_eV": {"upper": barriers[al][0], "lower": barriers[al][1]},
            "relative_lower_escape_vs_Al0": relative_rate.tolist(),
            "lower_rate_over_total_capture": lower.tolist(),
            "upper_rate_over_total_capture": upper.tolist(),
            "first_arrival": {},
        }
        for origin, destination in DIRECTIONS:
            label = f"{origin}_to_{destination}"
            line = "-" if origin == "H" else "--"
            arrival = arrival_limit(origin, destination, removal, routes, upper, lower)
            only_lower = arrival_limit(
                origin, destination, removal, routes, prefactor * boltzmann[0][0], lower
            )
            sc_rates = sensitivities[:, None, None] * factors[None, :, :]
            envelope = arrival_limit(
                origin, destination, removal, routes, sc_rates[:, 0, :], sc_rates[:, 1, :]
            )
            curve, limit = arrival_curve(
                origin, destination, removal, routes, upper[-1], lower[-1], time
            )
            np.testing.assert_allclose(limit, arrival[-1])
            ax_hit.plot(temperature, 100 * arrival, line, color=color)
            if origin == "H":
                ax_hit.fill_between(temperature, 100 * envelope[1], 100 * envelope[0],
                                    color=color, alpha=.11, linewidth=0)
            ax_time.plot(time, 100 * curve, line, color=color)
            readings["first_arrival"][label] = {
                "probability": arrival.tolist(),
                "probability_only_lower_changed": only_lower.tolist(),
                "probability_prefactor_sensitivity": envelope.tolist(),
                "cdf_300K": curve.tolist(),
            }
            print(f"Al {al:2d} {label} at 300 K: {arrival[-1]:.6f}; "
                  f"only lower changed: {only_lower[-1]:.6f}; "
                  f"sensitivity {envelope[:, -1]}")
        summary["cases"][al] = readings
        print(f"Al {al:2d} relative lower escape: "
              f"{[(int(t), f'{relative_rate[int(t)-100]:.4g}') for t in (150,200,250,300)]}")
    ax_rate.set(xlabel="Temperature (K)", ylabel="Lower hole escape rate / Al 0% rate",
                title="WL → lower GaN", ylim=(1e-27, 3))
    ax_rate.legend(loc="lower right")
    ax_hit.set(xlabel="Temperature (K)", ylabel="Probability of reaching other group (%)",
               title="First arrival through WL", ylim=(0, 9))
    ax_hit.text(.04, .06, "Shading: H → L prefactor sensitivity", transform=ax_hit.transAxes, fontsize=9)
    ax_time.set(xlabel=r"Time $\times$ total WL capture rate", ylabel="Cumulative first arrival (%)",
                title="Transfer after selective initialization · 300 K", ylim=(0, 9))
    ax_time.plot([], [], "-", color="black", label="H → WL → L")
    ax_time.plot([], [], "--", color="black", label="L → WL → H")
    ax_time.legend(loc="lower right", fontsize=8)
    for ax in (ax_rate, ax_hit, ax_time):
        ax.grid(alpha=.2)
    fig.suptitle("1541 · hole thermal escape and transfer between effective QD groups")
    fig.savefig(OUTPUT / "visualize/06_wl_transfer.png", dpi=170)
    plt.close(fig)
    (OUTPUT / "wl_transfer.json").write_text(
        json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
