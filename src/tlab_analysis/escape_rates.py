"""Linear population and optical observation models for QD thermal escape."""

from dataclasses import dataclass

import numpy as np
from scipy.constants import Boltzmann, electron_mass, hbar
from scipy.linalg import expm
from scipy.special import logsumexp, ndtr

KB_EV_K = 8.617333262e-5
HC_EV_NM = 1239.841984

WL = ("H:W", "W:H", "L:W", "W:L")
UPPER = ("H:M+", "M+:H", "L:M+", "M+:L", "W:M+", "M+:W")
LOWER = ("W:M-", "M-:W")
DIRECT = ("H:L", "L:H")
MODELS = {
    "two_state": (("B", "W"), ("B:W", "W:B")),
    "QWM": (("B", "W", "M"), ("B:W", "W:B", "M:W", "W:M", "B:M", "M:B")),
    "single_decay": (("B",), ()),
    "M0": (("H", "L"), ()),
    "MW": (("H", "L", "W"), WL),
    "MW_lower": (("H", "L", "W", "M-"), WL + LOWER),
    "MWG": (("H", "L", "W", "M+", "M-"), WL + UPPER + LOWER),
    "MWD": (("H", "L", "W"), WL + DIRECT),
    "MWGD": (("H", "L", "W", "M+", "M-"), WL + UPPER + LOWER + DIRECT),
}


def nonnegative(value, label):
    array = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(array)) or np.any(array < 0):
        raise ValueError(f"{label} must be finite and nonnegative")
    return array


def thermal_rate(prefactor, barrier_eV, temperature_K):
    if not np.isfinite(temperature_K) or temperature_K <= 0:
        raise ValueError("temperature_K must be positive")
    nonnegative([prefactor, barrier_eV], "Arrhenius inputs")
    return prefactor * np.exp(-barrier_eV / (KB_EV_K * temperature_K))


def log_partition(energies_eV, state_counts, temperature_K):
    energy = np.atleast_1d(energies_eV).astype(float)
    weights = np.atleast_1d(state_counts).astype(float)
    if (energy.shape != weights.shape or not np.isfinite(energy).all()
            or not np.isfinite(weights).all() or np.any(weights <= 0)):
        raise ValueError("energy and positive state counts must have matching shapes")
    if not np.isfinite(temperature_K) or temperature_K <= 0 or not len(energy):
        raise ValueError("partition needs states and positive temperature")
    return logsumexp(np.log(weights) - energy / (KB_EV_K * temperature_K))


def log_sheet_partition(group, temperature_K):
    """Boltzmann-weighted states per cm², per carrier species and common energy zero.

    Inputs are per level/subband. Multiplicity includes spin, valley and any
    equivalent layers actually represented. Each 3D slab is counted only once.
    """
    if not np.isfinite(temperature_K) or temperature_K <= 0:
        raise ValueError("positive temperature required")
    dim = group["dimension"]
    if dim not in (0, 2, 3):
        raise ValueError("dimension must be 0, 2 or 3")
    fields = {0: {"dot_density_cm2"}, 2: {"dos_mass_m0"},
              3: {"dos_mass_m0", "thickness_nm"}}[dim]
    if set(group) != fields | {"dimension", "energy_eV", "degeneracy"}:
        raise ValueError(f"incorrect fields for {dim}D partition")
    energies = np.atleast_1d(np.asarray(group["energy_eV"], dtype=float))
    if energies.ndim != 1:
        raise ValueError("one-dimensional list of energies required")

    def positive(name):
        v = np.broadcast_to(np.asarray(group[name], dtype=float), energies.shape)
        if not np.isfinite(v).all() or np.any(v <= 0):
            raise ValueError(f"{name} must contain finite positive values")
        return v

    if dim == 0:
        count = positive("dot_density_cm2")
    else:
        mass = positive("dos_mass_m0") * electron_mass
        # m*kT/(2*pi*hbar²) has dimensions m^-2. Convert before taking powers.
        count = (mass * Boltzmann * temperature_K / (2*np.pi*hbar**2) * 1e-4)**(dim/2)
        if dim == 3:
            count *= positive("thickness_nm") * 1e-7
    return log_partition(energies, count * positive("degeneracy"), temperature_K)


def arrival_budget(generator, source, qd_mask, radiative, outflow):
    """Infinite-horizon outcomes per generated effective excitation, not time-bin flux.

    Columns are origins. Stop at first QD entry, then track the first exit
    from the entire QD set. Direct transfers inside the set are not recaptures.
    """
    source = nonnegative(source, "generation")
    q = np.asarray(qd_mask, dtype=bool)
    if not q.any() or source.ndim != 1 or source.sum() <= 0 or q.shape != source.shape:
        raise ValueError("need a QD set and a nonzero source")
    initial = source / source.sum()
    matrix = -np.asarray(generator, dtype=float)
    radiative = nonnegative(radiative, "radiative")
    outflow = nonnegative(outflow, "outflow")
    if (matrix.shape != (source.size, source.size) or not np.isfinite(matrix).all()
            or np.any(matrix[~np.eye(source.size, dtype=bool)] > 0)
            or radiative.shape != q.shape or outflow.shape != q.shape):
        raise ValueError("invalid generator or rate dimensions")
    nonrad = matrix.sum(axis=0) - radiative - outflow
    if np.any(nonrad < -1e-10):
        raise ValueError("emission and outflow exceed total removal")
    nonrad = np.maximum(0., nonrad)  # Roundoff in column sums only.

    def residence(mask, start):
        time = np.zeros_like(initial)
        if np.any(start[mask]):
            try:
                time[mask] = np.linalg.solve(matrix[np.ix_(mask, mask)], start[mask])
            except np.linalg.LinAlgError as exc:
                raise ValueError("arrival budget requires transient populations") from exc
        if not np.isfinite(time).all() or np.any(time < -1e-10):
            raise ValueError("invalid integrated population")
        return time

    pre = residence(~q, initial)
    first = np.where(q, initial - matrix @ pre, 0.)
    q_visit = residence(q, first)
    exit_to = np.where(~q, -matrix @ q_visit, 0.)
    excursion = residence(~q, exit_to)
    returned = np.where(q, -matrix @ excursion, 0.)
    total = residence(np.ones_like(q), initial)
    light = radiative * total
    if not (np.isclose(first.sum() + (radiative + nonrad + outflow) @ pre, 1., rtol=1e-8)
            and np.isclose((radiative + nonrad + outflow) @ total, 1., rtol=1e-8)
            and returned.sum() <= first.sum() + 1e-9
            and light[q].sum() <= first.sum() + 1e-9):
        raise ValueError("arrival budget failed conservation check")
    result = dict(
        source_fraction=initial, first_qd_by_state=first, never_qd_radiative=pre*radiative,
        never_qd_nonradiative=pre*nonrad, never_qd_outflow=pre*outflow,
        first_qd_fraction=first.sum(), never_qd_fraction=(radiative + nonrad + outflow) @ pre,
        first_exit_by_state=exit_to, first_recapture_by_state=returned,
        recaptured_fraction=returned.sum(), emitted_by_state=light,
        nonradiative_by_state=nonrad*total, outflow_by_state=outflow*total,
        qd_photon_yield=light[q].sum(), total_photon_yield=light.sum(),
    )
    if first.sum() > 0:
        result["qd_yield_given_arrival"] = light[q].sum()/first.sum()
    if exit_to.sum() > 0:
        result["recapture_given_exit"] = returned.sum()/exit_to.sum()
    return result


def population_matrix(states, removal, routes):
    """Columns are origins. Keep transfer and irreversible removal separate."""
    index = {state: i for i, state in enumerate(states)}
    if set(removal) != set(states):
        raise ValueError(f"removal_ns_inv must specify all states {states}")
    transfer = np.zeros((len(states), len(states)))
    for edge, value in routes.items():
        origin, target = edge.split(":")
        if origin == target:
            raise ValueError("a transition must connect distinct states")
        transfer[index[target], index[origin]] = nonnegative(value, edge)
    loss = nonnegative([removal[s] for s in states], "removal_ns_inv")
    generator = transfer - np.diag(transfer.sum(axis=0) + loss)
    return generator, transfer, loss


def bin_edges(centers):
    centers = np.asarray(centers, dtype=float)
    if (centers.ndim != 1 or len(centers) < 2 or not np.isfinite(centers).all()
            or np.any(np.diff(centers) <= 0)):
        raise ValueError("bin centers must be finite and strictly increasing")
    return np.r_[centers[0] - (centers[1] - centers[0]) / 2,
                 (centers[1:] + centers[:-1]) / 2,
                 centers[-1] + (centers[-1] - centers[-2]) / 2]


class LinearResponse:
    """Compute propagation and its first two time integrals."""

    def __init__(self, generator):
        self.generator = generator
        self.size = generator.shape[0]
        self.eigenvalues, self.basis = np.linalg.eig(generator)
        self.well_conditioned = np.linalg.cond(self.basis) < 1e6

    def apply(self, time_ns, vector, order=0):
        time = np.asarray(time_ns, dtype=float)
        if self.well_conditioned:
            z = time[..., None] * self.eigenvalues
            if order == 0:
                factor = np.exp(z)
            else:
                # Divide at small z using a Taylor series, including zero modes.
                small = np.abs(z) < 1e-3
                safe_z = np.where(small, 1, z)
                if order == 1:
                    factor = np.where(small, 1 + z / 2 + z**2 / 6 + z**3 / 24,
                                      np.expm1(z) / safe_z) * time[..., None]
                else:
                    factor = np.where(small, .5 + z / 6 + z**2 / 24 + z**3 / 120,
                                      (np.expm1(z) - z) / safe_z**2)
                    factor = factor * time[..., None]**2
            coefficients = np.linalg.solve(self.basis, vector)
            return ((factor * coefficients) @ self.basis.T).real

        # Repeated non-diagonalizable eigenvalues still have an exact response.
        size = self.size
        augmented = np.zeros((size * (order + 1),) * 2)
        augmented[:size, :size] = self.generator
        for i in range(order):
            augmented[(i+1)*size:(i+2)*size, i*size:(i+1)*size] = np.eye(size)
        initial = np.r_[vector, np.zeros(size * order)]
        unique_t, inverse = np.unique(time, return_inverse=True)
        values = np.array([(expm(augmented * t) @ initial)[-size:] for t in unique_t])
        return values[inverse].reshape(time.shape + (size,))

    def steady(self, generation):
        if np.any(self.eigenvalues.real >= 0):
            raise ValueError("CWPL requires a stable rate matrix")
        return np.linalg.solve(-self.generator, generation)

    def pulse(self, injection, width_ns=0, period_ns=None):
        return Pulse(self, injection, width_ns, period_ns)


class Pulse:
    """Isolated or repeating instantaneous/square injection of a given total."""

    def __init__(self, response, injection, width_ns, period_ns):
        self.response = response
        self.injection = nonnegative(injection, "pulse injection")
        self.width = float(nonnegative(width_ns, "pulse width"))
        self.period = period_ns
        self.carry = np.zeros_like(self.injection)
        if period_ns is not None:
            if not np.isfinite(period_ns) or period_ns <= self.width:
                raise ValueError("pulse period must exceed the pulse width")
            if np.any(response.eigenvalues.real >= 0):
                raise ValueError("repeated pulses require a stable rate matrix")
            next_start = self.single(period_ns, False)
            decay = expm(response.generator * period_ns)
            self.carry = np.linalg.solve(np.eye(response.size) - decay, next_start)
            self.cycle_integral = self.single(period_ns, True)

    def single(self, time, integrated):
        time = np.asarray(time, dtype=float)
        positive_time = np.maximum(time, 0)
        order = int(integrated)
        response = self.response
        if self.width == 0:
            source = response.apply(positive_time, self.injection, order)
        else:
            into_pulse = np.minimum(positive_time, self.width)
            after_pulse = np.maximum(time - self.width, 0)
            # Only subtract nearly equal primitives inside the pulse if needed.
            rate = self.injection / self.width
            if integrated:
                source = response.apply(into_pulse, rate, 2)
                end_population = response.apply(self.width, rate, 1)
                source += response.apply(after_pulse, end_population, 1)
            else:
                end_population = response.apply(self.width, rate, 1)
                source = np.where(
                    (time < self.width)[..., None],
                    response.apply(into_pulse, rate, 1),
                    response.apply(after_pulse, end_population),
                )
        carry = response.apply(positive_time, self.carry, order)
        return np.where((time >= 0)[..., None], source + carry, 0)

    def __call__(self, time_ns, integrated=False):
        time = np.asarray(time_ns, dtype=float)
        if self.period is None:
            return self.single(time, integrated)
        cycle = np.floor(time / self.period)
        values = self.single(time - cycle * self.period, integrated)
        if integrated:
            values += cycle[..., None] * self.cycle_integral
        return values


def spectral_weights(optics, wavelengths_nm, states, radiative):
    """Integrate normalized spectra over detector energy bins."""
    energy = HC_EV_NM / wavelengths_nm
    weights = np.zeros((len(energy), len(states)))
    if "weights" in optics:
        forbidden = {"fabry_perot", "spectra", "efficiency", "spectrometer_fwhm_eV"}
        if forbidden.intersection(optics):
            raise ValueError("empirical weights already include optical response")
        for state, row in optics["weights"].items():
            weights[:, states.index(state)] = nonnegative(row, "empirical weights")
        return weights, np.ones_like(energy)

    width = np.asarray(optics.get("energy_bounds_eV", []), dtype=float)
    if width.size == 0:
        wl_edges = bin_edges(wavelengths_nm)
        width = np.column_stack((HC_EV_NM / wl_edges[1:], HC_EV_NM / wl_edges[:-1]))
    if (width.shape != (len(wavelengths_nm), 2) or not np.isfinite(width).all()
            or np.any(width[:, 0] <= 0) or np.any(width[:, 1] <= width[:, 0])):
        raise ValueError("invalid detector energy bounds")
    efficiency = np.broadcast_to(nonnegative(optics.get("efficiency", 1), "efficiency"),
                                 energy.shape).copy()
    fringe = optics.get("fabry_perot")
    fp = np.ones_like(energy)
    if fringe is not None:
        # hbar*c in eV nm. Angle is the internal angle.
        phase = (2 * fringe["index"] * fringe["length_nm"] * energy
                 * np.cos(np.deg2rad(fringe.get("angle_deg", 0))) / (HC_EV_NM / (2*np.pi))
                 + fringe.get("phase_rad", 0))
        fp = 1 / (1 + nonnegative(fringe["F"], "Airy coefficient") * np.sin(phase/2)**2)
    if "weights" not in optics:
        if not optics.get("spectra"):
            raise ValueError("provide optical spectra or calibrated empirical weights")
        # Integrate the response on an intermediate energy grid when a
        # spectrometer line width or an Airy term is present.
        fwhm = float(nonnegative(optics.get("spectrometer_fwhm_eV", 0), "spectrometer width"))
        sigma_instrument = fwhm / np.sqrt(8*np.log(2))
        for state, spectrum in optics["spectra"].items():
            center = spectrum["center_eV"]
            if "varshni_alpha_eVK" in spectrum:
                temperature = optics["temperature_K"]
                center -= spectrum["varshni_alpha_eVK"] * temperature**2 / (
                    temperature + spectrum["varshni_beta_K"])
            sigma = spectrum["sigma_eV"]
            if not np.isfinite(center) or not np.isfinite(sigma) or sigma <= 0:
                raise ValueError("spectral center must be finite and sigma positive")
            if fringe is None:
                sigma_total = np.hypot(sigma, sigma_instrument)
                fraction = np.diff(ndtr((width - center) / sigma_total), axis=1)[:, 0]
            else:
                phase_slope = abs(2 * fringe["index"] * fringe["length_nm"]
                                  * np.cos(np.deg2rad(fringe.get("angle_deg", 0)))
                                  / (HC_EV_NM / (2*np.pi)))
                resolution = min(sigma, np.min(np.diff(width, axis=1))) / 10
                if sigma_instrument:
                    resolution = min(resolution, sigma_instrument / 8)
                if phase_slope:
                    resolution = min(resolution, np.pi / (
                        12 * phase_slope * np.sqrt(1 + fringe["F"])))
                left, right = width.min(), width.max()
                margin = 7 * sigma_instrument
                points = int(np.ceil((right-left+2*margin)/resolution)) + 1
                if points > 200_000:
                    raise ValueError("Airy integration needs more than 200000 points")
                grid = np.linspace(left-margin, right+margin, max(3, points))
                airy = 1 / (1 + fringe["F"] * np.sin(
                    (phase_slope*grid + fringe.get("phase_rad", 0))/2)**2)
                density = airy * np.exp(-.5*((grid-center)/sigma)**2) / (sigma*np.sqrt(2*np.pi))
                step = grid[1]-grid[0]
                if sigma_instrument:
                    fraction = np.empty(len(width))
                    for start in range(0, len(width), 32):
                        bounds = width[start:start+32]
                        kernel = ndtr((bounds[:, 1, None]-grid)/sigma_instrument) - ndtr(
                            (bounds[:, 0, None]-grid)/sigma_instrument)
                        fraction[start:start+len(bounds)] = np.trapz(kernel*density, dx=step)
                else:
                    cumulative = np.r_[0, np.cumsum((density[1:]+density[:-1])*.5*step)]
                    fraction = np.diff(np.interp(width, grid, cumulative), axis=1)[:, 0]
            weights[:, states.index(state)] = fraction * efficiency * radiative[states.index(state)]
    return weights, fp


def observe_pulse(pulse, edges, weights, time_zero, irf):
    """Integrate time bins and convolve an explicitly selected IRF."""
    if "per_channel" in irf:
        kernels = irf["per_channel"]
        if len(kernels) != weights.shape[0]:
            raise ValueError("per_channel IRFs must cover the selected channels")
        shifts = np.broadcast_to(time_zero, (weights.shape[0],))
        return np.column_stack([
            observe_pulse(pulse, edges, weights[i:i+1], shifts[i], kernel)[:, 0]
            for i, kernel in enumerate(kernels)
        ])
    mode = irf["mode"]
    if mode == "delta":
        delays, mass = np.array([0.]), np.array([1.])
    elif mode == "measured":
        delays = np.asarray(irf["delay_ns"], dtype=float)
        density = nonnegative(irf["density"], "IRF density")
        if delays.ndim != 1 or len(delays) < 2 or np.any(np.diff(delays) <= 0):
            raise ValueError("measured IRF delays must be strictly increasing")
        mass = density * np.diff(bin_edges(delays))
    elif mode == "gaussian":
        order = int(irf.get("quadrature_points", 21))
        sigma = float(nonnegative(irf["sigma_ns"], "IRF width"))
        if sigma == 0 or not 3 <= order <= 100:
            raise ValueError("Gaussian IRF needs sigma > 0 and 3–100 quadrature points")
        knots, mass = np.polynomial.hermite.hermgauss(order)
        delays = np.sqrt(2)*sigma*knots + irf.get("delay_ns", 0)
    else:
        raise ValueError(f"unknown IRF mode {mode}")
    if mass.shape != delays.shape or not np.isfinite(delays).all() or mass.sum() <= 0:
        raise ValueError("invalid IRF delays or weights")
    shifts = np.broadcast_to(time_zero, (weights.shape[0],))
    signal = np.empty((len(edges)-1, len(shifts)))
    for shift in np.unique(shifts):
        use = shifts == shift
        integral = pulse(edges[:, None] - shift - delays[None, :], integrated=True)
        bins = np.einsum("tks,k->ts", np.diff(integral, axis=0), mass/mass.sum())
        signal[:, use] = bins @ weights[use].T
    return signal
