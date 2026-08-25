"""Free-energy minimization model for strain-driven InGaN/GaN QD shapes.

This script is a semi-empirical continuum-elasticity model. It compares how the
Al mole fraction of an AlGaN insertion layer changes in-plane compressive strain,
elastic strain energy density, and the aspect ratio selected by a simple
surface-energy versus strain-relaxation competition.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Lattice constants a in Angstrom.
LATTICE_CONSTANTS = {
    "GaN": {"a_Angstrom": 3.189},
    "AlN": {"a_Angstrom": 3.112},
    "InN": {"a_Angstrom": 3.545},
}

# Elastic constants Cij in GPa. They are converted to Pa in calculations.
ELASTIC_CONSTANTS_GPA = {
    "GaN": {"C11": 390.0, "C12": 145.0, "C13": 106.0, "C33": 398.0},
    "AlN": {"C11": 410.0, "C12": 149.0, "C13": 99.0, "C33": 389.0},
    "InN": {"C11": 223.0, "C12": 115.0, "C13": 92.0, "C33": 224.0},
}

# Sample definitions. y_In can be changed independently for each sample.
SAMPLES = [
    {
        "sample": "Sample A",
        "x_Al": 0.00,
        "y_In": 0.20,
        "TEM_diameter_nm": 28.4,
        "TEM_height_nm": 2.89,
    },
    {
        "sample": "Sample B",
        "x_Al": 0.10,
        "y_In": 0.20,
        "TEM_diameter_nm": 41.3,
        "TEM_height_nm": 4.40,
    },
    {
        "sample": "Sample C",
        "x_Al": 0.20,
        "y_In": 0.20,
        "TEM_diameter_nm": 31.8,
        "TEM_height_nm": 3.79,
    },
]

# Free-energy model parameters.
GAMMA_SIDE_J_PER_M2 = 1.0  # Effective side-surface energy in J/m^2.
GAMMA_BASE_J_PER_M2 = 0.2  # Effective base/interface energy in J/m^2.
RELAXATION_MODEL = "saturating_ratio"  # "saturating_ratio" or "exponential".
R0 = 0.08  # Characteristic aspect ratio for saturating_ratio relaxation.
ALPHA = 12.0  # Characteristic coefficient for exponential relaxation.

# Aspect-ratio sweep settings. r = H / D is dimensionless.
R_MIN = 0.03
R_MAX = 0.25
NUM_POINTS = 1000

# Empirical threshold for excessive strain energy density in MJ/m^3.
U_CRIT_MJ_PER_M3 = 280.0

# Sensitivity analysis settings.
R0_VALUES = [0.04, 0.06, 0.08, 0.10, 0.12]
GAMMA_SIDE_VALUES_J_PER_M2 = [0.5, 1.0, 1.5, 2.0]

# Unit conversions.
NM_TO_M = 1.0e-9
NM3_TO_M3 = 1.0e-27
J_TO_EV = 1.0 / 1.602176634e-19

OUTPUT_DIR = Path("outputs")


def lattice_AlGaN(x_Al: float) -> float:
    """Return AlGaN a-axis lattice constant in Angstrom."""
    # 一次近似としてVegard則を仮定し、bowingは含めない。
    a_GaN = LATTICE_CONSTANTS["GaN"]["a_Angstrom"]
    a_AlN = LATTICE_CONSTANTS["AlN"]["a_Angstrom"]
    return (1.0 - x_Al) * a_GaN + x_Al * a_AlN


def lattice_InGaN(y_In: float) -> float:
    """Return InGaN a-axis lattice constant in Angstrom."""
    # 一次近似としてVegard則を仮定し、bowingは含めない。
    a_GaN = LATTICE_CONSTANTS["GaN"]["a_Angstrom"]
    a_InN = LATTICE_CONSTANTS["InN"]["a_Angstrom"]
    return (1.0 - y_In) * a_GaN + y_In * a_InN


def elastic_InGaN(y_In: float) -> dict[str, float]:
    """Return InGaN elastic constants in GPa by linear Vegard interpolation."""
    # 一次近似としてVegard則を仮定し、bowingは含めない。
    elastic_gan = ELASTIC_CONSTANTS_GPA["GaN"]
    elastic_inn = ELASTIC_CONSTANTS_GPA["InN"]
    return {
        key: (1.0 - y_In) * elastic_gan[key] + y_In * elastic_inn[key]
        for key in elastic_gan
    }


def conical_volume_nm3(diameter_nm: float, height_nm: float) -> float:
    """Return cone volume in nm^3."""
    if diameter_nm <= 0.0 or height_nm <= 0.0:
        raise ValueError("diameter_nm and height_nm must be positive.")
    radius_nm = diameter_nm / 2.0
    return (1.0 / 3.0) * np.pi * radius_nm**2 * height_nm


def conical_geometry_from_volume(
    aspect_ratio: np.ndarray | float,
    volume_nm3: float,
) -> dict[str, np.ndarray | float]:
    """Return cone D, H, side area, and base area for fixed V and r = H / D.

    D, H, and R are first evaluated in nm. Areas are returned in m^2 for
    direct use in energy calculations.
    """
    if np.any(np.asarray(aspect_ratio) <= 0.0):
        raise ValueError("aspect_ratio must be positive.")
    if volume_nm3 <= 0.0:
        raise ValueError("volume_nm3 must be positive.")

    diameter_nm = (12.0 * volume_nm3 / (np.pi * aspect_ratio)) ** (1.0 / 3.0)
    height_nm = aspect_ratio * diameter_nm
    radius_nm = diameter_nm / 2.0

    radius_m = radius_nm * NM_TO_M
    height_m = height_nm * NM_TO_M
    side_area_m2 = np.pi * radius_m * np.sqrt(radius_m**2 + height_m**2)
    base_area_m2 = np.pi * radius_m**2

    return {
        "D_nm": diameter_nm,
        "H_nm": height_nm,
        "A_side_m2": side_area_m2,
        "A_base_m2": base_area_m2,
    }


def relaxation_ratio(
    aspect_ratio: np.ndarray | float,
    model: str = RELAXATION_MODEL,
    r0: float = R0,
    alpha: float = ALPHA,
) -> np.ndarray | float:
    """Return semi-empirical strain relaxation ratio R_relax(r), clipped to 0-1."""
    if np.any(np.asarray(aspect_ratio) <= 0.0):
        raise ValueError("aspect_ratio must be positive.")

    if model == "saturating_ratio":
        if r0 <= 0.0:
            raise ValueError("r0 must be positive.")
        value = aspect_ratio / (aspect_ratio + r0)
    elif model == "exponential":
        if alpha <= 0.0:
            raise ValueError("alpha must be positive.")
        value = 1.0 - np.exp(-alpha * aspect_ratio)
    else:
        raise ValueError("model must be 'saturating_ratio' or 'exponential'.")

    return np.clip(value, 0.0, 1.0)


def calculate_strain_metrics(sample_info: dict[str, float | str]) -> dict[str, float | str]:
    """Calculate lattice mismatch, strain, biaxial modulus, and strain energy."""
    x_Al = float(sample_info["x_Al"])
    y_In = float(sample_info["y_In"])

    a_GaN = LATTICE_CONSTANTS["GaN"]["a_Angstrom"]
    a_eff = a_GaN if x_Al == 0.0 else lattice_AlGaN(x_Al)
    a_InGaN = lattice_InGaN(y_In)

    elastic_gpa = elastic_InGaN(y_In)
    elastic_pa = {key: value * 1.0e9 for key, value in elastic_gpa.items()}

    epsilon_parallel = (a_eff - a_InGaN) / a_InGaN
    epsilon_zz = -2.0 * elastic_pa["C13"] / elastic_pa["C33"] * epsilon_parallel

    # Biaxial modulus M in Pa after converting elastic constants from GPa.
    biaxial_modulus_pa = (
        elastic_pa["C11"]
        + elastic_pa["C12"]
        - 2.0 * elastic_pa["C13"] ** 2 / elastic_pa["C33"]
    )

    # u_strain has units J/m^3 because Pa = J/m^3.
    u_strain_j_per_m3 = biaxial_modulus_pa * epsilon_parallel**2
    u_strain_mj_per_m3 = u_strain_j_per_m3 / 1.0e6

    return {
        "sample": sample_info["sample"],
        "x_Al": x_Al,
        "y_In": y_In,
        "a_eff_Angstrom": a_eff,
        "a_InGaN_Angstrom": a_InGaN,
        "epsilon_parallel": epsilon_parallel,
        "abs_epsilon_parallel_percent": abs(epsilon_parallel) * 100.0,
        "epsilon_zz": epsilon_zz,
        "biaxial_modulus_GPa": biaxial_modulus_pa / 1.0e9,
        "u_strain_J_per_m3": u_strain_j_per_m3,
        "u_strain_MJ_per_m3": u_strain_mj_per_m3,
        "defect_risk": "high"
        if u_strain_mj_per_m3 > U_CRIT_MJ_PER_M3
        else "low",
    }


def calculate_free_energy_curve(
    aspect_ratios: np.ndarray,
    volume_nm3: float,
    u_strain_j_per_m3: float,
    gamma_side_j_per_m2: float = GAMMA_SIDE_J_PER_M2,
    gamma_base_j_per_m2: float = GAMMA_BASE_J_PER_M2,
    relaxation_model: str = RELAXATION_MODEL,
    r0: float = R0,
    alpha: float = ALPHA,
) -> pd.DataFrame:
    """Calculate G(r) and its components for a fixed cone volume.

    G(r) = gamma_side A_side + gamma_base A_base - R_relax(r) u_strain V.
    Energies are calculated in J and converted to eV for output and plotting.
    """
    if np.any(aspect_ratios <= 0.0):
        raise ValueError("All aspect ratios must be positive.")
    if volume_nm3 <= 0.0:
        raise ValueError("volume_nm3 must be positive.")

    geometry = conical_geometry_from_volume(aspect_ratios, volume_nm3)
    volume_m3 = volume_nm3 * NM3_TO_M3
    r_relax = relaxation_ratio(
        aspect_ratios,
        model=relaxation_model,
        r0=r0,
        alpha=alpha,
    )

    surface_j = (
        gamma_side_j_per_m2 * geometry["A_side_m2"]
        + gamma_base_j_per_m2 * geometry["A_base_m2"]
    )
    strain_relax_j = r_relax * u_strain_j_per_m3 * volume_m3
    total_j = surface_j - strain_relax_j

    return pd.DataFrame(
        {
            "r": aspect_ratios,
            "D_nm": geometry["D_nm"],
            "H_nm": geometry["H_nm"],
            "A_side_m2": geometry["A_side_m2"],
            "A_base_m2": geometry["A_base_m2"],
            "R_relax": r_relax,
            "G_surface_eV": surface_j * J_TO_EV,
            "G_strain_relax_eV": strain_relax_j * J_TO_EV,
            "G_strain_relax_term_eV": -strain_relax_j * J_TO_EV,
            "G_total_eV": total_j * J_TO_EV,
        }
    )


def optimize_aspect_ratio(
    sample_info: dict[str, float | str],
    volume_nm3: float,
    volume_mode: str,
    aspect_ratios: np.ndarray,
    gamma_side_j_per_m2: float = GAMMA_SIDE_J_PER_M2,
    gamma_base_j_per_m2: float = GAMMA_BASE_J_PER_M2,
    relaxation_model: str = RELAXATION_MODEL,
    r0: float = R0,
    alpha: float = ALPHA,
) -> tuple[dict[str, float | str], pd.DataFrame]:
    """Return optimized aspect-ratio row and full G(r) curve for one sample."""
    strain = calculate_strain_metrics(sample_info)
    curve = calculate_free_energy_curve(
        aspect_ratios=aspect_ratios,
        volume_nm3=volume_nm3,
        u_strain_j_per_m3=float(strain["u_strain_J_per_m3"]),
        gamma_side_j_per_m2=gamma_side_j_per_m2,
        gamma_base_j_per_m2=gamma_base_j_per_m2,
        relaxation_model=relaxation_model,
        r0=r0,
        alpha=alpha,
    )

    idx_min = int(curve["G_total_eV"].idxmin())
    optimum = curve.loc[idx_min]

    diameter_tem_nm = float(sample_info["TEM_diameter_nm"])
    height_tem_nm = float(sample_info["TEM_height_nm"])
    r_exp = height_tem_nm / diameter_tem_nm
    v_tem_nm3 = conical_volume_nm3(diameter_tem_nm, height_tem_nm)
    r_opt = float(optimum["r"])

    row = {
        "sample": strain["sample"],
        "x_Al": strain["x_Al"],
        "y_In": strain["y_In"],
        "a_eff_Angstrom": strain["a_eff_Angstrom"],
        "a_InGaN_Angstrom": strain["a_InGaN_Angstrom"],
        "epsilon_parallel": strain["epsilon_parallel"],
        "abs_epsilon_parallel_percent": strain["abs_epsilon_parallel_percent"],
        "epsilon_zz": strain["epsilon_zz"],
        "biaxial_modulus_GPa": strain["biaxial_modulus_GPa"],
        "u_strain_MJ_per_m3": strain["u_strain_MJ_per_m3"],
        "TEM_diameter_nm": diameter_tem_nm,
        "TEM_height_nm": height_tem_nm,
        "r_exp": r_exp,
        "V_TEM_nm3": v_tem_nm3,
        "volume_mode": volume_mode,
        "V_used_nm3": volume_nm3,
        "r_opt": r_opt,
        "D_opt_nm": float(optimum["D_nm"]),
        "H_opt_nm": float(optimum["H_nm"]),
        "A_side_m2_at_r_opt": float(optimum["A_side_m2"]),
        "A_base_m2_at_r_opt": float(optimum["A_base_m2"]),
        "R_relax_at_r_opt": float(optimum["R_relax"]),
        "G_min_eV": float(optimum["G_total_eV"]),
        "G_surface_eV_at_r_opt": float(optimum["G_surface_eV"]),
        "G_strain_relax_eV_at_r_opt": float(optimum["G_strain_relax_eV"]),
        "residual_r": r_opt - r_exp,
        "relative_error_percent": 100.0 * (r_opt - r_exp) / r_exp,
        "defect_risk": strain["defect_risk"],
    }

    curve = curve.assign(sample=strain["sample"], volume_mode=volume_mode)
    return row, curve


def build_mode_results(
    samples: list[dict[str, float | str]],
    volume_mode: str,
    aspect_ratios: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Build optimized result table and G(r) curves for one volume mode."""
    tem_volumes = [
        conical_volume_nm3(
            float(sample["TEM_diameter_nm"]),
            float(sample["TEM_height_nm"]),
        )
        for sample in samples
    ]
    common_volume_nm3 = float(np.mean(tem_volumes))

    rows = []
    curves = {}
    for sample, v_tem_nm3 in zip(samples, tem_volumes, strict=True):
        if volume_mode == "constant_volume":
            volume_nm3 = common_volume_nm3
        elif volume_mode == "sample_volume":
            volume_nm3 = v_tem_nm3
        else:
            raise ValueError("volume_mode must be 'constant_volume' or 'sample_volume'.")

        row, curve = optimize_aspect_ratio(
            sample_info=sample,
            volume_nm3=volume_nm3,
            volume_mode=volume_mode,
            aspect_ratios=aspect_ratios,
        )
        rows.append(row)
        curves[str(sample["sample"])] = curve

    return pd.DataFrame(rows), curves


def save_x_vs_u_strain_plot(df: pd.DataFrame, output_path: Path) -> None:
    """Save x_Al vs elastic strain energy density."""
    fig, ax = plt.subplots(figsize=(6.2, 4.3), dpi=150)
    ax.plot(df["x_Al"], df["u_strain_MJ_per_m3"], marker="o", linewidth=2.0)
    ax.set_xlabel("Al composition x")
    ax.set_ylabel("Elastic strain energy density (MJ/m^3)")
    ax.set_title("Al composition vs strain energy density")
    ax.grid(True, alpha=0.35)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_r_exp_vs_r_opt_plot(df: pd.DataFrame, output_path: Path) -> None:
    """Save x_Al vs experimental and optimized aspect ratio."""
    fig, ax = plt.subplots(figsize=(6.2, 4.3), dpi=150)
    ax.plot(df["x_Al"], df["r_exp"], marker="o", linewidth=2.0, label="TEM r_exp")
    ax.plot(df["x_Al"], df["r_opt"], marker="s", linewidth=2.0, label="Model r_opt")
    ax.set_xlabel("Al composition x")
    ax.set_ylabel("Aspect ratio H / D")
    ax.set_title("Experimental and predicted aspect ratio")
    ax.legend()
    ax.grid(True, alpha=0.35)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_energy_curves_plot(
    curves: dict[str, pd.DataFrame],
    output_path: Path,
    title: str,
) -> None:
    """Save normalized G(r) curves for all samples."""
    fig, ax = plt.subplots(figsize=(6.6, 4.6), dpi=150)

    for sample_name, curve in curves.items():
        energy = curve["G_total_eV"] - curve["G_total_eV"].min()
        ax.plot(curve["r"], energy, linewidth=2.0, label=sample_name)
        idx_min = int(curve["G_total_eV"].idxmin())
        ax.scatter(
            curve.loc[idx_min, "r"],
            0.0,
            s=45,
            zorder=3,
        )

    ax.set_xlabel("Aspect ratio r = H / D")
    ax.set_ylabel("G(r) - min(G) (eV)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.35)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_energy_components_plots(
    curves: dict[str, pd.DataFrame],
    output_dir: Path,
    volume_mode: str,
) -> None:
    """Save per-sample surface, strain-relaxation, and total energy curves."""
    for sample_name, curve in curves.items():
        fig, ax = plt.subplots(figsize=(6.6, 4.6), dpi=150)
        ax.plot(
            curve["r"],
            curve["G_surface_eV"],
            linewidth=2.0,
            label="Surface + base energy",
        )
        ax.plot(
            curve["r"],
            curve["G_strain_relax_term_eV"],
            linewidth=2.0,
            label="Strain relaxation term",
        )
        ax.plot(
            curve["r"],
            curve["G_total_eV"],
            linewidth=2.0,
            label="Total free energy",
        )
        ax.set_xlabel("Aspect ratio r = H / D")
        ax.set_ylabel("Energy (eV)")
        ax.set_title(f"{sample_name}: energy components ({volume_mode})")
        ax.legend()
        ax.grid(True, alpha=0.35)
        fig.tight_layout()
        safe_name = sample_name.lower().replace(" ", "_")
        fig.savefig(output_dir / f"{safe_name}_energy_components_{volume_mode}.png")
        plt.close(fig)


def save_labeled_scatter(
    df: pd.DataFrame,
    x_column: str,
    y_column: str,
    x_label: str,
    y_label: str,
    title: str,
    output_path: Path,
    add_identity_line: bool = False,
) -> None:
    """Save a labeled scatter plot."""
    fig, ax = plt.subplots(figsize=(6.0, 4.4), dpi=150)
    ax.scatter(df[x_column], df[y_column], s=70)
    for _, row in df.iterrows():
        ax.annotate(
            row["sample"],
            xy=(row[x_column], row[y_column]),
            xytext=(6, 6),
            textcoords="offset points",
        )

    if add_identity_line:
        values = np.concatenate([df[x_column].to_numpy(), df[y_column].to_numpy()])
        line_min = float(values.min()) * 0.95
        line_max = float(values.max()) * 1.05
        ax.plot([line_min, line_max], [line_min, line_max], linestyle="--", label="y = x")
        ax.legend()

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.grid(True, alpha=0.35)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_defect_risk_plot(df: pd.DataFrame, output_path: Path) -> None:
    """Save strain energy density plot with an empirical defect-risk threshold."""
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    ax.plot(df["x_Al"], df["u_strain_MJ_per_m3"], marker="o", linewidth=2.0)
    ax.axhline(
        U_CRIT_MJ_PER_M3,
        color="tab:red",
        linestyle="--",
        label=f"u_crit = {U_CRIT_MJ_PER_M3:.0f} MJ/m^3",
    )
    for _, row in df.iterrows():
        if row["defect_risk"] == "high":
            ax.annotate(
                "defect risk",
                xy=(row["x_Al"], row["u_strain_MJ_per_m3"]),
                xytext=(8, -18),
                textcoords="offset points",
                color="tab:red",
            )

    ax.set_xlabel("Al composition x")
    ax.set_ylabel("Elastic strain energy density (MJ/m^3)")
    ax.set_title("Empirical defect-risk indicator")
    ax.legend()
    ax.grid(True, alpha=0.35)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_all_plots(
    constant_df: pd.DataFrame,
    constant_curves: dict[str, pd.DataFrame],
    sample_curves: dict[str, pd.DataFrame],
    output_dir: Path,
) -> None:
    """Save all requested figures."""
    save_x_vs_u_strain_plot(
        constant_df,
        output_dir / "fig1_xAl_vs_u_strain_MJ_per_m3.png",
    )
    save_r_exp_vs_r_opt_plot(
        constant_df,
        output_dir / "fig2_xAl_vs_r_exp_and_r_opt.png",
    )
    save_energy_curves_plot(
        constant_curves,
        output_dir / "fig3_r_vs_G_constant_volume.png",
        "Free-energy curves for constant QD volume",
    )
    save_energy_components_plots(
        constant_curves,
        output_dir,
        volume_mode="constant_volume",
    )
    save_labeled_scatter(
        constant_df,
        x_column="u_strain_MJ_per_m3",
        y_column="r_exp",
        x_label="Elastic strain energy density (MJ/m^3)",
        y_label="Experimental aspect ratio r_exp",
        title="Strain energy density vs TEM aspect ratio",
        output_path=output_dir / "fig5_u_strain_vs_r_exp.png",
    )
    save_labeled_scatter(
        constant_df,
        x_column="u_strain_MJ_per_m3",
        y_column="r_opt",
        x_label="Elastic strain energy density (MJ/m^3)",
        y_label="Optimized aspect ratio r_opt",
        title="Strain energy density vs optimized aspect ratio",
        output_path=output_dir / "fig6_u_strain_vs_r_opt.png",
    )
    save_labeled_scatter(
        constant_df,
        x_column="r_exp",
        y_column="r_opt",
        x_label="Experimental aspect ratio r_exp",
        y_label="Optimized aspect ratio r_opt",
        title="Experimental vs predicted aspect ratio",
        output_path=output_dir / "fig7_r_exp_vs_r_opt.png",
        add_identity_line=True,
    )
    save_defect_risk_plot(
        constant_df,
        output_dir / "fig8_defect_risk.png",
    )
    save_energy_curves_plot(
        sample_curves,
        output_dir / "supplement_r_vs_G_sample_volume.png",
        "Free-energy curves for TEM sample volumes",
    )


def write_model_parameters(output_path: Path) -> None:
    """Save model parameters and limitations as a text file."""
    text = f"""Model parameters
================
gamma_side = {GAMMA_SIDE_J_PER_M2} J/m^2
gamma_base = {GAMMA_BASE_J_PER_M2} J/m^2
relaxation_model = {RELAXATION_MODEL}
r0 = {R0}
alpha = {ALPHA}
r_min = {R_MIN}
r_max = {R_MAX}
num_points = {NUM_POINTS}
u_crit_MJ_per_m3 = {U_CRIT_MJ_PER_M3}

Volume modes
============
constant_volume:
  All samples use the mean conical TEM volume. This approximates similar In
  supply and isolates shape selection by strain.

sample_volume:
  Each sample uses its own TEM-derived conical volume. This is a supplementary
  mode for inspecting free-energy curves while retaining observed volume
  differences.

Model limitations
=================
This is a semi-empirical first-order model for relative comparison. It treats
the QD as a cone, assumes fixed volume in the main mode, uses linear Vegard
interpolation without bowing, and represents shape-dependent strain relaxation
with a simple analytical function. Growth temperature, surface diffusion,
In segregation, facet-dependent surface energies, wetting-layer thermodynamics,
critical thickness, dislocation formation, pit defects, and growth kinetics are
not explicitly included. Results should therefore be interpreted as a
quantitative check of whether in-plane compressive strain can favor higher
aspect ratio QDs, not as an exact shape prediction.
"""
    output_path.write_text(text, encoding="utf-8")


def run_sensitivity_analysis(
    samples: list[dict[str, float | str]],
    aspect_ratios: np.ndarray,
    output_dir: Path,
) -> pd.DataFrame:
    """Calculate r_opt sensitivity to r0 and gamma_side."""
    tem_volumes = [
        conical_volume_nm3(
            float(sample["TEM_diameter_nm"]),
            float(sample["TEM_height_nm"]),
        )
        for sample in samples
    ]
    common_volume_nm3 = float(np.mean(tem_volumes))

    rows = []
    for r0_value in R0_VALUES:
        for gamma_side in GAMMA_SIDE_VALUES_J_PER_M2:
            for sample in samples:
                row, _ = optimize_aspect_ratio(
                    sample_info=sample,
                    volume_nm3=common_volume_nm3,
                    volume_mode="constant_volume",
                    aspect_ratios=aspect_ratios,
                    gamma_side_j_per_m2=gamma_side,
                    gamma_base_j_per_m2=GAMMA_BASE_J_PER_M2,
                    relaxation_model="saturating_ratio",
                    r0=r0_value,
                    alpha=ALPHA,
                )
                rows.append(
                    {
                        "sample": row["sample"],
                        "x_Al": row["x_Al"],
                        "r0": r0_value,
                        "gamma_side_J_per_m2": gamma_side,
                        "r_opt": row["r_opt"],
                        "u_strain_MJ_per_m3": row["u_strain_MJ_per_m3"],
                    }
                )

    sensitivity_df = pd.DataFrame(rows)
    sensitivity_df.to_csv(output_dir / "sensitivity_r_opt.csv", index=False)
    save_sensitivity_plot(sensitivity_df, output_dir / "sensitivity_xAl_vs_r_opt_by_r0.png")
    return sensitivity_df


def save_sensitivity_plot(sensitivity_df: pd.DataFrame, output_path: Path) -> None:
    """Save x_Al vs r_opt lines for r0 at the default gamma_side."""
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    plot_df = sensitivity_df[
        sensitivity_df["gamma_side_J_per_m2"] == GAMMA_SIDE_J_PER_M2
    ]

    for r0_value, group in plot_df.groupby("r0"):
        group = group.sort_values("x_Al")
        ax.plot(
            group["x_Al"],
            group["r_opt"],
            marker="o",
            linewidth=2.0,
            label=f"r0 = {r0_value:.2f}",
        )

    ax.set_xlabel("Al composition x")
    ax.set_ylabel("Optimized aspect ratio r_opt")
    ax.set_title("Sensitivity of r_opt to relaxation parameter r0")
    ax.legend()
    ax.grid(True, alpha=0.35)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def print_summary(df: pd.DataFrame) -> None:
    """Print requested sample metrics and interpretation."""
    print("\nFree-energy minimization summary (constant_volume):")
    print(
        df[
            [
                "sample",
                "x_Al",
                "u_strain_MJ_per_m3",
                "r_exp",
                "r_opt",
                "relative_error_percent",
                "defect_risk",
            ]
        ].to_string(index=False)
    )

    print("\nPhysical interpretation:")
    print(
        "- Al組成比が増加すると、AlGaNの格子定数が小さくなり、"
        "InGaNに加わる面内圧縮歪みが増加した。"
    )
    print(
        "- 面内圧縮歪みの増加により、弾性歪みエネルギー密度が増大した。"
    )
    print(
        "- 自由エネルギーモデルでは、歪み緩和項が大きいほど"
        "高aspect ratioの形状が相対的に安定化しやすい。"
    )
    print(
        "- そのため、AlGaN挿入層はQD形成を促進し、QDの高aspect ratio化に"
        "寄与する可能性がある。"
    )
    print(
        "- ただし、歪みエネルギーが大きすぎる場合、弾性緩和ではなく"
        "転位、pit defect、成長モードの乱れによる塑性緩和が起こる"
        "可能性がある。"
    )
    print(
        "- このモデルはQD形状を完全予測するものではなく、歪みエネルギーと"
        "QD形状の相関を調べる一次近似である。"
    )


def main() -> None:
    """Run strain calculation, free-energy minimization, plotting, and export."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    aspect_ratios = np.linspace(R_MIN, R_MAX, NUM_POINTS)

    constant_df, constant_curves = build_mode_results(
        SAMPLES,
        volume_mode="constant_volume",
        aspect_ratios=aspect_ratios,
    )
    sample_df, sample_curves = build_mode_results(
        SAMPLES,
        volume_mode="sample_volume",
        aspect_ratios=aspect_ratios,
    )

    constant_csv = OUTPUT_DIR / "qd_shape_energy_minimization_results_constant_volume.csv"
    sample_csv = OUTPUT_DIR / "qd_shape_energy_minimization_results_sample_volume.csv"
    constant_df.to_csv(constant_csv, index=False)
    sample_df.to_csv(sample_csv, index=False)

    write_model_parameters(OUTPUT_DIR / "model_parameters.txt")
    save_all_plots(
        constant_df=constant_df,
        constant_curves=constant_curves,
        sample_curves=sample_curves,
        output_dir=OUTPUT_DIR,
    )
    run_sensitivity_analysis(SAMPLES, aspect_ratios, OUTPUT_DIR)

    print(f"Saved constant-volume CSV: {constant_csv}")
    print(f"Saved sample-volume CSV: {sample_csv}")
    print(f"Saved model parameters: {OUTPUT_DIR / 'model_parameters.txt'}")
    print(f"Saved figures and sensitivity outputs in: {OUTPUT_DIR.resolve()}")
    print_summary(constant_df)


if __name__ == "__main__":
    main()
