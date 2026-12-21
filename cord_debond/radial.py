"""Axisymmetric Lamé radial coupling (Poisson contraction and thermal mismatch).

Addresses the additional normal contact pressure at the cord-rubber interface
beyond an externally prescribed pressure ``p_0``:

1. **Cord Poisson radial contraction**: axial tension ``N`` contracts the steel
   cord radially by ``Δr/r = -ν_s N / (EA)``, relieving clamping pressure by
   ``Δp_Poisson = -ω_p N`` with ``ω_p = K_r ν_s / EA`` (Gao, Mai & Cotterell,
   1988; Hutchinson & Jensen, 1990).
2. **Thermal expansion mismatch**: differential expansion between vulcanized
   rubber (``α_m ≈ 1.8e-4 /K``) and steel (``α_s ≈ 1.2e-5 /K``) over
   ``ΔT = T - T_ref`` induces ``Δp_thermal`` depending on whether the outer
   rubber boundary ``R`` is radially gripped (``u_r(R) = 0``) or stress-free
   (``σ_rr(R) = 0``).

Units: mm, N, MPa, °C, 1/K.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class RadialCoupling:
    """Thermo-elastic radial properties for a cord embedded in a rubber annulus."""

    nu_steel: float = 0.30
    nu_rubber: float = 0.49
    alpha_steel: float = 1.2e-5
    alpha_rubber: float = 1.8e-4
    reference_temperature_c: float = 25.0
    outer_boundary: str = "fixed"
    axial_state: str = "plane_stress"

    def __post_init__(self) -> None:
        for name in (
            "nu_steel",
            "nu_rubber",
            "alpha_steel",
            "alpha_rubber",
            "reference_temperature_c",
        ):
            val = getattr(self, name)
            if not isfinite(val):
                raise ValueError(f"{name} must be finite")
        if not 0.0 <= self.nu_steel < 0.5:
            raise ValueError("nu_steel must lie in [0, 0.5)")
        if not 0.0 <= self.nu_rubber < 0.5:
            raise ValueError("nu_rubber must lie in [0, 0.5)")
        if self.alpha_steel < 0.0 or self.alpha_rubber < 0.0:
            raise ValueError("thermal expansion coefficients must be non-negative")
        if self.outer_boundary not in ("fixed", "free"):
            raise ValueError("outer_boundary must be 'fixed' or 'free'")
        if self.axial_state not in ("plane_stress", "plane_strain"):
            raise ValueError("axial_state must be 'plane_stress' or 'plane_strain'")


def annulus_radial_stiffness(
    radius: float,
    outer_radius: float,
    rubber_g: float,
    coupling: RadialCoupling | None = None,
) -> float:
    """Lamé radial stiffness ``K_{r,mat} = p / (u_r(r) / r)`` of the rubber annulus (MPa)."""
    if radius <= 0.0 or outer_radius <= radius:
        raise ValueError("outer_radius must exceed positive radius")
    if rubber_g <= 0.0:
        raise ValueError("rubber_g must be positive")
    c = coupling or RadialCoupling()
    nu = c.nu_rubber
    r2 = radius * radius
    R2 = outer_radius * outer_radius
    if c.axial_state == "plane_stress":
        if c.outer_boundary == "free":
            return float(2.0 * rubber_g * (1.0 + nu) * (R2 - r2) / ((1.0 - nu) * r2 + (1.0 + nu) * R2))
        return float(2.0 * rubber_g * ((1.0 + nu) * r2 + (1.0 - nu) * R2) / ((1.0 - nu) * (R2 - r2)))
    # plane_strain
    if c.outer_boundary == "free":
        return float(2.0 * rubber_g * (R2 - r2) / ((1.0 - 2.0 * nu) * r2 + R2))
    return float(2.0 * rubber_g * (r2 + (1.0 - 2.0 * nu) * R2) / ((1.0 - 2.0 * nu) * (R2 - r2)))


def combined_radial_stiffness(
    radius: float,
    outer_radius: float,
    steel_e: float,
    rubber_g: float,
    coupling: RadialCoupling | None = None,
) -> float:
    """Series radial stiffness ``K_r`` (MPa) combining rubber annulus and cord compliance."""
    if steel_e <= 0.0:
        raise ValueError("steel_e must be positive")
    c = coupling or RadialCoupling()
    kr_mat = annulus_radial_stiffness(radius, outer_radius, rubber_g, c)
    if c.axial_state == "plane_stress":
        cord_compliance = (1.0 - c.nu_steel) / steel_e
    else:
        cord_compliance = (1.0 + c.nu_steel) * (1.0 - 2.0 * c.nu_steel) / steel_e
    return float(1.0 / (1.0 / kr_mat + cord_compliance))


def thermal_mismatch_pressure(
    radius: float,
    outer_radius: float,
    steel_e: float,
    rubber_g: float,
    temperature_c: float,
    coupling: RadialCoupling | None = None,
) -> float:
    """Additional radial contact pressure ``Δp_thermal`` (MPa, positive = compressive).

    - Under ``outer_boundary="free"`` (unconstrained outer rubber wall), cooling
      below ``reference_temperature_c`` shrinks rubber onto the steel cord
      (``Δp_thermal > 0``), while heating expands rubber outward (``Δp_thermal < 0``).
    - Under ``outer_boundary="fixed"`` (gripped outer wall ``u_r(R) = 0``), heating
      expands the confined rubber inward against the steel cord (``Δp_thermal > 0``).
    """
    c = coupling or RadialCoupling()
    dt = float(temperature_c - c.reference_temperature_c)
    if dt == 0.0:
        return 0.0
    kr_mat = annulus_radial_stiffness(radius, outer_radius, rubber_g, c)
    kr = combined_radial_stiffness(radius, outer_radius, steel_e, rubber_g, c)
    c_th_s = 1.0 if c.axial_state == "plane_stress" else (1.0 + c.nu_steel)
    c_th_m = 1.0 if c.axial_state == "plane_stress" else (1.0 + c.nu_rubber)
    if c.outer_boundary == "free":
        return float(kr * (c_th_s * c.alpha_steel - c_th_m * c.alpha_rubber) * dt)
    # Fixed outer boundary u_r(R) = 0: blocked thermal stress in rubber annulus
    denom = (1.0 - c.nu_rubber) if c.axial_state == "plane_stress" else (1.0 - 2.0 * c.nu_rubber)
    p_blocked = 2.0 * rubber_g * (1.0 + c.nu_rubber) * c.alpha_rubber * dt / denom
    return float(kr * (p_blocked / kr_mat + c_th_s * c.alpha_steel * dt))


def poisson_pressure_coefficient(
    radius: float,
    outer_radius: float,
    steel_e: float,
    rubber_g: float,
    axial_stiffness: float,
    coupling: RadialCoupling | None = None,
) -> float:
    """Poisson clamping reduction coefficient ``ω_p`` (MPa/N) in ``Δp = -ω_p N``."""
    if axial_stiffness <= 0.0:
        raise ValueError("axial_stiffness must be positive")
    c = coupling or RadialCoupling()
    kr = combined_radial_stiffness(radius, outer_radius, steel_e, rubber_g, c)
    return float(kr * c.nu_steel / axial_stiffness)


def radial_pressure_audit(
    *,
    radius: float,
    outer_radius: float,
    steel_e: float,
    rubber_g: float,
    axial_stiffness: float,
    temperature_c: float,
    pressure_mpa: float,
    axial_force_n: float,
    coupling: RadialCoupling | None = None,
) -> dict[str, float]:
    """Decompose effective interface normal pressure into prescribed, thermal, and Poisson terms."""
    c = coupling or RadialCoupling()
    kr = combined_radial_stiffness(radius, outer_radius, steel_e, rubber_g, c)
    dp_thermal = thermal_mismatch_pressure(
        radius, outer_radius, steel_e, rubber_g, temperature_c, c
    )
    omega_p = poisson_pressure_coefficient(
        radius, outer_radius, steel_e, rubber_g, axial_stiffness, c
    )
    dp_poisson = -omega_p * float(axial_force_n)
    effective = max(0.0, float(pressure_mpa) + dp_thermal + dp_poisson)
    return {
        "radial_stiffness_mpa": kr,
        "prescribed_pressure_mpa": float(pressure_mpa),
        "thermal_pressure_mpa": dp_thermal,
        "poisson_coeff_mpa_per_n": omega_p,
        "poisson_pressure_mpa": dp_poisson,
        "effective_pressure_mpa": effective,
    }
