"""Separate structural models for a tubeless radial tire cross-section and belt-edge delamination.

These models use their own governing equations and boundary conditions and are
NOT derived from the single-cord pull-out engine:

1. ``TubelessTireSection``: axisymmetric toroidal membrane equilibrium of a
   radial tubeless tire sidewall and belt package under inflation pressure
   and centrifugal load (Clark; Gent & Walter; Day & Gehman), plus a
   footprint-only contact area estimate from vertical load.
2. ``BeltEdgeDelamination``: crossed ±θ steel belt laminate bonded by inter-belt
   skim rubber under circumferential belt tension, solving the anti-symmetric
   interlaminar circumferential shear-lag field ``A_66 u'' = (2 G_s / h_s) u``
   with crown symmetry ``u(0) = 0`` and stress-free belt edge ``N_xy(W) = 0``
   (including bounded Coulomb stick-slip equilibrium on delaminated faces),
   plus exact Mode II/III delamination energy release rate ``G(a_d)``
   (Puppo & Evensen 1970; Pipes & Pagano 1970; Ebbott 1996).

Units: mm, N, MPa, N/mm (mJ/mm²), degrees, km/h, kN.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import numpy as np

from cord_debond.environment import (
    ENERGY_PER_C,
    HUMIDITY_RETENTION,
    REFERENCE_TEMPERATURE_C,
    STIFFNESS_PER_C,
    ServiceCondition,
)


@dataclass(frozen=True)
class TireSectionSpec:
    """Geometry and operating state for an axisymmetric tubeless radial tire cross-section.

    ``inflation_pressure_mpa`` and ``speed_kmh`` govern the axisymmetric sidewall
    and crown membrane equilibrium. ``vertical_load_kn`` is a footprint-only input
    used solely to estimate nominal contact-patch area and does not modify the
    axisymmetric free-crown membrane resultants ``N_φ`` and ``N_θ``.

    Default values represent a typical all-steel radial truck/bus tubeless tire
    (approx. 295/80R22.5).
    """

    rim_radius_mm: float = 285.75
    section_width_mm: float = 295.0
    aspect_ratio: float = 0.80
    belt_half_width_mm: float = 115.0
    crown_transverse_radius_mm: float = 340.0
    carcass_cord_density_per_mm: float = 0.55
    tread_belt_areal_mass_kg_m2: float = 28.0
    inflation_pressure_mpa: float = 0.85
    speed_kmh: float = 80.0
    vertical_load_kn: float = 30.0
    max_width_height_fraction: float = 0.52

    def __post_init__(self) -> None:
        for f in fields(self):
            val = getattr(self, f.name)
            if not math.isfinite(val):
                raise ValueError(f"{f.name} must be finite")
        if self.rim_radius_mm <= 0.0 or self.section_width_mm <= 0.0:
            raise ValueError("rim_radius_mm and section_width_mm must be positive")
        if not 0.25 <= self.aspect_ratio <= 1.1:
            raise ValueError("aspect_ratio must lie in [0.25, 1.1]")
        if not 0.0 < self.belt_half_width_mm < 0.5 * self.section_width_mm:
            raise ValueError("belt_half_width_mm must lie in (0, section_width_mm / 2)")
        if self.crown_transverse_radius_mm <= self.belt_half_width_mm:
            raise ValueError("crown_transverse_radius_mm must exceed belt_half_width_mm")
        if self.carcass_cord_density_per_mm <= 0.0 or self.tread_belt_areal_mass_kg_m2 <= 0.0:
            raise ValueError("carcass density and areal mass must be positive")
        if self.inflation_pressure_mpa <= 0.0 or self.speed_kmh < 0.0 or self.vertical_load_kn < 0.0:
            raise ValueError("inflation pressure must be positive; speed and vertical load non-negative")
        if not 0.30 <= self.max_width_height_fraction <= 0.70:
            raise ValueError("max_width_height_fraction must lie in [0.30, 0.70]")


class TubelessTireSection:
    """Axisymmetric radial tubeless tire cross-section equilibrium model.

    Solves the free-rolling axisymmetric membrane equilibrium under inflation
    pressure ``p_i`` and centrifugal pressure ``p_cf``. In the flexible radial
    sidewall (negligible hoop stiffness ``N_θ ≈ 0``), toroidal membrane
    equilibrium gives constant meridional force per radian ``r N_φ = C_φ`` and
    exact meridian tangent angle:

        sin ψ(r) = (r² - r_m²) / (r_s² - r_m²),    C_φ = (p_i / 2)(r_s² - r_m²).

    At the belt-reinforced crown (radius ``r_c``, transverse radius ``R_t``),
    outward inflation plus centrifugal pressure ``p_i + p_cf`` is balanced by
    belt hoop resultant ``N_θ / r_c`` and carcass transverse curvature
    ``N_φ(r_c) / R_t``. Radial equilibrium across a two-ply equal-tension belt
    also gives the crown inter-belt normal pressure ``p_12 = 0.5 (p_i - N_φ/R_t)``.
    ``vertical_load_kn`` is used strictly for nominal footprint-area estimation
    and does not alter the axisymmetric membrane equilibrium.
    """

    def __init__(self, spec: TireSectionSpec | None = None) -> None:
        self.spec = s = TireSectionSpec() if spec is None else spec
        self.section_height_mm = s.section_width_mm * s.aspect_ratio
        self.outer_radius_mm = s.rim_radius_mm + self.section_height_mm
        # Transverse drop of the crown arc from centerline (y=0) to belt edge (y=W_b)
        crown_drop = s.crown_transverse_radius_mm - math.sqrt(
            s.crown_transverse_radius_mm**2 - s.belt_half_width_mm**2
        )
        self.shoulder_radius_mm = self.outer_radius_mm - crown_drop
        self.max_width_radius_mm = s.rim_radius_mm + s.max_width_height_fraction * (
            self.shoulder_radius_mm - s.rim_radius_mm
        )
        if not (s.rim_radius_mm < self.max_width_radius_mm < self.shoulder_radius_mm):
            raise ValueError("invalid tire cross-section radial ordering")

        # C1 tangent continuity between crown arc and sidewall at shoulder y = W_b:
        # crown slope dr/dy = -y / sqrt(R_t^2 - y^2) = -cot(psi_s) => sin(psi_s) = sqrt(1 - (W_b / R_t)^2)
        self.shoulder_sin_psi = math.sqrt(1.0 - (s.belt_half_width_mm / s.crown_transverse_radius_mm) ** 2)
        # Sidewall equilibrium constant C_phi = r * N_phi (N/rad)
        self.meridional_constant_n_per_rad = (
            0.5
            * s.inflation_pressure_mpa
            * (self.shoulder_radius_mm**2 - self.max_width_radius_mm**2)
            / self.shoulder_sin_psi
        )
        # Ensure bead equilibrium stays geometrically realizable (|sin psi(r_b)| < 1)
        self.bead_sin_psi = (
            self.shoulder_sin_psi
            * (s.rim_radius_mm**2 - self.max_width_radius_mm**2)
            / (self.shoulder_radius_mm**2 - self.max_width_radius_mm**2)
        )
        if abs(self.bead_sin_psi) >= 0.995:
            raise ValueError("sidewall equilibrium contour cannot close at this rim/height ratio")

        self.carcass_n_phi_crown_n_per_mm = self.meridional_constant_n_per_rad / self.outer_radius_mm
        self.carcass_n_phi_equator_n_per_mm = (
            self.meridional_constant_n_per_rad / self.max_width_radius_mm
        )
        self.carcass_n_phi_bead_n_per_mm = self.meridional_constant_n_per_rad / s.rim_radius_mm
        # Total cords around crown circumference = 2 π r_c n_c; tension per cord = 2 π C_phi / N_total
        self.carcass_cord_tension_n = (
            self.meridional_constant_n_per_rad / (self.outer_radius_mm * s.carcass_cord_density_per_mm)
        )

        # Centrifugal pressure at crown: rho_A * v^2 / r_c (Pa -> MPa)
        speed_ms = s.speed_kmh / 3.6
        r_c_m = self.outer_radius_mm * 1.0e-3
        self.centrifugal_pressure_mpa = (s.tread_belt_areal_mass_kg_m2 * speed_ms**2 / r_c_m) * 1.0e-6

        # Crown hoop equilibrium: N_theta / r_c + N_phi(r_c) / R_t = p_i + p_cf
        net_inflation_on_belt = (
            s.inflation_pressure_mpa - self.carcass_n_phi_crown_n_per_mm / s.crown_transverse_radius_mm
        )
        self.belt_hoop_resultant_n_per_mm = self.outer_radius_mm * (
            net_inflation_on_belt + self.centrifugal_pressure_mpa
        )
        if self.belt_hoop_resultant_n_per_mm <= 0.0:
            raise ValueError("crown membrane equilibrium yields non-positive belt hoop tension")
        # Inter-belt radial equilibrium pressure between two equal-tension plies at the crown
        self.crown_interbelt_pressure_mpa = max(0.0, 0.5 * net_inflation_on_belt)

        # Footprint-only estimate (does not enter axisymmetric membrane equilibrium above):
        # mean footprint pressure ≈ 1.10 p_i when loaded, nominal area A ≈ F_z / p_fp.
        self.footprint_contact_pressure_mpa = (
            1.10 * s.inflation_pressure_mpa if s.vertical_load_kn > 0.0 else 0.0
        )
        self.footprint_area_mm2 = (
            (1000.0 * s.vertical_load_kn) / self.footprint_contact_pressure_mpa
            if self.footprint_contact_pressure_mpa > 0.0
            else 0.0
        )

    def profile(self, n_sidewall: int = 41, n_crown: int = 21) -> dict[str, np.ndarray]:
        """Compute half-section contour ``(y_mm, r_mm)`` and membrane resultants.

        Returns crown arc ``y ∈ [0, W_b]`` plus sidewall equilibrium contour
        integrated from shoulder ``r_s`` through equator ``r_m`` down to bead ``r_b``.
        """
        s = self.spec
        y_crown = np.linspace(0.0, s.belt_half_width_mm, n_crown)
        r_crown = self.outer_radius_mm - (
            s.crown_transverse_radius_mm - np.sqrt(s.crown_transverse_radius_mm**2 - y_crown**2)
        )
        # Sidewall integration parameterized smoothly by angle psi from psi_s down to psi_bead
        psi_shoulder = math.asin(self.shoulder_sin_psi)
        psi_bead = math.asin(self.bead_sin_psi)
        psi = np.linspace(psi_shoulder, psi_bead, n_sidewall)
        span_r2 = (self.shoulder_radius_mm**2 - self.max_width_radius_mm**2) / self.shoulder_sin_psi
        r_sw = np.sqrt(self.max_width_radius_mm**2 + span_r2 * np.sin(psi))
        # dy/dpsi = (-tan(psi)) * (span_r2 * cos(psi) / (2 r)) = -span_r2 * sin(psi) / (2 r)
        dy_dpsi = -0.5 * span_r2 * np.sin(psi) / r_sw
        # Cumulative trapezoidal integration from shoulder (y = W_b)
        y_sw = np.empty_like(psi)
        y_sw[0] = s.belt_half_width_mm
        if n_sidewall > 1:
            y_sw[1:] = s.belt_half_width_mm + np.cumsum(
                0.5 * (dy_dpsi[:-1] + dy_dpsi[1:]) * np.diff(psi)
            )
        n_phi_sw = self.meridional_constant_n_per_rad / r_sw
        # Verify equilibrium residual: r * N_phi * sin(psi) - 0.5 * p_i * (r^2 - r_m^2) == 0
        eq_residual = (
            r_sw * n_phi_sw * np.sin(psi)
            - 0.5 * s.inflation_pressure_mpa * (r_sw**2 - self.max_width_radius_mm**2)
        )
        return {
            "crown_y_mm": y_crown,
            "crown_r_mm": r_crown,
            "sidewall_y_mm": y_sw,
            "sidewall_r_mm": r_sw,
            "sidewall_psi_rad": psi,
            "sidewall_n_phi_n_per_mm": n_phi_sw,
            "equilibrium_residual_n": eq_residual,
        }

    def summary(self) -> dict[str, float]:
        prof = self.profile()
        return {
            "outer_radius_mm": float(self.outer_radius_mm),
            "shoulder_radius_mm": float(self.shoulder_radius_mm),
            "max_width_radius_mm": float(self.max_width_radius_mm),
            "computed_half_width_mm": float(np.max(prof["sidewall_y_mm"])),
            "bead_half_width_mm": float(prof["sidewall_y_mm"][-1]),
            "inflation_pressure_mpa": float(self.spec.inflation_pressure_mpa),
            "centrifugal_pressure_mpa": float(self.centrifugal_pressure_mpa),
            "carcass_cord_tension_n": float(self.carcass_cord_tension_n),
            "carcass_n_phi_crown_n_per_mm": float(self.carcass_n_phi_crown_n_per_mm),
            "carcass_n_phi_bead_n_per_mm": float(self.carcass_n_phi_bead_n_per_mm),
            "belt_hoop_resultant_n_per_mm": float(self.belt_hoop_resultant_n_per_mm),
            "crown_interbelt_pressure_mpa": float(self.crown_interbelt_pressure_mpa),
            "footprint_contact_pressure_mpa": float(self.footprint_contact_pressure_mpa),
            "footprint_area_mm2": float(self.footprint_area_mm2),
            "max_equilibrium_residual_n": float(np.max(np.abs(prof["equilibrium_residual_n"]))),
        }


@dataclass(frozen=True)
class BeltPackageSpec:
    """Crossed ±θ steel belt laminate and inter-belt skim rubber properties.

    Default values represent a two-ply crossed steel belt package in a radial truck tire.
    """

    belt_half_width_mm: float = 115.0
    cord_angle_deg: float = 20.0
    ply_thickness_mm: float = 1.6
    e1_mpa: float = 32_000.0  # homogenized ply modulus along cord direction (steel+rubber)
    e2_mpa: float = 12.0  # transverse ply modulus (rubber dominated)
    g12_mpa: float = 4.5  # in-plane ply shear modulus
    nu12: float = 0.42  # major Poisson ratio
    skim_thickness_mm: float = 0.8  # inter-belt skim rubber thickness h_s
    skim_shear_mpa: float = 2.5  # reference skim rubber shear modulus G_s at 25 °C dry
    interlaminar_toughness_n_per_mm: float = 3.5  # Mode II/III skim delamination toughness G_c
    friction_mu: float = 0.30  # optional Coulomb friction on delaminated inter-belt faces

    def __post_init__(self) -> None:
        for f in fields(self):
            val = getattr(self, f.name)
            if not math.isfinite(val):
                raise ValueError(f"{f.name} must be finite")
        if self.belt_half_width_mm <= 0.0 or self.ply_thickness_mm <= 0.0 or self.skim_thickness_mm <= 0.0:
            raise ValueError("geometric dimensions must be positive")
        if not 1.0 <= self.cord_angle_deg <= 89.0:
            raise ValueError("cord_angle_deg must lie in [1, 89]")
        if (
            self.e1_mpa <= 0.0
            or self.e2_mpa <= 0.0
            or self.g12_mpa <= 0.0
            or self.skim_shear_mpa <= 0.0
            or self.interlaminar_toughness_n_per_mm <= 0.0
        ):
            raise ValueError("moduli and toughness must be positive")
        nu21 = self.nu12 * self.e2_mpa / self.e1_mpa
        if self.nu12 < 0.0 or self.nu12 * nu21 >= 1.0:
            raise ValueError("orthotropic lamina stiffness is not positive definite")
        if self.friction_mu < 0.0:
            raise ValueError("friction_mu must be non-negative")


class BeltEdgeDelamination:
    """Interlaminar circumferential shear-lag and delamination model for a crossed ±θ belt edge.

    Governing ODE on the intact half-width ``y ∈ [0, W - a_d]`` for anti-symmetric
    circumferential ply slip ``u_1 = +u(y), u_2 = -u(y)``:

        A_66 u''(y) - (2 G_s / h_s) u(y) = 0,
        u(0) = 0,    N_xy^(1)(W) = A_16 ε_x + A_66 u'(W) = 0.

    On the delaminated edge zone ``y ∈ (W - a_d, W]``, the two plies scissor
    freely subject to optional Coulomb contact friction ``τ_f = μ p_n``.
    """

    def __init__(
        self,
        spec: BeltPackageSpec | None = None,
        condition: ServiceCondition | None = None,
    ) -> None:
        self.spec = s = BeltPackageSpec() if spec is None else spec
        self.condition = cond = ServiceCondition() if condition is None else condition
        dt = cond.temperature_c - REFERENCE_TEMPERATURE_C
        wet = 1.0 - (1.0 - HUMIDITY_RETENTION) * cond.relative_humidity
        shear_factor = wet * math.exp(-STIFFNESS_PER_C * dt)
        energy_factor = wet * math.exp(-ENERGY_PER_C * dt)

        self.W = s.belt_half_width_mm
        self.h_s = s.skim_thickness_mm
        self.G_s = s.skim_shear_mpa * shear_factor
        self.G_c = s.interlaminar_toughness_n_per_mm * energy_factor
        self.tau_f = s.friction_mu * cond.pressure_mpa

        # Classical lamination theory transformed stiffness of one +theta ply
        theta = math.radians(s.cord_angle_deg)
        c, sn = math.cos(theta), math.sin(theta)
        e2_t = s.e2_mpa * shear_factor
        g12_t = s.g12_mpa * shear_factor
        nu21 = s.nu12 * e2_t / s.e1_mpa
        denom = 1.0 - s.nu12 * nu21
        q11 = s.e1_mpa / denom
        q22 = e2_t / denom
        q12 = s.nu12 * e2_t / denom
        q66 = g12_t

        qbar11 = (
            q11 * c**4 + 2.0 * (q12 + 2.0 * q66) * sn**2 * c**2 + q22 * sn**4
        )
        qbar66 = (
            (q11 + q22 - 2.0 * q12 - 2.0 * q66) * sn**2 * c**2 + q66 * (sn**4 + c**4)
        )
        qbar16 = (
            (q11 - q12 - 2.0 * q66) * sn * c**3 + (q12 - q22 + 2.0 * q66) * sn**3 * c
        )
        self.A11 = s.ply_thickness_mm * qbar11
        self.A66 = s.ply_thickness_mm * qbar66
        self.A16 = s.ply_thickness_mm * qbar16
        self.alpha = math.sqrt(2.0 * self.G_s / (self.h_s * self.A66))
        self.decay_length_mm = 1.0 / self.alpha

    def effective_hoop_stiffness(self, delamination_mm: float = 0.0) -> float:
        """Mean circumferential membrane stiffness ``N_x_avg / ε_x`` (N/mm) at crack length ``a_d``."""
        if not 0.0 <= delamination_mm <= self.W:
            raise ValueError("delamination_mm must lie in [0, belt_half_width_mm]")
        bonded = self.W - delamination_mm
        # For frictionless crack, exact laminate stiffness reduction from edge scissoring
        scissored = (delamination_mm + math.tanh(self.alpha * bonded) / self.alpha) / self.W
        return float(2.0 * (self.A11 - (self.A16**2 / self.A66) * scissored))

    def hoop_resultant_from_strain(
        self, strain_x: float, delamination_mm: float = 0.0
    ) -> float:
        """Mean circumferential belt resultant ``N_θ = (2/W) ∫_0^W (A_11 ε_x + A_16 u') dy`` (N/mm)."""
        if not 0.0 <= delamination_mm <= self.W:
            raise ValueError("delamination_mm must lie in [0, belt_half_width_mm]")
        bonded = self.W - delamination_mm
        raw = abs(self.A16 * strain_x)
        r = abs(self.A16)
        sgn_eps = 1.0 if strain_x >= 0.0 else -1.0
        if self.tau_f > 0.0 and delamination_mm > 0.0 and raw <= self.tau_f * delamination_mm:
            u_w_mag = (raw**2) / (2.0 * self.tau_f * self.A66)
        else:
            s_eff = max(0.0, raw - self.tau_f * delamination_mm)
            u_w_mag = (
                (s_eff / self.alpha) * math.tanh(self.alpha * bonded)
                + raw * delamination_mm
                - 0.5 * self.tau_f * delamination_mm**2
            ) / self.A66
        return float(sgn_eps * (2.0 * self.A11 * abs(strain_x) - (2.0 * r / self.W) * u_w_mag))

    def strain_from_hoop_resultant(
        self, hoop_resultant_n_per_mm: float, delamination_mm: float = 0.0
    ) -> float:
        """Circumferential belt strain ``ε_x`` produced by belt hoop resultant ``N_θ`` (N/mm)."""
        if hoop_resultant_n_per_mm < 0.0:
            raise ValueError("hoop_resultant_n_per_mm must be non-negative")
        if not 0.0 <= delamination_mm <= self.W:
            raise ValueError("delamination_mm must lie in [0, belt_half_width_mm]")
        r = abs(self.A16)
        if hoop_resultant_n_per_mm == 0.0:
            return 0.0
        if self.tau_f <= 0.0 or delamination_mm <= 0.0 or r <= 1.0e-15:
            return float(hoop_resultant_n_per_mm / self.effective_hoop_stiffness(delamination_mm))
        # Threshold hoop resultant where edge slip reaches the crack tip (|A16| eps = tau_f * a_d)
        eps_slip = (self.tau_f * delamination_mm) / r
        n_slip = self.hoop_resultant_from_strain(eps_slip, delamination_mm)
        if hoop_resultant_n_per_mm <= n_slip:
            # Partial stick-slip regime: N_theta = 2 A11 eps - q eps^2
            q = (r**3) / (self.W * self.tau_f * self.A66)
            disc = max(0.0, self.A11**2 - q * hoop_resultant_n_per_mm)
            return float(hoop_resultant_n_per_mm / (self.A11 + math.sqrt(disc)))
        # Full delaminated-zone slip regime: linear in eps_x with friction offset
        bonded = self.W - delamination_mm
        offset = (
            (2.0 * r * self.tau_f * delamination_mm)
            / (self.W * self.A66)
            * (math.tanh(self.alpha * bonded) / self.alpha + 0.5 * delamination_mm)
        )
        return float((hoop_resultant_n_per_mm - offset) / self.effective_hoop_stiffness(delamination_mm))

    def fields(
        self,
        strain_x: float,
        delamination_mm: float = 0.0,
        y: np.ndarray | None = None,
    ) -> dict[str, np.ndarray | float]:
        """Exact closed-form ply slip ``u(y)``, in-plane shear ``N_xy(y)``, and skim shear ``τ_xz(y)``."""
        if not 0.0 <= delamination_mm < self.W:
            raise ValueError("delamination_mm must lie in [0, belt_half_width_mm)")
        pos = np.linspace(0.0, self.W, 121) if y is None else np.asarray(y, dtype=float)
        if np.any(pos < 0.0) or np.any(pos > self.W):
            raise ValueError("y coordinates must lie in [0, belt_half_width_mm]")
        bonded = self.W - delamination_mm
        raw_drive = self.A16 * strain_x
        sign = 1.0 if raw_drive >= 0.0 else -1.0
        s_eff = max(0.0, abs(raw_drive) - self.tau_f * delamination_mm)

        # Overflow-safe sinh(alpha * y) / cosh(alpha * bonded) and cosh(alpha * y) / cosh(alpha * bonded)
        y_b = np.minimum(pos, bonded)
        exp_diff = np.exp(self.alpha * (y_b - bonded))
        denom = 1.0 + math.exp(-2.0 * self.alpha * bonded)
        sinh_over_cosh = exp_diff * (1.0 - np.exp(-2.0 * self.alpha * y_b)) / denom
        cosh_over_cosh = exp_diff * (1.0 + np.exp(-2.0 * self.alpha * y_b)) / denom

        u_bonded = -sign * (s_eff / (self.alpha * self.A66)) * sinh_over_cosh
        up_bonded = -sign * (s_eff / self.A66) * cosh_over_cosh
        tau_bonded = (2.0 * self.G_s / self.h_s) * u_bonded
        nxy_bonded = raw_drive + self.A66 * up_bonded

        # Delaminated edge zone (bonded, W] satisfying dN_xy/dy = tau_xz, |tau_xz| <= tau_f,
        # continuity of u and N_xy at y = bonded, and stress-free belt edge N_xy(W) = 0.
        if abs(raw_drive) <= self.tau_f * delamination_mm and delamination_mm > 0.0 and self.tau_f > 0.0:
            # Friction shields the crack tip (s_eff = 0, u = 0, N_xy = raw_drive, tau_xz = 0
            # on [0, y_stick]) while a free-edge slip band (y_stick, W] of length
            # L_slip = |raw_drive| / tau_f <= a_d slides at |tau_xz| = tau_f to bring N_xy(W) = 0.
            l_slip = abs(raw_drive) / self.tau_f
            y_stick = self.W - l_slip
            in_slip = pos > y_stick
            s_slip = np.maximum(pos - y_stick, 0.0)
            u_delam = np.where(in_slip, -sign * (self.tau_f * s_slip**2) / (2.0 * self.A66), 0.0)
            nxy_delam = np.where(in_slip, sign * self.tau_f * (self.W - pos), raw_drive)
            tau_delam = np.where(in_slip, -sign * self.tau_f, 0.0)
        else:
            y_stick = bonded
            u_tip = -sign * (s_eff / (self.alpha * self.A66)) * math.tanh(self.alpha * bonded)
            dx = np.maximum(pos - bonded, 0.0)
            u_delam = u_tip + (
                sign * self.tau_f * (delamination_mm * dx - 0.5 * dx**2) - raw_drive * dx
            ) / self.A66
            nxy_delam = sign * self.tau_f * (self.W - pos)
            tau_delam = np.full_like(pos, -sign * self.tau_f)

        in_bond = pos <= bonded
        u = np.where(in_bond, u_bonded, u_delam)
        n_xy = np.where(in_bond, nxy_bonded, nxy_delam)
        tau_xz = np.where(in_bond, tau_bonded, tau_delam)
        gamma_xz = 2.0 * u / self.h_s

        tau_tip = float(self.alpha * s_eff * math.tanh(self.alpha * bonded))
        g_tip = float((s_eff**2 / self.A66) * math.tanh(self.alpha * bonded) ** 2)
        return {
            "y_mm": pos,
            "ply_slip_mm": u,
            "interlaminar_shear_strain": gamma_xz,
            "interlaminar_shear_mpa": tau_xz,
            "inplane_shear_n_per_mm": n_xy,
            "bonded_width_mm": float(bonded),
            "stick_position_mm": float(y_stick),
            "interlaminar_friction_mpa": float(self.tau_f),
            "peak_interlaminar_shear_mpa": tau_tip,
            "energy_release_rate_n_per_mm": g_tip,
        }

    def potential_energy(self, strain_x: float, delamination_mm: float = 0.0) -> float:
        """Exact elastic potential energy per unit circumferential length on half-width ``[0, W]`` (N).

        Valid for frictionless delamination (``tau_f == 0``), where ``G(a_d) = -dΠ/da_d``.
        """
        if self.tau_f > 0.0:
            raise ValueError("conservative potential energy applies to frictionless delamination")
        bonded = self.W - delamination_mm
        return float(
            self.A11 * strain_x**2 * self.W
            - ((self.A16 * strain_x) ** 2 / self.A66)
            * (delamination_mm + math.tanh(self.alpha * bonded) / self.alpha)
        )

    def energy_release_rate(self, strain_x: float, delamination_mm: float = 0.0) -> float:
        """Crack-tip circumferential shear energy release rate ``G(a_d)`` (N/mm = mJ/mm²)."""
        bonded = self.W - delamination_mm
        if bonded <= 0.0:
            return 0.0
        s_eff = max(0.0, abs(self.A16 * strain_x) - self.tau_f * delamination_mm)
        return float((s_eff**2 / self.A66) * math.tanh(self.alpha * bonded) ** 2)

    def critical_strain(self, delamination_mm: float = 0.0) -> float:
        """Minimum circumferential strain ``ε_x`` for ``G(a_d) == G_c``."""
        bonded = self.W - delamination_mm
        th = math.tanh(self.alpha * bonded)
        if th <= 1.0e-12 or abs(self.A16) <= 1.0e-12:
            raise ValueError("cannot propagate delamination with zero bonded width or zero coupling")
        s_crit = math.sqrt(self.A66 * self.G_c) / th
        return float((s_crit + self.tau_f * delamination_mm) / abs(self.A16))

    def delamination_curve(
        self,
        hoop_resultant_n_per_mm: float,
        n_points: int = 41,
    ) -> dict[str, np.ndarray | float]:
        """Sweep edge delamination length ``a_d ∈ [0, 0.85 W]`` at fixed belt hoop resultant ``N_θ``."""
        cracks = np.linspace(0.0, 0.85 * self.W, n_points)
        strains = np.empty(n_points)
        g_vals = np.empty(n_points)
        peak_tau = np.empty(n_points)
        stiffness = np.empty(n_points)
        for i, a_d in enumerate(cracks):
            eps_x = self.strain_from_hoop_resultant(hoop_resultant_n_per_mm, float(a_d))
            k_eff = hoop_resultant_n_per_mm / eps_x if eps_x > 0.0 else self.effective_hoop_stiffness(float(a_d))
            f = self.fields(eps_x, float(a_d), np.array([self.W - float(a_d)]))
            stiffness[i] = k_eff
            strains[i] = eps_x
            g_vals[i] = float(f["energy_release_rate_n_per_mm"])
            peak_tau[i] = float(f["peak_interlaminar_shear_mpa"])
        eps_crit_0 = self.critical_strain(0.0)
        n_crit_0 = eps_crit_0 * self.effective_hoop_stiffness(0.0)
        return {
            "delamination_mm": cracks,
            "hoop_strain": strains,
            "energy_release_rate_n_per_mm": g_vals,
            "peak_interlaminar_shear_mpa": peak_tau,
            "effective_hoop_stiffness_n_per_mm": stiffness,
            "toughness_n_per_mm": float(self.G_c),
            "critical_strain_onset": float(eps_crit_0),
            "critical_hoop_resultant_n_per_mm": float(n_crit_0),
            "safety_factor_onset": float(self.G_c / max(float(g_vals[0]), 1.0e-15)),
        }


def analyze_tire_structure(
    section_spec: TireSectionSpec | None = None,
    belt_spec: BeltPackageSpec | None = None,
    condition: ServiceCondition | None = None,
    delamination_mm: float = 0.0,
) -> dict:
    """Coupled structural workflow: tubeless cross-section equilibrium -> belt-edge delamination.

    When ``condition`` is omitted, interlaminar normal pressure defaults to the
    section's crown inter-belt equilibrium pressure ``crown_interbelt_pressure_mpa``.
    """
    section = TubelessTireSection(section_spec)
    belt_s = belt_spec
    if belt_s is None:
        belt_s = BeltPackageSpec(belt_half_width_mm=section.spec.belt_half_width_mm)
    cond = (
        ServiceCondition(pressure_mpa=section.crown_interbelt_pressure_mpa)
        if condition is None
        else condition
    )
    belt = BeltEdgeDelamination(belt_s, cond)
    hoop_n = section.belt_hoop_resultant_n_per_mm
    eps_x = belt.strain_from_hoop_resultant(hoop_n, delamination_mm)
    prof = section.profile()
    edge_fields = belt.fields(eps_x, delamination_mm)
    curve = belt.delamination_curve(hoop_n)
    return {
        "section": {
            "summary": section.summary(),
            "crown_y_mm": prof["crown_y_mm"].round(4).tolist(),
            "crown_r_mm": prof["crown_r_mm"].round(4).tolist(),
            "sidewall_y_mm": prof["sidewall_y_mm"].round(4).tolist(),
            "sidewall_r_mm": prof["sidewall_r_mm"].round(4).tolist(),
            "sidewall_n_phi_n_per_mm": prof["sidewall_n_phi_n_per_mm"].round(4).tolist(),
        },
        "belt_edge": {
            "A11_n_per_mm": float(belt.A11),
            "A66_n_per_mm": float(belt.A66),
            "A16_n_per_mm": float(belt.A16),
            "decay_length_mm": float(belt.decay_length_mm),
            "skim_shear_mpa": float(belt.G_s),
            "toughness_n_per_mm": float(belt.G_c),
            "interlaminar_pressure_mpa": float(belt.condition.pressure_mpa),
            "interlaminar_friction_mpa": float(belt.tau_f),
            "stick_position_mm": float(edge_fields["stick_position_mm"]),
            "hoop_strain": float(eps_x),
            "delamination_mm": float(delamination_mm),
            "peak_interlaminar_shear_mpa": float(edge_fields["peak_interlaminar_shear_mpa"]),
            "energy_release_rate_n_per_mm": float(edge_fields["energy_release_rate_n_per_mm"]),
            "critical_strain_onset": float(curve["critical_strain_onset"]),
            "critical_hoop_resultant_n_per_mm": float(curve["critical_hoop_resultant_n_per_mm"]),
            "safety_factor_onset": float(curve["safety_factor_onset"]),
            "y_mm": edge_fields["y_mm"].round(4).tolist(),
            "ply_slip_mm": edge_fields["ply_slip_mm"].round(6).tolist(),
            "interlaminar_shear_mpa": edge_fields["interlaminar_shear_mpa"].round(5).tolist(),
            "inplane_shear_n_per_mm": edge_fields["inplane_shear_n_per_mm"].round(4).tolist(),
            "curve_delamination_mm": curve["delamination_mm"].round(4).tolist(),
            "curve_g_n_per_mm": curve["energy_release_rate_n_per_mm"].round(6).tolist(),
            "curve_peak_tau_mpa": curve["peak_interlaminar_shear_mpa"].round(5).tolist(),
        },
    }
