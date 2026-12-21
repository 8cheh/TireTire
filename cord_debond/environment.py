"""Temperature, interface pressure, and humidity for one cord-rubber bond.

The reference state is 25 °C, dry, and zero interface pressure, matching the
baseline pull-out. Coefficients are illustrative sensitivities, not a fit to
one compound.

Temperature softens the rubber shear modulus, the cohesive strength, and the
fracture energy, and it trims the steel modulus slightly. The rubber annulus
is gripped at ``MATRIX_OUTER_RADIUS_MM`` and its shear compliance follows Chen
and Yan (Mechanics of Materials, 2015). Interface pressure sets the Coulomb
stress ``μ p``. Following Alfano and Sacco, that friction acts only on the
damaged fraction of the interface, and through the rubber compliance it moves
the cord-displacement limit past onset. Relative humidity scales the cohesive
strength, fracture energy, interface stiffness, and rubber shear modulus
together; it does not change the friction coefficient.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from cord_debond.cohesive import BilinearShearCohesive
from cord_debond.pullout import CordPullout, matrix_compliance
from cord_debond.radial import (
    RadialCoupling,
    poisson_pressure_coefficient,
    radial_pressure_audit,
    thermal_mismatch_pressure,
)

REFERENCE_TEMPERATURE_C = 25.0
REFERENCE_STIFFNESS = 8_000.0
REFERENCE_PEAK = 12.0
REFERENCE_FRACTURE_ENERGY = 0.5
REFERENCE_CORD_MODULUS = 200_000.0
CORD_RADIUS = 0.3
EMBEDDED_LENGTH = 80.0

STRENGTH_PER_C = 0.012
ENERGY_PER_C = 0.008
STIFFNESS_PER_C = 0.010
CORD_MODULUS_PER_C = 4.0e-4
FRICTION_COEFFICIENT = 0.3
HUMIDITY_RETENTION = 0.65
REFERENCE_RUBBER_SHEAR = 2.0
MATRIX_OUTER_RADIUS_MM = 1.0


@dataclass(frozen=True)
class CompoundParameters:
    """Rubber-interface parameter set, explicitly tagged as illustrative or calibrated."""

    name: str = "illustrative"
    calibrated: bool = False
    source: str = "illustrative reference sensitivities (not calibrated to a specific compound)"
    reference_temperature_c: float = REFERENCE_TEMPERATURE_C
    rubber_shear_mpa: float = REFERENCE_RUBBER_SHEAR
    stiffness_mpa_per_mm: float = REFERENCE_STIFFNESS
    peak_traction_mpa: float = REFERENCE_PEAK
    fracture_energy_n_per_mm: float = REFERENCE_FRACTURE_ENERGY
    friction_coefficient: float = FRICTION_COEFFICIENT
    strength_per_c: float = STRENGTH_PER_C
    energy_per_c: float = ENERGY_PER_C
    stiffness_per_c: float = STIFFNESS_PER_C
    humidity_retention: float = HUMIDITY_RETENTION

    def __post_init__(self) -> None:
        if (
            self.rubber_shear_mpa <= 0.0
            or self.stiffness_mpa_per_mm <= 0.0
            or self.peak_traction_mpa <= 0.0
            or self.fracture_energy_n_per_mm <= 0.0
        ):
            raise ValueError("compound stiffness, strength, energy, and shear modulus must be positive")
        if self.friction_coefficient < 0.0:
            raise ValueError("friction_coefficient must be non-negative")
        if not 0.0 < self.humidity_retention <= 1.0:
            raise ValueError("humidity_retention must lie in (0, 1]")


ILLUSTRATIVE_COMPOUND = CompoundParameters()


@dataclass(frozen=True)
class ServiceCondition:
    """Operating state applied to the cord-rubber interface.

    ``pressure_mpa`` is the normal pressure on the cord surface, not the
    cavity inflation by itself. ``relative_humidity`` is from 0 (dry) to 1.
    """

    temperature_c: float = REFERENCE_TEMPERATURE_C
    pressure_mpa: float = 0.0
    relative_humidity: float = 0.0

    def __post_init__(self) -> None:
        if self.pressure_mpa < 0.0:
            raise ValueError("pressure must be non-negative")
        if not 0.0 <= self.relative_humidity <= 1.0:
            raise ValueError("relative humidity must be between 0 and 1")


def cord_modulus(
    condition: ServiceCondition,
    reference_temperature_c: float = REFERENCE_TEMPERATURE_C,
) -> float:
    """Steel modulus in MPa after a linear thermal reduction."""
    factor = 1.0 - CORD_MODULUS_PER_C * (condition.temperature_c - reference_temperature_c)
    return REFERENCE_CORD_MODULUS * max(0.5, factor)


def rubber_shear_modulus(
    condition: ServiceCondition,
    compound: CompoundParameters | None = None,
) -> float:
    """Rubber shear modulus, softened by heat and humidity."""
    comp = ILLUSTRATIVE_COMPOUND if compound is None else compound
    delta_t = condition.temperature_c - comp.reference_temperature_c
    return comp.rubber_shear_mpa * math.exp(-comp.stiffness_per_c * delta_t) * _humidity_factor(
        condition, comp
    )


def effective_interface_pressure(
    condition: ServiceCondition,
    *,
    radial: RadialCoupling | None = None,
    compound: CompoundParameters | None = None,
    axial_force_n: float = 0.0,
    radius_mm: float = CORD_RADIUS,
    outer_radius_mm: float = MATRIX_OUTER_RADIUS_MM,
) -> dict[str, float]:
    """Evaluate prescribed, thermal-mismatch, Poisson-contraction, and net normal pressures."""
    comp = ILLUSTRATIVE_COMPOUND if compound is None else compound
    if radial is None:
        return {
            "radial_stiffness_mpa": 0.0,
            "prescribed_pressure_mpa": float(condition.pressure_mpa),
            "thermal_pressure_mpa": 0.0,
            "poisson_coeff_mpa_per_n": 0.0,
            "poisson_pressure_mpa": 0.0,
            "effective_pressure_mpa": float(condition.pressure_mpa),
        }
    steel_e = cord_modulus(condition, comp.reference_temperature_c)
    shear = rubber_shear_modulus(condition, comp)
    ea = steel_e * math.pi * radius_mm**2
    return radial_pressure_audit(
        radius=radius_mm,
        outer_radius=outer_radius_mm,
        steel_e=steel_e,
        rubber_g=shear,
        axial_stiffness=ea,
        temperature_c=condition.temperature_c,
        pressure_mpa=condition.pressure_mpa,
        axial_force_n=axial_force_n,
        coupling=radial,
    )


def interface_at(
    condition: ServiceCondition,
    *,
    compound: CompoundParameters | None = None,
    radial: RadialCoupling | None = None,
    axial_force_n: float = 0.0,
) -> BilinearShearCohesive:
    """Cohesive law at one temperature, pressure, and humidity."""
    comp = ILLUSTRATIVE_COMPOUND if compound is None else compound
    delta_t = condition.temperature_c - comp.reference_temperature_c
    humidity = _humidity_factor(condition, comp)
    pressure = effective_interface_pressure(
        condition, radial=radial, compound=comp, axial_force_n=axial_force_n
    )["effective_pressure_mpa"]
    return BilinearShearCohesive(
        stiffness=comp.stiffness_mpa_per_mm * math.exp(-comp.stiffness_per_c * delta_t) * humidity,
        peak_traction=comp.peak_traction_mpa * math.exp(-comp.strength_per_c * delta_t) * humidity,
        fracture_energy=comp.fracture_energy_n_per_mm
        * math.exp(-comp.energy_per_c * delta_t)
        * humidity,
        residual_traction=comp.friction_coefficient * pressure,
    )


def make_pullout(
    condition: ServiceCondition | None = None,
    n_nodes: int = 401,
    *,
    compound: CompoundParameters | None = None,
    radial: RadialCoupling | None = None,
) -> CordPullout:
    """Baseline cord geometry with the interface evaluated at ``condition``."""
    state = ServiceCondition() if condition is None else condition
    comp = ILLUSTRATIVE_COMPOUND if compound is None else compound
    modulus = cord_modulus(state, comp.reference_temperature_c)
    shear = rubber_shear_modulus(state, comp)
    ea = modulus * math.pi * CORD_RADIUS**2
    cohesive = interface_at(state, compound=comp, radial=radial)
    omega_p = (
        poisson_pressure_coefficient(
            CORD_RADIUS, MATRIX_OUTER_RADIUS_MM, modulus, shear, ea, radial
        )
        if radial is not None
        else 0.0
    )
    return CordPullout(
        length=EMBEDDED_LENGTH,
        radius=CORD_RADIUS,
        axial_stiffness=ea,
        cohesive=cohesive,
        n_nodes=n_nodes,
        matrix_compliance=matrix_compliance(CORD_RADIUS, MATRIX_OUTER_RADIUS_MM, shear),
        poisson_friction_decay=2.0 * math.pi * CORD_RADIUS * comp.friction_coefficient * omega_p
        if cohesive.residual_traction > 0.0
        else 0.0,
    )


def calibrate_compound(
    *,
    name: str,
    source: str,
    radius_mm: float = CORD_RADIUS,
    outer_radius_mm: float = MATRIX_OUTER_RADIUS_MM,
    steel_e_mpa: float = REFERENCE_CORD_MODULUS,
    fill: float = 1.0,
    rubber_shear_mpa: float = REFERENCE_RUBBER_SHEAR,
    stiffness_mpa_per_mm: float = REFERENCE_STIFFNESS,
    peak_traction_mpa: float = REFERENCE_PEAK,
    reference_temperature_c: float = REFERENCE_TEMPERATURE_C,
    strength_per_c: float = STRENGTH_PER_C,
    stiffness_per_c: float = STIFFNESS_PER_C,
    peak_forces_by_length: Sequence[tuple[float, float]] = (),
    sliding_forces_by_pressure: Sequence[tuple[float, float, float]] = (),
    temperature_peaks: Sequence[tuple[float, float, float]] = (),
    temperature_strengths: Sequence[tuple[float, float]] = (),
    humidity_peaks: Sequence[tuple[float, float, float]] = (),
) -> tuple[CompoundParameters, dict[str, float]]:
    """Calibrate interface fracture energy, friction, and environmental sensitivities from test data.

    - ``peak_forces_by_length``: ``(length_mm, peak_force_n)`` pairs at reference T/RH, zero pressure.
      Inverts the abrupt shear-lag peak ``F = sqrt(2 EA P G) tanh(β L)`` to fit ``G``.
    - ``sliding_forces_by_pressure``: ``(pressure_mpa, sliding_force_n, length_mm)`` triples.
      Fits ``μ`` by least squares against ``F = 2πr L μ p``.
    - ``temperature_peaks``: ``(temperature_c, peak_force_n, length_mm)`` triples at dry/zero pressure.
      Fits ``energy_per_c`` by log-linear regression on ``G(T) / G_ref`` without altering ``strength_per_c``.
    - ``temperature_strengths``: optional ``(temperature_c, peak_traction_mpa)`` pairs at dry/zero pressure.
      Independently fits ``strength_per_c`` by log-linear regression on ``τ_peak(T) / peak_traction_mpa``.
      When omitted, ``strength_per_c`` is preserved at its supplied/default value.
    - ``humidity_peaks``: ``(relative_humidity, peak_force_n, length_mm)`` triples at ref T/zero pressure.
      Fits ``humidity_retention`` by least squares on ``G(RH) / G_ref``.
    """
    if not peak_forces_by_length:
        raise ValueError("provide at least one (length_mm, peak_force_n) calibration point")
    perimeter = 2.0 * math.pi * radius_mm
    ea = steel_e_mpa * fill * math.pi * radius_mm**2
    compliance = matrix_compliance(radius_mm, outer_radius_mm, rubber_shear_mpa)
    k_eff = stiffness_mpa_per_mm / (1.0 + compliance * stiffness_mpa_per_mm)
    beta = math.sqrt(perimeter * k_eff / ea)

    # Fit effective G minimizing sum_i (sqrt(2 EA P G) tanh(beta L_i) - F_i)^2
    basis = np.array([math.tanh(beta * float(L)) for L, _ in peak_forces_by_length], dtype=float)
    obs_f = np.array([float(f) for _, f in peak_forces_by_length], dtype=float)
    if np.any(obs_f <= 0.0) or np.any(basis <= 0.0):
        raise ValueError("lengths and peak forces must be positive")
    f_inf = float((basis @ obs_f) / (basis @ basis))
    energy = float(f_inf**2 / (2.0 * ea * perimeter))
    pred_f = f_inf * basis
    peak_mae = float(np.mean(np.abs(pred_f - obs_f)))

    mu = FRICTION_COEFFICIENT
    slide_mae = 0.0
    if sliding_forces_by_pressure:
        area_p = np.array(
            [perimeter * float(L) * float(p) for p, _, L in sliding_forces_by_pressure],
            dtype=float,
        )
        obs_s = np.array([float(f) for _, f, _ in sliding_forces_by_pressure], dtype=float)
        if np.any(area_p <= 0.0) or np.any(obs_s < 0.0):
            raise ValueError("sliding calibration requires positive pressure, length, and non-negative force")
        mu = float((area_p @ obs_s) / (area_p @ area_p))
        slide_mae = float(np.mean(np.abs(mu * area_p - obs_s)))

    energy_per_c = ENERGY_PER_C
    if temperature_peaks:
        dts = []
        log_ratios = []
        for temp_c, force_n, length_mm in temperature_peaks:
            dt = float(temp_c) - reference_temperature_c
            if abs(dt) < 1e-9:
                continue
            ea_t = ea * max(0.5, 1.0 - CORD_MODULUS_PER_C * dt)
            shear_t = rubber_shear_mpa * math.exp(-stiffness_per_c * dt)
            c_t = matrix_compliance(radius_mm, outer_radius_mm, shear_t)
            k_t = stiffness_mpa_per_mm * math.exp(-stiffness_per_c * dt)
            beta_t = math.sqrt(perimeter * (k_t / (1.0 + c_t * k_t)) / ea_t)
            g_t = (float(force_n) / math.tanh(beta_t * float(length_mm))) ** 2 / (2.0 * ea_t * perimeter)
            if g_t <= 0.0:
                raise ValueError("temperature peak force must be positive")
            dts.append(dt)
            log_ratios.append(-math.log(g_t / energy))
        if dts:
            dt_arr = np.asarray(dts, dtype=float)
            lr_arr = np.asarray(log_ratios, dtype=float)
            energy_per_c = float((dt_arr @ lr_arr) / (dt_arr @ dt_arr))

    fitted_strength_per_c = float(strength_per_c)
    if temperature_strengths:
        s_dts = []
        s_log_ratios = []
        for temp_c, traction_mpa in temperature_strengths:
            if float(traction_mpa) <= 0.0:
                raise ValueError("temperature peak traction must be positive")
            dt = float(temp_c) - reference_temperature_c
            if abs(dt) < 1e-9:
                continue
            s_dts.append(dt)
            s_log_ratios.append(-math.log(float(traction_mpa) / peak_traction_mpa))
        if s_dts:
            dt_arr = np.asarray(s_dts, dtype=float)
            lr_arr = np.asarray(s_log_ratios, dtype=float)
            fitted_strength_per_c = float((dt_arr @ lr_arr) / (dt_arr @ dt_arr))

    humidity_retention = HUMIDITY_RETENTION
    if humidity_peaks:
        rhs = []
        drops = []
        for rh, force_n, length_mm in humidity_peaks:
            rh_val = float(rh)
            if not 0.0 < rh_val <= 1.0:
                continue
            # Under equal scaling of G, k, rubber_g by w = 1 - (1 - rho)*rh, approximate beta_w ~ beta * sqrt(w)
            # First-order inversion of G_w from peak force:
            g_est = (float(force_n) / math.tanh(beta * float(length_mm))) ** 2 / (2.0 * ea * perimeter)
            w_val = g_est / energy
            for _ in range(40):
                w_clamped = max(0.05, min(1.0, w_val))
                beta_w = beta * math.sqrt(w_clamped)
                g_est = (float(force_n) / math.tanh(beta_w * float(length_mm))) ** 2 / (
                    2.0 * ea * perimeter
                )
                next_w = g_est / energy
                if abs(next_w - w_val) < 1.0e-12:
                    w_val = next_w
                    break
                w_val = next_w
            rhs.append(rh_val)
            drops.append(1.0 - w_val)
        if rhs:
            rh_arr = np.asarray(rhs, dtype=float)
            drop_arr = np.asarray(drops, dtype=float)
            slope = float((rh_arr @ drop_arr) / (rh_arr @ rh_arr))
            humidity_retention = float(max(0.05, min(1.0, 1.0 - slope)))

    params = CompoundParameters(
        name=name,
        calibrated=True,
        source=source,
        reference_temperature_c=reference_temperature_c,
        rubber_shear_mpa=rubber_shear_mpa,
        stiffness_mpa_per_mm=stiffness_mpa_per_mm,
        peak_traction_mpa=peak_traction_mpa,
        fracture_energy_n_per_mm=energy,
        friction_coefficient=mu,
        strength_per_c=fitted_strength_per_c,
        energy_per_c=energy_per_c,
        stiffness_per_c=float(stiffness_per_c),
        humidity_retention=humidity_retention,
    )
    report = {
        "n_peak_points": float(len(peak_forces_by_length)),
        "peak_mae_n": peak_mae,
        "slide_mae_n": slide_mae,
        "fitted_energy_n_per_mm": energy,
        "fitted_mu": mu,
        "fitted_energy_per_c": energy_per_c,
        "fitted_strength_per_c": fitted_strength_per_c,
        "fitted_humidity_retention": humidity_retention,
    }
    return params, report


def _humidity_factor(
    condition: ServiceCondition, compound: CompoundParameters | None = None
) -> float:
    comp = ILLUSTRATIVE_COMPOUND if compound is None else compound
    return 1.0 - (1.0 - comp.humidity_retention) * condition.relative_humidity


def wake_force_gradient(
    condition: ServiceCondition,
    compound: CompoundParameters | None = None,
    radial: RadialCoupling | None = None,
) -> float:
    """End-force increase per unit debond length from the friction wake, N/mm."""
    comp = ILLUSTRATIVE_COMPOUND if compound is None else compound
    pressure = effective_interface_pressure(condition, radial=radial, compound=comp)[
        "effective_pressure_mpa"
    ]
    residual = comp.friction_coefficient * pressure
    return float(2.0 * np.pi * CORD_RADIUS * residual)
