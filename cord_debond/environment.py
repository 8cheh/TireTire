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

import numpy as np

from cord_debond.cohesive import BilinearShearCohesive
from cord_debond.pullout import CordPullout, matrix_compliance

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


def cord_modulus(condition: ServiceCondition) -> float:
    """Steel modulus in MPa after a linear thermal reduction."""
    factor = 1.0 - CORD_MODULUS_PER_C * (condition.temperature_c - REFERENCE_TEMPERATURE_C)
    return REFERENCE_CORD_MODULUS * max(0.5, factor)


def rubber_shear_modulus(condition: ServiceCondition) -> float:
    """Illustrative rubber shear modulus, softened by heat and humidity."""
    delta_t = condition.temperature_c - REFERENCE_TEMPERATURE_C
    return REFERENCE_RUBBER_SHEAR * math.exp(-STIFFNESS_PER_C * delta_t) * _humidity_factor(condition)


def interface_at(condition: ServiceCondition) -> BilinearShearCohesive:
    """Cohesive law at one temperature, pressure, and humidity."""
    delta_t = condition.temperature_c - REFERENCE_TEMPERATURE_C
    humidity = _humidity_factor(condition)
    return BilinearShearCohesive(
        stiffness=REFERENCE_STIFFNESS * math.exp(-STIFFNESS_PER_C * delta_t) * humidity,
        peak_traction=REFERENCE_PEAK * math.exp(-STRENGTH_PER_C * delta_t) * humidity,
        fracture_energy=REFERENCE_FRACTURE_ENERGY * math.exp(-ENERGY_PER_C * delta_t) * humidity,
        residual_traction=FRICTION_COEFFICIENT * condition.pressure_mpa,
    )


def make_pullout(condition: ServiceCondition | None = None, n_nodes: int = 401) -> CordPullout:
    """Baseline cord geometry with the interface evaluated at ``condition``."""
    state = ServiceCondition() if condition is None else condition
    modulus = cord_modulus(state)
    shear = rubber_shear_modulus(state)
    return CordPullout(
        length=EMBEDDED_LENGTH,
        radius=CORD_RADIUS,
        axial_stiffness=modulus * math.pi * CORD_RADIUS**2,
        cohesive=interface_at(state),
        n_nodes=n_nodes,
        matrix_compliance=matrix_compliance(CORD_RADIUS, MATRIX_OUTER_RADIUS_MM, shear),
    )


def _humidity_factor(condition: ServiceCondition) -> float:
    return 1.0 - (1.0 - HUMIDITY_RETENTION) * condition.relative_humidity


def wake_force_gradient(condition: ServiceCondition) -> float:
    """End-force increase per unit debond length from the friction wake, N/mm."""
    residual = FRICTION_COEFFICIENT * condition.pressure_mpa
    return float(2.0 * np.pi * CORD_RADIUS * residual)
