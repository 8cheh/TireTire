"""Axisymmetric cord pull-out reduced to shear lag.

The rubber block is gripped at an outer radius. A logarithmic shear field in
that annulus, the same kinematic split used by Chen and Yan (Mechanics of
Materials, 2015), makes the cord displacement and the interface slip differ by
the matrix shear:

    u = δ + c τ(δ),    c = r ln(b / r) / G_m

``c = 0`` is a rigid matrix, so the interface slip equals the cord displacement.
Equilibrium of an axial cord slice is

    EA u'' - 2 π r τ(δ) = 0

with a free embedded end. Displacement control prescribes the cord displacement
at the loaded end, which equals the interface slip when ``c = 0``. Arc-length
control instead lets that end force rise and fall so the equilibrium path can
pass a snap-back.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from cord_debond.cohesive import (
    BilinearShearCohesive,
    bind_inelastic,
    bound_inelastic,
    reset_inelastic,
)


class PulloutSolverError(RuntimeError):
    """Raised when a displacement increment cannot be converged."""


@dataclass(frozen=True)
class CordPullout:
    """Geometry and interface of one embedded cord.

    ``axial_stiffness`` is EA of the cord. Lengths and slips share one unit;
    tractions use force per area in that same unit system.
    """

    length: float
    radius: float
    axial_stiffness: float
    cohesive: BilinearShearCohesive
    n_nodes: int = 201
    matrix_compliance: float = 0.0

    def __post_init__(self) -> None:
        if self.length <= 0.0 or self.radius <= 0.0 or self.axial_stiffness <= 0.0:
            raise ValueError("length, radius and axial stiffness must be positive")
        if self.n_nodes < 5:
            raise ValueError("n_nodes must be at least 5")
        if self.matrix_compliance < 0.0:
            raise ValueError("matrix compliance must be non-negative")


@dataclass(frozen=True)
class PulloutCurve:
    """Displacement-controlled pull-out history, loaded end at z = length.

    ``end_slip`` stores the prescribed cord displacement. It equals the
    interface slip only when the matrix compliance is zero.
    """

    z: np.ndarray
    end_slip: np.ndarray
    force: np.ndarray
    debond_length: np.ndarray
    slip: np.ndarray
    slip_max: np.ndarray
    friction_slip: np.ndarray

    @property
    def peak_force(self) -> float:
        return float(np.max(self.force)) if self.force.size else 0.0


def fully_slid_slip(
    problem: CordPullout,
    end_displacement: float,
    z: np.ndarray,
    forward: bool = True,
) -> np.ndarray:
    """Interface slip when every point slides at the residual shear.

    ``forward=False`` is the opposite plateau, ``-μp``. Zero force at the free
    end makes the cord displacement a parabola. The matrix shear then shifts
    the interface slip by ``c τ``.
    """
    residual = problem.cohesive.residual_traction
    if not forward:
        residual = -residual
    position = np.asarray(z, dtype=float)
    cord = end_displacement - (
        np.pi * problem.radius * residual / problem.axial_stiffness
    ) * (problem.length**2 - position**2)
    return cord - problem.matrix_compliance * residual


def stick_reverse_slip(
    problem: CordPullout,
    forward_displacement: float,
    end_displacement: float,
    z: np.ndarray,
) -> np.ndarray:
    """Interface slip after unloading a cord that was sliding forward everywhere.

    Inside the stick zone the extra slip is ``A cosh(βz)``, with ``β`` from the
    series stiffness ``K / (1 + c K)``. Where that shear reaches ``-μp`` the
    cord slides backward on the reverse parabola.
    """
    position = np.asarray(z, dtype=float)
    residual = problem.cohesive.residual_traction
    if residual == 0.0:
        return np.full(position.shape, end_displacement, dtype=float)
    stiffness = problem.cohesive.stiffness
    compliance = problem.matrix_compliance
    length = problem.length
    kappa = np.pi * problem.radius * residual / problem.axial_stiffness
    beta = math.sqrt(
        2.0
        * np.pi
        * problem.radius
        * stiffness
        / (problem.axial_stiffness * (1.0 + compliance * stiffness))
    )
    cap = 2.0 * residual / stiffness
    pure = (end_displacement - forward_displacement) / (
        (1.0 + compliance * stiffness) * math.cosh(beta * length)
    )
    if pure * math.cosh(beta * length) >= -cap:
        forward = fully_slid_slip(problem, forward_displacement, position, forward=True)
        return forward + pure * np.cosh(beta * position)

    def mismatch(front: float) -> float:
        amplitude = -cap / math.cosh(beta * front)
        slope = 4.0 * kappa * front + (1.0 + compliance * stiffness) * amplitude * beta * math.sinh(
            beta * front
        )
        stick_displacement = (
            forward_displacement
            - kappa * (length**2 - front**2)
            + (1.0 + compliance * stiffness) * (-cap)
        )
        intercept = end_displacement + kappa * length**2 - slope * length
        reverse_displacement = -kappa * front**2 + slope * front + intercept
        return stick_displacement - reverse_displacement

    low = 1.0e-6 * length
    high = length * (1.0 - 1.0e-6)
    if mismatch(low) >= 0.0 or mismatch(high) <= 0.0:
        return fully_slid_slip(problem, end_displacement, position, forward=False)
    for _ in range(50):
        mid = 0.5 * (low + high)
        if mismatch(mid) < 0.0:
            low = mid
        else:
            high = mid
    front = 0.5 * (low + high)
    amplitude = -cap / math.cosh(beta * front)
    slope = 4.0 * kappa * front + (1.0 + compliance * stiffness) * amplitude * beta * math.sinh(
        beta * front
    )
    intercept = end_displacement + kappa * length**2 - slope * length
    forward = fully_slid_slip(problem, forward_displacement, position, forward=True)
    extra = amplitude * np.cosh(beta * position)
    reverse_displacement = -kappa * position**2 + slope * position + intercept
    reverse_slip = reverse_displacement + compliance * residual
    return np.where(position <= front, forward + extra, reverse_slip)


def stick_reload_slip(
    problem: CordPullout,
    forward_displacement: float,
    unload_displacement: float,
    end_displacement: float,
    z: np.ndarray,
) -> np.ndarray:
    """Interface slip when a stuck wake is reloaded without leaving the cap.

    The Alfano–Sacco return map freezes inelastic slip while ``|K(δ - s_p)|``
    stays inside ``μp``. The cord-displacement increment is then the homogeneous
    shear-lag field ``A cosh(βz)`` on the unloaded shape, including a wake that
    is partly stuck and partly sliding backward.
    """
    position = np.asarray(z, dtype=float)
    if problem.cohesive.residual_traction == 0.0:
        return np.full(position.shape, end_displacement, dtype=float)
    unloaded = stick_reverse_slip(
        problem, forward_displacement, unload_displacement, position
    )
    stiffness = problem.cohesive.stiffness
    stretch = 1.0 + problem.matrix_compliance * stiffness
    beta = math.sqrt(
        2.0
        * np.pi
        * problem.radius
        * stiffness
        / (problem.axial_stiffness * stretch)
    )
    amplitude = (end_displacement - unload_displacement) / (
        stretch * math.cosh(beta * problem.length)
    )
    return unloaded + amplitude * np.cosh(beta * position)


def _rigid_wake(problem: CordPullout, loaded_end: float) -> tuple[float, float, float, float, float, float]:
    """Front, debond length, β, κ, stick cap, and tip slope for a rigid wake."""
    if problem.matrix_compliance != 0.0:
        raise ValueError("frictional wake solution is for a rigid matrix")
    law = problem.cohesive
    residual = law.residual_traction
    if residual <= 0.0:
        raise ValueError("frictional wake solution needs friction")
    if loaded_end <= law.delta_f:
        raise ValueError("loaded end has not opened a frictional wake")
    beta = _transfer_constant(problem)
    kappa = math.pi * problem.radius * residual / problem.axial_stiffness
    cap = 2.0 * residual / law.stiffness
    tip = propagation_force(problem) / problem.axial_stiffness
    discriminant = tip**2 - 4.0 * kappa * (law.delta_f - loaded_end)
    if discriminant <= 0.0:
        raise ValueError("loaded end has not opened a frictional wake")
    debond = (-tip + math.sqrt(discriminant)) / (2.0 * kappa)
    return problem.length - debond, debond, beta, kappa, cap, tip


def reverse_wake_slip(
    problem: CordPullout,
    loaded_end: float,
    end_slip: float,
    z: np.ndarray,
) -> np.ndarray:
    """Interface slip in a frictional wake after the loaded end is released.

    The front stays where the steady propagation force, including Alfano–Sacco
    friction work, put it. On the failed wake the return map sticks across a
    shear-lag layer ``sinh(β(z - z_f))`` and then slides at ``-μp``. The matrix
    is rigid: a compliant annulus would spread that layer over the embedment.
    Entries nearer the free end than the front are left undefined.
    """
    if end_slip > loaded_end:
        raise ValueError("end slip must not reload the propagating wake")
    front, debond, beta, kappa, cap, tip = _rigid_wake(problem, loaded_end)
    law = problem.cohesive
    position = np.asarray(z, dtype=float)
    slip = np.full(position.shape, np.nan, dtype=float)
    wake = position >= front

    def loading_gap(gap: np.ndarray) -> np.ndarray:
        return law.delta_f + tip * gap + kappa * gap**2

    if end_slip >= loaded_end - cap:
        amplitude = (end_slip - loaded_end) / math.sinh(beta * debond)
        gap = position[wake] - front
        slip[wake] = loading_gap(gap) + amplitude * np.sinh(beta * gap)
        return slip

    def end_of(reverse_front: float) -> float:
        stick = reverse_front - front
        slope = -cap * beta / math.tanh(beta * stick)
        gap = reverse_front - front
        slip_front = law.delta_f + tip * gap + kappa * gap**2 - cap
        deriv = tip + 2.0 * kappa * gap + slope
        reach = problem.length - reverse_front
        return slip_front + deriv * reach - kappa * reach**2

    low = front + 1.0e-8
    high = problem.length
    if end_of(low) > end_slip:
        raise ValueError("unload reaches the process zone ahead of the wake")
    for _ in range(60):
        mid = 0.5 * (low + high)
        if end_of(mid) > end_slip:
            high = mid
        else:
            low = mid
    reverse_front = 0.5 * (low + high)
    stick = reverse_front - front
    gap = position[wake] - front
    base = loading_gap(gap)
    extra = -cap * np.sinh(beta * gap) / math.sinh(beta * stick)
    slope = -cap * beta / math.tanh(beta * stick)
    reach = position[wake] - reverse_front
    slip_front = law.delta_f + tip * stick + kappa * stick**2 - cap
    deriv = tip + 2.0 * kappa * stick + slope
    reverse = slip_front + deriv * reach - kappa * reach**2
    slip[wake] = np.where(position[wake] <= reverse_front, base + extra, reverse)
    return slip


def reload_wake_slip(
    problem: CordPullout,
    loaded_end: float,
    unloaded_end: float,
    end_slip: float,
    z: np.ndarray,
) -> np.ndarray:
    """Interface slip when a released frictional wake reloads inside the cap.

    Alfano–Sacco freezes the inelastic slip, so the increment that vanishes at
    the front is ``A sinh(β(z - z_f))``. The step has to stay between the
    released end slip and the earlier forward-sliding slip, and inside ``2μp/K``.
    """
    if end_slip < unloaded_end:
        raise ValueError("end slip must not unload the released wake")
    cap = 2.0 * problem.cohesive.residual_traction / problem.cohesive.stiffness
    if end_slip > min(loaded_end, unloaded_end + cap):
        raise ValueError("reload leaves the Coulomb stick window")
    front, debond, beta, _, _, _ = _rigid_wake(problem, loaded_end)
    base = reverse_wake_slip(problem, loaded_end, unloaded_end, z)
    amplitude = (end_slip - unloaded_end) / math.sinh(beta * debond)
    position = np.asarray(z, dtype=float)
    slip = base.copy()
    wake = np.isfinite(base)
    slip[wake] = base[wake] + amplitude * np.sinh(beta * (position[wake] - front))
    return slip


def local_map_peak(problem: CordPullout) -> tuple[float, float]:
    """Cord displacement and interface slip at the maximum of ``δ + c τ(δ)``.

    The traction is the monotonic envelope. Without friction the maximum is at
    cohesive onset. Damaged-fraction friction can move it further out; past
    that displacement the local map folds and displacement control snaps.
    """
    law = problem.cohesive
    slip = np.linspace(0.0, law.delta_f, 8001)
    cord = slip + problem.matrix_compliance * law.envelope(slip)
    index = int(np.argmax(cord))
    return float(cord[index]), float(slip[index])


def elastic_end_force(problem: CordPullout, end_displacement: float) -> float:
    """Closed-form end force while the whole interface stays linear.

    ``end_displacement`` is the cord displacement at the loaded end. The
    interface spring and the matrix shear act in series, so the transfer
    length uses ``K / (1 + c K)``.
    """
    beta = _transfer_constant(problem)
    return (
        problem.axial_stiffness
        * beta
        * end_displacement
        * np.tanh(beta * problem.length)
    )


def elastic_slip(problem: CordPullout, end_displacement: float, z: np.ndarray) -> np.ndarray:
    """Closed-form interface slip while the whole interface stays linear."""
    beta = _transfer_constant(problem)
    stretch = 1.0 + problem.matrix_compliance * problem.cohesive.stiffness
    cord = end_displacement * np.cosh(beta * z) / np.cosh(beta * problem.length)
    return cord / stretch


def snapback_slip(problem: CordPullout, end_slip: float, z: np.ndarray) -> np.ndarray:
    """Interface slip on the frictionless bilinear snap-back branch.

    Once linear softening reaches the free end, that zone is a quarter-wave
    ``π / (2γ)`` and the opened wake carries no shear. End force then falls in
    proportion to the gap between the end displacement and full separation.
    Matrix shear follows Chen and Yan. The cord map has to stay single-valued,
    and the residual traction is zero, as in the Yuan–Teng full-range solution.
    """
    if problem.cohesive.residual_traction != 0.0:
        raise ValueError("snap-back solution is for a frictionless interface")
    law = problem.cohesive
    span = law.delta_f - law.delta_0
    softening_slope = law.excess_peak / span
    flat = 1.0 - problem.matrix_compliance * softening_slope
    if flat <= 0.0:
        raise ValueError("matrix compliance folds the softening map")
    gamma = math.sqrt(
        2.0
        * math.pi
        * problem.radius
        * softening_slope
        / (problem.axial_stiffness * flat)
    )
    zone = 0.5 * math.pi / gamma
    if zone >= problem.length:
        raise ValueError("embedment is shorter than the snap-back wave")
    opening = span * flat
    coeff = (end_slip - law.delta_f) / (gamma * (problem.length - zone))
    if coeff < -1.0e-10 or coeff > opening * (1.0 + 1.0e-8):
        raise ValueError("end slip is outside the snap-back branch")
    coeff = max(coeff, 0.0)
    position = np.asarray(z, dtype=float)
    softening = law.delta_f - coeff * np.cos(gamma * position) / flat
    wake = law.delta_f + coeff * gamma * (position - zone)
    return np.where(position <= zone, softening, wake)


def softening_slip(problem: CordPullout, end_displacement: float, z: np.ndarray) -> np.ndarray:
    """Interface slip while the loaded end is softening and the free end is elastic.

    Matrix shear follows Chen and Yan, in series with a bilinear interface.
    The cord map stays single-valued when ``c τ0`` is below the softening
    slip length, so the softening zone has the Yuan–Teng quarter-wave shape
    written in the cord displacement. Friction is absent.
    """
    if problem.cohesive.residual_traction != 0.0:
        raise ValueError("softening solution is for a frictionless interface")
    law = problem.cohesive
    span = law.delta_f - law.delta_0
    softening_slope = law.excess_peak / span
    compliance = problem.matrix_compliance
    flat = 1.0 - compliance * softening_slope
    if flat <= 0.0:
        raise ValueError("matrix compliance folds the softening map")
    stretch = 1.0 + compliance * law.stiffness
    onset_cord = law.delta_0 * stretch
    if end_displacement <= onset_cord or end_displacement >= law.delta_f:
        raise ValueError("end displacement is outside the elastic-softening stage")
    beta = math.sqrt(
        2.0 * math.pi * problem.radius * law.stiffness / (problem.axial_stiffness * stretch)
    )
    gamma = math.sqrt(
        2.0
        * math.pi
        * problem.radius
        * softening_slope
        / (problem.axial_stiffness * flat)
    )
    opening = span - compliance * law.excess_peak
    position = np.asarray(z, dtype=float)

    def mismatch(zone: float) -> float:
        elastic = problem.length - zone
        slope = onset_cord * beta * math.tanh(beta * elastic) / gamma
        return (
            opening * math.cos(gamma * zone)
            - slope * math.sin(gamma * zone)
            - (law.delta_f - end_displacement)
        )

    grid = np.linspace(1.0e-6, problem.length * (1.0 - 1.0e-6), 4000)
    values = np.array([mismatch(float(zone)) for zone in grid])
    crossed = np.where(values[:-1] * values[1:] <= 0.0)[0]
    if crossed.size == 0:
        raise ValueError("elastic-softening zone did not match the end displacement")
    low = float(grid[int(crossed[0])])
    high = float(grid[int(crossed[0]) + 1])
    for _ in range(60):
        mid = 0.5 * (low + high)
        if mismatch(low) * mismatch(mid) <= 0.0:
            high = mid
        else:
            low = mid
    zone = 0.5 * (low + high)
    front = problem.length - zone
    cord_elastic = onset_cord * np.cosh(beta * position) / np.cosh(beta * front)
    slope = onset_cord * beta * math.tanh(beta * front) / gamma
    local = position - front
    cord_soft = law.delta_f - opening * np.cos(gamma * local) + slope * np.sin(gamma * local)
    cord = np.where(position <= front, cord_elastic, cord_soft)
    slip = np.where(
        position <= front,
        cord / stretch,
        (cord - compliance * softening_slope * law.delta_f) / flat,
    )
    return slip


def debonding_slip(
    problem: CordPullout,
    end_displacement: float,
    z: np.ndarray,
    *,
    descending: bool = False,
) -> np.ndarray:
    """Interface slip after a frictionless front has left the loaded end.

    The bond ahead of the front is the Chen–Yan series form of the Yuan–Teng
    elastic-softening field, with full separation imposed on the front. The
    opened wake carries no shear, so the cord displacement grows linearly from
    ``δf``. The default branch is the ascending one, up to the largest end
    displacement. With a compliant matrix that peak arrives while an elastic
    tail is still present, and ``descending=True`` follows the same field back
    down toward the quarter-wave snap-back.
    """
    if problem.cohesive.residual_traction != 0.0:
        raise ValueError("debonding solution is for a frictionless interface")
    law = problem.cohesive
    span = law.delta_f - law.delta_0
    softening_slope = law.excess_peak / span
    compliance = problem.matrix_compliance
    flat = 1.0 - compliance * softening_slope
    if flat <= 0.0:
        raise ValueError("matrix compliance folds the softening map")
    stretch = 1.0 + compliance * law.stiffness
    onset_cord = law.delta_0 * stretch
    beta = math.sqrt(
        2.0 * math.pi * problem.radius * law.stiffness / (problem.axial_stiffness * stretch)
    )
    gamma = math.sqrt(
        2.0
        * math.pi
        * problem.radius
        * softening_slope
        / (problem.axial_stiffness * flat)
    )
    opening = span - compliance * law.excess_peak
    quarter = 0.5 * math.pi / gamma
    if quarter >= problem.length:
        raise ValueError("embedment is shorter than the softening wave")
    max_debond = problem.length - quarter

    def zone_state(remaining: float) -> tuple[float, float, float]:
        def gap(zone: float) -> float:
            elastic = remaining - zone
            slope = onset_cord * beta * math.tanh(beta * elastic) / gamma
            return opening * math.cos(gamma * zone) - slope * math.sin(gamma * zone)

        grid = np.linspace(1.0e-8, quarter, 800)
        values = np.array([gap(float(zone)) for zone in grid])
        crossed = np.where(values[:-1] * values[1:] <= 0.0)[0]
        if crossed.size == 0:
            raise ValueError("softening zone did not meet the debond front")
        low = float(grid[int(crossed[0])])
        high = float(grid[int(crossed[0]) + 1])
        for _ in range(60):
            mid = 0.5 * (low + high)
            if gap(low) * gap(mid) <= 0.0:
                high = mid
            else:
                low = mid
        zone = 0.5 * (low + high)
        slope = onset_cord * beta * math.tanh(beta * (remaining - zone)) / gamma
        prime = gamma * (opening * math.sin(gamma * zone) + slope * math.cos(gamma * zone))
        return zone, slope, prime

    def cord_end(debond: float) -> float:
        _, _, prime = zone_state(problem.length - debond)
        return law.delta_f + prime * debond

    left = 0.0
    right = max_debond
    for _ in range(60):
        first = left + (right - left) / 3.0
        second = right - (right - left) / 3.0
        if cord_end(first) < cord_end(second):
            left = first
        else:
            right = second
    limit_debond = 0.5 * (left + right)
    limit_end = cord_end(limit_debond)
    if descending:
        tail = cord_end(max_debond)
        if tail >= limit_end * (1.0 - 1.0e-5):
            raise ValueError("debonding branch does not descend before the snap-back")
        if end_displacement <= tail or end_displacement > limit_end * (1.0 + 1.0e-8):
            raise ValueError("end displacement is outside the descending debonding branch")
        low = limit_debond
        high = max_debond
        for _ in range(70):
            mid = 0.5 * (low + high)
            if cord_end(mid) > end_displacement:
                low = mid
            else:
                high = mid
    else:
        if end_displacement <= law.delta_f or end_displacement > limit_end * (1.0 + 1.0e-8):
            raise ValueError("end displacement is outside the debonding stage")
        low = 0.0
        high = limit_debond
        for _ in range(70):
            mid = 0.5 * (low + high)
            if cord_end(mid) < end_displacement:
                low = mid
            else:
                high = mid
    debond = 0.5 * (low + high)
    zone, slope, prime = zone_state(problem.length - debond)
    position = np.asarray(z, dtype=float)
    debond_front = problem.length - debond
    elastic_front = debond_front - zone
    cord_elastic = onset_cord * np.cosh(beta * position) / np.cosh(beta * elastic_front)
    local = position - elastic_front
    cord_soft = law.delta_f - opening * np.cos(gamma * local) + slope * np.sin(gamma * local)
    cord_wake = law.delta_f + prime * (position - debond_front)
    cord = np.where(
        position <= elastic_front,
        cord_elastic,
        np.where(position <= debond_front, cord_soft, cord_wake),
    )
    slip = np.where(
        position <= elastic_front,
        cord / stretch,
        np.where(
            position <= debond_front,
            (cord - compliance * softening_slope * law.delta_f) / flat,
            cord,
        ),
    )
    return slip


def propagation_force(problem: CordPullout) -> float:
    """Cord force at a steadily propagating front.

    Integrating ``EA u' u'' = 2 π r τ u'`` gives ``P² / (2 EA) = 2 π r ∫ τ du``.
    The series map ``u = δ + c τ`` splits that integral into the envelope area
    ``∫ τ dδ`` and the matrix shear ``c μp² / 2`` stored where the wake traction
    reaches the residual. Zero compliance or zero friction leaves only the
    envelope. Behind the front the end force grows with the friction wake.
    """
    law = problem.cohesive
    stored = problem.matrix_compliance * law.residual_traction**2 / 2.0
    release = np.pi * problem.radius * problem.axial_stiffness * (_separation_work(law) + stored)
    return 2.0 * np.sqrt(release)


def _separation_work(law: BilinearShearCohesive) -> float:
    """Area under the traction-separation envelope up to full separation."""
    residual = law.residual_traction
    if residual == 0.0:
        return law.fracture_energy
    onset = law.delta_0
    failure = law.delta_f
    span = failure - onset
    friction = residual * (failure / span) * (span - onset * math.log(failure / onset))
    return law.fracture_energy + friction


def steady_front_distance(problem: CordPullout, slip: float) -> float:
    """Distance along the cord from full separation back to ``slip``.

    ``P² / (2 EA) = 2 π r (∫ τ dδ + c τ² / 2)`` and ``P = EA du/dz``, with the
    series map ``u = δ + c τ``. The envelope includes Alfano–Sacco friction
    work. A folded cord map has no single steady front.
    """
    law = problem.cohesive
    slip_value = float(slip)
    if slip_value <= 0.0 or slip_value > law.delta_f:
        raise ValueError("slip must lie in the process zone")
    if slip_value == law.delta_f:
        return 0.0
    compliance = problem.matrix_compliance
    samples = 4001
    slips = np.linspace(0.0, law.delta_f, samples)
    traction = np.asarray(law.envelope(slips), dtype=float)
    work = np.concatenate(
        [[0.0], np.cumsum(0.5 * (traction[1:] + traction[:-1]) * np.diff(slips))]
    )
    energy = work + compliance * traction**2 / 2.0
    force = np.sqrt(
        np.maximum(4.0 * math.pi * problem.radius * problem.axial_stiffness * energy, 0.0)
    )
    cord = slips + compliance * traction
    grid = np.linspace(slip_value, law.delta_f, samples)
    sample_force = np.maximum(np.interp(grid, slips, force), 1.0e-18)
    sample_cord = np.interp(grid, slips, cord)
    if np.any(np.diff(sample_cord) <= 0.0):
        raise ValueError("matrix compliance folds the steady front")
    return float(np.trapezoid(problem.axial_stiffness / sample_force, sample_cord))


def propagating_wake_slip(
    problem: CordPullout, end_displacement: float, z: np.ndarray
) -> np.ndarray:
    """Interface slip in the wake behind a steady front.

    The front force is ``propagation_force``. Constant residual shear then
    makes the cord displacement a parabola. Full separation sits at ``δf`` on
    the front, so the matrix shift ``c μp`` is carried by the cord displacement
    there. Entries ahead of the front are left undefined.
    """
    law = problem.cohesive
    residual = law.residual_traction
    if residual < 0.0:
        raise ValueError("residual traction must be non-negative")
    tip = propagation_force(problem) / problem.axial_stiffness
    opening = law.delta_f + problem.matrix_compliance * residual - end_displacement
    kappa = math.pi * problem.radius * residual / problem.axial_stiffness
    if residual == 0.0:
        if tip <= 0.0 or opening >= 0.0:
            raise ValueError("end displacement has not opened a wake")
        debond = -opening / tip
    else:
        discriminant = tip**2 - 4.0 * kappa * opening
        if discriminant <= 0.0 or opening >= 0.0:
            raise ValueError("end displacement has not opened a wake")
        debond = (-tip + math.sqrt(discriminant)) / (2.0 * kappa)
    if not 0.0 < debond < problem.length:
        raise ValueError("steady wake does not fit in the embedment")
    position = np.asarray(z, dtype=float)
    gap = position - (problem.length - debond)
    slip = np.full(position.shape, np.nan, dtype=float)
    wake = gap >= 0.0
    slip[wake] = law.delta_f + tip * gap[wake] + kappa * gap[wake] ** 2
    return slip


def solve_pullout(
    problem: CordPullout,
    end_slips: np.ndarray,
    profiles: list[np.ndarray] | None = None,
) -> PulloutCurve:
    """Integrate loaded-end cord displacements, including an unloading reversal.

    With a rigid matrix the cord displacement equals the interface slip.
    Increments that fail to converge are bisected down to a small fraction of
    the requested step. A decreasing displacement unloads a sliding interface
    through Coulomb stick before the friction reverses. The returned history
    contains every converged point. When ``profiles`` is given, each converged
    interface-slip field is appended to it.
    """
    targets = np.asarray(end_slips, dtype=float)
    if targets.ndim != 1 or targets.size == 0:
        raise ValueError("end_slips must be a non-empty 1D array")
    if np.any(targets < 0.0):
        raise ValueError("end slips must be non-negative")

    z = np.linspace(0.0, problem.length, problem.n_nodes)
    slip = np.zeros(problem.n_nodes)
    slip_max = np.zeros(problem.n_nodes)
    friction_slip = np.zeros(problem.n_nodes)
    history_slip: list[float] = []
    history_force: list[float] = []
    history_debond: list[float] = []
    token = bind_inelastic(friction_slip)
    try:
        previous_target = 0.0
        for target in targets:
            slip, slip_max = _advance(problem, z, slip, slip_max, previous_target, float(target))
            previous_target = float(target)
            history_slip.append(previous_target)
            history_force.append(_end_force(problem, z, slip, slip_max))
            history_debond.append(_debond_length(problem, z, slip_max))
            if profiles is not None:
                profiles.append(np.array(slip, copy=True))
        return PulloutCurve(
            z=z,
            end_slip=np.array(history_slip),
            force=np.array(history_force),
            debond_length=np.array(history_debond),
            slip=slip,
            slip_max=slip_max,
            friction_slip=friction_slip.copy(),
        )
    finally:
        reset_inelastic(token)


def solve_arc_length(problem: CordPullout, step_length: float, n_steps: int) -> PulloutCurve:
    """Trace the equilibrium path with Crisfield's cylindrical arc-length.

    The constraint and the corrector follow the open-source implementation in
    diffcohesive (``solvers/arc_length.py``): the step length limits the
    interface-slip increment only, and the end force is an extra unknown.
    A rejected step is retried at half the length, then the length grows back
    toward ``step_length``. The end displacement may decrease.
    """
    if step_length <= 0.0:
        raise ValueError("step length must be positive")
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1")

    z = np.linspace(0.0, problem.length, problem.n_nodes)
    slip = np.zeros(problem.n_nodes)
    slip_max = np.zeros(problem.n_nodes)
    friction_slip = np.zeros(problem.n_nodes)
    load = 0.0
    previous_increment: np.ndarray | None = None
    length = float(step_length)
    cuts = 0
    displacements: list[float] = [0.0]
    forces: list[float] = [0.0]
    debonds: list[float] = [0.0]
    token = bind_inelastic(friction_slip)
    try:
        completed = 0
        while completed < n_steps:
            try:
                slip, slip_max, load, previous_increment, displacement = _arc_step(
                    problem, z, slip, slip_max, load, previous_increment, length
                )
            except PulloutSolverError:
                cuts += 1
                if cuts > 8:
                    break
                length *= 0.5
                continue
            displacements.append(displacement)
            forces.append(load)
            debonds.append(_debond_length(problem, z, slip_max))
            completed += 1
            cuts = 0
            length = min(length * 1.2, step_length)

        if completed == 0:
            raise PulloutSolverError("arc-length continuation did not converge")
        return PulloutCurve(
            z=z,
            end_slip=np.array(displacements),
            force=np.array(forces),
            debond_length=np.array(debonds),
            slip=slip,
            slip_max=slip_max,
            friction_slip=friction_slip.copy(),
        )
    finally:
        reset_inelastic(token)


def solve_interface_slip(problem: CordPullout, end_slips: np.ndarray) -> PulloutCurve:
    """Advance the loaded-end interface slip and report the cord displacement.

    This is indirect displacement control: the opening at the softening end is
    the controlled quantity, so the load-point displacement can snap back.
    ``end_slips`` are those interface slips. The returned ``end_slip`` array is
    the cord displacement, and it may decrease.
    """
    targets = np.asarray(end_slips, dtype=float)
    if targets.ndim != 1 or targets.size == 0:
        raise ValueError("end_slips must be a non-empty 1D array")
    if np.any(np.diff(targets) < 0.0) or targets[0] < 0.0:
        raise ValueError("end slips must increase from a non-negative value")

    z = np.linspace(0.0, problem.length, problem.n_nodes)
    slip = np.zeros(problem.n_nodes)
    slip_max = np.zeros(problem.n_nodes)
    friction_slip = np.zeros(problem.n_nodes)
    displacements: list[float] = []
    forces: list[float] = []
    debonds: list[float] = []
    token = bind_inelastic(friction_slip)
    try:
        previous = 0.0
        for target in targets:
            slip, slip_max = _advance_interface(problem, z, slip, slip_max, previous, float(target))
            previous = float(target)
            displacements.append(float(_cord_displacement(problem, slip, slip_max)[-1]))
            forces.append(_end_force(problem, z, slip, slip_max))
            debonds.append(_debond_length(problem, z, slip_max))
        return PulloutCurve(
            z=z,
            end_slip=np.array(displacements),
            force=np.array(forces),
            debond_length=np.array(debonds),
            slip=slip,
            slip_max=slip_max,
            friction_slip=friction_slip.copy(),
        )
    finally:
        reset_inelastic(token)


def matrix_compliance(radius: float, outer_radius: float, shear_modulus: float) -> float:
    """Compliance ``c`` in ``u = δ + c τ`` for a gripped rubber annulus."""
    if outer_radius <= radius:
        raise ValueError("outer radius must be larger than the cord radius")
    if shear_modulus <= 0.0:
        raise ValueError("shear modulus must be positive")
    return float(radius * np.log(outer_radius / radius) / shear_modulus)


def _transfer_constant(problem: CordPullout) -> float:
    stiffness = problem.cohesive.stiffness
    effective = stiffness / (1.0 + problem.matrix_compliance * stiffness)
    return float(np.sqrt(2.0 * np.pi * problem.radius * effective / problem.axial_stiffness))


def _advance(
    problem: CordPullout,
    z: np.ndarray,
    slip: np.ndarray,
    slip_max: np.ndarray,
    start: float,
    target: float,
) -> tuple[np.ndarray, np.ndarray]:
    span = target - start
    if span == 0.0:
        return slip, slip_max
    if problem.cohesive.residual_traction == 0.0 and float(np.min(slip_max)) >= problem.cohesive.delta_f:
        # A fully separated frictionless interface carries no shear, so the
        # cord displacement is uniform and equal to the prescribed end value.
        released = np.full(z.shape, target)
        slip_max = np.maximum(slip_max, released)
        problem.cohesive.commit_inelastic(released)
        return released, slip_max
    minimum = max(abs(span) / 256.0, 1e-8 * problem.cohesive.delta_0)
    pending = [(start, target)]
    while pending:
        left, right = pending.pop()
        guess = _initial_guess(problem, z, slip, left, right)
        try:
            updated = _newton(problem, z, guess, slip_max, right)
        except PulloutSolverError:
            if _step_is_minimal(left, right, minimum):
                updated = None
                if right >= left:
                    updated = _popout_state(problem, z, slip_max, right)
                if updated is None:
                    raise PulloutSolverError(
                        f"pull-out did not converge between end slips {left} and {right}"
                    ) from None
            else:
                _enqueue_bisection(pending, left, right)
                continue
        if _debond_jumped(problem, z, slip_max, updated) and not _step_is_minimal(left, right, minimum):
            _enqueue_bisection(pending, left, right)
            continue
        slip = updated
        slip_max = np.maximum(slip_max, slip)
        problem.cohesive.commit_inelastic(slip)
    return slip, slip_max


def _ordered_interface_step(
    problem: CordPullout,
    z: np.ndarray,
    slip: np.ndarray,
    slip_max: np.ndarray,
    start: float,
    target: float,
    end_displacement: float,
) -> np.ndarray | None:
    """Newton step that keeps the largest opening at the loaded end.

    Scaling the previous field can fall into the equilibrium where the free
    end runs ahead. A second guess moves only the loaded end and leaves the
    embedded field where the last ordered solution put it.
    """
    guesses = [_initial_guess(problem, z, slip, start, target)]
    held = slip.copy()
    held[-1] = target
    guesses.append(held)
    for guess in guesses:
        try:
            updated = _newton(problem, z, guess, slip_max, end_displacement, target)
        except PulloutSolverError:
            continue
        if not _localized_away_from_the_load(updated):
            return updated
    return None


def _advance_interface(
    problem: CordPullout,
    z: np.ndarray,
    slip: np.ndarray,
    slip_max: np.ndarray,
    start: float,
    target: float,
) -> tuple[np.ndarray, np.ndarray]:
    span = target - start
    if span == 0.0:
        return slip, slip_max
    # The step must be able to get under the narrow continuation window just
    # past cohesive onset; a fixed fraction of a large request is too coarse.
    minimum = min(span / 256.0, 0.005 * problem.cohesive.delta_0)
    minimum = max(minimum, 1e-8 * problem.cohesive.delta_0)
    pending = [(start, target)]
    while pending:
        left, right = pending.pop()
        traction, _ = problem.cohesive.response(right, slip_max[-1])
        end_displacement = right + problem.matrix_compliance * float(traction)
        updated = _ordered_interface_step(
            problem, z, slip, slip_max, left, right, end_displacement
        )
        if updated is None:
            if _step_is_minimal(left, right, minimum):
                raise PulloutSolverError(
                    f"interface slip did not converge between {left} and {right}"
                )
            _enqueue_bisection(pending, left, right)
            continue
        if _debond_jumped(problem, z, slip_max, updated) and not _step_is_minimal(left, right, minimum):
            _enqueue_bisection(pending, left, right)
            continue
        if _localized_away_from_the_load(updated):
            if _step_is_minimal(left, right, minimum):
                raise PulloutSolverError(
                    f"interface slip localized away from the loaded end between {left} and {right}"
                )
            _enqueue_bisection(pending, left, right)
            continue
        slip = updated
        slip_max = np.maximum(slip_max, slip)
        problem.cohesive.commit_inelastic(slip)
    return slip, slip_max


def _step_is_minimal(left: float, right: float, minimum: float) -> bool:
    return abs(right - left) <= minimum * (1.0 + 1e-8)


def _enqueue_bisection(pending: list[tuple[float, float]], left: float, right: float) -> None:
    mid = 0.5 * (left + right)
    pending.append((mid, right))
    pending.append((left, mid))


def _localized_away_from_the_load(slip: np.ndarray) -> bool:
    """True when the largest slip is not at the loaded end.

    Past the limit point the softening law admits another equilibrium in which
    the free embedded end runs ahead of the prescribed end. Pull-out keeps the
    branch whose opening is largest at the loaded end.
    """
    loaded = max(float(slip[-1]), 0.0)
    return bool(np.max(slip[:-1]) > loaded * 1.05 + 1e-8)


def _debond_jumped(
    problem: CordPullout, z: np.ndarray, slip_max: np.ndarray, updated: np.ndarray
) -> bool:
    """True when one increment skips onto the fully separated solution."""
    before = _debond_length(problem, z, slip_max)
    after = _debond_length(problem, z, np.maximum(slip_max, updated))
    return after - before > 0.2 * problem.length


def _popout_state(
    problem: CordPullout, z: np.ndarray, slip_max: np.ndarray, end_slip: float
) -> np.ndarray | None:
    """Last-resort guess: the cord has already separated over the whole embedment."""
    if end_slip < problem.cohesive.delta_f:
        return None
    try:
        end_interface = _end_interface_slip(problem, slip_max[-1], end_slip)
    except PulloutSolverError:
        return None
    if end_interface >= problem.cohesive.delta_f:
        guess = fully_slid_slip(problem, end_slip, z)
    else:
        guess = np.full(z.shape, end_slip)
    try:
        return _newton(problem, z, guess, slip_max, end_slip)
    except PulloutSolverError:
        return None


def _initial_guess(
    problem: CordPullout, z: np.ndarray, slip: np.ndarray, start: float, target: float
) -> np.ndarray:
    if start > 0.0 and target != start and float(np.max(slip)) > problem.cohesive.delta_0:
        # Sliding contact loads and unloads through stick at the interface
        # stiffness. Scaling the profile jumps that narrow window.
        stiffness = problem.cohesive.stiffness
        window = 2.0 * problem.cohesive.residual_traction * (
            1.0 / stiffness + problem.matrix_compliance
        )
        if target < start or abs(target - start) <= max(window, 0.0):
            drop = (start - target) / (1.0 + problem.matrix_compliance * stiffness)
            return slip - drop
    if start > 0.0:
        return slip * (target / start)
    stretch = 1.0 + problem.matrix_compliance * problem.cohesive.stiffness
    return (target / stretch) * z / z[-1]


def _newton(
    problem: CordPullout,
    z: np.ndarray,
    slip: np.ndarray,
    slip_max: np.ndarray,
    end_slip: float,
    prescribed_interface: float | None = None,
) -> np.ndarray:
    unknown = slip[:-1].copy()
    unknown_count = unknown.size
    tolerance = 1e-8 * (2.0 * np.pi * problem.radius * problem.cohesive.peak_traction)
    for _ in range(40):
        residual, lower, diag, upper = _assemble(
            problem, z, unknown, slip_max, end_slip, prescribed_interface
        )
        scale = np.linalg.norm(residual) / np.sqrt(unknown_count)
        if scale <= tolerance:
            full = np.empty(z.size)
            full[:-1] = unknown
            if prescribed_interface is None:
                full[-1] = _end_interface_slip(problem, slip_max[-1], end_slip)
            else:
                full[-1] = prescribed_interface
            return full
        step = _solve_tridiagonal(lower, diag, upper, -residual)
        unknown = _line_search(
            problem, z, unknown, slip_max, end_slip, step, residual, prescribed_interface
        )
    raise PulloutSolverError("Newton iteration did not converge")


def _line_search(
    problem: CordPullout,
    z: np.ndarray,
    unknown: np.ndarray,
    slip_max: np.ndarray,
    end_slip: float,
    step: np.ndarray,
    residual: np.ndarray,
    prescribed_interface: float | None = None,
) -> np.ndarray:
    current = np.linalg.norm(residual)
    fraction = 1.0
    for _ in range(12):
        trial = unknown + fraction * step
        trial_residual, _, _, _ = _assemble(
            problem, z, trial, slip_max, end_slip, prescribed_interface
        )
        if np.linalg.norm(trial_residual) <= current * (1.0 - 1e-4 * fraction):
            return trial
        fraction *= 0.5
    return unknown + fraction * step


def _assemble(
    problem: CordPullout,
    z: np.ndarray,
    unknown: np.ndarray,
    slip_max: np.ndarray,
    end_slip: float,
    prescribed_interface: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if prescribed_interface is None:
        end_interface = _end_interface_slip(problem, slip_max[-1], end_slip)
    else:
        end_interface = prescribed_interface
    full = np.empty(z.size)
    full[:-1] = unknown
    full[-1] = end_interface
    traction, slope = problem.cohesive.response(full, slip_max)
    compliance = problem.matrix_compliance
    displacement = full + compliance * traction
    if prescribed_interface is None:
        displacement[-1] = end_slip
    displacement_slope = 1.0 + compliance * slope
    spacing = z[1] - z[0]
    coupling = problem.axial_stiffness / spacing**2
    interface = 2.0 * np.pi * problem.radius

    count = unknown.size
    residual = np.empty(count)
    lower = np.zeros(count)
    diag = np.empty(count)
    upper = np.zeros(count)
    residual[0] = (
        coupling * (2.0 * displacement[1] - 2.0 * displacement[0]) - interface * traction[0]
    )
    diag[0] = -2.0 * coupling * displacement_slope[0] - interface * slope[0]
    upper[0] = 2.0 * coupling * displacement_slope[1]

    for index in range(1, count):
        residual[index] = (
            coupling * (displacement[index - 1] - 2.0 * displacement[index] + displacement[index + 1])
            - interface * traction[index]
        )
        lower[index] = coupling * displacement_slope[index - 1]
        diag[index] = -2.0 * coupling * displacement_slope[index] - interface * slope[index]
        if index + 1 < count:
            upper[index] = coupling * displacement_slope[index + 1]
    return residual, lower, diag, upper


def _end_interface_slip(problem: CordPullout, slip_max_end: float, end_displacement: float) -> float:
    """Interface slip whose cord displacement ``δ + c τ(δ)`` equals the target.

    The map is not monotone once the cohesive slope is steeper than ``-1/c``.
    Each analytic branch is solved on its own, and the root nearest the
    committed slip is kept. Unloading a damaged point sticks at the interface
    stiffness before the friction reverses. Past the limit point the root is
    the open branch.
    """
    compliance = problem.matrix_compliance
    target = float(end_displacement)
    if compliance == 0.0:
        return target
    cohesive = problem.cohesive
    history = float(slip_max_end)
    memory = bound_inelastic()
    inelastic = float(memory[-1]) if memory is not None and memory.size else None
    candidates = _end_slip_candidates(cohesive, compliance, history, target, inelastic)
    if not candidates:
        raise PulloutSolverError("end displacement constraint did not converge")
    anchor = history if inelastic is None else inelastic
    return min(candidates, key=lambda slip: (abs(slip - anchor), slip))


def _traction_from_inelastic(
    cohesive: BilinearShearCohesive, slip: float, history: float, inelastic: float
) -> float:
    """Homogenized shear using the stored inelastic slip and frozen damage."""
    if history <= cohesive.delta_0:
        damage = 0.0
    elif history >= cohesive.delta_f:
        damage = 1.0
    else:
        span = cohesive.delta_f - cohesive.delta_0
        damage = (cohesive.delta_f / span) * (history - cohesive.delta_0) / history
    friction, _, _ = cohesive.coulomb(slip, inelastic)
    return (1.0 - damage) * cohesive.stiffness * slip + damage * float(np.asarray(friction).reshape(-1)[0])


def _accept_friction_roots(
    accept,
    compliance: float,
    stiffness: float,
    residual: float,
    damage: float,
    intact: float,
    history: float,
    target: float,
    inelastic: float | None,
) -> None:
    """Stick and sliding roots for a damaged end.

    Without a stored inelastic slip, stick is centered on the maximum slip
    after forward sliding. With one, the center is that stored slip, so a
    reload after reverse sliding sticks before it returns to ``+μp``.
    """
    if inelastic is None:
        stick = (target - compliance * damage * (residual - stiffness * history)) / (
            1.0 + compliance * stiffness
        )
        window = 2.0 * residual / stiffness
        if history - window <= stick < history:
            accept(stick, history - window, history)
        reverse = (target + compliance * damage * residual) / (
            1.0 + compliance * intact * stiffness
        )
        if reverse < history - window:
            accept(reverse, -math.inf, history - window)
        return
    half = residual / stiffness
    stick = (target + compliance * damage * stiffness * inelastic) / (
        1.0 + compliance * stiffness
    )
    if abs(stick - inelastic) <= half:
        accept(stick, inelastic - half, inelastic + half)
    upper = math.inf if damage == 1.0 else history
    forward = (target - compliance * damage * residual) / (
        1.0 + compliance * intact * stiffness
    )
    if inelastic + half <= forward <= upper + 1e-12:
        accept(forward, inelastic + half, upper)
    reverse = (target + compliance * damage * residual) / (
        1.0 + compliance * intact * stiffness
    )
    if reverse <= inelastic - half:
        accept(reverse, -math.inf, inelastic - half)


def _end_slip_candidates(
    cohesive: BilinearShearCohesive,
    compliance: float,
    history: float,
    target: float,
    inelastic: float | None = None,
) -> list[float]:
    stiffness = cohesive.stiffness
    residual = cohesive.residual_traction
    onset = cohesive.delta_0
    failure = cohesive.delta_f
    found: list[float] = []

    def accept(slip: float, lower: float, upper: float) -> None:
        if slip < lower - 1e-9 or slip > upper + 1e-9:
            return
        if inelastic is None or slip >= history:
            traction, _ = cohesive.response(slip, history)
            traction_value = float(np.asarray(traction).reshape(-1)[0])
        else:
            traction_value = _traction_from_inelastic(cohesive, slip, history, inelastic)
        mismatch = slip + compliance * traction_value - target
        if abs(mismatch) <= 1e-8 * max(1.0, abs(target)):
            found.append(float(slip))

    if history <= onset:
        accept(target / (1.0 + compliance * stiffness), 0.0, onset)
    if onset < history < failure:
        damage = (failure / (failure - onset)) * (history - onset) / history
        intact = 1.0 - damage
        if residual > 0.0:
            _accept_friction_roots(
                accept, compliance, stiffness, residual, damage, intact, history, target, inelastic
            )
        else:
            unloaded = target / (1.0 + compliance * intact * stiffness)
            if 0.0 <= unloaded < history:
                accept(unloaded, 0.0, history)
    if history >= failure and residual > 0.0:
        _accept_friction_roots(
            accept, compliance, stiffness, residual, 1.0, 0.0, history, target, inelastic
        )
    if history < failure:
        span = failure - onset
        ratio = failure / span
        curvature = 1.0 + compliance * stiffness * (1.0 - ratio)
        offset = compliance * stiffness * ratio * onset + compliance * residual * ratio
        pole = -compliance * residual * ratio * onset
        lower = max(onset, history)
        for slip in _quadratic_roots(curvature, offset - target, pole):
            if lower <= slip <= failure:
                accept(slip, lower, failure)
    opened = target - compliance * residual
    if opened >= max(failure, history) - 1e-9:
        accept(opened, max(failure, history), math.inf)
    return found


def _quadratic_roots(a: float, b: float, c: float) -> list[float]:
    if abs(a) <= 1e-14:
        if abs(b) <= 1e-14:
            return []
        return [-c / b]
    discriminant = b * b - 4.0 * a * c
    if discriminant < 0.0:
        return []
    root = math.sqrt(discriminant)
    return [(-b + root) / (2.0 * a), (-b - root) / (2.0 * a)]


def _solve_tridiagonal(
    lower: np.ndarray, diag: np.ndarray, upper: np.ndarray, rhs: np.ndarray
) -> np.ndarray:
    """Solve a tridiagonal system. ``upper[-1]`` and ``lower[0]`` are unused."""
    count = diag.size
    sweep_upper = np.empty(count)
    sweep_rhs = np.empty(count)
    if diag[0] == 0.0:
        raise PulloutSolverError("tangent matrix is singular")
    sweep_upper[0] = upper[0] / diag[0]
    sweep_rhs[0] = rhs[0] / diag[0]
    for index in range(1, count):
        denominator = diag[index] - lower[index] * sweep_upper[index - 1]
        if denominator == 0.0:
            raise PulloutSolverError("tangent matrix is singular")
        if index + 1 < count:
            sweep_upper[index] = upper[index] / denominator
        sweep_rhs[index] = (rhs[index] - lower[index] * sweep_rhs[index - 1]) / denominator
    solution = np.empty(count)
    solution[-1] = sweep_rhs[-1]
    for index in range(count - 2, -1, -1):
        solution[index] = sweep_rhs[index] - sweep_upper[index] * solution[index + 1]
    return solution


def _end_force(
    problem: CordPullout, z: np.ndarray, slip: np.ndarray, slip_max: np.ndarray
) -> float:
    """End force balancing the shear traction integrated along the embedment."""
    traction, _ = problem.cohesive.response(slip, slip_max)
    return float(np.trapezoid(2.0 * np.pi * problem.radius * traction, z))


def _arc_step(
    problem: CordPullout,
    z: np.ndarray,
    slip: np.ndarray,
    slip_max: np.ndarray,
    load: float,
    previous_increment: np.ndarray | None,
    step_length: float,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, float]:
    """One Crisfield step. Damage committed in ``slip_max`` stays fixed inside it."""
    residual, lower, diag, upper, load_pattern = _assemble_force(problem, z, slip, slip_max)
    tangent = _solve_tridiagonal(lower, diag, upper, load_pattern)
    direction = 1.0
    if previous_increment is not None and float(np.dot(tangent, previous_increment)) < 0.0:
        direction = -1.0
    tangent_norm = float(np.linalg.norm(tangent))
    if tangent_norm == 0.0 or not np.isfinite(tangent_norm):
        raise PulloutSolverError("arc-length tangent is undefined")
    load_increment = direction * step_length / tangent_norm
    increment = load_increment * tangent
    accumulated_load = load_increment
    tolerance = 1e-8 * (2.0 * np.pi * problem.radius * problem.cohesive.peak_traction)
    first_residual = None

    for iteration in range(1, 26):
        trial = slip + increment
        if not np.isfinite(trial).all() or float(np.max(np.abs(trial))) > 1.0e6:
            raise PulloutSolverError("arc-length trial slip left the working range")
        residual, lower, diag, upper, load_pattern = _assemble_force(problem, z, trial, slip_max)
        residual = residual - (load + accumulated_load) * load_pattern
        residual_norm = float(np.linalg.norm(residual))
        scale = max(1.0, abs(load + accumulated_load) * float(np.linalg.norm(load_pattern)))
        if residual_norm <= tolerance * scale:
            updated_max = np.maximum(slip_max, trial)
            problem.cohesive.commit_inelastic(trial)
            displacement = _cord_displacement(problem, trial, updated_max)[-1]
            return trial, updated_max, load + accumulated_load, increment, float(displacement)
        if not np.isfinite(residual_norm):
            raise PulloutSolverError("arc-length residual is not finite")
        if first_residual is None:
            first_residual = residual_norm
        elif residual_norm > 1.0e6 * max(first_residual, tolerance):
            raise PulloutSolverError("arc-length residual diverged")
        elif iteration > 5 and residual_norm > 1.0e3 * max(first_residual, tolerance):
            raise PulloutSolverError("arc-length residual diverged")

        particular = _solve_tridiagonal(lower, diag, upper, -residual)
        load_tangent = _solve_tridiagonal(lower, diag, upper, load_pattern)
        base = increment + particular
        quadratic_a = float(np.dot(load_tangent, load_tangent))
        quadratic_b = 2.0 * float(np.dot(base, load_tangent))
        quadratic_c = float(np.dot(base, base)) - step_length * step_length
        if quadratic_a == 0.0:
            raise PulloutSolverError("arc-length constraint has no load sensitivity")
        discriminant = quadratic_b * quadratic_b - 4.0 * quadratic_a * quadratic_c
        if discriminant < -1e-10 * max(1.0, quadratic_b * quadratic_b):
            raise PulloutSolverError("arc-length constraint has no real step")
        root = math.sqrt(max(discriminant, 0.0))
        first = (-quadratic_b + root) / (2.0 * quadratic_a)
        second = (-quadratic_b - root) / (2.0 * quadratic_a)
        first_step = base + first * load_tangent
        second_step = base + second * load_tangent
        if float(np.dot(first_step, increment)) >= float(np.dot(second_step, increment)):
            increment = first_step
            accumulated_load += first
        else:
            increment = second_step
            accumulated_load += second
    raise PulloutSolverError("arc-length iteration did not converge")


def _assemble_force(
    problem: CordPullout, z: np.ndarray, slip: np.ndarray, slip_max: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strong-form residual with the loaded-end force left for the load factor.

    A ghost node outside the loaded end imposes ``EA u' = F``. The returned
    load pattern is the derivative of that residual with respect to ``F``.
    """
    displacement, displacement_slope, traction, slope, coupling, interface, spacing = _kinematics(
        problem, slip, slip_max, z
    )
    count = slip.size
    residual = np.empty(count)
    lower = np.zeros(count)
    diag = np.empty(count)
    upper = np.zeros(count)
    residual[0] = (
        coupling * (2.0 * displacement[1] - 2.0 * displacement[0]) - interface * traction[0]
    )
    diag[0] = -2.0 * coupling * displacement_slope[0] - interface * slope[0]
    upper[0] = 2.0 * coupling * displacement_slope[1]
    for index in range(1, count - 1):
        residual[index] = (
            coupling * (displacement[index - 1] - 2.0 * displacement[index] + displacement[index + 1])
            - interface * traction[index]
        )
        lower[index] = coupling * displacement_slope[index - 1]
        diag[index] = -2.0 * coupling * displacement_slope[index] - interface * slope[index]
        upper[index] = coupling * displacement_slope[index + 1]
    residual[-1] = (
        coupling * 2.0 * (displacement[-2] - displacement[-1]) - interface * traction[-1]
    )
    lower[-1] = 2.0 * coupling * displacement_slope[-2]
    diag[-1] = -2.0 * coupling * displacement_slope[-1] - interface * slope[-1]
    load_pattern = np.zeros(count)
    load_pattern[-1] = -2.0 / spacing
    return residual, lower, diag, upper, load_pattern


def _kinematics(
    problem: CordPullout, slip: np.ndarray, slip_max: np.ndarray, z: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    traction, slope = problem.cohesive.response(slip, slip_max)
    compliance = problem.matrix_compliance
    displacement = slip + compliance * traction
    displacement_slope = 1.0 + compliance * slope
    spacing = float(z[1] - z[0])
    coupling = problem.axial_stiffness / spacing**2
    interface = 2.0 * np.pi * problem.radius
    return displacement, displacement_slope, traction, slope, coupling, interface, spacing


def _cord_displacement(problem: CordPullout, slip: np.ndarray, slip_max: np.ndarray) -> np.ndarray:
    traction, _ = problem.cohesive.response(slip, slip_max)
    return slip + problem.matrix_compliance * traction


def _debond_length(problem: CordPullout, z: np.ndarray, slip_max: np.ndarray) -> float:
    """Length of the fully failed wake, measured to the slip ``δf`` front.

    The front is the linear interpolate between the last node still short of
    full separation and the first node that has reached it. Counting whole
    elements would treat that partially failed interval as wake.
    """
    failure = problem.cohesive.delta_f
    failed = slip_max >= failure
    if not np.any(failed):
        return 0.0
    index = z.size - 1
    while index >= 0 and failed[index]:
        index -= 1
    if index < 0:
        return float(z[-1] - z[0])
    gap = float(slip_max[index + 1] - slip_max[index])
    if gap <= 0.0:
        front = float(z[index + 1])
    else:
        fraction = (failure - float(slip_max[index])) / gap
        front = float(z[index] + fraction * (z[index + 1] - z[index]))
    return float(z[-1] - front)
