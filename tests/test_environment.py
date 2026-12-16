import numpy as np
import pytest

from cord_debond.environment import (
    CORD_RADIUS,
    EMBEDDED_LENGTH,
    FRICTION_COEFFICIENT,
    MATRIX_OUTER_RADIUS_MM,
    ServiceCondition,
    cord_modulus,
    interface_at,
    make_pullout,
    rubber_shear_modulus,
    wake_force_gradient,
)
from cord_debond.pullout import (
    CordPullout,
    _end_interface_slip,
    debonding_slip,
    elastic_end_force,
    fully_slid_slip,
    local_map_peak,
    matrix_compliance,
    propagation_force,
    propagating_wake_slip,
    snapback_slip,
    softening_slip,
    solve_arc_length,
    steady_front_distance,
    solve_interface_slip,
    solve_pullout,
    reload_wake_slip,
    reverse_wake_slip,
    stick_reload_slip,
    stick_reverse_slip,
)


def test_reference_condition_keeps_the_baseline_propagation_force():
    problem = make_pullout()
    assert problem.cohesive.residual_traction == 0.0
    np.testing.assert_allclose(problem.cohesive.excess_peak, 12.0)
    np.testing.assert_allclose(propagation_force(problem), 326.4838855621592, rtol=1e-6)


def test_hotter_interface_has_less_fracture_energy_and_a_lower_propagation_force():
    cool = make_pullout(ServiceCondition(temperature_c=25.0))
    hot = make_pullout(ServiceCondition(temperature_c=100.0))
    assert hot.cohesive.fracture_energy < cool.cohesive.fracture_energy
    assert propagation_force(hot) < propagation_force(cool)


def test_humidity_scales_cohesive_strength_and_not_friction():
    dry = interface_at(ServiceCondition())
    wet = interface_at(ServiceCondition(relative_humidity=1.0, pressure_mpa=2.0))
    pressed = interface_at(ServiceCondition(pressure_mpa=2.0))
    assert wet.excess_peak < dry.excess_peak
    assert wet.residual_traction == pressed.residual_traction
    assert wet.residual_traction == FRICTION_COEFFICIENT * 2.0


def test_rubber_annulus_uses_chen_compliance_and_softens_when_hot_or_wet():
    reference = ServiceCondition()
    cool = make_pullout(reference)
    hot = make_pullout(ServiceCondition(temperature_c=100.0))
    wet = make_pullout(ServiceCondition(relative_humidity=1.0))
    expected = matrix_compliance(
        CORD_RADIUS, MATRIX_OUTER_RADIUS_MM, rubber_shear_modulus(reference)
    )
    np.testing.assert_allclose(cool.matrix_compliance, expected)
    assert expected == matrix_compliance(CORD_RADIUS, 1.0, 2.0)
    assert hot.matrix_compliance > cool.matrix_compliance
    assert wet.matrix_compliance > cool.matrix_compliance


def test_rubber_shear_stays_elastic_then_pulls_out():
    problem = make_pullout(n_nodes=81)
    curve = solve_pullout(problem, np.array([1.0, 3.0]))
    assert curve.debond_length[0] == 0.0
    np.testing.assert_allclose(curve.force[0], elastic_end_force(problem, 1.0), rtol=2e-3)
    assert curve.debond_length[1] == problem.length
    assert curve.force[1] == 0.0


def test_interface_slip_control_traces_the_rubber_snap_back():
    problem = make_pullout(n_nodes=81)
    onset = problem.cohesive.delta_0
    curve = solve_interface_slip(problem, np.array([onset, 0.02, 0.06]))
    np.testing.assert_allclose(curve.force[0], elastic_end_force(problem, curve.end_slip[0]), rtol=2e-3)
    assert curve.force[0] > 1_200.0
    assert curve.end_slip[0] > curve.end_slip[1] > curve.end_slip[2]
    assert curve.force[0] > curve.force[1] > curve.force[2]
    assert curve.force[2] < 0.5 * curve.force[0]
    assert curve.slip[-1] == pytest.approx(0.06)
    assert curve.slip[: curve.slip.size // 2].max() < curve.slip[-1]


def test_snap_back_force_agrees_on_a_finer_mesh():
    forces = []
    for n_nodes in (81, 161):
        problem = make_pullout(n_nodes=n_nodes)
        curve = solve_interface_slip(problem, np.array([problem.cohesive.delta_0, 0.03]))
        assert curve.slip[: curve.slip.size // 2].max() < curve.slip[-1]
        forces.append(curve.force)
    np.testing.assert_allclose(forces[0], forces[1], rtol=1e-3)


def test_fully_failed_end_can_reverse_through_zero_slip():
    problem = make_pullout(ServiceCondition(pressure_mpa=8.0), n_nodes=21)
    law = problem.cohesive
    history = law.delta_f + 0.1
    target = -0.5
    slip = _end_interface_slip(problem, history, target)
    assert slip < 0.0
    np.testing.assert_allclose(slip, target + problem.matrix_compliance * law.residual_traction, rtol=1e-8)
    traction, _ = law.response(slip, history)
    np.testing.assert_allclose(traction, -law.residual_traction, atol=1e-8)


def test_damaged_end_unloads_by_sticking_then_reverse_sliding():
    problem = make_pullout(ServiceCondition(pressure_mpa=8.0), n_nodes=21)
    law = problem.cohesive
    compliance = problem.matrix_compliance
    history = 0.01
    current = history + compliance * float(law.envelope(history))
    stuck = _end_interface_slip(problem, history, current - 1.0e-4)
    window = 2.0 * law.residual_traction / law.stiffness
    assert history - window < stuck < history
    np.testing.assert_allclose(
        history - stuck, 1.0e-4 / (1.0 + compliance * law.stiffness), rtol=1e-4
    )
    reversed_slip = _end_interface_slip(problem, history, current - 1.2)
    assert 0.0 <= reversed_slip < history - window
    traction, _ = law.response(reversed_slip, history)
    np.testing.assert_allclose(
        reversed_slip + compliance * float(traction), current - 1.2, rtol=1e-6
    )


def test_unloading_a_propagating_wake_reverses_from_the_loaded_end():
    conditions = (
        ServiceCondition(pressure_mpa=4.0),
        ServiceCondition(temperature_c=100.0, relative_humidity=0.8, pressure_mpa=4.0),
    )
    for condition in conditions:
        law = interface_at(condition)
        problem = CordPullout(
            length=EMBEDDED_LENGTH,
            radius=CORD_RADIUS,
            axial_stiffness=cord_modulus(condition) * np.pi * CORD_RADIUS**2,
            cohesive=law,
            n_nodes=161,
        )
        loaded_end = 0.25
        released = solve_pullout(problem, np.array([loaded_end, 0.248]))
        assert released.debond_length[0] > 5.0
        np.testing.assert_allclose(released.debond_length[1], released.debond_length[0], atol=1e-8)
        expected = reverse_wake_slip(problem, loaded_end, 0.248, released.z)
        wake = np.isfinite(expected)
        np.testing.assert_allclose(released.slip[wake], expected[wake], atol=1e-5)
        assert released.force[1] < released.force[0]
        cap = 2.0 * law.residual_traction / law.stiffness
        held = solve_pullout(problem, np.array([loaded_end, loaded_end - 0.5 * cap]))
        stuck = reverse_wake_slip(problem, loaded_end, loaded_end - 0.5 * cap, held.z)
        stuck_wake = np.isfinite(stuck)
        np.testing.assert_allclose(held.slip[stuck_wake], stuck[stuck_wake], atol=1e-5)
        assert held.force[1] < held.force[0]


def test_reloading_a_reversed_wake_sticks_on_the_sinh_increment():
    conditions = (
        ServiceCondition(pressure_mpa=4.0),
        ServiceCondition(temperature_c=100.0, relative_humidity=0.8, pressure_mpa=4.0),
    )
    for condition in conditions:
        law = interface_at(condition)
        problem = CordPullout(
            length=EMBEDDED_LENGTH,
            radius=CORD_RADIUS,
            axial_stiffness=cord_modulus(condition) * np.pi * CORD_RADIUS**2,
            cohesive=law,
            n_nodes=161,
        )
        cap = 2.0 * law.residual_traction / law.stiffness
        released = 0.248
        reloaded_end = released + 0.5 * cap
        curve = solve_pullout(problem, np.array([0.25, released, reloaded_end]))
        expected = reload_wake_slip(problem, 0.25, released, reloaded_end, curve.z)
        wake = np.isfinite(expected)
        np.testing.assert_allclose(curve.slip[wake], expected[wake], atol=1e-5)
        assert curve.force[1] < curve.force[2] < curve.force[0]
        np.testing.assert_allclose(curve.debond_length[-1], curve.debond_length[0], atol=1e-8)


def test_reloading_a_stuck_wake_follows_the_hyperbolic_increment():
    pressed = ServiceCondition(pressure_mpa=8.0)
    hot_wet = ServiceCondition(temperature_c=100.0, relative_humidity=0.8, pressure_mpa=4.0)
    for condition in (pressed, hot_wet):
        problem = make_pullout(condition, n_nodes=41)
        mixed = solve_pullout(problem, np.array([3.0, 2.0, 2.02]))
        assert mixed.force[1] < mixed.force[2] < mixed.force[0]
        expected = stick_reload_slip(problem, 3.0, 2.0, 2.02, mixed.z)
        np.testing.assert_allclose(mixed.slip, expected, atol=1e-5)
        reverse = fully_slid_slip(problem, 2.02, mixed.z, forward=False)
        assert np.max(np.abs(mixed.slip - reverse)) > 1e-3
        pure = solve_pullout(problem, np.array([3.0, 2.95, 2.97]))
        np.testing.assert_allclose(
            pure.slip, stick_reload_slip(problem, 3.0, 2.95, 2.97, pure.z), atol=1e-5
        )
        np.testing.assert_allclose(
            pure.slip, stick_reverse_slip(problem, 3.0, 2.97, pure.z), atol=1e-5
        )


def test_partial_unload_matches_the_stick_reverse_front():
    pressed = ServiceCondition(pressure_mpa=8.0)
    hot_wet = ServiceCondition(temperature_c=100.0, relative_humidity=0.8, pressure_mpa=4.0)
    for condition in (pressed, hot_wet):
        problem = make_pullout(condition, n_nodes=41)
        curve = solve_pullout(problem, np.array([3.0, 2.0]))
        expected = stick_reverse_slip(problem, 3.0, 2.0, curve.z)
        np.testing.assert_allclose(curve.slip, expected, atol=1e-5)
        assert np.min(expected) < np.max(expected)


def test_reloading_after_reversal_sticks_before_sliding_forward():
    pressed = ServiceCondition(pressure_mpa=8.0)
    hot_wet = ServiceCondition(temperature_c=100.0, relative_humidity=0.8, pressure_mpa=4.0)
    for condition in (pressed, hot_wet):
        problem = make_pullout(condition, n_nodes=41)
        stuck = solve_pullout(problem, np.array([3.0, 1.0, 1.02]))
        assert stuck.force[1] < stuck.force[2] < 0.0
        shift = 0.02 / (1.0 + problem.matrix_compliance * problem.cohesive.stiffness)
        expected = fully_slid_slip(problem, 1.0, stuck.z, forward=False) + shift
        np.testing.assert_allclose(stuck.slip, expected, atol=1e-5)
        restored = solve_pullout(problem, np.array([3.0, 1.0, 3.0]))
        np.testing.assert_allclose(
            restored.slip, fully_slid_slip(problem, 3.0, restored.z), rtol=1e-8, atol=1e-8
        )


def test_unloading_a_slid_cord_sticks_then_reverses_the_parabola():
    pressed = ServiceCondition(pressure_mpa=8.0)
    hot_wet = ServiceCondition(temperature_c=100.0, relative_humidity=0.8, pressure_mpa=4.0)
    for condition in (pressed, hot_wet):
        problem = make_pullout(condition, n_nodes=41)
        held = solve_pullout(problem, np.array([3.0, 2.9]))
        assert held.force[0] > held.force[1] > 0.0
        drop = 0.1 / (1.0 + problem.matrix_compliance * problem.cohesive.stiffness)
        forward_end = fully_slid_slip(problem, 3.0, held.z)[-1]
        np.testing.assert_allclose(held.slip[-1], forward_end - drop, rtol=1e-3, atol=1e-5)
        released = solve_pullout(problem, np.array([3.0, 1.0]))
        expected = fully_slid_slip(problem, 1.0, released.z, forward=False)
        np.testing.assert_allclose(released.slip, expected, rtol=1e-8, atol=1e-8)
        wake = -wake_force_gradient(condition) * problem.length
        np.testing.assert_allclose(released.force[-1], wake, rtol=1e-6)


def test_fully_slid_profile_follows_the_residual_parabola():
    hot_wet = ServiceCondition(temperature_c=100.0, relative_humidity=0.8, pressure_mpa=4.0)
    pressed = ServiceCondition(pressure_mpa=8.0)
    for condition in (pressed, hot_wet):
        problem = make_pullout(condition, n_nodes=81)
        curve = solve_pullout(problem, np.array([3.0]))
        expected = fully_slid_slip(problem, 3.0, curve.z)
        assert np.min(expected) > problem.cohesive.delta_f
        np.testing.assert_allclose(curve.slip, expected, rtol=1e-8, atol=1e-8)


def test_friction_shifts_the_soft_rubber_displacement_limit():
    dry = make_pullout(n_nodes=81)
    pressed = make_pullout(ServiceCondition(pressure_mpa=8.0), n_nodes=81)
    hot = make_pullout(
        ServiceCondition(temperature_c=100.0, pressure_mpa=8.0, relative_humidity=0.8),
        n_nodes=81,
    )
    dry_limit, dry_slip = local_map_peak(dry)
    pressed_limit, pressed_slip = local_map_peak(pressed)
    hot_limit, hot_slip = local_map_peak(hot)
    onset = dry.cohesive.delta_0 * (1.0 + dry.matrix_compliance * dry.cohesive.stiffness)
    np.testing.assert_allclose(dry_limit, onset, rtol=1e-4)
    np.testing.assert_allclose(dry_slip, dry.cohesive.delta_0, rtol=1e-3)
    assert pressed_limit > onset
    assert pressed_slip > pressed.cohesive.delta_0
    assert hot_slip > hot.cohesive.delta_0
    assert hot_limit != pytest.approx(pressed_limit, rel=1e-3)

    attached = solve_pullout(pressed, np.array([0.99 * pressed_limit]))
    assert attached.debond_length.item() == 0.0
    assert attached.slip[-1] < 2.0 * pressed_slip
    released = solve_pullout(pressed, np.array([pressed_limit + 0.15]))
    assert released.debond_length.item() == pressed.length
    expected = wake_force_gradient(ServiceCondition(pressure_mpa=8.0)) * pressed.length
    np.testing.assert_allclose(released.force[-1], expected, rtol=1e-6)


def test_heat_and_pressure_move_the_ordered_snap_back_branch():
    cool = make_pullout(n_nodes=81)
    hot = make_pullout(ServiceCondition(temperature_c=100.0), n_nodes=81)
    pressed = make_pullout(ServiceCondition(pressure_mpa=8.0), n_nodes=81)
    cool_curve = solve_interface_slip(cool, np.array([cool.cohesive.delta_0, 0.02]))
    hot_curve = solve_interface_slip(hot, np.array([hot.cohesive.delta_0, 0.02]))
    pressed_curve = solve_interface_slip(pressed, np.array([pressed.cohesive.delta_0, 0.02]))
    assert hot_curve.force[0] < cool_curve.force[0]
    np.testing.assert_allclose(pressed_curve.force[0], cool_curve.force[0], rtol=1e-3)
    assert pressed_curve.force[1] > cool_curve.force[1]
    for curve in (cool_curve, hot_curve, pressed_curve):
        assert curve.slip[: curve.slip.size // 2].max() < curve.slip[-1]


def test_pressure_leaves_friction_after_the_rubber_snap():
    condition = ServiceCondition(pressure_mpa=8.0)
    problem = make_pullout(condition, n_nodes=81)
    curve = solve_pullout(problem, np.array([3.0]))
    assert curve.debond_length[-1] == problem.length
    expected = wake_force_gradient(condition) * problem.length
    np.testing.assert_allclose(curve.force[-1], expected, rtol=1e-6)


def test_friction_stores_matrix_shear_at_the_propagating_front():
    hot = ServiceCondition(temperature_c=100.0, relative_humidity=0.8, pressure_mpa=4.0)
    cases = (
        (interface_at(ServiceCondition(pressure_mpa=4.0)), 200_000.0, 160.0),
        (interface_at(hot), cord_modulus(hot), 200.0),
    )
    for law, modulus, length in cases:
        shared = dict(
            length=length,
            radius=CORD_RADIUS,
            axial_stiffness=modulus * np.pi * CORD_RADIUS**2,
            cohesive=law,
            n_nodes=201,
        )
        rigid = CordPullout(**shared)
        compliant = CordPullout(**shared, matrix_compliance=0.004)
        assert propagation_force(compliant) > propagation_force(rigid)
        curve = solve_pullout(compliant, np.linspace(0.08, 0.40, 7))
        wake = 2.0 * np.pi * CORD_RADIUS * law.residual_traction
        propagating = (curve.debond_length > 8.0) & (curve.debond_length < 0.45 * length)
        assert np.count_nonzero(propagating) >= 3
        tip = curve.force[propagating] - wake * curve.debond_length[propagating]
        measured = float(np.median(tip))
        np.testing.assert_allclose(measured, propagation_force(compliant), rtol=3.0e-3)
        assert abs(measured - propagation_force(compliant)) < abs(measured - propagation_force(rigid))


def test_compliant_wake_follows_the_propagation_parabola():
    hot = ServiceCondition(temperature_c=100.0, relative_humidity=0.8, pressure_mpa=4.0)
    cases = (
        (interface_at(ServiceCondition(pressure_mpa=4.0)), 200_000.0, 160.0),
        (interface_at(hot), cord_modulus(hot), 200.0),
    )
    for law, modulus, length in cases:
        problem = CordPullout(
            length=length,
            radius=CORD_RADIUS,
            axial_stiffness=modulus * np.pi * CORD_RADIUS**2,
            cohesive=law,
            n_nodes=401,
            matrix_compliance=0.004,
        )
        end = 0.35
        curve = solve_pullout(problem, np.array([end]))
        expected = propagating_wake_slip(problem, end, curve.z)
        wake = np.isfinite(expected)
        assert np.count_nonzero(wake) > 20
        assert np.count_nonzero(~wake) > 20
        np.testing.assert_allclose(curve.slip[wake], expected[wake], atol=5e-5)
        np.testing.assert_allclose(
            curve.slip[-1] + problem.matrix_compliance * law.residual_traction, end, rtol=1e-6
        )


def test_compliant_process_zone_follows_the_cord_energy_integral():
    hot = ServiceCondition(temperature_c=100.0, relative_humidity=0.8, pressure_mpa=4.0)
    cases = (
        (interface_at(ServiceCondition(pressure_mpa=4.0)), 200_000.0, 160.0),
        (interface_at(hot), cord_modulus(hot), 200.0),
    )
    for law, modulus, length in cases:
        problem = CordPullout(
            length=length,
            radius=CORD_RADIUS,
            axial_stiffness=modulus * np.pi * CORD_RADIUS**2,
            cohesive=law,
            n_nodes=401,
            matrix_compliance=0.004,
        )
        curve = solve_pullout(problem, np.array([0.35]))
        front = problem.length - float(curve.debond_length[0])
        zone = np.flatnonzero(
            (curve.z < front) & (curve.slip > 0.2 * law.delta_0) & (curve.slip < law.delta_f)
        )
        assert zone.size > 20
        chosen = zone[:: max(1, zone.size // 12)]
        distance = np.array(
            [steady_front_distance(problem, float(curve.slip[index])) for index in chosen]
        )
        np.testing.assert_allclose(
            np.diff(curve.z[chosen]), distance[:-1] - distance[1:], atol=0.01
        )


def test_steady_process_zone_follows_the_energy_quadrature():
    conditions = (
        ServiceCondition(pressure_mpa=4.0),
        ServiceCondition(temperature_c=100.0, relative_humidity=0.8, pressure_mpa=4.0),
    )
    for condition in conditions:
        law = interface_at(condition)
        problem = CordPullout(
            length=EMBEDDED_LENGTH,
            radius=CORD_RADIUS,
            axial_stiffness=cord_modulus(condition) * np.pi * CORD_RADIUS**2,
            cohesive=law,
            n_nodes=401,
        )
        curve = solve_pullout(problem, np.array([0.22]))
        front = problem.length - float(curve.debond_length[0])
        assert front < problem.length - 5.0
        zone = (curve.z < front) & (curve.slip > 0.2 * law.delta_0) & (curve.slip < law.delta_f)
        assert np.count_nonzero(zone) > 20
        distance = np.array([steady_front_distance(problem, float(value)) for value in curve.slip[zone]])
        np.testing.assert_allclose(front - curve.z[zone], distance, atol=0.01)


def test_compliant_softening_matches_the_series_bilinear_field():
    conditions = (
        ServiceCondition(),
        ServiceCondition(temperature_c=100.0, relative_humidity=0.8),
    )
    for condition in conditions:
        law = interface_at(condition)
        span = law.delta_f - law.delta_0
        compliance = 0.5 * span / law.excess_peak
        problem = CordPullout(
            length=EMBEDDED_LENGTH,
            radius=CORD_RADIUS,
            axial_stiffness=cord_modulus(condition) * np.pi * CORD_RADIUS**2,
            cohesive=law,
            n_nodes=201,
            matrix_compliance=compliance,
        )
        onset_cord = law.delta_0 * (1.0 + compliance * law.stiffness)
        end = 0.5 * (onset_cord + law.delta_f)
        curve = solve_pullout(problem, np.array([end]))
        expected = softening_slip(problem, end, curve.z)
        np.testing.assert_allclose(curve.slip, expected, atol=1e-5)
        assert curve.slip[0] < law.delta_0 < curve.slip[-1] < law.delta_f
        traction = law.envelope(expected)
        integrated = float(np.trapezoid(2.0 * np.pi * problem.radius * traction, curve.z))
        np.testing.assert_allclose(curve.force[0], integrated, rtol=1e-3)


def test_debonding_matches_the_series_bilinear_front():
    conditions = (
        ServiceCondition(),
        ServiceCondition(temperature_c=100.0, relative_humidity=0.8),
    )
    for condition in conditions:
        law = interface_at(condition)
        span = law.delta_f - law.delta_0
        softening_slope = law.excess_peak / span
        for compliance in (0.0, 0.5 * span / law.excess_peak):
            problem = CordPullout(
                length=EMBEDDED_LENGTH,
                radius=CORD_RADIUS,
                axial_stiffness=cord_modulus(condition) * np.pi * CORD_RADIUS**2,
                cohesive=law,
                n_nodes=201,
                matrix_compliance=compliance,
            )
            flat = 1.0 - compliance * softening_slope
            opening = span - compliance * law.excess_peak
            gamma = np.sqrt(
                2.0 * np.pi * problem.radius * softening_slope / (problem.axial_stiffness * flat)
            )
            quarter = 0.5 * np.pi / gamma
            end_max = law.delta_f + gamma * opening * (problem.length - quarter)
            end = 0.5 * (law.delta_f + float(end_max))
            curve = solve_pullout(problem, np.array([end]))
            expected = debonding_slip(problem, end, curve.z)
            np.testing.assert_allclose(curve.slip, expected, atol=1e-5)
            assert curve.slip[0] < law.delta_0 < law.delta_f < curve.slip[-1]
            np.testing.assert_allclose(curve.slip[-1], end, rtol=1e-6)
            traction = law.envelope(expected)
            integrated = float(np.trapezoid(2.0 * np.pi * problem.radius * traction, curve.z))
            np.testing.assert_allclose(curve.force[0], integrated, rtol=1e-3)
            if compliance > 0.0:
                further = float(end_max) + 0.04 * (float(end_max) - law.delta_f)
                further_curve = solve_pullout(problem, np.array([further]))
                np.testing.assert_allclose(
                    further_curve.slip,
                    debonding_slip(problem, further, further_curve.z),
                    atol=5e-5,
                )


def test_arc_length_follows_the_descending_debonding_branch():
    cases = (
        (ServiceCondition(), 0.2, 46),
        (ServiceCondition(temperature_c=100.0, relative_humidity=0.8), 0.05, 63),
    )
    for condition, step, steps in cases:
        law = interface_at(condition)
        span = law.delta_f - law.delta_0
        compliance = 0.5 * span / law.excess_peak
        problem = CordPullout(
            length=EMBEDDED_LENGTH,
            radius=CORD_RADIUS,
            axial_stiffness=cord_modulus(condition) * np.pi * CORD_RADIUS**2,
            cohesive=law,
            n_nodes=121,
            matrix_compliance=compliance,
        )
        curve = solve_arc_length(problem, step_length=step, n_steps=steps)
        end = float(curve.end_slip[-1])
        expected = debonding_slip(problem, end, curve.z, descending=True)
        np.testing.assert_allclose(curve.slip, expected, atol=1e-4)
        ascending = debonding_slip(problem, end, curve.z)
        assert float(np.max(np.abs(curve.slip - ascending))) > 0.01
        assert curve.slip[0] < law.delta_0 < law.delta_f < curve.slip[-1]
        traction = law.envelope(expected)
        integrated = float(np.trapezoid(2.0 * np.pi * problem.radius * traction, curve.z))
        np.testing.assert_allclose(curve.force[-1], integrated, rtol=1e-3, atol=0.05)


def test_arc_length_snap_back_follows_the_compliant_quarter_wave():
    cases = (
        (ServiceCondition(), 52),
        (ServiceCondition(temperature_c=100.0, relative_humidity=0.8), 42),
    )
    for condition, steps in cases:
        law = interface_at(condition)
        span = law.delta_f - law.delta_0
        softening_slope = law.excess_peak / span
        compliance = 0.5 * span / law.excess_peak
        flat = 1.0 - compliance * softening_slope
        problem = CordPullout(
            length=EMBEDDED_LENGTH,
            radius=CORD_RADIUS,
            axial_stiffness=cord_modulus(condition) * np.pi * CORD_RADIUS**2,
            cohesive=law,
            n_nodes=121,
            matrix_compliance=compliance,
        )
        curve = solve_arc_length(problem, step_length=0.2, n_steps=steps)
        gamma = np.sqrt(
            2.0 * np.pi * problem.radius * softening_slope / (problem.axial_stiffness * flat)
        )
        zone = 0.5 * np.pi / gamma
        opening = span * flat
        lever = problem.length - zone
        end = float(curve.end_slip[-1])
        fraction = (end - law.delta_f) / (gamma * lever * opening)
        assert 0.2 < fraction < 0.95
        np.testing.assert_allclose(curve.slip, snapback_slip(problem, end, curve.z), atol=5e-5)
        np.testing.assert_allclose(curve.debond_length[-1], lever, atol=1.0)
        peak = int(np.argmax(curve.end_slip))
        transition = law.delta_f + opening * gamma * lever
        branch = (np.arange(curve.end_slip.size) >= peak) & (curve.end_slip > law.delta_f) & (
            curve.end_slip < transition
        )
        assert np.count_nonzero(branch) >= 3
        predicted = problem.axial_stiffness * (curve.end_slip[branch] - law.delta_f) / lever
        np.testing.assert_allclose(curve.force[branch], predicted, rtol=1e-3, atol=0.05)


def test_arc_length_snap_back_follows_the_bilinear_quarter_wave():
    cases = (
        (ServiceCondition(), 32),
        (ServiceCondition(temperature_c=100.0, relative_humidity=0.8), 16),
    )
    for condition, steps in cases:
        law = interface_at(condition)
        problem = CordPullout(
            length=EMBEDDED_LENGTH,
            radius=CORD_RADIUS,
            axial_stiffness=cord_modulus(condition) * np.pi * CORD_RADIUS**2,
            cohesive=law,
            n_nodes=121,
        )
        curve = solve_arc_length(problem, step_length=0.2, n_steps=steps)
        span = law.delta_f - law.delta_0
        gamma = np.sqrt(
            2.0 * np.pi * problem.radius * law.excess_peak / (problem.axial_stiffness * span)
        )
        zone = 0.5 * np.pi / gamma
        lever = problem.length - zone
        end = float(curve.end_slip[-1])
        fraction = (end - law.delta_f) / (gamma * lever * span)
        assert 0.2 < fraction < 0.95
        np.testing.assert_allclose(curve.slip, snapback_slip(problem, end, curve.z), atol=5e-5)
        np.testing.assert_allclose(curve.debond_length[-1], lever, atol=1.0)
        peak = int(np.argmax(curve.end_slip))
        after_peak = np.arange(curve.end_slip.size) >= peak
        branch = (
            after_peak
            & (curve.end_slip > law.delta_f)
            & (curve.end_slip < law.delta_f + span * gamma * lever)
        )
        assert np.count_nonzero(branch) >= 3
        predicted = problem.axial_stiffness * (curve.end_slip[branch] - law.delta_f) / lever
        np.testing.assert_allclose(curve.force[branch], predicted, rtol=1e-3, atol=0.05)


def test_temperature_humidity_and_pressure_share_one_steady_front():
    condition = ServiceCondition(temperature_c=100.0, pressure_mpa=4.0, relative_humidity=0.8)
    problem = CordPullout(
        length=EMBEDDED_LENGTH,
        radius=CORD_RADIUS,
        axial_stiffness=cord_modulus(condition) * np.pi * CORD_RADIUS**2,
        cohesive=interface_at(condition),
        n_nodes=161,
    )
    curve = solve_pullout(problem, np.linspace(0.16, 0.28, 4))
    assert np.all(curve.debond_length > 8.0)
    tip = curve.force - wake_force_gradient(condition) * curve.debond_length
    expected = propagation_force(problem)
    assert np.max(np.abs(tip - expected) / expected) < 0.02


def test_friction_wake_raises_the_end_force_with_debond_length():
    condition = ServiceCondition(pressure_mpa=4.0)
    problem = CordPullout(
        length=EMBEDDED_LENGTH,
        radius=CORD_RADIUS,
        axial_stiffness=cord_modulus(condition) * np.pi * CORD_RADIUS**2,
        cohesive=interface_at(condition),
        n_nodes=201,
    )
    curve = solve_pullout(problem, np.linspace(0.0, 0.30, 13))
    propagating = (curve.debond_length > 10.0) & (curve.debond_length < 35.0)
    assert np.any(propagating)
    wake = wake_force_gradient(condition) * curve.debond_length[propagating]
    tip = curve.force[propagating] - wake
    expected = propagation_force(problem)
    assert np.max(np.abs(tip - expected) / expected) < 0.02
    np.testing.assert_allclose(
        wake_force_gradient(condition),
        2.0 * np.pi * CORD_RADIUS * FRICTION_COEFFICIENT * 4.0,
    )
