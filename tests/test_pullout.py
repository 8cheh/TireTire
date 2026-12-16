import numpy as np
import pytest

from cord_debond.cohesive import BilinearShearCohesive
from cord_debond.pullout import (
    CordPullout,
    _debond_length,
    elastic_end_force,
    elastic_slip,
    matrix_compliance,
    propagation_force,
    solve_arc_length,
    solve_interface_slip,
    solve_pullout,
)


def _elastic_problem(n_nodes: int = 401) -> CordPullout:
    return CordPullout(
        length=10.0,
        radius=0.5,
        axial_stiffness=200_000.0 * np.pi * 0.5**2,
        cohesive=BilinearShearCohesive(stiffness=50.0, peak_traction=5.0, fracture_energy=2.0),
        n_nodes=n_nodes,
    )


def test_elastic_pullout_matches_the_closed_form():
    problem = _elastic_problem()
    end_slip = 0.02
    curve = solve_pullout(problem, np.array([end_slip]))
    assert curve.debond_length.item() == 0.0
    np.testing.assert_allclose(curve.force.item(), elastic_end_force(problem, end_slip), rtol=2e-3)
    np.testing.assert_allclose(curve.slip, elastic_slip(problem, end_slip, curve.z), rtol=2e-3, atol=1e-6)


def test_compliant_matrix_matches_the_series_shear_lag_solution():
    rigid = _elastic_problem()
    compliance = matrix_compliance(radius=0.5, outer_radius=2.0, shear_modulus=5.0)
    compliant = CordPullout(
        length=rigid.length,
        radius=rigid.radius,
        axial_stiffness=rigid.axial_stiffness,
        cohesive=rigid.cohesive,
        n_nodes=rigid.n_nodes,
        matrix_compliance=compliance,
    )
    end_displacement = 0.02
    curve = solve_pullout(compliant, np.array([end_displacement]))
    assert curve.debond_length.item() == 0.0
    np.testing.assert_allclose(
        curve.force.item(), elastic_end_force(compliant, end_displacement), rtol=2e-3
    )
    np.testing.assert_allclose(
        curve.slip, elastic_slip(compliant, end_displacement, curve.z), rtol=2e-3, atol=1e-6
    )
    assert curve.slip[-1] < end_displacement
    assert curve.force.item() < elastic_end_force(rigid, end_displacement)


def test_elastic_force_converges_with_the_mesh():
    end_slip = 0.02
    coarse = _elastic_problem(81)
    fine = _elastic_problem(321)
    coarse_force = solve_pullout(coarse, np.array([end_slip])).force.item()
    fine_force = solve_pullout(fine, np.array([end_slip])).force.item()
    exact = elastic_end_force(coarse, end_slip)
    assert abs(fine_force - exact) < abs(coarse_force - exact)


def test_matrix_compliance_leaves_the_steady_propagation_force_unchanged():
    radius = 0.3
    law = BilinearShearCohesive(stiffness=8_000.0, peak_traction=12.0, fracture_energy=0.5)
    stiffness = 200_000.0 * np.pi * radius**2
    problem = CordPullout(
        length=80.0,
        radius=radius,
        axial_stiffness=stiffness,
        cohesive=law,
        n_nodes=161,
        matrix_compliance=5e-4,
    )
    curve = solve_pullout(problem, np.linspace(0.0, 0.55, 12))
    propagating = (curve.debond_length > 8.0) & (curve.debond_length < 40.0)
    assert np.any(propagating)
    expected = propagation_force(problem)
    assert np.max(np.abs(curve.force[propagating] - expected) / expected) < 0.01


def test_long_embedment_propagates_near_the_energy_release_force():
    radius = 0.3
    problem = CordPullout(
        length=80.0,
        radius=radius,
        axial_stiffness=200_000.0 * np.pi * radius**2,
        cohesive=BilinearShearCohesive(stiffness=8_000.0, peak_traction=12.0, fracture_energy=0.5),
        n_nodes=601,
    )
    curve = solve_pullout(problem, np.linspace(0.0, 1.5, 31))
    propagating = (curve.debond_length > 8.0) & (curve.debond_length < 40.0)
    assert np.any(propagating)
    expected = propagation_force(problem)
    assert np.min(np.abs(curve.force[propagating] - expected) / expected) < 0.08


def test_propagation_force_includes_friction_work_up_to_separation():
    radius = 0.3
    stiffness = 200_000.0 * np.pi * radius**2
    plain = BilinearShearCohesive(stiffness=8_000.0, peak_traction=12.0, fracture_energy=0.5)
    rubbed = BilinearShearCohesive(
        stiffness=8_000.0, peak_traction=12.0, fracture_energy=0.5, residual_traction=1.2
    )
    grid = np.linspace(0.0, plain.delta_f, 5001)
    area = np.trapezoid(rubbed.envelope(grid), grid)
    bare = CordPullout(length=80.0, radius=radius, axial_stiffness=stiffness, cohesive=plain)
    with_friction = CordPullout(length=80.0, radius=radius, axial_stiffness=stiffness, cohesive=rubbed)
    np.testing.assert_allclose(
        propagation_force(with_friction) / propagation_force(bare),
        np.sqrt(area / plain.fracture_energy),
        rtol=1e-6,
    )


def test_debond_length_stops_at_the_interpolated_separation_front():
    radius = 0.3
    law = BilinearShearCohesive(stiffness=8_000.0, peak_traction=12.0, fracture_energy=0.5)
    problem = CordPullout(
        length=8.0,
        radius=radius,
        axial_stiffness=200_000.0 * np.pi * radius**2,
        cohesive=law,
        n_nodes=5,
    )
    z = np.linspace(0.0, problem.length, problem.n_nodes)
    below = np.array([0.0, 0.0, 0.0, 0.5 * law.delta_f, 1.5 * law.delta_f])
    assert _debond_length(problem, z, below) == pytest.approx(1.0)
    assert _debond_length(problem, z, np.zeros_like(z)) == 0.0
    assert _debond_length(problem, z, np.full_like(z, law.delta_f)) == problem.length


def test_wake_stores_the_forward_sliding_slip():
    radius = 0.3
    law = BilinearShearCohesive(
        stiffness=8_000.0, peak_traction=12.0, fracture_energy=0.5, residual_traction=1.2
    )
    problem = CordPullout(
        length=80.0,
        radius=radius,
        axial_stiffness=200_000.0 * np.pi * radius**2,
        cohesive=law,
        n_nodes=81,
    )
    curve = solve_pullout(problem, np.linspace(0.0, 0.30, 7))
    failed = curve.slip_max >= law.delta_f
    assert np.count_nonzero(failed) >= 2
    np.testing.assert_allclose(
        curve.slip[failed] - curve.friction_slip[failed],
        law.residual_traction / law.stiffness,
        rtol=1e-6,
        atol=1e-8,
    )
    node = int(np.flatnonzero(failed)[-1])
    back = curve.slip[node] - 0.05
    _, _, inelastic = law.coulomb(back, curve.friction_slip[node])
    traction, slope, _ = law.coulomb(back + 1.0e-4, inelastic)
    np.testing.assert_allclose(traction, -law.residual_traction + law.stiffness * 1.0e-4, rtol=1e-6)
    np.testing.assert_allclose(slope, law.stiffness, rtol=1e-8)


def test_coarse_mesh_wake_uses_the_interpolated_front():
    radius = 0.3
    law = BilinearShearCohesive(
        stiffness=8_000.0, peak_traction=12.0, fracture_energy=0.5, residual_traction=1.2
    )
    problem = CordPullout(
        length=80.0,
        radius=radius,
        axial_stiffness=200_000.0 * np.pi * radius**2,
        cohesive=law,
        n_nodes=81,
    )
    curve = solve_pullout(problem, np.linspace(0.0, 0.30, 7))
    propagating = (curve.debond_length > 10.0) & (curve.debond_length < 40.0)
    assert np.any(propagating)
    wake = 2.0 * np.pi * radius * law.residual_traction
    tip = curve.force[propagating] - wake * curve.debond_length[propagating]
    expected = propagation_force(problem)
    assert np.max(np.abs(tip - expected) / expected) < 0.01


def test_arc_length_friction_wake_stays_on_the_steady_front():
    radius = 0.3
    problem = CordPullout(
        length=80.0,
        radius=radius,
        axial_stiffness=200_000.0 * np.pi * radius**2,
        cohesive=BilinearShearCohesive(
            stiffness=8_000.0, peak_traction=12.0, fracture_energy=0.5, residual_traction=1.2
        ),
        n_nodes=121,
    )
    curve = solve_arc_length(problem, step_length=0.25, n_steps=16)
    wake = 2.0 * np.pi * radius * 1.2
    propagating = (curve.debond_length > 10.0) & (curve.debond_length < 40.0)
    assert np.any(propagating)
    tip = curve.force[propagating] - wake * curve.debond_length[propagating]
    expected = propagation_force(problem)
    assert np.max(np.abs(tip - expected) / expected) < 0.02


def test_arc_length_matches_the_elastic_closed_form():
    problem = _elastic_problem(n_nodes=201)
    curve = solve_arc_length(problem, step_length=0.02, n_steps=4)
    assert np.all(curve.debond_length == 0.0)
    for displacement, force in zip(curve.end_slip[1:], curve.force[1:]):
        np.testing.assert_allclose(force, elastic_end_force(problem, displacement), rtol=2e-3)
    np.testing.assert_allclose(
        curve.slip, elastic_slip(problem, curve.end_slip[-1], curve.z), rtol=2e-3, atol=1e-8
    )


def test_arc_length_follows_the_plateau_and_snaps_back():
    radius = 0.3
    problem = CordPullout(
        length=80.0,
        radius=radius,
        axial_stiffness=200_000.0 * np.pi * radius**2,
        cohesive=BilinearShearCohesive(stiffness=8_000.0, peak_traction=12.0, fracture_energy=0.5),
        n_nodes=121,
    )
    curve = solve_arc_length(problem, step_length=0.2, n_steps=80)
    expected = propagation_force(problem)
    propagating = (curve.debond_length > 8.0) & (curve.debond_length < 40.0)
    assert np.any(propagating)
    assert np.max(np.abs(curve.force[propagating] - expected) / expected) < 0.02
    peak = int(np.argmax(curve.end_slip))
    assert np.min(curve.end_slip[peak:]) < curve.end_slip[peak] - 0.05
    assert curve.debond_length[-1] == problem.length
    assert curve.force[-1] == pytest.approx(0.0, abs=1e-4)


def test_interface_slip_control_matches_displacement_control_when_the_matrix_is_rigid():
    problem = _elastic_problem(n_nodes=201)
    target = np.array([0.02])
    opened = solve_interface_slip(problem, target)
    prescribed = solve_pullout(problem, target)
    np.testing.assert_allclose(opened.force, prescribed.force, rtol=1e-6)
    np.testing.assert_allclose(opened.end_slip, prescribed.end_slip, rtol=1e-6)
    np.testing.assert_allclose(opened.slip, prescribed.slip, rtol=1e-6, atol=1e-8)


def test_a_pulled_out_cord_loses_the_interface_force():
    problem = CordPullout(
        length=1.0,
        radius=0.5,
        axial_stiffness=200_000.0 * np.pi * 0.5**2,
        cohesive=BilinearShearCohesive(stiffness=100.0, peak_traction=5.0, fracture_energy=1.0),
        n_nodes=101,
    )
    curve = solve_pullout(problem, np.linspace(0.0, 2.0, 21))
    assert curve.debond_length[-1] == pytest.approx(problem.length)
    assert curve.force[-1] == pytest.approx(0.0, abs=1e-6)
