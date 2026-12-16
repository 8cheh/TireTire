import numpy as np

from cord_debond.cohesive import BilinearShearCohesive


def _law() -> BilinearShearCohesive:
    return BilinearShearCohesive(stiffness=50.0, peak_traction=5.0, fracture_energy=2.0)


def test_envelope_area_equals_fracture_energy():
    law = _law()
    slip = np.linspace(0.0, law.delta_f, 20001)
    area = np.trapezoid(law.envelope(slip), slip)
    np.testing.assert_allclose(area, law.fracture_energy, rtol=1e-6)


def test_envelope_is_continuous_at_the_peak():
    law = _law()
    np.testing.assert_allclose(law.envelope(law.delta_0), law.peak_traction, rtol=1e-12)
    np.testing.assert_allclose(law.envelope(law.delta_f), 0.0, atol=1e-12)


def test_unloading_follows_the_secant():
    law = _law()
    committed = 0.5 * (law.delta_0 + law.delta_f)
    envelope = law.envelope(committed).item()
    slip = 0.4 * committed
    traction, slope = law.response(slip, committed)
    np.testing.assert_allclose(traction, envelope / committed * slip, rtol=1e-12)
    np.testing.assert_allclose(slope, envelope / committed, rtol=1e-12)


def test_reloading_past_the_committed_slip_is_on_the_envelope():
    law = _law()
    committed = 0.5 * (law.delta_0 + law.delta_f)
    slip = 0.5 * (committed + law.delta_f)
    traction, slope = law.response(np.array([slip]), np.array([committed]))
    expected_slope = -law.peak_traction / (law.delta_f - law.delta_0)
    np.testing.assert_allclose(traction, law.envelope(slip), rtol=1e-12)
    np.testing.assert_allclose(slope, expected_slope, rtol=1e-12)


def test_unloading_friction_sticks_about_the_forward_sliding_point():
    law = BilinearShearCohesive(
        stiffness=50.0, peak_traction=5.0, fracture_energy=2.0, residual_traction=1.5
    )
    committed = 0.5 * (law.delta_0 + law.delta_f)
    forward, _ = law.response(committed, committed)
    step = 1.0e-4
    traction, slope = law.response(committed - step, committed)
    np.testing.assert_allclose(slope, law.stiffness, rtol=1e-8)
    np.testing.assert_allclose(traction, forward - law.stiffness * step, rtol=1e-6)
    drop = 2.0 * law.residual_traction / law.stiffness + 0.05
    traction, slope = law.response(committed - drop, committed)
    damage = (law.delta_f / (law.delta_f - law.delta_0)) * (committed - law.delta_0) / committed
    expected = (1.0 - damage) * law.stiffness * (committed - drop) - damage * law.residual_traction
    np.testing.assert_allclose(traction, expected, rtol=1e-8)
    np.testing.assert_allclose(slope, (1.0 - damage) * law.stiffness, rtol=1e-8)


def test_reloading_after_reverse_sliding_sticks_immediately():
    law = BilinearShearCohesive(
        stiffness=50.0, peak_traction=5.0, fracture_energy=2.0, residual_traction=1.5
    )
    _, _, inelastic = law.coulomb(law.delta_f + 0.2, 0.0)
    back = law.delta_f + 0.2 - 0.2
    traction, slope, inelastic = law.coulomb(back, inelastic)
    np.testing.assert_allclose(traction, -law.residual_traction, atol=1e-12)
    assert slope.item() == 0.0
    traction, slope, _ = law.coulomb(back + 1.0e-4, inelastic)
    np.testing.assert_allclose(slope, law.stiffness, rtol=1e-8)
    np.testing.assert_allclose(
        traction, -law.residual_traction + law.stiffness * 1.0e-4, rtol=1e-8
    )


def test_reverse_sliding_keeps_the_coulomb_plateau_for_negative_slip():
    law = BilinearShearCohesive(
        stiffness=50.0, peak_traction=5.0, fracture_energy=2.0, residual_traction=1.5
    )
    traction, slope = law.response(-0.2, law.delta_f + 0.2)
    np.testing.assert_allclose(traction, -law.residual_traction, atol=1e-12)
    assert slope.item() == 0.0


def test_failed_interface_carries_no_shear():
    law = _law()
    traction, slope = law.response(law.delta_f + 1.0, law.delta_f + 0.2)
    assert traction.item() == 0.0
    assert slope.item() == 0.0


def test_friction_grows_with_the_damaged_area_fraction():
    law = BilinearShearCohesive(
        stiffness=50.0, peak_traction=5.0, fracture_energy=2.0, residual_traction=1.5
    )
    np.testing.assert_allclose(law.envelope(law.delta_0), law.excess_peak)
    traction, slope = law.response(law.delta_f + 1.0, law.delta_f + 0.2)
    assert traction.item() == 1.5
    assert slope.item() == 0.0
    slip = 0.5 * (law.delta_0 + law.delta_f)
    damage = (law.delta_f / (law.delta_f - law.delta_0)) * (slip - law.delta_0) / slip
    expected = (1.0 - damage) * law.stiffness * slip + damage * law.residual_traction
    np.testing.assert_allclose(law.envelope(slip), expected, rtol=1e-12)
    samples = np.linspace(0.0, law.delta_f, 20001)
    history = np.maximum(samples, 0.0)
    damage_samples = law._damage(history)
    cohesive_part = (1.0 - damage_samples) * law.stiffness * samples
    np.testing.assert_allclose(np.trapezoid(cohesive_part, samples), law.fracture_energy, rtol=1e-4)
