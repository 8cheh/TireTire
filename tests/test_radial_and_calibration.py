"""Tests for Lamé radial pressure coupling (Poisson + thermal) and compound calibration (#8)."""

import math
import numpy as np
import pytest

from cord_debond.environment import (
    CORD_RADIUS,
    EMBEDDED_LENGTH,
    ILLUSTRATIVE_COMPOUND,
    MATRIX_OUTER_RADIUS_MM,
    STRENGTH_PER_C,
    ServiceCondition,
    calibrate_compound,
    cord_modulus,
    effective_interface_pressure,
    interface_at,
    make_pullout,
    rubber_shear_modulus,
)
from cord_debond.layered import LayeredPullout, Specimen
from cord_debond.pullout import fully_slid_slip, solve_pullout
from cord_debond.radial import (
    RadialCoupling,
    annulus_radial_stiffness,
    combined_radial_stiffness,
    poisson_pressure_coefficient,
    radial_pressure_audit,
    thermal_mismatch_pressure,
)


def test_lame_annulus_radial_stiffness_matches_independent_fd_bvp():
    """Verify closed-form Lamé radial stiffness against an independent 1D radial FDM solve."""
    r, R, gm, nu = 0.3, 1.0, 2.0, 0.48
    n = 401
    rho = np.linspace(r, R, n)
    dr = rho[1] - rho[0]

    for axial_state in ("plane_stress", "plane_strain"):
        for outer_bc in ("free", "fixed"):
            rc = RadialCoupling(nu_rubber=nu, outer_boundary=outer_bc, axial_state=axial_state)
            kr_ana = annulus_radial_stiffness(r, R, gm, rc)

            errors = []
            for grid_n in (201, 401):
                rho_g = np.linspace(r, R, grid_n)
                dr_g = rho_g[1] - rho_g[0]
                mat = np.zeros((grid_n, grid_n))
                rhs = np.zeros(grid_n)
                mat[0, 0] = 1.0
                rhs[0] = r  # u(r)/r = 1.0 => p = -sigma_rr(r) = Kr
                for i in range(1, grid_n - 1):
                    mat[i, i - 1] = 1.0 / dr_g**2 - 1.0 / (2.0 * rho_g[i] * dr_g)
                    mat[i, i] = -2.0 / dr_g**2 - 1.0 / rho_g[i] ** 2
                    mat[i, i + 1] = 1.0 / dr_g**2 + 1.0 / (2.0 * rho_g[i] * dr_g)
                if outer_bc == "fixed":
                    mat[-1, -1] = 1.0
                    rhs[-1] = 0.0
                else:
                    c1 = 1.0 if axial_state == "plane_stress" else (1.0 - nu)
                    c2 = nu
                    mat[-1, -3] = c1 * (0.5 / dr_g)
                    mat[-1, -2] = c1 * (-2.0 / dr_g)
                    mat[-1, -1] = c1 * (1.5 / dr_g) + c2 / R
                    rhs[-1] = 0.0

                u = np.linalg.solve(mat, rhs)
                du_r = (-1.5 * u[0] + 2.0 * u[1] - 0.5 * u[2]) / dr_g
                if axial_state == "plane_stress":
                    sigma_rr_r = (2.0 * gm / (1.0 - nu)) * (du_r + nu * u[0] / r)
                else:
                    sigma_rr_r = (2.0 * gm / (1.0 - 2.0 * nu)) * ((1.0 - nu) * du_r + nu * u[0] / r)
                kr_fdm = -sigma_rr_r
                errors.append(abs(kr_fdm - kr_ana) / kr_ana)
            assert errors[1] < 0.3 * errors[0]  # O(dr^2) convergence
            assert errors[1] < 2e-3


def test_poisson_and_thermal_mismatch_magnitudes_and_signs():
    """Verify the ~0.007-0.08 MPa magnitude estimates noted in Issue #8 and physical signs."""
    fixed = RadialCoupling(outer_boundary="fixed")
    free = RadialCoupling(outer_boundary="free")

    # Heating inside a gripped outer annulus compresses the interface (+); free outer relieves (-)
    p_th_fixed = thermal_mismatch_pressure(0.3, 1.0, 200_000.0, 0.95, 100.0, fixed)
    p_th_free = thermal_mismatch_pressure(0.3, 1.0, 200_000.0, 0.95, 100.0, free)
    assert 0.01 < p_th_fixed < 0.2
    assert -0.1 < p_th_free < -0.005

    # Cooling below a 150 C vulcanization cure temp clamps the cord even with free outer wall
    cure = RadialCoupling(reference_temperature_c=150.0, outer_boundary="free")
    assert thermal_mismatch_pressure(0.3, 1.0, 200_000.0, 2.0, 25.0, cure) > 0.0

    # Axial tension contracts cord radially -> negative clamping change
    audit = effective_interface_pressure(
        ServiceCondition(25.0, 8.0, 0.0), radial=free, axial_force_n=361.9
    )
    assert -0.02 < audit["poisson_pressure_mpa"] < -0.003
    assert audit["effective_pressure_mpa"] < 8.0


def test_radial_coupling_matches_exact_gao_mai_cotterell_in_both_solvers():
    rc = RadialCoupling(outer_boundary="fixed")
    cond = ServiceCondition(temperature_c=100.0, pressure_mpa=8.0, relative_humidity=0.0)

    # Classic FEM pullout solver
    prob = make_pullout(cond, n_nodes=201, radial=rc)
    assert prob.poisson_friction_decay > 0.0
    curve = solve_pullout(prob, np.array([3.0]))
    lam = prob.poisson_friction_decay
    n_sat = 2.0 * math.pi * prob.radius * prob.cohesive.residual_traction / lam
    exact_force = n_sat * (1.0 - math.exp(-lam * prob.length))
    np.testing.assert_allclose(curve.force[-1], exact_force, rtol=1e-6)
    expected_slip = fully_slid_slip(prob, 3.0, curve.z, forward=True)
    np.testing.assert_allclose(curve.slip, expected_slip, atol=1e-3)

    # Layered analytical solver with radial coupling
    m_rad = LayeredPullout(Specimen(), cond, radial=rc)
    m_plain = LayeredPullout(Specimen(), cond)
    # At 100 C gripped outer wall, thermal expansion increases base pressure slightly,
    # while Poisson contraction reduces sliding force slightly below P * L * residual.
    assert m_rad.base_pressure > m_plain.condition.pressure_mpa
    pts = m_rad.path()
    assert pts[-1].force < m_rad.P * m_rad.L * m_rad.residual
    # Independent 24-point Gauss-Legendre force balance check along the whole path
    nodes, weights = np.polynomial.legendre.leggauss(24)
    for p in pts:
        edges = np.r_[0.0, p.a, p.b, m_rad.L]
        half = np.diff(edges) / 2
        grid = edges[:-1, None] + half[:, None] * (1 + nodes)
        bal = m_rad.P * (half @ (m_rad.fields(p, grid)["traction"] @ weights))
        assert abs(p.force - bal) < 1e-8


def test_compound_calibration_recovers_known_parameters():
    assert ILLUSTRATIVE_COMPOUND.calibrated is False
    # Generate synthetic test observations from known parameters and verify exact recovery
    r, R, es, gm = 0.3, 1.0, 200_000.0, 2.0
    true_g = 0.85
    true_mu = 0.36
    true_epc = 0.009
    true_hr = 0.72
    perimeter = 2.0 * math.pi * r
    ea = es * math.pi * r**2
    c0 = r * math.log(R / r) / gm
    k0 = 8000.0
    beta0 = math.sqrt(perimeter * (k0 / (1.0 + c0 * k0)) / ea)

    peaks_L = [(L, math.sqrt(2.0 * ea * perimeter * true_g) * math.tanh(beta0 * L)) for L in (25.0, 50.0, 80.0)]
    slides = [(p, perimeter * 80.0 * true_mu * p, 80.0) for p in (2.0, 5.0, 8.0)]
    temp_peaks = []
    for T in (60.0, 100.0):
        dt = T - 25.0
        ea_t = ea * (1.0 - 4e-4 * dt)
        g_t = true_g * math.exp(-true_epc * dt)
        gm_t = gm * math.exp(-0.010 * dt)
        kt = k0 * math.exp(-0.010 * dt)
        ct = r * math.log(R / r) / gm_t
        bt = math.sqrt(perimeter * (kt / (1.0 + ct * kt)) / ea_t)
        temp_peaks.append((T, math.sqrt(2.0 * ea_t * perimeter * g_t) * math.tanh(bt * 80.0), 80.0))
    hum_peaks = []
    for rh in (0.5, 1.0):
        w = 1.0 - (1.0 - true_hr) * rh
        bt = beta0 * math.sqrt(w)
        hum_peaks.append((rh, math.sqrt(2.0 * ea * perimeter * (true_g * w)) * math.tanh(bt * 80.0), 80.0))

    comp, report = calibrate_compound(
        name="Synthetic NR-BR Compound",
        source="unit test synthetic data",
        radius_mm=r,
        outer_radius_mm=R,
        steel_e_mpa=es,
        rubber_shear_mpa=gm,
        stiffness_mpa_per_mm=k0,
        peak_forces_by_length=peaks_L,
        sliding_forces_by_pressure=slides,
        temperature_peaks=temp_peaks,
        humidity_peaks=hum_peaks,
    )
    assert comp.calibrated is True
    assert comp.fracture_energy_n_per_mm == pytest.approx(true_g, rel=1e-6)
    assert comp.friction_coefficient == pytest.approx(true_mu, rel=1e-6)
    assert comp.energy_per_c == pytest.approx(true_epc, rel=1e-6)
    # Without temperature_strengths, strength_per_c must remain decoupled from energy_per_c
    assert comp.strength_per_c == pytest.approx(STRENGTH_PER_C, rel=1e-12)
    assert comp.strength_per_c != pytest.approx(comp.energy_per_c)
    law_hot = interface_at(ServiceCondition(100.0, 0.0, 0.0), compound=comp)
    assert law_hot.excess_peak == pytest.approx(
        comp.peak_traction_mpa * math.exp(-STRENGTH_PER_C * 75.0), rel=1e-12
    )
    assert comp.humidity_retention == pytest.approx(true_hr, rel=1e-3)
    assert report["peak_mae_n"] < 1e-6
    assert report["slide_mae_n"] < 1e-6

    # Supplying temperature_strengths independently recovers strength_per_c without altering energy_per_c
    true_spc = 0.015
    temp_strengths = [(T, comp.peak_traction_mpa * math.exp(-true_spc * (T - 25.0))) for T in (60.0, 100.0)]
    comp_s, report_s = calibrate_compound(
        name="Synthetic NR-BR With Strength Data",
        source="unit test synthetic strength data",
        radius_mm=r,
        outer_radius_mm=R,
        steel_e_mpa=es,
        rubber_shear_mpa=gm,
        stiffness_mpa_per_mm=k0,
        peak_forces_by_length=peaks_L,
        temperature_peaks=temp_peaks,
        temperature_strengths=temp_strengths,
    )
    assert comp_s.energy_per_c == pytest.approx(true_epc, rel=1e-6)
    assert comp_s.strength_per_c == pytest.approx(true_spc, rel=1e-12)
    assert report_s["fitted_strength_per_c"] == pytest.approx(true_spc, rel=1e-12)
