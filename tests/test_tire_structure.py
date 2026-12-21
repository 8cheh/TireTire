"""Tests for the separate tubeless tire cross-section and belt-edge delamination models (#10)."""

import math
import numpy as np
import pytest

from cord_debond.environment import ServiceCondition
from cord_debond.tire_structure import (
    BeltEdgeDelamination,
    BeltPackageSpec,
    TireSectionSpec,
    TubelessTireSection,
    analyze_tire_structure,
)


def test_tubeless_tire_section_obeys_day_gehman_and_crown_equilibrium():
    for spec in (
        TireSectionSpec(),  # TBR 295/80R22.5
        TireSectionSpec(
            rim_radius_mm=203.2,
            section_width_mm=205.0,
            aspect_ratio=0.55,
            belt_half_width_mm=80.0,
            crown_transverse_radius_mm=260.0,
            inflation_pressure_mpa=0.25,
            speed_kmh=120.0,
            vertical_load_kn=5.0,
        ),  # PCR 205/55R16
    ):
        sec = TubelessTireSection(spec)
        prof = sec.profile()
        # Exact meridional equilibrium residual everywhere on sidewall
        assert np.max(np.abs(prof["equilibrium_residual_n"])) < 1e-9
        # Constant r * N_phi along the radial carcass sidewall
        r_nphi = prof["sidewall_r_mm"] * prof["sidewall_n_phi_n_per_mm"]
        np.testing.assert_allclose(r_nphi, sec.meridional_constant_n_per_rad, rtol=1e-12)
        # C1 continuity at shoulder: crown end meets sidewall start
        assert prof["crown_y_mm"][-1] == pytest.approx(prof["sidewall_y_mm"][0])
        assert prof["crown_r_mm"][-1] == pytest.approx(prof["sidewall_r_mm"][0])
        # Higher speed raises centrifugal pressure and belt hoop resultant
        faster = TubelessTireSection(
            TireSectionSpec(**{**spec.__dict__, "speed_kmh": spec.speed_kmh + 60.0})
        )
        assert faster.centrifugal_pressure_mpa > sec.centrifugal_pressure_mpa
        assert faster.belt_hoop_resultant_n_per_mm > sec.belt_hoop_resultant_n_per_mm


def test_belt_edge_delamination_matches_potential_energy_release_and_independent_fem():
    belt = BeltEdgeDelamination()
    eps_x = 0.008

    # 1. Exact J-integral G(a_d) == -dPi/da_d across crack lengths
    for a_d in (0.0, 5.0, 25.0, 60.0):
        g_ana = belt.energy_release_rate(eps_x, a_d)
        da = 1e-5
        lo = max(0.0, a_d - da)
        hi = a_d + da
        g_fd = -(belt.potential_energy(eps_x, hi) - belt.potential_energy(eps_x, lo)) / (hi - lo)
        np.testing.assert_allclose(g_ana, g_fd, rtol=1e-8)

        # Also check exact identity G(a_d) == (h_s / (2 G_s)) * tau_tip^2
        flds = belt.fields(eps_x, a_d, np.array([belt.W - a_d]))
        g_tip = (belt.h_s / (2.0 * belt.G_s)) * flds["peak_interlaminar_shear_mpa"] ** 2
        np.testing.assert_allclose(g_ana, g_tip, rtol=1e-12)

    # 2. Independent 1D FEM discretization of A66 u'' - (2 Gs / hs) u = 0
    a_d = 20.0
    L_b = belt.W - a_d
    n = 201
    y = np.linspace(0.0, L_b, n)
    dy = y[1] - y[0]
    diff = np.diff(np.eye(n), axis=0)
    k_fem = (belt.A66 / dy) * (diff.T @ diff) + (2.0 * belt.G_s / belt.h_s) * dy * np.diag(
        [0.5] + [1.0] * (n - 2) + [0.5]
    )
    rhs = np.zeros(n)
    rhs[-1] = -belt.A16 * eps_x
    u_fem = np.r_[0.0, np.linalg.solve(k_fem[1:, 1:], rhs[1:])]
    flds = belt.fields(eps_x, a_d, y)
    np.testing.assert_allclose(u_fem, flds["ply_slip_mm"], rtol=2e-4, atol=1e-6)
    # Boundary conditions: u(0) = 0, N_xy(W) = 0
    full = belt.fields(eps_x, a_d)
    assert full["ply_slip_mm"][0] == pytest.approx(0.0, abs=1e-12)
    assert full["inplane_shear_n_per_mm"][-1] == pytest.approx(0.0, abs=1e-10)


def test_belt_edge_environment_and_friction_effects():
    dry = BeltEdgeDelamination(condition=ServiceCondition(25.0, 0.0, 0.0))
    hot_wet = BeltEdgeDelamination(condition=ServiceCondition(90.0, 0.0, 0.8))
    clamped = BeltEdgeDelamination(condition=ServiceCondition(25.0, 0.85, 0.0))

    # Heat and moisture soften skim rubber and lower toughness Gc -> lower critical strain
    assert hot_wet.G_s < dry.G_s
    assert hot_wet.G_c < dry.G_c
    assert hot_wet.critical_strain(0.0) < dry.critical_strain(0.0)

    # Interlaminar contact friction on delaminated faces reduces crack-tip G(a_d)
    assert clamped.energy_release_rate(0.008, 25.0) < dry.energy_release_rate(0.008, 25.0)


def test_coupled_tire_structure_analysis_payload():
    res = analyze_tire_structure(delamination_mm=10.0)
    assert res["section"]["summary"]["carcass_cord_tension_n"] > 50.0
    assert res["belt_edge"]["peak_interlaminar_shear_mpa"] > 0.0
    assert len(res["belt_edge"]["curve_delamination_mm"]) == 41
    with pytest.raises(ValueError):
        TireSectionSpec(inflation_pressure_mpa=-0.1)
    with pytest.raises(ValueError):
        BeltPackageSpec(cord_angle_deg=0.0)
