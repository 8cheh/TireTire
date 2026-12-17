"""Checks independent of the plotted samples and the archived CSV files."""

import itertools
from dataclasses import replace
from math import log, sqrt, tanh

import numpy as np
import pytest

from cord_debond import LayeredPullout, ServiceCondition, Specimen
from cord_debond.benchmarks import (
    BELT,
    JIANG_Y,
    belt_comparison,
    comparisons,
    tire_comparison,
)
from cord_debond.lab import lab_case


def test_two_equal_moduli_reduce_to_one_annulus():
    m = LayeredPullout(Specimen(layer_g=2))
    s = m.specimen
    assert m.c == pytest.approx(s.radius * log(s.outer_radius / s.radius) / s.rubber_g)
    bare = LayeredPullout(replace(s, layer=0, layer_g=75))
    assert bare.ca == 0
    assert m.K == pytest.approx(bare.K)
    assert m.onset.force == pytest.approx(bare.onset.force)


def test_elastic_solution_matches_independent_axial_spring_mesh():
    # Displacements of a free bar on a lumped linear foundation. The mesh
    # assembles axial springs and half-weighted end springs independently.
    m = LayeredPullout()
    errors = []
    for n in (21, 41, 81):
        dz = m.L / (n - 1)
        b = np.diff(np.eye(n), axis=0)
        mesh = (m.EA / dz) * (b.T @ b) + np.diag(
            [0.5] + [1.0] * (n - 2) + [0.5]
        ) * m.P * m.K * dz
        u = np.r_[np.linalg.solve(mesh[:-1, :-1], -mesh[:-1, -1]), 1.0]
        errors.append(abs((mesh @ u)[-1] - m.elastic(1.0).force))
    assert errors[-1] / errors[0] < 0.065
    assert errors[-1] / m.elastic(1.0).force < 4e-5


@pytest.mark.parametrize("pressure", [0.0, 2.0, 8.0])
def test_local_jump_conserves_forward_work(pressure):
    m = LayeredPullout(Specimen(energy=0.5), ServiceCondition(pressure_mpa=pressure))
    assert m.jump and m.uf <= m.u0 <= m.tau / m.K
    h = m.residual
    after = m.G + h * (m.df - m.d0) / 2 + h * (m.u0 - m.uf) + m.c * h * h / 2
    assert m.K * m.u0**2 / 2 == pytest.approx(after)
    if pressure == 0:
        assert m.onset.force == pytest.approx(
            sqrt(2 * m.EA * m.P * m.G) * tanh(m.beta * m.L)
        )


@pytest.mark.parametrize(
    "energy,length,pressure",
    [
        (4.0, 80.0, 0.0),
        (4.0, 20.0, 0.0),
        (4.0, 80.0, 8.0),
        (0.5, 80.0, 8.0),
        (10.0, 55.0, 3.0),
        (0.5, 100.0, 0.0),
        (5.0, 200.0, 6.0),
    ],
)
def test_profiles_obey_kinematics_traction_force_balance_and_no_healing(
    energy, length, pressure
):
    m = LayeredPullout(
        Specimen(length=length, energy=energy), ServiceCondition(pressure_mpa=pressure)
    )
    z = np.linspace(0, m.L, 121)
    old = np.zeros_like(z)
    old_u = 0
    for st in m.path(24):
        assert 0 <= st.a <= st.b <= m.L and st.end >= old_u - 1e-10
        v = m.fields(st, z)
        assert v["displacement"][-1] == pytest.approx(st.end, abs=1e-10)
        assert v["axial"][0] == pytest.approx(0.0)
        assert v["axial"][-1] == pytest.approx(st.force, abs=1e-8)
        assert (v["softening"] >= old - 1e-9).all()
        old, old_u = v["softening"], st.end
        t = v["traction"]
        np.testing.assert_allclose(
            v["slip"] + v["layer"] + v["rubber"], v["displacement"], atol=1e-11
        )
        expected = np.where(
            v["slip"] < m.d0, m.k * v["slip"], m.tau * (1 - old) + m.residual * old
        )
        np.testing.assert_allclose(t, expected, atol=2e-8)
        # Numerical integral, independently partitioned only at discontinuities.
        for a, b in zip([0.0, st.a, st.b], [st.a, st.b, m.L], strict=True):
            if b - a < 1e-9:
                continue
            xi = a + (np.arange(512) + 0.5) * (b - a) / 512
            axial = m.fields(st, [a, b])["axial"]
            expected_force = m.P * (b - a) * m.fields(st, xi)["traction"].mean()
            assert axial[1] - axial[0] == pytest.approx(
                expected_force, rel=5e-6, abs=1e-7
            )
    assert st.force == pytest.approx(pressure * m.specimen.mu * m.P * m.L)


def test_softening_against_incremental_spring_mesh():
    # Solve the equilibrium equations without a front position or initial
    # guess from the analytical solution. Include both sides of the peak.
    m = LayeredPullout()
    errors = []
    for n in (41, 81, 161):
        dz = m.L / (n - 1)
        diff = np.diff(np.eye(n), axis=0)
        steel = m.EA / dz * (diff.T @ diff)
        area = m.P * dz * np.r_[0.5, np.ones(n - 2), 0.5]
        u = np.zeros(n)
        slope = (m.residual - m.tau) / (m.uf - m.u0)
        reactions = []
        for end in (0.8, 1.12, 1.20, 1.28, 1.36):
            u[-1] = end
            for _ in range(12):
                t = np.minimum(
                    m.K * u, np.maximum(m.tau + slope * (u - m.u0), m.residual)
                )
                residual = steel @ u + area * t
                if np.max(abs(residual[:-1])) < 1e-8:
                    break
                tangent = np.where(u < m.u0, m.K, np.where(u < m.uf, slope, 0))
                jacobian = steel + np.diag(area * tangent)
                u[:-1] -= np.linalg.solve(jacobian[:-1, :-1], residual[:-1])
            else:
                pytest.fail("Independent spring model failed to converge")
            reactions.append(abs(residual[-1] - m.at(end).force))
        errors.append(max(reactions))
    assert errors[2] < errors[1] < errors[0]
    assert errors[-1] < 0.03  # N


def test_balance_quadrature_resolves_short_transfer_length():
    case = lab_case(
        dict(
            radius=0.1,
            length=355,
            outer_radius=0.3,
            layer=0,
            steel_e=10000,
            fill=0.55,
            rubber_g=20,
        )
    )
    assert case["balance"] < 1e-8


def test_extrema_independent_of_output_resolution():
    m = LayeredPullout()
    coarse, fine = m.path(9), m.path(251)
    for trace in [coarse, fine]:
        i = np.argmax([s.force for s in trace])
        assert trace[i].force > m.onset.force
        assert trace[i].force == pytest.approx(max(s.force for s in fine), rel=1e-11)
        fold = next(
            i for i in range(len(trace) - 1) if trace[i].end == trace[i + 1].end
        )
        assert trace[fold].force > trace[fold + 1].force
        assert trace[fold].end == pytest.approx(1.54326758)
        assert abs(m._sensitivity(1 - trace[i].a / m.L)[1]) < 1e-11


@pytest.mark.parametrize(
    "length,uf,h",
    [
        (165.04577258336, 2.197204939, 3.530945299),
        (184.35510158957, 4.531545390, 0.317267573),
    ],
)
def test_pressure_can_land_on_second_softening_branch(length, uf, h):
    s = Specimen(length=length)
    energy = (uf - h * LayeredPullout(s).c) * s.strength / 2
    m = LayeredPullout(
        replace(s, energy=energy), ServiceCondition(pressure_mpa=h / s.mu)
    )
    points = m.path()
    pre, post = next(
        (a, b) for a, b in itertools.pairwise(points) if abs(a.end - b.end) < 1e-10
    )
    assert pre.force > post.force and post.a == 0 and post.b > 0


def test_holdouts_do_not_leak_into_calibration():
    rows = [(length, force if length == 50 else 2 * force) for length, force in BELT]
    compare = comparisons()
    assert (
        belt_comparison(rows)["rows"][-1]["prediction"]
        == compare["belt"]["rows"][-1]["prediction"]
    )
    assert compare["belt"]["n"] == 3
    assert compare["belt"]["mae"] == pytest.approx(230.2074, rel=1e-5)
    assert compare["tire_errors"]["n"] == 11
    assert compare["tire_errors"]["mae"] == pytest.approx(0.269773, abs=1e-5)
    markers = list(JIANG_Y[60])
    markers[1] += 50
    assert (
        tire_comparison(60, markers)["rows"][1]["prediction"]
        == compare["tire"][1]["rows"][1]["prediction"]
    )


@pytest.mark.parametrize(
    "params",
    [
        {"layer": 0.7},
        {"pressure_mpa": 8, "strength": 1},
        {"energy": float("nan")},
        {"layer_g": 0},
        {"length": True},
        {"foo": 0},
        {"stiffness": 10, "energy": 0.01},
    ],
)
def test_invalid_input_is_rejected(params):
    with pytest.raises(ValueError):
        lab_case(params)


@pytest.mark.parametrize(
    "s,pressure",
    [
        (Specimen(), 0),
        (Specimen(energy=0.5), 8),
        (Specimen(length=10), 4),
        (Specimen(length=165.04577, energy=5.317), 11.7698),
    ],
)
def test_imposed_displacement_inverse(s, pressure):
    m = LayeredPullout(s, ServiceCondition(pressure_mpa=pressure))
    path = m.path(33)
    for st in path:
        if abs(st.end - m.fold.end) < 1e-10:
            continue
        estimate = m.at(st.end)
        assert estimate.end == pytest.approx(st.end)
        assert estimate.force == pytest.approx(st.force, abs=1e-7)
    assert m.at(m.fold.end, side="before").force == pytest.approx(m.fold.force)
    if m.limit < m.stop:
        assert m.at(m.fold.end).force < m.fold.force
    with pytest.raises(ValueError):
        m.at(-0.01)


def test_envelope_switch_converges_to_same_threshold_from_both_sides():
    seed = LayeredPullout()
    g = seed.u0 * seed.tau / 2
    models = [LayeredPullout(Specimen(energy=g * f)) for f in (0.999999, 1.000001)]
    assert models[0].jump and not models[1].jump
    assert models[0].peak.force == pytest.approx(models[1].peak.force, rel=3e-6)


def test_nonzero_layer_changes_early_stiffness():
    bare = LayeredPullout(Specimen(layer=0))
    assert LayeredPullout().at(0.1).force > bare.at(0.1).force
    assert LayeredPullout(Specimen(layer_g=0.8)).at(0.1).force < bare.at(0.1).force


def test_temperature_and_humidity_change_adhesion_and_rubber_not_mu():
    dry = LayeredPullout(condition=ServiceCondition(pressure_mpa=1.0))
    hot = LayeredPullout(condition=ServiceCondition(85, 1, 0.8))
    assert hot.tau < dry.tau and hot.G < dry.G and hot.ca > dry.ca and hot.cm > dry.cm
    assert hot.path()[-1].force == pytest.approx(dry.path()[-1].force)
