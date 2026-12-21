"""Cross-check the moving contact with thermal and Poisson pressure enabled."""

from itertools import pairwise
from math import expm1

import numpy as np
import pytest

from cord_debond import (
    Extraction, LayeredPullout, RadialCoupling, ServiceCondition, Specimen,
    Withdrawal, identify_tail,
)
from cord_debond import TestRig as Rig
from cord_debond.identification_lab import identification_case
from cord_debond.lab import lab_case


@pytest.mark.parametrize("wall", ["fixed", "free"])
@pytest.mark.parametrize("temperature", [25, 100])
@pytest.mark.parametrize("double", [False, True])
def test_radial_contact_fields_work_and_inversion(wall, temperature, double):
    rig = Rig(20, support_length=50) if double else Rig()
    m = LayeredPullout(
        Specimen(length=25 if double else 80),
        ServiceCondition(temperature_c=temperature, pressure_mpa=8),
        rig=rig, radial=RadialCoupling(outer_boundary=wall),
    )
    t = Extraction(m)
    tail = [s for s in t.path(32) if isinstance(s, Withdrawal)]
    assert tail[0].withdrawn == 0
    assert tail[0].force == pytest.approx(m.path()[-1].force, abs=1e-9)
    assert t.energy(tail[0])["total"] == pytest.approx(t.radial_work(t.reference), abs=1e-8)
    assert tail[-1].force == 0 and tail[-1].travel == pytest.approx(t.reference.start + m.L)
    # Independent closed form for force and numerical quadrature for extension.
    nodes, weights = np.polynomial.legendre.leggauss(40)
    for p in tail[:-1:4]:
        length = m.L - p.withdrawn
        exact = -m.base_pressure * expm1(-m.gmc_lambda * length) / m.poisson_coeff
        assert p.force == pytest.approx(exact, abs=1e-9)
        assert t.at(p.travel).withdrawn == pytest.approx(p.withdrawn, abs=1e-10)
        f = t.fields(p, length * (1 + nodes) / 2)
        shear = m.specimen.mu * (m.base_pressure - m.poisson_coeff * f["axial"])
        np.testing.assert_allclose(f["traction"], shear, atol=1e-11)
        assert m.P * length / 2 * (weights @ shear) == pytest.approx(p.force, abs=1e-9)
        steel = ((weights @ f["axial"]) * length / 2 + p.force * p.withdrawn) / m.EA
        assert p.travel == pytest.approx(p.start + steel + m.external_c * p.force, abs=1e-10)
        if p.withdrawn:
            delta = 1e-4
            work = [t.energy(t.at(p.travel + dx))["total"] for dx in (-delta, delta)]
            assert (work[1] - work[0]) / (2 * delta) == pytest.approx(p.force, abs=2e-6)
    assert t.energy(tail[-1])["rubber"] == 0
    assert t.energy(tail[-1])["edge_release"] == pytest.approx(t.energy(tail[0])["rubber"])
    assert np.all(np.isnan(t.fields(tail[-1], [0, m.L])["slip"]))


def test_weak_coupling_converges_to_constant_pressure_even_near_exit():
    cond = ServiceCondition(pressure_mpa=8)
    plain = Extraction(LayeredPullout(condition=cond))
    weak = Extraction(LayeredPullout(condition=cond, radial=RadialCoupling(nu_steel=1e-12)))
    for t in [plain.join_travel + 1e-5, plain.end_travel - 1e-7]:
        a, b = plain.at(t), weak.at(t)
        assert b.force == pytest.approx(a.force, abs=2e-10)
        assert b.start == pytest.approx(a.start, abs=2e-10)
        assert weak.fields(b, [80])["displacement"][0] == pytest.approx(b.end, abs=1e-11)


def test_analytic_front_tangent_finds_peak_before_all_material_softens():
    m = LayeredPullout(
        Specimen(radius=1.5, length=17, outer_radius=11, fill=.5, steel_e=52500,
                 layer=0, rubber_g=1.14, stiffness=1070, strength=1.17, energy=2.76, mu=.14),
        ServiceCondition(pressure_mpa=5.8), radial=RadialCoupling(outer_boundary="free"),
    )
    assert 0.79 < m.peak_progress < 0.82 and m.peak.b == m.L
    assert m.peak.force > m.front(1).force + 0.001
    assert max(p.force for p in m.path(9)) == max(p.force for p in m.path(150)) == m.peak.force


def test_late_fold_then_instant_exit_keeps_both_jump_pairs_and_work():
    # High friction and a compliant fixture: the first fold occurs after a=0.
    d = lab_case(dict(radius=.064, length=11, outer_radius=.31, fill=.107, steel_e=74000,
                      layer=0, rubber_g=5, stiffness=1300, strength=3.1, energy=1.42, mu=.25,
                      pressure_mpa=11.8, free_length=125, frame_compliance=.67,
                      radial_coupling=2, finite=True))
    pts = d["points"]
    jumps = [(a, b) for a, b in pairwise(pts) if a["travel"] == b["travel"]]
    assert len(jumps) == 2
    assert jumps[0][0]["a"] == 0 and jumps[0][1]["b"] > 0
    assert pts[-2]["stage"] == "withdrawal" and pts[-1]["stage"] == "out"
    assert all(a["work_mj"] > b["work_mj"] for a, b in jumps)
    work = np.trapezoid([p["f"] for p in pts], [p["travel"] for p in pts])
    assert work == pytest.approx(pts[-1]["work_mj"] + d["properties"]["release_mj"], rel=1e-5)


def test_zero_pressure_region_can_trigger_a_fold_during_softening():
    m = LayeredPullout(
        Specimen(radius=.062, length=130, outer_radius=.092, fill=.5, steel_e=37000,
                 layer=0, rubber_g=12, stiffness=2900, strength=3.73, energy=48, mu=.324),
        ServiceCondition(pressure_mpa=9), radial=RadialCoupling(),
    )
    assert 1 < m.limit < 2 and m.landing is None
    assert m.fold.travel > m.front(2).travel
    assert m.fields(m.fold, [m.L])["traction"][0] == 0
    t = Extraction(m)
    assert t.at(m.fold.travel, side="before") == m.fold
    assert t.at(m.fold.travel).force < m.fold.force
    assert np.all(np.diff([s.travel for s in t.path(100)]) >= 0)


@pytest.mark.parametrize("method", ["tail", "peak"])
def test_constant_pressure_identification_does_not_fit_a_radial_experiment(method):
    with pytest.raises(ValueError, match="径向耦合"):
        identification_case({"inputs": {"radial_coupling": 1}, "method": method})
    with pytest.raises(ValueError, match="径向耦合"):
        identify_tail(LayeredPullout(radial=RadialCoupling()), travel=[1, 2, 3], force=[3, 2, 1])
