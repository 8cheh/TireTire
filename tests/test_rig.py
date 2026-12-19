"""Crosshead control, work balance, and free-cord data checks."""

from itertools import pairwise

import numpy as np
import pytest

from cord_debond import LayeredPullout, ServiceCondition, Specimen
from cord_debond import TestRig as Rig
from cord_debond.benchmarks import TENSION, tension_comparison
from cord_debond.lab import lab_case


def test_ideal_rig_and_analytical_series_stiffness():
    bare = LayeredPullout()
    rig = Rig(free_length=50, frame_compliance=0.1)
    m = LayeredPullout(rig=rig)
    for pt in bare.path():
        assert pt.travel == pt.end
    compliance = 50 / m.EA + 0.0001
    k = m.EA * m.beta * np.tanh(m.beta * m.L)
    assert m.apparent_stiffness == pytest.approx(1 / (1 / k + compliance))
    assert m.at(0.2).force == pytest.approx(0.2 * m.apparent_stiffness)
    assert m.peak.force == pytest.approx(bare.peak.force)
    assert m.peak.travel == pytest.approx(bare.peak.end + m.peak.force * compliance)
    # Shifting the rigid-device samples after solving would miss this.
    assert m.fold.a > bare.fold.a
    assert m.fold.end < bare.fold.end
    assert m.fold.force > bare.fold.force
    assert m.fold.travel > bare.fold.end + bare.fold.force * compliance
    equivalent = LayeredPullout(rig=Rig(frame_compliance=1000 * compliance))
    assert equivalent.fold.travel == pytest.approx(m.fold.travel)
    assert equivalent.fold.force == pytest.approx(m.fold.force)


def test_external_control_against_spring_finite_elements():
    """Independent Newton solve with a spring on the loaded end instead of imposed u."""
    m = LayeredPullout(rig=Rig(50, 0.1))
    n = 121
    dz = m.L / (n - 1)
    diff = np.diff(np.eye(n), axis=0)
    steel = m.EA / dz * (diff.T @ diff)
    k = 1 / (50 / m.EA + 0.1 / 1000)
    steel[-1, -1] += k
    area = m.P * dz * np.r_[0.5, np.ones(n - 2), 0.5]
    u = np.zeros(n)
    slope = -m.tau / (m.uf - m.u0)
    for travel in (1.3, 1.9, 2.0, 2.04, 2.08, 2.12):
        for _ in range(15):
            t = np.minimum(m.K * u, np.maximum(m.tau + slope * (u - m.u0), 0))
            r = steel @ u + area * t
            r[-1] -= k * travel
            if abs(r).max() < 1e-8:
                break
            dt = np.where(u < m.u0, m.K, np.where(u < m.uf, slope, 0))
            u -= np.linalg.solve(steel + np.diag(area * dt), r)
        else:
            pytest.fail("Incremental spring reference failed")
        assert abs(k * (travel - u[-1]) - m.at(travel).force) < 0.2


@pytest.mark.parametrize("energy,pressure", [(4, 0), (4, 8), (0.5, 0), (0.5, 8), (12, 0), (12, 8)])
def test_work_and_motion_under_displacement_control(energy, pressure):
    args = dict(energy=energy, pressure_mpa=pressure, free_length=50, frame_compliance=0.1)
    data = lab_case(args)
    p = data["points"]
    d = np.array([r["travel"] for r in p])
    f = np.array([r["f"] for r in p])
    release = data["properties"]["release_mj"]
    assert np.all(np.diff(d) >= -1e-11)
    assert release >= 0
    assert np.trapezoid(f, d) == pytest.approx(p[-1]["work_mj"] + release, rel=5e-5)
    if pressure == 0:
        assert p[-1]["work_mj"] == pytest.approx(2 * np.pi * 0.3 * 80 * energy)
    for r in p:
        assert r["travel"] == pytest.approx(r["u"] + r["free_mm"] + r["frame_mm"])
        assert r["u"] == pytest.approx(r["displacement"][-1], abs=1e-8)
    jumps = [(a, b) for a, b in pairwise(p) if a["travel"] == b["travel"]]
    assert len(jumps) == int(release > 0)
    for a, b in jumps:
        assert a["f"] > b["f"] and b["u"] > a["u"]


def test_secondary_branch_and_crosshead_inverse():
    m = LayeredPullout(
        Specimen(length=63.09, energy=12.273),
        ServiceCondition(pressure_mpa=3.448),
        rig=Rig(176.385, 0.1),
    )
    before = m.at(m.fold.travel, side="before")
    after = m.at(m.fold.travel)
    assert before.force > after.force and after.b > 0 and after.a == 0
    assert before.travel == pytest.approx(after.travel)
    assert before.end < after.end
    for state in m.path(36):
        if abs(state.travel - before.travel) > 1e-10:
            assert m.at(state.travel).force == pytest.approx(state.force, abs=1e-6)


def test_brittle_specimen_can_jump_directly_at_onset():
    m = LayeredPullout(Specimen(energy=0.5), rig=Rig(free_length=300))
    assert m.limit == 0
    assert m.at(m.onset.travel, side="before").force == pytest.approx(m.onset.force)
    assert m.at(m.onset.travel).force == 0
    assert m.at(m.onset.travel).end > m.onset.end
    assert all(p.stage != "front" for p in m.path())


def test_free_cord_override_preserves_embedded_modulus():
    m = LayeredPullout(rig=Rig(free_length=25, free_ea=12500))
    assert m.free_c == pytest.approx(0.002)
    assert m.EA == LayeredPullout().EA
    for a in [-1, np.inf, np.nan]:
        with pytest.raises(ValueError):
            Rig(frame_compliance=a)
    with pytest.raises(ValueError):
        lab_case({"free_ea": 0.001})


def test_identify_frame_and_cord_using_independent_gauge_lengths():
    gauges = np.array([20, 50, 100, 125])
    k = 1 / (gauges / 25000 + 0.0002)
    rig = Rig.from_gauge_tests(60, gauges, k)
    assert rig.free_ea == pytest.approx(25000)
    assert rig.frame_compliance == pytest.approx(0.2)
    assert LayeredPullout(rig=rig).external_c == pytest.approx(0.0026)
    for lengths, stiffness in [
        ([25, 25], [100, 110]),
        ([1], [100]),
        ([20, 40], [3, 5]),
        ([20, 40], [500, 50]),
        ([20, 40], [0, 30]),
        ([20, 40], [1, np.nan]),
    ]:
        with pytest.raises(ValueError):
            Rig.from_gauge_tests(60, lengths, stiffness)


def test_tension_holdout_loads_do_not_enter_any_fit():
    d = tension_comparison()
    assert d["n"] == 7
    assert d["mae"] == pytest.approx(3.00779046)
    assert d["mae"] < d["two_mae"] < d["linear_mae"]
    assert d["knots_pct"][0] == pytest.approx(3, abs=0.1)
    changed = [(x, y if r["fit"] else y * 3) for (x, y), r in zip(TENSION, d["rows"], strict=True)]
    again = tension_comparison(changed)
    for key in ("prediction", "linear", "two"):
        assert [r[key] for r in d["rows"]] == [r[key] for r in again["rows"]]
