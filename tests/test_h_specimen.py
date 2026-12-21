"""H specimen checks: two physical bars, two distributed shear foundations."""

from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

from cord_debond import LayeredPullout, ServiceCondition, Specimen, identify_abrupt
from cord_debond import TestRig as Rig
from cord_debond.benchmarks import CHEN_Y9C, h_comparison
from cord_debond.lab import lab_case


def test_two_bars_and_gap_assembled_without_series_formula():
    m = LayeredPullout(Specimen(length=25), rig=Rig(20, 0.1, support_length=50))
    # Unknown absolute displacements of both steel bars. The trial rubber is
    # fixed, the support rubber translates by D. Join loaded nodes by a spring.
    err = []
    for n in (21, 41, 81):
        lhs = np.zeros((2*n, 2*n))
        rhs = np.zeros(2*n)
        for i, length in enumerate((25, 50)):
            dz = length / (n - 1)
            b = np.diff(np.eye(n), axis=0)
            foundation = m.P * m.K * dz * np.r_[0.5, np.ones(n-2), 0.5]
            block = slice(i*n, (i+1)*n)
            lhs[block, block] = m.EA / dz * (b.T @ b) + np.diag(foundation)
            rhs[block] = i * foundation  # 1 mm crosshead motion
        gap = np.zeros(2*n)
        gap[-1], gap[n-1] = 1, -1
        spring = 1 / (20 / m.EA + 0.0001)
        lhs += spring * np.outer(gap, gap)
        u = np.linalg.solve(lhs, rhs)
        err.append(abs(spring * (gap @ u) - m.at(1).force))
    assert err[2] < 0.07 * err[0]
    assert err[2] < 0.002


@pytest.mark.parametrize("energy,pressure", [(4, 0), (4, 8), (0.5, 0), (0.5, 6)])
def test_support_is_elastic_releases_energy_and_carries_same_force(energy, pressure):
    rig = Rig(20, 0.1, support_length=50)
    m = LayeredPullout(Specimen(length=25, energy=energy),
                       ServiceCondition(pressure_mpa=pressure), rig=rig)
    z = np.linspace(0, 50, 1025)
    for pt in m.path(16):
        profile = m.support_fields(pt, z)
        np.testing.assert_allclose(profile["slip"] + profile["layer"] + profile["rubber"],
                                   profile["displacement"], atol=1e-13)
        assert profile["axial"][0] == 0
        assert profile["axial"][-1] == pytest.approx(pt.force)
        assert m.P * np.trapezoid(profile["traction"], z) == pytest.approx(pt.force, rel=2e-7)
        # The integral includes steel, rubber and intact interface springs.
        density = profile["axial"]**2 / (2*m.EA) + 0.5*m.P*profile["traction"]**2/m.K
        assert np.trapezoid(density, z) == pytest.approx(m.support_c*pt.force**2/2, rel=4e-7)
        assert pt.travel == pytest.approx(
            pt.end + (m.free_c + m.frame_c) * pt.force + profile["displacement"][-1]
        )
    result = lab_case(dict(length=25, free_length=20, frame_compliance=0.1,
                           support_length=50, energy=energy, pressure_mpa=pressure))
    points = result["points"]
    for r in points:
        assert r["travel"] == pytest.approx(r["u"] + r["support_mm"] + r["free_mm"] + r["frame_mm"])
        assert r["support"]["axial"][-1] == pytest.approx(r["f"], abs=1e-8)
    work = sum((b["travel"] - a["travel"]) * (a["f"] + b["f"]) / 2 for a, b in pairwise(points))
    assert work == pytest.approx(points[-1]["work_mj"] + result["properties"]["release_mj"],
                                 rel=5e-5)


def test_support_changes_fold_and_must_not_fail():
    sample = Specimen(length=25)
    single = LayeredPullout(sample, rig=Rig(20))
    h = LayeredPullout(sample, rig=Rig(20, support_length=50))
    assert h.peak.force == pytest.approx(single.peak.force)
    assert h.peak.travel - single.peak.travel == pytest.approx(h.peak.force*h.support_c)
    assert h.fold.a > single.fold.a
    for length in (-1, 10, 25, 25.1, float("nan")):
        with pytest.raises(ValueError):
            LayeredPullout(sample, rig=Rig(20, support_length=length))
    with pytest.raises(ValueError):
        single.support_fields(single.peak, [0])
    with pytest.raises(ValueError):
        h.support_fields(h.onset, [55])


@pytest.mark.parametrize("support", [0, 50])
def test_identification_roundtrip_with_independent_gap_and_frame(support):
    rig = Rig(20, 0.125, 28000, support)
    sample = Specimen(length=25, layer=0.12, energy=1.5, rubber_g=2.7)
    m = LayeredPullout(sample, rig=rig)
    assert m.jump
    guess = replace(sample, energy=11, rubber_g=1.5)
    inferred = identify_abrupt(guess, rig=rig, force=m.peak.force, travel=m.peak.travel)
    assert inferred.G == pytest.approx(m.G)
    assert inferred.specimen.rubber_g == pytest.approx(sample.rubber_g)
    for f, d in ((1, 0), (0, 1), (np.inf, 1), (10, 0.00001), (2000, 10)):
        with pytest.raises(ValueError):
            identify_abrupt(guess, rig=rig, force=f, travel=d)


def test_h_temperature_estimators_do_not_see_holdouts():
    data = h_comparison()
    changed = h_comparison([y + 10 for y in CHEN_Y9C])
    assert data["n"] == 7
    assert data["mae"] == pytest.approx(3.32174461)
    assert data["linear_mae"] < data["mae"] < data["demo_mae"]
    assert data["mae"] != changed["mae"]
    for a, b in zip(data["rows"], changed["rows"], strict=True):
        assert {**a, "actual": b["actual"]} == b
        if a["fit"]:
            assert a["actual"] == pytest.approx(a["prediction"])
            assert a["travel"] == pytest.approx(a["observed_travel"])
