"""Independent checks of the contact length, release, travel and force cutoff."""

import json
from itertools import pairwise
from math import pi

import numpy as np
import pytest

from cord_debond import Extraction, LayeredPullout, ServiceCondition, Specimen, Withdrawal
from cord_debond import TestRig as Rig
from cord_debond.lab import lab_case


@pytest.mark.parametrize("pressure,energy,free", [
    (0, 4, 0), (8, 4, 0), (6, 4, 0), (8, 4, 50), (0, 0.5, 50), (8, 0.5, 50),
    (8, 12, 20), (2, 12, 20),
])
def test_contact_and_reaction_from_independent_bar_integral(pressure, energy, free):
    m = LayeredPullout(Specimen(energy=energy), ServiceCondition(pressure_mpa=pressure),
                       rig=Rig(free))
    test = Extraction(m)
    pts = test.path(24)
    assert max(p.force for p in pts) == pytest.approx(m.peak.force)
    assert pts[-1].stage == "out" and pts[-1].force == 0
    assert pts[-1].travel == pytest.approx(test.reference.start + m.L)
    assert np.all(np.diff([p.travel for p in pts]) >= 0)
    for i, p in enumerate(pts):
        before = i+1 < len(pts) and pts[i+1].travel == p.travel
        inv = test.at(p.travel, side="before" if before else "after")
        assert inv.force == pytest.approx(p.force, abs=1e-7)
        assert inv.end == pytest.approx(p.end)
        if not isinstance(p, Withdrawal):
            continue
        length = m.L - p.withdrawn
        # Integrate N/EA over material bars with a node exactly at the exit.
        z = np.unique(np.r_[0, length, m.L])
        f = test.fields(p, z)
        assert f["axial"][0] == 0
        assert f["axial"][-1] == pytest.approx(p.force, abs=1e-10)
        assert p.end == pytest.approx(p.start + np.trapezoid(f["axial"] / m.EA, z))
        assert p.end == pytest.approx(f["displacement"][-1])
        assert p.travel == pytest.approx(p.end + p.force * m.external_c)
        assert p.force == pytest.approx(2*pi*0.3 * length * 0.3 * pressure)
        assert np.all(np.isnan(f["slip"][z > length]))
        assert np.all(f["traction"][z > length] == 0)
        if length:
            assert f["slip"][0] >= m.df - 1e-12
        else:
            assert np.all(np.isnan(f["slip"]))


def test_half_contact_and_energy_slope():
    test = Extraction(LayeredPullout(condition=ServiceCondition(pressure_mpa=8)))
    tail = [s for s in test.path(40) if isinstance(s, Withdrawal)]
    mid = tail[20]
    assert mid.withdrawn == pytest.approx(40)
    assert mid.force == pytest.approx(tail[0].force / 2)
    assert test.energy(tail[-1])["sliding"] == pytest.approx(0.5*tail[0].force*80)
    # dW/dD = F, including newly released shear storage and newly exposed steel.
    for p in tail[1:-1]:
        eps = 1e-4
        dw = (test.energy(test.at(p.travel+eps))["total"]
              - test.energy(test.at(p.travel-eps))["total"])
        assert dw / (2*eps) == pytest.approx(p.force, abs=5e-7)


def test_recoil_shrinks_contact_during_jump_not_after_it():
    m = LayeredPullout(condition=ServiceCondition(pressure_mpa=8), rig=Rig(50, 0.1))
    t = Extraction(m)
    before, after = t.at(m.fold.travel, side="before"), t.at(m.fold.travel)
    assert before == m.fold
    assert 0 < after.withdrawn < 1
    assert after.force < m.at(m.fold.travel).force
    assert after.travel == before.travel
    assert after.end - before.end == pytest.approx(m.external_c*(before.force - after.force))
    assert after.force == pytest.approx(360.6923724)


def test_very_compliant_fixture_can_unload_directly_to_exit():
    m = LayeredPullout(condition=ServiceCondition(pressure_mpa=8), rig=Rig(12000))
    t = Extraction(m)
    assert t.at(t.end_travel, side="before").force > 0
    assert t.at(t.end_travel).force == 0
    assert [p.stage for p in t.path()[-2:]] == ["front", "out"]
    assert t.path()[-1].end == t.end_travel


def test_immediate_jump_uses_identical_travel_in_both_formulae():
    m = LayeredPullout(Specimen(length=10, energy=1), rig=Rig(200, 0.1))
    assert m.limit == 0
    assert m.onset.travel == m.fold.travel
    test = Extraction(m)
    before, after = next((a, b) for a, b in pairwise(test.path()) if a.travel == b.travel)
    assert test.at(before.travel, side="before").force == before.force
    assert test.at(after.travel).force == after.force == 0
    assert m.at(m.onset.travel).force == 0


@pytest.mark.parametrize("force", [10, 660, 689, 692.9])
def test_competing_tensile_limit_stops_on_rising_branch(force):
    m = LayeredPullout()
    paths = [Extraction(m, force_limit=force).path(n) for n in (8, 129)]
    assert paths[0][-1] == paths[1][-1]
    for path in paths:
        assert all(p.force < force for p in path[:-1])
        assert path[-1].stage == "limit"
        assert path[-1].force == pytest.approx(force)
        assert path[-1].travel < m.peak.travel
    test = Extraction(m, force_limit=force)
    assert test.at(test.end_travel) == test.rupture
    with pytest.raises(ValueError):
        test.at(test.end_travel + 0.001)
    assert Extraction(m, force_limit=m.peak.force).rupture.travel == m.peak.travel
    assert Extraction(m, force_limit=m.peak.force + 1).rupture is None


@pytest.mark.parametrize("energy,pressure", [(4, 8), (4, 0), (0.5, 6), (12, 2)])
def test_work_at_the_crosshead_including_exit(energy, pressure):
    args = dict(energy=energy, pressure_mpa=pressure, finite=True, free_length=50, frame_compliance=0.1)
    data = lab_case(args)
    json.dumps(data, allow_nan=False)
    pts = data["points"]
    w = np.trapezoid([p["f"] for p in pts], [p["travel"] for p in pts])
    assert w == pytest.approx(pts[-1]["work_mj"] + data["properties"]["release_mj"], rel=5e-5)
    assert data["balance"] < 1e-7
    assert all(p["contact_mm"] + p["withdrawn_mm"] == pytest.approx(80) for p in pts)
    for a, b in pairwise(pts):
        if a["travel"] == b["travel"]:
            assert a["work_mj"] > b["work_mj"]
    assert all(v is None for v in pts[-1]["slip"])
    assert pts[-1]["energy"]["steel"] == 0


def test_opt_in_keeps_original_sliding_plateau_and_validates_options():
    fixed = lab_case({"pressure_mpa": 8})
    assert fixed["points"][-1]["f"] == pytest.approx(361.91147369)
    assert fixed["points"][-1]["contact_mm"] == 80
    for bad in ({"finite": 1}, {"finite": "yes"}, {"force_limit": -1},
                {"force_limit": True}, {"force_limit": float("nan")}):
        with pytest.raises(ValueError):
            lab_case(bad)
    m = LayeredPullout()
    for bad in (True, 0, -1, float("inf")):
        with pytest.raises(ValueError):
            Extraction(m, force_limit=bad)
    test = Extraction(m)
    for value in (-1, float("nan"), test.end_travel+1):
        with pytest.raises(ValueError):
            test.at(value)
    with pytest.raises(ValueError):
        test.fields(test.path()[-1], [81])
