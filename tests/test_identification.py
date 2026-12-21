"""Parameter recovery and hold-out checks. Synthetic data are not experiments."""

from dataclasses import replace

import numpy as np
import pytest

from cord_debond import (
    Extraction, LayeredPullout, ServiceCondition, Specimen, Withdrawal, identify_abrupt, identify_tail,
)
from cord_debond import TestRig as Rig
from cord_debond.identification_lab import identification_case
from cord_debond.lab import lab_case


@pytest.mark.parametrize("support", [0, 50])
def test_pressured_identification_and_independent_holdout(support):
    rig = Rig(20, 0.15, support_length=support)
    sample = Specimen(length=25, energy=1.0)
    m = LayeredPullout(sample, ServiceCondition(pressure_mpa=4), rig=rig)
    test = Extraction(m)
    assert m.jump and m.peak_progress == 0
    unknown = replace(sample, energy=4, rubber_g=1.0)
    calibrated = identify_abrupt(unknown, rig=rig, pressure_mpa=4,
                                 travel=m.peak.travel, force=m.peak.force)
    assert calibrated.specimen.rubber_g == pytest.approx(sample.rubber_g)
    assert calibrated.G == pytest.approx(sample.energy)
    # No pressure or friction supplied to the independent tail fit.
    geometry = LayeredPullout(replace(sample, mu=0), rig=rig)
    pts = [p for p in test.path(40) if isinstance(p, Withdrawal)][2:-1]
    d = np.array([p.travel for p in pts]) + 0.7  # arbitrary displacement zero
    f = np.array([p.force for p in pts])
    fit = identify_tail(geometry, travel=d[::2], force=f[::2])
    assert fit.residual == pytest.approx(m.residual)
    assert fit.exit_travel == pytest.approx(test.end_travel + 0.7)
    assert fit.rms_mm < 1e-10
    np.testing.assert_allclose(fit.predict_travel(f[1::2]), d[1::2], atol=1e-9)
    with pytest.raises(ValueError):
        fit.predict_travel([1e6])


def test_rounded_synthetic_records_and_noise():
    m = LayeredPullout(condition=ServiceCondition(pressure_mpa=8), rig=Rig(50, 0.1))
    states = [p for p in Extraction(m).path(40) if isinstance(p, Withdrawal)][3::3]
    d = np.round([p.travel for p in states], 3)
    f = np.round([p.force for p in states], 2)
    fit = identify_tail(m, travel=d, force=f)
    assert fit.residual == pytest.approx(2.4, abs=1e-4)
    assert fit.rms_mm < 0.001
    noisy = f.copy()
    noisy[3:8] *= 0.85
    assert identify_tail(m, travel=d, force=noisy).rms_mm > 1.0


def test_inversion_rejects_inconsistent_branches_and_insufficient_signal():
    m = LayeredPullout(Specimen(length=120, energy=1), ServiceCondition(pressure_mpa=4))
    assert m.peak_progress > 0
    with pytest.raises(ValueError):
        identify_abrupt(m.specimen, travel=m.peak.travel, force=m.peak.force, pressure_mpa=4)
    for d, f in [([1, 2], [1, 0]), ([1, 2, 3], [1, 1, 1]), ([1, 2, 3], [50, 20, 60]),
                 ([1, 1, 3], [20, 15, 10]), ([1, 2, 3], [1000, 999, 998]),
                 ([1, 2, 3], [100, np.nan, 10]), ([1, 2, 3], [50, 50, 50-1e-10])]:
        with pytest.raises(ValueError):
            identify_tail(m, travel=d, force=f)


def test_lab_inversion_converts_working_properties_back_exactly_once():
    args = dict(length=25, energy=1, temperature_c=65, relative_humidity=0.3,
                pressure_mpa=1, support_length=50, free_length=20)
    case = lab_case(args)
    p = max(case["points"], key=lambda row: row["f"])
    result = identification_case(dict(method="peak", inputs=case["inputs"],
                                      force=p["f"], travel=p["travel"]))
    assert result["reference"] == pytest.approx({"rubber_g": 2, "energy": 1})
    assert result["energy"] == pytest.approx(case["properties"]["G"])
    assert result["support_mm"] == pytest.approx(p["support_mm"])


def test_measured_tail_reserves_even_points_for_validation():
    states = lab_case(dict(pressure_mpa=8, finite=True))["points"]
    pts = [p for p in states if p["stage"]=="withdrawal"][2:]
    request = dict(method="tail", travel=[p["travel"] for p in pts], force=[p["f"] for p in pts])
    result = identification_case(request)
    assert result["residual"] == pytest.approx(2.4)
    request["travel"][1] += 0.1
    changed = identification_case(request)
    assert result["residual"] == changed["residual"]
    assert changed["holdout_mae"] > 0.001
    for bad in [dict(method="tail", travel=[0], force=[0]), dict(method="bad"),
                dict(method="peak", travel=-2, force=3), [], {"inputs": None}]:
        with pytest.raises(ValueError):
            identification_case(bad)
