"""Checks of the time-domain reduction using different governing equations."""

import numpy as np
import pytest

from cord_debond import (
    BELT_PRONY,
    TREAD_PRONY,
    LayeredPullout,
    PronySeries,
    RelaxationTest,
    Specimen,
)
from cord_debond import TestRig as Rig
from cord_debond.benchmarks import YANG_10, YANG_20, relaxation_comparison
from cord_debond.relaxation_lab import relaxation_case


@pytest.mark.parametrize("rig", [Rig(), Rig(50, 0.1), Rig(20, 0.1, support_length=50)])
def test_frequency_response_converges_to_continuum(rig):
    m = LayeredPullout(Specimen(length=25 if rig.support_length else 80), rig=rig)
    hz = np.r_[0, np.logspace(-8, 8, 81)]
    err = []
    for n in (21, 41, 81):
        solver = RelaxationTest(m, nodes=n)
        assert np.min(solver.strengths) >= 0
        omega = 2j * np.pi * hz[:, None]
        numerical = solver.relaxed + (omega / (omega + solver.rates.ravel())) @ solver.strengths.ravel()
        continuum = solver.dynamic_stiffness(hz)
        assert continuum[0].imag == 0
        assert continuum[-1].real == pytest.approx(m.apparent_stiffness)
        assert np.min(continuum.imag) >= 0
        err.append(float(np.max(np.abs(numerical / continuum - 1))))
    assert err[2] < 0.065 * err[0]
    assert err[2] < 3e-5


def _backward_euler(m, spectrum, n, dt):
    """Directly integrate dashpot strains and solve the steel nodes each step.

    No spatial eigenvectors or apparent relaxation spectrum are used here.
    The prescribed end of this test is attached to a finite external spring.
    """
    dz = m.L / (n-1)
    area = m.P * dz * np.r_[0.5, np.ones(n-2), 0.5]
    diff = np.diff(np.eye(n), axis=0)
    rod = m.EA / dz * (diff.T @ diff)
    loading = np.zeros(n)
    loading[-1] = 1 / m.external_c
    g = np.asarray(spectrum.fractions)
    f = 1 / (1 + dt / np.asarray(spectrum.times))
    alpha = 1 - g @ (1-f)
    c = 1/m.k + m.ca
    denom = m.cm + c * alpha
    lhs = rod + np.diag(loading + area * alpha/denom)
    memory = np.zeros((g.size, n))
    rows = []
    for step in range(1, round(10/dt)+1):
        t = step * dt
        travel = 0.05 * min(t/2, 1)
        history = (g*f) @ memory
        u = np.linalg.solve(lhs, travel * loading + area * history / denom)
        traction = (alpha * u - history) / denom
        rubber = u - c * traction
        memory = f[:, None]*memory + (1-f)[:, None]*rubber
        if step % round(1/dt) == 0:
            rows.append([(travel-u[-1])/m.external_c, u[-1], np.max(traction)])
    return np.array(rows)


def test_exact_ramp_and_hold_against_direct_incremental_update():
    m = LayeredPullout(rig=Rig(50, 0.15))
    spectrum = PronySeries((0.3, 0.2, 0.1), (0.07, 2.0, 18))
    solver = RelaxationTest(m, spectrum, nodes=13)
    trace = solver.ramp_hold(0.05, 2, np.arange(1, 11))
    want = np.column_stack((trace.force, trace.end, trace.max_traction))
    errors = []
    for dt in (0.05, 0.025, 0.0125):
        numeric = _backward_euler(m, spectrum, 13, dt)
        errors.append(np.max(abs(numeric/want - 1)))
    assert errors[2] < 0.28 * errors[0]
    assert errors[2] < 0.0008


@pytest.mark.parametrize("spectrum", [BELT_PRONY, TREAD_PRONY, PronySeries((0.45,), (0.5,))])
def test_passivity_work_limit_and_time_sampling(spectrum):
    m = LayeredPullout(Specimen(length=25), rig=Rig(20, 0.2, support_length=50))
    solver = RelaxationTest(m, spectrum, nodes=31)
    time = np.r_[np.linspace(0, 2, 401), 60, 602, 1e6]
    curve = solver.ramp_hold(0.05, 2, time)
    assert curve.force[0] == 0
    assert np.all(np.diff(curve.force[:401]) > 0)
    assert curve.force[-1] < curve.force[400]
    # A short relaxation time reaches the same rounded plateau at both samples.
    assert np.all(np.diff(curve.force[400:]) <= 0)
    assert np.min(np.diff(curve.dissipated)) > -1e-11
    assert curve.work[-1] == pytest.approx(np.trapezoid(curve.force, curve.travel), rel=2e-6)
    assert curve.work[-1] == curve.work[400]
    assert curve.balance < 1e-7
    assert curve.force[-1] == pytest.approx(0.05 * solver.relaxed)
    assert curve.stored[-1] == pytest.approx(0.5 * curve.force[-1] * 0.05)
    assert curve.max_strain[-1] > 0
    np.testing.assert_allclose(curve.travel, curve.end + curve.support +
                               (m.free_c + m.frame_c)*curve.force, atol=1e-13)
    coarse = solver.ramp_hold(0.05, 2, [0, 2, 60, 602, 1e6])
    np.testing.assert_allclose(coarse.force, curve.force[[0, 400, 401, 402, 403]], atol=1e-10)
    quick = solver.ramp_hold(0.05, 1e-12, [1e-12])
    assert quick.force[0] == pytest.approx(0.05 * solver.instantaneous)
    assert abs(quick.dissipated[0]) < 1e-12


def test_rubber_step_retention_and_invalid_inputs():
    assert BELT_PRONY.retention(0) == 1
    assert BELT_PRONY.retention(1e6) == pytest.approx(1 - 0.092 - 0.104)
    assert BELT_PRONY.retention(10) == pytest.approx(
        0.804 + 0.092*np.exp(-10/7.089) + 0.104*np.exp(-10/253.51)
    )
    for fractions, times in [((), ()), ((0.7, 0.4), (1, 2)), ((0,), (1,)), ((0.4,), (0,)),
                             ((0.3, 0.2), (2,)), ((np.nan,), (1,)), ((0.2,), (True,))]:
        with pytest.raises(ValueError):
            PronySeries(fractions, times)
    s = RelaxationTest(LayeredPullout())
    for d, ramp, samples in [(s.model.u0, 1, [0]), (0.1, 0, [1]), (.1, 1, [0, -1]),
                             (.1, 1, [1, 0]), (.1, 1, []), (np.nan, 1, [1])]:
        with pytest.raises(ValueError):
            s.ramp_hold(d, ramp, samples)
    with pytest.raises(ValueError):
        s.dynamic_stiffness(-1)


def test_positive_grid_fit_recovers_known_series_and_does_not_leak():
    times = np.geomspace(0.05, 1000, 30)
    exact = PronySeries((0.13, 0.24), (2, 128))
    fit = PronySeries.fit(times, exact.retention(times), arms=2, grid=2.**np.arange(11))
    assert fit.times == exact.times
    np.testing.assert_allclose(fit.fractions, exact.fractions, atol=1e-12)
    for gs, n in [([1, 1], 2), ([1, 2], 3), ([0, 1], 1), ([], 1)]:
        with pytest.raises(ValueError):
            PronySeries.fit(times, exact.retention(times), arms=n, grid=gs)
    with pytest.raises(ValueError):
        PronySeries.fit([0, 0], [1, 1], arms=1, grid=[1])
    with pytest.raises(ValueError):
        PronySeries.fit([1, 2], [1, 1], arms=1, grid=[1])
    d = relaxation_comparison()
    changed = relaxation_comparison([v if i%2==0 else v+50 for i, v in enumerate(YANG_20)],
                                    [v-50 for v in YANG_10])
    assert d["n"] == 13 and d["mae"] == pytest.approx(0.00150539979)
    assert d["mae"] != changed["mae"]
    for before, after in zip(d["spectra"], changed["spectra"], strict=True):
        assert before["times"] == after["times"]
        assert before["fractions"] == after["fractions"]
        assert before["other_mae"] != after["other_mae"]


def test_relaxation_lab_validates_protocol_and_displays_components():
    request = dict(inputs=dict(length=25, support_length=50, free_length=20, frame_compliance=0.1),
                   spectrum="yang3", ramp=2, hold=600, travel=0.05)
    d = relaxation_case(request)
    assert d["mesh_error"] < 2e-4 and d["balance"] < 1e-7
    a, b = d["points"][d["ramp_end"]], d["points"][-1]
    assert b["time_s"]-a["time_s"] == 600
    assert b["force_N"] < a["force_N"] < a["elastic_N"]
    assert b["travel_mm"] == pytest.approx(sum(b[k+"_mm"] for k in ("end","free","frame","support")))
    assert b["work_mJ"] == pytest.approx(b["stored_mJ"] + b["dissipated_mJ"])
    for bad in [dict(spectrum="no"), dict(hold=-1), dict(travel=40), dict(ramp=True),
                dict(inputs={"force_limit":1}), dict(typo=True), dict(spectrum="custom"),
                dict(spectrum="custom", fractions=[0.6, 0.5], times=[1, 50]),
                dict(spectrum="custom", fractions=[0.2], times=[float("nan")])]:
        with pytest.raises(ValueError):
            relaxation_case({**request, **bad})


def test_large_record_is_chunked_without_restarting_the_ramp():
    s = RelaxationTest(LayeredPullout(), nodes=61)
    long = np.linspace(0, 400, 7001)
    full = s.ramp_hold(.05, 2, long)
    indices = [0, 300, 6556, 6557, 6558, 7000]
    sub = s.ramp_hold(.05, 2, long[indices])
    np.testing.assert_allclose(full.force[indices], sub.force)
    np.testing.assert_allclose(full.end[indices], sub.end)
