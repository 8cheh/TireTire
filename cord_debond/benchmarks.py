"""Reproducible comparisons. No measured curve is used by the demo preset."""

import json
from dataclasses import replace
from functools import lru_cache
from math import pi

import numpy as np

from .environment import (
    CORD_MODULUS_PER_C,
    ENERGY_PER_C,
    REFERENCE_TEMPERATURE_C,
    STIFFNESS_PER_C,
    STRENGTH_PER_C,
    ServiceCondition,
)
from .identification import identify_abrupt
from .layered import LayeredPullout, Specimen, TestRig
from .relaxation import PronySeries

# Jiang et al., Polymers 14, 3098 (2022), Fig. 11, CC BY 4.0.
# Approximate ordinate centres in the 1937 x 1660 publisher PNG. The 35 d
# blue marker is obscured. Do not impute or score the missing observation.
JIANG_Y = {
    30: (351, 384, 264, 260, 421, 468, 508, 584, 697),
    60: (351, 330, 159, 228, 273, 505, 798, 838, 908),
    90: (351, 472, 513, 586, 560, None, 706, 990, 1126),
}

# Li et al., Adv. Mater. Sci. Eng. (2019), Table 1, *experimental* column.
BELT = ((50, 4422), (70, 5664), (80, 6807), (100, 8652))

# Chen, Li & Liu, AIP Advances 12, 055305 (2022), CC BY 4.0.
# Approximate marker centres, zero-based pixels; see MODEL.md for axes.
# Different specimens from Li (2019). A = force / short embedment, N/mm.
CHEN_Y4 = (60.8, 107.9, 125.0, 150.3, 155.3, 163.7, 180.4, 184.9)
CHEN_X3 = (409, 387, 355, 325, 314, 302, 278, 263)
CHEN_Y9C = (247.0, 280.0, 304.5, 320.0, 333.9, 344.0, 351.5)

# X. Yang, University of Birmingham, Fig. 3.11. Approximate ordinate
# medians for tread rubber at 20% and 10% strain, in the crop in MODEL.md.
YANG_SECONDS = (5, 10, 15, 20, 30, 40, 50, 60, 80, 100, 125, 150, 175, 200,
                250, 300, 350, 400, 450, 500, 550, 600, 675, 750, 825, 900, 950)
YANG_20 = (389, 459, 486, 519, 551, 580, 596.5, 616, 638, 653, 669, 682, 693, 704,
           716, 723, 735, 742, 754, 760, 761, 768, 771, 774, 784, 779, 784)
YANG_10 = (460, 519, 562, 594, 625, 648, 661, 671, 694, 708, 714, 721, 731, 744,
           757, 765, 771, 772, 775, 781, 787, 786, 793, 797, 803, 802, 807)


def relaxation_comparison(red=YANG_20, blue=YANG_10):
    """Fit odd 20% observations. The distinct 10% trace never enters any fit."""
    time = np.array(YANG_SECONDS)
    y = 1 - (np.array(red)-79)*0.3/854
    other = 1 - (np.array(blue)-79)*0.3/854
    fit = np.arange(len(time)) % 2 == 0
    spectra = []
    estimates = []
    for n in range(1, 5):
        series = PronySeries.fit(time[fit], y[fit], arms=n, grid=2.0**np.arange(11))
        pred = series.retention(time)
        estimates.append(pred.tolist())
        spectra.append(dict(
            fractions=series.fractions, times=series.times,
            mae=float(np.mean(abs(pred[~fit]-y[~fit]))),
            other_mae=float(np.mean(abs(pred-other))),
        ))
    rows = [
        dict(x=int(t), actual=float(y[i]), other=float(other[i]), fit=bool(fit[i]),
             prediction=estimates[2][i], estimates=[p[i] for p in estimates])
        for i, t in enumerate(time)
    ]
    return dict(rows=rows, spectra=spectra, **_errors(rows))


def _errors(rows):
    held = [r for r in rows if not r["fit"]]
    diff = np.array([r["prediction"] - r["actual"] for r in held])
    return {
        "n": len(held),
        "mae": float(abs(diff).mean()),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "mape": float(100 * np.mean(abs(diff) / [r["actual"] for r in held])),
    }


def _fit_energy(specimen, force):
    """Invert the frictionless abrupt-front peak for one *effective* G."""
    m = LayeredPullout(specimen)
    u = force / (m.EA * m.beta * np.tanh(m.beta * m.L))
    if m.K * u >= m.tau:
        raise ValueError("calibration lies outside the abrupt branch")
    return float(m.K * u * u / 2)


def _peak(specimen):
    m = LayeredPullout(specimen)
    if not m.jump:
        raise ValueError("benchmark assumes abrupt local separation")
    return float(m.peak.force)


def belt_comparison(observations=BELT):
    """One length for calibration, three independent lengths for evaluation."""
    specimen = Specimen(
        length=50,
        radius=1.6,
        outer_radius=6.0,
        fill=0.7,
        steel_e=210000.0,
        layer=0.2,
        strength=14.0,
    )
    energy = _fit_energy(specimen, dict(observations)[50])
    rows = []
    for length, measured in observations:
        peak = _peak(replace(specimen, length=length, energy=energy))
        rows.append(
            {
                "x": length,
                "actual": measured,
                "prediction": peak,
                "fit": length == 50,
                "linear": length * dict(observations)[50] / 50,
            }
        )
    return dict(
        rows=rows,
        energy=energy,
        **_errors(rows),
        linear_mae=_errors([dict(r, prediction=r["linear"]) for r in rows])["mae"],
    )


def h_comparison(holdout=CHEN_Y9C):
    """Reconstruct eight ST1600 peaks, test seven separate mid-temperatures."""
    rig = TestRig(free_length=20, support_length=50)
    sample = Specimen(length=25, radius=2.5, outer_radius=6, fill=0.7,
                      steel_e=210000, layer=0, strength=25)
    # Infer both unknowns from calibration observations only. Neither an
    # inferred modulus nor a temperature slope comes from Figure 9.
    fit = {}
    for t, y, x in zip(range(-30, 41, 10), CHEN_Y4, CHEN_X3, strict=True):
        a = (216 - y) * 400 / 204.7
        travel = 12.04 if t == 10 else (x - 44) * 20 / 464  # Fig. 5 zoom
        model = identify_abrupt(sample, force=a * sample.length, travel=travel, rig=rig)
        fit[t] = (a, travel, model.specimen)

    # A second baseline keeps the project's illustrative environmental
    # slopes, normalized to pass through the measured 0 C calibration.
    ref = fit[0][2]
    dt = REFERENCE_TEMPERATURE_C
    demo = replace(
        ref,
        steel_e=ref.steel_e / (1 + CORD_MODULUS_PER_C * dt),
        rubber_g=ref.rubber_g * np.exp(-STIFFNESS_PER_C * dt),
        stiffness=ref.stiffness * np.exp(-STIFFNESS_PER_C * dt),
        energy=ref.energy * np.exp(-ENERGY_PER_C * dt),
        strength=ref.strength * np.exp(-STRENGTH_PER_C * dt),
    )
    checks = dict(zip(range(-25, 36, 10), holdout, strict=True))
    rows = []
    for t in range(-30, 41, 5):
        if t in fit:
            actual, travel, material = fit[t]
            direct = actual
        else:
            a0, _, left = fit[t - 5]
            a1, _, right = fit[t + 5]
            material = replace(sample, rubber_g=(left.rubber_g + right.rubber_g) / 2,
                               energy=(left.energy + right.energy) / 2)
            direct = (a0 + a1) / 2
            actual = 300 - 250 * (checks[t] - 223.1) / 137.6
            travel = None
        m = LayeredPullout(material, rig=rig)
        baseline = LayeredPullout(demo, ServiceCondition(temperature_c=t), rig=rig)
        rows.append(dict(
            x=t, actual=actual, fit=t in fit, prediction=float(m.peak.force / m.L),
            linear=direct, demo=float(baseline.peak.force / m.L),
            observed_travel=travel, travel=float(m.peak.travel), rubber_g=material.rubber_g,
            energy=material.energy, support_mm=float(m.peak.force * m.support_c),
            single_travel=float(m.peak.travel - m.peak.force * m.support_c),
        ))
    return dict(rows=rows, **_errors(rows), **{
        name + "_mae": _errors([dict(r, prediction=r[name]) for r in rows])["mae"]
        for name in ("linear", "demo")
    })


def tire_comparison(temperature, markers):
    """In-curve holdout in immersion time, not prediction of unseen compounds."""
    s = Specimen(
        length=25,
        radius=0.5,
        outer_radius=5.5,
        fill=18 * (0.1 / 0.5) ** 2,
        layer=0.0,
        strength=12.0,
    )
    area = 2 * pi * s.radius * s.length
    observed = {7 * i: (1401 - y) * 8 / 1343 for i, y in enumerate(markers) if y is not None}
    knots = list(range(0, 57, 14))
    energies = [_fit_energy(s, observed[day] * area) for day in knots]
    rows = []
    for day, actual in observed.items():
        energy = float(np.interp(day, knots, energies))
        prediction = _peak(replace(s, energy=energy)) / area
        rows.append(
            {
                "x": day,
                "actual": actual,
                "prediction": prediction,
                "energy": energy,
                "fit": day in knots,
            }
        )
    direct = [
        dict(r, prediction=float(np.interp(r["x"], knots, [observed[d] for d in knots])))
        for r in rows
    ]
    return dict(
        temperature=temperature,
        rows=rows,
        linear_mae=_errors(direct)["mae"],
        **_errors(rows),
    )


# Fujita et al. (2013), Nippon Steel Technical Report 103, pp. 133–136.
# Only the black experimental markers for specimen A. Pixel centres relative
# to the crops documented in MODEL.md. Fig. 9 resolves the low-force portion.
FUJITA_9 = (
    (239, 650),
    (334, 623),
    (428, 585),
    (524, 574),
    (619, 551),
    (713, 500),
    (809, 180),
)
FUJITA_8 = (
    (374, 489),
    (408, 408),
    (444, 331),
    (478, 256),
    (514, 192),
    (547, 137),
    (583, 93),
    (616, 56),
    (638, 37),
)
TENSION = tuple(
    [(4 * (x - 50) / 950, 50 * (675 - y) / 627) for x, y in FUJITA_9]
    + [(10 * (x - 63) / 868, 400 * (618 - y) / 594) for x, y in FUJITA_8]
)


def tension_comparison(observations=TENSION):
    """Compare one, two and three linear segments for the unembedded cord."""
    strain, force = np.asarray(observations, float).T
    strain = strain / 100
    fit = np.zeros(len(strain), dtype=bool)
    fit[[0, 2, 4, 5, 7, 9, 11, 13, 15]] = True
    # Fit continuous piecewise linear responses by scanning possible splits
    # between training observations. No breakpoints come from held-out loads.
    x, y = strain[fit], force[fit]
    single = float(x @ y / (x @ x))

    def segmented(segments):
        best = None
        for i in range(2, len(x) - 1):
            k = x[:i] @ y[:i] / (x[:i] @ x[:i])
            for j in range(i + 2, len(x) - 1) if segments == 3 else [len(x)]:
                a, b = np.polyfit(x[i:j], y[i:j], 1)
                if not a > k > 0:
                    continue
                first = b / (k - a)
                if not x[i - 1] <= first <= x[i]:
                    continue
                knots, slopes = [first], [k, a]
                if segments == 3:
                    c, d = np.polyfit(x[j:], y[j:], 1)
                    if not 0 < c < a:
                        continue
                    second = (d - b) / (a - c)
                    if not x[j - 1] <= second <= x[j]:
                        continue
                    knots.append(second)
                    slopes.append(c)
                pred = k * strain
                for knot, diff in zip(knots, np.diff(slopes), strict=True):
                    pred += np.maximum(strain - knot, 0) * diff
                loss = np.sum((pred[fit] - y) ** 2)
                if best is None or loss < best[0]:
                    best = (loss, pred, knots, slopes)
        if best is None:
            raise ValueError("未找到满足刚度约束的连续折线")
        return best[1:]

    two, _, _ = segmented(2)
    three, knots, slopes = segmented(3)
    rows = [
        dict(
            x=float(z * 100),
            actual=float(f),
            fit=bool(flag),
            linear=float(single * z),
            two=float(t),
            prediction=float(p),
        )
        for z, f, flag, t, p in zip(strain, force, fit, two, three, strict=True)
    ]
    return dict(
        rows=rows,
        **_errors(rows),
        slopes=list(map(float, slopes)),
        knots_pct=[float(100 * v) for v in knots],
        linear_ea=single,
        linear_mae=_errors([dict(r, prediction=r["linear"]) for r in rows])["mae"],
        two_mae=_errors([dict(r, prediction=r["two"]) for r in rows])["mae"],
    )


@lru_cache(maxsize=1)
def comparisons():
    tire = [tire_comparison(t, y) for t, y in JIANG_Y.items()]
    return {
        "tire": tire,
        "tension": tension_comparison(),
        "belt": belt_comparison(),
        "h": h_comparison(),
        "relaxation": relaxation_comparison(),
        "tire_errors": _errors([r for group in tire for r in group["rows"]]),
    }


if __name__ == "__main__":
    print(json.dumps(comparisons(), indent=2, allow_nan=False))
