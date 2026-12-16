"""Reproducible comparisons. No measured curve is used by the demo preset."""

import json
from dataclasses import replace
from functools import lru_cache
from math import pi

import numpy as np

from .layered import LayeredPullout, Specimen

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
        temperature=temperature, rows=rows, linear_mae=_errors(direct)["mae"], **_errors(rows)
    )


@lru_cache(maxsize=1)
def comparisons():
    tire = [tire_comparison(t, y) for t, y in JIANG_Y.items()]
    return {
        "tire": tire,
        "belt": belt_comparison(),
        "tire_errors": _errors([r for group in tire for r in group["rows"]]),
    }


if __name__ == "__main__":
    print(json.dumps(comparisons(), indent=2, allow_nan=False))
