"""Monotone pull-out with an optional shear layer and a moving damage front.

mm, MPa, N.  The integration is exact within each linear branch.  No spatial
mesh is involved in finding the fronts or computing the loaded-end reaction.
See MODEL.md for the assumptions, jump criterion and validation envelope.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from math import acos, atan2, cos, cosh, hypot, isfinite, log1p, pi, sin, sqrt, tanh

import numpy as np

from .environment import (
    CORD_MODULUS_PER_C,
    ENERGY_PER_C,
    FRICTION_COEFFICIENT,
    HUMIDITY_RETENTION,
    REFERENCE_TEMPERATURE_C,
    STIFFNESS_PER_C,
    STRENGTH_PER_C,
    ServiceCondition,
)


@dataclass(frozen=True)
class Specimen:
    """Steel envelope radius, axial metal fraction and reference materials at 25 C."""

    radius: float = 0.3
    length: float = 80.0
    outer_radius: float = 1.0
    fill: float = 0.80
    steel_e: float = 200000.0
    layer: float = 0.1
    layer_g: float = 4.0
    rubber_g: float = 2.0
    stiffness: float = 8000.0
    strength: float = 6.5
    energy: float = 4.0
    mu: float = FRICTION_COEFFICIENT

    def __post_init__(self):
        for field in fields(self):
            x = getattr(self, field.name)
            if not isfinite(x) or x < 0 or (x == 0 and field.name not in ("layer", "mu")):
                raise ValueError(f"{field.name} 超出有效范围")
        if self.radius + self.layer >= self.outer_radius:
            raise ValueError("夹持外半径必须大于帘线半径与胶层厚度之和")
        if self.fill > 1:
            raise ValueError("有效金属面积比不能大于 1")


@dataclass(frozen=True)
class State:
    """Positions a and b delimit intact [0,a], softening [a,b] and sliding [b,L]."""

    a: float
    b: float
    start: float  # u(a)
    slope: float  # u'(a)
    end: float
    force: float
    stage: str


def _first_zero(func, hi):
    """Positive to negative crossing, or right endpoint if still increasing."""
    if func(0.0) <= 0:
        return 0.0
    if func(hi) >= 0:
        return hi
    lo = 0.0
    for _ in range(50):
        mid = (lo + hi) * 0.5
        if func(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) * 0.5


class LayeredPullout:
    """Axial shear lag with monotone bilinear cohesion + mobilized friction."""

    def __init__(self, specimen: Specimen | None = None, condition: ServiceCondition | None = None):
        specimen = specimen if specimen is not None else Specimen()
        condition = condition if condition is not None else ServiceCondition()
        self.specimen = s = specimen
        self.condition = condition
        dt = condition.temperature_c - REFERENCE_TEMPERATURE_C
        if not -50 <= condition.temperature_c <= 150 or not isfinite(condition.pressure_mpa):
            raise ValueError("温度或压力超出模型范围")
        wet = 1 - (1 - HUMIDITY_RETENTION) * condition.relative_humidity
        shear = wet * np.exp(-STIFFNESS_PER_C * dt)
        self.L = s.length
        self.P = 2 * pi * s.radius
        self.EA = s.steel_e * pi * s.radius**2 * s.fill * (1 - CORD_MODULUS_PER_C * dt)
        self.q = self.P / self.EA
        # Same force per axial length in each annulus, referenced to steel area.
        mid = s.radius + s.layer
        self.ca = s.radius * log1p(s.layer / s.radius) / (s.layer_g * shear)
        self.cm = s.radius * log1p((s.outer_radius - mid) / mid) / (s.rubber_g * shear)
        self.c = self.ca + self.cm
        self.k = s.stiffness * shear
        self.K = 1 / (self.c + 1 / self.k)
        self.tau = s.strength * wet * np.exp(-STRENGTH_PER_C * dt)
        self.G = s.energy * wet * np.exp(-ENERGY_PER_C * dt)
        self.residual = s.mu * condition.pressure_mpa
        if self.residual >= self.tau:
            raise ValueError("摩擦极限 μp 已达到界面强度，请降低压力或提高参考强度")
        self.d0 = self.tau / self.k
        self.df = 2 * self.G / self.tau
        if self.df <= self.d0:
            raise ValueError("断裂能不足，双线性内聚律没有软化段")
        self.beta = sqrt(self.q * self.K)
        self.uf = self.df + self.c * self.residual
        self.u0 = self.tau / self.K
        self.jump = self.uf <= self.u0
        if self.jump:
            # Equal forward work on the intact and sliding branches. This
            # replaces a multi-valued local law, not a failed Newton iteration.
            h = self.residual
            self.u0 = (h + sqrt(self.K * (self.tau - h) * (self.df - h / self.k))) / self.K
            self.omega = 0.0
        else:
            self.omega = sqrt(self.q * (self.tau - self.residual) / (self.uf - self.u0))
        if not isfinite(self.beta * self.L) or self.beta * self.L > 300:
            raise ValueError("长度超过当前剪滞模型的数值范围")
        self.onset = self.elastic(self.u0)
        self.stop = 1.0 if self.jump else 2.0
        turn = _first_zero(lambda x: self._sensitivity(x)[0], 1.0)
        self.peak_progress = _first_zero(lambda x: self._sensitivity(x)[1], turn)
        self.limit = self.stop if turn == 1.0 else turn
        self.fold = self.front(self.limit)
        self.peak = self.front(self.peak_progress)
        self.landing = None
        if self.limit < self.stop and self.front(self.stop).end > self.fold.end:
            # Pressure may leave a partially softened stable branch after the jump.
            self.landing = self._invert(self.fold.end, 1.0, self.stop)

    def elastic(self, u):
        if not 0 <= u <= self.u0:
            raise ValueError("位移超出弹性段")
        return State(
            self.L,
            self.L,
            u,
            self.beta * u * tanh(self.beta * self.L),
            u,
            self.EA * self.beta * u * tanh(self.beta * self.L),
            "elastic",
        )

    def sliding(self, end):
        slope = self.q * self.residual * self.L
        start = end - 0.5 * slope * self.L
        if not isfinite(end) or start < self.uf - 1e-9 * max(self.uf, 1.0):
            raise ValueError("整段滑移所需的位移不足")
        return State(0.0, 0.0, start, 0.0, end, self.EA * slope, "sliding")

    def _soft(self, start, slope, x):
        """Transfer u, u' across distance x using a cancellation-free cosine."""
        w = self.omega
        t = self.tau - w * w / self.q * (start - self.u0)
        u = start + slope * np.sin(w * x) / w + 2 * self.q * t * (np.sin(w * x / 2) / w) ** 2
        v = slope * np.cos(w * x) + self.q * t * np.sin(w * x) / w
        return u, v

    def front(self, progress):
        """0..1 advances damage to the free end; 1..2 softens that end."""
        if not 0 <= progress <= (1 if self.jump else 2):
            raise ValueError("前沿参数超出范围")
        a = self.L * max(1 - progress, 0.0)
        start = self.u0 + max(progress - 1, 0.0) * (self.uf - self.u0)
        slope = self.beta * self.u0 * tanh(self.beta * a)
        b, u, v = a, start, slope
        if not self.jump:
            # First point at which T = residual, with nonnegative axial strain.
            w = self.omega
            t = max(self.residual, self.tau - w * w / self.q * (start - self.u0))
            j = slope * w / self.q
            if t <= self.residual or progress == 2:
                b = a
            else:
                angle = acos(min(1.0, self.residual / hypot(t, j))) - atan2(j, t)
                b = min(self.L, a + max(0.0, angle) / w)
            u, v = self._soft(start, slope, b - a)
        tail = self.L - b
        acc = self.q * self.residual
        end = u + v * tail + 0.5 * acc * tail**2
        return State(a, b, start, slope, end, self.EA * (v + acc * tail), "front")

    def _sensitivity(self, x):
        """Signs of dU/dx and dF/dx during front advance x in [0,1].

        Transfer the linearized field through each zone. On the continuous
        branch cancel the common positive factor L*u'(a) before a -> 0.
        """
        st = self.front(x)
        tail = self.L - st.b
        if self.jump:
            dv = self.q * (self.residual - self.K * self.u0 / cosh(self.beta * st.a) ** 2)
            return st.slope + dv * tail, dv
        w = self.omega
        angle = w * (st.b - st.a)
        j = self.beta * tanh(self.beta * st.a)
        du = cos(angle) + j * sin(angle) / w
        dv = j * cos(angle) - w * sin(angle)
        return du + dv * tail, dv

    def _invert(self, end, lo, hi):
        """Locate the stable crossing bracketed by a lower and upper displacement."""
        for _ in range(55):
            mid = (lo + hi) / 2
            if self.front(mid).end < end:
                lo = mid
            else:
                hi = mid
        return hi

    def at(self, end, *, side="after"):
        """State at an imposed displacement in mm on a virgin monotone test.

        At a force drop, use side="before" for the left limit. This function
        is stateless. Do not use it to simulate unloading.
        """
        if not isfinite(end) or end < 0 or side not in ("before", "after"):
            raise ValueError("请输入非负有限位移，并选择 before 或 after")
        if end < self.u0:
            return self.elastic(end)
        if end < self.fold.end:
            return self.front(self._invert(end, 0.0, self.limit))
        if end == self.fold.end and (side == "before" or self.limit == self.stop):
            return self.fold
        if self.landing is not None and end < self.front(self.stop).end:
            return self.front(self._invert(end, self.landing, self.stop))
        return self.sliding(end)

    def path(self, resolution=72):
        """Trace the first displacement-controlled branch, then the sliding tail.

        Force and displacement extrema are localized independently of sampling.
        A jump consists of two equilibria at equal end displacement.
        """
        if not isinstance(resolution, int) or not 8 <= resolution <= 1000:
            raise ValueError("路径分辨率须为 8 到 1000 之间的整数")
        limit = self.limit
        peak = self.peak_progress
        states = [self.elastic(u) for u in np.linspace(0, self.u0, resolution // 2)]
        steps = np.unique(np.r_[np.linspace(0, limit, resolution + 1), peak, min(1.0, limit)])
        for p in steps[1:]:
            point = self.front(float(p))
            if point.end < states[-1].end - 1e-8:
                raise ArithmeticError("检测到未解析的回折点")
            if point.end > states[-1].end or abs(point.force - states[-1].force) > 1e-9:
                states.append(point)
        end = states[-1].end
        if limit < self.stop:
            if self.landing is not None:
                states.extend(
                    self.front(x) for x in np.linspace(self.landing, self.stop, resolution // 3)
                )
                end = states[-1].end
            else:
                states.append(self.sliding(end))
        for u in np.linspace(end, max(1.25 * end, end + 0.25), resolution // 5 + 1)[1:]:
            states.append(self.sliding(u))
        return states

    def fields(self, point, z):
        """Recover fields without differentiating a sampled displacement."""
        z = np.asarray(z, float)
        if np.any(~np.isfinite(z)) or np.any((z < 0) | (z > self.L)):
            raise ValueError("坐标须落在埋入段内")
        a, b = point.a, point.b
        e = np.minimum(z, a)
        u = point.start * np.cosh(self.beta * e) / cosh(self.beta * a)
        v = self.beta * point.start * np.sinh(self.beta * e) / cosh(self.beta * a)
        t = self.K * u
        if b > a:
            us, vs = self._soft(point.start, point.slope, np.clip(z - a, 0.0, b - a))
            ts = self.tau - self.omega**2 / self.q * (us - self.u0)
            u, v, t = (
                np.where(z >= a, value, old)
                for value, old in zip((us, vs, ts), (u, v, t), strict=True)
            )
        sliding = (z > b) | (b == 0)
        x = np.maximum(z - b, 0.0)
        u = u + v * x + 0.5 * self.q * self.residual * x * x
        v = v + self.q * self.residual * x
        t = np.where(sliding, self.residual, t)
        d = u - self.c * t
        progress = np.clip((d - self.d0) / (self.df - self.d0), 0.0, 1.0)
        return {
            "displacement": u,
            "slip": d,
            "layer": self.ca * t,
            "rubber": self.cm * t,
            "traction": t,
            "axial": self.EA * v,
            "softening": progress,
        }
