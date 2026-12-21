"""Monotone pull-out with an optional shear layer and a moving damage front.

mm, MPa, N.  The integration is exact within each linear branch.  No spatial
mesh is involved in finding the fronts or computing the loaded-end reaction.
See MODEL.md for the assumptions, jump criterion and validation envelope.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from math import acos, atan2, cos, cosh, exp, expm1, hypot, isfinite, log1p, pi, sin, sqrt, tanh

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
from .radial import (
    RadialCoupling,
    poisson_pressure_coefficient,
    thermal_mismatch_pressure,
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
class TestRig:
    """External series elements. Length in mm, frame compliance in mm/kN.

    free_ea (N) overrides the embedded EA for a separately measured taut cord.
    Zero uses the temperature-adjusted axial rigidity of the embedded segment.
    A positive support_length (mm) adds the second, elastic embedment of an
    H specimen. The gap between its blocks is counted once in free_length.
    """

    free_length: float = 0.0
    frame_compliance: float = 0.0
    free_ea: float = 0.0
    support_length: float = 0.0

    def __post_init__(self):
        for value in (self.free_length, self.frame_compliance, self.free_ea, self.support_length):
            if not isfinite(value) or value < 0:
                raise ValueError("外露长度、机架柔度、外露段轴向刚度和支承端埋长须为非负有限数")

    @classmethod
    def from_gauge_tests(cls, free_length, gauges, stiffness):
        """Fit L/EA + C_frame from unembedded tensile tests at several lengths.

        Inputs are gauge lengths in mm and slopes dF/dD in N/mm measured
        over the same taut range. Each test gets equal weight in compliance.
        """
        x, k = np.asarray(gauges, float), np.asarray(stiffness, float)
        if (
            x.ndim != 1
            or x.shape != k.shape
            or x.size < 2
            or not np.isfinite([x, k]).all()
            or np.any(x <= 0)
            or np.any(k <= 0)
        ):
            raise ValueError("请提供至少两组有效标距和正的力–横梁位移斜率")
        design = np.column_stack([x, np.ones_like(x)])
        (slope, intercept), _, rank, _ = np.linalg.lstsq(design, 1 / k, rcond=None)
        if rank < 2 or slope <= 0 or intercept < -1e-10 * np.max(1 / k):
            raise ValueError("无法辨识正刚度和非负柔度，请检查标距差异和拟合区间")
        return cls(free_length, float(1000 * max(0, intercept)), float(1 / slope))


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
    travel: float  # crosshead displacement, includes the external elastic extension


def _slide_integrals(decay, x):
    """Return A = integral(exp(-decay*z)) and B = integral(A), both from 0 to x."""
    if decay == 0:
        return x, 0.5 * x * x
    t = decay * x
    scalar = not np.ndim(x)
    a = -(expm1(-t) if scalar else np.expm1(-t)) / decay
    # x - A loses significant digits near a short contact or small Poisson ratio.
    if scalar and t >= 0.01:
        return a, (x - a) / decay
    series = x * x * (0.5 + t * (-1/6 + t * (1/24 + t * (-1/120 + t * (1/720 - t/5040)))))
    return a, series if scalar else np.where(t < 0.01, series, (x - a) / decay)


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

    def __init__(
        self,
        specimen: Specimen | None = None,
        condition: ServiceCondition | None = None,
        *,
        rig: TestRig | None = None,
        radial: RadialCoupling | None = None,
    ):
        specimen = specimen if specimen is not None else Specimen()
        condition = condition if condition is not None else ServiceCondition()
        self.specimen = s = specimen
        self.condition = condition
        self.radial = radial
        dt = condition.temperature_c - REFERENCE_TEMPERATURE_C
        if not -50 <= condition.temperature_c <= 150 or not isfinite(condition.pressure_mpa):
            raise ValueError("温度或压力超出模型范围")
        wet = 1 - (1 - HUMIDITY_RETENTION) * condition.relative_humidity
        shear = wet * np.exp(-STIFFNESS_PER_C * dt)
        self.L = s.length
        self.P = 2 * pi * s.radius
        self.EA = s.steel_e * pi * s.radius**2 * s.fill * (1 - CORD_MODULUS_PER_C * dt)
        self.q = self.P / self.EA
        self.rig = rig or TestRig()
        self.free_c = self.rig.free_length / (self.rig.free_ea or self.EA)
        self.frame_c = self.rig.frame_compliance / 1000
        # Same force per axial length in each annulus, referenced to steel area.
        mid = s.radius + s.layer
        self.ca = s.radius * log1p(s.layer / s.radius) / (s.layer_g * shear)
        self.cm = s.radius * log1p((s.outer_radius - mid) / mid) / (s.rubber_g * shear)
        self.c = self.ca + self.cm
        self.k = s.stiffness * shear
        self.K = 1 / (self.c + 1 / self.k)
        self.tau = s.strength * wet * np.exp(-STRENGTH_PER_C * dt)
        self.G = s.energy * wet * np.exp(-ENERGY_PER_C * dt)
        if radial is not None:
            steel_e_t = s.steel_e * (1 - CORD_MODULUS_PER_C * dt)
            rubber_g_t = float(s.rubber_g * shear)
            self.thermal_pressure = thermal_mismatch_pressure(
                s.radius, s.outer_radius, steel_e_t, rubber_g_t, condition.temperature_c, radial
            )
            self.poisson_coeff = poisson_pressure_coefficient(
                s.radius, s.outer_radius, steel_e_t, rubber_g_t, self.EA, radial
            )
        else:
            self.thermal_pressure = 0.0
            self.poisson_coeff = 0.0
        self.base_pressure = max(0.0, condition.pressure_mpa + self.thermal_pressure)
        self.residual = s.mu * self.base_pressure
        self.gmc_lambda = self.P * s.mu * self.poisson_coeff if self.residual > 0.0 else 0.0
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
        if not isfinite(self.beta * self.L) or self.beta * max(self.L, self.rig.support_length) > 300:
            raise ValueError("长度超过当前剪滞模型的数值范围")
        self.initial_stiffness = self.EA * self.beta * tanh(self.beta * self.L)
        # The remote embedment carries the same force in series. Its end
        # compliance comes from a free-tip shear-lag solution, not L / EA.
        self.support_c = 0.0
        if self.rig.support_length:
            support_k = self.EA * self.beta * tanh(self.beta * self.rig.support_length)
            if support_k <= 0:
                raise ValueError("支承端埋长过小")
            self.support_c = 1 / support_k
        self.external_c = self.free_c + self.frame_c + self.support_c
        if not isfinite(self.external_c * self.EA):
            raise ValueError("加载系统柔度超出数值范围")
        self.apparent_stiffness = 1 / (1 / self.initial_stiffness + self.external_c)
        self.onset = self.elastic(self.u0)
        self.stop = 1.0 if self.jump else 2.0
        turn = _first_zero(lambda x: self._sensitivity(x)[0], 1.0)
        self.peak_progress = _first_zero(lambda x: self._sensitivity(x)[1], turn)
        self.limit = self.stop if turn == 1.0 else turn
        if turn == 1.0 and not self.jump and self.gmc_lambda:
            self.limit = self._late_fold()
        self.fold = self.front(self.limit)
        self.peak = self.front(self.peak_progress)
        if self.support_c * self.peak.force >= self.u0 * (1 - 1e-12):
            raise ValueError(
                "支承端可能在试验端峰值前或同时损伤，无法假定其保持弹性。"
                "请核对两端埋长，双端损伤需另建模型"
            )
        self.landing = None
        if self.limit < self.stop and self.front(self.stop).travel > self.fold.travel:
            # Pressure may leave a partially softened stable branch after the jump.
            self.landing = self._invert(self.fold.travel, max(1.0, self.limit), self.stop)

    def _late_fold(self):
        """First loss of displacement stability after the intact length reaches zero."""
        w, lam = self.omega, self.gmc_lambda
        # As the free tip softens, theta = w*b decreases. Sliding starts
        # either at b=L or with a pre-existing wake at progress=1.
        start = min(w * self.L, acos(self.residual / self.tau))
        threshold = atan2(w, lam)
        c_ext = self.EA * self.external_c
        if start > threshold:
            # Zero pressure at b. D' has the sign of the following expression,
            # decreasing up to the point where pressure becomes positive again.
            def tangent(delta):
                theta = start - delta
                return theta + sin(theta) * cos(theta) - w * (self.L + c_ext)

            if tangent(start - threshold) >= 0:
                return self.stop
            angle = start - _first_zero(tangent, start - threshold)
        elif start == w * self.L and c_ext * (w * sin(start) + lam * cos(start)) > cos(start):
            # The one-sided tangent can change sign at first sliding.
            angle = start
        else:
            return self.stop
        return max(1.0, 1 + (self.tau - self.residual / cos(angle)) / (self.tau - self.residual))

    def _slide_transfer(self, u_b, v_b, x):
        """Transfer (u, v = u', traction) across sliding length x (scalar or ndarray).

        With ``gmc_lambda == 0``, reduces to the constant-friction parabola.
        With ``gmc_lambda > 0``, integrates the exact Gao–Mai–Cotterell ODE
        ``N'(x) = P μ max(0, p_base - ω_p N(x))``.
        """
        lam = self.gmc_lambda
        if lam == 0.0:
            acc = self.q * self.residual
            u = u_b + v_b * x + 0.5 * acc * x * x
            v = v_b + acc * x
            t = np.full_like(x, self.residual, dtype=float) if np.ndim(x) else self.residual
            return u, v, t
        # Integrate increments from the front. Avoid subtracting two large
        # saturation forces when the pressure coefficient tends to zero.
        t_b = max(0.0, self.residual - lam * v_b / self.q)
        a, b = _slide_integrals(lam, x)
        ex = np.exp(-lam * x) if np.ndim(x) else exp(-lam * x)
        return u_b + v_b * x + self.q * t_b * b, v_b + self.q * t_b * a, t_b * ex

    def _state(self, a, b, start, slope, end, force, stage):
        return State(a, b, start, slope, end, force, stage, end + self.external_c * force)

    def elastic(self, u):
        if not 0 <= u <= self.u0:
            raise ValueError("位移超出弹性段")
        # Match the operation order of front(0). When failure is immediate,
        # even one ulp of travel would put the two states on different sides.
        slope = self.beta * u * tanh(self.beta * self.L)
        return self._state(
            self.L,
            self.L,
            u,
            slope,
            u,
            self.EA * slope,
            "elastic",
        )

    def sliding(self, end):
        u_rel, v_L, _ = self._slide_transfer(0.0, 0.0, self.L)
        start = end - u_rel
        if not isfinite(end) or start < self.uf - 1e-9 * max(self.uf, 1.0):
            raise ValueError("整段滑移所需的位移不足")
        return self._state(0.0, 0.0, start, 0.0, end, self.EA * v_L, "sliding")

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
        end, v_end, _ = self._slide_transfer(u, v, tail)
        return self._state(a, b, start, slope, end, self.EA * v_end, "front")

    def _sensitivity(self, x):
        """Signs of d(travel)/dx and dF/dx during front advance x in [0,1].

        Transfer the linearized field through each zone. On the continuous
        branch cancel the common positive factor L*u'(a) before a -> 0.
        """
        st = self.front(x)
        length = self.L - st.b
        if self.jump:
            du = st.slope
            dv = self.q * (self.residual - self.K * self.u0 / cosh(self.beta * st.a) ** 2)
        else:
            w = self.omega
            angle = w * (st.b - st.a)
            j = self.beta * tanh(self.beta * st.a)
            du = cos(angle) + j * sin(angle) / w
            dv = j * cos(angle) - w * sin(angle)
        # At a moving front u(b) is fixed. The acceleration switches from
        # q*h to max(q*h - lambda*v_b, 0) as a slice enters the sliding wake.
        # Differentiate this switch before propagating the tangent to L.
        # Before sliding begins the ordinary softening tangent applies, even
        # at x=1 where finite differences can lose the sign of both derivatives.
        decay = self.gmc_lambda
        if decay and (self.jump or length > 0):
            v_b = st.slope if self.jump else self._soft(st.start, st.slope, st.b - st.a)[1]
            if decay * v_b >= self.q * self.residual:
                dv -= (self.q * self.residual / v_b) * du
                decay = 0.0  # contact pressure is already clamped at zero
            else:
                dv -= decay * du
            transfer = _slide_integrals(decay, length)[0]
            dv_end = dv * exp(-decay * length)
            return du + dv * transfer + self.EA * self.external_c * dv_end, dv_end
        return du + dv * (length + self.EA * self.external_c), dv

    def _invert(self, end, lo, hi):
        """Locate the stable crossing bracketed by a lower and upper displacement."""
        for _ in range(55):
            mid = (lo + hi) / 2
            if self.front(mid).travel < end:
                lo = mid
            else:
                hi = mid
        return hi

    def at(self, end, *, side="after"):
        """State at imposed crosshead travel (mm) on a virgin monotone test.

        The legacy argument name 'end' denotes travel. With an ideal rig
        travel equals the embedded-end displacement State.end.

        At a force drop, use side="before" for the left limit. This function
        is stateless. Do not use it to simulate unloading.
        """
        if not isfinite(end) or end < 0 or side not in ("before", "after"):
            raise ValueError("请输入非负有限位移，并选择 before 或 after")
        if end < self.onset.travel:
            return self.elastic(self.u0 * (end / self.onset.travel))
        if end < self.fold.travel:
            return self.front(self._invert(end, 0.0, self.limit))
        if end == self.fold.travel and (side == "before" or self.limit == self.stop):
            return self.fold
        if self.landing is not None and end < self.front(self.stop).travel:
            return self.front(self._invert(end, self.landing, self.stop))
        return self._slide_at_travel(end)

    def _slide_at_travel(self, travel):
        _, v_L, _ = self._slide_transfer(0.0, 0.0, self.L)
        force = self.EA * v_L
        return replace(self.sliding(travel - self.external_c * force), travel=travel)

    def path(self, resolution=72):
        """Trace the first displacement-controlled branch, then the sliding tail.

        Force and displacement extrema are localized independently of sampling.
        A jump consists of two equilibria at equal crosshead travel.
        """
        if not isinstance(resolution, int) or not 8 <= resolution <= 1000:
            raise ValueError("路径分辨率须为 8 到 1000 之间的整数")
        limit = self.limit
        peak = self.peak_progress
        states = [self.elastic(u) for u in np.linspace(0, self.u0, resolution // 2)]
        steps = np.unique(np.r_[np.linspace(0, limit, resolution + 1), peak, min(1.0, limit)])
        for p in steps[1:]:
            point = self.front(float(p))
            if point.travel < states[-1].travel - 1e-8:
                raise ArithmeticError("检测到未解析的回折点")
            if point.travel > states[-1].travel or abs(point.force - states[-1].force) > 1e-9:
                states.append(point)
        travel = states[-1].travel
        if limit < self.stop:
            if self.landing is not None:
                states.append(replace(self.front(self.landing), travel=travel))
                states.extend(
                    self.front(x) for x in np.linspace(self.landing, self.stop, resolution // 3)[1:]
                )
                travel = states[-1].travel
            else:
                states.append(self._slide_at_travel(travel))
        for u in np.linspace(travel, max(1.25 * travel, travel + 0.25), resolution // 5 + 1)[1:]:
            states.append(self._slide_at_travel(u))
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
        if self.gmc_lambda == 0.0:
            u = u + v * x + 0.5 * self.q * self.residual * x * x
            v = v + self.q * self.residual * x
            t = np.where(sliding, self.residual, t)
        else:
            # Evaluate boundary values (u_b, v_b) at z = b and transfer analytically across [b, L].
            if b == 0.0:
                u_b, v_b = point.start, 0.0
            elif b > a:
                u_b, v_b = self._soft(point.start, point.slope, b - a)
            else:
                u_b, v_b = point.start, point.slope
            u_s, v_s, t_s = self._slide_transfer(u_b, v_b, x)
            u = np.where(sliding, u_s, u)
            v = np.where(sliding, v_s, v)
            t = np.where(sliding, t_s, t)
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

    def support_fields(self, point, z):
        """Intact H-side magnitudes, from its buried tip toward the gap."""
        length = self.rig.support_length
        if not length:
            raise ValueError("单端试样没有支承胶块")
        z = np.asarray(z, float)
        if not np.all(np.isfinite(z) & (z >= 0) & (z <= length)):
            raise ValueError("坐标须落在支承端埋长内")
        end = self.support_c * point.force
        if not 0 <= end < self.u0:
            raise ValueError("支承端已超出完好段")
        amplitude = end / cosh(self.beta * length)
        u = amplitude * np.cosh(self.beta * z)
        t = self.K * u
        return {
            "displacement": u,
            "slip": t / self.k,
            "layer": self.ca * t,
            "rubber": self.cm * t,
            "traction": t,
            "axial": self.EA * self.beta * amplitude * np.sinh(self.beta * z),
            "softening": np.zeros_like(z),
        }

    def work_density(self, slip):
        """Forward traction integral per unit surface area (N/mm).

        Includes friction during softening and subsequent positive sliding.
        This is not all recoverable energy.
        """
        elastic = np.minimum(slip, self.d0)
        soft = np.clip(slip - self.d0, 0, self.df - self.d0)
        sliding = np.maximum(slip - self.df, 0)
        return (
            0.5 * self.k * elastic**2
            + soft * (self.tau - 0.5 * (self.tau - self.residual) * soft / (self.df - self.d0))
            + self.residual * sliding
        )
