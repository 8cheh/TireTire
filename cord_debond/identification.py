"""Identify effective parameters from specific portions of a monotone test."""

from dataclasses import dataclass, replace
from math import isclose, isfinite, log1p, pi, sqrt, tanh

import numpy as np

from .environment import ServiceCondition
from .layered import LayeredPullout, Specimen, TestRig


def identify_abrupt(
    specimen: Specimen, *, force: float, travel: float, rig: TestRig | None = None,
    pressure_mpa: float = 0.0,
) -> LayeredPullout:
    """Recover effective rubber shear modulus and fracture energy at one peak.

    The measured peak must end the approximately straight, virgin loading
    branch. Pass *working* moduli, geometry, strength and measured machine
    properties. If pressure is supplied, mu must already be known. This
    inversion applies no further temperature or humidity multipliers.
    Its two estimates cannot identify any of the other input parameters.
    """
    if not all(not isinstance(x, bool) and isfinite(x) and x > 0 for x in (force, travel)):
        raise ValueError("峰值力和对应的横梁位移须为正有限数")
    rig = rig or TestRig()
    s = specimen
    if isinstance(pressure_mpa, bool) or not isfinite(pressure_mpa) or pressure_mpa < 0:
        raise ValueError("压力须为非负有限数")
    h = s.mu * pressure_mpa
    ea = s.steel_e * pi * s.radius**2 * s.fill
    p = 2 * pi * s.radius
    required = travel / force - rig.free_length / (rig.free_ea or ea) - rig.frame_compliance / 1000
    fixed = s.radius * log1p(s.layer / s.radius) / s.layer_g + 1 / s.stiffness
    lengths = [s.length]
    if rig.support_length:
        lengths.append(rig.support_length)

    def compliance(k, length):
        beta = sqrt(p * k / ea)
        return 1 / (ea * beta * tanh(beta * length))

    # Both embedments stiffen strictly with K, limited by the interface and
    # adhesive in series. An infeasible compliance cannot be cured by clipping.
    lo, hi = 0.0, 1 / fixed
    if not isfinite(required) or required <= sum(compliance(hi, length) for length in lengths):
        raise ValueError("横梁柔度过小，请检查位移、标距、机架和试样参数")
    for _ in range(90):
        mid = (lo + hi) / 2
        if sum(compliance(mid, length) for length in lengths) > required:
            lo = mid
        else:
            hi = mid
    k = (lo + hi) / 2
    u = force * compliance(k, s.length)
    if not h < k * u <= s.strength:
        raise ValueError("反演转变应力须高于摩擦应力且不超过内聚强度")
    cm = 1 / k - fixed
    if cm <= 0:
        raise ValueError("无法辨识正的橡胶柔度")
    rubber_g = s.radius * log1p((s.outer_radius - s.radius - s.layer) / (s.radius + s.layer)) / cm
    # Invert the local equal-work criterion including friction mobilization.
    # A large friction wake can shift the *global* maximum past onset; the
    # forward calculation below excludes that ambiguity.
    df = h / s.stiffness + (k*u - h)**2 / (k * (s.strength - h))
    updated = replace(s, rubber_g=rubber_g, energy=s.strength * df / 2)
    model = LayeredPullout(updated, ServiceCondition(pressure_mpa=pressure_mpa), rig=rig)
    if not model.jump or not (
        isclose(model.peak.force, force, rel_tol=1e-8)
        and isclose(model.peak.travel, travel, rel_tol=1e-8)
    ):
        raise ValueError("测量值与局部突跳分支不相容，请检查峰值与位移")
    return model


@dataclass(frozen=True)
class TailFit:
    """Effective Coulomb stress (MPa), apparent exit travel and fit error (mm)."""

    residual: float
    exit_travel: float
    rms_mm: float
    line_force: float
    specimen_length: float
    axial_rigidity: float
    external_c: float

    def predict_travel(self, force):
        """Remaining-contact branch only. Forces must lie in [0, P h L]."""
        f = np.asarray(force, float)
        if np.any(~np.isfinite(f) | (f < 0) | (f > self.line_force*self.specimen_length*(1+1e-10))):
            raise ValueError("拉力超出已辨识的滑动区间")
        return (self.exit_travel + (self.external_c + self.specimen_length/self.axial_rigidity)*f
                - (f + f**2/(2*self.axial_rigidity))/self.line_force)


def identify_tail(model: LayeredPullout, *, travel, force) -> TailFit:
    """Fit positive constant sliding stress and a free displacement origin.

    Supply only the descending post-debond part of an *already sliding*
    test. Use at least three observations. The fit weights displacement
    errors equally and does not require an assumed pressure or friction.
    """
    if model.radial is not None:
        raise ValueError("尾段反演假定压力恒定，请先关闭径向耦合")
    d, f = np.asarray(travel, float), np.asarray(force, float)
    if (d.ndim != 1 or d.shape != f.shape or d.size < 3 or not np.isfinite([d, f]).all()
            or np.any(f < 0) or np.any(np.diff(d) <= 0) or f[-1] >= f[0]):
        raise ValueError("请按位移递增顺序提供至少三个降力段点，拉力须非负")
    m = model
    compliance = m.external_c + m.L / m.EA
    x = f + f*f/(2*m.EA)
    y = d - compliance*f
    dx = x-x.mean()
    variance = dx @ dx
    if variance <= np.finfo(float).eps * (x @ x):
        raise ValueError("尾段拉力变化太小，无法辨识摩擦应力")
    slope = float(dx @ (y-y.mean()) / variance)
    if not isfinite(slope) or slope >= -compliance:
        raise ValueError("尾段不符合稳定抽出条件")
    g = -1/slope
    if g >= m.P*m.tau or f.max() > g*m.L*(1+1e-8):
        raise ValueError("反演摩擦超出内聚强度或需要超过初始埋长的接触区")
    intercept = float(y.mean()-slope*x.mean())
    rms = float(np.sqrt(np.mean((y-intercept-slope*x)**2)))
    return TailFit(g/m.P, intercept, rms, g, m.L, m.EA, m.external_c)
