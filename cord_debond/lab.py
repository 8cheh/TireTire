"""Validated inputs and JSON-ready output for the layered pull-out lab."""

from dataclasses import asdict
from math import ceil, isfinite

import numpy as np

from .environment import ServiceCondition
from .layered import LayeredPullout, Specimen, TestRig
from .radial import RadialCoupling, radial_pressure_audit

LIMITS = {
    "frame_compliance": (0, 10),
    "free_length": (0, 1000),
    "free_ea": (0, 1e7),
    "radius": (0.05, 4),
    "outer_radius": (0.1, 40),
    "length": (1, 400),
    "layer": (0, 5),
    "fill": (0.1, 1),
    "steel_e": (10000, 300000),
    "rubber_g": (0.1, 100),
    "layer_g": (0.1, 500),
    "mu": (0, 1),
    "strength": (0.5, 60),
    "energy": (0.01, 200),
    "stiffness": (10, 100000),
    "temperature_c": (0, 150),
    "relative_humidity": (0, 1),
    "pressure_mpa": (0, 12),
    "radial_coupling": (0, 2),
}


def lab_case(inputs):
    s, env, rig = asdict(Specimen()), asdict(ServiceCondition()), asdict(TestRig())
    radial_mode = 0
    if not isinstance(inputs, dict) or inputs.keys() - LIMITS.keys():
        raise ValueError("请输入有效的试样和环境参数")
    for key, value in inputs.items():
        lo, hi = LIMITS[key]
        if type(value) not in (int, float) or not lo <= value <= hi:
            raise ValueError(f"{key} 须在 {lo} 到 {hi} 之间")
        if key == "radial_coupling":
            if int(value) != value:
                raise ValueError("radial_coupling 须为 0（关闭）、1（外壁夹持）或 2（外壁自由）")
            radial_mode = int(value)
        else:
            (s if key in s else rig if key in rig else env)[key] = value
    if 0 < rig["free_ea"] < 1:
        raise ValueError("外露段 EA 须大于等于 1 N，或用 0 表示与埋入段相同")
    radial = (
        None
        if radial_mode == 0
        else RadialCoupling(outer_boundary="fixed" if radial_mode == 1 else "free")
    )
    m = LayeredPullout(Specimen(**s), ServiceCondition(**env), rig=TestRig(**rig), radial=radial)
    points = m.path()
    profile = np.linspace(0, m.L, 101)
    # Independent quadrature of transferred shear on the actual subintervals.
    nodes, weights = np.polynomial.legendre.leggauss(24)
    peak = max(p.force for p in points)
    error = 0.0
    rows = []
    release = 0.0
    for p in points:
        # Resolve the exponential boundary layer even for very long specimens.
        # This partition affects only the independent force and work integrals.
        count = max(1, ceil(m.beta * p.a / 24))
        edges = np.r_[np.linspace(0, p.a, count + 1), p.b, m.L]
        half = np.diff(edges) / 2
        grid = edges[:-1, None] + half[:, None] * (1 + nodes)
        fields = m.fields(p, grid)
        traction = fields["traction"]
        balance = m.P * (half @ (traction @ weights))
        density = fields["axial"] ** 2 / (2 * m.EA) + m.P * (
            0.5 * m.c * traction**2 + m.work_density(fields["slip"])
        )
        # N mm = mJ. At fixed crosshead travel the machine does no external work.
        work = float(half @ (density @ weights) + 0.5 * m.external_c * p.force**2)
        if rows and p.travel == rows[-1]["travel"]:
            release = rows[-1]["work_mj"] - work
            if release < -1e-8 * max(1, work):
                raise ArithmeticError("突跳后需要额外外功，请检查分支选择")
        error = max(error, abs(p.force - balance))
        # Sample both one-sided limits to avoid smoothing an abrupt front.
        ahead = np.nextafter(p.b, m.L) if m.jump and 0 < p.b < m.L else p.b
        z = np.unique(np.r_[profile, p.a, p.b, ahead])
        field = m.fields(p, z)
        rows.append(
            dict(
                u=float(p.end),
                travel=float(p.travel),
                free_mm=float(m.free_c * p.force),
                frame_mm=float(m.frame_c * p.force),
                work_mj=work,
                f=float(p.force),
                a=float(p.a),
                b=float(p.b),
                stage=p.stage,
                z=z.round(8).tolist(),
                **{key: val.round(9).tolist() for key, val in field.items()},
            )
        )
    if not isfinite(error) or error > 1e-6 * max(peak, 1.0):
        raise ArithmeticError("轴力与剪应力积分不平衡，请检查极端参数组合")
    audit_coupling = radial or RadialCoupling(outer_boundary="fixed")
    # Compute reference Lamé radial audit at peak force even when radial coupling is off
    dt = env["temperature_c"] - 25.0
    wet = 1.0 - 0.35 * env["relative_humidity"]
    rubber_g_t = float(s["rubber_g"] * wet * np.exp(-0.010 * dt))
    steel_e_t = float(s["steel_e"] * (1.0 - 4.0e-4 * dt))
    rad_peak = radial_pressure_audit(
        radius=s["radius"],
        outer_radius=s["outer_radius"],
        steel_e=steel_e_t,
        rubber_g=rubber_g_t,
        axial_stiffness=m.EA,
        temperature_c=env["temperature_c"],
        pressure_mpa=env["pressure_mpa"],
        axial_force_n=peak,
        coupling=audit_coupling,
    )
    return {
        "inputs": {**s, **env, **rig, "radial_coupling": radial_mode},
        "points": rows,
        "balance": float(error),
        "properties": {
            "EA": m.EA,
            "initial_stiffness": m.initial_stiffness,
            "apparent_stiffness": m.apparent_stiffness,
            "release_mj": float(max(0, release)),
            "external_c": m.external_c,
            "K": m.K,
            "ca": m.ca,
            "cm": m.cm,
            "k": m.k,
            "G": m.G,
            "residual": m.residual,
            "tau": m.tau,
            "onset": m.u0,
            "effective": m.u0 * m.K,
            "transfer": 1 / m.beta,
            "jump": bool(m.jump),
            "radial_enabled": bool(radial_mode != 0),
            "radial_boundary": audit_coupling.outer_boundary,
            "thermal_pressure_mpa": rad_peak["thermal_pressure_mpa"],
            "poisson_pressure_peak_mpa": rad_peak["poisson_pressure_mpa"],
            "effective_pressure_peak_mpa": rad_peak["effective_pressure_mpa"],
            "radial_stiffness_mpa": rad_peak["radial_stiffness_mpa"],
        },
    }
