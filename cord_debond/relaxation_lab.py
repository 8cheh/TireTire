"""Small-strain ramp and hold experiment for the local lab."""

from math import isfinite

import numpy as np

from .benchmarks import comparisons
from .lab import lab_model
from .relaxation import BELT_PRONY, TREAD_PRONY, PronySeries, RelaxationTest


def _spectrum(name, request):
    if name == "belt":
        return BELT_PRONY
    if name == "tread":
        return TREAD_PRONY
    if name in ("yang1", "yang2", "yang3", "yang4"):
        fit = comparisons()["relaxation"]["spectra"][int(name[-1])-1]
        return PronySeries(fit["fractions"], fit["times"])
    if name != "custom":
        raise ValueError("请指定松弛谱")
    frac, tau = request.get("fractions"), request.get("times")
    if not isinstance(frac, list) or not isinstance(tau, list):
        raise ValueError("请提供份额与时间常数列表")
    if any(type(x) not in (int, float) or not 0 < x < 1 for x in frac):
        raise ValueError("每个松弛份额须在 0 与 1 之间")
    if any(type(x) not in (int, float) or not 1e-4 <= x <= 1e7 for x in tau):
        raise ValueError("时间常数须在 0.0001 到 1000 万秒之间")
    return PronySeries(tuple(frac), tuple(tau))


def relaxation_case(request):
    """Solve the last successful specimen with a separate undamaged history."""
    keys = {"inputs", "spectrum", "ramp", "hold", "travel", "fractions", "times"}
    if not isinstance(request, dict) or request.keys() - keys:
        raise ValueError("请输入有效的保持试验参数")
    inputs = request.get("inputs", {})
    if not isinstance(inputs, dict):
        raise ValueError("请提供试样参数")
    params = inputs.copy()
    finite = params.pop("finite", False)
    limit = params.pop("force_limit", 0)
    if type(finite) is not bool or type(limit) not in (int, float) or not 0 <= limit <= 1e8:
        raise ValueError("请检查试样的抽出模式和极限拉力")
    m = lab_model(params)
    ramp = request.get("ramp", 2.0)
    hold = request.get("hold", 600.0)
    travel = request.get("travel", 0.05)
    for value in (ramp, hold, travel):
        if type(value) not in (int, float) or not 1e-6 <= value <= 1e7:
            raise ValueError("加载时间、保持时间与行程须为 0.000001 到 1000 万之间的有限数")
    name = request.get("spectrum", "belt")
    spec = _spectrum(name, request)

    # Increase resolution when the short transfer length produces a poorly
    # resolved boundary layer. Check both end moduli against the continuum.
    for nodes in (61, 121, 241):
        solver = RelaxationTest(m, spec, nodes=nodes)
        err = max(abs(solver.instantaneous / m.apparent_stiffness - 1),
                  abs(solver.relaxed / solver.dynamic_stiffness(0).real - 1))
        if isfinite(err) and err < 2e-4:
            break
    else:
        raise ArithmeticError("传递长度过短，当前网格不足以分辨松弛响应，请检查试样几何")
    # Output times change plot density, never the time integration.
    ramp_grid = np.linspace(0, ramp, 41)
    hold_grid = ramp + hold * np.linspace(0, 1, 101)[1:]**2
    h = solver.ramp_hold(travel, ramp, np.r_[ramp_grid, hold_grid])
    if limit and h.force.max() >= limit:
        raise ValueError("保持试验预计达到给定极限拉力，请减小行程")

    outputs = {
        "time_s": h.time, "travel_mm": h.travel, "force_N": h.force,
        "elastic_N": solver.instantaneous * h.travel,
        "end_mm": h.end, "support_mm": h.support, "free_mm": m.free_c * h.force,
        "frame_mm": m.frame_c * h.force, "max_traction_MPa": h.max_traction,
        "max_rubber_shear_strain": h.max_strain,
        "work_mJ": h.work, "stored_mJ": h.stored, "dissipated_mJ": h.dissipated,
    }
    return {
        "points": [dict(zip(outputs, row, strict=True))
                   for row in zip(*(v.tolist() for v in outputs.values()), strict=True)],
        "ramp_end": len(ramp_grid)-1,
        "spectrum": name,
        "fractions": spec.fractions,
        "times": spec.times,
        "instantaneous": solver.instantaneous,
        "relaxed": solver.relaxed,
        "mesh_error": float(err),
        "nodes": nodes,
        "balance": h.balance,
    }
