"""Use the active lab specimen to assess a peak or a measured friction tail."""

from dataclasses import replace
from math import pi

import numpy as np

from .identification import identify_abrupt, identify_tail
from .lab import lab_model


def _number(x):
    return type(x) in (int, float) and -1e10 < x < 1e10


def identification_case(request):
    if not isinstance(request, dict) or request.keys() - {"inputs", "method", "travel", "force"}:
        raise ValueError("请输入试样、方法以及成对的位移和拉力")
    inputs = request.get("inputs", {})
    if not isinstance(inputs, dict):
        raise ValueError("请先计算试样")
    options = inputs.copy()
    limit = options.pop("force_limit", 0)
    options.pop("finite", None)
    if not _number(limit) or limit < 0:
        raise ValueError("请检查极限拉力")
    m = lab_model(options)
    if m.radial is not None:
        raise ValueError("峰值和尾段反演仅适用于给定恒定压力，请先关闭径向耦合并重新计算")
    d, f = request.get("travel"), request.get("force")
    if request.get("method") == "peak":
        if not (_number(d) and _number(f)):
            raise ValueError("请填写有效的峰值力和对应横梁位移")
        if limit and f >= limit:
            raise ValueError("观测值已达到帘线极限拉力，不能将其解释为界面峰值")
        s = m.specimen
        shear = m.k / s.stiffness
        # First infer working properties. Convert back to 25 C dry values
        # only for re-entry into the existing temperature and humidity controls.
        working = replace(s, steel_e=m.EA/(pi*s.radius**2*s.fill),
                          stiffness=m.k, strength=m.tau, layer_g=s.layer_g*shear)
        fit = identify_abrupt(working, travel=d, force=f, rig=m.rig,
                              pressure_mpa=m.condition.pressure_mpa)
        updated = dict(rubber_g=float(fit.specimen.rubber_g/shear), energy=float(fit.G*s.energy/m.G))
        try:
            replay = lab_model({**options, **updated})
        except ValueError:
            replay = None
        if replay and (not replay.jump or not np.allclose(
            [replay.peak.force, replay.peak.travel], [f, d], rtol=1e-7, atol=1e-10
        )):
            raise ArithmeticError("修正后不能复现测量值，请核对参数")
        return dict(method="peak", rubber_g=fit.specimen.rubber_g, energy=fit.G,
                    support_mm=fit.support_c*f, effective=fit.K*fit.u0,
                    reference=updated if replay else None)

    if request.get("method") != "tail":
        raise ValueError("请选择峰值或滑移尾段")
    if (not isinstance(d, list) or not isinstance(f, list) or not 3 <= len(d) <= 1000
            or len(d) != len(f) or not all(map(_number, d+f))):
        raise ValueError("请提供 3 至 1000 对有限的横梁位移与拉力")
    if limit and max(f) >= limit:
        raise ValueError("尾段记录达到极限拉力，请核对所选记录")
    x, y = np.asarray(d, float), np.asarray(f, float)
    if np.any(np.diff(x) <= 0) or np.any(y < 0):
        raise ValueError("请按位移递增顺序提供非负拉力")
    # At least three calibration points. Interleaved records are reserved
    # only when doing so leaves an identifiable fit.
    train = np.arange(len(d)) % 2 == 0 if len(d) >= 5 else np.ones(len(d), bool)
    fit = identify_tail(m, travel=x[train], force=y[train])
    pred = fit.predict_travel(y)
    return dict(method="tail", residual=fit.residual, exit_travel=fit.exit_travel,
                rms_mm=fit.rms_mm, count=int(train.sum()),
                holdout_mae=float(np.mean(abs(pred[~train]-x[~train]))) if not train.all() else None,
                rows=[dict(travel=a, force=b, predicted=c, fit=flag) for a, b, c, flag
                      in zip(d, f, pred.tolist(), train.tolist(), strict=True)])
