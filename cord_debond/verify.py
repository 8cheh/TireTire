"""Automated Verification & Validation (V&V) audit suite for TireTire.

Run ``python -m cord_debond.verify`` for a human-readable accuracy summary, or
``python -m cord_debond.verify --json`` for machine-readable output.

Separates:
  - Tier 1: Code & mathematical verification (closed-form PDEs, conservation laws,
    independent FEM discretizations, branch guards).
  - Tier 2: Mesh convergence verification (independent spring FEM vs analytical).
  - Tier 3: Public experimental literature holdout benchmarks (with explicit scope).
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass

import numpy as np

from cord_debond.benchmarks import comparisons
from cord_debond.environment import (
    CORD_RADIUS,
    EMBEDDED_LENGTH,
    ServiceCondition,
    cord_modulus,
    interface_at,
    make_pullout,
)
from cord_debond.lab import lab_case
from cord_debond.layered import LayeredPullout, Specimen, TestRig
from cord_debond.pullout import (
    CordPullout,
    _envelope_work_density,
    elastic_end_force,
    folded_equilibrium_curve,
    folded_softening_slip,
    fully_slid_slip,
    reload_wake_slip,
    reverse_wake_front_force_drop,
    reverse_wake_slip,
    snap_through_audit,
    solve_arc_length,
    solve_interface_slip,
    solve_pullout,
)
from cord_debond.radial import RadialCoupling
from cord_debond.tire_structure import BeltEdgeDelamination, TubelessTireSection


@dataclass(frozen=True)
class CheckResult:
    id: str
    tier: str
    title: str
    metric: str
    value: float
    tolerance: float
    unit: str
    passed: bool
    note: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", float(self.value))
        object.__setattr__(self, "tolerance", float(self.tolerance))
        object.__setattr__(self, "passed", bool(self.passed))


def run_verification() -> dict:
    """Execute all independent verification and validation checks."""
    checks: list[CheckResult] = []

    # 1. Elastic shear-lag with compliant rubber vs closed form
    p_el = make_pullout(n_nodes=201)
    c_el = solve_pullout(p_el, np.array([1.0]))
    f_exact = elastic_end_force(p_el, 1.0)
    err_el = abs(float(c_el.force[-1]) - f_exact) / f_exact
    checks.append(
        CheckResult(
            id="V1_elastic_shear_lag",
            tier="Tier 1 · 数学与守恒核对",
            title="含橡胶剪切弹性剪滞闭式解",
            metric="相对力误差",
            value=err_el,
            tolerance=2.0e-3,
            unit="ratio",
            passed=err_el < 2.0e-3,
            note="solve_pullout vs elastic_end_force (u = 1.0 mm)",
        )
    )

    # 2. Compliant propagating wake unload + reload + front force drop (Issue #6)
    cond6 = ServiceCondition(100.0, 4.0, 0.8)
    law6 = interface_at(cond6)
    p6 = CordPullout(
        length=200.0,
        radius=CORD_RADIUS,
        axial_stiffness=cord_modulus(cond6) * math.pi * CORD_RADIUS**2,
        cohesive=law6,
        n_nodes=401,
        matrix_compliance=0.004,
    )
    cap_u = (1.0 + 0.004 * law6.stiffness) * (2.0 * law6.residual_traction / law6.stiffness)
    profs6: list[np.ndarray] = []
    c6 = solve_pullout(p6, np.array([0.35, 0.28, 0.28 + 2.0 * cap_u]), profiles=profs6)
    exp_un = reverse_wake_slip(p6, 0.35, 0.28, c6.z)
    exp_rel = reload_wake_slip(p6, 0.35, 0.28, 0.28 + 2.0 * cap_u, c6.z)
    wake = np.isfinite(exp_un)
    err_wake = float(
        max(
            np.max(np.abs(profs6[1][wake] - exp_un[wake])),
            np.max(np.abs(profs6[2][wake] - exp_rel[wake])),
        )
    )
    df_front = reverse_wake_front_force_drop(p6, 0.35, 0.28)
    checks.append(
        CheckResult(
            id="V2_compliant_wake_unload_reload",
            tier="Tier 1 · 数学与守恒核对",
            title="有橡胶柔度扩展尾流卸载与再加载闭式解 (#6)",
            metric="最大滑移偏差",
            value=err_wake,
            tolerance=5.0e-5,
            unit="mm",
            passed=err_wake < 5.0e-5 and df_front < -5.0,
            note=f"100 °C/4 MPa/RH 0.8, c=0.004; 前沿力变化 {df_front:.2f} N",
        )
    )

    # 3. Folded compliance: soft-rubber arc-length vs closed-form folded softening & Griffith work (#5, #7)
    p_soft = make_pullout(n_nodes=121)
    profs_arc: list[np.ndarray] = []
    c_soft_arc = solve_arc_length(p_soft, step_length=0.2, n_steps=60, profiles=profs_arc)
    mid_idx = len(profs_arc) // 2
    d_mid = float(profs_arc[mid_idx][-1])
    ana_soft = folded_softening_slip(p_soft, d_mid, c_soft_arc.z)
    err_soft = float(np.max(np.abs(profs_arc[mid_idx] - ana_soft)))
    checks.append(
        CheckResult(
            id="V3_soft_rubber_arc_folded",
            tier="Tier 1 · 数学与守恒核对",
            title="软橡胶起裂折返后弧长路径 vs 闭式场 (#5, #7)",
            metric="滑移场最大误差",
            value=err_soft,
            tolerance=1.0e-6,
            unit="mm",
            passed=err_soft < 1.0e-6 and c_soft_arc.completed,
            note=f"过折点后状态 {c_soft_arc.stop_reason}, 共 {c_soft_arc.end_slip.size} 步全留分布",
        )
    )

    # 4. Griffith equal-work moving-front conservation + displacement-control snap audit (#5)
    p_f = make_pullout(ServiceCondition(25.0, 8.0, 0.0), n_nodes=201)
    eq = folded_equilibrium_curve(p_f, n_points=301)
    w_ext = float(np.trapezoid(eq.force, eq.end_slip))
    u_field = eq.slip + p_f.matrix_compliance * p_f.cohesive.residual_traction
    du_dz = np.gradient(u_field, eq.z)
    w_int = float(
        np.trapezoid(
            0.5 * p_f.axial_stiffness * du_dz**2
            + 2.0
            * math.pi
            * p_f.radius
            * (
                0.5 * p_f.matrix_compliance * p_f.cohesive.residual_traction**2
                + _envelope_work_density(p_f.cohesive, eq.slip)
            ),
            eq.z,
        )
    )
    rel_work = abs(w_ext - w_int) / w_int
    audit = snap_through_audit(p_f)
    checks.append(
        CheckResult(
            id="V4_folded_griffith_work",
            tier="Tier 1 · 数学与守恒核对",
            title="服务柔度折返后 Griffith 等功路径守恒与突跳审计 (#5)",
            metric="外功/内功相对差",
            value=rel_work,
            tolerance=1.0e-4,
            unit="ratio",
            passed=rel_work < 1.0e-4 and float(audit["energy_release_mj"]) > 0.0,
            note=f"8 MPa 突跳释放 {audit['energy_release_mj']:.1f} mJ, 跳跃处无部分脱粘态",
        )
    )

    # 5. Frictional rigid arc-length non-negative guard (#11)
    min_u_all = 0.0
    for cond in (
        ServiceCondition(100.0, 8.0, 0.8),
        ServiceCondition(60.0, 4.0, 0.4),
        ServiceCondition(25.0, 8.0, 0.0),
    ):
        rigid = CordPullout(
            length=EMBEDDED_LENGTH,
            radius=CORD_RADIUS,
            axial_stiffness=cord_modulus(cond) * math.pi * CORD_RADIUS**2,
            cohesive=interface_at(cond),
            n_nodes=121,
        )
        c_arc = solve_arc_length(rigid, step_length=0.2, n_steps=96)
        min_u_all = min(min_u_all, float(np.min(c_arc.end_slip)))
    checks.append(
        CheckResult(
            id="V5_arc_nonnegative_guard",
            tier="Tier 1 · 数学与守恒核对",
            title="热湿有压工况刚性弧长不越过零点 (#11)",
            metric="最小抽出端位移",
            value=min_u_all,
            tolerance=0.0,
            unit="mm",
            passed=min_u_all >= -1.0e-10,
            note="核对 100 °C/8 MPa/0.8、60 °C/4 MPa/0.4、25 °C/8 MPa 三组工况",
        )
    )

    # 6. LayeredPullout + TestRig Gauss-Legendre force balance & crosshead work balance
    data_rig = lab_case({"free_length": 50, "frame_compliance": 0.1, "pressure_mpa": 8})
    pts = data_rig["points"]
    d_arr = np.array([r["travel"] for r in pts])
    f_arr = np.array([r["f"] for r in pts])
    w_ext_rig = float(np.trapezoid(f_arr, d_arr))
    w_tot_rig = float(pts[-1]["work_mj"] + data_rig["properties"]["release_mj"])
    rel_rig = abs(w_ext_rig - w_tot_rig) / w_tot_rig
    checks.append(
        CheckResult(
            id="V6_layered_rig_work_balance",
            tier="Tier 1 · 数学与守恒核对",
            title="分层求解器 + 试验机柔度力平衡与功守恒",
            metric="功守恒相对差",
            value=rel_rig,
            tolerance=5.0e-5,
            unit="ratio",
            passed=rel_rig < 5.0e-5 and data_rig["balance"] < 1.0e-7,
            note=f"24点高斯力不平衡 {data_rig['balance']:.2e} N, 突跳释放 {data_rig['properties']['release_mj']:.2f} mJ",
        )
    )

    # 7. Radial Lamé + Gao-Mai-Cotterell Poisson & thermal pressure coupling (#8)
    rc = RadialCoupling(outer_boundary="fixed")
    cond_rad = ServiceCondition(100.0, 8.0, 0.0)
    p_rad = make_pullout(cond_rad, n_nodes=201, radial=rc)
    c_rad = solve_pullout(p_rad, np.array([3.0]))
    lam = p_rad.poisson_friction_decay
    n_sat = 2.0 * math.pi * p_rad.radius * p_rad.cohesive.residual_traction / lam
    f_gmc = n_sat * (1.0 - math.exp(-lam * p_rad.length))
    rel_gmc = abs(float(c_rad.force[-1]) - f_gmc) / f_gmc
    checks.append(
        CheckResult(
            id="V7_radial_lame_gmc",
            tier="Tier 1 · 数学与守恒核对",
            title="泊松收缩与热失配径向耦合 vs Gao–Mai–Cotterell 闭式解 (#8)",
            metric="滑移尾力相对误差",
            value=rel_gmc,
            tolerance=1.0e-6,
            unit="ratio",
            passed=rel_gmc < 1.0e-6,
            note=f"100 °C/8 MPa 外壁夹持, 尾力 {f_gmc:.2f} N",
        )
    )

    # 8. Tubeless tire section membrane equilibrium (#10)
    sec = TubelessTireSection()
    sec_summ = sec.summary()
    checks.append(
        CheckResult(
            id="V8_tire_section_equilibrium",
            tier="Tier 1 · 数学与守恒核对",
            title="真空胎断面 Day–Gehman 环面薄膜平衡残差 (#10)",
            metric="最大经向平衡残差",
            value=sec_summ["max_equilibrium_residual_n"],
            tolerance=1.0e-8,
            unit="N",
            passed=sec_summ["max_equilibrium_residual_n"] < 1.0e-8,
            note=f"295/80R22.5, 单帘线张力 {sec_summ['carcass_cord_tension_n']:.1f} N, Nθ {sec_summ['belt_hoop_resultant_n_per_mm']:.1f} N/mm",
        )
    )

    # 9. Belt-edge delamination J-integral vs -dPi/da_d & independent FEM (#10)
    belt = BeltEdgeDelamination()
    eps_x = belt.strain_from_hoop_resultant(sec_summ["belt_hoop_resultant_n_per_mm"])
    a_d = 15.0
    g_ana = belt.energy_release_rate(eps_x, a_d)
    da = 1.0e-5
    g_fd = -(belt.potential_energy(eps_x, a_d + da) - belt.potential_energy(eps_x, a_d - da)) / (2.0 * da)
    rel_g = abs(g_ana - g_fd) / g_ana
    # Independent 1D FEM on intact width [0, W - a_d]
    L_b = belt.W - a_d
    n_fem = 201
    y = np.linspace(0.0, L_b, n_fem)
    dy = y[1] - y[0]
    diff = np.diff(np.eye(n_fem), axis=0)
    k_fem = (belt.A66 / dy) * (diff.T @ diff) + (2.0 * belt.G_s / belt.h_s) * dy * np.diag(
        [0.5] + [1.0] * (n_fem - 2) + [0.5]
    )
    rhs = np.zeros(n_fem)
    rhs[-1] = -belt.A16 * eps_x
    u_fem = np.r_[0.0, np.linalg.solve(k_fem[1:, 1:], rhs[1:])]
    u_ana = belt.fields(eps_x, a_d, y)["ply_slip_mm"]
    rel_fem = float(np.max(np.abs(u_fem - u_ana)) / np.max(np.abs(u_ana)))
    # Also verify bounded Coulomb stick-slip equilibrium when friction locks the crack tip
    belt_locked = BeltEdgeDelamination(condition=ServiceCondition(25.0, 4.0, 0.0))
    f_lock0 = belt_locked.fields(0.002, 40.0, np.array([0.0, belt_locked.W - 40.0, belt_locked.W]))
    y_st = float(f_lock0["stick_position_mm"])
    y_l = np.linspace(0.0, y_st, 41)
    y_r = np.linspace(y_st + 1.0e-9, belt_locked.W, 41)
    fl = belt_locked.fields(0.002, 40.0, y_l)
    fr = belt_locked.fields(0.002, 40.0, y_r)
    lock_jump = (
        abs(float(fr["inplane_shear_n_per_mm"][-1]))
        + abs(float(fl["inplane_shear_n_per_mm"][-1]) - float(fr["inplane_shear_n_per_mm"][0]))
        + abs(
            (
                float(np.trapezoid(fl["interlaminar_shear_mpa"], y_l))
                + float(np.trapezoid(fr["interlaminar_shear_mpa"], y_r))
            )
            - (float(fr["inplane_shear_n_per_mm"][-1]) - float(fl["inplane_shear_n_per_mm"][0]))
        )
    )
    checks.append(
        CheckResult(
            id="V9_belt_edge_j_and_fem",
            tier="Tier 1 · 数学与守恒核对",
            title="带束层端部脱层 G(a) 能量释放率与独立 FEM 核对 (#10)",
            metric="独立 FEM 相对位移误差",
            value=rel_fem,
            tolerance=2.0e-4,
            unit="ratio",
            passed=rel_fem < 2.0e-4 and rel_g < 1.0e-8 and lock_jump < 1.0e-6,
            note=f"G vs -dΠ/da 差 {rel_g:.2e}; 边缘剪应力 {belt.fields(eps_x, a_d)['peak_interlaminar_shear_mpa']:.2f} MPa",
        )
    )

    # 10. Tier 2: Independent nonlinear spring FEM mesh convergence against LayeredPullout
    m_def = LayeredPullout()
    mesh_errors = []
    for n in (41, 81, 161):
        dz = m_def.L / (n - 1)
        diff_m = np.diff(np.eye(n), axis=0)
        steel = m_def.EA / dz * (diff_m.T @ diff_m)
        area = m_def.P * dz * np.r_[0.5, np.ones(n - 2), 0.5]
        u = np.zeros(n)
        slope = (m_def.residual - m_def.tau) / (m_def.uf - m_def.u0)
        max_r = 0.0
        for end in (0.8, 1.12, 1.20, 1.28, 1.36):
            u[-1] = end
            for _ in range(12):
                t = np.minimum(m_def.K * u, np.maximum(m_def.tau + slope * (u - m_def.u0), m_def.residual))
                res = steel @ u + area * t
                if np.max(np.abs(res[:-1])) < 1.0e-8:
                    break
                tang = np.where(u < m_def.u0, m_def.K, np.where(u < m_def.uf, slope, 0.0))
                jac = steel + np.diag(area * tang)
                u[:-1] -= np.linalg.solve(jac[:-1, :-1], res[:-1])
            max_r = max(max_r, abs(float(res[-1]) - m_def.at(end).force))
        mesh_errors.append(max_r)
    checks.append(
        CheckResult(
            id="M1_spring_fem_convergence",
            tier="Tier 2 · 独立网格收敛",
            title="独立弹簧有限元 (41→81→161 节点) vs 分层解析解",
            metric="161 节点最大反力差",
            value=mesh_errors[-1],
            tolerance=0.03,
            unit="N",
            passed=(mesh_errors[2] < mesh_errors[1] < mesh_errors[0]) and mesh_errors[-1] < 0.03,
            note=f"网格误差收敛: {mesh_errors[0]:.3f} -> {mesh_errors[1]:.3f} -> {mesh_errors[2]:.4f} N (~O(h²))",
        )
    )

    # 11. Tier 3: Public literature holdout benchmarks
    bench = comparisons()
    checks.append(
        CheckResult(
            id="E1_jiang_tire_hydrothermal",
            tier="Tier 3 · 公开文献留出对照",
            title="Jiang 等 (2022) 轮胎钢帘线水热浸泡插值留出 (11 点)",
            metric="留出表观剪切强度 MAE",
            value=bench["tire_errors"]["mae"],
            tolerance=0.35,
            unit="MPa",
            passed=bench["tire_errors"]["mae"] < 0.35,
            note=f"MAPE {bench['tire_errors']['mape']:.2f}%（仅检同序列插值，不外推未知胶料）",
        )
    )
    checks.append(
        CheckResult(
            id="E2_li_belt_embedment",
            tier="Tier 3 · 公开文献留出对照",
            title="Li 等 (2019) ST630 输送带不同埋长外推留出 (3 长度)",
            metric="留出峰值力 MAPE",
            value=bench["belt"]["mape"],
            tolerance=5.0,
            unit="%",
            passed=bench["belt"]["mape"] < 5.0 and bench["belt"]["mae"] < bench["belt"]["linear_mae"],
            note=f"模型 MAE {bench['belt']['mae']:.1f} N < 线性外推 {bench['belt']['linear_mae']:.1f} N",
        )
    )
    checks.append(
        CheckResult(
            id="E3_fujita_bare_cord",
            tier="Tier 3 · 公开文献留出对照",
            title="Fujita 等 (2013) 多股裸帘线三段拉伸留出 (7 点)",
            metric="留出拉力 MAE",
            value=bench["tension"]["mae"],
            tolerance=5.0,
            unit="N",
            passed=bench["tension"]["mae"] < bench["tension"]["two_mae"] < bench["tension"]["linear_mae"],
            note=f"单段 {bench['tension']['linear_mae']:.1f} -> 两段 {bench['tension']['two_mae']:.1f} -> 三段 {bench['tension']['mae']:.2f} N",
        )
    )

    passed_count = sum(1 for c in checks if c.passed)
    return {
        "total": len(checks),
        "passed": passed_count,
        "all_passed": passed_count == len(checks),
        "checks": [asdict(c) for c in checks],
    }


def format_report(summary: dict) -> str:
    lines = [
        f"# TireTire 准确性自动核验报告 ({summary['passed']}/{summary['total']} 通过)",
        "",
        "| 编号 | 层级 | 核验项目 | 指标 | 实测值 | 阈值 | 状态 | 说明 |",
        "| --- | --- | --- | --- | ---: | ---: | :---: | --- |",
    ]
    for item in summary["checks"]:
        val_str = f"{item['value']:.2e}" if 0 < abs(item["value"]) < 1e-2 else f"{item['value']:.4f}"
        tol_str = f"{item['tolerance']:.2e}" if 0 < abs(item["tolerance"]) < 1e-2 else f"{item['tolerance']:.4f}"
        status = "PASS" if item["passed"] else "FAIL"
        lines.append(
            f"| `{item['id']}` | {item['tier']} | {item['title']} | {item['metric']} | "
            f"{val_str} {item['unit']} | {tol_str} | {status} | {item['note']} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TireTire verification and validation audit.")
    parser.add_argument("--json", action="store_true", help="Print JSON output instead of table")
    args = parser.parse_args()
    summary = run_verification()
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(format_report(summary))
    if not summary["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
