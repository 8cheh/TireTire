"""Write the baseline curve and the temperature, pressure, and humidity families."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cord_debond.cohesive import BilinearShearCohesive
from cord_debond.environment import ServiceCondition, make_pullout
from cord_debond.plot import write_curve_csv, write_curve_svg
from cord_debond.pullout import (
    CordPullout,
    local_map_peak,
    solve_arc_length,
    solve_interface_slip,
    solve_pullout,
)

RESULTS = Path(__file__).resolve().parents[1] / "results"
END_DISPLACEMENTS = np.linspace(0.0, 3.0, 16)


def main() -> None:
    reference = make_pullout()
    rigid = CordPullout(
        length=reference.length,
        radius=reference.radius,
        axial_stiffness=reference.axial_stiffness,
        cohesive=reference.cohesive,
        n_nodes=reference.n_nodes,
    )
    limit, _ = local_map_peak(reference)
    baseline = [
        (
            "含橡胶剪切",
            solve_pullout(
                reference,
                np.unique(np.concatenate([END_DISPLACEMENTS, [0.995 * limit]])),
            ),
        ),
        ("刚性基体", solve_pullout(rigid, np.linspace(0.0, 0.5, 11))),
    ]
    temperatures = [
        (f"{temperature:.0f} °C", _solve(ServiceCondition(temperature_c=temperature)))
        for temperature in (25.0, 60.0, 100.0)
    ]
    pressures = [
        (f"{pressure:.0f} MPa", _solve(ServiceCondition(pressure_mpa=pressure)))
        for pressure in (0.0, 2.0, 8.0)
    ]
    humidities = [
        ("干燥", _solve(ServiceCondition(relative_humidity=0.0))),
        ("相对湿度 0.8", _solve(ServiceCondition(relative_humidity=0.8))),
    ]
    RESULTS.mkdir(parents=True, exist_ok=True)
    _write("baseline_pullout", baseline, "帘线抽出，基准工况")
    _write("temperature_pullout", temperatures, "温度对抽出力的影响")
    _write("pressure_pullout", pressures, "界面压力对抽出力的影响")
    _write("humidity_pullout", humidities, "湿度对抽出力的影响")
    rigid_path = CordPullout(
        length=rigid.length,
        radius=rigid.radius,
        axial_stiffness=rigid.axial_stiffness,
        cohesive=rigid.cohesive,
        n_nodes=201,
    )
    rubber_path = make_pullout(n_nodes=161)
    softening_slips = np.concatenate(
        [
            np.linspace(0.0, rubber_path.cohesive.delta_0, 5),
            np.linspace(rubber_path.cohesive.delta_0, rubber_path.cohesive.delta_f, 17)[1:],
        ]
    )
    friction_path = CordPullout(
        length=rigid_path.length,
        radius=rigid_path.radius,
        axial_stiffness=rigid_path.axial_stiffness,
        cohesive=BilinearShearCohesive(
            stiffness=rigid_path.cohesive.stiffness,
            peak_traction=rigid_path.cohesive.peak_traction,
            fracture_energy=rigid_path.cohesive.fracture_energy,
            residual_traction=1.2,
        ),
        n_nodes=rigid_path.n_nodes,
    )
    _write(
        "arc_length_pullout",
        [
            ("无压力", solve_arc_length(rigid_path, step_length=0.2, n_steps=80)),
            ("4 MPa", solve_arc_length(friction_path, step_length=0.25, n_steps=40)),
        ],
        "弧长路径，刚性基体",
    )
    reversal = [
        ("8 MPa", _reversal(ServiceCondition(pressure_mpa=8.0))),
        ("100 °C，湿度 0.8，4 MPa", _reversal(
            ServiceCondition(temperature_c=100.0, relative_humidity=0.8, pressure_mpa=4.0)
        )),
    ]
    _write("reversal_pullout", reversal, "滑开之后的卸载和再加载")
    _write(
        "softening_pullout",
        [("含橡胶剪切", solve_interface_slip(rubber_path, softening_slips))],
        "界面滑移控制下的回弹",
    )
    _write_index()
    print(RESULTS)


def _reversal(condition: ServiceCondition):
    problem = make_pullout(condition, n_nodes=81)
    limit, _ = local_map_peak(problem)
    targets = np.array([0.0, 1.0, 2.0, 0.995 * limit, 3.0, 2.0, 1.0, 2.0, 3.0])
    return solve_pullout(problem, targets)


def _solve(condition: ServiceCondition | None = None):
    state = ServiceCondition() if condition is None else condition
    problem = make_pullout(state)
    limit, _ = local_map_peak(problem)
    displacements = np.unique(np.concatenate([END_DISPLACEMENTS, [0.995 * limit]]))
    return solve_pullout(problem, displacements)


def _write(stem: str, curves, title: str) -> None:
    write_curve_svg(RESULTS / f"{stem}.svg", curves, title)
    write_curve_csv(RESULTS / f"{stem}.csv", curves)


def _write_index() -> None:
    figures = (
        ("baseline_pullout.svg", "基准抽出曲线"),
        ("temperature_pullout.svg", "温度"),
        ("pressure_pullout.svg", "界面压力"),
        ("humidity_pullout.svg", "湿度"),
        ("arc_length_pullout.svg", "刚性基体的弧长路径"),
        ("reversal_pullout.svg", "滑开后的卸载和再加载"),
        ("softening_pullout.svg", "橡胶剪切下的回弹"),
    )
    body = "\n".join(
        f"<h2>{title}</h2>\n<img src=\"{name}\" alt=\"{title}\" width=\"760\">" for name, title in figures
    )
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<meta charset="utf-8">
<title>帘线抽出曲线</title>
<body style="font-family: Microsoft YaHei, Segoe UI, sans-serif; max-width: 800px; margin: 24px;">
<h1>帘线抽出曲线</h1>
<p>交互页面在同一处调温度、压力和湿度：<code>python -m cord_debond.platform</code>，然后打开 http://127.0.0.1:8765 。下面这些图是固定工况的存档。</p>
<p>基准是 25 °C、界面压力 0、干燥。横轴是抽出端的帘线位移。橡胶按 Chen–Yan 的对数剪切场，在半径 1 mm 处夹持，剪切模量 2 MPa，和界面弹簧串联。温度和湿度同时降低橡胶剪切模量、界面强度和断裂能。压力按 Alfano–Sacco，只作用在已经损伤的界面上，脱开之后留下摩擦尾力。刚性基体曲线是同一界面在不计橡胶剪切时的稳态扩展。</p>
<p>位移控制过了极限点会跳到完全脱开。温度、压力和湿度曲线在各自的极限位移附近补了一个点，所以跳开之前的峰值还在图上。弧长法按 diffcohesive 里的 Crisfield 圆柱约束把刚性基体的回弹补出来。无压力时前沿停在 326 N；4 MPa 时前沿约 355 N，其后按摩擦尾流随脱开长度上升。橡胶剪切下改由加载端界面滑移控制，帘线位移从大约 2.17 mm、1325 N 折返，滑移保持在加载端。</p>
<p>整段滑开之后再减小抽出端位移，摩擦先粘着，附加滑移是 A cosh(βz)；剪力到反向库仑极限后，加载端改走反向抛物线，抽出力可以变成负的。再加载一小段时非弹性滑移保持不动，整段叠上同一条 cosh。图里的折线因此会穿过零线。</p>
{body}
</body>
</html>
"""
    (RESULTS / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
