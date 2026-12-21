"""Local page for one cord pull-out under temperature, pressure, and humidity.

Run ``python -m cord_debond.platform`` and open the printed address. The page
calls back into this process, so the curves are the same solver the tests use.
"""

from __future__ import annotations

import argparse
import json
import math
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from cord_debond.benchmarks import comparisons
from cord_debond.environment import (
    ServiceCondition,
    cord_modulus,
    effective_interface_pressure,
    make_pullout,
    rubber_shear_modulus,
)
from cord_debond.identification_lab import identification_case
from cord_debond.lab import lab_case
from cord_debond.relaxation_lab import relaxation_case
from cord_debond.pullout import (
    CordPullout,
    PulloutSolverError,
    local_map_peak,
    propagation_force,
    solve_arc_length,
    solve_interface_slip,
    solve_pullout,
)
from cord_debond.radial import RadialCoupling
from cord_debond.tire_structure import (
    BeltPackageSpec,
    TireSectionSpec,
    TubelessTireSection,
    analyze_tire_structure,
)
from cord_debond.verify import run_verification

PAGE = Path(__file__).with_name("lab.html")
ASSETS = {
    "/": (PAGE, "text/html"),
    "/classic": (PAGE.with_name("platform.html"), "text/html"),
    "/lab.css": (PAGE.with_name("lab.css"), "text/css"),
    "/lab.js": (PAGE.with_name("lab.js"), "text/javascript"),
    "/relaxation.js": (PAGE.with_name("relaxation.js"), "text/javascript"),
    "/identify.js": (PAGE.with_name("identify.js"), "text/javascript"),
}
NODES = 121
HOST = "127.0.0.1"
PORT = 8765
PATHS = ("pullout", "reversal", "arc", "rubber_arc", "slip")
ARC_STEPS = 96
RUBBER_ARC_STEPS = 60

_STOP_LABELS = {
    "completed": "已完成指定加载路径",
    "fully_debonded": "已走完完整脱粘与回弹段",
    "end_separated": "已越过起裂折点并走完加载端软化回弹",
    "step_limit": "达到步数上限，回弹段尚未走完",
    "branch_terminated": "已拦截离开抽出分支/负位移状态，停在最后有效抽出平衡点",
}


def solve_case(
    temperature_c: float,
    pressure_mpa: float,
    relative_humidity: float,
    path: str,
) -> dict:
    """One pull-out history and the interface slip at every saved point."""
    if path not in PATHS:
        raise ValueError("路径要在抽出、卸载再加载、刚性弧长、橡胶弧长、滑移回弹之中")
    if not 0.0 <= temperature_c <= 150.0:
        raise ValueError("温度要在 0 到 150 °C")
    if not 0.0 <= pressure_mpa <= 12.0:
        raise ValueError("界面压力要在 0 到 12 MPa")
    condition = ServiceCondition(
        temperature_c=temperature_c,
        pressure_mpa=pressure_mpa,
        relative_humidity=relative_humidity,
    )
    problem = make_pullout(condition, n_nodes=NODES)
    limit, limit_slip = local_map_peak(problem)
    profiles: list[np.ndarray] = []
    if path == "arc":
        rigid = CordPullout(
            length=problem.length,
            radius=problem.radius,
            axial_stiffness=problem.axial_stiffness,
            cohesive=problem.cohesive,
            n_nodes=NODES,
        )
        curve = solve_arc_length(rigid, step_length=0.2, n_steps=ARC_STEPS, profiles=profiles)
    elif path == "rubber_arc":
        curve = solve_arc_length(
            problem, step_length=0.2, n_steps=RUBBER_ARC_STEPS, profiles=profiles
        )
    elif path == "slip":
        slips = np.linspace(0.0, problem.cohesive.delta_f, 17)
        curve = solve_interface_slip(problem, slips, profiles=profiles)
    else:
        curve = solve_pullout(problem, _targets(problem, path, limit), profiles)
    points = []
    for end, force, debond, slip in zip(
        curve.end_slip, curve.force, curve.debond_length, profiles, strict=True
    ):
        points.append(
            {
                "end_slip": _num(end),
                "force": _num(force),
                "debond_length": _num(debond),
                "slip": [_num(value) for value in slip],
            }
        )
    law = problem.cohesive
    rad_audit = effective_interface_pressure(
        condition,
        radial=RadialCoupling(outer_boundary="fixed"),
        axial_force_n=float(curve.peak_force),
    )
    return {
        "path": path,
        "completed": bool(curve.completed),
        "stop_reason": curve.stop_reason,
        "status_label": _STOP_LABELS.get(curve.stop_reason, curve.stop_reason),
        "z": [_num(value) for value in curve.z],
        "length": _num(problem.length),
        "points": points,
        "properties": {
            "temperature_c": _num(condition.temperature_c),
            "pressure_mpa": _num(condition.pressure_mpa),
            "relative_humidity": _num(condition.relative_humidity),
            "stiffness": _num(law.stiffness),
            "peak_traction": _num(law.excess_peak),
            "fracture_energy": _num(law.fracture_energy),
            "residual_traction": _num(law.residual_traction),
            "delta_0": _num(law.delta_0),
            "delta_f": _num(law.delta_f),
            "matrix_compliance": _num(problem.matrix_compliance),
            "cord_modulus": _num(cord_modulus(condition)),
            "rubber_shear": _num(rubber_shear_modulus(condition)),
            "propagation_force": _num(propagation_force(problem)),
            "limit_displacement": _num(limit),
            "limit_slip": _num(limit_slip),
            "radial_thermal_mpa": _num(rad_audit["thermal_pressure_mpa"]),
            "radial_poisson_peak_mpa": _num(rad_audit["poisson_pressure_mpa"]),
        },
    }


def tire_structure_case(payload: dict) -> dict:
    """Validated inputs for the separate tubeless tire section and belt-edge model."""
    if not isinstance(payload, dict):
        raise ValueError("请输入有效的整胎与带束参数")

    def _get(name: str, default: float, lo: float, hi: float) -> float:
        val = payload.get(name, default)
        if type(val) not in (int, float) or not math.isfinite(val) or not lo <= val <= hi:
            raise ValueError(f"{name} 须在 {lo} 到 {hi} 之间")
        return float(val)

    rim_r = _get("rim_radius_mm", 285.75, 120.0, 450.0)
    sec_w = _get("section_width_mm", 295.0, 125.0, 450.0)
    ar = _get("aspect_ratio", 0.80, 0.30, 1.00)
    belt_hw = _get("belt_half_width_mm", 115.0, 40.0, 200.0)
    crown_rt = _get("crown_transverse_radius_mm", 340.0, 100.0, 2000.0)
    pi_mpa = _get("inflation_pressure_mpa", 0.85, 0.10, 1.50)
    speed = _get("speed_kmh", 80.0, 0.0, 300.0)
    fz_kn = _get("vertical_load_kn", 30.0, 0.0, 100.0)
    angle = _get("cord_angle_deg", 20.0, 10.0, 45.0)
    skim_h = _get("skim_thickness_mm", 0.8, 0.2, 5.0)
    skim_g = _get("skim_shear_mpa", 2.5, 0.3, 20.0)
    tough = _get("interlaminar_toughness_n_per_mm", 3.5, 0.2, 30.0)
    friction_mu = _get("friction_mu", 0.30, 0.0, 1.5)
    temp_c = _get("temperature_c", 25.0, 0.0, 150.0)
    rh = _get("relative_humidity", 0.0, 0.0, 1.0)
    delam = _get("delamination_mm", 0.0, 0.0, max(0.0, belt_hw - 1.0))

    section_spec = TireSectionSpec(
        rim_radius_mm=rim_r,
        section_width_mm=sec_w,
        aspect_ratio=ar,
        belt_half_width_mm=belt_hw,
        crown_transverse_radius_mm=crown_rt,
        inflation_pressure_mpa=pi_mpa,
        speed_kmh=speed,
        vertical_load_kn=fz_kn,
    )
    if "interlaminar_pressure_mpa" in payload:
        p_inter = _get("interlaminar_pressure_mpa", 0.0, 0.0, 5.0)
    else:
        p_inter = TubelessTireSection(section_spec).crown_interbelt_pressure_mpa
    belt_spec = BeltPackageSpec(
        belt_half_width_mm=belt_hw,
        cord_angle_deg=angle,
        skim_thickness_mm=skim_h,
        skim_shear_mpa=skim_g,
        interlaminar_toughness_n_per_mm=tough,
        friction_mu=friction_mu,
    )
    cond = ServiceCondition(temperature_c=temp_c, pressure_mpa=p_inter, relative_humidity=rh)
    return analyze_tire_structure(section_spec, belt_spec, cond, delamination_mm=delam)


@lru_cache(maxsize=32)
def cached_case(
    temperature_c: float, pressure_mpa: float, relative_humidity: float, path: str
) -> dict:
    return solve_case(temperature_c, pressure_mpa, relative_humidity, path)


def _targets(problem: CordPullout, path: str, limit: float) -> np.ndarray:
    sample = 0.995 * limit
    if path == "reversal":
        return np.array([0.0, 1.0, 2.0, sample, 3.0, 2.0, 1.0, 2.0, 3.0])
    grid = np.linspace(0.0, 3.0, 13)
    return np.unique(np.concatenate([grid, [sample]]))


def _num(value: float) -> float:
    return float(np.round(float(value), 6))


class PlatformHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/api/benchmarks":
            self._send(200, json.dumps(comparisons(), allow_nan=False).encode(), "application/json")
            return
        if path == "/api/verify":
            self._send(
                200, json.dumps(run_verification(), allow_nan=False).encode(), "application/json"
            )
            return
        if path not in ASSETS:
            self._send(404, b'{"error":"not found"}', "application/json")
            return
        asset, mime = ASSETS[path]
        self._send(200, asset.read_bytes(), mime + "; charset=utf-8")

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path not in ("/api/solve", "/api/layers", "/api/tire_structure",
                        "/api/relaxation", "/api/identify"):
            self._send(404, b'{"error":"not found"}', "application/json")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if length <= 0 or length > (65536 if path == "/api/identify" else 4096):
            self._send(400, b'{"error":"request body is missing or too large"}', "application/json")
            return
        try:
            payload = json.loads(self.rfile.read(length))
            if path == "/api/layers":
                result = lab_case(payload)
            elif path == "/api/tire_structure":
                result = tire_structure_case(payload)
            elif path == "/api/relaxation":
                result = relaxation_case(payload)
            elif path == "/api/identify":
                result = identification_case(payload)
            else:
                values = [
                    float(payload[k])
                    for k in ("temperature_c", "pressure_mpa", "relative_humidity")
                ]
                if not all(map(math.isfinite, values)):
                    raise ValueError("参数必须为有限数")
                result = cached_case(
                    round(values[0], 1),
                    round(values[1], 2),
                    round(values[2], 3),
                    str(payload.get("path", "pullout")),
                )
            encoded = json.dumps(result, allow_nan=False).encode("utf-8")
        except (KeyError, TypeError, ValueError, ArithmeticError, PulloutSolverError) as exc:
            body = json.dumps({"error": str(exc)}).encode("utf-8")
            self._send(400, body, "application/json")
            return
        self._send(200, encoded, "application/json")

    def log_message(self, format: str, *args) -> None:
        return

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="TireTire 单帘线抽出实验室")
    parser.add_argument("--port", type=int, default=PORT, help="本机端口，填 0 自动分配")
    parser.add_argument("--open-browser", action="store_true", help="启动后打开本机实验室")
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("端口超出范围")
    with ThreadingHTTPServer((HOST, args.port), PlatformHandler) as server:
        url = f"http://localhost:{server.server_port}"
        print(url, flush=True)
        if args.open_browser:
            import webbrowser

            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
