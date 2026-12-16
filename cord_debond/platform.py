"""Local page for one cord pull-out under temperature, pressure, and humidity.

Run ``python -m cord_debond.platform`` and open the printed address. The page
calls back into this process, so the curves are the same solver the tests use.
"""

from __future__ import annotations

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
    make_pullout,
    rubber_shear_modulus,
)
from cord_debond.lab import lab_case
from cord_debond.pullout import (
    CordPullout,
    PulloutSolverError,
    local_map_peak,
    propagation_force,
    solve_arc_length,
    solve_interface_slip,
    solve_pullout,
)

PAGE = Path(__file__).with_name("lab.html")
ASSETS = {
    "/": (PAGE, "text/html"),
    "/classic": (PAGE.with_name("platform.html"), "text/html"),
    "/lab.css": (PAGE.with_name("lab.css"), "text/css"),
    "/lab.js": (PAGE.with_name("lab.js"), "text/javascript"),
}
NODES = 121
HOST = "127.0.0.1"
PORT = 8765
PATHS = ("pullout", "reversal", "arc", "slip")


def solve_case(
    temperature_c: float,
    pressure_mpa: float,
    relative_humidity: float,
    path: str,
) -> dict:
    """One pull-out history and the interface slip at every saved point."""
    if path not in PATHS:
        raise ValueError("路径要在抽出、卸载再加载、刚性弧长、滑移回弹之中")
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
    if path == "arc":
        rigid = CordPullout(
            length=problem.length,
            radius=problem.radius,
            axial_stiffness=problem.axial_stiffness,
            cohesive=problem.cohesive,
            n_nodes=NODES,
        )
        curve = solve_arc_length(rigid, step_length=0.2, n_steps=36)
        profiles = [None] * (curve.end_slip.size - 1) + [curve.slip]
    elif path == "slip":
        slips = np.linspace(0.0, problem.cohesive.delta_f, 17)
        curve = solve_interface_slip(problem, slips)
        profiles = [None] * (curve.end_slip.size - 1) + [curve.slip]
    else:
        profiles = []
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
                "slip": None if slip is None else [_num(value) for value in slip],
            }
        )
    law = problem.cohesive
    return {
        "path": path,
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
        },
    }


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
        if path not in ASSETS:
            self._send(404, b'{"error":"not found"}', "application/json")
            return
        asset, mime = ASSETS[path]
        self._send(200, asset.read_bytes(), mime + "; charset=utf-8")

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path not in ("/api/solve", "/api/layers"):
            self._send(404, b'{"error":"not found"}', "application/json")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if length <= 0 or length > 4096:
            self._send(400, b'{"error":"request body is missing or too large"}', "application/json")
            return
        try:
            payload = json.loads(self.rfile.read(length))
            if path == "/api/layers":
                result = lab_case(payload)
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


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), PlatformHandler)
    print(f"http://{HOST}:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
