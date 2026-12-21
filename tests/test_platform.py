import json
import math
import threading
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from cord_debond.platform import PlatformHandler, solve_case


def test_launcher_opens_the_assigned_local_port(monkeypatch, capsys):
    import webbrowser

    from cord_debond.platform import main

    opened = []
    served = []
    monkeypatch.setattr(webbrowser, "open", opened.append)
    monkeypatch.setattr(
        ThreadingHTTPServer, "serve_forever", lambda server: served.append(server.server_port)
    )
    main(["--port", "0", "--open-browser"])
    assert len(served) == 1 and 0 < served[0] <= 65535
    assert opened == [f"http://localhost:{served[0]}"]
    assert capsys.readouterr().out.strip() == opened[0]


def test_pullout_keeps_every_slip_profile_and_the_friction_wake():
    reference = solve_case(25.0, 0.0, 0.0, "pullout")
    np.testing.assert_allclose(
        reference["properties"]["propagation_force"], 326.4838855621592, rtol=1e-6
    )
    assert all(point["slip"] is not None for point in reference["points"])
    assert len(reference["points"][0]["slip"]) == len(reference["z"])

    pressured = solve_case(25.0, 8.0, 0.0, "pullout")
    end = pressured["points"][-1]
    assert end["end_slip"] == 3.0
    wake = 2.0 * math.pi * 0.3 * 0.3 * 8.0 * 80.0
    np.testing.assert_allclose(end["force"], wake, rtol=1e-3)
    assert end["debond_length"] > 70.0

    reversal = solve_case(100.0, 4.0, 0.8, "reversal")
    assert min(point["force"] for point in reversal["points"]) < 0.0
    hot = solve_case(100.0, 0.0, 0.8, "pullout")
    assert hot["properties"]["propagation_force"] < reference["properties"]["propagation_force"]
    assert hot["properties"]["rubber_shear"] < reference["properties"]["rubber_shear"]


def test_platform_serves_the_page_and_a_solve():
    server = ThreadingHTTPServer(("127.0.0.1", 0), PlatformHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        connection = HTTPConnection("127.0.0.1", server.server_address[1], timeout=30)
        connection.request("GET", "/")
        page = connection.getresponse()
        body = page.read()
        assert page.status == 200
        assert "帘线脱粘" in body.decode("utf-8")

        payload = json.dumps(
            {
                "temperature_c": 25,
                "pressure_mpa": 0,
                "relative_humidity": 0,
                "path": "pullout",
            }
        ).encode("utf-8")
        connection = HTTPConnection("127.0.0.1", server.server_address[1], timeout=60)
        connection.request(
            "POST", "/api/solve", body=payload, headers={"Content-Length": str(len(payload))}
        )
        response = connection.getresponse()
        data = json.loads(response.read())
        assert response.status == 200
        assert data["points"][0]["force"] == 0.0
        assert data["properties"]["temperature_c"] == 25.0
    finally:
        server.shutdown()


def test_frictionless_reversal_stays_at_zero_force_after_separation():
    reversal = solve_case(25.0, 0.0, 0.0, "reversal")
    after = next(
        point
        for point in reversal["points"]
        if point["end_slip"] == 2.0 and point["debond_length"] > 70.0
    )
    assert after["force"] == 0.0
    assert after["slip"][-1] == 2.0


def test_platform_rejects_a_pressure_above_the_page_range():
    connection_error = None
    try:
        solve_case(25.0, 20.0, 0.0, "pullout")
    except ValueError as exc:
        connection_error = str(exc)
    assert connection_error


def test_layer_lab_routes_and_validation():
    with ThreadingHTTPServer(("127.0.0.1", 0), PlatformHandler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:

            def request(method, path, payload=None, headers=None):
                conn = HTTPConnection("127.0.0.1", server.server_port, timeout=15)
                try:
                    conn.request(method, path, payload, headers or {})
                    resp = conn.getresponse()
                    return resp.status, resp.read().decode()
                finally:
                    conn.close()

            for route, word in [
                ("/", "lab.js"),
                ("/lab.js", "/api/layers"),
                ("/relaxation.js", "/api/relaxation"),
                ("/identify.js", "/api/identify"),
                ("/lab.css", ".charts"),
                ("/classic", "/api/solve"),
            ]:
                status, data = request("GET", route)
                assert status == 200 and word in data
            status, data = request("GET", "/api/benchmarks")
            assert status == 200 and json.loads(data)["tire_errors"]["n"] == 11
            status, data = request("POST", "/api/layers", '{"pressure_mpa":8}')
            result = json.loads(data)
            assert status == 200 and result["balance"] < 1e-7
            last = result["points"][-1]
            assert abs(last["f"] - 361.91147) < 1e-4
            assert abs(last["axial"][-1] - last["f"]) < 1e-8
            status, data = request("POST", "/api/layers", '{"pressure_mpa":8,"finite":true}')
            tail = json.loads(data)["points"][-1]
            assert status == 200 and tail["stage"] == "out" and tail["slip"][-1] is None
            status, data = request("POST", "/api/relaxation", '{"spectrum":"yang3"}')
            hold = json.loads(data)
            assert status == 200 and len(hold["fractions"]) == 3
            assert hold["points"][-1]["force_N"] < hold["points"][hold["ramp_end"]]["force_N"]
            for bad in ("[]", '{"hold":NaN}', '{"inputs":null}', '{"ramp":true}'):
                assert request("POST", "/api/relaxation", bad)[0] == 400
            for payload in ("[]", '{"layer":NaN}', '{"radius":1.2}', '{"layer":null}', "bad"):
                assert request("POST", "/api/layers", payload)[0] == 400
            assert request("POST", "/api/layers", "", {"Content-Length": "bad"})[0] == 400
            assert request("GET", "/../pyproject.toml")[0] == 404

            # Radial coupling toggle via /api/layers (#8)
            status, data = request("POST", "/api/layers", '{"pressure_mpa":8,"temperature_c":100,"radial_coupling":1}')
            rad = json.loads(data)
            assert status == 200 and rad["balance"] < 1e-7
            assert rad["properties"]["radial_enabled"] is True
            assert rad["properties"]["thermal_pressure_mpa"] > 0.0
            assert rad["properties"]["poisson_pressure_peak_mpa"] < 0.0

            # Combined form submissions keep both sets of fields. A radial
            # experiment must not be silently inverted with the constant-p law.
            settings = dict(pressure_mpa=8, radial_coupling=1, finite=True,
                            length=25, free_length=20, support_length=50)
            status, data = request("POST", "/api/layers", json.dumps(settings))
            response = json.loads(data)
            assert status == 200 and response["inputs"]["radial_coupling"] == 1
            assert response["properties"]["support_c"] > 0
            tail = [p for p in response["points"] if p["stage"] == "withdrawal"]
            assert abs(tail[0]["f"] - response["properties"]["slide_force"]) < 1e-9
            assert response["points"][-1]["stage"] == "out"
            payload = dict(inputs=response["inputs"], method="tail",
                           travel=[p["travel"] for p in tail], force=[p["f"] for p in tail])
            status, data = request("POST", "/api/identify", json.dumps(payload))
            assert status == 400 and "径向耦合" in json.loads(data)["error"]
            settings["radial_coupling"] = 0
            status, data = request("POST", "/api/layers", json.dumps(settings))
            assert status == 200
            plain = json.loads(data)
            tail = [p for p in plain["points"] if p["stage"] == "withdrawal"]
            payload = dict(inputs=plain["inputs"], method="tail",
                           travel=[p["travel"] for p in tail], force=[p["f"] for p in tail])
            status, data = request("POST", "/api/identify", json.dumps(payload))
            assert status == 200 and abs(json.loads(data)["residual"] - 2.4) < 1e-9

            # Separate tire section & belt-edge delamination API (#10)
            status, data = request("POST", "/api/tire_structure", '{"inflation_pressure_mpa":0.85,"delamination_mm":10}')
            ts = json.loads(data)
            assert status == 200
            assert ts["section"]["summary"]["max_equilibrium_residual_n"] < 1e-8
            assert ts["belt_edge"]["interlaminar_pressure_mpa"] > 0.0
            assert ts["belt_edge"]["interlaminar_friction_mpa"] > 0.0
            assert ts["belt_edge"]["energy_release_rate_n_per_mm"] > 0.0

            # Explicit interlaminar pressure controls delaminated-face friction via API
            status0, data0 = request(
                "POST",
                "/api/tire_structure",
                '{"inflation_pressure_mpa":0.85,"delamination_mm":15,"interlaminar_pressure_mpa":0.0}',
            )
            status1, data1 = request(
                "POST",
                "/api/tire_structure",
                '{"inflation_pressure_mpa":0.85,"delamination_mm":15,"interlaminar_pressure_mpa":1.2}',
            )
            assert status0 == 200 and status1 == 200
            ts0, ts1 = json.loads(data0), json.loads(data1)
            assert ts0["belt_edge"]["interlaminar_friction_mpa"] == 0.0
            assert ts1["belt_edge"]["interlaminar_friction_mpa"] > 0.0
            assert ts1["belt_edge"]["energy_release_rate_n_per_mm"] < ts0["belt_edge"]["energy_release_rate_n_per_mm"]
            assert request("POST", "/api/tire_structure", '{"interlaminar_pressure_mpa":-0.5}')[0] == 400

            # Verification audit endpoint (#4)
            status, data = request("GET", "/api/verify")
            ver = json.loads(data)
            assert status == 200 and ver["all_passed"] is True
        finally:
            server.shutdown()
            thread.join(timeout=2)


def test_arc_and_slip_paths_preserve_every_profile_and_prevent_negative_displacement():
    # Issue #9: every step in arc, rubber_arc, and slip keeps its slip profile
    for path in ("arc", "rubber_arc", "slip"):
        res = solve_case(25.0, 0.0, 0.0, path)
        assert len(res["points"]) >= 8
        assert all(
            pt["slip"] is not None and len(pt["slip"]) == len(res["z"])
            for pt in res["points"]
        )

    # Issue #7: rigid arc-length at 25 C dry 0 MPa completes the full snap-back
    rigid_dry = solve_case(25.0, 0.0, 0.0, "arc")
    assert rigid_dry["completed"] is True
    assert rigid_dry["stop_reason"] == "fully_debonded"
    assert rigid_dry["points"][-1]["debond_length"] == pytest.approx(80.0)
    assert abs(rigid_dry["points"][-1]["force"]) < 1e-2

    # Issue #7: soft-rubber arc-length passes onset fold and snaps back
    soft_arc = solve_case(25.0, 0.0, 0.0, "rubber_arc")
    assert soft_arc["completed"] is True
    assert soft_arc["stop_reason"] == "end_separated"
    peak_u = max(pt["end_slip"] for pt in soft_arc["points"])
    assert peak_u > 2.0 and soft_arc["points"][-1]["end_slip"] < 0.2

    # Issue #11: hot, humid, pressurized rigid arc-length never goes to negative displacement
    for temp, press, rh in ((100.0, 8.0, 0.8), (60.0, 4.0, 0.4), (25.0, 8.0, 0.0)):
        res = solve_case(temp, press, rh, "arc")
        assert min(pt["end_slip"] for pt in res["points"]) >= -1e-6
        assert min(pt["force"] for pt in res["points"]) >= -1.0
        assert all(pt["slip"] is not None for pt in res["points"])
    hot_wet_press = solve_case(100.0, 8.0, 0.8, "arc")
    assert hot_wet_press["completed"] is True
    assert hot_wet_press["points"][-1]["debond_length"] == pytest.approx(80.0)
    assert hot_wet_press["points"][-1]["force"] == pytest.approx(361.91147, rel=1e-3)
