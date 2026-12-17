import json
import math
import threading
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer

import numpy as np

from cord_debond.platform import PlatformHandler, solve_case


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
            for payload in ("[]", '{"layer":NaN}', '{"radius":1.2}', '{"layer":null}', "bad"):
                assert request("POST", "/api/layers", payload)[0] == 400
            assert request("POST", "/api/layers", "", {"Content-Length": "bad"})[0] == 400
            assert request("GET", "/../pyproject.toml")[0] == 404
        finally:
            server.shutdown()
            thread.join(timeout=2)
