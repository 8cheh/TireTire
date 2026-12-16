import numpy as np

from cord_debond.plot import write_curve_svg
from cord_debond.pullout import PulloutCurve


def test_signed_force_stays_inside_the_axes(tmp_path):
    curve = PulloutCurve(
        z=np.array([0.0, 1.0]),
        end_slip=np.array([0.0, 1.0, 2.0]),
        force=np.array([0.0, 100.0, -80.0]),
        debond_length=np.zeros(3),
        slip=np.zeros(2),
        slip_max=np.zeros(2),
        friction_slip=np.zeros(2),
    )
    path = tmp_path / "signed.svg"
    write_curve_svg(path, [("回滑", curve)], "回滑")
    text = path.read_text(encoding="utf-8")
    points = _polyline_points(text)
    top = 48.0
    bottom = 48.0 + (460.0 - 48.0 - 56.0)
    ys = [point[1] for point in points]
    assert top <= min(ys) and max(ys) <= bottom
    assert ys[2] > ys[0] > ys[1]


def _polyline_points(svg: str) -> list[tuple[float, float]]:
    start = svg.index('points="') + len('points="')
    end = svg.index('"', start)
    pairs = svg[start:end].split()
    return [tuple(float(part) for part in pair.split(",")) for pair in pairs]
