"""Write pull-out curves as standalone SVG files."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cord_debond.pullout import PulloutCurve

_COLORS = ("#c2410c", "#1d4ed8", "#15803d", "#a16207", "#7c3aed")


def write_curve_svg(
    path: Path,
    curves: list[tuple[str, PulloutCurve]],
    title: str,
    y_label: str = "抽出力 (N)",
) -> None:
    """Plot end force against cord-end displacement. A snap is left disconnected."""
    width, height = 760, 460
    left, right, top, bottom = 72, 24, 48, 56
    plot_width = width - left - right
    plot_height = height - top - bottom
    slips = np.concatenate([curve.end_slip for _, curve in curves])
    forces = np.concatenate([curve.force for _, curve in curves])
    x_max = float(np.max(slips)) if slips.size else 1.0
    x_max = max(x_max, 1.0e-6)
    raw_max = float(np.max(forces)) if forces.size else 1.0
    raw_min = float(np.min(forces)) if forces.size else 0.0
    y_max = max(raw_max * 1.08, 1.0) if raw_max > 0.0 else 0.0
    y_min = min(raw_min * 1.08, -1.0) if raw_min < 0.0 else 0.0
    y_span = max(y_max - y_min, 1.0)

    def x_of(value: float) -> float:
        return left + plot_width * value / x_max

    def y_of(value: float) -> float:
        return top + plot_height * (1.0 - (value - y_min) / y_span)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{_xml(title)}">',
        "<rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>",
        f'<text x="{left}" y="28" font-family="Microsoft YaHei, Segoe UI, sans-serif" '
        f'font-size="18" fill="#111827">{_xml(title)}</text>',
    ]
    grid_levels = [y_min + y_span * fraction for fraction in (0.0, 0.25, 0.5, 0.75, 1.0)]
    if y_min < 0.0 < y_max and not any(abs(level) < 1.0e-6 * y_span for level in grid_levels):
        grid_levels.append(0.0)
    for level in grid_levels:
        y = y_of(level)
        stroke = "#9ca3af" if abs(level) < 1.0e-6 * y_span and y_min < 0.0 else "#e5e7eb"
        parts.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" y2="{y:.2f}" '
            f'stroke="{stroke}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{y + 4:.2f}" text-anchor="end" '
            f'font-family="Segoe UI, sans-serif" font-size="12" fill="#4b5563">'
            f"{level:.0f}</text>"
        )
    for fraction in (0.0, 0.5, 1.0):
        x = x_of(x_max * fraction)
        parts.append(
            f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{top + plot_height}" '
            f'stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.2f}" y="{top + plot_height + 20}" text-anchor="middle" '
            f'font-family="Segoe UI, sans-serif" font-size="12" fill="#4b5563">'
            f"{x_max * fraction:.2f}</text>"
        )
    parts.append(
        f'<text x="{left + plot_width / 2:.2f}" y="{height - 8}" text-anchor="middle" '
        f'font-family="Microsoft YaHei, Segoe UI, sans-serif" font-size="13" fill="#111827">'
        f"抽出端位移 (mm)</text>"
    )
    parts.append(
        f'<text x="18" y="{top + plot_height / 2:.2f}" text-anchor="middle" '
        f'transform="rotate(-90 18 {top + plot_height / 2:.2f})" '
        f'font-family="Microsoft YaHei, Segoe UI, sans-serif" font-size="13" fill="#111827">'
        f"{_xml(y_label)}</text>"
    )
    legend_x = left + plot_width - 8
    for index, (name, curve) in enumerate(curves):
        color = _COLORS[index % len(_COLORS)]
        for segment in _segments(curve):
            points = " ".join(
                f"{x_of(slip):.2f},{y_of(force):.2f}" for slip, force in segment
            )
            parts.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{points}"/>'
            )
        legend_y = top + 8 + index * 18
        parts.append(
            f'<line x1="{legend_x - 148}" y1="{legend_y}" x2="{legend_x - 124}" y2="{legend_y}" '
            f'stroke="{color}" stroke-width="2"/>'
        )
        parts.append(
            f'<text x="{legend_x - 118}" y="{legend_y + 4}" '
            f'font-family="Microsoft YaHei, Segoe UI, sans-serif" font-size="12" fill="#111827">'
            f"{_xml(name)}</text>"
        )
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def write_curve_csv(path: Path, curves: list[tuple[str, PulloutCurve]]) -> None:
    """One row per sample. A snap is a pair of successive rows, not an interpolated value."""
    lines = ["series,end_displacement_mm,force_N,debond_length_mm"]
    for name, curve in curves:
        for slip, force, debond in zip(curve.end_slip, curve.force, curve.debond_length):
            lines.append(f"{name},{slip:.6f},{force:.6f},{debond:.6f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _segments(curve: PulloutCurve) -> list[list[tuple[float, float]]]:
    segments: list[list[tuple[float, float]]] = [[]]
    previous_debond = 0.0
    length = float(curve.z[-1] - curve.z[0]) if curve.z.size else 0.0
    for slip, force, debond in zip(curve.end_slip, curve.force, curve.debond_length):
        if segments[-1] and debond - previous_debond > 0.2 * length:
            segments.append([])
        segments[-1].append((float(slip), float(force)))
        previous_debond = float(debond)
    return [segment for segment in segments if len(segment) >= 2]


def _xml(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
