"""Reproduce the deterministic parameter sweep and export selected observations.

Run python -m cord_debond.validation --output results/physics on a local checkout.
The generated files are for checking the calculation, not new test records.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .benchmarks import comparisons
from .environment import ServiceCondition
from .extraction import Extraction
from .lab import lab_case
from .layered import LayeredPullout, Specimen, TestRig
from .radial import RadialCoupling
from .relaxation_lab import relaxation_case

SEED = 913804


def sweep(count=6500, *, radial=False):
    """Probe accepted and rejected inputs separately. Unexpected errors propagate."""
    rng = np.random.default_rng(SEED)

    def draw(low, high):
        return float(np.exp(rng.uniform(np.log(low), np.log(high))))

    rejected = Counter()
    passed = 0
    worst_force, worst_end = 0.0, 0.0
    for i in range(count):
        radius = draw(0.06, 2.5)
        pressure = float(rng.uniform(0, 12)) if i % 3 else 0
        mu = draw(0.1, 0.7)
        s = Specimen(radius=radius, outer_radius=radius*draw(1.25, 8), fill=draw(0.1, 0.95),
                     length=draw(2, 380), layer=0, stiffness=draw(100, 50000),
                     strength=pressure*mu + draw(0.05, 14), energy=draw(0.08, 60),
                     rubber_g=draw(0.3, 30), steel_e=draw(30000, 230000), mu=mu)
        rig = TestRig(draw(1, 500) if i % 2 else 0, draw(0.001, 1))
        try:
            coupling = RadialCoupling(outer_boundary="free" if i % 2 else "fixed") if radial else None
            m = LayeredPullout(s, ServiceCondition(pressure_mpa=pressure), rig=rig, radial=coupling)
        except ValueError as exc:
            if str(exc).startswith("断裂能不足"):
                rejected["no_softening"] += 1
            elif str(exc).startswith("长度超过"):
                rejected["transfer_length"] += 1
            else:
                raise
            continue
        test = Extraction(m)
        trace = test.path(18)
        force = np.array([p.force for p in trace])
        travel = np.array([p.travel for p in trace])
        if (not np.isfinite([force, travel]).all() or np.min(np.diff(travel)) < -1e-9
                or force.max() > m.peak.force + 1e-7 * max(1, m.peak.force)
                or force[-1] != 0):
            raise ArithmeticError(f"invalid curve at case {i}")
        for j in (int(rng.integers(len(trace))), np.argmax(force), len(trace)-1):
            p = trace[j]
            before = j+1 < len(trace) and trace[j+1].travel == p.travel
            inv = test.at(p.travel, side="before" if before else "after")
            values = test.fields(p, [0, m.L])
            df = abs(p.force-inv.force) / max(1, m.peak.force)
            du = abs(values["displacement"][-1]-p.end) / max(1, p.travel)
            if not (df <= 1e-6 and du <= 1e-8):
                raise ArithmeticError(f"inverse or end displacement at case {i}: {df}, {du}")
            worst_force, worst_end = max(df, worst_force), max(du, worst_end)
        passed += 1
    result = dict(seed=SEED, total=count, passed=passed, rejected=dict(rejected),
                  max_scaled_force=float(worst_force), max_scaled_end=float(worst_end))
    if radial:
        result["radial_coupling"] = "alternating_fixed_free"
    return result


def _export(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export(output, checks):
    output.mkdir(exist_ok=True, parents=True)
    cases = {
        "base": {},
        "single_25": dict(length=25, free_length=20),
        "H_25_50": dict(length=25, support_length=50, free_length=20),
        "fixed_8": dict(pressure_mpa=8),
        "finite_8": dict(pressure_mpa=8, finite=True),
        "recoil_8": dict(pressure_mpa=8, finite=True, free_length=50, frame_compliance=0.1),
        "limit_600": dict(force_limit=600),
    }
    summary = []
    traces = []
    for name, params in cases.items():
        result = lab_case(params)
        props = result["properties"]
        pts = result["points"]
        peak = max(pts, key=lambda p: p["f"])
        summary.append(dict(case=name, stiffness_N_mm=props["apparent_stiffness"], peak_N=peak["f"],
                            peak_travel_mm=peak["travel"], end_travel_mm=pts[-1]["travel"],
                            last_N=pts[-1]["f"], release_mJ=props["release_mj"],
                            max_balance_N=result["balance"]))
        for p in pts:
            traces.append(dict(case=name, travel_mm=p["travel"], force_N=p["f"], end_mm=p["u"],
                               free_mm=p["free_mm"], frame_mm=p["frame_mm"], support_mm=p["support_mm"],
                               intact_mm=p["a"], softening_mm=p["b"]-p["a"],
                               contact_mm=p["contact_mm"], withdrawn_mm=p["withdrawn_mm"],
                               total_mJ=p["work_mj"], stage=p["stage"]))
    _export(output/"cases.csv", summary)
    _export(output/"paths.csv", traces)
    _export(output/"hold.csv", relaxation_case({})["points"])
    compare = comparisons()
    _export(output/"chen.csv", compare["h"]["rows"])
    _export(output/"yang.csv", [
        dict(time_s=r["x"], observed20=r["actual"], fit=r["fit"], observed10=r["other"],
             **{f"arms_{i+1}": v for i, v in enumerate(r["estimates"])})
        for r in compare["relaxation"]["rows"]
    ])
    (output/"validation.json").write_text(
        json.dumps(dict(sweep=checks, cases=cases, spectra=compare["relaxation"]["spectra"]),
                   allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--samples", type=int, default=6500)
    cli.add_argument("--radial", action="store_true", help="扫描时交替采用夹持与自由外壁")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.samples < 1:
        cli.error("--samples must be positive")
    checks = sweep(args.samples, radial=args.radial)
    print(json.dumps(checks, allow_nan=False, indent=2))
    if args.output:
        export(args.output, checks)


if __name__ == "__main__":
    main()
