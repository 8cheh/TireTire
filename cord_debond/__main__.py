"""Run one illustrative cord extraction and print the pull-out curve."""

from __future__ import annotations

import numpy as np

from cord_debond.environment import make_pullout
from cord_debond.pullout import solve_pullout


def main() -> None:
    cord = make_pullout(n_nodes=201)
    curve = solve_pullout(cord, np.linspace(0.0, 3.0, 13))
    print("end_displacement_mm  force_N  debond_length_mm")
    for displacement, force, debond in zip(curve.end_slip, curve.force, curve.debond_length):
        print(f"{displacement:19.4f}  {force:8.2f}  {debond:16.3f}")
    print(f"peak_force_N {curve.peak_force:.2f}")


if __name__ == "__main__":
    main()
