"""Finite post-debond pull-out, in the material coordinates of the initial bar.

The reference contact length is L at the *equilibrium* with b=0, even if
displacement control skips that state. See PHYSICS.md for the offset inherent
in this two-stage approximation and the external-work identity.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from math import exp, isfinite, sqrt

import numpy as np

from .layered import LayeredPullout, State, _first_zero, _slide_integrals


_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(24)
_UNIT = 0.5 * (1 + _NODES)
_WEIGHTS = 0.5 * _WEIGHTS


@dataclass(frozen=True)
class Withdrawal(State):
    """All points have debonded. A length withdrawn has also left contact."""

    withdrawn: float


class Extraction:
    """Monotone extension of LayeredPullout up to exit or a measured cord limit.

    force_limit in N is optional. At the first crossing, loading stops *at*
    the limit. The dynamics and residual load of a broken cord are unknown.
    """

    def __init__(self, model: LayeredPullout, *, force_limit: float | None = None):
        self.model = m = model
        self.force_limit = force_limit
        self.rupture = None
        if force_limit is not None:
            if isinstance(force_limit, bool) or not isfinite(force_limit) or force_limit <= 0:
                raise ValueError("帘线极限拉力须为正有限数，未知时请留空")
            if force_limit <= m.peak.force:
                self.rupture = self._first_crossing(force_limit)

        self.reference = ref = m.front(m.stop)
        self.line_force = g = m.P * m.residual
        self._a = 1 - m.external_c * g
        self._b = g / m.EA
        # D(x) is concave. Only the rising part is traversable. With a very
        # compliant rig even the final part can snap to the free, zero-force state.
        if m.gmc_lambda:
            # D'(x) = 1 - (C_e + x/EA) N'(L-x) is decreasing on [0, L].
            self.turn = _first_zero(
                lambda x: 1 - (m.external_c + x / m.EA) * g * exp(-m.gmc_lambda * (m.L - x)),
                m.L,
            )
        else:
            self.turn = min(m.L, max(0.0, self._a / self._b)) if g else m.L
        self.join_travel = max(m.fold.travel, ref.travel)
        self.end_travel = (self.rupture.travel if self.rupture is not None else
                           max(self.join_travel, self._travel(self.turn)))
        self._jump_into_tail = m.limit < m.stop and m.landing is None

    def _first_crossing(self, force):
        m = self.model
        if force <= m.onset.force:
            st = m.elastic(m.u0 * (force / m.onset.force))
        elif force == m.peak.force:
            st = m.peak
        else:
            lo, hi = 0.0, m.peak_progress
            for _ in range(55):
                x = (lo + hi) / 2
                if m.front(x).force < force:
                    lo = x
                else:
                    hi = x
            st = m.front(hi)
        return replace(st, stage="limit")

    def _travel(self, x):
        m = self.model
        if m.gmc_lambda:
            if x == 0:
                return self.reference.travel
            u, strain, _ = m._slide_transfer(0.0, 0.0, m.L - x)
            return self.reference.start + x + u + (x + m.external_c * m.EA) * strain
        return self.reference.travel + x * (self._a - self._b * x / 2)

    def _withdraw(self, x, travel=None):
        m = self.model
        if travel is None:
            travel = self._travel(x)
        if m.gmc_lambda:
            _, strain, _ = m._slide_transfer(0.0, 0.0, m.L - x)
            force = m.EA * strain
        else:
            force = self.line_force * (m.L - x)
        end = travel - m.external_c * force
        tip = end if x == m.L else self.reference.start + x
        return Withdrawal(0.0, 0.0, tip, 0.0, end, force,
                          "out" if x == m.L else "withdrawal", travel, x)

    def at(self, travel, *, side="after"):
        """At a jump select either equilibrium using the unrounded travel."""
        if not isfinite(travel) or not 0 <= travel <= self.end_travel or side not in ("before", "after"):
            raise ValueError("位移须落在本次试验范围内，并选择 before 或 after")
        m = self.model
        if self.rupture is not None:
            return self.rupture if travel == self.end_travel else m.at(travel, side=side)
        if travel < self.join_travel:
            return m.at(travel, side=side)
        if travel == self.join_travel and side == "before" and self._jump_into_tail:
            return m.fold
        if travel == self.end_travel:
            if side == "before" and self.turn < m.L:
                return self._withdraw(self.turn, travel)
            return self._withdraw(m.L, travel)
        if m.gmc_lambda:
            # Invert only the displacement-stable branch of the exponential wake.
            x = _first_zero(lambda a: travel - self._travel(a), self.turn)
            return self._withdraw(x, travel)
        # Rationalized root on 0 <= x <= turn, also valid when h=0.
        d = travel - self.reference.travel
        x = 2 * d / (self._a + sqrt(max(0.0, self._a**2 - 2 * self._b * d)))
        return self._withdraw(min(x, self.turn), travel)

    def path(self, resolution=72):
        """Include exact onset, peak, jump pairs, first loss of contact and exit."""
        m = self.model
        states = m.path(resolution)
        if self.rupture is not None:
            return [p for p in states if p.travel < self.end_travel] + [self.rupture]
        states = [p for p in states if p.stage != "sliding"]
        first = self.at(self.join_travel)
        if self._jump_into_tail:
            states.append(first)
        elif first.withdrawn == m.L:
            # A compliant frame can lose all contact at the very instant
            # sliding starts, even when the front reached b=0 continuously.
            states[-1] = self.at(self.join_travel, side="before")
            states.append(first)
        else:
            # Continuous arrival from softening. Do not duplicate the point.
            states[-1] = first
        if first.withdrawn == m.L:
            return states
        for x in np.linspace(first.withdrawn, self.turn, resolution + 1)[1:]:
            states.append(self._withdraw(float(x)))
        if self.turn < m.L:
            states.append(self._withdraw(m.L, self.end_travel))
        return states

    def fields(self, point, z):
        """Axial displacement remains defined outside contact; slip is NaN there."""
        m = self.model
        if not isinstance(point, Withdrawal):
            return m.fields(point, z)
        z = np.asarray(z, float)
        if not np.all(np.isfinite(z) & (z >= 0) & (z <= m.L)):
            raise ValueError("坐标须落在初始埋入段内")
        length = m.L - point.withdrawn
        inside = (z <= length) & (length > 0)
        y = np.minimum(z, length)
        # Beyond the exit the same force stretches the newly exposed steel.
        u, strain, t = m._slide_transfer(point.start, 0.0, y)
        u = u + strain * (z - y)
        t = np.where(inside, t, 0.0)
        return {
            "displacement": u,
            "slip": np.where(inside, u - m.c * t, np.nan),
            "layer": m.ca * t,
            "rubber": m.cm * t,
            "traction": t,
            "axial": m.EA * strain,
            "softening": np.ones_like(z),
        }

    def _front_work(self, lo, hi):
        """Signed integral of F dD, including any backward equilibrium segments."""
        front = self.model.front

        def trapezoid(a, b):
            return 0.5 * (a.force + b.force) * (b.travel - a.travel)

        def integrate(start, stop, a, b, depth):
            mid = (start + stop) / 2
            c = front(mid)
            left, right = trapezoid(a, c), trapezoid(c, b)
            correction = (left + right - trapezoid(a, b)) / 3
            if depth == 0 or abs(correction) <= 1e-7 * (1 + abs(left) + abs(right)):
                return left + right + correction
            return (integrate(start, mid, a, c, depth - 1)
                    + integrate(mid, stop, c, b, depth - 1))

        if hi <= lo:
            return 0.0
        return integrate(lo, hi, front(lo), front(hi), 18)

    @cached_property
    def _radial_work_grid(self):
        # Use a fixed grid for prefix integrals so a state has the same work
        # regardless of display resolution or the order in which it is queried.
        m = self.model
        work = [0.5 * m.onset.force * m.onset.travel]
        for i in range(int(32 * m.stop)):
            work.append(work[-1] + self._front_work(i / 32, (i + 1) / 32))
        return work

    def radial_work(self, point):
        """Fixed-contact branch work when the sliding stress depends on axial force.

        The constant-traction primitive work_density would count the wrong
        friction loss. At a fold this integral measures the signed area along
        the equilibrium continuation, not external work during the sudden jump.
        """
        m = self.model
        if point.stage == "sliding":
            return self._radial_work_grid[-1] + point.force * (point.travel - self.reference.travel)
        if point.a == m.L:
            return 0.5 * point.force * point.travel
        progress = 1 - point.a / m.L
        if not m.jump and not point.a:
            progress += (point.start - m.u0) / (m.uf - m.u0)
        progress = min(m.stop, progress)
        i = int(32 * progress)
        return self._radial_work_grid[i] + self._front_work(i / 32, progress)

    @cached_property
    def _reference_work(self):
        """Interface contribution at the start of the moving-contact phase."""
        m = self.model
        if not m.gmc_lambda:
            slip0 = self.reference.start - m.c * m.residual
            return m.P * m.L * m.work_density(slip0) + self.line_force**2 * m.L**3 / (6 * m.EA)
        steel, rubber, _, _ = self._tail_parts(0.0)
        fixture = 0.5 * m.external_c * self.reference.force**2
        return self._radial_work_grid[-1] - steel - rubber - fixture

    def _tail_parts(self, x):
        m, g = self.model, self.line_force
        length = m.L - x
        shear = 0.5 * m.P * m.c * m.residual**2
        lam = m.gmc_lambda
        if not lam:
            steel = g**2 * length**2 * (length / 3 + x) / (2 * m.EA)
            return steel, shear * length, shear * x, g * x * (m.L - x / 2)
        # N(z)=g*A(z), tau(z)=h*exp(-lam*z). Split the steel exactly at
        # contact exit. The integral of A^2 is sensitive at small lam*length.
        a, b = _slide_integrals(lam, length)
        if lam * length < 0.1:
            profile, _ = _slide_integrals(lam, length * _UNIT)
            square = length * (_WEIGHTS @ (profile * profile))
        else:
            square = (2 * b - a * a) / lam
        steel = g**2 * (square + x * a**2) / (2 * m.EA)
        rubber = shear * _slide_integrals(2 * lam, length)[0]
        edge = shear * exp(-2 * lam * length) * _slide_integrals(2 * lam, x)[0]
        # Integral of F(L-s) ds from s=0 to x, without subtracting two
        # nearly equal primitives when only a small length has left contact.
        sliding = g * (x * a + exp(-lam * length) * _slide_integrals(lam, x)[1])
        return steel, rubber, edge, sliding

    def energy(self, point: Withdrawal):
        """mJ. Recoverable components and cumulative work since virgin loading.

        Shear energy lost when a slice leaves contact is a separate unresolved
        release. It is neither additional fracture energy nor Coulomb work.
        """
        if not isinstance(point, Withdrawal):
            raise ValueError("分项能量仅适用于整段脱粘后的有限抽出状态")
        m = self.model
        steel, rubber, edge, sliding = self._tail_parts(point.withdrawn)
        parts = {
            "fixture": 0.5 * m.external_c * point.force**2,
            "steel": float(steel),
            "rubber": rubber,
            "interface_at_reference": float(self._reference_work),
            "sliding": sliding,
            "edge_release": edge,
        }
        return {**parts, "total": sum(parts.values())}
