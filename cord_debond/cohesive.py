"""Bilinear shear traction-separation law for a cord-rubber interface.

Pure shear follows Alfano and Sacco, Int. J. Numer. Meth. Engng 68 (2006)
542-582, in the form used by the open-source package diffcohesive: the
interface is an undamaged fraction that stays elastic and a damaged fraction
that carries Coulomb friction. The damaged fraction remembers its own
inelastic slip. Sliding holds the traction at ``±μp``; between those limits
the friction unloads and reloads with the interface stiffness. Friction is
zero while the interface is intact. The fracture energy is the area under
the cohesive part alone; friction work is extra.
"""

from __future__ import annotations

from contextvars import ContextVar, Token

import numpy as np

_inelastic: ContextVar[np.ndarray | None] = ContextVar("cord_debond_inelastic", default=None)


def bind_inelastic(state: np.ndarray) -> Token:
    """Remember inelastic slip for the cohesive evaluations in this solve."""
    return _inelastic.set(state)


def reset_inelastic(token: Token) -> None:
    _inelastic.reset(token)


def bound_inelastic() -> np.ndarray | None:
    """Inelastic slip bound for the solve in progress, if any."""
    return _inelastic.get()


class BilinearShearCohesive:
    """Shear cohesive law defined by stiffness, peak traction and fracture energy.

    ``peak_traction`` is the cohesive strength of the intact interface.
    ``residual_traction`` is the Coulomb stress on the fully damaged fraction.
    Damage blends the two; the intact peak does not include friction.
    """

    def __init__(
        self,
        stiffness: float,
        peak_traction: float,
        fracture_energy: float,
        residual_traction: float = 0.0,
    ) -> None:
        if stiffness <= 0.0 or peak_traction <= 0.0 or fracture_energy <= 0.0:
            raise ValueError("stiffness, peak traction and fracture energy must be positive")
        if residual_traction < 0.0:
            raise ValueError("residual traction must be non-negative")
        self.stiffness = float(stiffness)
        self.excess_peak = float(peak_traction)
        self.residual_traction = float(residual_traction)
        self.peak_traction = self.excess_peak
        self.fracture_energy = float(fracture_energy)
        self.delta_0 = self.excess_peak / self.stiffness
        self.delta_f = 2.0 * self.fracture_energy / self.excess_peak
        if self.delta_f <= self.delta_0:
            raise ValueError(
                "fracture energy is too small for this stiffness and peak traction; "
                "the softening branch would have negative length"
            )

    def envelope(self, slip: np.ndarray | float) -> np.ndarray:
        """Monotonic traction at a given slip, ignoring unloading."""
        slip = np.asarray(slip, dtype=float)
        token = _inelastic.set(None)
        try:
            traction, _ = self.response(slip, np.maximum(slip, 0.0))
        finally:
            _inelastic.reset(token)
        return traction

    def coulomb(
        self, slip: np.ndarray | float, inelastic: np.ndarray | float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Coulomb return map on the damaged fraction.

        Returns the friction traction, its tangent, and the updated inelastic
        slip. The yield limits are ``±residual_traction``.
        """
        slip_value = np.atleast_1d(np.asarray(slip, dtype=float))
        stored = np.atleast_1d(
            np.broadcast_to(np.asarray(inelastic, dtype=float), slip_value.shape).copy()
        )
        limit = self.residual_traction
        trial = self.stiffness * (slip_value - stored)
        traction = np.clip(trial, -limit, limit)
        inside = (trial > -limit) & (trial < limit)
        slope = np.where(inside, self.stiffness, 0.0)
        updated = stored.copy()
        forward = trial > limit
        backward = trial < -limit
        updated[forward] = slip_value[forward] - limit / self.stiffness
        updated[backward] = slip_value[backward] + limit / self.stiffness
        return traction, slope, updated

    def commit_inelastic(self, slip: np.ndarray) -> None:
        """Project the bound inelastic slip onto the Coulomb limits at ``slip``."""
        memory = _inelastic.get()
        if memory is None or np.shape(memory) != np.shape(slip):
            return
        _, _, updated = self.coulomb(slip, memory)
        memory[:] = np.reshape(updated, memory.shape)

    def response(
        self, slip: np.ndarray | float, slip_max: np.ndarray | float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return traction and consistent tangent ``d(traction)/d(slip)``.

        ``slip_max`` is the largest positive slip already committed at each
        point.         A trial slip past that value loads the envelope. A trial slip
        below it keeps the current damage. The damaged fraction then
        unloads by Coulomb stick from ``+μp`` and can slide at ``-μp``.
        """
        slip = np.asarray(slip, dtype=float)
        committed = np.maximum(np.asarray(slip_max, dtype=float), 0.0)
        shape = slip.shape
        slip = np.atleast_1d(slip)
        committed = np.atleast_1d(np.broadcast_to(committed, slip.shape).copy())
        loading = slip >= committed
        history = np.where(loading, np.maximum(slip, 0.0), committed)

        damage = self._damage(history)
        intact = 1.0 - damage
        memory = _inelastic.get()
        use_return = memory is not None and np.shape(memory) == slip.shape
        traction = intact * self.stiffness * slip + damage * self.residual_traction
        slope = intact * self.stiffness
        if use_return:
            friction, friction_slope, _ = self.coulomb(slip, memory)
            traction = intact * self.stiffness * slip + damage * friction
            slope = np.array(intact * self.stiffness + damage * friction_slope, dtype=float)
            softening = (history > self.delta_0) & (history < self.delta_f) & loading
            capped = softening & (friction >= self.residual_traction)
            if np.any(capped):
                slope[capped] = self._loading_slope(slip[capped])
        else:
            softening = (history > self.delta_0) & (history < self.delta_f) & loading
            if np.any(softening):
                slope = np.array(slope, dtype=float, copy=True)
                slope[softening] = self._loading_slope(slip[softening])
            self._unload_friction(slip, history, damage, intact, loading, traction, slope)

        return traction.reshape(shape), slope.reshape(shape)

    def _damage(self, history: np.ndarray) -> np.ndarray:
        """Crisfield bilinear damage. Zero at onset, one at full separation."""
        damage = np.zeros_like(history, dtype=float)
        span = self.delta_f - self.delta_0
        active = (history > self.delta_0) & (history < self.delta_f)
        damage[active] = (self.delta_f / span) * (history[active] - self.delta_0) / history[active]
        damage[history >= self.delta_f] = 1.0
        return damage

    def _unload_friction(
        self,
        slip: np.ndarray,
        history: np.ndarray,
        damage: np.ndarray,
        intact: np.ndarray,
        loading: np.ndarray,
        traction: np.ndarray,
        slope: np.ndarray,
    ) -> None:
        """Coulomb return on the damaged fraction when slip falls below its maximum.

        Forward sliding sits at ``+μp``. Unloading sticks with the interface
        stiffness about that point and, past ``-μp``, slides backward. The
        forward sliding slip is remembered as ``slip_max``.
        """
        if self.residual_traction == 0.0:
            return
        unloading = ~loading & (damage > 0.0)
        if not np.any(unloading):
            return
        trial = self.residual_traction + self.stiffness * (slip - history)
        reverse = trial <= -self.residual_traction
        friction = np.where(reverse, -self.residual_traction, trial)
        traction[:] = np.where(
            unloading,
            intact * self.stiffness * slip + damage * friction,
            traction,
        )
        stuck = unloading & ~reverse
        if np.any(stuck):
            slope[:] = np.where(stuck, self.stiffness, slope)

    def _loading_slope(self, slip: np.ndarray) -> np.ndarray:
        span = self.delta_f - self.delta_0
        cohesive = -self.excess_peak / span
        damage_slope = (self.delta_f / span) * self.delta_0 / np.square(slip)
        return cohesive + self.residual_traction * damage_slope
