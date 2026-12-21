"""Intact shear lag with generalized Maxwell rubber and an elastic test system.

The two embedments (when present) are solved together. A symmetric modal
reduction makes the ramp and hold exact in time for the lumped spatial mesh.
See MODEL.md for the elimination, normalization and independent Laplace check.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import isfinite, log1p

import numpy as np

from .layered import LayeredPullout


@dataclass(frozen=True)
class PronySeries:
    """Fractions of instantaneous shear modulus and positive relaxation times (s)."""

    fractions: tuple[float, ...]
    times: tuple[float, ...]

    def __post_init__(self):
        if not 1 <= len(self.times) == len(self.fractions) <= 8:
            raise ValueError("请提供 1 到 8 组松弛份额与时间常数")
        if any(isinstance(x, bool) or not isfinite(x) or x <= 0
               for seq in (self.times, self.fractions) for x in seq):
            raise ValueError("松弛份额和时间常数均须为正有限数")
        if sum(self.fractions) >= 1:
            raise ValueError("松弛份额之和须小于 1")
        object.__setattr__(self, "fractions", tuple(map(float, self.fractions)))
        object.__setattr__(self, "times", tuple(map(float, self.times)))

    def retention(self, time):
        """G(t) / G(0) for a shear strain step, with t in seconds."""
        t = np.asarray(time, float)
        if np.any(~np.isfinite(t) | (t < 0)):
            raise ValueError("时间须为非负有限数")
        return 1 + np.sum(np.expm1(-t[..., None] / self.times) * self.fractions, axis=-1)

    @classmethod
    def fit(cls, times, retention, *, arms, grid):
        """Select positive Maxwell terms on a supplied time grid.

        Equal-weight least squares on a normalized relaxation record. Only
        the provided samples are used, so a test split stays outside the fit.
        """
        t, y, candidates = (np.asarray(v, float) for v in (times, retention, grid))
        if (type(arms) is not int or not 1 <= arms <= 4 or candidates.ndim != 1
                or not arms <= candidates.size <= 24 or not np.isfinite(candidates).all()
                or np.any(candidates <= 0) or np.any(np.diff(candidates) <= 0)):
            raise ValueError("请设定 1 至 4 个支路，并给出递增的正时间网格，最多 24 项")
        if (t.ndim != 1 or y.shape != t.shape or not np.isfinite([t, y]).all()
                or np.any(t < 0) or np.unique(t[t > 0]).size < arms
                or np.any(y <= 0) or np.any(y > 1)):
            raise ValueError("请给出足够的不同采样时刻和 0 到 1 之间的正归一化模量")
        design = -np.expm1(-t[:, None] / candidates)
        best = None
        for cols in combinations(range(candidates.size), arms):
            x = design[:, cols]
            coeff, _, rank, _ = np.linalg.lstsq(x, 1-y, rcond=None)
            if rank != arms or np.any(coeff <= 0) or coeff.sum() >= 1:
                continue
            loss = np.linalg.norm(y + x @ coeff - 1)
            if best is None or loss < best[0]:
                best = loss, cls(tuple(coeff), tuple(candidates[list(cols)]))
        if best is None:
            raise ValueError("未找到各支路与长期模量均为正的拟合，请检查数据和时间网格")
        return best[1]


# Nyaaba, Bolarinwa & Frimpong, DOI 10.1177/0954407018795278, Table 1.
# These are compound-specific tensile fits used for *illustrating* the
# normalized shear spectrum, not measured cord/rubber interface properties.
BELT_PRONY = PronySeries((0.092, 0.104), (7.089, 253.51))
TREAD_PRONY = PronySeries((0.057, 0.067), (8.007, 322.93))


@dataclass(frozen=True)
class RelaxationHistory:
    """One linear ramp, then fixed travel. Time in s, lengths in mm, force in N."""

    time: np.ndarray
    travel: np.ndarray
    force: np.ndarray
    end: np.ndarray
    support: np.ndarray
    max_traction: np.ndarray
    max_strain: np.ndarray
    work: np.ndarray
    stored: np.ndarray
    dissipated: np.ndarray
    balance: float


class RelaxationTest:
    """Pre-damage response; only the bulk rubber relaxes.

    Specimen.rubber_g after environmental scaling is the instantaneous
    modulus. The interface, adhesive layer, cord, frame and grips stay elastic.
    """

    def __init__(self, model: LayeredPullout, spectrum: PronySeries = BELT_PRONY,
                 *, nodes: int = 61):
        if type(nodes) is not int or not 5 <= nodes <= 241:
            raise ValueError("每段网格节点数须为 5 到 241 之间的整数")
        self.model = m = model
        self.spectrum = spectrum
        self.nodes = n = nodes
        self.lengths = (m.L, m.rig.support_length) if m.support_c else (m.L,)
        size = n * len(self.lengths)
        area = np.empty(size)
        e = np.zeros(size)
        inv = np.zeros((size, size))
        # Each buried end is free. A unit tensile reaction acts at each gap
        # end, using its own positive local coordinate. No penalty for D=0.
        diff = np.diff(np.eye(n), axis=0)
        weights = np.r_[0.5, np.ones(n-2), 0.5]
        for j, length in enumerate(self.lengths):
            sl = slice(j*n, (j+1)*n)
            dz = length / (n-1)
            area[sl] = m.P * dz * weights
            e[(j+1)*n - 1] = 1.0
            a = m.EA / dz * (diff.T @ diff) + np.diag(area[sl] * m.K)
            inv[sl, sl] = np.linalg.solve(a, np.eye(n))

        self._root = root = np.sqrt(area)
        self._H = H = m.K * root[:, None] * inv * root
        self._d = d = root * (inv @ e)
        c0 = m.free_c + m.frame_c + e @ inv @ e
        self.instantaneous = float(1 / c0)
        gamma = m.K * m.cm
        M = H - (m.K/c0) * np.outer(d, d)
        # Separate the spatial eigenmodes before diagonalizing each small
        # Maxwell block. This avoids a dense (n * number of arms)^2 matrix.
        spatial, self._V = np.linalg.eigh((M + M.T) / 2)
        b = 1 - gamma * (1 - spatial)
        inv_time = 1 / np.asarray(spectrum.times)
        q = np.sqrt(np.asarray(spectrum.fractions) * inv_time)
        blocks = np.diag(inv_time) - b[:, None, None] * np.outer(q, q)
        self.rates, modes = np.linalg.eigh(blocks)
        if np.any(~np.isfinite(self.rates) | (self.rates <= 0)):
            raise ArithmeticError("松弛谱病态，请检查时间常数与松弛份额")
        gain = gamma * (self._V.T @ d) / c0
        self._history_gain = gain[:, None] * (q @ modes)**2 / self.rates
        self.strengths = gain[:, None] * self._history_gain / m.cm
        self.relaxed = self.instantaneous - float(self.strengths.sum())
        if not 0 < self.relaxed <= self.instantaneous:
            raise ArithmeticError("无法辨识正的长期刚度")

    def dynamic_stiffness(self, frequency_hz):
        """Mesh-free complex stiffness (N/mm) for small sinusoidal increments."""
        f = np.asarray(frequency_hz, float)
        if np.any(~np.isfinite(f) | (f < 0)):
            raise ValueError("频率须为非负有限数")
        m = self.model
        s = 2j * np.pi * f[..., None]
        ratio = 1 - np.sum(np.asarray(self.spectrum.fractions) /
                           (1 + s * self.spectrum.times), axis=-1)
        beta = np.sqrt(m.q / (m.ca + 1/m.k + m.cm/ratio))
        c = m.free_c + m.frame_c
        for length in self.lengths:
            c = c + 1 / (m.EA * beta * np.tanh(beta * length))
        return 1 / c

    def ramp_hold(self, travel: float, ramp_s: float, times) -> RelaxationHistory:
        """Solve at arbitrary ordered output times, without time stepping.

        A conservative travel bound keeps this branch entirely before the
        instantaneous local transition. No damaged or frictional states enter.
        """
        m = self.model
        t = np.asarray(times, float)
        if (t.ndim != 1 or not 1 <= t.size <= 10000 or np.any(~np.isfinite(t))
                or np.any(t < 0) or np.any(np.diff(t) < 0)):
            raise ValueError("请给出非负、非递减的有限采样时刻")
        if not isfinite(ramp_s) or ramp_s <= 0:
            raise ValueError("加载时间须为正有限数")
        if not isfinite(travel) or not 0 < travel < m.u0:
            raise ValueError(f"本试验仅限起裂前，横梁行程须大于 0 且小于 {m.u0:.5g} mm")

        if t.size * self.rates.size > 800000:
            # Output times are independent. Bound temporary modal arrays for
            # long data records without changing a single integration step.
            size = 800000 // self.rates.size
            pieces = [self.ramp_hold(travel, ramp_s, t[i:i+size]) for i in range(0, t.size, size)]
            return RelaxationHistory(**{
                key: np.concatenate([getattr(p, key) for p in pieces])
                for key in vars(pieces[0]) if key != "balance"
            }, balance=max(p.balance for p in pieces))

        active = np.minimum(t, ramp_s)
        D = travel * (active / ramp_s)
        x = active[:, None, None] * self.rates
        # phi(x) = (1 - exp(-x))/x, psi(x) = (1 - phi(x))/x.
        phi = np.divide(-np.expm1(-x), x, out=np.ones_like(x), where=x != 0)
        small = x < 1e-4
        psi = np.divide(1-phi, x, out=np.empty_like(x), where=~small)
        psi[small] = 0.5 - x[small]/6 + x[small]**2/24
        zeta = D[:, None, None] * phi * np.exp(-(t-active)[:, None, None] * self.rates)
        force = self.relaxed * D + np.sum(self.strengths * zeta, axis=(1, 2))
        work = D**2 * (0.5*self.relaxed + np.sum(self.strengths * psi, axis=(1, 2)))
        stored = 0.5 * (self.relaxed * D**2 + np.sum(self.strengths * zeta**2, axis=(1, 2)))

        # Recover local fields in area-weighted coordinates, independently
        # re-integrate the transmitted shear in *each* embedment.
        modal = np.sum((D[:, None, None]-zeta) * self._history_gain, axis=-1)
        memory = modal @ self._V.T
        u = (memory @ self._H.T + np.outer(force, self._d)) / self._root
        traction = m.K * (u - memory / self._root)
        v = u - (m.ca + 1/m.k) * traction
        mid = m.specimen.radius + m.specimen.layer
        depth = mid * log1p((m.specimen.outer_radius - mid)/mid)
        strain = np.max(np.abs(v), axis=1) / depth
        balance = 0.0
        for start in range(0, self._root.size, self.nodes):
            sl = slice(start, start+self.nodes)
            residual = traction[:, sl] @ self._root[sl]**2 - force
            balance = max(balance, float(np.max(np.abs(residual))))
        end = u[:, self.nodes-1]
        support = u[:, -1] if m.support_c else np.zeros_like(end)
        if (not np.isfinite(force).all() or balance > 1e-6 * max(1, np.max(force))
                or np.any(np.abs(traction) > m.K*m.u0 * (1+1e-8))):
            raise ArithmeticError("松弛计算超出完好界面或力平衡范围")
        return RelaxationHistory(t, D, force, end, support, np.max(traction, axis=1), strain,
                                 work, stored, work-stored, balance)
