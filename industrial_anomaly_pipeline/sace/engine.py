"""SACE engine: closed-form fit, constant-time recursive scoring.

For a sample x with operating context c from asset a:

  1. context   r = (x - f(c)) / s         f: quadratic ridge map, fit on the fleet
  2. whiten    y = M r                    within-asset covariance -> I and, in the
                                          same basis, between-asset covariance -> diag(L)
  3. self-ref  z = y - E[b_a | past]      b_a: this asset's own offset, b ~ N(0, L)
               P = Var[b_a | past]        known, so an unsure baseline cannot alarm
  4. evidence  level:    sum EWMA_g(z)^2 / (Var EWMA_g + P)   for several memories g
               dynamics: EWMA_g(|v|^2),  v = innovation of a one-step linear operator
  5. fuse      score = max over (view, g) of the log statistic, each scaled so
               that a typical healthy life peaks at 1

Fleet state is a struct of arrays, so scoring B assets is a few matrix
products. Streaming and offline evaluation run the same `update` code.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import NamedTuple, Optional, Sequence

import numpy as np

from sace.conformal import conformal_threshold

_TINY = 1e-12


@dataclass(frozen=True)
class SACEConfig:
    memories: tuple[float, ...] = (1.0, 0.3, 0.1, 0.03)  # EWMA gains; 1.0 = this sample only
    baseline_samples: int = 30  # samples used to learn an asset's own baseline, then frozen
    shrinkage: float = 0.05     # covariance shrinkage toward its diagonal
    ridge: float = 1e-6
    use_context: bool = True    # the switches below exist for ablation studies
    use_self_reference: bool = True
    use_level: bool = True
    use_dynamics: bool = True

    def __post_init__(self) -> None:
        if not self.memories or not all(0 < g <= 1 for g in self.memories):
            raise ValueError("memories must be non-empty gains in (0, 1]")
        if self.baseline_samples < 1:
            raise ValueError("baseline_samples must be >= 1")
        if not (self.use_level or self.use_dynamics):
            raise ValueError("at least one of use_level/use_dynamics is required")


class StepResult(NamedTuple):
    score: np.ndarray  # (B,)
    alarm: np.ndarray  # (B,) bool


def _inv_sqrt(cov: np.ndarray, shrink: float) -> np.ndarray:
    cov = (1 - shrink) * cov + shrink * np.diag(np.diag(cov))
    w, q = np.linalg.eigh(cov)
    return (q / np.sqrt(np.maximum(w, 1e-8 * max(w.max(), _TINY)))) @ q.T


class SACE:
    """Fleet monitor. Assets are integer slots; state grows on demand."""

    _MODEL = ("ctx_mean", "ctx_std", "x_mean", "beta", "keep", "scale", "M", "spread", "rho",
              "A", "V", "stat_mu", "stat_sd")
    _STATE = ("n", "linked", "base_sum", "z_prev", "ew_z", "ew_q")

    def __init__(self, config: Optional[SACEConfig] = None) -> None:
        self.config = config or SACEConfig()
        self.gains = np.asarray(self.config.memories, dtype=np.float64)
        self.threshold = float("inf")
        self.fitted = False

    # ---------------------------------------------------------------- fit
    def _phi(self, c: np.ndarray) -> np.ndarray:
        u = (c - self.ctx_mean) / self.ctx_std
        i, j = np.triu_indices(u.shape[1])
        return np.concatenate([np.ones((len(u), 1)), u, u[:, i] * u[:, j]], axis=1)

    def residual(self, x: np.ndarray, c: np.ndarray) -> np.ndarray:
        """Standardised deviation from what the operating context predicts."""
        return (x[:, self.keep] - self.x_mean - self._phi(c) @ self.beta) / self.scale

    def _context(self, c, n_rows: int) -> np.ndarray:
        if c is None or not self.config.use_context:
            return np.zeros((n_rows, 0))
        c = np.asarray(c, dtype=np.float64)
        return c.reshape(n_rows, -1)

    def fit(self, series: Sequence[np.ndarray],
            contexts: Optional[Sequence[np.ndarray]] = None) -> "SACE":
        """Fit on healthy data: one (T_i, channels) array per asset."""
        xs = [np.asarray(x, dtype=np.float64) for x in series]
        cs = [self._context(None if contexts is None else contexts[i], len(x)) for i, x in enumerate(xs)]
        pairs = []
        for x, c in zip(xs, cs):
            ok = np.isfinite(x).all(axis=1) & np.isfinite(c).all(axis=1)
            if ok.sum() >= 3:
                pairs.append((x[ok], c[ok]))
        if len(pairs) < 2:
            raise ValueError("fit() needs at least 2 assets with 3+ finite healthy samples")
        X, C = np.concatenate([p[0] for p in pairs]), np.concatenate([p[1] for p in pairs])
        owner = np.repeat(np.arange(len(pairs)), [len(p[0]) for p in pairs])
        counts = np.bincount(owner).astype(float)
        self.n_channels, self.n_context = X.shape[1], C.shape[1]

        self.ctx_mean, self.ctx_std = C.mean(0), np.maximum(C.std(0), 1e-9)
        phi = self._phi(C)
        gram = phi.T @ phi / len(phi) + self.config.ridge * np.eye(phi.shape[1])
        self.x_mean = X.mean(0)  # centred first, so the ridge never shrinks a channel's offset
        self.beta = np.linalg.solve(gram, phi.T @ (X - self.x_mean) / len(phi))
        R = X - self.x_mean - phi @ self.beta
        sd = R.std(0)
        # A channel the context explains exactly (or that never moves) has no information.
        self.keep = np.flatnonzero(sd > 1e-5 * np.abs(X).mean(0) + _TINY)
        if len(self.keep) == 0:
            raise ValueError("every channel is constant in the healthy data")
        self.beta, self.scale = self.beta[:, self.keep], sd[self.keep]
        self.x_mean = self.x_mean[self.keep]
        R = R[:, self.keep] / self.scale

        means = np.stack([np.bincount(owner, R[:, j]) for j in range(R.shape[1])], 1) / counts[:, None]
        D = R - means[owner] if self.config.use_self_reference else R
        W = _inv_sqrt(D.T @ D / len(D), self.config.shrinkage)
        same = owner[1:] == owner[:-1]
        # Diagonalise the between-asset spread in the whitened space, so the
        # multivariate posterior of an asset's offset is a per-coordinate formula.
        B = W @ np.cov(means.T, bias=True).reshape(len(W), -1) @ W
        _, Q = np.linalg.eigh(B)
        self.M = W @ Q
        Z = D @ self.M
        Z0, Z1 = Z[:-1][same], Z[1:][same]
        # Lag-1 autocorrelation: n correlated samples are worth fewer than n.
        self.rho = np.clip((Z0 * Z1).sum(0) / ((Z0 ** 2).sum(0) + _TINY), -0.9, 0.95)
        inflate = (1 + self.rho) / (1 - self.rho)
        self.spread = np.maximum((means @ self.M).var(0) - inflate * np.mean(1 / counts), 1e-4)
        p = Z.shape[1]
        self.A = np.linalg.solve(Z0.T @ Z0 + 1e-3 * len(Z0) * np.eye(p), Z0.T @ Z1)
        E = Z1 - Z0 @ self.A
        self.V = _inv_sqrt(E.T @ E / len(E), self.config.shrinkage)

        # Standardise each statistic by its behaviour when healthy assets are replayed.
        self.fitted = True
        self.stat_mu, self.stat_sd = np.zeros((2, len(self.gains))), np.ones((2, len(self.gains)))
        self.reset_state()
        ticks = [(i, self._stats(t, i)) for t, i in self._ticks(xs, cs)]
        raw = np.concatenate([s for _, s in ticks])
        peaks = np.full((len(xs),) + raw.shape[1:], -np.inf)
        for i, s in ticks:
            peaks[i] = np.maximum(peaks[i], s)
        peaks = peaks[np.isfinite(peaks).all(axis=(1, 2))]
        self.stat_mu = np.median(raw, axis=0)
        self.stat_sd = np.maximum(peaks.mean(0) - self.stat_mu, 1e-6)
        self.reset_state()
        return self

    @staticmethod
    def _ticks(xs, cs):
        """Replay many series in lockstep: yields ((slots, x, c), slots) per time step."""
        for t in range(max(len(x) for x in xs)):
            idx = np.array([i for i, x in enumerate(xs) if t < len(x)])
            yield (idx, np.stack([xs[i][t] for i in idx]), np.stack([cs[i][t] for i in idx])), idx

    def calibrate(self, series, contexts=None, alpha: float = 0.05) -> "SACE":
        """Set the alarm threshold from healthy lives of assets NOT used in fit()."""
        maxima = [s.max() if len(s) else -np.inf for s in self.score_series(series, contexts)]
        self.threshold = conformal_threshold(np.array(maxima), alpha)
        return self

    # -------------------------------------------------------------- state
    def reset_state(self, slots=None) -> None:
        """Forget everything, or only some assets (e.g. after maintenance)."""
        if slots is not None:
            for name in self._STATE:
                getattr(self, name)[slots] = 0
            return
        p, g = len(self.keep), len(self.gains)
        self.n, self.linked = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=bool)
        self.base_sum, self.z_prev = np.zeros((0, p)), np.zeros((0, p))
        self.ew_z, self.ew_q = np.zeros((0, g, p)), np.zeros((0, g))

    def _ensure(self, size: int) -> None:
        have = len(self.n)
        if size > have:
            extra = max(size, 2 * have) - have
            for name in self._STATE:
                a = getattr(self, name)
                setattr(self, name, np.concatenate([a, np.zeros((extra,) + a.shape[1:], a.dtype)]))

    # ------------------------------------------------------------ scoring
    def _stats(self, tick, slots) -> np.ndarray:
        """Advance state by one sample per slot; return (B, 2, gains) log statistics."""
        _, x, c = tick
        self._ensure(int(slots.max()) + 1)
        r = self.residual(x, c)
        n = self.n[slots]
        missing = ~np.isfinite(r)
        # A mostly missing sample is skipped: state is kept, the score repeats,
        # and the next sample is not compared with this one.
        seen = missing.mean(axis=1) <= 0.5
        if self.config.use_self_reference:
            # Posterior of this asset's offset given its earlier samples only.
            m = np.minimum(n, self.config.baseline_samples)[:, None]
            noise = (1 + self.rho) / (1 - self.rho)
            post = 1.0 / (m * self.spread + noise)
            offset, unsure = self.base_sum[slots] * self.spread * post, self.spread * noise * post
        else:
            offset, unsure = np.zeros_like(r), np.zeros_like(r)
        if missing.any():
            # Fill gaps with the values that add least evidence given the observed
            # channels (the Gaussian conditional mean around this asset's baseline).
            centre, prec = offset @ self._inv_M(), self.M @ self.M.T
            r = np.where(missing, centre, r)
            for i in np.flatnonzero(missing.any(axis=1) & ~missing.all(axis=1)):
                gap = missing[i]
                r[i, gap] -= np.linalg.solve(prec[np.ix_(gap, gap)],
                                             prec[np.ix_(gap, ~gap)] @ (r[i] - centre[i])[~gap])
        y = r @ self.M
        if self.config.use_self_reference:
            learn = (n < self.config.baseline_samples) & seen
            if learn.any():
                self.base_sum[slots[learn]] += y[learn]
        z = y - offset
        calm = z / np.sqrt(1 + unsure)
        v = (calm - self.z_prev[slots] @ self.A) @ self.V
        fresh = ~self.linked[slots]
        v[fresh] = calm[fresh]
        q = np.einsum("ij,ij->i", v, v)

        g = self.gains
        gate = g * seen[:, None]
        ez = self.ew_z[slots] * (1 - gate)[:, :, None] + gate[:, :, None] * z[:, None, :]
        eq = self.ew_q[slots] * (1 - gate) + gate * q[:, None]
        self.ew_z[slots], self.ew_q[slots], self.z_prev[slots] = ez, eq, calm
        self.n[slots], self.linked[slots] = n + seen, seen

        # (Clamped count: an asset with no usable sample yet has zero evidence.)
        decay = (1 - g)[None, :] ** np.maximum(n + seen, 1)[:, None]
        a = self.rho[None, :] * (1 - g)[:, None]
        var = (g / (2 - g) * (1 - decay ** 2))[:, :, None] * ((1 + a) / (1 - a))[None]
        # The offset error is constant in time, so averaging does not remove it.
        var = var + unsure[:, None, :] * ((1 - decay) ** 2)[:, :, None]
        level = (ez ** 2 / var).sum(-1)
        return np.log(np.stack([level, eq / (1 - decay)], axis=1) + 1e-9)

    def _inv_M(self) -> np.ndarray:
        return np.linalg.inv(self.M)

    def update(self, slots, x, context=None) -> StepResult:
        """Score one new sample for each of B distinct assets."""
        if not self.fitted:
            raise RuntimeError("fit() must be called before update()")
        slots = np.atleast_1d(np.asarray(slots, dtype=np.int64))
        x = np.asarray(x, dtype=np.float64).reshape(len(slots), -1)
        c = self._context(context, len(slots))
        if x.shape[1] != self.n_channels or c.shape[1] != self.n_context:
            raise ValueError(f"expected {self.n_channels} channels and {self.n_context} context values, "
                             f"got {x.shape[1]} and {c.shape[1]}")
        if len(slots) == 0:
            return StepResult(np.zeros(0), np.zeros(0, bool))
        if slots.min() < 0 or len(np.unique(slots)) != len(slots):
            raise ValueError("slots must be non-negative and distinct within one update")
        g = (self._stats((slots, x, c), slots) - self.stat_mu) / self.stat_sd
        views = [i for i, on in enumerate((self.config.use_level, self.config.use_dynamics)) if on]
        score = g[:, views].max(axis=(1, 2))
        return StepResult(score, score > self.threshold)

    def score_series(self, series, contexts=None) -> list[np.ndarray]:
        """Replay whole series from a clean state (the live state is preserved)."""
        xs = [np.asarray(x, dtype=np.float64).reshape(-1, self.n_channels) for x in series]
        cs = [self._context(None if contexts is None else contexts[i], len(x)) for i, x in enumerate(xs)]
        out = [np.empty(len(x)) for x in xs]
        live = {k: getattr(self, k) for k in self._STATE}
        self.reset_state()
        try:
            if any(len(x) for x in xs):
                for t, ((idx, x, c), _) in enumerate(self._ticks(xs, cs)):
                    for i, s in zip(idx, self.update(idx, x, c if self.n_context else None).score):
                        out[i][t] = s
        finally:
            for k, v in live.items():
                setattr(self, k, v)
        return out

    def explain(self, slot: int, gain_index: int = -1) -> np.ndarray:
        """Share of the level statistic carried by each input channel (sums to 1).

        Uses d_j * (precision @ d)_j, the exact additive split of a Mahalanobis
        distance. Shares can be slightly negative for correlated channels.
        """
        z = self.ew_z[slot, gain_index]
        contrib = (z @ self._inv_M()) * (self.M @ z)
        out = np.zeros(self.n_channels)
        out[self.keep] = contrib / max(contrib.sum(), _TINY)
        return out

    # -------------------------------------------------------- persistence
    def save(self, path: str) -> None:
        """Checkpoint model, threshold and live state to .npz (no pickle)."""
        meta = {"config": asdict(self.config), "threshold": self.threshold,
                "n_channels": self.n_channels, "n_context": self.n_context}
        np.savez(path, meta=np.array(json.dumps(meta)),
                 **{k: getattr(self, k) for k in self._MODEL + self._STATE})

    @classmethod
    def load(cls, path: str) -> "SACE":
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(str(f["meta"]))
            cfg = meta["config"]
            cfg["memories"] = tuple(cfg["memories"])
            obj = cls(SACEConfig(**cfg))
            for k in cls._MODEL + cls._STATE:
                setattr(obj, k, f[k])
        obj.threshold = meta["threshold"]
        obj.n_channels, obj.n_context = meta["n_channels"], meta["n_context"]
        obj.fitted = True
        return obj
