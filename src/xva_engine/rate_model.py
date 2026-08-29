"""One-factor Hull-White short-rate model, calibrated to an initial
``ZeroCurve`` so that it exactly reprices the input discount curve.

v1 takes mean-reversion ``a`` and volatility ``sigma`` as manual inputs
(``HullWhiteModel.from_manual_params``). ``from_market_calibration`` is the
extension point for fitting ``a``/``sigma`` to cap/swaption market prices,
which will be needed before the engine is used beyond this demo -- it is
left unimplemented for now but keeps the same constructor contract so
callers never need to change.

Model: r(t) = x(t) + f(0, t), where x is an Ornstein-Uhlenbeck process with
x(0) = 0, dx = -a*x*dt + sigma*dW. This "shifted OU" formulation reproduces
the initial curve exactly without needing to compute theta(t) explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from xva_engine.curve_builder import ZeroCurve, instantaneous_forward


@dataclass(frozen=True)
class HullWhiteParams:
    a: float  # mean reversion speed
    sigma: float  # short-rate volatility


@dataclass(frozen=True)
class HullWhiteModel:
    curve: ZeroCurve
    a: float
    sigma: float

    @classmethod
    def from_manual_params(cls, curve: ZeroCurve, a: float, sigma: float) -> "HullWhiteModel":
        if a <= 0:
            raise ValueError(f"Mean reversion 'a' must be positive, got {a}")
        if sigma <= 0:
            raise ValueError(f"Volatility 'sigma' must be positive, got {sigma}")
        return cls(curve=curve, a=a, sigma=sigma)

    @classmethod
    def from_market_calibration(cls, curve: ZeroCurve, instruments: list) -> "HullWhiteModel":
        """Calibrate a/sigma to cap or swaption market prices.

        Not implemented in v1 (manual parameters are used instead). This is
        the extension point required before publishing the engine: it must
        accept a curve and a list of calibration instruments and return a
        ``HullWhiteModel`` with the same interface as ``from_manual_params``.
        """
        raise NotImplementedError(
            "Market calibration (cap/swaption) is not implemented yet; "
            "use from_manual_params for now."
        )

    def initial_short_rate(self) -> float:
        """r(0) = f(0, 0+), the instantaneous forward rate at t=0."""
        return instantaneous_forward(self.curve, 0.0)

    def simulate_paths(
        self, n_paths: int, n_steps: int, T: float, seed: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Simulate short-rate paths on [0, T] using the exact Gaussian
        transition law of the underlying OU process (no discretization
        bias, unlike Euler-Maruyama).

        Returns ``(time_grid, paths)`` where ``paths`` has shape
        ``(n_paths, n_steps + 1)`` and ``paths[:, 0]`` is the initial short
        rate on every path.
        """
        if n_paths <= 0 or n_steps <= 0 or T <= 0:
            raise ValueError("n_paths, n_steps and T must all be positive")

        rng = np.random.default_rng(seed)
        time_grid = np.linspace(0.0, T, n_steps + 1)
        x = np.zeros((n_paths, n_steps + 1))

        for i in range(n_steps):
            dt = time_grid[i + 1] - time_grid[i]
            decay = np.exp(-self.a * dt)
            variance = (self.sigma**2 / (2 * self.a)) * (1.0 - np.exp(-2 * self.a * dt))
            x[:, i + 1] = x[:, i] * decay + np.sqrt(variance) * rng.standard_normal(n_paths)

        forward_curve = np.array([instantaneous_forward(self.curve, t) for t in time_grid])
        paths = x + forward_curve[np.newaxis, :]
        return time_grid, paths

    def zero_coupon_bond_price(self, t: float, T: float, r_t: np.ndarray | float) -> np.ndarray | float:
        """Closed-form Hull-White price at time t of a zero-coupon bond
        maturing at T, given the short rate r(t) (scalar or array of path
        values). Reproduces the initial curve exactly when t=0.
        """
        if T <= t:
            return np.ones_like(r_t) if isinstance(r_t, np.ndarray) else 1.0

        a, sigma = self.a, self.sigma
        b = (1.0 - np.exp(-a * (T - t))) / a

        p0T = self.curve.discount_factor(T)
        p0t = self.curve.discount_factor(t)
        f0t = instantaneous_forward(self.curve, t)

        convexity = (sigma**2 / (4 * a)) * (1.0 - np.exp(-2 * a * t)) * b**2
        A = (p0T / p0t) * np.exp(b * f0t - convexity)
        return A * np.exp(-b * r_t)
