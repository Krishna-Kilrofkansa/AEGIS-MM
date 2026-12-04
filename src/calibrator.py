"""Online calibration of GLFT parameters ``(sigma, A, k)``.

Implements:
- O(1) EWMA volatility estimator (``sigma`` in ticks / sqrt(seconds)) with floor ``sigma_min``.
- Rolling arrival-intensity estimator ``(A, k)`` fitting ``ln(lambda(delta)) = ln(A) - k * delta``
  from observed trade penetration depths relative to mid-price, guarded by:
  minimum populated depth bins (``>= 3``), non-positive slope rejection (``k <= 0``),
  EWMA shrinkage toward conservative priors, and finite clamping.
"""

from __future__ import annotations

from collections import deque
import math

from numba import njit
import numpy as np
from numpy.typing import NDArray

from src.types import CalibratedParams


@njit(cache=True)
def _fit_intensity_kernel(
    deltas: NDArray[np.float64],
    rates: NDArray[np.float64],
    prior_a: float,
    prior_k: float,
    a_min: float,
    a_max: float,
    k_min: float,
    k_max: float,
    alpha: float,
    prev_a: float,
    prev_k: float,
) -> tuple[float, float]:
    """Numba SoA OLS intensity fit with <3 bin, k<=0, and finite clamping guards."""
    n = min(deltas.shape[0], rates.shape[0])
    count = 0
    sum_x = 0.0
    sum_y = 0.0
    for i in range(n):
        d = deltas[i]
        r = rates[i]
        if math.isfinite(d) and math.isfinite(r) and d >= 0.0 and r > 0.0:
            count += 1
            sum_x += d
            sum_y += math.log(r)

    a_target = prior_a
    k_target = prior_k

    if count >= 3:
        x_mean = sum_x / float(count)
        y_mean = sum_y / float(count)
        denom = 0.0
        num = 0.0
        for i in range(n):
            d = deltas[i]
            r = rates[i]
            if math.isfinite(d) and math.isfinite(r) and d >= 0.0 and r > 0.0:
                dx = d - x_mean
                denom += dx * dx
                num += dx * (math.log(r) - y_mean)
        if denom > 1e-12:
            k_ols = -(num / denom)
            if math.isfinite(k_ols) and k_ols > 0.0:
                ln_a = y_mean + k_ols * x_mean
                if ln_a > 20.0:
                    ln_a = 20.0
                elif ln_a < -20.0:
                    ln_a = -20.0
                a_ols = math.exp(ln_a)
                if math.isfinite(a_ols) and a_ols > 0.0:
                    k_target = k_ols
                    a_target = a_ols

    a_next = alpha * a_target + (1.0 - alpha) * prev_a
    k_next = alpha * k_target + (1.0 - alpha) * prev_k
    if a_next < a_min:
        a_next = a_min
    elif a_next > a_max:
        a_next = a_max
    if k_next < k_min:
        k_next = k_min
    elif k_next > k_max:
        k_next = k_max
    return a_next, k_next


class OnlineCalibrator:
    """Rolling online estimator for volatility ``sigma`` and intensity ``(A, k)``."""

    def __init__(
        self,
        prior_sigma: float = 0.5,
        prior_a: float = 1.0,
        prior_k: float = 1.5,
        sigma_min: float = 0.05,
        sigma_max: float = 50.0,
        k_min: float = 0.1,
        k_max: float = 20.0,
        a_min: float = 0.05,
        a_max: float = 100.0,
        ewma_alpha: float = 0.1,
        depth_window: int = 128,
    ) -> None:
        """Initialize online calibrator with positive finite priors and bounds.

        Args:
            prior_sigma: Prior volatility in ticks / sqrt(seconds).
            prior_a: Prior arrival intensity ``A`` in 1 / seconds.
            prior_k: Prior decay parameter ``k`` in 1 / ticks.
            sigma_min: Minimum volatility floor in ticks / sqrt(seconds).
            sigma_max: Maximum volatility ceiling in ticks / sqrt(seconds).
            k_min: Minimum decay parameter ``k`` in 1 / ticks.
            k_max: Maximum decay parameter ``k`` in 1 / ticks.
            a_min: Minimum arrival intensity ``A`` in 1 / seconds.
            a_max: Maximum arrival intensity ``A`` in 1 / seconds.
            ewma_alpha: EWMA smoothing factor in ``(0.0, 1.0]``.
            depth_window: Rolling trade-depth sample window size (count).
        """
        self.prior_sigma: float = prior_sigma
        self.prior_a: float = prior_a
        self.prior_k: float = prior_k
        self.sigma_min: float = sigma_min
        self.sigma_max: float = sigma_max
        self.k_min: float = k_min
        self.k_max: float = k_max
        self.a_min: float = a_min
        self.a_max: float = a_max
        self._alpha: float = ewma_alpha

        self._var_ewma: float = max(prior_sigma * prior_sigma, sigma_min * sigma_min)
        self._sigma: float = min(max(prior_sigma, sigma_min), sigma_max)
        self._a: float = min(max(prior_a, a_min), a_max)
        self._k: float = min(max(prior_k, k_min), k_max)
        self._prev_mid: float | None = None

        self._trade_depths: deque[tuple[float, float]] = deque(maxlen=depth_window)

    def observe_mid(self, mid_price_ticks: float, dt_seconds: float) -> float:
        """Update O(1) EWMA volatility from a single mid-price observation.

        Args:
            mid_price_ticks: Current mid-price in float64 ticks.
            dt_seconds: Elapsed time since previous observation in seconds.

        Returns:
            Updated volatility ``sigma`` in ticks / sqrt(seconds), floored at ``sigma_min``.
        """
        if self._prev_mid is not None and dt_seconds > 1e-12 and math.isfinite(mid_price_ticks):
            dm = mid_price_ticks - self._prev_mid
            v_inst = (dm * dm) / dt_seconds
            self._var_ewma = min(
                self.sigma_max * self.sigma_max,
                self._alpha * v_inst + (1.0 - self._alpha) * self._var_ewma,
            )
            self._sigma = min(self.sigma_max, max(self.sigma_min, math.sqrt(max(0.0, self._var_ewma))))
        if math.isfinite(mid_price_ticks):
            self._prev_mid = mid_price_ticks
        return self._sigma

    def observe_trade(
        self,
        trade_price_tick: int,
        mid_price_ticks: float,
        dt_seconds: float,
    ) -> None:
        """Record an observed trade penetration depth relative to mid-price.

        Args:
            trade_price_tick: Trade execution price in integer ticks.
            mid_price_ticks: Pre-trade mid-price in float64 ticks.
            dt_seconds: Elapsed time interval in seconds.
        """
        if mid_price_ticks <= 0.0 or dt_seconds <= 1e-12:
            return
        delta = max(0.0, abs(float(trade_price_tick) - mid_price_ticks))
        self._trade_depths.append((delta, dt_seconds))

    def fit_intensity(
        self,
        depth_distances_ticks: NDArray[np.float64],
        fill_rates_per_s: NDArray[np.float64],
    ) -> tuple[float, float]:
        """Fit ``ln(lambda(delta)) = ln(A) - k * delta`` with stability guards.

        Guards against ``< 3`` populated depth bins, degenerate variance, and
        non-positive OLS slopes (``k <= 0``) using EWMA shrinkage toward priors
        and strict finite clamping.

        Args:
            depth_distances_ticks: Depth distances ``delta`` in float64 ticks.
            fill_rates_per_s: Observed fill intensities ``lambda(delta)`` in 1 / s.

        Returns:
            Tuple ``(A, k)`` strictly within ``[a_min, a_max] x [k_min, k_max]``.
        """
        self._a, self._k = _fit_intensity_kernel(
            depth_distances_ticks,
            fill_rates_per_s,
            self.prior_a,
            self.prior_k,
            self.a_min,
            self.a_max,
            self.k_min,
            self.k_max,
            self._alpha,
            self._a,
            self._k,
        )
        return self._a, self._k

    def update(
        self,
        mid_prices_ticks: NDArray[np.float64],
        depth_distances_ticks: NDArray[np.float64],
        fill_rates_per_s: NDArray[np.float64],
        dt_seconds: float,
    ) -> CalibratedParams:
        """Update and return ``(sigma, A, k)`` estimates with stability guards.

        Args:
            mid_prices_ticks: Recent mid-price series in float64 ticks.
            depth_distances_ticks: Depth bin distances ``delta`` in float64 ticks.
            fill_rates_per_s: Observed fill intensities ``lambda(delta)`` in 1 / s.
            dt_seconds: Sampling interval in seconds.

        Returns:
            Finite, strictly positive ``CalibratedParams``.
        """
        for i in range(mid_prices_ticks.shape[0]):
            self.observe_mid(float(mid_prices_ticks[i]), dt_seconds)

        self.fit_intensity(depth_distances_ticks, fill_rates_per_s)
        return CalibratedParams(
            sigma_ticks_per_sqrt_s=self._sigma,
            intensity_a_per_s=self._a,
            decay_k_per_tick=self._k,
        )
