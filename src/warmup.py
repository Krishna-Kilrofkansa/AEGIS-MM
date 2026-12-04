"""Build-time Numba warm-up script for offline @njit(cache=True) compilation."""

from __future__ import annotations

import numpy as np

from src.calibrator import _fit_intensity_kernel
from src.glft_agent import _glft_quote_kernel
from src.lob import _lob_step_kernel
from src.signals import _rolling_median_kernel


def warmup_kernels() -> None:
    """Invoke all @njit(cache=True) kernels with typed dummy arrays."""
    bid_prices = np.zeros(64, dtype=np.int64)
    bid_qtys = np.zeros(64, dtype=np.int64)
    ask_prices = np.zeros(64, dtype=np.int64)
    ask_qtys = np.zeros(64, dtype=np.int64)
    bid_prices[0] = 10_000
    ask_prices[0] = 10_002
    _lob_step_kernel(bid_prices, bid_qtys, ask_prices, ask_qtys, 1, 10_000, 1)

    deltas = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    rates = np.array([3.0, 1.5, 0.7], dtype=np.float64)
    _fit_intensity_kernel(deltas, rates, 1.0, 1.5, 0.05, 100.0, 0.1, 20.0, 0.1, 1.0, 1.5)

    touch_buf = np.array([10.0, 10.0, 10.0], dtype=np.float64)
    _rolling_median_kernel(touch_buf, 3)

    _glft_quote_kernel(
        10_000.0, 10_000.0, 0.0, 0.0, False, 0.0, 0.0, 0.0, 0.0,
        1.0, 1.0, 1.5, 0, 0.05, -1.0, False, 0.05, 1.0, 0.5,
    )


if __name__ == "__main__":
    warmup_kernels()
