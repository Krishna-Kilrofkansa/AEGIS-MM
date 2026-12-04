"""O(1) incremental Layer 1 microstructure fair-value and toxicity signals.

Implements:
- Signed Order Book Imbalance (OBI) with touch-size winsorization (3x rolling median)
  and Weighted Mid-Price ``W`` satisfying ``W - M == I * (spread / 2)``.
- Level-1 Cont-Kukanov-Stoikov OFI with rolling z-score normalization.
- Volume-Synchronized VPIN with exact aggressor side, Bulk Volume Classification
  (BVC) fallback, exact multi-bucket splitting for oversized trades, and safe warmup.
- Separate bid-fill and ask-fill Post-Fill Markout EWMA trackers at tau in {5, 20}.
"""

from __future__ import annotations

from collections import deque
import math
from typing import Sequence

from numba import njit
import numpy as np
from numpy.typing import NDArray

from src.types import BookSnapshot, FillEvent, SignalState, Side


@njit(cache=True)
def _rolling_median_kernel(buf: NDArray[np.float64], count: int) -> float:
    """Compute median over the first ``count`` elements of pre-allocated ``buf``."""
    if count <= 0:
        return 0.0
    return float(np.median(buf[:count]))


def compute_obi(best_bid_lots: int | float, best_ask_lots: int | float) -> float:
    """Compute top-of-book Order Book Imbalance ``I`` in ``[-1.0, 1.0]``.

    Args:
        best_bid_lots: Best bid volume in lots.
        best_ask_lots: Best ask volume in lots.

    Returns:
        Dimensionless imbalance ``(V_bid - V_ask) / (V_bid + V_ask)``, or
        ``0.0`` when ``V_bid + V_ask == 0``.
    """
    total_lots = float(best_bid_lots) + float(best_ask_lots)
    if total_lots <= 0.0:
        return 0.0
    return (float(best_bid_lots) - float(best_ask_lots)) / total_lots


def compute_weighted_mid(
    best_bid_tick: int,
    best_ask_tick: int,
    best_bid_lots: int | float,
    best_ask_lots: int | float,
) -> float:
    """Compute volume-weighted mid-price ``W`` in float64 ticks.

    Satisfies ``W - M == I * (spread / 2)`` where ``M = (B + A) / 2``.
    Guards empty or one-sided books (``best_bid_tick <= 0`` or ``best_ask_tick <= 0``).

    Args:
        best_bid_tick: Best bid price in integer ticks.
        best_ask_tick: Best ask price in integer ticks.
        best_bid_lots: Best bid volume in lots.
        best_ask_lots: Best ask volume in lots.

    Returns:
        Weighted mid-price ``W`` in float64 ticks.
    """
    if best_bid_tick <= 0 and best_ask_tick <= 0:
        return 0.0
    if best_bid_tick <= 0:
        return float(best_ask_tick)
    if best_ask_tick <= 0:
        return float(best_bid_tick)

    mid_ticks = 0.5 * float(best_bid_tick + best_ask_tick)
    spread_ticks = float(best_ask_tick - best_bid_tick)
    imbalance = compute_obi(best_bid_lots, best_ask_lots)
    return mid_ticks + imbalance * (0.5 * spread_ticks)


def compute_ofi(
    prev_snapshot: BookSnapshot,
    curr_snapshot: BookSnapshot,
) -> float:
    """Compute Level-1 Cont-Kukanov-Stoikov Order Flow Imbalance (OFI) in lots.

    Args:
        prev_snapshot: Previous top-of-book snapshot (ticks, lots).
        curr_snapshot: Current top-of-book snapshot (ticks, lots).

    Returns:
        Signed Level-1 OFI in float64 lots.
    """
    # Bid contribution e_bid
    if curr_snapshot.best_bid_tick <= 0 and prev_snapshot.best_bid_tick <= 0:
        e_bid = 0.0
    elif curr_snapshot.best_bid_tick > prev_snapshot.best_bid_tick:
        e_bid = float(curr_snapshot.best_bid_lots)
    elif curr_snapshot.best_bid_tick == prev_snapshot.best_bid_tick:
        e_bid = float(curr_snapshot.best_bid_lots - prev_snapshot.best_bid_lots)
    else:
        e_bid = -float(prev_snapshot.best_bid_lots)

    # Ask contribution e_ask
    if curr_snapshot.best_ask_tick <= 0 and prev_snapshot.best_ask_tick <= 0:
        e_ask = 0.0
    elif prev_snapshot.best_ask_tick <= 0 and curr_snapshot.best_ask_tick > 0:
        e_ask = float(curr_snapshot.best_ask_lots)
    elif curr_snapshot.best_ask_tick <= 0 and prev_snapshot.best_ask_tick > 0:
        e_ask = -float(prev_snapshot.best_ask_lots)
    elif curr_snapshot.best_ask_tick > prev_snapshot.best_ask_tick:
        e_ask = -float(prev_snapshot.best_ask_lots)
    elif curr_snapshot.best_ask_tick == prev_snapshot.best_ask_tick:
        e_ask = float(curr_snapshot.best_ask_lots - prev_snapshot.best_ask_lots)
    else:
        e_ask = float(curr_snapshot.best_ask_lots)

    return e_bid - e_ask


def compute_vpin(buy_volume_lots: float, sell_volume_lots: float) -> float:
    """Compute single-bucket Volume-Synchronized Probability of Informed Trading.

    Args:
        buy_volume_lots: Aggregated buyer-initiated volume in lots.
        sell_volume_lots: Aggregated seller-initiated volume in lots.

    Returns:
        Dimensionless toxicity score in ``[0.0, 1.0]``.
    """
    total = buy_volume_lots + sell_volume_lots
    if total <= 0.0:
        return 0.0
    return abs(buy_volume_lots - sell_volume_lots) / total


def compute_markout(fill_price_tick: int, future_mid_ticks: float, side: int) -> float:
    """Compute realized markout in float64 ticks.

    Args:
        fill_price_tick: Execution price in integer ticks.
        future_mid_ticks: Reference mid-price at horizon in float64 ticks.
        side: Trade side from agent perspective (1 = buy, -1 = sell).

    Returns:
        Signed markout in float64 ticks.
    """
    return float(side) * (future_mid_ticks - float(fill_price_tick))


class VPINTracker:
    """Volume-Synchronized VPIN tracker with BVC fallback and multi-bucket splitting."""

    def __init__(
        self,
        bucket_volume_lots: float = 100.0,
        num_buckets: int = 10,
    ) -> None:
        """Initialize fixed-volume VPIN tracker.

        Args:
            bucket_volume_lots: Target volume ``V`` per bucket in lots (> 0).
            num_buckets: Rolling window size ``N`` in completed buckets (>= 1).
        """
        if bucket_volume_lots <= 0.0:
            raise ValueError("bucket_volume_lots must be positive")
        if num_buckets < 1:
            raise ValueError("num_buckets must be >= 1")

        self.bucket_volume_lots: float = float(bucket_volume_lots)
        self.num_buckets: int = num_buckets
        self.completed_bucket_imbalances: deque[float] = deque(maxlen=num_buckets)
        self._rolling_imbalance_sum: float = 0.0

        self.buckets_completed: int = 0
        self.current_bucket_buy: float = 0.0
        self.current_bucket_sell: float = 0.0
        self.current_bucket_volume: float = 0.0
        self.total_volume_processed: float = 0.0

    def update_trade(
        self,
        qty_lots: float,
        aggressor_side: Side | None = None,
        delta_mid_ticks: float = 0.0,
        sigma_bvc: float = 1.0,
    ) -> tuple[float, bool]:
        """Ingest a trade, splitting across buckets if ``qty_lots`` exceeds remaining capacity.

        Args:
            qty_lots: Traded volume in lots.
            aggressor_side: Exact aggressor side (1=buy, -1=sell) or None for BVC fallback.
            delta_mid_ticks: Mid-price change in ticks for BVC fallback.
            sigma_bvc: Mid-price change scale in ticks for BVC fallback.

        Returns:
            Tuple ``(vpin, vpin_ready)`` where ``vpin == 0.0`` until ``N`` buckets complete.
        """
        if qty_lots <= 0.0:
            return self.value()

        if aggressor_side == 1:
            p_buy = 1.0
        elif aggressor_side == -1:
            p_buy = 0.0
        else:
            if sigma_bvc <= 1e-12:
                p_buy = 0.5
            else:
                z = delta_mid_ticks / sigma_bvc
                p_buy = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

        remaining = float(qty_lots)
        self.total_volume_processed += remaining

        while remaining > 1e-12:
            space = self.bucket_volume_lots - self.current_bucket_volume
            take = remaining if remaining < space else space
            self.current_bucket_buy += take * p_buy
            self.current_bucket_sell += take * (1.0 - p_buy)
            self.current_bucket_volume += take
            remaining -= take

            if self.current_bucket_volume >= self.bucket_volume_lots - 1e-12:
                imb = abs(self.current_bucket_buy - self.current_bucket_sell) / self.bucket_volume_lots
                if len(self.completed_bucket_imbalances) == self.num_buckets:
                    self._rolling_imbalance_sum -= self.completed_bucket_imbalances[0]
                self.completed_bucket_imbalances.append(imb)
                self._rolling_imbalance_sum += imb
                self.buckets_completed += 1

                self.current_bucket_buy = 0.0
                self.current_bucket_sell = 0.0
                self.current_bucket_volume = 0.0

        return self.value()

    def value(self) -> tuple[float, bool]:
        """Return ``(vpin, vpin_ready)`` with safe warmup guard."""
        if self.buckets_completed < self.num_buckets:
            return 0.0, False
        return self._rolling_imbalance_sum / float(self.num_buckets), True


class MarkoutTracker:
    """Separate bid-fill and ask-fill Post-Fill Markout EWMA trackers at tau in {5, 20}."""

    def __init__(self, alpha: float = 0.2) -> None:
        """Initialize markout EWMA trackers.

        Args:
            alpha: EWMA smoothing factor in ``(0.0, 1.0]``.
        """
        self.alpha: float = alpha
        self._pending_5: deque[tuple[int, Side, int]] = deque()
        self._pending_20: deque[tuple[int, Side, int]] = deque()

        self.bid_ewma_5: float = 0.0
        self.bid_ewma_20: float = 0.0
        self.ask_ewma_5: float = 0.0
        self.ask_ewma_20: float = 0.0
        self._bid_init_5: bool = False
        self._bid_init_20: bool = False
        self._ask_init_5: bool = False
        self._ask_init_20: bool = False

    def record_fill(self, fill: FillEvent, event_idx: int) -> None:
        """Schedule a fill for post-fill markout evaluation at ``tau in {5, 20}`` events."""
        self._pending_5.append((event_idx + 5, fill.side, fill.price_tick))
        self._pending_20.append((event_idx + 20, fill.side, fill.price_tick))

    def step(self, event_idx: int, mid_price_ticks: float) -> None:
        """Update EWMAs for all fills whose horizon has matured at ``event_idx``."""
        while self._pending_5 and self._pending_5[0][0] <= event_idx:
            _, side, fill_price = self._pending_5.popleft()
            mk = compute_markout(fill_price, mid_price_ticks, side)
            if side == 1:
                self.bid_ewma_5 = mk if not self._bid_init_5 else (
                    self.alpha * mk + (1.0 - self.alpha) * self.bid_ewma_5
                )
                self._bid_init_5 = True
            else:
                self.ask_ewma_5 = mk if not self._ask_init_5 else (
                    self.alpha * mk + (1.0 - self.alpha) * self.ask_ewma_5
                )
                self._ask_init_5 = True

        while self._pending_20 and self._pending_20[0][0] <= event_idx:
            _, side, fill_price = self._pending_20.popleft()
            mk = compute_markout(fill_price, mid_price_ticks, side)
            if side == 1:
                self.bid_ewma_20 = mk if not self._bid_init_20 else (
                    self.alpha * mk + (1.0 - self.alpha) * self.bid_ewma_20
                )
                self._bid_init_20 = True
            else:
                self.ask_ewma_20 = mk if not self._ask_init_20 else (
                    self.alpha * mk + (1.0 - self.alpha) * self.ask_ewma_20
                )
                self._ask_init_20 = True


class SignalEngine:
    """O(1) incremental Layer 1 microstructure signal aggregator."""

    def __init__(
        self,
        median_window: int = 64,
        ofi_window: int = 32,
        vpin_bucket_volume: float = 100.0,
        vpin_num_buckets: int = 10,
        markout_alpha: float = 0.2,
    ) -> None:
        """Initialize incremental microstructure signal updaters."""
        self._prev_snapshot: BookSnapshot | None = None
        self._prev_mid: float | None = None
        self._event_idx: int = 0

        # Pre-allocated SoA ring buffer for 3x rolling median touch-size winsorization
        self._touch_cap: int = max(1, median_window)
        self._touch_buf: NDArray[np.float64] = np.zeros(self._touch_cap, dtype=np.float64)
        self._touch_idx: int = 0
        self._touch_count: int = 0

        # Rolling OFI z-score ring buffer
        self._ofi_ring: deque[float] = deque(maxlen=ofi_window)
        self._ofi_sum: float = 0.0
        self._ofi_sum_sq: float = 0.0

        self.vpin_tracker: VPINTracker = VPINTracker(
            bucket_volume_lots=vpin_bucket_volume,
            num_buckets=vpin_num_buckets,
        )
        self.markout_tracker: MarkoutTracker = MarkoutTracker(alpha=markout_alpha)

    def _winsorize_touch(self, bid_lots: int, ask_lots: int) -> tuple[float, float]:
        """Cap touch sizes at 3x rolling median touch size to mitigate spoofing."""
        if bid_lots <= 0 and ask_lots <= 0:
            return 0.0, 0.0

        med = _rolling_median_kernel(self._touch_buf, self._touch_count)

        if bid_lots > 0:
            self._touch_buf[self._touch_idx] = float(bid_lots)
            self._touch_idx = (self._touch_idx + 1) % self._touch_cap
            if self._touch_count < self._touch_cap:
                self._touch_count += 1
        if ask_lots > 0:
            self._touch_buf[self._touch_idx] = float(ask_lots)
            self._touch_idx = (self._touch_idx + 1) % self._touch_cap
            if self._touch_count < self._touch_cap:
                self._touch_count += 1

        if med > 0.0:
            cap = 3.0 * med
            return min(float(bid_lots), cap), min(float(ask_lots), cap)
        return float(bid_lots), float(ask_lots)

    def _update_ofi_zscore(self, ofi: float) -> float:
        """Update rolling mean/std in O(1) and return OFI z-score."""
        if len(self._ofi_ring) == self._ofi_ring.maxlen:
            old = self._ofi_ring[0]
            self._ofi_sum -= old
            self._ofi_sum_sq -= old * old
        self._ofi_ring.append(ofi)
        self._ofi_sum += ofi
        self._ofi_sum_sq += ofi * ofi

        n = len(self._ofi_ring)
        if n < 2:
            return 0.0
        mean = self._ofi_sum / float(n)
        var = max(0.0, (self._ofi_sum_sq / float(n)) - mean * mean)
        std = math.sqrt(var)
        if std <= 1e-12:
            return 0.0
        return (ofi - mean) / std

    def update(
        self,
        snapshot: BookSnapshot,
        trades: Sequence[tuple[float, Side | None]] = (),
        fills: Sequence[FillEvent] = (),
    ) -> SignalState:
        """Update all Layer 1 signals from a ``BookSnapshot`` and optional trades/fills.

        Args:
            snapshot: Current top-of-book snapshot (ticks, lots, ns).
            trades: Optional sequence of ``(qty_lots, aggressor_side)`` trades.
            fills: Optional sequence of agent ``FillEvent``s at this step.

        Returns:
            Updated ``SignalState`` in float64 ticks/lots.
        """
        self._event_idx += 1

        # Guard empty / one-sided books
        if snapshot.best_bid_tick <= 0 or snapshot.best_ask_tick <= 0:
            mid = (
                float(snapshot.best_bid_tick)
                if snapshot.best_bid_tick > 0
                else float(snapshot.best_ask_tick)
            )
            obi = 0.0
            wmid = mid
        else:
            mid = 0.5 * float(snapshot.best_bid_tick + snapshot.best_ask_tick)
            w_bid, w_ask = self._winsorize_touch(snapshot.best_bid_lots, snapshot.best_ask_lots)
            obi = compute_obi(w_bid, w_ask)
            wmid = compute_weighted_mid(
                snapshot.best_bid_tick,
                snapshot.best_ask_tick,
                w_bid,
                w_ask,
            )

        if self._prev_snapshot is not None:
            ofi = compute_ofi(self._prev_snapshot, snapshot)
            ofi_z = self._update_ofi_zscore(ofi)
        else:
            ofi = 0.0
            ofi_z = 0.0

        delta_mid = 0.0 if self._prev_mid is None else (mid - self._prev_mid)
        for qty_lots, agg_side in trades:
            self.vpin_tracker.update_trade(
                qty_lots=qty_lots,
                aggressor_side=agg_side,
                delta_mid_ticks=delta_mid,
                sigma_bvc=1.0,
            )
        vpin_val, vpin_ready = self.vpin_tracker.value()

        for fill in fills:
            self.markout_tracker.record_fill(fill, self._event_idx)
        if mid > 0.0:
            self.markout_tracker.step(self._event_idx, mid)

        self._prev_snapshot = snapshot
        self._prev_mid = mid

        return SignalState(
            timestamp_ns=snapshot.timestamp_ns,
            mid_price_ticks=mid,
            obi=obi,
            weighted_mid_ticks=wmid,
            ofi_lots=ofi,
            vpin=vpin_val,
            markout_ticks=0.5 * (
                self.markout_tracker.bid_ewma_5 + self.markout_tracker.ask_ewma_5
            ),
            ofi_zscore=ofi_z,
            vpin_ready=vpin_ready,
            markout_bid_5=self.markout_tracker.bid_ewma_5,
            markout_bid_20=self.markout_tracker.bid_ewma_20,
            markout_ask_5=self.markout_tracker.ask_ewma_5,
            markout_ask_20=self.markout_tracker.ask_ewma_20,
        )
