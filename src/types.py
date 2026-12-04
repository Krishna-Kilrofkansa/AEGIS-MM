"""Core domain types for the adversarial market-making engine.

All prices, quantities, and cash ledgers are represented strictly as ``int64``
ticks and lots. Conversion to ``float64`` is permitted only inside signal and
GLFT math modules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypeAlias

import numpy as np

TickPrice: TypeAlias = np.int64
LotQty: TypeAlias = np.int64
CashTicks: TypeAlias = np.int64
TimestampNs: TypeAlias = np.int64
Side: TypeAlias = Literal[1, -1]  # 1 = Bid (Buy), -1 = Ask (Sell)


@dataclass(frozen=True, slots=True)
class OrderEvent:
    """Incoming order or market-data event in integer ticks and lots.

    Attributes:
        timestamp_ns: Event timestamp in nanoseconds (ns).
        order_id: Unique monotonic order identifier.
        side: Order side (1 for bid, -1 for ask).
        price_tick: Limit price in integer ticks.
        qty_lots: Order quantity in integer lots.
        event_type: Event kind ('add', 'cancel', 'modify', 'trade').
    """

    timestamp_ns: int
    order_id: int
    side: Side
    price_tick: int
    qty_lots: int
    event_type: Literal["add", "cancel", "modify", "trade"]


@dataclass(frozen=True, slots=True)
class FillEvent:
    """Execution fill event for passive or aggressive orders.

    Attributes:
        timestamp_ns: Execution timestamp in nanoseconds (ns).
        order_id: Resting or aggressive order identifier.
        side: Execution side from the agent's perspective (1 = buy, -1 = sell).
        price_tick: Fill price in integer ticks.
        qty_lots: Executed quantity in integer lots.
        is_maker: True if executed passively as maker, False if taker.
    """

    timestamp_ns: int
    order_id: int
    side: Side
    price_tick: int
    qty_lots: int
    is_maker: bool


@dataclass(frozen=True, slots=True)
class BookSnapshot:
    """Top-of-book snapshot in integer ticks and lots.

    Attributes:
        timestamp_ns: Snapshot timestamp in nanoseconds (ns).
        best_bid_tick: Best bid price in integer ticks (0 if empty).
        best_ask_tick: Best ask price in integer ticks (0 if empty).
        best_bid_lots: Resting volume at best bid in integer lots.
        best_ask_lots: Resting volume at best ask in integer lots.
    """

    timestamp_ns: int
    best_bid_tick: int
    best_ask_tick: int
    best_bid_lots: int
    best_ask_lots: int


@dataclass(frozen=True, slots=True)
class SignalState:
    """Microstructure fair-value and toxicity signal state.

    Attributes:
        timestamp_ns: Computation timestamp in nanoseconds (ns).
        mid_price_ticks: Arithmetic mid-price ``M`` in float64 ticks.
        obi: Order book imbalance ``I`` in ``[-1.0, 1.0]`` (dimensionless).
        weighted_mid_ticks: Volume-weighted mid-price ``W`` in float64 ticks.
        ofi_lots: Order flow imbalance in float64 lots.
        vpin: Volume-synchronized probability of informed trading in ``[0.0, 1.0]``.
        markout_ticks: Short-horizon realized markout in float64 ticks.
        ofi_zscore: Rolling z-score of Level-1 OFI (dimensionless).
        vpin_ready: True once ``buckets_completed >= num_buckets``.
        markout_bid_5: Bid-fill markout EWMA at horizon tau=5 events (ticks).
        markout_bid_20: Bid-fill markout EWMA at horizon tau=20 events (ticks).
        markout_ask_5: Ask-fill markout EWMA at horizon tau=5 events (ticks).
        markout_ask_20: Ask-fill markout EWMA at horizon tau=20 events (ticks).
    """

    timestamp_ns: int
    mid_price_ticks: float
    obi: float
    weighted_mid_ticks: float
    ofi_lots: float
    vpin: float
    markout_ticks: float
    ofi_zscore: float = 0.0
    vpin_ready: bool = False
    markout_bid_5: float = 0.0
    markout_bid_20: float = 0.0
    markout_ask_5: float = 0.0
    markout_ask_20: float = 0.0


@dataclass(frozen=True, slots=True)
class PendingQuoteCommand:
    """Scheduled agent quote update delayed by ``latency_steps`` event steps.

    Attributes:
        deliver_step: Event step index at which the quote becomes active.
        bid_tick: Target bid price in integer ticks (0 to cancel bid).
        bid_lots: Target bid size in integer lots.
        ask_tick: Target ask price in integer ticks (0 to cancel ask).
        ask_lots: Target ask size in integer lots.
    """

    deliver_step: int
    bid_tick: int
    bid_lots: int
    ask_tick: int
    ask_lots: int


@dataclass(frozen=True, slots=True)
class CalibratedParams:
    """Online calibrated GLFT market parameters.

    Attributes:
        sigma_ticks_per_sqrt_s: Volatility in ticks / sqrt(seconds).
        intensity_a_per_s: Baseline order arrival intensity ``A`` in 1 / seconds.
        decay_k_per_tick: Exponential fill-decay ``k`` in 1 / ticks.
    """

    sigma_ticks_per_sqrt_s: float
    intensity_a_per_s: float
    decay_k_per_tick: float


@dataclass(frozen=True, slots=True)
class QuotePair:
    """Raw continuous GLFT quote pair prior to risk-gate rounding.

    Attributes:
        bid_price_ticks: Unrounded bid quote in float64 ticks.
        ask_price_ticks: Unrounded ask quote in float64 ticks.
        bid_size_lots: Target bid size in integer lots.
        ask_size_lots: Target ask size in integer lots.
    """

    bid_price_ticks: float
    ask_price_ticks: float
    bid_size_lots: int
    ask_size_lots: int


@dataclass(frozen=True, slots=True)
class RiskDecision:
    """Validated integer-tick quote decision emitted by ``src/risk_gate.py``.

    Attributes:
        approved: Whether quoting is permitted (False when kill-switch/throttled).
        bid_tick: Outwardly floored bid price in integer ticks.
        ask_tick: Outwardly ceiled ask price in integer ticks.
        bid_lots: Risk-capped bid quantity in integer lots.
        ask_lots: Risk-capped ask quantity in integer lots.
        reason: Diagnostic reason code ('ok', 'kill_switch', 'throttled', 'inventory_cap').
    """

    approved: bool
    bid_tick: int
    ask_tick: int
    bid_lots: int
    ask_lots: int
    reason: str


@dataclass(frozen=True, slots=True)
class RunMetrics:
    """Deterministic end-to-end simulation summary metrics.

    Attributes:
        seed: RNG seed used for the simulation run.
        events_processed: Total market/order events processed.
        total_fills: Total executed agent fills.
        final_inventory_lots: Ending net inventory in integer lots.
        realized_pnl_ticks: Realized PnL in integer tick-lots.
        max_drawdown_ticks: Maximum observed drawdown in integer tick-lots.
        elapsed_seconds: Wall-clock runtime in seconds.
    """

    seed: int
    events_processed: int
    total_fills: int
    final_inventory_lots: int
    realized_pnl_ticks: int
    max_drawdown_ticks: int
    elapsed_seconds: float
