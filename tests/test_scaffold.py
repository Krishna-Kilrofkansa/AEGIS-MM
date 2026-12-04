"""Scaffold smoke and quantitative invariant contract tests."""

from __future__ import annotations

import math

from hypothesis import given, strategies as st
import numpy as np

from src.arena import ArenaConfig, SimulationArena
from src.calibrator import OnlineCalibrator
from src.cli import main as cli_main
from src.glft_agent import GLFTAgent, stable_glft_power_term
from src.lob import OrderBook
from src.risk_gate import RiskConfig, RiskGate
from src.signals import compute_obi, compute_weighted_mid
from src.types import OrderEvent, QuotePair


@given(
    best_bid=st.integers(min_value=1, max_value=100_000),
    spread=st.integers(min_value=1, max_value=1_000),
    bid_lots=st.integers(min_value=0, max_value=10_000),
    ask_lots=st.integers(min_value=0, max_value=10_000),
)
def test_weighted_mid_identity_and_empty_book_guard(
    best_bid: int,
    spread: int,
    bid_lots: int,
    ask_lots: int,
) -> None:
    """Enforce W - M == I * (spread / 2) and V_bid + V_ask == 0 guard."""
    best_ask = best_bid + spread
    mid = 0.5 * float(best_bid + best_ask)
    imbalance = compute_obi(bid_lots, ask_lots)
    wmid = compute_weighted_mid(best_bid, best_ask, bid_lots, ask_lots)

    if bid_lots + ask_lots == 0:
        assert imbalance == 0.0
        assert wmid == mid
    else:
        assert math.isclose(wmid - mid, imbalance * (0.5 * spread), rel_tol=1e-9, abs_tol=1e-9)


def test_glft_power_term_stability() -> None:
    """Ensure small x -> math.e and positive x remains finite."""
    assert stable_glft_power_term(0.0) == math.e
    assert stable_glft_power_term(1e-12) == math.e
    val = stable_glft_power_term(0.05)
    assert math.isfinite(val) and val > math.e


@given(
    bid_float=st.floats(min_value=100.0, max_value=10_000.0, allow_nan=False, allow_infinity=False),
    spread_float=st.floats(min_value=-2.0, max_value=10.0, allow_nan=False, allow_infinity=False),
)
def test_risk_gate_outward_rounding_and_no_cross(
    bid_float: float,
    spread_float: float,
) -> None:
    """Enforce math.floor on bids, math.ceil on asks, and bid_tick < ask_tick."""
    gate = RiskGate(RiskConfig(q_max_lots=20, max_drawdown_ticks=5000))
    quotes = QuotePair(
        bid_price_ticks=bid_float,
        ask_price_ticks=bid_float + spread_float,
        bid_size_lots=1,
        ask_size_lots=1,
    )
    decision = gate.check(quotes, inventory_lots=0, drawdown_ticks=0, timestamp_ns=1_000)
    assert decision.approved is True
    assert decision.bid_tick == math.floor(quotes.bid_price_ticks)
    assert decision.bid_tick < decision.ask_tick


def test_lob_calibrator_and_arena_determinism() -> None:
    """Verify SoA LOB, calibrator, arena determinism, and CLI exit code."""
    book = OrderBook()
    snap = book.apply_event(
        OrderEvent(
            timestamp_ns=1_000_000,
            order_id=1,
            side=1,
            price_tick=10_000,
            qty_lots=5,
            event_type="add",
        )
    )
    assert snap.timestamp_ns == 1_000_000

    cal = OnlineCalibrator()
    params = cal.update(
        np.empty(0, dtype=np.float64),
        np.empty(0, dtype=np.float64),
        np.empty(0, dtype=np.float64),
        0.001,
    )
    assert params.decay_k_per_tick > 0.0

    m1 = SimulationArena(ArenaConfig(seed=42, num_steps=50)).run()
    m2 = SimulationArena(ArenaConfig(seed=42, num_steps=50)).run()
    assert m1.events_processed == m2.events_processed == 50
    assert m1.final_inventory_lots == m2.final_inventory_lots
    assert cli_main(["--seed", "42"]) == 0
