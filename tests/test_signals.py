"""TDD tests for Layer 1 microstructure signal updaters (src/signals.py)."""

from __future__ import annotations

import math

from hypothesis import given, strategies as st

from src.signals import (
    MarkoutTracker,
    SignalEngine,
    VPINTracker,
    compute_obi,
    compute_ofi,
    compute_weighted_mid,
)
from src.types import BookSnapshot, FillEvent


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


def test_one_sided_or_empty_book_guards() -> None:
    """Empty or one-sided books must not produce NaN/inf or crash."""
    engine = SignalEngine()
    empty = engine.update(BookSnapshot(1, 0, 0, 0, 0))
    assert empty.obi == 0.0
    assert empty.weighted_mid_ticks == 0.0

    one_sided = engine.update(BookSnapshot(2, 10_000, 0, 10, 0))
    assert math.isfinite(one_sided.obi)
    assert math.isfinite(one_sided.weighted_mid_ticks)
    assert one_sided.obi == 0.0


def test_obi_winsorization_at_3x_rolling_median() -> None:
    """Top-of-book spoofing spike is capped at 3x rolling median touch size."""
    engine = SignalEngine(median_window=5)
    # Seed 5 snapshots with touch sizes = 10 -> rolling median = 10, cap = 30
    for i in range(1, 6):
        engine.update(BookSnapshot(i, 10_000, 10_002, 10, 10))

    # Spoof bid with 10_000 lots vs ask 10 lots -> bid capped to 30 -> I = (30-10)/(30+10) = 0.5
    state = engine.update(BookSnapshot(6, 10_000, 10_002, 10_000, 10))
    assert math.isclose(state.obi, 0.5, rel_tol=1e-9)
    assert math.isclose(state.weighted_mid_ticks - state.mid_price_ticks, 0.5 * 1.0, rel_tol=1e-9)


def test_cks_ofi_and_zscore_normalization() -> None:
    """Verify Cont-Kukanov-Stoikov Level-1 OFI and rolling z-score."""
    prev = BookSnapshot(1, 10_000, 10_002, 10, 10)
    # Bid price steps up to 10_001 with 15 lots (+15), ask unchanged at 10_002 with 12 lots (+2)
    # OFI = e_bid - e_ask = 15 - 2 = 13
    curr = BookSnapshot(2, 10_001, 10_002, 15, 12)
    assert math.isclose(compute_ofi(prev, curr), 13.0, rel_tol=1e-12)

    # Bid steps down to 9_999 (-15), ask steps down to 10_001 with 8 lots (+8) -> OFI = -15 - 8 = -23
    curr2 = BookSnapshot(3, 9_999, 10_001, 20, 8)
    assert math.isclose(compute_ofi(curr, curr2), -23.0, rel_tol=1e-12)

    engine = SignalEngine(ofi_window=4)
    s1 = engine.update(BookSnapshot(1, 10_000, 10_002, 10, 10))
    assert s1.ofi_zscore == 0.0
    s2 = engine.update(BookSnapshot(2, 10_000, 10_002, 15, 10))  # OFI = +5
    s3 = engine.update(BookSnapshot(3, 10_000, 10_002, 10, 10))  # OFI = -5
    assert math.isfinite(s2.ofi_zscore)
    assert s3.ofi_zscore < 0.0


def test_vpin_oversized_trade_splitting_warmup_and_bvc() -> None:
    """Oversized trades split across buckets with exact volume conservation and safe warmup."""
    tracker = VPINTracker(bucket_volume_lots=10.0, num_buckets=3)

    # Oversized buy trade of 25 lots -> completes 2 buckets (10, 10) and leaves 5 in bucket 3
    vpin, ready = tracker.update_trade(qty_lots=25.0, aggressor_side=1)
    assert tracker.buckets_completed == 2
    assert ready is False  # < num_buckets (3)
    assert vpin == 0.0
    assert math.isclose(tracker.current_bucket_volume, 5.0, rel_tol=1e-12)
    assert math.isclose(tracker.total_volume_processed, 25.0, rel_tol=1e-12)

    # Sell trade of 5 lots completes bucket 3 (5 buy, 5 sell -> imbalance 0.0)
    vpin, ready = tracker.update_trade(qty_lots=5.0, aggressor_side=-1)
    assert tracker.buckets_completed == 3
    assert ready is True
    # Buckets: [1.0, 1.0, 0.0] -> VPIN = 2/3
    assert math.isclose(vpin, 2.0 / 3.0, rel_tol=1e-9)

    # BVC fallback with unknown aggressor_side=None and positive price move
    vpin_bvc, ready_bvc = tracker.update_trade(
        qty_lots=10.0, aggressor_side=None, delta_mid_ticks=1.0, sigma_bvc=1.0
    )
    assert ready_bvc is True
    assert 0.0 <= vpin_bvc <= 1.0
    assert math.isclose(tracker.total_volume_processed, 40.0, rel_tol=1e-12)


def test_separate_bid_ask_markout_ewma_horizons() -> None:
    """Bid and ask fills update separate EWMA trackers at tau in {5, 20}."""
    mt = MarkoutTracker(alpha=0.5)
    mt.record_fill(FillEvent(1, 1, 1, 10_000, 1, True), event_idx=0)
    mt.record_fill(FillEvent(2, 2, -1, 10_005, 1, True), event_idx=0)

    # Before tau=5, no updates
    for idx in range(1, 5):
        mt.step(event_idx=idx, mid_price_ticks=10_002.0)
    assert mt.bid_ewma_5 == 0.0
    assert mt.ask_ewma_5 == 0.0

    # At idx=5, tau=5 matures: bid markout = 10_002 - 10_000 = +2, ask markout = 10_005 - 10_002 = +3
    mt.step(event_idx=5, mid_price_ticks=10_002.0)
    assert math.isclose(mt.bid_ewma_5, 2.0, rel_tol=1e-12)
    assert math.isclose(mt.ask_ewma_5, 3.0, rel_tol=1e-12)
    assert mt.bid_ewma_20 == 0.0
    assert mt.ask_ewma_20 == 0.0

    # At idx=20, tau=20 matures with mid=10_001 -> bid=+1, ask=+4
    mt.step(event_idx=20, mid_price_ticks=10_001.0)
    assert math.isclose(mt.bid_ewma_20, 1.0, rel_tol=1e-12)
    assert math.isclose(mt.ask_ewma_20, 4.0, rel_tol=1e-12)
