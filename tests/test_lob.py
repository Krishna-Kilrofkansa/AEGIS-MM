"""TDD tests for deterministic int64-tick FIFO Limit Order Book (src/lob.py)."""

from __future__ import annotations

from hypothesis import given, strategies as st

from src.lob import OrderBook
from src.types import OrderEvent


def test_lob_l3_insertion_and_price_time_priority() -> None:
    """Best bid/ask track highest bid and lowest ask; FIFO order preserved."""
    book = OrderBook()
    book.apply_event(OrderEvent(1, 1, 1, 10_000, 5, "add"))
    book.apply_event(OrderEvent(2, 2, 1, 10_001, 3, "add"))
    book.apply_event(OrderEvent(3, 3, -1, 10_005, 4, "add"))
    book.apply_event(OrderEvent(4, 4, -1, 10_003, 6, "add"))

    snap = book.snapshot()
    assert snap.best_bid_tick == 10_001
    assert snap.best_bid_lots == 3
    assert snap.best_ask_tick == 10_003
    assert snap.best_ask_lots == 6


def test_lob_partial_fill_and_fifo_queue_ahead_tracking() -> None:
    """Passive agent quote tracks queue_ahead and receives partial/full FIFO fills."""
    book = OrderBook(latency_steps=0)
    # Market resting bid ahead of agent: 10 lots @ 10_000
    book.apply_event(OrderEvent(1, 1, 1, 10_000, 10, "add"))
    # Agent submits passive bid 5 lots @ 10_000, ask 5 lots @ 10_005
    book.submit_agent_quotes(bid_tick=10_000, bid_lots=5, ask_tick=10_005, ask_lots=5)

    assert book.get_queue_ahead(1) == 10
    assert book.get_agent_resting_lots(1) == 5

    # Market sell of 6 lots hits bid: reduces queue_ahead from 10 -> 4, no agent fill yet
    book.apply_event(OrderEvent(2, 2, -1, 10_000, 6, "add"))
    assert book.get_queue_ahead(1) == 4
    assert book.drain_fills() == []

    # Market sell of 7 lots: clears remaining 4 queue_ahead + partial fills 3 of 5 agent lots
    book.apply_event(OrderEvent(3, 3, -1, 10_000, 7, "add"))
    assert book.get_queue_ahead(1) == 0
    assert book.get_agent_resting_lots(1) == 2

    fills = book.drain_fills()
    assert len(fills) == 1
    assert fills[0].side == 1
    assert fills[0].price_tick == 10_000
    assert fills[0].qty_lots == 3
    assert fills[0].is_maker is True


def test_lob_cancel_ahead_decrements_queue_ahead() -> None:
    """Canceling an order ahead of the agent decrements queue_ahead_lots."""
    book = OrderBook(latency_steps=0)
    book.apply_event(OrderEvent(1, 10, 1, 10_000, 8, "add"))
    book.submit_agent_quotes(bid_tick=10_000, bid_lots=4, ask_tick=10_005, ask_lots=4)
    assert book.get_queue_ahead(1) == 8

    # Cancel 5 lots of order 10 -> queue_ahead drops to 3
    book.apply_event(OrderEvent(2, 10, 1, 10_000, 3, "cancel"))
    assert book.get_queue_ahead(1) == 3

    # Full cancel of order 10 -> queue_ahead drops to 0
    book.apply_event(OrderEvent(3, 10, 1, 10_000, 0, "cancel"))
    assert book.get_queue_ahead(1) == 0


def test_lob_modify_queue_priority_rules() -> None:
    """Size decrease preserves FIFO priority; size increase or price change resets to back."""
    book = OrderBook()
    book.apply_event(OrderEvent(1, 10, 1, 10_000, 10, "add"))
    book.apply_event(OrderEvent(2, 20, 1, 10_000, 5, "add"))
    # Size decrease on order 10 keeps it ahead of order 20;
    # if order 10 increases size, it moves behind order 20.
    book.apply_event(OrderEvent(3, 10, 1, 10_000, 6, "modify"))
    # Sell 6 lots: should fill order 10 completely without touching order 20
    book.apply_event(OrderEvent(4, 30, -1, 10_000, 6, "add"))
    snap = book.snapshot()
    assert snap.best_bid_lots == 5

    # Now add order 40 behind order 20, then increase order 20 size -> moves behind order 40
    book.apply_event(OrderEvent(5, 40, 1, 10_000, 4, "add"))
    book.apply_event(OrderEvent(6, 20, 1, 10_000, 8, "modify"))
    # Sell 4 lots: consumes order 40 first, leaving order 20 intact with 8 lots
    book.apply_event(OrderEvent(7, 50, -1, 10_000, 4, "add"))
    assert book.snapshot().best_bid_lots == 8


def test_lob_wash_trade_prevention() -> None:
    """Agent quotes must never self-execute against agent's own opposite resting order."""
    book = OrderBook(latency_steps=0)
    book.submit_agent_quotes(bid_tick=10_000, bid_lots=5, ask_tick=10_002, ask_lots=5)
    # Attempt to submit a crossed quote pair (bid >= ask) -> blocked as wash trade
    book.submit_agent_quotes(bid_tick=10_003, bid_lots=5, ask_tick=10_002, ask_lots=5)
    assert book.wash_trade_rejects >= 1
    assert book.drain_fills() == []


def test_lob_latency_delay_in_event_steps() -> None:
    """Decision-to-exchange latency_steps delays quote activation deterministically."""
    book = OrderBook(latency_steps=2)
    book.submit_agent_quotes(bid_tick=10_000, bid_lots=5, ask_tick=10_002, ask_lots=5)

    # Not active yet at step 0 or step 1
    assert book.get_agent_resting_lots(1) == 0
    book.apply_event(OrderEvent(1, 1, 1, 9_999, 1, "add"))  # step 1
    assert book.get_agent_resting_lots(1) == 0

    # Activates at step 2
    book.apply_event(OrderEvent(2, 2, 1, 9_999, 1, "add"))  # step 2
    assert book.get_agent_resting_lots(1) == 5
    assert book.snapshot().best_bid_tick == 10_000


@given(
    prices=st.lists(st.integers(min_value=9_990, max_value=10_010), min_size=1, max_size=30),
    qtys=st.lists(st.integers(min_value=1, max_value=20), min_size=1, max_size=30),
)
def test_lob_never_crossed_after_adds(prices: list[int], qtys: list[int]) -> None:
    """After matching, best_bid_tick < best_ask_tick whenever both sides are non-empty."""
    book = OrderBook()
    for idx, (p, q) in enumerate(zip(prices, qtys), start=1):
        side = 1 if idx % 2 == 1 else -1
        book.apply_event(OrderEvent(idx * 1000, idx, side, p, q, "add"))
        snap = book.snapshot()
        if snap.best_bid_tick > 0 and snap.best_ask_tick > 0:
            assert snap.best_bid_tick < snap.best_ask_tick


def test_lob_latency_simultaneous_quote_replacement_no_false_wash_trade() -> None:
    """Regression test: simultaneous quote shift where new bid >= old ask must not false-reject or self-fill."""
    book = OrderBook(latency_steps=1)
    book.submit_agent_quotes(bid_tick=10_000, bid_lots=2, ask_tick=10_002, ask_lots=2)
    book.apply_event(OrderEvent(1_000, 1, 1, 9_995, 5, "add"))
    assert book.get_agent_resting_lots(1) == 2
    assert book.get_agent_resting_lots(-1) == 2

    # Market moves up; agent submits simultaneous replacement (10002, 10004)
    # where new bid_tick (10002) == old resting ask_tick (10002)
    book.submit_agent_quotes(bid_tick=10_002, bid_lots=2, ask_tick=10_004, ask_lots=2)
    snap = book.apply_event(OrderEvent(2_000, 2, -1, 10_010, 5, "add"))

    assert book.wash_trade_rejects == 0
    assert book.drain_fills() == []
    assert snap.best_bid_tick == 10_002
    assert snap.best_ask_tick == 10_004
    assert snap.best_bid_tick < snap.best_ask_tick
