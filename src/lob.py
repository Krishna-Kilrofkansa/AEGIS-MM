"""Struct-of-Arrays (SoA) FIFO Limit Order Book with Numba hot-path kernels.

All prices and quantities are stored strictly as ``int64`` ticks and lots.
Supports L2/L3 order insertion, partial fills, cancellations, FIFO queue-priority
modifications, explicit ``queue_ahead`` tracking for passive agent quotes,
wash-trade detection, and configurable decision-to-exchange latency delay.
"""

from __future__ import annotations

from collections import deque

from numba import njit
import numpy as np
from numpy.typing import NDArray

from src.types import BookSnapshot, FillEvent, OrderEvent, PendingQuoteCommand, Side


@njit(cache=True)
def _lob_step_kernel(
    bid_prices: NDArray[np.int64],
    bid_qtys: NDArray[np.int64],
    ask_prices: NDArray[np.int64],
    ask_qtys: NDArray[np.int64],
    side: int,
    price_tick: int,
    qty_delta: int,
) -> int:
    """Update pre-allocated SoA depth buffers in O(1) / bounded-level time.

    Args:
        bid_prices: Pre-allocated int64 bid price levels (descending) in ticks.
        bid_qtys: Pre-allocated int64 bid quantities in lots.
        ask_prices: Pre-allocated int64 ask price levels (ascending) in ticks.
        ask_qtys: Pre-allocated int64 ask quantities in lots.
        side: Order side (1 for bid, -1 for ask).
        price_tick: Event price in integer ticks.
        qty_delta: Signed quantity delta in integer lots.

    Returns:
        Updated top-of-book spread in integer ticks (0 if either side empty).
    """
    prices = bid_prices if side == 1 else ask_prices
    qtys = bid_qtys if side == 1 else ask_qtys
    n = prices.shape[0]

    if price_tick > 0 and qty_delta != 0:
        found_idx = -1
        for i in range(n):
            if prices[i] == price_tick:
                found_idx = i
                break
            if prices[i] == 0:
                break

        if found_idx >= 0:
            new_qty = qtys[found_idx] + qty_delta
            if new_qty > 0:
                qtys[found_idx] = new_qty
            else:
                for j in range(found_idx, n - 1):
                    prices[j] = prices[j + 1]
                    qtys[j] = qtys[j + 1]
                    if prices[j] == 0:
                        break
                prices[n - 1] = 0
                qtys[n - 1] = 0
        elif qty_delta > 0:
            insert_idx = n - 1
            for i in range(n):
                p = prices[i]
                if p == 0:
                    insert_idx = i
                    break
                if (side == 1 and price_tick > p) or (side == -1 and price_tick < p):
                    insert_idx = i
                    break
            for j in range(n - 1, insert_idx, -1):
                prices[j] = prices[j - 1]
                qtys[j] = qtys[j - 1]
            prices[insert_idx] = price_tick
            qtys[insert_idx] = qty_delta

    best_bid = bid_prices[0]
    best_ask = ask_prices[0]
    if best_bid <= 0 or best_ask <= 0:
        return 0
    return int(best_ask - best_bid)


class OrderBook:
    """Deterministic int64-tick FIFO Limit Order Book backed by NumPy SoA buffers."""

    def __init__(
        self,
        max_levels: int = 64,
        max_orders: int = 16_384,
        latency_steps: int = 0,
    ) -> None:
        """Initialize SoA price/quantity and FIFO order buffers.

        Args:
            max_levels: Maximum tracked price levels per side (count).
            max_orders: Pre-allocated SoA order slot capacity (count).
            latency_steps: Decision-to-exchange delay in event steps (count >= 0).
        """
        if latency_steps < 0:
            raise ValueError("latency_steps must be non-negative")
        self.max_levels: int = max_levels
        self.max_orders: int = max_orders
        self.latency_steps: int = latency_steps

        # Pre-allocated SoA depth buffers (ticks, lots)
        self.bid_prices: NDArray[np.int64] = np.zeros(max_levels, dtype=np.int64)
        self.bid_qtys: NDArray[np.int64] = np.zeros(max_levels, dtype=np.int64)
        self.ask_prices: NDArray[np.int64] = np.zeros(max_levels, dtype=np.int64)
        self.ask_qtys: NDArray[np.int64] = np.zeros(max_levels, dtype=np.int64)

        # Pre-allocated SoA FIFO order buffers
        self._order_id: NDArray[np.int64] = np.zeros(max_orders, dtype=np.int64)
        self._order_side: NDArray[np.int64] = np.zeros(max_orders, dtype=np.int64)
        self._order_price: NDArray[np.int64] = np.zeros(max_orders, dtype=np.int64)
        self._order_qty: NDArray[np.int64] = np.zeros(max_orders, dtype=np.int64)
        self._order_seq: NDArray[np.int64] = np.zeros(max_orders, dtype=np.int64)
        self._order_is_agent: NDArray[np.int64] = np.zeros(max_orders, dtype=np.int64)
        self._order_prev: NDArray[np.int64] = np.full(max_orders, -1, dtype=np.int64)
        self._order_next: NDArray[np.int64] = np.full(max_orders, -1, dtype=np.int64)
        self._free_slots: NDArray[np.int64] = np.arange(max_orders - 1, -1, -1, dtype=np.int64)
        self._free_top: int = max_orders

        # O(1) lookup tables
        self._id_to_slot: dict[int, int] = {}
        self._level_head: dict[tuple[int, int], int] = {}
        self._level_tail: dict[tuple[int, int], int] = {}

        # Agent quote tracking & latency queue
        self._next_seq: int = 1
        self._next_agent_order_id: int = -1
        self._agent_bid_slot: int = -1
        self._agent_ask_slot: int = -1
        self._agent_bid_queue_ahead: int = 0
        self._agent_ask_queue_ahead: int = 0
        self._pending_quotes: deque[PendingQuoteCommand] = deque()
        self._fills: list[FillEvent] = []

        self.event_step: int = 0
        self.last_timestamp_ns: int = 0
        self.wash_trade_rejects: int = 0

    def _alloc_slot(self) -> int:
        if self._free_top <= 0:
            raise RuntimeError("OrderBook SoA order capacity exhausted")
        self._free_top -= 1
        return int(self._free_slots[self._free_top])

    def _free_slot(self, slot: int) -> None:
        self._order_id[slot] = 0
        self._order_qty[slot] = 0
        self._order_is_agent[slot] = 0
        self._order_prev[slot] = -1
        self._order_next[slot] = -1
        self._free_slots[self._free_top] = slot
        self._free_top += 1

    def _append_to_level(
        self,
        order_id: int,
        side: int,
        price_tick: int,
        qty_lots: int,
        is_agent: bool,
    ) -> int:
        """Append a resting order to the FIFO tail of ``(side, price_tick)``."""
        slot = self._alloc_slot()
        seq = self._next_seq
        self._next_seq += 1

        self._order_id[slot] = order_id
        self._order_side[slot] = side
        self._order_price[slot] = price_tick
        self._order_qty[slot] = qty_lots
        self._order_seq[slot] = seq
        self._order_is_agent[slot] = 1 if is_agent else 0

        key = (side, price_tick)
        tail = self._level_tail.get(key, -1)
        if tail == -1:
            self._level_head[key] = slot
            self._level_tail[key] = slot
            self._order_prev[slot] = -1
            self._order_next[slot] = -1
        else:
            self._order_next[tail] = slot
            self._order_prev[slot] = tail
            self._order_next[slot] = -1
            self._level_tail[key] = slot

        self._id_to_slot[order_id] = slot
        _lob_step_kernel(
            self.bid_prices,
            self.bid_qtys,
            self.ask_prices,
            self.ask_qtys,
            side,
            price_tick,
            qty_lots,
        )
        return slot

    def _unlink_slot(self, slot: int) -> None:
        """Unlink an order slot from its FIFO level and free it."""
        order_id = int(self._order_id[slot])
        side = int(self._order_side[slot])
        price_tick = int(self._order_price[slot])
        qty_lots = int(self._order_qty[slot])
        seq = int(self._order_seq[slot])

        # Update queue_ahead if this order was ahead of an active agent quote
        if self._order_is_agent[slot] == 0:
            if (
                side == 1
                and self._agent_bid_slot >= 0
                and self._order_price[self._agent_bid_slot] == price_tick
                and seq < self._order_seq[self._agent_bid_slot]
            ):
                self._agent_bid_queue_ahead = max(0, self._agent_bid_queue_ahead - qty_lots)
            elif (
                side == -1
                and self._agent_ask_slot >= 0
                and self._order_price[self._agent_ask_slot] == price_tick
                and seq < self._order_seq[self._agent_ask_slot]
            ):
                self._agent_ask_queue_ahead = max(0, self._agent_ask_queue_ahead - qty_lots)
        else:
            if slot == self._agent_bid_slot:
                self._agent_bid_slot = -1
                self._agent_bid_queue_ahead = 0
            elif slot == self._agent_ask_slot:
                self._agent_ask_slot = -1
                self._agent_ask_queue_ahead = 0

        key = (side, price_tick)
        prev_slot = int(self._order_prev[slot])
        next_slot = int(self._order_next[slot])

        if prev_slot >= 0:
            self._order_next[prev_slot] = next_slot
        else:
            if next_slot >= 0:
                self._level_head[key] = next_slot
            else:
                self._level_head.pop(key, None)

        if next_slot >= 0:
            self._order_prev[next_slot] = prev_slot
        else:
            if prev_slot >= 0:
                self._level_tail[key] = prev_slot
            else:
                self._level_tail.pop(key, None)

        self._id_to_slot.pop(order_id, None)
        _lob_step_kernel(
            self.bid_prices,
            self.bid_qtys,
            self.ask_prices,
            self.ask_qtys,
            side,
            price_tick,
            -qty_lots,
        )
        self._free_slot(slot)

    def _reduce_slot_qty(self, slot: int, reduce_lots: int) -> None:
        """Reduce resting slot quantity in-place preserving FIFO priority."""
        if reduce_lots <= 0:
            return
        cur_qty = int(self._order_qty[slot])
        if reduce_lots >= cur_qty:
            self._unlink_slot(slot)
            return

        side = int(self._order_side[slot])
        price_tick = int(self._order_price[slot])
        seq = int(self._order_seq[slot])

        if self._order_is_agent[slot] == 0:
            if (
                side == 1
                and self._agent_bid_slot >= 0
                and self._order_price[self._agent_bid_slot] == price_tick
                and seq < self._order_seq[self._agent_bid_slot]
            ):
                self._agent_bid_queue_ahead = max(0, self._agent_bid_queue_ahead - reduce_lots)
            elif (
                side == -1
                and self._agent_ask_slot >= 0
                and self._order_price[self._agent_ask_slot] == price_tick
                and seq < self._order_seq[self._agent_ask_slot]
            ):
                self._agent_ask_queue_ahead = max(0, self._agent_ask_queue_ahead - reduce_lots)

        self._order_qty[slot] = cur_qty - reduce_lots
        _lob_step_kernel(
            self.bid_prices,
            self.bid_qtys,
            self.ask_prices,
            self.ask_qtys,
            side,
            price_tick,
            -reduce_lots,
        )

    def _match_aggressive(
        self,
        side: int,
        limit_price_tick: int,
        qty_lots: int,
        is_agent: bool,
        timestamp_ns: int,
    ) -> int:
        """Match aggressive quantity FIFO against opposite book side; returns remaining lots."""
        opp_side = -side
        remaining = qty_lots

        while remaining > 0:
            best_opp = int(self.ask_prices[0] if opp_side == -1 else self.bid_prices[0])
            if best_opp <= 0:
                break
            if side == 1 and best_opp > limit_price_tick:
                break
            if side == -1 and best_opp < limit_price_tick:
                break

            head_slot = self._level_head.get((opp_side, best_opp), -1)
            if head_slot < 0:
                break

            if is_agent and self._order_is_agent[head_slot] == 1:
                self.wash_trade_rejects += 1
                break

            resting_qty = int(self._order_qty[head_slot])
            fill_qty = remaining if remaining < resting_qty else resting_qty

            if self._order_is_agent[head_slot] == 1:
                self._fills.append(
                    FillEvent(
                        timestamp_ns=timestamp_ns,
                        order_id=int(self._order_id[head_slot]),
                        side=1 if opp_side == 1 else -1,
                        price_tick=best_opp,
                        qty_lots=fill_qty,
                        is_maker=True,
                    )
                )

            self._reduce_slot_qty(head_slot, fill_qty)
            remaining -= fill_qty

        return remaining

    def _level_total_qty(self, side: int, price_tick: int) -> int:
        """Return current aggregate lots resting at ``(side, price_tick)``."""
        prices = self.bid_prices if side == 1 else self.ask_prices
        qtys = self.bid_qtys if side == 1 else self.ask_qtys
        for i in range(self.max_levels):
            p = int(prices[i])
            if p == price_tick:
                return int(qtys[i])
            if p == 0:
                break
        return 0

    def _apply_agent_quotes_now(self, cmd: PendingQuoteCommand) -> None:
        """Activate a due agent quote replacement with wash-trade & FIFO checks."""
        if cmd.bid_tick > 0 and cmd.ask_tick > 0 and cmd.bid_tick >= cmd.ask_tick:
            self.wash_trade_rejects += 1
            return

        # If replacing both sides, pull any old opposite quote that would cross the new quote
        if (
            cmd.bid_tick > 0
            and cmd.bid_lots > 0
            and self._agent_ask_slot >= 0
            and cmd.bid_tick >= int(self._order_price[self._agent_ask_slot])
        ):
            self._unlink_slot(self._agent_ask_slot)
        if (
            cmd.ask_tick > 0
            and cmd.ask_lots > 0
            and self._agent_bid_slot >= 0
            and cmd.ask_tick <= int(self._order_price[self._agent_bid_slot])
        ):
            self._unlink_slot(self._agent_bid_slot)

        # Update or replace agent bid
        self._update_agent_side(side=1, price_tick=cmd.bid_tick, qty_lots=cmd.bid_lots)
        # Update or replace agent ask
        self._update_agent_side(side=-1, price_tick=cmd.ask_tick, qty_lots=cmd.ask_lots)

    def _update_agent_side(self, side: Side, price_tick: int, qty_lots: int) -> None:
        cur_slot = self._agent_bid_slot if side == 1 else self._agent_ask_slot

        if price_tick <= 0 or qty_lots <= 0:
            if cur_slot >= 0:
                self._unlink_slot(cur_slot)
            return

        if cur_slot >= 0:
            cur_price = int(self._order_price[cur_slot])
            cur_qty = int(self._order_qty[cur_slot])
            if cur_price == price_tick and qty_lots == cur_qty:
                return
            if cur_price == price_tick and qty_lots < cur_qty:
                self._reduce_slot_qty(cur_slot, cur_qty - qty_lots)
                return
            self._unlink_slot(cur_slot)

        # Check crossing against opposite book side (reject crossing agent quotes to stay passive)
        best_opp = int(self.ask_prices[0] if side == 1 else self.bid_prices[0])
        if best_opp > 0 and (
            (side == 1 and price_tick >= best_opp) or (side == -1 and price_tick <= best_opp)
        ):
            # If opposite best is agent's own order, count as wash-trade reject
            opp_head = self._level_head.get((-side, best_opp), -1)
            if opp_head >= 0 and self._order_is_agent[opp_head] == 1:
                self.wash_trade_rejects += 1
            return

        ahead_qty = self._level_total_qty(side, price_tick)
        agent_id = self._next_agent_order_id
        self._next_agent_order_id -= 1
        slot = self._append_to_level(agent_id, side, price_tick, qty_lots, is_agent=True)
        if side == 1:
            self._agent_bid_slot = slot
            self._agent_bid_queue_ahead = ahead_qty
        else:
            self._agent_ask_slot = slot
            self._agent_ask_queue_ahead = ahead_qty

    def submit_agent_quotes(
        self,
        bid_tick: int,
        bid_lots: int,
        ask_tick: int,
        ask_lots: int,
    ) -> None:
        """Submit passive agent quotes subject to ``latency_steps`` delay.

        Args:
            bid_tick: Bid quote price in integer ticks (0 to cancel).
            bid_lots: Bid quote size in integer lots.
            ask_tick: Ask quote price in integer ticks (0 to cancel).
            ask_lots: Ask quote size in integer lots.
        """
        cmd = PendingQuoteCommand(
            deliver_step=self.event_step + self.latency_steps,
            bid_tick=bid_tick,
            bid_lots=bid_lots,
            ask_tick=ask_tick,
            ask_lots=ask_lots,
        )
        if self.latency_steps == 0:
            self._apply_agent_quotes_now(cmd)
        else:
            self._pending_quotes.append(cmd)

    def apply_event(self, event: OrderEvent) -> BookSnapshot:
        """Apply an incoming ``OrderEvent`` and advance the latency clock.

        Args:
            event: Incoming L2/L3 order event in integer ticks, lots, and ns.

        Returns:
            Updated ``BookSnapshot`` in integer ticks, lots, and ns.
        """
        self.event_step += 1
        self.last_timestamp_ns = event.timestamp_ns

        while self._pending_quotes and self._pending_quotes[0].deliver_step <= self.event_step:
            self._apply_agent_quotes_now(self._pending_quotes.popleft())

        if event.event_type == "add":
            rem = self._match_aggressive(
                side=event.side,
                limit_price_tick=event.price_tick,
                qty_lots=event.qty_lots,
                is_agent=False,
                timestamp_ns=event.timestamp_ns,
            )
            if rem > 0:
                self._append_to_level(
                    order_id=event.order_id,
                    side=event.side,
                    price_tick=event.price_tick,
                    qty_lots=rem,
                    is_agent=False,
                )
        elif event.event_type == "cancel":
            slot = self._id_to_slot.get(event.order_id, -1)
            if slot >= 0:
                cur_qty = int(self._order_qty[slot])
                if event.qty_lots <= 0 or event.qty_lots >= cur_qty:
                    self._unlink_slot(slot)
                else:
                    # event.qty_lots represents remaining target qty or cancel delta;
                    # if remaining target qty < cur_qty, reduce by (cur_qty - event.qty_lots)
                    self._reduce_slot_qty(slot, cur_qty - event.qty_lots)
        elif event.event_type == "modify":
            slot = self._id_to_slot.get(event.order_id, -1)
            if slot >= 0:
                cur_price = int(self._order_price[slot])
                cur_qty = int(self._order_qty[slot])
                cur_side = int(self._order_side[slot])
                if event.qty_lots <= 0:
                    self._unlink_slot(slot)
                elif event.price_tick == cur_price and event.qty_lots <= cur_qty:
                    self._reduce_slot_qty(slot, cur_qty - event.qty_lots)
                else:
                    self._unlink_slot(slot)
                    rem = self._match_aggressive(
                        side=cur_side,
                        limit_price_tick=event.price_tick,
                        qty_lots=event.qty_lots,
                        is_agent=False,
                        timestamp_ns=event.timestamp_ns,
                    )
                    if rem > 0:
                        self._append_to_level(
                            order_id=event.order_id,
                            side=cur_side,
                            price_tick=event.price_tick,
                            qty_lots=rem,
                            is_agent=False,
                        )
        elif event.event_type == "trade":
            self._match_aggressive(
                side=event.side,
                limit_price_tick=event.price_tick,
                qty_lots=event.qty_lots,
                is_agent=False,
                timestamp_ns=event.timestamp_ns,
            )

        return self.snapshot()

    def get_queue_ahead(self, side: Side) -> int:
        """Return FIFO ``queue_ahead`` lots ahead of the active agent quote on ``side``."""
        if side == 1:
            return self._agent_bid_queue_ahead if self._agent_bid_slot >= 0 else 0
        return self._agent_ask_queue_ahead if self._agent_ask_slot >= 0 else 0

    def get_agent_resting_lots(self, side: Side) -> int:
        """Return remaining resting quantity in integer lots for agent quote on ``side``."""
        slot = self._agent_bid_slot if side == 1 else self._agent_ask_slot
        return int(self._order_qty[slot]) if slot >= 0 else 0

    def drain_fills(self) -> list[FillEvent]:
        """Return and clear all ``FillEvent``s emitted since the last drain."""
        fills = self._fills
        self._fills = []
        return fills

    def snapshot(self) -> BookSnapshot:
        """Return current top-of-book ``BookSnapshot`` in integer ticks and lots."""
        return BookSnapshot(
            timestamp_ns=self.last_timestamp_ns,
            best_bid_tick=int(self.bid_prices[0]),
            best_ask_tick=int(self.ask_prices[0]),
            best_bid_lots=int(self.bid_qtys[0]),
            best_ask_lots=int(self.ask_qtys[0]),
        )
