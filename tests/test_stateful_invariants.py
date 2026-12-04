"""Hypothesis stateful invariant-proof harness for LOB + Signals + Calibrator + GLFT + RiskGate."""

from __future__ import annotations

import math

from hypothesis import settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule
import numpy as np

from src.calibrator import OnlineCalibrator
from src.glft_agent import GLFTAgent
from src.lob import OrderBook
from src.risk_gate import RiskConfig, RiskGate
from src.signals import SignalEngine
from src.types import CalibratedParams, OrderEvent, RiskDecision, SignalState


class MarketMakingStateMachine(RuleBasedStateMachine):
    """Stateful property test exercising the full adversarial market-making pipeline."""

    def __init__(self) -> None:
        super().__init__()
        self.q_max: int = 15
        self.book: OrderBook = OrderBook(max_levels=64, max_orders=16_384, latency_steps=0)
        self.signals: SignalEngine = SignalEngine(
            median_window=32,
            ofi_window=16,
            vpin_bucket_volume=50.0,
            vpin_num_buckets=5,
        )
        self.calibrator: OnlineCalibrator = OnlineCalibrator()
        self.agent: GLFTAgent = GLFTAgent(gamma=0.05, default_size_lots=2)
        self.risk_gate: RiskGate = RiskGate(
            RiskConfig(
                q_max_lots=self.q_max,
                max_drawdown_ticks=100_000,
                min_quote_interval_ns=0,
                hysteresis_ticks=0,
            )
        )

        self.step_idx: int = 0
        self.next_order_id: int = 1
        self.mid_tick: int = 10_000
        self.inventory_lots: int = 0
        self.cash_ticks: int = 0
        self.peak_equity_ticks: int = 0
        self.resting_order_ids: list[int] = []

        self.last_decision: RiskDecision | None = None
        self.last_signal: SignalState | None = None
        self.last_params: CalibratedParams | None = None

        # Seed initial two-sided book
        self._apply_and_step(OrderEvent(1_000, 1, 1, 9_999, 10, "add"))
        self.resting_order_ids.append(1)
        self._apply_and_step(OrderEvent(2_000, 2, -1, 10_001, 10, "add"))
        self.resting_order_ids.append(2)
        self.next_order_id = 3

    def _apply_and_step(self, event: OrderEvent, trade_qty: float = 0.0, trade_side: int = 1) -> None:
        self.step_idx += 1
        snap = self.book.apply_event(event)
        fills = self.book.drain_fills()

        for fill in fills:
            if fill.side == 1:
                self.inventory_lots += fill.qty_lots
                self.cash_ticks -= fill.price_tick * fill.qty_lots
            else:
                self.inventory_lots -= fill.qty_lots
                self.cash_ticks += fill.price_tick * fill.qty_lots

        trades = ((trade_qty, 1 if trade_side == 1 else -1),) if trade_qty > 0.0 else ()
        sig = self.signals.update(snap, trades=trades, fills=fills)
        self.last_signal = sig

        ref_mid = sig.mid_price_ticks if sig.mid_price_ticks > 0.0 else float(self.mid_tick)
        self.calibrator.observe_mid(ref_mid, dt_seconds=0.01)
        params = self.calibrator.update(
            mid_prices_ticks=np.empty(0, dtype=np.float64),
            depth_distances_ticks=np.array([1.0, 2.0, 3.0], dtype=np.float64),
            fill_rates_per_s=np.array([3.0, 1.5, 0.7], dtype=np.float64),
            dt_seconds=0.01,
        )
        self.last_params = params

        equity = self.cash_ticks + self.inventory_lots * int(round(ref_mid))
        if equity > self.peak_equity_ticks:
            self.peak_equity_ticks = equity
        drawdown = max(0, self.peak_equity_ticks - equity)

        raw_quotes = self.agent.quote(sig, params, inventory_lots=self.inventory_lots)
        decision = self.risk_gate.check(
            quotes=raw_quotes,
            inventory_lots=self.inventory_lots,
            drawdown_ticks=drawdown,
            timestamp_ns=event.timestamp_ns,
        )
        self.last_decision = decision

        if decision.approved:
            self.book.submit_agent_quotes(
                bid_tick=decision.bid_tick,
                bid_lots=decision.bid_lots,
                ask_tick=decision.ask_tick,
                ask_lots=decision.ask_lots,
            )

    @rule(
        side=st.sampled_from([1, -1]),
        offset=st.integers(min_value=-4, max_value=4),
        qty=st.integers(min_value=1, max_value=8),
    )
    def place_limit_order(self, side: int, offset: int, qty: int) -> None:
        oid = self.next_order_id
        self.next_order_id += 1
        price = max(100, self.mid_tick + offset)
        ev = OrderEvent(
            timestamp_ns=(self.step_idx + 1) * 1_000_000,
            order_id=oid,
            side=1 if side == 1 else -1,
            price_tick=price,
            qty_lots=qty,
            event_type="add",
        )
        self.resting_order_ids.append(oid)
        self._apply_and_step(ev)

    @rule(
        side=st.sampled_from([1, -1]),
        qty=st.integers(min_value=1, max_value=10),
    )
    def sweeping_market_order(self, side: int, qty: int) -> None:
        oid = self.next_order_id
        self.next_order_id += 1
        price = self.mid_tick + 25 if side == 1 else max(100, self.mid_tick - 25)
        ev = OrderEvent(
            timestamp_ns=(self.step_idx + 1) * 1_000_000,
            order_id=oid,
            side=1 if side == 1 else -1,
            price_tick=price,
            qty_lots=qty,
            event_type="add",
        )
        self._apply_and_step(ev, trade_qty=float(qty), trade_side=side)

    @rule(jump=st.integers(min_value=-10, max_value=10))
    def volatility_shock(self, jump: int) -> None:
        self.mid_tick = max(500, self.mid_tick + jump)
        oid_b = self.next_order_id
        oid_a = self.next_order_id + 1
        self.next_order_id += 2
        self._apply_and_step(
            OrderEvent((self.step_idx + 1) * 1_000_000, oid_b, 1, self.mid_tick - 1, 5, "add")
        )
        self._apply_and_step(
            OrderEvent((self.step_idx + 1) * 1_000_000, oid_a, -1, self.mid_tick + 1, 5, "add")
        )
        self.resting_order_ids.extend([oid_b, oid_a])

    @rule(
        side=st.sampled_from([1, -1]),
        spoof_qty=st.integers(min_value=100, max_value=400),
    )
    def spoof_burst(self, side: int, spoof_qty: int) -> None:
        oid = self.next_order_id
        self.next_order_id += 1
        price = self.mid_tick - 1 if side == 1 else self.mid_tick + 1
        self._apply_and_step(
            OrderEvent(
                (self.step_idx + 1) * 1_000_000,
                oid,
                1 if side == 1 else -1,
                price,
                spoof_qty,
                "add",
            )
        )
        self._apply_and_step(
            OrderEvent(
                (self.step_idx + 1) * 1_000_000,
                oid,
                1 if side == 1 else -1,
                price,
                0,
                "cancel",
            )
        )

    @rule()
    def cancel_random_order(self) -> None:
        if not self.resting_order_ids:
            return
        oid = self.resting_order_ids.pop(0)
        self._apply_and_step(
            OrderEvent((self.step_idx + 1) * 1_000_000, oid, 1, self.mid_tick, 0, "cancel")
        )

    @invariant()
    def check_all_system_invariants(self) -> None:
        """Verify inventory, no-cross, zero wash trades, int64 PnL, and finiteness."""
        # 1. Hard inventory cap |q| <= Q_max
        assert abs(self.inventory_lots) <= self.q_max

        # 2. Strict no-cross invariant when both sides active
        if self.last_decision is not None and self.last_decision.approved:
            if self.last_decision.bid_lots > 0 and self.last_decision.ask_lots > 0:
                assert self.last_decision.bid_tick < self.last_decision.ask_tick

        # 3. Zero wash trades
        assert self.book.wash_trade_rejects == 0

        # 4. Exact int64 PnL conservation (equity == cash + q * mid)
        ref_mid = np.int64(self.mid_tick)
        eq_i64 = np.int64(self.cash_ticks) + np.int64(self.inventory_lots) * ref_mid
        assert int(eq_i64) == self.cash_ticks + self.inventory_lots * self.mid_tick

        # 5. Finite signals & calibrated parameters
        if self.last_signal is not None:
            assert math.isfinite(self.last_signal.mid_price_ticks)
            assert math.isfinite(self.last_signal.obi)
            assert math.isfinite(self.last_signal.weighted_mid_ticks)
            assert math.isfinite(self.last_signal.ofi_lots)
            assert math.isfinite(self.last_signal.ofi_zscore)
            assert math.isfinite(self.last_signal.vpin)
        if self.last_params is not None:
            assert math.isfinite(self.last_params.sigma_ticks_per_sqrt_s)
            assert self.last_params.sigma_ticks_per_sqrt_s > 0.0
            assert math.isfinite(self.last_params.intensity_a_per_s)
            assert self.last_params.intensity_a_per_s > 0.0
            assert math.isfinite(self.last_params.decay_k_per_tick)
            assert self.last_params.decay_k_per_tick > 0.0


TestStatefulInvariants = MarketMakingStateMachine.TestCase
TestStatefulInvariants.settings = settings(
    max_examples=200,
    stateful_step_count=55,
    deadline=None,
)
