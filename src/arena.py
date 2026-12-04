"""Deterministic multi-regime adversarial evaluation and replay arena.

Implements:
- 4 opposing populations: Noise Traders, Momentum Sweepers, Informed Toxic Takers
  (peeking 5 steps ahead of latent fundamental jumps), and a Spooner-Savani
  Adaptive Adversary shifting drift and volatility against agent inventory.
- Two baselines (Naive Symmetric Quoter, Static Avellaneda-Stoikov) alongside the
  adaptive GLFT agent, all strictly routed through ``RiskGate``.
- Out-of-sample replay via ``input_feed`` with zero lookahead bias.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Literal

import numpy as np

from src.calibrator import OnlineCalibrator
from src.glft_agent import GLFTAgent
from src.lob import OrderBook
from src.risk_gate import RiskConfig, RiskGate
from src.signals import SignalEngine
from src.types import (
    CalibratedParams,
    OrderEvent,
    QuotePair,
    RunMetrics,
    SignalState,
    Side,
)

RegimeType = Literal["all", "noise", "momentum", "toxic", "adversarial"]


@dataclass(frozen=True, slots=True)
class ArenaConfig:
    """Configuration for deterministic ``SimulationArena`` execution.

    Attributes:
        seed: Explicit RNG seed for deterministic simulation.
        num_steps: Number of synthetic events when ``input_feed`` is None.
        regime: Market regime ('all', 'noise', 'momentum', 'toxic', 'adversarial').
        input_feed: Optional path to an out-of-sample CSV/JSONL event feed.
        q_max_lots: Hard inventory cap enforced by ``RiskGate``.
        latency_steps: Decision-to-exchange latency in event steps.
    """

    seed: int = 42
    num_steps: int = 100
    regime: RegimeType = "all"
    input_feed: Path | None = None
    q_max_lots: int = 20
    latency_steps: int = 1


@dataclass(frozen=True, slots=True)
class StrategyMetrics:
    """Evaluation metrics for a single market-making strategy."""

    strategy_name: str
    terminal_pnl_ticks: int
    sharpe: float
    max_drawdown_ticks: int
    inventory_variance: float
    markout_5_ticks: float
    markout_20_ticks: float
    invariant_violations: int
    p50_latency_us: float
    p99_latency_us: float
    total_fills: int
    final_inventory_lots: int
    events_processed: int
    elapsed_seconds: float


class NaiveSymmetricQuoter:
    """Baseline 1: Fixed-spread symmetric quoter around mid-price."""

    def __init__(self, half_spread_ticks: float = 1.5, size_lots: int = 2) -> None:
        self.half_spread_ticks: float = half_spread_ticks
        self.size_lots: int = size_lots

    def quote(
        self,
        signal: SignalState,
        params: CalibratedParams,
        inventory_lots: int,
    ) -> QuotePair:
        """Emit symmetric quotes without inventory skew or toxicity adaptation."""
        _ = params
        _ = inventory_lots
        mid = signal.mid_price_ticks
        return QuotePair(
            bid_price_ticks=mid - self.half_spread_ticks,
            ask_price_ticks=mid + self.half_spread_ticks,
            bid_size_lots=self.size_lots,
            ask_size_lots=self.size_lots,
        )


class StaticAvellanedaStoikov:
    """Baseline 2: Static-parameter Avellaneda-Stoikov quoter."""

    def __init__(
        self,
        gamma: float = 0.05,
        sigma: float = 0.8,
        decay_k: float = 1.5,
        horizon_t: float = 1.0,
        size_lots: int = 2,
    ) -> None:
        self.gamma: float = gamma
        self.sigma: float = sigma
        self.decay_k: float = decay_k
        self.horizon_t: float = horizon_t
        self.size_lots: int = size_lots

    def quote(
        self,
        signal: SignalState,
        params: CalibratedParams,
        inventory_lots: int,
    ) -> QuotePair:
        """Emit static Avellaneda-Stoikov quotes with zero online calibration."""
        _ = params
        mid = signal.mid_price_ticks
        var_t = (self.sigma * self.sigma) * self.horizon_t
        reservation = mid - float(inventory_lots) * self.gamma * var_t
        half_spread = 0.5 * self.gamma * var_t + (1.0 / self.gamma) * math.log1p(
            self.gamma / self.decay_k
        )
        return QuotePair(
            bid_price_ticks=reservation - half_spread,
            ask_price_ticks=reservation + half_spread,
            bid_size_lots=self.size_lots,
            ask_size_lots=self.size_lots,
        )


def load_input_feed(path: Path) -> list[OrderEvent]:
    """Load out-of-sample ``OrderEvent`` sequence from CSV or JSONL."""
    events: list[OrderEvent] = []
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                events.append(
                    OrderEvent(
                        timestamp_ns=int(row["timestamp_ns"]),
                        order_id=int(row["order_id"]),
                        side=1 if int(row["side"]) >= 0 else -1,
                        price_tick=int(row["price_tick"]),
                        qty_lots=int(row["qty_lots"]),
                        event_type=row["event_type"],
                    )
                )
    else:
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                events.append(
                    OrderEvent(
                        timestamp_ns=int(row["timestamp_ns"]),
                        order_id=int(row["order_id"]),
                        side=1 if int(row["side"]) >= 0 else -1,
                        price_tick=int(row["price_tick"]),
                        qty_lots=int(row["qty_lots"]),
                        event_type=row["event_type"],  # type: ignore[arg-type]
                    )
                )
    return events


class SimulationArena:
    """Deterministic causal event-loop orchestrating LOB, signals, strategies, and RiskGate."""

    def __init__(self, config: ArenaConfig) -> None:
        """Initialize arena components with explicit RNG seed."""
        self.config: ArenaConfig = config
        self.rng: np.random.Generator = np.random.default_rng(config.seed)

    def _generate_regime_events(
        self,
        num_steps: int,
        regime: RegimeType,
        agent_inventory_trace: list[int] | None = None,
    ) -> list[tuple[OrderEvent, float, Side | None]]:
        """Generate deterministic synthetic flow for the requested regime."""
        rng = np.random.default_rng(self.config.seed)
        # Pre-generate latent fundamental path (used ONLY by Informed Toxic Takers
        # peeking 5 steps ahead; never exposed to the agent).
        latent = np.empty(num_steps + 10, dtype=np.int64)
        latent[0] = 10_000
        for i in range(1, num_steps + 10):
            jump = int(rng.choice([-2, -1, 0, 0, 0, 1, 2]))
            if regime in ("toxic", "all") and i % 40 == 0:
                jump += int(rng.choice([-5, 5]))
            latent[i] = max(500, int(latent[i - 1]) + jump)

        flow: list[tuple[OrderEvent, float, Side | None]] = []
        # Initial two-sided liquidity
        flow.append((OrderEvent(1_000_000, 1, 1, 9_999, 10, "add"), 0.0, None))
        flow.append((OrderEvent(2_000_000, 2, -1, 10_001, 10, "add"), 0.0, None))

        oid = 3
        prev_drift = 0
        gen_steps = max(0, num_steps - 2)
        for step in range(gen_steps):
            ts_ns = (step + 3) * 1_000_000
            f_now = int(latent[step])
            sub_regime = regime
            if regime == "all":
                block = (step // max(1, num_steps // 4)) % 4
                sub_regime = ("noise", "momentum", "toxic", "adversarial")[block]  # type: ignore[assignment]

            # Spooner-Savani Adaptive Adversary shifts drift & vol against inventory sign
            adv_shift = 0
            vol_mult = 1
            if sub_regime == "adversarial" and agent_inventory_trace:
                q_last = agent_inventory_trace[-1]
                if q_last != 0:
                    adv_shift = -2 if q_last > 0 else 2
                    vol_mult = 2

            f_eff = max(500, f_now + adv_shift)

            if sub_regime == "toxic":
                # Informed Toxic Taker peeks 5 steps ahead of latent fundamental jump
                future_jump = int(latent[step + 5]) - f_now
                if abs(future_jump) >= 2:
                    side: Side = 1 if future_jump > 0 else -1
                    price = f_eff + (15 if side == 1 else -15)
                    qty = int(rng.integers(2, 6))
                    flow.append((OrderEvent(ts_ns, oid, side, price, qty, "add"), float(qty), side))
                    oid += 1
                    continue

            if sub_regime == "momentum":
                step_drift = int(latent[step]) - int(latent[max(0, step - 1)])
                mom_dir = step_drift if step_drift != 0 else prev_drift
                prev_drift = mom_dir
                if mom_dir != 0 and rng.random() < 0.45:
                    side = 1 if mom_dir > 0 else -1
                    price = f_eff + (12 if side == 1 else -12)
                    qty = int(rng.integers(2, 5))
                    flow.append((OrderEvent(ts_ns, oid, side, price, qty, "add"), float(qty), side))
                    oid += 1
                    continue

            # Noise Traders + passive replenishment
            side = 1 if rng.random() < 0.5 else -1
            is_market = rng.random() < 0.30
            if is_market:
                price = f_eff + (10 * vol_mult if side == 1 else -10 * vol_mult)
                qty = int(rng.integers(1, 4 * vol_mult))
                flow.append((OrderEvent(ts_ns, oid, side, price, qty, "add"), float(qty), side))
            else:
                offset = int(rng.integers(1, 4 * vol_mult))
                price = f_eff - offset if side == 1 else f_eff + offset
                qty = int(rng.integers(1, 6))
                flow.append((OrderEvent(ts_ns, oid, side, price, qty, "add"), 0.0, None))
            oid += 1

        return flow

    def _run_strategy(
        self,
        strategy_name: str,
        quoter: NaiveSymmetricQuoter | StaticAvellanedaStoikov | GLFTAgent,
        feed: list[tuple[OrderEvent, float, Side | None]] | None = None,
    ) -> StrategyMetrics:
        """Run a single strategy deterministically through LOB + Signals + RiskGate."""
        t0 = time.perf_counter()
        book = OrderBook(
            max_levels=64,
            max_orders=max(16_384, self.config.num_steps * 2 + 128),
            latency_steps=self.config.latency_steps,
        )
        signals = SignalEngine()
        calibrator = OnlineCalibrator()
        risk_gate = RiskGate(
            RiskConfig(
                q_max_lots=self.config.q_max_lots,
                max_drawdown_ticks=50_000,
                hysteresis_ticks=1,
            )
        )

        if feed is None:
            feed = self._generate_regime_events(self.config.num_steps, self.config.regime)

        inventory_lots = 0
        cash_ticks = 0
        peak_equity = 0
        max_drawdown = 0
        total_fills = 0
        invariant_violations = 0
        prev_ts = 0

        equity_series: list[int] = []
        inv_series: list[int] = []
        quote_latencies_ns: list[int] = []
        last_sig: SignalState | None = None

        empty_mids = np.empty(0, dtype=np.float64)
        static_depths = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        static_rates = np.array([3.0, 1.5, 0.7], dtype=np.float64)

        for event, trade_qty, trade_side in feed:
            snap = book.apply_event(event)
            fills = book.drain_fills()
            for fill in fills:
                total_fills += 1
                if fill.side == 1:
                    inventory_lots += fill.qty_lots
                    cash_ticks -= fill.price_tick * fill.qty_lots
                else:
                    inventory_lots -= fill.qty_lots
                    cash_ticks += fill.price_tick * fill.qty_lots

            trades = ((trade_qty, trade_side),) if trade_qty > 0.0 else ()
            sig = signals.update(snap, trades=trades, fills=fills)
            last_sig = sig

            dt_s = (
                max(1e-6, float(event.timestamp_ns - prev_ts) * 1e-9)
                if prev_ts > 0
                else 0.001
            )
            prev_ts = event.timestamp_ns

            ref_mid = sig.mid_price_ticks if sig.mid_price_ticks > 0.0 else 10_000.0
            calibrator.observe_mid(ref_mid, dt_seconds=dt_s)
            params = calibrator.update(
                mid_prices_ticks=empty_mids,
                depth_distances_ticks=static_depths,
                fill_rates_per_s=static_rates,
                dt_seconds=dt_s,
            )

            equity = cash_ticks + inventory_lots * int(round(ref_mid))
            if equity > peak_equity:
                peak_equity = equity
            drawdown = max(0, peak_equity - equity)
            if drawdown > max_drawdown:
                max_drawdown = drawdown

            qt0 = time.perf_counter_ns()
            raw_quotes = quoter.quote(sig, params, inventory_lots=inventory_lots)
            decision = risk_gate.check(
                quotes=raw_quotes,
                inventory_lots=inventory_lots,
                drawdown_ticks=drawdown,
                timestamp_ns=event.timestamp_ns,
            )
            qt1 = time.perf_counter_ns()
            quote_latencies_ns.append(qt1 - qt0)

            if abs(inventory_lots) > self.config.q_max_lots:
                invariant_violations += 1
            if decision.approved and decision.bid_lots > 0 and decision.ask_lots > 0:
                if decision.bid_tick >= decision.ask_tick:
                    invariant_violations += 1
            if book.wash_trade_rejects > 0:
                invariant_violations += 1

            if decision.approved:
                book.submit_agent_quotes(
                    bid_tick=decision.bid_tick,
                    bid_lots=decision.bid_lots,
                    ask_tick=decision.ask_tick,
                    ask_lots=decision.ask_lots,
                )
            elif decision.reason == "kill_switch":
                book.submit_agent_quotes(bid_tick=0, bid_lots=0, ask_tick=0, ask_lots=0)

            equity_series.append(equity)
            inv_series.append(inventory_lots)

        elapsed = time.perf_counter() - t0
        eq_arr = np.asarray(equity_series, dtype=np.float64)
        rets = np.diff(eq_arr) if eq_arr.size >= 2 else np.zeros(1, dtype=np.float64)
        std_ret = float(np.std(rets))
        sharpe = (float(np.mean(rets)) / std_ret) * math.sqrt(float(len(rets))) if std_ret > 1e-12 else 0.0
        inv_var = float(np.var(np.asarray(inv_series, dtype=np.float64))) if inv_series else 0.0

        lat_us = np.asarray(quote_latencies_ns, dtype=np.float64) / 1000.0
        p50_us = float(np.percentile(lat_us, 50)) if lat_us.size > 0 else 0.0
        p99_us = float(np.percentile(lat_us, 99)) if lat_us.size > 0 else 0.0

        mk5 = (
            0.5 * (last_sig.markout_bid_5 + last_sig.markout_ask_5)
            if last_sig is not None
            else 0.0
        )
        mk20 = (
            0.5 * (last_sig.markout_bid_20 + last_sig.markout_ask_20)
            if last_sig is not None
            else 0.0
        )

        return StrategyMetrics(
            strategy_name=strategy_name,
            terminal_pnl_ticks=equity_series[-1] if equity_series else 0,
            sharpe=sharpe,
            max_drawdown_ticks=max_drawdown,
            inventory_variance=inv_var,
            markout_5_ticks=mk5,
            markout_20_ticks=mk20,
            invariant_violations=invariant_violations,
            p50_latency_us=p50_us,
            p99_latency_us=p99_us,
            total_fills=total_fills,
            final_inventory_lots=inventory_lots,
            events_processed=len(feed),
            elapsed_seconds=elapsed,
        )

    def evaluate_all(self) -> list[StrategyMetrics]:
        """Evaluate Naive Symmetric, Static Avellaneda-Stoikov, and Adaptive GLFT."""
        if self.config.input_feed is not None:
            raw_events = load_input_feed(self.config.input_feed)
            feed: list[tuple[OrderEvent, float, Side | None]] = [
                (ev, float(ev.qty_lots) if ev.event_type == "trade" else 0.0, ev.side if ev.event_type == "trade" else None)
                for ev in raw_events
            ]
        else:
            feed = self._generate_regime_events(self.config.num_steps, self.config.regime)

        return [
            self._run_strategy("NaiveSymmetric", NaiveSymmetricQuoter(), feed=feed),
            self._run_strategy("StaticAS", StaticAvellanedaStoikov(), feed=feed),
            self._run_strategy("AdaptiveGLFT", GLFTAgent(), feed=feed),
        ]

    def run(self) -> RunMetrics:
        """Execute deterministic simulation for AdaptiveGLFT and return ``RunMetrics``."""
        if self.config.input_feed is not None:
            raw_events = load_input_feed(self.config.input_feed)
            feed: list[tuple[OrderEvent, float, Side | None]] | None = [
                (ev, float(ev.qty_lots) if ev.event_type == "trade" else 0.0, ev.side if ev.event_type == "trade" else None)
                for ev in raw_events
            ]
        else:
            feed = None

        m = self._run_strategy("AdaptiveGLFT", GLFTAgent(), feed=feed)
        return RunMetrics(
            seed=self.config.seed,
            events_processed=m.events_processed,
            total_fills=m.total_fills,
            final_inventory_lots=m.final_inventory_lots,
            realized_pnl_ticks=m.terminal_pnl_ticks,
            max_drawdown_ticks=m.max_drawdown_ticks,
            elapsed_seconds=m.elapsed_seconds,
        )
