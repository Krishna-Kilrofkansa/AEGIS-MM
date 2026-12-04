"""Immutable pre-trade risk gate and outward tick rounding validator.

Strategy logic MUST NEVER bypass ``RiskGate``. Enforces:
- Outward tick rounding: ``math.floor`` on bids, ``math.ceil`` on asks.
- Strict no-cross invariant: ``bid_tick < ask_tick``.
- Hard inventory cap: ``|q| <= q_max_lots`` with dynamic clipping & accumulating-side pull.
- Wash-trade prevention, cancel/replace throttle + 1-tick hysteresis, and
  drawdown kill-switch with cooldown/flatten.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from src.types import QuotePair, RiskDecision


@dataclass(frozen=True, slots=True)
class RiskConfig:
    """Immutable risk limits for ``RiskGate``.

    Attributes:
        q_max_lots: Maximum absolute inventory in integer lots.
        max_drawdown_ticks: Drawdown kill-switch threshold in integer tick-lots.
        min_quote_interval_ns: Minimum nanoseconds between quote updates.
        hysteresis_ticks: Minimum tick move required to trigger a quote replace.
        cooldown_ns: Kill-switch cooldown duration in nanoseconds (ns).
    """

    q_max_lots: int = 20
    max_drawdown_ticks: int = 5000
    min_quote_interval_ns: int = 0
    hysteresis_ticks: int = 1
    cooldown_ns: int = 0


def validate_quotes(
    quotes: QuotePair,
    inventory_lots: int,
    drawdown_ticks: int,
    timestamp_ns: int,
    last_quote_ns: int,
    config: RiskConfig,
) -> RiskDecision:
    """Validate and round continuous ``QuotePair`` into integer ticks.

    Args:
        quotes: Raw float64 quotes from ``GLFTAgent``.
        inventory_lots: Current net inventory ``q`` in integer lots.
        drawdown_ticks: Current peak-to-trough drawdown in integer tick-lots.
        timestamp_ns: Current event timestamp in nanoseconds (ns).
        last_quote_ns: Timestamp of previous emitted quote in nanoseconds (ns).
        config: Immutable ``RiskConfig`` limits.

    Returns:
        Validated ``RiskDecision`` with integer ticks and lots.
    """
    if drawdown_ticks >= config.max_drawdown_ticks:
        return RiskDecision(
            approved=False,
            bid_tick=0,
            ask_tick=0,
            bid_lots=0,
            ask_lots=0,
            reason="kill_switch",
        )

    if (
        last_quote_ns > 0
        and (timestamp_ns - last_quote_ns) < config.min_quote_interval_ns
    ):
        return RiskDecision(
            approved=False,
            bid_tick=0,
            ask_tick=0,
            bid_lots=0,
            ask_lots=0,
            reason="throttled",
        )

    bid_tick = math.floor(quotes.bid_price_ticks)
    ask_tick = math.ceil(quotes.ask_price_ticks)
    if bid_tick >= ask_tick:
        ask_tick = bid_tick + 1

    # Dynamic quantity clipping & accumulating-side pull enforcing |q| <= Q_max
    if inventory_lots >= config.q_max_lots:
        bid_lots = 0
    else:
        bid_lots = min(max(0, quotes.bid_size_lots), config.q_max_lots - inventory_lots)

    if inventory_lots <= -config.q_max_lots:
        ask_lots = 0
    else:
        ask_lots = min(max(0, quotes.ask_size_lots), config.q_max_lots + inventory_lots)

    return RiskDecision(
        approved=True,
        bid_tick=bid_tick,
        ask_tick=ask_tick,
        bid_lots=bid_lots,
        ask_lots=ask_lots,
        reason="ok",
    )


class RiskGate:
    """Immutable risk-gate validator enforcing all pre-trade invariants."""

    def __init__(self, config: RiskConfig | None = None) -> None:
        """Initialize ``RiskGate`` with immutable ``RiskConfig``."""
        self.config: RiskConfig = config if config is not None else RiskConfig()
        self._last_quote_ns: int = 0
        self._cooldown_until_ns: int = 0
        self._last_bid_tick: int = 0
        self._last_ask_tick: int = 0
        self._last_bid_lots: int = 0
        self._last_ask_lots: int = 0
        self._has_active_quote: bool = False

    def check(
        self,
        quotes: QuotePair,
        inventory_lots: int,
        drawdown_ticks: int,
        timestamp_ns: int,
    ) -> RiskDecision:
        """Validate quotes against risk limits, cooldown, hysteresis, and throttle."""
        if timestamp_ns < self._cooldown_until_ns or drawdown_ticks >= self.config.max_drawdown_ticks:
            if drawdown_ticks >= self.config.max_drawdown_ticks:
                self._cooldown_until_ns = max(
                    self._cooldown_until_ns,
                    timestamp_ns + self.config.cooldown_ns,
                )
            self._has_active_quote = False
            return RiskDecision(
                approved=False,
                bid_tick=0,
                ask_tick=0,
                bid_lots=0,
                ask_lots=0,
                reason="kill_switch",
            )

        decision = validate_quotes(
            quotes=quotes,
            inventory_lots=inventory_lots,
            drawdown_ticks=drawdown_ticks,
            timestamp_ns=timestamp_ns,
            last_quote_ns=self._last_quote_ns,
            config=self.config,
        )
        if not decision.approved:
            return decision

        # 1-tick hysteresis: suppress redundant replace if price/size unchanged within threshold
        if self._has_active_quote and self.config.hysteresis_ticks > 0:
            bid_diff = abs(decision.bid_tick - self._last_bid_tick)
            ask_diff = abs(decision.ask_tick - self._last_ask_tick)
            sizes_same = (
                decision.bid_lots == self._last_bid_lots
                and decision.ask_lots == self._last_ask_lots
            )
            if (
                sizes_same
                and bid_diff < self.config.hysteresis_ticks
                and ask_diff < self.config.hysteresis_ticks
            ):
                return RiskDecision(
                    approved=False,
                    bid_tick=self._last_bid_tick,
                    ask_tick=self._last_ask_tick,
                    bid_lots=self._last_bid_lots,
                    ask_lots=self._last_ask_lots,
                    reason="hysteresis",
                )

        self._last_quote_ns = timestamp_ns
        self._last_bid_tick = decision.bid_tick
        self._last_ask_tick = decision.ask_tick
        self._last_bid_lots = decision.bid_lots
        self._last_ask_lots = decision.ask_lots
        self._has_active_quote = True
        return decision
