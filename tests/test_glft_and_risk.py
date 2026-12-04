"""TDD tests for Layer 2 (calibrator, GLFT) and Layer 3 (risk_gate)."""

from __future__ import annotations

import math

from hypothesis import given, strategies as st
import numpy as np

from src.calibrator import OnlineCalibrator
from src.glft_agent import GLFTAgent, compute_glft_coefficients, stable_glft_power_term
from src.risk_gate import RiskConfig, RiskGate, validate_quotes
from src.types import CalibratedParams, QuotePair, SignalState


def test_glft_extreme_log_space_accuracy_and_ablation() -> None:
    """(a) Extreme k=10.0, xi=1e-12 matches math.e and simplified xi->0 mode."""
    k = 10.0
    xi = 1e-12
    gamma = 0.05
    sigma = 1.2
    intensity_a = 2.0

    power_val = stable_glft_power_term(xi / k)
    assert power_val == math.e

    c1_full, c2_full = compute_glft_coefficients(
        sigma=sigma,
        intensity_a=intensity_a,
        decay_k=k,
        gamma=gamma,
        xi=xi,
        simplified=False,
    )
    c1_simp, c2_simp = compute_glft_coefficients(
        sigma=sigma,
        intensity_a=intensity_a,
        decay_k=k,
        gamma=gamma,
        xi=xi,
        simplified=True,
    )
    assert math.isfinite(c1_full) and math.isfinite(c2_full)
    assert math.isclose(c1_full, c1_simp, rel_tol=1e-9, abs_tol=1e-12)
    assert math.isclose(c2_full, c2_simp, rel_tol=1e-9, abs_tol=1e-12)


def test_locked_quote_trap_outward_rounding() -> None:
    """(b) fair=10000.1, half_spread=0.25 -> bid=9999, ask=10001."""
    fair = 10_000.1
    half_spread = 0.25
    quotes = QuotePair(
        bid_price_ticks=fair - half_spread,  # 9999.85
        ask_price_ticks=fair + half_spread,  # 10000.35
        bid_size_lots=5,
        ask_size_lots=5,
    )
    decision = validate_quotes(
        quotes=quotes,
        inventory_lots=0,
        drawdown_ticks=0,
        timestamp_ns=1_000_000,
        last_quote_ns=0,
        config=RiskConfig(q_max_lots=20),
    )
    assert decision.approved is True
    assert decision.bid_tick == 9_999
    assert decision.ask_tick == 10_001
    assert decision.bid_tick < decision.ask_tick


def test_calibrator_sweeping_trades_inverted_slope_and_guards() -> None:
    """(c) Inverted OLS slope (k <= 0), sparse bins (< 3), and flat mid-price guards."""
    cal = OnlineCalibrator(
        prior_sigma=0.5,
        prior_a=1.0,
        prior_k=1.5,
        sigma_min=0.05,
        k_min=0.1,
        k_max=20.0,
        a_min=0.05,
        a_max=100.0,
        ewma_alpha=0.25,
    )

    # Flat mid-prices -> sigma floored at >= sigma_min
    flat_mids = np.array([10_000.0, 10_000.0, 10_000.0], dtype=np.float64)
    # Sweeping trades: deeper delta has HIGHER fill rate -> raw OLS slope k <= 0
    depths = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    inverted_rates = np.array([0.5, 1.0, 2.0, 5.0], dtype=np.float64)

    params = cal.update(flat_mids, depths, inverted_rates, dt_seconds=0.1)
    assert math.isfinite(params.sigma_ticks_per_sqrt_s)
    assert params.sigma_ticks_per_sqrt_s >= 0.05
    assert math.isfinite(params.decay_k_per_tick)
    assert 0.1 <= params.decay_k_per_tick <= 20.0
    assert 0.05 <= params.intensity_a_per_s <= 100.0

    # Sparse depth bins (< 3 bins) -> shrinks cleanly toward prior without crashing
    sparse_params = cal.update(
        flat_mids,
        np.array([1.0, 2.0], dtype=np.float64),
        np.array([2.0, 1.0], dtype=np.float64),
        dt_seconds=0.1,
    )
    assert 0.1 <= sparse_params.decay_k_per_tick <= 20.0


def test_risk_gate_rapid_partial_fills_inventory_cap_hysteresis_and_kill_switch() -> None:
    """(d) Dynamic clipping, accumulating-side pull, 1-tick hysteresis, and kill-switch."""
    cfg = RiskConfig(
        q_max_lots=10,
        max_drawdown_ticks=500,
        min_quote_interval_ns=1_000,
        hysteresis_ticks=1,
        cooldown_ns=5_000,
    )
    gate = RiskGate(cfg)
    raw = QuotePair(bid_price_ticks=9_999.8, ask_price_ticks=10_001.2, bid_size_lots=5, ask_size_lots=5)

    # Rapid partial fills pushing inventory to q = 8 -> bid clipped to 2, ask stays 5
    d1 = gate.check(raw, inventory_lots=8, drawdown_ticks=0, timestamp_ns=10_000)
    assert d1.approved is True
    assert d1.bid_lots == 2
    assert d1.ask_lots == 5

    # Inventory hits Q_max = 10 -> accumulating bid pulled (0), ask remains 5
    d2 = gate.check(raw, inventory_lots=10, drawdown_ticks=0, timestamp_ns=20_000)
    assert d2.approved is True
    assert d2.bid_lots == 0
    assert d2.ask_lots == 5

    # Inventory hits -Q_max = -10 -> accumulating ask pulled (0), bid remains 5
    d3 = gate.check(raw, inventory_lots=-10, drawdown_ticks=0, timestamp_ns=30_000)
    assert d3.approved is True
    assert d3.bid_lots == 5
    assert d3.ask_lots == 0

    # 1-tick hysteresis: identical rounded ticks/sizes suppress redundant replace
    d4 = gate.check(raw, inventory_lots=-10, drawdown_ticks=0, timestamp_ns=40_000)
    assert d4.approved is False
    assert d4.reason == "hysteresis"

    # Moved quote after interval is approved, then immediate follow-up is throttled
    moved = QuotePair(bid_price_ticks=9_998.8, ask_price_ticks=10_002.2, bid_size_lots=5, ask_size_lots=5)
    d5_ok = gate.check(moved, inventory_lots=0, drawdown_ticks=0, timestamp_ns=41_000)
    assert d5_ok.approved is True
    moved2 = QuotePair(bid_price_ticks=9_997.8, ask_price_ticks=10_003.2, bid_size_lots=5, ask_size_lots=5)
    d5 = gate.check(moved2, inventory_lots=0, drawdown_ticks=0, timestamp_ns=41_500)
    assert d5.approved is False
    assert d5.reason == "throttled"

    # Drawdown kill-switch latches cooldown
    d6 = gate.check(moved, inventory_lots=3, drawdown_ticks=500, timestamp_ns=50_000)
    assert d6.approved is False
    assert d6.reason == "kill_switch"
    assert d6.bid_lots == 0 and d6.ask_lots == 0

    # Still in cooldown at 52_000 (< 55_000) even if drawdown recovers
    d7 = gate.check(moved, inventory_lots=3, drawdown_ticks=0, timestamp_ns=52_000)
    assert d7.approved is False
    assert d7.reason == "kill_switch"


def test_glft_asymmetric_toxic_widening() -> None:
    """Toxic bid markout + high VPIN widens bid side more than ask side."""
    agent = GLFTAgent(gamma=0.05, default_size_lots=2, vpin_gamma_scale=2.0, markout_widen_scale=0.5)
    params = CalibratedParams(sigma_ticks_per_sqrt_s=1.0, intensity_a_per_s=2.0, decay_k_per_tick=1.5)
    signal = SignalState(
        timestamp_ns=1_000,
        mid_price_ticks=10_000.0,
        obi=0.0,
        weighted_mid_ticks=10_000.0,
        ofi_lots=0.0,
        vpin=0.8,
        markout_ticks=-2.0,
        vpin_ready=True,
        markout_bid_5=-2.0,
        markout_bid_20=-1.5,
        markout_ask_5=0.5,
        markout_ask_20=0.5,
    )
    q = agent.quote(signal, params, inventory_lots=0)
    bid_dist = 10_000.0 - q.bid_price_ticks
    ask_dist = q.ask_price_ticks - 10_000.0
    assert bid_dist > ask_dist


@given(
    q=st.integers(min_value=-30, max_value=30),
    req_size=st.integers(min_value=1, max_value=10),
)
def test_risk_gate_inventory_invariant_property(q: int, req_size: int) -> None:
    """After any approved quote, q + bid_lots <= Q_max and q - ask_lots >= -Q_max."""
    q_max = 15
    cfg = RiskConfig(q_max_lots=q_max, hysteresis_ticks=0)
    gate = RiskGate(cfg)
    raw = QuotePair(9_999.5, 10_000.5, req_size, req_size)
    d = gate.check(raw, inventory_lots=q, drawdown_ticks=0, timestamp_ns=10_000)
    assert d.approved is True
    if q < q_max:
        assert q + d.bid_lots <= q_max
    else:
        assert d.bid_lots == 0
    if q > -q_max:
        assert q - d.ask_lots >= -q_max
    else:
        assert d.ask_lots == 0


def test_calibrator_sigma_max_and_risk_gate_positive_tick_floor() -> None:
    """Extreme mid jumps clamp sigma <= sigma_max and RiskGate enforces bid_tick >= 1."""
    cal = OnlineCalibrator(sigma_min=0.05, sigma_max=50.0, ewma_alpha=0.5)
    cal.observe_mid(10_000.0, dt_seconds=0.001)
    sigma = cal.observe_mid(15_000.0, dt_seconds=0.001)
    assert math.isfinite(sigma) and 0.05 <= sigma <= 50.0

    d = validate_quotes(
        quotes=QuotePair(-50.0, -10.0, 2, 2),
        inventory_lots=0,
        drawdown_ticks=0,
        timestamp_ns=1_000,
        last_quote_ns=0,
        config=RiskConfig(),
    )
    assert d.approved is True
    assert d.bid_tick >= 1
    assert d.bid_tick < d.ask_tick
