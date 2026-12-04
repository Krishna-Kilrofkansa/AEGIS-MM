"""Numerically stable stationary GLFT market-making quoting core.

Computes ``(1 + x)**(1/x + 1)`` strictly in log-space via
``math.exp((1.0 / x + 1.0) * math.log1p(x))`` with an ``x < 1e-9 -> math.e``
branch to prevent float64 cancellation. Supports simplified ``xi -> 0`` mode
for ablation verification and toxicity-modulated quote synthesis.
"""

from __future__ import annotations

import math

from numba import njit

from src.types import CalibratedParams, QuotePair, SignalState


@njit(cache=True)
def _glft_quote_kernel(
    mid_price_ticks: float,
    weighted_mid_ticks: float,
    ofi_zscore: float,
    vpin: float,
    vpin_ready: bool,
    markout_bid_5: float,
    markout_bid_20: float,
    markout_ask_5: float,
    markout_ask_20: float,
    sigma: float,
    intensity_a: float,
    decay_k: float,
    inventory_lots: int,
    gamma: float,
    xi_override: float,
    simplified: bool,
    ofi_alpha_scale: float,
    vpin_gamma_scale: float,
    markout_widen_scale: float,
) -> tuple[float, float]:
    """Numba-compiled inner GLFT log-space quote calculation."""
    # Bound micro-price skew relative to M so wide/one-sided spreads never distort P_fair
    w_skew = weighted_mid_ticks - mid_price_ticks
    if w_skew > 2.0:
        w_skew = 2.0
    elif w_skew < -2.0:
        w_skew = -2.0

    ofi_shift = ofi_alpha_scale * ofi_zscore
    if ofi_shift > 0.5:
        ofi_shift = 0.5
    elif ofi_shift < -0.5:
        ofi_shift = -0.5
    p_fair = mid_price_ticks + w_skew + ofi_shift

    vpin_val = vpin if vpin_ready else 0.0
    gamma_eff = gamma * (1.0 + vpin_gamma_scale * vpin_val)
    xi_eff = gamma_eff if xi_override < 0.0 else xi_override

    if simplified or xi_eff < 1e-9:
        c1 = 1.0 / decay_k
        power_term = math.e
    else:
        x = xi_eff / decay_k
        c1 = (1.0 / xi_eff) * math.log1p(x)
        if x < 1e-9:
            power_term = math.e
        else:
            power_term = math.exp((1.0 / x + 1.0) * math.log1p(x))

    c2 = sigma * math.sqrt((gamma_eff / (2.0 * intensity_a * decay_k)) * power_term)
    q = float(inventory_lots)
    delta_bid = c1 + 0.5 * c2 + c2 * q
    delta_ask = c1 + 0.5 * c2 - c2 * q

    bid_adverse = -min(markout_bid_5, markout_bid_20)
    if bid_adverse < 0.0:
        bid_adverse = 0.0
    elif bid_adverse > 10.0:
        bid_adverse = 10.0
    ask_adverse = -min(markout_ask_5, markout_ask_20)
    if ask_adverse < 0.0:
        ask_adverse = 0.0
    elif ask_adverse > 10.0:
        ask_adverse = 10.0

    delta_bid = max(0.05, delta_bid + markout_widen_scale * bid_adverse * (1.0 + vpin_val))
    delta_ask = max(0.05, delta_ask + markout_widen_scale * ask_adverse * (1.0 + vpin_val))
    return p_fair - delta_bid, p_fair + delta_ask


def stable_glft_power_term(x: float) -> float:
    """Compute ``(1 + x)**(1/x + 1)`` without float64 cancellation.

    Args:
        x: Dimensionless ratio ``xi / k`` (must be non-negative).

    Returns:
        Evaluated power term in float64.
    """
    if x < 1e-9:
        return math.e
    return math.exp((1.0 / x + 1.0) * math.log1p(x))


def compute_glft_coefficients(
    sigma: float,
    intensity_a: float,
    decay_k: float,
    gamma: float,
    xi: float | None = None,
    simplified: bool = False,
) -> tuple[float, float]:
    """Compute stationary GLFT coefficients ``(c1, c2)`` in ticks and ticks/lot.

    Args:
        sigma: Volatility in ticks / sqrt(seconds).
        intensity_a: Baseline order arrival intensity ``A`` in 1 / seconds.
        decay_k: Exponential fill-decay ``k`` in 1 / ticks.
        gamma: Inventory risk-aversion parameter in ``1 / (lots * ticks)``.
        xi: Asymptotic risk-aversion parameter (defaults to ``gamma``).
        simplified: If True, evaluate the ``xi -> 0`` limit for ablation.

    Returns:
        Tuple ``(c1_ticks, c2_ticks_per_lot)`` in float64.
    """
    xi_eff = gamma if xi is None else xi
    if simplified or xi_eff < 1e-9:
        c1 = 1.0 / decay_k
        power_term = math.e
    else:
        x = xi_eff / decay_k
        c1 = (1.0 / xi_eff) * math.log1p(x)
        power_term = stable_glft_power_term(x)

    c2 = sigma * math.sqrt((gamma / (2.0 * intensity_a * decay_k)) * power_term)
    return c1, c2


def compute_glft_quotes(
    signal: SignalState,
    params: CalibratedParams,
    inventory_lots: int,
    gamma: float,
    xi: float | None = None,
    simplified: bool = False,
    default_size_lots: int = 1,
    ofi_alpha_scale: float = 0.05,
    vpin_gamma_scale: float = 1.0,
    markout_widen_scale: float = 0.5,
) -> QuotePair:
    """Compute raw continuous GLFT bid/ask quotes in float64 ticks.

    Combines Layer 1 ``P_fair``, toxicity-modulated ``gamma_eff``, and asymmetric
    toxic-side widening from VPIN and separate bid/ask markout trackers.

    Args:
        signal: Current microstructure ``SignalState`` (ticks, lots).
        params: Calibrated ``(sigma, A, k)`` parameters.
        inventory_lots: Current net inventory ``q`` in integer lots.
        gamma: Base risk-aversion parameter in ``1 / (lots * ticks)``.
        xi: Asymptotic risk-aversion parameter (defaults to ``gamma_eff``).
        simplified: If True, use simplified ``xi -> 0`` GLFT coefficients.
        default_size_lots: Base quote size in integer lots.
        ofi_alpha_scale: Bounded fair-price shift per unit OFI z-score (ticks).
        vpin_gamma_scale: Multiplicative ``gamma`` scaling on VPIN toxicity.
        markout_widen_scale: Widening factor on negative realized markouts.

    Returns:
        Unrounded ``QuotePair`` in float64 ticks and integer lots.
    """
    bid_px, ask_px = _glft_quote_kernel(
        signal.mid_price_ticks,
        signal.weighted_mid_ticks,
        signal.ofi_zscore,
        signal.vpin,
        signal.vpin_ready,
        signal.markout_bid_5,
        signal.markout_bid_20,
        signal.markout_ask_5,
        signal.markout_ask_20,
        params.sigma_ticks_per_sqrt_s,
        params.intensity_a_per_s,
        params.decay_k_per_tick,
        inventory_lots,
        gamma,
        -1.0 if xi is None else xi,
        simplified,
        ofi_alpha_scale,
        vpin_gamma_scale,
        markout_widen_scale,
    )
    return QuotePair(
        bid_price_ticks=bid_px,
        ask_price_ticks=ask_px,
        bid_size_lots=default_size_lots,
        ask_size_lots=default_size_lots,
    )


class GLFTAgent:
    """Stationary GLFT quoting agent wrapper."""

    def __init__(
        self,
        gamma: float = 0.05,
        xi: float | None = None,
        simplified: bool = False,
        default_size_lots: int = 1,
        ofi_alpha_scale: float = 0.05,
        vpin_gamma_scale: float = 1.0,
        markout_widen_scale: float = 0.5,
    ) -> None:
        """Initialize GLFT quoting parameters.

        Args:
            gamma: Base inventory risk-aversion parameter.
            xi: Asymptotic risk-aversion parameter (defaults to ``gamma_eff``).
            simplified: If True, evaluate ``xi -> 0`` simplified GLFT mode.
            default_size_lots: Base order size in integer lots.
            ofi_alpha_scale: Fair-price OFI z-score shift scale in ticks.
            vpin_gamma_scale: Multiplicative ``gamma`` scaling on VPIN.
            markout_widen_scale: Widening scale on negative markouts.
        """
        self.gamma: float = gamma
        self.xi: float | None = xi
        self.simplified: bool = simplified
        self.default_size_lots: int = default_size_lots
        self.ofi_alpha_scale: float = ofi_alpha_scale
        self.vpin_gamma_scale: float = vpin_gamma_scale
        self.markout_widen_scale: float = markout_widen_scale

    def quote(
        self,
        signal: SignalState,
        params: CalibratedParams,
        inventory_lots: int,
    ) -> QuotePair:
        """Generate continuous GLFT quotes in float64 ticks."""
        return compute_glft_quotes(
            signal=signal,
            params=params,
            inventory_lots=inventory_lots,
            gamma=self.gamma,
            xi=self.xi,
            simplified=self.simplified,
            default_size_lots=self.default_size_lots,
            ofi_alpha_scale=self.ofi_alpha_scale,
            vpin_gamma_scale=self.vpin_gamma_scale,
            markout_widen_scale=self.markout_widen_scale,
        )
