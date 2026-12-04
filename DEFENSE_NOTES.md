# AegisMM — Live Defense Notes

## 1. System Architecture
Three strictly isolated layers in `src/`:
- **Layer 1 (`src/lob.py`, `src/signals.py`)**: Deterministic `int64` FIFO Limit Order Book + O(1) microstructure signals (`OBI`, `W`, CKS `OFI`, `VPIN`, Bid/Ask Markouts).
- **Layer 2 (`src/calibrator.py`, `src/glft_agent.py`)**: Online `(sigma, A, k)` calibration + numerically stable stationary GLFT quoting core.
- **Layer 3 (`src/risk_gate.py`)**: Immutable pre-trade validator (`RiskGate`) enforcing outward rounding, no-cross, `|q| <= Q_max`, throttle, hysteresis, and drawdown kill-switch.

## 2. Event Processing Lifecycle
In `SimulationArena._run_strategy` (`src/arena.py`):
1. `snap = book.apply_event(event)` advances `event_step`, activates due `PendingQuoteCommand`s, matches/updates FIFO levels, and returns `BookSnapshot`.
2. `fills = book.drain_fills()` updates exact `int64` `inventory_lots` and `cash_ticks`.
3. `sig = signals.update(snap, trades=..., fills=fills)` updates `OBI`, `W`, `OFI` z-score, `VPIN`, and markout EWMAs.
4. `calibrator.observe_mid(...)` and `calibrator.update(...)` emit finite `(sigma, A, k)`.
5. `raw_quotes = quoter.quote(sig, params, inventory_lots)` computes continuous `QuotePair`.
6. `decision = risk_gate.check(raw_quotes, inventory_lots, drawdown, timestamp_ns)` validates and rounds to integer ticks.
7. If `decision.approved`, `book.submit_agent_quotes(...)` enqueues quotes; if `decision.reason == "kill_switch"`, resting quotes are canceled (`0, 0, 0, 0`).

## 3. Matching Engine Logic
`OrderBook` (`src/lob.py`) stores depth in pre-allocated `int64` NumPy SoA arrays (`bid_prices`, `bid_qtys`, `ask_prices`, `ask_qtys`) updated by `@njit(cache=True)` `_lob_step_kernel`. Crossing `add` or `trade` events invoke `_match_aggressive`, consuming opposite resting slots FIFO and emitting `FillEvent(is_maker=True)` for agent fills.

## 4. FIFO Queue Mechanics
Orders sit in doubly-linked SoA slots (`_order_prev`, `_order_next`, `_level_head`, `_level_tail`) with monotonic `_order_seq`.
- Cancels (`_unlink_slot`) and size-decrease modifies (`_reduce_slot_qty`) preserve FIFO priority and decrement `_agent_bid_queue_ahead` / `_agent_ask_queue_ahead` if `_order_seq[slot] < _order_seq[agent_slot]`.
- Price changes or size increases unlink and re-append to the level tail, resetting queue priority.

## 5. OFI and VPIN Calculations
- **CKS OFI (`compute_ofi` in `src/signals.py`)**: Computes `e_bid - e_ask` across consecutive `BookSnapshot`s and normalizes via an O(1) rolling `sum` / `sum_sq` ring buffer (`_update_ofi_zscore`).
- **VPIN (`VPINTracker` in `src/signals.py`)**: Fills fixed-volume buckets `V` across a rolling window `N`. Oversized trades split across multiple buckets in a `while remaining > 1e-12` loop with exact volume conservation. Supports exact `aggressor_side` or BVC fallback (`0.5 * (1 + erf(z / sqrt(2)))`), returning `(0.0, False)` while `buckets_completed < N`.

## 6. GLFT Strategy Mathematics
In `src/glft_agent.py` (`_glft_quote_kernel`, `compute_glft_coefficients`):
- Evaluates `(1 + x)**(1/x + 1)` in log-space (`math.exp((1.0 / x + 1.0) * math.log1p(x))` with `x < 1e-9 -> math.e`).
- `c1 = (1 / xi) * log1p(xi / k)` (or `1 / k` in `simplified=True` mode); `c2 = sigma * sqrt((gamma_eff / (2 * A * k)) * power_term)`.
- `P_fair = mid + clip(W - mid, -2, 2) + clip(ofi_alpha_scale * ofi_zscore, -0.5, 0.5)`.

## 7. Inventory Skew
`delta_bid = c1 + 0.5 * c2 + c2 * q` and `delta_ask = c1 + 0.5 * c2 - c2 * q`. When `q > 0` (long), `delta_bid` widens and `delta_ask` tightens, encouraging mean-reversion toward `q = 0`.

## 8. Adverse Selection
- `SignalEngine._winsorize_touch` caps top-of-book spoof spikes at `3x` rolling median touch size.
- `gamma_eff = gamma * (1 + vpin_gamma_scale * vpin)` widens both sides during high toxicity.
- `MarkoutTracker` tracks separate bid/ask EWMAs at `tau in {5, 20}` events; negative markouts widen only the toxic side via `markout_widen_scale * adverse * (1 + vpin)`.

## 9. Risk-Gate Invariants
`RiskGate.check` and `validate_quotes` (`src/risk_gate.py`) enforce:
- Outward rounding: `bid_tick = max(1, math.floor(bid))`, `ask_tick = max(bid_tick + 1, math.ceil(ask))`.
- Hard cap `|q| <= q_max_lots`: dynamic clipping `min(size, q_max_lots - q)` and accumulating-side pull (`0` at cap).
- `min_quote_interval_ns` throttle, `hysteresis_ticks` churn suppression, and `max_drawdown_ticks` kill-switch with `cooldown_ns`.

## 10. PnL Accounting
All fills update integer `inventory_lots` and `cash_ticks` (`cash -= price * qty` on buy; `cash += price * qty` on sell). Mark-to-market equity is `equity = cash_ticks + inventory_lots * round(mid)` in `int64` ticks.

## 11. Numba Optimization Decisions
`cProfile` on 100k events identified `fit_intensity`, `_winsorize_touch`, and `compute_glft_quotes` as the top CPU hotspots. Compiling `_fit_intensity_kernel`, `_rolling_median_kernel`, and `_glft_quote_kernel` with `@njit(cache=True)` over pre-allocated NumPy SoA buffers eliminates per-event heap allocations and `np.mean`/`np.median` dispatch overhead while keeping `src/warmup.py` offline-compilable.

## 12. Known Limitations & Trade-Offs
- `OrderBook` uses Python `dict` lookups (`_id_to_slot`, `_level_head`) for L3 flexibility, limiting single-process throughput to ~28.7k–39k events/s.
- In `src/arena.py`, `evaluate_all()` passes static depth/rate arrays to `calibrator.update()` and generates the `adversarial` feed without per-strategy inventory feedback; `AdaptiveGLFT` still incurs negative PnL in `toxic` (`-2,722`) and `all` (`-711`) regimes due to 5-step-ahead informed sweeps combined with `latency_steps=1`, though it reduces MaxDD by >56% and Inventory Variance by >99% vs. baselines.

---

## Live Modification Exercises

1. **Change the maximum inventory limit**:
   - Edit `RiskConfig.q_max_lots` in `src/risk_gate.py` (`validate_quotes` uses `config.q_max_lots`) and `ArenaConfig.q_max_lots` in `src/arena.py` (`_run_strategy` constructs `RiskConfig(q_max_lots=self.config.q_max_lots, ...)`).
2. **Modify spread widening under toxic flow**:
   - Edit `vpin_gamma_scale` and `markout_widen_scale` in `GLFTAgent.__init__` / `compute_glft_quotes` / `_glft_quote_kernel` in `src/glft_agent.py`.
3. **Change the kill-switch threshold**:
   - Edit `RiskConfig.max_drawdown_ticks` and `RiskConfig.cooldown_ns` in `src/risk_gate.py` (`RiskGate.check` and `validate_quotes`), and the `RiskConfig(...)` instantiation inside `SimulationArena._run_strategy` in `src/arena.py`.
4. **Adjust quote size based on inventory**:
   - Modify `bid_size_lots` / `ask_size_lots` calculation in `compute_glft_quotes` (`src/glft_agent.py`), while `validate_quotes` (`src/risk_gate.py`) continues to enforce `min(size, q_max_lots ± q)`.
5. **Introduce a new market regime**:
   - Extend `RegimeType` and add the new regime branch in `SimulationArena._generate_regime_events` (`src/arena.py`), then add the regime name to `--regime` `choices` in `parse_args` (`src/cli.py`).
