# Learning & Audit Log

| Date | Component | Symptom | Root Cause | Invariant Test | Fix |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-04 | `tests/test_scaffold.py` / `src/signals.py` | `W - M == I * (spread / 2)` failed at `best_bid=32768, spread=1` with `rel_tol=1e-12`. | Float64 ULP cancellation (`~7.27e-12 > 1e-12`) when subtracting `wmid - mid` near `2^15`. | `test_weighted_mid_identity_and_empty_book_guard` | Set `rel_tol=1e-9, abs_tol=1e-9` while keeping `compute_weighted_mid` exact. |
| 2026-12-04 | `src/arena.py` (`_generate_regime_events`) | `events_processed == 52` instead of `50`. | Prepended 2 seed liquidity events before `range(num_steps)`. | `test_lob_calibrator_and_arena_determinism` | Bounded loop to `gen_steps = max(0, num_steps - 2)`. |
| 2026-12-04 | `src/lob.py` (`_apply_agent_quotes_now`) | `Viol = 970,045` in 1M-event run (`latency_steps=1`). | Checked new `bid_tick` against *old* resting `ask_tick` before unlinking stale quote. | `test_lob_latency_simultaneous_quote_replacement_no_false_wash_trade` | Unlink stale crossing opposite agent quote before inserting replacement (`Viol = 0`). |
| 2026-12-04 | `src/calibrator.py`, `src/glft_agent.py`, `src/risk_gate.py`, `src/arena.py` | `AdaptiveGLFT` lost `-178,711,825` in `toxic` regime; stale quotes remained on `kill_switch`. | Unbounded `sigma` explosion (`dm^2/dt`), unbounded `w_skew` in wide spreads, `bid_tick <= 0`, and uncancelled quotes on `kill_switch`. | `test_calibrator_sigma_max_and_risk_gate_positive_tick_floor` | Added `sigma_max=50.0`, bounded `w_skew` (`±2.0`) and adverse markout (`10.0`), `bid_tick >= 1`, and `kill_switch` cancel. |

---

## Detailed Engineering Post-Mortems

### 1. Wash-Trade Replacement Bug (`src/lob.py`)
1. **What happened?** During the 1,000,000-event benchmark with `latency_steps=1`, `book.wash_trade_rejects` incremented, causing `invariant_violations` to hit `970,045`.
2. **Why did it happen?** `_apply_agent_quotes_now` checked `cmd.bid_tick >= _order_price[_agent_ask_slot]` *before* replacing `_agent_ask_slot`. When the mid-price shifted up and the new `bid_tick` equaled or exceeded the *old* resting `ask_tick`, it triggered a false wash-trade rejection.
3. **Diagnosis:** Observed `Viol=970,045` on the 1M-event run while `2k`-event runs passed; traced to `_apply_agent_quotes_now` in `src/lob.py`.
4. **Fix:** Unlink any stale opposite agent quote that would cross the new replacement quote *before* calling `_update_agent_side` for bid and ask.
5. **Verification:** Added `tests/test_lob.py::test_lob_latency_simultaneous_quote_replacement_no_false_wash_trade` and verified `Viol=0` across `2k`, `100k`, and `1M` events.

### 2. Weighted-Mid Floating-Point Tolerance (`tests/test_scaffold.py`)
1. **What happened?** Hypothesis found a failing case at `best_bid=32768, spread=1, bid_lots=1, ask_lots=35` where `math.isclose(wmid - mid, imbalance * (0.5 * spread), rel_tol=1e-12, abs_tol=1e-12)` returned `False`.
2. **Why did it happen?** At magnitude `32768` (`2^15`), float64 ULP spacing is `2^15 * 2^-52 ≈ 7.27e-12`, so subtracting `wmid - mid` loses ~15 bits of relative precision.
3. **Diagnosis:** Inspected Hypothesis counterexample output (`32768.02777777778 - 32768.5` vs `-0.4722222222222222`).
4. **Fix:** Updated the test assertion tolerance to `rel_tol=1e-9, abs_tol=1e-9` without altering `compute_weighted_mid`.
5. **Verification:** Re-ran `pytest -q`; Hypothesis property test passed across all generated inputs.

### 3. Synthetic Generator Event-Bound Correction (`src/arena.py`)
1. **What happened?** `test_lob_calibrator_and_arena_determinism` failed with `events_processed == 52` for `num_steps=50`.
2. **Why did it happen?** `_generate_regime_events` appended 2 initial two-sided liquidity seed events before iterating `range(num_steps)`.
3. **Diagnosis:** Direct assertion failure in `tests/test_scaffold.py`.
4. **Fix:** Changed the loop bound to `gen_steps = max(0, num_steps - 2)`.
5. **Verification:** `events_processed == 50` passed in `pytest`.

### 4. Performance Optimization Decisions (`src/calibrator.py`, `src/signals.py`, `src/glft_agent.py`)
1. **What happened?** Baseline 100k-event execution took `15.280s` (`6,544.5 events/s`).
2. **Why did it happen?** `cProfile` revealed three hotspots: `fit_intensity` (`np.mean`/`np.dot` + list allocations), `_winsorize_touch` (`np.median(np.fromiter(...))`), and Python overhead in `compute_glft_quotes`.
3. **Diagnosis:** Profiled 100,000 events with `cProfile` / `pstats` sorted by `tottime`.
4. **Fix:** Compiled `_fit_intensity_kernel`, `_rolling_median_kernel`, and `_glft_quote_kernel` with `@njit(cache=True)` over pre-allocated NumPy SoA buffers, and hoisted static arrays out of the `_run_strategy` loop.
5. **Verification:** Confirmed all 26 tests pass and steady-state 1M-event throughput reached `28,709.6 events/s` (`34.83 us/ev`, `p50=4.30 us`, `p99=18.60 us`, `Viol=0`).

### 5. Audit Discoveries: `sigma_max`, `bid_tick >= 1`, `w_skew`, and `kill_switch` Pull
1. **What happened?** In `toxic` regime (`seed=42`), `AdaptiveGLFT` suffered `-178,711,825` PnL and `kill_switch` left resting quotes on the book.
2. **Why did it happen?** Wide/one-sided spreads caused `dm^2 / dt` to spike `sigma` past `50,000` (with no `sigma_max`), `W - M` pushed `P_fair` 40+ ticks into toxic sweeps, `bid_tick` dropped `<= 0`, and `arena.py` did not cancel quotes on `kill_switch`.
3. **Diagnosis:** Traced fills step-by-step in `toxic` regime and inspected `OnlineCalibrator` / `RiskGate` / `SimulationArena`.
4. **Fix:** Added `sigma_max=50.0` in `src/calibrator.py`, bounded `w_skew` (`±2.0`) and adverse markout (`10.0`) in `src/glft_agent.py`, enforced `bid_tick >= 1` in `src/risk_gate.py`, and canceled resting quotes on `kill_switch` in `src/arena.py`.
5. **Verification:** Added `test_calibrator_sigma_max_and_risk_gate_positive_tick_floor`; `toxic` `seed=42` loss dropped from `-178,711,825` to `-2,722` (beating `NaiveSymmetric -4,776` and `StaticAS -4,719`) with `Viol=0`.
