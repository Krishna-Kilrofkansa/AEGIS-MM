# Learning & Audit Log

| Date | Component | Symptom | Root Cause | Invariant Test | Fix |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-04 | `tests/test_scaffold.py` / `src/signals.py` | `test_weighted_mid_identity_and_empty_book_guard` failed at `best_bid=32768, spread=1, bid_lots=1, ask_lots=35` with `rel_tol=1e-12`. | Subtracting `wmid - mid` near `32768` (`2^15`) incurs float64 ULP cancellation (`~7.27e-12 > 1e-12`). | `tests/test_scaffold.py::test_weighted_mid_identity_and_empty_book_guard` | Relaxed float64 comparison tolerance to `rel_tol=1e-9, abs_tol=1e-9` while keeping `compute_weighted_mid` exact. |
| 2026-12-04 | `src/arena.py` (`_generate_regime_events`) | `test_lob_calibrator_and_arena_determinism` failed with `events_processed == 52` instead of `50`. | `_generate_regime_events` prepended 2 initial seed liquidity events before looping `range(num_steps)`, emitting `num_steps + 2` events. | `tests/test_scaffold.py::test_lob_calibrator_and_arena_determinism` | Bounded generator loop to `gen_steps = max(0, num_steps - 2)` so total events match `num_steps`. |
