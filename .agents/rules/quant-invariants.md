---
trigger: glob
globs: "src/**/*.py, tests/**/*.py"
description: "Numerical stability, microstructure math, and invariant rules for Problem 3."
---

# Problem 3 Quantitative & Systems Rules

1. In `src/glft_agent.py`, compute `(1 + x)**(1/x + 1)` strictly in log-space via `math.exp((1.0 / x + 1.0) * math.log1p(x))` with an `x < 1e-9 -> math.e` branch to prevent float64 cancellation.
2. In `src/signals.py`, never conflate weighted mid-price `W` with Stoikov's Markov micro-price; enforce the unit-test identity `W - M == I * (spread / 2)` and guard `V_bid + V_ask == 0`.
3. In `src/calibrator.py`, guard rolling log-linear `(A, k)` regression against sparse depth bins (`< 3` bins), flat mid-prices, or non-positive slopes (`k <= 0`) using EWMA prior shrinkage and finite clamping.
4. Never use Python `round()` on bid/ask quotes; apply `math.floor` on bids and `math.ceil` on asks inside `src/risk_gate.py`.
5. Keep Numba `@njit` kernels free of Python dicts, lists, and heap allocations; operate on pre-allocated NumPy Struct-of-Arrays (SoA) buffers.
