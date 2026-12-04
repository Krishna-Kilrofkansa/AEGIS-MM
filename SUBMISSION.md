# Problem 3 — Adversarial Market-Making Agent

**Candidate Name:** Aakarshak Swaraj  
**Institution:** Vellore Institute of Technology (VIT), Chennai  
**Repository:** Local Workspace (`yubi-challenge-adversarial-mm`, pre-commit)

## 1. Problem Definition
Automated market makers earn bid-ask spread by providing continuous two-sided liquidity, but suffer adverse selection when informed takers trade ahead of price jumps and adaptive adversaries exploit predictable inventory skew. The core systems challenge is building a deterministic, sub-millisecond quoting engine that preserves integer accounting, stabilizes inventory under toxic flow, and enforces hard pre-trade risk invariants without lookahead bias.

## 2. Solution Approach with Use Case
A deterministic event-driven pipeline processes L2/L3 market events through three isolated layers:
1. **LOB & Signals**: Updates integer-tick depth, FIFO `queue_ahead`, winsorized `OBI`, Cont–Kukanov–Stoikov `OFI`, multi-bucket `VPIN`, and post-fill markouts.
2. **Calibration & GLFT Core**: Estimates volatility (`sigma`) and fill-decay (`A`, `k`) online, then computes stationary `GLFT` quotes modulated by `VPIN` and asymmetric markout widening.
3. **Immutable Risk Gate**: Enforces outward tick rounding, no-cross, hard inventory caps, throttle, hysteresis, and drawdown kill-switch.

**Trade-off**: Isolating strategy math from `RiskGate` trades minor flexibility for guaranteed pre-trade safety.

## 3. User Interface Design
The CLI (`src/cli.py`) runs via `make run`, `make bench`, and `make test`, accepting `--seed`, `--regime` (`all`, `noise`, `momentum`, `toxic`, `adversarial`), `--events`, or `--input-feed <path>` for out-of-sample CSV/JSONL replay. Output prints a comparison table of Terminal PnL, Sharpe, Max Drawdown, Inventory Variance, 5-step/20-step Markouts, Invariant Violations, and p50/p99 quote latency (`us`).

## 4. System Architecture & Technical Approach
All Limit Order Book prices, quantities, and cash ledgers use `int64` ticks and lots inside pre-allocated NumPy Struct-of-Arrays (`SoA`) buffers, with `float64` restricted to signal and GLFT math:
- **Microstructure Signals (`src/signals.py`)**: Top-of-book touch sizes are winsorized at `3x` rolling median via a Numba-compiled `@njit(cache=True)` median kernel. Weighted mid-price satisfies `W - M = I * (spread / 2)`. `VPIN` splits oversized trades across fixed-volume buckets with Bulk Volume Classification fallback. Separate bid/ask EWMA markouts track adverse selection at `tau in {5, 20}` events.
- **Online Calibrator (`src/calibrator.py`)**: O(1) EWMA volatility (`sigma_min = 0.05`) and Numba-compiled log-linear OLS for `(A, k)` guarded by `>= 3` populated depth bins, non-positive slope (`k <= 0`) rejection, EWMA prior shrinkage, and finite clamping.
- **GLFT Quoting (`src/glft_agent.py`)**: Computes `(1 + x)^(1/x + 1)` strictly in log-space (`math.exp((1/x + 1) * math.log1p(x))` with `x < 1e-9 -> math.e`) inside a `@njit(cache=True)` kernel.

## 5. Invariants, Concurrency & Edge Conditions
- **Non-Negotiable Invariants**: Outward rounding (`floor` bid, `ceil` ask), `bid_tick < ask_tick`, hard inventory cap `|q| <= Q_max` via dynamic clipping and accumulating-side pull, zero wash trades, and exact `int64` PnL conservation (`equity == cash + q * mid`).
- **Verification**: 24 unit, property, and stateful tests pass (`pytest`), including a Hypothesis `RuleBasedStateMachine` (`200` examples, `55` steps each) firing random limit orders, sweeping market orders, volatility shocks, and spoof bursts with zero invariant violations.

## 6. Empirical Benchmarks & Performance Metrics
Measured on Windows 11 (Python 3.12.10, NumPy, Numba `@njit(cache=True)`, `seed=42`, `regime=all`):
- **2,000-Event Multi-Regime Evaluation (`1.43s` total)**:
  - `NaiveSymmetric`: PnL `-1184`, MaxDD `1772`, InvVar `241.55`, Viol `0`, p50 `4.00 us`, p99 `13.10 us`
  - `StaticAS`: PnL `-1810`, MaxDD `2309`, InvVar `145.25`, Viol `0`, p50 `4.40 us`, p99 `14.10 us`
  - `AdaptiveGLFT`: PnL `-417`, MaxDD `535`, InvVar `0.69`, Viol `0`, p50 `6.60 us`, p99 `18.80 us`
- **Profiling & `@njit` Optimization (100k & 1M Events)**:
  - **Before (100k)**: `15.280s`, `152.801 us/event`, `6,544.5 events/s`, p50 `15.30 us`, p99 `42.10 us`.
  - **After (100k)**: `3.666s`, `36.656 us/event`, `27,280.5 events/s`, p50 `4.70 us`, p99 `12.30 us` (`4.17x` speedup).
  - **After (1M, 10x scale)**: `25.660s`, `25.660 us/event`, `38,971.9 events/s`, p50 `3.60 us`, p99 `10.70 us`, `Viol = 0`.

## 7. Trade-Off Analysis & Scalability Limits
Using Python `dict` lookups in `OrderBook` (`_id_to_slot`, `_level_head`) trades raw C-level throughput for rapid L3 FIFO flexibility. At 10x–100x scale, Python object dispatch and `dict` hashing become the dominant bottleneck. **10x Remediation Architecture**: migrate the entire event-to-quote loop into pure `@njit` kernels over fixed-point integer arrays (`int64` ticks/lots and open-addressed hash tables), maintain O(1) incremental rolling statistics without `deque` allocations, and decouple market-data ingestion from quoting via SPSC lock-free ring buffers.

## 8. AI Assistance Audit Log (Mandatory)
Built with Antigravity AI assistance for scaffolding, Numba kernel extraction, and test generation. During 1,000,000-event benchmarking (`latency_steps = 1`), AI-generated `_apply_agent_quotes_now` in `src/lob.py` checked whether the new `bid_tick` crossed the *old* resting `ask_tick` before unlinking the stale quote, causing false-positive wash-trade rejections (`Viol = 970,045`). Diagnosed via the 1M-event invariant check and fixed by unlinking any stale crossing opposite agent quote before inserting the new two-sided replacement (`Viol = 0` verified).
