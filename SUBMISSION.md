# Problem 3 — Adversarial Market-Making Agent

**Candidate Name:** Aakarshak Swaraj  
**Institution & Roll Identifier:** Vellore Institute of Technology (VIT), Chennai | `23BAI1584`  
**GitHub Repository:** https://github.com/Krishna-Kilrofkansa/AEGIS-MM  
**Target Commit Hash:** `6884792d6724c3e5b24927553d39c897fbd6a067`


## 1. Problem Definition
Automated market makers earn bid-ask spread by quoting continuous two-sided liquidity, but face severe adverse selection when informed takers trade ahead of price jumps and adaptive adversaries exploit inventory skew. The core systems challenge is building a deterministic, low-latency quoting engine that preserves integer accounting, stabilizes inventory under toxic flow, and enforces hard pre-trade risk invariants without lookahead bias.

## 2. Solution Approach with Use Case
A deterministic event-driven pipeline processes L2/L3 events through three isolated layers:
1. **LOB & Signals**: Updates `int64` book depth, FIFO `queue_ahead`, winsorized `OBI`, Cont–Kukanov–Stoikov `OFI`, multi-bucket `VPIN`, and post-fill markouts.
2. **Calibration & GLFT Core**: Estimates volatility (`sigma`) and fill-decay (`A`, `k`) online, then computes stationary `GLFT` quotes modulated by `VPIN` and asymmetric markout widening.
3. **Immutable Risk Gate**: Enforces outward tick rounding, no-cross, hard inventory caps, throttle, hysteresis, and drawdown kill-switch.

**Trade-off**: Isolating strategy math from `RiskGate` trades minor flexibility for guaranteed pre-trade safety.

## 3. User Interface Design
The CLI (`src/cli.py`) runs via `make run`, `make bench`, and `make test`, accepting `--seed`, `--regime` (`all`, `noise`, `momentum`, `toxic`, `adversarial`), `--events`, or `--input-feed <path>` for out-of-sample CSV/JSONL replay. Output prints a comparison table of Terminal PnL, Sharpe, Max Drawdown, Inventory Variance, 5-step/20-step Markouts, Invariant Violations, and p50/p99 quote latency (`us`).

## 4. System Architecture & Technical Approach
All Limit Order Book prices, quantities, and cash ledgers use `int64` ticks and lots inside pre-allocated NumPy Struct-of-Arrays (`SoA`) buffers, with `float64` restricted to signal and GLFT math:
- **Microstructure Signals (`src/signals.py`)**: Top-of-book touch sizes are winsorized at `3x` rolling median via `@njit(cache=True)` `_rolling_median_kernel`. Weighted mid-price satisfies `W - M = I * (spread / 2)`. `VPIN` splits oversized trades across fixed-volume buckets with BVC fallback. Separate bid/ask EWMA markouts track adverse selection at `tau in {5, 20}` events.
- **Online Calibrator (`src/calibrator.py`)**: O(1) EWMA volatility (`sigma in [0.05, 50.0]`) and `@njit(cache=True)` log-linear OLS for `(A, k)` guarded by `>= 3` populated depth bins, `k <= 0` rejection, EWMA prior shrinkage, and finite clamping.
- **GLFT Quoting (`src/glft_agent.py`)**: Computes `(1 + x)^(1/x + 1)` strictly in log-space (`math.exp((1/x + 1) * math.log1p(x))` with `x < 1e-9 -> math.e`) inside `@njit(cache=True)` `_glft_quote_kernel`, bounding micro-price skew (`±2.0` ticks) and adverse markout widening (`10.0` ticks).

## 5. Invariants, Concurrency & Edge Conditions
- **Non-Negotiable Invariants**: Outward rounding (`floor` bid >= 1, `ceil` ask), `bid_tick < ask_tick`, hard inventory cap `|q| <= Q_max` via dynamic clipping and accumulating-side pull, zero wash trades, `kill_switch` quote cancellation, and exact `int64` PnL conservation.
- **Verification**: All **26** unit, property, regression, and stateful tests pass (`pytest`), including a Hypothesis `RuleBasedStateMachine` (`200` examples, `55` steps each) and the simultaneous-replacement wash-trade regression test.

## 6. Empirical Benchmarks & Performance Metrics
Measured on Windows 11 (Python 3.12.10, NumPy, Numba `@njit(cache=True)`, `seed=42`, `regime=all`, Numba warm-up `0.765s`):
- **2,000-Event Multi-Regime Comparison**:
  - `NaiveSymmetric`: PnL `-1184`, MaxDD `1772`, InvVar `241.55`, Viol `0`, p50 `3.70 us`, p99 `11.30 us`
  - `StaticAS`: PnL `-1810`, MaxDD `2309`, InvVar `145.25`, Viol `0`, p50 `4.20 us`, p99 `14.90 us`
  - `AdaptiveGLFT`: PnL `-711` (vs. `-417` prior to `kill_switch` cancel and `sigma_max` hardening), MaxDD `769`, InvVar `0.93`, Viol `0`, p50 `5.50 us`, p99 `19.10 us`
- **Steady-State Scaling (`AdaptiveGLFT`)**:
  - **2,000 events**: `0.233s`, `8,572.2 events/s`, `p50=16.30 us`, `p99=73.81 us`, `Viol=0`
  - **100,000 events**: `12.231s`, `8,175.9 events/s`, `p50=17.70 us`, `p99=52.80 us`, `Viol=0`
  - **1,000,000 events**: `34.832s`, `28,709.6 events/s`, `p50=4.30 us`, `p99=18.60 us`, `Viol=0`

## 7. Trade-Off Analysis & Limitations
- **Known Limitations**: `AdaptiveGLFT` remains negative in `toxic` (`-2,722`) and `all` (`-711`) regimes due to 5-step-ahead informed sweeps combined with `latency_steps=1`, though it reduces MaxDD by >56% and Inventory Variance by >99% vs. baselines. In `src/arena.py`, `evaluate_all()` passes static depth/rate arrays to `calibrator.update()` and generates the `adversarial` feed without per-strategy inventory feedback. Clean-room `docker build --no-cache` and `docker run --rm` succeeded (`6.36s` runtime, identical deterministic metrics).
- **10x Remediation**: Migrate the entire event-to-quote loop into pure `@njit` kernels over fixed-point `int64` arrays and open-addressed hash tables, use O(1) incremental rolling statistics without `deque` allocations, and decouple ingestion from quoting via SPSC lock-free ring buffers.

## 8. AI Assistance Audit Log (Mandatory)
Built with Antigravity AI assistance. During 1M-event benchmarking (`latency_steps=1`), AI-generated `_apply_agent_quotes_now` in `src/lob.py` checked the new `bid_tick` against the *old* resting `ask_tick` before unlinking the stale quote, causing `Viol = 970,045`. Fixed by unlinking stale crossing opposite quotes prior to inserting replacements (`test_lob_latency_simultaneous_quote_replacement_no_false_wash_trade`, `Viol = 0`).
