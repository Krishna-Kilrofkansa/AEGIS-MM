# Yubi Challenge Problem 3: Adversarial Market-Making Agent

A deterministic, `int64`-tick adversarial market-making engine built with **Python 3.12**, **NumPy**, **Numba (`@njit(cache=True)`)**, **pytest**, and **Hypothesis**, managed via **uv**.

---

## Architecture Overview

Every market event flows strictly through three isolated layers so strategy math can never bypass pre-trade risk controls:

```text
  Market / Replay Event (OrderEvent: int64 ticks & lots)
         │
         ▼
  ┌──────────────────────────────────────────────────────────┐
  │ Layer 1: LOB & Microstructure Signals                    │
  │  • src/lob.py      : SoA FIFO OrderBook + queue_ahead    │
  │  • src/signals.py  : Winsorized OBI/W, CKS OFI, VPIN,    │
  │                      Bid/Ask Post-Fill Markouts          │
  └──────────────────────────────────────────────────────────┘
         │  BookSnapshot + SignalState
         ▼
  ┌──────────────────────────────────────────────────────────┐
  │ Layer 2: Online Calibration & GLFT Quoting Core          │
  │  • src/calibrator.py : O(1) EWMA sigma + OLS (A, k)      │
  │  • src/glft_agent.py : Log-space GLFT + toxic widening   │
  └──────────────────────────────────────────────────────────┘
         │  QuotePair (float64 ticks)
         ▼
  ┌──────────────────────────────────────────────────────────┐
  │ Layer 3: Immutable Pre-Trade Risk Gate                   │
  │  • src/risk_gate.py  : floor/ceil rounding, no-cross,    │
  │                        |q| <= Q_max, throttle, kill-switch│
  └──────────────────────────────────────────────────────────┘
         │  RiskDecision (int64 ticks & lots)
         ▼
  OrderBook.submit_agent_quotes(...)  ──▶  (latency_steps delay)
```

---

## Stage-by-Stage Working & Mathematical Formulations

### Stage 1: Integer-Tick FIFO Limit Order Book (`src/lob.py`)
- **Representation**: All prices, quantities, and cash ledgers are stored strictly as `int64` ticks and lots in pre-allocated NumPy Struct-of-Arrays (SoA) buffers (`bid_prices`, `bid_qtys`, `ask_prices`, `ask_qtys`, and doubly-linked FIFO order slots), updated via `@njit(cache=True)` `_lob_step_kernel`.
- **Queue Priority & `queue_ahead`**:
  - Supports L2/L3 `add`, `cancel`, `modify`, and `trade` events with FIFO matching and partial fills.
  - Modifying an order's size **down** at the same price preserves FIFO priority; **price changes** or **size increases** reset priority to the back of the level.
  - Passive agent quotes track exact `queue_ahead` lots via monotonic sequence numbers.
- **Safety & Latency**: Blocks wash trades (`wash_trade_rejects`) and models decision-to-exchange delay via `latency_steps` event-step buffering (`PendingQuoteCommand`).

---

### Stage 2: Layer 1 Microstructure Signals (`src/signals.py`)
1. **Winsorized OBI & Weighted Mid-Price ($W$)**:
   - Touch sizes $(V_{\text{bid}}, V_{\text{ask}})$ are capped at $3\times$ the rolling median touch size (computed via `@njit(cache=True)` `_rolling_median_kernel`) to mitigate top-of-book spoofing.
   - Signed Order Book Imbalance:
     $$I = \frac{V_{\text{bid},w} - V_{\text{ask},w}}{V_{\text{bid},w} + V_{\text{ask},w}} \quad (I = 0 \text{ if } V_{\text{bid},w} + V_{\text{ask},w} = 0)$$
   - Weighted Mid-Price ($W$) relative to arithmetic mid-price $M = \frac{B + A}{2}$ and $\text{spread} = A - B$:
     $$W = M + I \cdot \frac{\text{spread}}{2} \implies W - M = I \cdot \frac{\text{spread}}{2}$$
2. **Level-1 Cont–Kukanov–Stoikov OFI + Z-Score**:
   - Across consecutive top-of-book snapshots $(P_t, V_t)$:
     $$e_{\text{bid}}(t) = \begin{cases} V_{\text{bid}}(t) & P_{\text{bid}}(t) > P_{\text{bid}}(t-1) \\ V_{\text{bid}}(t) - V_{\text{bid}}(t-1) & P_{\text{bid}}(t) = P_{\text{bid}}(t-1) \\ -V_{\text{bid}}(t-1) & P_{\text{bid}}(t) < P_{\text{bid}}(t-1) \end{cases}$$
     $$e_{\text{ask}}(t) = \begin{cases} -V_{\text{ask}}(t-1) & P_{\text{ask}}(t) > P_{\text{ask}}(t-1) \\ V_{\text{ask}}(t) - V_{\text{ask}}(t-1) & P_{\text{ask}}(t) = P_{\text{ask}}(t-1) \\ V_{\text{ask}}(t) & P_{\text{ask}}(t) < P_{\text{ask}}(t-1) \end{cases}$$
     $$\text{OFI}_t = e_{\text{bid}}(t) - e_{\text{ask}}(t)$$
   - Normalized in $O(1)$ via a rolling ring buffer (`ofi_zscore`).
3. **Volume-Synchronized VPIN (`VPINTracker`)**:
   - Aggregates trades into fixed-volume buckets $V$ over a rolling window of $N$ buckets, splitting oversized trades across multiple buckets with exact volume conservation.
   - Uses exact aggressor side when available, or **Bulk Volume Classification (BVC)** fallback:
     $$p_{\text{buy}} = \frac{1}{2}\left(1 + \operatorname{erf}\!\left(\frac{\Delta M}{\sigma_{\text{bvc}}\sqrt{2}}\right)\right)$$
   - Returns `(0.0, False)` during warmup (`buckets_completed < N`), and $\text{VPIN} = \frac{1}{N}\sum_{i=1}^{N} \frac{|V_i^{\text{buy}} - V_i^{\text{sell}}|}{V}$ once ready.
4. **Post-Fill Markouts (`MarkoutTracker`)**:
   - Tracks separate bid-fill and ask-fill EWMA markouts at horizons $\tau \in \{5, 20\}$ events:
     $$\text{markout} = \text{side} \cdot (M_{t+\tau} - P_{\text{fill}})$$

---

### Stage 3: Online Calibration (`src/calibrator.py`)
1. **O(1) EWMA Volatility ($\sigma$ in $\text{ticks}/\sqrt{\text{s}}$)**:
   $$v_{\text{inst}} = \frac{(M_t - M_{t-1})^2}{\Delta t}, \quad \sigma_t = \max\!\left(\sigma_{\min},\, \sqrt{\alpha v_{\text{inst}} + (1 - \alpha)\sigma_{t-1}^2}\right)$$
2. **Rolling Arrival Intensity $(A, k)$**:
   - Fits $\ln(\lambda(\delta)) = \ln(A) - k\,\delta$ via `@njit(cache=True)` `_fit_intensity_kernel`.
   - Guards against sparse depth bins ($< 3$ bins), degenerate variance, and non-positive slopes ($k \le 0$) by shrinking toward conservative priors $(A_0, k_0)$ and clamping to $[A_{\min}, A_{\max}]$ and $[k_{\min}, k_{\max}]$.

---

### Stage 4: Stationary GLFT Quoting Core (`src/glft_agent.py`)
- **Log-Space Numerical Stability**: Evaluates $(1 + x)^{1/x + 1}$ (where $x = \xi / k$) strictly in log-space inside `@njit(cache=True)` `_glft_quote_kernel`:
  $$\left(1 + x\right)^{\frac{1}{x} + 1} = \begin{cases} e & x < 10^{-9} \\ \exp\!\left(\left(\frac{1}{x} + 1\right)\ln(1 + x)\right) & x \ge 10^{-9} \end{cases}$$
- **GLFT Coefficients & Quote Synthesis**:
  - $c_1 = \frac{1}{\xi}\ln\!\left(1 + \frac{\xi}{k}\right)$ (or $\frac{1}{k}$ in simplified $\xi \to 0$ mode)
  - $c_2 = \sigma \sqrt{\frac{\gamma_{\text{eff}}}{2 A k}\left(1 + \frac{\xi}{k}\right)^{1 + k/\xi}}$
  - Fair price $P_{\text{fair}} = W + \operatorname{clip}(\alpha_{\text{OFI}} \cdot z_{\text{OFI}}, -0.5, 0.5)$ and toxicity-modulated $\gamma_{\text{eff}} = \gamma (1 + s_{\text{VPIN}} \cdot \text{VPIN})$.
  - Half-spreads include inventory skew $\pm c_2 q$ and asymmetric toxic-side widening from negative bid/ask markouts:
    $$\delta_{\text{bid}} = \max\!\left(0.05,\; c_1 + \frac{1}{2}c_2 + c_2 q + w_{\text{mk}} \cdot \text{adverse}_{\text{bid}} \cdot (1 + \text{VPIN})\right)$$
    $$\delta_{\text{ask}} = \max\!\left(0.05,\; c_1 + \frac{1}{2}c_2 - c_2 q + w_{\text{mk}} \cdot \text{adverse}_{\text{ask}} \cdot (1 + \text{VPIN})\right)$$

---

### Stage 5: Immutable Pre-Trade Risk Gate (`src/risk_gate.py`)
All quotes pass through `RiskGate.check(...)` before reaching the exchange:
- **Outward Tick Rounding**: `bid_tick = math.floor(bid_price_ticks)`, `ask_tick = math.ceil(ask_price_ticks)`, enforcing `bid_tick < ask_tick`.
- **Hard Inventory Cap ($|q| \le Q_{\max}$)**: Clips `bid_lots` to $\min(\text{size}, Q_{\max} - q)$ (0 when $q \ge Q_{\max}$) and `ask_lots` to $\min(\text{size}, Q_{\max} + q)$ (0 when $q \le -Q_{\max}$).
- **Throttle, Hysteresis & Kill-Switch**: Enforces `min_quote_interval_ns`, `hysteresis_ticks` (1-tick churn suppression), and a drawdown kill-switch (`max_drawdown_ticks`) with `cooldown_ns`.

---

## Project Structure

```text
yubi-challenge-adversarial-mm/
├── .agents/rules/quant-invariants.md  # Quantitative & numerical invariants
├── docs/LEARNING_LOG.md               # Bug diagnosis & audit log
├── src/
│   ├── types.py                       # Core int64 types & dataclasses
│   ├── lob.py                         # SoA FIFO OrderBook + @njit kernel
│   ├── signals.py                     # OBI, W, CKS OFI, VPIN, Markouts
│   ├── calibrator.py                  # EWMA sigma + @njit OLS (A, k)
│   ├── glft_agent.py                  # Log-space GLFT core + @njit kernel
│   ├── risk_gate.py                   # Immutable pre-trade risk validator
│   ├── arena.py                       # Multi-regime harness & baselines
│   ├── cli.py                         # CLI evaluation entrypoint
│   └── warmup.py                      # Offline @njit(cache=True) warm-up
├── tests/
│   ├── test_scaffold.py               # Smoke & contract tests
│   ├── test_lob.py                    # FIFO LOB, queue_ahead, latency tests
│   ├── test_signals.py                # Microstructure & VPIN conservation tests
│   ├── test_glft_and_risk.py          # GLFT log-space, calibrator, risk tests
│   └── test_stateful_invariants.py    # Hypothesis RuleBasedStateMachine (200x55)
├── Dockerfile                         # Pinned uv image + Numba build warm-up
├── Makefile                           # make test, make bench, make run
├── pyproject.toml                     # Python 3.12, numpy, numba, pytest, hypothesis
├── uv.lock                            # Locked dependency graph
└── SUBMISSION.md                      # 8-section Yubi technical report
```

---

## Quickstart & Commands

### Run Tests
```bash
uv run pytest -v
# or
make test
```

### Run Multi-Regime Evaluation
Evaluates `NaiveSymmetric`, `StaticAS`, and `AdaptiveGLFT` against Noise Traders, Momentum Sweepers, Informed Toxic Takers, and the Spooner–Savani Adaptive Adversary:
```bash
uv run python -m src.cli --seed 42 --regime all --events 2000
# or
make run
```

### Out-of-Sample Replay & Benchmark
```bash
# Replay CSV/JSONL feed
uv run python -m src.cli --seed 42 --input-feed path/to/feed.csv

# Extended 10,000-event benchmark
make bench
```

### Docker
```bash
docker build -t yubi-adversarial-mm .
docker run --rm yubi-adversarial-mm
```
