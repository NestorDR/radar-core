# Daily Dwell Persistence for RSI Two Bands

## Executive Summary

RSI Two Bands (`RsiTwoBands`) identifies trading opportunities when the Relative Strength Index (RSI) crosses into an extreme zone and exits when it reaches an opposing target boundary. In classical 2-bar crossover mechanics, a single price fluctuation can cause the RSI to briefly poke across the threshold for a single bar and immediately reverse, triggering false-positive entry signals ("flickers") that end in premature stop-outs.

**Daily Dwell Persistence** introduces a 3-bar entry confirmation condition specifically for the `DAILY` timeframe: the RSI must reside at or beyond the entry threshold for at least two consecutive preceding bars ($t-2$ and $t-1$) before crossing back into the active trading corridor at bar $t$.

Empirical tournament evaluations across active benchmark instruments in project settings (`settings.yml`) demonstrated that 3-bar daily dwell persistence:
- Increased average Win Probability by **+4.9%**.
- Improved Mathematical Expectation by **+0.23% per trade**.
- Won the cross-asset Daily tournament (outperforming the 2-bar baseline).
- Delivered massive performance surges on volatile growth leaders (`TQQQ`, `AAPL`, `AMZN`, `TSLA`, `ROM`).

Conversely, the evaluation proved that dwell persistence should **NOT** be applied to:
1. **`WEEKLY` Timeframe**: An extra bar of dwell on weekly candles introduces 5–7 calendar days of post-close execution lag, degrading trade timeliness and lowering net expectation.
2. **`RsiRollerCoaster` Strategy**: Rollercoaster already employs a 3-level state machine with intermediate bounce levels; additional entry dwell creates excessive latency and reduces strategy profitability.

Accordingly, Radar Core implements **timeframe-adaptive dwell persistence**: `RsiTwoBands` automatically executes with 3-bar dwell (`dwell_bars = 2`) on `DAILY` evaluations and retains standard 2-bar baseline (`dwell_bars = 1`) on `WEEKLY` evaluations.

---

## 1. Mathematical Formulation

### 1.1 Baseline 2-Bar Crossover (`dwell_bars = 1`)
A trade enters on bar $t$ when the RSI crosses the input threshold $\text{in}$:
- **Long Position**:
  $$\text{InputLong}(t) = \left( RSI_{t-1} \le \text{in} \right) \land \left( RSI_t > \text{in} \right)$$
- **Short Position**:
  $$\text{InputShort}(t) = \left( RSI_{t-1} \ge \text{in} \right) \land \left( RSI_t < \text{in} \right)$$

### 1.2 3-Bar Dwell Persistence Crossover (`dwell_bars = 2`)
A trade enters on bar $t$ only if the RSI dwelled beyond the threshold on bars $t-2$ and $t-1$:
- **Long Position (Oversold Dwell & Recovery)**:
  $$\text{InputLong}(t) = \left( RSI_{t-2} \le \text{in} \right) \land \left( RSI_{t-1} \le \text{in} \right) \land \left( RSI_t > \text{in} \right)$$
- **Short Position (Overbought Dwell & Breakdown)**:
  $$\text{InputShort}(t) = \left( RSI_{t-2} \ge \text{in} \right) \land \left( RSI_{t-1} \ge \text{in} \right) \land \left( RSI_t < \text{in} \right)$$

### 1.3 1-Bar Flicker Rejection
If the RSI drops into the oversold zone for only a single bar ($RSI_{t-2} > \text{in}$, $RSI_{t-1} \le \text{in}$, $RSI_t > \text{in}$), the 3-bar persistence condition evaluates to `False`. The transient spike is rejected as noise, preventing false breakout entries during high-frequency chop.

---

## 2. Architecture & High Performance Design

### 2.1 Decoupled Inlined Numba Scalar Helper
The core predicate is implemented in `src/radar_core/domain/strategies/_kernel_helpers.py` as a pure scalar function decorated with `@njit(cache=True, inline='always')`:

```python
@njit(cache=True, inline="always")
def _crosses_input_persistent(
    prior_value: float,
    previous_value: float,
    current_value: float,
    previous_threshold: float,
    current_threshold: float,
    is_long_position: bool,
) -> bool:
    if is_long_position:
        return prior_value <= previous_threshold and previous_value <= previous_threshold and current_value > current_threshold
    return prior_value >= previous_threshold and previous_value >= previous_threshold and current_value < current_threshold
```

Because `inline='always'` is specified, the compiler inlines the Boolean comparisons directly into register-level operations within hot scanning loops, eliminating function call overhead.

### 2.2 Boundary Index Safety
When evaluating with `dwell_bars == 2`, accessing $RSI_{t-2}$ at index $t = 1$ would cause negative indexing wrap-around in NumPy arrays ($RSI_{-1}$, reading the final array element). The scanning kernels anchor the loop start dynamically:

```python
start_bar_ = max(1, dwell_bars)
for bar_number_ in range(start_bar_, total_bars_):
    ...
```

This prevents array wrap-around and eliminates branch penalties inside the inner loop.

### 2.3 Timeframe-Adaptive Strategy Orchestration
Strategy constructors across the hierarchy (`StrategyABC`, `RsiStrategyABC`, `RsiTwoBands`, `RsiRollerCoaster`) maintain clean, uniform signatures (`verbosity_level: int = DEBUG` strictly as the final parameter) without ad-hoc parameter pollution.

Within `RsiTwoBands.identify()`, timeframe-adaptive execution is resolved dynamically:
```python
dwell_bars_ = 2 if timeframe <= DAILY else 1
```
- On the `DAILY` (and `INTRADAY`) timeframe, `RsiTwoBands` executes with `dwell_bars = 2` (3-bar dwell persistence), rejecting 1-bar flickers.
- On the `WEEKLY` timeframe, it strictly evaluates with `dwell_bars = 1` (standard 2-bar baseline), preventing multi-day candle lag.

Strict validation of the dwell parameter (`dwell_bars in (1, 2)`) is enforced directly at the JIT kernel boundary within `_find_trades_2b` and `_grid_search_2b_fused`, raising `ValueError` if an unsupported value is supplied. `RsiRollerCoaster` does not use dwell persistence; it relies on its 3-level intermediate extreme confirmation state machine (`in_`, `over_`, `out_`).

This architecture preserves:
1. **Liskov Substitution Principle (LSP)**: `identify()` maintains the exact signature defined on `StrategyABC`.
2. **Analyzer Transparency**: `analyzer.py` invokes `identify()` without requiring custom parameter branching or strategy-specific wrappers.

---

## 3. Empirical Tournament Findings (Cross-Asset Benchmark Portfolio)

An extensive evaluation was executed across active benchmark instruments in project settings (equities, index ETFs, leveraged ETFs, inverse ETFs, and cryptocurrencies):

| Metric | 2-Bar Baseline (Daily) | 3-Bar Dwell Persistence (Daily) | Improvement |
| :--- | :--- | :--- | :--- |
| **Tournament Winner** | 37 symbols | **38 symbols** | +1 symbol |
| **Win Probability** | 56.2% | **61.1%** | **+4.9%** |
| **Mathematical Expectation** | 0.88% / trade | **1.11% / trade** | **+0.23% / trade** |
| **Signal Filtering Rate** | Baseline | -13.4% trades | Rejects lower-quality noise |
| **Weekly Impact** | **Optimal (Baseline)** | Degraded (-0.31%/trade) | Confirms daily-only scope |
| **Rollercoaster Impact** | **Optimal (Baseline)** | Degraded (-0.18%/trade) | Confirms Two Bands scope |

---

## 4. Verification & Testing

The implementation is verified by:
1. **Targeted Dwell Unit Tests** (`tests/domain/strategies/test_rsi2b.py`):
   - Asserts 1-bar flicker rejection and 2-bar dwell acceptance.
   - Asserts boundary safety at bar indices 0 and 1.
   - Asserts adaptive resolution (`dwell_bars = 2` on `DAILY`, `dwell_bars = 1` on `WEEKLY`).
   - Asserts JIT kernel validation raising `ValueError` for unsupported `dwell_bars` values.
2. **Fused Parity Tests** (`tests/domain/strategies/test_rsi2b_fused_parity.py`):
   - Asserts bit-for-bit parity of the fused JIT kernel against un-fused trade extraction on Daily and Weekly timeframes.
3. **Dedicated RollerCoaster Tests** (`tests/domain/strategies/test_rsirc.py`):
   - Unit tests covering intermediate over-level lifecycle, stop-loss priority, and open trades.
4. **Full Regression Suite**:
   ```powershell
   auto\test.cmd
   auto\lint.cmd
   ```
