# Logarithmic Scale Mogalef Bands

## Executive Summary

Mogalef Bands are a technical indicator developed by French trader Eric Lefort that establishes a dynamic volatility corridor (stepped support and resistance bands) projected from a weighted typical price. In Radar Core, Mogalef Bands provide the foundation for risk management in the `RSI Two Bands` and `RSI Rollercoaster` strategies: the lower band (`MogalefLower`) acts as `LongStopLoss`, and the upper band (`MogalefUpper`) acts as `ShortStopLoss`.

Under the classical linear calculation, high-volatility assets and decaying inverse/leveraged ETFs (e.g., `DUST`, `SOXS`) experience standard deviations that exceed the linear regression price value itself ($E \gg F$). This causes the lower band to collapse into negative numbers (e.g., $-2,000,000$ in TradingView, $-127,960.58$ in Python on `DUST` weekly). Because real asset prices are bounded below by zero ($P \ge 0$), the downside breakout condition is mathematically impossible to satisfy. The corridor becomes permanently frozen for years, and long positions lose all stop-loss protection.

Refactoring Mogalef Bands to a **scale-invariant logarithmic calculation** ($\ln(CP)$) guarantees strictly positive bands ($\text{MogalefLower} > 0$), restores active corridor stepping across multi-order-of-magnitude price changes, and prevents catastrophic unhedged drawdowns.

---

## 1. Root Cause: The Linear Scale Breakdown

### 1.1 Classic Formula
The classical Mogalef Bands algorithm operates in linear dollar space:
1. **Weighted Typical Price ($CP$)**:
   $$CP = \frac{Open + High + Low + 2 \times Close}{5}$$
2. **Linear Regression ($F$)**:
   $$F = \text{LINEARREG}(CP, \text{period\_reg})$$
3. **Standard Deviation ($E$)**:
   $$E = \text{STDDEV}(F, \text{period\_dev})$$
4. **Stepped Corridor Bounds**:
   $$\text{Upper} = F + \text{multiplier} \times E$$
   $$\text{Lower} = F - \text{multiplier} \times E$$
5. **Breakout Condition**:
   Levels hold horizontally until $F > \text{Upper}$ or $F < \text{Lower}$, at which point a new corridor is anchored around the current $F$.

### 1.2 Failure on Decaying Assets (e.g. DUST ETF)
Inverse and leveraged ETFs undergo continuous reverse splits to remain above exchange minimum listing requirements. Over long backtesting horizons (e.g. 10–12 years in `propose_start_dt`), split-adjusted historical prices decay from hundreds of thousands or millions of dollars down to tens of dollars:

```
2015-07-27: DUST Close = $3,645,025.00
... massive decay ...
2016-02-08: DUST Close = $  537,251.06  -->  Regression F = $608,768, StdDev E = $491,152
```

When evaluated with `multiplier = 1.5`:
$$\text{Lower} = 608,768 - 1.5 \times 491,152 = -127,960.58$$

### 1.3 The "Trapped Corridor" Defect
Once $\text{Lower} \le 0$:
1. **Impossible Downside Reset**: Asset prices cannot be negative ($P \ge 0$). Thus, $F < \text{Lower}$ ($F < -127,960$) is impossible.
2. **Impossible Upside Reset**: For $F > \text{Upper}$ ($F > 1,343,818$) to trigger when price drops to $35.00$, the asset would require a $+3,800,000\%$ surge.
3. **Permanent Freezing**: The corridor never resets. On `DUST` weekly, the lower band remained at $-127,960.58$ for **553 consecutive weeks (over 10.5 years)**.
4. **Risk Failure**: `LongStopLoss` was set to $-127,960.58$. Long trades never stopped out, defeating the strategy's risk management architecture.

---

## 2. Mathematical Formulation: Logarithmic Mogalef Bands

Financial asset returns and volatility operate multiplicatively (percentage scale), not additively. Evaluating Mogalef Bands in natural logarithmic space achieves complete scale-invariance:

```
Price Space (OHLC) ──> Typical Price (CP) ──> ln(CP) ──> TA-Lib Linear Regression ──> TA-Lib StdDev
                                                                                           │
                                                                                           ▼
Price Space Output <── exp(Upper/Lower) <── Stepped Corridor Loop (Numba JIT Kernel) <─────┘
```

### 2.1 Step-by-Step Algorithm
1. **Log-Typical Price**:
   $$y_t = \ln(CP_t) = \ln\left(\frac{Open_t + High_t + Low_t + 2 \times Close_t}{5}\right)$$
   *(Strictly evaluated when all typical prices are positive: $CP_t > 0$).*
2. **Log-Linear Regression ($F_{\log}$)**:
   $$F_{\log} = \text{LINEARREG}(y, \text{period\_reg})$$
3. **Log-Standard Deviation ($E_{\log}$)**:
   $$E_{\log} = \text{STDDEV}(F_{\log}, \text{period\_dev})$$
4. **Stepped Corridor in Log Space**:
   On initialization or when $F_{\log} > \text{Upper}_{\log}$ or $F_{\log} < \text{Lower}_{\log}$:
   $$\text{Upper}_{\log} = F_{\log} + \text{multiplier} \times E_{\log}$$
   $$\text{Lower}_{\log} = F_{\log} - \text{multiplier} \times E_{\log}$$
5. **Projection Back to Price Space**:
   $$\text{MogalefUpper} = \exp(\text{Upper}_{\log}) = \exp(F_{\log}) \cdot \exp(\text{multiplier} \times E_{\log})$$
   $$\text{MogalefLower} = \exp(\text{Lower}_{\log}) = \exp(F_{\log}) \cdot \exp(-\text{multiplier} \times E_{\log})$$

### 2.2 Automatic Linear Fallback for Assets with Non-Positive Prices
Financial assets that can physically settle negative (such as NYMEX Crude Oil futures `CL=F` on April 20, 2020 at -$37.63 due to storage limits) cannot follow a geometric/lognormal model, as $\ln(x)$ is undefined for $x \le 0$. Under standard financial theory, such instruments follow the normal/linear (Bachelier) model.

Attempting to mask non-positive prices with `np.nan` in log space introduced a critical failure mode: TA-Lib's C implementation of `talib.STDDEV` (`ta_STDDEV.c` / `ta_VAR.c`) uses a sliding running-sum accumulator (`periodTotal1 += tempReal`). When a `NaN` enters the accumulator, IEEE 754 arithmetic corrupts the running sum to `NaN`. Because the trailing window subtraction (`periodTotal1 -= trailingReal`) cannot clear `NaN`, the accumulator never recovers, causing every subsequent bar in the dataset (over 1,600 consecutive trading sessions on `USOIL`) to output `NaN`. Downstream, this caused `get_current_indicators()` to evaluate `float(None)`, crashing the analyzer with a `TypeError`.

To resolve this, `MogalefBands` evaluates `use_log_scale_ = log_scale and not np.any(typical_price_ <= 0.0)`. If any typical price in the series is non-positive, execution automatically falls back to linear price space (`log_scale=False`). This ensures:
1. Zero `NaN` values are ever passed to `talib.LINEARREG` or `talib.STDDEV`.
2. TA-Lib's C accumulator remains completely healthy across all subsequent bars.
3. The stepped corridor adapts dynamically in linear price space without artificial volatility inflation.

---

## 3. Key Properties and Empirical Verification

| Metric / Property | Linear Mogalef (`log_scale=False`) | Logarithmic Mogalef (`log_scale=True`) | Benefit |
| :--- | :--- | :--- | :--- |
| **Physical Bound** | Lower band can be negative ($< 0$) | $\text{Lower} > 0$ strictly ($\exp(x) > 0$) | Impossible to have negative stop-loss |
| **DUST Weekly (Recent Lower)** | **-$127,960.58** | **$30.02** (for Close $35.69) | Realistic ~15.9% weekly stop loss |
| **DUST Weekly Trapped Weeks** | **553 weeks** (frozen since Feb 2016) | **0 weeks** (54 active corridor resets) | Continuous dynamic risk adaptation |
| **SOXS Daily (Recent Lower)** | **-$2,416.73** (77 negative bars) | **$17.04** (for Close $51.73) | Eliminates reverse-split distortion |
| **SPY Parity (Daily)** | Baseline | **< 0.10% difference** | Zero distortion on standard equities |
| **AAPL Parity (Weekly)** | Baseline | **< 1.75% difference** | Preserves core technical behavior |
| **Decoupled JIT Kernel** | Reused directly | Reused directly | Pure NumPy arrays, zero heap allocation |

---

## 4. Operational Usage & Configuration

### 4.1 Python API (`MogalefBands`)
In `src/radar_core/domain/technical/volatility.py`:

```python
from radar_core.domain.technical import MogalefBands

# Default execution: logarithmic scale enabled
prices_df = MogalefBands(
    prices_df,
    period_reg=3,
    period_dev=7,
    multiplier=2.0,
    log_scale=True,  # Default
)

# Legacy linear execution (for backward compatibility / benchmarking)
legacy_df = MogalefBands(
    prices_df,
    period_reg=3,
    period_dev=7,
    multiplier=2.0,
    log_scale=False,
)
```

### 4.2 TradingView Pine Script Parity
In `docs/trading-view/standard_mogalef_bands.pine`:
- Exposes `useLogScale = input.bool(true, "Logarithmic Scale (Prevents Negative Bands)", group = "Basic Settings")`.
- When checked (default), computes `math.log(typicalPrice)` and plots `math.exp()` of active levels.
- Eliminates the visual collapse where the lower band plunges below zero and flattens out for years.

### 4.3 Strategy Stop-Loss Clamping Integration
While logarithmic scale guarantees `MogalefLower > 0`, extreme volatility on leveraged instruments (e.g. 2x/3x ETFs) can expand the regression standard deviation corridor 25% to 47% away from the entry price. To prevent catastrophic single-trade drawdowns, `RsiStrategyABC.identify_where_to_stop_loss` applies **Timeframe-Differentiated Stop-Loss Clamping**:
- Long: $\text{LongStopLoss} = \max(\text{MogalefLower}, \; \text{Close} \times (1.0 - \tau))$
- Short: $\text{ShortStopLoss} = \min(\text{MogalefUpper}, \; \text{Close} \times (1.0 + \tau))$
where $\tau = 0.12$ on Daily frames and $\tau = 0.18$ on Weekly frames. Tighter Mogalef corridors are strictly preserved. See [Timeframe-Differentiated Stop-Loss Clamping](file:///docs/timeframe_differentiated_stop_loss_clamping.md) for full details and empirical benchmarks.

---

## 5. Verification & Testing

Automated testing validates:
1. **Warmup & Schema**: Initial warmup rows evaluate to null; output DataFrame contains exactly `MogalefUpper` and `MogalefLower` columns of type `Float64`.
2. **Stepping Parity**: Corridor levels hold inside bands and reset upon breakout under both `log_scale=True` and `log_scale=False`.
3. **Decay Resilience**: On price collapse series (e.g. 1000 down to 10), linear scale produces negative values and freezes, while logarithmic scale guarantees strictly positive values and active downward stepping.
4. **Regression Commands**:
   - Run volatility unit tests: `auto\test.cmd tests\domain\technical\test_volatility.py`
   - Run base strategy stop-loss tests: `auto\test.cmd tests\domain\strategies\test_base_strategy.py`

