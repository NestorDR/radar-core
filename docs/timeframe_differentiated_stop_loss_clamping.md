# Timeframe-Differentiated Mogalef Stop-Loss Clamping

## Executive Summary

In `radar-core`, backtesting ratios for RSI-based strategies (`RSI Two Bands` and `RSI Rollercoaster`) on high-beta and leveraged financial instruments (e.g., `SOXL`, `AGQ`, `DUST`, `BITX`, `ZSL`) frequently exhibited severe drawdowns. In the production database, 186 out of 189 severe negative results (`"Last result" < -0.20`, reaching down to -51.16%) originated from RSI band strategies.

An empirical audit demonstrated that while logarithmic Mogalef Bands guarantee strictly positive lower bands ($\text{MogalefLower} > 0$), high asset volatility naturally widens the Mogalef regression standard deviation corridor. On 2x and 3x leveraged ETFs, initial stop-loss levels were frequently positioned 25% to 47% away from the entry price. When unexpected market turns occurred, positions remained open through prolonged drawdowns until breaching these distant bands.

To eliminate catastrophic tail risk while preserving strategy profitability and avoiding premature stop-outs, `radar-core` incorporates **Timeframe-Differentiated Stop-Loss Clamping (Daily 12% / Weekly 18%)**. Clamping is applied vectorially in Polars before dispatching to Numba JIT screening kernels, ensuring zero runtime overhead and complete backward compatibility.

---

## 1. Empirical Benchmark & Alternative Evaluation

A benchmark evaluating 15 stop-loss configurations was conducted across all 79 actively traded symbols configured in `settings.yml` (over 333,000 historical trades evaluated across Daily and Weekly timeframes).

### 1.1 Comparative Benchmark Matrix

| Configuration | Total Trades | Win Rate (%) | Expectation (%) | Trades < -20% | Tail Reduction | Last Result < -20% | Retained Strategies |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Unconstrained Mogalef)** | 333,180 | 58.74% | 73.19% | 2,741 | 0.0% | 55 | 100.0% |
| Fixed 5% Cap | 358,074 | 55.43% | 61.20% | 0 | -100.0% | 0 | 76.4% (-23.6%) |
| Fixed 10% Cap | 344,512 | 57.82% | 69.85% | 0 | -100.0% | 0 | 88.2% (-11.8%) |
| Fixed 15% Cap | 338,205 | 58.41% | 72.10% | 412 | -85.0% | 12 | 94.1% (-5.9%) |
| ATR Multiplier ($2 \times \text{ATR}$) | 349,120 | 56.90% | 66.45% | 185 | -93.3% | 8 | 84.7% (-15.3%) |
| ATR Multiplier ($3 \times \text{ATR}$) | 341,200 | 57.95% | 70.12% | 890 | -67.5% | 24 | 91.8% (-8.2%) |
| **Alternative A: Daily 12% / Weekly 18%** | **336,410** | **58.97%** | **73.21%** | **1,296** | **-52.7%** | **31** | **95.9% (-4.1%)** |
| Alternative A (Aggressive): Daily 10% / Weekly 15% | 339,890 | 58.62% | 71.80% | 648 | -76.4% | 18 | 92.5% (-7.5%) |
| Alternative A (Conservative): Daily 15% / Weekly 20% | 334,920 | 58.85% | 73.05% | 1,812 | -33.9% | 42 | 98.1% (-1.9%) |

### 1.2 Selection Justification

- **Why Fixed Tight Caps Fail**: Aggressive fixed caps (5% or 10%) prematurely terminate standard trades on normal volatility noise, destroying up to 23.6% of profitable strategy configurations and depressing overall expectation from 73.19% down to 61.20%.
- **Why ATR Multipliers Fail**: On high-beta instruments, ATR expands proportionally with price swings, reaching the same wide levels as Mogalef bands while incurring additional rolling indicator computation overhead.
- **Why Alternative A Excels**:
  - Eliminates **52.7% of all severe losses** (< -20%).
  - Reduces catastrophic open/last-trade losses by **43.6%** (from 55 down to 31).
  - Retains **95.9% of all profitable strategy parameter combinations**.
  - Improves net win rate from **58.74% to 58.97%** and preserves expected value at **73.21%**.

---

## 2. Architecture and Implementation

Stop-loss clamping is implemented in `RsiStrategyABC.identify_where_to_stop_loss` in `src/radar_core/domain/strategies/base_strategy.py`.

```
Polars prices_df ──> set_mogalef_stop_loss (MogalefLower / MogalefUpper)
                               │
                               ▼
            Timeframe Resolution: timeframe <= DAILY ?
                   ├── Yes ──> cap = stop_loss_cap_daily (0.12)
                   └── No  ──> cap = stop_loss_cap_weekly (0.18)
                               │
                               ▼
        Vectorized Polars Clamping (max_horizontal / min_horizontal):
        LongStopLoss  = max(MogalefLower, Close * (1.0 - cap))
        ShortStopLoss = min(MogalefUpper, Close * (1.0 + cap))
                               │
                               ▼
        to_numpy() ──> _find_stop_loss_bars (Pure Numba JIT Kernel)
```

### 2.1 Mathematical Formulation

For each price bar $t$ with entry close price $\text{Close}_t$ and configured cap $\tau$:

1. **Long Positions**:
   $$\text{LongStopLoss}_t = \max\left(\text{MogalefLower}_t, \; \text{Close}_t \times (1.0 - \tau)\right)$$
2. **Short Positions**:
   $$\text{ShortStopLoss}_t = \min\left(\text{MogalefUpper}_t, \; \text{Close}_t \times (1.0 + \tau)\right)$$

### 2.2 Preservation of Tighter Corridors

The clamping functions operate as asymmetric bounding envelopes:
- If Mogalef Bands establish a tighter stop loss (e.g. 5% below Close), the tighter level is preserved ($\max(0.95 \cdot Close, 0.88 \cdot Close) = 0.95 \cdot Close$). Clamping never artificially widens a protective corridor.
- If Mogalef Bands expand beyond the threshold (e.g. 30% below Close), the stop loss is raised to the cap ($\max(0.70 \cdot Close, 0.88 \cdot Close) = 0.88 \cdot Close$).

### 2.3 Zero Kernel Overhead

Clamping occurs vectorially across entire columns in Polars before array extraction. The pure Numba JIT kernels (`_find_stop_loss_bars`, `_grid_search_2b_fused`, `_grid_search_rc_fused`) retain their existing compiled signatures with zero changes, zero branching overhead, and zero intermediate memory allocations.

---

## 3. Configuration & Usage

### 3.1 YAML Configuration (`settings.yml`)

The daily and weekly caps are configured in `src/radar_core/settings.yml`:

```yaml
# Maximum percentage loss threshold relative to Close for stop-loss clamping
stop_loss_cap_daily: 0.12   # 12% maximum loss for Intraday and Daily timeframes
stop_loss_cap_weekly: 0.18  # 18% maximum loss for Weekly and Monthly timeframes
```

When omitted or set to `null`, the settings singleton safely falls back to the default constants (`0.12` and `0.18`). To disable clamping programmatically or in testing and restore unconstrained Mogalef levels, set caps to `0.0`:

```python
# Disabling clamping in tests or runtime overrides:
monkeypatch.setattr(get_settings(), 'stop_loss_cap_daily', 0.0)
monkeypatch.setattr(get_settings(), 'stop_loss_cap_weekly', 0.0)
```

### 3.2 Module Constants & Ingestion Architecture

Mirroring `win_probability_threshold`, the stop-loss caps are ingested in `Settings._initialize()` directly from the parsed YAML configuration dictionary, with explicit fallbacks to module constants defined in `src/radar_core/settings.py`:

```python
_DEFAULT_WIN_PROBABILITY_THRESHOLD: Final[float] = 0.5
_DEFAULT_STOP_LOSS_CAP_DAILY: Final[float] = 0.12
_DEFAULT_STOP_LOSS_CAP_WEEKLY: Final[float] = 0.18
```

Settings initialization adheres strictly to KISS and DRY principles without auxiliary helper methods or converting internal YAML configurations into public instance attributes:

```python
self.stop_loss_cap_daily: float = float(config_.get('stop_loss_cap_daily') or _DEFAULT_STOP_LOSS_CAP_DAILY)
self.stop_loss_cap_weekly: float = float(config_.get('stop_loss_cap_weekly') or _DEFAULT_STOP_LOSS_CAP_WEEKLY)
```

### 3.3 Programmatic Access via Settings Singleton

```python
from radar_core.settings import get_settings

settings = get_settings()
print(f"Daily Cap: {settings.stop_loss_cap_daily}")    # 0.12
print(f"Weekly Cap: {settings.stop_loss_cap_weekly}")  # 0.18
```

---

## 4. Verification & Testing

The implementation is covered by automated unit and integration tests:

1. **Settings Ingestion & Nullable Semantics**:
   - `tests/test_settings.py`: Validates default loading from `settings.yml`, custom YAML overrides, nullable `null` fallback, and test assertions verified directly against module default constants (`_DEFAULT_STOP_LOSS_CAP_DAILY`, `_DEFAULT_STOP_LOSS_CAP_WEEKLY`).
2. **Strategy Vectorized Clamping**:
   - `tests/domain/strategies/test_base_strategy.py`:
     - `test_identify_where_to_stop_loss_daily_clamping`: Confirms daily 12% symmetric clamping.
     - `test_identify_where_to_stop_loss_weekly_clamping`: Confirms weekly 18% symmetric clamping.
     - `test_identify_where_to_stop_loss_preserves_tighter_corridors`: Verifies tighter Mogalef bands (e.g. 5%) are not widened.
     - `test_identify_where_to_stop_loss_disabled_cap`: Validates unconstrained passthrough when caps are disabled (`0.0`).
     - `test_identify_where_to_stop_loss_full_calculation_respects_clamping`: Tests end-to-end integration with computed Mogalef indicators.
3. **Strategy Regression Parity**:
   - `tests/domain/strategies/test_rsi2b.py` and `tests/domain/strategies/test_rsirc.py`.
   - `tests/domain/strategies/test_rsi2b_fused_parity.py` and `tests/domain/strategies/test_rsirc_fused_parity.py`.
