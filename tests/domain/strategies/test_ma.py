# tests/domain/strategies/test_ma.py

# --- Python Standard Library ---
from collections.abc import Callable
from unittest.mock import MagicMock

# --- Third Party Libraries ---
import numpy as np
import polars as pl

# --- App modules ---
from radar_core.domain.strategies import MovingAverage
from radar_core.domain.strategies.ma import _find_trades_sma
from radar_core.domain.technical import RSI
from radar_core.helpers.constants import DAILY, RSI_SMA, SMA, WEEKLY
from radar_core.helpers.datetime_helper import to_weekly_timeframe
from tests.constants import SPY


def test_find_trades_sma_buffer_preallocation_multiple_trades() -> None:
    """
    GIVEN price data containing two independent completed long trades across SMA(3).
    WHEN _find_trades_sma evaluates period 3.
    THEN both input and output bars are correctly populated into pre-allocated NumPy buffers.
    """
    values_ = np.array(
        [10.0, 10.0, 10.0, 12.0, 14.0, 8.0, 6.0, 12.0, 15.0, 7.0],
        dtype=np.float64,
    )

    input_bar_numbers_, output_bar_numbers_ = _find_trades_sma(
        values_,
        3,
        True,
        len(values_),
    )

    assert isinstance(input_bar_numbers_, np.ndarray)
    assert isinstance(output_bar_numbers_, np.ndarray)
    assert input_bar_numbers_.tolist() == [3, 7]
    assert output_bar_numbers_.tolist() == [5, 9]


def test_find_trades_sma_handles_leading_nans() -> None:
    """
    GIVEN an indicator series with leading NaNs (e.g. RSI) and a period of 3.
    WHEN _find_trades_sma evaluates crossovers.
    THEN the kernel skips leading NaNs, calculates running sum over valid window, and generates signals.
    """
    values_ = np.array(
        [np.nan, np.nan, 10.0, 10.0, 10.0, 15.0, 5.0],
        dtype=np.float64,
    )

    input_bar_numbers_, output_bar_numbers_ = _find_trades_sma(
        values_,
        3,
        True,
        len(values_),
    )

    assert input_bar_numbers_.tolist() == [5]
    assert output_bar_numbers_.tolist() == [6]


def test_moving_average_identify_sma_daily_execution(
    frozen_spy_prices: pl.DataFrame,
    capture_persisted_ratios: Callable[[MovingAverage], MagicMock],
) -> None:
    """
    GIVEN real SPY daily price data.
    WHEN MovingAverage.identify is executed for SMA with pre-allocated buffers and no win probability threshold.
    THEN positive ratios are persisted.
    """
    df_ = frozen_spy_prices.clone()
    close_prices_ = df_['Close'].to_numpy()

    strategy_ = MovingAverage(SMA, 'Close', 'Sma', min_period=8, max_period=50)
    mock_persist_ = capture_persisted_ratios(strategy_)

    strategy_.identify(SPY, DAILY, False, df_, close_prices_, 0.0)

    assert mock_persist_.called
    positive_ratios_ = mock_persist_.call_args[0][0]

    assert len(positive_ratios_) > 0
    assert all(r_.win_probability > 0.0 for r_ in positive_ratios_)


def test_moving_average_identify_rsi_sma_weekly_execution(
    frozen_spy_prices: pl.DataFrame,
    capture_persisted_ratios: Callable[[MovingAverage], MagicMock],
) -> None:
    """
    GIVEN real SPY weekly price data with RSI indicator.
    WHEN MovingAverage.identify is executed for RSI(14) SMA with pre-allocated buffers.
    THEN positive ratios are evaluated and persisted without error.
    """
    weekly_df_ = to_weekly_timeframe(frozen_spy_prices.clone())
    weekly_df_ = weekly_df_.with_columns(
        pl.arange(0, pl.len(), eager=False).cast(pl.Int32).alias('BarNumber')
    )
    weekly_df_ = RSI(weekly_df_)

    close_prices_ = weekly_df_['Close'].to_numpy()

    strategy_ = MovingAverage(RSI_SMA, 'Rsi', 'RsiSma', min_period=8, max_period=50)
    mock_persist_ = capture_persisted_ratios(strategy_)

    strategy_.identify(SPY, WEEKLY, False, weekly_df_, close_prices_, 0.0)

    assert mock_persist_.called
    positive_ratios_ = mock_persist_.call_args[0][0]

    assert len(positive_ratios_) > 0
    assert all(r_.win_probability > 0.0 for r_ in positive_ratios_)


def test_moving_average_identify_sma_daily_filters_by_win_probability_threshold(
    frozen_spy_prices: pl.DataFrame,
    capture_persisted_ratios: Callable[[MovingAverage], MagicMock],
) -> None:
    """
    GIVEN real SPY daily price data where SMA setups have win probabilities between 0.30 and 0.41.
    WHEN MovingAverage.identify is executed with win_probability_threshold=0.0 and then with 0.35.
    THEN the 0.35 run persists only setups with win_probability >= 0.35 and fewer setups than the unfiltered run.
    """
    close_prices_ = frozen_spy_prices['Close'].to_numpy()

    unfiltered_strategy_ = MovingAverage(SMA, 'Close', 'Sma', min_period=8, max_period=50)
    unfiltered_persist_ = capture_persisted_ratios(unfiltered_strategy_)
    unfiltered_strategy_.identify(SPY, DAILY, False, frozen_spy_prices.clone(), close_prices_, 0.0)
    unfiltered_ratios_ = unfiltered_persist_.call_args[0][0]

    filtered_strategy_ = MovingAverage(SMA, 'Close', 'Sma', min_period=8, max_period=50)
    filtered_persist_ = capture_persisted_ratios(filtered_strategy_)
    filtered_strategy_.identify(SPY, DAILY, False, frozen_spy_prices.clone(), close_prices_, 0.35)
    filtered_ratios_ = filtered_persist_.call_args[0][0]

    assert len(filtered_ratios_) > 0
    assert all(r_.win_probability >= 0.35 for r_ in filtered_ratios_)
    assert len(filtered_ratios_) < len(unfiltered_ratios_)
