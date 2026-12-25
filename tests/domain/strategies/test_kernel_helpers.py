# tests/domain/strategies/test_kernel_helpers.py

# --- Third Party Libraries ---
import pytest

# --- App modules ---
from radar_core.domain.strategies._kernel_helpers import (
    _calculate_trade_pnl,
    _crosses_input,
    _crosses_input_persistent,
    _crosses_output,
    _crosses_over_level,
    _finalize_screening_metrics,
    _is_better_candidate,
    _is_profitable_candidate,
    _mark_to_market_bar,
)


@pytest.mark.parametrize(
    ('prev_val', 'curr_val', 'prev_th', 'curr_th', 'is_long', 'expected'),
    [
        (60.0, 60.0, 60.0, 60.0, True, False),
        (60.0, 60.1, 60.0, 60.0, True, True),
        (60.0, 59.9, 60.0, 60.0, False, True),
        (60.0, 60.0, 60.0, 60.0, False, False),
    ],
    ids=['long_equal', 'long_cross_above', 'short_cross_below', 'short_equal'],
)
def test_crosses_input_preserves_long_short_boundaries(
    prev_val: float, curr_val: float, prev_th: float, curr_th: float, is_long: bool, expected: bool
) -> None:
    """
    GIVEN values at and around an entry threshold.
    WHEN the shared entry predicate is evaluated for long and short positions.
    THEN strict current and inclusive previous boundaries are preserved.
    """
    assert _crosses_input(prev_val, curr_val, prev_th, curr_th, is_long) is expected


@pytest.mark.parametrize(
    ('prior', 'previous', 'current', 'is_long', 'expected'),
    [
        # Long: prior <= in_ AND previous <= in_ AND current > in_
        (60.0, 60.0, 60.1, True, True),
        (55.0, 58.0, 62.0, True, True),
        # 1-bar flicker rejected: prior was above the threshold
        (60.1, 59.9, 60.1, True, False),
        # Equality boundary: current must be strictly above
        (60.0, 60.0, 60.0, True, False),
        # Short: prior >= in_ AND previous >= in_ AND current < in_
        (60.0, 60.0, 59.9, False, True),
        (65.0, 62.0, 58.0, False, True),
        # 1-bar flicker rejected: prior was below the threshold
        (59.9, 60.1, 59.9, False, False),
        # Equality boundary: current must be strictly below
        (60.0, 60.0, 60.0, False, False),
    ],
    ids=[
        'long_dwell_cross', 'long_dwell_cross_deep', 'long_flicker_rejected', 'long_equal_current',
        'short_dwell_cross', 'short_dwell_cross_deep', 'short_flicker_rejected', 'short_equal_current',
    ],
)
def test_crosses_input_persistent_requires_two_bar_dwell(
    prior: float, previous: float, current: float, is_long: bool, expected: bool
) -> None:
    """
    GIVEN values at t-2, t-1, and t around an entry threshold of 60.
    WHEN the persistent entry predicate is evaluated for long and short positions.
    THEN 1-bar flickers are rejected, 2-bar dwell periods are accepted, and equality boundaries are excluded.
    """
    assert _crosses_input_persistent(prior, previous, current, 60.0, 60.0, is_long) is expected


@pytest.mark.parametrize(
    ('prev_val', 'curr_val', 'prev_th', 'curr_th', 'is_long', 'expected'),
    [
        (12.0, 10.0, 11.0, 11.0, True, True),
        (10.0, 12.0, 11.0, 11.0, False, True),
        (11.0, 10.0, 11.0, 11.0, True, False),
    ],
    ids=['long_cross_below', 'short_cross_above', 'long_start_at_threshold'],
)
def test_crosses_output_supports_dynamic_thresholds(
    prev_val: float, curr_val: float, prev_th: float, curr_th: float, is_long: bool, expected: bool
) -> None:
    """
    GIVEN values compared with different previous and current thresholds.
    WHEN the shared exit predicate is evaluated.
    THEN moving-average-style threshold crossings use the expected boundaries.
    """
    assert _crosses_output(prev_val, curr_val, prev_th, curr_th, is_long) is expected


@pytest.mark.parametrize(
    ('prev_rsi', 'curr_rsi', 'level', 'is_long', 'expected'),
    [
        (79.0, 80.0, 80.0, True, True),
        (80.0, 80.0, 80.0, True, False),
        (81.0, 80.0, 80.0, False, True),
    ],
    ids=['long_cross_up', 'long_equal_previous', 'short_cross_down'],
)
def test_crosses_over_level_preserves_rollercoaster_boundaries(
    prev_rsi: float, curr_rsi: float, level: float, is_long: bool, expected: bool
) -> None:
    """
    GIVEN RSI values around an intermediate RollerCoaster level.
    WHEN the shared over-level predicate is evaluated.
    THEN inclusive current and strict previous boundaries are preserved.
    """
    assert _crosses_over_level(prev_rsi, curr_rsi, level, is_long) is expected


def test_calculate_trade_pnl_applies_commission() -> None:
    """
    GIVEN an entry price, an exit price, a direction, and a commission percentage.
    WHEN _calculate_trade_pnl is evaluated.
    THEN the net PnL matches the expected commission-adjusted value.
    """
    assert _calculate_trade_pnl(100.0, 110.0, 1.0, 0.01) == 7.9


def test_finalize_screening_metrics_derives_probabilities_and_expectation() -> None:
    """
    GIVEN two signals with one winning trade and one losing trade.
    WHEN _finalize_screening_metrics is evaluated.
    THEN net profit, probabilities, average percentages, and expectation match the expected formulas.
    """
    (
        net_profit_,
        win_probability_,
        loss_probability_,
        average_win_percentage_,
        average_loss_percentage_,
        expected_percentage_,
    ) = _finalize_screening_metrics(2, 100.0, 10.0, 1, -2.0, 1, 0.10, -0.02)

    assert net_profit_ == 0.08
    assert win_probability_ == 0.5
    assert loss_probability_ == 0.5
    assert average_win_percentage_ == 0.10
    assert average_loss_percentage_ == -0.02
    assert expected_percentage_ == pytest.approx(0.04)


@pytest.mark.parametrize(
    ('win_probability', 'win_probability_threshold', 'expected'),
    [
        (0.50, 0.50, True),
        (0.49, 0.50, False),
        (0.50, 0.51, False),
    ],
    ids=['at_threshold', 'below_threshold', 'below_stricter_threshold'],
)
def test_is_profitable_candidate_applies_inclusive_win_probability_threshold(
    win_probability: float, win_probability_threshold: float, expected: bool
) -> None:
    """
    GIVEN a candidate with positive net profit and expectation.
    WHEN _is_profitable_candidate is evaluated against a win probability threshold.
    THEN candidates at or above the threshold are profitable and those below are rejected.
    """
    assert _is_profitable_candidate(0.08, 0.04, win_probability, win_probability_threshold) is expected


@pytest.mark.parametrize(
    ('candidate', 'best', 'expected'),
    [
        ((0.08, 0.04), (0.07, 0.05), True),
        ((0.08, 0.04), (0.08, 0.04), False),
    ],
    ids=['higher_net_profit_wins', 'identical_candidate_is_not_better'],
)
def test_is_better_candidate_ranks_by_net_profit_and_expectation(
    candidate: tuple[float, float], best: tuple[float, float], expected: bool
) -> None:
    """
    GIVEN a candidate and the current best candidate, each with net profit and expectation.
    WHEN _is_better_candidate is evaluated.
    THEN only a strictly better candidate replaces the current best.
    """
    assert _is_better_candidate(*candidate, *best) is expected


@pytest.mark.parametrize(
    ('output_bar', 'total_bars', 'expected'),
    [
        (2, 3, 2),
        (3, 3, 2),
    ],
    ids=['valid_output_bar', 'future_marker_clamped_to_last_bar'],
)
def test_mark_to_market_bar_resolves_future_marker(output_bar: int, total_bars: int, expected: int) -> None:
    """
    GIVEN a trade output bar that is either valid or the future marker equal to the bar count.
    WHEN _mark_to_market_bar is evaluated.
    THEN the valid bar is kept and the future marker resolves to the last valid price-bar index.
    """
    assert _mark_to_market_bar(output_bar, total_bars) == expected
