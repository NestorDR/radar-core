# tests/infrastructure/test_price_provider.py

# --- Python Standard Library ---
from datetime import date, datetime, timedelta, timezone, tzinfo
import os
from pathlib import Path
from typing import Final
from unittest.mock import patch
from zoneinfo import ZoneInfo

# --- Third Party Libraries ---
import pandas as pd
import polars as pl
import pytest

# --- App modules ---
from radar_core.helpers.constants import ORDERED_PRICE_COLS
from radar_core.infrastructure.price_cache import PriceCache, PriceCacheMetadata
from radar_core.infrastructure.price_provider import PriceProvider
from radar_core.infrastructure.security_repository import SecurityRepository
from radar_core.settings import Settings
from tests.constants import BTC_USD, QQQ, SPY


def _make_mock_yfinance_df(tickers: list[str],
                           dates: pd.DatetimeIndex | None = None,
                           close_vals: list[float] | None = None) -> pd.DataFrame:
    """
    Helper to construct a mock MultiIndex DataFrame matching yfinance download structure.

    :param tickers: List of provider ticker strings.
    :param dates: Optional DatetimeIndex for the rows.
    :param close_vals: Optional list of close price floats.

    :return: Formatted pandas DataFrame with MultiIndex columns.
    """
    if dates is None:
        dates = pd.date_range('2026-01-02', periods=3, freq='B', name='Date')
    periods_ = len(dates)
    data_ = {}
    for ticker_ in tickers:
        data_[(ticker_, 'Open')] = [100.0 + i_ for i_ in range(periods_)]
        data_[(ticker_, 'High')] = [105.0 + i_ for i_ in range(periods_)]
        data_[(ticker_, 'Low')] = [99.0 + i_ for i_ in range(periods_)]
        data_[(ticker_, 'Close')] = close_vals if close_vals is not None else [103.0 + i_ for i_ in range(periods_)]
        data_[(ticker_, 'Volume')] = [100000 + i_ * 10000 for i_ in range(periods_)]

    df_ = pd.DataFrame(data_, index=dates)
    df_.columns = pd.MultiIndex.from_tuples(df_.columns)
    return df_


def _make_cache_df(dates: list[date], closes: list[float], symbol: str = SPY) -> pl.DataFrame:
    """
    Builds a single-symbol OHLCV frame shaped like the data PriceCache stores.

    :param dates: Session dates of the rows.
    :param closes: Close price per row; High and Low are derived around it.
    :param symbol: Value written to the Symbol column.
    :return: Polars DataFrame with Date as pl.Date and Symbol as Categorical.
    """
    rows_ = len(dates)
    return pl.DataFrame({
        'Date': dates,
        'Open': closes,
        'High': [close_ + 1.0 for close_ in closes],
        'Low': [close_ - 1.0 for close_ in closes],
        'Close': closes,
        'Volume': [1000] * rows_,
        'Symbol': [symbol] * rows_,
    }).with_columns([
        pl.col('Date').cast(pl.Date),
        pl.col('Symbol').cast(pl.Categorical),
    ])


def _make_cache_metadata(
        provider: PriceProvider,
        session_date: str,
        updated_at_utc: str,
        symbol_to_ticker: dict[str, str] | None = None,
        generation_id: str = 'generation-1',
) -> PriceCacheMetadata:
    """
    Builds a complete cache metadata snapshot anchored to the provider start date.

    :param provider: Provider whose start_date is recorded in the snapshot.
    :param session_date: Trading session the cache belongs to (YYYY-MM-DD).
    :param updated_at_utc: ISO-8601 UTC timestamp of the cache generation.
    :param symbol_to_ticker: Symbol to provider-ticker mapping; defaults to SPY only.
    :param generation_id: Identifier of the cache generation.
    :return: Complete PriceCacheMetadata instance.
    """
    return PriceCacheMetadata(
        symbol_to_ticker=symbol_to_ticker if symbol_to_ticker is not None else {SPY: SPY},
        start_date=str(provider.start_date),
        session_date=session_date,
        generation_id=generation_id,
        is_complete=True,
        updated_at_utc=updated_at_utc,
    )


_MARKET_TIMEZONE: Final[tzinfo] = ZoneInfo('America/New_York')
_CACHE_ENV_BY_SETTING: Final[dict[str, str]] = {
    'enabled': 'RADAR_PRICE_CACHE_ENABLED',
    'ignore': 'RADAR_PRICE_CACHE_IGNORE',
    'write': 'RADAR_PRICE_CACHE_WRITE',
}


def _provider_with_cache(
        tmp_path: Path,
        environment: str | None = None,
        settings_override: dict[str, bool] | None = None,
) -> tuple[PriceProvider, PriceCache]:
    """
    Builds a PriceProvider through its constructor with its price cache pointing to a temporary directory.

    Configuration is supplied as environment variables while the constructor runs, so RADAR_ENV stays 'test'
    and the .env file is not loaded. The application environment is then set on the public app_environment
    attribute, because it is the only switch for the development-only branches.

    :param tmp_path: Temporary directory used as cache location.
    :param environment: Application environment for the branch under test ('prod' or 'dev'); None keeps 'test'.
    :param settings_override: Cache setting overrides (e.g. 'enabled', 'ignore', 'write').
    :return: Tuple of (provider, cache) where cache reads and writes the same directory as the provider.
    """
    provider_env_ = {
        'RADAR_PRICE_CACHE_DIR': str(tmp_path),
        'RADAR_PRICE_CACHE_TIMEZONE': 'America/New_York',
    }
    for setting_name_, value_ in (settings_override or {}).items():
        provider_env_[_CACHE_ENV_BY_SETTING[setting_name_]] = str(value_).lower()

    Settings._reset()
    with patch.dict(os.environ, provider_env_):
        provider_ = PriceProvider()
    if environment is not None:
        provider_.app_environment = environment
    return provider_, PriceCache(tmp_path)


def _utc_iso(local_moment: datetime) -> str:
    """
    Converts a timezone-aware datetime to the ISO-8601 UTC string stored in cache metadata.

    :param local_moment: Timezone-aware datetime.
    :return: ISO-8601 string expressed in UTC.
    """
    return local_moment.astimezone(timezone.utc).isoformat()


def _save_spy_qqq_cache(cache_: PriceCache, provider: PriceProvider, generation_id: str) -> None:
    """
    Saves a two-symbol cache (SPY and QQQ) with one historical bar on 2026-01-02 per symbol.
    The cache is stamped at 10:00 market time, so a refresh later the same morning is eligible.

    :param cache_: Cache store to write to.
    :param provider: Provider used to anchor the metadata start date.
    :param generation_id: Identifier of the cache generation.
    """
    meta_ = _make_cache_metadata(
        provider,
        '2026-01-05',
        _utc_iso(datetime(2026, 1, 5, 10, 0, tzinfo=_MARKET_TIMEZONE)),
        {SPY: SPY, QQQ: QQQ},
        generation_id,
    )
    cache_df_ = pl.DataFrame({
        'Date': [date(2026, 1, 2), date(2026, 1, 2)],
        'Open': [100.0, 200.0],
        'High': [105.0, 205.0],
        'Low': [99.0, 199.0],
        'Close': [104.0, 204.0],
        'Volume': [1000, 2000],
        'Symbol': [SPY, QQQ],
    }).with_columns([
        pl.col('Date').cast(pl.Date),
        pl.col('Symbol').cast(pl.Categorical),
    ])
    cache_.save(cache_df_, meta_)


def _today_df(session_day: date, close: float, ticker: str = SPY) -> pd.DataFrame:
    """
    Builds the single-bar yfinance frame returned for the current session during a refresh.

    :param session_day: Session date of the bar.
    :param close: Close price of the bar.
    :param ticker: Provider ticker used as column level.
    :return: Pandas DataFrame with MultiIndex columns, as yfinance returns for one ticker.
    """
    return _make_mock_yfinance_df(
        [ticker],
        dates=pd.DatetimeIndex([session_day.isoformat()], name='Date'),
        close_vals=[close],
    )


@pytest.mark.parametrize(
    ('symbols', 'mapping', 'expected_map_calls'),
    [
        ([], {}, 0),
        (['INVALID_SYMBOL'], {}, 1),
    ],
    ids=['empty_symbols', 'unmapped_symbols'],
)
def test_get_prices_guards_skip_download(symbols: list[str], mapping: dict[str, str], expected_map_calls: int) -> None:
    """
    GIVEN a request whose symbols are empty or map to zero tickers
    WHEN PriceProvider.get_prices is called
    THEN it returns an empty dictionary without calling yfinance download.
    """
    provider_ = PriceProvider()
    with (
        patch.object(SecurityRepository, 'map_symbol_to_ticker', return_value=mapping) as mock_map_,
        patch('yfinance.download') as mock_download_,
    ):
        results_ = provider_.get_prices(symbols, datetime.now(timezone.utc))

    assert results_ == {}
    assert mock_map_.call_count == expected_map_calls
    mock_download_.assert_not_called()


def test_full_download_writes_price_cache(tmp_path: Path) -> None:
    """
    GIVEN PriceProvider configured with an active cache directory
    WHEN get_prices is called inside the trading window with no cache on disk and all symbols download successfully
    THEN the download starts at start_date and a complete price cache is saved containing all symbols and metadata.
    """
    provider_, cache_ = _provider_with_cache(tmp_path)

    symbols_ = [SPY, QQQ]
    mock_mapping_ = {SPY: SPY, QQQ: QQQ}
    mock_df_ = _make_mock_yfinance_df([SPY, QQQ])

    with (
        patch.object(SecurityRepository, 'map_symbol_to_ticker', return_value=mock_mapping_),
        patch('yfinance.download', return_value=mock_df_) as mock_download_,
    ):
        results_ = provider_.get_prices(symbols_, datetime(2026, 1, 5, 18, 0, tzinfo=timezone.utc))

    mock_download_.assert_called_once()
    assert mock_download_.call_args.args[1] == provider_.start_date
    assert len(results_) == 2
    assert SPY in results_
    assert QQQ in results_
    assert results_[SPY].columns == ORDERED_PRICE_COLS

    cached_df_ = cache_.read_data()
    metadata_ = cache_.read_metadata()
    assert cached_df_ is not None
    assert metadata_ is not None
    assert metadata_.is_complete is True
    assert metadata_.symbol_to_ticker == mock_mapping_
    assert metadata_.start_date == str(provider_.start_date)

    assert 'Symbol' in cached_df_.columns
    assert 'PercentChange' not in cached_df_.columns
    assert set(cached_df_['Symbol'].unique().to_list()) == {SPY, QQQ}


@pytest.mark.parametrize(
    ('symbols', 'mapping', 'settings_override', 'expected_keys'),
    [
        ([SPY, 'FAILING'], {SPY: SPY, 'FAILING': 'FAILING'}, {}, [SPY]),
        ([SPY], {SPY: SPY}, {'write': False}, [SPY]),
        ([SPY], {SPY: SPY}, {'enabled': False}, [SPY]),
    ],
    ids=['partial_download', 'write_disabled', 'cache_disabled'],
)
def test_cache_not_written_on_partial_download_or_when_disabled(
        tmp_path: Path,
        symbols: list[str],
        mapping: dict[str, str],
        settings_override: dict[str, bool],
        expected_keys: list[str],
) -> None:
    """
    GIVEN a cache directory and one of: a partial download, write=False, or enabled=False
    WHEN get_prices downloads the requested symbols
    THEN no cache is written to disk and only the downloaded symbols are returned.
    """
    provider_, cache_ = _provider_with_cache(tmp_path, settings_override=settings_override)
    mock_df_ = _make_mock_yfinance_df([SPY])

    with (
        patch.object(SecurityRepository, 'map_symbol_to_ticker', return_value=mapping),
        patch('yfinance.download', return_value=mock_df_),
    ):
        results_ = provider_.get_prices(symbols, datetime(2026, 1, 5, 18, 0, tzinfo=timezone.utc))

    assert set(results_.keys()) == set(expected_keys)
    assert cache_.read_data() is None
    assert cache_.read_metadata() is None


def test_cache_save_error_does_not_crash_get_prices(tmp_path: Path) -> None:
    """
    GIVEN PriceProvider configured with an active cache directory
    WHEN PriceCache.save raises an unexpected exception (e.g. disk failure)
    THEN the exception is handled gracefully and get_prices returns downloaded data.
    """
    provider_, cache_ = _provider_with_cache(tmp_path)

    mock_mapping_ = {SPY: SPY}
    mock_df_ = _make_mock_yfinance_df([SPY])

    # The provider builds its own PriceCache inside the constructor, so the failure is injected on the class.
    with (
        patch.object(SecurityRepository, 'map_symbol_to_ticker', return_value=mock_mapping_),
        patch('yfinance.download', return_value=mock_df_),
        patch.object(PriceCache, 'save', side_effect=OSError('Disk write error')) as mock_save_,
    ):
        results_ = provider_.get_prices([SPY], datetime(2026, 1, 5, 18, 0, tzinfo=timezone.utc))

    mock_save_.assert_called_once()
    assert len(results_) == 1
    assert SPY in results_


@pytest.mark.parametrize(
    ('setting_name', 'setting_value'),
    [('enabled', False), ('ignore', True)],
    ids=['cache_disabled', 'cache_ignored'],
)
def test_cache_not_eligible_when_disabled_or_ignored(tmp_path: Path, setting_name: str, setting_value: bool) -> None:
    """
    GIVEN a cache whose session and timestamp match the trading window
    WHEN enabled is False or ignore is True
    THEN get_prices downloads the full history from start_date instead of refreshing the current session.
    """
    provider_, cache_ = _provider_with_cache(tmp_path, 'prod', settings_override={setting_name: setting_value})
    cache_.save(
        _make_cache_df([date(2026, 1, 9)], [103.0]),
        _make_cache_metadata(provider_, '2026-01-09', '2026-01-09T16:00:00+00:00'),
    )

    with (
        patch.object(SecurityRepository, 'map_symbol_to_ticker', return_value={SPY: SPY}),
        patch('yfinance.download', return_value=_make_mock_yfinance_df([SPY])) as mock_download_,
    ):
        provider_.get_prices([SPY], datetime(2026, 1, 9, 11, 0, tzinfo=_MARKET_TIMEZONE))

    mock_download_.assert_called_once()
    assert mock_download_.call_args.args[1] == provider_.start_date


@pytest.mark.parametrize(
    ('environment', 'now_naive', 'is_eligible'),
    [
        ('prod', datetime(2026, 1, 9, 11, 0), True),
        ('dev', datetime(2026, 1, 9, 11, 0), True),
        ('prod', datetime(2026, 1, 12, 11, 0), False),
    ],
    ids=['prod_matching_session', 'dev_matching_session', 'next_session_mismatch'],
)
def test_cache_eligibility_requires_matching_session(
        tmp_path: Path, environment: str, now_naive: datetime, is_eligible: bool
) -> None:
    """
    GIVEN a cache generated during the 2026-01-09 trading window
    WHEN get_prices runs inside the same session or inside the window of the following session
    THEN only the matching session downloads the current session; the other downloads the full history.
    """
    provider_, cache_ = _provider_with_cache(tmp_path, environment)
    now_ = now_naive.replace(tzinfo=_MARKET_TIMEZONE)
    cache_.save(
        _make_cache_df([date(2026, 1, 8), date(2026, 1, 9)], [103.0, 105.0]),
        _make_cache_metadata(provider_, '2026-01-09', '2026-01-09T16:00:00+00:00'),
    )

    with (
        patch.object(SecurityRepository, 'map_symbol_to_ticker', return_value={SPY: SPY}),
        patch('yfinance.download', return_value=_today_df(now_.date(), 110.0)) as mock_download_,
    ):
        provider_.get_prices([SPY], now_)

    mock_download_.assert_called_once()
    expected_start_ = now_.date() if is_eligible else provider_.start_date
    assert mock_download_.call_args.args[1] == expected_start_


@pytest.mark.parametrize('environment', ['prod', 'dev'])
@pytest.mark.parametrize(
    ('now_naive', 'updated_naive', 'session_date'),
    [
        (datetime(2026, 1, 5, 18, 30), datetime(2026, 1, 5, 16, 30), '2026-01-05'),
        (datetime(2026, 1, 9, 20, 5), datetime(2026, 1, 9, 20, 0), '2026-01-09'),
        (datetime(2026, 1, 9, 20, 20), datetime(2026, 1, 9, 20, 0), '2026-01-09'),
    ],
    ids=['monday_18_30', 'friday_20_05', 'friday_20_20'],
)
def test_post_close_cache_eligible_in_both_environments(
        tmp_path: Path, environment: str, now_naive: datetime, updated_naive: datetime, session_date: str
) -> None:
    """
    GIVEN a cache generated after market close on the same session date
    WHEN get_prices runs after trading hours in production or development
    THEN it downloads only the current session in both environments.
    """
    provider_, cache_ = _provider_with_cache(tmp_path, environment)
    now_ = now_naive.replace(tzinfo=_MARKET_TIMEZONE)
    cache_.save(
        _make_cache_df([date.fromisoformat(session_date)], [104.0]),
        _make_cache_metadata(provider_, session_date, _utc_iso(updated_naive.replace(tzinfo=_MARKET_TIMEZONE))),
    )

    with (
        patch.object(SecurityRepository, 'map_symbol_to_ticker', return_value={SPY: SPY}),
        patch('yfinance.download', return_value=_today_df(now_.date(), 110.0)) as mock_download_,
    ):
        provider_.get_prices([SPY], now_)

    mock_download_.assert_called_once()
    assert mock_download_.call_args.args[1] == now_.date()


@pytest.mark.parametrize('environment', ['prod', 'dev'])
def test_premarket_cache_ineligible_after_open(tmp_path: Path, environment: str) -> None:
    """
    GIVEN a cache generated at 08:30 before the market opened on the session date
    WHEN get_prices runs at 20:05 on the same day in production or development
    THEN it downloads the full history from start_date in both environments.
    """
    provider_, cache_ = _provider_with_cache(tmp_path, environment)
    tz_ = _MARKET_TIMEZONE
    cache_.save(
        _make_cache_df([date(2026, 1, 9)], [100.0]),
        _make_cache_metadata(provider_, '2026-01-09', _utc_iso(datetime(2026, 1, 9, 8, 30, tzinfo=tz_))),
    )

    with (
        patch.object(SecurityRepository, 'map_symbol_to_ticker', return_value={SPY: SPY}),
        patch('yfinance.download', return_value=_make_mock_yfinance_df([SPY])) as mock_download_,
    ):
        provider_.get_prices([SPY], datetime(2026, 1, 9, 20, 5, tzinfo=tz_))

    mock_download_.assert_called_once()
    assert mock_download_.call_args.args[1] == provider_.start_date


@pytest.mark.parametrize('environment', ['prod', 'dev'])
@pytest.mark.parametrize(
    'now_naive',
    [datetime(2026, 1, 10, 11, 5), datetime(2026, 1, 10, 11, 20)],
    ids=['five_minutes_later', 'twenty_minutes_later'],
)
def test_saturday_cache_reused_on_same_day(tmp_path: Path, environment: str, now_naive: datetime) -> None:
    """
    GIVEN a cache generated on Saturday 11:00 for the Saturday session
    WHEN get_prices runs later on the same Saturday in production or development
    THEN it downloads only the current session in both environments.
    """
    provider_, cache_ = _provider_with_cache(tmp_path, environment)
    tz_ = _MARKET_TIMEZONE
    cache_.save(
        _make_cache_df([date(2026, 1, 10)], [100.0]),
        _make_cache_metadata(provider_, '2026-01-10', _utc_iso(datetime(2026, 1, 10, 11, 0, tzinfo=tz_))),
    )

    with (
        patch.object(SecurityRepository, 'map_symbol_to_ticker', return_value={SPY: SPY}),
        patch('yfinance.download', return_value=_today_df(date(2026, 1, 10), 110.0)) as mock_download_,
    ):
        provider_.get_prices([SPY], now_naive.replace(tzinfo=tz_))

    mock_download_.assert_called_once()
    assert mock_download_.call_args.args[1] == date(2026, 1, 10)


@pytest.mark.parametrize('environment', ['prod', 'dev'])
def test_friday_cache_ineligible_on_saturday(tmp_path: Path, environment: str) -> None:
    """
    GIVEN a cache generated on Friday evening for the Friday session
    WHEN get_prices runs on Saturday morning in production or development
    THEN it downloads the full history from start_date because the session date does not match.
    """
    provider_, cache_ = _provider_with_cache(tmp_path, environment)
    tz_ = _MARKET_TIMEZONE
    cache_.save(
        _make_cache_df([date(2026, 1, 9)], [100.0]),
        _make_cache_metadata(provider_, '2026-01-09', _utc_iso(datetime(2026, 1, 9, 20, 0, tzinfo=tz_))),
    )

    with (
        patch.object(SecurityRepository, 'map_symbol_to_ticker', return_value={SPY: SPY}),
        patch('yfinance.download', return_value=_make_mock_yfinance_df([SPY])) as mock_download_,
    ):
        provider_.get_prices([SPY], datetime(2026, 1, 10, 11, 5, tzinfo=tz_))

    mock_download_.assert_called_once()
    assert mock_download_.call_args.args[1] == provider_.start_date


def test_weekend_production_cache_eligibility(tmp_path: Path) -> None:
    """
    GIVEN a PriceProvider in production mode with a Friday cache on disk
    WHEN get_prices runs on Saturday morning, Saturday afternoon, Sunday morning, and Sunday evening
    THEN each day's first run downloads the full history and saves the cache, and later runs of that day
         only download the current session.
    """
    provider_, cache_ = _provider_with_cache(tmp_path, 'prod')
    tz_ = _MARKET_TIMEZONE
    mapping_ = {BTC_USD: BTC_USD}
    cache_.save(
        _make_cache_df([date(2026, 1, 9)], [91000.0], BTC_USD),
        _make_cache_metadata(
            provider_, '2026-01-09', _utc_iso(datetime(2026, 1, 9, 20, 0, tzinfo=tz_)), mapping_, 'gen-fri-close'
        ),
    )
    # The full download of each day's first run is what the next run of that day reads from disk
    downloads_ = [
        _make_mock_yfinance_df([BTC_USD]),
        _today_df(date(2026, 1, 10), 92500.0, BTC_USD),
        _make_mock_yfinance_df([BTC_USD]),
        _today_df(date(2026, 1, 11), 93500.0, BTC_USD),
    ]
    steps_ = [
        (datetime(2026, 1, 10, 9, 0, tzinfo=tz_), provider_.start_date),
        (datetime(2026, 1, 10, 15, 0, tzinfo=tz_), date(2026, 1, 10)),
        (datetime(2026, 1, 11, 8, 30, tzinfo=tz_), provider_.start_date),
        (datetime(2026, 1, 11, 21, 0, tzinfo=tz_), date(2026, 1, 11)),
    ]

    with (
        patch.object(SecurityRepository, 'map_symbol_to_ticker', return_value=mapping_),
        patch('yfinance.download', side_effect=downloads_) as mock_download_,
    ):
        for step_index_, (now_, expected_start_) in enumerate(steps_):
            provider_.get_prices([BTC_USD], now_)
            assert mock_download_.call_args_list[step_index_].args[1] == expected_start_

    assert mock_download_.call_count == len(steps_)


def test_eligible_execution_refreshes_current_day_row(tmp_path: Path) -> None:
    """
    GIVEN an existing valid production cache with historical data up to the current session date
    WHEN get_prices runs inside the production trading window
    THEN it requests only the current date from Yahoo, replaces today's row, and recalculates PercentChange.
    """
    provider_, cache_ = _provider_with_cache(tmp_path, 'prod')
    tz_ = _MARKET_TIMEZONE
    mapping_ = {SPY: SPY}

    cache_.save(
        _make_cache_df([date(2026, 1, 2), date(2026, 1, 5)], [100.0, 105.0]),
        _make_cache_metadata(provider_, '2026-01-05', '2026-01-05T16:00:00+00:00'),
    )

    # Current time is Monday Jan 5, 2026 at 14:00 (inside window, session date matches)
    mock_now_ = datetime(2026, 1, 5, 14, 0, tzinfo=tz_)

    # Refreshed bar for Jan 5 has updated Close=110.0
    today_dates_ = pd.DatetimeIndex(['2026-01-05'], name='Date')
    mock_today_df_ = _make_mock_yfinance_df([SPY], dates=today_dates_, close_vals=[110.0])

    with (
        patch.object(SecurityRepository, 'map_symbol_to_ticker', return_value=mapping_),
        patch('yfinance.download', return_value=mock_today_df_) as mock_download_,
    ):
        results_ = provider_.get_prices([SPY], mock_now_)

    assert len(results_) == 1
    spy_df_ = results_[SPY]

    # yfinance is called for today only: start=current date, end=provider end_date
    mock_download_.assert_called_once()
    args_, _ = mock_download_.call_args
    assert args_[1] == date(2026, 1, 5)
    assert args_[2] == provider_.end_date

    # Today's row is replaced in memory and PercentChange is recalculated
    assert spy_df_.height == 2
    assert spy_df_['Date'].to_list() == [date(2026, 1, 2), date(2026, 1, 5)]
    assert spy_df_['Close'].to_list() == [100.0, 110.0]
    pct_list_ = spy_df_['PercentChange'].to_list()
    assert pct_list_[0] is None
    assert abs(pct_list_[1] - 10.0) < 1e-4

    # The disk cache keeps the settled baseline (no provisional overwrite)
    loaded_df_ = cache_.read_data()
    loaded_meta_ = cache_.read_metadata()
    assert loaded_df_ is not None
    assert loaded_meta_ is not None
    assert loaded_df_['Close'][-1] == 105.0
    assert loaded_meta_.session_date == '2026-01-05'


@pytest.mark.parametrize(
    ('updated_naive', 'case_id'),
    [
        (datetime(2026, 1, 9, 11, 0), 'friday_close_cache'),
        (datetime(2026, 1, 10, 10, 58), 'two_minutes_old_cache'),
    ],
    ids=['friday_close_cache', 'two_minutes_old_cache'],
)
def test_production_saturday_run_forces_complete_download(
        tmp_path: Path, updated_naive: datetime, case_id: str
) -> None:
    """
    GIVEN a production cache for the Friday session, generated either at Friday close or two minutes before the run
    WHEN get_prices runs on Saturday 11:00
    THEN it performs a full historical download from start_date, since dev_max_age_minutes is not applied in production.
    """
    provider_, cache_ = _provider_with_cache(tmp_path, 'prod')
    tz_ = _MARKET_TIMEZONE
    mapping_ = {SPY: SPY}

    cache_.save(
        _make_cache_df([date(2026, 1, 9)], [103.0]),
        _make_cache_metadata(provider_, '2026-01-09', _utc_iso(updated_naive.replace(tzinfo=tz_))),
    )

    mock_now_ = datetime(2026, 1, 10, 11, 0, tzinfo=tz_)
    full_df_ = _make_mock_yfinance_df([SPY])

    with (
        patch.object(SecurityRepository, 'map_symbol_to_ticker', return_value=mapping_),
        patch('yfinance.download', return_value=full_df_) as mock_download_,
    ):
        results_ = provider_.get_prices([SPY], mock_now_)

    assert len(results_) == 1
    mock_download_.assert_called_once()
    args_, _ = mock_download_.call_args
    assert args_[1] == provider_.start_date
    assert args_[2] == provider_.end_date


def test_failed_refresh_falls_back_to_full_download(tmp_path: Path) -> None:
    """
    GIVEN an eligible cache state where current-day download returns empty
    WHEN get_prices is called
    THEN it falls back cleanly to the full historical download and preserves existing cache.
    """
    provider_, cache_ = _provider_with_cache(tmp_path, 'prod')
    tz_ = _MARKET_TIMEZONE
    mapping_ = {SPY: SPY}

    cache_.save(
        _make_cache_df([date(2026, 1, 2), date(2026, 1, 5)], [100.0, 105.0]),
        _make_cache_metadata(provider_, '2026-01-05', '2026-01-05T16:00:00+00:00'),
    )

    mock_now_ = datetime(2026, 1, 5, 14, 0, tzinfo=tz_)
    empty_today_df_ = pd.DataFrame()
    full_df_ = _make_mock_yfinance_df([SPY])

    with (
        patch.object(SecurityRepository, 'map_symbol_to_ticker', return_value=mapping_),
        patch('yfinance.download', side_effect=[empty_today_df_, full_df_]) as mock_download_,
    ):
        results_ = provider_.get_prices([SPY], mock_now_)

    assert len(results_) == 1
    assert mock_download_.call_count == 2
    # First call was the current-day refresh attempt
    assert mock_download_.call_args_list[0].args[1] == date(2026, 1, 5)
    # Second call was the full download
    assert mock_download_.call_args_list[1].args[1] == provider_.start_date

    post_meta_ = cache_.read_metadata()
    assert post_meta_ is not None
    assert post_meta_.is_complete is True


def test_dev_cache_eligible_performs_current_day_refresh(tmp_path: Path) -> None:
    """
    GIVEN a compatible price cache updated within dev_max_age_minutes
    WHEN get_prices runs in development mode (app_environment='dev')
    THEN it performs a current-day refresh downloading only today's bar and merges with history.
    """
    provider_, cache_ = _provider_with_cache(tmp_path, 'dev')
    mapping_ = {SPY: SPY}

    now_utc_ = datetime(2026, 1, 9, 20, 0, tzinfo=timezone.utc)
    cache_.save(
        _make_cache_df([date(2026, 1, 8), date(2026, 1, 9)], [100.0, 105.0]),
        _make_cache_metadata(provider_, '2026-01-09', _utc_iso(now_utc_ - timedelta(minutes=2))),
    )

    today_dates_ = pd.DatetimeIndex(['2026-01-09'], name='Date')
    mock_today_df_ = _make_mock_yfinance_df([SPY], dates=today_dates_, close_vals=[110.0])

    with (
        patch.object(SecurityRepository, 'map_symbol_to_ticker', return_value=mapping_),
        patch('yfinance.download', return_value=mock_today_df_) as mock_download_,
    ):
        results_ = provider_.get_prices([SPY], now_utc_)

    assert len(results_) == 1
    spy_df_ = results_[SPY]
    assert spy_df_.columns == ORDERED_PRICE_COLS
    assert spy_df_.height == 2
    assert spy_df_['Close'].to_list() == [100.0, 110.0]
    # PercentChange: ((110 - 100) / 100) * 100 = 10.0%
    assert abs(spy_df_['PercentChange'][1] - 10.0) < 1e-4

    mock_download_.assert_called_once()
    args_, _ = mock_download_.call_args
    assert args_[1] == date(2026, 1, 9)
    assert args_[2] == provider_.end_date


def test_dev_cache_stale_triggers_complete_download(tmp_path: Path) -> None:
    """
    GIVEN a compatible price cache that is older than dev_max_age_minutes
    WHEN get_prices runs in development mode on Saturday
    THEN it treats the cache as expired, performs a complete download, and updates the cache.
    """
    provider_, cache_ = _provider_with_cache(tmp_path, 'dev')
    tz_ = _MARKET_TIMEZONE
    mapping_ = {SPY: SPY}

    # Saturday 11:00 with a Friday cache generated 15 minutes earlier (dev_max_age_minutes defaults to 10)
    sat_now_ = datetime(2026, 1, 10, 11, 0, tzinfo=tz_)
    cache_.save(
        _make_cache_df([date(2026, 1, 9)], [100.0]),
        _make_cache_metadata(provider_, '2026-01-09', _utc_iso(sat_now_ - timedelta(minutes=15))),
    )

    mock_df_ = _make_mock_yfinance_df([SPY], close_vals=[120.0, 125.0, 130.0])

    with (
        patch.object(SecurityRepository, 'map_symbol_to_ticker', return_value=mapping_),
        patch('yfinance.download', return_value=mock_df_) as mock_download_,
    ):
        results_ = provider_.get_prices([SPY], sat_now_)

    assert len(results_) == 1
    mock_download_.assert_called_once()
    args_, _ = mock_download_.call_args
    assert args_[1] == provider_.start_date

    loaded_df_ = cache_.read_data()
    assert loaded_df_ is not None
    assert loaded_df_['Close'][-1] == 130.0


@pytest.mark.parametrize(
    ('setting_name', 'setting_value'),
    [('enabled', False), ('ignore', True)],
    ids=['cache_disabled', 'cache_ignored'],
)
def test_cache_disabled_or_ignored_bypasses_cache_reads(
        tmp_path: Path, setting_name: str, setting_value: bool
) -> None:
    """
    GIVEN a valid fresh cache on disk
    WHEN cache is disabled (enabled=False) or ignored (ignore=True)
    THEN get_prices bypasses cache reads and performs a complete download from Yahoo Finance.
    """
    provider_, cache_ = _provider_with_cache(tmp_path, 'dev', settings_override={setting_name: setting_value})
    mapping_ = {SPY: SPY}

    now_utc_ = datetime(2026, 1, 9, 20, 0, tzinfo=timezone.utc)
    cache_.save(
        _make_cache_df([date(2026, 1, 9)], [100.0]),
        _make_cache_metadata(provider_, '2026-01-09', _utc_iso(now_utc_)),
    )

    full_df_ = _make_mock_yfinance_df([SPY])

    with (
        patch.object(SecurityRepository, 'map_symbol_to_ticker', return_value=mapping_),
        patch('yfinance.download', return_value=full_df_) as mock_download_,
    ):
        results_ = provider_.get_prices([SPY], now_utc_)

    assert len(results_) == 1
    mock_download_.assert_called_once()


def test_cache_consumption_failure_falls_back_to_download(tmp_path: Path) -> None:
    """
    GIVEN a fresh development cache on disk with malformed or missing columns
    WHEN get_prices is called in development mode
    THEN _get_dev_cached_prices catches the error, returns None, and get_prices cleanly falls back to complete download.
    """
    provider_, cache_ = _provider_with_cache(tmp_path, 'dev')
    mapping_ = {SPY: SPY}

    now_utc_ = datetime(2026, 1, 9, 20, 0, tzinfo=timezone.utc)
    # Malformed frame missing the required 'Close' and 'High'/'Low'/'Volume' columns
    malformed_df_ = pl.DataFrame({
        'Date': [date(2026, 1, 9)],
        'Open': [100.0],
        'Symbol': [SPY],
    }).with_columns(pl.col('Date').cast(pl.Date))
    cache_.save(malformed_df_, _make_cache_metadata(provider_, '2026-01-09', _utc_iso(now_utc_)))

    full_df_ = _make_mock_yfinance_df([SPY], close_vals=[150.0, 155.0, 160.0])

    with (
        patch.object(SecurityRepository, 'map_symbol_to_ticker', return_value=mapping_),
        patch('yfinance.download', return_value=full_df_) as mock_download_,
    ):
        results_ = provider_.get_prices([SPY], now_utc_)

    assert len(results_) == 1
    assert mock_download_.call_count == 2
    # First call was the current-day refresh attempt
    assert mock_download_.call_args_list[0].args[1] == date(2026, 1, 9)
    # Second call was the full download fallback
    assert mock_download_.call_args_list[1].args[1] == provider_.start_date
    assert results_[SPY]['Close'].to_list() == [150.0, 155.0, 160.0]


def test_dev_cache_invalid_timestamp_falls_back_to_download(tmp_path: Path) -> None:
    """
    GIVEN a cache on disk with an invalid or unparseable updated_at_utc timestamp
    WHEN get_prices is called in development mode
    THEN _get_dev_cached_prices returns None and get_prices performs a complete download from start_date.
    """
    provider_, cache_ = _provider_with_cache(tmp_path, 'dev')
    tz_ = _MARKET_TIMEZONE
    mapping_ = {SPY: SPY}

    now_market_ = datetime(2026, 1, 9, 20, 0, tzinfo=tz_)
    cache_.save(
        _make_cache_df([date(2026, 1, 9)], [100.0]),
        _make_cache_metadata(provider_, '2026-01-09', 'not_a_valid_timestamp'),
    )

    full_df_ = _make_mock_yfinance_df([SPY])

    with (
        patch.object(SecurityRepository, 'map_symbol_to_ticker', return_value=mapping_),
        patch('yfinance.download', return_value=full_df_) as mock_download_,
    ):
        results_ = provider_.get_prices([SPY], now_market_)

    assert len(results_) == 1
    assert SPY in results_
    mock_download_.assert_called_once()
    args_, _ = mock_download_.call_args
    assert args_[1] == provider_.start_date


def test_price_provider_end_date_uses_cache_timezone() -> None:
    """
    GIVEN PriceProvider initialized with a specific timezone in cache settings
    WHEN end_date is calculated at construction
    THEN it derives end_date from datetime.now in the configured timezone plus 1 day.
    """
    with patch('radar_core.infrastructure.price_provider.datetime') as mock_dt_:
        fixed_dt_ = datetime(2026, 1, 5, 23, 30, tzinfo=timezone.utc)
        mock_dt_.now.return_value = fixed_dt_

        provider_ = PriceProvider()
        assert provider_.end_date == date(2026, 1, 6)


def test_get_prices_updates_end_date_from_now(tmp_path: Path) -> None:
    """
    GIVEN a PriceProvider instance with an initial default end_date and no cache on disk
    WHEN get_prices is called with a specific evaluation datetime
    THEN self.end_date is updated to match the injected datetime's date plus 1 day.
    """
    provider_, _ = _provider_with_cache(tmp_path)
    custom_now_ = datetime(2025, 6, 15, 10, 0, tzinfo=_MARKET_TIMEZONE)
    with (
        patch.object(SecurityRepository, 'map_symbol_to_ticker', return_value={SPY: SPY}),
        patch('radar_core.infrastructure.price_provider.yf.download', return_value=pd.DataFrame()),
    ):
        provider_.get_prices([SPY], now=custom_now_)

    assert provider_.end_date == date(2025, 6, 16)


def test_eligible_refresh_returns_requested_subset(tmp_path: Path) -> None:
    """
    GIVEN a cache containing SPY and QQQ generated during the trading session
    WHEN get_prices requests only SPY inside the trading window
    THEN it downloads only the current session for SPY, returns SPY alone, and leaves the cache with both symbols.
    """
    provider_, cache_ = _provider_with_cache(tmp_path, 'prod')
    _save_spy_qqq_cache(cache_, provider_, 'gen-subset')

    spy_today_df_ = pd.DataFrame(
        {'Open': [104.0], 'High': [106.0], 'Low': [103.0], 'Close': [105.0], 'Volume': [1500]},
        index=[pd.Timestamp('2026-01-05')]
    )
    multi_today_df_ = pd.concat({SPY: spy_today_df_}, axis=1)

    with (
        patch.object(SecurityRepository, 'map_symbol_to_ticker', return_value={SPY: SPY}),
        patch('yfinance.download', return_value=multi_today_df_) as mock_download_,
    ):
        refreshed_ = provider_.get_prices([SPY], datetime(2026, 1, 5, 10, 30, tzinfo=_MARKET_TIMEZONE))

    mock_download_.assert_called_once()
    assert mock_download_.call_args.args[1] == date(2026, 1, 5)
    assert list(refreshed_.keys()) == [SPY]
    assert refreshed_[SPY].height == 2
    assert refreshed_[SPY]['Date'].to_list() == [date(2026, 1, 2), date(2026, 1, 5)]

    cached_df_ = cache_.read_data()
    assert cached_df_ is not None
    assert cached_df_.height == 2
    assert set(cached_df_['Symbol'].unique().to_list()) == {SPY, QQQ}


def test_eligible_refresh_falls_back_to_history_per_ticker(tmp_path: Path) -> None:
    """
    GIVEN a cache containing SPY and QQQ generated during the trading session
    WHEN get_prices runs inside the trading window and the current-day download has no QQQ row
    THEN SPY is refreshed with today's bar, QQQ keeps its cached history, and the cache on disk is not modified.
    """
    provider_, cache_ = _provider_with_cache(tmp_path, 'prod')
    mapping_ = {SPY: SPY, QQQ: QQQ}
    _save_spy_qqq_cache(cache_, provider_, 'gen-fallback')

    # yfinance returns SPY, but QQQ is empty
    spy_today_df_ = pd.DataFrame(
        {'Open': [104.0], 'High': [106.0], 'Low': [103.0], 'Close': [105.0], 'Volume': [1500]},
        index=[pd.Timestamp('2026-01-05')]
    )
    qqq_empty_df_ = pd.DataFrame(
        {'Open': [], 'High': [], 'Low': [], 'Close': [], 'Volume': []},
        index=pd.DatetimeIndex([])
    )
    today_df_ = pd.concat({SPY: spy_today_df_, QQQ: qqq_empty_df_}, axis=1)

    with (
        patch.object(SecurityRepository, 'map_symbol_to_ticker', return_value=mapping_),
        patch('yfinance.download', return_value=today_df_) as mock_download_,
    ):
        results_ = provider_.get_prices([SPY, QQQ], datetime(2026, 1, 5, 11, 0, tzinfo=_MARKET_TIMEZONE))

    mock_download_.assert_called_once()
    assert mock_download_.call_args.args[1] == date(2026, 1, 5)
    assert set(results_.keys()) == {SPY, QQQ}
    # SPY has today's bar appended
    assert results_[SPY].height == 2
    assert results_[SPY]['Date'][-1] == date(2026, 1, 5)
    # QQQ fell back to cached historical prices (ending on Jan 2)
    assert results_[QQQ].height == 1
    assert results_[QQQ]['Date'][-1] == date(2026, 1, 2)

    cached_df_ = cache_.read_data()
    assert cached_df_ is not None
    assert cached_df_.height == 2


def test_full_download_persists_symbol_as_categorical(tmp_path: Path) -> None:
    """
    GIVEN a request for SPY without a usable cache
    WHEN get_prices downloads the full history and saves it
    THEN the 'Symbol' column in the cache file is stored with Categorical data type.
    """
    provider_, cache_ = _provider_with_cache(tmp_path, 'prod')

    with (
        patch.object(SecurityRepository, 'map_symbol_to_ticker', return_value={SPY: SPY}),
        patch('yfinance.download', return_value=_make_mock_yfinance_df([SPY])),
    ):
        provider_.get_prices([SPY], datetime(2026, 1, 5, 18, 0, tzinfo=_MARKET_TIMEZONE))

    saved_df_ = cache_.read_data()
    assert saved_df_ is not None
    assert saved_df_['Symbol'].dtype == pl.Categorical


def test_eligible_weekend_refresh_uses_cached_history_when_download_is_empty(tmp_path: Path) -> None:
    """
    GIVEN a production cache for Saturday's session that holds the Friday bar
    WHEN get_prices runs on Saturday afternoon and yfinance returns an empty frame
    THEN it reuses the cached Friday bar within the same request and does not fall back to a full download.
    """
    provider_, cache_ = _provider_with_cache(tmp_path, 'prod')
    tz_ = _MARKET_TIMEZONE
    cache_.save(
        _make_cache_df([date(2026, 1, 9)], [104.0]),
        _make_cache_metadata(provider_, '2026-01-10', _utc_iso(datetime(2026, 1, 10, 10, 0, tzinfo=tz_))),
    )

    with (
        patch.object(SecurityRepository, 'map_symbol_to_ticker', return_value={SPY: SPY}),
        patch('yfinance.download', return_value=pd.DataFrame()) as mock_download_,
    ):
        results_ = provider_.get_prices([SPY], datetime(2026, 1, 10, 14, 0, tzinfo=tz_))

    mock_download_.assert_called_once()
    assert mock_download_.call_args.args[1] == date(2026, 1, 10)
    assert SPY in results_
    assert results_[SPY].height == 1
    assert results_[SPY]['Date'][0] == date(2026, 1, 9)