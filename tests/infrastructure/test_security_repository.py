# tests/infrastructure/test_security_repository.py

# --- Python Standard Library ---
from unittest.mock import patch

# --- Third Party Libraries ---
import pytest

# --- App modules ---
from radar_core.infrastructure.crud import SecurityCrud
from radar_core.infrastructure.security_repository import SecurityRepository
from tests.constants import AAPL, BTC_USD, NVDA, QQQ, SOXS, SPY, SQQQ


@pytest.mark.parametrize(
    ('symbol', 'quote_info', 'expected_is_crypto', 'expected_is_near_continuous'),
    [
        (NVDA, {'longName': 'NVIDIA Corporation'}, False, False),
        (BTC_USD, {'longName': 'Bitcoin USD', 'quoteType': 'CRYPTOCURRENCY'}, True, True),
    ],
    ids=['equity', 'cryptocurrency'],
)
def test_missing_security_is_created_with_derived_flags(
    symbol: str,
    quote_info: dict[str, str],
    expected_is_crypto: bool,
    expected_is_near_continuous: bool,
) -> None:
    """
    GIVEN a symbol missing from the DB and the Yahoo Finance info returned for it
    WHEN map_symbol_to_ticker is called
    THEN the security is added with the provider description, derives is_crypto and is_near_continuous,
         and keeps is_bear and is_shortable as False.
    """
    repo_ = SecurityRepository()

    with patch.object(SecurityCrud, 'get_tickers_by_symbols', return_value={}), \
            patch.object(SecurityCrud, 'get_by_symbol', return_value=None), \
            patch.object(SecurityCrud, 'get_synonym', return_value=None), \
            patch.object(SecurityCrud, 'add_security') as mock_add_, \
            patch('yfinance.Ticker') as mock_ticker_cls_:
        mock_ticker_cls_.return_value.info = quote_info

        repo_.map_symbol_to_ticker([symbol])

    mock_add_.assert_called_once()
    added_ = mock_add_.call_args.args[0]
    assert added_.symbol == symbol
    assert added_.description == quote_info['longName']
    assert added_.is_bear is False
    assert added_.is_shortable is False
    assert added_.is_crypto is expected_is_crypto
    assert added_.is_near_continuous is expected_is_near_continuous


@pytest.mark.parametrize(
    ('method_name', 'expected_symbols'),
    [
        ('get_shortable_symbols', {SPY, QQQ}),
        ('get_bear_symbols', {SQQQ, SOXS}),
    ],
    ids=['shortable_symbols', 'bear_symbols'],
)
def test_security_repository_symbol_queries_delegate_to_crud(method_name: str, expected_symbols: set[str]) -> None:
    """
    GIVEN a list of symbols containing one non-matching symbol
    WHEN a symbol classification query is called on SecurityRepository
    THEN it delegates the full list to the corresponding SecurityCrud method and returns its result.
    """
    repo_ = SecurityRepository()
    input_symbols_ = list(expected_symbols) + [AAPL]

    with patch.object(SecurityCrud, method_name, return_value=expected_symbols) as mock_get_:
        result_ = getattr(repo_, method_name)(input_symbols_)

    assert result_ == expected_symbols
    mock_get_.assert_called_once_with(input_symbols_)


def test_map_symbol_to_ticker_auto_creates_missing_symbols() -> None:
    """
    GIVEN symbols [SPY, 'NEW_SYM'] where 'NEW_SYM' is missing from DB but found on Yahoo Finance
    WHEN map_symbol_to_ticker is called
    THEN missing symbols are created and mapped successfully.
    """
    repo_ = SecurityRepository()

    with patch.object(SecurityCrud, 'get_tickers_by_symbols', return_value={SPY: SPY}), \
            patch.object(SecurityCrud, 'get_by_symbol', return_value=None), \
            patch.object(SecurityCrud, 'get_synonym', return_value=None), \
            patch.object(SecurityCrud, 'add_security'), \
            patch('yfinance.Ticker') as mock_ticker_cls_:
        mock_ticker_cls_.return_value.info = {'longName': 'New Symbol Inc'}

        result_ = repo_.map_symbol_to_ticker([SPY, 'NEW_SYM'])

    assert result_ == {SPY: SPY, 'NEW_SYM': 'NEW_SYM'}
    mock_ticker_cls_.assert_called_once_with('NEW_SYM')


def test_map_symbol_to_ticker_omits_symbols_not_in_yahoo() -> None:
    """
    GIVEN a symbol 'INVALID_SYM' not in DB and not found on Yahoo Finance
    WHEN map_symbol_to_ticker is called
    THEN the invalid symbol is omitted from the returned mapping and no security is added.
    """
    repo_ = SecurityRepository()

    with patch.object(SecurityCrud, 'get_tickers_by_symbols', return_value={}), \
            patch.object(SecurityCrud, 'get_by_symbol', return_value=None), \
            patch.object(SecurityCrud, 'add_security') as mock_add_, \
            patch('yfinance.Ticker') as mock_ticker_cls_:
        mock_ticker_cls_.return_value.info = {}

        result_ = repo_.map_symbol_to_ticker(['INVALID_SYM'])

    assert result_ == {}
    mock_add_.assert_not_called()
