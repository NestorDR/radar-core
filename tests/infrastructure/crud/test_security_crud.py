# tests/infrastructure/crud/test_security_crud.py

# --- Python Standard Library ---
from unittest.mock import MagicMock, call, patch

# --- Third Party Libraries ---
import pytest

# --- App modules ---
from radar_core.infrastructure.crud import SecurityCrud
from radar_core.models import Securities
from tests.constants import QQQ, SOXS, SPX, SPY, SQQQ


def test_security_crud_get_by_symbol_existing(
    mock_connection_scope: tuple[MagicMock, MagicMock, MagicMock],
) -> None:
    """
    GIVEN an existing security symbol
    WHEN get_by_symbol is called
    THEN it returns the mapped security.
    """
    _, cursor_, scope_ = mock_connection_scope
    cursor_.fetchone.return_value = (
        1,
        SPX,
        'S&P 500 Index',
        False,
        False,
        False,
        False,
        True
    )

    with patch(
            'radar_core.infrastructure.crud.security_crud.read_connection_scope',
            return_value=scope_
    ):
        security_ = SecurityCrud().get_by_symbol(SPX)

    assert security_ is not None
    assert security_.id == 1
    assert security_.symbol == SPX
    assert security_.description == 'S&P 500 Index'
    assert security_.is_bear is False
    assert security_.is_shortable is False
    assert security_.is_crypto is False
    assert security_.is_near_continuous is False
    assert security_.store_locally is True


def test_security_crud_get_by_symbol_nonexistent(
    mock_connection_scope: tuple[MagicMock, MagicMock, MagicMock],
) -> None:
    """
    GIVEN a non-existent security symbol
    WHEN get_by_symbol is called
    THEN it returns None without performing a synonym lookup.
    """
    _, cursor_, scope_ = mock_connection_scope
    cursor_.fetchone.return_value = None

    with patch(
            'radar_core.infrastructure.crud.security_crud.read_connection_scope',
            return_value=scope_
    ):
        security_ = SecurityCrud().get_by_symbol('UNKNOWN_SYMBOL')

    assert security_ is None
    cursor_.execute.assert_called_once()


def test_security_crud_get_by_symbol_reuses_connection_for_synonym(
    mock_connection_scope: tuple[MagicMock, MagicMock, MagicMock],
) -> None:
    """
    GIVEN an existing security and provider identifier
    WHEN get_by_symbol is called
    THEN the security and synonym queries use one read connection.
    """
    connection_, cursor_, scope_ = mock_connection_scope
    cursor_.fetchone.side_effect = [
        (1, 'SPX', 'S&P 500 Index', False, False, False, False, True),
        (10, 1, 1, '^GSPC'),
    ]

    with patch(
            'radar_core.infrastructure.crud.security_crud.read_connection_scope',
            return_value=scope_
    ) as read_scope_:
        security_ = SecurityCrud().get_by_symbol(
            'SPX',
            provider_id=1
        )

    assert security_ is not None
    assert len(security_.synonyms) == 1
    assert security_.synonyms[0].id == 10
    assert security_.synonyms[0].provider_id == 1
    assert security_.synonyms[0].security_id == 1
    assert security_.synonyms[0].ticker == '^GSPC'
    read_scope_.assert_has_calls([
        call(None),
        call(connection_)
    ])
    assert read_scope_.call_count == 2


def test_security_crud_get_synonym_existing(
    mock_connection_scope: tuple[MagicMock, MagicMock, MagicMock],
) -> None:
    """
    GIVEN an existing security synonym
    WHEN get_synonym is called
    THEN it returns the mapped synonym.
    """
    _, cursor_, scope_ = mock_connection_scope
    cursor_.fetchone.return_value = (10, 1, 1, '^GSPC')

    with patch(
            'radar_core.infrastructure.crud.security_crud.read_connection_scope',
            return_value=scope_
    ):
        synonym_ = SecurityCrud.get_synonym(1, 1)

    assert synonym_ is not None
    assert synonym_.id == 10
    assert synonym_.provider_id == 1
    assert synonym_.security_id == 1
    assert synonym_.ticker == '^GSPC'


def test_security_crud_get_synonym_nonexistent(
    mock_connection_scope: tuple[MagicMock, MagicMock, MagicMock],
) -> None:
    """
    GIVEN no synonym for a security and provider
    WHEN get_synonym is called
    THEN it returns None.
    """
    _, cursor_, scope_ = mock_connection_scope
    cursor_.fetchone.return_value = None

    with patch(
            'radar_core.infrastructure.crud.security_crud.read_connection_scope',
            return_value=scope_
    ):
        synonym_ = SecurityCrud.get_synonym(1, 1)

    assert synonym_ is None


def test_security_crud_get_tickers_by_symbols_preserves_order(
    mock_connection_scope: tuple[MagicMock, MagicMock, MagicMock],
) -> None:
    """
    GIVEN symbols returned by the database in a different order
    WHEN get_tickers_by_symbols is called
    THEN the result follows the input symbol order.
    """
    _, cursor_, scope_ = mock_connection_scope
    symbols_ = ['MSFT', 'AAPL', 'GOOGL']
    cursor_.fetchall.return_value = [
        ('GOOGL', 'GOOGL'),
        ('AAPL', 'AAPL'),
        ('MSFT', 'MSFT')
    ]

    with patch(
            'radar_core.infrastructure.crud.security_crud.read_connection_scope',
            return_value=scope_
    ):
        result_ = SecurityCrud.get_tickers_by_symbols(
            symbols_,
            provider_id=1
        )

    assert result_ == {
        'MSFT': 'MSFT',
        'AAPL': 'AAPL',
        'GOOGL': 'GOOGL'
    }


def test_security_crud_add_security(
    mock_connection_scope: tuple[MagicMock, MagicMock, MagicMock],
) -> None:
    """
    GIVEN a new security
    WHEN add_security is called
    THEN it assigns the database-generated identifier to the model and inserts its flags.
    """
    _, cursor_, scope_ = mock_connection_scope
    cursor_.fetchone.return_value = (42,)
    security_ = Securities(
        symbol='TEST-STOCK',
        description='Test Stock Description'
    )

    with patch(
            'radar_core.infrastructure.crud.security_crud.connection_scope',
            return_value=scope_
    ):
        SecurityCrud.add_security(security_)

    assert security_.id == 42
    assert cursor_.execute.call_args.args[1] == (
        'TEST-STOCK',
        'Test Stock Description',
        False,
        False,
        False,
        False,
        False
    )


@pytest.mark.parametrize(
    ('method_name', 'kwargs', 'expected'),
    [
        ('get_shortable_symbols', {}, set()),
        ('get_bear_symbols', {}, set()),
        ('get_tickers_by_symbols', {'provider_id': 1}, {}),
    ],
    ids=['shortable_symbols', 'bear_symbols', 'tickers_by_symbols'],
)
def test_security_crud_empty_symbol_list_returns_empty_without_connection(
    method_name: str,
    kwargs: dict[str, int],
    expected: set[str] | dict[str, str],
) -> None:
    """
    GIVEN an empty list of symbols
    WHEN a symbol classification or ticker query is called on SecurityCrud
    THEN an empty result is returned without opening a read connection.
    """
    with patch(
            'radar_core.infrastructure.crud.security_crud.read_connection_scope'
    ) as read_scope_:
        result_ = getattr(SecurityCrud, method_name)([], **kwargs)

    assert result_ == expected
    read_scope_.assert_not_called()


@pytest.mark.parametrize(
    ('method_name', 'mock_rows', 'query_symbols', 'expected_set'),
    [
        ('get_shortable_symbols', [(SPY,), (QQQ,)], [SPY, 'UNKNOWN', QQQ], {SPY, QQQ}),
        ('get_bear_symbols', [(SQQQ,), (SOXS,)], [SQQQ, SPY, SOXS], {SQQQ, SOXS}),
    ],
    ids=['shortable_symbols', 'bear_symbols'],
)
def test_security_crud_symbol_filtering_methods_filter_correctly(
    mock_connection_scope: tuple[MagicMock, MagicMock, MagicMock],
    method_name: str,
    mock_rows: list[tuple[str]],
    query_symbols: list[str],
    expected_set: set[str],
) -> None:
    """
    GIVEN a list of symbols and database rows matching the boolean flag
    WHEN symbol classification queries are called on SecurityCrud
    THEN a set containing only the matching symbols is returned.
    """
    _, cursor_, scope_ = mock_connection_scope
    cursor_.fetchall.return_value = mock_rows

    with patch(
            'radar_core.infrastructure.crud.security_crud.read_connection_scope',
            return_value=scope_
    ):
        result_ = getattr(SecurityCrud, method_name)(query_symbols)

    assert result_ == expected_set
