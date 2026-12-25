# tests/infrastructure/crud/test_ratio_crud.py

# --- Python Standard Library ---
from unittest.mock import MagicMock, patch

# --- Third Party Libraries ---
# pytest: testing framework
import pytest

# --- App modules ---
# infrastructure: allows access to the own DB and/or integration with external prices providers
from radar_core.infrastructure.crud import RatioCrud
from radar_core.models import Ratios
from tests.constants import NDQ, SPY


@pytest.mark.parametrize(
    'method_name',
    ['remove_unlisted_symbols', 'upsert_many'],
)
def test_empty_input_returns_zero_without_opening_connection(method_name: str) -> None:
    """
    GIVEN an empty list of symbols or ratios
    WHEN remove_unlisted_symbols or upsert_many is called
    THEN it returns zero without opening a database connection.
    """
    with patch(
            'radar_core.infrastructure.crud.ratio_crud.connection_scope'
    ) as connection_scope_:
        result_ = getattr(RatioCrud, method_name)([])

    assert result_ == 0
    connection_scope_.assert_not_called()


def test_remove_unlisted_symbols_rejects_none_symbol() -> None:
    """
    GIVEN a symbol list containing None
    WHEN remove_unlisted_symbols is called
    THEN it raises ValueError without opening a database connection.
    """
    with patch(
            'radar_core.infrastructure.crud.ratio_crud.connection_scope'
    ) as connection_scope_:
        with pytest.raises(ValueError, match=r'cannot contain None'):
            RatioCrud.remove_unlisted_symbols([SPY, None])  # type: ignore[list-item]

    connection_scope_.assert_not_called()


def test_remove_unlisted_symbols_reuses_supplied_connection(
    mock_connection_scope: tuple[MagicMock, MagicMock, MagicMock],
) -> None:
    """
    GIVEN a supplied database connection
    WHEN remove_unlisted_symbols is called
    THEN the operation reuses that connection and passes the keep-list.
    """
    connection_, cursor_, scope_ = mock_connection_scope
    cursor_.rowcount = 2

    with patch(
            'radar_core.infrastructure.crud.ratio_crud.connection_scope',
            return_value=scope_
    ) as connection_scope_:
        result_ = RatioCrud.remove_unlisted_symbols(
            [SPY, NDQ],
            conn=connection_
        )

    assert result_ == 2
    connection_scope_.assert_called_once_with(connection_)
    assert cursor_.execute.call_args.args[1] == ([SPY, NDQ],)


@pytest.mark.parametrize(
    ('method_name', 'affected_rows'),
    [
        ('flag_in_process', 5),
        ('delete_flagged_in_process', 4),
    ],
    ids=['flag_in_process', 'delete_flagged_in_process'],
)
def test_flag_and_cleanup_return_rowcount_and_reuse_connection(
    mock_connection_scope: tuple[MagicMock, MagicMock, MagicMock],
    method_name: str,
    affected_rows: int,
) -> None:
    """
    GIVEN a supplied database connection and a symbol, strategy, and timeframe
    WHEN flag_in_process or delete_flagged_in_process is called
    THEN it executes the operation on the supplied connection and returns the affected-row count.
    """
    connection_, cursor_, scope_ = mock_connection_scope
    cursor_.rowcount = affected_rows

    with patch(
            'radar_core.infrastructure.crud.ratio_crud.connection_scope',
            return_value=scope_
    ) as connection_scope_:
        result_ = getattr(RatioCrud, method_name)(
            SPY,
            3,
            2,
            conn=connection_
        )

    assert result_ == affected_rows
    connection_scope_.assert_called_once_with(connection_)
    assert cursor_.execute.call_args.args[1] == (SPY, 3, 2)


def test_upsert_many_propagates_connection_scope_error(sample_ratio: Ratios) -> None:
    """
    GIVEN a batch of ratio records and a connection-scope failure
    WHEN upsert_many is executed
    THEN the original connection error is propagated.
    """
    failure_ = RuntimeError('psycopg3 database error')

    with patch(
            'radar_core.infrastructure.crud.ratio_crud.connection_scope'
    ) as scope_:
        scope_.return_value.__enter__.side_effect = failure_

        with pytest.raises(RuntimeError, match=r'database error'):
            RatioCrud.upsert_many([sample_ratio])

    scope_.return_value.__exit__.assert_not_called()


@pytest.mark.parametrize(
    'use_supplied_connection',
    [True, False],
    ids=['supplied_connection', 'operation_scoped_connection'],
)
def test_upsert_many_uses_supplied_or_operation_scoped_connection(
    mock_connection_scope: tuple[MagicMock, MagicMock, MagicMock],
    sample_ratio: Ratios,
    use_supplied_connection: bool,
) -> None:
    """
    GIVEN a non-empty ratio list, with or without a supplied connection
    WHEN upsert_many is called
    THEN the connection scope receives the supplied connection or None, and executemany returns the row count.
    """
    connection_, cursor_, scope_ = mock_connection_scope
    cursor_.rowcount = 1
    expected_conn_ = connection_ if use_supplied_connection else None

    with patch(
            'radar_core.infrastructure.crud.ratio_crud.connection_scope',
            return_value=scope_
    ) as connection_scope_:
        result_ = RatioCrud.upsert_many(
            [sample_ratio],
            conn=expected_conn_
        )

    assert result_ == 1
    connection_scope_.assert_called_once_with(expected_conn_)
    cursor_.executemany.assert_called_once()
