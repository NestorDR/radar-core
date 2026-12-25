# tests/test_database.py

# --- Python Standard Library ---
from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock, patch

# --- Third Party Libraries ---
import pytest

# --- App modules ---
from radar_core.database import (
    _get_psycopg_conn_kwargs,
    connection_scope,
    get_psycopg_connection,
    get_psycopg_read_connection,
    read_connection_scope,
)
from radar_core.settings import get_settings

# Write and read scope helpers paired with the factory each one opens a connection with
_SCOPE_AND_FACTORY_CASES = [
    ('connection_scope', 'get_psycopg_connection'),
    ('read_connection_scope', 'get_psycopg_read_connection'),
]
_SCOPE_FUNCTIONS: dict[str, Callable[..., Any]] = {
    'connection_scope': connection_scope,
    'read_connection_scope': read_connection_scope,
}


def test_get_psycopg_conn_kwargs_returns_copy_of_settings() -> None:
    """
    GIVEN an initialized Settings singleton
    WHEN _get_psycopg_conn_kwargs is called
    THEN it returns a defensive copy of Settings.db_conn_kwargs.
    """
    expected_kwargs_ = get_settings().db_conn_kwargs
    kwargs_ = _get_psycopg_conn_kwargs()

    assert kwargs_ == expected_kwargs_
    assert kwargs_ is not expected_kwargs_


def test_get_psycopg_connection_commit_on_success() -> None:
    """
    GIVEN a successful context block
    WHEN get_psycopg_connection is executed
    THEN it yields the connection, calls commit on exit, and closes the connection.
    """
    mock_conn_ = MagicMock()

    with patch('psycopg.connect', return_value=mock_conn_) as mock_connect_:
        with get_psycopg_connection() as conn_:
            assert conn_ == mock_conn_

        mock_connect_.assert_called_once()
        _, kwargs_ = mock_connect_.call_args
        assert kwargs_['autocommit'] is False
        mock_conn_.commit.assert_called_once()
        mock_conn_.rollback.assert_not_called()
        mock_conn_.close.assert_called_once()


def test_get_psycopg_connection_rollback_on_error() -> None:
    """
    GIVEN an exception raised inside the context block
    WHEN get_psycopg_connection is executed
    THEN it rolls back the transaction, closes the connection, and re-raises the exception.
    """
    mock_conn_ = MagicMock()
    error_message_ = 'Simulated SQL execution error'

    with patch('psycopg.connect', return_value=mock_conn_):
        with pytest.raises(RuntimeError, match=r'SQL execution error'):
            with get_psycopg_connection():
                raise RuntimeError(error_message_)

        mock_conn_.commit.assert_not_called()
        mock_conn_.rollback.assert_called_once()
        mock_conn_.close.assert_called_once()


def test_get_psycopg_connection_suppresses_rollback_failure_on_error() -> None:
    """
    GIVEN an exception raised inside the context block and rollback itself fails
    WHEN get_psycopg_connection is executed
    THEN it suppresses the rollback error, closes the connection, and re-raises the primary exception.
    """
    mock_conn_ = MagicMock()
    mock_conn_.rollback.side_effect = RuntimeError('Rollback failed')
    error_message_ = 'Original query failure'

    with patch('psycopg.connect', return_value=mock_conn_):
        with pytest.raises(RuntimeError, match=r'Original query failure'):
            with get_psycopg_connection():
                raise RuntimeError(error_message_)

        mock_conn_.commit.assert_not_called()
        mock_conn_.rollback.assert_called_once()
        mock_conn_.close.assert_called_once()


@pytest.mark.parametrize(('scope_name', 'factory_name'), _SCOPE_AND_FACTORY_CASES, ids=['write', 'read'])
def test_scope_reuses_supplied_connection_without_lifecycle_calls(scope_name: str, factory_name: str) -> None:
    """
    GIVEN an active caller-supplied connection
    WHEN the write or read scope helper is executed with that connection
    THEN it yields the same connection without opening a new one, committing, rolling back, or closing it.
    """
    supplied_conn_ = MagicMock(name='supplied_connection')

    with patch(f'radar_core.database.{factory_name}') as mock_factory_:
        with _SCOPE_FUNCTIONS[scope_name](supplied_conn_) as conn_:
            assert conn_ == supplied_conn_

        mock_factory_.assert_not_called()
        supplied_conn_.commit.assert_not_called()
        supplied_conn_.rollback.assert_not_called()
        supplied_conn_.close.assert_not_called()


@pytest.mark.parametrize(('scope_name', 'factory_name'), _SCOPE_AND_FACTORY_CASES, ids=['write', 'read'])
def test_scope_opens_and_closes_new_connection_when_none(
    mock_connection_scope: tuple[MagicMock, MagicMock, MagicMock],
    scope_name: str,
    factory_name: str,
) -> None:
    """
    GIVEN a None connection argument
    WHEN the write or read scope helper is executed
    THEN it opens a new connection from the matching factory, yields it, and closes it on exit.
    """
    expected_conn_, _, scope_ = mock_connection_scope

    with patch(f'radar_core.database.{factory_name}', return_value=scope_) as mock_factory_:
        with _SCOPE_FUNCTIONS[scope_name](None) as conn_:
            assert conn_ == expected_conn_

        mock_factory_.assert_called_once_with()
        scope_.__enter__.assert_called_once()
        scope_.__exit__.assert_called_once()


def test_get_psycopg_read_connection_yields_and_closes_on_success() -> None:
    """
    GIVEN a successful context block
    WHEN get_psycopg_read_connection is executed
    THEN it connects with autocommit=True, yields the connection, and closes it on exit.
    """
    mock_conn_ = MagicMock()

    with patch('psycopg.connect', return_value=mock_conn_) as mock_connect_:
        with get_psycopg_read_connection() as conn_:
            assert conn_ == mock_conn_

        mock_connect_.assert_called_once()
        _, kwargs_ = mock_connect_.call_args
        assert kwargs_['autocommit'] is True
        mock_conn_.commit.assert_not_called()
        mock_conn_.rollback.assert_not_called()
        mock_conn_.close.assert_called_once()


def test_get_psycopg_read_connection_closes_on_error() -> None:
    """
    GIVEN an exception raised inside the read context block
    WHEN get_psycopg_read_connection is executed
    THEN it closes the connection and re-raises the exception.
    """
    mock_conn_ = MagicMock()
    error_message_ = 'Simulated read query error'

    with patch('psycopg.connect', return_value=mock_conn_):
        with pytest.raises(RuntimeError, match=r'read query error'):
            with get_psycopg_read_connection():
                raise RuntimeError(error_message_)

        mock_conn_.commit.assert_not_called()
        mock_conn_.rollback.assert_not_called()
        mock_conn_.close.assert_called_once()


@pytest.mark.integration
@pytest.mark.parametrize(
    'connection_factory',
    [get_psycopg_connection, get_psycopg_read_connection],
    ids=['write', 'read'],
)
def test_live_connection_executes_select(connection_factory: Callable[[], Any]) -> None:
    """
    GIVEN an active PostgreSQL server container
    WHEN the write or read connection factory is used to execute a live query
    THEN it executes successfully and returns the expected query result.
    """
    get_settings()
    with connection_factory() as conn_:
        with conn_.cursor() as cursor_:
            cursor_.execute('SELECT 1 AS num')
            row_ = cursor_.fetchone()
            assert row_ is not None
            assert row_[0] == 1
