# tests/infrastructure/test_ratio_repository.py

# --- Python Standard Library ---
from unittest.mock import MagicMock, patch

# --- Third Party Libraries ---
import pytest

# --- App modules ---
from radar_core.infrastructure.crud import RatioCrud
from radar_core.infrastructure.ratio_repository import RatioRepository
from tests.constants import NDQ, SPY


def test_remove_unlisted_symbols_delegates_to_crud() -> None:
    """
    GIVEN a list of symbols to keep
    WHEN remove_unlisted_symbols is called on RatioRepository
    THEN the request is delegated to the CRUD layer and its row count is returned.
    """
    symbols_ = [SPY, NDQ]

    with patch.object(RatioCrud, 'remove_unlisted_symbols', return_value=6) as mock_remove_:
        result_ = RatioRepository().remove_unlisted_symbols(symbols_)

    assert result_ == 6
    mock_remove_.assert_called_once_with(symbols_)


def test_flag_in_process_delegates_to_crud_and_returns_row_count() -> None:
    """
    GIVEN a symbol, strategy, and timeframe to flag
    WHEN flag_in_process is called
    THEN the CRUD operation receives the same keys and its affected-row count is returned.
    """
    with patch.object(RatioCrud, 'flag_in_process', return_value=3) as mock_flag_:
        result_ = RatioRepository().flag_in_process(SPY, 1, 2)

    assert result_ == 3
    mock_flag_.assert_called_once_with(SPY, 1, 2)


def test_persist_and_cleanup_deletes_flags_when_no_positive_ratios_exist(
    mock_connection_scope: tuple[MagicMock, MagicMock, MagicMock],
) -> None:
    """
    GIVEN no positive ratios
    WHEN persist_and_cleanup is called
    THEN upsert is skipped, cleanup is executed, and zero is returned.
    """
    repository_connection_, _, connection_scope_ = mock_connection_scope

    with patch.object(RatioCrud, 'upsert_many') as mock_upsert_, \
            patch.object(RatioCrud, 'delete_flagged_in_process') as mock_delete_, \
            patch('radar_core.infrastructure.ratio_repository.get_psycopg_connection',
                  return_value=connection_scope_) as connection_factory_:
        result_ = RatioRepository().persist_and_cleanup([], SPY, 1, 2)

    assert result_ == 0
    connection_factory_.assert_called_once_with()
    mock_upsert_.assert_not_called()
    mock_delete_.assert_called_once_with(SPY, 1, 2, conn=repository_connection_)
    connection_scope_.__exit__.assert_called_once_with(None, None, None)


def test_persist_and_cleanup_does_not_cleanup_when_upsert_fails(
    mock_connection_scope: tuple[MagicMock, MagicMock, MagicMock],
) -> None:
    """
    GIVEN an upsert failure
    WHEN persist_and_cleanup is called
    THEN the failure is propagated, cleanup is not executed, and the transaction is rolled back.
    """
    _, _, connection_scope_ = mock_connection_scope
    positive_ratios_ = [MagicMock()]

    with patch.object(RatioCrud, 'upsert_many', side_effect=RuntimeError('upsert failed')), \
            patch.object(RatioCrud, 'delete_flagged_in_process') as mock_delete_, \
            patch('radar_core.infrastructure.ratio_repository.get_psycopg_connection',
                  return_value=connection_scope_):
        with pytest.raises(RuntimeError, match=r'upsert failed'):
            RatioRepository().persist_and_cleanup(positive_ratios_, SPY, 1, 2)

    mock_delete_.assert_not_called()
    connection_scope_.__exit__.assert_called_once()
    assert connection_scope_.__exit__.call_args.args[0] is RuntimeError


def test_persist_and_cleanup_propagates_cleanup_failure(
    mock_connection_scope: tuple[MagicMock, MagicMock, MagicMock],
) -> None:
    """
    GIVEN a successful upsert and a cleanup failure
    WHEN persist_and_cleanup is called
    THEN the cleanup failure is propagated and both operations share the same transaction.
    """
    repository_connection_, _, connection_scope_ = mock_connection_scope
    positive_ratios_ = [MagicMock()]

    with patch.object(RatioCrud, 'upsert_many', return_value=3) as mock_upsert_, \
            patch.object(RatioCrud, 'delete_flagged_in_process', side_effect=RuntimeError('cleanup failed')) as mock_delete_, \
            patch('radar_core.infrastructure.ratio_repository.get_psycopg_connection',
                  return_value=connection_scope_):
        with pytest.raises(RuntimeError, match=r'cleanup failed'):
            RatioRepository().persist_and_cleanup(positive_ratios_, SPY, 1, 2)

    mock_upsert_.assert_called_once_with(positive_ratios_, conn=repository_connection_)
    mock_delete_.assert_called_once_with(SPY, 1, 2, conn=repository_connection_)
    connection_scope_.__exit__.assert_called_once()
    assert connection_scope_.__exit__.call_args.args[0] is RuntimeError
