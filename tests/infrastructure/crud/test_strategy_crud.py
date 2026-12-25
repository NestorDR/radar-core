# tests/infrastructure/crud/test_strategy_crud.py

# --- Python Standard Library ---
from unittest.mock import MagicMock, patch

# --- Third Party Libraries ---
import pytest

# --- App modules ---
from radar_core.helpers.constants import SMA
from radar_core.infrastructure.crud import StrategyCrud
from tests.constants import STRATEGY_NAME_SMA


@pytest.mark.parametrize(
    'use_supplied_connection',
    [False, True],
    ids=['operation_scoped_connection', 'supplied_connection'],
)
def test_strategy_crud_get_by_acronym_existing(
    mock_connection_scope: tuple[MagicMock, MagicMock, MagicMock],
    use_supplied_connection: bool,
) -> None:
    """
    GIVEN an existing strategy acronym, with or without a supplied read connection
    WHEN get_by_acronym is called
    THEN it returns the mapped strategy and the lookup uses the supplied connection or None.
    """
    connection_, cursor_, scope_ = mock_connection_scope
    cursor_.fetchone.return_value = (
        1,
        STRATEGY_NAME_SMA,
        SMA,
        'Default',
        'SMA Unit'
    )
    expected_conn_ = connection_ if use_supplied_connection else None

    with patch(
        'radar_core.infrastructure.crud.strategy_crud.read_connection_scope',
        return_value=scope_
    ) as read_scope_:
        strategy_ = StrategyCrud.get_by_acronym(SMA, conn=expected_conn_)

    assert strategy_ is not None
    assert (strategy_.id, strategy_.acronym, strategy_.name, strategy_.pool, strategy_.unit_label) == (
        1, SMA, STRATEGY_NAME_SMA, 'Default', 'SMA Unit'
    )
    read_scope_.assert_called_once_with(expected_conn_)


def test_strategy_crud_get_by_acronym_nonexistent(
    mock_connection_scope: tuple[MagicMock, MagicMock, MagicMock],
) -> None:
    """
    GIVEN a non-existent strategy acronym
    WHEN get_by_acronym is called
    THEN it returns None.
    """
    _, cursor_, scope_ = mock_connection_scope
    cursor_.fetchone.return_value = None

    with patch(
        'radar_core.infrastructure.crud.strategy_crud.read_connection_scope',
        return_value=scope_
    ):
        strategy_ = StrategyCrud.get_by_acronym('UNKNOWN_ACRONYM')

    assert strategy_ is None
