# tests/test_settings.py

# --- Python Standard Library ---
from collections.abc import Callable
from datetime import time
import os
from pathlib import Path
from zoneinfo import ZoneInfo

# --- Third Party Libraries ---
import pytest

# --- App modules ---
from radar_core.settings import (Settings, get_settings, _DEFAULT_WIN_PROBABILITY_THRESHOLD)
from tests.constants import SPY


@pytest.fixture
def write_settings_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[str], Path]:
    """
    Fixture returning a helper that writes an isolated settings.yml and points RADAR_SETTING_FILE to it.

    :param tmp_path: Pytest temporary directory unique to the test.
    :param monkeypatch: Pytest fixture used to set RADAR_SETTING_FILE for the test.
    :return: Callable receiving the YAML content and returning the written file path.
    """
    def _write(content: str) -> Path:
        custom_yaml_ = tmp_path / 'settings.yml'
        custom_yaml_.write_text(content)
        monkeypatch.setenv('RADAR_SETTING_FILE', str(custom_yaml_))
        return custom_yaml_

    return _write


def test_singleton_identity() -> None:
    """
    GIVEN the Settings class and get_settings accessor
    WHEN both are called repeatedly in the current process
    THEN they return the exact same singleton instance, so configuration is read once.
    """
    s1_ = get_settings()
    s2_ = Settings()
    s3_ = get_settings()

    assert s1_ is s2_
    assert s2_ is s3_


def test_initialization_retry_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    GIVEN a failure during the first initialization attempt
    WHEN Settings() raises an exception
    THEN no partial instance is published and a later call can successfully retry.
    """
    monkeypatch.setenv('RADAR_SETTING_FILE', 'non_existent_settings_file_12345.yml')

    with pytest.raises(FileNotFoundError, match=r'not found'):
        get_settings()

    assert Settings._instance is None

    # Fix setting file path back to default and retry
    monkeypatch.delenv('RADAR_SETTING_FILE', raising=False)
    s_ = get_settings()
    assert s_ is not None
    assert Settings._instance is s_


def test_environment_variable_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    GIVEN custom RADAR_* environment variables
    WHEN get_settings() is initialized
    THEN it correctly parses verbosity level, max_workers, and boolean flags.
    """
    monkeypatch.setenv('RADAR_LOG_LEVEL', '20')
    monkeypatch.setenv('RADAR_MAX_WORKERS', '8')
    monkeypatch.setenv('RADAR_CLEAN_UNLISTED', 'true')

    s_ = get_settings()

    assert s_.verbosity_level == 20
    assert s_.max_workers == 8
    assert s_.clean_unlisted is True


@pytest.mark.parametrize(
    'invalid_level',
    ['invalid_level', '99'],
    ids=['non_numeric', 'out_of_range'],
)
def test_log_level_fallback_on_invalid_or_out_of_range(monkeypatch: pytest.MonkeyPatch, invalid_level: str) -> None:
    """
    GIVEN an invalid or out-of-range RADAR_LOG_LEVEL environment variable
    WHEN get_settings() is initialized
    THEN it safely falls back to INFO level (20).
    """
    monkeypatch.setenv('RADAR_LOG_LEVEL', invalid_level)
    assert get_settings().verbosity_level == 20


@pytest.mark.parametrize(
    'invalid_workers',
    ['-3', 'invalid_workers'],
    ids=['negative', 'non_numeric'],
)
def test_max_workers_fallback_on_invalid_or_negative(monkeypatch: pytest.MonkeyPatch, invalid_workers: str) -> None:
    """
    GIVEN an invalid or non-positive RADAR_MAX_WORKERS environment variable
    WHEN get_settings() is initialized
    THEN max_workers safely clamps to at least 1.
    """
    monkeypatch.setenv('RADAR_MAX_WORKERS', invalid_workers)
    assert get_settings().max_workers == 1


def test_file_logging_configuration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """
    GIVEN RADAR_ENABLE_FILE_LOGGING set to true with a custom RADAR_LOG_FOLDER
    WHEN get_settings() is initialized
    THEN file handler is created in log_config with rotating handler properties.
    """
    log_dir_ = tmp_path / 'test_logs'
    monkeypatch.setenv('RADAR_ENABLE_FILE_LOGGING', 'true')
    monkeypatch.setenv('RADAR_LOG_FOLDER', str(log_dir_))

    s_ = get_settings(log_filename='custom_test_log')
    assert 'file' in s_.log_config['handlers']
    assert 'file' in s_.log_config['root']['handlers']
    assert log_dir_.exists()


def test_database_connection_kwargs_builder(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    GIVEN custom POSTGRES_* environment variables including encoded options
    WHEN get_settings() is initialized
    THEN db_conn_kwargs correctly builds connection parameters with decoded options.
    """
    monkeypatch.setenv('POSTGRES_HOST', 'db.internal')
    monkeypatch.setenv('POSTGRES_PORT', '5434')
    monkeypatch.setenv('POSTGRES_DB', 'radar_test')
    monkeypatch.setenv('POSTGRES_USER', 'test_user')
    monkeypatch.setenv('POSTGRES_PASSWORD', 'test_pass')
    monkeypatch.setenv('POSTGRES_SSL_MODE', 'require')
    monkeypatch.setenv('POSTGRES_OPTIONS', '-c%20statement_timeout%3D3000')

    s_ = get_settings()
    kwargs_ = s_.db_conn_kwargs

    assert kwargs_['host'] == 'db.internal'
    assert kwargs_['port'] == 5434
    assert kwargs_['dbname'] == 'radar_test'
    assert kwargs_['user'] == 'test_user'
    assert kwargs_['password'] == 'test_pass'  # noqa: S105
    assert kwargs_['sslmode'] == 'require'
    assert kwargs_['options'] == '-c statement_timeout=3000'
    assert kwargs_['connect_timeout'] == 10


def test_reset_clears_singleton() -> None:
    """
    GIVEN an initialized Settings singleton
    WHEN Settings._reset() is invoked
    THEN Settings._instance is cleared and subsequent access creates a new instance.
    """
    _ = get_settings()
    Settings._reset()
    assert Settings._instance is None

    settings_ = get_settings()
    assert settings_ is not None
    assert Settings._instance is settings_


def test_price_cache_kwargs_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    GIVEN no RADAR_PRICE_CACHE_* environment variables set
    WHEN get_settings() is initialized
    THEN price_cache_kwargs contains all expected default keys and typed values.
    """
    for var_ in (
            'RADAR_PRICE_CACHE_DIR',
            'RADAR_PRICE_CACHE_ENABLED',
            'RADAR_PRICE_CACHE_IGNORE',
            'RADAR_PRICE_CACHE_WRITE',
            'RADAR_PRICE_CACHE_TIMEZONE',
            'RADAR_PRICE_CACHE_TRADING_START',
            'RADAR_PRICE_CACHE_DEV_MAX_AGE_MINUTES',
    ):
        monkeypatch.delenv(var_, raising=False)

    s_ = get_settings()
    kwargs_ = s_.price_cache_kwargs

    assert kwargs_['dir'] == Path('/home/default/app/cache')
    assert kwargs_['enabled'] is True
    assert kwargs_['ignore'] is False
    assert kwargs_['write'] is True
    assert kwargs_['timezone'] == ZoneInfo('America/New_York')
    assert kwargs_['trading_start'] == time(9, 30)
    assert kwargs_['dev_max_age_minutes'] == 10


def test_price_cache_kwargs_custom(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    GIVEN custom RADAR_PRICE_CACHE_* environment variables
    WHEN get_settings() is initialized
    THEN price_cache_kwargs correctly parses and reflects the custom configuration.
    """
    monkeypatch.setenv('RADAR_PRICE_CACHE_DIR', '/custom/cache/path')
    monkeypatch.setenv('RADAR_PRICE_CACHE_ENABLED', 'false')
    monkeypatch.setenv('RADAR_PRICE_CACHE_IGNORE', 'true')
    monkeypatch.setenv('RADAR_PRICE_CACHE_WRITE', 'false')
    monkeypatch.setenv('RADAR_PRICE_CACHE_TIMEZONE', 'UTC')
    monkeypatch.setenv('RADAR_PRICE_CACHE_TRADING_START', '08:00')
    monkeypatch.setenv('RADAR_PRICE_CACHE_DEV_MAX_AGE_MINUTES', '15')

    s_ = get_settings()
    kwargs_ = s_.price_cache_kwargs

    assert kwargs_['dir'] == Path('/custom/cache/path')
    assert kwargs_['enabled'] is False
    assert kwargs_['ignore'] is True
    assert kwargs_['write'] is False
    assert kwargs_['timezone'] == ZoneInfo('UTC')
    assert kwargs_['trading_start'] == time(8, 0)
    assert kwargs_['dev_max_age_minutes'] == 15


@pytest.mark.parametrize(
    ('env_var', 'invalid_val', 'error_match'),
    [
        ('RADAR_PRICE_CACHE_DEV_MAX_AGE_MINUTES', 'not_a_number', r'Invalid integer'),
        ('RADAR_PRICE_CACHE_TRADING_START', '25:99', r'Invalid time'),
        ('RADAR_PRICE_CACHE_TIMEZONE', 'Invalid/Non_Existent_Timezone', r'Invalid timezone'),
        ('RADAR_PRICE_CACHE_DIR', '   ', r'cannot be empty'),
    ],
    ids=['malformed_integer', 'malformed_time', 'malformed_timezone', 'empty_dir'],
)
def test_price_cache_invalid_env_vars_raise(
    monkeypatch: pytest.MonkeyPatch, env_var: str, invalid_val: str, error_match: str
) -> None:
    """
    GIVEN an invalid or malformed RADAR_PRICE_CACHE_* environment variable
    WHEN get_settings() is initialized
    THEN it raises ValueError with a descriptive error message.
    """
    monkeypatch.setenv(env_var, invalid_val)

    with pytest.raises(ValueError, match=error_match):
        get_settings()


def test_symbols_and_evaluable_strategies_loaded_from_yaml(write_settings_yaml: Callable[[str], Path]) -> None:
    """
    GIVEN an isolated YAML configuration with symbols, done, and evaluable_strategies
    WHEN get_settings() is initialized
    THEN symbols, undeletable_symbols, and evaluable_strategies are populated accurately.
    """
    write_settings_yaml(
        'symbols:\n'
        '  - AAPL\n'
        '  - MSFT\n'
        'done:\n'
        '  - SPY\n'
        'evaluable_strategies:\n'
        '  - sma\n'
        '  - rsi_2b\n'
    )

    s_ = get_settings()
    assert s_.symbols == ['AAPL', 'MSFT']
    assert s_.undeletable_symbols == ['SPY', 'AAPL', 'MSFT']
    assert s_.evaluable_strategies == ['sma', 'rsi_2b']


def test_rsi_input_filter_default_when_omitted(write_settings_yaml: Callable[[str], Path]) -> None:
    """
    GIVEN an isolated YAML configuration omitting rsi_input_filter
    WHEN get_settings() is initialized
    THEN rsi_input_filter evaluates to an empty string.
    """
    write_settings_yaml('symbols:\n  - SPY\n')

    s_ = get_settings()
    assert s_.rsi_input_filter == ''


@pytest.mark.parametrize(
    ('yaml_value', 'expected'),
    [
        ('price_action', 'price_action'),
        ('atr_volatility', 'atr_volatility'),
        ('sma_trend', 'sma_trend'),
        ('none', 'none'),
        ("'  price_action  '", 'price_action'),
    ],
    ids=['price_action', 'atr_volatility', 'sma_trend', 'none', 'padded_whitespace_stripped'],
)
def test_rsi_input_filter_configured_value_is_normalized(
    write_settings_yaml: Callable[[str], Path], yaml_value: str, expected: str
) -> None:
    """
    GIVEN an isolated YAML configuration with an explicitly configured rsi_input_filter, possibly padded with whitespace
    WHEN get_settings() is initialized
    THEN rsi_input_filter returns the configured filter name without surrounding whitespace.
    """
    write_settings_yaml(f'symbols:\n  - SPY\nrsi_input_filter: {yaml_value}\n')

    s_ = get_settings()
    assert s_.rsi_input_filter == expected


def test_win_probability_threshold_default_when_omitted(write_settings_yaml: Callable[[str], Path]) -> None:
    """
    GIVEN an isolated YAML configuration omitting win_probability_threshold
    WHEN get_settings() is initialized
    THEN win_probability_threshold defaults to _DEFAULT_WIN_PROBABILITY_THRESHOLD.
    """
    write_settings_yaml('symbols:\n  - SPY\n')

    s_ = get_settings()
    assert s_.win_probability_threshold == _DEFAULT_WIN_PROBABILITY_THRESHOLD
    assert isinstance(s_.win_probability_threshold, float)


def test_win_probability_threshold_custom_float(write_settings_yaml: Callable[[str], Path]) -> None:
    """
    GIVEN an isolated YAML configuration specifying a custom win_probability_threshold
    WHEN get_settings() is initialized
    THEN win_probability_threshold is correctly parsed as float.
    """
    write_settings_yaml('symbols:\n  - SPY\nwin_probability_threshold: 0.6\n')

    s_ = get_settings()
    assert s_.win_probability_threshold == 0.6
    assert isinstance(s_.win_probability_threshold, float)


@pytest.mark.parametrize(
    'yaml_snippet',
    [
        'win_probability_threshold: invalid_threshold\n',
        'stop_loss_cap_daily: invalid_cap\n',
        'stop_loss_cap_weekly: invalid_cap\n',
    ],
    ids=['win_probability_threshold', 'stop_loss_cap_daily', 'stop_loss_cap_weekly'],
)
def test_numeric_setting_invalid_type_raises(write_settings_yaml: Callable[[str], Path], yaml_snippet: str) -> None:
    """
    GIVEN an isolated YAML configuration with a non-numeric float setting
    WHEN get_settings() is initialized
    THEN it raises ValueError during float conversion.
    """
    write_settings_yaml(f'symbols:\n  - {SPY}\n{yaml_snippet}')

    with pytest.raises(ValueError, match=r'Invalid float'):
        get_settings()


def test_dev_environment_without_env_file_continues(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    GIVEN RADAR_ENV set to dev and no .env file found in the module folder or its parent directories
    WHEN get_settings() is initialized
    THEN app_environment is dev and initialization continues without loading any file.
    """
    monkeypatch.setenv('RADAR_ENV', 'dev')
    monkeypatch.setattr('radar_core.settings.dotenvy_py.find_upwards', lambda path_, levels_: None)

    assert get_settings().app_environment == 'dev'


def test_dev_environment_loads_env_file_found_upwards(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """
    GIVEN RADAR_ENV set to dev and a .env file located by the upward search
    WHEN get_settings() is initialized
    THEN the variables defined in that file are loaded into the process environment.
    """
    env_file_ = tmp_path / '.env'
    env_file_.write_text('RADAR_TEST_DOTENV_PROBE=loaded\n')
    # setenv followed by delenv lets monkeypatch restore the variable as absent after the test
    monkeypatch.setenv('RADAR_TEST_DOTENV_PROBE', 'x')
    monkeypatch.delenv('RADAR_TEST_DOTENV_PROBE')
    monkeypatch.setenv('RADAR_ENV', 'dev')
    monkeypatch.setattr('radar_core.settings.dotenvy_py.find_upwards', lambda path_, levels_: str(env_file_))

    get_settings()

    assert os.environ['RADAR_TEST_DOTENV_PROBE'] == 'loaded'
