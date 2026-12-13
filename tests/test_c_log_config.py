"""アプリの実行ログの出力設定（app/custom/log_config.py）の単体テスト。

root ロガーとアプリのロガー（metadata_support）の状態は、テストのあとで元に戻す。
"""
import contextlib
import logging

import pytest

from metadata_support.app.custom import log_config


@pytest.fixture
def isolated_logging():
    """root・アプリのロガーを返し、テストの終了後にそれぞれのレベルを元に戻す。"""
    root = logging.getLogger()
    app_logger = logging.getLogger(log_config.APP_LOGGER_NAME)
    root_level, app_level = root.level, app_logger.level
    yield root, app_logger
    root.setLevel(root_level)
    app_logger.setLevel(app_level)


@contextlib.contextmanager
def _root_without_handlers(root):
    """root ロガーのハンドラーを一時的に空にし、抜けるときに元のハンドラーに戻す。

    pytest はテストの本体の実行中に root ロガーへ自身のハンドラーを付けるため、テストの本体の中で使う。
    """
    saved = root.handlers[:]
    root.handlers.clear()
    try:
        yield
    finally:
        for handler in root.handlers:
            if handler not in saved:
                handler.close()
        root.handlers[:] = saved


# --- _level_from_env -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("DEBUG", logging.DEBUG),
        ("INFO", logging.INFO),
        ("WARNING", logging.WARNING),
        ("ERROR", logging.ERROR),
        ("CRITICAL", logging.CRITICAL),
        ("debug", logging.DEBUG),
        ("  warning  ", logging.WARNING),
    ],
)
def test_level_from_env_valid_names(monkeypatch, value, expected):
    """LOG_LEVEL のレベル名（大文字・小文字、前後の空白によらない）を、数値のレベルに変換すること。"""
    monkeypatch.setenv("LOG_LEVEL", value)
    assert log_config._level_from_env() == expected


@pytest.mark.parametrize("value", [None, "", "   ", "VERBOSE", "10"], ids=["unset", "empty", "blank", "unknown", "number"])
def test_level_from_env_defaults_to_info(monkeypatch, value):
    """LOG_LEVEL が未設定・空・不正な値（レベル名でない）の場合は、INFO とすること。"""
    if value is None:
        monkeypatch.delenv("LOG_LEVEL", raising=False)
    else:
        monkeypatch.setenv("LOG_LEVEL", value)
    assert log_config._level_from_env() == logging.INFO


# --- configure_logging ---------------------------------------------------------------


def test_configure_logging_sets_root_and_app_levels(isolated_logging, monkeypatch):
    """root ロガーには WARNING 以上を標準エラー出力に出すハンドラーを付け、アプリのロガーは LOG_LEVEL のレベルにすること。"""
    root, app_logger = isolated_logging
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    with _root_without_handlers(root):
        log_config.configure_logging()
        handlers = root.handlers[:]

    assert root.level == logging.WARNING
    assert len(handlers) == 1
    assert isinstance(handlers[0], logging.StreamHandler)
    assert handlers[0].formatter._fmt == log_config.LOG_FORMAT
    assert app_logger.level == logging.DEBUG
    # 外部のライブラリ（アプリのロガーの配下でないもの）は WARNING 以上だけを出力する
    assert logging.getLogger("external_library_for_test").getEffectiveLevel() == logging.WARNING
    assert logging.getLogger("metadata_support.module_for_test").getEffectiveLevel() == logging.DEBUG


def test_configure_logging_defaults_app_level_to_info(isolated_logging, monkeypatch):
    """LOG_LEVEL が未設定なら、アプリのロガーは INFO 以上を出力すること。"""
    _root, app_logger = isolated_logging
    monkeypatch.delenv("LOG_LEVEL", raising=False)

    log_config.configure_logging()

    assert app_logger.level == logging.INFO


def test_configure_logging_twice_does_not_duplicate_handlers(isolated_logging, monkeypatch):
    """再実行のたびに呼んでもハンドラーは増えず、アプリのロガーのレベルは最新の LOG_LEVEL に合わせること。"""
    root, app_logger = isolated_logging
    with _root_without_handlers(root):
        monkeypatch.setenv("LOG_LEVEL", "INFO")
        log_config.configure_logging()
        monkeypatch.setenv("LOG_LEVEL", "ERROR")

        log_config.configure_logging()
        handler_count = len(root.handlers)

    assert handler_count == 1
    assert app_logger.level == logging.ERROR


def test_configure_logging_keeps_existing_root_handlers(isolated_logging, monkeypatch):
    """root ロガーに既にハンドラーがある場合は、root のハンドラー・レベルを変えず、アプリのロガーのレベルだけを設定すること。"""
    root, app_logger = isolated_logging
    existing = logging.NullHandler()
    root.setLevel(logging.CRITICAL)
    monkeypatch.setenv("LOG_LEVEL", "WARNING")

    with _root_without_handlers(root):
        root.addHandler(existing)
        log_config.configure_logging()
        handlers = root.handlers[:]

    assert handlers == [existing]
    assert root.level == logging.CRITICAL
    assert app_logger.level == logging.WARNING
