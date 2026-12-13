"""アプリの実行ログ（Python の logging）の出力設定。

- アプリのロガー（`metadata_support` 配下）は、環境変数 LOG_LEVEL のレベル（既定は INFO）以上を出力する。
- 外部のライブラリ（litellm・httpx など）は出力が多いため、WARNING 以上だけを出力する。
- 出力先は標準エラー出力。ECS では CloudWatch Logs に送られる。

Python の logging は、設定しないと WARNING 以上しか出力しない。そのため、RUN_START・RUN_END
（実行 ID 付き）などの INFO のログを残すには、この設定が必要になる。
"""
import logging
import os

# アプリのロガーの親。各モジュールは logging.getLogger(__name__) で、この配下のロガーを使う
APP_LOGGER_NAME = "metadata_support"
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s | %(message)s"
DEFAULT_LEVEL = logging.INFO


def _level_from_env() -> int:
    """環境変数 LOG_LEVEL（DEBUG・INFO・WARNING・ERROR・CRITICAL）を数値のレベルに変換する。

    未設定・空・不正な値の場合は INFO とする。
    """
    name = (os.environ.get("LOG_LEVEL") or "").strip().upper()
    level = logging.getLevelName(name) if name else DEFAULT_LEVEL
    return level if isinstance(level, int) else DEFAULT_LEVEL


def configure_logging() -> None:
    """実行ログの出力を設定する。

    Streamlit はスクリプトを再実行するたびにこの関数を呼ぶが、root ロガーにハンドラーが
    既にある場合は basicConfig が何もしないため、出力先が重複して追加されることはない。
    """
    logging.basicConfig(level=logging.WARNING, format=LOG_FORMAT)
    logging.getLogger(APP_LOGGER_NAME).setLevel(_level_from_env())
