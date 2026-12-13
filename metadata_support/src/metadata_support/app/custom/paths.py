"""作業ディレクトリと、外部リポジトリのレコードの保存先の決め方。

config.py と、アプリの起動前に実行する外部データの事前取得（oai_preload.py）の両方で使う。
oai_preload.py が config.py を import すると項目定義の読み込みまで走るため、パスの決め方だけをここに分けている。

- METADATA_SUPPORT_HOME: 作業ディレクトリ。未設定（空）の場合はリポジトリのルート
- OAI_DB_PATH: 外部リポジトリのレコードの保存先。未設定（空）の場合は {作業ディレクトリ}/oai_repo_db
どちらも起動時のカレントディレクトリには依存しない。
"""
import os
from pathlib import Path

# このファイルは <リポジトリのルート>/metadata_support/src/metadata_support/app/custom/paths.py にある
REPO_ROOT = Path(__file__).resolve().parents[5]


def default_home_dir() -> str:
    """作業ディレクトリ（環境変数 METADATA_SUPPORT_HOME。未設定・空の場合はリポジトリのルート）。"""
    return os.environ.get("METADATA_SUPPORT_HOME") or str(REPO_ROOT)


def default_oai_db_base_path(home_dir: str) -> str:
    """外部リポジトリのレコードの保存先（環境変数 OAI_DB_PATH。未設定・空の場合は {home_dir}/oai_repo_db）。"""
    return os.environ.get("OAI_DB_PATH") or os.path.join(home_dir, "oai_repo_db")
