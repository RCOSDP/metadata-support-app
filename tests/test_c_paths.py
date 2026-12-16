"""作業ディレクトリと外部リポジトリのレコードの保存先の決め方（app/custom/paths.py）の単体テスト。"""
import os

import pytest

from metadata_support.app.custom import paths


def test_repo_root_is_repository_root():
    """REPO_ROOT は、リポジトリのルート（pyproject.toml と metadata_support/ がある場所）であること。"""
    assert (paths.REPO_ROOT / "pyproject.toml").is_file()
    assert (paths.REPO_ROOT / "metadata_support" / "src" / "metadata_support").is_dir()


# --- default_home_dir ----------------------------------------------------------------


def test_home_dir_from_env(monkeypatch, tmp_path):
    """環境変数 METADATA_SUPPORT_HOME が設定されていれば、その値を作業ディレクトリにすること。"""
    monkeypatch.setenv("METADATA_SUPPORT_HOME", str(tmp_path))
    assert paths.default_home_dir() == str(tmp_path)


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_home_dir_defaults_to_repo_root(monkeypatch, value):
    """METADATA_SUPPORT_HOME が未設定・空の場合は、リポジトリのルートを作業ディレクトリにすること。"""
    if value is None:
        monkeypatch.delenv("METADATA_SUPPORT_HOME", raising=False)
    else:
        monkeypatch.setenv("METADATA_SUPPORT_HOME", value)
    assert paths.default_home_dir() == str(paths.REPO_ROOT)


def test_home_dir_does_not_depend_on_cwd(monkeypatch, tmp_path):
    """既定の作業ディレクトリは、起動時のカレントディレクトリによらないこと。"""
    monkeypatch.delenv("METADATA_SUPPORT_HOME", raising=False)
    monkeypatch.chdir(tmp_path)
    assert paths.default_home_dir() == str(paths.REPO_ROOT)


# --- default_oai_db_base_path --------------------------------------------------------


def test_oai_db_path_from_env(monkeypatch, tmp_path):
    """環境変数 OAI_DB_PATH が設定されていれば、作業ディレクトリによらずその値を保存先にすること。"""
    monkeypatch.setenv("OAI_DB_PATH", str(tmp_path / "db"))
    assert paths.default_oai_db_base_path("/unused/home") == str(tmp_path / "db")


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_oai_db_path_defaults_under_home(monkeypatch, tmp_path, value):
    """OAI_DB_PATH が未設定・空の場合は、{作業ディレクトリ}/oai_repo_db を保存先にすること。"""
    if value is None:
        monkeypatch.delenv("OAI_DB_PATH", raising=False)
    else:
        monkeypatch.setenv("OAI_DB_PATH", value)
    assert paths.default_oai_db_base_path(str(tmp_path)) == os.path.join(str(tmp_path), "oai_repo_db")
