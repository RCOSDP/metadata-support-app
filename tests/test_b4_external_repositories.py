"""外部リポジトリの設定（config/external_repositories.toml）の読み込みと検査の単体テスト（処理ブロック No.4）。

同梱の設定ファイルを変えたら、反映の前にこのファイルのテストを実行して、設定に誤りがないことを確かめる。
リポジトリの追加や対象の切り替えをした場合は、同梱の設定を確かめるテスト（test_shipped_config_*）も合わせて直す。
"""
import logging

import pytest

from metadata_support.app.custom import external_repositories as er
from metadata_support.app.custom.external_repositories import (
    DEFAULT_CONFIG_PATH,
    ExternalRepositoriesConfigError,
    load_repositories,
    preload_repository_keys,
    survey_name_repository_keys,
)
from metadata_support.wrappers.literature import oai_pmh_wrapper
from metadata_support.wrappers.literature.oai_pmh_wrapper import repository_option_label

LOGGER = "metadata_support.app.custom.external_repositories"

# 正しい設定の例（OAI-PMH のリポジトリ 1 件）
OAI_ENTRY = """
[[repositories]]
key = "TESTREPO"
label = "試験用リポジトリ"
method = "oai_pmh"
url = "https://repo.example.org/oai"
metadata_prefix = "jpcoar_2.0"
"""

JDCAT_ENTRY = """
[[repositories]]
key = "JDCAT"
label = "人文学・社会科学データカタログ"
method = "jdcat_api"
url = "https://jdcat.example.org/oai"
metadata_prefix = "jpcoar_1.0"
search_url = "https://jdcat.example.org/api/records/"
"""


def write_config(tmp_path, text, name="repositories.toml"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def load_error(tmp_path, text) -> str:
    with pytest.raises(ExternalRepositoriesConfigError) as excinfo:
        load_repositories(write_config(tmp_path, text))
    return str(excinfo.value)


# ── 同梱の設定ファイル ──────────────────────────────────────────────
def test_shipped_config_has_initial_settings():
    """同梱の設定ファイルは、初期の設定（JDCAT・JGSSDDS・RUDA・CSRDA の 4 つのリポジトリ）になっていること。"""
    repos = load_repositories(DEFAULT_CONFIG_PATH)

    assert list(repos) == ["JDCAT", "JGSSDDS", "RUDA", "CSRDA"]
    assert {key: (r["url"], r["metadata_prefix"], r["label"], r["display_name"]) for key, r in repos.items()} == {
        "JDCAT": ("https://jdcat.jsps.go.jp/oai", "jpcoar_1.0", "人文学・社会科学データカタログ", "JDCAT"),
        "JGSSDDS": ("https://jgssdds.repo.nii.ac.jp//oai", "jpcoar_1.0", "JGSSデータダウンロードシステム", "JGSSDDS"),
        "RUDA": ("https://ruda.repo.nii.ac.jp/oai", "jpcoar_2.0", "立教大学データアーカイブ", "RUDA"),
        "CSRDA": ("https://ssjda.iss.u-tokyo.ac.jp/Direct/oai2/", "oai_dc", "東京大学社会科学研究所データアーカイブ", "SSJDA"),
    }
    assert repos["JDCAT"]["search_url"] == "https://jdcat.jsps.go.jp/api/records/"
    assert all(r["enabled"] for r in repos.values())


def test_shipped_config_has_initial_targets():
    """同梱の設定では、事前取得の対象が JGSSDDS・RUDA・CSRDA、調査名の抽出の対象が JDCAT・CSRDA であること。"""
    repos = load_repositories(DEFAULT_CONFIG_PATH)

    assert preload_repository_keys(repos) == ["JGSSDDS", "RUDA", "CSRDA"]
    assert survey_name_repository_keys(repos) == {"JDCAT", "CSRDA"}


# ── 設定ファイルの場所 ──────────────────────────────────────────────
@pytest.mark.parametrize("env_value", [None, ""])
def test_config_path_defaults_to_repository_config(monkeypatch, env_value):
    """環境変数 EXTERNAL_REPOSITORIES_CONFIG が未設定・空の場合は、リポジトリの config/external_repositories.toml を使うこと。"""
    if env_value is None:
        monkeypatch.delenv(er.CONFIG_PATH_ENV, raising=False)
    else:
        monkeypatch.setenv(er.CONFIG_PATH_ENV, env_value)

    assert er.config_path() == DEFAULT_CONFIG_PATH
    assert DEFAULT_CONFIG_PATH.parts[-2:] == ("config", "external_repositories.toml")


def test_load_repositories_reads_path_from_environment(monkeypatch, tmp_path):
    """引数でファイルを指定しない場合は、環境変数 EXTERNAL_REPOSITORIES_CONFIG のファイルを読むこと。"""
    path = write_config(tmp_path, OAI_ENTRY)
    monkeypatch.setenv(er.CONFIG_PATH_ENV, str(path))

    assert list(load_repositories()) == ["TESTREPO"]


# ── 正しい設定 ──────────────────────────────────────────────
def test_optional_fields_take_default_values(tmp_path):
    """display_name・enabled・extract_survey_name を省略した場合は、それぞれ key・true・false になること。"""
    repos = load_repositories(write_config(tmp_path, OAI_ENTRY))

    assert repos == {"TESTREPO": {
        "key": "TESTREPO", "display_name": "TESTREPO", "label": "試験用リポジトリ", "method": "oai_pmh",
        "url": "https://repo.example.org/oai", "metadata_prefix": "jpcoar_2.0",
        "enabled": True, "extract_survey_name": False,
    }}


def test_label_can_be_omitted(tmp_path, monkeypatch):
    """label を省略した場合は空にし、画面の選択肢には表示名だけを出すこと（書いた場合は括弧で付ける）。"""
    text = OAI_ENTRY.replace('label = "試験用リポジトリ"\n', 'display_name = "test"\n') + OAI_ENTRY.replace(
        "TESTREPO", "LABELED")
    repos = load_repositories(write_config(tmp_path, text))
    monkeypatch.setattr(oai_pmh_wrapper, "OAI_REPOSITORIES", repos)

    assert repos["TESTREPO"]["label"] == ""
    assert repository_option_label("TESTREPO") == "test"
    assert repository_option_label("LABELED") == "LABELED (試験用リポジトリ)"
    # 設定にないリポジトリは、内部の名前のまま
    assert repository_option_label("UNKNOWN") == "UNKNOWN"


def test_values_are_trimmed_and_flags_are_read(tmp_path):
    """文字列の前後の空白は除き、enabled・extract_survey_name・display_name は書いたとおりに読むこと。"""
    text = JDCAT_ENTRY.replace('key = "JDCAT"', 'key = " JDCAT "') + (
        'display_name = "JDCat"\nenabled = true\nextract_survey_name = true\n'
    )
    repos = load_repositories(write_config(tmp_path, text))

    assert repos["JDCAT"]["key"] == "JDCAT"
    assert repos["JDCAT"]["display_name"] == "JDCat"
    assert repos["JDCAT"]["search_url"] == "https://jdcat.example.org/api/records/"
    assert repos["JDCAT"]["extract_survey_name"] is True
    assert survey_name_repository_keys(repos) == {"JDCAT"}
    assert preload_repository_keys(repos) == []


def test_disabled_repositories_are_checked_but_excluded(tmp_path, caplog):
    """enabled = false のリポジトリは検査したうえで結果から除き、読み込んだリポジトリをログに記録すること。"""
    text = JDCAT_ENTRY + "enabled = false\n" + OAI_ENTRY
    with caplog.at_level(logging.INFO, logger=LOGGER):
        repos = load_repositories(write_config(tmp_path, text))

    assert list(repos) == ["TESTREPO"]
    assert any(m.startswith("EXTERNAL_REPOS_CONFIG_LOADED | path=") and m.endswith("| enabled=TESTREPO")
               for m in caplog.messages)


def test_disabled_repository_with_errors_is_rejected(tmp_path):
    """enabled = false のリポジトリでも、設定に誤りがあればエラーにすること（有効に戻したときに気づけるようにする）。"""
    message = load_error(tmp_path, OAI_ENTRY.replace('"jpcoar_2.0"', '"ddi"') + "enabled = false\n")

    assert "metadata_prefix は oai_dc／jpcoar_1.0／jpcoar_2.0 のいずれかです" in message


def test_all_repositories_disabled(tmp_path, caplog):
    """すべてのリポジトリを無効にした場合は、空の結果を返し、ログには「-」と記録すること。"""
    with caplog.at_level(logging.INFO, logger=LOGGER):
        repos = load_repositories(write_config(tmp_path, OAI_ENTRY + "enabled = false\n"))

    assert repos == {}
    assert any(m.endswith("| enabled=-") for m in caplog.messages)


def test_repositories_keep_written_order(tmp_path):
    """リポジトリは設定ファイルに書いた順に返すこと（画面の選択肢の並び順になる）。"""
    text = OAI_ENTRY.replace("TESTREPO", "BREPO") + JDCAT_ENTRY + OAI_ENTRY.replace("TESTREPO", "AREPO")

    assert list(load_repositories(write_config(tmp_path, text))) == ["BREPO", "JDCAT", "AREPO"]


# ── 設定ファイル全体の誤り ──────────────────────────────────────────────
def test_missing_file_is_rejected(tmp_path, caplog):
    """設定ファイルがない場合は、EXTERNAL_REPOS_CONFIG_ERROR をログに出して例外を送出すること。"""
    path = tmp_path / "missing.toml"
    with caplog.at_level(logging.ERROR, logger=LOGGER), pytest.raises(ExternalRepositoriesConfigError) as excinfo:
        load_repositories(path)

    assert str(excinfo.value).startswith(f"外部リポジトリの設定（{path}）に誤りがあります：設定ファイルを読み込めません（")
    assert [r.levelno for r in caplog.records] == [logging.ERROR]
    assert caplog.messages[0].startswith(f"EXTERNAL_REPOS_CONFIG_ERROR | path={path} | errors=設定ファイルを読み込めません（")


def test_invalid_toml_is_rejected(tmp_path):
    """TOML として読めない場合は、例外を送出すること。"""
    assert "設定ファイルを読み込めません" in load_error(tmp_path, '[[repositories]]\nkey = "RUDA\n')


def test_non_utf8_file_is_rejected(tmp_path):
    """UTF-8 でないファイルは、例外を送出すること。"""
    path = tmp_path / "sjis.toml"
    path.write_bytes(OAI_ENTRY.replace("試験用リポジトリ", "試験").encode("shift_jis"))
    with pytest.raises(ExternalRepositoriesConfigError, match="設定ファイルを読み込めません"):
        load_repositories(path)


@pytest.mark.parametrize("text", ["", 'repositories = "RUDA"\n', "repositories = []\n"])
def test_no_repositories_is_rejected(tmp_path, text):
    """[[repositories]] が 1 件もない（または配列でない）場合は、例外を送出すること。"""
    assert "[[repositories]] が 1 件もありません" in load_error(tmp_path, text)


def test_unknown_top_level_item_is_rejected(tmp_path):
    """[[repositories]] 以外の項目がある場合は、例外を送出すること（書き間違いに気づけるようにする）。"""
    assert "不明な項目があります：repository" in load_error(tmp_path, 'repository = "x"\n' + OAI_ENTRY)


def test_non_table_entry_is_rejected(tmp_path):
    """repositories の要素が表（[[repositories]]）でない場合は、例外を送出すること。"""
    assert "1 件目の [[repositories]]：[[repositories]] の形で書いてください" in load_error(
        tmp_path, 'repositories = ["RUDA"]\n',
    )


def test_duplicate_key_is_rejected(tmp_path):
    """key が重複する場合は、例外を送出すること。"""
    message = load_error(tmp_path, OAI_ENTRY + OAI_ENTRY)

    assert "2 件目の [[repositories]]：key「TESTREPO」がほかのリポジトリと重複しています" in message


def test_second_jdcat_is_rejected_as_duplicate(tmp_path):
    """jdcat_api のリポジトリを 2 件書いた場合は、key（JDCAT）の重複として例外を送出すること。"""
    assert "key「JDCAT」がほかのリポジトリと重複しています" in load_error(tmp_path, JDCAT_ENTRY + JDCAT_ENTRY)


def test_all_errors_are_reported_together(tmp_path, caplog):
    """複数の誤りがある場合は、すべてをまとめて 1 回のエラーで知らせること。"""
    text = OAI_ENTRY.replace('url = "https://repo.example.org/oai"\n', "") + OAI_ENTRY.replace(
        '"oai_pmh"', '"api"').replace("TESTREPO", "OTHER")
    with caplog.at_level(logging.ERROR, logger=LOGGER):
        message = load_error(tmp_path, text)

    assert "1 件目の [[repositories]]（key='TESTREPO'）：url がありません" in message
    assert "2 件目の [[repositories]]（key='OTHER'）：method は \"oai_pmh\" か \"jdcat_api\" のどちらかです" in message
    assert len(caplog.records) == 1


# ── 1 件のリポジトリの誤り ──────────────────────────────────────────────
@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        pytest.param('url = "https://repo.example.org/oai"\n', "", "url がありません", id="missing_required"),
        pytest.param('label = "試験用リポジトリ"', 'label = "試験用"\nenable = false', "不明な項目があります：enable",
                     id="unknown_field"),
        pytest.param('label = "試験用リポジトリ"', 'label = "  "', "label は空でない文字列で書いてください", id="blank_text"),
        pytest.param('key = "TESTREPO"', "key = 1", "key は空でない文字列で書いてください", id="non_text"),
        pytest.param('label = "試験用リポジトリ"', 'label = "試験用"\nenabled = "false"',
                     "enabled は true か false で書いてください", id="non_bool"),
        pytest.param('key = "TESTREPO"', 'key = "TEST REPO"', "key に使えるのは英数字・「_」・「-」だけです", id="key_chars"),
        pytest.param('"oai_pmh"', '"api"', 'method は "oai_pmh" か "jdcat_api" のどちらかです', id="method"),
        pytest.param('"jpcoar_2.0"', '"ddi"', "metadata_prefix は oai_dc／jpcoar_1.0／jpcoar_2.0 のいずれかです",
                     id="metadata_prefix"),
        pytest.param('"https://repo.example.org/oai"', '"ftp://repo.example.org/oai"',
                     "url は http:// か https:// で始まる URL で書いてください", id="url_scheme"),
        pytest.param('label = "試験用リポジトリ"', 'label = "試験用"\nsearch_url = "https://repo.example.org/api"',
                     'search_url は method = "jdcat_api" のリポジトリにだけ書けます', id="search_url_on_oai_pmh"),
    ],
)
def test_invalid_oai_pmh_entry_is_rejected(tmp_path, old, new, expected):
    """OAI-PMH のリポジトリの設定に誤りがある場合は、どの項目が誤りかを示して例外を送出すること。"""
    assert old in OAI_ENTRY
    message = load_error(tmp_path, OAI_ENTRY.replace(old, new))

    assert expected in message
    assert "1 件目の [[repositories]]" in message


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        pytest.param('key = "JDCAT"', 'key = "JDCAT2"', 'method = "jdcat_api" のリポジトリの key は JDCAT にしてください',
                     id="key"),
        pytest.param('search_url = "https://jdcat.example.org/api/records/"\n', "",
                     'method = "jdcat_api" のリポジトリには search_url が必要です', id="missing_search_url"),
        pytest.param('"https://jdcat.example.org/api/records/"', '"jdcat.example.org/api/records/"',
                     "search_url は http:// か https:// で始まる URL で書いてください", id="search_url_scheme"),
    ],
)
def test_invalid_jdcat_entry_is_rejected(tmp_path, old, new, expected):
    """JDCat（jdcat_api）のリポジトリの設定に誤りがある場合は、例外を送出すること。"""
    assert old in JDCAT_ENTRY
    assert expected in load_error(tmp_path, JDCAT_ENTRY.replace(old, new))
