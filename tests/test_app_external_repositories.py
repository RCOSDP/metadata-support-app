"""外部リポジトリの設定（config/external_repositories.toml）の変更が、アプリと事前取得のコマンドに反映されることのテスト。

アプリのテストは conftest.py の app_harness で画面の操作から生成完了までを実行する。設定は起動時（モジュールの
読み込み時）に読むため、テスト用の設定ファイルを読み込んだ結果に、読み込み済みのモジュールの値を差し替える。
起動時に設定の誤りで止まることは、別のプロセスでモジュールを読み込んで確かめる。
"""
import json
import os
import re
import subprocess
import sys

from metadata_support.app.custom import oai_preload
from metadata_support.app.custom.external_repositories import load_repositories, preload_repository_keys
from metadata_support.wrappers.literature import oai_pmh_wrapper

from conftest import APP_PATH, REPO_ROOT

# 初期の設定から JDCAT と RUDA を無効にし、試験用のリポジトリ（調査名を抽出する）を追加した設定
CUSTOM_CONFIG = """
[[repositories]]
key = "JDCAT"
label = "人文学・社会科学データカタログ"
method = "jdcat_api"
url = "https://jdcat.jsps.go.jp/oai"
metadata_prefix = "jpcoar_1.0"
search_url = "https://jdcat.jsps.go.jp/api/records/"
enabled = false

[[repositories]]
key = "JGSSDDS"
label = "JGSSデータダウンロードシステム"
method = "oai_pmh"
url = "https://jgssdds.repo.nii.ac.jp//oai"
metadata_prefix = "jpcoar_1.0"

[[repositories]]
key = "RUDA"
label = "立教大学データアーカイブ"
method = "oai_pmh"
url = "https://ruda.repo.nii.ac.jp/oai"
metadata_prefix = "jpcoar_2.0"
enabled = false

[[repositories]]
key = "CSRDA"
display_name = "SSJDA"
label = "東京大学社会科学研究所データアーカイブ"
method = "oai_pmh"
url = "https://ssjda.iss.u-tokyo.ac.jp/Direct/oai2/"
metadata_prefix = "oai_dc"

[[repositories]]
key = "TESTREPO"
display_name = "試験リポジトリ"
method = "oai_pmh"
url = "https://repo.example.org/oai"
metadata_prefix = "jpcoar_2.0"
extract_survey_name = true
"""


def use_config(monkeypatch, tmp_path, text):
    """テスト用の設定ファイルを読み込み、アプリと事前取得のコマンドが使う値を差し替える。"""
    path = tmp_path / "external_repositories.toml"
    path.write_text(text, encoding="utf-8")
    repos = load_repositories(path)
    monkeypatch.setattr(oai_pmh_wrapper, "OAI_REPOSITORIES", repos)
    monkeypatch.setattr(oai_preload, "PRELOAD_REPOS", preload_repository_keys(repos))
    return repos


def run_python(code: str, config_path, tmp_path) -> subprocess.CompletedProcess:
    """指定した設定ファイルを使う別のプロセスで、Python のコードを実行する（ネットワークには接続しない）。"""
    env = dict(os.environ)
    env.update({
        "EXTERNAL_REPOSITORIES_CONFIG": str(config_path),
        "PYTHONPATH": str(REPO_ROOT / "metadata_support" / "src"),
        "OAI_DB_PATH": str(tmp_path / "oai_repo_db"),
        "DDI_SKIP_AUTO_BUILD": "1",
    })
    return subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=120,
    )


# ── アプリへの反映 ──────────────────────────────────────────────
def test_repository_settings_are_reflected_in_generation(app_harness, monkeypatch, tmp_path):
    """設定で無効にしたリポジトリは画面に出ず、追加したリポジトリは画面に出て、検索・調査名の抽出・記録に使われること。"""
    use_config(monkeypatch, tmp_path, CUSTOM_CONFIG)
    app_harness.write_preload("TESTREPO", [{
        "id": "TESTREPO:0001",
        "title": "社会意識調査2020",
        "text": "社会意識調査2020 全国の成人を対象とした意識調査",
        "source_repository": "TESTREPO",
        "fields": {"タイトル": "社会意識調査2020", "URI": "https://example.org/testrepo/0001"},
    }])
    at = app_harness.open()
    at.checkbox[0].check().run()

    # 無効にした JDCAT・RUDA は選択肢に出ない。追加したリポジトリは表示名で出る（説明〈label〉を省略したため
    # 括弧を付けない）。初期値はすべて選択
    multiselect = at.multiselect[0]
    assert multiselect.options == [
        "JGSSDDS (JGSSデータダウンロードシステム)",
        "SSJDA (東京大学社会科学研究所データアーカイブ)",
        "試験リポジトリ",
    ]
    assert multiselect.value == ["JGSSDDS", "CSRDA", "TESTREPO"]

    multiselect.set_value(["TESTREPO"]).run()
    app_harness.generate()

    assert not app_harness.at.exception
    llm = app_harness.llm
    # extract_survey_name = true のため、調査名を抽出して検索語に加える
    assert len(llm.calls_of("survey_name")) == 1
    rerank_prompt = llm.calls_of("rerank_external")[0]["prompt"]
    assert "候補は複数の外部リポジトリ（JGSSDDS / CSRDA / TESTREPO）から取得されています。" in rerank_prompt
    assert "[0] (source=TESTREPO) 社会意識調査2020" in rerank_prompt

    run_dir = app_harness.run_dirs()[0]
    evidence = json.loads((run_dir / "evidence.json").read_text(encoding="utf-8"))
    assert evidence["external_search"]["repositories"] == ["TESTREPO"]
    assert [(r["source"], r["record_id"], r["url"]) for r in evidence["external_search"]["selected_records"]] == [(
        "TESTREPO", "TESTREPO:0001",
        "https://repo.example.org/oai?verb=GetRecord&metadataPrefix=jpcoar_2.0&identifier=0001",
    )]
    related = next(f for f in evidence["fields"] if f["name"] == "関連情報")
    assert related["value"] == "社会意識調査2020 (https://example.org/testrepo/0001)"
    log7 = (run_dir / "log7_jdcat_search.txt").read_text(encoding="utf-8")
    assert "[BM25検索 (JGSSDDS/CSRDA/TESTREPO)]" in log7
    # 無効にした JDCAT は、再ランキングの見出しにも書かない
    assert "[統合LLM再ランキング (JGSSDDS/CSRDA/TESTREPO)]" in log7
    # 根拠情報には、追加したリポジトリの表示名を出す
    related_html = [e for e in app_harness.evidence_expanders()]
    assert any("試験リポジトリ / TESTREPO:0001" in m.value for e in related_html for m in e.markdown)


def test_survey_name_is_not_extracted_for_repository_without_setting(app_harness, monkeypatch, tmp_path):
    """extract_survey_name を書いていない（false の）リポジトリだけを選んだ場合は、調査名を抽出しないこと。"""
    use_config(monkeypatch, tmp_path, CUSTOM_CONFIG)
    at = app_harness.open()
    at.checkbox[0].check().run()
    at.multiselect[0].set_value(["JGSSDDS"]).run()
    app_harness.generate()

    assert not app_harness.at.exception
    assert app_harness.llm.calls_of("survey_name") == []


def test_default_settings_log_headings(app_harness):
    """初期の設定では、処理ログ（log7）の見出しと、再ランキングのプロンプトに入れるリポジトリの名前が、設定の順に並ぶこと。"""
    app_harness.generate()

    log7 = (app_harness.run_dirs()[0] / "log7_jdcat_search.txt").read_text(encoding="utf-8")
    assert "[BM25検索 (JGSSDDS/RUDA/CSRDA)]" in log7
    assert "[統合LLM再ランキング (JDCAT + JGSSDDS/RUDA/CSRDA)]" in log7
    assert " / ".join(oai_pmh_wrapper.OAI_REPOSITORIES) == "JDCAT / JGSSDDS / RUDA / CSRDA"


# ── 事前取得のコマンドと、起動時の検査 ──────────────────────────────────────────────
def test_preload_targets_follow_settings():
    """事前取得の対象は、設定で有効な method = "oai_pmh" のリポジトリであること（初期の設定では JGSSDDS・RUDA・CSRDA）。"""
    assert oai_preload.PRELOAD_REPOS == preload_repository_keys(oai_pmh_wrapper.OAI_REPOSITORIES)
    assert oai_preload.PRELOAD_REPOS == ["JGSSDDS", "RUDA", "CSRDA"]


def test_preload_command_skips_disabled_repositories(tmp_path):
    """事前取得のコマンドは、設定で無効にしたリポジトリを取得しないこと（対象がなければ何も取得せずに終わる）。"""
    config = tmp_path / "disabled.toml"
    # JDCAT（事前取得の対象外）と、無効にした OAI-PMH のリポジトリだけの設定
    jdcat, oai = CUSTOM_CONFIG.split("[[repositories]]")[1:3]
    config.write_text(
        "[[repositories]]" + jdcat.replace("enabled = false\n", "") + "[[repositories]]" + oai + "enabled = false\n",
        encoding="utf-8",
    )
    result = run_python(
        "from metadata_support.app.custom import oai_preload; print(oai_preload.PRELOAD_REPOS); oai_preload.main()",
        config, tmp_path,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["[]"]
    assert re.search(r"OAI_PRELOAD_START \| path=\S+ \| repos=$", result.stderr, flags=re.MULTILINE)
    assert not (tmp_path / "oai_repo_db" / "preloaded").exists() or not any((tmp_path / "oai_repo_db" / "preloaded").iterdir())


def test_startup_stops_when_settings_have_errors(tmp_path):
    """設定に誤りがあると、事前取得のコマンドはエラーで終了し、アプリは画面を開いたときにエラーになること。

    どちらも、誤りの内容を実行ログ（EXTERNAL_REPOS_CONFIG_ERROR）に出す。
    """
    config = tmp_path / "broken.toml"
    config.write_text(CUSTOM_CONFIG.replace('"jpcoar_2.0"\nextract_survey_name', '"ddi"\nextract_survey_name'),
                      encoding="utf-8")
    expected = "5 件目の [[repositories]]（key='TESTREPO'）：metadata_prefix は"

    for module in ("metadata_support.app.custom.oai_preload", "metadata_support.wrappers.literature.jdcat_search"):
        result = run_python(f"import {module}", config, tmp_path)
        assert result.returncode != 0
        assert "EXTERNAL_REPOS_CONFIG_ERROR" in result.stderr
        assert "ExternalRepositoriesConfigError" in result.stderr
        assert expected in result.stderr

    # アプリの画面を開くと例外になり、画面には何も表示されない（生成できない）。画面のエラーは詳細を伏せた
    # Streamlit の定型文（.streamlit/config.toml の showErrorDetails = "none"）で、誤りの内容は実行ログに出る
    result = run_python(
        "from streamlit.testing.v1 import AppTest\n"
        f"at = AppTest.from_file({str(APP_PATH)!r}, default_timeout=60)\n"
        "at.run()\n"
        "print([e.message for e in at.exception])\n"
        "print(len(at.markdown), len(at.button))\n",
        config, tmp_path,
    )
    assert result.returncode == 0, result.stderr
    exceptions, counts = result.stdout.splitlines()[-2:]
    assert "This app has encountered an error." in exceptions
    assert expected not in exceptions
    assert counts == "0 0"
    assert "EXTERNAL_REPOS_CONFIG_ERROR" in result.stderr and expected in result.stderr
