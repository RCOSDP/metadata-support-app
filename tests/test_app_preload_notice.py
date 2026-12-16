"""アプリ本体（app_custom_no_vector.py）の、事前取得の結果の注意の表示のテスト。

conftest.py の app_harness で、事前取得のファイル（records_・status_）をテスト用のフォルダに用意してから
画面を開き、サイドバーの「外部データの利用」の操作に応じた表示を確かめる。
"""
import logging

from metadata_support.app.custom.preload_notice import MISSING_MESSAGE, PARTIAL_MESSAGE

ALL_REPOS = ["JDCAT", "JGSSDDS", "RUDA", "CSRDA"]


def sidebar_warnings(harness) -> list[str]:
    return [w.value for w in harness.at.sidebar.warning]


def prepare(harness, statuses: dict[str, str]):
    """リポジトリごとに事前取得のファイルを用意する。failed はレコードを保存しない（事前取得と同じ）。"""
    for repo, status in statuses.items():
        if status != "failed":
            harness.write_preload(repo, [{"id": f"{repo}:1", "title": "架空の調査", "source_repository": repo}])
        harness.write_preload_status(repo, status)


def test_no_notice_while_external_data_is_off(app_harness):
    """外部データの利用がオフ（初期値）の間は、取得できなかったリポジトリがあっても表示しないこと。"""
    at = app_harness.open()  # 事前取得のファイルがない（すべて取得なし）

    assert not at.exception
    assert sidebar_warnings(app_harness) == []


def test_notice_appears_with_repository_list(app_harness):
    """外部データの利用をオンにすると、検索対象リポジトリの欄と同時に、取得なし・一部欠けの注意を表示すること。"""
    prepare(app_harness, {"JGSSDDS": "failed", "RUDA": "failed", "CSRDA": "incomplete"})
    at = app_harness.open()

    at.checkbox[0].check().run()

    assert not at.exception
    assert at.sidebar.multiselect[0].value == ALL_REPOS
    assert sidebar_warnings(app_harness) == [
        f"{MISSING_MESSAGE}JGSSDDS、RUDA\n\n{PARTIAL_MESSAGE}SSJDA"
    ]
    # 生成は止めない
    assert at.button(key="run_button").disabled is False


def test_notice_follows_selection(app_harness):
    """選択から外したリポジトリは注意から消え、問題のあるリポジトリがなくなれば注意ごと消えること。"""
    prepare(app_harness, {"JGSSDDS": "complete", "RUDA": "failed", "CSRDA": "incomplete"})
    at = app_harness.open()
    at.checkbox[0].check().run()

    at.multiselect[0].set_value(["JDCAT", "JGSSDDS", "RUDA"]).run()
    assert sidebar_warnings(app_harness) == [f"{MISSING_MESSAGE}RUDA"]

    at.multiselect[0].set_value(["JDCAT", "JGSSDDS"]).run()
    assert sidebar_warnings(app_harness) == []

    # オフにすると、選択の欄とともに消える
    at.multiselect[0].set_value(ALL_REPOS).run()
    at.checkbox[0].uncheck().run()
    assert sidebar_warnings(app_harness) == []
    assert len(at.sidebar.multiselect) == 0


def test_no_notice_when_all_repositories_complete(app_harness):
    """すべてのリポジトリで全件を取得できていれば、表示しないこと。"""
    prepare(app_harness, {"JGSSDDS": "complete", "RUDA": "complete", "CSRDA": "complete"})
    at = app_harness.open()

    at.checkbox[0].check().run()

    assert not at.exception
    assert sidebar_warnings(app_harness) == []


def test_availability_is_judged_once_and_logged(app_harness, caplog):
    """判定はアプリの起動時に 1 回だけ行い、ログに記録すること（画面の操作のたびには判定し直さない）。"""
    caplog.set_level(logging.INFO)
    prepare(app_harness, {"JGSSDDS": "complete", "RUDA": "failed", "CSRDA": "incomplete"})
    at = app_harness.open()
    at.checkbox[0].check().run()

    # 起動後に事前取得のファイルが変わっても、表示は起動時の判定のまま
    prepare(app_harness, {"RUDA": "complete", "CSRDA": "complete"})
    at.multiselect[0].set_value(ALL_REPOS[:3]).run()

    logs = [r.getMessage() for r in caplog.records if r.getMessage().startswith("OAI_PRELOAD_AVAILABILITY")]
    assert logs == ["OAI_PRELOAD_AVAILABILITY | JGSSDDS=available | RUDA=missing | CSRDA=partial"]
    assert sidebar_warnings(app_harness) == [f"{MISSING_MESSAGE}RUDA"]


def test_notice_stays_after_generation(app_harness):
    """注意を表示したまま生成でき、生成の完了後も表示が残ること。"""
    prepare(app_harness, {"JGSSDDS": "complete", "RUDA": "failed", "CSRDA": "complete"})
    at = app_harness.open()
    at.checkbox[0].check().run()
    at.multiselect[0].set_value(["RUDA"]).run()

    app_harness.generate()

    assert not at.exception, [e.value for e in at.exception]
    assert '<div class="status-done">処理完了</div>' in app_harness.markdown_texts()
    assert sidebar_warnings(app_harness) == [f"{MISSING_MESSAGE}RUDA"]
