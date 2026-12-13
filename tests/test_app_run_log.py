"""アプリ本体の「生成過程の出力」（生成記録・処理ログの作業フォルダへの保存と S3 への出力）のテスト。

LLM・ファイルアップロード・外部リポジトリを差し替えて、画面の操作から生成完了までを実行する
（conftest.py の app_harness を参照）。S3 には接続せず、転送先を記録用のものに差し替える。
"""
import json
import logging
import re

import pytest

from metadata_support.app.custom import config
from metadata_support.app.custom.evidence import EvidenceBuilder
from metadata_support.app.custom.llm import LLMProcessor
from metadata_support.app.custom.run_log import RunLogStore

LOG_FILES = [
    "log1_settings.txt", "log2_chunks.txt", "log3_field_matching.txt", "log4_llm_prompt.txt",
    "log5_split_prompt.txt", "log6_vocab_prompt.txt", "log7_jdcat_search.txt", "log8_survey_name.txt",
]
# ダウンロード用のファイル（入力ファイルが report.pdf の場合）
OUTPUT_FILES = ["metadata_report.csv", "metadata_report_jdcat22.tsv", "metadata_report_cdif.jsonld"]
# 処理ログは作成を終えた順に出力する（log2 は項目判定の後、それ以外は項目の生成の後）。
# ダウンロード用のファイルは処理ログの後、生成記録の前に出力する
UPLOAD_ORDER = [
    "log2_chunks.txt", "log1_settings.txt", "log3_field_matching.txt", "log4_llm_prompt.txt",
    "log5_split_prompt.txt", "log6_vocab_prompt.txt", "log7_jdcat_search.txt", "log8_survey_name.txt",
    *OUTPUT_FILES,
    "evidence.json",
]
# 生成記録のプレフィックス（metadata/）に出力するファイル。それ以外（処理ログ）は logs/process/
METADATA_FILES = {"evidence.json", *OUTPUT_FILES}
CONTENT_TYPES = {
    "evidence.json": "application/json; charset=utf-8",
    "metadata_report.csv": "text/csv; charset=utf-8",
    "metadata_report_jdcat22.tsv": "text/tab-separated-values; charset=utf-8",
    "metadata_report_cdif.jsonld": "application/ld+json; charset=utf-8",
}


def s3_key(date, run_id, name):
    prefix = "metadata" if name in METADATA_FILES else "logs/process"
    return f"{prefix}/{date}/{run_id}/{name}"
RUN_ID_RE = re.compile(r"\d{8}_\d{6}_[0-9a-f]{8}")
BUCKET = "test-bucket"
DIR_ERROR_MESSAGE = "生成記録・処理ログの出力先フォルダを作成できないため、生成を中止しました。"


class RecordingStore(RunLogStore):
    """S3 の代わりに put の内容を記録する転送先。fail=True の場合はすべての put で例外を送出する。"""

    bucket = BUCKET

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.puts: list[dict] = []

    def put(self, key, data, content_type):
        if self.fail:
            raise ConnectionError("S3 に接続できません")
        self.puts.append({"key": key, "data": data, "content_type": content_type})
        return f"s3://{self.bucket}/{key}"


def use_store(monkeypatch, store):
    monkeypatch.setattr(config, "build_run_log_store", lambda: store)
    return store


def messages(caplog, prefix):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith(prefix)]


def assert_generation_completed(harness):
    at = harness.at
    assert not at.exception, [e.value for e in at.exception]
    assert '<div class="status-done">処理完了</div>' in harness.markdown_texts()
    values = [t for t in harness.markdown_texts() if t.startswith('<div class="field-value">')]
    assert len(values) == 34
    assert values[0] == '<div class="field-value">社会意識調査2020</div>'


# ── 正常完了 ──────────────────────────────────────────────
def test_generation_writes_logs_and_evidence_to_run_dir_without_s3(app_harness, caplog):
    """S3 未設定（ローカル開発環境）では、作業フォルダにのみ 12 ファイルを出力する。"""
    caplog.set_level(logging.INFO)
    app_harness.generate()

    assert_generation_completed(app_harness)
    assert not app_harness.at.error
    assert len(app_harness.evidence_expanders()) == 34

    run_dirs = app_harness.run_dirs()
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    run_id = run_dir.name
    assert RUN_ID_RE.fullmatch(run_id)
    assert sorted(p.name for p in run_dir.iterdir()) == sorted(LOG_FILES + OUTPUT_FILES + ["evidence.json"])
    for name in LOG_FILES + OUTPUT_FILES:
        assert (run_dir / name).stat().st_size > 0, name

    evidence = json.loads((run_dir / "evidence.json").read_text(encoding="utf-8"))
    assert evidence["run_id"] == run_id
    assert evidence["generated_at"].endswith("+09:00")
    assert evidence["settings"] == {
        "confidence_threshold": 3,
        "output": {
            "local_dir": str(run_dir),
            "s3_bucket": None,
            "metadata_prefix": f"metadata/{run_id[:8]}/{run_id}/",
            "logs_prefix": f"logs/process/{run_id[:8]}/{run_id}/",
        },
    }
    assert [f["name"] for f in evidence["input_files"]] == ["report.pdf"]
    assert len(evidence["fields"]) == 34
    assert evidence["fields"][0]["value"] == "社会意識調査2020"
    assert evidence["fields"][0]["llm"]["prompt"]

    # AppTest には ALB のヘッダーがないため、利用者は分からない（None）
    assert messages(caplog, "RUN_START") == [f"RUN_START | run_id={run_id} | user_id=None | files=report.pdf"]
    assert messages(caplog, "RUN_END") == [
        f"RUN_END | run_id={run_id} | local_dir={run_dir} | s3_bucket=None | uploaded=0 | failed=[]",
    ]
    assert messages(caplog, "RUN_LOG_UPLOAD_ERROR") == []


def test_generation_uploads_logs_and_evidence_to_separate_prefixes(app_harness, monkeypatch, caplog):
    """S3 設定時は、処理ログと、生成記録・ダウンロード用のファイルを別のプレフィックスの「生成日/実行 ID」の下へ出力する。"""
    caplog.set_level(logging.INFO)
    store = use_store(monkeypatch, RecordingStore())
    app_harness.generate()

    assert_generation_completed(app_harness)
    run_dir = app_harness.run_dirs()[0]
    run_id = run_dir.name
    date = run_id[:8]

    assert [p["key"] for p in store.puts] == [s3_key(date, run_id, name) for name in UPLOAD_ORDER]
    for put in store.puts:
        name = put["key"].rsplit("/", 1)[1]
        assert put["data"] == (run_dir / name).read_bytes(), name  # 作業フォルダのファイルと同じ内容
        assert put["content_type"] == CONTENT_TYPES.get(name, "text/plain; charset=utf-8")

    evidence = json.loads(store.puts[-1]["data"].decode("utf-8"))
    assert evidence["run_id"] == run_id
    assert evidence["settings"]["output"]["s3_bucket"] == BUCKET
    assert messages(caplog, "RUN_END") == [
        f"RUN_END | run_id={run_id} | local_dir={run_dir} | s3_bucket={BUCKET} | uploaded=12 | failed=[]",
    ]


def test_each_generation_gets_its_own_run_dir(app_harness):
    """生成のたびに新しい実行 ID のフォルダを作る（同じファイルを続けて生成しても上書きしない）。"""
    app_harness.generate()
    app_harness.generate(button_key="run_button_after_done")
    run_dirs = app_harness.run_dirs()
    assert len(run_dirs) == 2
    assert run_dirs[0].name != run_dirs[1].name
    for run_dir in run_dirs:
        assert len(list(run_dir.iterdir())) == 12


def test_external_search_results_are_recorded(app_harness, monkeypatch):
    """外部データを利用した場合、検索キーワードと選んだレコードを生成記録・処理ログに記録する。"""
    app_harness.write_preload("RUDA", [{
        "id": "RUDA:0001",
        "title": "社会意識調査2020",
        "text": "社会意識調査2020 全国の成人を対象とした意識調査",
        "source_repository": "RUDA",
        "fields": {"タイトル": "社会意識調査2020", "URI": "https://example.org/ruda/0001", "トピック": "社会行動と社会的態度"},
    }])
    store = use_store(monkeypatch, RecordingStore())
    at = app_harness.open()
    at.checkbox[0].check().run()
    at.multiselect[0].set_value(["RUDA"]).run()
    app_harness.generate()

    assert_generation_completed(app_harness)
    run_dir = app_harness.run_dirs()[0]
    evidence = json.loads((run_dir / "evidence.json").read_text(encoding="utf-8"))
    search = evidence["external_search"]
    assert search["enabled"] is True
    assert search["repositories"] == ["RUDA"]
    assert search["queries"] == ["社会意識調査2020"]
    assert search["selected_records"] == [{
        "source": "RUDA", "record_id": "RUDA:0001", "title": "社会意識調査2020",
        # 参照した外部データの URL（OAI-PMH の GetRecord。識別子はリポジトリ名を除いたもの）と、レコードの URI
        "url": "https://ruda.repo.nii.ac.jp/oai?verb=GetRecord&metadataPrefix=jpcoar_2.0&identifier=0001",
        "uri": "https://example.org/ruda/0001",
        "origin": "BM25", "rank": 1, "reason": "調査名が一致するため",
    }]
    related = next(f for f in evidence["fields"] if f["name"] == "関連情報")
    assert related["value"] == "社会意識調査2020 (https://example.org/ruda/0001)"
    log7 = (run_dir / "log7_jdcat_search.txt").read_text(encoding="utf-8")
    assert "id=RUDA:0001" in log7
    assert len(store.puts) == 12


# ── S3 への出力の失敗 ──────────────────────────────────────────────
def test_s3_failure_does_not_affect_results(app_harness, monkeypatch, caplog):
    """S3 への出力に失敗しても、生成結果・根拠情報の表示は続け、画面にはエラーを表示しない。"""
    caplog.set_level(logging.INFO)
    use_store(monkeypatch, RecordingStore(fail=True))
    app_harness.generate()

    assert_generation_completed(app_harness)
    assert not app_harness.at.error
    assert len(app_harness.evidence_expanders()) == 34

    run_dir = app_harness.run_dirs()[0]
    run_id = run_dir.name
    date = run_id[:8]
    # 出力に失敗したファイルは作業フォルダに残る
    assert sorted(p.name for p in run_dir.iterdir()) == sorted(LOG_FILES + OUTPUT_FILES + ["evidence.json"])

    failed_keys = [s3_key(date, run_id, name) for name in UPLOAD_ORDER]
    errors = [r for r in caplog.records if r.getMessage().startswith("RUN_LOG_UPLOAD_ERROR")]
    assert [r.getMessage() for r in errors] == [
        f"RUN_LOG_UPLOAD_ERROR | run_id={run_id} | key={key} | error=S3 に接続できません" for key in failed_keys
    ]
    assert all(r.levelno == logging.ERROR for r in errors)
    assert messages(caplog, "RUN_END") == [
        f"RUN_END | run_id={run_id} | local_dir={run_dir} | s3_bucket={BUCKET} | uploaded=0 | failed={failed_keys}",
    ]


# ── 生成記録の作成の失敗 ──────────────────────────────────────────────
def fail_evidence_build(monkeypatch):
    def broken_build(self, run_info=None):
        raise RuntimeError("生成記録を作成できません")

    monkeypatch.setattr(EvidenceBuilder, "build", broken_build)


def test_evidence_failure_hides_evidence_but_shows_results(app_harness, monkeypatch, caplog):
    """生成記録の作成に失敗した場合は、生成結果は表示し、根拠情報表示欄は表示しない。"""
    caplog.set_level(logging.INFO)
    store = use_store(monkeypatch, RecordingStore())
    fail_evidence_build(monkeypatch)
    app_harness.generate()

    assert_generation_completed(app_harness)
    assert app_harness.evidence_expanders() == []

    run_dir = app_harness.run_dirs()[0]
    run_id = run_dir.name
    # 生成記録は出力しない。処理ログとダウンロード用のファイルは出力済み
    assert sorted(p.name for p in run_dir.iterdir()) == sorted(LOG_FILES + OUTPUT_FILES)
    assert [p["key"].rsplit("/", 1)[1] for p in store.puts] == UPLOAD_ORDER[:-1]

    errors = [r for r in caplog.records if r.getMessage().startswith("EVIDENCE_BUILD_ERROR")]
    assert [r.getMessage() for r in errors] == [
        f"EVIDENCE_BUILD_ERROR | run_id={run_id} | error=生成記録を作成できません",
    ]
    assert errors[0].levelno == logging.ERROR and errors[0].exc_info
    assert messages(caplog, "RUN_END") == [
        f"RUN_END | run_id={run_id} | local_dir={run_dir} | s3_bucket={BUCKET} | uploaded=11 | failed=[]",
    ]


def test_evidence_failure_does_not_show_evidence_of_previous_run(app_harness, monkeypatch):
    """同じファイルで再度生成して生成記録の作成に失敗した場合、前回の根拠情報を表示しない。"""
    app_harness.generate()
    assert len(app_harness.evidence_expanders()) == 34

    fail_evidence_build(monkeypatch)
    app_harness.generate(button_key="run_button_after_done")
    assert_generation_completed(app_harness)
    assert app_harness.evidence_expanders() == []


# ── 作業フォルダを作成できない ──────────────────────────────────────────────
def test_generation_is_aborted_when_run_dir_cannot_be_created(app_harness, monkeypatch, caplog):
    """作業フォルダを作成できない場合は、生成を中止して画面にエラーを表示する。"""
    caplog.set_level(logging.INFO)
    blocker = app_harness.tmp_path / "blocker"
    blocker.write_text("フォルダではなくファイル", encoding="utf-8")
    monkeypatch.setattr(config, "RUN_LOG_LOCAL_DIR", str(blocker / "output"))
    app_harness.generate()

    at = app_harness.at
    assert not at.exception
    assert [e.value for e in at.error] == [DIR_ERROR_MESSAGE]
    assert app_harness.llm.calls == []  # 生成処理（LLM の呼び出し）は行わない
    assert '<div class="status-processing">処理中</div>' not in app_harness.markdown_texts()
    assert '<div class="status-done">処理完了</div>' not in app_harness.markdown_texts()
    # 「処理を停止する」ではなく「メタデータ生成開始」ボタンに戻す
    assert [(b.key, b.label, b.disabled) for b in at.button] == [("run_button", "メタデータ生成開始", False)]

    errors = messages(caplog, "RUN_LOCAL_DIR_ERROR")
    assert len(errors) == 1
    assert re.match(r"RUN_LOCAL_DIR_ERROR \| run_id=\d{8}_\d{6}_[0-9a-f]{8} \| local_dir=", errors[0])
    assert messages(caplog, "RUN_START") == [] and messages(caplog, "RUN_END") == []

    # 原因が解消すれば、そのまま再実行できる
    blocker.unlink()
    app_harness.generate()
    assert_generation_completed(app_harness)
    assert not app_harness.at.error


def test_previous_results_stay_visible_when_run_dir_cannot_be_created(app_harness, monkeypatch):
    app_harness.generate()
    assert_generation_completed(app_harness)

    blocker = app_harness.tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setattr(config, "RUN_LOG_LOCAL_DIR", str(blocker / "output"))
    app_harness.generate(button_key="run_button_after_done")

    assert [e.value for e in app_harness.at.error] == [DIR_ERROR_MESSAGE]
    values = [t for t in app_harness.markdown_texts() if t.startswith('<div class="field-value">')]
    assert len(values) == 34  # 前回の生成結果はそのまま表示する
    assert len(app_harness.evidence_expanders()) == 34


# ── 中断・途中での失敗 ──────────────────────────────────────────────
def test_logs_written_before_failure_remain(app_harness, monkeypatch, caplog):
    """生成の途中で失敗した場合も、それまでに作成した処理ログ（log2）は出力済みになる。"""
    caplog.set_level(logging.INFO)
    store = use_store(monkeypatch, RecordingStore())

    def broken_extract_field(self, field_name, field_desc, chunk_texts):
        raise RuntimeError("項目の生成で想定外の失敗")

    monkeypatch.setattr(LLMProcessor, "extract_field", broken_extract_field)
    app_harness.generate()

    # 生成は失敗する。例外の詳細は画面に出さず、実行 ID を添えたエラーだけを表示する
    assert not app_harness.at.exception
    run_dir = app_harness.run_dirs()[0]
    run_id = run_dir.name
    assert any(run_id in e.value for e in app_harness.at.error)
    assert any(m.startswith(f"RUN_ERROR | run_id={run_id} | ") for m in messages(caplog, "RUN_ERROR"))
    assert [p.name for p in run_dir.iterdir()] == ["log2_chunks.txt"]
    assert [p["key"] for p in store.puts] == [f"logs/process/{run_id[:8]}/{run_id}/log2_chunks.txt"]
    # 生成記録は生成が完了した場合のみ出力する
    # AppTest には ALB のヘッダーがないため、利用者は分からない（None）
    assert messages(caplog, "RUN_START") == [f"RUN_START | run_id={run_id} | user_id=None | files=report.pdf"]
    assert messages(caplog, "RUN_END") == []


def test_logs_written_before_stop_remain(app_harness, monkeypatch, caplog):
    """「処理を停止する」で中断した場合も、それまでに作成した処理ログ（log2）は出力済みになる。"""
    from streamlit.runtime.scriptrunner import StopException

    caplog.set_level(logging.INFO)
    store = use_store(monkeypatch, RecordingStore())

    def stopped_convert_to_vocab(self, field_name, text, vocab_list):
        # 統制語彙への変換の段階で、Streamlit が停止の例外を送出した状態を再現する
        raise StopException()

    monkeypatch.setattr(LLMProcessor, "convert_to_vocab", stopped_convert_to_vocab)
    app_harness.generate()

    assert not app_harness.at.exception  # 停止はエラーとして表示されない
    run_dir = app_harness.run_dirs()[0]
    assert [p.name for p in run_dir.iterdir()] == ["log2_chunks.txt"]
    assert [p["key"].rsplit("/", 1)[1] for p in store.puts] == ["log2_chunks.txt"]
    assert len(messages(caplog, "RUN_START")) == 1
    assert messages(caplog, "RUN_END") == []


@pytest.mark.parametrize("name", LOG_FILES)
def test_log_files_are_utf8_text(app_harness, name):
    app_harness.generate()
    run_dir = app_harness.run_dirs()[0]
    text = (run_dir / name).read_text(encoding="utf-8")
    assert text.strip()
