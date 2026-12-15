"""アプリ本体（app_custom_no_vector.py）の生成の流れのテスト。

conftest.py の app_harness で LLM・ファイルアップロード・外部リポジトリを差し替え、画面の操作から
生成完了までを実行する。処理の各段階（入力チェック、テキスト抽出、項目付与、統制語彙変換、チャンクの選定、
調査名の抽出と外部データの検索、項目の生成、処理ログ・ダウンロード用ファイルの出力）での分岐を確かめる。
生成記録・処理ログの保存と S3 への出力は test_app_run_log.py で確かめている。
"""
import csv
import html
import json
import logging
import re
from types import SimpleNamespace

import pytest
from streamlit.runtime.context import ContextProxy
from streamlit.runtime.scriptrunner import StopException

from conftest import SAMPLE_PDF_PAGES, FakeUploadedFile, make_pdf
from metadata_support.app.custom.bm25_preload import BM25PreloadStore
from metadata_support.app.custom.config import METADATA_FIELDS
from metadata_support.app.custom.llm import LLMProcessor
from metadata_support.app.custom.run_log import RunRecorder
from metadata_support.app.custom.text_extractor import PDFTextExtractor
from metadata_support.app.custom.validator import UploadValidator
from metadata_support.extract.bedrock_extractor import TokenUsageTracker
from metadata_support.wrappers.literature import jdcat_search
from metadata_support.wrappers.literature.oai_pmh_wrapper import oai_getrecord_url

ABORT_MESSAGE = (
    "アップロードしたPDFから文字を読み取れなかったため、生成を中止しました"
    "（文字認識〈OCR〉でも読み取れませんでした）。"
)
# 処理ログの区切りの線（ブロック内の区切りと、ブロックの終わり）
SEP = "-" * 40
END = "=" * 80


# ── 補助 ──────────────────────────────────────────────
def messages(caplog, prefix):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith(prefix)]


def displayed_values(harness) -> dict[str, str]:
    """画面に表示した生成結果を {項目名: 値} で返す。"""
    texts = harness.markdown_texts()
    values = {}
    for label, value in zip(texts, texts[1:]):
        if label.startswith('<div class="field-label">') and value.startswith('<div class="field-value">'):
            name = label.removeprefix('<div class="field-label">').removesuffix("：</div>")
            values[name] = html.unescape(value.removeprefix('<div class="field-value">').removesuffix("</div>"))
    return values


def assert_completed(harness):
    at = harness.at
    assert not at.exception, [e.value for e in at.exception]
    assert '<div class="status-done">処理完了</div>' in harness.markdown_texts()
    assert len(displayed_values(harness)) == 34


def read_log(harness, name: str) -> str:
    return (harness.run_dirs()[-1] / name).read_text(encoding="utf-8")


def read_evidence(harness) -> dict:
    return json.loads(read_log(harness, "evidence.json"))


def extracted_fields(harness) -> list[str]:
    """項目の生成（Phase 1・2）で LLM に渡した項目名を返す（「その他のタイトル」は「タイトル」として渡す）。"""
    return [
        re.search(r'## 出力形式\n\{ "(.+?)": "', c["prompt"]).group(1)
        for c in harness.llm.calls_of("field_extract")
    ]


def buttons(harness):
    return [(b.key, b.label) for b in harness.at.button]


def use_external_data(harness, repos):
    """サイドバーで外部データの利用を ON にし、検索対象のリポジトリを選ぶ。"""
    at = harness.at or harness.open()
    at.checkbox[0].check().run()
    at.multiselect[0].set_value(repos).run()
    return at


def override_field_values(monkeypatch, overrides: dict):
    """項目の生成（LLMProcessor.extract_field）の値を、指定した項目だけ差し替える。

    戻り値には、Phase 2 の生成時に LLMProcessor が持っていた外部レコード（external_records）と、
    プロンプトに渡す調査名（survey_names）を記録する。
    """
    original = LLMProcessor.extract_field
    state = SimpleNamespace(external_records=[], survey_names=[])

    def extract_field(self, field_name, field_desc, chunk_texts):
        name, value, prompt, response, usage = original(self, field_name, field_desc, chunk_texts)
        if field_name not in ("タイトル", "その他のタイトル"):
            state.external_records.append(list(self.external_records))
            state.survey_names.append(self.current_survey_name)
        if field_name in overrides:
            value = overrides[field_name]
        return name, value, prompt, response, usage

    monkeypatch.setattr(LLMProcessor, "extract_field", extract_field)
    return state


def stub_jdcat(monkeypatch, records_by_keyword: dict):
    """JDCAT の検索を差し替える。キーワードごとに、検索結果を変換したレコードを返す。"""
    keywords = []

    def search_jdcat_all_pages(keyword, size):
        keywords.append(keyword)
        return [{"keyword": keyword}] if records_by_keyword.get(keyword) else []

    def hits_to_ddi_records(hits, source_survey):
        return records_by_keyword[source_survey]

    monkeypatch.setattr(jdcat_search, "search_jdcat_all_pages", search_jdcat_all_pages)
    monkeypatch.setattr(jdcat_search, "hits_to_ddi_records", hits_to_ddi_records)
    return keywords


def stub_rerank(monkeypatch, choose, prompt="（再ランキングのプロンプト）"):
    """外部レコードの再ランキングを差し替える。choose(candidates) が選んだ結果（selections）を返す。"""
    pools = []

    def rerank_external_records(self, survey_names, candidates, top_n=5):
        pools.append(list(candidates))
        selections = choose(candidates)
        return {
            "selections": selections, "prompt": prompt,
            "response": json.dumps({"selections": selections}, ensure_ascii=False), "usage": None,
        }

    monkeypatch.setattr(LLMProcessor, "rerank_external_records", rerank_external_records)
    return pools


def preload_record(rid, title, text, fields, repo="RUDA"):
    return {"id": rid, "title": title, "text": text, "source_repository": repo, "fields": fields}


def no_ocr_text(monkeypatch):
    """OCR でも文字を読み取れない状態にする（tesseract を呼ばない）。"""
    monkeypatch.setattr(PDFTextExtractor, "_extract_pdf_pages_ocr", staticmethod(lambda pdf_bytes, fname: [""]))


# ── 入力チェック・ボタン ──────────────────────────────────────────────
def test_nothing_is_shown_before_upload(app_harness):
    """ファイルをアップロードするまでは、生成のボタンもメッセージも表示しないこと。"""
    app_harness.files = []
    at = app_harness.open()

    assert not at.exception
    assert list(at.button) == []
    assert list(at.error) == []
    assert displayed_values(app_harness) == {}


def test_invalid_upload_shows_errors_and_disables_button(app_harness):
    """PDF でないファイルを含む場合は、入力チェックのエラーを表示し、生成開始のボタンを押せなくすること。"""
    app_harness.files = [
        FakeUploadedFile("report.pdf", make_pdf()),
        FakeUploadedFile("memo.txt", "PDF ではない".encode("utf-8")),
    ]
    at = app_harness.open()

    assert [e.value for e in at.error] == ["- 「memo.txt」はPDFファイルではありません。"]
    run_button = at.button(key="run_button")
    assert run_button.label == "メタデータ生成開始"
    assert run_button.disabled is True


def test_stop_button_returns_to_run_button(app_harness, monkeypatch):
    """処理中は「処理を停止する」ボタンを表示し、押すと停止した旨を表示して「メタデータ生成開始」に戻すこと。"""

    def stopped_convert_to_vocab(self, field_name, text, vocab_list):
        # 統制語彙への変換の段階で、Streamlit が停止の例外を送出した状態（停止ボタンによる中断）を再現する
        raise StopException()

    monkeypatch.setattr(LLMProcessor, "convert_to_vocab", stopped_convert_to_vocab)
    app_harness.generate()
    assert buttons(app_harness) == [("stop_button", "処理を停止する")]

    at = app_harness.at.button(key="stop_button").click().run()
    assert [i.value for i in at.info] == ["処理を停止しました。"]
    assert buttons(app_harness) == [("run_button", "メタデータ生成開始")]
    assert not at.exception


def test_user_is_unknown_when_request_headers_cannot_be_read(app_harness, monkeypatch, caplog):
    """要求のヘッダーを取得できない場合も、利用者を不明（None）として生成を続けること。"""

    def broken_headers(self):
        raise RuntimeError("ヘッダーを取得できません")

    monkeypatch.setattr(ContextProxy, "headers", property(broken_headers))
    caplog.set_level(logging.INFO)
    app_harness.generate()

    assert_completed(app_harness)
    run_id = app_harness.run_dirs()[0].name
    assert messages(caplog, "RUN_START") == [f"RUN_START | run_id={run_id} | user_id=None | files=report.pdf"]
    assert read_evidence(app_harness)["user_id"] is None


# ── テキスト抽出 ──────────────────────────────────────────────
def test_generation_is_aborted_when_no_file_has_text(app_harness, monkeypatch, caplog):
    """どのファイルからも文字を読み取れない場合は、LLM を呼ばずに生成を中止し、エラーを表示すること。"""
    no_ocr_text(monkeypatch)
    app_harness.files = [FakeUploadedFile("blank.pdf", make_pdf([[]]))]
    caplog.set_level(logging.INFO)
    app_harness.generate()

    at = app_harness.at
    assert not at.exception
    assert [e.value for e in at.error] == [ABORT_MESSAGE]
    assert app_harness.llm.calls == []
    assert buttons(app_harness) == [("run_button", "メタデータ生成開始")]
    assert '<div class="status-processing">処理中</div>' not in app_harness.markdown_texts()
    assert displayed_values(app_harness) == {}
    run_id = app_harness.run_dirs()[0].name
    assert messages(caplog, "RUN_ABORTED") == [f"RUN_ABORTED | run_id={run_id} | reason=no_text | files=blank.pdf"]
    assert messages(caplog, "RUN_END") == []


@pytest.mark.parametrize(
    "data",
    [pytest.param(b"", id="empty"), pytest.param("PDF ではない".encode("utf-8"), id="not_pdf")],
)
def test_file_not_openable_as_pdf_aborts_generation(app_harness, monkeypatch, caplog, data):
    """入力チェックをすり抜けて PDF として開けないファイル（空・PDF でない）が届いた場合も、テキスト抽出の時点で
    LLM を呼ばずに生成を中止し、例外の詳細を出さずに実行 ID を添えたエラーを表示すること。"""
    # 入力チェックが働かずに、想定外のファイルが処理まで届いた状態を再現する
    monkeypatch.setattr(UploadValidator, "validate", lambda self: [])
    app_harness.files = [FakeUploadedFile("report.pdf", data)]
    caplog.set_level(logging.INFO)
    app_harness.generate()

    at = app_harness.at
    assert not at.exception
    run_id = app_harness.run_dirs()[0].name
    assert [e.value for e in at.error] == [
        "処理中にエラーが発生したため、生成を中止しました。時間をおいて、もう一度お試しください。"
        f"解決しない場合は、管理者に次の実行IDをお知らせください：{run_id}"
    ]
    assert any(m.startswith(f"RUN_ERROR | run_id={run_id} | ") for m in messages(caplog, "RUN_ERROR"))
    assert app_harness.llm.calls == []
    assert buttons(app_harness) == [("run_button", "メタデータ生成開始")]
    assert displayed_values(app_harness) == {}
    assert messages(caplog, "RUN_END") == []


def test_unreadable_file_is_excluded_with_warning(app_harness, monkeypatch, caplog):
    """文字を読み取れないファイルが一部にある場合は、そのファイルを示す警告を表示して、残りで生成すること。"""
    no_ocr_text(monkeypatch)
    app_harness.files = [
        FakeUploadedFile("report.pdf", make_pdf()),
        FakeUploadedFile("blank.pdf", make_pdf([[]])),
    ]
    caplog.set_level(logging.INFO)
    app_harness.generate()

    assert_completed(app_harness)
    assert [w.value for w in app_harness.at.warning] == [
        "次のファイルからは文字を読み取れなかったため、生成には使いません：「blank.pdf」"
    ]
    run_id = app_harness.run_dirs()[0].name
    assert messages(caplog, "TEXT_NOT_EXTRACTED | run_id") == [
        f"TEXT_NOT_EXTRACTED | run_id={run_id} | files=blank.pdf"
    ]
    assert displayed_values(app_harness)["タイトル"] == "社会意識調査2020"


# ── 統制語彙変換・チャンクの選定 ──────────────────────────────────────────────
def test_vocabulary_conversion_selects_chunks_per_field(app_harness):
    """統制語彙変換に渡すチャンクを項目ごとの規則で選ぶこと。

    トピックは確信度 2 以上をすべて、データタイプは確信度によらず最大のものを使い、それ以外は閾値（3）未満なら
    変換しない。変換結果が「該当なし」の項目は変換済みの値を持たず、以降の生成でも参照する記述がないものとする。
    """
    llm = app_harness.llm
    llm.ANNOTATE_RULES = llm.ANNOTATE_RULES + [
        ("全国の成人", "トピック", 2),
        ("回収率", "トピック", 3),
        ("調査期間", "データタイプ", 1),
        ("配布", "アクセス権", 2),  # 閾値未満の統制語彙の項目
        ("配布", "寄託者", 2),  # 閾値未満の統制語彙でない項目
    ]
    llm.vocab_values = {"調査方法": "該当なし"}
    app_harness.generate()

    assert_completed(app_harness)
    vocab_prompts = {
        call["prompt"].split("「", 1)[1].split("」", 1)[0]: call["prompt"]
        for call in llm.calls_of("vocab_convert")
    }
    assert sorted(vocab_prompts) == ["データタイプ", "トピック", "調査方法"]
    assert "全国の成人" in vocab_prompts["トピック"] and "回収率は65.2%" in vocab_prompts["トピック"]
    assert "調査期間は2020年1月10日" in vocab_prompts["データタイプ"]

    values = displayed_values(app_harness)
    topic_vocab = vocab_prompts["トピック"].split("## 統制語彙リスト\n", 1)[1].splitlines()[0].removeprefix("- ")
    # 変換できた項目は、変換の結果（FakeLLM は語彙リストの先頭を返す）をそのまま値にし、項目の生成の LLM に渡さない
    assert values["トピック"] == topic_vocab
    assert values["データタイプ"] == "量的調査: ミクロデータ"
    assert "トピック" not in extracted_fields(app_harness)
    assert "データタイプ" not in extracted_fields(app_harness)
    assert topic_vocab in read_log(app_harness, "log3_field_matching.txt")
    # 変換の結果が「該当なし」の項目は変換できなかったものとし、参照する記述なしで生成する
    assert "調査方法" in extracted_fields(app_harness)
    assert values["調査方法"] == "該当なし"
    assert values["調査機器"] == "調査機器の生成値"  # 調査機器は調査方法の原文を参照する
    assert values["アクセス権"] == "該当なし"
    assert values["寄託者"] == "該当なし"
    log6 = read_log(app_harness, "log6_vocab_prompt.txt")
    assert log6.count("【変換 ") == 3
    # 「該当なし」はリストにない値として数えない
    assert (
        f"【回答】\n該当なし\n{SEP}\n【語彙リストとの照合の結果（メタデータに使う値）】\n"
        f"（リスト内の値がないため変換しない）\n{END}"
    ) in log6
    assert "（リストにない値を除外：" not in log6


def test_vocabulary_conversion_result_is_output_without_field_extraction(app_harness, caplog):
    """統制語彙に変換できた項目は、変換の結果を値にし、項目の生成（Phase 2）の LLM には渡さないこと。

    処理ログ（log4・log6）と根拠情報には、LLM を使わずに変換の結果を使ったことを記録する。
    """
    caplog.set_level(logging.INFO)
    app_harness.generate()

    assert_completed(app_harness)
    llm = app_harness.llm
    assert displayed_values(app_harness)["調査方法"] == "個別面接法"
    # 項目の生成の LLM には、関連情報（外部データから作る）と調査方法（変換の結果を使う）以外の項目を渡す
    fields = extracted_fields(app_harness)
    assert "調査方法" not in fields and "調査機器" in fields
    assert len(fields) == len(METADATA_FIELDS) - 2
    log1 = read_log(app_harness, "log1_settings.txt")
    assert f"[項目抽出 (purpose=field_extract)]\n  呼び出し回数: {len(METADATA_FIELDS) - 2}\n" in log1
    assert f"合計呼び出し回数: {len(llm.calls)}\n" in log1

    log4 = read_log(app_harness, "log4_llm_prompt.txt")
    assert (
        f"【項目: 調査方法】 (LLM未使用)\n{SEP}\n【プロンプト】\n(LLM未使用 / 統制語彙への変換の結果)\n{SEP}\n"
        f"【LLM生レスポンス】\n個別面接法\n{SEP}\n【抽出結果】\n個別面接法\n"
    ) in log4
    log6 = read_log(app_harness, "log6_vocab_prompt.txt")
    assert f"【回答】\n個別面接法\n{SEP}\n【語彙リストとの照合の結果（メタデータに使う値）】\n個別面接法\n{END}" in log6
    assert messages(caplog, "VOCAB_CONVERT_OUT_OF_LIST") == []
    assert messages(caplog, "VOCAB_VALIDATE") == []

    method = {f["name"]: f for f in read_evidence(app_harness)["fields"]}["調査方法"]
    assert method["derivation"] == "vocab_converted"
    assert method["note"] == "入力文書の記述を統制語彙「個別面接法」に変換しています。"
    assert [r["doc_chunk_no"] for r in method["vocab_original"]] == [3]
    assert method["llm"] == {
        "prompt": "(LLM未使用 / 統制語彙への変換の結果)", "response": "個別面接法", "usage": None,
    }


def test_vocabulary_conversion_keeps_only_values_in_list(app_harness, caplog):
    """変換の結果のうち語彙リストにある値だけを、リストの表記（記号・空白）にそろえて使い、リストにない値を除くこと。

    LLM が全角の「；」で区切った場合も、値を分けて照合し、「; 」でつなぐ。
    """
    app_harness.llm.vocab_values = {"調査方法": "自記式調査票；自記式調査票:紙；郵送調査"}
    caplog.set_level(logging.INFO)
    app_harness.generate()

    assert_completed(app_harness)
    assert displayed_values(app_harness)["調査方法"] == "自記式調査票; 自記式調査票：紙"
    assert "調査方法" not in extracted_fields(app_harness)
    run_id = app_harness.run_dirs()[0].name
    # INFO のログには LLM の応答（除いた値）を出さず、件数だけを出す
    assert messages(caplog, "VOCAB_CONVERT_OUT_OF_LIST") == [
        f"VOCAB_CONVERT_OUT_OF_LIST | run_id={run_id} | field=調査方法 | dropped=1"
    ]
    assert messages(caplog, "VOCAB_VALIDATE") == []
    log6 = read_log(app_harness, "log6_vocab_prompt.txt")
    assert (
        f"【回答】\n自記式調査票；自記式調査票:紙；郵送調査\n{SEP}\n"
        "【語彙リストとの照合の結果（メタデータに使う値）】\n自記式調査票; 自記式調査票：紙\n"
        f"（リストにない値を除外：郵送調査）\n{END}"
    ) in log6
    method = {f["name"]: f for f in read_evidence(app_harness)["fields"]}["調査方法"]
    assert method["derivation"] == "vocab_converted"
    assert method["note"] == (
        "入力文書の記述を統制語彙「自記式調査票; 自記式調査票：紙」に変換しています。 "
        "生成した値のうち、統制語彙のリストにない値（「郵送調査」）を除いています。"
    )


def test_vocabulary_conversion_without_values_in_list_is_not_used(app_harness, caplog):
    """変換の結果に語彙リストにある値が 1 つもなければ変換できなかったものとし、参照する記述なしで生成すること。"""
    app_harness.llm.vocab_values = {"調査方法": "面接調査"}
    caplog.set_level(logging.INFO)
    app_harness.generate()

    assert_completed(app_harness)
    assert displayed_values(app_harness)["調査方法"] == "該当なし"
    extract_prompts = [
        c["prompt"] for c in app_harness.llm.calls_of("field_extract") if '## 出力形式\n{ "調査方法": "' in c["prompt"]
    ]
    assert len(extract_prompts) == 1 and "面接調査" not in extract_prompts[0]
    assert messages(caplog, "VOCAB_CONVERT | field=調査方法") == []
    run_id = app_harness.run_dirs()[0].name
    assert messages(caplog, "VOCAB_CONVERT_OUT_OF_LIST") == [
        f"VOCAB_CONVERT_OUT_OF_LIST | run_id={run_id} | field=調査方法 | dropped=1"
    ]
    log6 = read_log(app_harness, "log6_vocab_prompt.txt")
    assert (
        f"【回答】\n面接調査\n{SEP}\n【語彙リストとの照合の結果（メタデータに使う値）】\n"
        f"（リスト内の値がないため変換しない）\n（リストにない値を除外：面接調査）\n{END}"
    ) in log6
    method = {f["name"]: f for f in read_evidence(app_harness)["fields"]}["調査方法"]
    assert method["derivation"] == "none"
    assert method["note"] == (
        "入力文書の記述を統制語彙に変換できませんでした。 "
        "生成した値のうち、統制語彙のリストにない値（「面接調査」）を除いています。"
    )


def test_generated_vocabulary_values_outside_list_are_removed(app_harness, caplog):
    """変換できなかった統制語彙の項目を LLM が生成した場合も、語彙リストにある値だけをリストの表記で残すこと。

    何も残らなければ「該当なし」にする。変換の時と生成の時に除いた値は、重複なく根拠情報に記録する。
    """
    llm = app_harness.llm
    llm.vocab_values = {"調査方法": "面接調査"}
    llm.field_values = {
        **llm.field_values,
        "調査方法": "面接調査; 個別面接法",
        "サンプリング方法": "確率：層別抽出；無作為抽出",
        "アクセス権": "https://example.org/access",
    }
    caplog.set_level(logging.INFO)
    app_harness.generate()

    assert_completed(app_harness)
    values = displayed_values(app_harness)
    assert values["調査方法"] == "個別面接法"
    assert values["サンプリング方法"] == "確率: 層別抽出"
    assert values["アクセス権"] == "該当なし"
    assert values["データタイプ"] == "該当なし"
    run_id = app_harness.run_dirs()[0].name
    assert sorted(messages(caplog, "VOCAB_VALIDATE")) == sorted([
        f"VOCAB_VALIDATE | run_id={run_id} | field=調査方法 | before=面接調査; 個別面接法 | after=個別面接法",
        f"VOCAB_VALIDATE | run_id={run_id} | field=サンプリング方法 | before=確率：層別抽出；無作為抽出 | after=確率: 層別抽出",
        f"VOCAB_VALIDATE | run_id={run_id} | field=アクセス権 | before=https://example.org/access | after=該当なし",
    ])
    # 処理ログには、LLM の応答と、照合した後の値の両方を書く
    log4 = read_log(app_harness, "log4_llm_prompt.txt")
    assert f'【LLM生レスポンス】\n{{"アクセス権": "https://example.org/access"}}\n{SEP}\n【抽出結果】\n該当なし\n' in log4

    fields = {f["name"]: f for f in read_evidence(app_harness)["fields"]}
    assert fields["調査方法"]["derivation"] == "no_reference"
    assert fields["調査方法"]["note"] == (
        "入力文書の記述を統制語彙に変換できませんでした。 値は LLM が外部レコードの例示等から推定した可能性があります。 "
        "生成した値のうち、統制語彙のリストにない値（「面接調査」）を除いています。"
    )
    assert fields["サンプリング方法"]["derivation"] == "no_reference"
    assert fields["サンプリング方法"]["note"].endswith("統制語彙のリストにない値（「無作為抽出」）を除いています。")
    assert fields["アクセス権"]["derivation"] == "none"
    assert fields["アクセス権"]["note"] == (
        "この項目に該当すると判定された記述が入力文書中にありませんでした。 "
        "生成した値のうち、統制語彙のリストにない値（「https://example.org/access」）を除いています。"
    )


def test_topic_merged_with_external_values_is_checked_against_list(app_harness, caplog):
    """トピックは、変換の結果と外部データの値を統合した後に語彙リストと照合し、リストにない外部の値を除くこと。"""
    llm = app_harness.llm
    llm.ANNOTATE_RULES = llm.ANNOTATE_RULES + [("全国の成人", "トピック", 3)]
    llm.vocab_values = {**llm.vocab_values, "トピック": "人口"}
    app_harness.write_preload("RUDA", [
        preload_record("RUDA:0001", "社会意識調査2020", "社会意識調査2020 全国の成人", {
            "タイトル": "社会意識調査2020", "トピック": "社会行動と社会的態度; 架空トピック; 人口",
        }),
    ])
    use_external_data(app_harness, ["RUDA"])
    caplog.set_level(logging.INFO)
    app_harness.generate()

    assert_completed(app_harness)
    assert displayed_values(app_harness)["トピック"] == "人口; 社会行動と社会的態度"
    assert "トピック" not in extracted_fields(app_harness)
    run_id = app_harness.run_dirs()[0].name
    assert messages(caplog, "VOCAB_VALIDATE") == [
        f"VOCAB_VALIDATE | run_id={run_id} | field=トピック | before=人口; 社会行動と社会的態度; 架空トピック"
        " | after=人口; 社会行動と社会的態度"
    ]
    topic = {f["name"]: f for f in read_evidence(app_harness)["fields"]}["トピック"]
    assert topic["derivation"] == "merged"
    assert topic["merge"] == {"llm_value": "人口", "external_values": ["社会行動と社会的態度", "架空トピック", "人口"]}
    assert topic["note"].endswith("生成した値のうち、統制語彙のリストにない値（「架空トピック」）を除いています。")


def test_document_text_is_not_written_to_info_logs(app_harness, monkeypatch, caplog):
    """PDF の本文（チャンク、統制語彙変換の元の文）は INFO 以上のログに出さず、表の形と文字数だけを出すこと。
    チャンクの表は DEBUG のログに出すこと。"""
    llm = app_harness.llm
    llm.ANNOTATE_RULES = llm.ANNOTATE_RULES + [("全国の成人", "トピック", 3)]
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    app_logger = logging.getLogger("metadata_support")
    previous_level = app_logger.level
    caplog.set_level(logging.DEBUG)
    try:
        app_harness.generate()
    finally:
        app_logger.setLevel(previous_level)

    assert_completed(app_harness)
    body = "この調査は全国の成人の生活意識を把握することを目的とする"
    info_or_above = [r.getMessage() for r in caplog.records if r.levelno >= logging.INFO]
    assert [m for m in info_or_above if body in m] == []
    assert len(messages(caplog, "CHUNKS_DF | shape=(")) == 1
    vocab = messages(caplog, "VOCAB_CONVERT | field=トピック | original_chars=")
    assert len(vocab) == 1 and body not in vocab[0]
    rows = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG and r.getMessage().startswith("CHUNKS_DF_ROWS |")]
    assert len(rows) == 1 and "全国の成人" in rows[0]


def test_title_chunk_is_shared_with_other_title_without_duplication(app_harness):
    """「その他のタイトル」の参照チャンクには「タイトル」のチャンクも加え、同じチャンクは 1 回だけ使うこと。"""
    llm = app_harness.llm
    llm.ANNOTATE_RULES = llm.ANNOTATE_RULES + [("調査名称", "その他のタイトル", 4)]
    app_harness.generate()

    assert_completed(app_harness)
    fields = {f["name"]: f for f in read_evidence(app_harness)["fields"]}
    # 参照チャンク（前後の文脈として付けたチャンクを除く）
    refs = [r for r in fields["その他のタイトル"]["references"] if r.get("context_for") is None]
    assert len(refs) == 1
    assert refs[0]["doc_chunk_no"] == 1
    assert "調査名称は社会意識調査2020である。" in json.dumps(refs, ensure_ascii=False)


def test_document_without_vocabulary_targets_or_context(app_harness, caplog):
    """統制語彙の項目に当たる記述がない文書では変換を行わず、チャンクが 1 つだけなら前後の文脈を付けないこと。"""
    app_harness.files = [FakeUploadedFile("short.pdf", make_pdf([["調査名称は架空意識調査である。"]]))]
    app_harness.llm.field_values = {"タイトル": "架空意識調査"}
    caplog.set_level(logging.INFO)
    app_harness.generate()

    assert_completed(app_harness)
    assert app_harness.llm.calls_of("vocab_convert") == []
    assert "VOCAB_CONVERT_DONE | no conversions needed" in messages(caplog, "VOCAB_CONVERT_DONE")
    assert read_log(app_harness, "log6_vocab_prompt.txt") == ""
    extract_prompts = [c["prompt"] for c in app_harness.llm.calls_of("field_extract")]
    assert any("調査名称は架空意識調査である。" in p for p in extract_prompts)
    assert not any("＜前後の文脈＞" in p for p in extract_prompts)
    matches = messages(caplog, "FIELD_MATCH | field=")
    for name in ("調査機器", "調査日", "対象時期"):
        assert f"FIELD_MATCH | field={name} | chunks=0 (no match)" in matches


def test_settings_log_shows_split_method_and_chunk_count(app_harness, caplog):
    """処理ログ（log1）に句点で分割したことと実際のチャンク数を書き、生成の完了と所要時間を実行ログに出すこと。"""
    app_harness.files = [FakeUploadedFile("short.pdf", make_pdf([["一文目である。二文目である。三文目である。"]]))]
    caplog.set_level(logging.INFO)
    app_harness.generate()

    assert_completed(app_harness)
    log1 = read_log(app_harness, "log1_settings.txt")
    assert "テキスト抽出方法: PyMuPDF（テキスト層がない・文字化けしているファイルは OCR）\n" in log1
    assert "チャンク分割方法: 句点（。）で分割（句点がない場合は改行。LLM 未使用。1ファイル）\n" in log1
    assert "チャンク数: 3\n" in log1
    completes = messages(caplog, "METADATA_EXTRACTION_COMPLETE | run_id=")
    assert len(completes) == 1 and "| elapsed_seconds=" in completes[0]


def test_annotation_skips_group_of_fields_not_made_from_chunks(app_harness, caplog):
    """項目付与では、チャンクから作らない項目（関連情報・関連文献）だけのグループを、グループ名によらず LLM に送らないこと。"""
    caplog.set_level(logging.INFO)
    app_harness.generate()

    assert_completed(app_harness)
    skipped = messages(caplog, "ANNOTATE_GROUP_SKIP")
    assert len(skipped) == 1
    assert skipped[0].endswith(" | fields=関連情報,関連文献")
    annotate_prompts = [c["prompt"] for c in app_harness.llm.calls_of("annotate")]
    assert annotate_prompts
    assert not any("- **関連情報**" in p or "- **関連文献**" in p for p in annotate_prompts)


# ── 調査名の抽出 ──────────────────────────────────────────────
def test_survey_name_is_extracted_by_llm_and_used_for_jdcat_search(app_harness, monkeypatch, caplog):
    """JDCAT を選んだ場合は調査名を LLM で抽出し、タイトルと調査名で JDCAT を検索して、候補を再ランキングすること。

    ID やタイトルのないレコード、キーワード間で重複したレコードは候補に入れない。
    """
    selected = {"id": "jdcat-0001", "title": "社会意識調査2020",
                "fields": {"タイトル": "社会意識調査2020", "URI": "https://example.org/jdcat/0001"}}
    keywords = stub_jdcat(monkeypatch, {
        "社会意識調査2020": [{"id": "", "title": "IDのないレコード"}, selected, {"id": "jdcat-0002", "title": ""}],
        "社会意識調査": [selected, {"id": "jdcat-0003", "title": "社会意識調査2015", "fields": {}}],
    })
    # 調査名の 2 件目はタイトルと同じため、検索語には加えない
    app_harness.llm.survey_name = "社会意識調査\n社会意識調査2020"
    use_external_data(app_harness, ["JDCAT"])
    caplog.set_level(logging.INFO)
    app_harness.generate()

    assert_completed(app_harness)
    llm = app_harness.llm
    # タイトル（その他のタイトルは同じ値のため 1 回）と、LLM で抽出した調査名で検索する
    assert keywords == ["社会意識調査2020", "社会意識調査"]
    assert len(llm.calls_of("survey_name")) == 1
    assert "調査名称は社会意識調査2020である。" in llm.calls_of("survey_name")[0]["prompt"]
    assert messages(caplog, "KEYWORD_FROM_SURVEY_NAME") == ["KEYWORD_FROM_SURVEY_NAME | name=社会意識調査"]
    rerank_prompt = llm.calls_of("rerank_external")[0]["prompt"]
    assert "[0] (source=JDCAT) 社会意識調査2020\n[1] (source=JDCAT) 社会意識調査2015\n" in rerank_prompt
    assert "IDのないレコード" not in rerank_prompt
    # 再ランキングの正しい応答（オブジェクト）を、途中で切れた JSON と判定しない
    assert messages(caplog, "JSON_TRUNCATED_FIX") == []

    assert displayed_values(app_harness)["関連情報"] == "社会意識調査2020 (https://example.org/jdcat/0001)"
    search = read_evidence(app_harness)["external_search"]
    assert [(r["record_id"], r["origin"], r["url"]) for r in search["selected_records"]] == [
        ("jdcat-0001", "JDCAT", oai_getrecord_url("JDCAT", "jdcat-0001")),
    ]
    log7 = read_log(app_harness, "log7_jdcat_search.txt")
    assert "キーワード: 社会意識調査2020\nヒット数: 3\n" in log7
    assert "  2. id=jdcat-0001 | title=社会意識調査2020\n" in log7
    assert "(BM25検索は実行されませんでした)" in log7
    assert "reason=調査名が一致するため" in log7
    log8 = read_log(app_harness, "log8_survey_name.txt")
    assert (
        "抽出方法: LLM抽出（機械的抽出不可のためフォールバック）\n抽出件数: 2\n"
        "抽出結果:\n  - 社会意識調査\n  - 社会意識調査2020\n"
    ) in log8
    assert "【LLMプロンプト】\n以下のテキストから調査名を取得してください。" in log8
    assert "調査名として扱わなかった文:" not in log8


def test_survey_name_sentence_in_llm_response_is_not_used_as_keyword(app_harness, monkeypatch, caplog):
    """LLM の応答に文（行末が「。」）があれば、文の中の「」の部分だけを調査名として検索語に加え、文は検索語にしないこと。

    文は処理ログ（log8）に「調査名として扱わなかった文」として記録し、INFO 以上のログには出さない。
    """
    sentence = "調査名は「社会意識調査」です。"
    keywords = stub_jdcat(monkeypatch, {})
    app_harness.llm.survey_name = f"{sentence}\n社会意識調査2020"
    use_external_data(app_harness, ["JDCAT"])
    caplog.set_level(logging.INFO)
    caplog.set_level(logging.DEBUG, logger=LLMProcessor.__module__)
    app_harness.generate()

    assert_completed(app_harness)
    # 調査名の 2 件目はタイトルと同じため、検索語には加えない
    assert keywords == ["社会意識調査2020", "社会意識調査"]
    assert messages(caplog, "SURVEY_NAME_SENTENCE |") == [
        "SURVEY_NAME_SENTENCE | file=report.pdf | sentences=1 | extracted=1",
    ]
    assert not any(sentence in r.getMessage() for r in caplog.records if r.levelno >= logging.INFO)
    assert any(sentence in r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG)
    log8 = read_log(app_harness, "log8_survey_name.txt")
    assert (
        "抽出件数: 2\n抽出結果:\n  - 社会意識調査\n  - 社会意識調査2020\n"
        f"調査名として扱わなかった文:\n  - {sentence}\n" + "-" * 40 + "\n"
    ) in log8


def test_survey_name_with_label_is_extracted_without_llm(app_harness, caplog):
    """SSJDA（CSRDA）を選んだ場合も調査名を抽出し、「調査名：」の表記があれば LLM を使わないこと。

    事前取得したデータがなく検索の候補がない場合は、再ランキングを行わない。
    """
    app_harness.files = [FakeUploadedFile("report.pdf", make_pdf([["調査名：架空生活調査"], *SAMPLE_PDF_PAGES]))]
    use_external_data(app_harness, ["CSRDA"])
    caplog.set_level(logging.INFO)
    app_harness.generate()

    assert_completed(app_harness)
    llm = app_harness.llm
    assert llm.calls_of("survey_name") == []
    assert llm.calls_of("rerank_external") == []
    assert any("query=架空生活調査" in m for m in messages(caplog, "OAI_PMH_BM25_SEARCH"))
    log8 = read_log(app_harness, "log8_survey_name.txt")
    assert "抽出方法: 機械的抽出（「調査名」ラベルを検出）\n抽出件数: 1\n抽出結果:\n  - 架空生活調査\n" in log8
    assert "【入力テキスト（各ファイルの先頭5000文字を結合）】\n調査名：架空生活調査" in log8
    assert "【LLMプロンプト】" not in log8
    log7 = read_log(app_harness, "log7_jdcat_search.txt")
    assert "(候補プールが空のため、再ランキングは実行されませんでした)" in log7
    assert displayed_values(app_harness)["関連情報"] == "該当なし"


def test_survey_name_not_found_searches_by_title_only(app_harness, monkeypatch, caplog):
    """LLM が調査名を「該当なし」と答えた場合は、再試行せず、タイトルだけで JDCAT を検索すること（文書の先頭を検索語にしない）。"""
    keywords = stub_jdcat(monkeypatch, {})
    app_harness.llm.survey_name = "該当なし"
    use_external_data(app_harness, ["JDCAT"])
    caplog.set_level(logging.INFO)
    app_harness.generate()

    assert_completed(app_harness)
    assert len(app_harness.llm.calls_of("survey_name")) == 1
    assert keywords == ["社会意識調査2020"]
    assert messages(caplog, "KEYWORD_FROM_SURVEY_NAME") == []
    log8 = read_log(app_harness, "log8_survey_name.txt")
    assert (
        "抽出方法: LLM抽出（機械的抽出不可のためフォールバック。LLM の回答は「該当なし」）\n"
        "抽出件数: 0\n抽出結果: (なし)\n"
    ) in log8


def test_survey_name_uses_only_head_of_each_pdf(app_harness, monkeypatch):
    """調査名の抽出には、各 PDF の先頭 5000 文字までを使うこと（後ろのページは読まない）。"""
    filler = "この文章は試験のために繰り返し記載している本文の一部である。"
    pages = [["調査名称は社会意識調査2020である。"]] + [[filler] * 35 for _ in range(6)] + [["最終ページの記述である。"]]
    app_harness.files = [FakeUploadedFile("long.pdf", make_pdf(pages))]
    stub_jdcat(monkeypatch, {})
    use_external_data(app_harness, ["JDCAT"])
    app_harness.generate()

    assert_completed(app_harness)
    prompt = app_harness.llm.calls_of("survey_name")[0]["prompt"]
    text = prompt.split("## テキスト\n", 1)[1]
    assert text.startswith("調査名称は社会意識調査2020である。")
    assert len(text.strip()) <= 5000
    assert "最終ページの記述である。" not in prompt


def test_survey_name_failure_does_not_stop_generation(app_harness, monkeypatch, caplog):
    """調査名の抽出で想定外のエラーが起きても、調査名なしで生成を続けること。"""

    def broken_extract_survey_name(self, chunk_text, fname=""):
        raise RuntimeError("調査名を抽出できません")

    monkeypatch.setattr(LLMProcessor, "extract_survey_name", broken_extract_survey_name)
    keywords = stub_jdcat(monkeypatch, {})
    use_external_data(app_harness, ["JDCAT"])
    caplog.set_level(logging.INFO)
    app_harness.generate()

    assert_completed(app_harness)
    assert messages(caplog, "SURVEY_NAME_EXTRACT_ERROR") == ["SURVEY_NAME_EXTRACT_ERROR | error=調査名を抽出できません"]
    assert messages(caplog, "SURVEY_NAME |") == ["SURVEY_NAME | count=0 | names="]
    assert keywords == ["社会意識調査2020"]
    log8 = read_log(app_harness, "log8_survey_name.txt")
    assert "(調査名抽出は実行されませんでした。" in log8


def test_survey_name_log_when_no_name_is_found(app_harness, monkeypatch):
    """調査名の抽出結果が空の場合は、処理ログに抽出件数 0 と「(なし)」を記録すること。"""

    def no_survey_name(self, chunk_text, fname=""):
        return {"names": [], "method": "llm", "input": chunk_text, "prompt": "（調査名のプロンプト）",
                "response": "該当なし", "usage": None}

    monkeypatch.setattr(LLMProcessor, "extract_survey_name", no_survey_name)
    stub_jdcat(monkeypatch, {})
    use_external_data(app_harness, ["JDCAT"])
    app_harness.generate()

    assert_completed(app_harness)
    log8 = read_log(app_harness, "log8_survey_name.txt")
    assert "抽出件数: 0\n抽出結果: (なし)\n" in log8
    assert "LLM使用量: (LLM未使用)\n" in log8
    assert "【LLM回答】\n該当なし\n" in log8


# ── 外部データの検索 ──────────────────────────────────────────────
def test_bm25_candidates_without_id_or_title_are_skipped(app_harness, caplog):
    """事前取得したデータの検索結果のうち、ID やタイトルのないレコードは再ランキングの候補に入れないこと。"""
    app_harness.write_preload("RUDA", [
        preload_record("RUDA:0001", "社会意識調査2020", "社会意識調査2020 全国調査", {"タイトル": "社会意識調査2020"}),
        preload_record("", "IDのないレコード", "社会意識調査2020 IDなし", {}),
        preload_record("RUDA:0003", "", "社会意識調査2020 タイトルなし", {}),
    ])
    use_external_data(app_harness, ["RUDA"])
    caplog.set_level(logging.INFO)
    app_harness.generate()

    assert_completed(app_harness)
    rerank_prompt = app_harness.llm.calls_of("rerank_external")[0]["prompt"]
    candidates = rerank_prompt.split("## 候補レコード一覧\n", 1)[1].split("\n\n", 1)[0]
    assert candidates == "[0] (source=RUDA) 社会意識調査2020"
    log7 = read_log(app_harness, "log7_jdcat_search.txt")
    assert "各クエリのヒット:\n  - query=社会意識調査2020 | hits=3\n" in log7
    assert "候補プールのサイズ: 1\n" in log7
    assert messages(caplog, "OAI_PMH_BM25_SEARCH") == ["OAI_PMH_BM25_SEARCH | query=社会意識調査2020 | hits=3"]


def test_external_records_are_normalized_and_merged(app_harness, monkeypatch):
    """選んだ外部レコードの値を整え、関連情報を作り、URI・トピックを LLM の生成値と重複なく統合すること。

    - 複数の値は半角の「;」と全角の「；」のどちらで区切られていても分ける
    - 対象時期・調査日の「A; B」「A；B」は「A/B」にし、空の値は除く
    - 関連情報はタイトルと URI の組（タイトルのないレコードは使わない）
    - 再ランキングで同じ候補が重複して選ばれても 1 回だけ使う
    """
    app_harness.write_preload("RUDA", [
        preload_record("RUDA:0001", "社会意識調査2020", "社会意識調査2020 全国の成人", {
            "タイトル": "社会意識調査2020",
            "URI": "https://example.org/a； ; https://example.org/a；https://example.org/b",
            "トピック": "社会行動と社会的態度; ；社会行動と社会的態度",
            "調査日": "2020-01-10; 2020-02-20",
            "対象時期": "",
        }),
        preload_record("RUDA:0002", "社会意識調査2020 追跡", "社会意識調査2020 追跡調査", {
            "URI": "https://example.org/c",
        }),
        preload_record("RUDA:0003", "社会意識調査2015", "社会意識調査2015 前回調査", {
            "タイトル": "社会意識調査2015", "トピック": "人口", "対象時期": "2015-01-05；2015-02-28",
        }),
    ])

    def choose(candidates):
        index = {c["id"]: i for i, c in enumerate(candidates)}
        return [
            {"idx": index["RUDA:0001"], "reason": "調査名が一致する"},
            {"idx": index["RUDA:0002"], "reason": ""},
            {"idx": index["RUDA:0003"], "reason": "前回の調査"},
            {"idx": index["RUDA:0001"], "reason": "重複"},
        ]

    stub_rerank(monkeypatch, choose)
    # LLM の生成値の空の要素・重複も除く
    state = override_field_values(
        monkeypatch, {"URI": "https://example.org/b； ; https://example.org/x；https://example.org/b"},
    )
    use_external_data(app_harness, ["RUDA"])
    app_harness.generate()

    assert_completed(app_harness)
    values = displayed_values(app_harness)
    assert values["関連情報"] == (
        "社会意識調査2020 (https://example.org/a); 社会意識調査2020 (https://example.org/b)"
    )
    assert values["URI"] == "https://example.org/b; https://example.org/x; https://example.org/a; https://example.org/c"
    assert values["トピック"] == "社会行動と社会的態度; 人口"

    extract_prompts = [c["prompt"] for c in app_harness.llm.calls_of("field_extract")]
    assert any("調査日: 2020-01-10/2020-02-20" in p for p in extract_prompts)
    assert not any("2020-01-10; 2020-02-20" in p for p in extract_prompts)
    assert any("対象時期: 2015-01-05/2015-02-28" in p for p in extract_prompts)
    assert not any("2015-01-05；2015-02-28" in p for p in extract_prompts)
    # 根拠情報では、統合した外部の値を全角の「；」で区切って持つレコードも、その値の出典として示す
    uri_evidence = next(f for f in read_evidence(app_harness)["fields"] if f["name"] == "URI")
    assert [e["record_id"] for e in uri_evidence["external"]] == ["RUDA:0001", "RUDA:0002"]
    # Phase 2 には、選んだ順の外部レコードを渡す
    assert [r["record_id"] for r in state.external_records[0]] == ["RUDA:0001", "RUDA:0002", "RUDA:0003"]

    selected = read_evidence(app_harness)["external_search"]["selected_records"]
    assert [(r["record_id"], r["rank"]) for r in selected] == [("RUDA:0001", 1), ("RUDA:0002", 2), ("RUDA:0003", 3)]
    log7 = read_log(app_harness, "log7_jdcat_search.txt")
    assert "LLMが選出した上位3件:\n" in log7
    assert log7.count("reason=") == 2  # 理由のない選出は reason を書かない
    assert "LLM使用量: (LLM未使用)\n" in log7


def test_invalid_rerank_selections_are_ignored(app_harness, monkeypatch):
    """再ランキングの結果の候補番号が範囲外・不正な場合は、外部レコードを使わずに生成すること。"""
    app_harness.write_preload("RUDA", [
        preload_record("RUDA:0001", "社会意識調査2020", "社会意識調査2020", {"タイトル": "社会意識調査2020"}),
    ])
    stub_rerank(monkeypatch, lambda candidates: [{"idx": None}, {"idx": 5}, {"idx": -1}], prompt="")
    state = override_field_values(monkeypatch, {})
    use_external_data(app_harness, ["RUDA"])
    app_harness.generate()

    assert_completed(app_harness)
    assert displayed_values(app_harness)["関連情報"] == "該当なし"
    assert state.external_records and all(records == [] for records in state.external_records)
    assert read_evidence(app_harness)["external_search"]["selected_records"] == []
    log7 = read_log(app_harness, "log7_jdcat_search.txt")
    assert "上位件: なし\n" in log7
    assert "【LLMプロンプト】" not in log7


def test_document_text_is_used_as_query_when_no_title(app_harness, monkeypatch, caplog):
    """タイトル・その他のタイトル・調査名のいずれもない場合は、文書の先頭のテキストで外部データを検索すること。"""
    app_harness.write_preload("RUDA", [
        preload_record("RUDA:0001", "社会意識調査2020", "社会意識調査2020", {"タイトル": "社会意識調査2020"}),
    ])
    state = override_field_values(monkeypatch, {"タイトル": "", "その他のタイトル": "該当なし"})
    use_external_data(app_harness, ["RUDA"])
    caplog.set_level(logging.INFO)
    app_harness.generate()

    assert_completed(app_harness)
    searches = messages(caplog, "OAI_PMH_BM25_SEARCH")
    assert len(searches) == 1 and searches[0].startswith("OAI_PMH_BM25_SEARCH | query=調査名称は社会意識調査2020である。")
    rerank_prompt = app_harness.llm.calls_of("rerank_external")[0]["prompt"]
    assert "## 調査名候補\n- 調査名称は社会意識調査2020である。" in rerank_prompt
    values = displayed_values(app_harness)
    assert values["タイトル"] == ""
    assert values["その他のタイトル"] == "該当なし"
    # Phase 2 には調査名を渡さない（プロンプトにも入れない）
    assert set(state.survey_names) == {""}
    assert not any("## 調査名\n" in c["prompt"] for c in app_harness.llm.calls_of("field_extract"))


def test_external_search_error_does_not_stop_generation(app_harness, monkeypatch, caplog):
    """外部データの検索で想定外のエラーが起きても、外部データなしで生成を続けること。"""

    def broken_search(self, query, repos=None, limit=5):
        raise RuntimeError("検索できません")

    monkeypatch.setattr(BM25PreloadStore, "search", broken_search)
    use_external_data(app_harness, ["RUDA"])
    caplog.set_level(logging.INFO)
    app_harness.generate()

    assert_completed(app_harness)
    assert messages(caplog, "OAI_PMH_SEARCH_ERROR") == ["OAI_PMH_SEARCH_ERROR | error=検索できません"]
    assert displayed_values(app_harness)["関連情報"] == "該当なし"


# ── 項目の生成結果の後処理 ──────────────────────────────────────────────
def test_title_is_removed_from_other_titles(app_harness, monkeypatch, caplog):
    """「その他のタイトル」から「タイトル」と同じ値を除き、Phase 2 には両方を調査名として渡すこと。

    LLM が値として null を返した項目は空欄にする。
    """
    state = override_field_values(monkeypatch, {
        "その他のタイトル": "社会意識調査2020; 社会意識調査（別名）",
        "概要": None,
    })
    caplog.set_level(logging.INFO)
    app_harness.generate()

    assert_completed(app_harness)
    values = displayed_values(app_harness)
    assert values["その他のタイトル"] == "社会意識調査（別名）"
    assert values["概要"] == ""
    assert messages(caplog, "OTHER_TITLE_DEDUP") == ["OTHER_TITLE_DEDUP | removed duplicates of title=社会意識調査2020"]
    assert set(state.survey_names) == {"社会意識調査2020\n社会意識調査（別名）"}
    log4 = read_log(app_harness, "log4_llm_prompt.txt")
    assert "【抽出結果】\n(空)\n" in log4


def test_other_titles_without_title_are_kept(app_harness, monkeypatch, caplog):
    """「その他のタイトル」に「タイトル」と同じ値がなければ、そのまま残すこと。"""
    override_field_values(monkeypatch, {"その他のタイトル": "社会意識調査（別名）"})
    caplog.set_level(logging.INFO)
    app_harness.generate()

    assert_completed(app_harness)
    assert displayed_values(app_harness)["その他のタイトル"] == "社会意識調査（別名）"
    assert messages(caplog, "OTHER_TITLE_DEDUP") == []
    assert "metadata_report.csv" in [p.name for p in app_harness.run_dirs()[0].iterdir()]


def test_other_titles_separated_by_fullwidth_semicolon_are_split(app_harness, monkeypatch, caplog):
    """「その他のタイトル」が全角の「；」で区切られていても、値ごとに分けて使うこと。

    - 外部データ（JDCAT）の検索語にする
    - Phase 2 に調査名として渡す
    - 「タイトル」と同じ値を除いた結果は「; 」で区切る
    """
    selected = {"id": "jdcat-0010", "title": "架空調査A",
                "fields": {"タイトル": "架空調査A", "URI": "https://example.org/jdcat/0010"}}
    keywords = stub_jdcat(monkeypatch, {"架空調査A": [selected]})
    state = override_field_values(monkeypatch, {"その他のタイトル": "社会意識調査2020；架空調査A；架空調査B"})
    use_external_data(app_harness, ["JDCAT"])
    caplog.set_level(logging.INFO)
    app_harness.generate()

    assert_completed(app_harness)
    # タイトルと同じ値は 1 回だけ検索する。その後に、論文から抽出した調査名が続く
    assert keywords[:3] == ["社会意識調査2020", "架空調査A", "架空調査B"]
    assert not any("；" in keyword for keyword in keywords)
    values = displayed_values(app_harness)
    assert values["関連情報"] == "架空調査A (https://example.org/jdcat/0010)"
    assert set(state.survey_names) == {"社会意識調査2020\n架空調査A\n架空調査B"}
    assert values["その他のタイトル"] == "架空調査A; 架空調査B"
    assert messages(caplog, "OTHER_TITLE_DEDUP") == ["OTHER_TITLE_DEDUP | removed duplicates of title=社会意識調査2020"]


def test_value_separators_are_unified(app_harness, monkeypatch, caplog):
    """生成結果の複数の値の区切りを「; 」にそろえ、画面・処理ログ・ダウンロード用ファイル・根拠情報に同じ値を使うこと。

    - 全角の「；」や、前後に空白のない「;」で区切った値は「; 」で区切り直す
    - 区切りと空白だけの値は「該当なし」にする
    - もともと「; 」で区切ってある値は変えず、ログにも出さない
    """
    override_field_values(monkeypatch, {
        "対象地域": "東京都；大阪府",
        "母集団": "全国の成人; 全国の高齢者",
        "時間的設計": " ; ；",
        "回収率": "65.2%;70.1%",
    })
    caplog.set_level(logging.INFO)
    app_harness.generate()

    assert_completed(app_harness)
    expected = {
        "対象地域": "東京都; 大阪府",
        "母集団": "全国の成人; 全国の高齢者",
        "時間的設計": "該当なし",
        "回収率": "65.2%; 70.1%",
    }
    values = displayed_values(app_harness)
    assert {name: values[name] for name in expected} == expected
    run_dir = app_harness.run_dirs()[-1]
    # 項目の順（No の順）に記録する
    assert messages(caplog, "VALUE_SEPARATOR_NORMALIZED") == [
        f"VALUE_SEPARATOR_NORMALIZED | run_id={run_dir.name} | fields=対象地域,時間的設計,回収率",
    ]

    log4 = read_log(app_harness, "log4_llm_prompt.txt")
    for name, value in expected.items():
        section = log4.split(f"【項目: {name}】", 1)[1].split("【項目: ", 1)[0]
        assert f"【抽出結果】\n{value}\n" in section
    with (run_dir / "metadata_report.csv").open(encoding="utf-8-sig", newline="") as f:
        csv_values = {row["項目名"]: row["生成結果"] for row in csv.DictReader(f)}
    assert {name: csv_values[name] for name in expected} == expected
    evidence_values = {f["name"]: f["value"] for f in read_evidence(app_harness)["fields"]}
    assert {name: evidence_values[name] for name in expected} == expected


# ── 処理ログ・ダウンロード用ファイル ──────────────────────────────────────────────
def test_token_usage_breakdown_is_written_to_logs(app_harness, monkeypatch):
    """処理ログにトークン数の内訳を書くこと。

    - プロンプトキャッシュを使った呼び出しは、キャッシュの書き込み・読み込みのトークン数も書く
    - 用途は既知の順に並べ、未知の用途は末尾に書く
    - 1 つの用途で複数のモデルを使った場合は、モデル別の内訳も書く
    """
    import litellm

    fake_llm = app_harness.llm

    def completion_with_cache(**kwargs):
        response = fake_llm(**kwargs)
        # 項目付与（プロンプトキャッシュを使う呼び出し）は content がブロックのリストになる
        if isinstance(kwargs["messages"][-1]["content"], list):
            response.usage.cache_creation_input_tokens = 30
            response.usage.cache_read_input_tokens = 50
        return response

    monkeypatch.setattr(litellm, "completion", completion_with_cache)

    original_snapshot = TokenUsageTracker.snapshot

    def snapshot_with_extra(self):
        usage = original_snapshot(self)
        extra = {"input": 10, "output": 5, "cache_write": 0, "cache_read": 0, "calls": 1}
        usage[("bedrock/test-other-model", "field_extract")] = dict(extra)
        usage[("bedrock/test-other-model", "test_purpose")] = dict(extra)
        return usage

    monkeypatch.setattr(TokenUsageTracker, "snapshot", snapshot_with_extra)
    app_harness.generate()

    assert_completed(app_harness)
    log5 = read_log(app_harness, "log5_split_prompt.txt")
    assert "| cache_write=30tok | cache_read=50tok | " in log5
    log1 = read_log(app_harness, "log1_settings.txt")
    purposes = [line for line in log1.splitlines() if line.startswith("[") and "(purpose=" in line]
    assert purposes[-1] == "[test_purpose (purpose=test_purpose)]"
    assert purposes.index("[項目抽出 (purpose=field_extract)]") < purposes.index("[test_purpose (purpose=test_purpose)]")
    assert "    └ bedrock/test-other-model: calls=1, in=10, out=5, $=0.0000\n" in log1
    assert "合計キャッシュ書き込みトークン: " in log1 and "合計キャッシュ書き込みトークン: 0\n" not in log1


def test_output_file_save_failure_does_not_stop_display(app_harness, monkeypatch, caplog):
    """ダウンロード用ファイルの保存に失敗しても、生成結果の表示と生成記録の出力は続けること。"""

    def broken_save_output(self, filename, data, content_type):
        raise OSError("ディスクに空きがありません")

    monkeypatch.setattr(RunRecorder, "save_output", broken_save_output)
    caplog.set_level(logging.INFO)
    app_harness.generate()

    assert_completed(app_harness)
    run_dir = app_harness.run_dirs()[0]
    errors = messages(caplog, "OUTPUT_FILES_ERROR")
    assert errors == [f"OUTPUT_FILES_ERROR | run_id={run_dir.name} | error=ディスクに空きがありません"]
    names = sorted(p.name for p in run_dir.iterdir())
    assert "evidence.json" in names
    assert not any(name.startswith("metadata_") for name in names)
    assert len(app_harness.evidence_expanders()) == 34
