"""llm.LLMProcessor のチャンク分割（split_text）と項目付与（annotate_chunks）の単体テスト。

LLM はテスト用の偽物（prompt メソッドを持つオブジェクト）か、litellm.completion を FakeLLM に差し替えた
_BedrockModel を使う。再試行の待ち時間（time.sleep）は差し替えて、実際には待たない。
"""
import json
import logging
import time
from types import SimpleNamespace

import litellm
import pytest
from conftest import FakeLLM

from metadata_support.app.custom import llm as llm_module
from metadata_support.app.custom.llm import LLMProcessor, _empty_usage
from metadata_support.extract import bedrock_extractor
from metadata_support.extract.bedrock_extractor import TokenUsageTracker, _BedrockModel, _BedrockResponse

LOGGER = llm_module.__name__
USAGE = {"input_tokens": 10, "output_tokens": 2, "model_id": "fake", "purpose": "annotate"}
FIELDS_STR = "- **タイトル**: 調査の名称\n- **概要**: 調査の概要"


class FakeModel:
    """prompt の呼び出しを記録し、responses を順に返す（例外のインスタンスなら送出する）。"""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def prompt(self, text, system=None, purpose=None, cache_prefix=None):
        self.calls.append({"text": text, "purpose": purpose, "cache_prefix": cache_prefix})
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return _BedrockResponse(response, usage=dict(USAGE))


@pytest.fixture
def sleeps(monkeypatch):
    """llm モジュールの time.sleep を差し替え、待ち時間（秒）を記録する。"""
    recorded: list[float] = []
    monkeypatch.setattr(llm_module, "time", SimpleNamespace(sleep=recorded.append, time=time.time))
    return recorded


def make_processor(model=None) -> LLMProcessor:
    processor = LLMProcessor(chunk_model=model, vocab_model=None, verbatim_fields=[])
    processor.num_splits = 3
    processor.start_time = time.time()
    return processor


def annotate_response(*entries) -> str:
    return json.dumps(list(entries), ensure_ascii=False)


# ── _empty_usage ──────────────────────────────────────────
def test_empty_usage():
    """LLM を呼ばなかった（失敗した）場合の使用量は、トークン数・料金がすべて 0 で、用途だけを持つこと。"""
    assert _empty_usage("annotate") == {
        "input_tokens": 0, "output_tokens": 0, "cache_write_tokens": 0, "cache_read_tokens": 0,
        "input_cost_usd": 0.0, "output_cost_usd": 0.0, "total_cost_usd": 0.0,
        "model_id": "", "purpose": "annotate",
    }
    assert _empty_usage()["purpose"] == "unknown"


# ── LLMProcessor の初期状態 ───────────────────────────────
def test_init_sets_models_and_runtime_defaults():
    """モデルと項目の設定を保持し、実行時に設定する属性は空の初期値になっていること。"""
    chunk_model, vocab_model = object(), object()
    processor = LLMProcessor(chunk_model, vocab_model, ["概要"])
    assert processor.chunk_model is chunk_model
    assert processor.vocab_model is vocab_model
    assert processor.verbatim_fields == ["概要"]
    assert processor.extractor is None
    assert processor.num_splits == 0
    assert processor.start_time == 0.0
    assert processor.external_records == []
    assert processor.current_survey_name == ""


# ── split_text ────────────────────────────────────────────
def test_split_text_splits_by_japanese_period(caplog):
    """テキストを「。」の直後で分割し、前後の空白を除いたチャンクのリストを、ファイル名とともに返すこと（LLM は使わない）。"""
    processor = make_processor()
    with caplog.at_level(logging.INFO, logger=LOGGER):
        result = processor.split_text("a.pdf", "調査を行った。 回収率は65%であった。\n概要は以下のとおり")
    assert result == {"fname": "a.pdf", "chunks": ["調査を行った。", "回収率は65%であった。", "概要は以下のとおり"]}
    assert "SPLIT_TEXT_DONE | file=a.pdf | chunks=3" in caplog.text
    assert "SPLIT_TEXT_FALLBACK_NEWLINE" not in caplog.text


def test_split_text_drops_empty_chunks():
    """空白だけのチャンク（「。」の連続や末尾の空白）は、チャンクに含めないこと。"""
    result = make_processor().split_text("a.pdf", "一。。\n二。  ")
    assert result["chunks"] == ["一。", "。", "二。"]


def test_split_text_falls_back_to_newlines(caplog):
    """「。」で分けてチャンクが 1 個以下になる場合は、改行で分割し、そのことをログに記録すること（境界値）。"""
    processor = make_processor()
    with caplog.at_level(logging.INFO, logger=LOGGER):
        result = processor.split_text("en.pdf", "Social survey\n\n\nData set\n  \nCodebook")
    assert result["chunks"] == ["Social survey", "Data set", "Codebook"]
    assert "SPLIT_TEXT_FALLBACK_NEWLINE | file=en.pdf | chunks=3" in caplog.text


def test_split_text_single_sentence_uses_newline_split():
    """「。」が 1 つだけのテキストも改行で分割すること（チャンクが 1 個の場合の境界値）。"""
    result = make_processor().split_text("a.pdf", "表紙\n社会意識調査の報告書。")
    assert result["chunks"] == ["表紙", "社会意識調査の報告書。"]


def test_split_text_two_sentences_do_not_fall_back():
    """「。」で 2 個以上のチャンクになる場合は、改行では分割しないこと（境界値）。"""
    result = make_processor().split_text("a.pdf", "表紙\n一文目。二文目。")
    assert result["chunks"] == ["表紙\n一文目。", "二文目。"]


def test_split_text_empty():
    """空のテキストは、チャンクのない結果を返すこと。"""
    assert make_processor().split_text("a.pdf", "") == {"fname": "a.pdf", "chunks": []}


# ── annotate_chunks：プロンプトの構成 ──────────────────────
def test_annotate_chunks_sends_group_part_after_cache_prefix():
    """プロンプトを、グループによらない前半（cache_prefix）と、末尾のメタデータ項目一覧に分けて、用途 annotate で送ること。"""
    model = FakeModel("[]")
    result = make_processor(model).annotate_chunks(0, ["一文目。"], "基本情報", FIELDS_STR, "位置情報の文")

    call = model.calls[0]
    assert call["purpose"] == "annotate"
    assert call["text"] == f"\n\n## メタデータ項目一覧\n{FIELDS_STR}"
    prefix = call["cache_prefix"]
    assert prefix.startswith("あなたは社会科学分野の論文や調査票を分析する専門家です。\n")
    assert "各チャンクに対して、該当するメタデータ項目名と確信度を付与してください。" in prefix
    assert "## 位置情報\n位置情報の文\n\n## 出力形式" in prefix
    assert prefix.endswith("## チャンク一覧\n【チャンク1】（判定対象）\n一文目。")
    # ログに残すプロンプトは、実際に送った全文（前半 + 後半）
    assert result["prompt"] == prefix + call["text"]


def test_annotate_chunks_cache_prefix_is_independent_of_group():
    """同じバッチのチャンクでは、グループが変わっても cache_prefix が同一で、グループの内容（名前・項目一覧）を含まないこと。"""
    model = FakeModel("[]", "[]")
    processor = make_processor(model)
    chunks = ["一文目。", "二文目。"]
    processor.annotate_chunks(0, chunks, "基本情報", "- **タイトル**: 名称", "位置", ["前。"], ["次。"])
    processor.annotate_chunks(0, chunks, "方法", "- **調査方法**: 方法", "位置", ["前。"], ["次。"])

    first, second = model.calls
    assert first["cache_prefix"] == second["cache_prefix"]
    assert first["text"] != second["text"]
    for name in ("基本情報", "方法", "**タイトル**", "**調査方法**"):
        assert name not in first["cache_prefix"]


def test_annotate_chunks_adds_two_context_chunks_on_each_side():
    """各チャンクに、前のバッチの末尾・次のバッチの先頭を含めた前後 2 チャンクずつの全文を文脈として付けること。"""
    model = FakeModel("[]")
    make_processor(model).annotate_chunks(
        1, ["c1", "c2", "c3"], "基本情報", FIELDS_STR, "",
        prev_split_chunks=["p1", "p2", "p3"], next_split_chunks=["n1", "n2", "n3"],
    )
    chunk_list = model.calls[0]["cache_prefix"].split("## チャンク一覧\n", 1)[1]
    assert chunk_list.split("\n\n") == [
        "【チャンク1】（判定対象）\nc1\n＜前後の文脈＞\n"
        "[前方文脈]\np2\n[前方文脈]\np3\n[後方文脈]\nc2\n[後方文脈]\nc3",
        "【チャンク2】（判定対象）\nc2\n＜前後の文脈＞\n"
        "[前方文脈]\np3\n[前方文脈]\nc1\n[後方文脈]\nc3\n[後方文脈]\nn1",
        "【チャンク3】（判定対象）\nc3\n＜前後の文脈＞\n"
        "[前方文脈]\nc1\n[前方文脈]\nc2\n[後方文脈]\nn1\n[後方文脈]\nn2",
    ]


def test_annotate_chunks_context_only_on_available_side():
    """前（後ろ）に文脈のチャンクがない場合は、ある側の文脈だけを付けること。"""
    model = FakeModel("[]")
    make_processor(model).annotate_chunks(0, ["c1", "c2"], "基本情報", FIELDS_STR)
    chunk_list = model.calls[0]["cache_prefix"].split("## チャンク一覧\n", 1)[1]
    assert chunk_list.split("\n\n") == [
        "【チャンク1】（判定対象）\nc1\n＜前後の文脈＞\n[後方文脈]\nc2",
        "【チャンク2】（判定対象）\nc2\n＜前後の文脈＞\n[前方文脈]\nc1",
    ]


def test_annotate_chunks_without_context():
    """前後に文脈のチャンクがない 1 チャンクだけのバッチでは、文脈の見出しを付けないこと。"""
    model = FakeModel("[]")
    make_processor(model).annotate_chunks(0, ["c1"], "基本情報", FIELDS_STR, prev_split_chunks=[], next_split_chunks=[])
    assert model.calls[0]["cache_prefix"].endswith("## チャンク一覧\n【チャンク1】（判定対象）\nc1")
    assert "＜前後の文脈＞" not in model.calls[0]["cache_prefix"]


# ── annotate_chunks：応答の解析 ────────────────────────────
def test_annotate_chunks_parses_results(caplog):
    """応答の chunk_id に対応するチャンクの本文を機械的に付け、項目名・確信度・ローカルのチャンク番号を持つ結果を返すこと。"""
    response = annotate_response(
        {"chunk_id": 1, "field": "タイトル", "confidence": 4},
        {"chunk_id": 2, "field": "概要", "confidence": 3},
    )
    processor = make_processor(FakeModel(response))
    with caplog.at_level(logging.INFO, logger=LOGGER):
        result = processor.annotate_chunks(1, ["社会意識調査。", "生活意識を把握する。"], "基本情報", FIELDS_STR)

    assert result["results"] == [
        {"field": "タイトル", "chunk_text": "社会意識調査。", "confidence": 4.0, "local_chunk_id": 1},
        {"field": "概要", "chunk_text": "生活意識を把握する。", "confidence": 3.0, "local_chunk_id": 2},
    ]
    assert result["response"] == response
    assert result["usage"] == USAGE
    assert "ANNOTATE_DONE | split=2/3 | group=基本情報 | chunks=2" in caplog.text
    assert "ELAPSED | ANNOTATE | split=2/3 | group=基本情報" in caplog.text


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        ("タイトル（調査名・タイトル）", "タイトル"),
        ("調査日(実査期間)", "調査日"),
        ("  概要  ", "概要"),
        ("該当項目なし", "該当項目なし"),
    ],
)
def test_annotate_chunks_removes_explanation_in_parentheses(field, expected):
    """項目名の末尾にある括弧書きの説明と前後の空白を除くこと。"""
    model = FakeModel(annotate_response({"chunk_id": 1, "field": field, "confidence": 4}))
    result = make_processor(model).annotate_chunks(0, ["本文。"], "基本情報", FIELDS_STR)
    assert result["results"][0]["field"] == expected


def test_annotate_chunks_defaults_for_missing_field_and_confidence():
    """項目名がない場合は「該当項目なし」、確信度がない・数値にできない場合は 0.0、文字列の数値は数値にすること。"""
    model = FakeModel(annotate_response(
        {"chunk_id": 1},
        {"chunk_id": 1, "field": "タイトル", "confidence": "高い"},
        {"chunk_id": 1, "field": "概要", "confidence": None},
        {"chunk_id": 1, "field": "調査方法", "confidence": "3"},
    ))
    results = make_processor(model).annotate_chunks(0, ["本文。"], "基本情報", FIELDS_STR)["results"]
    assert [(r["field"], r["confidence"]) for r in results] == [
        ("該当項目なし", 0.0), ("タイトル", 0.0), ("概要", 0.0), ("調査方法", 3.0),
    ]


def test_annotate_chunks_skips_invalid_chunk_ids(caplog):
    """chunk_id が数値でない・0 以下・チャンク数を超える場合は、その項目を除き、警告を記録すること（境界値）。"""
    model = FakeModel(annotate_response(
        {"chunk_id": "1", "field": "タイトル", "confidence": 4},
        {"chunk_id": 0, "field": "タイトル", "confidence": 4},
        {"chunk_id": 3, "field": "タイトル", "confidence": 4},
        {"field": "タイトル", "confidence": 4},
        {"chunk_id": 2.0, "field": "概要", "confidence": 4},
    ))
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        results = make_processor(model).annotate_chunks(0, ["一。", "二。"], "基本情報", FIELDS_STR)["results"]
    assert [(r["field"], r["chunk_text"], r["local_chunk_id"]) for r in results] == [("概要", "二。", 2)]
    for chunk_id in ("1", "0", "3"):
        assert f"ANNOTATE_INVALID_CHUNK_ID | split=0 | group=基本情報 | chunk_id={chunk_id}" in caplog.text


def test_annotate_chunks_skips_empty_chunk_text():
    """chunk_id が指すチャンクの本文が空の場合は、結果に含めないこと。"""
    model = FakeModel(annotate_response(
        {"chunk_id": 1, "field": "タイトル", "confidence": 4},
        {"chunk_id": 2, "field": "概要", "confidence": 4},
    ))
    results = make_processor(model).annotate_chunks(0, ["", "本文。"], "基本情報", FIELDS_STR)["results"]
    assert [(r["field"], r["chunk_text"], r["local_chunk_id"]) for r in results] == [("概要", "本文。", 2)]


def test_annotate_chunks_repairs_code_block_response():
    """コードブロックで囲まれた応答も修復して解析し、修復後の応答を返すこと。"""
    body = annotate_response({"chunk_id": 1, "field": "タイトル", "confidence": 4})
    model = FakeModel(f"```json\n{body}\n```")
    result = make_processor(model).annotate_chunks(0, ["本文。"], "基本情報", FIELDS_STR)
    assert [r["field"] for r in result["results"]] == ["タイトル"]
    assert result["response"] == body


# ── annotate_chunks：再試行 ───────────────────────────────
def test_annotate_chunks_retries_after_error(sleeps, caplog):
    """LLM の呼び出しや応答の解析に失敗した場合は、5 秒・10 秒と待ち時間を倍にして再試行し、成功した結果を返すこと。"""
    model = FakeModel(
        RuntimeError("throttled"),
        "JSON ではない応答",
        annotate_response({"chunk_id": 1, "field": "タイトル", "confidence": 4}),
    )
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        result = make_processor(model).annotate_chunks(0, ["本文。"], "基本情報", FIELDS_STR)
    assert len(model.calls) == 3
    assert sleeps == [5, 10]
    assert [r["field"] for r in result["results"]] == ["タイトル"]
    assert "ANNOTATE_RETRY | split=0 | group=基本情報 | attempt=1/3 | delay=5s | error=throttled" in caplog.text
    assert "attempt=2/3 | delay=10s" in caplog.text


def test_annotate_chunks_gives_up_after_three_failures(sleeps, caplog):
    """3 回続けて失敗した場合は、結果・応答を空、使用量を 0 にして返し、エラーを記録すること（例外は送出しない）。"""
    model = FakeModel(RuntimeError("e1"), RuntimeError("e2"), RuntimeError("e3"))
    processor = make_processor(model)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        result = processor.annotate_chunks(2, ["本文。"], "基本情報", FIELDS_STR, "位置")
    assert len(model.calls) == 3
    assert sleeps == [5, 10]
    assert result["results"] == []
    assert result["response"] == ""
    assert result["usage"] == _empty_usage("annotate")
    assert result["prompt"] == model.calls[0]["cache_prefix"] + model.calls[0]["text"]
    assert "ANNOTATE_ERROR | split=2 | group=基本情報 | error=e3" in caplog.text


# ── annotate_chunks：_BedrockModel と FakeLLM ─────────────
def test_annotate_chunks_with_bedrock_model_uses_prompt_cache(monkeypatch):
    """_BedrockModel 経由では、cache_prefix をキャッシュ指定付きの先頭ブロック、項目一覧を 2 つ目のブロックとして送り、FakeLLM の応答を解析できること。"""
    fake_llm = FakeLLM()
    sent = []

    def completion(**kwargs):
        sent.append(kwargs)
        return fake_llm(**kwargs)

    monkeypatch.setattr(litellm, "completion", completion)
    # _BedrockModel がスレッドローカルに残す直近の使用量を、テストの後で元に戻す
    monkeypatch.setattr(bedrock_extractor._thread_state, "last_usage", None, raising=False)
    tracker = TokenUsageTracker()
    model = _BedrockModel("bedrock/jp.anthropic.claude-haiku-5-5", tracker=tracker)
    processor = make_processor(model)
    result = processor.annotate_chunks(
        0, ["調査名称は社会意識調査である。", "調査方法は個別面接法である。"], "基本情報",
        "- **タイトル**: 調査の名称", "このテキストはファイル「a.pdf」から分割したチャンクです。",
    )

    content = sent[0]["messages"][-1]["content"]
    assert content[0]["cache_control"] == {"type": "ephemeral"}
    assert content[0]["text"].endswith("調査方法は個別面接法である。\n＜前後の文脈＞\n[前方文脈]\n調査名称は社会意識調査である。")
    assert content[1] == {"type": "text", "text": "\n\n## メタデータ項目一覧\n- **タイトル**: 調査の名称"}
    assert fake_llm.calls_of("annotate")[0]["prompt"] == result["prompt"]
    assert [(r["field"], r["local_chunk_id"], r["confidence"]) for r in result["results"]] == [("タイトル", 1, 4.0)]
    assert result["usage"]["purpose"] == "annotate"
    assert tracker.snapshot()[("bedrock/jp.anthropic.claude-haiku-5-5", "annotate")]["calls"] == 1
