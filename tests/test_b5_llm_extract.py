"""llm.LLMProcessor.extract_field（項目ごとの値の抽出）の単体テスト。

抽出器（extractor）はテスト用の偽物か、litellm.completion を FakeLLM に差し替えた BedrockExtractor を使う。
再試行の待ち時間（time.sleep）は差し替えて、実際には待たない。
"""
import logging
import time
from types import SimpleNamespace

import litellm
import pytest
from conftest import FakeLLM

from metadata_support.app.custom import llm as llm_module
from metadata_support.app.custom.llm import LLMProcessor, _empty_usage
from metadata_support.extract import bedrock_extractor
from metadata_support.extract.bedrock_extractor import BedrockExtractor, TokenUsageTracker

LOGGER = llm_module.__name__
USAGE = {"input_tokens": 80, "output_tokens": 9, "model_id": "fake", "purpose": "field_extract"}
HAIKU = "bedrock/jp.anthropic.claude-haiku-5-5"


class FakeExtractor:
    """extract の引数と、呼び出し中の用途（purpose_scope の値）を記録し、outputs を順に返す。

    outputs の要素は、例外のインスタンスなら送出し、それ以外は抽出結果の object として返す。
    """

    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.calls: list[dict] = []

    def extract(self, **kwargs):
        purpose = getattr(bedrock_extractor._thread_state, "purpose", None)
        self.calls.append(dict(kwargs, purpose=purpose))
        output = self.outputs.pop(0)
        if isinstance(output, BaseException):
            raise output
        return SimpleNamespace(
            object=output,
            annotations={"prompt": f"prompt:{kwargs['target_class']}", "response": f"response:{output}"},
        )


@pytest.fixture
def sleeps(monkeypatch):
    """llm モジュールの time.sleep を差し替え、待ち時間（秒）を記録する。"""
    recorded: list[float] = []
    monkeypatch.setattr(llm_module, "time", SimpleNamespace(sleep=recorded.append, time=time.time))
    return recorded


@pytest.fixture
def last_usage(monkeypatch):
    """直近の LLM 呼び出しの使用量（get_last_call_usage の戻り値）を差し替える。"""
    holder = {"value": dict(USAGE)}
    monkeypatch.setattr(llm_module, "get_last_call_usage", lambda: holder["value"])
    return holder


def make_processor(extractor, verbatim_fields=(), external_records=None, survey_name="") -> LLMProcessor:
    processor = LLMProcessor(chunk_model=None, vocab_model=None, verbatim_fields=list(verbatim_fields))
    processor.extractor = extractor
    processor.start_time = time.time()
    processor.external_records = external_records or []
    processor.current_survey_name = survey_name
    return processor


# ── 抽出器への引数 ────────────────────────────────────────
def test_extract_field_returns_value_prompt_response_and_usage(last_usage, caplog):
    """抽出器にテキスト・項目名・説明・調査名を渡し、(項目名, 値, プロンプト, 応答, 使用量) を返して、完了をログに記録すること。"""
    extractor = FakeExtractor({"調査方法": "個別面接法"})
    processor = make_processor(extractor, survey_name="社会意識調査2020")
    with caplog.at_level(logging.INFO, logger=LOGGER):
        result = processor.extract_field("調査方法", "データの収集方法", "調査方法は個別面接法である。")

    assert result == ("調査方法", "個別面接法", "prompt:調査方法", "response:{'調査方法': '個別面接法'}", USAGE)
    call = extractor.calls[0]
    assert call == {
        "text": "調査方法は個別面接法である。",
        "target_class": "調査方法",
        "target_class_desc": "データの収集方法",
        "background_text": None,
        "rules": None,
        "survey_name": "社会意識調査2020",
        "purpose": "field_extract",
    }
    assert "FIELD_EXTRACT_START | field=調査方法 | text_len=14" in caplog.text
    assert "FIELD_EXTRACT_DONE | field=調査方法 | value=個別面接法" in caplog.text
    assert "ELAPSED | FIELD_EXTRACT | field=調査方法" in caplog.text


def test_extract_field_sets_purpose_only_during_extraction(last_usage):
    """抽出器の呼び出し中だけ用途を field_extract にし、呼び出しの後は元の用途に戻すこと。"""
    extractor = FakeExtractor({"概要": "値"})
    before = getattr(bedrock_extractor._thread_state, "purpose", None)
    make_processor(extractor).extract_field("概要", "", "本文。")
    assert extractor.calls[0]["purpose"] == "field_extract"
    assert getattr(bedrock_extractor._thread_state, "purpose", None) == before


def test_extract_field_other_title_is_extracted_as_title(last_usage):
    """「その他のタイトル」は「タイトル」として抽出し、応答の「タイトル」の値を返すこと（項目名は元のまま）。"""
    extractor = FakeExtractor({"タイトル": "Social Survey 2020"})
    result = make_processor(extractor).extract_field("その他のタイトル", "別の名称", "本文。")
    assert extractor.calls[0]["target_class"] == "タイトル"
    assert extractor.calls[0]["rules"] is None  # タイトル用のルールは付けない
    assert result[:2] == ("その他のタイトル", "Social Survey 2020")


@pytest.mark.parametrize("obj", [None, ["値"], "値", {"別の項目": "値"}])
def test_extract_field_returns_empty_value_for_unexpected_output(obj, last_usage):
    """抽出結果が辞書でない場合や、対象の項目がない場合は、値を空文字列にすること。"""
    result = make_processor(FakeExtractor(obj)).extract_field("概要", "", "本文。")
    assert result[1] == ""


def test_extract_field_uses_empty_usage_without_llm_call(last_usage):
    """直近の LLM 呼び出しの使用量が取れない場合は、使用量を 0 にすること。"""
    last_usage["value"] = None
    result = make_processor(FakeExtractor({"概要": "値"})).extract_field("概要", "", "本文。")
    assert result[4] == _empty_usage("field_extract")


# ── Text がない項目 ───────────────────────────────────────
NO_TEXT_LOG = "FIELD_EXTRACT_NO_TEXT_AS_NONE | field=概要"


@pytest.mark.parametrize("text", ["", " \n　"])
@pytest.mark.parametrize("obj", [{}, None, {"別の項目": "値"}, {"概要": ""}, {"概要": " \n"}, {"概要": None}])
def test_extract_field_without_text_returns_none_marker_when_no_value(obj, text, last_usage, caplog):
    """Text が空（空白だけを含む場合を含む）で、応答から値を得られない場合（解析できない・項目がない・空・null）は、
    値を「該当なし」にし、そのことと最終の値をログに記録すること（プロンプト・応答・使用量はそのまま返す）。"""
    with caplog.at_level(logging.INFO, logger=LOGGER):
        result = make_processor(FakeExtractor(obj)).extract_field("概要", "", text)
    assert result == ("概要", "該当なし", "prompt:概要", f"response:{obj}", USAGE)
    messages = [r.getMessage() for r in caplog.records]
    assert NO_TEXT_LOG in messages
    assert "FIELD_EXTRACT_DONE | field=概要 | value=該当なし" in messages
    assert messages.index(NO_TEXT_LOG) < messages.index("FIELD_EXTRACT_DONE | field=概要 | value=該当なし")
    assert [r.levelno for r in caplog.records if r.getMessage() == NO_TEXT_LOG] == [logging.INFO]


@pytest.mark.parametrize(("obj", "expected"), [({"概要": "参考例の値"}, "参考例の値"), ({"概要": ["値"]}, ["値"])])
def test_extract_field_without_text_keeps_obtained_value(obj, expected, last_usage, caplog):
    """Text が空でも、応答から値（文字列以外の値を含む）を得られた場合は、その値を変えずに返すこと。"""
    with caplog.at_level(logging.INFO, logger=LOGGER):
        result = make_processor(FakeExtractor(obj)).extract_field("概要", "", "")
    assert result[1] == expected
    assert NO_TEXT_LOG not in caplog.text


@pytest.mark.parametrize("obj", [{}, {"概要": ""}])
def test_extract_field_with_text_keeps_empty_value(obj, last_usage, caplog):
    """Text がある場合は、応答から値を得られなくても「該当なし」にせず、値を空文字列のまま返すこと。"""
    with caplog.at_level(logging.INFO, logger=LOGGER):
        result = make_processor(FakeExtractor(obj)).extract_field("概要", "", "本文。")
    assert result[1] == ""
    assert NO_TEXT_LOG not in caplog.text


def test_extract_field_without_text_keeps_empty_value_after_three_failures(sleeps, last_usage, caplog):
    """Text が空でも、3 回続けて失敗した場合は「該当なし」にせず、値を空にして返すこと。"""
    extractor = FakeExtractor(RuntimeError("e1"), RuntimeError("e2"), RuntimeError("e3"))
    with caplog.at_level(logging.INFO, logger=LOGGER):
        result = make_processor(extractor).extract_field("概要", "", "")
    assert result == ("概要", "", "", "", _empty_usage("field_extract"))
    assert NO_TEXT_LOG not in caplog.text


# ── 項目ごとのルール ──────────────────────────────────────
TITLE_RULE = (
    "複数のタイトル候補がある場合は、調査全体を最も適切に表す正式なタイトルを1つだけ選んでください。"
    "セミコロン区切りで複数回答しないでください。"
)
PERIOD_RULES = [
    "複数の期間がある場合は、適切な期間を1つ選択して、抽出してください。",
    "「/」を用いて必ずISO標準の日付形式で期間を記載してください。（YYYY-MM-DD/YYYY-MM-DD）",
]


@pytest.mark.parametrize(
    ("field", "expected_rules"),
    [
        ("タイトル", [TITLE_RULE]),
        ("観察単位", ["何を1つの観測対象として測定・記録しているかの質問に対して、シンプルに単位を回答する内容を生成してください。"]),
        ("対象地域", [
            "47都道府県すべて、または日本全域を対象としている場合は「日本（全国）」とのみ回答してください。"
            "個別の都道府県名を列挙しないでください。"
        ]),
        ("母集団", [
            "まず縦断的調査か横断的調査かを判断し、その上で具体的にどのような時間的設計"
            "（例: 単一時点の横断調査、パネル調査、繰り返し横断調査、コホート調査 など）"
            "であるかを回答してください。"
        ]),
        ("対象時期", PERIOD_RULES),
        ("調査日", PERIOD_RULES),
        ("概要", None),
    ],
)
def test_extract_field_rules_per_field(field, expected_rules, last_usage):
    """項目ごとに決まったルールを抽出器に渡し、ルールのない項目では None を渡すこと。"""
    extractor = FakeExtractor({field: "値"})
    make_processor(extractor).extract_field(field, "", "本文。")
    assert extractor.calls[0]["rules"] == expected_rules


def test_extract_field_verbatim_rule(last_usage):
    """そのまま抜き出す項目（verbatim_fields）では、テキストの内容をそのまま生成するルールを、項目ごとのルールの後に加えること。"""
    extractor = FakeExtractor({"タイトル": "値"})
    make_processor(extractor, verbatim_fields=["タイトル"]).extract_field("タイトル", "", "本文。")
    assert extractor.calls[0]["rules"] == [TITLE_RULE, "タイトルはテキストの内容をそのまま生成してください。"]


# ── 外部レコード（参考例） ─────────────────────────────────
def test_extract_field_background_from_single_record(last_usage):
    """外部レコードが 1 件の場合は、ラベルを付けずに、値のある項目を「項目名: 値」の行にして参考例とすること。"""
    records = [{
        "source": "JDCAT", "label": "社会意識調査2015",
        "fields": {"タイトル": " 社会意識調査2015 ", "概要": None, "調査方法": "  ", "回収率": 65.2},
    }]
    extractor = FakeExtractor({"概要": "値"})
    make_processor(extractor, external_records=records).extract_field("概要", "", "本文。")
    assert extractor.calls[0]["background_text"] == "タイトル: 社会意識調査2015\n回収率: 65.2"


def test_extract_field_background_from_multiple_records(last_usage):
    """外部レコードが複数の場合は、ラベルのあるレコードに【ラベル】を付け、レコードの間を区切り線でつなぐこと。"""
    records = [
        {"label": "社会意識調査2015", "fields": {"タイトル": "社会意識調査2015"}},
        {"label": "", "fields": {"タイトル": "全国生活調査"}},
        {"label": "空のレコード", "fields": {}},
        {"label": "項目なし"},
    ]
    extractor = FakeExtractor({"概要": "値"})
    make_processor(extractor, external_records=records).extract_field("概要", "", "本文。")
    assert extractor.calls[0]["background_text"] == (
        "【社会意識調査2015】\nタイトル: 社会意識調査2015\n\n---\n\nタイトル: 全国生活調査"
    )


def test_extract_field_no_background_when_records_have_no_values(last_usage):
    """外部レコードに値のある項目が 1 つもない場合は、参考例を渡さない（None）こと。"""
    records = [{"label": "", "fields": {"概要": None}}]
    extractor = FakeExtractor({"概要": "値"})
    make_processor(extractor, external_records=records).extract_field("概要", "", "本文。")
    assert extractor.calls[0]["background_text"] is None


# ── 再試行 ────────────────────────────────────────────────
def test_extract_field_retries_after_error(sleeps, last_usage, caplog):
    """抽出に失敗した場合は、5 秒・10 秒と待ち時間を倍にして再試行し、成功した結果を返すこと。"""
    extractor = FakeExtractor(RuntimeError("throttled"), ValueError("bad"), {"概要": "値"})
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        result = make_processor(extractor).extract_field("概要", "", "本文。")
    assert result[1] == "値"
    assert len(extractor.calls) == 3
    assert sleeps == [5, 10]
    assert "FIELD_EXTRACT_RETRY | field=概要 | attempt=1/3 | delay=5s | error=throttled" in caplog.text
    assert "FIELD_EXTRACT_RETRY | field=概要 | attempt=2/3 | delay=10s | error=bad" in caplog.text


def test_extract_field_gives_up_after_three_failures(sleeps, last_usage, caplog):
    """3 回続けて失敗した場合は、値・プロンプト・応答を空、使用量を 0 にして返し、エラーを記録すること（例外は送出しない）。"""
    extractor = FakeExtractor(RuntimeError("e1"), RuntimeError("e2"), RuntimeError("e3"))
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        result = make_processor(extractor).extract_field("概要", "", "本文。")
    assert result == ("概要", "", "", "", _empty_usage("field_extract"))
    assert sleeps == [5, 10]
    assert "FIELD_EXTRACT_ERROR | field=概要 | error=e3" in caplog.text


# ── BedrockExtractor と FakeLLM ──────────────────────────
@pytest.mark.parametrize(
    ("records", "expected_value"),
    [
        ([], "社会意識調査2020"),
        ([{"label": "参考", "fields": {"タイトル": "社会意識調査2015"}}], "社会意識調査2020"),
    ],
)
def test_extract_field_with_bedrock_extractor_and_fake_llm(monkeypatch, records, expected_value):
    """BedrockExtractor 経由（litellm.completion は FakeLLM）で、参考例の有無によらず、FakeLLM が項目の抽出と判定して返した値と、その呼び出しの使用量を返すこと。"""
    fake_llm = FakeLLM()
    monkeypatch.setattr(litellm, "completion", fake_llm)
    monkeypatch.setattr(bedrock_extractor._thread_state, "last_usage", None, raising=False)
    tracker = TokenUsageTracker()
    extractor = BedrockExtractor(model_name=HAIKU, tracker=tracker)
    processor = make_processor(extractor, external_records=records, survey_name="社会意識調査")

    field, value, prompt, response, usage = processor.extract_field("タイトル", "調査の名称", "調査名称は社会意識調査2020である。")

    assert (field, value) == ("タイトル", expected_value)
    assert [c["kind"] for c in fake_llm.calls] == ["field_extract"]
    assert prompt == fake_llm.calls[0]["prompt"]
    assert response == fake_llm.calls[0]["response"]
    assert usage["purpose"] == "field_extract"
    assert usage["input_tokens"] == FakeLLM.INPUT_TOKENS
    assert tracker.snapshot()[(HAIKU, "field_extract")]["calls"] == 1


def test_extract_field_reads_multiline_json_after_preamble(monkeypatch):
    """LLM が前置きの文章の後に複数行の JSON を返しても、値を空にせず、JSON の値を返すこと。"""
    fake_llm = FakeLLM()
    monkeypatch.setattr(
        fake_llm, "_extract",
        lambda prompt, target: f'以下が抽出結果です。\n{{\n  "{target}": "社会意識調査2020"\n}}',
    )
    monkeypatch.setattr(litellm, "completion", fake_llm)
    monkeypatch.setattr(bedrock_extractor._thread_state, "last_usage", None, raising=False)
    extractor = BedrockExtractor(model_name=HAIKU, tracker=TokenUsageTracker())

    field, value, _, response, _ = make_processor(extractor).extract_field(
        "タイトル", "調査の名称", "調査名称は社会意識調査2020である。",
    )

    assert response.startswith("以下が抽出結果です。\n{\n")
    assert (field, value) == ("タイトル", "社会意識調査2020")


@pytest.mark.parametrize("records", [[], [{"label": "参考", "fields": {"タイトル": "社会意識調査2015"}}]])
def test_extract_field_without_text_prompt_is_judged_as_no_text_by_fake_llm(monkeypatch, records):
    """Text が空の項目では、生成ルールに Text がないことを示す行を加えても Text の欄は空のままで、
    FakeLLM が Text なしと判定して返した「該当なし」を値とすること。"""
    fake_llm = FakeLLM()
    monkeypatch.setattr(litellm, "completion", fake_llm)
    monkeypatch.setattr(bedrock_extractor._thread_state, "last_usage", None, raising=False)
    extractor = BedrockExtractor(model_name=HAIKU, tracker=TokenUsageTracker())
    processor = make_processor(extractor, external_records=records, survey_name="社会意識調査")

    field, value, prompt, response, _ = processor.extract_field("概要", "調査の概要", "")

    assert "- 今回はTextがありません（入力文書に「概要」に該当する記述がありません）。" in prompt
    assert prompt.endswith("## Text:\n\n\n")
    assert [c["kind"] for c in fake_llm.calls] == ["field_extract"]
    assert response == '{"概要": "該当なし"}'
    assert (field, value) == ("概要", "該当なし")


@pytest.mark.parametrize(
    "reply",
    [
        "本文が含まれていません。抽出対象の文書を貼り付けてください。",
        'I can\'t see any Text in your message — the "## Text:" section is empty.',
    ],
)
def test_extract_field_without_text_sets_none_marker_for_non_json_reply(monkeypatch, caplog, reply):
    """Text が空の項目で、LLM が JSON ではなく本文を求める文章で応答した場合は、値を空欄にせず「該当なし」にし、
    応答は受け取ったまま返すこと。"""
    fake_llm = FakeLLM()
    monkeypatch.setattr(fake_llm, "_extract", lambda prompt, target: reply)
    monkeypatch.setattr(litellm, "completion", fake_llm)
    monkeypatch.setattr(bedrock_extractor._thread_state, "last_usage", None, raising=False)
    extractor = BedrockExtractor(model_name=HAIKU, tracker=TokenUsageTracker())

    with caplog.at_level(logging.INFO, logger=LOGGER):
        field, value, _, response, _ = make_processor(extractor).extract_field("概要", "調査の概要", "")

    assert response == reply
    assert (field, value) == ("概要", "該当なし")
    assert NO_TEXT_LOG in caplog.text
