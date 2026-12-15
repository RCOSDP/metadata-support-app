"""llm.LLMProcessor の調査名の抽出（extract_survey_name）と外部レコードの再ランキング（rerank_external_records）の単体テスト。

LLM はテスト用の偽物か、litellm.completion を FakeLLM に差し替えた _BedrockModel を使う。
再試行の待ち時間（time.sleep）は差し替えて、実際には待たない。
"""
import json
import logging
import time
from types import SimpleNamespace

import litellm
import pytest
from conftest import FakeLLM

from metadata_support.app.custom import llm as llm_module
from metadata_support.app.custom.llm import LLMProcessor, _empty_usage, _strip_enclosing_quotes
from metadata_support.extract import bedrock_extractor
from metadata_support.extract.bedrock_extractor import TokenUsageTracker, _BedrockModel, _BedrockResponse

LOGGER = llm_module.__name__
USAGE = {"input_tokens": 30, "output_tokens": 5, "model_id": "fake", "purpose": "x"}
HAIKU = "bedrock/jp.anthropic.claude-haiku-5-5"


class FakeModel:
    """prompt の呼び出しを記録し、responses を順に返す（例外のインスタンスなら送出する）。"""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def prompt(self, text, system=None, purpose=None, cache_prefix=None):
        self.calls.append({"text": text, "purpose": purpose})
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return _BedrockResponse(response, usage=dict(USAGE, call=len(self.calls)))


@pytest.fixture
def sleeps(monkeypatch):
    """llm モジュールの time.sleep を差し替え、待ち時間（秒）を記録する。"""
    recorded: list[float] = []
    monkeypatch.setattr(llm_module, "time", SimpleNamespace(sleep=recorded.append, time=time.time))
    return recorded


def make_processor(model=None) -> LLMProcessor:
    return LLMProcessor(chunk_model=model, vocab_model=None, verbatim_fields=[])


@pytest.fixture
def bedrock_model(monkeypatch):
    """litellm.completion を FakeLLM に差し替えた _BedrockModel と FakeLLM を返す。"""
    fake_llm = FakeLLM()
    monkeypatch.setattr(litellm, "completion", fake_llm)
    monkeypatch.setattr(bedrock_extractor._thread_state, "last_usage", None, raising=False)
    tracker = TokenUsageTracker()
    return _BedrockModel(HAIKU, tracker=tracker), fake_llm, tracker


# ── extract_survey_name：機械的な抽出 ──────────────────────
def test_extract_survey_name_mechanical(caplog):
    """テキストに「調査名：…」の記述があれば、LLM を呼ばずに、その値を記述の順に重複なく返すこと。"""
    model = FakeModel()
    text = (
        "調査名：「社会意識調査2020」。\n"
        "調査名 全国生活調査、\n"
        "調査名『社会意識調査2020』\n"
        "第2回の調査名:地域比較調査"
    )
    with caplog.at_level(logging.INFO, logger=LOGGER):
        result = make_processor(model).extract_survey_name(text, "a.pdf")
    assert model.calls == []
    assert result == {
        "names": ["社会意識調査2020", "全国生活調査", "地域比較調査"],
        "method": "mechanical",
        "input": text,
        "prompt": "",
        "response": "",
        "usage": _empty_usage("survey_name"),
        "excluded": [],
    }
    assert "SURVEY_NAME_MECHANICAL | file=a.pdf | count=3" in caplog.text


@pytest.mark.parametrize("text", ["調査名（地域比較調査）", "調査名【地域比較調査】", "調査名(地域比較調査)"])
def test_extract_survey_name_mechanical_removes_closing_bracket(text):
    """「調査名（…）」のように括弧で囲まれた調査名は、閉じ括弧を除いた値を返すこと。"""
    result = make_processor(FakeModel()).extract_survey_name(text)
    assert result["names"] == ["地域比較調査"]


@pytest.mark.parametrize("text, expected", [
    ("調査名：地域調査（第2回）", "地域調査（第2回）"),
    ("調査名（地域調査（第2回））。", "地域調査（第2回）"),
])
def test_extract_survey_name_mechanical_keeps_paired_brackets(text, expected):
    """調査名の中で対になっている括弧は残し、対のない末尾の閉じ括弧だけを除くこと。"""
    result = make_processor(FakeModel()).extract_survey_name(text)
    assert result["names"] == [expected]


def test_extract_survey_name_requires_separator_after_label():
    """「調査名」の直後に区切りの記号・空白がない場合（「調査名称は」など）は、機械的な抽出の対象にしないこと。"""
    model = FakeModel("社会意識調査")
    result = make_processor(model).extract_survey_name("調査名称は社会意識調査である。")
    assert result["method"] == "llm"
    assert len(model.calls) == 1


def test_extract_survey_name_ignores_empty_mechanical_match():
    """「調査名：」の後が括弧や句読点だけで値が空になる場合は、機械的な抽出の結果とせず、LLM で抽出すること。"""
    model = FakeModel("社会意識調査")
    result = make_processor(model).extract_survey_name("調査名：「」\n本文。")
    assert result["method"] == "llm"
    assert result["names"] == ["社会意識調査"]


# ── extract_survey_name：LLM による抽出 ────────────────────
def test_extract_survey_name_llm_prompt_and_result(caplog):
    """機械的に抽出できない場合は、調査名を取得する指示とテキストを含むプロンプトを用途 survey_name で送り、応答の各行を調査名として返すこと。"""
    model = FakeModel("社会意識調査\n全国生活調査")
    text = "本報告書は社会意識調査の結果をまとめたものである。"
    with caplog.at_level(logging.INFO, logger=LOGGER):
        result = make_processor(model).extract_survey_name(text, "a.pdf")

    call = model.calls[0]
    assert call["purpose"] == "survey_name"
    assert call["text"].startswith("以下のテキストから調査名を取得してください。\n")
    assert "調査名が見つからない場合は、「該当なし」とだけ出力してください。" in call["text"]
    assert call["text"].endswith(f"## テキスト\n{text}\n")
    assert result == {
        "names": ["社会意識調査", "全国生活調査"],
        "method": "llm",
        "input": text,
        "prompt": call["text"],
        "response": "社会意識調査\n全国生活調査",
        "usage": dict(USAGE, call=1),
        "excluded": [],
    }
    assert "SURVEY_NAME_EXTRACT_START | file=a.pdf" in caplog.text
    assert "SURVEY_NAME_EXTRACT_DONE | file=a.pdf | count=2 | names=社会意識調査; 全国生活調査" in caplog.text


def test_extract_survey_name_cleans_llm_response_lines():
    """応答の見出し・空行・「該当なし」・空の括弧を飛ばし、箇条書きの記号と括弧・引用符を除き、重複を除いて返すこと。"""
    response = "\n".join([
        "# 調査名",
        "",
        "- 「社会意識調査」",
        "* 『全国生活調査』",
        "  \"地域比較調査\"  ",
        "該当なし",
        "「」",
        "社会意識調査",
    ])
    result = make_processor(FakeModel(response)).extract_survey_name("本文。")
    assert result["names"] == ["社会意識調査", "全国生活調査", "地域比較調査"]


@pytest.mark.parametrize("name, expected", [
    ("「「はたらく」意識に関するアンケート，2003」", "「はたらく」意識に関するアンケート，2003"),
    ("「はたらく」意識に関するアンケート，2003", "「はたらく」意識に関するアンケート，2003"),
    ("「社会意識調査」", "社会意識調査"),
    ("「社会意識調査」と「全国生活調査」", "「社会意識調査」と「全国生活調査」"),
    ("「」", ""),
    ("「「社会意識調査」」", "「社会意識調査」"),
    ("『「社会意識調査」』", "「社会意識調査」"),
    ("　「 社会意識調査 」 ", "社会意識調査"),
    ('"社会意識調査"', "社会意識調査"),
    ("'社会意識調査'", "社会意識調査"),
    ("\"社会意識調査'", "\"社会意識調査'"),
    ("「社会意識調査", "「社会意識調査"),
    ("社会意識調査」", "社会意識調査」"),
    ('"', '"'),
    ("", ""),
])
def test_strip_enclosing_quotes(name, expected):
    """前後の空白を除き、名前全体を囲む括弧（対応する「」『』）か同じ引用符の組があれば、外側の 1 組だけを除くこと。

    名前の一部の括弧、左右の違う引用符、閉じ括弧のない括弧は残す。
    """
    assert _strip_enclosing_quotes(name) == expected


def test_extract_survey_name_keeps_brackets_that_are_part_of_name():
    """応答の行の両端の括弧は、名前全体を囲む場合だけ除き、名前の一部の括弧は残すこと。"""
    response = "\n".join([
        "「はたらく」意識に関するアンケート，2003",
        "- 「「はたらく」意識に関するアンケート，2003」",
        "「社会意識調査」と「全国生活調査」",
    ])
    result = make_processor(FakeModel(response)).extract_survey_name("本文。")
    assert result["names"] == ["「はたらく」意識に関するアンケート，2003", "「社会意識調査」と「全国生活調査」"]
    assert result["excluded"] == []


# 調査名のほかに文（行末が「。」）を含む応答
JLPS = "働き方とライフスタイルの変化に関する全国調査2007"
SENTENCE_RESPONSES = [
    (f"JLPS-2007 の調査名は「{JLPS}」です。\n\n{JLPS}", [JLPS], 1),
    (
        "JLPS-2007 に関する論文の見出しには「東京大学社会科学研究所 パネル調査プロジェクト」とあり、"
        f"本文中の正式な調査名は「{JLPS}」です。\n\n{JLPS}",
        ["東京大学社会科学研究所 パネル調査プロジェクト", JLPS],
        2,
    ),
    (f"JLPS-2007 に関する調査名を抽出します。\n{JLPS}\nJLPS-2007", [JLPS, "JLPS-2007"], 0),
]


@pytest.mark.parametrize("response, names, extracted", SENTENCE_RESPONSES)
def test_extract_survey_name_does_not_use_sentence_as_name(caplog, response, names, extracted):
    """行末が「。」の行は文とみなし、文の中の「」で囲まれた部分だけを調査名の候補にして、文は excluded に入れること。

    INFO のログには文の件数と文から取り出した調査名の件数だけを出し、文は DEBUG のログにだけ出す。
    """
    sentence = response.splitlines()[0]
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        result = make_processor(FakeModel(response)).extract_survey_name("本文。", "a.pdf")
    assert result["method"] == "llm"
    assert result["names"] == names
    assert result["excluded"] == [sentence]
    info = [r.getMessage() for r in caplog.records if r.levelno >= logging.INFO]
    assert f"SURVEY_NAME_SENTENCE | file=a.pdf | sentences=1 | extracted={extracted}" in info
    assert not any(sentence in m for m in info)
    debug = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert debug == [f"SURVEY_NAME_SENTENCE_TEXT | file=a.pdf | sentences={sentence}"]


@pytest.mark.parametrize("response, expected", [
    ("調査名は「「はたらく」意識に関するアンケート，2003」です。", ["「はたらく」意識に関するアンケート，2003"]),
    ("調査名は「『社会意識調査』」です。", ["社会意識調査"]),
    ("「調査名は「社会意識調査」と「全国生活調査です。", ["社会意識調査"]),
    ("調査名は「」でも「該当なし」でもなく『社会意識調査』です。", ["社会意識調査"]),
])
def test_extract_survey_name_takes_bracketed_parts_of_sentence(response, expected):
    """文の中の最も外側の「」『』の中身から両端の括弧・引用符を除いて調査名にすること。

    対応する閉じ括弧のない開き括弧は読み飛ばし、空の括弧と「該当なし」は調査名にしない。
    """
    result = make_processor(FakeModel(response)).extract_survey_name("本文。")
    assert result["method"] == "llm"
    assert result["names"] == expected
    assert result["excluded"] == [response]


def test_extract_survey_name_uses_sentence_when_no_name_is_found(sleeps, caplog):
    """文の行しかなく、文から調査名を取り出せず、「該当なし」とも答えていない場合は、文をそのまま調査名にし、excluded を空にすること。"""
    sentence = "JLPS-2007 に関する調査名を抽出します。"
    model = FakeModel(f"{sentence}\n- {sentence}")
    with caplog.at_level(logging.INFO, logger=LOGGER):
        result = make_processor(model).extract_survey_name("本文。", "a.pdf")
    assert result["method"] == "llm"
    assert result["names"] == [sentence]
    assert result["excluded"] == []
    assert len(model.calls) == 1
    assert sleeps == []
    assert "SURVEY_NAME_SENTENCE | file=a.pdf | sentences=1 | extracted=0" in caplog.text


def test_extract_survey_name_not_found_with_sentence(sleeps, caplog):
    """「該当なし」と文だけを返した場合は、調査名なし（method は not_found）とし、文を excluded に入れること。"""
    sentence = "テキストには調査名にあたる記述が見当たりません。"
    model = FakeModel(f"{sentence}\n該当なし")
    with caplog.at_level(logging.INFO, logger=LOGGER):
        result = make_processor(model).extract_survey_name("本文。", "a.pdf")
    assert result["method"] == "not_found"
    assert result["names"] == []
    assert result["excluded"] == [sentence]
    assert sleeps == []
    assert "SURVEY_NAME_SENTENCE | file=a.pdf | sentences=1 | extracted=0" in caplog.text
    assert "SURVEY_NAME_NOT_FOUND | file=a.pdf" in caplog.text


@pytest.mark.parametrize("response", ["該当なし", "# 調査名\n\n- 「該当なし」", "該当なし。"])
def test_extract_survey_name_returns_no_name_when_llm_answers_none(sleeps, caplog, response):
    """LLM が指示どおり「該当なし」と答えた場合は、再試行せず（待たず）、調査名なし（method は not_found）として返すこと。

    末尾に「。」を付けた「該当なし。」も同じに扱い、文とはみなさない。
    """
    model = FakeModel(response)
    text = "本報告書は全国の成人を対象とする。"
    with caplog.at_level(logging.INFO, logger=LOGGER):
        result = make_processor(model).extract_survey_name(text, "a.pdf")
    assert result == {
        "names": [],
        "method": "not_found",
        "input": text,
        "prompt": model.calls[0]["text"],
        "response": response,
        "usage": dict(USAGE, call=1),
        "excluded": [],
    }
    assert len(model.calls) == 1
    assert sleeps == []
    assert "SURVEY_NAME_NOT_FOUND | file=a.pdf" in caplog.text
    assert "SURVEY_NAME_EXTRACT_RETRY" not in caplog.text
    assert "SURVEY_NAME_SENTENCE" not in caplog.text


def test_extract_survey_name_retries_when_no_name(sleeps, caplog):
    """応答に調査名も「該当なし」もない（見出しだけなど）場合や呼び出しに失敗した場合は、5 秒・10 秒待って再試行すること。"""
    model = FakeModel("# 調査名", RuntimeError("throttled"), "社会意識調査")
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        result = make_processor(model).extract_survey_name("本文。", "a.pdf")
    assert result["names"] == ["社会意識調査"]
    assert result["method"] == "llm"
    assert sleeps == [5, 10]
    assert "SURVEY_NAME_EXTRACT_RETRY | file=a.pdf | attempt=1/3 | delay=5s | error=empty survey name" in caplog.text
    assert "SURVEY_NAME_EXTRACT_RETRY | file=a.pdf | attempt=2/3 | delay=10s | error=throttled" in caplog.text


def test_extract_survey_name_falls_back_to_text(sleeps, caplog):
    """3 回とも調査名を得られなかった場合は、テキストの先頭 200 文字を調査名とし、最後の応答と使用量を返すこと。"""
    model = FakeModel(RuntimeError("e1"), "# 見出しのみ", "- 「」")
    text = "  " + "あ" * 250
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        result = make_processor(model).extract_survey_name(text, "a.pdf")
    assert result["names"] == ["あ" * 200]
    assert result["method"] == "fallback"
    assert result["input"] == text
    assert result["prompt"] == model.calls[0]["text"]
    assert result["response"] == "- 「」"
    assert result["usage"] == dict(USAGE, call=3)
    assert result["excluded"] == []
    assert sleeps == [5, 10]
    assert "SURVEY_NAME_EXTRACT_ERROR | file=a.pdf | error=empty survey name" in caplog.text


def test_extract_survey_name_fallback_when_all_calls_fail(sleeps):
    """3 回とも呼び出しに失敗した場合は、応答を空、使用量を 0 にして、テキストを調査名として返すこと。"""
    model = FakeModel(RuntimeError("e1"), RuntimeError("e2"), RuntimeError("e3"))
    result = make_processor(model).extract_survey_name("社会意識調査の報告書")
    assert result["names"] == ["社会意識調査の報告書"]
    assert result["method"] == "fallback"
    assert result["response"] == ""
    assert result["usage"] == _empty_usage("survey_name")


def test_extract_survey_name_with_bedrock_model_and_fake_llm(bedrock_model):
    """_BedrockModel 経由（litellm.completion は FakeLLM）で、FakeLLM が調査名の抽出と判定して返した調査名を返すこと。"""
    model, fake_llm, tracker = bedrock_model
    result = make_processor(model).extract_survey_name("本報告書は全国の成人を対象とする。")
    assert result["names"] == ["社会意識調査"]
    assert [c["kind"] for c in fake_llm.calls] == ["survey_name"]
    assert tracker.snapshot()[(HAIKU, "survey_name")]["calls"] == 1


# ── rerank_external_records ───────────────────────────────
CANDIDATES = [
    {"source": "JDCAT", "id": "j1", "title": "社会意識調査2020"},
    {"source": "RUDA", "id": "r1", "title": "社会意識調査2015"},
    {"id": "x1"},  # source・title がない
]


def selections(*items) -> str:
    return json.dumps({"selections": list(items)}, ensure_ascii=False)


def test_rerank_external_records_without_candidates():
    """候補がない場合は、LLM を呼ばずに、選出なし・使用量 0 の結果を返すこと。"""
    model = FakeModel()
    result = make_processor(model).rerank_external_records(["社会意識調査"], [])
    assert model.calls == []
    assert result == {"selections": [], "prompt": "", "response": "", "usage": _empty_usage("rerank_external")}


def test_rerank_external_records_prompt(caplog):
    """調査名候補（空は除く）と、番号・取得元・タイトル付きの候補一覧、選ぶ件数を含むプロンプトを用途 rerank_external で送ること。"""
    model = FakeModel(selections())
    with caplog.at_level(logging.INFO, logger=LOGGER):
        make_processor(model).rerank_external_records(["社会意識調査", "", "全国調査"], CANDIDATES, top_n=2)
    call = model.calls[0]
    assert call["purpose"] == "rerank_external"
    assert "## 調査名候補\n- 社会意識調査\n- 全国調査\n\n" in call["text"]
    assert (
        "## 候補レコード一覧\n[0] (source=JDCAT) 社会意識調査2020\n"
        "[1] (source=RUDA) 社会意識調査2015\n[2] (source=?) \n\n"
    ) in call["text"]
    assert "最も対応する可能性が高いレコードを 2 件まで選んでください。" in call["text"]
    assert '{"selections": [{"idx": 候補番号, "reason": "選んだ理由の短い説明"}, ...]}' in call["text"]
    assert "RERANK_EXTERNAL_START | candidates=3 | top_n=2" in caplog.text


def test_rerank_external_records_returns_selections(caplog):
    """応答の選出を順に、候補番号と前後の空白を除いた理由で返し、プロンプト・応答・使用量も返すこと。"""
    response = selections({"idx": 1, "reason": " 年が近い "}, {"idx": 0, "reason": "名称が一致"})
    model = FakeModel(response)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        result = make_processor(model).rerank_external_records(["社会意識調査"], CANDIDATES)
    assert result == {
        "selections": [{"idx": 1, "reason": "年が近い"}, {"idx": 0, "reason": "名称が一致"}],
        "prompt": model.calls[0]["text"],
        "response": response,
        "usage": dict(USAGE, call=1),
    }
    assert "RERANK_EXTERNAL_DONE | selected=2" in caplog.text


def test_rerank_external_records_skips_invalid_selections():
    """オブジェクトでない要素・数値にできない番号・範囲外の番号・重複した番号を除き、文字列の番号は数値にすること（境界値）。"""
    response = json.dumps([
        "0",
        {"idx": None},
        {"idx": "abc"},
        {"idx": -1},
        {"idx": 3},
        {"idx": "2", "reason": 123},
        {"idx": 2, "reason": "重複"},
        {"idx": 0},
    ])
    result = make_processor(FakeModel(response)).rerank_external_records(["調査"], CANDIDATES)
    assert result["selections"] == [{"idx": 2, "reason": "123"}, {"idx": 0, "reason": ""}]


def test_rerank_external_records_limits_to_top_n():
    """選出が top_n 件に達したら、残りの選出は返さないこと（境界値）。"""
    response = selections({"idx": 2}, {"idx": 1}, {"idx": 0})
    result = make_processor(FakeModel(response)).rerank_external_records(["調査"], CANDIDATES, top_n=2)
    assert [s["idx"] for s in result["selections"]] == [2, 1]


@pytest.mark.parametrize("response", ['{"selections": "なし"}', '{"result": []}', "123"])
def test_rerank_external_records_without_selection_list(response):
    """応答に選出のリストがない場合は、選出なしとし、応答と使用量はそのまま返すこと。"""
    result = make_processor(FakeModel(response)).rerank_external_records(["調査"], CANDIDATES)
    assert result["selections"] == []
    assert result["response"] == response
    assert result["usage"] == dict(USAGE, call=1)


def test_rerank_external_records_call_error(caplog):
    """LLM の呼び出しに失敗した場合は、再試行せずに、選出なし・応答は空・使用量 0 で返し、エラーを記録すること。"""
    model = FakeModel(RuntimeError("throttled"))
    with caplog.at_level(logging.ERROR, logger=LOGGER):
        result = make_processor(model).rerank_external_records(["調査"], CANDIDATES)
    assert len(model.calls) == 1
    assert result == {
        "selections": [], "prompt": model.calls[0]["text"], "response": "",
        "usage": _empty_usage("rerank_external"),
    }
    assert "RERANK_EXTERNAL_ERROR | error=throttled" in caplog.text


def test_rerank_external_records_parse_error(caplog):
    """応答を JSON として解析できない場合は、選出なしとし、応答と使用量を返して、エラーを記録すること。"""
    model = FakeModel("該当するレコードはありません")
    with caplog.at_level(logging.ERROR, logger=LOGGER):
        result = make_processor(model).rerank_external_records(["調査"], CANDIDATES)
    assert result["selections"] == []
    assert result["response"] == "該当するレコードはありません"
    assert result["usage"] == dict(USAGE, call=1)
    assert "RERANK_EXTERNAL_PARSE_ERROR" in caplog.text
    assert "resp=該当するレコードはありません" in caplog.text


def test_rerank_external_records_with_bedrock_model_and_fake_llm(bedrock_model):
    """_BedrockModel 経由（litellm.completion は FakeLLM）で、FakeLLM が再ランキングと判定して返した選出を返すこと。"""
    model, fake_llm, tracker = bedrock_model
    result = make_processor(model).rerank_external_records(["社会意識調査"], CANDIDATES, top_n=1)
    assert result["selections"] == [{"idx": 0, "reason": "調査名が一致するため"}]
    assert [c["kind"] for c in fake_llm.calls] == ["rerank_external"]
    assert tracker.snapshot()[(HAIKU, "rerank_external")]["calls"] == 1
