"""llm.LLMProcessor.convert_to_vocab（統制語彙への変換）の単体テスト。

LLM はテスト用の偽物か、litellm.completion を FakeLLM に差し替えた _BedrockModel を使う。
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
from metadata_support.extract.bedrock_extractor import TokenUsageTracker, _BedrockModel, _BedrockResponse

LOGGER = llm_module.__name__
USAGE = {"input_tokens": 50, "output_tokens": 3, "model_id": "fake", "purpose": "vocab_convert"}
VOCAB = ["個別面接法", "郵送調査", "Web調査"]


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


def make_processor(vocab_model) -> LLMProcessor:
    processor = LLMProcessor(chunk_model=None, vocab_model=vocab_model, verbatim_fields=[])
    processor.start_time = time.time()
    return processor


def test_convert_to_vocab_builds_prompt_with_vocab_list():
    """項目名・統制語彙のリスト（1 行に 1 語）・テキストを含むプロンプトを、語彙変換用のモデルに用途 vocab_convert で送ること。"""
    model = FakeModel("個別面接法")
    make_processor(model).convert_to_vocab("調査方法", "調査員が対象者を訪問して面接した。", VOCAB)

    call = model.calls[0]
    assert call["purpose"] == "vocab_convert"
    assert call["cache_prefix"] is None
    assert call["text"] == (
        "以下のテキストは「調査方法」に関する記述です。\n"
        "下記の統制語彙リストの中から、テキストの内容に最も近いものを選んでください。\n"
        "複数該当する場合は「;」（セミコロン）区切りで列挙してください。\n"
        "統制語彙のみを回答し、前置きや説明文は不要です。\n\n"
        "## Rules\n"
        "必ず統制語彙のリストの中にある語彙をなにも変えずに選んでください。\n\n"
        "## 統制語彙リスト\n- 個別面接法\n- 郵送調査\n- Web調査\n\n"
        "## テキスト\n調査員が対象者を訪問して面接した。"
    )


def test_convert_to_vocab_adds_rules_for_data_type():
    """「データタイプ」では、調査本体のデータタイプを 1 つ選ぶための追加のルールを含めること。"""
    model = FakeModel("量的調査")
    make_processor(model).convert_to_vocab("データタイプ", "数値データ。", ["量的調査", "質的調査"])
    text = model.calls[0]["text"]
    assert (
        "必ず統制語彙のリストの中にある語彙をなにも変えずに選んでください。\n"
        "最も近いデータタイプを1つ選択してください。\n"
        "調査・データセット本体のデータタイプを選んでください。"
        "比較や参照のために言及されているデータは除いてください。\n\n## 統制語彙リスト"
    ) in text


def test_convert_to_vocab_without_extra_rules_for_other_fields():
    """「データタイプ」以外の項目では、追加のルールを含めないこと。"""
    model = FakeModel("郵送調査")
    make_processor(model).convert_to_vocab("調査方法", "郵送した。", VOCAB)
    assert "データタイプ" not in model.calls[0]["text"]


def test_convert_to_vocab_returns_stripped_response(caplog):
    """応答の前後の空白を除いた値を変換結果として、プロンプト・応答・使用量とともに返し、完了をログに記録すること。"""
    model = FakeModel("  郵送調査;Web調査\n")
    processor = make_processor(model)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        result = processor.convert_to_vocab("調査方法", "郵送とWebで回収した。", VOCAB)
    assert result == {
        "converted": "郵送調査;Web調査",
        "prompt": model.calls[0]["text"],
        "response": "郵送調査;Web調査",
        "usage": USAGE,
    }
    assert "VOCAB_CONVERT_START | field=調査方法 | text_len=12 | vocab_count=3" in caplog.text
    assert "VOCAB_CONVERT_DONE | field=調査方法 | converted=郵送調査;Web調査" in caplog.text
    assert "ELAPSED | VOCAB_CONVERT | field=調査方法" in caplog.text


def test_convert_to_vocab_with_empty_vocab_list():
    """統制語彙のリストが空でも、例外にならずにプロンプトを送り、応答を返すこと。"""
    model = FakeModel("該当なし")
    result = make_processor(model).convert_to_vocab("調査方法", "本文。", [])
    assert "## 統制語彙リスト\n\n\n## テキスト" in model.calls[0]["text"]
    assert result["converted"] == "該当なし"


def test_convert_to_vocab_retries_after_error(sleeps, caplog):
    """呼び出しに失敗した場合は、5 秒・10 秒と待ち時間を倍にして再試行し、成功した結果を返すこと。"""
    model = FakeModel(RuntimeError("throttled"), TimeoutError("timeout"), "個別面接法")
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        result = make_processor(model).convert_to_vocab("調査方法", "面接した。", VOCAB)
    assert result["converted"] == "個別面接法"
    assert len(model.calls) == 3
    assert sleeps == [5, 10]
    assert "VOCAB_CONVERT_RETRY | field=調査方法 | attempt=1/3 | delay=5s | error=throttled" in caplog.text
    assert "VOCAB_CONVERT_RETRY | field=調査方法 | attempt=2/3 | delay=10s | error=timeout" in caplog.text


def test_convert_to_vocab_gives_up_after_three_failures(sleeps, caplog):
    """3 回続けて失敗した場合は、変換結果を None、応答を空、使用量を 0 にして返し、エラーを記録すること（例外は送出しない）。"""
    model = FakeModel(RuntimeError("e1"), RuntimeError("e2"), RuntimeError("e3"))
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        result = make_processor(model).convert_to_vocab("調査方法", "面接した。", VOCAB)
    assert result == {
        "converted": None,
        "prompt": model.calls[0]["text"],
        "response": "",
        "usage": _empty_usage("vocab_convert"),
    }
    assert sleeps == [5, 10]
    assert "VOCAB_CONVERT_ERROR | field=調査方法 | error=e3" in caplog.text


@pytest.mark.parametrize(("field", "expected"), [("調査方法", "個別面接法"), ("データタイプ", "量的調査")])
def test_convert_to_vocab_with_bedrock_model_and_fake_llm(monkeypatch, field, expected):
    """_BedrockModel 経由（litellm.completion は FakeLLM）で、FakeLLM が統制語彙変換の呼び出しと判定して返した値を変換結果にすること。"""
    fake_llm = FakeLLM()
    monkeypatch.setattr(litellm, "completion", fake_llm)
    monkeypatch.setattr(bedrock_extractor._thread_state, "last_usage", None, raising=False)
    tracker = TokenUsageTracker()
    model = _BedrockModel("bedrock/global.anthropic.claude-sonnet-5-5", tracker=tracker)

    vocab = ["量的調査", "質的調査"] if field == "データタイプ" else VOCAB
    result = make_processor(model).convert_to_vocab(field, "本文。", vocab)

    assert result["converted"] == expected  # 調査方法は FakeLLM の既定値、それ以外は語彙リストの先頭
    assert [c["kind"] for c in fake_llm.calls] == ["vocab_convert"]
    assert result["usage"]["purpose"] == "vocab_convert"
    assert tracker.snapshot()[("bedrock/global.anthropic.claude-sonnet-5-5", "vocab_convert")]["calls"] == 1
