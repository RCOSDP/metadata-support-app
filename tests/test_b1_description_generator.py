"""項目の説明文の日本語化（ddi_schema/description_generator.py）の単体テスト。

LLM の呼び出し（litellm.completion）は差し替え、プロンプトの組み立て・応答の解析・ログの出力を確かめる。
"""
import json
import logging
import re
from types import SimpleNamespace

import litellm
import pytest

from metadata_support.ddi_schema import description_generator as dg

LOGGER = "metadata_support.ddi_schema.description_generator"

EN_DATA = {
    "タイトル": {"no": 1, "leaf": "titl", "en_title": "Title", "en_description": "Full title."},
    "概要": {"no": 15, "leaf": "abstract"},
}


class FakeCompletion:
    """litellm.completion の代わり。呼び出しの引数を記録し、決まった応答を返す。"""

    def __init__(self, content: str, usage=SimpleNamespace(prompt_tokens=120, completion_tokens=30)):
        self.content = content
        self.usage = usage
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            usage=self.usage,
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))],
        )


@pytest.fixture
def fake_llm(monkeypatch):
    def _install(content: str, **kwargs) -> FakeCompletion:
        fake = FakeCompletion(content, **kwargs)
        monkeypatch.setattr(litellm, "completion", fake)
        return fake
    return _install


# --- generate_japanese_descriptions --------------------------------------------------


def test_generate_adds_ja_description_without_mutating_input(fake_llm, tmp_path):
    """LLM の応答の日本語の説明を ja_description として各項目に付け、入力の辞書は変更しないこと。"""
    fake_llm(json.dumps({"タイトル": "調査の名称である。", "概要": "調査の概要である。"}, ensure_ascii=False))
    original = json.loads(json.dumps(EN_DATA))

    result = dg.generate_japanese_descriptions(EN_DATA, log_path=tmp_path / "log.txt")

    assert result == {
        "タイトル": {**EN_DATA["タイトル"], "ja_description": "調査の名称である。"},
        "概要": {**EN_DATA["概要"], "ja_description": "調査の概要である。"},
    }
    assert EN_DATA == original


def test_generate_builds_prompt_and_call_arguments(fake_llm):
    """プロンプトに項目名・要素名・英語のタイトルと説明（ないものは空文字）を JSON で入れ、temperature は渡さないこと。"""
    fake = fake_llm("{}")

    dg.generate_japanese_descriptions(EN_DATA, model="bedrock/test-model", aws_region="us-west-2",
                                      max_tokens=123, log_path=None)

    (call,) = fake.calls
    assert call["model"] == "bedrock/test-model"
    assert call["aws_region_name"] == "us-west-2"
    assert call["max_tokens"] == 123
    assert "temperature" not in call
    prompt = call["messages"][0]["content"]
    assert call["messages"][0]["role"] == "user"
    payload = json.loads(prompt.split("## 入力データ\n", 1)[1])
    assert payload == [
        {"name": "タイトル", "leaf": "titl", "en_title": "Title", "en_description": "Full title."},
        {"name": "概要", "leaf": "abstract", "en_title": "", "en_description": ""},
    ]
    # テンプレートの {{ }} は、中括弧 1 つとして出力される
    assert '{\n  "タイトル": "...",' in prompt


def test_generate_uses_default_model_and_region(fake_llm):
    """モデル・リージョンを指定しなければ、既定の Haiku（jp.）と東京リージョンを使うこと。"""
    fake = fake_llm("{}")

    dg.generate_japanese_descriptions(EN_DATA, log_path=None)

    assert fake.calls[0]["model"] == dg.DEFAULT_MODEL == "bedrock/jp.anthropic.claude-haiku-5-5"
    assert fake.calls[0]["aws_region_name"] == dg.DEFAULT_REGION == "ap-northeast-1"
    assert fake.calls[0]["max_tokens"] == 16000


def test_generate_warns_and_fills_empty_for_missing_items(fake_llm, caplog):
    """応答に含まれない項目は ja_description を空文字にし、欠けた項目を警告に記録すること。"""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    fake_llm('```json\n{"タイトル": "調査の名称である。"}\n```')

    result = dg.generate_japanese_descriptions(EN_DATA, log_path=None)

    assert result["タイトル"]["ja_description"] == "調査の名称である。"
    assert result["概要"]["ja_description"] == ""
    assert "LLM response missing 1 items: ['概要']" in caplog.text


def test_generate_writes_log_file(fake_llm, tmp_path):
    """log_path を指定すると、プロンプト・応答・トークン数をテキストファイルに出力すること。"""
    content = '{"タイトル": "調査の名称である。", "概要": "調査の概要である。"}'
    fake_llm(content)
    log_path = tmp_path / "logs" / "llm_log.txt"

    dg.generate_japanese_descriptions(EN_DATA, model="bedrock/test-model", log_path=log_path)

    text = log_path.read_text(encoding="utf-8")
    assert "項目数: 2 トークン数: 入力=120 / 出力=30" in text
    assert "モデル: bedrock/test-model" in text
    assert "【ユーザープロンプト】" in text and "## 入力データ" in text
    assert f"【LLM生レスポンス】\n{content}\n" in text
    assert re.search(r"日時: \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", text)


def test_generate_without_log_path_writes_nothing(fake_llm, tmp_path, monkeypatch):
    """log_path=None の場合は、ログのファイルを出力しないこと。"""
    fake_llm("{}")
    monkeypatch.setattr(dg, "_write_log_file", lambda *a, **k: pytest.fail("ログは出力しないはず"))

    assert dg.generate_japanese_descriptions(EN_DATA, log_path=None)["概要"]["ja_description"] == ""
    assert list(tmp_path.iterdir()) == []


def test_generate_continues_when_log_write_fails(fake_llm, tmp_path, caplog):
    """ログのファイルを出力できなくても警告を記録するだけで、生成結果は返すこと。"""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    fake_llm('{"タイトル": "調査の名称である。"}')
    blocker = tmp_path / "file"
    blocker.write_text("", encoding="utf-8")

    result = dg.generate_japanese_descriptions(EN_DATA, log_path=blocker / "log.txt")

    assert result["タイトル"]["ja_description"] == "調査の名称である。"
    assert "description_generator log 出力失敗" in caplog.text


def test_generate_raises_when_response_has_no_json(fake_llm, tmp_path):
    """応答に JSON のオブジェクトがない場合は ValueError を送出すること（ログは出力済みであること）。"""
    fake_llm("説明文を生成できませんでした。")
    log_path = tmp_path / "log.txt"

    with pytest.raises(ValueError, match="JSON object not found in LLM response"):
        dg.generate_japanese_descriptions(EN_DATA, log_path=log_path)
    assert "説明文を生成できませんでした。" in log_path.read_text(encoding="utf-8")


# --- _write_log_file -----------------------------------------------------------------


def test_write_log_file_without_usage_records_zero_tokens(tmp_path):
    """応答に使用量（usage）がない場合は、トークン数を 0 として出力すること。"""
    log_path = tmp_path / "log.txt"

    dg._write_log_file(log_path, "m", SimpleNamespace(), "prompt", "response", 3)

    assert "項目数: 3 トークン数: 入力=0 / 出力=0" in log_path.read_text(encoding="utf-8")


# --- _parse_json_block ---------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        '```json\n{"a": "1"}\n```',
        '```\n{"a": "1"}\n```',
        '以下が結果です。\n{"a": "1"}\n以上です。',
        '{"a": "1"}',
    ],
    ids=["json_fence", "plain_fence", "surrounding_text", "bare"],
)
def test_parse_json_block_extracts_object(text):
    """コードフェンスの有無・前後の文章によらず、JSON のオブジェクトを取り出して解析すること。"""
    assert dg._parse_json_block(text) == {"a": "1"}


@pytest.mark.parametrize("text", ["JSON なし", '"a": "1"}', '{"a": "1"'], ids=["none", "no_open", "no_close"])
def test_parse_json_block_raises_without_braces(text):
    """開き括弧・閉じ括弧のどちらかがなければ ValueError を送出すること。"""
    with pytest.raises(ValueError, match="JSON object not found"):
        dg._parse_json_block(text)
