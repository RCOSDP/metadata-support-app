"""extract/basic_extractor.py（項目抽出のプロンプト作成と応答の解析）の単体テスト。

LLM の呼び出しは、prompt() を持つ偽のモデル（_FakeModel）に差し替える。
"""
import json
import logging
import re

import pytest
import yaml

from metadata_support.extract.basic_extractor import BasicExtractor
from metadata_support.extract.extractor import AnnotatedObject


class _FakeResponse:
    def __init__(self, content: str):
        self._content = content

    def text(self) -> str:
        return self._content


class _FakeModel:
    """prompt() に渡されたプロンプトを記録し、決まった応答を返す。"""

    def __init__(self, content: str):
        self.content = content
        self.prompts: list[str] = []

    def prompt(self, text: str) -> _FakeResponse:
        self.prompts.append(text)
        return _FakeResponse(self.content)


def _extractor(content: str = '{"概要": "架空の生成値"}', **kwargs) -> tuple[BasicExtractor, _FakeModel]:
    ex = BasicExtractor(**kwargs)
    model = _FakeModel(content)
    ex._model = model
    return ex, model


# ── 実行ログ ──
def test_prompt_is_logged_only_at_debug(caplog):
    """抽出のプロンプト（文書の本文を含む）は DEBUG でだけ実行ログに出し、INFO では出さないこと。"""
    ex, _model = _extractor()
    with caplog.at_level(logging.INFO, logger="metadata_support"):
        ex.extract(text="架空の本文", target_class="概要")
        ex.extract(text="架空の本文", target_class="概要", background_text="参考例の内容")
    assert not any("Prompt:" in r.getMessage() for r in caplog.records)
    with caplog.at_level(logging.DEBUG, logger="metadata_support"):
        ex.extract(text="架空の本文", target_class="概要")
        ex.extract(text="架空の本文", target_class="概要", background_text="参考例の内容")
    prompts = [r for r in caplog.records if r.getMessage().startswith("Prompt:")]
    assert len(prompts) == 2 and all(r.levelno == logging.DEBUG and "架空の本文" in r.getMessage() for r in prompts)


# ── extract（参考例の有無による切り替え） ──
def test_extract_without_background_uses_text_only_prompt():
    """参考例がない場合は、Text のみから抽出するプロンプトで呼び出し、応答を解析した値を返すこと。"""
    ex, model = _extractor()
    ao = ex.extract(text="架空の本文", target_class="概要", target_class_desc="調査概要", rules=["規則A"])
    assert ao.object == {"概要": "架空の生成値"}
    prompt = model.prompts[0]
    assert "この中から「概要」（調査概要）に該当する情報を生成してください。" in prompt
    assert "## 参考例" not in prompt
    assert "- 規則A\n" in prompt
    assert ao.annotations == {"prompt": prompt, "response": '{"概要": "架空の生成値"}'}


def test_extract_with_background_passes_survey_name():
    """参考例がある場合は、参考例と調査名を含むプロンプトで呼び出すこと。"""
    ex, model = _extractor()
    ao = ex.extract(
        text="架空の本文", target_class="概要", background_text="参考例の内容", survey_name="架空調査2020",
    )
    assert ao.object == {"概要": "架空の生成値"}
    prompt = model.prompts[0]
    assert "参考例の中から「概要」に該当する項目の値を抽出して生成してください。" in prompt
    assert "## 調査名\n架空調査2020\n\n" in prompt
    assert "## 参考例\n参考例の内容\n\n" in prompt


# ── extract_with_background ──
def test_extract_with_background_prompt_structure():
    """項目の説明・追加のルール・調査名・参考例・出力形式・Text をこの順にプロンプトへ含め、プロンプトと応答を注釈に残すこと。"""
    ex, model = _extractor('{"タイトル": "架空調査"}')
    ao = ex.extract_with_background(
        text="本文テキスト",
        target_class="タイトル",
        target_class_desc="調査名",
        background_text="参考例テキスト",
        rules=["規則1", "規則2"],
        survey_name="架空調査",
    )
    prompt = model.prompts[0]
    assert "「タイトル」（調査名）に該当する項目の値" in prompt
    positions = [
        prompt.index("- 規則1"),
        prompt.index("- 規則2"),
        prompt.index("## 調査名\n架空調査"),
        prompt.index("## 参考例\n参考例テキスト"),
        prompt.index('## 出力形式\n{ "タイトル": "生成した値" }'),
        prompt.index("## Text:\n本文テキスト\n\n"),
    ]
    assert positions == sorted(positions)
    assert ao.object == {"タイトル": "架空調査"}
    assert ao.annotations["prompt"] == prompt
    assert ao.annotations["response"] == '{"タイトル": "架空調査"}'


def test_extract_with_background_without_optional_parts():
    """項目の説明・ルール・調査名がない場合は、それらを含めずに参考例と Text だけでプロンプトを作ること。"""
    ex, model = _extractor()
    ex.extract_with_background(text="本文", target_class="概要", background_text="参考例テキスト")
    prompt = model.prompts[0]
    assert "参考例の中から「概要」に該当する項目の値" in prompt
    assert "## 調査名" not in prompt
    assert "## 参考例\n参考例テキスト" in prompt


def test_extract_with_background_sections_start_on_new_lines():
    """追加のルール・「## 調査名」・「## 参考例」の見出しが、それぞれ行頭から始まること。"""
    ex, model = _extractor()
    ex.extract_with_background(
        text="本文", target_class="概要", background_text="参考例テキスト", rules=["規則1"], survey_name="架空調査",
    )
    lines = model.prompts[0].splitlines()
    assert "- 規則1" in lines
    assert "## 調査名" in lines
    assert "## 参考例" in lines


# ── extract_without_background ──
def test_extract_without_background_prompt_structure():
    """生成ルールの後に追加のルールを 1 行ずつ加え、出力形式と Text を続けること。"""
    ex, model = _extractor('{"回収率": "65%"}')
    ao = ex.extract_without_background(
        text="回収率は65%であった。", target_class="回収率", target_class_desc="有効回収率", rules=["数値で答える"],
    )
    prompt = model.prompts[0]
    lines = prompt.splitlines()
    assert "この中から「回収率」（有効回収率）に該当する情報を生成してください。" in lines
    assert "- 数値で答える" in lines
    assert '## 出力形式\n{ "回収率": "抽出した値" }' in prompt
    assert prompt.endswith("## Text:\n回収率は65%であった。\n\n")
    assert ao.object == {"回収率": "65%"}
    assert ao.annotations == {"prompt": prompt, "response": '{"回収率": "65%"}'}


def test_extract_without_background_without_desc_and_rules():
    """項目の説明とルールがない場合は、項目名だけを示すプロンプトにすること。"""
    ex, model = _extractor()
    ex.extract_without_background(text="", target_class="概要")
    prompt = model.prompts[0]
    assert "この中から「概要」に該当する情報を生成してください。" in prompt.splitlines()
    assert prompt.endswith("## Text:\n\n\n")


# ── Text がない場合の生成ルール ──
COMMON_RULES = (
    "## 生成ルール\n"
    "- 該当する情報が複数ある場合は「;」（セミコロン）で区切って1つの文字列として回答してください。\n"
    "- 文の途中で切れた不完全な文章ではなく、意味が通じる簡潔な表現で回答してください。\n"
    "- Textが無い場合や該当する情報がない場合は該当なしと回答してください。\n"
    "- Textがある場合は必ず生成してください。Textがあるのに該当なしと回答するのは誤りです。\n"
    "- 回答はJSON形式のみとし、前置きや説明文は含めないでください。\n"
)
NO_TEXT_RULE_WITH_BACKGROUND = (
    "- 今回はTextがありません（入力文書に「回収率」に該当する記述がありません）。"
    "参考例に「回収率」の項目があればその値を、なければ「該当なし」を、出力形式のJSONで回答してください。\n"
)
NO_TEXT_RULE_WITHOUT_BACKGROUND = (
    "- 今回はTextがありません（入力文書に「回収率」に該当する記述がありません）。"
    "「該当なし」を出力形式のJSONで回答してください。\n"
)


def _expected_prompt_with_background(text: str, no_text_rule: str = "") -> str:
    return (
        "## 指示\n"
        "以下のTextは論文または調査報告書から検索された抜粋です。\n"
        "参考例は外部リポジトリから取得した類似調査のメタデータ全項目で、各参考例には対応する調査のタイトルが付与されています。\n"
        "下記の「調査名」は今回のTextに対応する調査の名称です。調査名と最も近いタイトルを持つ参考例を優先して参照し、\n"
        "参考例の中から「回収率」（有効回収率）に該当する項目の値を抽出して生成してください。\n"
        "\n"
        + COMMON_RULES
        + "- Textに情報が無く、参考例に「回収率」の項目がある場合は必ずその値をそのまま生成してください。参考例はこの場合以外では利用しません。\n"
        "- 参考例が複数ある場合は、下記「調査名」と最も近いタイトルを持つ参考例を優先してください。\n"
        + no_text_rule
        + "- 数値で答える\n"
        "\n"
        "## 調査名\n"
        "架空調査2020\n"
        "\n"
        "## 参考例\n"
        "回収率: 70%\n"
        "\n"
        "\n"
        "## 出力形式\n"
        '{ "回収率": "生成した値" }\n'
        "\n"
        "\n"
        "## Text:\n"
        f"{text}\n"
        "\n"
    )


def _expected_prompt_without_background(text: str, no_text_rule: str = "") -> str:
    return (
        "## 指示\n"
        "以下のTextは論文または調査報告書から検索された抜粋です。\n"
        "この中から「回収率」（有効回収率）に該当する情報を生成してください。\n"
        "\n"
        + COMMON_RULES
        + no_text_rule
        + "- 数値で答える\n"
        "\n"
        "## 出力形式\n"
        '{ "回収率": "抽出した値" }\n'
        "\n"
        "\n"
        "## Text:\n"
        f"{text}\n"
        "\n"
    )


def _prompt_with_background(text: str) -> str:
    ex, model = _extractor('{"回収率": "65%"}')
    ex.extract(
        text=text, target_class="回収率", target_class_desc="有効回収率", background_text="回収率: 70%",
        rules=["数値で答える"], survey_name="架空調査2020",
    )
    return model.prompts[0]


def _prompt_without_background(text: str) -> str:
    ex, model = _extractor('{"回収率": "65%"}')
    ex.extract(text=text, target_class="回収率", target_class_desc="有効回収率", rules=["数値で答える"])
    return model.prompts[0]


@pytest.mark.parametrize("text", ["回収率は65%であった。", " 回収率は65%であった。\n"])
def test_prompts_with_text_have_no_no_text_rule(text):
    """Text がある場合は、Text がないことを示すルールを加えず、参考例の有無それぞれのプロンプトを従来どおりに作ること。"""
    assert _prompt_with_background(text) == _expected_prompt_with_background(text)
    assert _prompt_without_background(text) == _expected_prompt_without_background(text)


@pytest.mark.parametrize("text", ["", " \n　\t"])
def test_prompt_with_background_adds_no_text_rule_when_text_is_empty(text):
    """参考例がある場合、Text が空（空白だけを含む場合を含む）なら、参考例の値か「該当なし」を JSON で答えるルールを
    既存の生成ルールの後・追加のルールの前に加え、Text の欄はそのままにすること。"""
    assert _prompt_with_background(text) == _expected_prompt_with_background(text, NO_TEXT_RULE_WITH_BACKGROUND)


@pytest.mark.parametrize("text", ["", " \n　\t"])
def test_prompt_without_background_adds_no_text_rule_when_text_is_empty(text):
    """参考例がない場合、Text が空（空白だけを含む場合を含む）なら、「該当なし」を JSON で答えるルールを
    既存の生成ルールの後・追加のルールの前に加え、Text の欄はそのままにすること。"""
    assert _prompt_without_background(text) == _expected_prompt_without_background(text, NO_TEXT_RULE_WITHOUT_BACKGROUND)


# ── serialize ──
def test_serialize_string_object_as_is():
    """object が文字列の場合は、そのまま返すこと。"""
    ex, _ = _extractor()
    assert ex.serialize(AnnotatedObject(object="そのまま")) == "そのまま"


def test_serialize_json():
    """既定（json）では、日本語をエスケープせずに JSON 文字列にすること。"""
    ex, _ = _extractor()
    text = ex.serialize(AnnotatedObject(object={"タイトル": "架空調査"}))
    assert text == '{"タイトル": "架空調査"}'


def test_serialize_yaml():
    """serialization_format が yaml の場合は、キーの順序を保った YAML にすること。"""
    ex, _ = _extractor(serialization_format="yaml")
    text = ex.serialize(AnnotatedObject(object={"b": 1, "a": 2}))
    assert yaml.safe_load(text) == {"b": 1, "a": 2}
    assert text.index("b:") < text.index("a:")


# ── deserialize（JSON） ──
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"概要": "値"}', {"概要": "値"}),
        ('```json\n{"概要": "値"}\n```', {"概要": "値"}),
        ('回答は {"概要": "値"} です。', {"概要": "値"}),
        ('以下が抽出結果です。\n{\n  "概要": "値"\n}', {"概要": "値"}),
        ('以下が抽出結果です。\n```json\n{\n  "概要": "1行目\\n2行目"\n}\n```\n以上です。', {"概要": "1行目\n2行目"}),
        ("[1, 2]", [1, 2]),
    ],
)
def test_deserialize_json(text, expected):
    """JSON（コードブロックで囲まれたもの、前後に文章が付いたもの、前置きの後に複数行で続くものを含む）を解析して object にすること。"""
    ex, _ = _extractor()
    assert ex.deserialize(text).object == expected


@pytest.mark.parametrize("text", ['"文字列のみ"', "JSON ではない応答", "{壊れた JSON}"])
def test_deserialize_unparsable_returns_empty(text):
    """解析できない応答（JSON の文字列のみ、JSON がない、壊れた JSON）は、空の辞書を返すこと。"""
    ex, _ = _extractor()
    assert ex.deserialize(text).object == {}


def test_deserialize_unparsable_logs_warning(caplog):
    """JSON として解析できない応答は、警告に文字数だけを残し（応答の文は出さない）、応答の文は DEBUG のログに出すこと。"""
    ex, _ = _extractor()
    with caplog.at_level(logging.DEBUG, logger="metadata_support.extract.basic_extractor"):
        ex.deserialize("JSON ではない応答")
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    debugs = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert warnings == ["RESPONSE_PARSE_ERROR | format=json | chars=11"]
    assert "RESPONSE_PARSE_ERROR_TEXT | JSON ではない応答" in debugs


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ('"文字列のみ"', ValueError),
        ("JSON ではない応答", json.JSONDecodeError),
        ("{壊れた JSON}", json.JSONDecodeError),
    ],
)
def test_deserialize_unparsable_raises_when_configured(text, error):
    """raise_error_if_unparsable=True の場合は、解析できない応答で例外を送出すること。"""
    ex, _ = _extractor(raise_error_if_unparsable=True)
    with pytest.raises(error):
        ex.deserialize(text)


def test_deserialize_uses_yaml_when_format_is_yaml():
    """format に yaml を指定した場合は、YAML として解析すること。"""
    ex, _ = _extractor()
    assert ex.deserialize("a: 1\nb: [x, y]", format="yaml").object == {"a": 1, "b": ["x", "y"]}


def test_deserialize_uses_serialization_format_by_default():
    """format を省略した場合は、serialization_format（yaml）に従って解析すること。"""
    ex, _ = _extractor(serialization_format="yaml")
    assert ex.deserialize("```yaml\na: 1\n```").object == {"a": 1}


# ── deserialize_yaml ──
def test_deserialize_yaml_single():
    """YAML の文書 1 つを解析して object にすること。"""
    ex, _ = _extractor()
    assert ex.deserialize_yaml("タイトル: 架空調査").object == {"タイトル": "架空調査"}


def test_deserialize_yaml_multiple():
    """multiple=True の場合は、複数の文書を順に取り出せるものを object にすること。"""
    ex, _ = _extractor()
    ao = ex.deserialize_yaml("a: 1\n---\nb: 2\n", multiple=True)
    assert list(ao.object) == [{"a": 1}, {"b": 2}]


def test_deserialize_yaml_scalar_string_returns_empty():
    """YAML の解析結果が文字列だけの場合は、空の辞書を返すこと。"""
    ex, _ = _extractor()
    assert ex.deserialize_yaml("ただの文字列").object == {}


def test_deserialize_yaml_invalid_returns_empty_and_logs(caplog):
    """YAML として解析できない場合は、空の辞書を返し、警告に文字数とエラーの種類だけを残す（応答の文は出さない）こと。
    応答の文とエラーの説明は DEBUG のログに出すこと。"""
    ex, _ = _extractor()
    with caplog.at_level(logging.DEBUG, logger="metadata_support.extract.basic_extractor"):
        assert ex.deserialize_yaml("a: [1, 2").object == {}
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    debugs = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert len(warnings) == 1
    assert re.fullmatch(r"RESPONSE_PARSE_ERROR \| format=yaml \| chars=8 \| error=\w+Error", warnings[0])
    assert "a: [1, 2" not in warnings[0]
    assert any(m.startswith("RESPONSE_PARSE_ERROR_TEXT | error=") and m.endswith("| a: [1, 2") for m in debugs)


def test_deserialize_yaml_scalar_string_raises_when_configured():
    """raise_error_if_unparsable=True の場合は、YAML の解析結果が文字列だけのときに例外を送出すること。"""
    ex, _ = _extractor(raise_error_if_unparsable=True)
    with pytest.raises(ValueError):
        ex.deserialize_yaml("ただの文字列")
