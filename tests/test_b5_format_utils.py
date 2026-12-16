"""formatters/format_utils.py（文字列・オブジェクトの整形）の単体テスト。"""
import pytest
import yaml

from metadata_support.formatters.format_utils import camelify, object_as_yaml, remove_formatting


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("survey_name", "SurveyName"),
        ("survey name-2020", "SurveyName2020"),
        ("Title", "Title"),
    ],
)
def test_camelify(text, expected):
    """英数字以外の文字を区切りとみなし、キャメルケース（先頭も大文字）に変換すること。"""
    assert camelify(text) == expected


def test_object_as_yaml_drops_empty_values_and_keeps_order():
    """空の値（空文字・None・空リスト）を除き、挿入順のまま YAML にすること。"""
    obj = {"title": "架空調査", "empty": "", "none": None, "items": [], "year": 2020, "tags": ["a", "b"]}
    text = object_as_yaml(obj)
    assert yaml.safe_load(text) == {"title": "架空調査", "year": 2020, "tags": ["a", "b"]}
    assert text.index("title") < text.index("year") < text.index("tags")


def test_object_as_yaml_empty_dict():
    """値がすべて空の場合は空の辞書の YAML（{}）を返すこと。"""
    assert yaml.safe_load(object_as_yaml({"a": "", "b": None})) == {}


@pytest.mark.parametrize(
    ("text", "expect_format", "expected"),
    [
        ('```json\n{"a": 1}\n```', "json", '\n{"a": 1}\n'),
        ("```yaml\na: 1\n```", "yaml", "\na: 1\n"),
        ("```\nplain\n```", "", "\nplain\n"),
    ],
)
def test_remove_formatting_strips_code_fence(text, expect_format, expected):
    """指定した形式のコードブロック（```形式 … ```）で囲まれている場合は、囲みを除いた中身を返すこと。"""
    assert remove_formatting(text, expect_format=expect_format) == expected


@pytest.mark.parametrize(
    ("text", "expect_format"),
    [
        ('{"a": 1}', "json"),
        ("```yaml\na: 1\n```", "json"),
        ("", ""),
    ],
)
def test_remove_formatting_returns_text_unchanged(text, expect_format):
    """指定した形式のコードブロックで始まらない場合は、入力をそのまま返すこと。"""
    assert remove_formatting(text, expect_format=expect_format) == text
