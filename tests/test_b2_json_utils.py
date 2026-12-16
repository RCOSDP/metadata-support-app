"""json_utils（LLM の応答の JSON の修復と解析）の単体テスト。"""
import json
import logging

import pytest

from metadata_support.app.custom import json_utils
from metadata_support.app.custom.json_utils import JsonUtils

LOGGER = json_utils.__name__


# ── repair_and_parse：修復が不要な場合 ─────────────────────
def test_repair_and_parse_valid_array(caplog):
    """正しい JSON 配列は、そのまま解析した値と、解析に使った文字列を返し、修復のログを出さないこと。"""
    text = '[{"chunk_id": 1, "field": "タイトル", "confidence": 4}]'
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        data, used = JsonUtils.repair_and_parse(text, "label")
    assert data == [{"chunk_id": 1, "field": "タイトル", "confidence": 4}]
    assert used == text
    assert caplog.text == ""


def test_repair_and_parse_valid_array_with_trailing_whitespace():
    """配列の後ろに空白・改行しかない場合は、修復せずに解析すること。"""
    data, _ = JsonUtils.repair_and_parse('[1, 2]\n  \n')
    assert data == [1, 2]


# ── コードブロックの除去 ───────────────────────────────────
def test_repair_and_parse_removes_code_block():
    """```json で始まり ``` で終わるコードブロックは、囲みを除いて中身を解析すること。"""
    data, used = JsonUtils.repair_and_parse('```json\n[{"a": 1}]\n```')
    assert data == [{"a": 1}]
    assert used == '[{"a": 1}]'


def test_repair_and_parse_removes_single_line_code_block():
    """改行のない 1 行のコードブロック（```[...]```）も、囲みを除いて解析すること。"""
    data, used = JsonUtils.repair_and_parse('```[{"a": 1}]```')
    assert data == [{"a": 1}]
    assert used == '[{"a": 1}]'


def test_repair_and_parse_removes_unclosed_code_block():
    """閉じの ``` がないコードブロックは、先頭の行だけを除いて解析すること。"""
    data, _ = JsonUtils.repair_and_parse('```json\n[{"a": 1}]')
    assert data == [{"a": 1}]


# ── 制御文字・エスケープの修復 ─────────────────────────────
def test_repair_and_parse_replaces_control_chars_in_strings():
    """文字列の値の中にある改行・タブなどの制御文字は、空白に置き換えて解析すること。"""
    data, _ = JsonUtils.repair_and_parse('[{"text": "一行目\n二行目\tタブ"}]')
    assert data == [{"text": "一行目 二行目 タブ"}]


def test_repair_and_parse_fixes_invalid_escapes():
    """不正なエスケープ（\\d や、16 進数 4 桁が続かない \\u）は、バックスラッシュ自体の文字として解析すること。"""
    data, _ = JsonUtils.repair_and_parse(r'[{"a": "C:\data", "b": "\u12"}]')
    assert data == [{"a": "C:\\data", "b": "\\u12"}]


def test_repair_and_parse_keeps_valid_escapes():
    """正しいエスケープ（\\n・\\"・\\u3042 など）は、そのまま解釈すること。"""
    data, _ = JsonUtils.repair_and_parse(r'[{"a": "x\ny", "b": "\"q\"", "c": "\u3042"}]')
    assert data == [{"a": "x\ny", "b": '"q"', "c": "あ"}]


def test_repair_and_parse_fixes_control_char_missed_by_preprocess():
    """エスケープされた \\ の直後の " で文字列の判定がずれて残った制御文字も、解析エラーの位置で空白に置き換えること。"""
    text = '["a\\\\", "b\x01c"]'
    data, _ = JsonUtils.repair_and_parse(text)
    assert data == ["a\\", "b c"]


def test_repair_and_parse_keeps_escaped_backslash_before_u():
    """エスケープされた \\\\ の直後に u が続いても、\\\\ を 1 文字の \\ として解析し、u は文字のまま残すこと。"""
    data, used = JsonUtils.repair_and_parse('["\\\\u12"]')
    assert data == ["\\u12"]
    assert json.loads(used) == data


def test_repair_and_parse_keeps_escaped_backslash():
    """正しい JSON の中のエスケープされたバックスラッシュ（\\\\）は、1 文字の \\ として解析すること。"""
    data, _ = JsonUtils.repair_and_parse('[{"path": "C:\\\\data"}]')
    assert data == [{"path": "C:\\data"}]


# ── 途中で切れた JSON・余分なテキストの修復 ─────────────────
def test_repair_and_parse_fixes_truncated_array(caplog):
    """途中で切れた配列は、最後の完全なオブジェクトまでで閉じて解析し、JSON_TRUNCATED_FIX を記録すること。"""
    text = '[{"chunk_id": 1}, {"chunk_id": 2}, {"chunk_'
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        data, used = JsonUtils.repair_and_parse(text, "annotate|split=0")
    assert data == [{"chunk_id": 1}, {"chunk_id": 2}]
    assert used == '[{"chunk_id": 1}, {"chunk_id": 2}\n]'
    assert "JSON_TRUNCATED_FIX | annotate|split=0 | cut_at=32" in caplog.text


def test_repair_and_parse_accepts_object_response(caplog):
    """配列ではなくオブジェクトで返された正しい応答（再ランキング）は、修復せずにオブジェクトとして解析し、修復のログを出さないこと。"""
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        data, used = JsonUtils.repair_and_parse('{"selections": [{"idx": 0}]}', "rerank_external")
    assert data == {"selections": [{"idx": 0}]}
    assert used == '{"selections": [{"idx": 0}]}'
    assert caplog.text == ""


def test_repair_and_parse_object_response_in_code_block(caplog):
    """コードブロックで囲まれた複数行のオブジェクトも、修復のログを出さずに解析すること。"""
    text = '```json\n{\n  "selections": [\n    {"idx": 1, "reason": "一致"}\n  ]\n}\n```'
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        data, _ = JsonUtils.repair_and_parse(text, "rerank_external")
    assert data == {"selections": [{"idx": 1, "reason": "一致"}]}
    assert caplog.text == ""


def test_repair_and_parse_object_response_with_trailing_text(caplog):
    """オブジェクトの後ろに説明文がある場合も、修復して解析すること。"""
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        data, _ = JsonUtils.repair_and_parse('{"selections": []}\n以上です。', "rerank_external")
    assert data == {"selections": []}


def test_repair_and_parse_removes_text_after_array(caplog):
    """配列の後ろに説明文などの余分なテキストがある場合は除いて解析し、JSON_EXTRA_DATA_FIX を記録すること。"""
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        data, used = JsonUtils.repair_and_parse("[1, 2]\n以上です。", "lbl")
    assert data == [1, 2]
    assert used == "[1, 2]"
    assert "JSON_EXTRA_DATA_FIX | lbl" in caplog.text


def test_repair_and_parse_removes_extra_json_after_array():
    """配列の後ろに別の JSON が続く場合は、最初の配列だけを解析すること。"""
    data, used = JsonUtils.repair_and_parse("[1] [2]")
    assert data == [1]
    assert used == "[1]"


# ── 解析エラーの逐次修復 ───────────────────────────────────
def test_repair_and_parse_drops_object_with_unterminated_string(caplog):
    """閉じの " がない文字列を含む場合は、そのオブジェクトを除いて閉じ、JSON_UNTERMINATED_FIX を記録すること。"""
    text = '[{"a": "b"}, {"a": "c]'
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        data, _ = JsonUtils.repair_and_parse(text, "lbl")
    assert data == [{"a": "b"}]
    assert "JSON_UNTERMINATED_FIX | lbl | cut_at=10" in caplog.text


def test_repair_and_parse_raises_when_unterminated_without_complete_object():
    """閉じの " がない文字列の前に完全なオブジェクトがない場合は、JSONDecodeError を送出すること。"""
    with pytest.raises(json.JSONDecodeError):
        JsonUtils.repair_and_parse('[{"a": "c]')


def test_repair_and_parse_escapes_unescaped_quotes():
    """文字列の値の中のエスケープされていない " は、エスケープして解析すること。"""
    data, used = JsonUtils.repair_and_parse('[{"a": "彼は "はい" と答えた"}]')
    assert data == [{"a": '彼は "はい" と答えた'}]
    assert used == '[{"a": "彼は \\"はい\\" と答えた"}]'


def test_repair_and_parse_falls_back_to_extracting_objects(caplog):
    """区切りの , が抜けているなど配列として解析できない場合は、個々のオブジェクトを取り出して返し、JSON_FALLBACK_EXTRACT を記録すること。"""
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        data, _ = JsonUtils.repair_and_parse('[{"a": 1} {"b": 2}]', "lbl")
    assert data == [{"a": 1}, {"b": 2}]
    assert "JSON_FALLBACK_EXTRACT | lbl | extracted=2 objects" in caplog.text


def test_repair_and_parse_raises_when_no_object_can_be_extracted():
    """区切りのエラーで、取り出せるオブジェクトもない場合は、JSONDecodeError を送出すること。"""
    with pytest.raises(json.JSONDecodeError, match="delimiter"):
        JsonUtils.repair_and_parse("[1 2]")


def test_repair_and_parse_raises_for_non_json_text():
    """JSON ではない文章は、JSONDecodeError を送出すること。"""
    with pytest.raises(json.JSONDecodeError):
        JsonUtils.repair_and_parse("該当する項目はありません")


def test_repair_and_parse_raises_for_other_errors():
    """修復の対象外のエラー（先頭から閉じのない文字列）は、修復を試みずに JSONDecodeError を送出すること。"""
    with pytest.raises(json.JSONDecodeError, match="Unterminated string"):
        JsonUtils.repair_and_parse('"abc')


def test_repair_and_parse_after_twenty_fixes():
    """修復を 20 回まで繰り返し、20 回の修復で解析できる JSON は解析すること（境界値）。"""
    text = '["a\\\\", "' + "\x01" * 20 + '"]'
    data, _ = JsonUtils.repair_and_parse(text)
    assert data == ["a\\", " " * 20]


def test_repair_and_parse_gives_up_after_twenty_fixes():
    """20 回修復しても解析できない場合は、JSONDecodeError を送出すること（境界値）。"""
    text = '["a\\\\", "' + "\x01" * 21 + '"]'
    with pytest.raises(json.JSONDecodeError, match="control character"):
        JsonUtils.repair_and_parse(text)


# ── _remove_control_in_strings ─────────────────────────────
def test_remove_control_in_strings_only_inside_strings():
    """制御文字は文字列の値の中だけ空白に置き換え、文字列の外の改行（整形）は残すこと。"""
    text = '[\n  {"a": "x\ny"}\n]'
    assert JsonUtils._remove_control_in_strings(text) == '[\n  {"a": "x y"}\n]'


def test_remove_control_in_strings_handles_escaped_quote():
    """\\" はエスケープされた " として扱い、文字列の終わりと判定しないこと。"""
    text = '["a\\"\tb"]'
    assert JsonUtils._remove_control_in_strings(text) == '["a\\" b"]'


def test_remove_control_in_strings_quote_at_start():
    """先頭の " から文字列が始まる場合も、文字列の中の制御文字を置き換えること。"""
    assert JsonUtils._remove_control_in_strings('"a\nb"') == '"a b"'


# ── fix_unescaped_quotes ──────────────────────────────────
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # 区切り（: , } ]）の前の " は文字列の終わり
        ('{"a": "b", "c": ["d"]}', '{"a": "b", "c": ["d"]}'),
        # 値の途中の " はエスケープする
        ('{"a": "x "y" z"}', '{"a": "x \\"y\\" z"}'),
        # 空白を挟んで区切りが続く場合も終わりと判定する
        ('{"a": "b" , "c": 1}', '{"a": "b" , "c": 1}'),
        # 末尾の " は文字列の終わり
        ('"abc"', '"abc"'),
        # 既にエスケープされた " はそのまま
        ('{"a": "x \\"y\\" z"}', '{"a": "x \\"y\\" z"}'),
    ],
)
def test_fix_unescaped_quotes(text, expected):
    """文字列の値の中にあるエスケープされていない " だけをエスケープし、文字列の区切りの " は変えないこと。"""
    assert JsonUtils.fix_unescaped_quotes(text) == expected


def test_fix_unescaped_quotes_trailing_whitespace_after_closing_quote():
    """閉じの " の後ろに空白しかない場合も、文字列の終わりと判定すること。"""
    assert JsonUtils.fix_unescaped_quotes('"abc"  ') == '"abc"  '


# ── extract_objects ───────────────────────────────────────
def test_extract_objects_returns_parsable_objects():
    """入れ子のないオブジェクトを順に取り出し、JSON として解析できないものは飛ばすこと。"""
    text = '[{"a": 1}, {壊れた}, {"b": "x"}'
    assert JsonUtils.extract_objects(text) == [{"a": 1}, {"b": "x"}]


def test_extract_objects_without_objects():
    """オブジェクトがない場合は、空のリストを返すこと。"""
    assert JsonUtils.extract_objects("[1, 2]") == []
