"""項目グループの作成（ddi_schema/field_groups_generator.py）の単体テスト。

LLM の呼び出し（litellm.completion）は差し替え、プロンプトの組み立て・応答の検証と補完・
キャッシュの署名・保存・読み込みを確かめる。キャッシュは tmp_path に置く。
"""
import json
import logging
import re
from types import SimpleNamespace

import litellm
import pytest

from metadata_support.ddi_schema import field_groups_generator as fg

LOGGER = "metadata_support.ddi_schema.field_groups_generator"

FIELDS = [
    {"name": "タイトル", "desc": "調査の名称"},
    {"name": "概要", "desc": "調査の概要"},
    {"name": "回収率", "desc": "有効回収数の割合"},
]


class FakeCompletion:
    """litellm.completion の代わり。呼び出しの引数を記録し、決まった応答を返す。"""

    def __init__(self, content: str, usage=SimpleNamespace(prompt_tokens=200, completion_tokens=40)):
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
    def _install(content: str) -> FakeCompletion:
        fake = FakeCompletion(content)
        monkeypatch.setattr(litellm, "completion", fake)
        return fake
    return _install


def _groups_response(groups) -> str:
    return json.dumps({"groups": groups}, ensure_ascii=False)


# --- generate_field_groups -----------------------------------------------------------


def test_generate_returns_validated_groups(fake_llm, tmp_path):
    """LLM の応答のグループを検証して返し、応答にない項目は「その他」に入れること。"""
    fake_llm(_groups_response([{"name": "書誌情報", "fields": ["タイトル", "概要"]}]))

    groups = fg.generate_field_groups(FIELDS, log_path=tmp_path / "log.txt")

    assert groups == [
        {"name": "書誌情報", "fields": ["タイトル", "概要"]},
        {"name": "その他", "fields": ["回収率"]},
    ]


def test_generate_builds_prompt_and_call_arguments(fake_llm):
    """プロンプトに項目数と項目名・説明の JSON を入れ、指定したモデル・リージョン・上限で呼び、temperature は渡さないこと。"""
    fake = fake_llm(_groups_response([]))

    fg.generate_field_groups(
        FIELDS + [{"name": "追加"}], model="bedrock/test-model", aws_region="us-west-2", max_tokens=321, log_path=None,
    )

    (call,) = fake.calls
    assert call["model"] == "bedrock/test-model"
    assert call["aws_region_name"] == "us-west-2"
    assert call["max_tokens"] == 321
    assert "temperature" not in call
    prompt = call["messages"][0]["content"]
    assert "合計4項目" in prompt and "全4項目を漏れなく分類する" in prompt
    payload = json.loads(prompt.split("## 入力データ\n", 1)[1])
    # desc がない項目は空文字にする
    assert payload == [{"name": f["name"], "desc": f["desc"]} for f in FIELDS] + [{"name": "追加", "desc": ""}]
    assert '"groups": [' in prompt


def test_generate_uses_default_model_and_region(fake_llm):
    """モデル・リージョンを指定しなければ、既定の Haiku（jp.）と東京リージョンを使うこと。"""
    fake = fake_llm(_groups_response([]))

    fg.generate_field_groups(FIELDS, log_path=None)

    assert fake.calls[0]["model"] == fg.DEFAULT_MODEL == "bedrock/jp.anthropic.claude-haiku-5-5"
    assert fake.calls[0]["aws_region_name"] == fg.DEFAULT_REGION == "ap-northeast-1"
    assert fake.calls[0]["max_tokens"] == 16000


def test_generate_without_groups_key_puts_all_into_other(fake_llm):
    """応答に groups がない場合は、全項目を「その他」に入れること。"""
    fake_llm('{"categories": []}')

    assert fg.generate_field_groups(FIELDS, log_path=None) == [
        {"name": "その他", "fields": ["タイトル", "概要", "回収率"]},
    ]


def test_generate_writes_log_file(fake_llm, tmp_path):
    """log_path を指定すると、プロンプト・応答・トークン数をテキストファイルに出力すること。"""
    content = _groups_response([{"name": "全項目", "fields": ["タイトル", "概要", "回収率"]}])
    fake_llm(content)
    log_path = tmp_path / "logs" / "groups_log.txt"

    fg.generate_field_groups(FIELDS, model="bedrock/test-model", log_path=log_path)

    text = log_path.read_text(encoding="utf-8")
    assert "項目数: 3 トークン数: 入力=200 / 出力=40" in text
    assert "モデル: bedrock/test-model" in text
    assert "【ユーザープロンプト】" in text and "## 入力データ" in text
    assert f"【LLM生レスポンス】\n{content}\n" in text
    assert re.search(r"日時: \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", text)


def test_generate_without_log_path_writes_nothing(fake_llm, tmp_path, monkeypatch):
    """log_path=None の場合は、ログのファイルを出力しないこと。"""
    fake_llm(_groups_response([]))
    monkeypatch.setattr(fg, "_write_log_file", lambda *a, **k: pytest.fail("ログは出力しないはず"))

    fg.generate_field_groups(FIELDS, log_path=None)

    assert list(tmp_path.iterdir()) == []


def test_generate_continues_when_log_write_fails(fake_llm, tmp_path, caplog):
    """ログのファイルを出力できなくても警告を記録するだけで、グループは返すこと。"""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    fake_llm(_groups_response([{"name": "全項目", "fields": ["タイトル", "概要", "回収率"]}]))
    blocker = tmp_path / "file"
    blocker.write_text("", encoding="utf-8")

    groups = fg.generate_field_groups(FIELDS, log_path=blocker / "log.txt")

    assert groups == [{"name": "全項目", "fields": ["タイトル", "概要", "回収率"]}]
    assert "field_groups_generator log 出力失敗" in caplog.text


def test_generate_raises_when_response_has_no_json(fake_llm):
    """応答に JSON のオブジェクトがない場合は ValueError を送出すること（呼び出し元が機械的な分類に切り替える）。"""
    fake_llm("分類できませんでした。")

    with pytest.raises(ValueError, match="JSON object not found in LLM response"):
        fg.generate_field_groups(FIELDS, log_path=None)


# --- fields_signature ----------------------------------------------------------------


def test_fields_signature_is_stable_sha256():
    """同じ項目の集合からは同じ署名（SHA-256 の 16 進文字列）を作り、name・desc 以外のキーは影響しないこと。"""
    sig = fg.fields_signature(FIELDS)

    assert re.fullmatch(r"[0-9a-f]{64}", sig)
    assert fg.fields_signature([dict(f) for f in FIELDS]) == sig
    assert fg.fields_signature([{**f, "no": i, "ddi": "x"} for i, f in enumerate(FIELDS)]) == sig


def test_fields_signature_changes_with_order_name_or_desc():
    """項目の順序・項目名・説明のいずれかが変われば、署名も変わること。"""
    sig = fg.fields_signature(FIELDS)

    assert fg.fields_signature(list(reversed(FIELDS))) != sig
    assert fg.fields_signature([{**FIELDS[0], "name": "題名"}, *FIELDS[1:]]) != sig
    assert fg.fields_signature([{**FIELDS[0], "desc": "変更"}, *FIELDS[1:]]) != sig
    assert fg.fields_signature(FIELDS[:2]) != sig


def test_fields_signature_treats_missing_keys_as_empty():
    """name・desc がない項目は、空文字の項目と同じ署名にすること。"""
    assert fg.fields_signature([{}]) == fg.fields_signature([{"name": "", "desc": ""}])


# --- save_cached_groups / load_cached_groups -----------------------------------------


def test_save_then_load_cached_groups_round_trip(tmp_path):
    """保存したキャッシュ（親フォルダも作る）を、同じ署名で読み込むとグループがそのまま返ること。"""
    cache = tmp_path / "sub" / "groups.json"
    groups = [{"name": "書誌情報", "fields": ["タイトル"]}]

    fg.save_cached_groups(cache, "sig-1", groups)

    assert json.loads(cache.read_text(encoding="utf-8")) == {"signature": "sig-1", "groups": groups}
    assert "書誌情報" in cache.read_text(encoding="utf-8")  # ensure_ascii=False で保存する
    assert fg.load_cached_groups(cache, "sig-1") == groups


def test_load_cached_groups_returns_none_without_file(tmp_path):
    """キャッシュのファイルがなければ None を返すこと。"""
    assert fg.load_cached_groups(tmp_path / "groups.json", "sig") is None


def test_load_cached_groups_returns_none_for_broken_json(tmp_path, caplog):
    """キャッシュが JSON として読めない場合は、警告を記録して None を返すこと。"""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    cache = tmp_path / "groups.json"
    cache.write_text("{壊れた", encoding="utf-8")

    assert fg.load_cached_groups(cache, "sig") is None
    assert "field_groups cache 読み込み失敗" in caplog.text


def test_load_cached_groups_returns_none_for_signature_mismatch(tmp_path):
    """キャッシュの署名が一致しない（項目の集合が変わった）場合は、古いとみなして None を返すこと。"""
    cache = tmp_path / "groups.json"
    fg.save_cached_groups(cache, "old-sig", [{"name": "A", "fields": ["タイトル"]}])

    assert fg.load_cached_groups(cache, "new-sig") is None


@pytest.mark.parametrize("groups", [None, {"name": "A"}, "A"], ids=["missing", "dict", "str"])
def test_load_cached_groups_returns_none_when_groups_not_list(tmp_path, groups):
    """署名が一致しても groups がリストでない場合は、None を返すこと。"""
    cache = tmp_path / "groups.json"
    data = {"signature": "sig"} if groups is None else {"signature": "sig", "groups": groups}
    cache.write_text(json.dumps(data), encoding="utf-8")

    assert fg.load_cached_groups(cache, "sig") is None


# --- _validate_and_complete ----------------------------------------------------------


def test_validate_keeps_valid_groups_in_order():
    """すべての項目が 1 回ずつ分類されていれば、グループの順序・項目の順序をそのまま返し、「その他」は足さないこと。"""
    groups = [
        {"name": "B", "fields": ["概要", "タイトル"]},
        {"name": "A", "fields": ["回収率"]},
    ]
    assert fg._validate_and_complete(groups, FIELDS) == groups


def test_validate_cleans_names_and_drops_invalid_entries(caplog):
    """項目名の前後の空白を除き、文字列でない値・未定義の項目名・2 回目以降の重複は除くこと。"""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    groups = [
        {"name": " 書誌 ", "fields": [" タイトル ", 1, None, "存在しない項目", "タイトル"]},
        {"name": "内容", "fields": ["タイトル", "概要", "回収率"]},
    ]

    assert fg._validate_and_complete(groups, FIELDS) == [
        {"name": "書誌", "fields": ["タイトル"]},
        {"name": "内容", "fields": ["概要", "回収率"]},
    ]
    assert "LLM grouping missing" not in caplog.text


@pytest.mark.parametrize("name", [None, "", "   "], ids=["none", "empty", "blank"])
def test_validate_names_unnamed_group(name):
    """グループ名がない・空・空白だけの場合は「未分類」とすること。"""
    groups = [{"name": name, "fields": ["タイトル", "概要", "回収率"]}]
    assert fg._validate_and_complete(groups, FIELDS) == [
        {"name": "未分類", "fields": ["タイトル", "概要", "回収率"]},
    ]


def test_validate_drops_groups_without_valid_fields_and_adds_other(caplog):
    """有効な項目が 1 つもないグループは除き、どのグループにも入らなかった項目を「その他」に入れて警告すること。"""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    groups = [
        {"name": "空", "fields": []},
        {"name": "None", "fields": None},
        {"name": "キーなし"},
        {"name": "未定義だけ", "fields": ["存在しない項目"]},
        {"name": "内容", "fields": ["概要"]},
    ]

    assert fg._validate_and_complete(groups, FIELDS) == [
        {"name": "内容", "fields": ["概要"]},
        {"name": "その他", "fields": ["タイトル", "回収率"]},
    ]
    assert "LLM grouping missing 2 items, putting into 'その他': ['タイトル', '回収率']" in caplog.text


def test_validate_empty_groups_puts_all_into_other():
    """グループが 1 つもなければ、全項目を元の順序で「その他」に入れること。"""
    assert fg._validate_and_complete([], FIELDS) == [
        {"name": "その他", "fields": ["タイトル", "概要", "回収率"]},
    ]


# --- _write_log_file / _parse_json_block ---------------------------------------------


def test_write_log_file_without_usage_records_zero_tokens(tmp_path):
    """応答に使用量（usage）がない場合は、トークン数を 0 として出力すること。"""
    log_path = tmp_path / "log.txt"

    fg._write_log_file(log_path, "m", SimpleNamespace(usage=None), "prompt", "response", 5)

    assert "項目数: 5 トークン数: 入力=0 / 出力=0" in log_path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "text",
    [
        '```json\n{"groups": []}\n```',
        '```\n{"groups": []}\n```',
        '結果:\n{"groups": []}\n以上',
    ],
    ids=["json_fence", "plain_fence", "surrounding_text"],
)
def test_parse_json_block_extracts_object(text):
    """コードフェンスの有無・前後の文章によらず、JSON のオブジェクトを取り出して解析すること。"""
    assert fg._parse_json_block(text) == {"groups": []}


@pytest.mark.parametrize("text", ["なし", '"groups": []}', '{"groups": []'], ids=["none", "no_open", "no_close"])
def test_parse_json_block_raises_without_braces(text):
    """開き括弧・閉じ括弧のどちらかがなければ ValueError を送出すること。"""
    with pytest.raises(ValueError, match="JSON object not found"):
        fg._parse_json_block(text)
