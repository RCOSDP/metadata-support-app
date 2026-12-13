"""項目定義のキャッシュ（ddi_schema/runtime.py）の単体テスト。

項目の説明文（ddi_descriptions_ja.json）と項目グループ（ddi_field_groups.json）のキャッシュの読み込み・
鮮度判定・作り直しを確かめる。キャッシュと xsd は tmp_path に置き、LLM を呼ぶ生成処理は差し替える。
"""
import json
import logging
import os

import pytest

from metadata_support.ddi_schema import runtime
from metadata_support.ddi_schema.field_groups_generator import fields_signature
from metadata_support.ddi_schema.xsd_parser import FIELDS

SKIP_ENV = "DDI_SKIP_AUTO_BUILD"
LOGGER = "metadata_support.ddi_schema.runtime"


@pytest.fixture
def paths(tmp_path):
    """xsd・英語の説明（en）・日本語の説明（ja）の置き場所。"""
    return {
        "xsd_path": tmp_path / "codebook.xsd",
        "en_json_path": tmp_path / "def_item" / "ddi_descriptions_en.json",
        "ja_json_path": tmp_path / "def_item" / "ddi_descriptions_ja.json",
    }


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _set_mtime(path, mtime):
    os.utime(path, (mtime, mtime))


def _xsd_with_title():
    return (
        '<xs:element name="titl">'
        '<xhtml:h1 class="element_title">Title</xhtml:h1>'
        '<xhtml:div class="description">Full title.</xhtml:div>'
        "</xs:element>"
    )


def _forbid(name):
    """呼ばれてはいけない処理の代わり。呼ばれたらテストを失敗させる。"""
    def _fail(*args, **kwargs):
        raise AssertionError(f"{name} は呼ばれないはず")
    return _fail


# --- 既定のパス ------------------------------------------------------------------------


def test_default_paths_point_to_def_item_dir():
    """既定のキャッシュと xsd の置き場所は、リポジトリの input_documents/def_item であること。"""
    assert runtime.DEFAULT_XSD_PATH.parent == runtime._DEF_ITEM_DIR
    assert runtime.DEFAULT_JA_JSON_PATH.name == "ddi_descriptions_ja.json"
    assert runtime.DEFAULT_EN_JSON_PATH.name == "ddi_descriptions_en.json"
    assert runtime._DEF_ITEM_DIR.parts[-2:] == ("input_documents", "def_item")
    assert (runtime._PROJECT_ROOT / "pyproject.toml").exists()


# --- _is_cache_fresh -----------------------------------------------------------------


def test_cache_is_not_fresh_without_ja_json(paths):
    """日本語の説明の JSON がなければ、キャッシュは古い（作り直しが必要）とみなすこと。"""
    paths["xsd_path"].write_text("<xs:schema/>", encoding="utf-8")
    assert runtime._is_cache_fresh(paths["xsd_path"], paths["ja_json_path"]) is False


def test_cache_is_fresh_without_xsd(paths):
    """JSON があり xsd がない場合は、比べようがないため最新とみなすこと。"""
    _write_json(paths["ja_json_path"], {})
    assert runtime._is_cache_fresh(paths["xsd_path"], paths["ja_json_path"]) is True


@pytest.mark.parametrize(
    ("ja_mtime", "xsd_mtime", "expected"),
    [(2000, 1000, True), (1000, 1000, True), (1000, 2000, False)],
    ids=["ja_newer", "same_time", "xsd_newer"],
)
def test_cache_freshness_compares_mtime(paths, ja_mtime, xsd_mtime, expected):
    """JSON の更新日時が xsd 以上なら最新、xsd より古ければ古いとみなすこと（同時刻は最新）。"""
    _write_json(paths["ja_json_path"], {})
    paths["xsd_path"].write_text("<xs:schema/>", encoding="utf-8")
    _set_mtime(paths["ja_json_path"], ja_mtime)
    _set_mtime(paths["xsd_path"], xsd_mtime)
    assert runtime._is_cache_fresh(paths["xsd_path"], paths["ja_json_path"]) is expected


# --- _load_ja_map --------------------------------------------------------------------


def test_load_ja_map_reads_ja_description(paths):
    """JSON から {項目名: 日本語の説明} を作り、説明がない・形式が違うレコードは空文字にすること。"""
    _write_json(paths["ja_json_path"], {
        "タイトル": {"ja_description": "調査の名称である。"},
        "概要": {"en_description": "Abstract."},
        "URI": "文字列のレコード",
    })
    assert runtime._load_ja_map(paths["ja_json_path"]) == {
        "タイトル": "調査の名称である。", "概要": "", "URI": "",
    }


# --- load_or_build_descriptions ------------------------------------------------------


def test_load_or_build_uses_fresh_cache_without_llm(paths, monkeypatch):
    """キャッシュが最新なら JSON を読み込むだけで、説明文の生成（LLM）は呼ばないこと。"""
    monkeypatch.setattr(runtime, "generate_japanese_descriptions", _forbid("generate_japanese_descriptions"))
    monkeypatch.delenv(SKIP_ENV, raising=False)
    _write_json(paths["ja_json_path"], {"タイトル": {"ja_description": "調査の名称である。"}})

    assert runtime.load_or_build_descriptions(**paths) == {"タイトル": "調査の名称である。"}


def test_load_or_build_skip_env_returns_existing_ja(paths, monkeypatch, caplog):
    """キャッシュが古くても DDI_SKIP_AUTO_BUILD が設定されていれば作り直さず、既存の JSON を返すこと。"""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    monkeypatch.setattr(runtime, "generate_japanese_descriptions", _forbid("generate_japanese_descriptions"))
    monkeypatch.setenv(SKIP_ENV, "1")
    _write_json(paths["ja_json_path"], {"タイトル": {"ja_description": "古い説明"}})
    paths["xsd_path"].write_text("<xs:schema/>", encoding="utf-8")
    _set_mtime(paths["ja_json_path"], 1000)
    _set_mtime(paths["xsd_path"], 2000)

    assert runtime.load_or_build_descriptions(**paths) == {"タイトル": "古い説明"}
    assert f"{SKIP_ENV} set; skipping xsd-based description build" in caplog.text


def test_load_or_build_skip_env_without_ja_returns_empty(paths, monkeypatch):
    """DDI_SKIP_AUTO_BUILD が設定されていて JSON もない場合は、生成せずに空の辞書を返すこと。"""
    monkeypatch.setattr(runtime, "generate_japanese_descriptions", _forbid("generate_japanese_descriptions"))
    monkeypatch.setenv(SKIP_ENV, "1")

    assert runtime.load_or_build_descriptions(**paths) == {}
    assert not paths["en_json_path"].exists()


def test_load_or_build_generates_and_saves_on_cache_miss(paths, monkeypatch):
    """キャッシュがなければ xsd から英語の説明を抽出して保存し、LLM で日本語化した結果を保存して返すこと。"""
    monkeypatch.delenv(SKIP_ENV, raising=False)
    paths["xsd_path"].write_text(_xsd_with_title(), encoding="utf-8")
    received = {}

    def fake_generate(en_data):
        received["en_data"] = en_data
        return {
            name: {**rec, "ja_description": "調査の名称である。" if name == "タイトル" else ""}
            for name, rec in en_data.items()
        }

    monkeypatch.setattr(runtime, "generate_japanese_descriptions", fake_generate)

    result = runtime.load_or_build_descriptions(**paths)

    assert result["タイトル"] == "調査の名称である。"
    assert len(result) == len(FIELDS)
    # 英語の説明は xsd から抽出したもの（親フォルダがなくても作って保存する）
    en_saved = json.loads(paths["en_json_path"].read_text(encoding="utf-8"))
    assert en_saved["タイトル"]["en_description"] == "Full title."
    assert received["en_data"] == en_saved
    ja_saved = json.loads(paths["ja_json_path"].read_text(encoding="utf-8"))
    assert ja_saved["タイトル"]["ja_description"] == "調査の名称である。"


def test_load_or_build_force_rebuild_ignores_fresh_cache(paths, monkeypatch):
    """force_rebuild=True の場合は、キャッシュが最新でも作り直すこと。"""
    monkeypatch.delenv(SKIP_ENV, raising=False)
    paths["xsd_path"].write_text(_xsd_with_title(), encoding="utf-8")
    _write_json(paths["ja_json_path"], {"タイトル": {"ja_description": "古い説明"}})
    _set_mtime(paths["xsd_path"], 1000)
    _set_mtime(paths["ja_json_path"], 2000)
    monkeypatch.setattr(
        runtime, "generate_japanese_descriptions",
        lambda en_data: {name: {**rec, "ja_description": "新しい説明"} for name, rec in en_data.items()},
    )

    result = runtime.load_or_build_descriptions(**paths, force_rebuild=True)

    assert result["タイトル"] == "新しい説明"
    saved = json.loads(paths["ja_json_path"].read_text(encoding="utf-8"))
    assert saved["タイトル"]["ja_description"] == "新しい説明"


def test_load_or_build_falls_back_to_existing_ja_on_failure(paths, monkeypatch, caplog):
    """作り直しに失敗した場合（LLM の失敗など）は、エラーを記録し、既存の JSON の内容を返すこと。"""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    monkeypatch.delenv(SKIP_ENV, raising=False)
    paths["xsd_path"].write_text(_xsd_with_title(), encoding="utf-8")
    _write_json(paths["ja_json_path"], {"タイトル": {"ja_description": "既存の説明"}})
    _set_mtime(paths["ja_json_path"], 1000)
    _set_mtime(paths["xsd_path"], 2000)

    def failing_generate(en_data):
        raise RuntimeError("認証切れ")

    monkeypatch.setattr(runtime, "generate_japanese_descriptions", failing_generate)

    assert runtime.load_or_build_descriptions(**paths) == {"タイトル": "既存の説明"}
    assert "xsd-based description build failed: 認証切れ" in caplog.text
    assert "既存の ja JSON にフォールバックします" in caplog.text


def test_load_or_build_returns_empty_on_failure_without_ja(paths, monkeypatch, caplog):
    """作り直しに失敗し（xsd がないなど）、既存の JSON もない場合は、空の辞書を返すこと。"""
    caplog.set_level(logging.ERROR, logger=LOGGER)
    monkeypatch.delenv(SKIP_ENV, raising=False)
    monkeypatch.setattr(runtime, "generate_japanese_descriptions", _forbid("generate_japanese_descriptions"))

    assert runtime.load_or_build_descriptions(**paths) == {}
    assert "xsd-based description build failed" in caplog.text


# --- _load_en_description_fallback ---------------------------------------------------


def test_load_en_fallback_reads_en_description(paths):
    """英語の説明の JSON から {項目名: 英語の説明} を作り、形式が違うレコードは空文字にすること。"""
    _write_json(paths["en_json_path"], {
        "タイトル": {"en_description": "Full title."},
        "概要": {"en_title": "Abstract"},
        "URI": None,
    })
    assert runtime._load_en_description_fallback(paths["en_json_path"]) == {
        "タイトル": "Full title.", "概要": "", "URI": "",
    }


def test_load_en_fallback_returns_empty_without_file(paths):
    """英語の説明の JSON がなければ、空の辞書を返すこと。"""
    assert runtime._load_en_description_fallback(paths["en_json_path"]) == {}


def test_load_en_fallback_returns_empty_for_broken_json(paths):
    """英語の説明の JSON が壊れている場合は、例外にせず空の辞書を返すこと。"""
    paths["en_json_path"].parent.mkdir(parents=True)
    paths["en_json_path"].write_text("{壊れた JSON", encoding="utf-8")
    assert runtime._load_en_description_fallback(paths["en_json_path"]) == {}


# --- build_metadata_fields -----------------------------------------------------------


def test_build_metadata_fields_prefers_ja_then_en(paths, monkeypatch):
    """説明は日本語（LLM で整形）を優先し、日本語が空なら英語（xsd の原文）、どちらもなければ空文字にすること。"""
    monkeypatch.delenv(SKIP_ENV, raising=False)
    _write_json(paths["ja_json_path"], {
        "タイトル": {"ja_description": " 調査の名称である。 "},
        "その他のタイトル": {"ja_description": "   "},
        "作成者": {"ja_description": None},
    })
    _write_json(paths["en_json_path"], {
        "タイトル": {"en_description": "Full title."},
        "その他のタイトル": {"en_description": " Alternative title. "},
        "作成者": {"en_description": "Authoring entity."},
    })

    fields = runtime.build_metadata_fields(**paths)

    assert len(fields) == len(FIELDS)
    by_name = {f["name"]: f for f in fields}
    assert by_name["タイトル"] == {
        "no": 1, "name": "タイトル", "ddi": "stdyDscr->citation->titlStmt->titl", "desc": "調査の名称である。",
    }
    assert by_name["その他のタイトル"]["desc"] == "Alternative title."
    assert by_name["作成者"]["desc"] == "Authoring entity."
    assert by_name["関連文献"]["desc"] == ""
    assert [f["no"] for f in fields] == list(range(1, 35))


def test_build_metadata_fields_without_llm_summary_uses_en_only(paths, monkeypatch, caplog):
    """use_llm_summary=False の場合は日本語の説明を読み込まず（生成もせず）、英語の説明だけを使うこと。"""
    caplog.set_level(logging.INFO, logger=LOGGER)
    monkeypatch.setattr(runtime, "load_or_build_descriptions", _forbid("load_or_build_descriptions"))
    _write_json(paths["ja_json_path"], {"タイトル": {"ja_description": "調査の名称である。"}})
    _write_json(paths["en_json_path"], {"タイトル": {"en_description": "Full title."}})

    fields = runtime.build_metadata_fields(**paths, use_llm_summary=False)

    assert fields[0]["desc"] == "Full title."
    assert "use_llm_summary=False" in caplog.text
    assert f"build_metadata_fields: {len(FIELDS)}項目を構築" in caplog.text


def test_build_metadata_fields_passes_options_to_loader(paths, monkeypatch):
    """日本語の説明の読み込みに、パスと force_rebuild をそのまま渡すこと。"""
    received = {}

    def fake_loader(**kwargs):
        received.update(kwargs)
        return {}

    monkeypatch.setattr(runtime, "load_or_build_descriptions", fake_loader)

    runtime.build_metadata_fields(**paths, force_rebuild=True)

    assert received == {**paths, "force_rebuild": True}


# --- build_field_groups --------------------------------------------------------------

SAMPLE_FIELDS = [
    {"no": 1, "name": "タイトル", "ddi": "stdyDscr->citation->titlStmt->titl", "desc": "調査の名称"},
    {"no": 13, "name": "URI", "ddi": "holdings", "desc": "ランディングページ"},
    {"no": 15, "name": "概要", "ddi": "stdyDscr->stdyInfo->abstract", "desc": "調査の概要"},
]


def test_build_field_groups_uses_cache_when_signature_matches(tmp_path, monkeypatch, caplog):
    """キャッシュの署名が項目の集合と一致すれば、LLM を呼ばずにキャッシュのグループを使うこと。"""
    caplog.set_level(logging.INFO, logger=LOGGER)
    monkeypatch.setattr(runtime, "generate_field_groups", _forbid("generate_field_groups"))
    cache = tmp_path / "groups.json"
    _write_json(cache, {
        "signature": fields_signature(SAMPLE_FIELDS),
        "groups": [
            {"name": "書誌情報", "fields": ["タイトル", "URI"]},
            {"name": "内容", "fields": ["概要", "未定義の項目"]},
        ],
    })

    groups = runtime.build_field_groups(SAMPLE_FIELDS, cache_path=cache)

    assert groups == [
        {
            "name": "書誌情報", "fields": ["タイトル", "URI"],
            "fields_str": "- **タイトル**: 調査の名称\n- **URI**: ランディングページ",
        },
        {
            "name": "内容", "fields": ["概要", "未定義の項目"],
            "fields_str": "- **概要**: 調査の概要\n- **未定義の項目**: ",
        },
    ]
    assert "field_groups: キャッシュから読み込み (2 groups)" in caplog.text


def test_build_field_groups_fills_defaults_for_incomplete_group(tmp_path, monkeypatch):
    """グループに name・fields がない場合は、空の名前・空の項目リストとして扱うこと。"""
    monkeypatch.setattr(runtime, "generate_field_groups", _forbid("generate_field_groups"))
    cache = tmp_path / "groups.json"
    _write_json(cache, {"signature": fields_signature(SAMPLE_FIELDS), "groups": [{}]})

    assert runtime.build_field_groups(SAMPLE_FIELDS, cache_path=cache) == [
        {"name": "", "fields": [], "fields_str": ""},
    ]


def test_build_field_groups_skip_env_uses_mechanical_grouping(tmp_path, monkeypatch, caplog):
    """キャッシュの署名が一致せず DDI_SKIP_AUTO_BUILD が設定されていれば、LLM を呼ばず xsd の階層でまとめること。"""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    monkeypatch.setenv(SKIP_ENV, "1")
    monkeypatch.setattr(runtime, "generate_field_groups", _forbid("generate_field_groups"))
    cache = tmp_path / "groups.json"
    _write_json(cache, {"signature": "古い署名", "groups": []})

    groups = runtime.build_field_groups(SAMPLE_FIELDS, cache_path=cache)

    assert [(g["name"], g["fields"]) for g in groups] == [
        ("引用情報", ["タイトル"]), ("保管情報", ["URI"]), ("調査情報", ["概要"]),
    ]
    assert "LLM grouping をスキップ" in caplog.text
    # キャッシュは更新しない
    assert json.loads(cache.read_text(encoding="utf-8"))["signature"] == "古い署名"


def test_build_field_groups_generates_and_saves_cache(tmp_path, monkeypatch, caplog):
    """キャッシュがなければ LLM でグループを作り、署名とともにキャッシュに保存すること。"""
    caplog.set_level(logging.INFO, logger=LOGGER)
    monkeypatch.delenv(SKIP_ENV, raising=False)
    generated = [{"name": "全項目", "fields": ["タイトル", "URI", "概要"]}]
    received = {}

    def fake_generate(metadata_fields):
        received["fields"] = metadata_fields
        return generated

    monkeypatch.setattr(runtime, "generate_field_groups", fake_generate)
    cache = tmp_path / "sub" / "groups.json"

    groups = runtime.build_field_groups(SAMPLE_FIELDS, cache_path=cache)

    assert received["fields"] == SAMPLE_FIELDS
    assert groups[0]["name"] == "全項目"
    assert groups[0]["fields"] == ["タイトル", "URI", "概要"]
    saved = json.loads(cache.read_text(encoding="utf-8"))
    assert saved == {"signature": fields_signature(SAMPLE_FIELDS), "groups": generated}
    assert "field_groups: LLM で再生成 (1 groups)" in caplog.text


def test_build_field_groups_force_rebuild_ignores_cache(tmp_path, monkeypatch):
    """force_rebuild=True の場合は、署名が一致するキャッシュがあっても LLM で作り直すこと。"""
    monkeypatch.delenv(SKIP_ENV, raising=False)
    cache = tmp_path / "groups.json"
    _write_json(cache, {
        "signature": fields_signature(SAMPLE_FIELDS),
        "groups": [{"name": "キャッシュ", "fields": ["タイトル"]}],
    })
    monkeypatch.setattr(
        runtime, "generate_field_groups", lambda fields: [{"name": "新規", "fields": ["概要"]}],
    )

    groups = runtime.build_field_groups(SAMPLE_FIELDS, cache_path=cache, force_rebuild=True)

    assert [g["name"] for g in groups] == ["新規"]
    assert json.loads(cache.read_text(encoding="utf-8"))["groups"][0]["name"] == "新規"


def test_build_field_groups_falls_back_to_mechanical_on_llm_failure(tmp_path, monkeypatch, caplog):
    """LLM の呼び出しに失敗した場合は、エラーを記録し、xsd の階層でまとめたグループを返すこと（キャッシュは作らない）。"""
    caplog.set_level(logging.ERROR, logger=LOGGER)
    monkeypatch.delenv(SKIP_ENV, raising=False)

    def failing_generate(fields):
        raise RuntimeError("throttled")

    monkeypatch.setattr(runtime, "generate_field_groups", failing_generate)
    cache = tmp_path / "groups.json"

    groups = runtime.build_field_groups(SAMPLE_FIELDS, cache_path=cache)

    assert [g["name"] for g in groups] == ["引用情報", "保管情報", "調査情報"]
    assert groups[0]["fields_str"] == "- **タイトル**: 調査の名称"
    assert "LLM 呼び出し失敗 (throttled)" in caplog.text
    assert not cache.exists()


# --- _build_field_groups_mechanical / _classify_group_key -----------------------------


def test_mechanical_grouping_of_all_fields_follows_xsd_hierarchy():
    """34 項目を、stdyDscr 直下の階層（引用情報・保管情報・調査情報・調査方法・データアクセス・関連資料）にまとめること。"""
    fields = [{"name": name, "ddi": path} for _no, name, path, _leaf, _desc in FIELDS]

    groups = runtime._build_field_groups_mechanical(fields)

    assert [g["name"] for g in groups] == ["引用情報", "保管情報", "調査情報", "調査方法", "データアクセス", "関連資料"]
    assert [len(g["fields"]) for g in groups] == [12, 1, 8, 8, 3, 2]
    assert groups[1]["fields"] == ["URI"]
    assert sum(len(g["fields"]) for g in groups) == 34


def test_mechanical_grouping_uses_key_as_label_for_unknown_hierarchy():
    """ラベルの決まっていない階層は、階層の名前（DDI パスがなければ「その他」）をそのままグループ名にすること。"""
    fields = [
        {"name": "A", "ddi": "docDscr->citation"},
        {"name": "B"},
        {"name": "C", "ddi": "stdyDscr"},
        {"name": "D", "ddi": "docDscr->x"},
    ]

    groups = runtime._build_field_groups_mechanical(fields)

    assert groups == [
        {"name": "docDscr", "fields": ["A", "D"]},
        {"name": "その他", "fields": ["B"]},
        {"name": "stdyDscr", "fields": ["C"]},
    ]


@pytest.mark.parametrize(
    ("ddi_path", "expected"),
    [
        ("stdyDscr->method->dataColl->collMode", "method"),
        ("stdyDscr", "stdyDscr"),
        ("holdings", "holdings"),
        ("", "その他"),
        ("->", "その他"),
        ("->stdyDscr->dataAccs", "dataAccs"),
    ],
)
def test_classify_group_key(ddi_path, expected):
    """DDI パスから、stdyDscr 直下の要素名（stdyDscr 以外で始まる場合は先頭の要素名）を分類のキーにすること。"""
    assert runtime._classify_group_key(ddi_path) == expected
