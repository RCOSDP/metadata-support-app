"""exporters/vocab_maps.py（CESSDA トピック・COAR アクセス権の対応表）の単体テスト。"""
import pytest

from metadata_support.exporters.vocab_maps import (
    CESSDA_TOPIC_MAP_PATH,
    AccessRight,
    CessdaTopic,
    load_cessda_topic_map,
    lookup_access_right,
    lookup_cessda_topic,
)


@pytest.fixture
def clear_topic_cache():
    """対応表の読み込み結果のキャッシュを、テストの前後で消去する（別のファイルを読み込むテストのため）。"""
    load_cessda_topic_map.cache_clear()
    yield
    load_cessda_topic_map.cache_clear()


# ── load_cessda_topic_map ──
def test_load_default_map():
    """既定の対応表（input_documents/def_item/cessda_topic_map.csv）から、日本語ラベルをキーにした対応表を作ること。"""
    assert CESSDA_TOPIC_MAP_PATH.is_file()
    mapping = load_cessda_topic_map()
    assert mapping["人口移動"] == CessdaTopic(ja="人口移動", en="Migration", notation="Demography.Migration")
    assert all(t.ja and t.en and t.notation for t in mapping.values())


def test_load_map_skips_rows_without_english_or_notation(tmp_path, clear_topic_cache):
    """英語ラベル・notation のどちらかが空の行は対応表に含めず、値の前後の空白は除くこと。"""
    path = tmp_path / "map.csv"
    path.write_text(
        "ja,en,notation,note\n"
        " 架空トピック , Fictional topic , Fictional.Topic ,\n"
        "英語なし,,Fictional.NoEn,\n"
        "記号なし,No notation,,\n"
        ",No Japanese,Fictional.NoJa,\n",
        encoding="utf-8",
    )
    mapping = load_cessda_topic_map(str(path))
    assert mapping == {
        "架空トピック": CessdaTopic(ja="架空トピック", en="Fictional topic", notation="Fictional.Topic"),
    }


def test_load_map_is_cached():
    """同じ引数での読み込みは、キャッシュした同じ対応表を返すこと。"""
    assert load_cessda_topic_map() is load_cessda_topic_map()


# ── lookup_cessda_topic ──
@pytest.mark.parametrize("label", ["人口移動", " 人口移動 ", "Migration", "migration", "demography.migration"])
def test_lookup_cessda_topic_found(label):
    """日本語ラベル、英語ラベル・notation（大文字・小文字を区別しない）のいずれからも CESSDA の語を引けること。"""
    assert lookup_cessda_topic(label) == CessdaTopic(ja="人口移動", en="Migration", notation="Demography.Migration")


@pytest.mark.parametrize("label", ["架空のトピック", "", "   ", None])
def test_lookup_cessda_topic_not_found(label):
    """対応表にない語や空の値は None を返すこと。"""
    assert lookup_cessda_topic(label) is None


# ── lookup_access_right ──
@pytest.mark.parametrize(
    ("label", "uri"),
    [
        ("オープンアクセス", "http://purl.org/coar/access_right/c_abf2"),
        ("制約付きアクセス", "http://purl.org/coar/access_right/c_16ec"),
        ("メタデータのみ", "http://purl.org/coar/access_right/c_14cb"),
        ("エンバーゴ期間中", "http://purl.org/coar/access_right/c_f1cf"),
        (" Open Access ", "http://purl.org/coar/access_right/c_abf2"),
        ("restricted access", "http://purl.org/coar/access_right/c_16ec"),
    ],
)
def test_lookup_access_right_found(label, uri):
    """日本語の統制語彙と COAR の英語ラベル（大文字・小文字を区別しない）から COAR の語を引けること。"""
    access = lookup_access_right(label)
    assert isinstance(access, AccessRight)
    assert access.uri == uri
    assert access.label_en == access.label_en.lower()


@pytest.mark.parametrize("label", ["公開", "", None])
def test_lookup_access_right_not_found(label):
    """対応しない値や空の値は None を返すこと。"""
    assert lookup_access_right(label) is None
