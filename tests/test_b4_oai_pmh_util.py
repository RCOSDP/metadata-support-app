"""oai_pmh_wrapper の補助関数（表示名、GetRecord の URL、XML の要素からの値の取り出し）の単体テスト。

ネットワークには接続しない。XML はテストの中で作る最小限のもの（架空の値）を使う。
"""
from urllib.parse import parse_qs
from xml.etree import ElementTree as ET

import pytest

from metadata_support.wrappers.literature.oai_pmh_wrapper import (
    NS,
    OAI_REPOSITORIES,
    _get_all_text,
    _get_text,
    oai_getrecord_url,
    repository_display_name,
)


def dc_element(body: str) -> ET.Element:
    """dc 名前空間の要素を子に持つ要素を作る。"""
    return ET.fromstring(f'<root xmlns:dc="{NS["dc"]}">{body}</root>')


# ── repository_display_name ──────────────────────────────
@pytest.mark.parametrize(
    "key, expected",
    [
        ("CSRDA", "SSJDA"),
        ("JGSSDDS", "JGSSDDS"),
        ("RUDA", "RUDA"),
        ("JDCAT", "JDCAT"),
    ],
)
def test_repository_display_name_for_known_repository(key, expected):
    """display_name を持つリポジトリ（CSRDA）はその名前を、持たないリポジトリは内部の名前をそのまま返すこと。"""
    assert repository_display_name(key) == expected


def test_repository_display_name_for_unknown_key():
    """設定にないキーを渡した場合は、例外にせずキーをそのまま返すこと。"""
    assert repository_display_name("UNKNOWN_REPO") == "UNKNOWN_REPO"


# ── oai_getrecord_url ────────────────────────────────────
@pytest.mark.parametrize(
    "source, record_id, identifier",
    [
        ("JGSSDDS", "JGSSDDS:oai:example.org:00000001", "oai:example.org:00000001"),
        ("RUDA", "RUDA:oai:example.org:00000002", "oai:example.org:00000002"),
        ("CSRDA", "CSRDA:oai:example.org:00000003", "oai:example.org:00000003"),
        # JDCAT はリポジトリ名を前置しない OAI 識別子そのもの
        ("JDCAT", "oai:example.org:00000004", "oai:example.org:00000004"),
        # 別のリポジトリ名が付いている場合は取り除かない
        ("RUDA", "CSRDA:oai:example.org:00000005", "CSRDA:oai:example.org:00000005"),
    ],
)
def test_oai_getrecord_url_builds_getrecord_query(source, record_id, identifier):
    """リポジトリの URL に GetRecord の問い合わせを付けた URL を返し、先頭の「{リポジトリ名}:」だけを除いて識別子にすること。"""
    url = oai_getrecord_url(source, record_id)

    base, query = url.split("?", 1)
    assert base == OAI_REPOSITORIES[source]["url"]
    assert parse_qs(query) == {
        "verb": ["GetRecord"],
        "metadataPrefix": [OAI_REPOSITORIES[source]["metadata_prefix"]],
        "identifier": [identifier],
    }


def test_oai_getrecord_url_encodes_identifier():
    """識別子に含まれる「:」などの記号を URL エンコードすること。"""
    url = oai_getrecord_url("JGSSDDS", "JGSSDDS:oai:example.org:00000001")
    assert "identifier=oai%3Aexample.org%3A00000001" in url


@pytest.mark.parametrize(
    "source, record_id",
    [
        ("UNKNOWN_REPO", "oai:example.org:00000001"),
        ("", "JGSSDDS:oai:example.org:00000001"),
        ("JGSSDDS", ""),
        ("JDCAT", None),
    ],
)
def test_oai_getrecord_url_returns_none(source, record_id):
    """リポジトリが設定にない場合、または record_id が空の場合は None を返すこと。"""
    assert oai_getrecord_url(source, record_id) is None


# ── _get_text ────────────────────────────────────────────
def test_get_text_prefers_specified_language():
    """指定した言語の要素が後ろにあっても、その要素の値を前後の空白を除いて返すこと。"""
    el = dc_element(
        '<dc:title xml:lang="en">Fictional Survey</dc:title>'
        '<dc:title xml:lang="ja"> 架空生活調査 </dc:title>'
    )
    assert _get_text(el, "dc:title") == "架空生活調査"
    assert _get_text(el, "dc:title", lang="en") == "Fictional Survey"


def test_get_text_falls_back_to_first_element():
    """指定した言語の要素がない場合は、最初の要素の値を返すこと。"""
    el = dc_element(
        '<dc:title xml:lang="en">Fictional Survey</dc:title>'
        "<dc:title>言語指定なしのタイトル</dc:title>"
    )
    assert _get_text(el, "dc:title") == "Fictional Survey"


@pytest.mark.parametrize(
    "body",
    [
        "",                                   # 要素がない
        "<dc:creator>架空研究会</dc:creator>",  # 別の要素しかない
        '<dc:title xml:lang="ja"/>',          # 値が空（text が None）
        "<dc:title/>",                        # 言語指定なしで値が空
    ],
)
def test_get_text_returns_empty_string(body):
    """要素がない場合や、要素の値が空の場合は空文字列を返すこと。"""
    assert _get_text(dc_element(body), "dc:title") == ""


# ── _get_all_text ────────────────────────────────────────
def test_get_all_text_collects_specified_and_unspecified_language():
    """指定した言語と言語指定なしの値を出現順に集め、他の言語の値と空の値は除くこと。"""
    el = dc_element(
        '<dc:subject xml:lang="ja">社会</dc:subject>'
        '<dc:subject xml:lang="en">Society</dc:subject>'
        "<dc:subject> 生活 </dc:subject>"
        '<dc:subject xml:lang="ja">  </dc:subject>'
        "<dc:subject/>"
        '<dc:subject xml:lang="ja">意識</dc:subject>'
    )
    assert _get_all_text(el, "dc:subject") == ["社会", "生活", "意識"]


def test_get_all_text_with_other_language():
    """lang に別の言語を指定すると、その言語と言語指定なしの値を返すこと。"""
    el = dc_element(
        '<dc:subject xml:lang="ja">社会</dc:subject>'
        '<dc:subject xml:lang="en">Society</dc:subject>'
        "<dc:subject>生活</dc:subject>"
    )
    assert _get_all_text(el, "dc:subject", lang="en") == ["Society", "生活"]


def test_get_all_text_returns_empty_list_when_missing():
    """該当する要素がない場合は空のリストを返すこと。"""
    assert _get_all_text(dc_element("<dc:title>架空調査</dc:title>"), "dc:subject") == []
