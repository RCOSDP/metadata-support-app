"""exporters/value_parsers.py（生成値の分解・正規化）の単体テスト。"""
import pytest

from metadata_support.exporters.value_parsers import (
    _split_slash_range,
    clean_value,
    detect_language,
    detect_record_language,
    doi_to_url,
    extract_doi,
    has_japanese,
    has_latin_words,
    is_iso_date,
    kaken_grant_url,
    looks_like_organization,
    normalize_date,
    pair_funding,
    parse_date_range,
    parse_related_info,
    results_to_map,
    sanitize_cell,
    split_multi,
)


# ── clean_value / sanitize_cell / split_multi ──
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, ""),
        ("", ""),
        ("該当なし", ""),
        ("  該当なし ", ""),
        ("  架空調査 ", "架空調査"),
        (2020, "2020"),
    ],
)
def test_clean_value(value, expected):
    """値を文字列にして前後の空白を除き、空・「該当なし」は空文字にすること。"""
    assert clean_value(value) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (None, ""),
        ("", ""),
        ("a\tb\r\nc\n", "a b c"),
        ("  前後の空白  ", "前後の空白"),
    ],
)
def test_sanitize_cell(text, expected):
    """タブ・改行を半角空白に置き換え、前後の空白を除くこと。空の値は空文字にすること。"""
    assert sanitize_cell(text) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("A; B；C", ["A", "B", "C"]),
        ("A;; 該当なし; A; B\tX;", ["A", "B X"]),
        ("単一の値", ["単一の値"]),
        ("該当なし", []),
        (None, []),
        (" ; ", []),
    ],
)
def test_split_multi(value, expected):
    """半角・全角の「;」で分け、空の要素・「該当なし」・重複を除いた順序どおりのリストにすること。"""
    assert split_multi(value) == expected


# ── 日付 ──
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2015", "2015"),
        ("2015-1", "2015-01"),
        ("2015/12", "2015-12"),
        ("2015.3", "2015-03"),
        ("2015-1-31", "2015-01-31"),
        ("2015/01/05", "2015-01-05"),
        ("2015年", "2015"),
        ("2015年4月", "2015-04"),
        ("2015年4月1日", "2015-04-01"),
        (" 2015 年 4 月 ", "2015-04"),
    ],
)
def test_normalize_date(text, expected):
    """年・年月・年月日の各表記（-・/・. 区切り、「年月日」表記）を ISO 8601 の形にすること。"""
    assert normalize_date(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2015-13", "2015-13"),
        ("2015年0月", "2015年0月"),
        ("2015-01-32", "2015-01-32"),
        ("2015年1月0日", "2015年1月0日"),
        ("令和2年", "令和2年"),
        (" 平成 27 年度\n", "平成 27 年度"),
    ],
)
def test_normalize_date_returns_input_when_invalid(text, expected):
    """月・日が範囲外の場合や解釈できない表記は、前後の空白を除いた入力をそのまま返すこと。"""
    assert normalize_date(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2015", True),
        ("2015-01", True),
        ("2015-01-31", True),
        ("2015-1", False),
        ("2015/01/31", False),
        ("", False),
        (None, False),
    ],
)
def test_is_iso_date(text, expected):
    """ISO 8601 の年・年月・年月日の形式かどうかを判定すること。"""
    assert is_iso_date(text) is expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2015/2016", ["2015", "2016"]),
        ("2015-01-31/2015-07-26", ["2015-01-31", "2015-07-26"]),
        ("2015-01-31/..", ["2015-01-31", ".."]),
        ("../2015", ["..", "2015"]),
        ("2015/1", ["2015/1"]),
        ("2015/1/31", ["2015/1/31"]),
        ("2015/1/2015/7", ["2015/1", "2015/7"]),
        ("2015/1/31/2015/7/26", ["2015/1/31", "2015/7/26"]),
        ("2015-01/2015/7", ["2015-01", "2015/7"]),
        ("2015-01/1/2015/7", ["2015-01/1", "2015/7"]),
        ("2015/1/31/2015/7", ["2015/1/31", "2015/7"]),
        ("x/y/z", ["x/y/z"]),
    ],
)
def test_split_slash_range(text, expected):
    """区間を区切る「/」と日付の中の「/」を区別し、開始と終了に分けること（単一の日付は分けないこと）。"""
    assert _split_slash_range(text) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2015-01-31/2015-07-26", ("2015-01-31", "2015-07-26")),
        ("2015/1/31; 2015-07-26;", ("2015-01-31", "2015-07-26")),
        ("2015-01-31～2015-07-26", ("2015-01-31", "2015-07-26")),
        ("2015年1月〜2015年3月", ("2015-01", "2015-03")),
        ("2015~2016", ("2015", "2016")),
        ("2015", ("2015", "2015")),
        ("2015/1/31", ("2015-01-31", "2015-01-31")),
        ("2015; 該当なし; 2016; 2017", ("2015", "2017")),
        ("../2015-07-26", ("", "2015-07-26")),
        ("2015-01-31/..", ("2015-01-31", "")),
        ("～2015", ("", "2015")),
        ("2015～", ("2015", "")),
    ],
)
def test_parse_date_range(value, expected):
    """期間の各表記（ISO 8601 の区間、「開始; 終了;」、「～」区切り、単一の値、開区間）を (開始, 終了) に分けて正規化すること。"""
    assert parse_date_range(value) == expected


@pytest.mark.parametrize("value", [None, "", "該当なし", ";", " ; 該当なし ;"])
def test_parse_date_range_empty(value):
    """値がない場合（空・「該当なし」・区切りのみ）は ("", "") を返すこと。"""
    assert parse_date_range(value) == ("", "")


# ── URL・DOI・関連情報 ──
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("https://doi.org/10.12345/abc.def.", "10.12345/abc.def"),
        ("http://dx.doi.org/10.12345/xyz)", "10.12345/xyz"),
        ("本データを利用する際は doi: 10.99999/fake-01 を引用すること。", "10.99999/fake-01"),
        ("DOI:10.99999/FAKE、を記載", "10.99999/FAKE"),
        ("引用時は架空研究所の名称を記載すること", ""),
        ("該当なし", ""),
        (None, ""),
    ],
)
def test_extract_doi(text, expected):
    """文字列中の DOI（URL 形式または doi: 形式）を「10.xxxx/...」の形で取り出し、末尾の句読点を除くこと。なければ空文字を返すこと。"""
    assert extract_doi(text) == expected


@pytest.mark.parametrize(("doi", "expected"), [("10.1/x", "https://doi.org/10.1/x"), ("", "")])
def test_doi_to_url(doi, expected):
    """DOI を https://doi.org/ の URL にし、空の場合は空文字を返すこと。"""
    assert doi_to_url(doi) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("架空調査A (https://example.org/a)", [("架空調査A", "https://example.org/a")]),
        ("架空調査B（https://example.org/b）", [("架空調査B", "https://example.org/b")]),
        ("架空調査C https://example.org/c", [("架空調査C", "https://example.org/c")]),
        ("名称: https://example.org/e.", [("名称", "https://example.org/e")]),
        ("https://example.org/d", [("", "https://example.org/d")]),
        ("URL のない資料", [("URL のない資料", "")]),
        (
            "資料1 (https://example.org/1); 資料2",
            [("資料1", "https://example.org/1"), ("資料2", "")],
        ),
        ("該当なし", []),
    ],
)
def test_parse_related_info(value, expected):
    """関連情報の各形式（名称 (URL)、名称（URL）、名称 URL、URL のみ、名称のみ）を (名称, URL) に分けること。"""
    assert parse_related_info(value) == expected


# ── 研究費番号 ──
@pytest.mark.parametrize(
    ("grant_no", "expected"),
    [
        ("JP25000001", "https://kaken.nii.ac.jp/grant/KAKENHI-PROJECT-25000001/"),
        ("19H05634", "https://kaken.nii.ac.jp/grant/KAKENHI-PROJECT-19H05634/"),
        (" jp19h05634 ", "https://kaken.nii.ac.jp/grant/KAKENHI-PROJECT-19H05634/"),
        ("JPMJCR0000", ""),
        ("123", ""),
        ("", ""),
        (None, ""),
    ],
)
def test_kaken_grant_url(grant_no, expected):
    """科研費の課題番号（先頭の JP は任意、大文字・小文字を問わない）からだけ KAKEN の URL を作ること。"""
    assert kaken_grant_url(grant_no) == expected


@pytest.mark.parametrize(
    ("funders", "grants", "expected"),
    [
        ("機関A; 機関B", "G1; G2", [("機関A", "G1"), ("機関B", "G2")]),
        ("機関A", "G1; G2; G3", [("機関A", "G1"), ("機関A", "G2"), ("機関A", "G3")]),
        ("機関A; 機関B", "G1", [("機関A", "G1"), ("機関B", "")]),
        ("該当なし", "G1; G2", [("", "G1"), ("", "G2")]),
        ("機関A", "該当なし", [("機関A", "")]),
        (None, None, []),
    ],
)
def test_pair_funding(funders, grants, expected):
    """研究助成機関と研究費番号を組にすること（件数が同じなら順に、機関が 1 件なら各番号に同じ機関、足りない側は空欄）。"""
    assert pair_funding(funders, grants) == expected


# ── 文字種・組織名 ──
@pytest.mark.parametrize(
    ("text", "expected"),
    [("社会調査", True), ("ひらがな", True), ("ｶﾀｶﾅ", True), ("Survey 2020", False), ("", False), (None, False)],
)
def test_has_japanese(text, expected):
    """かな・漢字（半角カナを含む）を含むかどうかを判定すること。"""
    assert has_japanese(text) is expected


@pytest.mark.parametrize(
    ("text", "min_words", "expected"),
    [
        ("JSPS KAKENHI", 2, True),
        ("JGSS-2010", 2, False),
        ("JGSS-2010", 1, True),
        ("a b c", 2, False),
        (None, 2, False),
    ],
)
def test_has_latin_words(text, min_words, expected):
    """英字だけからなる 2 文字以上の単語が、指定数以上あるかどうかを判定すること。"""
    assert has_latin_words(text, min_words=min_words) is expected


@pytest.mark.parametrize(
    ("text", "default", "expected"),
    [
        ("架空の社会調査", "en", "ja"),
        ("Fictional Social Survey", "ja", "en"),
        ("JGSS-2010", "ja", "ja"),
        ("10.99999/fake", "en", "en"),
    ],
)
def test_detect_language(text, default, expected):
    """日本語の文字があれば ja、英単語が 2 つ以上あれば en、どちらでもなければ既定の言語を返すこと。"""
    assert detect_language(text, default) == expected


def test_detect_language_default_is_en():
    """既定の言語を指定しない場合、言語中立の値は en とすること。"""
    assert detect_language("12345") == "en"


@pytest.mark.parametrize(
    ("texts", "expected"),
    [
        (("Fictional Survey", "架空の概要"), "ja"),
        (("Fictional Survey", "Abstract"), "en"),
        (("Fictional Survey", None), "en"),
        ((), "en"),
    ],
)
def test_detect_record_language(texts, expected):
    """タイトル・概要などのいずれかに日本語の文字があれば ja、なければ en を返すこと。"""
    assert detect_record_language(*texts) == expected


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("架空大学社会学研究室", True),
        ("Fictional Research Institute", True),
        ("（株）架空リサーチ", True),
        ("山田太郎", False),
        ("Taro Yamada", False),
        ("", False),
        (None, False),
    ],
)
def test_looks_like_organization(name, expected):
    """組織を表す語を含む名前を組織名と判定し、それ以外（個人名など）は False とすること。"""
    assert looks_like_organization(name) is expected


# ── results_to_map ──
def test_results_to_map():
    """生成結果のリストを {項目名: 値} にし、値がない・「該当なし」の項目は空文字にすること。"""
    results = [
        {"no": 1, "name": "タイトル", "value": " 架空調査 "},
        {"no": 2, "name": "その他のタイトル", "value": "該当なし"},
        {"no": 3, "name": "作成者"},
        {"no": 4, "name": "研究助成機関", "value": None},
    ]
    assert results_to_map(results) == {"タイトル": "架空調査", "その他のタイトル": "", "作成者": "", "研究助成機関": ""}
