"""生成項目の定義（ddi_schema/xsd_parser.py）の単体テスト。

FIELDS（34 項目の定義）と、DDI-Codebook の xsd から英語の説明を抽出する extract_english_descriptions を確かめる。
xsd はテストの中で作る最小限の合成データを使う。
"""
from metadata_support.ddi_schema.xsd_parser import FIELDS, _normalize, extract_english_descriptions


def _element(leaf: str, title: str | None, description: str | None) -> str:
    """DDI-Codebook の xsd と同じ形の要素宣言（タイトル・説明は省略可）を作る。"""
    parts = [f'<xs:element name="{leaf}" type="simpleTextType">', "<xs:annotation><xs:documentation>"]
    if title is not None:
        parts.append(f'<xhtml:h1 class="element_title">{title}</xhtml:h1>')
    if description is not None:
        parts.append(f'<xhtml:div class="description">{description}</xhtml:div>')
    parts.append("</xs:documentation></xs:annotation>")
    parts.append("</xs:element>")
    return "\n".join(parts)


# --- FIELDS ---------------------------------------------------------------------------


def test_fields_defines_34_items_in_order():
    """FIELDS は No.1〜34 の 34 項目を番号順に持ち、項目名と末端の要素名が重複しないこと。"""
    assert [f[0] for f in FIELDS] == list(range(1, 35))
    names = [f[1] for f in FIELDS]
    assert len(set(names)) == 34
    assert len({f[3] for f in FIELDS}) == 34
    assert names[0] == "タイトル" and names[-1] == "関連文献"


def test_fields_leaf_matches_end_of_ddi_path():
    """各項目の末端の要素名は、DDI パスの最後の要素と一致すること。"""
    for _no, name, path, leaf, desc in FIELDS:
        assert path.split("->")[-1] == leaf, name
        assert desc, name


# --- extract_english_descriptions ----------------------------------------------------


def test_extract_returns_title_and_description_for_found_element():
    """要素宣言が見つかった項目は、タイトルと説明文を（タグと余分な空白を除いて）返すこと。"""
    xsd = "<xs:schema>\n" + _element(
        "titl", "Title", "Full <xhtml:b>title</xhtml:b>\n   of the   study.",
    ) + "\n</xs:schema>"

    result = extract_english_descriptions(xsd)

    rec = result["タイトル"]
    assert rec == {
        "no": 1,
        "ddi_path": "stdyDscr->citation->titlStmt->titl",
        "leaf": "titl",
        "current_desc": "調査名",
        "en_title": "Title",
        "en_description": "Full title of the study.",
    }


def test_extract_marks_missing_elements_with_error():
    """要素宣言が見つからない項目は、タイトル・説明文を空にし、error を付けること。"""
    result = extract_english_descriptions("<xs:schema></xs:schema>")

    assert list(result) == [f[1] for f in FIELDS]
    for name, rec in result.items():
        assert rec["error"] == "element declaration not found", name
        assert rec["en_title"] == "" and rec["en_description"] == ""


def test_extract_leaves_empty_when_title_or_description_absent():
    """要素宣言はあるがタイトル・説明文の片方がない場合は、ない方を空文字にし、error は付けないこと。"""
    xsd = "\n".join([
        _element("titl", "Title", None),
        _element("altTitl", None, "Alternative title."),
        _element("AuthEnty", None, None),
    ])

    result = extract_english_descriptions(xsd)

    assert result["タイトル"]["en_title"] == "Title"
    assert result["タイトル"]["en_description"] == ""
    assert result["その他のタイトル"]["en_title"] == ""
    assert result["その他のタイトル"]["en_description"] == "Alternative title."
    assert result["作成者"]["en_title"] == "" and result["作成者"]["en_description"] == ""
    for name in ("タイトル", "その他のタイトル", "作成者"):
        assert "error" not in result[name]


def test_extract_matches_element_name_exactly():
    """要素名は完全一致で探し、名前が前方一致するだけの別の要素（titlStmt）を取り違えないこと。"""
    xsd = _element("titlStmt", "Title Statement", "Wrong.") + "\n" + _element("titl", "Title", "Right.")

    result = extract_english_descriptions(xsd)

    assert result["タイトル"]["en_title"] == "Title"
    assert result["タイトル"]["en_description"] == "Right."


# --- _normalize -----------------------------------------------------------------------


def test_normalize_strips_tags_and_collapses_whitespace():
    """タグを取り除き、改行・連続する空白を 1 つの空白にまとめ、前後の空白を除くこと。"""
    assert _normalize("  <p>A\n\n<b>B</b>\t C</p>  ") == "A B C"
    assert _normalize("") == ""
