"""exporters/weko_tsv.py（WEKO3 一括登録用 TSV〈アイテムタイプ JDCat(22)〉の作成）の単体テスト。"""
import logging
from datetime import date

import pytest

from metadata_support.exporters import weko_tsv
from metadata_support.exporters.weko_tsv import (
    ITEM_ACCESS_E,
    ITEM_ALT_TITLE,
    ITEM_COLL_DATE,
    ITEM_COLL_METHOD_J,
    ITEM_CONTENT_FILE,
    ITEM_CREATOR,
    ITEM_DATA_TYPE_J,
    ITEM_DEPOSITOR,
    ITEM_DISTRIBUTOR,
    ITEM_FUND,
    ITEM_GEO_J,
    ITEM_PUBLISHER,
    ITEM_RELATED_PUBL,
    ITEM_RELATED_STUDY,
    ITEM_RIGHTS,
    ITEM_SAMPLING_J,
    ITEM_SAMPLING_RATE,
    ITEM_STUDY_ID,
    ITEM_SUMMARY,
    ITEM_TEXT,
    ITEM_TIME_PERIOD,
    ITEM_TITLE,
    ITEM_TOPIC_E,
    ITEM_TOPIC_J,
    ITEM_UNIT_J,
    ITEM_UNIVERSE,
    ITEM_VERSION,
    LABEL_ROW,
    PATH_ROW,
    TEMPLATE_PATH,
    _build_values,
    _expand_columns,
    _Values,
    build_weko_tsv,
    load_template,
)

CONV_DATE = date(2026, 12, 2)
LOGGER = "metadata_support.exporters.weko_tsv"

FIXED_VALUES = {
    ".publish_status": "private",
    ".edit_mode": "Keep",
    ".metadata.pubdate": "2026-12-02",
    ".metadata.item_1591171125745.resourcetype": "dataset",
    ".metadata.item_1591171125745.resourceuri": "http://purl.org/coar/resource_type/c_ddb1",
}

# 34 項目すべてに値がある、架空の生成結果
FULL_VALUES = {
    "タイトル": "架空社会意識調査2020",
    "その他のタイトル": "Fictional Social Attitude Survey 2020; 架空調査2020",
    "作成者": "架空大学社会学研究室; 山田太郎",
    "研究助成機関": "架空学術振興会",
    "研究費番号": "JP25000001; JP25000002",
    "整理番号": "FAKE0001",
    "編集者": "架空大学社会学研究室",
    "配布者": "架空データアーカイブ",
    "寄託者": "架空大学社会学研究室",
    "権利情報": "架空ライセンス",
    "バージョン情報": "1.0",
    "引用上の注意": "利用時は https://doi.org/10.99999/fake-0001 を引用すること。",
    "URI": "https://example.org/fake/1; https://example.org/fake/2",
    "トピック": "人口移動; 架空トピック",
    "概要": "全国の成人の生活意識を把握する架空の調査。",
    "対象時期": "2020-01-10/2020-02-20",
    "調査日": "2020年1月10日～2020年2月20日",
    "対象地域": "日本（全国）",
    "観察単位": "個人",
    "母集団": "全国の20歳以上の男女",
    "データタイプ": "量的調査",
    "時間的設計": "横断調査",
    "データ収集者": "架空リサーチ株式会社",
    "サンプリング方法": "層化二段無作為抽出法",
    "調査方法": "個別面接法; 留置法",
    "調査機器": "調査票",
    "ウェイト": "なし",
    "クリーニング処理": "論理チェック",
    "回収率": "65.2%",
    "アクセス権": "制約付きアクセス",
    "データファイルURI": "https://example.org/fake/data",
    "利用条件": "学術目的に限る",
    "関連情報": "架空報告書 (https://example.org/fake/report.pdf)",
    "関連文献": "山田太郎 (2021) 架空の論文. 架空学会誌; 架空の書籍",
}


def _results(values: dict) -> list[dict]:
    return [{"no": i, "name": name, "ddi": "", "value": value} for i, (name, value) in enumerate(values.items(), 1)]


def _values(**fields) -> dict[str, str]:
    """固定値を除いた、列パス→値の辞書を返す。"""
    data = _build_values(_results(fields), CONV_DATE)
    return {k: v for k, v in data.items() if k not in FIXED_VALUES}


def _p(item_id: str, idx: int, sub: str) -> str:
    return f".metadata.{item_id}[{idx}].{sub}"


# ── load_template ──
def test_load_template_default():
    """既定のテンプレートを読み込み、#ItemType 行・列のパス・列ラベルを含む見出し行を返すこと。"""
    header = load_template()
    assert TEMPLATE_PATH.is_file()
    assert header[0][0] == "#ItemType"
    assert header[PATH_ROW][0] == "#.id"
    assert header[LABEL_ROW][0] == "#ID"
    assert len(header[PATH_ROW]) == len(header[LABEL_ROW])
    assert header[-1] != [""]


@pytest.mark.parametrize("trailing", ["\n", ""])
def test_load_template_from_path(tmp_path, trailing):
    """指定したファイルを読み込み、末尾の改行の有無にかかわらず同じ行のリストを返すこと。"""
    path = tmp_path / "template.tsv"
    path.write_text("#ItemType\tX\n#.id\t.a\n#ID\tA" + trailing, encoding="utf-8")
    assert load_template(path) == [["#ItemType", "X"], ["#.id", ".a"], ["#ID", "A"]]
    assert load_template(str(path)) == [["#ItemType", "X"], ["#.id", ".a"], ["#ID", "A"]]


# ── _Values ──
def test_values_set_skips_empty_and_sanitizes():
    """空の値は登録せず、値のタブ・改行は半角空白に置き換えて登録すること。"""
    v = _Values()
    v.set(".a", "")
    v.set(".b", "  \n ")
    v.set(".c", "1行目\n2行目\t")
    v.item("item_1", 2, "sub", "値")
    assert v.data == {".c": "1行目 2行目", ".metadata.item_1[2].sub": "値"}


# ── _build_values ──
def test_build_values_fixed_values_only_when_empty():
    """すべての項目が「該当なし」の場合は、固定値（非公開・Keep・公開日・資源タイプ）だけを返すこと。"""
    results = _results({name: "該当なし" for name in FULL_VALUES})
    assert _build_values(results, CONV_DATE) == FIXED_VALUES


def test_build_values_title_and_alternative_titles():
    """タイトルは [0] に、その他のタイトルは値ごとに [n] に、それぞれ値から判定した言語コードとともに設定すること。"""
    vals = _values(タイトル="架空調査", その他のタイトル="Fictional Survey Title; 架空の別名")
    assert vals == {
        _p(ITEM_TITLE, 0, "subitem_title"): "架空調査",
        _p(ITEM_TITLE, 0, "subitem_title_language"): "ja",
        _p(ITEM_ALT_TITLE, 0, "subitem_alternative_title"): "Fictional Survey Title",
        _p(ITEM_ALT_TITLE, 0, "subitem_alternative_title_language"): "en",
        _p(ITEM_ALT_TITLE, 1, "subitem_alternative_title"): "架空の別名",
        _p(ITEM_ALT_TITLE, 1, "subitem_alternative_title_language"): "ja",
    }


def test_build_values_study_ids_with_distributor_and_doi():
    """整理番号は配布者（先頭）を付与機関とし、引用上の注意中の DOI は付与機関「DOI」として後ろに追加すること。言語中立の値はレコードの主言語にすること。"""
    vals = _values(
        タイトル="架空調査",
        整理番号="FAKE0001; FAKE0002",
        配布者="架空アーカイブ; 架空センター",
        引用上の注意="doi:10.99999/fake を引用",
    )
    assert vals[_p(ITEM_STUDY_ID, 0, "subitem_1586156939407")] == "FAKE0001"
    assert vals[_p(ITEM_STUDY_ID, 0, "subitem_1586311767281")] == "ja"
    assert vals[_p(ITEM_STUDY_ID, 0, "subitem_1591256665864")] == "架空アーカイブ"
    assert vals[_p(ITEM_STUDY_ID, 1, "subitem_1586156939407")] == "FAKE0002"
    assert vals[_p(ITEM_STUDY_ID, 1, "subitem_1591256665864")] == "架空アーカイブ"
    assert vals[_p(ITEM_STUDY_ID, 2, "subitem_1586156939407")] == "10.99999/fake"
    assert vals[_p(ITEM_STUDY_ID, 2, "subitem_1591256665864")] == "DOI"


def test_build_values_study_ids_without_distributor_or_doi():
    """配布者がない場合は付与機関を空欄にし、DOI がない場合は DOI の調査番号を追加しないこと。"""
    vals = _values(整理番号="FAKE0001", 引用上の注意="架空研究所の名称を記載すること")
    assert vals[_p(ITEM_STUDY_ID, 0, "subitem_1586156939407")] == "FAKE0001"
    assert vals[_p(ITEM_STUDY_ID, 0, "subitem_1586311767281")] == "en"
    assert _p(ITEM_STUDY_ID, 0, "subitem_1591256665864") not in vals
    assert not any(k.startswith(f".metadata.{ITEM_STUDY_ID}[1]") for k in vals)


def test_build_values_creators():
    """作成者は値ごとに名前と言語を設定し、組織名と判定できる場合だけ名前タイプ「Organizational」を付けること。"""
    vals = _values(作成者="架空大学社会学研究室; 山田太郎")
    assert vals == {
        _p(ITEM_CREATOR, 0, "creatorNames[0].creatorName"): "架空大学社会学研究室",
        _p(ITEM_CREATOR, 0, "creatorNames[0].creatorNameLang"): "ja",
        _p(ITEM_CREATOR, 0, "creatorNames[0].creatorNameType"): "Organizational",
        _p(ITEM_CREATOR, 1, "creatorNames[0].creatorName"): "山田太郎",
        _p(ITEM_CREATOR, 1, "creatorNames[0].creatorNameLang"): "ja",
    }


def test_build_values_publisher_distributor_depositor():
    """編集者は出版者に、配布者は Distributor に、寄託者は Depositor に、値ごとに言語とともに設定すること。"""
    vals = _values(編集者="架空編集委員会", 配布者="Fictional Data Archive", 寄託者="架空寄託者")
    assert vals == {
        _p(ITEM_PUBLISHER, 0, "subitem_publisher"): "架空編集委員会",
        _p(ITEM_PUBLISHER, 0, "subitem_publisher_language"): "ja",
        _p(ITEM_DISTRIBUTOR, 0, "subitem_1591320918354"): "Distributor",
        _p(ITEM_DISTRIBUTOR, 0, "subitem_1592369405220"): "Fictional Data Archive",
        _p(ITEM_DISTRIBUTOR, 0, "subitem_1592369407829"): "en",
        _p(ITEM_DEPOSITOR, 0, "subitem_1602143328410"): "架空寄託者",
        _p(ITEM_DEPOSITOR, 0, "subitem_1602143330068"): "ja",
    }


@pytest.mark.parametrize(
    ("rights", "conditions", "expected"),
    [
        ("架空ライセンス", "学術目的に限る", ["架空ライセンス", "学術目的に限る"]),
        ("同じ文", "同じ文", ["同じ文"]),
        ("該当なし", "学術目的に限る", ["学術目的に限る"]),
        ("架空ライセンス", "該当なし", ["架空ライセンス"]),
    ],
)
def test_build_values_rights(rights, conditions, expected):
    """権利情報と利用条件は、同じ文なら 1 つにまとめ、異なれば権利情報 [0]・[1] として設定すること。"""
    vals = _values(権利情報=rights, 利用条件=conditions)
    got = [vals[_p(ITEM_RIGHTS, i, "subitem_rights")] for i in range(len(expected))]
    assert got == expected
    assert _p(ITEM_RIGHTS, len(expected), "subitem_rights") not in vals
    assert vals[_p(ITEM_RIGHTS, 0, "subitem_rights_language")] == "ja"


def test_build_values_funding():
    """研究助成機関と研究費番号を組にして Fund Agency[n] に設定し、機関名がない組には言語を設定しないこと。"""
    vals = _values(研究助成機関="架空財団; Fictional Science Foundation", 研究費番号="G-001")
    name = "subitem_1591282476079[0]"
    assert vals == {
        _p(ITEM_FUND, 0, f"{name}.subitem_1592367160950"): "架空財団",
        _p(ITEM_FUND, 0, f"{name}.subitem_1592462961468"): "ja",
        _p(ITEM_FUND, 0, "subitem_1591282477038.subitem_1592367183821"): "G-001",
        _p(ITEM_FUND, 1, f"{name}.subitem_1592367160950"): "Fictional Science Foundation",
        _p(ITEM_FUND, 1, f"{name}.subitem_1592462961468"): "en",
    }
    vals = _values(研究費番号="G-001")
    assert vals == {_p(ITEM_FUND, 0, "subitem_1591282477038.subitem_1592367183821"): "G-001"}


def test_build_values_version_and_citation_text():
    """バージョン情報は Version[0] に、引用上の注意は テキスト[0] に、言語とともに設定すること。"""
    vals = _values(バージョン情報="第2版", 引用上の注意="架空研究所の名称を記載すること")
    assert vals == {
        _p(ITEM_VERSION, 0, "subitem_1591254914934"): "第2版",
        _p(ITEM_VERSION, 0, "subitem_1591254915406"): "ja",
        _p(ITEM_TEXT, 0, "subitem_text_language"): "ja",
        _p(ITEM_TEXT, 0, "subitem_text_value"): "架空研究所の名称を記載すること",
    }


def test_build_values_topics():
    """CESSDA にあるトピックは日本語・英語の両方に統制語彙の情報を付けて設定し、ない語は日本語の値だけを設定すること。"""
    vals = _values(トピック="架空トピック; 人口移動")
    assert vals == {
        _p(ITEM_TOPIC_J, 0, "subitem_1591258818994"): "架空トピック",
        _p(ITEM_TOPIC_J, 0, "subitem_1591258819866"): "ja",
        _p(ITEM_TOPIC_J, 1, "subitem_1591258818994"): "人口移動",
        _p(ITEM_TOPIC_J, 1, "subitem_1591258819866"): "ja",
        _p(ITEM_TOPIC_J, 1, "subitem_1591258820315"): "CESSDATopic",
        _p(ITEM_TOPIC_J, 1, "subitem_1591258820754"):
            "https://vocabularies.cessda.eu/urn/urn:ddi:int.cessda.cv:TopicClassification",
        _p(ITEM_TOPIC_J, 1, "subitem_1591258821194"): "Other",
        _p(ITEM_TOPIC_E, 0, "subitem_1591259686465"): "Migration",
        _p(ITEM_TOPIC_E, 0, "subitem_1591259687137"): "en",
        _p(ITEM_TOPIC_E, 0, "subitem_1591259687617"): "CESSDATopic",
        _p(ITEM_TOPIC_E, 0, "subitem_1591259688049"):
            "https://vocabularies.cessda.eu/urn/urn:ddi:int.cessda.cv:TopicClassification",
        _p(ITEM_TOPIC_E, 0, "subitem_1591259688513"): "Other",
    }


def test_build_values_topic_english_label_uses_japanese_label():
    """英語ラベルで生成されたトピックも、日本語の欄には CESSDA の日本語ラベルを設定すること。"""
    vals = _values(トピック="Migration")
    assert vals[_p(ITEM_TOPIC_J, 0, "subitem_1591258818994")] == "人口移動"
    assert vals[_p(ITEM_TOPIC_E, 0, "subitem_1591259686465")] == "Migration"


def test_build_values_summary():
    """概要は Summary DDI[0] に、言語と記述タイプ「Abstract」とともに設定すること。"""
    vals = _values(概要="架空の調査の概要")
    assert vals == {
        _p(ITEM_SUMMARY, 0, "subitem_1551255577890"): "架空の調査の概要",
        _p(ITEM_SUMMARY, 0, "subitem_1551255592625"): "ja",
        _p(ITEM_SUMMARY, 0, "subitem_1551255637472"): "Abstract",
    }


@pytest.mark.parametrize(
    ("field", "item_id", "sub_value", "sub_kind"),
    [
        ("対象時期", ITEM_TIME_PERIOD, "subitem_1592383206099", "subitem_1592383207234"),
        ("調査日", ITEM_COLL_DATE, "subitem_1594611548575", "subitem_1594611552366"),
    ],
)
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2020-01-10/2020-02-20", [("2020-01-10", "start"), ("2020-02-20", "end")]),
        ("2020年4月", [("2020-04", "start"), ("2020-04", "end")]),
        ("../2020-02-20", [("2020-02-20", "end")]),
        ("2020-01-10/..", [("2020-01-10", "start")]),
        ("該当なし", []),
    ],
)
def test_build_values_periods(field, item_id, sub_value, sub_kind, value, expected):
    """対象時期・調査日は開始と終了に分け、値のあるものだけを [0] から順に種別（start/end）とともに設定すること。"""
    vals = _values(**{field: value})
    got = [(vals[_p(item_id, i, sub_value)], vals[_p(item_id, i, sub_kind)]) for i in range(len(expected))]
    assert got == expected
    assert len(vals) == 2 * len(expected)


def test_build_values_survey_design_fields():
    """対象地域・観察単位・母集団・データタイプ・サンプリング方法・調査方法・回収率を、それぞれの欄に設定すること。"""
    vals = _values(
        対象地域="日本（全国）",
        観察単位="個人; 世帯",
        母集団="全国の成人",
        データタイプ="量的調査",
        サンプリング方法="層化二段無作為抽出法",
        調査方法="個別面接法; 留置法",
        回収率="65.2%",
    )
    assert vals == {
        _p(ITEM_GEO_J, 0, "subitem_1603960211179"): "日本（全国）",
        _p(ITEM_GEO_J, 0, "subitem_1603960230666"): "ja",
        _p(ITEM_UNIT_J, 0, "subitem_1591260766940"): "個人",
        _p(ITEM_UNIT_J, 0, "subitem_1591260767605"): "ja",
        _p(ITEM_UNIT_J, 1, "subitem_1591260766940"): "世帯",
        _p(ITEM_UNIT_J, 1, "subitem_1591260767605"): "ja",
        _p(ITEM_UNIVERSE, 0, "subitem_1596608974429"): "全国の成人",
        _p(ITEM_UNIVERSE, 0, "subitem_1596608975087"): "ja",
        _p(ITEM_DATA_TYPE_J, 0, "subitem_1591178723921"): "量的調査",
        _p(ITEM_DATA_TYPE_J, 0, "subitem_1591178724426"): "ja",
        _p(ITEM_SAMPLING_J, 0, "subitem_1591178872873"): "層化二段無作為抽出法",
        _p(ITEM_SAMPLING_J, 0, "subitem_1591178873359"): "ja",
        _p(ITEM_COLL_METHOD_J, 0, "subitem_1587459190791"): "個別面接法",
        _p(ITEM_COLL_METHOD_J, 0, "subitem_1587459200372"): "ja",
        _p(ITEM_COLL_METHOD_J, 1, "subitem_1587459190791"): "留置法",
        _p(ITEM_COLL_METHOD_J, 1, "subitem_1587459200372"): "ja",
        _p(ITEM_SAMPLING_RATE, 0, "subitem_1596609826487"): "65.2%",
        # 言語中立の値は、レコードの主言語（タイトル・概要がないため en）にする
        _p(ITEM_SAMPLING_RATE, 0, "subitem_1596609827068"): "en",
    }


def test_build_values_access_rights(caplog):
    """アクセス権は COAR の英語ラベルと URI を Access E に設定し、対応しない値は飛ばして警告をログに残すこと。"""
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        vals = _values(アクセス権="不明な権利; オープンアクセス")
    assert vals == {
        _p(ITEM_ACCESS_E, 0, "subitem_1522650717957"): "en",
        _p(ITEM_ACCESS_E, 0, "subitem_1522650727486"): "open access",
        _p(ITEM_ACCESS_E, 0, "subitem_1522651041219"): "http://purl.org/coar/access_right/c_abf2",
    }
    assert "WEKO_TSV_UNKNOWN_ACCESS_RIGHT | value=不明な権利" in caplog.messages


def test_build_values_related_info():
    """関連情報は名称と URL に分け、名称があれば名称と言語を、URL があれば URL と種別「URI」を設定すること。"""
    vals = _values(関連情報="架空報告書 (https://example.org/r.pdf); https://example.org/only-url; 名称のみの資料")
    title = "subitem_1591282133676[0]"
    url = "subitem_1592384097524"
    assert vals == {
        _p(ITEM_RELATED_STUDY, 0, f"{title}.subitem_1592383512395"): "架空報告書",
        _p(ITEM_RELATED_STUDY, 0, f"{title}.subitem_1592383527694"): "ja",
        _p(ITEM_RELATED_STUDY, 0, f"{url}.subitem_1592384631145"): "https://example.org/r.pdf",
        _p(ITEM_RELATED_STUDY, 0, f"{url}.subitem_1592384631850"): "URI",
        _p(ITEM_RELATED_STUDY, 1, f"{url}.subitem_1592384631145"): "https://example.org/only-url",
        _p(ITEM_RELATED_STUDY, 1, f"{url}.subitem_1592384631850"): "URI",
        _p(ITEM_RELATED_STUDY, 2, f"{title}.subitem_1592383512395"): "名称のみの資料",
        _p(ITEM_RELATED_STUDY, 2, f"{title}.subitem_1592383527694"): "ja",
    }


def test_build_values_related_publications_and_uri():
    """関連文献は文献情報全体をタイトルに、URI は公開の本文 URL（ラベルも同じ URL）に設定すること。"""
    vals = _values(関連文献="Yamada, T. (2021) Fictional Paper", URI="https://example.org/fake/1")
    title = "subitem_1591282556350[0]"
    assert vals == {
        _p(ITEM_RELATED_PUBL, 0, f"{title}.subitem_1592383876755"): "Yamada, T. (2021) Fictional Paper",
        _p(ITEM_RELATED_PUBL, 0, f"{title}.subitem_1592383877507"): "en",
        _p(ITEM_CONTENT_FILE, 0, "accessrole"): "open_access",
        _p(ITEM_CONTENT_FILE, 0, "url.label"): "https://example.org/fake/1",
        _p(ITEM_CONTENT_FILE, 0, "url.url"): "https://example.org/fake/1",
    }


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        ({"タイトル": "架空調査"}, "ja"),
        ({"タイトル": "Fictional Survey"}, "en"),
        ({"タイトル": "Fictional Survey", "概要": "架空の概要"}, "ja"),
    ],
)
def test_build_values_neutral_values_follow_record_language(record, expected):
    """数値など言語中立の値の言語コードは、タイトル・概要のどちらかに日本語があれば ja、なければ en にすること。"""
    vals = _values(**record, 回収率="65.2%")
    assert vals[_p(ITEM_SAMPLING_RATE, 0, "subitem_1596609827068")] == expected


# ── _expand_columns ──
MINI_HEADER = [
    ["#ItemType", "Fake(1)", "https://example.org/schema"],
    [
        "#.id", ".publish_status",
        ".metadata.item_1[0].title", ".metadata.item_1[0].lang",
        ".metadata.item_2[0].name[0].value",
        ".edit_mode",
    ],
    ["#ID", ".PUBLISH_STATUS", "タイトル[0].タイトル", "タイトル[0].言語", "作成者[0].名前[0].値", "Keep"],
    ["#", "", "Allow Multiple", "", "Allow Multiple", "Required"],
]


def test_expand_columns_without_repeats_returns_same_header():
    """2 件目以降の値がない場合は、見出し行を変えずに返すこと。"""
    values = {".metadata.item_1[0].title": "t", ".publish_status": "private"}
    assert _expand_columns(MINI_HEADER, values) == MINI_HEADER


def test_expand_columns_duplicates_repeated_groups():
    """2 件目以降の値がある繰り返し項目は、[0] の列群を複製して [1]・[2]… を直後に挿入し、パスとラベルの番号を付け替えること。"""
    values = {
        ".metadata.item_1[2].title": "t3",
        ".metadata.item_2[1].name[0].value": "n2",
    }
    expanded = _expand_columns(MINI_HEADER, values)
    assert expanded[0] == MINI_HEADER[0]
    assert expanded[PATH_ROW] == [
        "#.id", ".publish_status",
        ".metadata.item_1[0].title", ".metadata.item_1[0].lang",
        ".metadata.item_1[1].title", ".metadata.item_1[1].lang",
        ".metadata.item_1[2].title", ".metadata.item_1[2].lang",
        ".metadata.item_2[0].name[0].value",
        ".metadata.item_2[1].name[0].value",
        ".edit_mode",
    ]
    assert expanded[LABEL_ROW] == [
        "#ID", ".PUBLISH_STATUS",
        "タイトル[0].タイトル", "タイトル[0].言語",
        "タイトル[1].タイトル", "タイトル[1].言語",
        "タイトル[2].タイトル", "タイトル[2].言語",
        "作成者[0].名前[0].値",
        "作成者[1].名前[0].値",
        "Keep",
    ]
    assert expanded[3] == [
        "#", "", "Allow Multiple", "", "Allow Multiple", "", "Allow Multiple", "",
        "Allow Multiple", "Allow Multiple", "Required",
    ]


def test_expand_columns_group_at_end_of_row():
    """行の最後の列が繰り返し項目の列群でも、複製した列群を末尾に追加すること。"""
    header = [
        ["#ItemType", "Fake(1)", "https://example.org/schema"],
        ["#.id", ".metadata.item_9[0].url"],
        ["#ID", "URL[0]"],
    ]
    expanded = _expand_columns(header, {".metadata.item_9[1].url": "u"})
    assert expanded[PATH_ROW] == ["#.id", ".metadata.item_9[0].url", ".metadata.item_9[1].url"]
    assert expanded[LABEL_ROW] == ["#ID", "URL[0]", "URL[1]"]


# ── build_weko_tsv ──
def _parse(text: str) -> list[list[str]]:
    assert text.endswith("\n")
    return [line.split("\t") for line in text[:-1].split("\n")]


def test_build_weko_tsv_full_results(caplog):
    """34 項目すべてに値がある生成結果を、テンプレートの見出し行と値の 1 行からなる TSV にし、すべての値を対応する列に出力すること。"""
    results = _results(FULL_VALUES)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        text = build_weko_tsv(results, conversion_date=CONV_DATE)
    assert not [m for m in caplog.messages if m.startswith("WEKO_TSV_")]

    rows = _parse(text)
    header = load_template()
    assert len(rows) == len(header) + 1
    assert rows[0] == header[0]
    paths, data = rows[PATH_ROW], rows[-1]
    assert len(data) == len(paths)
    assert len(set(paths)) == len(paths)
    written = {p: v for p, v in zip(paths, data) if v}
    assert written == _build_values(results, CONV_DATE)
    # その他のタイトルの [1] の列群は、[0] の列群の直後に挿入される
    alt0 = [i for i, p in enumerate(paths) if p.startswith(f".metadata.{ITEM_ALT_TITLE}[0]")]
    alt1 = [i for i, p in enumerate(paths) if p.startswith(f".metadata.{ITEM_ALT_TITLE}[1]")]
    assert alt1 and alt1[0] == alt0[-1] + 1
    assert rows[LABEL_ROW][alt1[0]].startswith("その他のタイトル[1]")


def test_build_weko_tsv_empty_results():
    """生成結果がない場合は、固定値だけを持つ値の行を出力し、見出し行はテンプレートのままにすること。"""
    rows = _parse(build_weko_tsv([], conversion_date=CONV_DATE))
    header = load_template()
    assert rows[:-1] == header
    written = {p: v for p, v in zip(rows[PATH_ROW], rows[-1]) if v}
    assert written == FIXED_VALUES


def test_build_weko_tsv_uses_today_by_default(monkeypatch):
    """変換日を省略した場合は、今日の日付を公開日にすること。"""

    class _FakeDate(date):
        @classmethod
        def today(cls):
            return cls(2030, 4, 1)

    monkeypatch.setattr(weko_tsv, "date", _FakeDate)
    rows = _parse(build_weko_tsv([]))
    written = dict(zip(rows[PATH_ROW], rows[-1]))
    assert written[".metadata.pubdate"] == "2030-04-01"


def test_build_weko_tsv_warns_unmapped_paths(tmp_path, caplog):
    """テンプレートに列がない値は出力せず、そのパスを警告としてログに残すこと。"""
    template = tmp_path / "template.tsv"
    template.write_text(
        "#ItemType\tFake(1)\n"
        "#.id\t.publish_status\t.metadata.item_1551264308487[0].subitem_title\n"
        "#ID\t.PUBLISH_STATUS\tタイトル[0].タイトル\n",
        encoding="utf-8",
    )
    results = _results({"タイトル": "架空調査"})
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        text = build_weko_tsv(results, conversion_date=CONV_DATE, template_path=template)
    assert _parse(text)[-1] == ["", "private", "架空調査"]
    warnings = [m for m in caplog.messages if m.startswith("WEKO_TSV_UNMAPPED_PATHS")]
    assert len(warnings) == 1
    assert ".edit_mode" in warnings[0]
    assert ".metadata.item_1551264308487[0].subitem_title_language" in warnings[0]
