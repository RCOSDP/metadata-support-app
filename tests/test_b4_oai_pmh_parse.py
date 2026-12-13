"""oai_pmh_wrapper のレコード解析（oai_dc・JPCOAR 1.0/2.0）の単体テスト。

OAI-PMH の record 要素をテストの中で組み立て、項目名（日本語）ごとの値に変換されることを確かめる。
値はすべて架空のもの。
"""
from xml.etree import ElementTree as ET

import pytest

from metadata_support.wrappers.literature.oai_pmh_wrapper import (
    JPCOAR2_NS,
    JPCOAR_NS,
    NS,
    _parse_jpcoar_record,
    _parse_oai_dc_record,
)

OAI = NS["oai"]
IDENTIFIER = "oai:example.org:00000001"


def make_record(metadata: str | None = None, *, status: str | None = None, header: bool = True) -> ET.Element:
    """OAI-PMH の record 要素を作る。metadata は metadata 要素の中身（None なら metadata 要素を作らない）。"""
    parts = []
    if header:
        status_attr = f' status="{status}"' if status else ""
        parts.append(f"<header{status_attr}><identifier>{IDENTIFIER}</identifier></header>")
    if metadata is not None:
        parts.append(f"<metadata>{metadata}</metadata>")
    return ET.fromstring(f'<record xmlns="{OAI}">{"".join(parts)}</record>')


def oai_dc(body: str) -> str:
    return f'<oai_dc:dc xmlns:oai_dc="{NS["oai_dc"]}" xmlns:dc="{NS["dc"]}">{body}</oai_dc:dc>'


def jpcoar(body: str, ns: dict = JPCOAR_NS) -> str:
    return (
        f'<jpcoar:jpcoar xmlns:jpcoar="{ns["jpcoar"]}" xmlns:dc="{ns["dc"]}" '
        f'xmlns:dcterms="{ns["dcterms"]}" xmlns:datacite="{ns["datacite"]}">{body}</jpcoar:jpcoar>'
    )


def expected_text(fields: dict) -> str:
    return "\n".join(f"{k}: {v}" for k, v in fields.items())


# ── _parse_oai_dc_record ─────────────────────────────────
def test_parse_oai_dc_record_maps_all_fields():
    """oai_dc の各要素を項目名に対応付け、複数値は「; 」でつなぎ、text に「項目名: 値」を 1 行ずつ並べること。"""
    rec = _parse_oai_dc_record(make_record(oai_dc(
        '<dc:title xml:lang="en">Fictional Survey</dc:title>'
        '<dc:title xml:lang="ja">架空生活調査2099</dc:title>'
        "<dc:creator>架空研究会</dc:creator>"
        '<dc:creator xml:lang="ja">架空太郎</dc:creator>'
        '<dc:creator xml:lang="en">Taro Kaku</dc:creator>'
        "<dc:subject>社会</dc:subject>"
        "<dc:subject>生活</dc:subject>"
        "<dc:description>架空の生活についての調査</dc:description>"
        "<dc:coverage>2099年</dc:coverage>"
        "<dc:date>2099-04-01</dc:date>"
        "<dc:publisher>架空データアーカイブ</dc:publisher>"
        "<dc:type>dataset</dc:type>"
        "<dc:rights>利用には申請が必要</dc:rights>"
        "<dc:identifier>https://example.org/records/1</dc:identifier>"
        "<dc:identifier>EX-0001</dc:identifier>"
    )))

    fields = {
        "タイトル": "架空生活調査2099",
        "作成者": "架空研究会; 架空太郎",
        "トピック": "社会; 生活",
        "概要": "架空の生活についての調査",
        "対象時期": "2099年",
        "調査日": "2099-04-01",
        "配布者": "架空データアーカイブ",
        "データタイプ": "dataset",
        "権利情報": "利用には申請が必要",
        "URI": "https://example.org/records/1; EX-0001",
    }
    assert rec == {
        "id": IDENTIFIER,
        "title": "架空生活調査2099",
        "text": expected_text(fields),
        "fields": fields,
    }
    assert list(rec["fields"]) == list(fields)


def test_parse_oai_dc_record_with_title_only():
    """タイトルしかないレコードでは、fields はタイトルだけになり、値のない項目は含めないこと。"""
    rec = _parse_oai_dc_record(make_record(oai_dc("<dc:title>架空調査</dc:title>")))
    assert rec["fields"] == {"タイトル": "架空調査"}
    assert rec["text"] == "タイトル: 架空調査"


def test_parse_oai_dc_record_truncates_abstract_only_in_text():
    """text の中の概要だけを 500 文字に切り詰め、fields の概要と他の項目は切り詰めないこと。"""
    abstract = "概" * 600
    rights = "権" * 600
    rec = _parse_oai_dc_record(make_record(oai_dc(
        f"<dc:title>架空調査</dc:title><dc:description>{abstract}</dc:description><dc:rights>{rights}</dc:rights>"
    )))
    assert rec["fields"]["概要"] == abstract
    assert rec["text"].splitlines() == [
        "タイトル: 架空調査",
        f"概要: {'概' * 500}",
        f"権利情報: {rights}",
    ]


@pytest.mark.parametrize(
    "record",
    [
        pytest.param(make_record(oai_dc("<dc:title>架空調査</dc:title>"), header=False), id="no_header"),
        pytest.param(make_record(oai_dc("<dc:title>架空調査</dc:title>"), status="deleted"), id="deleted"),
        pytest.param(make_record(None), id="no_metadata"),
        pytest.param(make_record(""), id="no_dc"),
        pytest.param(make_record(oai_dc("<dc:creator>架空研究会</dc:creator>")), id="no_title"),
        pytest.param(make_record(oai_dc("<dc:title>  </dc:title>")), id="blank_title"),
    ],
)
def test_parse_oai_dc_record_returns_none(record):
    """header・metadata・oai_dc:dc がない場合、削除済みの場合、タイトルが空の場合は None を返すこと。"""
    assert _parse_oai_dc_record(record) is None


# ── _parse_jpcoar_record ─────────────────────────────────
JPCOAR_FULL_BODY = (
    '<dc:title xml:lang="en">Fictional Survey 2099</dc:title>'
    '<dc:title xml:lang="ja">架空生活調査2099</dc:title>'
    '<dcterms:alternative xml:lang="ja">架空調査</dcterms:alternative>'
    '<dcterms:alternative xml:lang="en">FS2099</dcterms:alternative>'
    # 作成者：名前の空・名前要素なしは除く
    "<jpcoar:creator><jpcoar:creatorName>架空研究会</jpcoar:creatorName></jpcoar:creator>"
    "<jpcoar:creator><jpcoar:creatorName> </jpcoar:creatorName></jpcoar:creator>"
    "<jpcoar:creator><jpcoar:affiliation/></jpcoar:creator>"
    "<jpcoar:creator><jpcoar:creatorName>架空太郎</jpcoar:creatorName></jpcoar:creator>"
    # 配布者：contributorType が Distributor のものだけ。publisher は使わない
    '<jpcoar:contributor contributorType="Distributor"><jpcoar:contributorName>架空データ配布機関</jpcoar:contributorName></jpcoar:contributor>'
    '<jpcoar:contributor contributorType="Distributor"><jpcoar:contributorName/></jpcoar:contributor>'
    '<jpcoar:contributor contributorType="Distributor"></jpcoar:contributor>'
    '<jpcoar:contributor contributorType="DataCollector"><jpcoar:contributorName>架空調査会社</jpcoar:contributorName></jpcoar:contributor>'
    "<dc:publisher>使われない出版者</dc:publisher>"
    # 研究助成機関・研究費番号：重複と空を除く
    "<jpcoar:fundingReference><jpcoar:funderName>架空財団</jpcoar:funderName>"
    "<datacite:awardNumber>AW-0001</datacite:awardNumber></jpcoar:fundingReference>"
    "<jpcoar:fundingReference><jpcoar:funderName>架空財団</jpcoar:funderName><jpcoar:funderName/>"
    "<jpcoar:funderName>架空基金</jpcoar:funderName><datacite:awardNumber>AW-0001</datacite:awardNumber>"
    "<datacite:awardNumber/><datacite:awardNumber>AW-0002</datacite:awardNumber></jpcoar:fundingReference>"
    '<jpcoar:subject xml:lang="ja">社会</jpcoar:subject>'
    '<jpcoar:subject xml:lang="en">Society</jpcoar:subject>'
    "<jpcoar:subject>生活</jpcoar:subject>"
    # 概要・回収率：最初のものを採用。その他の種別と空は使わない
    '<datacite:description descriptionType="Other">その他の説明</datacite:description>'
    '<datacite:description descriptionType="Abstract"> </datacite:description>'
    '<datacite:description descriptionType="Abstract">概要その1</datacite:description>'
    '<datacite:description descriptionType="Abstract">概要その2</datacite:description>'
    '<datacite:description descriptionType="Response Rate">60.0%</datacite:description>'
    '<datacite:description descriptionType="Response Rate">50.0%</datacite:description>'
    "<datacite:description>種別なしの説明</datacite:description>"
    '<dcterms:temporal xml:lang="ja">2099年</dcterms:temporal>'
    "<dcterms:temporal>2099-01/2099-03</dcterms:temporal>"
    # 調査日：最初の Issued
    '<datacite:date dateType="Created">2098-12-01</datacite:date>'
    '<datacite:date dateType="Issued">2099-04-01</datacite:date>'
    '<datacite:date dateType="Issued">2099-05-01</datacite:date>'
    "<datacite:geoLocation><datacite:geoLocationPlace>架空県</datacite:geoLocationPlace>"
    "<datacite:geoLocationPlace/></datacite:geoLocation>"
    "<datacite:geoLocation><datacite:geoLocationPlace>架空市</datacite:geoLocationPlace></datacite:geoLocation>"
    "<jpcoar:resourceType>dataset</jpcoar:resourceType>"
    "<dc:type>使われない種別</dc:type>"
    '<dc:rights xml:lang="ja">利用には申請が必要</dc:rights>'
    "<dc:rights>CC BY 4.0</dc:rights>"
    "<datacite:version>1.0</datacite:version>"
    "<dcterms:accessRights>restricted access</dcterms:accessRights>"
    # URI・データファイル URI・関連情報：重複と空を除く
    '<jpcoar:identifier identifierType="URI">https://example.org/records/1</jpcoar:identifier>'
    '<jpcoar:identifier identifierType="DOI">10.99999/example.1</jpcoar:identifier>'
    '<jpcoar:identifier identifierType="URI">https://example.org/records/1</jpcoar:identifier>'
    "<jpcoar:identifier/>"
    "<jpcoar:file><jpcoar:URI>https://example.org/files/1.csv</jpcoar:URI>"
    "<jpcoar:URI>https://example.org/files/1.csv</jpcoar:URI></jpcoar:file>"
    "<jpcoar:file><jpcoar:URI/><jpcoar:URI>https://example.org/files/2.pdf</jpcoar:URI></jpcoar:file>"
    "<jpcoar:relation><jpcoar:relatedTitle>架空関連調査A</jpcoar:relatedTitle>"
    "<jpcoar:relatedTitle>架空関連調査A</jpcoar:relatedTitle></jpcoar:relation>"
    "<jpcoar:relation><jpcoar:relatedTitle/><jpcoar:relatedTitle>架空関連文献B</jpcoar:relatedTitle></jpcoar:relation>"
)

JPCOAR_FULL_FIELDS = {
    "タイトル": "架空生活調査2099",
    "その他のタイトル": "架空調査",
    "作成者": "架空研究会; 架空太郎",
    "研究助成機関": "架空財団; 架空基金",
    "研究費番号": "AW-0001; AW-0002",
    "配布者": "架空データ配布機関",
    "権利情報": "利用には申請が必要; CC BY 4.0",
    "バージョン情報": "1.0",
    "URI": "https://example.org/records/1; 10.99999/example.1",
    "トピック": "社会; 生活",
    "概要": "概要その1",
    "対象時期": "2099年; 2099-01/2099-03",
    "調査日": "2099-04-01",
    "対象地域": "架空県; 架空市",
    "データタイプ": "dataset",
    "回収率": "60.0%",
    "アクセス権": "restricted access",
    "データファイルURI": "https://example.org/files/1.csv; https://example.org/files/2.pdf",
    "関連情報": "架空関連調査A; 架空関連文献B",
}


def test_parse_jpcoar_record_maps_all_fields():
    """JPCOAR 1.0 の各要素を項目名に対応付け、空の値と重複を除き、決まった順で fields と text を作ること。"""
    rec = _parse_jpcoar_record(make_record(jpcoar(JPCOAR_FULL_BODY)))

    assert rec["id"] == IDENTIFIER
    assert rec["title"] == "架空生活調査2099"
    assert rec["fields"] == JPCOAR_FULL_FIELDS
    assert list(rec["fields"]) == list(JPCOAR_FULL_FIELDS)
    assert rec["text"] == expected_text(JPCOAR_FULL_FIELDS)


def test_parse_jpcoar_record_with_jpcoar2_namespace():
    """ns=JPCOAR2_NS を渡すと JPCOAR 2.0 の名前空間のレコードを解析し、既定（1.0）の名前空間では解析しないこと。"""
    record = make_record(jpcoar(JPCOAR_FULL_BODY, ns=JPCOAR2_NS))

    rec = _parse_jpcoar_record(record, ns=JPCOAR2_NS)
    assert rec["fields"] == JPCOAR_FULL_FIELDS
    assert _parse_jpcoar_record(record) is None


def test_parse_jpcoar_record_with_title_only():
    """タイトルしかないレコードでは、fields はタイトルだけになり、値のない項目は含めないこと。"""
    rec = _parse_jpcoar_record(make_record(jpcoar("<dc:title>架空調査</dc:title>")))
    assert rec == {
        "id": IDENTIFIER,
        "title": "架空調査",
        "text": "タイトル: 架空調査",
        "fields": {"タイトル": "架空調査"},
    }


def test_parse_jpcoar_record_uses_publisher_without_distributor():
    """Distributor の contributor がない場合は、dc:publisher を配布者にすること。"""
    rec = _parse_jpcoar_record(make_record(jpcoar(
        "<dc:title>架空調査</dc:title>"
        '<jpcoar:contributor contributorType="DataCollector"><jpcoar:contributorName>架空調査会社</jpcoar:contributorName></jpcoar:contributor>'
        "<dc:publisher>架空データアーカイブ</dc:publisher>"
    )))
    assert rec["fields"]["配布者"] == "架空データアーカイブ"


@pytest.mark.parametrize(
    "body, expected",
    [
        pytest.param("<dc:type>dataset</dc:type>", "dataset", id="no_resourceType"),
        pytest.param("<jpcoar:resourceType/><dc:type>dataset</dc:type>", "dataset", id="empty_resourceType"),
        pytest.param("<jpcoar:resourceType> survey </jpcoar:resourceType>", "survey", id="resourceType"),
        pytest.param("<jpcoar:resourceType/>", None, id="none"),
    ],
)
def test_parse_jpcoar_record_data_type(body, expected):
    """データタイプは jpcoar:resourceType を優先し、値がなければ dc:type を使い、どちらもなければ項目を作らないこと。"""
    rec = _parse_jpcoar_record(make_record(jpcoar(f"<dc:title>架空調査</dc:title>{body}")))
    assert rec["fields"].get("データタイプ") == expected


@pytest.mark.parametrize(
    "body, expected",
    [
        pytest.param(
            '<datacite:description descriptionType="abstract">概要（2.0 の小文字）</datacite:description>',
            "概要（2.0 の小文字）",
            id="lowercase_abstract",
        ),
        pytest.param(
            '<datacite:description descriptionType=" ABSTRACT ">概要（空白付き）</datacite:description>',
            "概要（空白付き）",
            id="padded_abstract",
        ),
        pytest.param(
            "<datacite:description>種別なしの説明</datacite:description>"
            "<datacite:description>2 つ目の種別なしの説明</datacite:description>",
            "種別なしの説明",
            id="untyped_only",
        ),
        pytest.param(
            '<datacite:description descriptionType="Other">その他の説明</datacite:description>',
            None,
            id="other_only",
        ),
    ],
)
def test_parse_jpcoar_record_abstract(body, expected):
    """descriptionType を大小文字・前後の空白を無視して判定し、Abstract がなければ種別なしの最初の説明を概要にすること。"""
    rec = _parse_jpcoar_record(make_record(jpcoar(f"<dc:title>架空調査</dc:title>{body}")))
    assert rec["fields"].get("概要") == expected


def test_parse_jpcoar_record_abstract_overrides_untyped_description():
    """種別なしの説明の後に Abstract がある場合は、Abstract の値を概要にすること（ソースのコメントの仕様）。"""
    rec = _parse_jpcoar_record(make_record(jpcoar(
        "<dc:title>架空調査</dc:title>"
        "<datacite:description>種別なしの説明</datacite:description>"
        '<datacite:description descriptionType="Abstract">正式な概要</datacite:description>'
    )))
    assert rec["fields"]["概要"] == "正式な概要"


@pytest.mark.parametrize(
    "body",
    [
        pytest.param('<datacite:date dateType="Created">2098-12-01</datacite:date>', id="no_issued"),
        pytest.param('<datacite:date dateType="Issued"/>', id="empty_issued"),
    ],
)
def test_parse_jpcoar_record_without_issued_date(body):
    """dateType が Issued の日付がない、または値が空の場合は、調査日を作らないこと。"""
    rec = _parse_jpcoar_record(make_record(jpcoar(f"<dc:title>架空調査</dc:title>{body}")))
    assert "調査日" not in rec["fields"]


def test_parse_jpcoar_record_truncates_abstract_only_in_text():
    """text の中の概要だけを 500 文字に切り詰め、fields の概要は切り詰めないこと。"""
    abstract = "概" * 600
    rec = _parse_jpcoar_record(make_record(jpcoar(
        f'<dc:title>架空調査</dc:title><datacite:description descriptionType="Abstract">{abstract}</datacite:description>'
    )))
    assert rec["fields"]["概要"] == abstract
    assert rec["text"] == f"タイトル: 架空調査\n概要: {'概' * 500}"


@pytest.mark.parametrize(
    "record",
    [
        pytest.param(make_record(jpcoar("<dc:title>架空調査</dc:title>"), header=False), id="no_header"),
        pytest.param(make_record(jpcoar("<dc:title>架空調査</dc:title>"), status="deleted"), id="deleted"),
        pytest.param(make_record(None), id="no_metadata"),
        pytest.param(make_record(oai_dc("<dc:title>架空調査</dc:title>")), id="no_jpcoar"),
        pytest.param(make_record(jpcoar("<jpcoar:subject>社会</jpcoar:subject>")), id="no_title"),
    ],
)
def test_parse_jpcoar_record_returns_none(record):
    """header・metadata・jpcoar:jpcoar がない場合、削除済みの場合、タイトルがない場合は None を返すこと。"""
    assert _parse_jpcoar_record(record) is None
