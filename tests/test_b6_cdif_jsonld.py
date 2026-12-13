"""exporters/cdif_jsonld.py（CDIF Core 1.1 準拠の JSON-LD の作成）の単体テスト。"""
import json
import uuid
from datetime import date

import pytest

from metadata_support.exporters import cdif_jsonld
from metadata_support.exporters.cdif_jsonld import (
    CATALOG_RECORD_DESCRIPTION,
    CDIF_CORE_PROFILE,
    CONTEXT,
    DATA_CATALOG,
    _agent,
    _ddi_property_id,
    _is_pdf,
    _one_or_list,
    _org,
    _role,
    _typed_date,
    build_cdif_json_text,
    build_cdif_jsonld,
)
from metadata_support.ddi_schema.xsd_parser import FIELDS

CONV_DATE = date(2026, 12, 2)
FIXED_UUID = uuid.UUID("12345678-1234-5678-1234-567812345678")
DDI_PATHS = {name: ddi for _, name, ddi, *_ in FIELDS}


def _results(**values) -> list[dict]:
    return [
        {"no": i, "name": name, "ddi": DDI_PATHS.get(name, ""), "value": value}
        for i, (name, value) in enumerate(values.items(), 1)
    ]


def _build(**values) -> dict:
    return build_cdif_jsonld(_results(**values), conversion_date=CONV_DATE, uuid_factory=lambda: FIXED_UUID)


# ── 補助関数 ──
def test_org_and_role():
    """組織のノードと、役割名・関与者を持つ Role のノードを作ること。"""
    org = _org("架空研究所")
    assert org == {"@type": ["schema:Organization"], "schema:name": "架空研究所"}
    assert _role("Producer", org) == {
        "@type": ["schema:Role"], "schema:roleName": "Producer", "schema:contributor": org,
    }


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("架空大学社会学研究室", {"@type": ["schema:Organization"], "schema:name": "架空大学社会学研究室"}),
        ("山田太郎", {"schema:name": "山田太郎"}),
    ],
)
def test_agent(name, expected):
    """組織名と判定できる名前は Organization、できない名前は型なしのノードにすること。"""
    assert _agent(name) == expected


@pytest.mark.parametrize(("items", "expected"), [(["a"], "a"), (["a", "b"], ["a", "b"]), ([], [])])
def test_one_or_list(items, expected):
    """要素が 1 つならその要素を、それ以外はリストのまま返すこと。"""
    assert _one_or_list(items) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2020", {"@value": "2020", "@type": "xsd:gYear"}),
        ("2020-01", {"@value": "2020-01", "@type": "xsd:gYearMonth"}),
        ("2020-01-10", {"@value": "2020-01-10", "@type": "xsd:date"}),
        ("2020年度", "2020年度"),
    ],
)
def test_typed_date(value, expected):
    """ISO 8601 の年・年月・年月日は xsd の型付きリテラルにし、それ以外は文字列のまま返すこと。"""
    assert _typed_date(value) == expected


@pytest.mark.parametrize(
    ("ddi", "expected"),
    [
        ("stdyDscr->method->dataColl->collMode", "DDI-Codebook 2.5 stdyDscr/method/dataColl/collMode"),
        ("holdings", "DDI-Codebook 2.5 holdings"),
    ],
)
def test_ddi_property_id(ddi, expected):
    """DDI のパス（-> 区切り）を「/」区切りにし、DDI-Codebook 2.5 を前に付けること。"""
    assert _ddi_property_id(ddi) == expected


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://example.org/report.pdf", True),
        ("https://example.org/report.PDF?download=1", True),
        ("https://example.org/report.pdf#page=2", True),
        ("https://example.org/report.html", False),
        ("https://example.org/pdf/index", False),
    ],
)
def test_is_pdf(url, expected):
    """クエリ・フラグメントを除いたパスが .pdf（大文字・小文字を区別しない）で終わる URL を PDF と判定すること。"""
    assert _is_pdf(url) is expected


# ── @id と識別子 ──
def test_id_from_doi():
    """引用上の注意に DOI があれば、DOI の URL を @id・url とし、DOI の識別子を設定すること。"""
    doc = _build(引用上の注意="doi:10.99999/fake-1 を引用", URI="https://example.org/landing", 整理番号="FAKE0001")
    assert doc["@id"] == "https://doi.org/10.99999/fake-1"
    assert doc["schema:identifier"] == {
        "@id": "https://doi.org/10.99999/fake-1#doi",
        "@type": ["schema:PropertyValue"],
        "schema:propertyID": {"@id": "https://registry.identifiers.org/registry/doi"},
        "schema:value": "10.99999/fake-1",
        "schema:url": "https://doi.org/10.99999/fake-1",
    }
    # URI がある場合は、url は URI の先頭にする
    assert doc["schema:url"] == "https://example.org/landing"
    assert doc["schema:sameAs"] == ["https://example.org/landing"]


def test_url_from_doi_without_uri():
    """URI がなく DOI がある場合は、DOI の URL を url にすること。"""
    doc = _build(引用上の注意="https://doi.org/10.99999/fake-2")
    assert doc["schema:url"] == "https://doi.org/10.99999/fake-2"
    assert "schema:sameAs" not in doc


def test_id_from_uri():
    """DOI がなく URI がある場合は、URI の先頭を @id・url にし、すべての URI を sameAs にすること。"""
    doc = _build(URI="https://example.org/a; https://example.org/b")
    assert doc["@id"] == "https://example.org/a"
    assert doc["schema:url"] == "https://example.org/a"
    assert doc["schema:sameAs"] == ["https://example.org/a", "https://example.org/b"]


def test_id_generated_uuid():
    """DOI も URI もない場合は、生成した urn:uuid を @id と識別子にし、url は設定しないこと。"""
    doc = _build()
    assert doc["@id"] == f"urn:uuid:{FIXED_UUID}"
    assert doc["schema:identifier"] == f"urn:uuid:{FIXED_UUID}"
    assert "schema:url" not in doc


def test_default_uuid_factory_generates_random_ids():
    """uuid_factory を省略した場合は、呼び出しごとに異なる urn:uuid を生成すること。"""
    a = build_cdif_jsonld([], conversion_date=CONV_DATE)
    b = build_cdif_jsonld([], conversion_date=CONV_DATE)
    assert a["@id"].startswith("urn:uuid:")
    assert uuid.UUID(a["@id"].removeprefix("urn:uuid:"))
    assert a["@id"] != b["@id"]


def test_identifier_from_id_numbers_with_distributor():
    """DOI がない場合は、整理番号を配布者（先頭）をスキームとする識別子にし、2 件以上ならリストにすること。"""
    doc = _build(整理番号="FAKE0001; FAKE0002", 配布者="架空アーカイブ; 架空センター")
    assert doc["schema:identifier"] == [
        {"@type": ["schema:PropertyValue"], "schema:propertyID": "架空アーカイブ", "schema:value": "FAKE0001"},
        {"@type": ["schema:PropertyValue"], "schema:propertyID": "架空アーカイブ", "schema:value": "FAKE0002"},
    ]


def test_identifier_from_single_id_number_without_distributor():
    """配布者がない場合はスキームを「整理番号」とし、1 件なら識別子をリストにしないこと。"""
    doc = _build(整理番号="FAKE0001")
    assert doc["schema:identifier"] == {
        "@type": ["schema:PropertyValue"], "schema:propertyID": "整理番号", "schema:value": "FAKE0001",
    }


# ── タイトル・概要・バージョン ──
def test_titles_description_version():
    """タイトルを name、その他のタイトルを alternateName、概要を description、バージョン情報を version にすること。"""
    doc = _build(
        タイトル="架空調査\t2020",
        その他のタイトル="Fictional Survey; 架空の別名",
        概要="架空の\n概要",
        バージョン情報="1.0",
    )
    assert doc["schema:name"] == "架空調査 2020"
    assert doc["schema:alternateName"] == ["Fictional Survey", "架空の別名"]
    assert doc["schema:description"] == "架空の 概要"
    assert doc["schema:version"] == "1.0"


def test_minimal_document_when_all_values_are_empty():
    """すべての項目が「該当なし」の場合は、@context・@id・@type・識別子・更新日・メタデータレコードだけを出力すること。"""
    doc = build_cdif_jsonld(
        _results(**{name: "該当なし" for name in DDI_PATHS}),
        conversion_date=CONV_DATE,
        uuid_factory=lambda: FIXED_UUID,
    )
    assert set(doc) == {
        "@context", "@id", "@type", "schema:identifier", "schema:dateModified", "schema:subjectOf",
    }


# ── アクセス条件 ──
@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (
            {"利用条件": "学術目的に限る", "権利情報": "架空ライセンス", "アクセス権": "オープンアクセス"},
            ["学術目的に限る", {"@id": "http://purl.org/coar/access_right/c_abf2"}],
        ),
        ({"権利情報": "架空ライセンス"}, ["架空ライセンス"]),
        ({"アクセス権": "不明な権利"}, ["不明な権利"]),
    ],
)
def test_conditions_of_access(values, expected):
    """利用条件（なければ権利情報）の文と、アクセス権の COAR の URI（対応しない値は文字列のまま）を conditionsOfAccess にすること。"""
    assert _build(**values)["schema:conditionsOfAccess"] == expected


def test_no_conditions_of_access():
    """利用条件・権利情報・アクセス権がない場合は conditionsOfAccess を出力しないこと。"""
    assert "schema:conditionsOfAccess" not in _build(タイトル="架空調査")


# ── トピック ──
def test_keywords():
    """CESSDA にあるトピックは日本語・英語のラベルと notation を持つ skos:Concept に、ない語は文字列にすること。"""
    doc = _build(トピック="人口移動; 架空トピック")
    assert doc["schema:keywords"] == [
        {
            "@type": ["skos:Concept"],
            "skos:prefLabel": [
                {"@value": "人口移動", "@language": "ja"},
                {"@value": "Migration", "@language": "en"},
            ],
            "skos:notation": "Demography.Migration",
            "skos:inScheme": {"@id": "https://vocabularies.cessda.eu/vocabulary/TopicClassification"},
        },
        "架空トピック",
    ]


# ── 作成者・関与者・出版者・提供者 ──
def test_creators_keep_order():
    """作成者を順序を保つ @list にし、組織名は Organization、個人名は型なしのノードにすること。"""
    doc = _build(作成者="架空大学社会学研究室; 山田太郎")
    assert doc["schema:creator"] == {"@list": [
        {"@type": ["schema:Organization"], "schema:name": "架空大学社会学研究室"},
        {"schema:name": "山田太郎"},
    ]}


def test_contributors_publisher_provider():
    """編集者・データ収集者・寄託者を役割付きの contributor にし、編集者を publisher、配布者を provider にすること。"""
    doc = _build(編集者="架空編集委員会", データ収集者="架空リサーチ株式会社", 寄託者="山田太郎", 配布者="架空アーカイブ")
    assert doc["schema:contributor"] == [
        _role("Producer", _org("架空編集委員会")),
        _role("DataCollector", _org("架空リサーチ株式会社")),
        _role("Depositor", {"schema:name": "山田太郎"}),
    ]
    assert doc["schema:publisher"] == _org("架空編集委員会")
    assert doc["schema:provider"] == [_org("架空アーカイブ")]


def test_multiple_publishers_are_listed():
    """編集者が 2 件以上の場合は publisher をリストにすること。"""
    doc = _build(編集者="架空編集委員会; 架空研究所")
    assert doc["schema:publisher"] == [_org("架空編集委員会"), _org("架空研究所")]


# ── 研究助成 ──
def test_funding():
    """研究助成機関と研究費番号を MonetaryGrant にし、科研費の番号には KAKEN の URL を付けること。"""
    doc = _build(研究助成機関="架空学術振興会; 架空財団", 研究費番号="JP25000001; FAKE-GRANT-1")
    assert doc["schema:funding"] == [
        {
            "@type": ["schema:MonetaryGrant"],
            "schema:name": "架空学術振興会",
            "schema:identifier": {
                "@type": ["schema:PropertyValue"],
                "schema:propertyID": "KAKEN grant number",
                "schema:value": "JP25000001",
                "schema:url": "https://kaken.nii.ac.jp/grant/KAKENHI-PROJECT-25000001/",
            },
        },
        {
            "@type": ["schema:MonetaryGrant"],
            "schema:name": "架空財団",
            "schema:identifier": {"@type": ["schema:PropertyValue"], "schema:value": "FAKE-GRANT-1"},
        },
    ]


def test_funding_without_funder_or_grant_number():
    """機関名だけ・番号だけの組も、ある方の情報だけで MonetaryGrant にすること。"""
    assert _build(研究助成機関="架空財団")["schema:funding"] == [
        {"@type": ["schema:MonetaryGrant"], "schema:name": "架空財団"},
    ]
    assert _build(研究費番号="FAKE-GRANT-1")["schema:funding"] == [
        {"@type": ["schema:MonetaryGrant"],
         "schema:identifier": {"@type": ["schema:PropertyValue"], "schema:value": "FAKE-GRANT-1"}},
    ]


# ── 引用・関連情報・関連文献 ──
def test_credit_text_and_publications():
    """引用上の注意を creditText に、関連文献を dcterms:isReferencedBy にすること。"""
    doc = _build(引用上の注意="架空研究所の名称を記載すること", 関連文献="架空の論文; 架空の書籍")
    assert doc["schema:creditText"] == "架空研究所の名称を記載すること"
    assert doc["dcterms:isReferencedBy"] == ["架空の論文", "架空の書籍"]


def test_related_links():
    """関連情報を relatedLink にし、名称・URL はあるものだけを設定し、PDF の URL には encodingFormat を付けること。"""
    doc = _build(関連情報="架空報告書 (https://example.org/r.pdf); https://example.org/page; 名称のみの資料")
    targets = [link["schema:target"] for link in doc["schema:relatedLink"]]
    assert all(link["schema:linkRelationship"] == "related" for link in doc["schema:relatedLink"])
    assert targets == [
        {"@type": ["schema:EntryPoint"], "schema:name": "架空報告書",
         "schema:url": "https://example.org/r.pdf", "schema:encodingFormat": "application/pdf"},
        {"@type": ["schema:EntryPoint"], "schema:url": "https://example.org/page"},
        {"@type": ["schema:EntryPoint"], "schema:name": "名称のみの資料"},
    ]


# ── 対象時期・対象地域 ──
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2020-01-10/2020-02-20", ["2020-01-10/2020-02-20"]),
        ("2020", ["2020"]),
        ("2020-01-10/..", ["2020-01-10"]),
        ("../2020-02-20", ["../2020-02-20"]),
    ],
)
def test_temporal_coverage(value, expected):
    """対象時期を temporalCoverage にすること（開始と終了が同じか終了がない場合は開始のみ、開始がない場合は「../終了」）。"""
    assert _build(対象時期=value)["schema:temporalCoverage"] == expected


def test_spatial_coverage_and_no_temporal_coverage():
    """対象地域を Place の spatialCoverage にし、対象時期がない場合は temporalCoverage を出力しないこと。"""
    doc = _build(対象地域="架空県; 架空市")
    assert doc["schema:spatialCoverage"] == [
        {"@type": ["schema:Place"], "schema:name": "架空県"},
        {"@type": ["schema:Place"], "schema:name": "架空市"},
    ]
    assert "schema:temporalCoverage" not in doc


# ── 調査日・データ収集者 ──
def test_was_generated_by_full():
    """調査日の開始・終了を型付きの日付で、データ収集者を関与した組織として、データ収集の活動に設定すること。"""
    doc = _build(調査日="2020年1月10日～2020年2月", データ収集者="架空リサーチ株式会社")
    assert doc["prov:wasGeneratedBy"] == [{
        "@type": ["prov:Activity"],
        "schema:name": "データ収集 (DDI-C collDate)",
        "prov:startedAtTime": {"@value": "2020-01-10", "@type": "xsd:date"},
        "prov:endedAtTime": {"@value": "2020-02", "@type": "xsd:gYearMonth"},
        "prov:wasAssociatedWith": _org("架空リサーチ株式会社"),
    }]


def test_was_generated_by_partial():
    """調査日の終了だけ、またはデータ収集者だけの場合は、あるものだけを活動に設定し、複数の収集者はリストにすること。"""
    end_only = _build(調査日="../2020")["prov:wasGeneratedBy"][0]
    assert "prov:startedAtTime" not in end_only
    assert end_only["prov:endedAtTime"] == {"@value": "2020", "@type": "xsd:gYear"}
    assert "prov:wasAssociatedWith" not in end_only

    start_only = _build(調査日="2020年度/..")["prov:wasGeneratedBy"][0]
    assert start_only["prov:startedAtTime"] == "2020年度"
    assert "prov:endedAtTime" not in start_only

    collectors_only = _build(データ収集者="架空リサーチ株式会社; 架空調査会")["prov:wasGeneratedBy"][0]
    assert "prov:startedAtTime" not in collectors_only
    assert "prov:endedAtTime" not in collectors_only
    assert collectors_only["prov:wasAssociatedWith"] == [_org("架空リサーチ株式会社"), _org("架空調査会")]


def test_no_was_generated_by():
    """調査日もデータ収集者もない場合は prov:wasGeneratedBy を出力しないこと。"""
    assert "prov:wasGeneratedBy" not in _build(タイトル="架空調査")


# ── 調査設計の項目 ──
def test_additional_properties():
    """調査設計の項目を DDI のパス付きの PropertyValue にし、複数値の項目は値ごとに、それ以外は 1 つの文として出力すること。"""
    doc = _build(
        調査方法="個別面接法; 留置法",
        ウェイト="なし; 補正なし",
        回収率="65.2%",
        観察単位="該当なし",
    )
    props = doc["schema:additionalProperty"]
    assert [(p["schema:name"], p["schema:value"]) for p in props] == [
        ("調査方法", "個別面接法"),
        ("調査方法", "留置法"),
        ("ウェイト", "なし; 補正なし"),
        ("回収率", "65.2%"),
    ]
    assert props[0] == {
        "@type": ["schema:PropertyValue"],
        "schema:propertyID": "DDI-Codebook 2.5 stdyDscr/method/dataColl/collMode",
        "schema:name": "調査方法",
        "schema:value": "個別面接法",
    }


def test_additional_property_without_ddi_path():
    """生成結果に DDI のパスがない場合も、項目名と値で PropertyValue を出力すること。"""
    doc = build_cdif_jsonld([{"name": "回収率", "value": "65.2%"}], conversion_date=CONV_DATE)
    assert doc["schema:additionalProperty"] == [{
        "@type": ["schema:PropertyValue"],
        "schema:propertyID": "DDI-Codebook 2.5 ",
        "schema:name": "回収率",
        "schema:value": "65.2%",
    }]


# ── 更新日・メタデータレコード ──
def test_date_modified_and_catalog_record():
    """変換日を dateModified と sdDatePublished にし、CDIF Core のプロファイルとデータカタログを持つメタデータレコードを付けること。"""
    doc = _build(URI="https://example.org/a")
    assert doc["@context"] == CONTEXT
    assert doc["@type"] == ["schema:Dataset"]
    assert doc["schema:dateModified"] == "2026-12-02"
    assert doc["schema:subjectOf"] == {
        "@id": "https://example.org/a#cdif-metadata",
        "@type": ["schema:Dataset"],
        "schema:additionalType": [{"@id": "dcat:CatalogRecord"}],
        "schema:about": {"@id": "https://example.org/a"},
        "dcterms:conformsTo": [{"@id": CDIF_CORE_PROFILE}],
        "schema:sdDatePublished": "2026-12-02",
        "schema:description": CATALOG_RECORD_DESCRIPTION,
        "schema:includedInDataCatalog": DATA_CATALOG,
    }


def test_context_and_catalog_are_copies():
    """出力の @context とデータカタログを変更しても、モジュールの定数は変わらないこと。"""
    doc = _build()
    doc["@context"]["extra"] = "x"
    doc["schema:subjectOf"]["schema:includedInDataCatalog"]["extra"] = "x"
    assert "extra" not in CONTEXT
    assert "extra" not in DATA_CATALOG


def test_uses_today_by_default(monkeypatch):
    """変換日を省略した場合は、今日の日付を dateModified にすること。"""

    class _FakeDate(date):
        @classmethod
        def today(cls):
            return cls(2030, 4, 1)

    monkeypatch.setattr(cdif_jsonld, "date", _FakeDate)
    doc = build_cdif_jsonld([], uuid_factory=lambda: FIXED_UUID)
    assert doc["schema:dateModified"] == "2030-04-01"
    assert doc["schema:subjectOf"]["schema:sdDatePublished"] == "2030-04-01"


# ── build_cdif_json_text ──
def test_build_cdif_json_text():
    """JSON-LD を日本語をエスケープしない字下げ付きの JSON 文字列にし、末尾に改行を付けること。"""
    results = _results(タイトル="架空調査", URI="https://example.org/a")
    text = build_cdif_json_text(results, conversion_date=CONV_DATE)
    assert text.endswith("}\n")
    assert "架空調査" in text
    assert '\n  "@id": "https://example.org/a"' in text
    assert json.loads(text) == build_cdif_jsonld(results, conversion_date=CONV_DATE)


def test_build_cdif_json_text_passes_kwargs():
    """追加の引数（uuid_factory）を JSON-LD の作成に渡すこと。"""
    text = build_cdif_json_text([], conversion_date=CONV_DATE, uuid_factory=lambda: FIXED_UUID)
    assert json.loads(text)["@id"] == f"urn:uuid:{FIXED_UUID}"
