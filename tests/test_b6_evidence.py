"""app/custom/evidence.py（項目ごとの根拠情報の作成と画面表示用の HTML）の単体テスト。

実行情報（build_run_info）の基本の内容は test_evidence_run_info.py で確かめている。
"""
import hashlib
import logging

import pandas as pd
import pytest

from metadata_support.app.custom.evidence import (
    BORROW_NOTES,
    DERIVATION_BORROWED,
    DERIVATION_DOCUMENT,
    DERIVATION_EXTERNAL,
    DERIVATION_LABELS,
    DERIVATION_MERGED,
    DERIVATION_NO_REFERENCE,
    DERIVATION_NONE,
    DERIVATION_SKIPPED,
    DERIVATION_VOCAB,
    ROLE_CONTEXT,
    ROLE_MAIN,
    ChunkRef,
    EvidenceBuilder,
    _context_html,
    _is_empty_value,
    _to_jsonable,
    chunk_refs_from_df,
    describe_template_files,
    evidence_to_html,
    find_field_evidence,
    format_location,
)

PDF = "report.pdf"
ORDERED = {PDF: ["", "チャンク1", "チャンク2", "チャンク3", "チャンク4", "チャンク5", "チャンク6"]}
PAGES = {PDF: [None, (1, 1), (1, 1), (1, 2), (2, 2), None, (3, 3)]}

EXTERNAL_RECORDS = [
    {
        "source": "CSRDA",
        "record_id": "CSRDA:oai:fake:0001",
        "title": "架空調査2019",
        "url": "https://example.org/oai?verb=GetRecord&id=1",
        "uri": "https://example.org/fake/0001",
        "fields": {
            "URI": "https://example.org/fake/0001",
            "トピック": "人口移動; 架空トピック",
            "配布者": "架空アーカイブ",
            "母集団": "全国の成人; 全国の高齢者",
        },
    },
    {
        "source": "JDCAT",
        "record_id": "jdcat-0002",
        "label": "架空調査2018（ラベル）",
        "fields": {"URI": "https://example.org/fake/0002", "配布者": "  "},
    },
    {"source": "RUDA", "record_id": "ruda-0003", "title": "値のないレコード", "fields": None},
]


def _field(name: str, no: int = 1) -> dict:
    return {"no": no, "name": name, "ddi": f"ddi/{name}"}


def _ref(no: int, field: str = "", confidence: float | None = 4.0, source: str = PDF) -> ChunkRef:
    return ChunkRef(f"チャンク{no}", no, source, confidence, field)


def _builder(**kwargs) -> EvidenceBuilder:
    kwargs.setdefault("metadata_fields", [])
    kwargs.setdefault("values", {})
    kwargs.setdefault("file_ordered_chunks", ORDERED)
    kwargs.setdefault("file_chunk_pages", PAGES)
    return EvidenceBuilder(**kwargs)


# ── ChunkRef / chunk_refs_from_df ──
@pytest.mark.parametrize(
    ("source_file", "doc_chunk_no", "expected"),
    [(PDF, 3, True), ("", 3, False), (PDF, 0, False)],
)
def test_chunk_ref_is_document(source_file, doc_chunk_no, expected):
    """ファイル名と 1 以上の通番を持つチャンクだけを、入力文書内のチャンクと判定すること。"""
    assert ChunkRef("t", doc_chunk_no, source_file).is_document is expected


def test_chunk_ref_defaults_and_tuple_compatibility():
    """確信度・判定項目は省略でき、先頭 3 要素は (テキスト, 通番, ファイル) のタプルとして扱えること。"""
    ref = ChunkRef("本文", 2, PDF)
    assert ref.confidence is None
    assert ref.field == ""
    assert tuple(ref)[:3] == ("本文", 2, PDF)


def test_chunk_refs_from_df():
    """chunks_df の各行を、テキスト・通番・ファイル・確信度（float）・判定項目を持つ ChunkRef にすること。"""
    df = pd.DataFrame({
        "ドキュメント内通番": [3, 5],
        "ソースファイル": [PDF, None],
        "該当項目": ["概要", None],
        "テキスト": ["本文A", "本文B"],
        "確信度": [4, 3],
    })
    assert chunk_refs_from_df(df) == [
        ChunkRef("本文A", 3, PDF, 4.0, "概要"),
        ChunkRef("本文B", 5, "", 3.0, ""),
    ]
    assert isinstance(chunk_refs_from_df(df)[0].confidence, float)


def test_chunk_refs_from_df_missing_columns():
    """通番・ファイル・判定項目・確信度の列がない場合は、0・空文字・空文字・None とすること。"""
    df = pd.DataFrame({"テキスト": ["統制語彙の値"]})
    assert chunk_refs_from_df(df) == [ChunkRef("統制語彙の値", 0, "", None, "")]


def test_chunk_refs_from_df_empty():
    """行のない chunks_df からは空のリストを返すこと。"""
    df = pd.DataFrame(columns=["ドキュメント内通番", "ソースファイル", "該当項目", "テキスト", "確信度"])
    assert chunk_refs_from_df(df) == []


# ── 値の判定・JSON 化 ──
@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, True), ("", True), ("  ", True), ("該当なし", True), (" 該当なし ", True), ("値", False), (0, False)],
)
def test_is_empty_value(value, expected):
    """None・空白のみ・「該当なし」を値なしと判定すること。"""
    assert _is_empty_value(value) is expected


class _Dumpable:
    def model_dump(self):
        return {"prompt_tokens": 10, "nested": (1, 2)}


class _BrokenDump:
    def __init__(self):
        self.completion_tokens = 5
        self._private = "隠す"

    def model_dump(self):
        raise RuntimeError("cannot dump")


class _Plain:
    def __init__(self):
        self.total = 3
        self._hidden = 1
        self.child = _Dumpable()


class _Slotted:
    __slots__ = ()

    def __str__(self):
        return "slotted"


@pytest.mark.parametrize(
    ("obj", "expected"),
    [
        (None, None),
        ("text", "text"),
        (1, 1),
        (1.5, 1.5),
        (True, True),
        ({1: "a", "b": (1, 2)}, {"1": "a", "b": [1, 2]}),
        ([1, (2, 3)], [1, [2, 3]]),
        (_Dumpable(), {"prompt_tokens": 10, "nested": [1, 2]}),
        (_BrokenDump(), {"completion_tokens": 5}),
        (_Plain(), {"total": 3, "child": {"prompt_tokens": 10, "nested": [1, 2]}}),
        (_Slotted(), "slotted"),
    ],
)
def test_to_jsonable(obj, expected):
    """使用量などのオブジェクトを JSON にできる形（model_dump の結果、公開属性の辞書、文字列）に変換すること。"""
    assert _to_jsonable(obj) == expected


# ── 位置情報 ──
@pytest.mark.parametrize(
    ("source_file", "doc_chunk_no", "expected"),
    [
        (PDF, 3, (1, 2)),
        (PDF, 5, (None, None)),
        (PDF, 0, (None, None)),
        (PDF, 7, (None, None)),
        ("other.pdf", 1, (None, None)),
    ],
)
def test_pages(source_file, doc_chunk_no, expected):
    """チャンクのページ範囲を返し、ページが分からない・範囲外・ファイルが不明の場合は (None, None) を返すこと。"""
    assert _builder()._pages(source_file, doc_chunk_no) == expected


def test_ref_dict():
    """参照チャンクの辞書に位置・確信度・テキストを入れ、判定項目と役割は値があるときだけ加えること。"""
    b = _builder()
    assert b._ref_dict(_ref(3, field="概要"), ROLE_MAIN) == {
        "source_file": PDF, "page_start": 1, "page_end": 2, "doc_chunk_no": 3,
        "confidence": 4.0, "text": "チャンク3", "annotated_field": "概要", "role": ROLE_MAIN,
    }
    assert b._ref_dict(_ref(5, confidence=None)) == {
        "source_file": PDF, "page_start": None, "page_end": None, "doc_chunk_no": 5,
        "confidence": None, "text": "チャンク5",
    }


def test_references_adds_context_without_duplicates():
    """主チャンクの前後 2 チャンクを前後文脈として加え、主チャンクや既に加えた文脈は重ねて加えないこと。"""
    refs = _builder()._references([_ref(3, "概要"), _ref(4, "概要"), ChunkRef("文書外", 0, "")])
    assert [(r["doc_chunk_no"], r["role"], r.get("context_for")) for r in refs] == [
        (3, ROLE_MAIN, None),
        (1, ROLE_CONTEXT, 3),
        (2, ROLE_CONTEXT, 3),
        (5, ROLE_CONTEXT, 3),
        (4, ROLE_MAIN, None),
        (6, ROLE_CONTEXT, 4),
    ]
    assert refs[1]["text"] == "チャンク1"
    assert "annotated_field" not in refs[1]


def test_references_respects_context_window_and_bounds():
    """前後文脈の数は context_window に従い、文書の先頭・末尾を越えないこと。"""
    refs = _builder(context_window=1)._references([_ref(1), _ref(6)])
    assert [(r["doc_chunk_no"], r["role"]) for r in refs] == [
        (1, ROLE_MAIN), (2, ROLE_CONTEXT), (6, ROLE_MAIN), (5, ROLE_CONTEXT),
    ]


def test_references_without_ordered_chunks():
    """ファイルのチャンク一覧がない場合は、主チャンクだけを返すこと。"""
    refs = _builder(file_ordered_chunks={})._references([_ref(3)])
    assert [(r["doc_chunk_no"], r["role"]) for r in refs] == [(3, ROLE_MAIN)]


# ── 外部レコード ──
def test_external_entries():
    """その項目に値を持つ外部レコードだけを返し、タイトルがなければラベルを、URL・URI がなければ空文字を使うこと。"""
    entries = _builder(external_records=EXTERNAL_RECORDS)._external_entries("URI")
    assert entries == [
        {
            "source": "CSRDA", "record_id": "CSRDA:oai:fake:0001", "title": "架空調査2019",
            "url": "https://example.org/oai?verb=GetRecord&id=1", "uri": "https://example.org/fake/0001",
            "value": "https://example.org/fake/0001",
        },
        {
            "source": "JDCAT", "record_id": "jdcat-0002", "title": "架空調査2018（ラベル）",
            "url": "", "uri": "", "value": "https://example.org/fake/0002",
        },
    ]


def test_external_entries_skips_blank_values_and_filters_by_values():
    """空白だけの値は除き、only_values を指定した場合はその値を含むレコードだけを返すこと。"""
    b = _builder(external_records=EXTERNAL_RECORDS)
    assert [e["record_id"] for e in b._external_entries("配布者")] == ["CSRDA:oai:fake:0001"]
    assert [e["record_id"] for e in b._external_entries("トピック", only_values=["架空トピック"])] == [
        "CSRDA:oai:fake:0001",
    ]
    assert b._external_entries("トピック", only_values=["別のトピック"]) == []
    assert b._external_entries("概要") == []


@pytest.mark.parametrize(
    ("value", "expected_ids"),
    [
        ("架空アーカイブ", ["CSRDA:oai:fake:0001"]),
        ("全国の成人", ["CSRDA:oai:fake:0001"]),
        ("全国の高齢者; 全国の成人", ["CSRDA:oai:fake:0001"]),
        ("全国の成人; 全国の学生", []),
        ("別のアーカイブ", []),
    ],
)
def test_external_exact_match(value, expected_ids):
    """値が外部レコードの同じ項目の値と一致するか、値の要素がすべて含まれるレコードだけを返すこと。"""
    field = "配布者" if "アーカイブ" in value else "母集団"
    matches = _builder(external_records=EXTERNAL_RECORDS)._external_exact_match(field, value)
    assert [m["record_id"] for m in matches] == expected_ids


# 値を全角の「；」で区切った外部レコード
FULLWIDTH_SEPARATED_RECORD = {
    "source": "RUDA",
    "record_id": "ruda-0004",
    "title": "架空調査2021",
    "fields": {"トピック": "人口移動；架空トピック2", "母集団": "全国の成人；全国の高齢者"},
}


def test_external_entries_filters_by_values_separated_by_fullwidth_semicolon():
    """外部レコードの値が全角の「；」で区切られていても、値ごとに分けて only_values と照合すること。

    返す値は外部レコードの表記のままとする。
    """
    b = _builder(external_records=[*EXTERNAL_RECORDS, FULLWIDTH_SEPARATED_RECORD])
    entries = b._external_entries("トピック", only_values=["架空トピック2"])
    assert [(e["record_id"], e["value"]) for e in entries] == [("ruda-0004", "人口移動；架空トピック2")]
    assert [e["record_id"] for e in b._external_entries("トピック", only_values=["人口移動"])] == [
        "CSRDA:oai:fake:0001", "ruda-0004",
    ]
    assert b._external_entries("トピック", only_values=["人口移動；架空トピック2"]) == []


@pytest.mark.parametrize(
    ("value", "expected_ids"),
    [
        ("全国の成人；全国の高齢者", ["CSRDA:oai:fake:0001", "ruda-0004"]),
        ("全国の高齢者；全国の成人", ["CSRDA:oai:fake:0001", "ruda-0004"]),
        ("全国の高齢者; 全国の成人", ["CSRDA:oai:fake:0001", "ruda-0004"]),
        ("全国の成人；全国の学生", []),
    ],
)
def test_external_exact_match_with_fullwidth_semicolon(value, expected_ids):
    """値と外部レコードの値のどちらかが全角の「；」で区切られていても、値の要素がすべて含まれるレコードを返すこと。"""
    b = _builder(external_records=[*EXTERNAL_RECORDS, FULLWIDTH_SEPARATED_RECORD])
    assert [m["record_id"] for m in b._external_exact_match("母集団", value)] == expected_ids


# ── build_field ──
def test_build_field_document():
    """その項目と判定されたチャンクから生成した値は、種別「document」とし、参照チャンクと前後文脈を記録すること。"""
    b = _builder(values={"概要": "架空の概要"}, field_refs={"概要": [_ref(3, "概要")]})
    record = b.build_field(_field("概要", 15))
    assert record["no"] == 15
    assert record["name"] == "概要"
    assert record["ddi"] == "ddi/概要"
    assert record["value"] == "架空の概要"
    assert record["derivation"] == DERIVATION_DOCUMENT
    assert record["derivation_label"] == DERIVATION_LABELS[DERIVATION_DOCUMENT]
    assert record["note"] == ""
    assert [r["doc_chunk_no"] for r in record["references"]] == [3, 1, 2, 4, 5]
    assert record["external"] == []
    assert record["vocab_original"] == []
    assert "merge" not in record
    assert "llm" not in record


def test_build_field_borrowed_with_note():
    """他の項目と判定されたチャンクを使った値は、種別「borrowed」とし、流用の注記を付けること。"""
    b = _builder(values={"調査機器": "調査票"}, field_refs={"調査機器": [_ref(3, "調査方法")]})
    record = b.build_field(_field("調査機器"))
    assert record["derivation"] == DERIVATION_BORROWED
    assert record["note"] == BORROW_NOTES["調査機器"]


def test_build_field_document_with_empty_value():
    """参照チャンクがあっても値が「該当なし」の場合は、種別「none」とし、値を特定できなかった旨を注記すること。"""
    b = _builder(values={"概要": "該当なし"}, field_refs={"概要": [_ref(3, "概要")]})
    record = b.build_field(_field("概要"))
    assert record["derivation"] == DERIVATION_NONE
    assert record["note"] == "参照した記述から値を特定できませんでした（該当なし）。"
    assert record["references"]


def test_build_field_no_reference_empty_value():
    """参照チャンクがなく値もない場合は、種別「none」とし、該当する記述がなかった旨を注記すること。"""
    record = _builder(values={"ウェイト": None}).build_field(_field("ウェイト"))
    assert record["value"] == ""
    assert record["derivation"] == DERIVATION_NONE
    assert record["note"] == "この項目に該当すると判定された記述が入力文書中にありませんでした。"
    assert record["references"] == []


def test_build_field_no_reference_value_matches_external():
    """参照チャンクがない値が外部レコードの値と一致する場合は、種別「external」とし、一致したレコードを記録すること。"""
    b = _builder(values={"配布者": "架空アーカイブ"}, external_records=EXTERNAL_RECORDS)
    record = b.build_field(_field("配布者"))
    assert record["derivation"] == DERIVATION_EXTERNAL
    assert [e["record_id"] for e in record["external"]] == ["CSRDA:oai:fake:0001"]
    assert record["note"].endswith("外部レコード由来とみなしています。")


def test_build_field_no_reference_value_not_matching_external():
    """参照チャンクがない値が外部レコードと一致しない場合は、種別「no_reference」とし、推定の可能性を注記すること。"""
    b = _builder(values={"配布者": "別のアーカイブ"}, external_records=EXTERNAL_RECORDS)
    record = b.build_field(_field("配布者"))
    assert record["derivation"] == DERIVATION_NO_REFERENCE
    assert record["external"] == []
    assert record["note"] == (
        "この項目に該当すると判定された記述が入力文書中にありませんでした。 "
        "値は LLM が外部レコードの例示等から推定した可能性があります。"
    )


def test_build_field_skipped():
    """生成をスキップした項目は、種別「skipped」とし、理由を注記し、参照チャンクと流用の注記を記録しないこと。"""
    b = _builder(
        values={"対象時期": "該当なし"},
        field_refs={"対象時期": [_ref(3, "調査日")]},
        skipped_fields={"対象時期": "架空のスキップ理由"},
    )
    record = b.build_field(_field("対象時期"))
    assert record["derivation"] == DERIVATION_SKIPPED
    assert record["note"] == "架空のスキップ理由"
    assert record["references"] == []


def test_build_field_skipped_with_value_matching_external():
    """スキップした項目でも、値が外部レコードの値と一致する場合は、種別「external」とすること。"""
    b = _builder(
        values={"母集団": "全国の成人"},
        skipped_fields={"母集団": "架空のスキップ理由"},
        external_records=EXTERNAL_RECORDS,
    )
    record = b.build_field(_field("母集団"))
    assert record["derivation"] == DERIVATION_EXTERNAL
    assert record["note"].startswith("架空のスキップ理由 ")


def test_build_field_vocab_converted():
    """統制語彙に変換した項目は、種別「vocab_converted」とし、変換の元にした文書内のチャンクだけを判定項目なしで記録すること。"""
    b = _builder(
        values={"調査方法": "個別面接法"},
        vocab_sources={"調査方法": [_ref(3, "調査方法"), ChunkRef("個別面接法", 0, "")]},
        vocab_converted={"調査方法": "個別面接法"},
    )
    record = b.build_field(_field("調査方法"))
    assert record["derivation"] == DERIVATION_VOCAB
    assert record["note"] == "入力文書の記述を統制語彙「個別面接法」に変換しています。"
    assert record["vocab_original"] == [{
        "source_file": PDF, "page_start": 1, "page_end": 2, "doc_chunk_no": 3,
        "confidence": 4.0, "text": "チャンク3",
    }]


def test_build_field_vocab_converted_but_empty_value():
    """統制語彙に変換したが最終の値が「該当なし」の場合は、種別「none」とし、値を特定できなかった旨を注記すること。"""
    b = _builder(
        values={"調査方法": "該当なし"},
        vocab_sources={"調査方法": [_ref(3)]},
        vocab_converted={"調査方法": "個別面接法"},
    )
    record = b.build_field(_field("調査方法"))
    assert record["derivation"] == DERIVATION_NONE
    assert record["note"].endswith("参照した記述から値を特定できませんでした（該当なし）。")


def test_build_field_vocab_not_converted():
    """統制語彙に変換できなかった項目で値がない場合は、種別「none」とし、変換できなかった旨を注記すること。"""
    b = _builder(values={"調査方法": "該当なし"}, vocab_sources={"調査方法": [_ref(3)]})
    record = b.build_field(_field("調査方法"))
    assert record["derivation"] == DERIVATION_NONE
    assert record["note"] == "入力文書の記述を統制語彙に変換できませんでした。"


def test_build_field_vocab_not_converted_with_value():
    """統制語彙に変換できなかった項目に値がある場合は（参照する記述なしで生成した値）、種別「no_reference」とし、
    変換できなかった旨と、推定の可能性を注記すること。"""
    b = _builder(values={"調査方法": "個別面接法"}, vocab_sources={"調査方法": [_ref(3)]},
                 external_records=EXTERNAL_RECORDS)
    record = b.build_field(_field("調査方法"))
    assert record["derivation"] == DERIVATION_NO_REFERENCE
    assert record["note"] == (
        "入力文書の記述を統制語彙に変換できませんでした。 値は LLM が外部レコードの例示等から推定した可能性があります。"
    )
    assert len(record["vocab_original"]) == 1


def test_build_field_vocab_not_converted_with_value_matching_external():
    """統制語彙に変換できなかった項目の値が外部レコードの値と一致する場合は、種別「external」とすること。"""
    b = _builder(values={"トピック": "人口移動"}, vocab_sources={"トピック": [_ref(3)]},
                 external_records=EXTERNAL_RECORDS)
    record = b.build_field(_field("トピック"))
    assert record["derivation"] == DERIVATION_EXTERNAL
    assert [e["record_id"] for e in record["external"]] == ["CSRDA:oai:fake:0001"]
    assert record["note"] == (
        "入力文書の記述を統制語彙に変換できませんでした。 "
        "値が外部リポジトリのレコードの値と一致するため、外部レコード由来とみなしています。"
    )


def test_build_field_vocab_dropped_values():
    """統制語彙のリストにないため除いた値がある項目は、除いた値をすべて注記すること。"""
    b = _builder(
        values={"調査方法": "個別面接法"},
        vocab_sources={"調査方法": [_ref(3, "調査方法")]},
        vocab_converted={"調査方法": "個別面接法"},
        vocab_dropped={"調査方法": ["面接", "郵送調査"]},
    )
    record = b.build_field(_field("調査方法"))
    assert record["derivation"] == DERIVATION_VOCAB
    assert record["note"] == (
        "入力文書の記述を統制語彙「個別面接法」に変換しています。 "
        "生成した値のうち、統制語彙のリストにない値（「面接」「郵送調査」）を除いています。"
    )


def test_build_field_vocab_dropped_values_leaving_no_value():
    """リストにない値を除いて値がなくなった項目は、種別「none」とし、除いた値を注記すること。"""
    b = _builder(values={"アクセス権": "該当なし"}, vocab_dropped={"アクセス権": ["https://example.org/access"]})
    record = b.build_field(_field("アクセス権"))
    assert record["derivation"] == DERIVATION_NONE
    assert record["note"] == (
        "この項目に該当すると判定された記述が入力文書中にありませんでした。 "
        "生成した値のうち、統制語彙のリストにない値（「https://example.org/access」）を除いています。"
    )
    # 除いた値の一覧が空の項目には注記しない
    assert "統制語彙" not in _builder(values={"トピック": "人口"}, vocab_dropped={"トピック": []}).build_field(
        _field("トピック"))["note"]


def test_build_field_external_derived():
    """外部レコードだけから作った項目は、種別「external」とし、URI を持つ外部レコードを記録すること。"""
    b = _builder(
        values={"関連情報": "架空調査2019 (https://example.org/fake/0001)"},
        external_records=EXTERNAL_RECORDS,
        external_derived_fields=["関連情報"],
    )
    record = b.build_field(_field("関連情報"))
    assert record["derivation"] == DERIVATION_EXTERNAL
    assert [e["record_id"] for e in record["external"]] == ["CSRDA:oai:fake:0001", "jdcat-0002"]
    assert record["note"] == "LLM を使わず、外部リポジトリのレコードのタイトルと URI から生成しています。"


def test_build_field_external_derived_empty_value():
    """外部レコードだけから作る項目でも、値がない場合は種別「none」とし、外部レコードを記録しないこと。"""
    b = _builder(values={"関連情報": "該当なし"}, external_records=EXTERNAL_RECORDS,
                 external_derived_fields={"関連情報"})
    record = b.build_field(_field("関連情報"))
    assert record["derivation"] == DERIVATION_NONE
    assert record["external"] == []


def test_build_field_merged():
    """生成値に外部レコードの値を統合した項目は、種別「merged」とし、統合前の値と外部の値、値を含む外部レコードを記録すること。"""
    b = _builder(
        values={"トピック": "人口移動; 架空トピック"},
        vocab_sources={"トピック": [_ref(3, "トピック")]},
        vocab_converted={"トピック": "人口移動"},
        merged_external={"トピック": ["架空トピック"]},
        pre_merge_values={"トピック": "人口移動"},
        external_records=EXTERNAL_RECORDS,
    )
    record = b.build_field(_field("トピック"))
    assert record["derivation"] == DERIVATION_MERGED
    assert record["merge"] == {"llm_value": "人口移動", "external_values": ["架空トピック"]}
    assert [e["record_id"] for e in record["external"]] == ["CSRDA:oai:fake:0001"]
    assert record["note"] == (
        "入力文書からの生成値「人口移動」に外部リポジトリの値「架空トピック」を統合しています。 "
        "入力文書の記述は統制語彙「人口移動」に変換されています。"
    )
    assert len(record["vocab_original"]) == 1


def test_build_field_merged_without_llm_value():
    """統合前の生成値がない場合は、種別「external」とし、外部レコードの値を使った旨を注記すること。"""
    b = _builder(
        values={"URI": "https://example.org/fake/0002"},
        merged_external={"URI": ["https://example.org/fake/0002"]},
        pre_merge_values={"URI": "該当なし"},
        external_records=EXTERNAL_RECORDS,
    )
    record = b.build_field(_field("URI"))
    assert record["derivation"] == DERIVATION_EXTERNAL
    assert record["merge"] == {"llm_value": "該当なし", "external_values": ["https://example.org/fake/0002"]}
    assert record["note"] == "入力文書からは値が得られず、外部リポジトリのレコードの値を使用しています。"
    assert [e["record_id"] for e in record["external"]] == ["jdcat-0002"]


def test_build_field_merged_vocab_without_document_source():
    """統合した項目で、統制語彙の変換元に文書内のチャンクがない場合は、変換の注記を付けないこと。"""
    b = _builder(
        values={"トピック": "架空トピック"},
        vocab_sources={"トピック": [ChunkRef("文書外", 0, "")]},
        vocab_converted={"トピック": "架空トピック"},
        merged_external={"トピック": ["架空トピック"]},
        pre_merge_values={"トピック": ""},
        external_records=EXTERNAL_RECORDS,
    )
    record = b.build_field(_field("トピック"))
    assert record["derivation"] == DERIVATION_EXTERNAL
    assert "統制語彙" not in record["note"]


def test_build_field_merged_with_empty_external_values_falls_back():
    """統合する外部の値が空の項目は、統合した項目として扱わないこと。"""
    b = _builder(values={"URI": "https://example.org/doc"}, field_refs={"URI": [_ref(3, "URI")]},
                 merged_external={"URI": []})
    record = b.build_field(_field("URI"))
    assert record["derivation"] == DERIVATION_DOCUMENT
    assert "merge" not in record


def test_build_field_merged_with_empty_final_value():
    """統合した項目でも最終の値が「該当なし」の場合は、種別「none」とすること。"""
    b = _builder(values={"URI": "該当なし"}, merged_external={"URI": ["https://example.org/x"]},
                 pre_merge_values={"URI": "https://example.org/doc"})
    assert b.build_field(_field("URI"))["derivation"] == DERIVATION_NONE


def test_build_field_llm_log():
    """LLM のプロンプト・応答・使用量があれば、使用量を JSON にできる形にして llm に記録すること。"""
    b = _builder(
        values={"概要": "架空の概要", "回収率": "65%"},
        llm_logs={
            "概要": {"prompt": "P", "response": "R", "usage": {"input_tokens": 10, "detail": _Dumpable()}},
            "回収率": None,
        },
    )
    assert b.build_field(_field("概要"))["llm"] == {
        "prompt": "P", "response": "R",
        "usage": {"input_tokens": 10, "detail": {"prompt_tokens": 10, "nested": [1, 2]}},
    }
    assert b.build_field(_field("回収率"))["llm"] == {"prompt": "", "response": "", "usage": None}


def test_build_field_without_ddi():
    """項目定義に DDI のパスがない場合は空文字を記録すること。"""
    record = _builder().build_field({"no": 99, "name": "架空項目"})
    assert record["ddi"] == ""
    assert record["value"] == ""


# ── build_fields / build / for_display ──
def test_build_fields_and_build():
    """項目定義の順に根拠レコードを作り、実行情報の後に fields として並べること（実行情報がなければ fields のみ）。"""
    b = _builder(
        metadata_fields=[_field("タイトル", 1), _field("概要", 15)],
        values={"タイトル": "架空調査", "概要": "架空の概要"},
    )
    fields = b.build_fields()
    assert [f["name"] for f in fields] == ["タイトル", "概要"]
    assert b.build() == {"fields": fields}
    evidence = b.build({"run_id": "R1"})
    assert list(evidence) == ["run_id", "fields"]


def test_build_run_info_with_template_files_and_user():
    """テンプレートファイルの一覧は入力ファイルの後に、利用者 ID はモデルの前に記録すること。"""
    template_files = [{"category": "項目定義", "path": "a.json", "size": 1, "sha256": "x"}]
    info = EvidenceBuilder.build_run_info(
        run_id="R1", model={"label": "M"}, pdf_bytes={}, template_files=template_files,
        user_id="user-0001", generated_at="2026-12-02T10:00:00+09:00",
    )
    assert list(info) == [
        "run_id", "generated_at", "user_id", "model", "input_files", "template_files", "external_search", "settings",
    ]
    assert info["user_id"] == "user-0001"
    assert info["template_files"] == template_files


def test_build_run_info_without_template_files_and_user():
    """テンプレートファイルを渡さない場合はその欄を設けず、利用者 ID が分からない場合は None を記録すること。"""
    info = EvidenceBuilder.build_run_info(run_id="R1", model={}, pdf_bytes={})
    assert "template_files" not in info
    assert info["user_id"] is None


def test_for_display_removes_llm_logs():
    """画面表示用には、各項目の llm（プロンプト等）を除いた写しを返し、元の根拠情報は変えないこと。"""
    evidence = {
        "run_id": "R1",
        "fields": [{"name": "概要", "value": "v", "llm": {"prompt": "P"}}, {"name": "URI", "value": ""}],
    }
    shown = EvidenceBuilder.for_display(evidence)
    assert shown == {"run_id": "R1", "fields": [{"name": "概要", "value": "v"}, {"name": "URI", "value": ""}]}
    assert "llm" in evidence["fields"][0]


def test_for_display_without_fields():
    """fields がない根拠情報では、空の fields を返すこと。"""
    assert EvidenceBuilder.for_display({"run_id": "R1"}) == {"run_id": "R1", "fields": []}


# ── describe_template_files ──
def test_describe_template_files(tmp_path, caplog):
    """各テンプレートファイルの区分・パス・サイズ・SHA-256 を記録し、読めないファイルは None にして警告を残すこと。"""
    (tmp_path / "def").mkdir()
    (tmp_path / "def" / "items.json").write_bytes(b'{"x": 1}')
    entries = [("項目定義", "def/items.json"), ("プロンプト", "missing/prompt.txt")]
    with caplog.at_level(logging.WARNING, logger="metadata_support.app.custom.evidence"):
        described = describe_template_files(str(tmp_path), entries)
    assert described == [
        {"category": "項目定義", "path": "def/items.json", "size": 8,
         "sha256": hashlib.sha256(b'{"x": 1}').hexdigest()},
        {"category": "プロンプト", "path": "missing/prompt.txt", "size": None, "sha256": None},
    ]
    assert any(m.startswith("TEMPLATE_FILE_MISSING | path=missing/prompt.txt | error=") for m in caplog.messages)


def test_describe_template_files_empty():
    """テンプレートファイルの指定がない場合は、空のリストを返すこと。"""
    assert describe_template_files("/nonexistent", []) == []


# ── find_field_evidence / format_location ──
def test_find_field_evidence():
    """根拠情報から指定した項目のレコードを返し、見つからない場合や根拠情報がない場合は None を返すこと。"""
    evidence = {"fields": [{"name": "タイトル"}, {"name": "概要", "value": "v"}]}
    assert find_field_evidence(evidence, "概要") == {"name": "概要", "value": "v"}
    assert find_field_evidence(evidence, "URI") is None
    assert find_field_evidence(None, "概要") is None
    assert find_field_evidence({}, "概要") is None


@pytest.mark.parametrize(
    ("ref", "expected"),
    [
        ({"source_file": PDF, "page_start": 3, "page_end": 3}, "report.pdf / p.3"),
        ({"source_file": PDF, "page_start": 3, "page_end": None}, "report.pdf / p.3"),
        ({"source_file": PDF, "page_start": 3, "page_end": 5}, "report.pdf / p.3–5"),
        ({"source_file": PDF, "page_start": None, "page_end": None}, "report.pdf / p.不明"),
        ({"source_file": "", "page_start": 1}, "(ファイル不明) / p.1"),
        ({}, "(ファイル不明) / p.不明"),
    ],
)
def test_format_location(ref, expected):
    """位置を「ファイル名 / p.ページ（範囲）」で表し、ファイル名・ページが分からない場合はその旨を表示すること。"""
    assert format_location(ref) == expected


# ── HTML ──
def test_context_html_empty():
    """前後文脈がない場合は空文字を返すこと。"""
    assert _context_html([]) == ""


def test_context_html_sorted_and_escaped():
    """前後文脈を通番の順に、件数付きの折りたたみ要素として出力し、テキストをエスケープすること。"""
    html_text = _context_html([
        {"source_file": PDF, "page_start": 2, "doc_chunk_no": 5, "text": "後ろ<b>"},
        {"source_file": PDF, "page_start": 1, "doc_chunk_no": 1, "text": "前"},
        {"source_file": PDF, "page_start": None, "text": None},
    ])
    assert html_text.startswith("<details")
    assert "前後の文脈（3件）" in html_text
    assert html_text.index(">前<") < html_text.index("後ろ&lt;b&gt;")
    assert "<b>" not in html_text


def test_evidence_to_html_full_record():
    """種別・注記・統合の値・参照した記述と前後文脈・統制語彙の変換元・外部レコードを、すべてエスケープして出力すること。"""
    record = {
        "derivation_label": "ラベル<script>",
        "note": "注記&",
        "merge": {"llm_value": "", "external_values": ["外部A", "外部B"]},
        "references": [
            {"role": ROLE_MAIN, "source_file": PDF, "page_start": 1, "page_end": 2, "doc_chunk_no": 3, "text": "主<i>"},
            {"role": ROLE_CONTEXT, "source_file": PDF, "page_start": 1, "page_end": 1, "doc_chunk_no": 2,
             "context_for": 3, "text": "文脈2"},
            {"role": ROLE_CONTEXT, "source_file": "other.pdf", "page_start": 1, "doc_chunk_no": 2,
             "context_for": 3, "text": "別ファイルの文脈"},
            {"role": ROLE_CONTEXT, "source_file": PDF, "page_start": 1, "doc_chunk_no": 9,
             "context_for": 8, "text": "別の主チャンクの文脈"},
        ],
        "vocab_original": [{"source_file": PDF, "page_start": 4, "page_end": 4, "text": "変換元"}],
        "external": [
            {"source": "CSRDA", "record_id": "CSRDA:oai:fake:0001", "title": "架空調査", "value": "外部の値"},
            {"source": "", "record_id": "", "title": "タイトルのみ", "value": None},
        ],
    }
    html_text = evidence_to_html(record)
    assert "<b>根拠の種別:</b> ラベル&lt;script&gt;" in html_text
    assert "<script>" not in html_text
    assert "注記&amp;" in html_text
    assert "入力文書からの生成値: 該当なし<br>外部リポジトリの値: 外部A; 外部B" in html_text
    assert "参照した記述（1件）" in html_text
    assert "report.pdf / p.1–2" in html_text
    assert "主&lt;i&gt;" in html_text
    assert "前後の文脈（1件）" in html_text
    assert "文脈2" in html_text
    assert "別ファイルの文脈" not in html_text
    assert "別の主チャンクの文脈" not in html_text
    assert "統制語彙変換の元にした記述（1件）" in html_text
    assert "変換元" in html_text
    assert "参照した外部リポジトリのレコード（2件）" in html_text
    # 連携先は画面用の名前（CSRDA → SSJDA）で表示する
    assert "SSJDA / CSRDA:oai:fake:0001 / 架空調査" in html_text
    assert ">タイトルのみ<" in html_text
    assert "参照箇所はありません。" not in html_text


def test_evidence_to_html_merge_with_llm_value():
    """統合前の生成値がある場合は、その値を表示すること。"""
    html_text = evidence_to_html({"merge": {"llm_value": "生成値", "external_values": None}})
    assert "入力文書からの生成値: 生成値<br>外部リポジトリの値: </div>" in html_text


def test_evidence_to_html_without_references():
    """参照した記述・変換元・外部レコードがない場合は、種別と「参照箇所はありません。」だけを出力すること。"""
    html_text = evidence_to_html({"derivation_label": None, "note": ""})
    assert "<b>根拠の種別:</b> </div>" in html_text
    assert html_text.endswith("参照箇所はありません。</div>")
    assert html_text.count("<div") == 2


def test_evidence_to_html_main_without_context():
    """前後文脈のない主チャンクは、折りたたみ要素を出力しないこと。"""
    html_text = evidence_to_html({
        "derivation_label": "L",
        "references": [{"role": ROLE_MAIN, "source_file": PDF, "page_start": 1, "doc_chunk_no": 1, "text": "主"}],
    })
    assert "参照した記述（1件）" in html_text
    assert "<details" not in html_text


def test_evidence_to_html_from_builder():
    """EvidenceBuilder が作った根拠レコードをそのまま HTML にできること。"""
    b = _builder(values={"概要": "架空の概要"}, field_refs={"概要": [_ref(3, "概要")]})
    html_text = evidence_to_html(b.build_field(_field("概要")))
    assert DERIVATION_LABELS[DERIVATION_DOCUMENT] in html_text
    assert "前後の文脈（4件）" in html_text
