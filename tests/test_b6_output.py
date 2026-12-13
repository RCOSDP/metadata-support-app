"""app/custom/output.py（ダウンロード用のファイル〈CSV・TSV・JSON-LD〉の作成）の単体テスト。"""
import csv
import io
import json

import pytest

from metadata_support.app.custom import output
from metadata_support.app.custom.output import OutputFile, OutputWriter, output_base_name

RESULTS = [
    {"no": 1, "name": "タイトル", "ddi": "stdyDscr->citation->titlStmt->titl", "value": "架空調査, 2020"},
    {"no": 13, "name": "URI", "ddi": "holdings", "value": "https://example.org/fake/1"},
    {"no": 15, "name": "概要", "ddi": "stdyDscr->stdyInfo->abstract", "value": "1行目\n2行目"},
    {"no": 34, "name": "関連文献", "ddi": "stdyDscr->othrStdyMat->relPubl", "value": "該当なし"},
]


# ── output_base_name ──
@pytest.mark.parametrize(
    ("filenames", "expected"),
    [
        (["report.pdf"], "metadata_report"),
        (["a.pdf", "b.PDF"], "metadata_a_b"),
        (["調査報告書.Pdf"], "metadata_調査報告書"),
        (["dir/sub\\file.pdf"], "metadata_dir_sub_file"),
        (["report.pdf.pdf"], "metadata_report.pdf"),
        (["notes.txt"], "metadata_notes.txt"),
        ([], "metadata_"),
    ],
)
def test_output_base_name(filenames, expected):
    """「metadata_」に、拡張子 .pdf（大文字・小文字を問わない）を除いた入力ファイル名を「_」でつないで続け、パスの区切り文字は「_」にすること。"""
    assert output_base_name(filenames) == expected


# ── OutputWriter.create_csv ──
def test_create_csv():
    """見出し（No・項目名・DDI-Cパス・生成結果）と項目ごとの行を持つ CSV を作り、カンマ・改行を含む値も 1 つのセルにすること。"""
    text = OutputWriter.create_csv(RESULTS)
    rows = list(csv.reader(io.StringIO(text)))
    assert rows == [
        ["No", "項目名", "DDI-Cパス", "生成結果"],
        ["1", "タイトル", "stdyDscr->citation->titlStmt->titl", "架空調査, 2020"],
        ["13", "URI", "holdings", "https://example.org/fake/1"],
        ["15", "概要", "stdyDscr->stdyInfo->abstract", "1行目\n2行目"],
        ["34", "関連文献", "stdyDscr->othrStdyMat->relPubl", "該当なし"],
    ]


def test_create_csv_empty():
    """生成結果がない場合は、見出しの行だけの CSV を作ること。"""
    assert OutputWriter.create_csv([]) == "No,項目名,DDI-Cパス,生成結果\r\n"


# ── OutputWriter.create_tsv / create_json ──
def test_create_tsv_delegates_to_weko_exporter(monkeypatch):
    """TSV は WEKO3 一括登録用の変換（build_weko_tsv）に生成結果を渡して作ること。"""
    calls = []
    monkeypatch.setattr(output, "build_weko_tsv", lambda results: calls.append(results) or "TSV")
    assert OutputWriter.create_tsv(RESULTS) == "TSV"
    assert calls == [RESULTS]


def test_create_json_delegates_to_cdif_exporter(monkeypatch):
    """JSON は CDIF Core 1.1 の JSON-LD への変換（build_cdif_json_text）に生成結果を渡して作ること。"""
    calls = []
    monkeypatch.setattr(output, "build_cdif_json_text", lambda results: calls.append(results) or "JSON")
    assert OutputWriter.create_json(RESULTS) == "JSON"
    assert calls == [RESULTS]


def test_create_tsv_and_json_contents():
    """実際の変換で、TSV にはタイトルの値を含む行を、JSON-LD には URI を @id とするデータセットを作ること。"""
    tsv = OutputWriter.create_tsv(RESULTS)
    assert tsv.splitlines()[-1].split("\t").count("架空調査, 2020") == 1
    doc = json.loads(OutputWriter.create_json(RESULTS))
    assert doc["@id"] == "https://example.org/fake/1"
    assert doc["schema:name"] == "架空調査, 2020"


# ── OutputWriter.build_output_files ──
def test_build_output_files():
    """CSV（BOM 付き UTF-8）・TSV（BOM なし UTF-8）・JSON-LD の 3 つのファイルを、名前と MIME タイプ・Content-Type 付きで作ること。"""
    files = OutputWriter.build_output_files(RESULTS, "metadata_report")
    assert [f.name for f in files] == [
        "metadata_report.csv", "metadata_report_jdcat22.tsv", "metadata_report_cdif.jsonld",
    ]
    assert all(isinstance(f, OutputFile) for f in files)
    csv_file, tsv_file, json_file = files

    assert csv_file.data.startswith(b"\xef\xbb\xbf")
    assert csv_file.data.decode("utf-8-sig") == OutputWriter.create_csv(RESULTS)
    assert (csv_file.mime, csv_file.content_type) == ("text/csv", "text/csv; charset=utf-8")

    assert not tsv_file.data.startswith(b"\xef\xbb\xbf")
    assert tsv_file.data.decode("utf-8") == OutputWriter.create_tsv(RESULTS)
    assert (tsv_file.mime, tsv_file.content_type) == (
        "text/tab-separated-values", "text/tab-separated-values; charset=utf-8",
    )

    assert not json_file.data.startswith(b"\xef\xbb\xbf")
    assert json.loads(json_file.data.decode("utf-8"))["@id"] == "https://example.org/fake/1"
    assert (json_file.mime, json_file.content_type) == (
        "application/ld+json", "application/ld+json; charset=utf-8",
    )


def test_build_output_files_uses_writer_methods(monkeypatch):
    """各ファイルの内容は create_csv・create_tsv・create_json の結果を符号化したものにすること。"""
    monkeypatch.setattr(OutputWriter, "create_csv", staticmethod(lambda results: "c"))
    monkeypatch.setattr(OutputWriter, "create_tsv", staticmethod(lambda results: "t"))
    monkeypatch.setattr(OutputWriter, "create_json", staticmethod(lambda results: "j"))
    files = OutputWriter.build_output_files([], "base")
    assert [f.data for f in files] == [b"\xef\xbb\xbfc", b"t", b"j"]
