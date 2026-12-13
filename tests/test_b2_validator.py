"""validator（アップロードされた PDF の入力チェック）の単体テスト。"""
import logging
import tomllib
from pathlib import Path

import fitz
import pytest
from conftest import FakeUploadedFile, make_pdf

from metadata_support.app.custom import validator
from metadata_support.app.custom.validator import UploadValidator, _format_mb

REPO_ROOT = Path(__file__).resolve().parents[1]
MB = 1024 * 1024

# ページが 0 枚の PDF（PyMuPDF では保存できないため、最小の構造を直接書く）
EMPTY_PAGES_PDF = (
    b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
    b"2 0 obj<</Type/Pages/Kids[]/Count 0>>endobj\n"
    b"trailer<</Root 1 0 R>>\n%%EOF"
)


def _encrypted_pdf() -> bytes:
    doc = fitz.open()
    try:
        doc.new_page()
        return doc.tobytes(encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="user", owner_pw="owner")
    finally:
        doc.close()


# ── 合計サイズの上限 ─────────────────────────────────────
def test_max_total_upload_bytes_follows_streamlit_config():
    """合計サイズの上限は .streamlit/config.toml の maxUploadSize（MB）を 1MB = 1024^2 バイトで換算した値であること。"""
    with open(REPO_ROOT / ".streamlit" / "config.toml", "rb") as f:
        max_upload_mb = tomllib.load(f)["server"]["maxUploadSize"]
    assert validator.MAX_TOTAL_UPLOAD_MB == max_upload_mb
    assert validator.MAX_TOTAL_UPLOAD_BYTES == max_upload_mb * MB


def test_default_max_total_bytes_is_module_limit():
    """上限を指定しない場合は、モジュールの合計サイズ上限を使うこと。"""
    assert UploadValidator([]).max_total_bytes == validator.MAX_TOTAL_UPLOAD_BYTES


# ── validate ──────────────────────────────────────────────
def test_validate_returns_no_errors_for_valid_pdfs(caplog):
    """正しい PDF だけで、合計サイズが上限以下なら、エラーなし（空のリスト）を返し、警告を出さないこと。"""
    files = [FakeUploadedFile("a.pdf", make_pdf()), FakeUploadedFile("b.pdf", make_pdf([["本文"]]))]
    with caplog.at_level(logging.WARNING, logger=validator.__name__):
        errors = UploadValidator(files).validate()
    assert errors == []
    assert "UPLOAD_VALIDATION_FAILED" not in caplog.text


def test_validate_accepts_total_size_equal_to_limit():
    """合計サイズが上限とちょうど等しい場合は、サイズのエラーにならないこと（境界値）。"""
    data = make_pdf()
    assert UploadValidator([FakeUploadedFile("a.pdf", data)], max_total_bytes=len(data)).validate() == []


def test_validate_reports_total_size_over_limit(caplog):
    """合計サイズが上限を 1 バイトでも超えると、合計と上限を MB で示すエラーを返し、警告を記録すること。"""
    data = make_pdf()
    files = [FakeUploadedFile("a.pdf", data), FakeUploadedFile("b.pdf", data)]
    limit = len(data) * 2 - 1
    with caplog.at_level(logging.WARNING, logger=validator.__name__):
        errors = UploadValidator(files, max_total_bytes=limit).validate()
    assert errors == [
        "アップロードファイルの合計サイズが上限を超えています"
        f"（合計 {_format_mb(len(data) * 2)} / 上限 {_format_mb(limit)}）。"
    ]
    assert "UPLOAD_VALIDATION_FAILED | files=2" in caplog.text


def test_validate_collects_errors_from_all_files():
    """複数のファイルに問題がある場合は、最初のエラーで止めず、全ファイルのエラーをまとめて返すこと。"""
    files = [
        FakeUploadedFile("ok.pdf", make_pdf()),
        FakeUploadedFile("note.txt", "テキスト".encode()),
        FakeUploadedFile("locked.pdf", _encrypted_pdf()),
    ]
    errors = UploadValidator(files).validate()
    assert errors == [
        "「note.txt」はPDFファイルではありません。",
        "「locked.pdf」はパスワードで保護されているため読み込めません。",
    ]


# ── _validate_pdf ─────────────────────────────────────────
def test_validate_pdf_accepts_valid_pdf():
    """ページのある PDF は、エラーなし（None）になること。"""
    assert UploadValidator._validate_pdf("a.pdf", make_pdf()) is None


def test_validate_pdf_accepts_header_within_first_1024_bytes():
    """PDF のヘッダ（%PDF-）が先頭 1024 バイト以内にあれば、先頭になくても PDF と判定すること。"""
    data = b" " * 1000 + make_pdf()
    assert UploadValidator._validate_pdf("a.pdf", data) is None


def test_validate_pdf_rejects_header_after_first_1024_bytes():
    """PDF のヘッダが先頭 1024 バイトより後ろにある場合は、PDF ではないと判定すること（境界値）。"""
    data = b" " * 1020 + make_pdf()  # ヘッダの 5 バイトが 1024 バイト目をまたぐ
    assert UploadValidator._validate_pdf("x.pdf", data) == "「x.pdf」はPDFファイルではありません。"


def test_validate_pdf_rejects_non_pdf():
    """PDF のヘッダがないファイルは、PDF ではないというエラーになること。"""
    assert UploadValidator._validate_pdf("a.docx", b"PK\x03\x04") == "「a.docx」はPDFファイルではありません。"


def test_validate_pdf_rejects_broken_pdf(caplog):
    """ヘッダはあるが PyMuPDF で開けないファイルは、破損の可能性を示すエラーになり、PDF_OPEN_ERROR を記録すること。"""
    with caplog.at_level(logging.WARNING, logger=validator.__name__):
        error = UploadValidator._validate_pdf("broken.pdf", b"%PDF-1.4\ngarbage")
    assert error == "「broken.pdf」はPDFファイルとして読み込めません（破損している可能性があります）。"
    assert "PDF_OPEN_ERROR | file=broken.pdf" in caplog.text


def test_validate_pdf_rejects_password_protected_pdf():
    """パスワードで保護された PDF は、読み込めないというエラーになること。"""
    assert (
        UploadValidator._validate_pdf("locked.pdf", _encrypted_pdf())
        == "「locked.pdf」はパスワードで保護されているため読み込めません。"
    )


def test_validate_pdf_rejects_pdf_without_pages():
    """ページが 0 枚の PDF は、ページがないというエラーになること。"""
    assert UploadValidator._validate_pdf("empty.pdf", EMPTY_PAGES_PDF) == "「empty.pdf」にページがありません。"


def test_validate_pdf_closes_document(monkeypatch):
    """PDF を開いて検査した後は、結果によらずドキュメントを閉じること。"""
    opened = []
    real_open = fitz.open

    def tracking_open(*args, **kwargs):
        doc = real_open(*args, **kwargs)
        opened.append(doc)
        return doc

    valid, locked = make_pdf(), _encrypted_pdf()
    monkeypatch.setattr(validator.fitz, "open", tracking_open)
    UploadValidator._validate_pdf("a.pdf", valid)
    UploadValidator._validate_pdf("locked.pdf", locked)
    assert len(opened) == 2
    assert all(doc.is_closed for doc in opened)


# ── _format_mb ────────────────────────────────────────────
@pytest.mark.parametrize(
    ("num_bytes", "expected"),
    [(0, "0.0MB"), (MB, "1.0MB"), (int(1.25 * MB), "1.2MB"), (30 * MB + 1, "30.0MB")],
)
def test_format_mb(num_bytes, expected):
    """バイト数を 1MB = 1024^2 バイトで換算し、小数 1 桁の MB 表記にすること。"""
    assert _format_mb(num_bytes) == expected
