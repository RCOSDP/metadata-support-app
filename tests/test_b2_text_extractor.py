"""text_extractor（PDF のテキスト抽出・文字化けの判定・OCR への切り替え）の単体テスト。

tesseract は実際には呼ばない（pytesseract を差し替える）。PDF はテストの中で作る。
"""
import logging
import threading
from types import SimpleNamespace

import fitz
import pytest
from conftest import FakeUploadedFile, make_pdf

from metadata_support.app.custom import text_extractor
from metadata_support.app.custom.text_extractor import PDFTextExtractor

LOGGER = text_extractor.__name__
NKO = "߀"  # 文字化けで現れる NKo 文字


def _blank_pdf(pages: int = 1, size: float = 72) -> bytes:
    """文字のない（テキスト層のない）小さなページの PDF を作る。"""
    doc = fitz.open()
    try:
        for _ in range(pages):
            doc.new_page(width=size, height=size)
        return doc.tobytes()
    finally:
        doc.close()


class FakeTesseract:
    """pytesseract の代わり。呼び出しを記録し、ページの画像の幅に応じた文字列を返す。"""

    def __init__(self, delays=None):
        self.calls = []
        self.delays = delays or {}
        self._lock = threading.Lock()

    def image_to_string(self, img, lang=None, config=None):
        width = img.size[0]
        with self._lock:
            self.calls.append({"mode": img.mode, "width": width, "lang": lang, "config": config})
        return f"OCR結果{width}"


# ── extract ───────────────────────────────────────────────
def test_extract_returns_bytes_texts_and_combined_text_in_name_order(caplog):
    """ファイル名の順に読み込み、PDF のバイト列・正規化したテキスト・連結したテキストを返し、ページごとのテキストを保持すること。"""
    b_pdf = make_pdf([["Bの調査の", "本文である。"]])
    a_pdf = make_pdf([["Aの1ページ目。"], ["Aの2ページ目。"]])
    files = [FakeUploadedFile("b.pdf", b_pdf), FakeUploadedFile("a.pdf", a_pdf)]
    extractor = PDFTextExtractor(files)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        pdf_bytes, full_texts, combined = extractor.extract()

    assert list(pdf_bytes) == ["a.pdf", "b.pdf"]
    assert pdf_bytes["b.pdf"] == b_pdf
    assert list(full_texts) == ["a.pdf", "b.pdf"]
    assert full_texts["a.pdf"] == "Aの1ページ目。\nAの2ページ目。"
    assert full_texts["b.pdf"] == "Bの調査の本文である。"  # 日本語どうしのソフト改行は連結
    assert combined == "Aの1ページ目。\nAの2ページ目。\nBの調査の本文である。"
    assert extractor.all_page_texts["a.pdf"] == ["Aの1ページ目。\n", "Aの2ページ目。\n"]
    assert extractor.files_without_text == []
    assert f"TEXT_EXTRACT_DONE | total_chars={len(combined)}" in caplog.text
    assert "OCR_FALLBACK" not in caplog.text


def test_extract_compresses_blank_lines_in_combined_text():
    """連結したテキストでは、段落の区切りなどの連続した改行を 1 つにまとめること。"""
    pdf = make_pdf([["第一段落の文。"], ["第二段落の文。"]])
    extractor = PDFTextExtractor([FakeUploadedFile("a.pdf", pdf)])
    extractor._extract_pdf_pages = lambda _: ["第一段落の文。\n\n\n", "第二段落の文。"]
    _, full_texts, combined = extractor.extract()
    assert full_texts["a.pdf"] == "第一段落の文。\n\n第二段落の文。"
    assert combined == "第一段落の文。\n第二段落の文。"


def test_extract_strips_survey_questions():
    """調査票の PDF では、最初の質問より前の部分（表紙など）だけを残すこと。"""
    lines = ["社会意識調査 調査票。"] + [f"問{i} あなたの年齢を教えてください。" for i in range(1, 7)]
    extractor = PDFTextExtractor([FakeUploadedFile("q.pdf", make_pdf([lines]))])
    _, full_texts, _ = extractor.extract()
    assert full_texts["q.pdf"] == "社会意識調査 調査票。"
    # ページごとのテキストは除去前のまま保持する
    assert "問6" in extractor.all_page_texts["q.pdf"][0]


def test_extract_falls_back_to_ocr_without_text_layer(monkeypatch, caplog):
    """全ページに文字がない PDF では、OCR に切り替え、理由が no_text_layer であることを記録し、OCR の結果をページ区切りで連結すること。"""
    calls = []

    def fake_ocr(pdf_bytes, fname):
        calls.append(fname)
        return ["1ページ目の文字。", "2ページ目の文字。"]

    monkeypatch.setattr(PDFTextExtractor, "_extract_pdf_pages_ocr", staticmethod(fake_ocr))
    extractor = PDFTextExtractor([FakeUploadedFile("scan.pdf", _blank_pdf(pages=2))])
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        _, full_texts, _ = extractor.extract()

    assert calls == ["scan.pdf"]
    assert "OCR_FALLBACK | file=scan.pdf | reason=no_text_layer | original_chars=0" in caplog.text
    assert extractor.all_page_texts["scan.pdf"] == ["1ページ目の文字。", "2ページ目の文字。"]
    assert full_texts["scan.pdf"] == "1ページ目の文字。\n\n2ページ目の文字。"
    assert extractor.files_without_text == []


def test_extract_falls_back_to_ocr_for_garbled_text(monkeypatch, caplog):
    """文字化けしたテキストが抽出された場合は、OCR に切り替え、理由が garbled_text であることを記録すること。"""
    monkeypatch.setattr(
        PDFTextExtractor, "_extract_pdf_pages", staticmethod(lambda _: [NKO * 5 + "abc"])
    )
    monkeypatch.setattr(
        PDFTextExtractor, "_extract_pdf_pages_ocr", staticmethod(lambda b, f: ["正しい文字。"])
    )
    extractor = PDFTextExtractor([FakeUploadedFile("garbled.pdf", make_pdf())])
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        _, full_texts, _ = extractor.extract()
    assert "OCR_FALLBACK | file=garbled.pdf | reason=garbled_text | original_chars=8" in caplog.text
    assert full_texts["garbled.pdf"] == "正しい文字。"


def test_extract_keeps_pymupdf_text_when_ocr_fails(monkeypatch, caplog):
    """OCR を実行できない場合（tesseract がない環境など）は、エラーを記録し、PyMuPDF で抽出したテキストのまま続けること。"""
    garbled = NKO * 5 + "abc"
    monkeypatch.setattr(PDFTextExtractor, "_extract_pdf_pages", staticmethod(lambda _: [garbled]))

    def failing_ocr(pdf_bytes, fname):
        raise RuntimeError("tesseract is not installed")

    monkeypatch.setattr(PDFTextExtractor, "_extract_pdf_pages_ocr", staticmethod(failing_ocr))
    extractor = PDFTextExtractor([FakeUploadedFile("g.pdf", make_pdf())])
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        _, full_texts, _ = extractor.extract()
    assert "OCR_ERROR | file=g.pdf | error=tesseract is not installed" in caplog.text
    assert extractor.all_page_texts["g.pdf"] == [garbled]
    assert full_texts["g.pdf"] == garbled
    assert extractor.files_without_text == []


def test_extract_records_file_without_text_when_ocr_fails(monkeypatch, caplog):
    """テキスト層がなく OCR もできない PDF は、テキストを読み取れなかったファイルとして記録し、空のテキストで続けること。"""

    def failing_ocr(pdf_bytes, fname):
        raise OSError("tesseract not found")

    monkeypatch.setattr(PDFTextExtractor, "_extract_pdf_pages_ocr", staticmethod(failing_ocr))
    files = [FakeUploadedFile("blank.pdf", _blank_pdf()), FakeUploadedFile("ok.pdf", make_pdf([["本文。"]]))]
    extractor = PDFTextExtractor(files)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        _, full_texts, combined = extractor.extract()
    assert extractor.files_without_text == ["blank.pdf"]
    assert "TEXT_NOT_EXTRACTED | file=blank.pdf" in caplog.text
    assert full_texts == {"blank.pdf": "", "ok.pdf": "本文。"}
    assert combined == "\n本文。"


def test_extract_records_file_without_text_when_ocr_reads_nothing(monkeypatch):
    """OCR でも空白しか読み取れなかった PDF（白紙など）は、テキストを読み取れなかったファイルとして記録すること。"""
    monkeypatch.setattr(
        PDFTextExtractor, "_extract_pdf_pages_ocr", staticmethod(lambda b, f: [" \n", "\x0c"])
    )
    extractor = PDFTextExtractor([FakeUploadedFile("white.pdf", _blank_pdf(pages=2))])
    extractor.extract()
    assert extractor.files_without_text == ["white.pdf"]
    assert extractor.all_page_texts["white.pdf"] == [" \n", "\x0c"]


def test_extract_without_files(caplog):
    """ファイルがない場合は、空の結果を返すこと。"""
    with caplog.at_level(logging.INFO, logger=LOGGER):
        assert PDFTextExtractor([]).extract() == ({}, {}, "")
    assert "TEXT_EXTRACT_DONE | total_chars=0" in caplog.text


# ── _extract_pdf_pages ────────────────────────────────────
def test_extract_pdf_pages_returns_raw_text_per_page():
    """ページごとの生のテキスト（改行を含む）を、ページの順に返すこと。"""
    pdf = make_pdf([["1ページ目の1行目", "1ページ目の2行目"], [], ["3ページ目"]])
    assert PDFTextExtractor._extract_pdf_pages(pdf) == ["1ページ目の1行目\n1ページ目の2行目\n", "", "3ページ目\n"]


# ── _ocr_reason・_is_garbled ──────────────────────────────
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", "no_text_layer"),
        (" \n\t　", "no_text_layer"),
        (NKO * 2 + "a" * 98, "garbled_text"),
        ("調査の本文である。", None),
    ],
)
def test_ocr_reason(text, expected):
    """テキストが空白だけなら no_text_layer、文字化けしていれば garbled_text、それ以外は None を返すこと。"""
    assert PDFTextExtractor._ocr_reason(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", False),                         # 空文字列は文字化けではない
        ("調査" * 50, False),                # NKo 文字なし
        (NKO + "a" * 99, False),             # ちょうど 1%（しきい値と同じ）は文字化けではない
        (NKO * 2 + "a" * 98, True),          # 1% を超えると文字化け
        ("߿" * 2 + "a" * 98, True),     # NKo の範囲の末尾の文字も数える
        ("޿" * 2 + "a" * 98, False),    # NKo の範囲外（直前の文字）は数えない
    ],
)
def test_is_garbled(text, expected):
    """NKo 文字（U+07C0〜U+07FF）の割合が 1% を超える場合だけ、文字化けと判定すること（境界値）。"""
    assert PDFTextExtractor._is_garbled(text) is expected


# ── _extract_pdf_pages_ocr ────────────────────────────────
def test_extract_pdf_pages_ocr_renders_pages_and_runs_tesseract(monkeypatch, caplog):
    """各ページを 300DPI のグレースケール画像にして tesseract（日本語・縦書き・英語、PSM 6）に渡し、ページの順に結果を返すこと。"""
    fake = FakeTesseract()
    monkeypatch.setattr(text_extractor, "pytesseract", SimpleNamespace(image_to_string=fake.image_to_string))
    doc = fitz.open()
    for size in (36, 72, 108):  # ページごとに大きさを変え、画像の幅で結果を見分ける
        doc.new_page(width=size, height=size)
    pdf = doc.tobytes()
    doc.close()

    with caplog.at_level(logging.INFO, logger=LOGGER):
        texts = PDFTextExtractor._extract_pdf_pages_ocr(pdf, "scan.pdf")

    # 300DPI では 1pt = 300/72 ピクセル
    assert texts == ["OCR結果150", "OCR結果300", "OCR結果450"]
    assert len(fake.calls) == 3
    assert all(c["mode"] == "L" for c in fake.calls)
    assert all(c["lang"] == "jpn+jpn_vert+eng" and c["config"] == "--psm 6" for c in fake.calls)
    assert f"OCR_DONE | file=scan.pdf | pages=3 | chars={sum(len(t) for t in texts)}" in caplog.text


def test_extract_pdf_pages_ocr_keeps_page_order_when_completion_order_differs(monkeypatch):
    """並列に OCR した結果の完了順が前後しても、ページの順に並べて返すこと。"""
    order = []
    lock = threading.Lock()

    def slow_first_page(img, lang=None, config=None):
        width = img.size[0]
        if width == 150:  # 1 ページ目だけ、ほかのページが終わるまで待つ
            done.wait(timeout=5)
        with lock:
            order.append(width)
            if len(order) == 2:
                done.set()
        return str(width)

    done = threading.Event()
    monkeypatch.setattr(text_extractor, "pytesseract", SimpleNamespace(image_to_string=slow_first_page))
    doc = fitz.open()
    for size in (36, 72, 108):
        doc.new_page(width=size, height=size)
    pdf = doc.tobytes()
    doc.close()

    assert PDFTextExtractor._extract_pdf_pages_ocr(pdf, "a.pdf") == ["150", "300", "450"]
    assert order[-1] == 150


def test_extract_pdf_pages_ocr_propagates_tesseract_error(monkeypatch):
    """tesseract の実行に失敗した場合は、例外をそのまま送出すること（呼び出し元で PyMuPDF のテキストに戻す）。"""

    def failing(img, lang=None, config=None):
        raise RuntimeError("tesseract failed")

    monkeypatch.setattr(text_extractor, "pytesseract", SimpleNamespace(image_to_string=failing))
    with pytest.raises(RuntimeError, match="tesseract failed"):
        PDFTextExtractor._extract_pdf_pages_ocr(_blank_pdf(size=36), "a.pdf")
