"""text_utils（調査票部分の除去、PDF テキストの正規化）の単体テスト。"""
import logging

import pytest

from metadata_support.app.custom import text_utils
from metadata_support.app.custom.config import _QUESTION_THRESHOLD
from metadata_support.app.custom.text_utils import TextPreprocessor


def _questions(count: int, start: int = 1) -> str:
    """行頭に質問マーカー（問N）を持つ行を count 行作る。"""
    return "\n".join(f"問{i} あなたの年齢を教えてください。" for i in range(start, start + count))


# ── strip_survey_questions ────────────────────────────────
def test_strip_survey_questions_keeps_text_below_threshold(caplog):
    """質問マーカーがしきい値（5 個）未満なら、調査票と判定せず、テキストをそのまま返すこと（境界値）。"""
    text = "表紙\n調査の概要\n" + _questions(_QUESTION_THRESHOLD - 1)
    with caplog.at_level(logging.INFO, logger=text_utils.__name__):
        assert TextPreprocessor.strip_survey_questions(text, "a.pdf") == text
    assert "STRIP_SURVEY_QUESTIONS" not in caplog.text


def test_strip_survey_questions_cuts_before_first_marker(caplog):
    """質問マーカーがしきい値以上なら、最初の質問マーカーの行より前のテキストだけを返し、ログに件数を記録すること。"""
    text = "社会意識調査 調査票\n実施：調査研究所\n" + _questions(_QUESTION_THRESHOLD)
    with caplog.at_level(logging.INFO, logger=text_utils.__name__):
        kept = TextPreprocessor.strip_survey_questions(text, "q.pdf")
    assert kept == "社会意識調査 調査票\n実施：調査研究所"
    assert f"STRIP_SURVEY_QUESTIONS | file=q.pdf | markers={_QUESTION_THRESHOLD}" in caplog.text


def test_strip_survey_questions_recognizes_marker_variants():
    """「問」のほか、OCR の誤認識である「目」「闘」、全角ピリオド付きの番号も質問マーカーとして数えること。"""
    text = "表紙\n" + "\n".join(
        ["問1 質問", "目2 質問", "闘3 質問", "問4． 質問", "  問5. 質問"]
    )
    assert TextPreprocessor.strip_survey_questions(text) == "表紙"


def test_strip_survey_questions_ignores_markers_in_middle_of_line():
    """行の途中にある「問1」は質問マーカーとして数えないこと。"""
    text = "本文\n" + "\n".join(f"前回の問{i} を参照する。" for i in range(1, 8))
    assert TextPreprocessor.strip_survey_questions(text) == text


def test_strip_survey_questions_returns_empty_when_text_starts_with_marker():
    """テキストが質問マーカーで始まる場合は、前に残す部分がないため、空文字列を返すこと。"""
    text = _questions(_QUESTION_THRESHOLD + 1)
    assert TextPreprocessor.strip_survey_questions(text) == ""


def test_strip_survey_questions_returns_empty_when_first_line_is_blank():
    """先頭の改行の直後が質問マーカーの場合も、空文字列を返すこと。"""
    text = "\n" + _questions(_QUESTION_THRESHOLD)
    assert TextPreprocessor.strip_survey_questions(text) == ""


# ── normalize_pdf_text ────────────────────────────────────
def test_normalize_pdf_text_joins_japanese_soft_breaks(caplog):
    """日本語どうしの間のソフト改行は、空白を挟まずに連結し、処理前後の文字数をログに記録すること。"""
    with caplog.at_level(logging.INFO, logger=text_utils.__name__):
        result = TextPreprocessor.normalize_pdf_text("全国の成人を\n対象とした調査", "a.pdf")
    assert result == "全国の成人を対象とした調査"
    assert "NORMALIZE_PDF_TEXT | file=a.pdf | before=14 chars | after=13 chars" in caplog.text


@pytest.mark.parametrize("end", ["。", "？", "！", ".", "!", "?"])
def test_normalize_pdf_text_keeps_break_after_sentence_end(end):
    """文末の文字（。？！.!?）の直後の改行は残すこと。"""
    assert TextPreprocessor.normalize_pdf_text(f"一文目{end}\n二文目") == f"一文目{end}\n二文目"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Survey\n調査", "Survey 調査"),      # 前が英数字
        ("調査\n2020年", "調査 2020年"),       # 後ろが英数字
        ("social\nsurvey", "social survey"),  # 両方が英数字
    ],
)
def test_normalize_pdf_text_joins_alnum_boundary_with_space(text, expected):
    """英数字を含む境界のソフト改行は、半角スペース 1 つで連結すること。"""
    assert TextPreprocessor.normalize_pdf_text(text) == expected


def test_normalize_pdf_text_does_not_treat_fullwidth_digits_as_alnum():
    """全角の数字は英数字（ASCII）として扱わず、日本語と同じく空白なしで連結すること。"""
    assert TextPreprocessor.normalize_pdf_text("第\n２回") == "第２回"


def test_normalize_pdf_text_keeps_paragraph_breaks():
    """空白だけの行を含む連続した改行は、段落の区切り（改行 2 つ）にまとめて残すこと。"""
    text = "第一段落の\n文章\n \t\n\n\n第二段落"
    assert TextPreprocessor.normalize_pdf_text(text) == "第一段落の文章\n\n第二段落"


def test_normalize_pdf_text_removes_trailing_spaces_and_collapses_spaces():
    """行末の空白・タブを除き、連続する半角スペースを 1 つにまとめ、前後の空白を除くこと。"""
    text = "  Social   survey \t\nデータ  "
    assert TextPreprocessor.normalize_pdf_text(text) == "Social survey データ"


def test_normalize_pdf_text_handles_leading_newline():
    """先頭の改行（直前の文字がない）は、後ろの文字に応じて処理し、最後に前後の空白として除くこと。"""
    assert TextPreprocessor.normalize_pdf_text("\nABC") == "ABC"
    assert TextPreprocessor.normalize_pdf_text("\n調査") == "調査"


def test_normalize_pdf_text_handles_trailing_newline():
    """末尾の改行（直後の文字がない）も、エラーにならずに処理すること。"""
    assert TextPreprocessor.normalize_pdf_text("調査\n") == "調査"


def test_normalize_pdf_text_empty():
    """空文字列は空文字列のまま返すこと。"""
    assert TextPreprocessor.normalize_pdf_text("") == ""
