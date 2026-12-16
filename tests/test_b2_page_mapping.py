"""page_mapping（チャンクと PDF のページ番号の対応付け）の単体テスト。"""
import logging

import pytest

from metadata_support.app.custom import page_mapping
from metadata_support.app.custom.page_mapping import PageIndex, map_chunks_to_pages, strip_whitespace


# ── strip_whitespace ──────────────────────────────────────
def test_strip_whitespace_removes_all_kinds_of_whitespace():
    """半角・全角の空白、タブ、改行をすべて除き、それ以外の文字は順序どおり残すこと。"""
    assert strip_whitespace(" 調査\t名\n称　A B\r\n") == "調査名称AB"


def test_strip_whitespace_empty():
    """空文字列は空文字列のまま返すこと。"""
    assert strip_whitespace("") == ""


# ── PageIndex ─────────────────────────────────────────────
def test_page_index_cumulative_counts_non_whitespace_chars():
    """ページごとの空白以外の文字数を累積し、None のページは 0 文字として数えること。"""
    index = PageIndex(["あい う\n", None, "", "えお"])
    assert index.page_count == 4
    assert index.cumulative == [3, 3, 3, 5]
    assert index.total_chars == 5


def test_page_index_total_chars_without_pages():
    """ページがない場合は、全体の文字数が 0 になること。"""
    assert PageIndex([]).total_chars == 0


@pytest.mark.parametrize(
    ("char_idx", "expected"),
    [
        (0, 1),     # 先頭
        (2, 1),     # 1 ページ目の最後
        (3, 4),     # 2・3 ページ目は空なので、次の文字は 4 ページ目
        (4, 4),     # 最後の文字
        (5, None),  # 全体の文字数と同じ位置は範囲外
        (-1, None),  # 負の位置は範囲外
    ],
)
def test_page_index_page_of(char_idx, expected):
    """空白を除いたテキスト上の位置（0 始まり）から、その文字があるページ番号（1 始まり）を返し、範囲外は None を返すこと。"""
    index = PageIndex(["あい う\n", None, "", "えお"])
    assert index.page_of(char_idx) == expected


def test_page_index_page_of_without_pages():
    """ページがない場合は、どの位置でも None を返すこと。"""
    assert PageIndex([]).page_of(0) is None


# ── map_chunks_to_pages ───────────────────────────────────
PAGES = ["調査の目的は\n生活意識の把握である。", "調査方法は 個別面接法。\n回収率は65%。"]
FULL_TEXT = "調査の目的は生活意識の把握である。\n調査方法は 個別面接法。\n回収率は65%。"


def test_map_chunks_to_pages_returns_page_ranges(caplog):
    """各チャンクの (開始ページ, 終了ページ) をチャンクと同じ順に返し、すべて対応付けられたら完了をログに記録すること。"""
    chunks = ["調査の目的は生活意識の把握である。", "調査方法は 個別面接法。", "回収率は65%。"]
    with caplog.at_level(logging.INFO, logger=page_mapping.__name__):
        result = map_chunks_to_pages(FULL_TEXT, chunks, PAGES, "a.pdf")
    assert result == [(1, 1), (2, 2), (2, 2)]
    assert "PAGE_MAPPING_DONE | file=a.pdf | chunks=3" in caplog.text
    assert "PAGE_MAPPING_UNMAPPED" not in caplog.text


def test_map_chunks_to_pages_chunk_spanning_pages():
    """ページの境界をまたぐチャンクは、開始と終了で異なるページ番号を返すこと。"""
    result = map_chunks_to_pages(FULL_TEXT, ["把握である。調査方法は"], PAGES)
    assert result == [(1, 2)]


@pytest.mark.parametrize("page_texts", [None, []])
def test_map_chunks_to_pages_without_page_texts(page_texts):
    """ページごとのテキストがない場合は、チャンクの数だけ None を返すこと。"""
    assert map_chunks_to_pages(FULL_TEXT, ["a", "b"], page_texts) == [None, None]


def test_map_chunks_to_pages_ignores_whitespace_differences():
    """正規化で空白・改行が変わっていても、空白以外の文字で照合して対応付けること。"""
    pages = ["Social\nsurvey", "data　set"]
    full_text = "Social survey data set"
    assert map_chunks_to_pages(full_text, ["survey data"], pages) == [(1, 2)]


def test_map_chunks_to_pages_searches_after_previous_match():
    """同じ文が繰り返し出てくる場合は、直前のチャンクの後ろから探し、2 回目の出現のページを返すこと。"""
    pages = ["同じ文。", "同じ文。"]
    full_text = "同じ文。同じ文。"
    assert map_chunks_to_pages(full_text, ["同じ文。", "同じ文。"], pages) == [(1, 1), (2, 2)]


def test_map_chunks_to_pages_retries_from_beginning():
    """直前の一致位置より後ろに見つからないチャンクは、先頭から探し直して対応付けること。"""
    chunks = ["回収率は65%。", "調査の目的は"]
    assert map_chunks_to_pages(FULL_TEXT, chunks, PAGES) == [(2, 2), (1, 1)]


def test_map_chunks_to_pages_unmapped_chunks(caplog):
    """空のチャンク・全文にないチャンク・ページのテキストの範囲外にあるチャンクは None とし、件数を警告に記録すること。"""
    full_text = "あいうえお"
    pages = ["あい", "う"]  # 「えお」はページのテキストにない
    chunks = ["あい", "", None, "かき", "えお"]
    with caplog.at_level(logging.INFO, logger=page_mapping.__name__):
        result = map_chunks_to_pages(full_text, chunks, pages, "b.pdf")
    assert result == [(1, 1), None, None, None, None]
    assert "PAGE_MAPPING_UNMAPPED | file=b.pdf | chunks=5 | unmapped=4" in caplog.text
    assert "PAGE_MAPPING_DONE" not in caplog.text


def test_map_chunks_to_pages_partially_out_of_range_chunk():
    """チャンクの先頭はページの範囲内でも、末尾が範囲外なら None にすること。"""
    assert map_chunks_to_pages("あいうえお", ["うえ"], ["あい", "う"]) == [None]
