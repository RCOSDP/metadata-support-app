"""chunk_splitter（ファイルごとのテキストのチャンク分割と対応表の作成）の単体テスト。"""
import logging
import threading
import time

from metadata_support.app.custom import chunk_splitter
from metadata_support.app.custom.chunk_splitter import ChunkSplitter
from metadata_support.app.custom.llm import LLMProcessor


class RecordingSplitter:
    """split_text の呼び出しを記録し、「。」で分割した結果を返す。delays でファイルごとに待ち時間を入れる。"""

    def __init__(self, delays=None):
        self.calls = []
        self.threads = set()
        self.delays = delays or {}
        self._lock = threading.Lock()

    def split_text(self, fname, ftext):
        time.sleep(self.delays.get(fname, 0))
        with self._lock:
            self.calls.append((fname, ftext))
            self.threads.add(threading.get_ident())
        return {"fname": fname, "chunks": [s + "。" for s in ftext.split("。") if s]}


def test_split_builds_mappings_in_file_order(caplog):
    """ファイルの順（split_idx の順）に、チャンク・ファイル名・位置情報・1 始まりのチャンク一覧の対応表を作ること。"""
    texts = {"a.pdf": "一文目。二文目。", "b.pdf": "三文目。"}
    with caplog.at_level(logging.INFO, logger=chunk_splitter.__name__):
        result = ChunkSplitter(texts, RecordingSplitter()).split()

    assert result["split_chunks_map"] == {0: ["一文目。", "二文目。"], 1: ["三文目。"]}
    assert result["split_to_file"] == ["a.pdf", "b.pdf"]
    assert result["split_position_info"] == [
        "このテキストはファイル「a.pdf」から句点（。）で分割した2個のチャンクです。",
        "このテキストはファイル「b.pdf」から句点（。）で分割した1個のチャンクです。",
    ]
    assert result["split_text_logs"] == {
        0: {"prompt": "(句点分割: a.pdf)", "response": ""},
        1: {"prompt": "(句点分割: b.pdf)", "response": ""},
    }
    assert result["file_ordered_chunks"] == {"a.pdf": ["", "一文目。", "二文目。"], "b.pdf": ["", "三文目。"]}
    assert result["num_splits"] == 2
    assert result["total_chunks"] == 3
    assert "SPLIT_TEXT_ALL_DONE | splits=2 | total_chunks=3 | num_files=2" in caplog.text


def test_split_keeps_file_order_when_completion_order_differs():
    """先に渡したファイルの分割が後から終わっても、結果は入力したファイルの順に並ぶこと。"""
    texts = {"slow.pdf": "遅い。", "fast.pdf": "速い。"}
    splitter = RecordingSplitter(delays={"slow.pdf": 0.2})
    result = ChunkSplitter(texts, splitter).split()
    assert [c[0] for c in splitter.calls] == ["fast.pdf", "slow.pdf"]  # 完了は fast が先
    assert result["split_to_file"] == ["slow.pdf", "fast.pdf"]
    assert result["split_chunks_map"] == {0: ["遅い。"], 1: ["速い。"]}


def test_split_calls_split_text_for_each_file_in_parallel():
    """各ファイルの split_text を 1 回ずつ、ファイルごとのスレッドで並行して呼び出すこと。"""
    texts = {f"{i}.pdf": f"本文{i}。" for i in range(3)}
    splitter = RecordingSplitter(delays={name: 0.1 for name in texts})
    ChunkSplitter(texts, splitter).split()
    assert sorted(splitter.calls) == sorted(texts.items())
    assert len(splitter.threads) == 3


def test_split_without_files(caplog):
    """ファイルがない場合は、split_text を呼ばずに空の結果を返し、件数 0 をログに記録すること。"""
    splitter = RecordingSplitter()
    with caplog.at_level(logging.INFO, logger=chunk_splitter.__name__):
        result = ChunkSplitter({}, splitter).split()
    assert splitter.calls == []
    assert result == {
        "split_chunks_map": {},
        "split_text_logs": {},
        "split_to_file": [],
        "split_position_info": [],
        "file_ordered_chunks": {},
        "num_splits": 0,
        "total_chunks": 0,
    }
    assert "SPLIT_TEXT_ALL_DONE | splits=0 | total_chunks=0 | num_files=0" in caplog.text


def test_split_with_file_without_chunks():
    """チャンクが 0 個のファイルも、空のチャンク一覧として対応表に含めること。"""
    result = ChunkSplitter({"blank.pdf": ""}, RecordingSplitter()).split()
    assert result["split_chunks_map"] == {0: []}
    assert result["file_ordered_chunks"] == {"blank.pdf": [""]}
    assert result["split_position_info"] == ["このテキストはファイル「blank.pdf」から句点（。）で分割した0個のチャンクです。"]
    assert result["total_chunks"] == 0


def test_split_with_llm_processor():
    """実際の LLMProcessor.split_text（LLM を使わない句点分割）と組み合わせて、チャンクの対応表を作れること。"""
    processor = LLMProcessor(chunk_model=None, vocab_model=None, verbatim_fields=[])
    result = ChunkSplitter({"a.pdf": "調査を行った。回収率は65%。"}, processor).split()
    assert result["split_chunks_map"] == {0: ["調査を行った。", "回収率は65%。"]}
    assert result["file_ordered_chunks"]["a.pdf"] == ["", "調査を行った。", "回収率は65%。"]
