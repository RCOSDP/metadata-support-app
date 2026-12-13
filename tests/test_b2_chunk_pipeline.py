"""chunk_pipeline（チャンク分割・ページ番号の対応付け・項目付与を続けて行う処理）の単体テスト。"""
import litellm
from conftest import FakeLLM

from metadata_support.app.custom.chunk_pipeline import ChunkPipeline
from metadata_support.app.custom.llm import LLMProcessor
from metadata_support.extract.bedrock_extractor import TokenUsageTracker, _BedrockModel

GROUPS = [
    {"name": "基本情報", "fields": ["タイトル"], "fields_str": "- **タイトル**: 調査の名称"},
    {"name": "方法", "fields": ["調査方法"], "fields_str": "- **調査方法**: データの収集方法"},
    {"name": "関連資料", "fields": ["関連情報", "関連文献"], "fields_str": "- **関連情報**: 関連する資料"},
]
EXCLUDED = {"関連情報", "関連文献"}  # アプリが項目付与の対象外とする項目（config.CHUNK_EXCLUDED_FIELDS）


class FakeProcessor:
    """split_text（「。」で分割）と annotate_chunks（各チャンクにグループ名を付与）を持つ偽物。"""

    def __init__(self):
        self.annotate_calls = []

    def split_text(self, fname, ftext):
        return {"fname": fname, "chunks": [s + "。" for s in ftext.split("。") if s]}

    def annotate_chunks(self, split_idx, chunks, group_name, group_fields_str, position_info="",
                        prev_split_chunks=None, next_split_chunks=None):
        self.annotate_calls.append((split_idx, list(chunks), group_name))
        results = [{"field": group_name, "chunk_text": c, "local_chunk_id": i + 1} for i, c in enumerate(chunks)]
        return {"results": results, "prompt": "p", "response": "r", "usage": None}


# ── run ───────────────────────────────────────────────────
def test_run_combines_split_annotation_and_page_results():
    """分割の結果・項目付与の結果・チャンクのページ番号を 1 つの辞書にまとめて返すこと。"""
    texts = {"a.pdf": "一文目。二文目。", "b.pdf": "三文目。"}
    pages = {"a.pdf": ["一文目。\n", "二文目。\n"], "b.pdf": ["三文目。"]}
    processor = FakeProcessor()
    result = ChunkPipeline(texts, processor, GROUPS, excluded_fields=EXCLUDED, all_page_texts=pages).run()

    assert set(result) == {
        "split_chunks_map", "split_text_logs", "split_to_file", "split_position_info",
        "file_ordered_chunks", "num_splits", "total_chunks",
        "all_chunks", "split_logs", "file_chunk_pages",
    }
    assert result["split_chunks_map"] == {0: ["一文目。", "二文目。"], 1: ["三文目。"]}
    assert result["file_chunk_pages"] == {"a.pdf": [None, (1, 1), (2, 2)], "b.pdf": [None, (1, 1)]}
    assert sorted((c["source_file"], c["field"], c["doc_chunk_no"]) for c in result["all_chunks"]) == [
        ("a.pdf", "基本情報", 1), ("a.pdf", "基本情報", 2), ("a.pdf", "方法", 1), ("a.pdf", "方法", 2),
        ("b.pdf", "基本情報", 1), ("b.pdf", "方法", 1),
    ]
    # 項目がすべて対象外の項目であるグループ（関連資料）は送らない
    assert {call[2] for call in processor.annotate_calls} == {"基本情報", "方法"}


def test_run_passes_tuning_values_to_annotator():
    """バッチの大きさと対象外とする項目の指定を、項目付与に渡すこと。"""
    processor = FakeProcessor()
    ChunkPipeline(
        {"a.pdf": "一。二。三。"}, processor, GROUPS, batch_size=2, max_workers=1,
        excluded_fields={"調査方法", "関連情報", "関連文献"},
    ).run()
    assert sorted(processor.annotate_calls) == [
        (0, ["一。", "二。"], "基本情報"),
        (0, ["三。"], "基本情報"),
    ]


def test_run_without_page_texts():
    """ページごとのテキストを渡さない場合は、各チャンクのページ番号を None にすること。"""
    result = ChunkPipeline({"a.pdf": "一文目。二文目。"}, FakeProcessor(), GROUPS).run()
    assert result["file_chunk_pages"] == {"a.pdf": [None, None, None]}


def test_run_with_llm_processor_and_fake_llm(monkeypatch):
    """実際の LLMProcessor と _BedrockModel（litellm.completion は FakeLLM に差し替え）で、チャンクに項目と確信度を付与できること。"""
    llm = FakeLLM()
    monkeypatch.setattr(litellm, "completion", llm)
    tracker = TokenUsageTracker()
    model = _BedrockModel("bedrock/jp.anthropic.claude-haiku-5-5", tracker=tracker)
    processor = LLMProcessor(chunk_model=model, vocab_model=None, verbatim_fields=[])
    texts = {"r.pdf": "調査名称は社会意識調査である。調査方法は個別面接法である。回収率は65%であった。"}
    pages = {"r.pdf": ["調査名称は社会意識調査である。\n", "調査方法は個別面接法である。\n回収率は65%であった。"]}

    result = ChunkPipeline(texts, processor, GROUPS, excluded_fields=EXCLUDED, all_page_texts=pages).run()

    got = sorted((c["field"], c["chunk_text"], c["confidence"], c["doc_chunk_no"]) for c in result["all_chunks"])
    assert got == [
        ("タイトル", "調査名称は社会意識調査である。", 4.0, 1),
        ("調査方法", "調査方法は個別面接法である。", 4.0, 2),
    ]
    assert result["file_chunk_pages"]["r.pdf"] == [None, (1, 1), (2, 2), (2, 2)]
    assert len(llm.calls_of("annotate")) == 2  # 1 バッチ × 2 グループ
    usage = tracker.snapshot()
    assert usage[("bedrock/jp.anthropic.claude-haiku-5-5", "annotate")]["calls"] == 2


# ── build_file_chunk_pages ────────────────────────────────
def test_build_file_chunk_pages_is_one_based():
    """ファイルごとのページ番号のリストは、チャンクの一覧と同じく 1 始まり（先頭はダミーの None）にすること。"""
    pages = ChunkPipeline.build_file_chunk_pages(
        {"a.pdf": "一文目。二文目。"},
        {"a.pdf": ["", "一文目。", "二文目。"]},
        {"a.pdf": ["一文目。", "二文目。"]},
    )
    assert pages == {"a.pdf": [None, (1, 1), (2, 2)]}


def test_build_file_chunk_pages_without_full_text_or_pages():
    """全文やページごとのテキストがないファイルは、チャンクのページ番号を None にすること。"""
    pages = ChunkPipeline.build_file_chunk_pages(
        {"b.pdf": "本文。"},
        {"a.pdf": ["", "一文目。"], "b.pdf": ["", "本文。"]},
        {"a.pdf": ["一文目。"]},
    )
    assert pages == {"a.pdf": [None, None], "b.pdf": [None, None]}


def test_build_file_chunk_pages_without_files():
    """ファイルがない場合は、空の辞書を返すこと。"""
    assert ChunkPipeline.build_file_chunk_pages({}, {}, {}) == {}
