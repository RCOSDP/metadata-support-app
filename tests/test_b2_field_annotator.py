"""field_annotator（バッチ・項目グループごとのチャンクへの項目付与）の単体テスト。"""
import logging
import threading

import pytest

from metadata_support.app.custom import field_annotator
from metadata_support.app.custom.field_annotator import FieldAnnotator


def group(name: str, *fields: str) -> dict:
    return {"name": name, "fields": list(fields), "fields_str": "\n".join(f"- **{f}**: 説明" for f in fields)}


GROUPS = [group("基本情報", "タイトル"), group("方法", "調査方法"), group("関連資料", "関連情報", "関連文献")]
EXCLUDED = {"関連情報", "関連文献"}  # アプリが項目付与の対象外とする項目（config.CHUNK_EXCLUDED_FIELDS）


class FakeAnnotator:
    """annotate_chunks の呼び出しを記録し、バッチの各チャンクにグループ名を項目として付与した結果を返す。

    hook(call) を指定すると、呼び出しの最初に実行する（待ち合わせなどに使う）。
    """

    def __init__(self, hook=None):
        self.calls: list[dict] = []
        self.events: list[tuple] = []
        self.hook = hook
        self._lock = threading.Lock()

    def annotate_chunks(self, split_idx, chunks, group_name, group_fields_str, position_info="",
                        prev_split_chunks=None, next_split_chunks=None):
        call = {
            "split_idx": split_idx, "chunks": list(chunks), "group": group_name,
            "fields_str": group_fields_str, "position_info": position_info,
            "prev": prev_split_chunks, "next": next_split_chunks,
        }
        key = (split_idx, chunks[0], group_name)
        with self._lock:
            self.calls.append(call)
            self.events.append(("start", key))
        if self.hook:
            self.hook(call)
        results = [
            {"field": group_name, "chunk_text": c, "local_chunk_id": i + 1}
            for i, c in enumerate(chunks)
        ]
        with self._lock:
            self.events.append(("end", key))
        return {
            "results": results,
            "prompt": f"prompt:{split_idx}:{group_name}:{chunks[0]}",
            "response": f"response:{group_name}",
            "usage": {"input_tokens": len(chunks)},
        }


def make_annotator(split_chunks_map, processor, groups=GROUPS, **kwargs):
    # アプリと同じく、関連情報・関連文献を対象外とする（指定がある場合はそれに従う）
    kwargs.setdefault("excluded_fields", EXCLUDED)
    n = len(split_chunks_map)
    return FieldAnnotator(
        split_chunks_map=split_chunks_map,
        split_position_info=[f"位置{i}" for i in range(n)],
        split_to_file=[f"file{i}.pdf" for i in range(n)],
        field_groups=groups,
        llm_processor=processor,
        **kwargs,
    )


# ── バッチへの分割と呼び出しの引数 ─────────────────────────
def test_annotate_splits_chunks_into_batches_with_context():
    """チャンクを batch_size ごとのバッチに分け、各バッチに前後 2 チャンクずつの文脈（なければ None）と位置情報を渡すこと。"""
    chunks = [f"c{i}" for i in range(5)]
    processor = FakeAnnotator()
    make_annotator({0: chunks}, processor, groups=[group("基本情報", "タイトル")], batch_size=2).annotate()

    calls = sorted(processor.calls, key=lambda c: c["chunks"][0])
    assert [c["chunks"] for c in calls] == [["c0", "c1"], ["c2", "c3"], ["c4"]]
    assert [c["prev"] for c in calls] == [None, ["c0", "c1"], ["c2", "c3"]]
    assert [c["next"] for c in calls] == [["c2", "c3"], ["c4"], None]
    assert all(c["position_info"] == "位置0" for c in calls)
    assert all(c["fields_str"] == "- **タイトル**: 説明" for c in calls)


def test_annotate_sends_each_batch_for_every_active_group():
    """各バッチを、項目がすべて対象外の項目であるグループ以外のすべてのグループについて 1 回ずつ送ること。"""
    processor = FakeAnnotator()
    make_annotator({0: ["a", "b", "c"], 1: ["d"]}, processor, batch_size=2, excluded_fields=EXCLUDED).annotate()
    sent = sorted((c["split_idx"], c["chunks"][0], c["group"]) for c in processor.calls)
    assert sent == [
        (0, "a", "基本情報"), (0, "a", "方法"),
        (0, "c", "基本情報"), (0, "c", "方法"),
        (1, "d", "基本情報"), (1, "d", "方法"),
    ]


def test_annotate_sends_all_groups_without_excluded_fields():
    """対象外の項目を指定しない場合は、すべてのグループを送ること。"""
    processor = FakeAnnotator()
    make_annotator({0: ["a"]}, processor, excluded_fields=None).annotate()
    assert sorted(c["group"] for c in processor.calls) == ["基本情報", "方法", "関連資料"]


@pytest.mark.parametrize("group_name", ["関連資料", "外部情報", "任意の名前"])
def test_annotate_skips_group_by_fields_not_by_name(group_name, caplog):
    """グループ名によらず、項目がすべて対象外の項目であるグループは送らずにログに記録し、対象外でない項目を含むグループは送ること。"""
    groups = [group("基本情報", "タイトル", "関連情報"), group(group_name, "関連文献", "関連情報")]
    processor = FakeAnnotator()
    with caplog.at_level(logging.INFO, logger=field_annotator.__name__):
        make_annotator({0: ["a"]}, processor, groups=groups, excluded_fields=EXCLUDED).annotate()
    assert [c["group"] for c in processor.calls] == ["基本情報"]
    assert f"ANNOTATE_GROUP_SKIP | group={group_name} | fields=関連文献,関連情報" in caplog.text


# ── 送る順序（1 つ目のグループを先に送る） ─────────────────
def test_annotate_sends_first_group_before_remaining_groups():
    """各バッチでは、1 つ目のグループの応答が返ってから、残りのグループを送ること（プロンプトキャッシュを書き込んでから読ませるため）。"""
    groups = [group("G1", "タイトル"), group("G2", "概要"), group("G3", "調査方法")]
    processor = FakeAnnotator()
    make_annotator({0: ["a", "b", "c"], 1: ["d"]}, processor, groups=groups, batch_size=2).annotate()

    events = processor.events
    for split_idx, first_chunk in [(0, "a"), (0, "c"), (1, "d")]:
        first_end = events.index(("end", (split_idx, first_chunk, "G1")))
        for rest in ("G2", "G3"):
            assert events.index(("start", (split_idx, first_chunk, rest))) > first_end


def test_annotate_processes_batches_in_parallel():
    """異なるバッチの 1 つ目のグループは、互いの完了を待たずに並行して送ること。"""
    barrier = threading.Barrier(3, timeout=5)

    def wait_for_other_batches(call):
        if call["group"] == "基本情報":
            barrier.wait()  # 3 バッチの 1 つ目のグループが同時に処理中でなければ、時間切れで失敗する

    processor = FakeAnnotator(hook=wait_for_other_batches)
    result = make_annotator({0: ["a", "b"], 1: ["c"]}, processor, batch_size=1).annotate()
    assert len(result["all_chunks"]) == 6


def test_annotate_does_not_deadlock_with_single_worker():
    """ワーカーが 1 つでも、残りのグループの送信を待ち合って止まることなく、すべての呼び出しを終えること。"""
    processor = FakeAnnotator()
    result = make_annotator({0: ["a", "b"], 1: ["c"]}, processor, batch_size=1, max_workers=1).annotate()
    assert len(processor.calls) == 6
    assert len(result["all_chunks"]) == 6


# ── 結果の集約 ────────────────────────────────────────────
def test_annotate_aggregates_results_with_document_chunk_numbers(caplog):
    """結果に、バッチの先頭位置を加えた文書内のチャンク番号と元のファイル名を付け、分割・グループ名・バッチの順に並べること。"""
    processor = FakeAnnotator()
    with caplog.at_level(logging.INFO, logger=field_annotator.__name__):
        result = make_annotator({0: ["a", "b", "c"], 1: ["d"]}, processor, batch_size=2).annotate()

    got = [(c["source_file"], c["field"], c["chunk_text"], c["doc_chunk_no"]) for c in result["all_chunks"]]
    # グループ名は文字コードの順（「基本情報」→「方法」）に並ぶ
    assert got == [
        ("file0.pdf", "基本情報", "a", 1), ("file0.pdf", "基本情報", "b", 2), ("file0.pdf", "基本情報", "c", 3),
        ("file0.pdf", "方法", "a", 1), ("file0.pdf", "方法", "b", 2), ("file0.pdf", "方法", "c", 3),
        ("file1.pdf", "基本情報", "d", 1),
        ("file1.pdf", "方法", "d", 1),
    ]
    assert "LLM_CHUNK_SPLIT_DONE | total_chunks=8" in caplog.text


def test_annotate_records_prompt_response_and_usage_per_call():
    """呼び出しごとに、(分割番号, グループ名, バッチの先頭位置) をキーとして、プロンプト・応答・使用量を記録すること。"""
    processor = FakeAnnotator()
    result = make_annotator({0: ["a", "b", "c"]}, processor, groups=[group("基本情報", "タイトル")],
                            batch_size=2).annotate()
    assert result["split_logs"] == {
        (0, "基本情報", 0): {"prompt": "prompt:0:基本情報:a", "response": "response:基本情報", "usage": {"input_tokens": 2}},
        (0, "基本情報", 2): {"prompt": "prompt:0:基本情報:c", "response": "response:基本情報", "usage": {"input_tokens": 1}},
    }


def test_annotate_handles_missing_usage_and_local_chunk_id():
    """応答に使用量がない場合は None を記録し、ローカルのチャンク番号がない結果はバッチの先頭位置を文書内の番号にすること。"""

    class NoUsage:
        def annotate_chunks(self, split_idx, chunks, *args):
            return {"results": [{"field": "タイトル", "chunk_text": chunks[0]}], "prompt": "p", "response": "r"}

    result = make_annotator({0: ["a", "b", "c"]}, NoUsage(), groups=[group("基本情報", "タイトル")],
                            batch_size=2).annotate()
    assert [c["doc_chunk_no"] for c in result["all_chunks"]] == [0, 2]
    assert all(log["usage"] is None for log in result["split_logs"].values())


def test_annotate_without_position_info_and_file_names():
    """分割番号に対応する位置情報・ファイル名がない場合は、空文字列を使うこと。"""
    processor = FakeAnnotator()
    result = FieldAnnotator(
        split_chunks_map={0: ["a"]},
        split_position_info=[],
        split_to_file=[],
        field_groups=[group("基本情報", "タイトル")],
        llm_processor=processor,
    ).annotate()
    assert processor.calls[0]["position_info"] == ""
    assert result["all_chunks"][0]["source_file"] == ""


def test_annotate_skips_splits_without_chunks():
    """チャンクが 0 個の分割は、LLM に送らないこと。"""
    processor = FakeAnnotator()
    result = make_annotator({0: [], 1: ["a"]}, processor, groups=[group("基本情報", "タイトル")]).annotate()
    assert [c["split_idx"] for c in processor.calls] == [1]
    assert result["all_chunks"][0]["source_file"] == "file1.pdf"


# ── 送るものがない場合 ─────────────────────────────────────
@pytest.mark.parametrize(
    ("split_chunks_map", "groups"),
    [
        ({0: ["a"]}, [group("関連資料", "関連情報")]),  # 対象外の項目だけのグループしかない
        ({0: ["a"]}, []),                               # グループがない
        ({}, GROUPS),                                   # 分割がない
    ],
)
def test_annotate_without_active_groups_or_splits(split_chunks_map, groups, caplog):
    """送るグループか分割がない場合は、LLM を呼ばずに空の結果を返し、件数 0 をログに記録すること。"""
    processor = FakeAnnotator()
    with caplog.at_level(logging.INFO, logger=field_annotator.__name__):
        result = make_annotator(split_chunks_map, processor, groups=groups, excluded_fields=EXCLUDED).annotate()
    assert processor.calls == []
    assert result == {"all_chunks": [], "split_logs": {}}
    assert "LLM_CHUNK_SPLIT_DONE | total_chunks=0" in caplog.text


def test_annotate_propagates_processor_error():
    """項目付与の処理で例外が起きた場合は、その例外を呼び出し元に送出すること。"""

    class Failing:
        def annotate_chunks(self, *args):
            raise RuntimeError("annotate failed")

    with pytest.raises(RuntimeError, match="annotate failed"):
        make_annotator({0: ["a"]}, Failing()).annotate()
