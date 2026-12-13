"""分割済みチャンクにメタデータ項目（フィールド）を付与するクラス。"""
import logging
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

logger = logging.getLogger(__name__)


class FieldAnnotator:
    """`llm_processor.annotate_chunks` を並列実行して、各チャンクに該当項目を付与する。

    入力:
      - split_chunks_map: {split_idx: [chunk, ...]}
      - split_position_info: [pos_info, ...]（split_idx 順）
      - split_to_file: [fname, ...]（split_idx 順）
      - field_groups: [{"name": str, "fields": [str, ...], "fields_str": str, ...}, ...]
      - llm_processor: `annotate_chunks(split_idx, batch_chunks, group_name,
                                       group_fields_str, position_info,
                                       prev_ctx=None, next_ctx=None)` を持つオブジェクト
      - excluded_fields: 項目付与の対象外とする項目名。項目がすべてここに含まれるグループは送らない
        （デフォルト: なし。グループ名は LLM が付けるため、項目名で判定する）

    出力:
      - all_chunks: list[dict] - 各要素は annotate 結果に doc_chunk_no/source_file を付加したもの
      - split_logs: dict[(split_idx, group_name, batch_start), {"prompt", "response"}]
    """

    def __init__(
        self,
        split_chunks_map: dict[int, list[str]],
        split_position_info: list[str],
        split_to_file: list[str],
        field_groups: list[dict],
        llm_processor,
        *,
        batch_size: int = 50,
        max_workers: int = 20,
        excluded_fields=None,
    ):
        self.split_chunks_map = split_chunks_map
        self.split_position_info = split_position_info
        self.split_to_file = split_to_file
        self.field_groups = field_groups
        self.llm_processor = llm_processor
        self.batch_size = batch_size
        self.max_workers = max_workers
        self.excluded_fields = frozenset(excluded_fields or ())

        self.all_chunks: list[dict] = []
        self.split_logs: dict[tuple, dict] = {}

    def annotate(self) -> dict:
        """全分割チャンクにメタデータ項目を付与して結果を返す。

        戻り値: {"all_chunks": list[dict], "split_logs": dict}
        """
        active_groups = []
        for g in self.field_groups:
            if set(g["fields"]) <= self.excluded_fields:
                logger.info("ANNOTATE_GROUP_SKIP | group=%s | fields=%s", g["name"], ",".join(g["fields"]))
                continue
            active_groups.append(g)
        if not active_groups or not self.split_chunks_map:
            logger.info("LLM_CHUNK_SPLIT_DONE | total_chunks=0")
            return self._result()

        # 同じバッチのチャンクは、項目のグループの数だけ LLM に送る。チャンクの部分はプロンプトキャッシュに
        # 載せるため（LLMProcessor.annotate_chunks）、バッチごとに 1 つ目のグループを先に送り、その応答が
        # 返ってから（キャッシュが書き込まれてから）残りのグループを送る。異なるバッチどうしは並行して処理する。
        split_results: dict[tuple, list] = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {}
            remaining_groups = {}  # 1 つ目のグループの future -> (呼び出しの引数, 残りのグループ)

            def submit(args: tuple, group: dict):
                idx, batch_chunks, pos_info, prev_ctx, next_ctx, batch_start = args
                future = executor.submit(
                    self.llm_processor.annotate_chunks,
                    idx, batch_chunks, group["name"], group["fields_str"],
                    pos_info, prev_ctx, next_ctx,
                )
                futures[future] = (idx, group["name"], batch_start)
                return future

            for idx, chunks in self.split_chunks_map.items():
                if not chunks:
                    continue
                for batch_start in range(0, len(chunks), self.batch_size):
                    batch_end = min(batch_start + self.batch_size, len(chunks))
                    prev_ctx = chunks[max(0, batch_start - 2):batch_start]
                    next_ctx = chunks[batch_end:batch_end + 2]
                    pos_info = (
                        self.split_position_info[idx]
                        if idx < len(self.split_position_info) else ""
                    )
                    args = (
                        idx, chunks[batch_start:batch_end], pos_info,
                        prev_ctx if prev_ctx else None,
                        next_ctx if next_ctx else None,
                        batch_start,
                    )
                    first = submit(args, active_groups[0])
                    remaining_groups[first] = (args, active_groups[1:])

            # 待機中のワーカーからは送らず、ここで完了を待ってから残りのグループを送る（ワーカーが
            # 互いの完了を待ち合って止まることを防ぐ）
            pending = set(futures)
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    key = futures[future]
                    result = future.result()
                    split_results[key] = result["results"]
                    self.split_logs[key] = {
                        "prompt": result["prompt"],
                        "response": result["response"],
                        "usage": result.get("usage"),
                    }
                    args, rest = remaining_groups.pop(future, (None, []))
                    for group in rest:
                        pending.add(submit(args, group))

        # 結果を集約し、バッチオフセットを加算して doc_chunk_no を算出
        for (idx, _group_name, batch_start), results in sorted(split_results.items()):
            for chunk in results:
                chunk["doc_chunk_no"] = batch_start + chunk.get("local_chunk_id", 0)
                chunk["source_file"] = (
                    self.split_to_file[idx] if idx < len(self.split_to_file) else ""
                )
                self.all_chunks.append(chunk)

        logger.info("LLM_CHUNK_SPLIT_DONE | total_chunks=%d", len(self.all_chunks))
        return self._result()

    def _result(self) -> dict:
        return {
            "all_chunks": self.all_chunks,
            "split_logs": self.split_logs,
        }
