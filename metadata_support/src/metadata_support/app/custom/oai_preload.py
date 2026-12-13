"""外部リポジトリ（config/external_repositories.toml で method = "oai_pmh" のもの）のレコードの事前取得。

アプリ（Streamlit）を起動する前に、コンテナの起動時に実行する。
最初に画面を開いた利用者が、全件の取得を待たされないようにするため。

    python -m metadata_support.app.custom.oai_preload

- 対象のリポジトリを並行して取得する（初期の設定では JGSSDDS・RUDA・CSRDA の 3 つ）。
- 実行するたびに全件を取得し直す。前回の分は取得の前に削除する（検証環境ではコンテナを毎日作り直すため
  もともと残っていない。ローカルでも同じ状態から始めるため）。
- 全件を取得できなかったリポジトリは、最大 3 回まで取得を試す（再試行は 2 回）。全ページを読めても 0 件
  だった場合も、全件を取得できなかったものとして扱う（取得先が「該当なし」を返した、メタデータの形式が
  変わって全件を読み飛ばした、など）。
- 3 回とも全件を取得できなかった場合は、最も多く取得できた回の分を保存する。一部が欠けた状態でも
  アプリを起動する。欠けたことは実行ログに残す。
- 保存先は {OAI_DB_PATH}/preloaded/ の下。レコードは records_{リポジトリ名}.json、取得の結果（状態・件数・
  試行回数）は status_{リポジトリ名}.json。
- 取得に失敗しても終了コードは 0 にする（続けてアプリを起動するため）。

アプリは保存済みのファイルを読み込むだけで、取得はしない（app_custom_no_vector.py の _load_oai_repos）。
取得の結果は、画面に注意を表示するために使う（preload_notice.py）。
"""
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from metadata_support.app.custom.bm25_preload import BM25PreloadStore
from metadata_support.app.custom.external_repositories import preload_repository_keys
from metadata_support.app.custom.log_config import configure_logging
from metadata_support.app.custom.paths import default_home_dir, default_oai_db_base_path
from metadata_support.wrappers.literature.oai_pmh_wrapper import (
    OAI_REPOSITORIES,
    fetch_oai_records_with_status,
)

# `python -m` で実行すると __name__ は "__main__" になり、アプリのロガー（metadata_support 配下）に
# 含まれず INFO のログが出力されないため、名前を固定する
logger = logging.getLogger("metadata_support.app.custom.oai_preload")

# 事前取得するリポジトリ。設定ファイルで有効な、method = "oai_pmh" のもの（記載順）。
# JDCAT（method = "jdcat_api"）は検索 API でその都度検索するため対象外
PRELOAD_REPOS = preload_repository_keys(OAI_REPOSITORIES)
PRELOAD_SUBDIR = "preloaded"
# 取得を試す回数（初回 + 再試行 2 回）と、再試行までの待ち時間
MAX_ATTEMPTS = 3
RETRY_WAIT_SEC = 30

# 取得結果の状態
STATUS_COMPLETE = "complete"        # 全件を取得した
STATUS_INCOMPLETE = "incomplete"    # 全件は取得できなかったが、取得できた分を保存した
STATUS_FAILED = "failed"            # 1 件も取得できなかった（保存しない）


def preload_dir(base_path: str) -> str:
    """事前取得したレコードの保存先のフォルダ。"""
    return os.path.join(base_path, PRELOAD_SUBDIR)


def fetch_repo(repo: str) -> tuple[list[dict], bool]:
    """1 つのリポジトリの全件を 1 回取得する。戻り値は (レコード, 全件を取得できたか)。

    レコードには取得元のリポジトリ名を付け、ID にリポジトリ名を前置する（リポジトリをまたいで重複させないため）。
    """
    repo_config = OAI_REPOSITORIES[repo]
    records, complete = fetch_oai_records_with_status(
        base_url=repo_config["url"],
        metadata_prefix=repo_config["metadata_prefix"],
        max_records=None,
    )
    for rec in records:
        rec["source_repository"] = repo
        rec["id"] = f"{repo}:{rec['id']}"
    return records, complete


def preload_repo(
    store: BM25PreloadStore,
    repo: str,
    *,
    max_attempts: int = MAX_ATTEMPTS,
    retry_wait_sec: float = RETRY_WAIT_SEC,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """1 つのリポジトリを事前取得して保存する。戻り値は {repo, status, records, attempts}。

    前回の分は取得の前に削除する。戻り値と同じ内容を、取得の結果として保存する。
    """
    store.clear_repo(repo)

    best: list[dict] = []
    complete = False
    attempt = 0
    for attempt in range(1, max_attempts + 1):
        logger.info("OAI_PRELOAD_FETCH | repo=%s | attempt=%d/%d", repo, attempt, max_attempts)
        records, complete = fetch_repo(repo)
        if complete and records:
            best = records
            break
        # 途中で止まった（interrupted）か、全ページを読めたが 0 件だった（no_records）。
        # 0 件は、取得先が「該当なし」を返した、メタデータの形式が変わって全件を読み飛ばした、などで起こる
        reason = "no_records" if complete else "interrupted"
        complete = False
        logger.warning(
            "OAI_PRELOAD_FETCH_INCOMPLETE | repo=%s | attempt=%d/%d | records=%d | reason=%s",
            repo, attempt, max_attempts, len(records), reason,
        )
        # 再試行は最初から取り直すため、最も多く取得できた回の分を残す
        if len(records) > len(best):
            best = records
        if attempt < max_attempts:
            sleep(retry_wait_sec)

    if best:
        store.save_repo(repo, best)
    if complete:
        status = STATUS_COMPLETE
    elif best:
        status = STATUS_INCOMPLETE
    else:
        status = STATUS_FAILED
    result = {"repo": repo, "status": status, "records": len(best), "attempts": attempt}
    store.save_status(repo, result)
    level = logging.INFO if complete else logging.WARNING
    logger.log(
        level, "OAI_PRELOAD_RESULT | repo=%s | status=%s | records=%d | attempts=%d",
        repo, status, len(best), attempt,
    )
    return result


def preload_all(
    base_path: str,
    repos: list[str] | None = None,
    **kwargs,
) -> list[dict]:
    """事前取得の対象のリポジトリを並行して取得・保存する。戻り値は各リポジトリの結果（repos の順）。

    kwargs は preload_repo にそのまま渡す（max_attempts・retry_wait_sec・sleep）。
    """
    repos = list(PRELOAD_REPOS if repos is None else repos)
    store = BM25PreloadStore(path=preload_dir(base_path))
    if not repos:
        return []
    with ThreadPoolExecutor(max_workers=len(repos)) as executor:
        return list(executor.map(lambda repo: preload_repo(store, repo, **kwargs), repos))


def main() -> int:
    """コマンドとして実行したときの入口。取得に失敗しても 0 を返す（続けてアプリを起動するため）。"""
    configure_logging()
    base_path = default_oai_db_base_path(default_home_dir())
    started = time.time()
    logger.info("OAI_PRELOAD_START | path=%s | repos=%s", preload_dir(base_path), ",".join(PRELOAD_REPOS))
    results = preload_all(base_path)
    logger.info(
        "OAI_PRELOAD_END | elapsed=%.1fs | %s",
        time.time() - started,
        " | ".join(f"{r['repo']}={r['status']}" for r in results),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
