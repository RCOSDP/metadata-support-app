"""外部リポジトリ（事前取得の対象。初期の設定では JGSSDDS・RUDA・CSRDA）の事前取得の結果を判定し、画面に出す注意の文言を作る。

全件を取得できなかった場合に、その旨を利用者に知らせる。アプリのサイドバーで、外部データの利用をオンにしたとき、検索対象リポジトリの欄の直下に表示する。

リポジトリごとの判定：
- 取得なし（MISSING）  ：レコードのファイルがない（1 件も取得できなかった、事前取得が途中で異常終了した、
                         事前取得を実行していない）。そのリポジトリは検索の対象にならない
- 一部欠け（PARTIAL）  ：レコードのファイルはあり、取得の結果が incomplete。取得できた分だけで検索する
- 正常（AVAILABLE）    ：上のどちらでもない。取得の結果のファイルがない・読めない場合は、一部欠けかどうかを
                         判別できないため正常とみなす（ログに警告を残す）

Streamlit に依存させず、判定と文言の組み立てだけを行う（表示はアプリ本体）。
"""
import logging
from typing import Callable, Iterable

from metadata_support.app.custom.bm25_preload import BM25PreloadStore
from metadata_support.app.custom.oai_preload import STATUS_INCOMPLETE
from metadata_support.wrappers.literature.oai_pmh_wrapper import repository_display_name

logger = logging.getLogger(__name__)

AVAILABLE = "available"
PARTIAL = "partial"
MISSING = "missing"

MISSING_MESSAGE = "次のリポジトリは、データを取得できなかったため検索しません："
PARTIAL_MESSAGE = "次のリポジトリは、データの一部しか取得できなかったため、類似データが見つからないことがあります："


def judge_preload_availability(path: str, repos: Iterable[str]) -> dict[str, str]:
    """保存先 path にある事前取得のファイルから、リポジトリごとの判定を返す（repos の順）。"""
    store = BM25PreloadStore(path=path)
    availability: dict[str, str] = {}
    for repo in repos:
        if not store.has_repo_data(repo):
            availability[repo] = MISSING
            continue
        status = store.load_status(repo)
        if status is None:
            logger.warning(
                "OAI_PRELOAD_STATUS_UNKNOWN | repo=%s | path=%s | 取得の結果がないため、一部欠けかどうかを判別できない",
                repo, path,
            )
            availability[repo] = AVAILABLE
        elif status.get("status") == STATUS_INCOMPLETE:
            availability[repo] = PARTIAL
        else:
            availability[repo] = AVAILABLE
    return availability


def build_preload_notice(
    availability: dict[str, str],
    selected_repos: Iterable[str],
    display_name: Callable[[str], str] = repository_display_name,
) -> str | None:
    """選択中のリポジトリについて、画面に出す注意の文言を返す。出すものがなければ None。

    リポジトリ名は availability の順（事前取得の対象の順）に並べ、画面用の名前（CSRDA → SSJDA）で示す。
    取得なしの行を先に、一部欠けの行を後に置く。両方ある場合は段落として区切る。
    JDCAT など availability にないリポジトリは対象にしない（検索のたびに取得するため）。
    """
    selected = set(selected_repos)
    missing = [display_name(r) for r, state in availability.items() if r in selected and state == MISSING]
    partial = [display_name(r) for r, state in availability.items() if r in selected and state == PARTIAL]
    if not missing and not partial:
        return None
    lines = []
    if missing:
        lines.append(MISSING_MESSAGE + "、".join(missing))
    if partial:
        lines.append(PARTIAL_MESSAGE + "、".join(partial))
    return "\n\n".join(lines)
