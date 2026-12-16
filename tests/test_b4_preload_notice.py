"""事前取得の結果の判定と、画面に出す注意の文言（app/custom/preload_notice.py）の単体テスト。

保存先は tmp_path にし、事前取得のファイル（records_・status_）はテストの中で作る。
"""
import logging

import pytest

from metadata_support.app.custom.bm25_preload import BM25PreloadStore
from metadata_support.app.custom.preload_notice import (
    AVAILABLE,
    MISSING,
    PARTIAL,
    build_preload_notice,
    judge_preload_availability,
)

LOGGER = "metadata_support.app.custom.preload_notice"
REPOS = ["JGSSDDS", "RUDA", "CSRDA"]

MISSING_LINE = "次のリポジトリは、データを取得できなかったため検索しません："
PARTIAL_LINE = "次のリポジトリは、データの一部しか取得できなかったため、類似データが見つからないことがあります："


def _write(path, repo, status=None, records=True):
    """事前取得のファイルを作る。status が None なら取得の結果は作らない。"""
    store = BM25PreloadStore(path=str(path))
    if records:
        store.save_repo(repo, [{"id": f"{repo}:1", "title": "架空の調査"}])
    if status is not None:
        store.save_status(repo, {"repo": repo, "status": status, "records": 1 if records else 0, "attempts": 1})


# --- judge_preload_availability ------------------------------------------------------


def test_judge_complete_is_available(tmp_path):
    """レコードがあり、取得の結果が complete なら正常とすること。"""
    _write(tmp_path, "RUDA", "complete")
    assert judge_preload_availability(str(tmp_path), ["RUDA"]) == {"RUDA": AVAILABLE}


def test_judge_incomplete_is_partial(tmp_path):
    """レコードがあり、取得の結果が incomplete なら一部欠けとすること。"""
    _write(tmp_path, "CSRDA", "incomplete")
    assert judge_preload_availability(str(tmp_path), ["CSRDA"]) == {"CSRDA": PARTIAL}


@pytest.mark.parametrize("status", ["failed", None])
def test_judge_without_records_is_missing(tmp_path, status):
    """レコードのファイルがなければ、取得の結果によらず（結果がなくても）取得なしとすること。"""
    _write(tmp_path, "JGSSDDS", status, records=False)
    assert judge_preload_availability(str(tmp_path), ["JGSSDDS"]) == {"JGSSDDS": MISSING}


def test_judge_without_any_file_is_missing(tmp_path):
    """事前取得を実行していない（保存先のフォルダもない）場合は、すべて取得なしとすること。"""
    assert judge_preload_availability(str(tmp_path / "preloaded"), REPOS) == {
        "JGSSDDS": MISSING, "RUDA": MISSING, "CSRDA": MISSING,
    }


def test_judge_records_without_status_is_available_with_warning(tmp_path, caplog):
    """レコードはあるが取得の結果がない場合は、一部欠けかどうか判別できないため正常とし、警告を記録すること。"""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    _write(tmp_path, "RUDA", None)

    assert judge_preload_availability(str(tmp_path), ["RUDA"]) == {"RUDA": AVAILABLE}
    assert "OAI_PRELOAD_STATUS_UNKNOWN | repo=RUDA" in caplog.text


def test_judge_records_with_broken_status_is_available(tmp_path):
    """取得の結果のファイルが読めない場合も、正常とすること。"""
    _write(tmp_path, "RUDA", None)
    (tmp_path / "status_RUDA.json").write_text("{壊れたJSON", encoding="utf-8")

    assert judge_preload_availability(str(tmp_path), ["RUDA"]) == {"RUDA": AVAILABLE}


def test_judge_keeps_repository_order(tmp_path):
    """判定はリポジトリごとに別々に行い、指定した順に返すこと。"""
    _write(tmp_path, "CSRDA", "incomplete")
    _write(tmp_path, "JGSSDDS", "complete")

    result = judge_preload_availability(str(tmp_path), REPOS)

    assert list(result.items()) == [("JGSSDDS", AVAILABLE), ("RUDA", MISSING), ("CSRDA", PARTIAL)]


# --- build_preload_notice ------------------------------------------------------------


ALL_AVAILABLE = {"JGSSDDS": AVAILABLE, "RUDA": AVAILABLE, "CSRDA": AVAILABLE}


@pytest.mark.parametrize("availability, selected", [
    # すべて正常
    (ALL_AVAILABLE, ["JDCAT", "JGSSDDS", "RUDA", "CSRDA"]),
    # 問題のあるリポジトリを選んでいない
    ({"JGSSDDS": MISSING, "RUDA": PARTIAL, "CSRDA": AVAILABLE}, ["JDCAT", "CSRDA"]),
    # 何も選んでいない
    ({"JGSSDDS": MISSING, "RUDA": MISSING, "CSRDA": MISSING}, []),
])
def test_notice_is_none_without_problem_in_selection(availability, selected):
    """選択中のリポジトリに取得なし・一部欠けがなければ、注意を出さない（None）こと。"""
    assert build_preload_notice(availability, selected) is None


def test_notice_for_missing_only():
    """取得なしだけの場合は、取得なしの行だけを出すこと。"""
    availability = {"JGSSDDS": MISSING, "RUDA": MISSING, "CSRDA": AVAILABLE}
    assert build_preload_notice(availability, ["JDCAT", "JGSSDDS", "RUDA", "CSRDA"]) == (
        f"{MISSING_LINE}JGSSDDS、RUDA"
    )


def test_notice_for_partial_only_uses_display_name():
    """一部欠けだけの場合は、一部欠けの行だけを出し、CSRDA は画面用の名前（SSJDA）で示すこと。"""
    availability = {"JGSSDDS": AVAILABLE, "RUDA": AVAILABLE, "CSRDA": PARTIAL}
    assert build_preload_notice(availability, ["CSRDA"]) == f"{PARTIAL_LINE}SSJDA"


def test_notice_for_missing_and_partial():
    """両方ある場合は、取得なしの行を先に、一部欠けの行を後に出すこと。"""
    availability = {"JGSSDDS": PARTIAL, "RUDA": MISSING, "CSRDA": PARTIAL}
    assert build_preload_notice(availability, ["JGSSDDS", "RUDA", "CSRDA"]) == (
        f"{MISSING_LINE}RUDA\n\n{PARTIAL_LINE}JGSSDDS、SSJDA"
    )


def test_notice_lists_only_selected_in_repository_order():
    """選択中のリポジトリだけを、選んだ順ではなく事前取得の対象の順に並べること。"""
    availability = {"JGSSDDS": MISSING, "RUDA": MISSING, "CSRDA": MISSING}
    assert build_preload_notice(availability, ["CSRDA", "JGSSDDS"]) == (
        f"{MISSING_LINE}JGSSDDS、SSJDA"
    )


def test_notice_uses_given_display_name():
    """画面用の名前は、渡した関数で決めること。"""
    availability = {"RUDA": MISSING}
    assert build_preload_notice(availability, ["RUDA"], display_name=lambda r: f"<{r}>") == (
        f"{MISSING_LINE}<RUDA>"
    )
