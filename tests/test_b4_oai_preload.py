"""外部リポジトリのレコードの事前取得（app/custom/oai_preload.py）の単体テスト。

OAI-PMH の取得（fetch_oai_records_with_status）と待ち時間（sleep）は差し替え、ネットワークには接続しない。
保存先は tmp_path にする。
"""
import json
import logging
import os

import pytest

from metadata_support.app.custom import oai_preload
from metadata_support.app.custom.bm25_preload import BM25PreloadStore
from metadata_support.wrappers.literature.oai_pmh_wrapper import OAI_REPOSITORIES

LOGGER = "metadata_support.app.custom.oai_preload"


def _records(*ids):
    return [{"id": i, "title": f"調査{i}"} for i in ids]


class ScriptedFetch:
    """fetch_oai_records_with_status の代わり。URL ごとに、呼ばれるたびに決まった結果を順に返す。"""

    def __init__(self, script: dict[str, list[tuple[list[dict], bool]]]):
        self.script = {url: list(results) for url, results in script.items()}
        self.calls: list[dict] = []

    def __call__(self, *, base_url, metadata_prefix, max_records):
        self.calls.append({"base_url": base_url, "metadata_prefix": metadata_prefix, "max_records": max_records})
        records, complete = self.script[base_url].pop(0)
        # 呼び出しごとに別のリストを返す（実際の取得と同じく、毎回新しいレコードになる）
        return [dict(r) for r in records], complete


def _url(repo):
    return OAI_REPOSITORIES[repo]["url"]


def messages_with(caplog, prefix):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith(prefix)]


@pytest.fixture
def install_fetch(monkeypatch):
    def _install(script_by_repo: dict[str, list[tuple[list[dict], bool]]]) -> ScriptedFetch:
        fake = ScriptedFetch({_url(repo): results for repo, results in script_by_repo.items()})
        monkeypatch.setattr(oai_preload, "fetch_oai_records_with_status", fake)
        return fake
    return _install


class SleepRecorder:
    def __init__(self):
        self.calls: list[float] = []

    def __call__(self, sec):
        self.calls.append(sec)


# --- preload_dir ---------------------------------------------------------------------


def test_preload_dir_is_preloaded_subdir(tmp_path):
    """保存先のフォルダは {保存先}/preloaded であること。"""
    assert oai_preload.preload_dir(str(tmp_path)) == os.path.join(str(tmp_path), "preloaded")


def test_preload_targets_three_repositories():
    """事前取得の対象は JGSSDDS・RUDA・CSRDA の 3 つで（JDCAT は含めない）、3 回まで試すこと。"""
    assert oai_preload.PRELOAD_REPOS == ["JGSSDDS", "RUDA", "CSRDA"]
    assert oai_preload.MAX_ATTEMPTS == 3
    assert all(repo in OAI_REPOSITORIES for repo in oai_preload.PRELOAD_REPOS)


# --- fetch_repo ----------------------------------------------------------------------


@pytest.mark.parametrize("repo", ["JGSSDDS", "RUDA", "CSRDA"])
def test_fetch_repo_uses_repository_settings(install_fetch, repo):
    """リポジトリの URL・メタデータ形式で、件数の上限なし（全件）で取得すること。"""
    fake = install_fetch({repo: [(_records("1"), True)]})

    oai_preload.fetch_repo(repo)

    assert fake.calls == [{
        "base_url": OAI_REPOSITORIES[repo]["url"],
        "metadata_prefix": OAI_REPOSITORIES[repo]["metadata_prefix"],
        "max_records": None,
    }]


@pytest.mark.parametrize("complete", [True, False])
def test_fetch_repo_tags_records_with_repository(install_fetch, complete):
    """各レコードに取得元のリポジトリ名を付け、ID にリポジトリ名を前置し、全件を取得できたかをそのまま返すこと。"""
    install_fetch({"RUDA": [(_records("oai:ruda:1", "oai:ruda:2"), complete)]})

    records, got_complete = oai_preload.fetch_repo("RUDA")

    assert got_complete is complete
    assert records == [
        {"id": "RUDA:oai:ruda:1", "title": "調査oai:ruda:1", "source_repository": "RUDA"},
        {"id": "RUDA:oai:ruda:2", "title": "調査oai:ruda:2", "source_repository": "RUDA"},
    ]


def test_fetch_repo_with_no_records(install_fetch):
    """レコードが 0 件の場合は、空のリストを返すこと。"""
    install_fetch({"CSRDA": [([], True)]})
    assert oai_preload.fetch_repo("CSRDA") == ([], True)


# --- preload_repo --------------------------------------------------------------------


def _saved(store: BM25PreloadStore, repo: str):
    with open(store._repo_file(repo), encoding="utf-8") as f:
        return json.load(f)


def test_preload_repo_refetches_and_removes_previous_files(tmp_path, install_fetch):
    """保存済みのリポジトリも取得し直し、前回の分（レコードと取得の結果）は取得の前に削除すること。

    1 件も取得できなかった場合に、前回のレコードが残って検索に使われないことを確かめる。
    """
    store = BM25PreloadStore(path=str(tmp_path))
    store.save_repo("JGSSDDS", _records("old"))
    store.save_status("JGSSDDS", {"repo": "JGSSDDS", "status": "complete", "records": 1, "attempts": 1})
    fake = install_fetch({"JGSSDDS": [([], False)]})

    result = oai_preload.preload_repo(store, "JGSSDDS", max_attempts=1, sleep=SleepRecorder())

    assert len(fake.calls) == 1
    assert result == {"repo": "JGSSDDS", "status": "failed", "records": 0, "attempts": 1}
    assert not store.has_repo_data("JGSSDDS")
    assert store.load_status("JGSSDDS") == result


def test_preload_repo_overwrites_previous_records(tmp_path, install_fetch):
    """保存済みのリポジトリも取得し直し、取得した分で置き換えること。"""
    store = BM25PreloadStore(path=str(tmp_path))
    store.save_repo("RUDA", _records("old1", "old2", "old3"))
    install_fetch({"RUDA": [(_records("new"), True)]})

    result = oai_preload.preload_repo(store, "RUDA", sleep=SleepRecorder())

    assert result == {"repo": "RUDA", "status": "complete", "records": 1, "attempts": 1}
    assert [r["id"] for r in _saved(store, "RUDA")] == ["RUDA:new"]


def test_preload_repo_complete_on_first_attempt(tmp_path, install_fetch, caplog):
    """1 回目で全件を取得できれば、保存して状態 complete を返し（取得の結果も保存し）、再試行・待機はしないこと。"""
    caplog.set_level(logging.INFO, logger=LOGGER)
    store = BM25PreloadStore(path=str(tmp_path / "preloaded"))
    install_fetch({"RUDA": [(_records("1", "2"), True)]})
    sleep = SleepRecorder()

    result = oai_preload.preload_repo(store, "RUDA", sleep=sleep)

    assert result == {"repo": "RUDA", "status": "complete", "records": 2, "attempts": 1}
    assert store.load_status("RUDA") == result
    assert sleep.calls == []
    assert [r["id"] for r in _saved(store, "RUDA")] == ["RUDA:1", "RUDA:2"]
    result_logs = [r for r in caplog.records if "OAI_PRELOAD_RESULT" in r.getMessage()]
    assert [(r.levelno, r.getMessage()) for r in result_logs] == [
        (logging.INFO, "OAI_PRELOAD_RESULT | repo=RUDA | status=complete | records=2 | attempts=1"),
    ]
    assert "OAI_PRELOAD_FETCH | repo=RUDA | attempt=1/3" in caplog.text


def test_preload_repo_retries_until_complete(tmp_path, install_fetch, caplog):
    """全件を取得できなかった回は待ってから取り直し、全件を取得できた回の分（件数によらず）を保存すること。"""
    caplog.set_level(logging.INFO, logger=LOGGER)
    store = BM25PreloadStore(path=str(tmp_path))
    install_fetch({"CSRDA": [(_records("1", "2", "3"), False), (_records("1", "2"), True)]})
    sleep = SleepRecorder()

    result = oai_preload.preload_repo(store, "CSRDA", retry_wait_sec=7, sleep=sleep)

    assert result == {"repo": "CSRDA", "status": "complete", "records": 2, "attempts": 2}
    assert sleep.calls == [7]
    assert [r["id"] for r in _saved(store, "CSRDA")] == ["CSRDA:1", "CSRDA:2"]
    assert "OAI_PRELOAD_FETCH_INCOMPLETE | repo=CSRDA | attempt=1/3 | records=3 | reason=interrupted" in caplog.text


def test_preload_repo_saves_largest_attempt_when_never_complete(tmp_path, install_fetch, caplog):
    """3 回とも全件を取得できなければ、最も多く取得できた回（同数なら先の回）の分を保存し、状態 incomplete を警告で記録すること。"""
    caplog.set_level(logging.INFO, logger=LOGGER)
    store = BM25PreloadStore(path=str(tmp_path))
    install_fetch({"JGSSDDS": [
        (_records("a1", "a2"), False),
        (_records("b1", "b2", "b3"), False),
        (_records("c1", "c2", "c3"), False),
    ]})
    sleep = SleepRecorder()

    result = oai_preload.preload_repo(store, "JGSSDDS", sleep=sleep)

    assert result == {"repo": "JGSSDDS", "status": "incomplete", "records": 3, "attempts": 3}
    assert store.load_status("JGSSDDS") == result
    # 最後の回のあとは待たない
    assert sleep.calls == [oai_preload.RETRY_WAIT_SEC] * 2
    assert [r["id"] for r in _saved(store, "JGSSDDS")] == ["JGSSDDS:b1", "JGSSDDS:b2", "JGSSDDS:b3"]
    result_logs = [r for r in caplog.records if "OAI_PRELOAD_RESULT" in r.getMessage()]
    assert [(r.levelno, r.getMessage()) for r in result_logs] == [
        (logging.WARNING, "OAI_PRELOAD_RESULT | repo=JGSSDDS | status=incomplete | records=3 | attempts=3"),
    ]
    incomplete_logs = [r for r in caplog.records if "OAI_PRELOAD_FETCH_INCOMPLETE" in r.getMessage()]
    assert len(incomplete_logs) == 3 and all(r.levelno == logging.WARNING for r in incomplete_logs)


def test_preload_repo_failed_when_no_records(tmp_path, install_fetch, caplog):
    """1 件も取得できなければレコードは保存せず、状態 failed を取得の結果として保存し、警告で記録すること。"""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    store = BM25PreloadStore(path=str(tmp_path))
    install_fetch({"RUDA": [([], False), ([], False)]})
    sleep = SleepRecorder()

    result = oai_preload.preload_repo(store, "RUDA", max_attempts=2, retry_wait_sec=1, sleep=sleep)

    assert result == {"repo": "RUDA", "status": "failed", "records": 0, "attempts": 2}
    assert store.load_status("RUDA") == result
    assert sleep.calls == [1]
    assert not store.has_repo_data("RUDA")
    assert "OAI_PRELOAD_RESULT | repo=RUDA | status=failed | records=0 | attempts=2" in caplog.text


def test_preload_repo_retries_when_complete_with_zero_records(tmp_path, install_fetch, caplog):
    """全ページを読めても 0 件だった場合は全件を取得できなかったものとして再試行し、
    3 回とも 0 件なら状態 failed とし、レコードは保存しないこと（理由 no_records を記録する）。"""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    store = BM25PreloadStore(path=str(tmp_path))
    fake = install_fetch({"CSRDA": [([], True)] * 3})
    sleep = SleepRecorder()

    result = oai_preload.preload_repo(store, "CSRDA", sleep=sleep)

    assert result == {"repo": "CSRDA", "status": "failed", "records": 0, "attempts": 3}
    assert len(fake.calls) == 3
    assert sleep.calls == [oai_preload.RETRY_WAIT_SEC] * 2
    assert not store.has_repo_data("CSRDA")
    assert store.load_status("CSRDA") == result
    assert messages_with(caplog, "OAI_PRELOAD_FETCH_INCOMPLETE") == [
        f"OAI_PRELOAD_FETCH_INCOMPLETE | repo=CSRDA | attempt={n}/3 | records=0 | reason=no_records" for n in (1, 2, 3)
    ]


def test_preload_repo_complete_after_zero_records(tmp_path, install_fetch):
    """0 件だった回のあとで全件を取得できれば、状態 complete とすること。"""
    store = BM25PreloadStore(path=str(tmp_path))
    install_fetch({"RUDA": [([], True), (_records("1"), True)]})

    result = oai_preload.preload_repo(store, "RUDA", sleep=SleepRecorder())

    assert result == {"repo": "RUDA", "status": "complete", "records": 1, "attempts": 2}
    assert [r["id"] for r in _saved(store, "RUDA")] == ["RUDA:1"]


def test_preload_repo_keeps_partial_records_over_zero_records(tmp_path, install_fetch):
    """途中で止まった回の分は、あとの 0 件だった回で失われず、状態 incomplete として保存すること。"""
    store = BM25PreloadStore(path=str(tmp_path))
    install_fetch({"JGSSDDS": [(_records("1", "2"), False), ([], True), ([], True)]})

    result = oai_preload.preload_repo(store, "JGSSDDS", sleep=SleepRecorder())

    assert result == {"repo": "JGSSDDS", "status": "incomplete", "records": 2, "attempts": 3}
    assert [r["id"] for r in _saved(store, "JGSSDDS")] == ["JGSSDDS:1", "JGSSDDS:2"]


def test_preload_repo_without_attempts_is_failed(tmp_path, install_fetch):
    """試行回数が 0 の場合は取得せず、状態 failed（試行 0 回）を返して保存すること。"""
    store = BM25PreloadStore(path=str(tmp_path))
    fake = install_fetch({"RUDA": []})

    result = oai_preload.preload_repo(store, "RUDA", max_attempts=0, sleep=SleepRecorder())

    assert result == {"repo": "RUDA", "status": "failed", "records": 0, "attempts": 0}
    assert store.load_status("RUDA") == result
    assert fake.calls == []


# --- preload_all ---------------------------------------------------------------------


def test_preload_all_fetches_default_repos_in_order(tmp_path, install_fetch):
    """リポジトリを指定しなければ 3 つすべてを取得・保存し、結果を対象の順に返すこと。"""
    install_fetch({
        "JGSSDDS": [(_records("1"), True)],
        "RUDA": [(_records("1", "2"), True)],
        "CSRDA": [([], False)],
    })

    results = oai_preload.preload_all(str(tmp_path), max_attempts=1, sleep=SleepRecorder())

    assert [(r["repo"], r["status"], r["records"]) for r in results] == [
        ("JGSSDDS", "complete", 1), ("RUDA", "complete", 2), ("CSRDA", "failed", 0),
    ]
    saved_dir = tmp_path / "preloaded"
    # レコードは取得できたリポジトリだけ、取得の結果はすべてのリポジトリについて保存する
    assert sorted(p.name for p in saved_dir.iterdir()) == [
        "records_JGSSDDS.json", "records_RUDA.json",
        "status_CSRDA.json", "status_JGSSDDS.json", "status_RUDA.json",
    ]


def test_preload_all_passes_options_and_respects_repo_list(tmp_path, install_fetch):
    """指定したリポジトリだけを取得し、試行回数・待ち時間・sleep を各リポジトリの取得に渡すこと。"""
    fake = install_fetch({"RUDA": [([], False), (_records("1"), False)]})
    sleep = SleepRecorder()

    results = oai_preload.preload_all(str(tmp_path), ["RUDA"], max_attempts=2, retry_wait_sec=5, sleep=sleep)

    assert results == [{"repo": "RUDA", "status": "incomplete", "records": 1, "attempts": 2}]
    assert [c["base_url"] for c in fake.calls] == [_url("RUDA")] * 2
    assert sleep.calls == [5]


def test_preload_all_with_empty_repo_list(tmp_path, install_fetch):
    """対象のリポジトリが空なら、何も取得せず空のリストを返すこと。"""
    fake = install_fetch({})

    assert oai_preload.preload_all(str(tmp_path), []) == []
    assert fake.calls == []
    assert not (tmp_path / "preloaded").exists()


# --- main ----------------------------------------------------------------------------


def test_main_preloads_into_oai_db_path_and_returns_zero(tmp_path, install_fetch, monkeypatch, caplog):
    """ログを設定し、OAI_DB_PATH の preloaded に全リポジトリを保存し、開始・終了を記録して 0 を返すこと。"""
    caplog.set_level(logging.INFO, logger=LOGGER)
    configured = []
    monkeypatch.setattr(oai_preload, "configure_logging", lambda: configured.append(True))
    monkeypatch.setenv("OAI_DB_PATH", str(tmp_path / "db"))
    install_fetch({
        "JGSSDDS": [(_records("1"), True)],
        "RUDA": [(_records("1"), True)],
        "CSRDA": [(_records("1"), True)],
    })

    assert oai_preload.main() == 0

    assert configured == [True]
    saved = sorted(p.name for p in (tmp_path / "db" / "preloaded").iterdir() if p.name.startswith("records_"))
    assert saved == ["records_CSRDA.json", "records_JGSSDDS.json", "records_RUDA.json"]
    expected_dir = os.path.join(str(tmp_path / "db"), "preloaded")
    assert f"OAI_PRELOAD_START | path={expected_dir} | repos=JGSSDDS,RUDA,CSRDA" in caplog.text
    end = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("OAI_PRELOAD_END"))
    assert end.endswith("| JGSSDDS=complete | RUDA=complete | CSRDA=complete")


def test_main_returns_zero_even_when_fetch_fails(tmp_path, install_fetch, monkeypatch, caplog):
    """取得に失敗したリポジトリがあっても、終了コード 0 を返すこと（続けてアプリを起動するため）。"""
    caplog.set_level(logging.INFO, logger=LOGGER)
    monkeypatch.setattr(oai_preload, "configure_logging", lambda: None)
    # 再試行の待ち時間（既定は 30 秒）を実際には待たないよう、sleep を記録するだけのものに替える
    sleep = SleepRecorder()
    original_preload_all = oai_preload.preload_all
    monkeypatch.setattr(oai_preload, "preload_all", lambda base_path: original_preload_all(base_path, sleep=sleep))
    monkeypatch.delenv("OAI_DB_PATH", raising=False)
    monkeypatch.setenv("METADATA_SUPPORT_HOME", str(tmp_path))
    install_fetch({repo: [([], False)] * 3 for repo in oai_preload.PRELOAD_REPOS})

    assert oai_preload.main() == 0

    assert sleep.calls == [oai_preload.RETRY_WAIT_SEC] * 6
    end = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("OAI_PRELOAD_END"))
    assert end.endswith("| JGSSDDS=failed | RUDA=failed | CSRDA=failed")
    assert f"path={os.path.join(str(tmp_path), 'oai_repo_db', 'preloaded')}" in caplog.text
