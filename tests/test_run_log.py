"""run_log（実行 ID の採番、作業フォルダへの保存、S3 への転送）のテスト。AWS には接続しない。"""
import json
import logging
import re
import threading
from datetime import datetime, timedelta, timezone

import boto3
import pytest
from botocore.exceptions import ClientError
from botocore.stub import Stubber

from metadata_support.app.custom import run_log
from metadata_support.app.custom.run_log import (
    CONTENT_TYPE_JSON,
    CONTENT_TYPE_TEXT,
    RUN_ID_PATTERN,
    RunLogStore,
    RunRecorder,
    S3RunLogStore,
    new_run_id,
    run_date,
)

RUN_ID = "20261105_103015_1a2b3c4d"
BUCKET = "test-bucket"


class FakeStore(RunLogStore):
    """put の呼び出しを記録する転送先。error を指定すると、該当するキーで例外を送出する。"""

    bucket = BUCKET

    def __init__(self, error: Exception | None = None, fail_if=lambda key: True):
        self.calls: list[tuple[str, bytes, str]] = []
        self.error = error
        self.fail_if = fail_if

    def put(self, key, data, content_type):
        if self.error is not None and self.fail_if(key):
            raise self.error
        self.calls.append((key, data, content_type))
        return f"s3://{self.bucket}/{key}"


def make_recorder(tmp_path, store=None, run_id=RUN_ID):
    return RunRecorder(str(tmp_path), store, "metadata", "logs/process", run_id=run_id)


# ── 実行 ID ──────────────────────────────────────────────
def test_new_run_id_format():
    run_id = new_run_id()
    assert RUN_ID_PATTERN.fullmatch(run_id)
    assert re.fullmatch(r"\d{8}_\d{6}_[0-9a-f]{8}", run_id)


def test_new_run_id_uses_japan_time():
    # UTC 11/4 15:30:15 は、日本時間では日付が変わって 11/5 00:30:15
    now = datetime(2026, 11, 4, 15, 30, 15, tzinfo=timezone.utc)
    assert new_run_id(now).startswith("20261105_003015_")
    # 他のタイムゾーンで渡しても日本時間に直す
    now = datetime(2026, 11, 4, 10, 30, 15, tzinfo=timezone(timedelta(hours=-5)))
    assert new_run_id(now).startswith("20261105_003015_")


def test_new_run_id_random_part_differs_each_call():
    now = datetime(2026, 11, 5, 10, 30, 15, tzinfo=timezone.utc)
    ids = {new_run_id(now) for _ in range(50)}
    assert len(ids) == 50


def test_run_date_returns_first_8_digits():
    assert run_date(RUN_ID) == "20261105"


@pytest.mark.parametrize("bad", [
    "", "20261105_103015", "20261105_103015_1A2B3C4D", "20261105_103015_1a2b3c4",
    "../20261105_103015_1a2b3c4d", "20261105_103015_1a2b3c4d/x", "20261105_103015_1a2b3c4d\n",
])
def test_run_date_rejects_invalid_run_id(bad):
    with pytest.raises(ValueError):
        run_date(bad)


# ── S3RunLogStore ──────────────────────────────────────────────
def make_s3_client():
    return boto3.client(
        "s3", region_name="ap-northeast-1",
        aws_access_key_id="testing", aws_secret_access_key="testing",
    )


def test_s3_store_put_sends_put_object():
    client = make_s3_client()
    store = S3RunLogStore(BUCKET, "ap-northeast-1", client=client)
    with Stubber(client) as stubber:
        stubber.add_response("put_object", {}, {
            "Bucket": BUCKET,
            "Key": "logs/process/20261105/x/log1_settings.txt",
            "Body": "ログ".encode("utf-8"),
            "ContentType": CONTENT_TYPE_TEXT,
        })
        uri = store.put("logs/process/20261105/x/log1_settings.txt", "ログ".encode("utf-8"), CONTENT_TYPE_TEXT)
        stubber.assert_no_pending_responses()
    assert uri == f"s3://{BUCKET}/logs/process/20261105/x/log1_settings.txt"


def test_s3_store_put_raises_on_failure():
    client = make_s3_client()
    store = S3RunLogStore(BUCKET, "ap-northeast-1", client=client)
    with Stubber(client) as stubber:
        stubber.add_client_error("put_object", service_error_code="AccessDenied", http_status_code=403)
        with pytest.raises(ClientError):
            store.put("metadata/20261105/x/evidence.json", b"{}", CONTENT_TYPE_JSON)


def test_s3_store_creates_client_lazily_with_short_timeouts(monkeypatch):
    created = []

    def fake_client(service, **kwargs):
        created.append((service, kwargs))
        return object()

    monkeypatch.setattr(boto3, "client", fake_client)
    store = S3RunLogStore(BUCKET, "ap-northeast-3")
    assert store.bucket == BUCKET
    assert created == []  # 生成時にはクライアントを作らない

    first = store._get_client()
    second = store._get_client()
    assert first is second
    assert len(created) == 1  # 2 回目以降は作り直さない
    service, kwargs = created[0]
    assert service == "s3"
    assert kwargs["region_name"] == "ap-northeast-3"
    config = kwargs["config"]
    assert config.connect_timeout == 5
    assert config.read_timeout == 30
    assert config.retries == {"max_attempts": 2}


def test_s3_store_builds_real_client_without_network(monkeypatch):
    # 実際の boto3 でクライアントを生成できること（生成だけでは AWS に接続しない）
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    client = S3RunLogStore(BUCKET, "ap-northeast-1")._get_client()
    assert client.meta.service_model.service_name == "s3"
    assert client.meta.region_name == "ap-northeast-1"
    assert client.meta.config.connect_timeout == 5
    assert client.meta.config.read_timeout == 30


def test_s3_store_does_not_create_client_when_injected(monkeypatch):
    monkeypatch.setattr(boto3, "client", lambda *a, **k: pytest.fail("boto3.client が呼ばれた"))
    injected = object()
    assert S3RunLogStore(BUCKET, "ap-northeast-1", client=injected)._get_client() is injected


def test_s3_store_keeps_client_created_by_another_thread(monkeypatch):
    # ロックを待つ間に別のスレッドがクライアントを生成した場合は、それを使う（二重に生成しない）
    monkeypatch.setattr(boto3, "client", lambda *a, **k: pytest.fail("boto3.client が呼ばれた"))
    store = S3RunLogStore(BUCKET, "ap-northeast-1")
    other = object()

    class LockTakenAfterOtherThread:
        def __enter__(self):
            store._client = other

        def __exit__(self, *exc):
            return False

    store._client_lock = LockTakenAfterOtherThread()
    assert store._get_client() is other


def test_s3_store_creates_single_client_under_concurrency(monkeypatch):
    created = []
    barrier = threading.Barrier(8)

    def fake_client(service, **kwargs):
        created.append(service)
        return object()

    monkeypatch.setattr(boto3, "client", fake_client)
    store = S3RunLogStore(BUCKET, "ap-northeast-1")
    results = []

    def worker():
        barrier.wait()
        results.append(store._get_client())

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(created) == 1
    assert all(r is results[0] for r in results)


# ── RunRecorder: 生成・作業フォルダ ──────────────────────────────────────────────
def test_recorder_creates_local_dir_and_derives_keys(tmp_path):
    rec = make_recorder(tmp_path, FakeStore())
    assert rec.run_id == RUN_ID
    assert rec.date == "20261105"
    assert rec.local_dir == str(tmp_path / RUN_ID)
    assert (tmp_path / RUN_ID).is_dir()
    assert rec.s3_bucket == BUCKET
    assert rec.metadata_prefix == f"metadata/20261105/{RUN_ID}/"
    assert rec.logs_prefix == f"logs/process/20261105/{RUN_ID}/"
    assert rec.path("log1_settings.txt") == str(tmp_path / RUN_ID / "log1_settings.txt")
    assert rec.uploaded_keys() == [] and rec.failed_uploads() == []


def test_recorder_assigns_run_id_when_omitted(tmp_path):
    rec = RunRecorder(str(tmp_path), None, "metadata", "logs/process")
    assert RUN_ID_PATTERN.fullmatch(rec.run_id)
    assert rec.date == rec.run_id[:8]
    assert (tmp_path / rec.run_id).is_dir()
    assert rec.s3_bucket is None


def test_recorder_creates_missing_parent_dirs(tmp_path):
    rec = RunRecorder(str(tmp_path / "a" / "b"), None, "metadata", "logs/process", run_id=RUN_ID)
    assert (tmp_path / "a" / "b" / RUN_ID).is_dir()
    assert rec.local_dir == str(tmp_path / "a" / "b" / RUN_ID)


def test_recorder_normalizes_prefix_slashes(tmp_path):
    rec = RunRecorder(str(tmp_path), None, "/metadata/", "logs/process/", run_id=RUN_ID)
    assert rec.metadata_prefix == f"metadata/20261105/{RUN_ID}/"
    assert rec.logs_prefix == f"logs/process/20261105/{RUN_ID}/"


def test_recorder_s3_bucket_is_none_for_store_without_bucket(tmp_path):
    class NoBucketStore(RunLogStore):
        def put(self, key, data, content_type):
            return key

    assert make_recorder(tmp_path, NoBucketStore()).s3_bucket is None


def test_recorder_rejects_invalid_run_id_without_creating_dir(tmp_path):
    with pytest.raises(ValueError):
        make_recorder(tmp_path, run_id="../escape")
    assert list(tmp_path.iterdir()) == []


def test_recorder_fails_when_local_dir_already_exists(tmp_path, caplog):
    # 同じ実行 ID のフォルダが既にある場合は、上書きせずに失敗する
    (tmp_path / RUN_ID).mkdir()
    (tmp_path / RUN_ID / "log1_settings.txt").write_text("別の生成の出力", encoding="utf-8")
    with caplog.at_level(logging.ERROR, logger=run_log.__name__):
        with pytest.raises(FileExistsError):
            make_recorder(tmp_path)
    assert (tmp_path / RUN_ID / "log1_settings.txt").read_text(encoding="utf-8") == "別の生成の出力"
    messages = [r.getMessage() for r in caplog.records]
    assert any(m.startswith(f"RUN_LOCAL_DIR_ERROR | run_id={RUN_ID} | local_dir=") for m in messages)


def test_recorder_fails_when_local_dir_cannot_be_created(tmp_path, caplog):
    blocker = tmp_path / "blocker"
    blocker.write_text("フォルダではなくファイル", encoding="utf-8")
    with caplog.at_level(logging.ERROR, logger=run_log.__name__):
        with pytest.raises(OSError):
            RunRecorder(str(blocker / "output"), None, "metadata", "logs/process", run_id=RUN_ID)
    assert any("RUN_LOCAL_DIR_ERROR" in r.getMessage() for r in caplog.records)
    assert all(r.levelno == logging.ERROR for r in caplog.records)


# ── RunRecorder.open_log ──────────────────────────────────────────────
def test_open_log_writes_local_file_and_uploads_after_close(tmp_path, caplog):
    store = FakeStore()
    rec = make_recorder(tmp_path, store)
    with caplog.at_level(logging.INFO, logger=run_log.__name__):
        with rec.open_log("log2_chunks.txt") as lf:
            lf.write("入力ファイル名: 報告書.pdf\n")
            lf.write("チャンク総数: 3\n")
            assert store.calls == []  # 書き込みの途中では転送しない
    expected = "入力ファイル名: 報告書.pdf\nチャンク総数: 3\n".encode("utf-8")
    assert (tmp_path / RUN_ID / "log2_chunks.txt").read_bytes() == expected
    key = f"logs/process/20261105/{RUN_ID}/log2_chunks.txt"
    assert store.calls == [(key, expected, "text/plain; charset=utf-8")]
    assert rec.uploaded_keys() == [key]
    assert rec.failed_uploads() == []
    assert f"RUN_LOG_UPLOADED | run_id={RUN_ID} | uri=s3://{BUCKET}/{key}" in [r.getMessage() for r in caplog.records]


def test_open_log_uploads_each_file_in_order(tmp_path):
    store = FakeStore()
    rec = make_recorder(tmp_path, store)
    for name in ["log2_chunks.txt", "log1_settings.txt", "log3_field_matching.txt"]:
        with rec.open_log(name) as lf:
            lf.write(name)
    assert [c[0].rsplit("/", 1)[1] for c in store.calls] == [
        "log2_chunks.txt", "log1_settings.txt", "log3_field_matching.txt",
    ]
    assert len(rec.uploaded_keys()) == 3


def test_open_log_without_store_only_writes_local_file(tmp_path, caplog):
    rec = make_recorder(tmp_path, store=None)
    with caplog.at_level(logging.INFO, logger=run_log.__name__):
        with rec.open_log("log1_settings.txt") as lf:
            lf.write("設定")
    assert (tmp_path / RUN_ID / "log1_settings.txt").read_text(encoding="utf-8") == "設定"
    assert rec.uploaded_keys() == [] and rec.failed_uploads() == []
    assert caplog.records == []


def test_open_log_does_not_upload_when_writing_fails(tmp_path):
    store = FakeStore()
    rec = make_recorder(tmp_path, store)
    with pytest.raises(RuntimeError, match="書き込み中の失敗"):
        with rec.open_log("log4_llm_prompt.txt") as lf:
            lf.write("途中まで")
            raise RuntimeError("書き込み中の失敗")
    # 途中までのファイルは作業フォルダに残るが、転送はしない
    assert (tmp_path / RUN_ID / "log4_llm_prompt.txt").read_text(encoding="utf-8") == "途中まで"
    assert store.calls == []
    assert rec.uploaded_keys() == [] and rec.failed_uploads() == []


def test_open_log_upload_failure_is_logged_and_not_raised(tmp_path, caplog):
    store = FakeStore(error=ConnectionError("S3 に接続できません"))
    rec = make_recorder(tmp_path, store)
    with caplog.at_level(logging.INFO, logger=run_log.__name__):
        with rec.open_log("log2_chunks.txt") as lf:
            lf.write("内容")
    key = f"logs/process/20261105/{RUN_ID}/log2_chunks.txt"
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert [r.getMessage() for r in errors] == [
        f"RUN_LOG_UPLOAD_ERROR | run_id={RUN_ID} | key={key} | error=S3 に接続できません",
    ]
    assert rec.failed_uploads() == [key]
    assert rec.uploaded_keys() == []
    # 作業フォルダのファイルは残る
    assert (tmp_path / RUN_ID / "log2_chunks.txt").read_text(encoding="utf-8") == "内容"


def test_upload_failure_of_one_file_does_not_affect_others(tmp_path):
    store = FakeStore(error=TimeoutError("timeout"), fail_if=lambda key: key.endswith("log2_chunks.txt"))
    rec = make_recorder(tmp_path, store)
    for name in ["log2_chunks.txt", "log1_settings.txt"]:
        with rec.open_log(name) as lf:
            lf.write(name)
    assert rec.failed_uploads() == [f"logs/process/20261105/{RUN_ID}/log2_chunks.txt"]
    assert rec.uploaded_keys() == [f"logs/process/20261105/{RUN_ID}/log1_settings.txt"]


def test_upload_failure_when_local_file_cannot_be_read(tmp_path, caplog):
    store = FakeStore()
    rec = make_recorder(tmp_path, store)
    with caplog.at_level(logging.ERROR, logger=run_log.__name__):
        rec._upload("logs/process/x/missing.txt", rec.path("missing.txt"), CONTENT_TYPE_TEXT)
    assert store.calls == []
    assert rec.failed_uploads() == ["logs/process/x/missing.txt"]
    assert any("RUN_LOG_UPLOAD_ERROR" in r.getMessage() for r in caplog.records)


def test_uploaded_and_failed_lists_are_copies(tmp_path):
    rec = make_recorder(tmp_path, FakeStore())
    with rec.open_log("log1_settings.txt") as lf:
        lf.write("x")
    rec.uploaded_keys().clear()
    rec.failed_uploads().append("x")
    assert len(rec.uploaded_keys()) == 1
    assert rec.failed_uploads() == []


# ── RunRecorder.save_evidence ──────────────────────────────────────────────
class _Usage:
    """LLM の使用量のような、そのままでは JSON にできないオブジェクト。"""

    def __init__(self):
        self.input_tokens = 10
        self._private = "出力しない"


def sample_evidence():
    return {
        "run_id": RUN_ID,
        "generated_at": "2026-11-05T10:30:15+09:00",
        "fields": [
            {"no": 1, "name": "タイトル", "value": "社会意識調査", "llm": {"usage": _Usage()}},
            {"no": 2, "name": "概要", "value": "該当なし"},
        ],
    }


def test_save_evidence_writes_json_and_uploads(tmp_path, caplog):
    store = FakeStore()
    rec = make_recorder(tmp_path, store)
    with caplog.at_level(logging.INFO, logger=run_log.__name__):
        path = rec.save_evidence(sample_evidence())
    assert path == str(tmp_path / RUN_ID / "evidence.json")
    text = (tmp_path / RUN_ID / "evidence.json").read_text(encoding="utf-8")
    assert "社会意識調査" in text          # ensure_ascii=False（日本語をそのまま出力）
    assert '\n  "run_id"' in text          # indent=2
    data = json.loads(text)
    assert data["run_id"] == RUN_ID
    assert data["fields"][0]["llm"]["usage"] == {"input_tokens": 10}
    key = f"metadata/20261105/{RUN_ID}/evidence.json"
    assert store.calls == [(key, text.encode("utf-8"), "application/json; charset=utf-8")]
    assert rec.uploaded_keys() == [key]
    messages = [r.getMessage() for r in caplog.records]
    assert f"EVIDENCE_SAVED | run_id={RUN_ID} | path={path} | fields=2" in messages


def test_save_evidence_without_store(tmp_path):
    rec = make_recorder(tmp_path, store=None)
    path = rec.save_evidence({"run_id": RUN_ID})
    assert json.loads(open(path, encoding="utf-8").read()) == {"run_id": RUN_ID}
    assert rec.uploaded_keys() == [] and rec.failed_uploads() == []


def test_save_evidence_upload_failure_is_logged_and_not_raised(tmp_path, caplog):
    store = FakeStore(error=PermissionError("AccessDenied"))
    rec = make_recorder(tmp_path, store)
    with caplog.at_level(logging.ERROR, logger=run_log.__name__):
        path = rec.save_evidence(sample_evidence())
    key = f"metadata/20261105/{RUN_ID}/evidence.json"
    assert rec.failed_uploads() == [key]
    assert [r.getMessage() for r in caplog.records] == [
        f"RUN_LOG_UPLOAD_ERROR | run_id={RUN_ID} | key={key} | error=AccessDenied",
    ]
    assert json.loads(open(path, encoding="utf-8").read())["run_id"] == RUN_ID  # 作業フォルダには残る


def test_save_evidence_raises_when_local_write_fails(tmp_path):
    store = FakeStore()
    rec = make_recorder(tmp_path, store)
    (tmp_path / RUN_ID).rmdir()  # 作業フォルダが失われた状態
    with pytest.raises(OSError):
        rec.save_evidence(sample_evidence())
    assert store.calls == []


# ── RunRecorder.output_info ──────────────────────────────────────────────
def test_output_info_with_store(tmp_path):
    assert make_recorder(tmp_path, FakeStore()).output_info() == {
        "local_dir": str(tmp_path / RUN_ID),
        "s3_bucket": BUCKET,
        "metadata_prefix": f"metadata/20261105/{RUN_ID}/",
        "logs_prefix": f"logs/process/20261105/{RUN_ID}/",
    }


def test_output_info_without_store(tmp_path):
    info = make_recorder(tmp_path, store=None).output_info()
    assert info["s3_bucket"] is None
    assert info["local_dir"] == str(tmp_path / RUN_ID)
