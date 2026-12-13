"""EvidenceBuilder.build_run_info（生成記録の実行情報）のテスト。"""
import hashlib
import time
from datetime import datetime, timedelta

import pytest

from metadata_support.app.custom.evidence import JST, EvidenceBuilder

RUN_ID = "20261105_103015_1a2b3c4d"
MODEL = {"label": "Claude Haiku 4.5", "model_id": "bedrock/model"}


def test_run_info_contains_run_id_and_japan_time():
    info = EvidenceBuilder.build_run_info(run_id=RUN_ID, model=MODEL, pdf_bytes={})
    assert list(info)[:2] == ["run_id", "generated_at"]
    assert info["run_id"] == RUN_ID
    assert info["generated_at"].endswith("+09:00")
    generated = datetime.fromisoformat(info["generated_at"])
    assert generated.utcoffset() == timedelta(hours=9)
    assert abs(datetime.now(JST) - generated) < timedelta(seconds=10)


def test_generated_at_does_not_depend_on_environment_timezone(monkeypatch):
    # 実行環境の TZ が UTC（AWS のコンテナの既定）でも日本時間で記録する
    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    try:
        info = EvidenceBuilder.build_run_info(run_id=RUN_ID, model=MODEL, pdf_bytes={})
    finally:
        monkeypatch.undo()
        time.tzset()
    assert info["generated_at"].endswith("+09:00")


def test_run_info_keeps_given_generated_at():
    info = EvidenceBuilder.build_run_info(
        run_id=RUN_ID, model=MODEL, pdf_bytes={}, generated_at="2026-11-05T10:30:15+09:00",
    )
    assert info["generated_at"] == "2026-11-05T10:30:15+09:00"


def test_run_info_input_files_and_settings():
    data = b"%PDF-1.7 dummy"
    output = {
        "local_dir": f"/tmp/output/{RUN_ID}",
        "s3_bucket": None,
        "metadata_prefix": f"metadata/20261105/{RUN_ID}/",
        "logs_prefix": f"logs/process/20261105/{RUN_ID}/",
    }
    info = EvidenceBuilder.build_run_info(
        run_id=RUN_ID,
        model=MODEL,
        pdf_bytes={"report.pdf": data, "sheet.pdf": b"x"},
        page_counts={"report.pdf": 10},
        external_search={"enabled": True, "repositories": ["JDCAT"]},
        settings={"confidence_threshold": 3, "output": output},
    )
    assert info["model"] == MODEL
    assert info["input_files"] == [
        {"name": "report.pdf", "size": len(data), "sha256": hashlib.sha256(data).hexdigest(), "pages": 10},
        {"name": "sheet.pdf", "size": 1, "sha256": hashlib.sha256(b"x").hexdigest(), "pages": None},
    ]
    assert info["external_search"] == {"enabled": True, "repositories": ["JDCAT"]}
    assert info["settings"] == {"confidence_threshold": 3, "output": output}


def test_run_info_defaults():
    info = EvidenceBuilder.build_run_info(run_id=RUN_ID, model=MODEL, pdf_bytes={})
    assert info["input_files"] == []
    assert info["external_search"] == {"enabled": False}
    assert info["settings"] == {}


def test_run_id_is_required():
    with pytest.raises(TypeError):
        EvidenceBuilder.build_run_info(model=MODEL, pdf_bytes={})


def test_build_puts_run_info_before_fields():
    info = EvidenceBuilder.build_run_info(run_id=RUN_ID, model=MODEL, pdf_bytes={})
    evidence = EvidenceBuilder(metadata_fields=[], values={}).build(info)
    assert list(evidence)[0] == "run_id"
    assert evidence["fields"] == []
