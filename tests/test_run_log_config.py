"""生成記録・処理ログの出力先の設定（config.RUN_LOG_* と build_run_log_store）のテスト。"""
import json
import os
import subprocess
import sys
from pathlib import Path

from metadata_support.app.custom import config
from metadata_support.app.custom.run_log import S3RunLogStore

SRC_DIR = Path(__file__).resolve().parents[1] / "metadata_support" / "src"


def test_build_run_log_store_returns_none_without_bucket(monkeypatch):
    monkeypatch.setattr(config, "RUN_LOG_S3_BUCKET", "")
    assert config.build_run_log_store() is None


def test_build_run_log_store_returns_s3_store_with_bucket(monkeypatch):
    monkeypatch.setattr(config, "RUN_LOG_S3_BUCKET", "nii-metadata-verify")
    monkeypatch.setattr(config, "RUN_LOG_S3_REGION", "ap-northeast-3")
    store = config.build_run_log_store()
    assert isinstance(store, S3RunLogStore)
    assert store.bucket == "nii-metadata-verify"
    assert store.region == "ap-northeast-3"


def test_prefixes_separate_metadata_and_logs():
    assert config.RUN_LOG_S3_METADATA_PREFIX == "metadata"
    assert config.RUN_LOG_S3_LOGS_PREFIX == "logs/process"


def _load_config_with_env(env_overrides: dict) -> dict:
    """環境変数を指定した別プロセスで config を読み込み、RUN_LOG_* の値を返す。"""
    env = {k: v for k, v in os.environ.items() if not k.startswith("RUN_LOG_")}
    env.update(env_overrides)
    env["PYTHONPATH"] = str(SRC_DIR)
    env["DDI_SKIP_AUTO_BUILD"] = "1"
    code = (
        "import json\n"
        "from metadata_support.app.custom import config\n"
        "store = config.build_run_log_store()\n"
        "print('RESULT=' + json.dumps({\n"
        "    'home': config.HOME_DIR,\n"
        "    'local_dir': config.RUN_LOG_LOCAL_DIR,\n"
        "    'bucket': config.RUN_LOG_S3_BUCKET,\n"
        "    'region': config.RUN_LOG_S3_REGION,\n"
        "    'store': None if store is None else [type(store).__name__, store.bucket, store.region],\n"
        "}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT="))
    return json.loads(line.removeprefix("RESULT="))


def test_defaults_when_env_is_not_set():
    # S3 未設定（ローカル開発環境）では S3 へ出力せず、{HOME_DIR}/output に出力する
    result = _load_config_with_env({})
    assert result["local_dir"] == f"{result['home']}/output"
    assert result["bucket"] == ""
    assert result["region"] == "ap-northeast-1"
    assert result["store"] is None


def test_values_from_env():
    result = _load_config_with_env({
        "RUN_LOG_LOCAL_DIR": "/tmp/metadata_support/output",
        "RUN_LOG_S3_BUCKET": " nii-metadata-verify ",
        "RUN_LOG_S3_REGION": "us-west-2",
    })
    assert result["local_dir"] == "/tmp/metadata_support/output"
    assert result["bucket"] == "nii-metadata-verify"  # 前後の空白は除く
    assert result["region"] == "us-west-2"
    assert result["store"] == ["S3RunLogStore", "nii-metadata-verify", "us-west-2"]


def test_empty_env_values_fall_back_to_defaults():
    # 環境変数が空文字で定義されている場合も、未設定と同じ扱いにする
    result = _load_config_with_env({
        "RUN_LOG_LOCAL_DIR": "", "RUN_LOG_S3_BUCKET": "", "RUN_LOG_S3_REGION": "",
    })
    assert result["local_dir"] == f"{result['home']}/output"
    assert result["region"] == "ap-northeast-1"
    assert result["store"] is None
