"""生成記録・処理ログの出力（ローカル作業フォルダへの保存と S3 への転送）。

- new_run_id / run_date: 実行 ID の採番と、実行 ID からの生成日の取り出し
- RunLogStore / S3RunLogStore: 転送先（S3）
- RunRecorder: 1 回の生成に対応する作業フォルダと S3 への転送を束ねる
"""
import json
import logging
import os
import re
import secrets
import threading
from abc import ABC, abstractmethod
from contextlib import contextmanager
from datetime import datetime

from metadata_support.app.custom.evidence import JST, _to_jsonable

logger = logging.getLogger(__name__)

# 実行 ID の形式: YYYYMMDD_HHMMSS_xxxxxxxx（日本時間 + 16 進 8 桁）
RUN_ID_PATTERN = re.compile(r"\d{8}_\d{6}_[0-9a-f]{8}")

CONTENT_TYPE_JSON = "application/json; charset=utf-8"
CONTENT_TYPE_TEXT = "text/plain; charset=utf-8"

# S3 の障害時に画面が長時間固まらないよう、タイムアウトと再試行回数を短めにする
_S3_CONNECT_TIMEOUT_SEC = 5
_S3_READ_TIMEOUT_SEC = 30
_S3_MAX_RETRIES = 2


def new_run_id(now: datetime | None = None) -> str:
    """実行 ID を採番する（例: 20261105_103015_1a2b3c4d）。

    日時は環境の TZ に依存させず日本時間とし、同時実行でも重複しないようランダムな 8 桁を付ける。
    now はテスト用（タイムゾーン付きの datetime を渡す）。
    """
    current = datetime.now(JST) if now is None else now.astimezone(JST)
    return f"{current:%Y%m%d_%H%M%S}_{secrets.token_hex(4)}"


def run_date(run_id: str) -> str:
    """実行 ID から生成日（YYYYMMDD）を取り出す。

    生成日を実行 ID から導出することで、日付をまたぐ生成でもフォルダの日付と実行 ID がずれない。
    """
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError(f"実行 ID の形式が正しくありません: {run_id!r}")
    return run_id[:8]


class RunLogStore(ABC):
    """生成記録・処理ログの転送先。"""

    # 転送先のバケット名（バケットを持たない転送先では None）
    bucket: str | None = None

    @abstractmethod
    def put(self, key: str, data: bytes, content_type: str) -> str:
        """data を key に保存し、保存先の URI を返す。失敗時は例外を送出する。"""


class S3RunLogStore(RunLogStore):
    """S3 バケットへ保存する。

    認証情報は boto3 の既定の解決順序（環境変数 → AWS_PROFILE → ECS タスクロール等）に任せる。
    暗号化はバケットの既定（SSE-S3）に任せ、アプリからは指定しない。
    """

    def __init__(self, bucket: str, region: str, client=None):
        """client はテスト用（省略時は最初の put で boto3 のクライアントを生成する）。"""
        self.bucket = bucket
        self.region = region
        self._client = client
        self._client_lock = threading.Lock()

    def _get_client(self):
        """boto3 の S3 クライアントを遅延生成する（複数スレッドから呼ばれても 1 つだけ生成する）。"""
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    import boto3
                    from botocore.config import Config

                    self._client = boto3.client(
                        "s3",
                        region_name=self.region,
                        config=Config(
                            connect_timeout=_S3_CONNECT_TIMEOUT_SEC,
                            read_timeout=_S3_READ_TIMEOUT_SEC,
                            retries={"max_attempts": _S3_MAX_RETRIES},
                        ),
                    )
        return self._client

    def put(self, key: str, data: bytes, content_type: str) -> str:
        # 実行ロールの権限は s3:PutObject のみを前提とするため、分割アップロードになる
        # upload_file 等は使わず、1 回の PutObject で保存する
        self._get_client().put_object(
            Bucket=self.bucket, Key=key, Body=data, ContentType=content_type,
        )
        return f"s3://{self.bucket}/{key}"


class RunRecorder:
    """1 回の生成に対応する作業フォルダと、S3 への転送を束ねる。

    各ファイルはローカルの作業フォルダ `{local_base_dir}/{run_id}/` に保存してから転送する。
    転送はベストエフォートとし、失敗しても例外を外へ出さない（生成処理・画面表示に影響させない）。
    store が None の場合は転送を行わず、作業フォルダへの保存のみ行う。

    S3 のキー:
      - 生成記録: `{metadata_prefix}/{YYYYMMDD}/{run_id}/evidence.json`
      - ダウンロード用のファイル: `{metadata_prefix}/{YYYYMMDD}/{run_id}/{ファイル名}`
      - 処理ログ: `{logs_prefix}/{YYYYMMDD}/{run_id}/{ファイル名}`
    """

    EVIDENCE_FILENAME = "evidence.json"

    def __init__(
        self,
        local_base_dir: str,
        store: RunLogStore | None,
        metadata_prefix: str,
        logs_prefix: str,
        run_id: str | None = None,
    ):
        """作業フォルダを作成する。作成できない場合は OSError を送出する（生成を中止させるため）。"""
        self.run_id = run_id or new_run_id()
        self.date = run_date(self.run_id)
        self.store = store
        self.s3_bucket = store.bucket if store is not None else None
        self.metadata_prefix = f"{metadata_prefix.strip('/')}/{self.date}/{self.run_id}/"
        self.logs_prefix = f"{logs_prefix.strip('/')}/{self.date}/{self.run_id}/"
        self.local_dir = os.path.join(local_base_dir, self.run_id)
        self._uploaded: list[str] = []
        self._failed: list[str] = []
        try:
            # 既存のフォルダは使わない（別の生成の出力を上書きしないため）
            os.makedirs(self.local_dir, exist_ok=False)
        except OSError as e:
            logger.error(
                "RUN_LOCAL_DIR_ERROR | run_id=%s | local_dir=%s | error=%s",
                self.run_id, self.local_dir, e,
            )
            raise

    def path(self, filename: str) -> str:
        """作業フォルダ内のファイルパスを返す。"""
        return os.path.join(self.local_dir, filename)

    @contextmanager
    def open_log(self, filename: str):
        """処理ログを書き込むファイルを開く。ブロックを抜けて閉じた時点で S3 へ転送する。

        使い方: `with recorder.open_log("log2_chunks.txt") as lf: lf.write(...)`
        書き込み中に例外が発生した場合は転送しない（途中までのファイルを完成したログとして残さない）。
        """
        path = self.path(filename)
        with open(path, "w", encoding="utf-8") as lf:
            yield lf
        self._upload(self.logs_prefix + filename, path, CONTENT_TYPE_TEXT)

    def save_evidence(self, evidence: dict) -> str:
        """生成記録を作業フォルダに evidence.json として保存し、S3 へ転送する。

        戻り値は作業フォルダ内の保存先パス。作業フォルダへの保存に失敗した場合は例外を送出する。
        """
        path = self.path(self.EVIDENCE_FILENAME)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(_to_jsonable(evidence), f, ensure_ascii=False, indent=2)
        logger.info(
            "EVIDENCE_SAVED | run_id=%s | path=%s | fields=%d",
            self.run_id, path, len(evidence.get("fields", [])),
        )
        self._upload(self.metadata_prefix + self.EVIDENCE_FILENAME, path, CONTENT_TYPE_JSON)
        return path

    def save_output(self, filename: str, data: bytes, content_type: str) -> str:
        """ダウンロード用のファイル（CSV・TSV・JSON）を作業フォルダに保存し、S3 へ転送する。

        S3 では生成記録と同じプレフィックス（`{metadata_prefix}/{YYYYMMDD}/{run_id}/`）に置く。
        戻り値は作業フォルダ内の保存先パス。作業フォルダへの保存に失敗した場合は例外を送出する。
        """
        path = self.path(filename)
        with open(path, "wb") as f:
            f.write(data)
        logger.info("OUTPUT_SAVED | run_id=%s | path=%s | bytes=%d", self.run_id, path, len(data))
        self._upload(self.metadata_prefix + filename, path, content_type)
        return path

    def _upload(self, key: str, path: str, content_type: str) -> None:
        """作業フォルダのファイルを S3 へ転送する。失敗は実行ログに記録し、例外は外へ出さない。"""
        if self.store is None:
            return
        try:
            with open(path, "rb") as f:
                data = f.read()
            uri = self.store.put(key, data, content_type)
        except Exception as e:
            self._failed.append(key)
            # 文字列 RUN_LOG_UPLOAD_ERROR は検証環境のダッシュボードの指標（ログの件数）に使われるため変更しないこと
            logger.error(
                "RUN_LOG_UPLOAD_ERROR | run_id=%s | key=%s | error=%s", self.run_id, key, e,
            )
            return
        self._uploaded.append(key)
        logger.info("RUN_LOG_UPLOADED | run_id=%s | uri=%s", self.run_id, uri)

    def output_info(self) -> dict:
        """生成記録の settings.output に記録する出力先の情報を返す。"""
        return {
            "local_dir": self.local_dir,
            "s3_bucket": self.s3_bucket,
            "metadata_prefix": self.metadata_prefix,
            "logs_prefix": self.logs_prefix,
        }

    def uploaded_keys(self) -> list[str]:
        """S3 への転送に成功したキーの一覧を返す。"""
        return list(self._uploaded)

    def failed_uploads(self) -> list[str]:
        """S3 への転送に失敗したキーの一覧を返す。"""
        return list(self._failed)
