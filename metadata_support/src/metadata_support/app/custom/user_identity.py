"""生成した利用者（Cognito のユーザー ID）の取得。

検証環境（AWS）では、ALB が Cognito でログインを確認してから、利用者の情報をヘッダーに付けて
アプリに渡す。

- x-amzn-oidc-data: 利用者の情報（JWT。ALB が ES256 で署名）。利用者を区別する sub を含む

AWS の推奨どおり、署名を ALB の公開鍵で検証してから sub を取り出す。公開鍵は
https://public-keys.auth.elb.{リージョン}.amazonaws.com/{鍵 ID} から取得し、鍵 ID ごとにキャッシュする。
リージョンと鍵 ID は、URL に埋め込む前に形式を確かめる。公開鍵の取得ではリダイレクトに従わない。
JWT の署名者（signer）が環境変数 ALB_ARN の ALB であることを確かめる。ALB_ARN が設定されていない場合は
検証できないものとして扱う。有効期限（exp）のない JWT は受け付けない。

生成記録には、Cognito のユーザー ID だけを記録する（メールアドレスなどは記録しない）。
ヘッダーがない場合（ローカル実行）や検証できない場合は None とする。
"""
import base64
import json
import logging
import os
import re
import time
from functools import lru_cache
from typing import Callable, Mapping

import requests
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature

logger = logging.getLogger(__name__)

OIDC_DATA_HEADER = "x-amzn-oidc-data"
PUBLIC_KEY_URL = "https://public-keys.auth.elb.{region}.amazonaws.com/{kid}"
PUBLIC_KEY_TIMEOUT_SEC = 5
# 公開鍵の URL に埋め込む値の形式（例: ap-northeast-1、us-gov-west-1 / 英数字とハイフン）
REGION_PATTERN = re.compile(r"[a-z]{2}(?:-[a-z]+)+-\d{1,2}")
KID_PATTERN = re.compile(r"[A-Za-z0-9-]{1,128}")


def _b64url_decode(segment: str) -> bytes:
    """base64url の文字列をデコードする（パディングの有無によらない）。"""
    segment = segment.rstrip("=")
    return base64.urlsafe_b64decode(segment + "=" * (-len(segment) % 4))


@lru_cache(maxsize=16)
def fetch_public_key(region: str, kid: str) -> str:
    """ALB の公開鍵（PEM）を取得する。鍵 ID ごとにキャッシュする。

    リダイレクトには従わず、200 以外の応答は ValueError とする（失敗はキャッシュしない）。
    """
    resp = requests.get(
        PUBLIC_KEY_URL.format(region=region, kid=kid),
        timeout=PUBLIC_KEY_TIMEOUT_SEC,
        allow_redirects=False,
    )
    if resp.status_code != 200:
        raise ValueError(f"公開鍵を取得できません: HTTP {resp.status_code}")
    return resp.text


def verify_alb_oidc_data(
    token: str,
    *,
    expected_signer: str | None,
    fetch_key: Callable[[str, str], str] = fetch_public_key,
    now: Callable[[], float] = time.time,
) -> dict:
    """ALB の x-amzn-oidc-data（JWT）の署名を検証し、中身（claims）を返す。検証できない場合は ValueError。

    - expected_signer（ALB の ARN）が空の場合は、JWT を読まずに無効とする
    - アルゴリズムは ES256 だけを受け付ける
    - 署名者が expected_signer と一致することを確かめる
    - 公開鍵は、署名者（ALB の ARN）のリージョンから取得する。リージョンと鍵 ID の形式を先に確かめる
    - 有効期限（exp）がない、または過ぎていれば無効とする
    """
    if not expected_signer:
        raise ValueError("署名者を確かめる ALB の ARN（環境変数 ALB_ARN）が設定されていません")
    try:
        header_b64, payload_b64, signature_b64 = token.split(".")
        header = json.loads(_b64url_decode(header_b64))
    except (ValueError, json.JSONDecodeError) as e:
        raise ValueError(f"JWT の形式が正しくありません: {e}") from e
    if header.get("alg") != "ES256":
        raise ValueError(f"署名のアルゴリズムが ES256 ではありません: {header.get('alg')!r}")
    signer = str(header.get("signer") or "")
    if signer != expected_signer:
        raise ValueError(f"署名者が想定した ALB ではありません: {signer!r}")
    kid = str(header.get("kid") or "")
    arn_parts = signer.split(":")
    region = arn_parts[3] if len(arn_parts) > 3 and arn_parts[0] == "arn" else ""
    if not KID_PATTERN.fullmatch(kid) or not REGION_PATTERN.fullmatch(region):
        raise ValueError("鍵 ID または署名者（ALB の ARN）のリージョンがないか、形式が正しくありません")

    public_key = serialization.load_pem_public_key(fetch_key(region, kid).encode("utf-8"))
    signature = _b64url_decode(signature_b64)
    if len(signature) != 64:
        raise ValueError("署名の長さが ES256 の形式ではありません")
    der_signature = encode_dss_signature(
        int.from_bytes(signature[:32], "big"), int.from_bytes(signature[32:], "big"),
    )
    try:
        public_key.verify(
            der_signature, f"{header_b64}.{payload_b64}".encode("ascii"), ec.ECDSA(hashes.SHA256()),
        )
    except InvalidSignature as e:
        raise ValueError("署名を検証できません") from e

    claims = json.loads(_b64url_decode(payload_b64))
    exp = claims.get("exp")
    if exp is None or float(exp) < now():
        raise ValueError("有効期限（exp）がないか、過ぎています")
    return claims


def resolve_user_id(headers: Mapping[str, str] | None, **kwargs) -> str | None:
    """リクエストのヘッダーから、検証済みの Cognito のユーザー ID（sub）を返す。

    ヘッダーがない場合（ローカル実行）や検証できない場合は None を返し、理由を実行ログに残す。
    ヘッダーがあって環境変数 ALB_ARN が設定されていない場合も、検証できないものとして None を返す。
    kwargs は verify_alb_oidc_data に渡す（テスト用）。expected_signer は環境変数 ALB_ARN から決める。
    """
    token = None
    if headers:
        token = headers.get(OIDC_DATA_HEADER) or headers.get(OIDC_DATA_HEADER.title())
    if not token:
        logger.info("USER_ID_NOT_FOUND | header=%s | reason=no_header", OIDC_DATA_HEADER)
        return None
    kwargs.setdefault("expected_signer", os.environ.get("ALB_ARN") or None)
    try:
        claims = verify_alb_oidc_data(token, **kwargs)
    except Exception as e:  # 検証できない場合も生成は続ける
        logger.warning("USER_ID_UNVERIFIED | error=%s", e)
        return None
    sub = claims.get("sub")
    if not sub:
        logger.warning("USER_ID_UNVERIFIED | error=sub がありません")
        return None
    return str(sub)
