"""利用者 ID の取得（app/custom/user_identity.py）の単体テスト。

ALB が付ける x-amzn-oidc-data（ES256 で署名した JWT）を、テストの中で生成した EC 鍵で作って検証する。
公開鍵の HTTP 取得（requests.get / fetch_public_key）は差し替え、ネットワークには接続しない。
"""
import base64
import json
import logging
from types import SimpleNamespace

import pytest
import requests
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

from metadata_support.app.custom import user_identity as ui

LOGGER = "metadata_support.app.custom.user_identity"
REGION = "ap-northeast-1"
SIGNER = f"arn:aws:elasticloadbalancing:{REGION}:123456789012:loadbalancer/app/test-alb/0123456789abcdef"
KID = "11111111-2222-3333-4444-555555555555"
NOW = 1_800_000_000.0


@pytest.fixture(autouse=True)
def _clear_public_key_cache():
    """公開鍵のキャッシュ（lru_cache）をテストの前後で消す。"""
    ui.fetch_public_key.cache_clear()
    yield
    ui.fetch_public_key.cache_clear()


@pytest.fixture(scope="module")
def private_key():
    return ec.generate_private_key(ec.SECP256R1())


@pytest.fixture(scope="module")
def public_pem(private_key) -> str:
    return private_key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("ascii")


def _b64(data: bytes, *, pad: bool = False) -> str:
    text = base64.urlsafe_b64encode(data).decode("ascii")
    return text if pad else text.rstrip("=")


def _raw_signature(private_key, signing_input: bytes) -> bytes:
    """ES256 の JWT の署名（r と s を 32 バイトずつ連結したもの）を作る。"""
    r, s = decode_dss_signature(private_key.sign(signing_input, ec.ECDSA(hashes.SHA256())))
    return r.to_bytes(32, "big") + s.to_bytes(32, "big")


def make_token(private_key, *, header=None, claims=None, pad=False, signature=None) -> str:
    """ALB の x-amzn-oidc-data と同じ形の JWT を作る（ALB はパディング付きの base64url を使う）。"""
    header = {"alg": "ES256", "kid": KID, "signer": SIGNER, "typ": "JWT"} if header is None else header
    claims = {"sub": "user-0001", "exp": NOW + 60} if claims is None else claims
    header_b64 = _b64(json.dumps(header).encode(), pad=pad)
    payload_b64 = _b64(json.dumps(claims).encode(), pad=pad)
    if signature is None:
        signature = _raw_signature(private_key, f"{header_b64}.{payload_b64}".encode("ascii"))
    return f"{header_b64}.{payload_b64}.{_b64(signature, pad=pad)}"


class KeyFetcher:
    """fetch_key の代わり。呼び出しを記録し、決まった公開鍵を返す。"""

    def __init__(self, pem: str):
        self.pem = pem
        self.calls: list[tuple[str, str]] = []

    def __call__(self, region: str, kid: str) -> str:
        self.calls.append((region, kid))
        return self.pem


def _verify(token, public_pem, **kwargs):
    kwargs.setdefault("fetch_key", KeyFetcher(public_pem))
    kwargs.setdefault("now", lambda: NOW)
    return ui.verify_alb_oidc_data(token, **kwargs)


# --- _b64url_decode ------------------------------------------------------------------


@pytest.mark.parametrize("data", [b"", b"a", b"ab", b"abc", b"\xff\xfe\xfd\xfc"])
def test_b64url_decode_with_and_without_padding(data):
    """base64url の文字列を、パディング（=）の有無によらず元のバイト列に戻すこと。"""
    assert ui._b64url_decode(_b64(data, pad=True)) == data
    assert ui._b64url_decode(_b64(data, pad=False)) == data


# --- fetch_public_key ----------------------------------------------------------------


def test_fetch_public_key_requests_regional_url_and_caches(monkeypatch):
    """リージョンと鍵 ID から公開鍵の URL を組み立てて取得し、同じ鍵 ID の 2 回目以降は取得しないこと。"""
    calls = []

    def fake_get(url, timeout):
        calls.append((url, timeout))
        return SimpleNamespace(text="PEM-TEXT", raise_for_status=lambda: None)

    monkeypatch.setattr(requests, "get", fake_get)

    assert ui.fetch_public_key(REGION, KID) == "PEM-TEXT"
    assert ui.fetch_public_key(REGION, KID) == "PEM-TEXT"
    assert calls == [(f"https://public-keys.auth.elb.{REGION}.amazonaws.com/{KID}", ui.PUBLIC_KEY_TIMEOUT_SEC)]

    ui.fetch_public_key(REGION, "other-kid")
    assert len(calls) == 2


def test_fetch_public_key_raises_http_error_without_caching(monkeypatch):
    """取得に失敗した（HTTP のエラー）場合は例外を送出し、失敗をキャッシュしないこと。"""
    responses = []

    def raise_error():
        raise requests.HTTPError("404 Not Found")

    def fake_get(url, timeout):
        resp = SimpleNamespace(text="PEM-TEXT", raise_for_status=raise_error if not responses else lambda: None)
        responses.append(resp)
        return resp

    monkeypatch.setattr(requests, "get", fake_get)

    with pytest.raises(requests.HTTPError):
        ui.fetch_public_key(REGION, KID)
    assert ui.fetch_public_key(REGION, KID) == "PEM-TEXT"
    assert len(responses) == 2


# --- verify_alb_oidc_data ------------------------------------------------------------


@pytest.mark.parametrize("pad", [False, True], ids=["unpadded", "padded"])
def test_verify_returns_claims_for_valid_token(private_key, public_pem, pad):
    """正しい鍵で署名された有効期限内の JWT は、中身（claims）を返し、公開鍵は署名者のリージョンと鍵 ID で取得すること。"""
    fetcher = KeyFetcher(public_pem)
    token = make_token(private_key, pad=pad)

    claims = _verify(token, public_pem, fetch_key=fetcher)

    assert claims == {"sub": "user-0001", "exp": NOW + 60}
    assert fetcher.calls == [(REGION, KID)]


def test_verify_accepts_matching_expected_signer(private_key, public_pem):
    """expected_signer を指定し、署名者がそれと一致すれば検証に成功すること。"""
    assert _verify(make_token(private_key), public_pem, expected_signer=SIGNER)["sub"] == "user-0001"


def test_verify_rejects_other_signer(private_key, public_pem):
    """署名者が expected_signer と一致しない場合は、公開鍵を取得せずに ValueError を送出すること。"""
    fetcher = KeyFetcher(public_pem)
    other = SIGNER.replace("test-alb", "other-alb")

    with pytest.raises(ValueError, match="署名者が想定した ALB ではありません"):
        _verify(make_token(private_key), public_pem, expected_signer=other, fetch_key=fetcher)
    assert fetcher.calls == []


@pytest.mark.parametrize(
    "token",
    ["only.two", "a.b.c.d", "", "!!!.e30.sig", "bm90LWpzb24.e30.sig"],
    ids=["two_parts", "four_parts", "empty", "bad_base64", "header_not_json"],
)
def test_verify_rejects_malformed_token(public_pem, token):
    """3 つに分かれていない・ヘッダーを base64url や JSON として読めない JWT は、形式の誤りとして ValueError を送出すること。"""
    with pytest.raises(ValueError, match="JWT の形式が正しくありません"):
        _verify(token, public_pem)


@pytest.mark.parametrize("alg", ["RS256", "none", None])
def test_verify_rejects_non_es256(private_key, public_pem, alg):
    """署名のアルゴリズムが ES256 でない（none を含む）JWT は、ValueError を送出すること。"""
    header = {"kid": KID, "signer": SIGNER}
    if alg is not None:
        header["alg"] = alg
    with pytest.raises(ValueError, match="ES256 ではありません"):
        _verify(make_token(private_key, header=header), public_pem)


@pytest.mark.parametrize(
    "header",
    [
        {"alg": "ES256", "signer": SIGNER},
        {"alg": "ES256", "kid": "", "signer": SIGNER},
        {"alg": "ES256", "kid": KID},
        {"alg": "ES256", "kid": KID, "signer": None},
        {"alg": "ES256", "kid": KID, "signer": "arn:aws:elasticloadbalancing"},
        {"alg": "ES256", "kid": KID, "signer": SIGNER.replace("arn:", "urn:", 1)},
        {"alg": "ES256", "kid": KID, "signer": "arn:aws:elasticloadbalancing::123456789012:lb"},
    ],
    ids=["no_kid", "empty_kid", "no_signer", "null_signer", "short_arn", "not_arn", "empty_region"],
)
def test_verify_rejects_missing_kid_or_region(private_key, public_pem, header):
    """鍵 ID がない、または署名者が ALB の ARN の形でなくリージョンを取り出せない場合は、ValueError を送出すること。"""
    fetcher = KeyFetcher(public_pem)
    with pytest.raises(ValueError, match="鍵 ID または署名者"):
        _verify(make_token(private_key, header=header), public_pem, fetch_key=fetcher)
    assert fetcher.calls == []


@pytest.mark.parametrize("length", [0, 63, 65, 72])
def test_verify_rejects_signature_of_wrong_length(private_key, public_pem, length):
    """署名の長さが 64 バイト（ES256 の r||s）でない場合（DER 形式など）は、ValueError を送出すること。"""
    with pytest.raises(ValueError, match="署名の長さが ES256 の形式ではありません"):
        _verify(make_token(private_key, signature=b"\x01" * length), public_pem)


def test_verify_rejects_signature_by_other_key(public_pem):
    """別の鍵で署名された JWT は、署名を検証できないとして ValueError を送出すること。"""
    other_key = ec.generate_private_key(ec.SECP256R1())
    with pytest.raises(ValueError, match="署名を検証できません"):
        _verify(make_token(other_key), public_pem)


def test_verify_rejects_tampered_payload(private_key, public_pem):
    """署名後に中身（sub）を書き換えた JWT は、署名を検証できないとして ValueError を送出すること。"""
    header_b64, _payload_b64, signature_b64 = make_token(private_key).split(".")
    forged = _b64(json.dumps({"sub": "admin", "exp": NOW + 60}).encode())
    with pytest.raises(ValueError, match="署名を検証できません"):
        _verify(f"{header_b64}.{forged}.{signature_b64}", public_pem)


@pytest.mark.parametrize(
    ("exp", "ok"),
    [(NOW - 1, False), (NOW, True), (NOW + 1, True), (str(NOW + 1), True), (None, True)],
    ids=["expired", "just_now", "future", "string", "no_exp"],
)
def test_verify_checks_expiry(private_key, public_pem, exp, ok):
    """有効期限（exp）が現在時刻より前なら ValueError を送出し、現在時刻ちょうど・以降・exp がない場合は受け付けること。"""
    claims = {"sub": "user-0001"}
    if exp is not None:
        claims["exp"] = exp
    token = make_token(private_key, claims=claims)
    if ok:
        assert _verify(token, public_pem) == claims
    else:
        with pytest.raises(ValueError, match="有効期限を過ぎています"):
            _verify(token, public_pem)


# --- resolve_user_id -----------------------------------------------------------------


@pytest.mark.parametrize(
    "headers", [None, {}, {"x-amzn-oidc-identity": "user-0001"}], ids=["none", "empty", "other_header"],
)
def test_resolve_returns_none_without_header(headers, caplog):
    """x-amzn-oidc-data のヘッダーがない場合（ローカル実行）は None を返し、理由を記録すること。"""
    caplog.set_level(logging.INFO, logger=LOGGER)
    assert ui.resolve_user_id(headers) is None
    assert "USER_ID_NOT_FOUND | header=x-amzn-oidc-data | reason=no_header" in caplog.text


@pytest.mark.parametrize("key", ["x-amzn-oidc-data", "X-Amzn-Oidc-Data"])
def test_resolve_returns_sub_from_header(private_key, public_pem, monkeypatch, key):
    """ヘッダー（小文字・先頭大文字のどちらの名前でも）の JWT を検証し、sub を文字列で返すこと。"""
    monkeypatch.delenv("ALB_ARN", raising=False)
    token = make_token(private_key, claims={"sub": 12345, "exp": NOW + 60})

    user_id = ui.resolve_user_id({key: token}, fetch_key=KeyFetcher(public_pem), now=lambda: NOW)

    assert user_id == "12345"


def test_resolve_uses_alb_arn_env_as_expected_signer(private_key, public_pem, monkeypatch, caplog):
    """環境変数 ALB_ARN が設定されていれば、署名者がその ALB でない JWT を受け付けず None を返すこと。"""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    token = make_token(private_key)
    kwargs = {"fetch_key": KeyFetcher(public_pem), "now": lambda: NOW}

    monkeypatch.setenv("ALB_ARN", SIGNER)
    assert ui.resolve_user_id({"x-amzn-oidc-data": token}, **kwargs) == "user-0001"

    monkeypatch.setenv("ALB_ARN", SIGNER.replace("test-alb", "other-alb"))
    assert ui.resolve_user_id({"x-amzn-oidc-data": token}, **kwargs) is None
    assert "USER_ID_UNVERIFIED | error=署名者が想定した ALB ではありません" in caplog.text


def test_resolve_ignores_empty_alb_arn_env(private_key, public_pem, monkeypatch):
    """環境変数 ALB_ARN が空の場合は、署名者を確かめずに検証すること。"""
    monkeypatch.setenv("ALB_ARN", "")
    received = {}

    def fake_verify(token, **kwargs):
        received.update(kwargs)
        return {"sub": "user-0001"}

    monkeypatch.setattr(ui, "verify_alb_oidc_data", fake_verify)

    assert ui.resolve_user_id({"x-amzn-oidc-data": "token"}) == "user-0001"
    assert received == {"expected_signer": None}


def test_resolve_prefers_explicit_expected_signer(monkeypatch):
    """expected_signer を引数で指定した場合は、環境変数 ALB_ARN より優先すること。"""
    monkeypatch.setenv("ALB_ARN", "arn:from-env")
    received = {}

    def fake_verify(token, **kwargs):
        received.update(kwargs)
        return {"sub": "user-0001"}

    monkeypatch.setattr(ui, "verify_alb_oidc_data", fake_verify)

    ui.resolve_user_id({"x-amzn-oidc-data": "token"}, expected_signer="arn:explicit")

    assert received["expected_signer"] == "arn:explicit"


def test_resolve_returns_none_when_verification_fails(public_pem, monkeypatch, caplog):
    """JWT を検証できない場合は例外にせず None を返し、理由を警告に記録すること。"""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    monkeypatch.delenv("ALB_ARN", raising=False)

    assert ui.resolve_user_id({"x-amzn-oidc-data": "not-a-jwt"}, fetch_key=KeyFetcher(public_pem)) is None
    assert "USER_ID_UNVERIFIED | error=JWT の形式が正しくありません" in caplog.text


def test_resolve_returns_none_when_key_fetch_fails(private_key, monkeypatch, caplog):
    """公開鍵を取得できない場合（通信の失敗など）も、例外にせず None を返し、警告に記録すること。"""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    monkeypatch.delenv("ALB_ARN", raising=False)

    def failing_fetch(region, kid):
        raise requests.ConnectionError("接続できません")

    user_id = ui.resolve_user_id(
        {"x-amzn-oidc-data": make_token(private_key)}, fetch_key=failing_fetch, now=lambda: NOW,
    )

    assert user_id is None
    assert "USER_ID_UNVERIFIED | error=接続できません" in caplog.text


@pytest.mark.parametrize("claims", [{"exp": NOW + 60}, {"sub": "", "exp": NOW + 60}], ids=["missing", "empty"])
def test_resolve_returns_none_without_sub(private_key, public_pem, monkeypatch, caplog, claims):
    """検証できても sub がない・空の場合は None を返し、警告に記録すること。"""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    monkeypatch.delenv("ALB_ARN", raising=False)
    token = make_token(private_key, claims=claims)

    user_id = ui.resolve_user_id({"x-amzn-oidc-data": token}, fetch_key=KeyFetcher(public_pem), now=lambda: NOW)

    assert user_id is None
    assert "USER_ID_UNVERIFIED | error=sub がありません" in caplog.text
