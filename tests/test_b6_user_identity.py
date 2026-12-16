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
    kwargs.setdefault("expected_signer", SIGNER)
    kwargs.setdefault("fetch_key", KeyFetcher(public_pem))
    kwargs.setdefault("now", lambda: NOW)
    return ui.verify_alb_oidc_data(token, **kwargs)


def _signer_in(region: str) -> str:
    return f"arn:aws:elasticloadbalancing:{region}:123456789012:loadbalancer/app/test-alb/0123456789abcdef"


# --- _b64url_decode ------------------------------------------------------------------


@pytest.mark.parametrize("data", [b"", b"a", b"ab", b"abc", b"\xff\xfe\xfd\xfc"])
def test_b64url_decode_with_and_without_padding(data):
    """base64url の文字列を、パディング（=）の有無によらず元のバイト列に戻すこと。"""
    assert ui._b64url_decode(_b64(data, pad=True)) == data
    assert ui._b64url_decode(_b64(data, pad=False)) == data


# --- fetch_public_key ----------------------------------------------------------------


def test_fetch_public_key_requests_regional_url_and_caches(monkeypatch):
    """リージョンと鍵 ID から公開鍵の URL を組み立て、リダイレクトに従わずに取得し、同じ鍵 ID の 2 回目以降は取得しないこと。"""
    calls = []

    def fake_get(url, timeout, allow_redirects):
        calls.append((url, timeout, allow_redirects))
        return SimpleNamespace(status_code=200, text="PEM-TEXT")

    monkeypatch.setattr(requests, "get", fake_get)

    assert ui.fetch_public_key(REGION, KID) == "PEM-TEXT"
    assert ui.fetch_public_key(REGION, KID) == "PEM-TEXT"
    assert calls == [
        (f"https://public-keys.auth.elb.{REGION}.amazonaws.com/{KID}", ui.PUBLIC_KEY_TIMEOUT_SEC, False),
    ]

    ui.fetch_public_key(REGION, "other-kid")
    assert len(calls) == 2


@pytest.mark.parametrize("status", [301, 302, 404, 500])
def test_fetch_public_key_rejects_non_200_without_caching(monkeypatch, status):
    """200 以外の応答（リダイレクト・HTTP のエラー）は ValueError を送出し、失敗をキャッシュしないこと。"""
    statuses = [status, 200]

    def fake_get(url, timeout, allow_redirects):
        return SimpleNamespace(status_code=statuses.pop(0), text="PEM-TEXT")

    monkeypatch.setattr(requests, "get", fake_get)

    with pytest.raises(ValueError, match=f"公開鍵を取得できません: HTTP {status}"):
        ui.fetch_public_key(REGION, KID)
    assert ui.fetch_public_key(REGION, KID) == "PEM-TEXT"
    assert statuses == []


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


@pytest.mark.parametrize("expected_signer", [None, ""], ids=["none", "empty"])
def test_verify_requires_expected_signer(private_key, public_pem, expected_signer):
    """expected_signer（ALB の ARN）が空の場合は、正しい JWT でも公開鍵を取得せずに ValueError を送出すること。"""
    fetcher = KeyFetcher(public_pem)

    with pytest.raises(ValueError, match="ALB の ARN（環境変数 ALB_ARN）が設定されていません"):
        _verify(make_token(private_key), public_pem, expected_signer=expected_signer, fetch_key=fetcher)
    assert fetcher.calls == []


@pytest.mark.parametrize(
    "header_signer",
    [SIGNER.replace("test-alb", "other-alb"), None, "", 12345],
    ids=["other_alb", "no_signer", "empty_signer", "not_string"],
)
def test_verify_rejects_other_signer(private_key, public_pem, header_signer):
    """署名者が expected_signer と一致しない（署名者がない場合を含む）JWT は、公開鍵を取得せずに ValueError を送出すること。"""
    fetcher = KeyFetcher(public_pem)
    header = {"alg": "ES256", "kid": KID}
    if header_signer is not None:
        header["signer"] = header_signer

    with pytest.raises(ValueError, match="署名者が想定した ALB ではありません"):
        _verify(make_token(private_key, header=header), public_pem, fetch_key=fetcher)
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
    ("kid", "signer"),
    [
        (None, SIGNER),
        ("", SIGNER),
        ("../other", SIGNER),
        ("key?x=1", SIGNER),
        ("key#frag", SIGNER),
        ("key/../../x", SIGNER),
        ("k" * 129, SIGNER),
        ("キー", SIGNER),
        (KID, "arn:aws:elasticloadbalancing"),
        (KID, SIGNER.replace("arn:", "urn:", 1)),
        (KID, _signer_in("")),
        (KID, _signer_in("evil.example#")),
        (KID, _signer_in("evil.example/x")),
        (KID, _signer_in("ap-northeast-1.evil.example")),
        (KID, _signer_in("AP-NORTHEAST-1")),
    ],
    ids=[
        "no_kid", "empty_kid", "kid_path", "kid_query", "kid_fragment", "kid_traversal", "kid_too_long",
        "kid_non_ascii", "short_arn", "not_arn", "empty_region", "region_host_fragment", "region_host_path",
        "region_other_domain", "region_uppercase",
    ],
)
def test_verify_rejects_invalid_kid_or_region(private_key, public_pem, kid, signer):
    """鍵 ID がない・英数字とハイフン以外を含む・長すぎる場合や、署名者の ARN からリージョンを取り出せない・
    リージョンの形式でない場合は、公開鍵の URL を組み立てる前に ValueError を送出すること。"""
    fetcher = KeyFetcher(public_pem)
    header = {"alg": "ES256", "signer": signer}
    if kid is not None:
        header["kid"] = kid

    with pytest.raises(ValueError, match="鍵 ID または署名者（ALB の ARN）のリージョンがないか、形式が正しくありません"):
        _verify(make_token(private_key, header=header), public_pem, expected_signer=signer, fetch_key=fetcher)
    assert fetcher.calls == []


@pytest.mark.parametrize(
    ("kid", "region"),
    [("a", "us-gov-west-1"), ("k" * 128, "eu-central-2"), ("ABC-123-def", "ap-northeast-3")],
    ids=["shortest_kid_gov_region", "longest_kid", "mixed_case_kid"],
)
def test_verify_accepts_valid_kid_and_region_formats(private_key, public_pem, kid, region):
    """英数字とハイフンだけの鍵 ID（1〜128 文字）と、AWS のリージョンの形式の値は受け付け、その値で公開鍵を取得すること。"""
    fetcher = KeyFetcher(public_pem)
    signer = _signer_in(region)
    token = make_token(private_key, header={"alg": "ES256", "kid": kid, "signer": signer})

    assert _verify(token, public_pem, expected_signer=signer, fetch_key=fetcher)["sub"] == "user-0001"
    assert fetcher.calls == [(region, kid)]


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
    [(NOW - 1, False), (NOW, True), (NOW + 1, True), (str(NOW + 1), True), (None, False)],
    ids=["expired", "just_now", "future", "string", "no_exp"],
)
def test_verify_checks_expiry(private_key, public_pem, exp, ok):
    """有効期限（exp）がない、または現在時刻より前なら ValueError を送出し、現在時刻ちょうど・以降は受け付けること。"""
    claims = {"sub": "user-0001"}
    if exp is not None:
        claims["exp"] = exp
    token = make_token(private_key, claims=claims)
    if ok:
        assert _verify(token, public_pem) == claims
    else:
        with pytest.raises(ValueError, match="有効期限（exp）がないか、過ぎています"):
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
    monkeypatch.setenv("ALB_ARN", SIGNER)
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


@pytest.mark.parametrize("alb_arn", [None, ""], ids=["unset", "empty"])
def test_resolve_returns_none_when_alb_arn_unset(private_key, public_pem, monkeypatch, caplog, alb_arn):
    """ヘッダーがあっても、環境変数 ALB_ARN が未設定・空の場合は、正しい JWT でも公開鍵を取得せずに None を返し、警告に記録すること。"""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    if alb_arn is None:
        monkeypatch.delenv("ALB_ARN", raising=False)
    else:
        monkeypatch.setenv("ALB_ARN", alb_arn)
    fetcher = KeyFetcher(public_pem)

    user_id = ui.resolve_user_id({"x-amzn-oidc-data": make_token(private_key)}, fetch_key=fetcher, now=lambda: NOW)

    assert user_id is None
    assert fetcher.calls == []
    assert "USER_ID_UNVERIFIED | error=署名者を確かめる ALB の ARN（環境変数 ALB_ARN）が設定されていません" in caplog.text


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
    monkeypatch.setenv("ALB_ARN", SIGNER)

    assert ui.resolve_user_id({"x-amzn-oidc-data": "not-a-jwt"}, fetch_key=KeyFetcher(public_pem)) is None
    assert "USER_ID_UNVERIFIED | error=JWT の形式が正しくありません" in caplog.text


def test_resolve_returns_none_when_key_fetch_fails(private_key, monkeypatch, caplog):
    """公開鍵を取得できない場合（通信の失敗など）も、例外にせず None を返し、警告に記録すること。"""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    monkeypatch.setenv("ALB_ARN", SIGNER)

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
    monkeypatch.setenv("ALB_ARN", SIGNER)
    token = make_token(private_key, claims=claims)

    user_id = ui.resolve_user_id({"x-amzn-oidc-data": token}, fetch_key=KeyFetcher(public_pem), now=lambda: NOW)

    assert user_id is None
    assert "USER_ID_UNVERIFIED | error=sub がありません" in caplog.text
