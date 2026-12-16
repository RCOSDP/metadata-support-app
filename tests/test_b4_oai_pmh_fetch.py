"""oai_pmh_wrapper の取得処理（GetRecord・ListRecords）の単体テスト。

requests と time.sleep を差し替え、ネットワークには接続せず、待ち時間も発生させない。
応答の XML はテストの中で作る最小限のもの（架空の値）を使う。
"""
import logging
from types import SimpleNamespace

import pytest
import requests

from metadata_support.wrappers.literature import oai_pmh_wrapper
from metadata_support.wrappers.literature.oai_pmh_wrapper import (
    JPCOAR2_NS,
    JPCOAR_NS,
    NS,
    fetch_jpcoar_record,
    fetch_oai_records_with_status,
)

BASE_URL = "https://oai.example.org/oai"
OAI = NS["oai"]


class FakeResponse:
    """requests.Response の代わり（content と raise_for_status だけを持つ）。"""

    def __init__(self, content: bytes, status_code: int = 200):
        self.content = content
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Server Error")


class FakeRequests:
    """requests モジュールの代わり。get の呼び出しを記録し、用意した応答（または例外）を順に返す。"""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def get(self, url, params=None, timeout=None):
        self.calls.append({"url": url, "params": dict(params), "timeout": timeout})
        resp = self.responses.pop(0)
        if isinstance(resp, Exception):
            raise resp
        return resp


@pytest.fixture(autouse=True)
def sleeps(monkeypatch):
    """time.sleep を差し替え、待たずに引数だけを記録する。"""
    calls: list[float] = []
    monkeypatch.setattr(oai_pmh_wrapper, "time", SimpleNamespace(sleep=calls.append))
    return calls


def install_requests(monkeypatch, *responses) -> FakeRequests:
    fake = FakeRequests(responses)
    monkeypatch.setattr(oai_pmh_wrapper, "requests", fake)
    return fake


def oai_response(body: str) -> FakeResponse:
    xml = f'<?xml version="1.0" encoding="UTF-8"?><OAI-PMH xmlns="{OAI}">{body}</OAI-PMH>'
    return FakeResponse(xml.encode("utf-8"))


def oai_error(code: str, message: str = "エラーの説明") -> FakeResponse:
    return oai_response(f'<error code="{code}">{message}</error>')


def ident(num: int) -> str:
    return f"oai:example.org:{num:08d}"


def dc_record(num: int, *, deleted: bool = False) -> str:
    if deleted:
        return f'<record><header status="deleted"><identifier>{ident(num)}</identifier></header></record>'
    return (
        f"<record><header><identifier>{ident(num)}</identifier></header><metadata>"
        f'<oai_dc:dc xmlns:oai_dc="{NS["oai_dc"]}" xmlns:dc="{NS["dc"]}"><dc:title>架空調査{num}</dc:title></oai_dc:dc>'
        "</metadata></record>"
    )


def jpcoar_record(num: int, ns: dict = JPCOAR_NS) -> str:
    return (
        f"<record><header><identifier>{ident(num)}</identifier></header><metadata>"
        f'<jpcoar:jpcoar xmlns:jpcoar="{ns["jpcoar"]}" xmlns:dc="{ns["dc"]}"><dc:title>架空調査{num}</dc:title></jpcoar:jpcoar>'
        "</metadata></record>"
    )


def list_records(*records: str, token: str | None = None) -> FakeResponse:
    token_xml = "" if token is None else f"<resumptionToken>{token}</resumptionToken>"
    return oai_response(f"<ListRecords>{''.join(records)}{token_xml}</ListRecords>")


def get_record(record: str) -> FakeResponse:
    return oai_response(f"<GetRecord>{record}</GetRecord>")


def warnings_of(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


# ── fetch_jpcoar_record ──────────────────────────────────
@pytest.mark.parametrize(
    "metadata_prefix, ns",
    [("jpcoar_1.0", JPCOAR_NS), ("jpcoar_2.0", JPCOAR2_NS)],
)
def test_fetch_jpcoar_record_returns_parsed_record(monkeypatch, metadata_prefix, ns):
    """指定した metadataPrefix で GetRecord を送り、その版の名前空間で解析したレコードを返すこと。"""
    fake = install_requests(monkeypatch, get_record(jpcoar_record(1, ns)))

    rec = fetch_jpcoar_record(BASE_URL, ident(1), metadata_prefix=metadata_prefix, timeout=10)

    assert rec["id"] == ident(1)
    assert rec["fields"] == {"タイトル": "架空調査1"}
    assert fake.calls == [{
        "url": BASE_URL,
        "params": {"verb": "GetRecord", "metadataPrefix": metadata_prefix, "identifier": ident(1)},
        "timeout": 10,
    }]


def test_fetch_jpcoar_record_defaults_to_jpcoar1(monkeypatch):
    """metadata_prefix を省略すると jpcoar_1.0 で取得し、2.0 の名前空間のレコードは解析しない（None を返す）こと。"""
    fake = install_requests(monkeypatch, get_record(jpcoar_record(1, JPCOAR2_NS)))

    assert fetch_jpcoar_record(BASE_URL, ident(1)) is None
    assert fake.calls[0]["params"]["metadataPrefix"] == "jpcoar_1.0"
    assert fake.calls[0]["timeout"] == 30


@pytest.mark.parametrize(
    "response",
    [
        pytest.param(requests.Timeout("時間切れ"), id="timeout"),
        pytest.param(FakeResponse(b"", status_code=404), id="http_404"),
    ],
)
def test_fetch_jpcoar_record_returns_none_on_request_failure(monkeypatch, caplog, response):
    """通信の失敗や HTTP のエラーの場合は、警告をログに出して None を返すこと。"""
    install_requests(monkeypatch, response)

    assert fetch_jpcoar_record(BASE_URL, ident(1)) is None
    assert any(m.startswith(f"OAI-PMH GetRecord failed for {ident(1)}") for m in warnings_of(caplog))


def test_fetch_jpcoar_record_returns_none_on_invalid_xml(monkeypatch, caplog):
    """応答が XML として読めない場合は、警告をログに出して None を返すこと。"""
    install_requests(monkeypatch, FakeResponse(b"not xml"))

    assert fetch_jpcoar_record(BASE_URL, ident(1)) is None
    assert any(m.startswith(f"Failed to parse jpcoar XML for {ident(1)}") for m in warnings_of(caplog))


ENTITY_EXPANSION_XML = (
    b'<?xml version="1.0"?><!DOCTYPE r [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;&a;">]>'
    b'<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/"><ListRecords>&b;</ListRecords></OAI-PMH>'
)
EXTERNAL_ENTITY_XML = (
    b'<?xml version="1.0"?><!DOCTYPE r [<!ENTITY x SYSTEM "file:///etc/hostname">]>'
    b'<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/"><GetRecord>&x;</GetRecord></OAI-PMH>'
)


@pytest.mark.parametrize("content", [ENTITY_EXPANSION_XML, EXTERNAL_ENTITY_XML], ids=["entity_expansion", "external_entity"])
def test_fetch_jpcoar_record_rejects_xml_with_entity_declarations(monkeypatch, caplog, content):
    """実体の宣言（実体の展開・外部のファイルの参照）を含む XML は、XML として読めない場合と同じく警告を出して None を返すこと。"""
    install_requests(monkeypatch, FakeResponse(content))

    assert fetch_jpcoar_record(BASE_URL, ident(1)) is None
    messages = [m for m in warnings_of(caplog) if m.startswith(f"Failed to parse jpcoar XML for {ident(1)}")]
    assert len(messages) == 1 and "EntitiesForbidden" in messages[0]


def test_fetch_jpcoar_record_returns_none_on_oai_error(monkeypatch, caplog):
    """OAI-PMH のエラーが返った場合は、エラーの内容とコードを警告に出して None を返すこと。"""
    install_requests(monkeypatch, oai_error("cannotDisseminateFormat", "形式に対応していない"))

    assert fetch_jpcoar_record(BASE_URL, ident(1), metadata_prefix="jpcoar_2.0") is None
    assert warnings_of(caplog) == [
        f"OAI-PMH GetRecord error for {ident(1)}: 形式に対応していない (cannotDisseminateFormat)"
    ]


def test_fetch_jpcoar_record_returns_none_without_record(monkeypatch, caplog):
    """応答に GetRecord/record がない場合は、警告を出さずに None を返すこと。"""
    install_requests(monkeypatch, oai_response("<Identify/>"))

    assert fetch_jpcoar_record(BASE_URL, ident(1)) is None
    assert warnings_of(caplog) == []


# ── fetch_oai_records_with_status ────────────────────────
def test_fetch_with_status_follows_resumption_token(monkeypatch, sleeps):
    """resumptionToken が空になるまで続きを取得し、全ページのレコードと「全件取得できた」を返すこと。"""
    fake = install_requests(
        monkeypatch,
        list_records(dc_record(1), dc_record(2), token=" token-page2\n"),
        list_records(dc_record(3), token=""),
    )

    records, complete = fetch_oai_records_with_status(BASE_URL, max_records=None)

    assert complete is True
    assert [r["id"] for r in records] == [ident(1), ident(2), ident(3)]
    assert [r["title"] for r in records] == ["架空調査1", "架空調査2", "架空調査3"]
    # 1 回目は metadataPrefix を、2 回目以降は（前後の空白を除いた）resumptionToken だけを送る
    assert fake.calls == [
        {"url": BASE_URL, "params": {"verb": "ListRecords", "metadataPrefix": "oai_dc"}, "timeout": 60},
        {"url": BASE_URL, "params": {"verb": "ListRecords", "resumptionToken": "token-page2"}, "timeout": 60},
    ]
    # リクエストのたびに 0.5 秒待つ
    assert sleeps == [0.5, 0.5]


@pytest.mark.parametrize(
    "token",
    [pytest.param(None, id="no_token"), pytest.param("", id="empty"), pytest.param("  ", id="blank")],
)
def test_fetch_with_status_ends_without_token(monkeypatch, token):
    """resumptionToken がない、または空の場合は、そのページで取得を終えて「全件取得できた」を返すこと。"""
    fake = install_requests(monkeypatch, list_records(dc_record(1), token=token))

    records, complete = fetch_oai_records_with_status(BASE_URL, metadata_prefix="oai_dc", timeout=5)

    assert complete is True
    assert [r["id"] for r in records] == [ident(1)]
    assert len(fake.calls) == 1
    assert fake.calls[0]["timeout"] == 5


@pytest.mark.parametrize(
    "metadata_prefix, record",
    [
        ("oai_dc", dc_record(1)),
        ("jpcoar_1.0", jpcoar_record(1, JPCOAR_NS)),
        ("jpcoar_2.0", jpcoar_record(1, JPCOAR2_NS)),
    ],
)
def test_fetch_with_status_selects_parser_by_prefix(monkeypatch, metadata_prefix, record):
    """metadataPrefix に応じて oai_dc・JPCOAR 1.0・JPCOAR 2.0 の解析処理を選び、レコードを解析すること。"""
    fake = install_requests(monkeypatch, list_records(record))

    records, complete = fetch_oai_records_with_status(BASE_URL, metadata_prefix=metadata_prefix)

    assert complete is True
    assert [(r["id"], r["fields"]) for r in records] == [(ident(1), {"タイトル": "架空調査1"})]
    assert fake.calls[0]["params"] == {"verb": "ListRecords", "metadataPrefix": metadata_prefix}


@pytest.mark.parametrize(
    "metadata_prefix, record",
    [
        ("oai_dc", jpcoar_record(1, JPCOAR_NS)),
        ("jpcoar_1.0", jpcoar_record(1, JPCOAR2_NS)),
        ("jpcoar_2.0", jpcoar_record(1, JPCOAR_NS)),
    ],
)
def test_fetch_with_status_skips_record_of_other_schema(monkeypatch, metadata_prefix, record):
    """metadataPrefix と異なる形式（名前空間）のレコードは解析できないため、結果に含めないこと。"""
    install_requests(monkeypatch, list_records(record))

    assert fetch_oai_records_with_status(BASE_URL, metadata_prefix=metadata_prefix) == ([], True)


def test_fetch_with_status_skips_deleted_records(monkeypatch):
    """削除済みのレコードは結果に含めず、残りのレコードを返すこと。"""
    install_requests(monkeypatch, list_records(dc_record(1, deleted=True), dc_record(2)))

    records, complete = fetch_oai_records_with_status(BASE_URL)

    assert complete is True
    assert [r["id"] for r in records] == [ident(2)]


def test_fetch_with_status_stops_at_max_records(monkeypatch):
    """max_records に達したらページの途中でも打ち切り、続きがあっても取得せずに「全件取得できた」を返すこと。"""
    fake = install_requests(
        monkeypatch,
        list_records(dc_record(1), dc_record(2), dc_record(3), token="token-page2"),
    )

    records, complete = fetch_oai_records_with_status(BASE_URL, max_records=2)

    assert complete is True
    assert [r["id"] for r in records] == [ident(1), ident(2)]
    assert len(fake.calls) == 1


def test_fetch_with_status_reaches_max_records_across_pages(monkeypatch):
    """複数のページにまたがって max_records に達した場合も、その件数で打ち切ること。"""
    fake = install_requests(
        monkeypatch,
        list_records(dc_record(1), token="token-page2"),
        list_records(dc_record(2), dc_record(3), token="token-page3"),
    )

    records, complete = fetch_oai_records_with_status(BASE_URL, max_records=2)

    assert complete is True
    assert [r["id"] for r in records] == [ident(1), ident(2)]
    assert len(fake.calls) == 2


def test_fetch_with_status_with_zero_max_records(monkeypatch, sleeps):
    """max_records が 0 の場合は、リクエストを送らずに空のリストと「全件取得できた」を返すこと。"""
    fake = install_requests(monkeypatch)

    assert fetch_oai_records_with_status(BASE_URL, max_records=0) == ([], True)
    assert fake.calls == []
    assert sleeps == []


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(requests.ConnectionError("接続できない"), id="connection_error"),
        pytest.param(requests.Timeout("時間切れ"), id="timeout"),
        pytest.param(FakeResponse(b"", status_code=503), id="http_503"),
    ],
)
def test_fetch_with_status_returns_partial_on_request_failure(monkeypatch, caplog, failure):
    """途中のページで通信の失敗・HTTP のエラーが起きた場合は、警告を出し、それまでの分と「全件は取得できていない」を返すこと。"""
    install_requests(monkeypatch, list_records(dc_record(1), token="token-page2"), failure)

    records, complete = fetch_oai_records_with_status(BASE_URL, max_records=None)

    assert complete is False
    assert [r["id"] for r in records] == [ident(1)]
    assert any(m.startswith(f"OAI-PMH request failed for {BASE_URL}") for m in warnings_of(caplog))


def test_fetch_with_status_returns_partial_on_invalid_xml(monkeypatch, caplog):
    """途中のページが XML として読めない場合は、警告を出し、それまでの分と「全件は取得できていない」を返すこと。"""
    install_requests(
        monkeypatch,
        list_records(dc_record(1), token="token-page2"),
        FakeResponse(b"<OAI-PMH><ListRecords>"),
    )

    records, complete = fetch_oai_records_with_status(BASE_URL, max_records=None)

    assert complete is False
    assert [r["id"] for r in records] == [ident(1)]
    assert any(m.startswith(f"Failed to parse OAI-PMH XML from {BASE_URL}") for m in warnings_of(caplog))


@pytest.mark.parametrize("content", [ENTITY_EXPANSION_XML, EXTERNAL_ENTITY_XML], ids=["entity_expansion", "external_entity"])
def test_fetch_with_status_rejects_xml_with_entity_declarations(monkeypatch, caplog, content):
    """途中のページが実体の宣言を含む XML の場合は、XML として読めない場合と同じく警告を出し、
    それまでの分と「全件は取得できていない」を返すこと。"""
    install_requests(monkeypatch, list_records(dc_record(1), token="token-page2"), FakeResponse(content))

    records, complete = fetch_oai_records_with_status(BASE_URL, max_records=None)

    assert complete is False
    assert [r["id"] for r in records] == [ident(1)]
    messages = [m for m in warnings_of(caplog) if m.startswith(f"Failed to parse OAI-PMH XML from {BASE_URL}")]
    assert len(messages) == 1 and "EntitiesForbidden" in messages[0]


def test_fetch_with_status_stops_when_token_repeats(monkeypatch, caplog):
    """取得済みの resumptionToken が再び返された場合は、その時点で止め、警告を出して、それまでの分と
    「全件は取得できていない」を返すこと（同じページを取得し続けない）。"""
    fake = install_requests(
        monkeypatch,
        list_records(dc_record(1), token="token-a"),
        list_records(dc_record(2), token="token-b"),
        list_records(dc_record(3), token=" token-a "),
    )

    records, complete = fetch_oai_records_with_status(BASE_URL, max_records=None)

    assert complete is False
    assert [r["id"] for r in records] == [ident(1), ident(2), ident(3)]
    assert len(fake.calls) == 3
    assert warnings_of(caplog) == [f"OAI_RESUMPTION_TOKEN_REPEATED | url={BASE_URL} | records=3"]


def test_fetch_with_status_stops_when_same_token_is_returned_twice_in_a_row(monkeypatch, caplog):
    """直前と同じ resumptionToken が返された場合も、2 回目の時点で止めること。"""
    fake = install_requests(
        monkeypatch,
        list_records(dc_record(1), token="token-a"),
        list_records(dc_record(1), token="token-a"),
    )

    records, complete = fetch_oai_records_with_status(BASE_URL, max_records=None)

    assert complete is False
    assert len(fake.calls) == 2
    assert [r["id"] for r in records] == [ident(1), ident(1)]
    assert warnings_of(caplog) == [f"OAI_RESUMPTION_TOKEN_REPEATED | url={BASE_URL} | records=2"]


def test_fetch_with_status_no_records_match(monkeypatch, caplog):
    """OAI-PMH のエラー noRecordsMatch は該当なしの正常終了として、警告を出さずに 0 件と「全件取得できた」を返すこと。"""
    install_requests(monkeypatch, oai_error("noRecordsMatch", "該当するレコードがない"))

    assert fetch_oai_records_with_status(BASE_URL) == ([], True)
    assert warnings_of(caplog) == []


def test_fetch_with_status_returns_partial_on_oai_error(monkeypatch, caplog):
    """noRecordsMatch 以外の OAI-PMH のエラーでは、内容とコードを警告に出し、それまでの分と「全件は取得できていない」を返すこと。"""
    install_requests(
        monkeypatch,
        list_records(dc_record(1), token="token-page2"),
        oai_error("badResumptionToken", "トークンが無効"),
    )

    records, complete = fetch_oai_records_with_status(BASE_URL, max_records=None)

    assert complete is False
    assert [r["id"] for r in records] == [ident(1)]
    assert warnings_of(caplog) == [f"OAI-PMH error from {BASE_URL}: トークンが無効 (badResumptionToken)"]


def test_fetch_with_status_without_list_records(monkeypatch, caplog):
    """応答に ListRecords がない場合は、警告を出して空のリストと「全件は取得できていない」を返すこと。"""
    install_requests(monkeypatch, oai_response("<Identify/>"))

    assert fetch_oai_records_with_status(BASE_URL) == ([], False)
    assert warnings_of(caplog) == [f"OAI-PMH response from {BASE_URL} has no ListRecords"]
