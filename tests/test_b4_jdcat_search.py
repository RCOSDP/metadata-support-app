"""jdcat_search（JDCAT の REST API での検索と、ヒットからのレコードの作成）の単体テスト。

httpx の通信は httpx.MockTransport に、OAI-PMH の GetRecord は偽の関数に差し替え、ネットワークには接続しない。
値はすべて架空のもの。
"""
import logging
from types import SimpleNamespace

import httpx
import pytest

from metadata_support.wrappers.literature import jdcat_search
from metadata_support.wrappers.literature.jdcat_search import (
    JDCAT_API_URL,
    extract_hits,
    extract_oai_id,
    hits_to_ddi_records,
    search_jdcat,
    search_jdcat_all_pages,
)
from metadata_support.wrappers.literature.oai_pmh_wrapper import OAI_REPOSITORIES

LOGGER = jdcat_search.logger.name


def ident(num: int) -> str:
    return f"oai:example.org:{num:08d}"


def hit(num: int) -> dict:
    """検索結果の 1 ヒット（OAI 識別子だけを持つ最小限のもの）。"""
    return {"id": num, "metadata": {"_oai": {"id": ident(num)}}}


def page(*nums: int, total=None) -> dict:
    """検索結果の 1 ページ分の JSON。total を指定すると hits.total を付ける。"""
    hits = {"hits": [hit(n) for n in nums]}
    if total is not None:
        hits["total"] = total
    return {"hits": hits}


def messages(caplog, level: int) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == LOGGER and r.levelno == level]


# ── search_jdcat ─────────────────────────────────────────
def install_transport(monkeypatch, handler) -> list[dict]:
    """jdcat_search の httpx.Client を、MockTransport で応答する Client に差し替える。Client に渡した引数の一覧を返す。"""
    client_kwargs: list[dict] = []

    def client_factory(**kwargs):
        client_kwargs.append(kwargs)
        return httpx.Client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(jdcat_search, "httpx", SimpleNamespace(Client=client_factory))
    return client_kwargs


def test_search_jdcat_sends_query_and_returns_json(monkeypatch):
    """検索 API に検索語・ページ・件数・並び順・検索種別を付けて JSON を要求し、応答の JSON をそのまま返すこと。"""
    requests_seen: list[httpx.Request] = []
    body = page(1, 2, total=2)

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append(request)
        return httpx.Response(200, json=body)

    client_kwargs = install_transport(monkeypatch, handler)

    result = search_jdcat("架空生活調査", page=3, size=5, sort="-createdate", search_type=1, timeout=12.5)

    assert result == body
    assert client_kwargs == [{"timeout": 12.5}]
    assert len(requests_seen) == 1
    req = requests_seen[0]
    assert req.method == "GET"
    assert str(req.url).split("?", 1)[0] == JDCAT_API_URL
    assert dict(req.url.params) == {
        "page": "3",
        "size": "5",
        "sort": "-createdate",
        "search_type": "1",
        "q": "架空生活調査",
    }
    assert req.headers["Accept"] == "application/json"


def test_search_jdcat_uses_default_parameters(monkeypatch):
    """引数を省略すると、1 ページ目・20 件・並び順 wtl・検索種別 0・タイムアウト 30 秒で検索すること。"""
    requests_seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append(request)
        return httpx.Response(200, json={"hits": {"hits": []}})

    client_kwargs = install_transport(monkeypatch, handler)

    search_jdcat("架空調査")

    assert client_kwargs == [{"timeout": 30.0}]
    assert dict(requests_seen[0].url.params) == {
        "page": "1", "size": "20", "sort": "wtl", "search_type": "0", "q": "架空調査",
    }


def test_search_jdcat_raises_on_http_error(monkeypatch):
    """API が HTTP のエラーを返した場合は、httpx.HTTPStatusError を送出すること。"""
    install_transport(monkeypatch, lambda request: httpx.Response(500, text="error"))

    with pytest.raises(httpx.HTTPStatusError):
        search_jdcat("架空調査")


# ── search_jdcat_all_pages ───────────────────────────────
class FakeSearch:
    """search_jdcat の代わり。ページ番号に応じて用意した応答（または例外）を返し、呼び出しを記録する。"""

    def __init__(self, *pages):
        self.pages = list(pages)
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        result = self.pages[kwargs["page"] - 1]
        if isinstance(result, Exception):
            raise result
        return result


def install_search(monkeypatch, *pages) -> FakeSearch:
    fake = FakeSearch(*pages)
    monkeypatch.setattr(jdcat_search, "search_jdcat", fake)
    return fake


def test_search_all_pages_stops_at_short_page(monkeypatch, caplog):
    """ヒット数が size 未満のページを末尾とみなして終了し、全ページのヒットを順に返して完了のログを出すこと。"""
    caplog.set_level(logging.INFO, logger=LOGGER)
    fake = install_search(monkeypatch, page(1, 2), page(3))

    hits = search_jdcat_all_pages("架空調査", size=2, sort="wtl", search_type=0, timeout=7.0)

    assert hits == [hit(1), hit(2), hit(3)]
    assert fake.calls == [
        {"query": "架空調査", "page": 1, "size": 2, "sort": "wtl", "search_type": 0, "timeout": 7.0},
        {"query": "架空調査", "page": 2, "size": 2, "sort": "wtl", "search_type": 0, "timeout": 7.0},
    ]
    assert messages(caplog, logging.INFO) == [
        "JDCAT_KEYWORD_SEARCH | query=架空調査 | size=2",
        "JDCAT_KEYWORD_SEARCH_DONE | query=架空調査 | pages=2 | hits=3",
    ]


@pytest.mark.parametrize(
    "total",
    [pytest.param(2, id="int"), pytest.param({"value": 2, "relation": "eq"}, id="dict")],
)
def test_search_all_pages_stops_at_total(monkeypatch, total):
    """hits.total（数値、または value を持つ辞書）に達したら、ページが満杯でも次のページを取得しないこと。"""
    fake = install_search(monkeypatch, page(1, 2, total=total), page(3, 4))

    assert search_jdcat_all_pages("架空調査", size=2) == [hit(1), hit(2)]
    assert len(fake.calls) == 1


def test_search_all_pages_continues_until_empty_page(monkeypatch):
    """total に達しておらずページが満杯なら次のページを取得し、ヒットのないページで終了すること。"""
    fake = install_search(monkeypatch, page(1, 2, total=10), page(3, 4, total={"value": 10}), page())

    assert search_jdcat_all_pages("架空調査", size=2) == [hit(1), hit(2), hit(3), hit(4)]
    assert [c["page"] for c in fake.calls] == [1, 2, 3]


def test_search_all_pages_returns_empty_when_no_hits(monkeypatch, caplog):
    """1 ページ目にヒットがない場合は、空のリストを返すこと。"""
    caplog.set_level(logging.INFO, logger=LOGGER)
    install_search(monkeypatch, {"hits": {"total": 0, "hits": []}})

    assert search_jdcat_all_pages("架空調査") == []
    assert "JDCAT_KEYWORD_SEARCH_DONE | query=架空調査 | pages=1 | hits=0" in messages(caplog, logging.INFO)


def test_search_all_pages_stops_at_max_pages(monkeypatch):
    """すべてのページが満杯でも、max_pages のページ数で取得を打ち切ること。"""
    fake = install_search(monkeypatch, page(1), page(2), page(3))

    assert search_jdcat_all_pages("架空調査", size=1, max_pages=2) == [hit(1), hit(2)]
    assert [c["page"] for c in fake.calls] == [1, 2]


def test_search_all_pages_logs_page_count_at_max_pages(monkeypatch, caplog):
    """max_pages で打ち切った場合も、完了のログの pages に実際に取得したページ数を出すこと。"""
    caplog.set_level(logging.INFO, logger=LOGGER)
    install_search(monkeypatch, page(1), page(2), page(3))

    search_jdcat_all_pages("架空調査", size=1, max_pages=2)

    assert "JDCAT_KEYWORD_SEARCH_DONE | query=架空調査 | pages=2 | hits=2" in messages(caplog, logging.INFO)


def test_search_all_pages_returns_collected_hits_on_error(monkeypatch, caplog):
    """途中のページで例外が起きた場合は、エラーのログを出し、それまでに集めたヒットを返すこと。"""
    caplog.set_level(logging.INFO, logger=LOGGER)
    install_search(monkeypatch, page(1, 2), httpx.ConnectError("接続できない"))

    hits = search_jdcat_all_pages("架空調査", size=2)

    assert hits == [hit(1), hit(2)]
    assert messages(caplog, logging.ERROR) == [
        "JDCAT_KEYWORD_SEARCH_ERROR | query=架空調査 | error=接続できない | collected=2"
    ]
    assert not any(m.startswith("JDCAT_KEYWORD_SEARCH_DONE") for m in messages(caplog, logging.INFO))


def test_search_all_pages_truncates_query_in_logs(monkeypatch, caplog):
    """ログの検索語は、開始のログでは 100 文字、完了のログでは 80 文字までに切り詰めること。"""
    caplog.set_level(logging.INFO, logger=LOGGER)
    install_search(monkeypatch, page())
    query = "架" * 120

    search_jdcat_all_pages(query)

    assert messages(caplog, logging.INFO) == [
        f"JDCAT_KEYWORD_SEARCH | query={'架' * 100} | size=20",
        f"JDCAT_KEYWORD_SEARCH_DONE | query={'架' * 80} | pages=1 | hits=0",
    ]


# ── extract_oai_id ───────────────────────────────────────
def test_extract_oai_id_returns_identifier():
    """ヒットの metadata._oai.id にある OAI 識別子を返すこと。"""
    assert extract_oai_id(hit(1)) == ident(1)


@pytest.mark.parametrize(
    "h",
    [
        pytest.param({}, id="no_metadata"),
        pytest.param({"metadata": {}}, id="no_oai"),
        pytest.param({"metadata": {"_oai": {}}}, id="no_id"),
        pytest.param({"metadata": {"_oai": ident(1)}}, id="oai_not_dict"),
        pytest.param({"metadata": {"_oai": None}}, id="oai_none"),
    ],
)
def test_extract_oai_id_returns_empty_string(h):
    """metadata・_oai・id がない場合や、_oai が辞書でない場合は空文字列を返すこと。"""
    assert extract_oai_id(h) == ""


# ── extract_hits ─────────────────────────────────────────
def test_extract_hits_returns_hit_list():
    """応答の hits.hits の配列を返すこと。"""
    assert extract_hits(page(1, 2, total=2)) == [hit(1), hit(2)]


@pytest.mark.parametrize(
    "data",
    [
        pytest.param({}, id="no_hits"),
        pytest.param({"hits": {}}, id="no_inner_hits"),
        pytest.param({"hits": {"hits": None}}, id="inner_hits_none"),
        pytest.param({"hits": {"hits": []}}, id="inner_hits_empty"),
    ],
)
def test_extract_hits_returns_empty_list(data):
    """hits・hits.hits がない場合や、値が None の場合は空のリストを返すこと。"""
    assert extract_hits(data) == []


# ── hits_to_ddi_records ──────────────────────────────────
class FakeFetch:
    """fetch_jpcoar_record の代わり。識別子ごとに用意したレコード（なければ None）を返し、呼び出しを記録する。"""

    def __init__(self, records: dict):
        self.records = records
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.records.get(kwargs["identifier"])


def install_fetch(monkeypatch, records: dict) -> FakeFetch:
    fake = FakeFetch(records)
    monkeypatch.setattr(jdcat_search, "fetch_jpcoar_record", fake)
    return fake


def jpcoar_rec(num: int, fields: dict | None) -> dict:
    title = (fields or {}).get("タイトル", "")
    return {"id": ident(num), "title": title, "text": f"タイトル: {title}", "fields": fields}


def test_hits_to_ddi_records_builds_records(monkeypatch, caplog):
    """各ヒットの OAI 識別子で JDCAT から jpcoar_1.0 のレコードを取得し、取得元・検索語を付けたレコードにすること。"""
    caplog.set_level(logging.INFO, logger=LOGGER)
    fake = install_fetch(monkeypatch, {
        ident(1): jpcoar_rec(1, {"タイトル": "架空調査1", "作成者": "架空研究会"}),
        ident(2): jpcoar_rec(2, {"タイトル": "架空調査2"}),
    })

    records = hits_to_ddi_records([hit(1), hit(2)], source_survey="架空調査")

    assert records == [
        {
            "id": ident(1),
            "fields": {"タイトル": "架空調査1", "作成者": "架空研究会"},
            "source_repository": "JDCAT",
            "source_survey": "架空調査",
            "title": "架空調査1",
        },
        {
            "id": ident(2),
            "fields": {"タイトル": "架空調査2"},
            "source_repository": "JDCAT",
            "source_survey": "架空調査",
            "title": "架空調査2",
        },
    ]
    assert fake.calls == [
        {"base_url": OAI_REPOSITORIES["JDCAT"]["url"], "identifier": ident(n), "metadata_prefix": "jpcoar_1.0"}
        for n in (1, 2)
    ]
    assert messages(caplog, logging.INFO) == [
        "JDCAT_JPCOAR_BUILD | survey=架空調査 | records=2 | prefix=jpcoar_1.0"
    ]


def test_hits_to_ddi_records_skips_missing_and_duplicate_ids(monkeypatch):
    """OAI 識別子のないヒットは飛ばし、同じ識別子のヒットは 1 回だけ取得すること。"""
    fake = install_fetch(monkeypatch, {ident(1): jpcoar_rec(1, {"タイトル": "架空調査1"})})

    records = hits_to_ddi_records([{"metadata": {}}, hit(1), hit(1)])

    assert [r["id"] for r in records] == [ident(1)]
    assert [c["identifier"] for c in fake.calls] == [ident(1)]


def test_hits_to_ddi_records_skips_failed_fetch(monkeypatch, caplog):
    """レコードを取得できなかったヒットは、警告のログを出して飛ばし、残りのヒットの処理を続けること。"""
    install_fetch(monkeypatch, {ident(2): jpcoar_rec(2, {"タイトル": "架空調査2"})})

    records = hits_to_ddi_records([hit(1), hit(2)])

    assert [r["id"] for r in records] == [ident(2)]
    assert messages(caplog, logging.WARNING) == [f"JDCAT_JPCOAR_FETCH_FAILED | identifier={ident(1)}"]


def test_hits_to_ddi_records_drops_empty_fields(monkeypatch):
    """取得したレコードの項目のうち、値が空のものは fields から除くこと。"""
    install_fetch(monkeypatch, {
        ident(1): jpcoar_rec(1, {"タイトル": "架空調査1", "概要": "", "作成者": "架空研究会", "URI": None}),
    })

    records = hits_to_ddi_records([hit(1)])

    assert records[0]["fields"] == {"タイトル": "架空調査1", "作成者": "架空研究会"}


def test_hits_to_ddi_records_uses_record_title_without_title_field(monkeypatch):
    """fields にタイトルがない（fields が None の場合を含む）ときは、レコードの title をタイトルにすること。"""
    install_fetch(monkeypatch, {
        ident(1): {"id": ident(1), "title": "架空調査1", "fields": None},
        ident(2): {"id": ident(2), "title": "架空調査2", "fields": {"タイトル": "", "作成者": "架空研究会"}},
    })

    records = hits_to_ddi_records([hit(1), hit(2)])

    assert [(r["title"], r["fields"]) for r in records] == [
        ("架空調査1", {}),
        ("架空調査2", {"作成者": "架空研究会"}),
    ]


def test_hits_to_ddi_records_skips_record_without_title(monkeypatch):
    """fields にもレコードにもタイトルがない場合は、そのレコードを結果に含めないこと。"""
    install_fetch(monkeypatch, {
        ident(1): {"id": ident(1), "title": "", "fields": {"作成者": "架空研究会"}},
        ident(2): {"id": ident(2), "fields": {}},
    })

    assert hits_to_ddi_records([hit(1), hit(2)]) == []


def test_hits_to_ddi_records_with_no_hits(monkeypatch, caplog):
    """ヒットがない場合は取得せずに空のリストを返し、検索語なしで件数 0 のログを出すこと。"""
    caplog.set_level(logging.INFO, logger=LOGGER)
    fake = install_fetch(monkeypatch, {})

    assert hits_to_ddi_records([]) == []
    assert fake.calls == []
    assert messages(caplog, logging.INFO) == ["JDCAT_JPCOAR_BUILD | survey= | records=0 | prefix=jpcoar_1.0"]


def test_hits_to_ddi_records_truncates_survey_in_log(monkeypatch, caplog):
    """ログの検索語は 80 文字までに切り詰め、レコードの source_survey には切り詰めずに入れること。"""
    caplog.set_level(logging.INFO, logger=LOGGER)
    install_fetch(monkeypatch, {ident(1): jpcoar_rec(1, {"タイトル": "架空調査1"})})
    survey = "架" * 100

    records = hits_to_ddi_records([hit(1)], source_survey=survey)

    assert records[0]["source_survey"] == survey
    assert messages(caplog, logging.INFO) == [
        f"JDCAT_JPCOAR_BUILD | survey={'架' * 80} | records=1 | prefix=jpcoar_1.0"
    ]
