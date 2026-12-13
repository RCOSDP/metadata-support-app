"""事前取得したレコードの保存と BM25 検索（app/custom/bm25_preload.py）の単体テスト。

レコードはテストの中で作る架空の調査名を使い、保存先は tmp_path にする。
"""
import json
import logging

import pytest

from metadata_support.app.custom.bm25_preload import BM25PreloadStore, tokenize_for_bm25

LOGGER = "metadata_support.app.custom.bm25_preload"


# --- tokenize_for_bm25 ---------------------------------------------------------------


@pytest.mark.parametrize("text", ["", None])
def test_tokenize_empty_text(text):
    """空文字・None は、空のトークン列にすること。"""
    assert tokenize_for_bm25(text) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("社会意識調査", ["社会", "会意", "意識", "識調", "調査"]),
        ("ひらがな", ["ひら", "らが", "がな"]),
        ("パネルデータ", ["パネ", "ネル", "ルデ", "デー", "ータ"]),
        ("JGSS-2020 Survey", ["jgss", "2020", "survey"]),
        ("家", ["家"]),
        ("の", ["の"]),
    ],
    ids=["kanji", "hiragana", "katakana", "ascii", "single_kanji", "single_kana"],
)
def test_tokenize_by_script(text, expected):
    """漢字・ひらがな・カタカナの連続は 2 文字ずつ（1 文字だけならそのまま）、英数字は小文字にして語のまま分けること。"""
    assert tokenize_for_bm25(text) == expected


def test_tokenize_mixed_text_drops_punctuation():
    """文字の種類の境目で区切り、句読点・記号・全角英字は捨てること。"""
    assert tokenize_for_bm25("第3回 全国調査、2020年！ＡＢＣ") == ["第", "3", "回", "全国", "国調", "調査", "2020", "年"]
    assert tokenize_for_bm25("、。！？") == []


# --- 保存と読み込み ---------------------------------------------------------------------


def test_new_store_is_empty(tmp_path):
    """作成直後のストアは、レコードも索引も持たないこと。"""
    store = BM25PreloadStore(path=str(tmp_path))
    assert store.path == str(tmp_path)
    assert len(store) == 0
    assert store.search("社会") == []


def test_save_repo_writes_json_per_repository(tmp_path, caplog):
    """リポジトリごとに records_{リポジトリ名}.json を（フォルダも作って）保存し、件数を記録すること。"""
    caplog.set_level(logging.INFO, logger=LOGGER)
    store = BM25PreloadStore(path=str(tmp_path / "preloaded"))
    records = [{"id": "RUDA:1", "title": "架空の意識調査"}]

    store.save_repo("RUDA", records)

    path = tmp_path / "preloaded" / "records_RUDA.json"
    assert json.loads(path.read_text(encoding="utf-8")) == records
    assert "架空の意識調査" in path.read_text(encoding="utf-8")  # 日本語はエスケープしない
    assert store.has_repo_data("RUDA") is True
    assert store.has_repo_data("CSRDA") is False
    assert "BM25_PRELOAD_SAVE | repo=RUDA | records=1" in caplog.text
    # 保存しただけではメモリ上のレコードには加えない
    assert len(store) == 0


def test_load_repo_adds_saved_records(tmp_path, caplog):
    """保存済みのリポジトリを読み込むと、レコードを追加して件数を返し、件数を記録すること。"""
    caplog.set_level(logging.INFO, logger=LOGGER)
    writer = BM25PreloadStore(path=str(tmp_path))
    writer.save_repo("JGSSDDS", [{"id": "J:1"}, {"id": "J:2"}])
    writer.save_repo("RUDA", [{"id": "R:1"}])
    store = BM25PreloadStore(path=str(tmp_path))

    assert store.load_repo("JGSSDDS") == 2
    assert store.load_repo("RUDA") == 1

    assert [r["id"] for r in store.records] == ["J:1", "J:2", "R:1"]
    assert len(store) == 3
    assert "BM25_PRELOAD_LOAD | repo=JGSSDDS | records=2" in caplog.text


def test_load_repo_returns_zero_without_file(tmp_path):
    """保存されていないリポジトリを読み込もうとした場合は、何も追加せず 0 を返すこと。"""
    store = BM25PreloadStore(path=str(tmp_path))
    assert store.load_repo("CSRDA") == 0
    assert store.records == []


# --- 取得の結果の保存と、前回の分の削除 -----------------------------------------------------


def test_save_status_then_load_status(tmp_path):
    """取得の結果を status_{リポジトリ名}.json に（フォルダも作って）保存し、読み込めること。"""
    store = BM25PreloadStore(path=str(tmp_path / "preloaded"))
    status = {"repo": "RUDA", "status": "incomplete", "records": 3, "attempts": 3}

    store.save_status("RUDA", status)

    assert json.loads((tmp_path / "preloaded" / "status_RUDA.json").read_text(encoding="utf-8")) == status
    assert store.load_status("RUDA") == status
    # 取得の結果だけでは、レコードを保存したことにはならない
    assert store.has_repo_data("RUDA") is False


def test_load_status_returns_none_without_file(tmp_path):
    """取得の結果のファイルがなければ None を返すこと。"""
    assert BM25PreloadStore(path=str(tmp_path)).load_status("CSRDA") is None


def test_load_status_returns_none_for_broken_json(tmp_path, caplog):
    """取得の結果のファイルが JSON として読めなければ、None を返して警告を記録すること。"""
    caplog.set_level(logging.WARNING, logger=LOGGER)
    (tmp_path / "status_JGSSDDS.json").write_text("{壊れたJSON", encoding="utf-8")

    assert BM25PreloadStore(path=str(tmp_path)).load_status("JGSSDDS") is None
    assert "BM25_PRELOAD_STATUS_UNREADABLE | repo=JGSSDDS" in caplog.text


def test_clear_repo_removes_records_and_status(tmp_path):
    """指定したリポジトリのレコードと取得の結果を削除し、ほかのリポジトリの分は残すこと。"""
    store = BM25PreloadStore(path=str(tmp_path))
    for repo in ("RUDA", "CSRDA"):
        store.save_repo(repo, [{"id": f"{repo}:1"}])
        store.save_status(repo, {"repo": repo, "status": "complete", "records": 1, "attempts": 1})

    store.clear_repo("RUDA")

    assert sorted(p.name for p in tmp_path.iterdir()) == ["records_CSRDA.json", "status_CSRDA.json"]


@pytest.mark.parametrize("existing", [[], ["records"], ["status"]])
def test_clear_repo_without_files(tmp_path, existing):
    """削除するファイルの一部・全部がなくても、エラーにならないこと。"""
    store = BM25PreloadStore(path=str(tmp_path / "preloaded"))
    if "records" in existing:
        store.save_repo("RUDA", [{"id": "RUDA:1"}])
    if "status" in existing:
        store.save_status("RUDA", {"repo": "RUDA", "status": "failed", "records": 0, "attempts": 3})

    store.clear_repo("RUDA")

    assert store.has_repo_data("RUDA") is False
    assert store.load_status("RUDA") is None


# --- 索引と検索 -------------------------------------------------------------------------

RECORDS = [
    {"id": "A", "title": "社会意識調査", "source_repository": "JGSSDDS"},
    {"id": "B", "title": "家族構成調査", "text": "家族構成の全国調査 family survey", "source_repository": "RUDA"},
    {"id": "C", "title": "労働実態調査", "source_repository": "CSRDA"},
    {"id": "D", "title": "意識と価値観", "text": "", "source_repository": "RUDA"},
    {"id": "E", "title": "選挙調査", "source_repository": "CSRDA"},
    {"id": "F", "title": "教育調査", "source_repository": "JGSSDDS"},
]


@pytest.fixture
def store(tmp_path):
    s = BM25PreloadStore(path=str(tmp_path))
    s.records.extend(dict(r) for r in RECORDS)
    s.build_index()
    return s


def test_search_ranks_by_bm25_score(store):
    """検索語のトークンを多く含むレコードほど上位にし、(レコード, スコア) をスコアの降順で返すこと。"""
    results = store.search("社会意識", limit=3)

    assert [r["id"] for r, _ in results[:2]] == ["A", "D"]
    scores = [s for _, s in results]
    assert all(isinstance(s, float) for s in scores)
    assert scores == sorted(scores, reverse=True)
    assert scores[0] > scores[1] > 0
    assert len(results) == 3


def test_search_uses_text_before_title(store):
    """レコードに本文（text）があれば本文で、なければ（空文字を含む）タイトルで索引を作ること。"""
    # 「全国」「survey」は B の本文にだけある
    assert store.search("全国", limit=1)[0][0]["id"] == "B"
    assert store.search("Survey", limit=1)[0][0]["id"] == "B"
    # D は本文が空のため、タイトル（意識と価値観）で検索できる
    assert store.search("価値観", limit=1)[0][0]["id"] == "D"


def test_search_filters_by_repository(store):
    """repos を指定すると、そのリポジトリのレコードだけを返すこと。"""
    results = store.search("社会意識", repos=["RUDA"])

    assert [r["id"] for r, _ in results] == ["D", "B"]
    assert {r["source_repository"] for r, _ in results} == {"RUDA"}


def test_search_with_empty_repo_list_does_not_filter(store):
    """repos が空のリストなら、絞り込まずに全リポジトリから返すこと。"""
    results = store.search("社会意識", repos=[], limit=10)
    assert len(results) == len(RECORDS)


@pytest.mark.parametrize("limit", [0, 1, 100])
def test_search_respects_limit(store, limit):
    """返す件数は limit 件まで（レコードが少なければその件数）にすること。"""
    assert len(store.search("社会意識", limit=limit)) == min(limit, len(RECORDS))


def test_search_default_limit_is_five(store):
    """limit を指定しなければ、最大 5 件を返すこと。"""
    assert len(store.search("社会意識")) == 5


@pytest.mark.parametrize("query", ["", "、。！？"])
def test_search_returns_empty_for_query_without_tokens(store, query):
    """検索語からトークンを作れない（空・記号だけ）場合は、空のリストを返すこと。"""
    assert store.search(query) == []


def test_search_before_build_index_returns_empty(tmp_path):
    """索引を作る前は、レコードがあっても空のリストを返すこと。"""
    s = BM25PreloadStore(path=str(tmp_path))
    s.records.extend(dict(r) for r in RECORDS)
    assert s.search("社会意識") == []


def test_build_index_without_records_clears_index(store):
    """レコードがない状態で索引を作ると、索引を消して、検索は空のリストを返すこと。"""
    store.records = []
    store.build_index()
    assert store._bm25 is None
    assert store.search("社会意識") == []


def test_search_returns_empty_when_records_cleared_after_index(store):
    """索引を作ったあとにレコードが空になった場合も、空のリストを返すこと。"""
    store.records = []
    assert store.search("社会意識") == []
