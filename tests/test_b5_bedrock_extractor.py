"""extract/bedrock_extractor.py（Bedrock の呼び出し、トークン数の集計と料金の計算）の単体テスト。

litellm.completion と time.sleep は差し替え、AWS には接続しない。
"""
import logging
import threading
from types import SimpleNamespace

import litellm
import pytest

from metadata_support.extract import bedrock_extractor as be
from metadata_support.extract.bedrock_extractor import (
    MODEL_PRICING,
    BedrockExtractor,
    TokenUsageTracker,
    _BedrockModel,
    _BedrockResponse,
    _compute_cost,
    calculate_cost,
    calculate_cost_by_purpose,
    get_last_call_usage,
    purpose_scope,
)

HAIKU = "bedrock/jp.anthropic.claude-haiku-5-5"
SONNET = "bedrock/jp.anthropic.claude-sonnet-5-5"
UNKNOWN_MODEL = "bedrock/unknown-model"


def _response(content="応答", usage=None):
    return SimpleNamespace(usage=usage, choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def _usage(prompt=0, completion=0, cache_write=None, cache_read=None):
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        cache_creation_input_tokens=cache_write,
        cache_read_input_tokens=cache_read,
    )


class _FakeCompletion:
    """litellm.completion の代わり。呼び出しの引数を記録し、用意した応答（または例外）を順に返す。"""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _rate_limit_error():
    return litellm.RateLimitError("rate limited", llm_provider="bedrock", model=HAIKU)


@pytest.fixture
def sleeps(monkeypatch):
    """time.sleep を差し替え、待ち時間（秒）を記録する。"""
    recorded: list[float] = []
    monkeypatch.setattr(be, "time", SimpleNamespace(sleep=recorded.append))
    return recorded


@pytest.fixture(autouse=True)
def _restore_thread_state():
    """スレッドローカルの状態（用途・直近の使用量）をテストの前の状態に戻す。"""
    saved = dict(be._thread_state.__dict__)
    yield
    be._thread_state.__dict__.clear()
    be._thread_state.__dict__.update(saved)


def _run_in_new_thread(func):
    """スレッドローカルの状態を持たない新しいスレッドで func を実行し、戻り値を返す。"""
    result = {}
    t = threading.Thread(target=lambda: result.setdefault("value", func()))
    t.start()
    t.join()
    return result["value"]


# ── TokenUsageTracker ──
def test_tracker_accumulates_per_model_and_purpose():
    """同じ (モデル, 用途) の使用量は加算し、呼び出し回数を数えること。異なる組は別に集計すること。"""
    tracker = TokenUsageTracker()
    tracker.record(HAIKU, "annotate", 100, 20, cache_write_tokens=50, cache_read_tokens=10)
    tracker.record(HAIKU, "annotate", 30, 5)
    tracker.record(SONNET, "vocab_convert", 7, 3)
    assert tracker.snapshot() == {
        (HAIKU, "annotate"): {"input": 130, "output": 25, "cache_write": 50, "cache_read": 10, "calls": 2},
        (SONNET, "vocab_convert"): {"input": 7, "output": 3, "cache_write": 0, "cache_read": 0, "calls": 1},
    }


def test_tracker_snapshot_is_a_copy():
    """snapshot の戻り値を変更しても、集計には影響しないこと。"""
    tracker = TokenUsageTracker()
    tracker.record(HAIKU, "annotate", 1, 1)
    snap = tracker.snapshot()
    snap[(HAIKU, "annotate")]["input"] = 999
    snap[("x", "y")] = {}
    assert tracker.snapshot() == {
        (HAIKU, "annotate"): {"input": 1, "output": 1, "cache_write": 0, "cache_read": 0, "calls": 1},
    }


def test_tracker_empty_snapshot():
    """記録がない場合は、空の辞書を返すこと。"""
    assert TokenUsageTracker().snapshot() == {}


def test_tracker_is_thread_safe():
    """複数のスレッドから同時に記録しても、取りこぼしなく加算されること。"""
    tracker = TokenUsageTracker()

    def work():
        for _ in range(500):
            tracker.record(HAIKU, "field_extract", 1, 2)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    usage = tracker.snapshot()[(HAIKU, "field_extract")]
    assert usage["calls"] == 4000
    assert usage["input"] == 4000
    assert usage["output"] == 8000


# ── _compute_cost ──
def test_compute_cost_known_model():
    """料金表の単価（100 万トークンあたり）で、入力側（キャッシュの書き込み・読み込みを含む）と出力の料金を計算すること。"""
    p = MODEL_PRICING[HAIKU]
    input_cost, output_cost = _compute_cost(HAIKU, 1_000_000, 2_000_000, 3_000_000, 4_000_000)
    assert input_cost == pytest.approx(p["input"] + 3 * p["cache_write"] + 4 * p["cache_read"])
    assert output_cost == pytest.approx(2 * p["output"])


def test_compute_cost_unknown_model_is_zero():
    """料金表にないモデルの料金は 0 とすること。"""
    assert _compute_cost(UNKNOWN_MODEL, 1000, 1000, 1000, 1000) == (0.0, 0.0)


def _configured_model_ids() -> set[str]:
    from metadata_support.app.custom import config

    return {m["model_id"] for m in config.MODELS.values()} | {
        config.CHUNK_MODEL["model_id"], config.VOCAB_MODEL["model_id"],
    }


def test_pricing_covers_all_configured_models():
    """画面で選べるモデルと固定のモデル（CHUNK_MODEL・VOCAB_MODEL）は、すべて料金表に単価があること。"""
    model_ids = _configured_model_ids()
    assert model_ids == {HAIKU, SONNET}
    assert model_ids <= set(MODEL_PRICING)


def test_configured_models_use_domestic_inference_profiles():
    """設定したモデルは、すべて国内（jp.）の推論プロファイルを使うこと。"""
    assert all(model_id.startswith("bedrock/jp.") for model_id in _configured_model_ids())


# ── calculate_cost / calculate_cost_by_purpose ──
def _sample_usage():
    tracker = TokenUsageTracker()
    tracker.record(HAIKU, "annotate", 1_000_000, 100_000, cache_write_tokens=200_000, cache_read_tokens=500_000)
    tracker.record(HAIKU, "field_extract", 2_000_000, 0)
    tracker.record(SONNET, "field_extract", 100_000, 10_000)
    return tracker.snapshot()


def test_calculate_cost_by_model():
    """モデル別に使用量と料金を合計し、用途別の内訳（by_purpose）を付けること。合計は全モデルの料金の和になること。"""
    total, breakdown = calculate_cost(_sample_usage())
    h, s = MODEL_PRICING[HAIKU], MODEL_PRICING[SONNET]
    annotate_in = (1_000_000 * h["input"] + 200_000 * h["cache_write"] + 500_000 * h["cache_read"]) / 1e6
    annotate_out = 100_000 * h["output"] / 1e6
    extract_in = 2_000_000 * h["input"] / 1e6
    sonnet_in = 100_000 * s["input"] / 1e6
    sonnet_out = 10_000 * s["output"] / 1e6

    assert set(breakdown) == {HAIKU, SONNET}
    haiku = breakdown[HAIKU]
    assert haiku["input_tokens"] == 3_000_000
    assert haiku["output_tokens"] == 100_000
    assert haiku["cache_write_tokens"] == 200_000
    assert haiku["cache_read_tokens"] == 500_000
    assert haiku["calls"] == 2
    assert haiku["input_cost_usd"] == pytest.approx(annotate_in + extract_in)
    assert haiku["output_cost_usd"] == pytest.approx(annotate_out)
    assert haiku["total_cost_usd"] == pytest.approx(annotate_in + extract_in + annotate_out)
    assert set(haiku["by_purpose"]) == {"annotate", "field_extract"}
    assert haiku["by_purpose"]["annotate"]["total_cost_usd"] == pytest.approx(annotate_in + annotate_out)
    assert haiku["by_purpose"]["field_extract"]["calls"] == 1
    assert breakdown[SONNET]["total_cost_usd"] == pytest.approx(sonnet_in + sonnet_out)
    assert total == pytest.approx(annotate_in + annotate_out + extract_in + sonnet_in + sonnet_out)


def test_calculate_cost_by_purpose():
    """用途別に使用量と料金を合計し、モデル別の内訳（by_model）を付けること。合計はモデル別の計算と一致すること。"""
    usage = _sample_usage()
    total, breakdown = calculate_cost_by_purpose(usage)
    assert set(breakdown) == {"annotate", "field_extract"}
    extract = breakdown["field_extract"]
    assert extract["calls"] == 2
    assert extract["input_tokens"] == 2_100_000
    assert set(extract["by_model"]) == {HAIKU, SONNET}
    assert extract["total_cost_usd"] == pytest.approx(
        extract["by_model"][HAIKU]["total_cost_usd"] + extract["by_model"][SONNET]["total_cost_usd"]
    )
    assert total == pytest.approx(calculate_cost(usage)[0])


@pytest.mark.parametrize("func", [calculate_cost, calculate_cost_by_purpose])
def test_calculate_cost_empty(func):
    """使用量がない場合は、合計 0 と空の内訳を返すこと。"""
    assert func({}) == (0.0, {})


@pytest.mark.parametrize("func", [calculate_cost, calculate_cost_by_purpose])
def test_calculate_cost_without_cache_keys(func):
    """キャッシュの項目を持たない使用量でも、キャッシュのトークン数を 0 として計算すること。"""
    usage = {(UNKNOWN_MODEL, "unknown"): {"input": 10, "output": 5, "calls": 1}}
    total, breakdown = func(usage)
    entry = next(iter(breakdown.values()))
    assert total == 0.0
    assert entry["cache_write_tokens"] == 0
    assert entry["cache_read_tokens"] == 0
    assert entry["input_tokens"] == 10


# ── purpose_scope / get_last_call_usage ──
def test_purpose_scope_sets_and_restores():
    """ブロック内では指定した用途が有効になり、入れ子では内側が優先され、抜けると元に戻ること。"""
    assert getattr(be._thread_state, "purpose", None) is None
    with purpose_scope("field_extract"):
        assert be._thread_state.purpose == "field_extract"
        with purpose_scope("vocab_convert"):
            assert be._thread_state.purpose == "vocab_convert"
        assert be._thread_state.purpose == "field_extract"
    assert be._thread_state.purpose is None


def test_purpose_scope_restores_on_exception():
    """ブロック内で例外が起きても、用途を元に戻すこと。"""
    with pytest.raises(RuntimeError):
        with purpose_scope("annotate"):
            raise RuntimeError("boom")
    assert getattr(be._thread_state, "purpose", None) is None


def test_get_last_call_usage_none_before_any_call():
    """そのスレッドで LLM をまだ呼び出していない場合は None を返すこと。"""
    assert _run_in_new_thread(get_last_call_usage) is None


# ── _BedrockResponse ──
def test_bedrock_response_default_usage():
    """使用量を渡さない場合は、0 の使用量と用途 unknown を持つこと。"""
    res = _BedrockResponse("本文")
    assert res.text() == "本文"
    assert res.usage["input_tokens"] == 0
    assert res.usage["total_cost_usd"] == 0.0
    assert res.usage["purpose"] == "unknown"


def test_bedrock_response_given_usage():
    """渡した使用量をそのまま usage 属性で公開すること。"""
    usage = {"input_tokens": 1}
    assert _BedrockResponse("x", usage=usage).usage is usage


# ── _BedrockModel.prompt ──
def test_prompt_calls_litellm_and_records_usage(monkeypatch, caplog):
    """litellm.completion を temperature なしで呼び出し、応答の本文・使用量・料金を返し、tracker とログに記録すること。"""
    fake = _FakeCompletion(_response("生成結果", _usage(prompt=1000, completion=200)))
    monkeypatch.setattr(litellm, "completion", fake)
    tracker = TokenUsageTracker()
    model = _BedrockModel(HAIKU, aws_region="ap-northeast-1", tracker=tracker,
                          params={"thinking": {"type": "disabled"}})
    with caplog.at_level(logging.INFO, logger="metadata_support.extract.bedrock_extractor"):
        res = model.prompt("質問文", purpose="field_extract")

    assert res.text() == "生成結果"
    call = fake.calls[0]
    assert call["model"] == HAIKU
    assert call["messages"] == [{"role": "user", "content": "質問文"}]
    assert call["max_tokens"] == 16384
    assert call["aws_region_name"] == "ap-northeast-1"
    assert call["thinking"] == {"type": "disabled"}
    assert "temperature" not in call

    in_cost, out_cost = _compute_cost(HAIKU, 1000, 200)
    assert res.usage == {
        "input_tokens": 1000, "output_tokens": 200, "cache_write_tokens": 0, "cache_read_tokens": 0,
        "input_cost_usd": in_cost, "output_cost_usd": out_cost, "total_cost_usd": in_cost + out_cost,
        "model_id": HAIKU, "purpose": "field_extract",
    }
    assert get_last_call_usage() == res.usage
    assert tracker.snapshot() == {
        (HAIKU, "field_extract"): {"input": 1000, "output": 200, "cache_write": 0, "cache_read": 0, "calls": 1},
    }
    messages = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("LLM_CALL | purpose=field_extract | model=" + HAIKU + " | input=1000 | output=200")
               for m in messages)


def test_prompt_with_system_message(monkeypatch):
    """system を渡すと、利用者のメッセージの前にシステムメッセージを置くこと。"""
    fake = _FakeCompletion(_response())
    monkeypatch.setattr(litellm, "completion", fake)
    _BedrockModel(HAIKU).prompt("質問", system="あなたは助手です")
    assert fake.calls[0]["messages"] == [
        {"role": "system", "content": "あなたは助手です"},
        {"role": "user", "content": "質問"},
    ]


def test_prompt_with_cache_prefix(monkeypatch):
    """cache_prefix を渡すと、それをキャッシュ指定付きの先頭ブロックにし、text を後ろのブロックにすること。"""
    fake = _FakeCompletion(_response())
    monkeypatch.setattr(litellm, "completion", fake)
    _BedrockModel(HAIKU).prompt("グループごとの部分", cache_prefix="共通の前半")
    assert fake.calls[0]["messages"] == [{
        "role": "user",
        "content": [
            {"type": "text", "text": "共通の前半", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "グループごとの部分"},
        ],
    }]


def test_prompt_splits_cache_tokens(monkeypatch):
    """入力トークンの合計からキャッシュの書き込み・読み込みの分を差し引き、それぞれの単価で料金を計算すること。"""
    fake = _FakeCompletion(_response(usage=_usage(prompt=1500, completion=10, cache_write=1000, cache_read=300)))
    monkeypatch.setattr(litellm, "completion", fake)
    tracker = TokenUsageTracker()
    res = _BedrockModel(HAIKU, tracker=tracker).prompt("x", purpose="annotate", cache_prefix="p")
    assert res.usage["input_tokens"] == 200
    assert res.usage["cache_write_tokens"] == 1000
    assert res.usage["cache_read_tokens"] == 300
    in_cost, _ = _compute_cost(HAIKU, 200, 10, 1000, 300)
    assert res.usage["input_cost_usd"] == pytest.approx(in_cost)
    assert tracker.snapshot()[(HAIKU, "annotate")]["cache_write"] == 1000


def test_prompt_input_tokens_never_negative(monkeypatch):
    """キャッシュの分が入力トークンの合計を上回る応答でも、キャッシュ以外の入力トークン数を 0 未満にしないこと。"""
    fake = _FakeCompletion(_response(usage=_usage(prompt=100, completion=1, cache_write=80, cache_read=50)))
    monkeypatch.setattr(litellm, "completion", fake)
    assert _BedrockModel(HAIKU).prompt("x").usage["input_tokens"] == 0


def test_prompt_usage_values_none_are_zero(monkeypatch):
    """使用量の各値が None の場合は 0 とみなすこと。"""
    fake = _FakeCompletion(_response(usage=_usage(prompt=None, completion=None)))
    monkeypatch.setattr(litellm, "completion", fake)
    tracker = TokenUsageTracker()
    res = _BedrockModel(HAIKU, tracker=tracker).prompt("x", purpose="annotate")
    assert res.usage["input_tokens"] == 0
    assert res.usage["output_tokens"] == 0
    assert tracker.snapshot()[(HAIKU, "annotate")]["calls"] == 1


def test_prompt_without_usage_does_not_record(monkeypatch):
    """応答に使用量がない場合は、0 の使用量を返し、tracker には記録しないこと。"""
    fake = _FakeCompletion(_response("本文", usage=None))
    monkeypatch.setattr(litellm, "completion", fake)
    tracker = TokenUsageTracker()
    res = _BedrockModel(HAIKU, tracker=tracker).prompt("x", purpose="annotate")
    assert res.text() == "本文"
    assert res.usage["input_tokens"] == 0
    assert res.usage["total_cost_usd"] == 0.0
    assert tracker.snapshot() == {}


@pytest.mark.parametrize(
    ("explicit", "scope", "expected"),
    [
        ("annotate", "field_extract", "annotate"),
        (None, "field_extract", "field_extract"),
        (None, None, "unknown"),
    ],
)
def test_prompt_purpose_priority(monkeypatch, explicit, scope, expected):
    """用途は、引数で指定したもの、purpose_scope で設定したもの、unknown の順に優先すること。"""
    fake = _FakeCompletion(_response(usage=_usage(prompt=1, completion=1)))
    monkeypatch.setattr(litellm, "completion", fake)
    tracker = TokenUsageTracker()
    model = _BedrockModel(HAIKU, tracker=tracker)
    if scope:
        with purpose_scope(scope):
            res = model.prompt("x", purpose=explicit)
    else:
        res = model.prompt("x", purpose=explicit)
    assert res.usage["purpose"] == expected
    assert list(tracker.snapshot()) == [(HAIKU, expected)]


def test_prompt_unknown_model_costs_zero(monkeypatch):
    """料金表にないモデルでも呼び出しは成功し、料金を 0 と記録すること。"""
    fake = _FakeCompletion(_response(usage=_usage(prompt=10, completion=10)))
    monkeypatch.setattr(litellm, "completion", fake)
    res = _BedrockModel(UNKNOWN_MODEL).prompt("x")
    assert res.usage["total_cost_usd"] == 0.0
    assert res.usage["input_tokens"] == 10


def test_prompt_retries_after_rate_limit(monkeypatch, sleeps, caplog):
    """レート制限の例外が出たときは、10 秒・20 秒と待ち時間を倍にしながら再試行し、成功した応答を返すこと。"""
    fake = _FakeCompletion(_rate_limit_error(), _rate_limit_error(), _response("成功", _usage(1, 1)))
    monkeypatch.setattr(litellm, "completion", fake)
    with caplog.at_level(logging.WARNING, logger="metadata_support.extract.bedrock_extractor"):
        res = _BedrockModel(HAIKU).prompt("x")
    assert res.text() == "成功"
    assert len(fake.calls) == 3
    assert sleeps == [10, 20]
    warnings = [
        r.getMessage() for r in caplog.records
        if r.name == be.logger.name and r.levelno == logging.WARNING
    ]
    assert warnings == [
        "Rate limit hit, retrying in 10s (attempt 1/3)",
        "Rate limit hit, retrying in 20s (attempt 2/3)",
    ]


def test_prompt_raises_after_max_retries(monkeypatch, sleeps):
    """レート制限が 3 回続いた場合は、2 回待って再試行した後、例外をそのまま送出すること。"""
    fake = _FakeCompletion(_rate_limit_error(), _rate_limit_error(), _rate_limit_error())
    monkeypatch.setattr(litellm, "completion", fake)
    with pytest.raises(litellm.RateLimitError):
        _BedrockModel(HAIKU).prompt("x")
    assert len(fake.calls) == 3
    assert sleeps == [10, 20]


def test_prompt_other_errors_are_not_retried(monkeypatch, sleeps):
    """レート制限以外の例外は再試行せず、そのまま送出すること。"""
    fake = _FakeCompletion(ValueError("bad request"), _response())
    monkeypatch.setattr(litellm, "completion", fake)
    with pytest.raises(ValueError):
        _BedrockModel(HAIKU).prompt("x")
    assert len(fake.calls) == 1
    assert sleeps == []


def test_model_defaults():
    """既定のリージョンは ap-northeast-1、追加の引数は空で、渡した params は写しを保持すること。"""
    params = {"thinking": {"type": "disabled"}}
    model = _BedrockModel(HAIKU, params=params)
    params["extra"] = 1
    assert model.model_id == HAIKU
    assert model._aws_region == "ap-northeast-1"
    assert model._params == {"thinking": {"type": "disabled"}}
    assert _BedrockModel(HAIKU)._params == {}


# ── BedrockExtractor ──
def test_bedrock_extractor_model_is_created_once():
    """model は初回参照時に設定（モデル名・リージョン・tracker・params）を渡して作り、以後は同じものを返すこと。"""
    tracker = TokenUsageTracker()
    ex = BedrockExtractor(model_name=HAIKU, aws_region="us-east-1", tracker=tracker,
                          model_params={"thinking": {"type": "disabled"}})
    model = ex.model
    assert isinstance(model, _BedrockModel)
    assert model.model_id == HAIKU
    assert model._aws_region == "us-east-1"
    assert model._tracker is tracker
    assert model._params == {"thinking": {"type": "disabled"}}
    assert ex.model is model


def test_bedrock_extractor_defaults():
    """既定のモデルは Sonnet 5.5（jp.）、リージョンは ap-northeast-1 であること。"""
    ex = BedrockExtractor()
    assert ex.model.model_id == SONNET
    assert ex.model._aws_region == "ap-northeast-1"
    assert ex.model._tracker is None


def test_bedrock_extractor_extract_end_to_end(monkeypatch):
    """extract は Bedrock の呼び出し結果を解析して項目の値を返し、purpose_scope の用途で tracker に記録すること。"""
    fake = _FakeCompletion(_response('{"回収率": "65.2%"}', _usage(prompt=50, completion=5)))
    monkeypatch.setattr(litellm, "completion", fake)
    tracker = TokenUsageTracker()
    ex = BedrockExtractor(model_name=HAIKU, tracker=tracker)
    with purpose_scope("field_extract"):
        ao = ex.extract(text="回収率は65.2%であった。", target_class="回収率")
    assert ao.object == {"回収率": "65.2%"}
    assert ao.annotations["response"] == '{"回収率": "65.2%"}'
    assert "## Text:\n回収率は65.2%であった。" in fake.calls[0]["messages"][0]["content"]
    assert tracker.snapshot()[(HAIKU, "field_extract")]["calls"] == 1
