"""
Bedrock対応の BasicExtractor。
CurateGPT の BasicExtractor を継承し、model プロパティを
Amazon Bedrock (litellm経由) に差し替える。
"""

import contextlib
import logging
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from threading import Lock

import litellm
from pydantic import ConfigDict

from metadata_support.extract.basic_extractor import BasicExtractor

logger = logging.getLogger(__name__)

# AWS Bedrock 1Mトークンあたりの料金 (USD)。AWS Price List API で確認した値
# - Haiku 5.5（jp.）: 東京リージョンの国内推論（Standard）の単価（2026-12-02 に確認）
# - Sonnet 5.5（jp.）: 国内推論（Standard）の単価。東京リージョンの単価は Price List API に未掲載のため、
#   ほかの商用リージョンで共通の国内推論の単価（global 推論の 1.1 倍）を使う（2026-12-14 に確認）
# - cache_write / cache_read: プロンプトキャッシュの書き込み（有効期限 5 分）・読み込みの単価
# Haiku 5.5 は、プロンプトが長い呼び出し（Long Context）では単価が 5 倍になる（jp. で入力 $0.55 / 出力 $2.75）。
# このアプリのプロンプトは通常その長さに達しないため、通常の単価だけを使う。
MODEL_PRICING = {
    "bedrock/jp.anthropic.claude-haiku-5-5": {
        "input": 0.11, "output": 0.55, "cache_write": 0.1375, "cache_read": 0.011,
    },
    "bedrock/jp.anthropic.claude-sonnet-5-5": {
        "input": 2.20, "output": 11.00, "cache_write": 2.75, "cache_read": 0.11,
    },
}

# 用途ラベル(purpose)の既知一覧（順序保持）。未知のpurposeも記録される。
KNOWN_PURPOSES = (
    "survey_name",
    "annotate",
    "rerank_external",
    "vocab_convert",
    "field_extract",
    "unknown",
)

class TokenUsageTracker:
    """1 回の生成で使ったトークン数を、(model_id, purpose) ごとに集計する。

    Streamlit は 1 つのプロセスで複数の利用者のセッションを動かすため、集計をモジュール全体で
    共有すると、同時に生成した利用者どうしの使用量が混ざる。そのため生成ごとに作り、
    その生成で使う _BedrockModel / BedrockExtractor に渡す。
    ThreadPoolExecutor の複数のワーカーから同時に記録されるため、ロックで保護する。
    """

    def __init__(self):
        self._lock = Lock()
        self._usage: dict[tuple[str, str], dict[str, int]] = defaultdict(
            lambda: {"input": 0, "output": 0, "cache_write": 0, "cache_read": 0, "calls": 0}
        )

    def record(
        self,
        model_id: str,
        purpose: str,
        input_tokens: int,
        output_tokens: int,
        cache_write_tokens: int = 0,
        cache_read_tokens: int = 0,
    ) -> None:
        """LLM の呼び出し 1 回分の使用量を加算する。

        input_tokens はキャッシュ以外の入力トークン数。キャッシュの書き込み・読み込みの分は、
        cache_write_tokens・cache_read_tokens で別に渡す（単価が違うため）。
        """
        with self._lock:
            bucket = self._usage[(model_id, purpose)]
            bucket["input"] += input_tokens
            bucket["output"] += output_tokens
            bucket["cache_write"] += cache_write_tokens
            bucket["cache_read"] += cache_read_tokens
            bucket["calls"] += 1

    def snapshot(self) -> dict[tuple[str, str], dict[str, int]]:
        """(model_id, purpose) ごとの使用量の写しを返す（calculate_cost などに渡す）。"""
        with self._lock:
            return {key: dict(v) for key, v in self._usage.items()}


# スレッドローカル: BasicExtractor 経由など、prompt() に直接 purpose を渡せない経路用に
# 「現在のpurpose」を保持する。purpose_scope() で設定する。
# また直近呼び出しの実トークン使用量を保持し、呼び出し側で読み取れるようにする。
_thread_state = threading.local()


def _compute_cost(
    model_id: str,
    input_tokens: int,
    output_tokens: int,
    cache_write_tokens: int = 0,
    cache_read_tokens: int = 0,
) -> tuple[float, float]:
    """指定モデルの料金 (USD) を (入力側の料金, 出力の料金) で返す。

    入力側の料金には、キャッシュ以外の入力と、キャッシュの書き込み・読み込みの料金を含める。
    料金表（MODEL_PRICING）にないモデルは 0 とする。
    """
    pricing = MODEL_PRICING.get(model_id, {})
    input_cost = (
        input_tokens * pricing.get("input", 0.0)
        + cache_write_tokens * pricing.get("cache_write", 0.0)
        + cache_read_tokens * pricing.get("cache_read", 0.0)
    ) / 1_000_000
    output_cost = output_tokens * pricing.get("output", 0.0) / 1_000_000
    return input_cost, output_cost


# 内訳の各要素で合計する値
_BREAKDOWN_SUM_KEYS = (
    "input_tokens", "output_tokens", "cache_write_tokens", "cache_read_tokens", "calls",
    "input_cost_usd", "output_cost_usd", "total_cost_usd",
)


def _breakdown_entry(model_id: str, tokens: dict) -> dict:
    """(model_id, purpose) 1 つ分の使用量と料金を、内訳の要素の形にする。"""
    cache_write = tokens.get("cache_write", 0)
    cache_read = tokens.get("cache_read", 0)
    input_cost, output_cost = _compute_cost(
        model_id, tokens["input"], tokens["output"], cache_write, cache_read,
    )
    return {
        "input_tokens": tokens["input"],
        "output_tokens": tokens["output"],
        "cache_write_tokens": cache_write,
        "cache_read_tokens": cache_read,
        "calls": tokens["calls"],
        "input_cost_usd": input_cost,
        "output_cost_usd": output_cost,
        "total_cost_usd": input_cost + output_cost,
    }


def _empty_breakdown(sub_key: str) -> dict:
    entry = {key: 0 for key in _BREAKDOWN_SUM_KEYS}
    entry.update(input_cost_usd=0.0, output_cost_usd=0.0, total_cost_usd=0.0)
    entry[sub_key] = {}
    return entry


def calculate_cost(usage):
    """料金を計算する。戻り値は (合計USD, モデル別内訳dict)。

    usage は TokenUsageTracker.snapshot() の戻り値。
    モデル別内訳には用途別の breakdown ("by_purpose") も含む。
    """
    total_cost = 0.0
    breakdown: dict[str, dict] = {}
    for (model_id, purpose), tokens in usage.items():
        entry = _breakdown_entry(model_id, tokens)
        model_entry = breakdown.setdefault(model_id, _empty_breakdown("by_purpose"))
        for key in _BREAKDOWN_SUM_KEYS:
            model_entry[key] += entry[key]
        model_entry["by_purpose"][purpose] = entry
        total_cost += entry["total_cost_usd"]
    return total_cost, breakdown


def calculate_cost_by_purpose(usage):
    """用途別の集計を返す。戻り値は (合計USD, 用途別内訳dict)。

    usage は TokenUsageTracker.snapshot() の戻り値。
    用途別内訳には呼び出されたモデル別の breakdown ("by_model") も含む。
    """
    total_cost = 0.0
    breakdown: dict[str, dict] = {}
    for (model_id, purpose), tokens in usage.items():
        entry = _breakdown_entry(model_id, tokens)
        purpose_entry = breakdown.setdefault(purpose, _empty_breakdown("by_model"))
        for key in _BREAKDOWN_SUM_KEYS:
            purpose_entry[key] += entry[key]
        purpose_entry["by_model"][model_id] = entry
        total_cost += entry["total_cost_usd"]
    return total_cost, breakdown


@contextlib.contextmanager
def purpose_scope(purpose: str):
    """ブロック内で発生する LLM 呼び出しの purpose を一時的に設定するコンテキストマネージャ。

    BasicExtractor 経由のように prompt() に直接 purpose を渡せない経路で使用する。
    入れ子になった場合は内側の purpose が優先される。
    """
    prev = getattr(_thread_state, "purpose", None)
    _thread_state.purpose = purpose
    try:
        yield
    finally:
        _thread_state.purpose = prev


def get_last_call_usage():
    """直近の LLM 呼び出しの実トークン/料金 (このスレッド内) を返す。

    戻り値: dict {input_tokens, output_tokens, cache_write_tokens, cache_read_tokens,
                  input_cost_usd, output_cost_usd, total_cost_usd, model_id, purpose}
            または未呼び出しなら None。input_tokens はキャッシュ以外の入力トークン数。
    """
    return getattr(_thread_state, "last_usage", None)


class _BedrockResponse:
    """llm ライブラリの Response と同じインターフェースを提供するラッパー。

    実トークン数と料金を `usage` 属性で公開する。
    """

    def __init__(self, content: str, usage: dict | None = None):
        self._content = content
        self.usage = usage or {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_write_tokens": 0,
            "cache_read_tokens": 0,
            "input_cost_usd": 0.0,
            "output_cost_usd": 0.0,
            "total_cost_usd": 0.0,
            "model_id": "",
            "purpose": "unknown",
        }

    def text(self) -> str:
        return self._content


class _BedrockModel:
    """llm ライブラリの Model と同じインターフェースを提供するラッパー。
    内部で litellm.completion() を使って Bedrock を呼び出す。
    """

    needs_key = False
    key_env_var = None

    def __init__(
        self,
        model_name: str,
        aws_region: str = "ap-northeast-1",
        tracker: TokenUsageTracker | None = None,
        params: dict | None = None,
    ):
        """tracker を渡すと、呼び出しごとのトークン数をそこへ記録する（None の場合は記録しない）。

        params は litellm.completion に追加で渡す引数（例: 思考を無効にする {"thinking": {"type": "disabled"}}）。
        """
        self.model_id = model_name
        self._litellm_model = model_name
        self._aws_region = aws_region
        self._tracker = tracker
        self._params = dict(params or {})
        self._max_retries = 3
        self._retry_base_delay = 10

    def prompt(
        self,
        text: str,
        system: str = None,
        purpose: str = None,
        cache_prefix: str | None = None,
    ) -> _BedrockResponse:
        """LLM を 1 回呼び出す。

        cache_prefix を渡すと、その文章を text の前に置き、プロンプトキャッシュの対象にする
        （Bedrock のプロンプトキャッシュ。有効期限は 5 分）。同じ cache_prefix で続けて呼ぶと、
        2 回目以降はキャッシュから読み込まれ、入力の料金が下がる。キャッシュできる最小の長さに
        満たない場合は、キャッシュされずに通常どおり処理される。
        """
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        if cache_prefix:
            content = [
                {"type": "text", "text": cache_prefix, "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": text},
            ]
        else:
            content = text
        messages.append({"role": "user", "content": content})

        # purpose の決定: 明示指定 > スレッドローカル(purpose_scope) > "unknown"
        effective_purpose = (
            purpose
            or getattr(_thread_state, "purpose", None)
            or "unknown"
        )

        # 最後の試行でもレート制限になった場合は、ループの後ろでその例外を送出する
        last_error = None
        for attempt in range(self._max_retries):
            try:
                # temperature は指定しない（Claude 5.5 のモデルでは 400 エラーになる）
                response = litellm.completion(
                    model=self._litellm_model,
                    messages=messages,
                    max_tokens=16384,
                    aws_region_name=self._aws_region,
                    **self._params,
                )
                usage_obj = getattr(response, "usage", None)

                def _usage_value(name: str) -> int:
                    return (getattr(usage_obj, name, 0) or 0) if usage_obj else 0

                # prompt_tokens は、キャッシュの書き込み・読み込みの分を含む入力トークンの合計。
                # 単価が違うため、差し引いてキャッシュ以外の入力トークン数を求める
                cache_write_tokens = _usage_value("cache_creation_input_tokens")
                cache_read_tokens = _usage_value("cache_read_input_tokens")
                input_tokens = max(
                    _usage_value("prompt_tokens") - cache_write_tokens - cache_read_tokens, 0,
                )
                output_tokens = _usage_value("completion_tokens")
                input_cost, output_cost = _compute_cost(
                    self.model_id, input_tokens, output_tokens, cache_write_tokens, cache_read_tokens,
                )
                total_cost = input_cost + output_cost
                if usage_obj is not None and self._tracker is not None:
                    self._tracker.record(
                        self.model_id, effective_purpose, input_tokens, output_tokens,
                        cache_write_tokens, cache_read_tokens,
                    )
                logger.info(
                    "LLM_CALL | purpose=%s | model=%s | input=%d | output=%d | "
                    "cache_write=%d | cache_read=%d | "
                    "input_cost=$%.4f | output_cost=$%.4f | total=$%.4f",
                    effective_purpose, self.model_id, input_tokens, output_tokens,
                    cache_write_tokens, cache_read_tokens,
                    input_cost, output_cost, total_cost,
                )
                call_usage = {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "cache_write_tokens": cache_write_tokens,
                    "cache_read_tokens": cache_read_tokens,
                    "input_cost_usd": input_cost,
                    "output_cost_usd": output_cost,
                    "total_cost_usd": total_cost,
                    "model_id": self.model_id,
                    "purpose": effective_purpose,
                }
                _thread_state.last_usage = call_usage
                return _BedrockResponse(response.choices[0].message.content, usage=call_usage)
            except litellm.RateLimitError as e:
                last_error = e
                if attempt < self._max_retries - 1:
                    delay = self._retry_base_delay * (2 ** attempt)
                    logger.warning(
                        "Rate limit hit, retrying in %ds (attempt %d/%d)",
                        delay, attempt + 1, self._max_retries,
                    )
                    time.sleep(delay)
        raise last_error


@dataclass
class BedrockExtractor(BasicExtractor):
    """
    BasicExtractor を継承し、LLM 呼び出しを Amazon Bedrock に差し替えた Extractor。

    使い方（モデルの設定は app/custom/config.py の MODELS を参照）:
        extractor = BedrockExtractor(
            model_name="bedrock/jp.anthropic.claude-sonnet-5-5",
            aws_region="ap-northeast-1",
        )
    """

    model_config = ConfigDict(protected_namespaces=())

    model_name: str = "bedrock/jp.anthropic.claude-sonnet-5-5"
    aws_region: str = "ap-northeast-1"
    # トークン数の記録先（生成ごとに作る。TokenUsageTracker を参照）
    tracker: TokenUsageTracker | None = None
    # litellm.completion に追加で渡す引数（_BedrockModel の params を参照）
    model_params: dict | None = None

    @property
    def model(self):
        if self._model is None:
            self._model = _BedrockModel(
                model_name=self.model_name,
                aws_region=self.aws_region,
                tracker=self.tracker,
                params=self.model_params,
            )
        return self._model
