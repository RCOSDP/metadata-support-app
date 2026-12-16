"""生成結果の値を扱う関数（「;」区切りの複数の値の分割と、統制語彙の照合）。"""
import re
import unicodedata

# 複数の値の区切り。LLM は全角の「；」で区切ることもあるため、両方を区切りとして扱う
_SEPARATORS = re.compile(r"[;；]")


def split_values(value) -> list[str]:
    """値を「;」と「；」で分け、前後の空白を除いた空でない値を、元の順序のまま返す。"""
    return [part.strip() for part in _SEPARATORS.split(str(value or "")) if part.strip()]


def join_values(values) -> str:
    """複数の値を「; 」でつなぐ。"""
    return "; ".join(values)


def _vocab_key(text: str) -> str:
    # 語彙リストの表記には全角・半角の記号（「：」と「:」、括弧）や空白の付け方の違いがあるため、
    # 互換文字を正規化し、空白を除いてから比べる
    return re.sub(r"\s", "", unicodedata.normalize("NFKC", text))


def match_vocab(value, vocab_list) -> list[str]:
    """「;」区切りの値のうち語彙リストにあるものを、リストの表記にそろえて返す。

    リストにない値は除く。重複は除き、順序は値のままとする。
    """
    canonical_by_key = {_vocab_key(v): v for v in vocab_list}
    matched: list[str] = []
    for part in split_values(value):
        canonical = canonical_by_key.get(_vocab_key(part))
        if canonical is not None and canonical not in matched:
            matched.append(canonical)
    return matched
