"""生成結果の値を扱う関数（app/custom/value_utils.py）の単体テスト。"""
import pytest

from metadata_support.app.custom import value_utils

VOCAB = [
    "量的調査: ミクロデータ",
    "自記式調査票",
    "自記式調査票：紙",
    "個別面接法： 紙と鉛筆 （PAPI）",
    "地域社会、都市生活、農村生活",
]


@pytest.mark.parametrize(("value", "expected"), [
    ("A;B", ["A", "B"]),
    ("A；B", ["A", "B"]),                 # 全角の「；」も区切りにする
    (" A ; B；C ", ["A", "B", "C"]),      # 前後の空白を除く
    ("A;;B;", ["A", "B"]),                # 空の値は除く
    ("A", ["A"]),
    ("", []),
    (None, []),
    (";；", []),
])
def test_split_values(value, expected):
    """「;」と「；」で分け、前後の空白と空の値を除いて、元の順序で返すこと。"""
    assert value_utils.split_values(value) == expected


def test_join_values():
    """「; 」でつなぐこと。値がなければ空文字列にすること。"""
    assert value_utils.join_values(["A", "B"]) == "A; B"
    assert value_utils.join_values([]) == ""


@pytest.mark.parametrize(("value", "expected"), [
    # リストの表記のままなら、そのまま返す
    ("量的調査: ミクロデータ", ["量的調査: ミクロデータ"]),
    # 「:」と「：」、空白の付け方、全角・半角の括弧の違いは同じとみなし、リストの表記にそろえる
    ("自記式調査票:紙", ["自記式調査票：紙"]),
    ("量的調査：ミクロデータ", ["量的調査: ミクロデータ"]),
    ("個別面接法:紙と鉛筆(PAPI)", ["個別面接法： 紙と鉛筆 （PAPI）"]),
    # 全角の「；」の区切りも分ける
    ("自記式調査票；自記式調査票：紙", ["自記式調査票", "自記式調査票：紙"]),
    # リストにない値は除く（一部だけ合う値・URL・「該当なし」を含む）
    ("ミクロデータ", []),
    ("https://example.com/access/", []),
    ("該当なし", []),
    ("自記式調査票; ミクロデータ", ["自記式調査票"]),
    # 区切りの「、」を含む語彙は 1 つの値として照合する
    ("地域社会、都市生活、農村生活", ["地域社会、都市生活、農村生活"]),
    ("地域社会; 都市生活; 農村生活", []),
    # 重複は除き、順序は値のままにする
    ("自記式調査票：紙; 自記式調査票; 自記式調査票:紙", ["自記式調査票：紙", "自記式調査票"]),
    ("", []),
])
def test_match_vocab(value, expected):
    """語彙リストにある値だけを、リストの表記にそろえて返すこと。"""
    assert value_utils.match_vocab(value, VOCAB) == expected
