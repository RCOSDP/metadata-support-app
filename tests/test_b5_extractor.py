"""extract/extractor.py（AnnotatedObject と Extractor の基底クラス）の単体テスト。"""
import pytest

from metadata_support.extract.extractor import AnnotatedObject, Extractor


def test_as_single_object_merges_annotations_and_key_values():
    """注釈は先頭に「_」を付けたキーで、入れ子の key_values はそれぞれ辞書にして、1 つの辞書にまとめること。"""
    child = AnnotatedObject(object={"name": "架空研究所"}, annotations={"source": "fake"})
    ao = AnnotatedObject(
        object={"タイトル": "架空調査2020"},
        annotations={"prompt": "P", "response": "R"},
        key_values={"配布者": child},
    )
    assert ao.as_single_object() == {
        "タイトル": "架空調査2020",
        "_prompt": "P",
        "_response": "R",
        "配布者": {"name": "架空研究所", "_source": "fake"},
    }


def test_as_single_object_does_not_modify_original():
    """まとめた辞書を作っても、元の object は変更されないこと。"""
    ao = AnnotatedObject(object={"a": 1}, annotations={"x": 2})
    ao.as_single_object()
    assert ao.object == {"a": 1}


def test_as_single_object_without_annotations():
    """注釈・入れ子がない場合は object と同じ内容を返すこと。"""
    assert AnnotatedObject(object={"a": 1}).as_single_object() == {"a": 1}


def test_text_property():
    """text は注釈の「text」の値を返し、なければ None を返すこと。"""
    assert AnnotatedObject(annotations={"text": "本文"}).text == "本文"
    assert AnnotatedObject().text is None


def test_default_values_are_not_shared():
    """既定値の object・annotations は、インスタンスごとに別のものになること。"""
    a = AnnotatedObject()
    b = AnnotatedObject()
    a.annotations["x"] = 1
    assert b.annotations == {}


class _MinimalExtractor(Extractor):
    def extract(self, text, target_class, examples=None, **kwargs):
        return AnnotatedObject(object={target_class: text})


def test_extractor_deserialize_is_not_implemented():
    """基底クラスの deserialize は未実装で、NotImplementedError を送出すること。"""
    with pytest.raises(NotImplementedError):
        _MinimalExtractor().deserialize("{}")


def test_extractor_is_abstract():
    """extract を実装しない Extractor はインスタンスを作れないこと。"""
    with pytest.raises(TypeError):
        Extractor()


def test_extractor_defaults():
    """既定では解析できない応答で例外を送出しない設定（raise_error_if_unparsable=False）になっていること。"""
    ex = _MinimalExtractor()
    assert ex.raise_error_if_unparsable is False
    assert ex.extract("本文", "概要").object == {"概要": "本文"}
