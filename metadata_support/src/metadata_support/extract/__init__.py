"""
LLM による項目の抽出。

* :class:`Extractor`・:class:`BasicExtractor`: CurateGPT から引き継いだ基底クラスと、項目の抽出のプロンプト
* `bedrock_extractor.BedrockExtractor`: Amazon Bedrock の Claude を呼び出す
"""

from .basic_extractor import BasicExtractor
from .extractor import AnnotatedObject, Extractor

__all__ = [
    "BasicExtractor",
    "AnnotatedObject",
    "Extractor",
]
