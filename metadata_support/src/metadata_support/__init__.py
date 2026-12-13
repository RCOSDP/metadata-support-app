"""
社会科学分野のメタデータ生成支援アプリ（調査報告書の PDF から、DDI-Codebook に基づくメタデータを生成する）。

CurateGPT（monarch-initiative/curategpt）をもとにしている。

* :mod:`.app`: Streamlit のアプリと、生成の各処理
* :mod:`.ddi_schema`: メタデータ項目の定義
* :mod:`.extract`: LLM による項目の抽出
* :mod:`.exporters`: ダウンロード用ファイルの作成
* :mod:`.wrappers`: 外部リポジトリの検索・取得
* :mod:`.formatters`・:mod:`.store`・:mod:`.utils`: CurateGPT から引き継いだ部品
"""

import importlib_metadata

try:
    __version__ = importlib_metadata.version(__name__)
except importlib_metadata.PackageNotFoundError:
    # package is not installed
    __version__ = "0.0.0"
