import csv
import io
import re
from typing import NamedTuple

from metadata_support.exporters import build_cdif_json_text, build_weko_tsv


class OutputFile(NamedTuple):
    """ダウンロード用のファイル 1 つ（画面のダウンロードと、S3 への保存で同じ内容を使う）。"""

    name: str           # ファイル名（例: metadata_report.csv）
    data: bytes         # ファイルの内容
    mime: str           # ダウンロードボタンに渡す MIME タイプ
    content_type: str   # S3 に保存するときの Content-Type


# ファイル名の共通部分の上限（UTF-8 のバイト数）。ファイル名の上限（Linux では 255 バイト）から、
# 共通部分の後ろに付ける最も長い部分（"_jdcat22.tsv"・"_cdif.jsonld" の 12 バイト）を引いた長さ
OUTPUT_BASE_NAME_MAX_BYTES = 255 - len("_cdif.jsonld")


def output_base_name(filenames: list[str]) -> str:
    """ダウンロード用のファイル名の共通部分を返す。

    「metadata_」に、入力ファイル名から拡張子 .pdf（大文字・小文字を区別しない）を除いたものを続ける。
    複数のファイルを入力した場合は、それぞれを「_」でつなぐ（例: a.pdf, b.PDF → metadata_a_b）。
    ファイル名に含まれるパスの区切り文字（/ と \\）は「_」に置き換え、制御文字は除く。
    UTF-8 で OUTPUT_BASE_NAME_MAX_BYTES バイトを超える場合は、文字の途中で切らないようにその長さまでに切り、
    末尾に残った「_」と空白を除く。
    """
    stems = [re.sub(r"\.pdf$", "", name, flags=re.IGNORECASE) for name in filenames]
    name = "metadata_" + re.sub(r"[\\/]", "_", "_".join(stems))
    name = re.sub(r"[\x00-\x1f\x7f]", "", name)
    encoded = name.encode("utf-8")
    if len(encoded) <= OUTPUT_BASE_NAME_MAX_BYTES:
        return name
    return encoded[:OUTPUT_BASE_NAME_MAX_BYTES].decode("utf-8", errors="ignore").rstrip("_ 　")


class OutputWriter:
    """CSV・TSV・JSON出力を担うクラス。"""

    @staticmethod
    def create_csv(results: list) -> str:
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["No", "項目名", "DDI-Cパス", "生成結果"])
        for r in results:
            writer.writerow([r["no"], r["name"], r["ddi"], r["value"]])
        return output.getvalue()

    @staticmethod
    def create_tsv(results: list) -> str:
        """WEKO3 一括登録用 TSV（アイテムタイプ JDCat(22)）を作成する。"""
        return build_weko_tsv(results)

    @staticmethod
    def create_json(results: list) -> str:
        """CDIF Core 1.1 準拠の JSON-LD を作成する。"""
        return build_cdif_json_text(results)

    @classmethod
    def build_output_files(cls, results: list, base_name: str) -> list[OutputFile]:
        """ダウンロード用の 3 つのファイル（CSV・TSV・JSON）を作る。

        - CSV：Excel で文字化けしないよう BOM 付きの UTF-8
        - TSV：JAIRO Cloud（WEKO3）の一括登録用。サンプルに合わせて BOM なしの UTF-8
        - JSON：CDIF Core 1.1 準拠の JSON-LD
        """
        return [
            OutputFile(
                f"{base_name}.csv", cls.create_csv(results).encode("utf-8-sig"),
                "text/csv", "text/csv; charset=utf-8",
            ),
            OutputFile(
                f"{base_name}_jdcat22.tsv", cls.create_tsv(results).encode("utf-8"),
                "text/tab-separated-values", "text/tab-separated-values; charset=utf-8",
            ),
            OutputFile(
                f"{base_name}_cdif.jsonld", cls.create_json(results).encode("utf-8"),
                "application/ld+json", "application/ld+json; charset=utf-8",
            ),
        ]
