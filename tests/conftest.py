"""テスト共通の設定とフィクスチャ。

アプリ本体（Streamlit スクリプト）のテストでは、次の 3 つを差し替えることで、AWS や外部リポジトリに
接続せずに、画面の操作から生成完了までを実際に実行する。

- LLM の呼び出し（litellm.completion）                → FakeLLM
- ファイルのアップロード（st.file_uploader）           → FakeUploadedFile のリストを返す関数
  （Streamlit の AppTest がファイルアップロードに対応していないため）
- 作業フォルダ・出力先（config の HOME_DIR など）      → tmp_path の下
"""
from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path
from types import SimpleNamespace

# 項目定義のキャッシュが古いと判定された場合でも、テスト中に Bedrock を呼び出さないようにする。
# config の import より前に設定する必要があるため、モジュールの先頭で設定する。
os.environ.setdefault("DDI_SKIP_AUTO_BUILD", "1")

import fitz  # noqa: E402
import pytest  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = REPO_ROOT / "metadata_support" / "src" / "metadata_support" / "app" / "app_custom_no_vector.py"

# テスト用 PDF の本文（ページごとの行）。各行は FakeLLM.ANNOTATE_RULES のキーワードを 1 つ含む
SAMPLE_PDF_PAGES = [
    [
        "調査名称は社会意識調査2020である。",
        "この調査は全国の成人の生活意識を把握することを目的とする。",
        "調査方法は個別面接法で実施した。",
        "本データは社会調査研究所が配布している。",
    ],
    [
        "回収率は65.2%であった。",
        "調査期間は2020年1月10日から2020年2月20日までである。",
    ],
]


def make_pdf(pages: list[list[str]] | None = None) -> bytes:
    """日本語の本文を持つ PDF を作る（pages はページごとの行のリスト）。"""
    doc = fitz.open()
    try:
        for lines in pages or SAMPLE_PDF_PAGES:
            page = doc.new_page()
            y = 72
            for line in lines:
                page.insert_text((72, y), line, fontname="japan", fontsize=11)
                y += 20
        return doc.tobytes()
    finally:
        doc.close()


class FakeUploadedFile:
    """Streamlit の UploadedFile の代わり（.name / .size / .getvalue() / .read() を持つ）。"""

    def __init__(self, name: str, data: bytes):
        self.name = name
        self._data = data
        self.size = len(data)

    def getvalue(self) -> bytes:
        return self._data

    def read(self) -> bytes:
        return self._data


class FakeLLM:
    """litellm.completion の代わり。プロンプトの種類を見分けて、決まった形式の応答を返す。

    1 回の呼び出しにつき、入力 100 トークン・出力 20 トークンを使用したものとして返す。
    """

    INPUT_TOKENS = 100
    OUTPUT_TOKENS = 20

    # 項目判定の規則: (チャンクに含まれるキーワード, 該当項目, 確信度)
    ANNOTATE_RULES = [
        ("調査名称", "タイトル", 4),
        ("目的とする", "概要", 4),
        ("調査方法", "調査方法", 4),
        ("配布", "配布者", 4),
        ("回収率", "回収率", 4),
        ("調査期間", "調査日", 3),
    ]

    def __init__(self):
        self.calls: list[dict] = []
        self._lock = threading.Lock()
        # 項目の生成で返す値 {項目名: 値}。指定のない項目は、参照する記述があれば「（項目名）の生成値」、
        # なければ「該当なし」を返す
        self.field_values: dict[str, str] = {
            "タイトル": "社会意識調査2020",
            "調査日": "2020-01-10/2020-02-20",
            "対象時期": "2020-01-10/2020-02-20",
        }
        # 統制語彙への変換で返す値 {項目名: 値}。指定のない項目は語彙リストの先頭を返す
        self.vocab_values: dict[str, str] = {"調査方法": "個別面接法"}
        self.survey_name = "社会意識調査"

    def __call__(self, *, model, messages, **kwargs):
        prompt = messages[-1]["content"]
        # プロンプトキャッシュを使う呼び出しは、content がテキストのブロックのリストになる
        if isinstance(prompt, list):
            prompt = "".join(block.get("text", "") for block in prompt)
        kind, content = self._respond(prompt)
        with self._lock:
            self.calls.append({"model": model, "kind": kind, "prompt": prompt, "response": content})
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=self.INPUT_TOKENS, completion_tokens=self.OUTPUT_TOKENS),
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        )

    def calls_of(self, kind: str) -> list[dict]:
        return [c for c in self.calls if c["kind"] == kind]

    def _respond(self, prompt: str) -> tuple[str, str]:
        if "該当するメタデータ項目名と確信度を付与してください" in prompt:
            return "annotate", self._annotate(prompt)
        if "統制語彙リストの中から" in prompt:
            return "vocab_convert", self._vocab(prompt)
        if "以下のテキストから調査名を取得してください" in prompt:
            return "survey_name", self.survey_name
        if '{"selections":' in prompt:
            return "rerank_external", json.dumps(
                {"selections": [{"idx": 0, "reason": "調査名が一致するため"}]}, ensure_ascii=False,
            )
        m = re.search(r'## 出力形式\n\{ "(.+?)": "', prompt)
        if m:
            return "field_extract", self._extract(prompt, m.group(1))
        return "unknown", ""

    def _annotate(self, prompt: str) -> str:
        # チャンク一覧の後ろに、項目のグループごとに変わる「メタデータ項目一覧」が続く
        chunk_list = prompt.split("## チャンク一覧\n", 1)[1].split("\n\n## メタデータ項目一覧", 1)[0]
        entries = []
        for m in re.finditer(
            r"【チャンク(\d+)】（判定対象）\n(.*?)(?=\n＜前後の文脈＞|\n\n【チャンク\d+】（判定対象）|\Z)",
            chunk_list, flags=re.DOTALL,
        ):
            chunk_id, text = int(m.group(1)), m.group(2)
            for keyword, field, confidence in self.ANNOTATE_RULES:
                # 項目判定は項目のグループごとに呼ばれるため、そのグループに含まれる項目だけを返す
                if keyword in text and f"- **{field}**" in prompt:
                    entries.append({"chunk_id": chunk_id, "field": field, "confidence": confidence})
        return json.dumps(entries, ensure_ascii=False)

    def _vocab(self, prompt: str) -> str:
        field = re.search(r"以下のテキストは「(.+?)」に関する記述です", prompt).group(1)
        if field in self.vocab_values:
            return self.vocab_values[field]
        vocab_list = prompt.split("## 統制語彙リスト\n", 1)[1].split("\n\n## テキスト", 1)[0]
        return vocab_list.splitlines()[0].removeprefix("- ")

    def _extract(self, prompt: str, target: str) -> str:
        has_text = bool(prompt.split("## Text:\n", 1)[1].strip())
        value = self.field_values.get(target, f"{target}の生成値" if has_text else "該当なし")
        return json.dumps({target: value}, ensure_ascii=False)


class AppHarness:
    """アプリ本体を AppTest で実行するための補助。"""

    def __init__(self, tmp_path: Path, llm: FakeLLM):
        self.tmp_path = tmp_path
        self.llm = llm
        self.files: list[FakeUploadedFile] = [FakeUploadedFile("report.pdf", make_pdf())]
        self.output_dir = tmp_path / "output"
        self.preload_dir = tmp_path / "oai_repo_db" / "preloaded"
        self.at = None

    def write_preload(self, repo: str, records: list[dict]) -> None:
        """外部リポジトリ（JGSSDDS/RUDA/CSRDA）の保存済みデータを用意する。open() より前に呼ぶ。"""
        self.preload_dir.mkdir(parents=True, exist_ok=True)
        (self.preload_dir / f"records_{repo}.json").write_text(
            json.dumps(records, ensure_ascii=False), encoding="utf-8",
        )

    def write_preload_status(self, repo: str, status: str) -> None:
        """外部リポジトリの事前取得の結果（complete・incomplete・failed）を用意する。open() より前に呼ぶ。"""
        self.preload_dir.mkdir(parents=True, exist_ok=True)
        (self.preload_dir / f"status_{repo}.json").write_text(
            json.dumps({"repo": repo, "status": status, "records": 0, "attempts": 1}), encoding="utf-8",
        )

    def open(self):
        """画面を表示する（ファイルをアップロードした直後の状態）。"""
        from streamlit.testing.v1 import AppTest

        self.at = AppTest.from_file(str(APP_PATH), default_timeout=120)
        self.at.run()
        return self.at

    def generate(self, button_key: str = "run_button"):
        """「メタデータ生成開始」ボタンを押して、生成が終わるまで実行する。

        生成が完了した直後の画面では、ボタンのキーが "run_button_after_done" になる。
        """
        if self.at is None:
            self.open()
        self.at.button(key=button_key).click().run()
        return self.at

    def run_dirs(self) -> list[Path]:
        """作業フォルダ（生成 1 回ごとのフォルダ）の一覧を返す。"""
        if not self.output_dir.exists():
            return []
        return sorted(p for p in self.output_dir.iterdir() if p.is_dir())

    def markdown_texts(self) -> list[str]:
        return [m.value for m in self.at.markdown]

    def evidence_expanders(self) -> list:
        return [e for e in self.at.expander if e.label == "根拠情報"]


@pytest.fixture
def app_harness(tmp_path, monkeypatch):
    """LLM・ファイルアップロード・外部リポジトリを差し替えた状態でアプリを実行する補助を返す。"""
    import litellm
    import streamlit as st

    from metadata_support.app.custom import config

    llm = FakeLLM()
    harness = AppHarness(tmp_path, llm)

    monkeypatch.setattr(litellm, "completion", llm)
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: list(harness.files))
    # 出力先・外部データの保存先をテスト用のフォルダに向ける
    monkeypatch.setattr(config, "HOME_DIR", str(tmp_path))
    monkeypatch.setattr(config, "OAI_DB_BASE_PATH", str(tmp_path / "oai_repo_db"))
    if hasattr(config, "RUN_LOG_LOCAL_DIR"):
        monkeypatch.setattr(config, "RUN_LOG_LOCAL_DIR", str(harness.output_dir))

    # 外部リポジトリの事前取得は st.cache_resource でプロセス内に保持されるため、テストごとに消去する
    st.cache_resource.clear()
    yield harness
    st.cache_resource.clear()
