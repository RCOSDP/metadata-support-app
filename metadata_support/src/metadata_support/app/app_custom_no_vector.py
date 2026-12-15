import html
import logging
import time
import streamlit as st
import fitz
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

from metadata_support.app.custom.log_config import configure_logging

# 実行ログの出力設定。以降の import（項目定義の読み込みなど）で出力されるログも対象にするため、最初に行う
configure_logging()

from metadata_support.extract.bedrock_extractor import (
    KNOWN_PURPOSES,
    BedrockExtractor,
    TokenUsageTracker,
    _BedrockModel,
    calculate_cost,
    calculate_cost_by_purpose,
)
from metadata_support.wrappers.literature.oai_pmh_wrapper import (
    OAI_REPOSITORIES,
    oai_getrecord_url,
    repository_option_label,
)

from metadata_support.app.custom.config import (
    OAI_DB_BASE_PATH,
    MODELS,
    CHUNK_MODEL,
    VOCAB_MODEL,
    METADATA_FIELDS,
    FIELD_GROUPS,
    CHUNK_EXCLUDED_FIELDS,
    CONTROLLED_VOCABULARY,
    VERBATIM_FIELDS,
    EXTRACT_MAX_WORKERS,
    CONFIDENCE_THRESHOLD,
    FIELDS_WITH_DESC,
    RUN_LOG_LOCAL_DIR,
    RUN_LOG_S3_METADATA_PREFIX,
    RUN_LOG_S3_LOGS_PREFIX,
    REPO_ROOT,
    TEMPLATE_FILES,
    build_run_log_store,
)
from metadata_support.app.custom.bm25_preload import BM25PreloadStore
from metadata_support.app.custom.external_repositories import (
    JDCAT_KEY,
    survey_name_repository_keys,
)
from metadata_support.app.custom.oai_preload import (
    PRELOAD_REPOS as OAI_PRELOAD_REPOS,
    preload_dir,
)
from metadata_support.app.custom.preload_notice import (
    build_preload_notice,
    judge_preload_availability,
)
from metadata_support.app.custom.text_extractor import PDFTextExtractor
from metadata_support.app.custom.chunk_pipeline import ChunkPipeline
from metadata_support.app.custom.output import OutputWriter, output_base_name
from metadata_support.app.custom.llm import LLMProcessor
from metadata_support.app.custom.validator import MAX_TOTAL_UPLOAD_MB, UploadValidator
from metadata_support.app.custom.evidence import (
    EvidenceBuilder,
    chunk_refs_from_df,
    describe_template_files,
    evidence_to_html,
    find_field_evidence,
)
from metadata_support.app.custom.run_log import RunRecorder
from metadata_support.app.custom.user_identity import resolve_user_id
from metadata_support.wrappers.literature.jdcat_search import (
    hits_to_ddi_records,
    search_jdcat_all_pages,
)

# Streamlit から実行すると __name__ は "__main__" になり、アプリのロガー（metadata_support 配下）に
# 含まれず INFO のログが出力されないため、名前を固定する
logger = logging.getLogger("metadata_support.app.app_custom_no_vector")

# JDCAT キーワード検索の設定
JDCAT_SEARCH_SIZE = 20

# 論文から調査名を抽出し、外部データの検索語に加える対象のリポジトリ。いずれかを選んだときに抽出する。
# config/external_repositories.toml の extract_survey_name = true のもの。初期の設定は JDCAT と SSJDA（CSRDA）
SURVEY_NAME_REPOS = survey_name_repository_keys(OAI_REPOSITORIES)
# 処理ログ（log7）の見出しに書く、BM25 で検索するリポジトリの名前と、再ランキングの候補にするリポジトリの名前
# （初期の設定では「JGSSDDS/RUDA/CSRDA」と「JDCAT + JGSSDDS/RUDA/CSRDA」）
PRELOAD_REPOS_LABEL = "/".join(OAI_PRELOAD_REPOS)
RERANK_REPOS_LABEL = " + ".join(
    ([JDCAT_KEY] if JDCAT_KEY in OAI_REPOSITORIES else [])
    + ([PRELOAD_REPOS_LABEL] if OAI_PRELOAD_REPOS else [])
)

# 用途ラベル → ログ表示用ラベル
PURPOSE_LABELS = {
    "survey_name": "調査名抽出",
    "annotate": "項目付与",
    "rerank_external": "外部レコード再ランキング",
    "vocab_convert": "統制語彙変換",
    "field_extract": "項目抽出",
    "unknown": "その他",
}


def _format_usage(usage: dict | None) -> str:
    """LLM 呼び出し1回分の usage を 1行の文字列にする (ログ表記用)。"""
    if not usage:
        return "(LLM未使用)"
    # input はキャッシュ以外の入力トークン数。キャッシュを使った呼び出しだけ、書き込み・読み込みの数も示す
    cache = ""
    if usage.get("cache_write_tokens") or usage.get("cache_read_tokens"):
        cache = (
            f"cache_write={usage.get('cache_write_tokens', 0):,}tok | "
            f"cache_read={usage.get('cache_read_tokens', 0):,}tok | "
        )
    return (
        f"input={usage.get('input_tokens', 0):,}tok | "
        f"output={usage.get('output_tokens', 0):,}tok | "
        f"{cache}"
        f"cost=${usage.get('total_cost_usd', 0.0):.4f} | "
        f"model={usage.get('model_id', '-')}"
    )


def _build_llm_processor(
    model_config: dict, tracker: TokenUsageTracker
) -> LLMProcessor:
    """1 回の生成で使う LLMProcessor を組み立てる。

    使うモデルにはすべて同じ tracker を渡し、この生成で使ったトークン数だけを集計する。
    同じプロセスで複数の利用者が同時に生成しても、集計が混ざらない。
    """
    processor = LLMProcessor(
        chunk_model=_BedrockModel(
            CHUNK_MODEL["model_id"],
            CHUNK_MODEL["region"],
            tracker=tracker,
            params=CHUNK_MODEL.get("params"),
        ),
        vocab_model=_BedrockModel(
            VOCAB_MODEL["model_id"],
            VOCAB_MODEL["region"],
            tracker=tracker,
            params=VOCAB_MODEL.get("params"),
        ),
        verbatim_fields=VERBATIM_FIELDS,
    )
    processor.extractor = BedrockExtractor(
        model_name=model_config["model_id"],
        aws_region=model_config["region"],
        tracker=tracker,
        model_params=model_config.get("params"),
    )
    return processor


# =========================
# 事前取得したレコード（config/external_repositories.toml で method = "oai_pmh" のリポジトリ。
# 初期の設定では JGSSDDS/RUDA/CSRDA）を読み込み、BM25インデックスを構築
# 取得はアプリの起動前に oai_preload で行う（最初に画面を開いた利用者が、全件の取得を待たされないようにするため）
# =========================
OAI_PRELOAD_DB_PATH = preload_dir(OAI_DB_BASE_PATH)


@st.cache_resource(show_spinner="外部リポジトリのデータを読み込み中...")
def _load_oai_repos():
    """事前取得したJGSSDDS/RUDA/CSRDAのレコードを読み込み、BM25インデックスを構築する。

    ここでは取得しない。保存されていないリポジトリ（事前取得で 1 件も取得できなかったもの）は、
    検索の対象にならない。
    """
    store = BM25PreloadStore(path=OAI_PRELOAD_DB_PATH)
    for repo_name in OAI_PRELOAD_REPOS:
        if store.has_repo_data(repo_name):
            store.load_repo(repo_name)
        else:
            logger.warning(
                "OAI_PRELOAD_MISSING | repo=%s | path=%s | 事前取得したデータがないため、検索の対象にしない",
                repo_name,
                OAI_PRELOAD_DB_PATH,
            )
    logger.info("OAI_PRELOAD_TOTAL | records=%d", len(store))
    store.build_index()
    return store


oai_preloaded_store = _load_oai_repos()


@st.cache_resource(show_spinner=False)
def _load_oai_preload_availability():
    """事前取得の結果から、リポジトリごとの判定（正常／一部欠け／取得なし）を返す。

    事前取得はアプリの起動前に終わっているため、起動後に 1 回だけ判定する。サイドバーの注意の表示に使う。
    """
    availability = judge_preload_availability(OAI_PRELOAD_DB_PATH, OAI_PRELOAD_REPOS)
    logger.info(
        "OAI_PRELOAD_AVAILABILITY | %s",
        " | ".join(f"{repo}={state}" for repo, state in availability.items()),
    )
    return availability


oai_preload_availability = _load_oai_preload_availability()

# =========================
# Streamlit UI
# =========================

st.set_page_config(page_title="Metadata Generator", layout="wide")

st.markdown(
    """
<style>
    .main-title { background: #ffffff; color: #333333; padding: 15px 25px; border-radius: 8px; border: 1px solid #e0e0e0; margin-bottom: 20px; font-size: 24px; font-weight: bold; }
    .field-label { font-weight: bold; color: #333333; font-size: 15px; margin-top: 12px; margin-bottom: 2px; }
    .field-value { padding: 6px 12px; background: #ffffff; border-left: 3px solid #999999; margin-bottom: 8px; font-size: 14px; color: #333333; }
    .status-processing { background: #ffffff; border: 1px solid #999999; border-radius: 5px; padding: 10px 15px; text-align: center; font-weight: bold; color: #333333; margin: 10px 0; }
    .status-done { background: #ffffff; border: 1px solid #333333; border-radius: 5px; padding: 10px 15px; text-align: center; font-weight: bold; color: #333333; margin: 10px 0; }
    div[data-testid="stButton"] > button[kind="primary"] { background-color: #2e7d32; border-color: #2e7d32; color: #ffffff; }
    div[data-testid="stButton"] > button[kind="primary"]:hover { background-color: #1b5e20; border-color: #1b5e20; }
    div[data-testid="stButton"] > button[kind="primary"]:disabled { background-color: #bdbdbd; border-color: #bdbdbd; color: #ffffff; cursor: not-allowed; }
    /* 処理中に表示する「処理を停止する」ボタン（key="stop_button" に付く .st-key-stop_button で指定） */
    .st-key-stop_button button { background-color: #c62828; border-color: #c62828; color: #ffffff; }
    .st-key-stop_button button:hover { background-color: #8e0000; border-color: #8e0000; color: #ffffff; }
    div[data-testid="stDownloadButton"] > button { background-color: #1565c0; border-color: #1565c0; color: #ffffff; }
    div[data-testid="stDownloadButton"] > button:hover { background-color: #0d47a1; border-color: #0d47a1; }
    /* 画面幅が狭くラベルが折り返したとき、同じ行のダウンロードボタンの高さを揃える */
    div[data-testid="stHorizontalBlock"]:has(div[data-testid="stDownloadButton"]) { align-items: stretch; }
    div[data-testid="stColumn"]:has(div[data-testid="stDownloadButton"]) > div,
    div[data-testid="stColumn"]:has(div[data-testid="stDownloadButton"]) div[data-testid="stElementContainer"]:has(div[data-testid="stDownloadButton"]),
    div[data-testid="stDownloadButton"] { height: 100%; flex: 1 1 auto; }
    div[data-testid="stDownloadButton"] > button { height: 100%; }
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="main-title">社会科学メタデータ生成</div>', unsafe_allow_html=True
)

# st.file_uploader に Streamlit が出す英語表記（案内文・ボタン・サイズ超過エラー）を CSS で日本語に置き換える。
# 元の文字を font-size: 0 で隠し、::after で日本語を表示する。Streamlit 内部の DOM 構造（1.55.0 で確認）に
# 依存するため、Streamlit の更新時は表示を確認すること。
# エラー欄はサイズ超過のほかアップロード失敗時にも使われるため、どちらにも当てはまる文言にしている。
st.markdown(
    f"""
<style>
    [data-testid="stFileUploaderDropzoneInstructions"] > div > span {{ font-size: 0; }}
    [data-testid="stFileUploaderDropzoneInstructions"] > div > span:first-child::after {{ content: "ここにファイルをドラッグ＆ドロップ"; font-size: 1rem; }}
    [data-testid="stFileUploaderDropzoneInstructions"] > div > span:last-child::after {{ content: "PDFファイル・合計{MAX_TOTAL_UPLOAD_MB}MBまで"; font-size: 0.875rem; }}
    [data-testid="stFileUploaderDropzone"] button {{ font-size: 0; }}
    [data-testid="stFileUploaderDropzone"] button::after {{ content: "ファイルを選択"; font-size: 1rem; }}
    [data-testid="stFileUploaderFileErrorMessage"] {{ font-size: 0; }}
    [data-testid="stFileUploaderFileErrorMessage"]::after {{ content: "アップロードできません。ファイルサイズの上限は{MAX_TOTAL_UPLOAD_MB}MBです。"; font-size: 0.875rem; }}
</style>
""",
    unsafe_allow_html=True,
)

# type=["pdf"] を指定すると PDF 以外のファイルはフロントエンドで除外されて uploaded_files に
# 含まれず、PDF と混在させてもボタンが押せてしまう。形式チェックは UploadValidator で行う。
uploaded_files = st.file_uploader(
    "PDFファイルをアップロード",
    accept_multiple_files=True,
    help=f"複数ファイルの合計サイズは{MAX_TOTAL_UPLOAD_MB}MBまでです。",
)

# =========================
# サイドバー
# =========================
with st.sidebar:
    st.header("生成前準備")

    st.subheader("LLMモデル")
    selected_model = st.selectbox("LLMモデル：", list(MODELS.keys()), index=0)

    st.subheader("外部データの利用")
    use_oai_search = st.checkbox(
        "外部データから類似データを検索して生成に利用",
        value=False,
        help=(
            "論文のタイトルと調査名で外部リポジトリから類似のメタデータを検索し、"
            "見つかったメタデータをメタデータの生成に利用します。"
        ),
    )
    selected_repos = []
    if use_oai_search:
        # 選択肢の値は内部の名前（CSRDA など）のまま、表示だけ画面用の名前（SSJDA）にする
        selected_repos = st.multiselect(
            "検索対象リポジトリ：",
            list(OAI_REPOSITORIES.keys()),
            default=list(OAI_REPOSITORIES.keys()),
            format_func=repository_option_label,
        )
        # 事前取得で全件を取得できなかったリポジトリを選んでいる場合は、その旨を表示する（生成は止めない）
        preload_notice = build_preload_notice(oai_preload_availability, selected_repos)
        if preload_notice:
            st.warning(preload_notice)


# =========================
# メイン処理
# =========================
def _request_run():
    st.session_state.run_requested = True


def _request_stop():
    st.session_state.stop_requested = True


if uploaded_files:

    model_config = MODELS[selected_model]

    # 入力バリデーション（1件でもエラーがあれば生成を実行させない）
    validation_errors = UploadValidator(uploaded_files).validate()
    if validation_errors:
        st.error("\n".join(f"- {e}" for e in validation_errors))

    # 処理中は「メタデータ生成開始」ボタンを「処理を停止する」ボタンに差し替え、二重実行を防ぐ。
    # 「処理を停止する」ボタンを押すと Streamlit の再実行要求により実行中の処理が中断される。
    # 中断が反映されるのは次に st.* の描画を行った時点のため、処理の区切りごとに
    # _show_processing() を呼んで中断ポイントにしている（実行中の LLM 呼び出しは完了を待つ）。
    is_running = st.session_state.pop("run_requested", False)
    button_placeholder = st.empty()
    if is_running:
        button_placeholder.button(
            "処理を停止する",
            use_container_width=True,
            on_click=_request_stop,
            key="stop_button",
        )
    else:
        button_placeholder.button(
            "メタデータ生成開始",
            type="primary",
            use_container_width=True,
            disabled=bool(validation_errors),
            on_click=_request_run,
            key="run_button",
        )
    if st.session_state.pop("stop_requested", False):
        st.info("処理を停止しました。")

    if "all_results" not in st.session_state:
        st.session_state.all_results = {}
    if "all_evidence" not in st.session_state:
        st.session_state.all_evidence = {}
    # ダウンロード用ファイルの名前の共通部分（S3 に保存したファイルと同じ名前にするため、生成時に決めて残す）
    if "all_output_names" not in st.session_state:
        st.session_state.all_output_names = {}

    # 生成の開始時に実行 ID を採番し、生成記録・処理ログの作業フォルダを作成する。
    # 以降の処理ログは recorder.open_log() で書き込み、閉じた時点で S3 へ出力する（未設定時は作業フォルダのみ）。
    recorder = None
    if is_running:
        try:
            recorder = RunRecorder(
                RUN_LOG_LOCAL_DIR,
                build_run_log_store(),
                RUN_LOG_S3_METADATA_PREFIX,
                RUN_LOG_S3_LOGS_PREFIX,
            )
        except OSError:
            # 作業フォルダを作成できない場合は生成を中止する（詳細は RunRecorder が RUN_LOCAL_DIR_ERROR として記録済み）
            is_running = False
            button_placeholder.button(
                "メタデータ生成開始",
                type="primary",
                use_container_width=True,
                disabled=bool(validation_errors),
                on_click=_request_run,
                key="run_button",
            )
            st.error(
                "生成記録・処理ログの出力先フォルダを作成できないため、生成を中止しました。"
            )
        else:
            # 生成した利用者（Cognito のユーザー ID）。ALB が付けるヘッダーの署名を検証して取り出す。
            # ローカル実行などでヘッダーがない場合や、検証できない場合は None
            try:
                request_headers = st.context.headers
            except Exception:
                request_headers = None
            user_id = resolve_user_id(request_headers)
            logger.info(
                "RUN_START | run_id=%s | user_id=%s | files=%s",
                recorder.run_id,
                user_id,
                ", ".join(f.name for f in uploaded_files),
            )

    if is_running:
        status_placeholder = st.empty()

        def _show_processing():
            status_placeholder.markdown(
                '<div class="status-processing">処理中</div>', unsafe_allow_html=True
            )

        _show_processing()

        try:
            start_time = time.time()
            # トークン数は生成ごとに集計する（同時に生成した利用者の分と混ざらないようにする）
            token_tracker = TokenUsageTracker()
            llm_processor = _build_llm_processor(model_config, token_tracker)
            llm_processor.start_time = start_time

            # =======================
            # テキスト抽出
            # =======================
            text_extractor = PDFTextExtractor(uploaded_files)
            all_pdf_bytes, all_full_texts, combined_text = text_extractor.extract()

            # OCR を含めてもテキストを読み取れなかったファイル（白紙の PDF など）
            unreadable_files = text_extractor.files_without_text
            if unreadable_files and len(unreadable_files) == len(all_full_texts):
                # どのファイルからもテキストを読み取れない場合は、LLM を呼ばずに生成を中止する
                # （続けても、34 項目すべてを空のテキストから生成することになり、料金だけがかかるため）
                logger.warning(
                    "RUN_ABORTED | run_id=%s | reason=no_text | files=%s",
                    recorder.run_id,
                    ", ".join(unreadable_files),
                )
                status_placeholder.empty()
                button_placeholder.button(
                    "メタデータ生成開始",
                    type="primary",
                    use_container_width=True,
                    on_click=_request_run,
                    key="run_button",
                )
                st.error(
                    "アップロードしたPDFから文字を読み取れなかったため、生成を中止しました"
                    "（文字認識〈OCR〉でも読み取れませんでした）。"
                )
                st.stop()
            if unreadable_files:
                logger.warning(
                    "TEXT_NOT_EXTRACTED | run_id=%s | files=%s",
                    recorder.run_id,
                    ", ".join(unreadable_files),
                )
                st.warning(
                    "次のファイルからは文字を読み取れなかったため、生成には使いません："
                    + "、".join(f"「{name}」" for name in unreadable_files)
                )

            _show_processing()

            # ===========================================
            # チャンク分割 + フィールド判定（ChunkPipeline で一括実行）
            # ===========================================
            _pipeline_result = ChunkPipeline(
                all_full_texts=all_full_texts,
                llm_processor=llm_processor,
                field_groups=FIELD_GROUPS,
                batch_size=50,
                max_workers=20,
                excluded_fields=CHUNK_EXCLUDED_FIELDS,
                all_page_texts=text_extractor.all_page_texts,
            ).run()
            split_text_logs = _pipeline_result["split_text_logs"]
            file_ordered_chunks = _pipeline_result["file_ordered_chunks"]
            file_chunk_pages = _pipeline_result[
                "file_chunk_pages"
            ]  # 根拠情報のページ番号
            NUM_SPLITS = _pipeline_result["num_splits"]
            total_chunks = _pipeline_result["total_chunks"]
            all_chunks = _pipeline_result["all_chunks"]
            split_logs = _pipeline_result["split_logs"]
            llm_processor.num_splits = NUM_SPLITS

            _show_processing()

            # 調査名抽出（各PDFの先頭5000文字から。外部データの検索語に加える。対象は SURVEY_NAME_REPOS）
            SURVEY_NAME_HEAD_CHARS = 5000
            survey_names: list[str] = []
            survey_name_info = None
            if use_oai_search and SURVEY_NAME_REPOS.intersection(selected_repos):
                first_parts = []
                for uploaded_file in sorted(uploaded_files, key=lambda f: f.name):
                    # テキスト抽出で読み込んだ内容を使う。テキスト抽出はアップロードした全ファイルの内容を持ち、
                    # PDF として開けないファイルは、テキスト抽出の時点で例外になって生成を中止している
                    doc = fitz.open(
                        stream=all_pdf_bytes[uploaded_file.name], filetype="pdf"
                    )
                    raw_text = ""
                    for page in doc:
                        raw_text += page.get_text()
                        if len(raw_text) >= SURVEY_NAME_HEAD_CHARS:
                            break
                    doc.close()
                    first_parts.append(raw_text[:SURVEY_NAME_HEAD_CHARS])
                # アップロードしたファイルは 1 件以上あるため、first_parts は空にならない
                combined_first_chunk = "\n\n".join(first_parts)
                source_label = ", ".join(f.name for f in uploaded_files)
                try:
                    survey_name_info = llm_processor.extract_survey_name(
                        combined_first_chunk, source_label
                    )
                    survey_names = list(survey_name_info.get("names", []))
                except Exception as e:
                    logger.error("SURVEY_NAME_EXTRACT_ERROR | error=%s", e)
                logger.info(
                    "SURVEY_NAME | count=%d | names=%s",
                    len(survey_names),
                    "; ".join(survey_names)[:200],
                )

            # チャンク分割結果をDataFrameに変換
            # 列を明示する（チャンクが 0 件のときも列のある空の表にし、以降の列の参照で KeyError にしない。
            # 項目付与の呼び出しがすべて失敗した場合などに 0 件になる）
            chunks_df = pd.DataFrame(
                [
                    {
                        "ドキュメント内通番": c.get("doc_chunk_no", 0),
                        "ソースファイル": c.get("source_file", ""),
                        "該当項目": c["field"],
                        "テキスト": c["chunk_text"],
                        "確信度": c["confidence"],
                        "種別": "原文",
                    }
                    for c in all_chunks
                ],
                columns=[
                    "ドキュメント内通番",
                    "ソースファイル",
                    "該当項目",
                    "テキスト",
                    "確信度",
                    "種別",
                ],
            )
            # 本文は INFO 以上のログ（検証環境では CloudWatch Logs に送られる）に出さない。全文は log2_chunks.txt に書く
            logger.info("CHUNKS_DF | shape=%s", chunks_df.shape)
            logger.debug("CHUNKS_DF_ROWS |\n%s", chunks_df.to_string(max_rows=10))

            # ログ出力（フィルタ前の全チャンクを記録）
            filenames_for_log = ", ".join(f.name for f in uploaded_files)

            with recorder.open_log("log2_chunks.txt") as lf:
                lf.write(f"入力ファイル名: {filenames_for_log}\n")
                lf.write(f"チャンク総数（フィルタ前）: {len(chunks_df)}\n")
                lf.write("=" * 80 + "\n\n")
                for i, row in chunks_df.iterrows():
                    lf.write(
                        f"--- チャンク {i + 1} (ドキュメント内通番: {int(row['ドキュメント内通番'])}, 該当項目: {row['該当項目']}, 確信度: {row['確信度']:.2f}) ---\n"
                    )
                    lf.write(row["テキスト"])
                    lf.write("\n\n")

            # 「該当項目なし」と、チャンクから作らない項目（関連情報・関連文献）を除外
            before_count = len(chunks_df)
            chunks_df = chunks_df[
                ~chunks_df["該当項目"].isin(
                    ["該当項目なし", *sorted(CHUNK_EXCLUDED_FIELDS)]
                )
            ].reset_index(drop=True)
            logger.info(
                "CHUNK_FILTER | before=%d | after=%d | removed=%d",
                before_count,
                len(chunks_df),
                before_count - len(chunks_df),
            )

            _show_processing()

            # =============================
            # 統制語彙変換（該当項目のみ）
            # =============================
            vocab_rows = []
            vocab_logs = []
            vocab_final_values = (
                {}
            )  # 統制語彙項目はLLMを通さず、この値をそのままメタデータとして出力
            vocab_source_refs = (
                {}
            )  # 根拠情報: {項目名: [ChunkRef]} 統制語彙変換の元にした原文チャンク
            vocab_targets = chunks_df[
                chunks_df["該当項目"].isin(CONTROLLED_VOCABULARY.keys())
            ]
            if not vocab_targets.empty:
                # 同じ項目の確信度が最大値のチャンクテキストのみをまとめて変換
                field_combined = {}
                field_max_confidence = {}
                for field_name, group in vocab_targets.groupby("該当項目"):
                    # トピックは確信度2以上を全て使用、データタイプは確信度関係なく最大値のみ、それ以外は閾値以上の最大値のみ
                    if field_name == "トピック":
                        filtered = group[group["確信度"] >= 2]
                    elif field_name == "データタイプ":
                        filtered = group
                    else:
                        filtered = group[group["確信度"] >= CONFIDENCE_THRESHOLD]
                    if filtered.empty:
                        continue
                    if field_name == "トピック":
                        selected = filtered
                    else:
                        max_conf = filtered["確信度"].max()
                        selected = filtered[filtered["確信度"] == max_conf]
                    field_combined[field_name] = "\n---\n".join(
                        selected["テキスト"].tolist()
                    )
                    vocab_source_refs[field_name] = chunk_refs_from_df(selected)
                    field_max_confidence[field_name] = filtered["確信度"].max()

                with ThreadPoolExecutor(max_workers=5) as executor:
                    futures = {}
                    for field_name, combined in field_combined.items():
                        vocab_list = CONTROLLED_VOCABULARY[field_name]
                        future = executor.submit(
                            llm_processor.convert_to_vocab,
                            field_name,
                            combined,
                            vocab_list,
                        )
                        futures[future] = field_name

                    for future in as_completed(futures):
                        field_name = futures[future]
                        result = future.result()
                        converted = result["converted"]
                        vocab_logs.append(
                            {
                                "field": field_name,
                                "original": field_combined[field_name],
                                "prompt": result["prompt"],
                                "response": result["response"],
                                "usage": result.get("usage"),
                            }
                        )
                        if converted and converted != "該当なし":
                            vocab_final_values[field_name] = converted
                            vocab_rows.append(
                                {
                                    "ドキュメント内通番": 0,
                                    "ソースファイル": "",
                                    "該当項目": field_name,
                                    "テキスト": converted,
                                    "確信度": field_max_confidence[field_name],
                                    "種別": "変換済み",
                                }
                            )
                            logger.info(
                                "VOCAB_CONVERT | field=%s | original_chars=%d | converted=%s",
                                field_name,
                                len(field_combined[field_name]),
                                converted,
                            )

            if vocab_rows:
                vocab_df = pd.DataFrame(vocab_rows)
                chunks_df = pd.concat([chunks_df, vocab_df], ignore_index=True)
                logger.info(
                    "VOCAB_CONVERT_DONE | added=%d | total=%d",
                    len(vocab_rows),
                    len(chunks_df),
                )
                logger.warning(
                    "ELAPSED | VOCAB_CONVERT | elapsed=%.1fs", time.time() - start_time
                )
            else:
                logger.info("VOCAB_CONVERT_DONE | no conversions needed")
                logger.warning(
                    "ELAPSED | VOCAB_CONVERT | elapsed=%.1fs", time.time() - start_time
                )

            # =============================
            # チャンクを該当項目ごとにマッピング
            # =============================

            # field_chunks_map: {項目名: [ChunkRef(テキスト, 通番, ソースファイル, 確信度, 判定項目), ...]}
            field_chunks_map = {}
            for field_name, group in chunks_df.groupby("該当項目"):
                # 統制語彙がある項目は変換済みチャンクのみ使用
                if field_name in CONTROLLED_VOCABULARY:
                    group = group[group["種別"] == "変換済み"]
                # 確信度がCONFIDENCE_THRESHOLD以上のチャンクのうち、最大値のものを全て使用
                filtered = group[group["確信度"] >= CONFIDENCE_THRESHOLD]
                if not filtered.empty:
                    max_conf = filtered["確信度"].max()
                    filtered = filtered[filtered["確信度"] == max_conf]
                field_chunks_map[field_name] = chunk_refs_from_df(filtered)
            # 調査機器には調査方法の原文チャンクを使用
            method_original = chunks_df[
                (chunks_df["該当項目"] == "調査方法") & (chunks_df["種別"] == "原文")
            ]
            method_filtered = method_original[
                method_original["確信度"] >= CONFIDENCE_THRESHOLD
            ]
            if not method_filtered.empty:
                method_max = method_filtered["確信度"].max()
                method_filtered = method_filtered[
                    method_filtered["確信度"] == method_max
                ]
            field_chunks_map["調査機器"] = chunk_refs_from_df(method_filtered)

            # 調査日と対象時期は両方のチャンクを統合して共通テキストにする
            date_fields = ["調査日", "対象時期"]
            date_chunks = chunks_df[
                (chunks_df["該当項目"].isin(date_fields))
                & (chunks_df["種別"] == "原文")
            ]
            date_filtered = date_chunks[date_chunks["確信度"] >= CONFIDENCE_THRESHOLD]
            if not date_filtered.empty:
                date_max = date_filtered["確信度"].max()
                date_filtered = date_filtered[date_filtered["確信度"] == date_max]
            shared_date_items = chunk_refs_from_df(date_filtered)
            for f in date_fields:
                field_chunks_map[f] = shared_date_items

            logger.info(
                "FIELD_CHUNKS_MAP | threshold=%d | strategy=max_confidence | fields=%s",
                CONFIDENCE_THRESHOLD,
                {k: len(v) for k, v in field_chunks_map.items()},
            )

            # =============================
            # 該当項目マッチング → field_chunk_texts 構築
            # =============================
            def _build_chunk_with_context(chunk_text, doc_chunk_no, source_file):
                """マッチしたチャンクに同一ファイル内の前後2チャンクの全文を文脈として付与する。"""
                ordered = file_ordered_chunks.get(source_file, [""])
                parts = [f"【該当チャンク】\n{chunk_text}"]
                # 前方文脈（同一ファイル内、最大2チャンク）
                prev_ctx = []
                for offset in range(2, 0, -1):
                    prev_no = doc_chunk_no - offset
                    if 1 <= prev_no < len(ordered):
                        prev_ctx.append(
                            f"[前方文脈 チャンク{prev_no}]\n{ordered[prev_no]}"
                        )
                # 後方文脈（同一ファイル内、最大2チャンク）
                next_ctx = []
                for offset in range(1, 3):
                    next_no = doc_chunk_no + offset
                    if 1 <= next_no < len(ordered):
                        next_ctx.append(
                            f"[後方文脈 チャンク{next_no}]\n{ordered[next_no]}"
                        )
                if prev_ctx or next_ctx:
                    parts.append("＜前後の文脈＞")
                    parts.extend(prev_ctx)
                    parts.extend(next_ctx)
                return "\n".join(parts)

            field_chunk_texts = {}
            field_used_refs = (
                {}
            )  # 根拠情報: {項目名: [ChunkRef]} 項目抽出に渡したチャンク
            for field in METADATA_FIELDS:
                field_name = field["name"]
                matched_items = field_chunks_map.get(field_name, [])
                # 「その他のタイトル」は「タイトル」のチャンクも統合して判定に使う
                if field_name == "その他のタイトル":
                    seen = set()
                    merged = []
                    for item in field_chunks_map.get("タイトル", []) + matched_items:
                        key = (item[0], item[1], item[2])
                        if key in seen:
                            continue
                        seen.add(key)
                        merged.append(item)
                    matched_items = merged
                field_used_refs[field_name] = list(matched_items)
                if matched_items:
                    texts_with_ctx = []
                    for chunk_text, doc_no, src_file, *_ in matched_items:
                        if doc_no > 0 and src_file:
                            texts_with_ctx.append(
                                _build_chunk_with_context(chunk_text, doc_no, src_file)
                            )
                        else:
                            texts_with_ctx.append(chunk_text)
                    field_chunk_texts[field_name] = "\n\n---\n\n".join(texts_with_ctx)
                    logger.info(
                        "FIELD_MATCH | field=%s | chunks=%d",
                        field_name,
                        len(matched_items),
                    )
                else:
                    field_chunk_texts[field_name] = ""
                    logger.info(
                        "FIELD_MATCH | field=%s | chunks=0 (no match)", field_name
                    )

            metadata_obj = {}
            all_field_prompts = {}
            all_field_responses = {}
            all_field_usage = {}

            # 編集者・配布者・寄託者はテキスト内にキーワードがなければLLM呼び出しをスキップ
            KEYWORD_REQUIRED_FIELDS = {
                "編集者": ["編集"],
                "配布者": ["配布"],
                "寄託者": ["寄託"],
            }
            skipped_fields = {}  # 根拠情報: {項目名: スキップ理由}
            for fname, ftxt in list(field_chunk_texts.items()):
                if fname in KEYWORD_REQUIRED_FIELDS:
                    keywords = KEYWORD_REQUIRED_FIELDS[fname]
                    if not any(kw in ftxt for kw in keywords):
                        field_chunk_texts[fname] = ""
                        skipped_fields[fname] = (
                            "参照候補の記述にキーワード（"
                            + "・".join(f"「{kw}」" for kw in keywords)
                            + "）が含まれないため、入力文書からの生成をスキップしました。"
                        )
                        logger.info(
                            "FIELD_SKIP_NO_KEYWORD | field=%s | keywords=%s",
                            fname,
                            keywords,
                        )

            field_desc_map = {f["name"]: f["desc"] for f in METADATA_FIELDS}

            _show_processing()

            # =============================
            # Phase 1: タイトル・その他のタイトルを先に抽出
            # =============================
            PHASE1_FIELDS = ["タイトル", "その他のタイトル"]
            llm_processor.external_records = []
            llm_processor.current_survey_name = ""
            with ThreadPoolExecutor(max_workers=max(1, len(PHASE1_FIELDS))) as executor:
                phase1_futures = {
                    executor.submit(
                        llm_processor.extract_field,
                        fname,
                        field_desc_map[fname] if fname in FIELDS_WITH_DESC else "",
                        field_chunk_texts.get(fname, ""),
                    ): fname
                    for fname in PHASE1_FIELDS
                }
                for future in as_completed(phase1_futures):
                    field_name, value, prompt_text, raw_response, usage = (
                        future.result()
                    )
                    metadata_obj[field_name] = value
                    all_field_prompts[field_name] = prompt_text
                    all_field_responses[field_name] = raw_response
                    all_field_usage[field_name] = usage

            _show_processing()

            # =============================
            # OAI-PMH 外部リポジトリ検索
            # =============================
            jdcat_keyword_search_log = []
            jdcat_vector_search_log = []
            preload_bm25_search_log = []
            external_records = []  # 項目別フィルタ用の構造化レコード

            # 外部データの対象時期・調査日は "A; B" 形式を "A/B" 形式に変換
            DATE_RANGE_FIELDS = {"対象時期", "調査日"}

            def _normalize_external_fields(fields):
                normalized = {}
                for k, v in (fields or {}).items():
                    if not v:
                        continue
                    if k in DATE_RANGE_FIELDS and isinstance(v, str) and ";" in v:
                        parts = [p.strip() for p in v.split(";") if p.strip()]
                        normalized[k] = "/".join(parts) if parts else v
                    else:
                        normalized[k] = v
                return normalized

            if use_oai_search and selected_repos:
                try:
                    # 外部レコードの ``rec["fields"]`` は、JDCAT・JGSSDDS・RUDA（jpcoar）と CSRDA（oai_dc）の
                    # いずれも、日本語の項目名をキーにした dict にそろえてある前提
                    # 検索キーワード = Phase1の タイトル/その他のタイトル + LLM抽出の調査名
                    keyword_strings = []
                    seen_kw = set()
                    for field in PHASE1_FIELDS:
                        value = str(metadata_obj.get(field, "")).strip()
                        if not value or value == "該当なし":
                            continue
                        for k in value.split(";"):
                            k = k.strip()
                            if k and k not in seen_kw:
                                seen_kw.add(k)
                                keyword_strings.append(k)
                    for sname in survey_names:
                        if sname and sname not in seen_kw:
                            seen_kw.add(sname)
                            keyword_strings.append(sname)
                            logger.info(
                                "KEYWORD_FROM_SURVEY_NAME | name=%s", sname[:100]
                            )

                    # 候補プール: JDCAT + BM25 の検索結果を統合（idベースで重複除去）
                    # 各要素: {"source", "id", "title", "rec", "origin"("JDCAT"/"BM25"), 任意で "bm25_score"}
                    candidate_pool = []
                    pool_ids = set()

                    # ───── JDCAT: キーワード検索（常に実行） ─────
                    if "JDCAT" in selected_repos and keyword_strings:
                        for kw in keyword_strings:
                            hits = search_jdcat_all_pages(kw, size=JDCAT_SEARCH_SIZE)
                            records = (
                                hits_to_ddi_records(hits, source_survey=kw)
                                if hits
                                else []
                            )
                            jdcat_keyword_search_log.append(
                                {
                                    "keyword": kw,
                                    "hits": [
                                        {
                                            "id": r.get("id", ""),
                                            "title": r.get("title", ""),
                                        }
                                        for r in records
                                    ],
                                }
                            )
                            for rec in records:
                                rid = rec.get("id", "")
                                if not rid or rid in pool_ids or not rec.get("title"):
                                    continue
                                pool_ids.add(rid)
                                candidate_pool.append(
                                    {
                                        "source": "JDCAT",
                                        "origin": "JDCAT",
                                        "id": rid,
                                        "title": rec.get("title", ""),
                                        "rec": rec,
                                    }
                                )
                            logger.info(
                                "JDCAT_KEYWORD_HITS | kw=%s | hits=%d",
                                kw[:60],
                                len(records),
                            )

                    # ───── 事前取得したリポジトリ（初期の設定では JGSSDDS/RUDA/CSRDA）: BM25 検索（常に実行） ─────
                    preload_repos = [
                        r for r in selected_repos if r in OAI_PRELOAD_REPOS
                    ]
                    BM25_TOP_K_PER_QUERY = 3
                    if preload_repos:
                        preload_query_strings = list(keyword_strings)
                        if not preload_query_strings:
                            preload_query_strings = [combined_text[:500]]

                        per_query_log = []
                        for q in preload_query_strings:
                            results = oai_preloaded_store.search(
                                q,
                                repos=preload_repos,
                                limit=BM25_TOP_K_PER_QUERY,
                            )
                            per_query_log.append(
                                {
                                    "query": q,
                                    "hits": [
                                        {
                                            "id": rec.get("id", ""),
                                            "title": rec.get("title", ""),
                                            "score": float(score),
                                            "source": rec.get("source_repository", ""),
                                        }
                                        for rec, score in results
                                    ],
                                }
                            )
                            for rec, score in results:
                                rid = rec.get("id", "")
                                if not rid or rid in pool_ids or not rec.get("title"):
                                    continue
                                pool_ids.add(rid)
                                candidate_pool.append(
                                    {
                                        "source": rec.get("source_repository", "BM25"),
                                        "origin": "BM25",
                                        "id": rid,
                                        "title": rec.get("title", ""),
                                        "rec": rec,
                                        "bm25_score": float(score),
                                    }
                                )
                            logger.info(
                                "OAI_PMH_BM25_SEARCH | query=%s | hits=%d",
                                q[:80],
                                len(results),
                            )
                        preload_bm25_search_log.append(
                            {
                                "queries": preload_query_strings,
                                "per_query_hits": per_query_log,
                            }
                        )

                    # ───── 統合 LLM 再ランキング（JDCAT + BM25 候補プールから上位 N 件） ─────
                    EXTERNAL_TOP_N = 1
                    rerank_result = {"selections": [], "prompt": "", "response": ""}
                    if candidate_pool:
                        rerank_result = llm_processor.rerank_external_records(
                            survey_names=keyword_strings or [combined_text[:200]],
                            candidates=candidate_pool,
                            top_n=EXTERNAL_TOP_N,
                        )
                        selections = rerank_result.get("selections", [])

                        top_hits = []
                        seen_top_ids = set()
                        for rank, sel in enumerate(selections, 1):
                            idx = sel.get("idx")
                            if idx is None or idx < 0 or idx >= len(candidate_pool):
                                continue
                            cand = candidate_pool[idx]
                            rec = cand["rec"]
                            # ID のないレコードは候補プールに入れないため、rid は空にならない
                            rid = cand["id"]
                            if rid in seen_top_ids:
                                continue
                            seen_top_ids.add(rid)
                            source = cand["source"]
                            rec_title = cand["title"]
                            reason = sel.get("reason", "")
                            top_hits.append(
                                {
                                    "id": rid,
                                    "title": rec_title,
                                    "source": source,
                                    "origin": cand["origin"],
                                    "rank": rank,
                                    "reason": reason,
                                }
                            )
                            rec_fields = _normalize_external_fields(
                                rec.get("fields") or {}
                            )
                            external_records.append(
                                {
                                    "source": source,
                                    "record_id": rid,
                                    "title": rec_title,
                                    "label": f"タイトル: {rec_title[:80]}",
                                    # 参照した外部データの URL（OAI-PMH の GetRecord）と、レコードの URI（DOI など。あれば）
                                    "url": oai_getrecord_url(source, rid),
                                    "uri": str(rec_fields.get("URI") or ""),
                                    "fields": rec_fields,
                                }
                            )
                            logger.info(
                                "EXTERNAL_LLM_RERANK | rank=%d | source=%s | id=%s | title=%s | reason=%s",
                                rank,
                                source,
                                rid,
                                rec_title[:60],
                                reason[:80],
                            )
                        jdcat_vector_search_log.append(
                            {
                                "query": ", ".join(keyword_strings),
                                "candidate_pool_size": len(candidate_pool),
                                "top_hits": top_hits,
                                "llm_prompt": rerank_result.get("prompt", ""),
                                "llm_response": rerank_result.get("response", ""),
                                "usage": rerank_result.get("usage"),
                            }
                        )
                except Exception as e:
                    logger.error("OAI_PMH_SEARCH_ERROR | error=%s", e)

            # =============================
            # 外部レコードから URI・関連情報・トピック 用の値を準備
            #   - 関連情報    : LLMを使わず、外部データのタイトル+URIから直接生成
            #   - URI/トピック: Phase 2 のLLM抽出結果と外部データの値をマージする（後段で実施）
            # =============================
            EXTERNAL_DERIVED_FIELDS = {"関連情報"}
            external_uri_parts: list[str] = []
            external_rel_parts: list[str] = []
            external_topic_parts: list[str] = []
            for r in external_records:
                f = r.get("fields") or {}
                ext_title = (f.get("タイトル") or "").strip()
                uri_raw = (f.get("URI") or "").strip()
                topic_raw = (f.get("トピック") or "").strip()
                if uri_raw:
                    for u in (s.strip() for s in uri_raw.split(";")):
                        if not u:
                            continue
                        if u not in external_uri_parts:
                            external_uri_parts.append(u)
                        if ext_title:
                            entry = f"{ext_title} ({u})"
                            if entry not in external_rel_parts:
                                external_rel_parts.append(entry)
                if topic_raw:
                    for t in (s.strip() for s in topic_raw.split(";")):
                        if t and t not in external_topic_parts:
                            external_topic_parts.append(t)
            metadata_obj["関連情報"] = (
                "; ".join(external_rel_parts) if external_rel_parts else "該当なし"
            )
            all_field_prompts["関連情報"] = (
                "(LLM未使用 / 外部リポジトリ取得データから生成)"
            )
            all_field_responses["関連情報"] = metadata_obj["関連情報"]
            all_field_usage["関連情報"] = None
            logger.info(
                "EXTERNAL_DERIVED | 関連情報=%s | external_uri_count=%d | external_topic_count=%d",
                metadata_obj["関連情報"][:120],
                len(external_uri_parts),
                len(external_topic_parts),
            )

            _show_processing()

            # =============================
            # Phase 2: タイトル以外のフィールドを並列抽出（外部リポジトリ例を背景に使う）
            # =============================
            llm_processor.external_records = external_records
            # Phase 1 で生成したタイトル/その他のタイトルを「調査名」としてプロンプトに渡し、
            # 複数の参考例から対応する調査を識別する手がかりにする
            phase1_title = str(metadata_obj.get("タイトル", "")).strip()
            phase1_other_title = str(metadata_obj.get("その他のタイトル", "")).strip()
            survey_name_values = []
            if phase1_title and phase1_title != "該当なし":
                survey_name_values.append(phase1_title)
            if phase1_other_title and phase1_other_title != "該当なし":
                for v in phase1_other_title.split(";"):
                    v = v.strip()
                    if v and v not in survey_name_values:
                        survey_name_values.append(v)
            llm_processor.current_survey_name = "\n".join(survey_name_values)
            remaining_field_texts = {
                k: v
                for k, v in field_chunk_texts.items()
                if k not in PHASE1_FIELDS and k not in EXTERNAL_DERIVED_FIELDS
            }
            with ThreadPoolExecutor(max_workers=EXTRACT_MAX_WORKERS) as executor:
                futures = {
                    executor.submit(
                        llm_processor.extract_field,
                        fname,
                        field_desc_map[fname] if fname in FIELDS_WITH_DESC else "",
                        ftxt,
                    ): fname
                    for fname, ftxt in remaining_field_texts.items()
                }
                for future in as_completed(futures):
                    field_name, value, prompt_text, raw_response, usage = (
                        future.result()
                    )
                    metadata_obj[field_name] = value
                    all_field_prompts[field_name] = prompt_text
                    all_field_responses[field_name] = raw_response
                    all_field_usage[field_name] = usage

            # URI / トピック: LLM抽出結果に外部レコードの値をマージ
            def _merge_with_external(
                field_name: str, external_parts: list[str]
            ) -> None:
                llm_value = str(metadata_obj.get(field_name, "")).strip()
                merged: list[str] = []
                if llm_value and llm_value != "該当なし":
                    for v in (s.strip() for s in llm_value.split(";")):
                        if v and v not in merged:
                            merged.append(v)
                for v in external_parts:
                    if v not in merged:
                        merged.append(v)
                metadata_obj[field_name] = "; ".join(merged) if merged else "該当なし"
                logger.info(
                    "FIELD_MERGE | field=%s | llm=%s | external=%d | merged=%s",
                    field_name,
                    llm_value[:80],
                    len(external_parts),
                    metadata_obj[field_name][:120],
                )

            # 根拠情報用に統合前の LLM 生成値を保持
            pre_merge_values = {f: metadata_obj.get(f, "") for f in ("URI", "トピック")}
            _merge_with_external("URI", external_uri_parts)
            _merge_with_external("トピック", external_topic_parts)

            # 「その他のタイトル」が「タイトル」と重複している値を除去
            title_value = str(metadata_obj.get("タイトル", "")).strip()
            other_title_value = str(metadata_obj.get("その他のタイトル", "")).strip()
            if title_value and other_title_value:
                other_titles = [
                    t.strip() for t in other_title_value.split(";") if t.strip()
                ]
                filtered = [t for t in other_titles if t != title_value]
                if not filtered:
                    metadata_obj["その他のタイトル"] = "該当なし"
                    logger.info(
                        "OTHER_TITLE_DEDUP | all duplicates removed (title=%s)",
                        title_value[:60],
                    )
                elif len(filtered) != len(other_titles):
                    metadata_obj["その他のタイトル"] = "; ".join(filtered)
                    logger.info(
                        "OTHER_TITLE_DEDUP | removed duplicates of title=%s",
                        title_value[:60],
                    )

            # ── ファイル①: 設定パラメータログ ──
            token_usage = token_tracker.snapshot()
            total_cost_usd, cost_breakdown = calculate_cost(token_usage)
            _total_cost_by_purpose, purpose_breakdown = calculate_cost_by_purpose(
                token_usage
            )
            # 用途は KNOWN_PURPOSES の順で並べ、未知の purpose があれば末尾に追加
            ordered_purposes = [p for p in KNOWN_PURPOSES if p in purpose_breakdown]
            for p in purpose_breakdown.keys():
                if p not in ordered_purposes:
                    ordered_purposes.append(p)
            with recorder.open_log("log1_settings.txt") as lf:
                lf.write(f"LLMモデル: {selected_model} ({model_config['model_id']})\n")
                lf.write(
                    "テキスト抽出方法: PyMuPDF（テキスト層がない・文字化けしているファイルは OCR）\n"
                )
                lf.write(
                    f"チャンク分割方法: 句点（。）で分割（句点がない場合は改行。LLM 未使用。{NUM_SPLITS}ファイル）\n"
                )
                lf.write("検索方法: ベクトル検索なし（該当項目マッチング）\n")
                lf.write(f"入力ファイル名: {filenames_for_log}\n")
                lf.write(f"チャンク数: {total_chunks}\n")
                lf.write("\n" + "=" * 40 + "\n")
                lf.write("【LLM トークン使用量・料金（モデル別）】\n")
                lf.write("=" * 40 + "\n")
                total_input = sum(b["input_tokens"] for b in cost_breakdown.values())
                total_output = sum(b["output_tokens"] for b in cost_breakdown.values())
                total_cache_write = sum(
                    b["cache_write_tokens"] for b in cost_breakdown.values()
                )
                total_cache_read = sum(
                    b["cache_read_tokens"] for b in cost_breakdown.values()
                )
                total_calls = sum(b["calls"] for b in cost_breakdown.values())
                # 入力トークンはキャッシュ以外の分。キャッシュの書き込み・読み込みは別に示し、入力料金にはそれらの料金も含める
                for model_id, b in cost_breakdown.items():
                    lf.write(f"\n[{model_id}]\n")
                    lf.write(f"  呼び出し回数: {b['calls']}\n")
                    lf.write(
                        f"  入力トークン（キャッシュ以外）: {b['input_tokens']:,}\n"
                    )
                    lf.write(
                        f"  キャッシュ書き込みトークン: {b['cache_write_tokens']:,}\n"
                    )
                    lf.write(
                        f"  キャッシュ読み込みトークン: {b['cache_read_tokens']:,}\n"
                    )
                    lf.write(f"  出力トークン: {b['output_tokens']:,}\n")
                    lf.write(
                        f"  入力料金（キャッシュを含む）: ${b['input_cost_usd']:.4f}\n"
                    )
                    lf.write(f"  出力料金: ${b['output_cost_usd']:.4f}\n")
                    lf.write(f"  小計: ${b['total_cost_usd']:.4f}\n")
                lf.write("\n" + "=" * 40 + "\n")
                lf.write("【LLM トークン使用量・料金（用途別）】\n")
                lf.write("=" * 40 + "\n")
                for p in ordered_purposes:
                    b = purpose_breakdown[p]
                    label = PURPOSE_LABELS.get(p, p)
                    lf.write(f"\n[{label} (purpose={p})]\n")
                    lf.write(f"  呼び出し回数: {b['calls']}\n")
                    lf.write(
                        f"  入力トークン（キャッシュ以外）: {b['input_tokens']:,}\n"
                    )
                    lf.write(
                        f"  キャッシュ書き込みトークン: {b['cache_write_tokens']:,}\n"
                    )
                    lf.write(
                        f"  キャッシュ読み込みトークン: {b['cache_read_tokens']:,}\n"
                    )
                    lf.write(f"  出力トークン: {b['output_tokens']:,}\n")
                    lf.write(
                        f"  入力料金（キャッシュを含む）: ${b['input_cost_usd']:.4f}\n"
                    )
                    lf.write(f"  出力料金: ${b['output_cost_usd']:.4f}\n")
                    lf.write(f"  小計: ${b['total_cost_usd']:.4f}\n")
                    if len(b.get("by_model") or {}) > 1:
                        for mid, mb in b["by_model"].items():
                            lf.write(
                                f"    └ {mid}: calls={mb['calls']}, "
                                f"in={mb['input_tokens']:,}, out={mb['output_tokens']:,}, "
                                f"$={mb['total_cost_usd']:.4f}\n"
                            )
                lf.write("\n" + "-" * 40 + "\n")
                lf.write(f"合計呼び出し回数: {total_calls}\n")
                lf.write(f"合計入力トークン（キャッシュ以外）: {total_input:,}\n")
                lf.write(f"合計キャッシュ書き込みトークン: {total_cache_write:,}\n")
                lf.write(f"合計キャッシュ読み込みトークン: {total_cache_read:,}\n")
                lf.write(f"合計出力トークン: {total_output:,}\n")
                lf.write(f"合計料金: ${total_cost_usd:.4f} USD\n")
            logger.info(
                "LLM_COST | run_id=%s | total_calls=%d | input_tokens=%d | output_tokens=%d | "
                "cache_write_tokens=%d | cache_read_tokens=%d | total_cost_usd=%.4f",
                recorder.run_id,
                total_calls,
                total_input,
                total_output,
                total_cache_write,
                total_cache_read,
                total_cost_usd,
            )
            for p, b in purpose_breakdown.items():
                logger.info(
                    "LLM_COST_BY_PURPOSE | run_id=%s | purpose=%s | calls=%d | input=%d | output=%d | "
                    "cache_write=%d | cache_read=%d | cost_usd=%.4f",
                    recorder.run_id,
                    p,
                    b["calls"],
                    b["input_tokens"],
                    b["output_tokens"],
                    b["cache_write_tokens"],
                    b["cache_read_tokens"],
                    b["total_cost_usd"],
                )

            # ── ファイル③: 該当項目マッチング結果 ──
            with recorder.open_log("log3_field_matching.txt") as lf:
                for field in METADATA_FIELDS:
                    field_name = field["name"]
                    matched = field_chunks_map.get(field_name, [])
                    lf.write(f"【項目: {field_name}】 マッチ数: {len(matched)}\n")
                    for rank, (chunk_text, doc_no, src_file, *_) in enumerate(
                        matched, 1
                    ):
                        lf.write(
                            f"  チャンク {rank} (通番{doc_no}, {src_file}): {chunk_text[:200]}\n"
                        )
                    lf.write("=" * 80 + "\n\n")

            # ── ファイル④: LLMプロンプト ──
            with recorder.open_log("log4_llm_prompt.txt") as lf:
                for field in METADATA_FIELDS:
                    field_name = field["name"]
                    llm_prompt = all_field_prompts.get(field_name, "")
                    usage = all_field_usage.get(field_name)
                    lf.write(f"【項目: {field_name}】 {_format_usage(usage)}\n")
                    lf.write("-" * 40 + "\n")
                    lf.write("【プロンプト】\n")
                    lf.write(llm_prompt)
                    lf.write("\n" + "-" * 40 + "\n")
                    lf.write("【LLM生レスポンス】\n")
                    raw_resp = all_field_responses.get(field_name, "")
                    lf.write(raw_resp if raw_resp else "(空)")
                    lf.write("\n" + "-" * 40 + "\n")
                    lf.write("【抽出結果】\n")
                    answer = metadata_obj.get(field_name, "")
                    lf.write(str(answer) if answer else "(空)")
                    lf.write("\n" + "=" * 80 + "\n\n")

            # ── ファイル⑤: チャンク分割LLMプロンプト（Step1: テキスト分割 + Step2: 項目付与） ──
            with recorder.open_log("log5_split_prompt.txt") as lf:
                lf.write("=" * 80 + "\n")
                lf.write("Step 1: テキスト分割\n")
                lf.write("=" * 80 + "\n\n")
                for idx in range(NUM_SPLITS):
                    log_entry = split_text_logs.get(idx, {"prompt": "", "response": ""})
                    prompt_text = log_entry["prompt"]
                    resp_text = log_entry["response"]
                    # Step1 は機械的分割 (LLM未使用)
                    lf.write(
                        f"【テキスト分割 {idx + 1}/{NUM_SPLITS}】 (LLM未使用 / 句点分割)\n"
                    )
                    lf.write("-" * 40 + "\n")
                    lf.write("【プロンプト】\n")
                    lf.write(prompt_text)
                    lf.write("\n" + "-" * 40 + "\n")
                    lf.write("【回答】\n")
                    lf.write(resp_text if resp_text else "(空)")
                    lf.write("\n" + "=" * 80 + "\n\n")
                lf.write("=" * 80 + "\n")
                lf.write("Step 2: 項目付与\n")
                lf.write("=" * 80 + "\n\n")
                for key in sorted(split_logs.keys()):
                    idx, group_name, batch_start = key
                    log_entry = split_logs[key]
                    prompt_text = log_entry["prompt"]
                    resp_text = log_entry["response"]
                    usage = log_entry.get("usage")
                    lf.write(
                        f"【項目付与 split={idx + 1}/{NUM_SPLITS} | グループ: {group_name} | "
                        f"バッチ開始: {batch_start}】 {_format_usage(usage)}\n"
                    )
                    lf.write("-" * 40 + "\n")
                    lf.write("【プロンプト】\n")
                    lf.write(prompt_text)
                    lf.write("\n" + "-" * 40 + "\n")
                    lf.write("【回答】\n")
                    lf.write(resp_text if resp_text else "(空)")
                    lf.write("\n" + "=" * 80 + "\n\n")

            # ── ファイル⑥: 統制語彙変換LLMプロンプト ──
            with recorder.open_log("log6_vocab_prompt.txt") as lf:
                for i, vlog in enumerate(vocab_logs, 1):
                    prompt_text = vlog["prompt"]
                    usage = vlog.get("usage")
                    lf.write(
                        f"【変換 {i}】 項目: {vlog['field']} | 元テキスト: {vlog['original'][:100]} | "
                        f"{_format_usage(usage)}\n"
                    )
                    lf.write("-" * 40 + "\n")
                    lf.write("【プロンプト】\n")
                    lf.write(prompt_text)
                    lf.write("\n" + "-" * 40 + "\n")
                    lf.write("【回答】\n")
                    lf.write(vlog["response"] if vlog["response"] else "(空)")
                    lf.write("\n" + "=" * 80 + "\n\n")

            # ── ファイル⑦: 外部データの検索（JDCAT のキーワード検索・BM25 検索・再ランキング） ──
            with recorder.open_log("log7_jdcat_search.txt") as lf:
                lf.write(f"入力ファイル名: {filenames_for_log}\n")
                lf.write("=" * 80 + "\n\n")
                lf.write("[キーワード検索 (JDCAT)]\n\n")
                if jdcat_keyword_search_log:
                    for entry in jdcat_keyword_search_log:
                        lf.write(f"キーワード: {entry['keyword']}\n")
                        lf.write(f"ヒット数: {len(entry['hits'])}\n")
                        for i, h in enumerate(entry["hits"], 1):
                            lf.write(f"  {i}. id={h['id']} | title={h['title']}\n")
                        lf.write("\n")
                else:
                    lf.write("(キーワード検索は実行されませんでした)\n\n")
                lf.write("=" * 80 + "\n\n")
                lf.write(f"[BM25検索 ({PRELOAD_REPOS_LABEL})]\n\n")
                if preload_bm25_search_log:
                    for entry in preload_bm25_search_log:
                        queries = entry.get("queries") or []
                        lf.write(f"使用クエリ数: {len(queries)}\n")
                        for q in queries:
                            lf.write(f"  - {q}\n")
                        # 検索語は 1 つ以上あり（なければ文書の先頭を使う）、検索語ごとに記録するため空にならない
                        lf.write("各クエリのヒット:\n")
                        for h in entry["per_query_hits"]:
                            hits_list = h.get("hits") or []
                            lf.write(
                                f"  - query={h['query'][:60]} | hits={len(hits_list)}\n"
                            )
                            for hit in hits_list:
                                lf.write(
                                    f"      [{hit.get('source','')}] score={hit.get('score',0):.4f} "
                                    f"| id={hit.get('id','')} | title={hit.get('title','')[:80]}\n"
                                )
                        lf.write("\n")
                else:
                    lf.write("(BM25検索は実行されませんでした)\n\n")
                lf.write("=" * 80 + "\n\n")
                lf.write(f"[統合LLM再ランキング ({RERANK_REPOS_LABEL})]\n\n")
                if jdcat_vector_search_log:
                    for entry in jdcat_vector_search_log:
                        lf.write(f"判定に使用した調査名候補: {entry['query']}\n")
                        # 再ランキングの記録には、必ず候補プールのサイズを入れている
                        lf.write(
                            f"候補プールのサイズ: {entry['candidate_pool_size']}\n"
                        )
                        hits = entry.get("top_hits") or []
                        if hits:
                            lf.write(f"LLMが選出した上位{len(hits)}件:\n")
                            for h in hits:
                                rank = h.get("rank", "-")
                                lf.write(
                                    f"  {rank}. [{h.get('origin','')}/{h.get('source','')}] id={h['id']}\n"
                                )
                                lf.write(f"     title={h['title']}\n")
                                reason = h.get("reason", "")
                                if reason:
                                    lf.write(f"     reason={reason}\n")
                        else:
                            lf.write("上位件: なし\n")
                        llm_prompt = entry.get("llm_prompt", "")
                        llm_response = entry.get("llm_response", "")
                        if llm_prompt:
                            usage = entry.get("usage")
                            lf.write(f"LLM使用量: {_format_usage(usage)}\n")
                            lf.write("-" * 40 + "\n")
                            lf.write("【LLMプロンプト】\n")
                            lf.write(llm_prompt)
                            lf.write("\n" + "-" * 40 + "\n")
                            lf.write("【LLM回答】\n")
                            lf.write(llm_response if llm_response else "(空)")
                            lf.write("\n")
                        lf.write("\n")
                else:
                    lf.write(
                        "(候補プールが空のため、再ランキングは実行されませんでした)\n\n"
                    )

            # ── ファイル⑧: 調査名抽出（機械的 or LLM） ──
            with recorder.open_log("log8_survey_name.txt") as lf:
                lf.write(f"入力ファイル名: {filenames_for_log}\n")
                lf.write("=" * 80 + "\n\n")
                if survey_name_info:
                    method_label = {
                        "mechanical": "機械的抽出（「調査名」ラベルを検出）",
                        "llm": "LLM抽出（機械的抽出不可のためフォールバック）",
                        "not_found": "LLM抽出（機械的抽出不可のためフォールバック。LLM の回答は「該当なし」）",
                        "fallback": "抽出失敗（入力先頭200文字をフォールバック）",
                    }.get(
                        survey_name_info.get("method", ""),
                        survey_name_info.get("method", ""),
                    )
                    names_list = survey_name_info.get("names", [])
                    lf.write(f"抽出方法: {method_label}\n")
                    lf.write(f"抽出件数: {len(names_list)}\n")
                    if names_list:
                        lf.write("抽出結果:\n")
                        for n in names_list:
                            lf.write(f"  - {n}\n")
                    else:
                        lf.write("抽出結果: (なし)\n")
                    lf.write("-" * 40 + "\n")
                    lf.write(
                        f"【入力テキスト（各ファイルの先頭{SURVEY_NAME_HEAD_CHARS}文字を結合）】\n"
                    )
                    lf.write(survey_name_info.get("input", ""))
                    lf.write("\n" + "-" * 40 + "\n")
                    if survey_name_info.get("prompt"):
                        lf.write(
                            f"LLM使用量: {_format_usage(survey_name_info.get('usage'))}\n"
                        )
                        lf.write("-" * 40 + "\n")
                        lf.write("【LLMプロンプト】\n")
                        lf.write(survey_name_info["prompt"])
                        lf.write("\n" + "-" * 40 + "\n")
                        lf.write("【LLM回答】\n")
                        lf.write(survey_name_info.get("response") or "(空)")
                        lf.write("\n")
                else:
                    lf.write(
                        "(調査名抽出は実行されませんでした。外部データの利用がOFFか、"
                        "JDCAT・CSRDA（SSJDA）のいずれも選択されていません)\n"
                    )

            # LLM応答を結果リストに変換
            results = []
            for field in METADATA_FIELDS:
                value = metadata_obj.get(field["name"], "")
                if value is None:
                    value = ""
                results.append(
                    {
                        "no": field["no"],
                        "name": field["name"],
                        "ddi": field["ddi"],
                        "value": str(value),
                    }
                )

            # ── ダウンロード用ファイル（CSV・TSV・JSON）を作業フォルダに保存し、S3 へ出力する ──
            # 画面のダウンロードと同じ内容・同じ名前にする（OutputWriter.build_output_files）。
            # 保存・出力に失敗しても、生成結果の表示とダウンロードは続ける
            output_base = output_base_name([f.name for f in uploaded_files])
            try:
                for out in OutputWriter.build_output_files(results, output_base):
                    recorder.save_output(out.name, out.data, out.content_type)
            except Exception as e:
                logger.exception(
                    "OUTPUT_FILES_ERROR | run_id=%s | error=%s", recorder.run_id, e
                )

            logger.info(
                "METADATA_EXTRACTION_COMPLETE | run_id=%s | elapsed_seconds=%.2f",
                recorder.run_id,
                time.time() - start_time,
            )
            status_placeholder.markdown(
                '<div class="status-done">処理完了</div>', unsafe_allow_html=True
            )
            button_placeholder.button(
                "メタデータ生成開始",
                type="primary",
                use_container_width=True,
                on_click=_request_run,
                key="run_button_after_done",
            )

            filenames = ", ".join(f.name for f in uploaded_files)
            st.session_state.all_results[filenames] = results
            st.session_state.all_output_names[filenames] = output_base

            # ── 根拠情報: 各項目の参照箇所を構築し、生成記録（管理者向け JSON）を保存 ──
            try:
                selected_external = []
                uri_by_record = {r["record_id"]: r["uri"] for r in external_records}
                for entry in jdcat_vector_search_log:
                    for h in entry.get("top_hits") or []:
                        selected_external.append(
                            {
                                "source": h.get("source", ""),
                                "record_id": h.get("id", ""),
                                "title": h.get("title", ""),
                                "url": oai_getrecord_url(
                                    h.get("source", ""), h.get("id", "")
                                ),
                                "uri": uri_by_record.get(h.get("id", ""), ""),
                                "origin": h.get("origin", ""),
                                "rank": h.get("rank"),
                                "reason": h.get("reason", ""),
                            }
                        )
                run_info = EvidenceBuilder.build_run_info(
                    run_id=recorder.run_id,
                    user_id=user_id,
                    model={
                        "label": selected_model,
                        "model_id": model_config["model_id"],
                    },
                    pdf_bytes=all_pdf_bytes,
                    page_counts={
                        k: len(v) for k, v in text_extractor.all_page_texts.items()
                    },
                    template_files=describe_template_files(REPO_ROOT, TEMPLATE_FILES),
                    external_search={
                        "enabled": bool(use_oai_search),
                        "repositories": list(selected_repos),
                        "queries": [
                            e.get("query", "") for e in jdcat_vector_search_log
                        ],
                        "selected_records": selected_external,
                    },
                    settings={
                        "confidence_threshold": CONFIDENCE_THRESHOLD,
                        "output": recorder.output_info(),
                    },
                )
                evidence = EvidenceBuilder(
                    metadata_fields=METADATA_FIELDS,
                    values=metadata_obj,
                    field_refs=field_used_refs,
                    skipped_fields=skipped_fields,
                    vocab_sources=vocab_source_refs,
                    vocab_converted=vocab_final_values,
                    external_records=external_records,
                    external_derived_fields=EXTERNAL_DERIVED_FIELDS,
                    merged_external={
                        "URI": external_uri_parts,
                        "トピック": external_topic_parts,
                    },
                    pre_merge_values=pre_merge_values,
                    file_ordered_chunks=file_ordered_chunks,
                    file_chunk_pages=file_chunk_pages,
                    llm_logs={
                        name: {
                            "prompt": all_field_prompts.get(name, ""),
                            "response": all_field_responses.get(name, ""),
                            "usage": all_field_usage.get(name),
                        }
                        for name in all_field_prompts
                    },
                ).build(run_info)
                # 作業フォルダに保存し、S3 へ出力する（S3 への出力の失敗は RunRecorder 内で記録し、画面表示は続ける）
                recorder.save_evidence(evidence)
                st.session_state.all_evidence[filenames] = EvidenceBuilder.for_display(
                    evidence
                )
            except Exception as e:
                logger.exception(
                    "EVIDENCE_BUILD_ERROR | run_id=%s | error=%s", recorder.run_id, e
                )
                # 生成記録を作成できなかった場合は根拠情報表示欄を表示しない
                # （同じファイルで以前に生成した根拠情報が残っていると、今回の結果に対して表示されてしまう）
                st.session_state.all_evidence.pop(filenames, None)

            logger.info(
                "RUN_END | run_id=%s | local_dir=%s | s3_bucket=%s | uploaded=%d | failed=%s",
                recorder.run_id,
                recorder.local_dir,
                recorder.s3_bucket,
                len(recorder.uploaded_keys()),
                recorder.failed_uploads(),
            )
        except Exception as e:
            # 生成中の想定外の例外。利用者には詳細（スタックトレース、サーバー内のパス、モデル ID など）を見せず、
            # 実行 ID だけを示す。詳細は実行ログに残す（.streamlit/config.toml の showErrorDetails = "none" と併せて）。
            # 「処理を停止する」や st.stop() による中断（StopException など）は BaseException の派生のため、ここでは捕捉しない
            logger.exception("RUN_ERROR | run_id=%s | error=%s", recorder.run_id, e)
            status_placeholder.empty()
            button_placeholder.button(
                "メタデータ生成開始",
                type="primary",
                use_container_width=True,
                on_click=_request_run,
                key="run_button",
            )
            # 同じファイルで以前に生成した結果が残っていると、今回の結果と取り違えるおそれがあるため消す
            failed_filenames = ", ".join(f.name for f in uploaded_files)
            st.session_state.all_results.pop(failed_filenames, None)
            st.session_state.all_evidence.pop(failed_filenames, None)
            st.error(
                "処理中にエラーが発生したため、生成を中止しました。時間をおいて、もう一度お試しください。"
                f"解決しない場合は、管理者に次の実行IDをお知らせください：{recorder.run_id}"
            )

    # ══════════════════════════════════════════════
    # 結果表示
    # ══════════════════════════════════════════════
    for filename, results in st.session_state.get("all_results", {}).items():
        st.markdown(f"---\n### {filename}")

        base_name = st.session_state.get("all_output_names", {}).get(
            filename
        ) or output_base_name(filename.split(", "))
        # S3 に保存したファイルと同じ内容・名前（CSV は BOM 付き、TSV・JSON は BOM なしの UTF-8）
        csv_file, tsv_file, json_file = OutputWriter.build_output_files(
            results, base_name
        )
        # ボタン名は Markdown として描画されるため、行末スペース2つ＋改行で「でダウンロード」を2行目に送る
        col_csv, col_tsv, col_json = st.columns(3)
        with col_csv:
            st.download_button(
                "CSV  \nでダウンロード",
                data=csv_file.data,
                file_name=csv_file.name,
                mime=csv_file.mime,
                use_container_width=True,
                key=f"download_csv_{filename}",
            )
        with col_tsv:
            # WEKO3 一括登録用（JDCat(22)）
            st.download_button(
                "TSV(JAIRO Cloud形式)  \nでダウンロード",
                data=tsv_file.data,
                file_name=tsv_file.name,
                mime=tsv_file.mime,
                use_container_width=True,
                key=f"download_tsv_{filename}",
            )
        with col_json:
            # CDIF Core 1.1 準拠の JSON-LD
            st.download_button(
                "JSON(CDIF形式)  \nでダウンロード",
                data=json_file.data,
                file_name=json_file.name,
                mime=json_file.mime,
                use_container_width=True,
                key=f"download_json_{filename}",
            )

        for r in results:
            st.markdown(
                f'<div class="field-label">{html.escape(r["name"])}：</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="field-value">{html.escape(r["value"])}</div>',
                unsafe_allow_html=True,
            )
            field_evidence = find_field_evidence(
                st.session_state.get("all_evidence", {}).get(filename), r["name"]
            )
            if field_evidence:
                with st.expander("根拠情報"):
                    # evidence_to_html 内で LLM/PDF 由来のテキストはすべて html.escape 済み
                    st.markdown(
                        evidence_to_html(field_evidence), unsafe_allow_html=True
                    )
