import os
import re

from metadata_support.ddi_schema import build_field_groups, build_metadata_fields
from metadata_support.app.custom.paths import REPO_ROOT, default_home_dir, default_oai_db_base_path
from metadata_support.app.custom.run_log import RunLogStore, S3RunLogStore

# 作業ディレクトリ（生成記録・処理ログと、外部リポジトリのレコードの保存先の基準）。決め方は paths.py を参照
# - METADATA_SUPPORT_HOME: 作業ディレクトリ。未設定（空）の場合はリポジトリのルート（REPO_ROOT）
# - OAI_DB_PATH: 外部リポジトリのレコードの保存先。未設定（空）の場合は {作業ディレクトリ}/oai_repo_db
HOME_DIR = default_home_dir()
OAI_DB_BASE_PATH = default_oai_db_base_path(HOME_DIR)

# 生成記録（evidence.json）に「テンプレートファイル」として記録するファイル（区分, リポジトリのルートからの相対パス）。
# 生成のたびに、パス・サイズ・SHA-256 を記録し、どの版で生成したかを特定できるようにする。
# - 項目定義: codebook.xsd（DDI-Codebook 2.5 のスキーマ。項目の説明文の元）と、そこから作った説明文・項目グループ。
#   codebook.xsd は、説明文を作り直すかの判定（ddi_schema.runtime の codebook.xsd との更新日時の比較）に
#   使われないよう、input_documents/def_item ではなく input_documents/codebook に置いている
# - プロンプト: LLM に渡すプロンプトを組み立てるソースファイル
# - 変換用テンプレート: TSV（WEKO3）の見出し行の雛形と、トピックの対応表
TEMPLATE_FILES = [
    ("項目定義", "input_documents/codebook/codebook.xsd"),
    ("項目定義", "input_documents/def_item/ddi_descriptions_ja.json"),
    ("項目定義", "input_documents/def_item/ddi_field_groups.json"),
    ("プロンプト", "metadata_support/src/metadata_support/app/custom/llm.py"),
    ("プロンプト", "metadata_support/src/metadata_support/extract/basic_extractor.py"),
    ("変換用テンプレート", "input_documents/def_item/weko_jdcat22_template.tsv"),
    ("変換用テンプレート", "input_documents/def_item/cessda_topic_map.csv"),
]

# 生成記録・処理ログの出力先（環境変数で上書きする）
# - RUN_LOG_LOCAL_DIR: 作業フォルダの親フォルダ（直下に実行 ID のフォルダを作成する）
# - RUN_LOG_S3_BUCKET: 出力先の S3 バケット名。未設定（空）の場合は S3 へ出力せず、作業フォルダにのみ出力する
# - RUN_LOG_S3_REGION: 上記バケットのリージョン
RUN_LOG_LOCAL_DIR = os.environ.get("RUN_LOG_LOCAL_DIR") or f"{HOME_DIR}/output"
RUN_LOG_S3_BUCKET = os.environ.get("RUN_LOG_S3_BUCKET", "").strip()
RUN_LOG_S3_REGION = os.environ.get("RUN_LOG_S3_REGION") or "ap-northeast-1"
# S3 のキーの先頭（生成記録と処理ログを別のプレフィックスで管理する）
RUN_LOG_S3_METADATA_PREFIX = "metadata"
RUN_LOG_S3_LOGS_PREFIX = "logs/process"


def build_run_log_store() -> RunLogStore | None:
    """生成記録・処理ログの転送先を返す。RUN_LOG_S3_BUCKET が未設定の場合は None（S3 へ出力しない）。"""
    if not RUN_LOG_S3_BUCKET:
        return None
    return S3RunLogStore(bucket=RUN_LOG_S3_BUCKET, region=RUN_LOG_S3_REGION)


# Models
# 各モデルの設定
# - model_id: litellm に渡すモデル ID（Bedrock の推論プロファイル）
#   - Haiku 5.5 は国内（jp.）で処理する推論プロファイルを使う
#   - Sonnet 5.5 は国内の推論プロファイルがなく、global.（処理するリージョンを AWS が選ぶ）だけで提供されている。
#     入力は論文のため、処理するリージョンの国内外は問わない
# - region: 呼び出し元のリージョン（global. の推論プロファイルも東京リージョンから呼ぶ）
# - params: litellm.completion に追加で渡す引数
#   - Haiku 5.5 は思考（thinking）が既定で有効で、処理時間と出力トークンが約 2 倍になる。処理時間を抑えるため、
#     無効にする
#   - Sonnet 5.5 は思考を "disabled" で無効にできない（400 エラー）ため、既定のままにする
# なお、5.5 のモデルには temperature を指定できない（400 エラー）。そのため、同じ入力でも生成結果が変わることがある。
_HAIKU_5_5 = {
    "model_id": "bedrock/jp.anthropic.claude-haiku-5-5",
    "region": "ap-northeast-1",
    "params": {"thinking": {"type": "disabled"}},
}
_SONNET_5_5 = {
    "model_id": "bedrock/global.anthropic.claude-sonnet-5-5",
    "region": "ap-northeast-1",
    "params": {},
}
# 画面で選べるモデル（先頭が初期値）。項目ごとの抽出（タイトルの先行生成と、残りの項目）に使う
MODELS = {
    "Claude Haiku 5.5": _HAIKU_5_5,
    "Claude Sonnet 5.5": _SONNET_5_5,
}
# 固定のモデル（画面での選択によらない）。トークン数を生成ごとに集計するため、モデルのインスタンスは
# ここでは作らず、生成のたびにアプリ側で作る（bedrock_extractor.TokenUsageTracker を参照）
# - CHUNK_MODEL: 調査名の抽出、チャンクへの項目の付与、外部レコードの再ランキング
# - VOCAB_MODEL: 統制語彙への変換
CHUNK_MODEL = _HAIKU_5_5
VOCAB_MODEL = _SONNET_5_5

USE_LLM_SUMMARIZED_DESC = True
FORCE_REBUILD_DESC = False

METADATA_FIELDS = build_metadata_fields(
    use_llm_summary=USE_LLM_SUMMARIZED_DESC,
    force_rebuild=FORCE_REBUILD_DESC,
)

FIELD_GROUPS = build_field_groups(METADATA_FIELDS)

# チャンクから作らない項目（関連情報は外部データから作り、どちらもチャンクで判定した結果は使わない）。
# 項目付与では、これらの項目だけのグループを LLM に送らない。グループ名は LLM が付けるため、項目名で判定する
CHUNK_EXCLUDED_FIELDS = frozenset({"関連情報", "関連文献"})

# 統制語彙
CONTROLLED_VOCABULARY = {
    "トピック": [
                "人口", "人口センサス", "人口移動", "罹病と死亡", "経済", "消費と消費者行動", "経済状況と経済指標", "経済政策、歳出と歳入",
                "経済体制と経済発展", "所得、財産、投資・貯蓄", "教育", "義務教育と就学前教育", "教育政策", "高等教育", "生涯・継続教育", "職業教育と職業訓練",
                "健康", "食事と栄養", "薬物乱用、アルコール、喫煙", "健康一般とウェルビーイング", "ヘルスケアサービスと政策", "薬と治療", "労働衛生",
                "フィットネスと運動", "公衆衛生", "リプロダクティブヘルス", "徴候と症状、病気の状態", "疾病、障害、健康状態", "創傷と損傷", "歴史",
                "住宅と土地利用", "住宅", "土地利用と計画", "労働と雇用", "職員研修", "雇用", "労働と雇用政策", "労使関係・争議", "退職", "失業", "労働条件",
                "法、犯罪、法制度","犯罪と法の執行","立法と法制度","メディア、コミュニケーション、言語","情報社会","言語と言語学","メディア","広報（PR)",
                "自然環境","エネルギーと天然資源","環境と保全","自然景観","植物と動物","政治","紛争、安全保障、平和","選挙","政府、政治制度、組織",
                "国際政治と国際機構","政治行動と政治的態度","政治的イデオロギー","心理","科学と技術","バイオテクノロジー","情報技術","社会階層と社会集団",
                "子ども","高齢者","エリートとリーダーシップ","平等、不平等、社会的排除","家族生活と結婚","ジェンダーと性別役割","マイノリティー",
                "社会移動と職業移動","若者","社会福祉政策と制度","社会福祉制度・構造","特定の社会サービスの利用と供給","社会と文化","地域社会、都市生活、農村生活",
                "文化的活動と参加","文化的アイデンティティーとナショナルアイデンティティー","余暇、観光、スポーツ","宗教と価値観","社会行動と社会的態度",
                "社会変動","社会状況と社会指標","生活時間","貿易、産業、市場","農林水産業","ビジネス・産業経営と組織","外国貿易","運輸と旅行","その他"
            ],
    "データタイプ": [
                "量的調査: ミクロデータ", "量的調査: 集計データ、統計表", "量的調査: その他",
                "公的統計: ミクロデータ", "公的統計: 集計データ、統計表", "公的統計: その他",
                "質的調査: 音声データ", "質的調査: 映像データ", "質的調査: 文書データ",
                "史資料: テキスト", "史資料: 画像", "史資料: 音声", "史資料: 映像", "史資料: その他",
                "出版物: テキスト", "出版物: 画像", "出版物: 音声", "出版物: 映像", "出版物: その他",
                "事項","データベース","その他"
            ],
    "サンプリング方法": [
                "母集団/ 全数調査","確率","確率: 単純無作為抽出","確率: 系統抽出","確率: 層別抽出","確率: 層別抽出: 比例割当法",
                "確率: 層別抽出: 非比例割当法","確率: 集落抽出","確率: 集落抽出: 単純無作為","確率: 集落抽出: 層別無作為",
                "確率: 多段抽出","非確率","非確率: 利用可能性","非確率: 有意抽出","非確率: クオータ抽出",
                "非確率: 回答者支援抽出","混合確率と非確率","その他"
            ],
    "調査方法": [
                "インタビュー","個別面接法","個別面接法：コンピューター支援型（CAPI/CAMI）","個別面接法： 紙と鉛筆 （PAPI）",
                "電話法","電話法：コンピュータ支援 （CATI）","電子メール・インタビュー","Webベースのインタビュー",
                "自記式調査票","自記式調査票：電子メール","自記式調査票：紙","自記式調査票：メッセージング（SMS/MMS）",
                "自記式調査票：Webベース（CAWI）","自記式調査票：コンピュータ支援型（CASI）","フォーカスグループ",
                "対面フォーカスグループ","電話フォーカスグループ","オンライン・フォーカスグループ",
                "自記式の文章／日記","自記式の文章／日記：電子メール","自記式の文章／日記：紙","自記式の文章／日記：Webベース",
                "観察","フィールド観察","参与観察","非参与型のフィールド観察","実験室観察",
                "参与型実験室観察","非参与型実験室観察","コンピューターによる観察",
                "実験","実験室実験","フィールド／介入実験","Webベース実験",
                "記録","内容コーディング","トランスクリプション","編集／統合","要約","集計","シミュレーション",
                "測定・テスト","教育測定・テスト","肉体的／物理的測定・テスト","心理測定・テスト","その他"
            ],
    "アクセス権": ["オープンアクセス","制約付きアクセス","メタデータのみ","エンバーゴ期間中"]
}
VERBATIM_FIELDS = {"トピック", "データタイプ", "サンプリング方法", "調査方法", "アクセス権"}

# 調査票の質問部分を除去
_QUESTION_MARKER_RE = re.compile(r'(?:^|\n)\s*[問目闘]\s*\d{1,2}[.．]?\s', re.MULTILINE)
_QUESTION_THRESHOLD = 5  # 質問マーカーがこの数以上なら調査票と判定

# その他
EXTRACT_MAX_WORKERS = 30
CONFIDENCE_THRESHOLD = 3

FIELDS_WITH_DESC = {f["name"] for f in METADATA_FIELDS}
