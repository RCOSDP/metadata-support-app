"""外部リポジトリ（外部データの検索対象）の設定の読み込み。

設定は `config/external_repositories.toml`（環境変数 EXTERNAL_REPOSITORIES_CONFIG で別のファイルを指定できる）に書く。
項目の意味と書き方は、設定ファイルの先頭のコメントを参照。

設定に誤りがある場合は、誤りをすべてまとめて EXTERNAL_REPOS_CONFIG_ERROR としてログに出し、
ExternalRepositoriesConfigError を送出する。誤ったリポジトリを除いて動かすと気づけないため、使えない状態にする。
事前取得のコマンドはエラーで終了し、アプリは画面を開いたときにエラーになる。

外部データの事前取得のコマンド（oai_preload.py）からも使うため、config.py を import しない（paths.py と同じ理由）。
"""
import logging
import os
import re
import tomllib
from pathlib import Path

from metadata_support.app.custom.paths import REPO_ROOT

logger = logging.getLogger(__name__)

CONFIG_PATH_ENV = "EXTERNAL_REPOSITORIES_CONFIG"
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "external_repositories.toml"

# 取得・検索の方法
METHOD_OAI_PMH = "oai_pmh"  # 起動時に OAI-PMH で全件取得し、BM25 で検索する
METHOD_JDCAT_API = "jdcat_api"  # JDCat の検索 API でその都度検索する（JDCat 専用）
# JDCat の内部の名前。アプリ・検索の処理がこの名前で JDCat を見分けるため、jdcat_api のリポジトリはこの名前にする
JDCAT_KEY = "JDCAT"

# 対応しているメタデータ形式（oai_pmh_wrapper の解析処理があるもの）
SUPPORTED_METADATA_PREFIXES = ("oai_dc", "jpcoar_1.0", "jpcoar_2.0")

_KEY_RE = re.compile(r"[A-Za-z0-9_-]+")
_REQUIRED_TEXT_FIELDS = ("key", "method", "url", "metadata_prefix")
_OPTIONAL_TEXT_FIELDS = ("display_name", "label", "search_url")
_BOOL_FIELDS = {"enabled": True, "extract_survey_name": False}  # 項目名: 省略時の値
_KNOWN_FIELDS = set(_REQUIRED_TEXT_FIELDS) | set(_OPTIONAL_TEXT_FIELDS) | set(_BOOL_FIELDS)


class ExternalRepositoriesConfigError(ValueError):
    """外部リポジトリの設定ファイルを読み込めない、または設定に誤りがある。"""


def config_path() -> Path:
    """設定ファイルのパス（環境変数 EXTERNAL_REPOSITORIES_CONFIG。未設定・空の場合は config/external_repositories.toml）。"""
    return Path(os.environ.get(CONFIG_PATH_ENV) or DEFAULT_CONFIG_PATH)


def load_repositories(path: Path | str | None = None) -> dict[str, dict]:
    """設定ファイルを読み込んで検査し、有効な（enabled の）リポジトリの設定を {key: 設定} で記載順に返す。

    無効なリポジトリも検査する（有効に戻したときに誤りが見つかることのないようにするため）。
    """
    path = Path(path) if path is not None else config_path()
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        _fail(path, [f"設定ファイルを読み込めません（{e}）"])

    errors: list[str] = []
    unknown_top = sorted(set(data) - {"repositories"})
    if unknown_top:
        errors.append(f"不明な項目があります：{', '.join(unknown_top)}")
    entries = data.get("repositories")
    if not isinstance(entries, list) or not entries:
        errors.append("[[repositories]] が 1 件もありません")
        entries = []

    repositories: dict[str, dict] = {}
    # jdcat_api のリポジトリの key は JDCAT に限るため、2 件目の jdcat_api は key の重複として検出される
    seen_keys: set[str] = set()
    for index, entry in enumerate(entries, 1):
        where = f"{index} 件目の [[repositories]]"
        if not isinstance(entry, dict):
            errors.append(f"{where}：[[repositories]] の形で書いてください")
            continue
        repo, entry_errors = _validate_entry(entry)
        errors.extend(f"{where}（key={entry.get('key')!r}）：{message}" for message in entry_errors)
        if entry_errors:
            continue
        if repo["key"] in seen_keys:
            errors.append(f"{where}：key「{repo['key']}」がほかのリポジトリと重複しています")
            continue
        seen_keys.add(repo["key"])
        if repo["enabled"]:
            repositories[repo["key"]] = repo

    if errors:
        _fail(path, errors)
    logger.info(
        "EXTERNAL_REPOS_CONFIG_LOADED | path=%s | enabled=%s", path, ",".join(repositories) or "-",
    )
    return repositories


def _validate_entry(entry: dict) -> tuple[dict, list[str]]:
    """1 件のリポジトリの設定を検査し、（省略時の値を補った設定, 誤りのリスト）を返す。"""
    errors: list[str] = []
    unknown = sorted(set(entry) - _KNOWN_FIELDS)
    if unknown:
        errors.append(f"不明な項目があります：{', '.join(unknown)}")
    repo: dict = {}
    for name in _REQUIRED_TEXT_FIELDS + _OPTIONAL_TEXT_FIELDS:
        value = entry.get(name)
        if value is None:
            if name in _REQUIRED_TEXT_FIELDS:
                errors.append(f"{name} がありません")
            continue
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{name} は空でない文字列で書いてください")
            continue
        repo[name] = value.strip()
    for name, default in _BOOL_FIELDS.items():
        value = entry.get(name, default)
        if not isinstance(value, bool):
            errors.append(f"{name} は true か false で書いてください")
        repo[name] = value
    if errors:
        return repo, errors

    key, method = repo["key"], repo["method"]
    if not _KEY_RE.fullmatch(key):
        errors.append("key に使えるのは英数字・「_」・「-」だけです")
    if method not in (METHOD_OAI_PMH, METHOD_JDCAT_API):
        errors.append(f"method は \"{METHOD_OAI_PMH}\" か \"{METHOD_JDCAT_API}\" のどちらかです")
    if repo["metadata_prefix"] not in SUPPORTED_METADATA_PREFIXES:
        errors.append(f"metadata_prefix は {'／'.join(SUPPORTED_METADATA_PREFIXES)} のいずれかです")
    for name in ("url", "search_url"):
        if name in repo and not repo[name].startswith(("https://", "http://")):
            errors.append(f"{name} は http:// か https:// で始まる URL で書いてください")
    if method == METHOD_JDCAT_API:
        if key != JDCAT_KEY:
            errors.append(f"method = \"{METHOD_JDCAT_API}\" のリポジトリの key は {JDCAT_KEY} にしてください")
        if "search_url" not in repo:
            errors.append(f"method = \"{METHOD_JDCAT_API}\" のリポジトリには search_url が必要です")
    elif "search_url" in repo:
        errors.append(f"search_url は method = \"{METHOD_JDCAT_API}\" のリポジトリにだけ書けます")
    repo.setdefault("display_name", key)
    repo.setdefault("label", "")  # 省略した場合は、画面で名前の後ろに説明を付けない
    return repo, errors


def _fail(path: Path, errors: list[str]):
    message = f"外部リポジトリの設定（{path}）に誤りがあります：" + "／".join(errors)
    logger.error("EXTERNAL_REPOS_CONFIG_ERROR | path=%s | errors=%s", path, " / ".join(errors))
    raise ExternalRepositoriesConfigError(message)


def preload_repository_keys(repositories: dict[str, dict]) -> list[str]:
    """起動時に全件取得する（method = "oai_pmh" の）リポジトリの key を、記載順に返す。"""
    return [key for key, repo in repositories.items() if repo["method"] == METHOD_OAI_PMH]


def survey_name_repository_keys(repositories: dict[str, dict]) -> set[str]:
    """選んだときに論文から調査名を抽出する（extract_survey_name = true の）リポジトリの key を返す。"""
    return {key for key, repo in repositories.items() if repo["extract_survey_name"]}
