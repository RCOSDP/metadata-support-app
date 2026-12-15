"""OAI-PMH wrapper for social science data repositories."""

import logging
import time
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlencode

import requests
from defusedxml import DefusedXmlException
from defusedxml import ElementTree as ET

from metadata_support.app.custom.external_repositories import load_repositories

logger = logging.getLogger(__name__)

# 外部リポジトリの応答を XML として読めないときの例外。defusedxml は、実体の宣言（<!ENTITY>）などを含む XML を
# DefusedXmlException（ParseError ではない）で拒否するため、両方を同じ「XML として読めない」として扱う
XML_PARSE_ERRORS = (ET.ParseError, DefusedXmlException)

# OAI-PMH namespaces
NS = {
    "oai": "http://www.openarchives.org/OAI/2.0/",
    "oai_dc": "http://www.openarchives.org/OAI/2.0/oai_dc/",
    "dc": "http://purl.org/dc/elements/1.1/",
}

# JPCOAR 1.0 namespaces (used by JGSSDDS — oai_dc is empty there)
JPCOAR_NS = {
    "oai": "http://www.openarchives.org/OAI/2.0/",
    "jpcoar": "https://github.com/JPCOAR/schema/blob/master/1.0/",
    "dc": "http://purl.org/dc/elements/1.1/",
    "dcterms": "http://purl.org/dc/terms/",
    "datacite": "https://schema.datacite.org/meta/kernel-4/",
}

# JPCOAR 2.0 namespaces (used by RUDA — provides richer fields than 1.0)
JPCOAR2_NS = {
    "oai": "http://www.openarchives.org/OAI/2.0/",
    "jpcoar": "https://github.com/JPCOAR/schema/blob/master/2.0/",
    "dc": "http://purl.org/dc/elements/1.1/",
    "dcterms": "http://purl.org/dc/terms/",
    "datacite": "https://schema.datacite.org/meta/kernel-4/",
}

# 外部リポジトリ（外部データの検索対象）の設定。config/external_repositories.toml から読み込む（有効なものだけ、記載順）。
# 各要素は {key: {"key", "display_name", "label", "method", "url", "metadata_prefix", "search_url"（jdcat_api のみ）,
# "enabled", "extract_survey_name"}}。設定に誤りがあれば、ここで ExternalRepositoriesConfigError を送出する
# （事前取得のコマンドはエラーで終了し、アプリは画面を開いたときにエラーになる）
OAI_REPOSITORIES = load_repositories()


def repository_display_name(key: str) -> str:
    """外部リポジトリの、画面に表示する名前を返す（display_name がなければ内部の名前のまま）。"""
    return OAI_REPOSITORIES.get(key, {}).get("display_name", key)


def repository_option_label(key: str) -> str:
    """画面の「検索対象リポジトリ」の選択肢に出す文字列。表示名の後ろに、説明（label）を括弧で付ける。

    設定ファイルで label を省略したリポジトリは、表示名だけにする。
    """
    label = OAI_REPOSITORIES.get(key, {}).get("label")
    name = repository_display_name(key)
    return f"{name} ({label})" if label else name


def oai_getrecord_url(source: str, record_id: str) -> Optional[str]:
    """外部レコードを OAI-PMH の GetRecord で取得する URL を返す（生成記録に「参照した外部データの URL」として記録する）。

    record_id は、事前取得したリポジトリ（JGSSDDS・RUDA・CSRDA）では「{リポジトリ名}:{OAI 識別子}」、
    JDCAT では OAI 識別子そのもの。リポジトリが分からない場合や record_id が空の場合は None を返す。
    """
    repo = OAI_REPOSITORIES.get(source)
    if not repo or not record_id:
        return None
    prefix = f"{source}:"
    identifier = record_id[len(prefix):] if record_id.startswith(prefix) else record_id
    query = urlencode({
        "verb": "GetRecord",
        "metadataPrefix": repo["metadata_prefix"],
        "identifier": identifier,
    })
    return f"{repo['url']}?{query}"


def _get_text(element, tag: str, ns: dict = NS, lang: str = "ja") -> str:
    """Extract text from a DC element, preferring the specified language."""
    elements = element.findall(tag, ns)
    if not elements:
        return ""
    # Prefer the specified language
    for el in elements:
        el_lang = el.attrib.get("{http://www.w3.org/XML/1998/namespace}lang", "")
        if el_lang == lang:
            return (el.text or "").strip()
    # Fall back to first element
    return (elements[0].text or "").strip()


def _get_all_text(element, tag: str, ns: dict = NS, lang: str = "ja") -> List[str]:
    """Extract all text values from DC elements for a given tag."""
    elements = element.findall(tag, ns)
    results = []
    for el in elements:
        text = (el.text or "").strip()
        if text:
            el_lang = el.attrib.get("{http://www.w3.org/XML/1998/namespace}lang", "")
            if el_lang == lang or el_lang == "":
                results.append(text)
    return results


def _parse_oai_dc_record(record_el) -> Optional[Dict]:
    """Parse a single OAI-PMH record with oai_dc metadata.

    Returns a dict with ``fields`` keyed by Japanese METADATA_FIELDS names so
    downstream code can treat oai_dc, jpcoar, and DDI records uniformly.
    """
    header = record_el.find("oai:header", NS)
    if header is None:
        return None
    if header.attrib.get("status", "") == "deleted":
        return None

    identifier = header.findtext("oai:identifier", default="", namespaces=NS)

    metadata = record_el.find("oai:metadata", NS)
    if metadata is None:
        return None

    dc = metadata.find("oai_dc:dc", NS)
    if dc is None:
        return None

    title = _get_text(dc, "dc:title")
    if not title:
        return None

    description = _get_text(dc, "dc:description")
    creators = _get_all_text(dc, "dc:creator")
    subjects = _get_all_text(dc, "dc:subject")
    coverage = _get_text(dc, "dc:coverage")
    publisher = _get_text(dc, "dc:publisher")
    dc_type = _get_text(dc, "dc:type")
    rights = _get_text(dc, "dc:rights")
    date = _get_text(dc, "dc:date")
    identifiers = _get_all_text(dc, "dc:identifier")

    fields: Dict[str, str] = {}
    fields["タイトル"] = title
    if creators:
        fields["作成者"] = "; ".join(creators)
    if subjects:
        fields["トピック"] = "; ".join(subjects)
    if description:
        fields["概要"] = description
    if coverage:
        fields["対象時期"] = coverage
    if date:
        fields["調査日"] = date
    if publisher:
        fields["配布者"] = publisher
    if dc_type:
        fields["データタイプ"] = dc_type
    if rights:
        fields["権利情報"] = rights
    if identifiers:
        fields["URI"] = "; ".join(identifiers)

    text_parts = [f"{k}: {v[:500] if k == '概要' else v}" for k, v in fields.items()]

    return {
        "id": identifier,
        "title": title,
        "text": "\n".join(text_parts),
        "fields": fields,
    }


def _parse_jpcoar_record(record_el, ns: dict = JPCOAR_NS) -> Optional[Dict]:
    """Parse a single OAI-PMH record with JPCOAR (1.0 or 2.0) metadata.

    Returns a dict with ``fields`` keyed by Japanese METADATA_FIELDS names so
    downstream code can treat oai_dc, jpcoar, and DDI records uniformly.
    Pass ``ns=JPCOAR2_NS`` for jpcoar_2.0 endpoints (e.g. RUDA).
    """
    header = record_el.find("oai:header", ns)
    if header is None:
        return None
    if header.attrib.get("status", "") == "deleted":
        return None

    identifier = header.findtext("oai:identifier", default="", namespaces=ns)

    metadata = record_el.find("oai:metadata", ns)
    if metadata is None:
        return None

    jpcoar = metadata.find("jpcoar:jpcoar", ns)
    if jpcoar is None:
        return None

    title = _get_text(jpcoar, "dc:title", ns)
    if not title:
        return None

    # その他のタイトル
    alt_titles = _get_all_text(jpcoar, "dcterms:alternative", ns)

    # 作成者: jpcoar:creator > jpcoar:creatorName (複数)
    creators: List[str] = []
    for creator_el in jpcoar.findall("jpcoar:creator", ns):
        name_el = creator_el.find("jpcoar:creatorName", ns)
        if name_el is not None:
            txt = (name_el.text or "").strip()
            if txt:
                creators.append(txt)

    # 配布者: jpcoar:contributor[contributorType="Distributor"] > contributorName
    distributors: List[str] = []
    for contrib_el in jpcoar.findall("jpcoar:contributor", ns):
        if contrib_el.attrib.get("contributorType") != "Distributor":
            continue
        name_el = contrib_el.find("jpcoar:contributorName", ns)
        if name_el is not None:
            txt = (name_el.text or "").strip()
            if txt:
                distributors.append(txt)
    # publisher 要素が直接ある場合のフォールバック
    if not distributors:
        pub = _get_text(jpcoar, "dc:publisher", ns)
        if pub:
            distributors.append(pub)

    # 研究助成機関 / 研究費番号: jpcoar:fundingReference 配下
    funders: List[str] = []
    award_numbers: List[str] = []
    for fr_el in jpcoar.findall("jpcoar:fundingReference", ns):
        for fname_el in fr_el.findall("jpcoar:funderName", ns):
            txt = (fname_el.text or "").strip()
            if txt and txt not in funders:
                funders.append(txt)
        for aw_el in fr_el.findall("datacite:awardNumber", ns):
            txt = (aw_el.text or "").strip()
            if txt and txt not in award_numbers:
                award_numbers.append(txt)

    # トピック (multiple, prefer ja)
    subjects = _get_all_text(jpcoar, "jpcoar:subject", ns)

    # 概要・回収率: datacite:description (descriptionType は 1.0=Abstract, 2.0=abstract と
    # 大小文字差があるため小文字比較)
    abstract = ""
    untyped_description = ""
    response_rate = ""
    for el in jpcoar.findall("datacite:description", ns):
        txt = (el.text or "").strip()
        if not txt:
            continue
        dtype = el.attrib.get("descriptionType", "").strip().lower()
        if dtype == "abstract":
            if not abstract:  # 最初のAbstractを採用
                abstract = txt
        elif dtype == "response rate":
            if not response_rate:
                response_rate = txt
        elif not dtype and not untyped_description:
            untyped_description = txt  # type 未指定の最初の説明
    # Abstract がなければ、type 未指定の説明を概要として使う（Abstract があれば、記載の順によらず Abstract を優先）
    abstract = abstract or untyped_description

    # 対象時期: dcterms:temporal
    temporal = "; ".join(_get_all_text(jpcoar, "dcterms:temporal", ns))

    # 調査日: datacite:date[dateType="Issued"]
    survey_date = ""
    for el in jpcoar.findall("datacite:date", ns):
        if el.attrib.get("dateType") == "Issued":
            survey_date = (el.text or "").strip()
            break

    # 対象地域: datacite:geoLocation/datacite:geoLocationPlace
    places: List[str] = []
    for geo_el in jpcoar.findall("datacite:geoLocation", ns):
        for pl_el in geo_el.findall("datacite:geoLocationPlace", ns):
            txt = (pl_el.text or "").strip()
            if txt:
                places.append(txt)

    # データタイプ: jpcoar:resourceType を優先、なければ dc:type
    rtype_el = jpcoar.find("jpcoar:resourceType", ns)
    dc_type = (rtype_el.text or "").strip() if rtype_el is not None else ""
    if not dc_type:
        dc_type = _get_text(jpcoar, "dc:type", ns)

    # 権利情報: dc:rights
    rights = "; ".join(_get_all_text(jpcoar, "dc:rights", ns))

    # バージョン情報: datacite:version
    version = _get_text(jpcoar, "datacite:version", ns)

    # アクセス権: dcterms:accessRights
    access_rights = _get_text(jpcoar, "dcterms:accessRights", ns)

    # URI: jpcoar:identifier (URI/HDL/DOI 優先)
    uris: List[str] = []
    for el in jpcoar.findall("jpcoar:identifier", ns):
        txt = (el.text or "").strip()
        if txt and txt not in uris:
            uris.append(txt)

    # データファイルURI: jpcoar:file/jpcoar:URI
    file_uris: List[str] = []
    for f_el in jpcoar.findall("jpcoar:file", ns):
        for u_el in f_el.findall("jpcoar:URI", ns):
            txt = (u_el.text or "").strip()
            if txt and txt not in file_uris:
                file_uris.append(txt)

    # 関連情報・関連文献: jpcoar:relation/jpcoar:relatedTitle
    relations: List[str] = []
    for rel_el in jpcoar.findall("jpcoar:relation", ns):
        for rt_el in rel_el.findall("jpcoar:relatedTitle", ns):
            txt = (rt_el.text or "").strip()
            if txt and txt not in relations:
                relations.append(txt)

    fields: Dict[str, str] = {}
    fields["タイトル"] = title
    if alt_titles:
        fields["その他のタイトル"] = "; ".join(alt_titles)
    if creators:
        fields["作成者"] = "; ".join(creators)
    if funders:
        fields["研究助成機関"] = "; ".join(funders)
    if award_numbers:
        fields["研究費番号"] = "; ".join(award_numbers)
    if distributors:
        fields["配布者"] = "; ".join(distributors)
    if rights:
        fields["権利情報"] = rights
    if version:
        fields["バージョン情報"] = version
    if uris:
        fields["URI"] = "; ".join(uris)
    if subjects:
        fields["トピック"] = "; ".join(subjects)
    if abstract:
        fields["概要"] = abstract
    if temporal:
        fields["対象時期"] = temporal
    if survey_date:
        fields["調査日"] = survey_date
    if places:
        fields["対象地域"] = "; ".join(places)
    if dc_type:
        fields["データタイプ"] = dc_type
    if response_rate:
        fields["回収率"] = response_rate
    if access_rights:
        fields["アクセス権"] = access_rights
    if file_uris:
        fields["データファイルURI"] = "; ".join(file_uris)
    if relations:
        fields["関連情報"] = "; ".join(relations)

    text_parts = [f"{k}: {v[:500] if k == '概要' else v}" for k, v in fields.items()]

    return {
        "id": identifier,
        "title": title,
        "text": "\n".join(text_parts),
        "fields": fields,
    }


def fetch_jpcoar_record(
    base_url: str,
    identifier: str,
    metadata_prefix: str = "jpcoar_1.0",
    timeout: int = 30,
) -> Optional[Dict]:
    """Fetch a single jpcoar (1.0 / 2.0) record via OAI-PMH GetRecord."""
    params = {
        "verb": "GetRecord",
        "metadataPrefix": metadata_prefix,
        "identifier": identifier,
    }
    ns = JPCOAR2_NS if metadata_prefix == "jpcoar_2.0" else JPCOAR_NS
    try:
        resp = requests.get(base_url, params=params, timeout=timeout)
        resp.raise_for_status()
    except Exception as e:
        logger.warning("OAI-PMH GetRecord failed for %s: %s", identifier, e)
        return None

    try:
        root = ET.fromstring(resp.content)
    except XML_PARSE_ERRORS as e:
        logger.warning("Failed to parse jpcoar XML for %s: %s", identifier, e)
        return None

    error = root.find("oai:error", ns)
    if error is not None:
        logger.warning(
            "OAI-PMH GetRecord error for %s: %s (%s)",
            identifier, error.text, error.attrib.get("code", ""),
        )
        return None

    record_el = root.find("oai:GetRecord/oai:record", ns)
    if record_el is None:
        return None

    return _parse_jpcoar_record(record_el, ns=ns)


def fetch_oai_records_with_status(
    base_url: str,
    metadata_prefix: str = "oai_dc",
    max_records: Optional[int] = 100,
    timeout: int = 60,
) -> Tuple[List[Dict], bool]:
    """OAI-PMH の ListRecords でレコードを取得し、(レコード, 全件を取得できたか) を返す。

    全件を取得できたか:
      - True : resumptionToken がなくなるまで取得できた（max_records を指定した場合はその件数に達した）。
               該当するレコードがない（OAI-PMH のエラー noRecordsMatch）場合も、0 件で True とする
      - False: 途中で止まった（通信の失敗・タイムアウト、HTTP のエラー、XML として読めない、
               noRecordsMatch 以外の OAI-PMH のエラー、ListRecords がない、取得済みの resumptionToken が
               再び返された）。それまでに取得できた分を返す
    """
    records = []
    seen_tokens: set[str] = set()
    params = {
        "verb": "ListRecords",
        "metadataPrefix": metadata_prefix,
    }

    if metadata_prefix == "jpcoar_2.0":
        parse_record = lambda rec_el: _parse_jpcoar_record(rec_el, ns=JPCOAR2_NS)
    elif metadata_prefix.startswith("jpcoar"):
        parse_record = lambda rec_el: _parse_jpcoar_record(rec_el, ns=JPCOAR_NS)
    else:
        parse_record = _parse_oai_dc_record

    while max_records is None or len(records) < max_records:
        try:
            time.sleep(0.5)
            resp = requests.get(base_url, params=params, timeout=timeout)
            resp.raise_for_status()
        except Exception as e:
            logger.warning("OAI-PMH request failed for %s: %s", base_url, e)
            return records, False

        try:
            root = ET.fromstring(resp.content)
        except XML_PARSE_ERRORS as e:
            logger.warning("Failed to parse OAI-PMH XML from %s: %s", base_url, e)
            return records, False

        # Check for error
        error = root.find("oai:error", NS)
        if error is not None:
            code = error.attrib.get("code", "")
            if code == "noRecordsMatch":
                # 該当するレコードがない（取得は正常に終わっている）
                return records, True
            logger.warning(
                "OAI-PMH error from %s: %s (%s)",
                base_url,
                error.text,
                code,
            )
            return records, False

        list_records = root.find("oai:ListRecords", NS)
        if list_records is None:
            logger.warning("OAI-PMH response from %s has no ListRecords", base_url)
            return records, False

        for record_el in list_records.findall("oai:record", NS):
            parsed = parse_record(record_el)
            if parsed:
                records.append(parsed)
            if max_records is not None and len(records) >= max_records:
                break

        # Check for resumptionToken
        token_el = list_records.find("oai:resumptionToken", NS)
        token = (token_el.text or "").strip() if token_el is not None else ""
        if not token:
            return records, True
        # 取得済みのトークンが再び返された場合は、同じページを繰り返し取得し続けないよう止める
        if token in seen_tokens:
            logger.warning(
                "OAI_RESUMPTION_TOKEN_REPEATED | url=%s | records=%d", base_url, len(records),
            )
            return records, False
        seen_tokens.add(token)
        params = {
            "verb": "ListRecords",
            "resumptionToken": token,
        }

    # max_records に達した
    return records, True

