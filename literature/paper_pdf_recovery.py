"""LLM-web-search PDF recovery for failed Literature-review imports."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from literature.literature_review import (
    arxiv_id_from_text,
    doi_from_text,
    normalize_title,
    normalized_author_surnames,
    paper_identity_text,
    title_from_pdf_url,
)
from core.local_llm import load_project_env, rank_pdf_candidates_with_claude
from literature.semantic_scholar_client import (
    GRAPH_API as SEMANTIC_SCHOLAR_GRAPH_API,
    request_json as semantic_scholar_request_json,
    wait_for_request_slot as wait_for_semantic_scholar_request_slot,
)


logging.getLogger("pypdf").setLevel(logging.ERROR)
logging.getLogger("PyPDF2").setLevel(logging.ERROR)


FORBIDDEN_HOST_MARKERS = {"sci-hub", "libgen", "library.lol"}
DOI_PATTERN = re.compile(r"(?i)\b10\.\d{4,9}/[-._;()/:A-Z0-9]+\b")
ARXIV_API_QUERY = "https://export.arxiv.org/api/query"
UNPAYWALL_API = "https://api.unpaywall.org/v2"
CROSSREF_WORKS_API = "https://api.crossref.org/works"
ARXIV_REQUEST_INTERVAL_SECONDS = 3.0
_ARXIV_REQUEST_LOCK = threading.Lock()
_ARXIV_LAST_REQUEST_AT = 0.0
_CROSSREF_REQUEST_LOCK = threading.Lock()
_CROSSREF_LAST_REQUEST_AT = 0.0


def recovery_paper_identity(paper: dict[str, Any]) -> dict[str, Any]:
    """Recover a fuller title from a captured PDF URL without weakening identity checks."""
    enriched = dict(paper)
    observed_title = str(enriched.get("title") or "").strip()
    url_title = ""
    for key in ("pdf_url", "url"):
        candidate = title_from_pdf_url(str(enriched.get(key) or ""))
        if len(candidate.split()) > len(url_title.split()):
            url_title = candidate
    observed_normalized = normalize_title(re.sub(r"^\s*\[?\s*pdf\s*\]?\s*", "", observed_title, flags=re.IGNORECASE))
    url_normalized = normalize_title(url_title)
    title_is_pdf_label = bool(re.match(r"^\s*\[?\s*pdf\s*\]?", observed_title, flags=re.IGNORECASE))
    if (
        url_title
        and len(url_title.split()) >= 4
        and (
            not observed_normalized
            or title_is_pdf_label
            or observed_normalized in url_normalized
        )
    ):
        enriched["title"] = url_title
        enriched["recovery_title_source"] = "captured_pdf_url"
    return enriched


def normalized_dois(value: Any) -> list[str]:
    return list(
        dict.fromkeys(
            match.group(0).lower().rstrip(".,)")
            for match in DOI_PATTERN.finditer(str(value or ""))
            if match.group(0).lower().rstrip(".,)")
            != "10.1145/1122445.1122456"
            if not re.search(
                r"(?:nnnn|xxxx)|10\.\d{4,9}/(?:doi|placeholder)(?:\b|[._/-])",
                match.group(0),
                re.I,
            )
        )
    )


def extract_pdf_identity(path: Path, max_pages: int = 3) -> dict[str, Any]:
    """Read identity evidence from the downloaded file, never from search output."""
    try:
        from pypdf import PdfReader  # type: ignore
    except ImportError:
        return {
            "ok": False,
            "error": "pypdf is not installed; PDF identity cannot be verified",
        }
    try:
        reader = PdfReader(str(path))
        metadata = reader.metadata or {}
        metadata_values = {
            str(key).lstrip("/"): str(value or "")
            for key, value in dict(metadata).items()
        }
        page_texts = []
        for page in list(reader.pages)[:max_pages]:
            try:
                page_texts.append(str(page.extract_text() or ""))
            except Exception:
                page_texts.append("")
    except Exception as error:
        return {"ok": False, "error": f"PDF parsing failed: {error}"}

    metadata_text = "\n".join(metadata_values.values())
    first_page_text = page_texts[0] if page_texts else ""
    leading_text = "\n".join(page_texts)
    return {
        "ok": True,
        "metadata_title": metadata_values.get("Title", ""),
        "metadata_author": metadata_values.get("Author", ""),
        "metadata_dois": normalized_dois(metadata_text),
        "first_page_dois": normalized_dois(first_page_text),
        "metadata_arxiv": arxiv_id_from_text(metadata_text),
        "first_page_arxiv": arxiv_id_from_text(first_page_text),
        "first_page_text": first_page_text[:20000],
        "leading_text": leading_text[:50000],
        "page_count": len(reader.pages),
    }


def pdf_title_similarity(expected_title: str, observation: dict[str, Any]) -> float:
    expected = normalize_title(expected_title)
    if not expected:
        return 0.0
    metadata_title = normalize_title(str(observation.get("metadata_title") or ""))
    first_page = str(observation.get("first_page_text") or "")
    normalized_page = normalize_title(first_page)
    scores = []
    if metadata_title:
        scores.append(SequenceMatcher(None, expected, metadata_title).ratio())
    if expected in normalized_page:
        scores.append(1.0)
    expected_words = len(expected.split())
    lines = [normalize_title(line) for line in first_page.splitlines() if normalize_title(line)]
    for start in range(min(len(lines), 35)):
        combined = ""
        for end in range(start, min(len(lines), start + 4)):
            combined = f"{combined} {lines[end]}".strip()
            word_count = len(combined.split())
            if word_count < max(2, expected_words // 2):
                continue
            if word_count > max(8, expected_words * 2):
                break
            scores.append(SequenceMatcher(None, expected, combined).ratio())
    return round(max(scores, default=0.0), 4)


def verify_pdf_identity_observation(
    paper: dict[str, Any],
    observation: dict[str, Any],
) -> dict[str, Any]:
    """Fail closed unless the downloaded PDF independently matches the paper."""
    expected_title = str(paper.get("title") or "")
    expected_doi = doi_from_text(paper_identity_text(paper))
    expected_arxiv = str(paper.get("arxiv_id") or "").strip() or arxiv_id_from_text(
        paper_identity_text(paper)
    )
    expected_year = str(paper.get("year") or "").strip()
    expected_authors = normalized_author_surnames(paper)
    if not observation.get("ok"):
        return {
            "verified": False,
            "status": "insufficient",
            "confidence": 0.0,
            "reason": str(observation.get("error") or "PDF identity could not be read"),
            "signals": [],
        }

    metadata_dois = {str(value).lower() for value in observation.get("metadata_dois", []) or []}
    first_page_dois = {str(value).lower() for value in observation.get("first_page_dois", []) or []}
    observed_dois = metadata_dois | first_page_dois
    observed_arxiv = {
        str(observation.get("metadata_arxiv") or ""),
        str(observation.get("first_page_arxiv") or ""),
    } - {""}
    title_score = pdf_title_similarity(expected_title, observation)
    evidence_text = normalize_title(
        " ".join(
            [
                str(observation.get("metadata_author") or ""),
                str(observation.get("leading_text") or ""),
            ]
        )
    )
    author_matches = sorted(
        author
        for author in expected_authors
        if len(author) >= 3 and re.search(rf"\b{re.escape(author)}\b", evidence_text)
    )
    year_match = bool(expected_year and re.search(rf"\b{re.escape(expected_year)}\b", evidence_text))
    doi_match = bool(expected_doi and expected_doi in observed_dois)
    arxiv_match = bool(expected_arxiv and expected_arxiv in observed_arxiv)
    signals = [f"title_similarity={title_score:.4f}"]
    if doi_match:
        signals.append("exact DOI match")
    if arxiv_match:
        signals.append("exact arXiv ID match")
    if author_matches:
        signals.append(f"author match: {', '.join(author_matches[:3])}")
    if year_match:
        signals.append("publication year match")

    if expected_doi and metadata_dois and expected_doi not in metadata_dois:
        return {
            "verified": False,
            "status": "mismatch",
            "confidence": 1.0,
            "reason": "Downloaded PDF metadata contains a conflicting DOI.",
            "signals": signals,
            "expected_doi": expected_doi,
            "observed_dois": sorted(observed_dois),
            "title_similarity": title_score,
        }
    if expected_arxiv and observed_arxiv and expected_arxiv not in observed_arxiv:
        return {
            "verified": False,
            "status": "mismatch",
            "confidence": 1.0,
            "reason": "Downloaded PDF contains a conflicting arXiv identifier.",
            "signals": signals,
            "expected_arxiv": expected_arxiv,
            "observed_arxiv": sorted(observed_arxiv),
            "title_similarity": title_score,
        }
    if (doi_match or arxiv_match) and (
        title_score >= 0.75 or bool(author_matches) or year_match
    ):
        return {
            "verified": True,
            "status": "verified",
            "confidence": 1.0,
            "reason": (
                "Exact persistent identifier and independent title/author/year evidence "
                "agree with the selected paper."
            ),
            "signals": signals,
            "title_similarity": title_score,
        }
    if expected_authors:
        secondary_match = bool(author_matches)
        secondary_requirement = "an author match"
    elif expected_year:
        secondary_match = year_match
        secondary_requirement = "a publication year match"
    else:
        secondary_match = False
        secondary_requirement = "an author or publication year recorded in review state"
    if title_score >= 0.93 and secondary_match:
        return {
            "verified": True,
            "status": "verified",
            "confidence": round(min(0.99, title_score + 0.02), 4),
            "reason": "PDF title and independent author/year evidence agree with the selected paper.",
            "signals": signals,
            "title_similarity": title_score,
        }
    return {
        "verified": False,
        "status": "insufficient",
        "confidence": round(title_score, 4),
        "reason": (
            "Downloaded PDF identity is ambiguous; an exact identifier or a strong title "
            f"plus {secondary_requirement} is required."
        ),
        "signals": signals,
        "expected_doi": expected_doi,
        "observed_dois": sorted(observed_dois),
        "title_similarity": title_score,
    }


def verify_downloaded_pdf_identity(paper: dict[str, Any], path: Path) -> dict[str, Any]:
    return verify_pdf_identity_observation(paper, extract_pdf_identity(path))


def safe_candidate_url(value: Any) -> str:
    url = str(value or "").strip()
    parsed = urllib.parse.urlparse(url)
    host = parsed.netloc.lower()
    if parsed.scheme not in {"http", "https"} or not host:
        return ""
    if any(marker in host for marker in FORBIDDEN_HOST_MARKERS):
        return ""
    return url


def paper_match_score(
    paper: dict[str, Any],
    title: str,
    year: Any,
    doi: str = "",
) -> float:
    expected_doi = doi_from_text(str(paper.get("doi") or paper.get("url") or ""))
    candidate_doi = doi_from_text(doi)
    if expected_doi and candidate_doi:
        return 1.0 if expected_doi == candidate_doi else 0.0
    expected_title = normalize_title(str(paper.get("title") or ""))
    candidate_title = normalize_title(title)
    if not expected_title or not candidate_title:
        return 0.0
    score = SequenceMatcher(None, expected_title, candidate_title).ratio()
    expected_year = str(paper.get("year") or "")
    if expected_year and str(year or "") == expected_year:
        score = min(1.0, score + 0.04)
    return round(score, 4)


def append_candidate(
    candidates: list[dict[str, Any]],
    *,
    url: Any,
    source: str,
    title: str,
    year: Any = "",
    doi: str = "",
    match_score: float,
) -> None:
    safe_url = safe_candidate_url(url)
    if not safe_url or any(item["url"] == safe_url for item in candidates):
        return
    candidates.append(
        {
            "url": safe_url,
            "source": source,
            "title": title,
            "year": str(year or ""),
            "doi": doi,
            "match_score": round(float(match_score), 4),
        }
    )


def arxiv_request_atom(url: str, timeout: int = 20) -> tuple[bytes, str]:
    """Call the public arXiv API while respecting its request-spacing guidance."""
    global _ARXIV_LAST_REQUEST_AT
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/atom+xml",
            "User-Agent": "Parallax-CLI/1.0",
        },
    )
    with _ARXIV_REQUEST_LOCK:
        delay = ARXIV_REQUEST_INTERVAL_SECONDS - (
            time.monotonic() - _ARXIV_LAST_REQUEST_AT
        )
        if _ARXIV_LAST_REQUEST_AT and delay > 0:
            time.sleep(delay)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read(), "ok"
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as error:
            return b"", str(error)
        finally:
            _ARXIV_LAST_REQUEST_AT = time.monotonic()


def arxiv_record_matches(
    paper: dict[str, Any],
    record: dict[str, Any],
) -> tuple[bool, float, str]:
    expected_title = normalize_title(str(paper.get("title") or ""))
    observed_title = normalize_title(str(record.get("title") or ""))
    title_score = (
        SequenceMatcher(None, expected_title, observed_title).ratio()
        if expected_title and observed_title
        else 0.0
    )
    expected_doi = doi_from_text(paper_identity_text(paper))
    observed_doi = doi_from_text(str(record.get("doi") or ""))
    if expected_doi and observed_doi:
        if expected_doi != observed_doi:
            return False, title_score, "conflicting DOI"
        if title_score >= 0.75:
            return True, 1.0, "exact DOI plus matching title"
    if title_score < 0.95:
        return False, title_score, "title similarity below strict threshold"
    expected_authors = set(normalized_author_surnames(paper))
    observed_authors = {
        normalized.split()[-1]
        for normalized in (
            normalize_title(str(author or ""))
            for author in record.get("authors", []) or []
        )
        if normalized
    }
    if expected_authors and observed_authors and not expected_authors & observed_authors:
        return False, title_score, "author mismatch"
    author_match = bool(expected_authors and observed_authors and expected_authors & observed_authors)
    expected_year = str(paper.get("year") or "").strip()
    observed_year = str(record.get("year") or "").strip()
    year_match = False
    if expected_year and observed_year and expected_year.isdigit() and observed_year.isdigit():
        year_match = abs(int(expected_year) - int(observed_year)) <= 2
        if not year_match:
            return False, title_score, "arXiv and publication years differ by more than two years"
    if not author_match and not year_match:
        return False, title_score, "exact title lacks matching author or nearby year evidence"
    return True, title_score, "strict title plus author/year match"


def arxiv_pdf_candidates(paper: dict[str, Any]) -> dict[str, Any]:
    """Resolve an official arXiv PDF without requiring an API key."""
    identity_text = " ".join(
        str(paper.get(key) or "")
        for key in ("arxiv_id", "url", "pdf_url", "title")
    )
    existing_arxiv_id = str(paper.get("arxiv_id") or "") or arxiv_id_from_text(
        identity_text
    )
    if existing_arxiv_id:
        return {
            "candidates": [
                {
                    "url": f"https://arxiv.org/pdf/{existing_arxiv_id}.pdf",
                    "source": "arXiv identifier",
                    "title": str(paper.get("title") or ""),
                    "year": str(paper.get("year") or ""),
                    "doi": str(paper.get("doi") or ""),
                    "match_score": 1.0,
                    "arxiv_id": existing_arxiv_id,
                }
            ],
            "rejected": [],
            "status": "direct identifier",
            "lookup": "arxiv_id",
        }
    title = " ".join(str(paper.get("title") or "").replace('"', " ").split())
    if not title:
        return {"candidates": [], "rejected": [], "status": "missing title", "lookup": "none"}
    params = urllib.parse.urlencode(
        {
            "search_query": f'ti:"{title}"',
            "start": 0,
            "max_results": 10,
        }
    )
    payload, status = arxiv_request_atom(f"{ARXIV_API_QUERY}?{params}")
    if not payload:
        return {"candidates": [], "rejected": [], "status": status, "lookup": "title"}
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as error:
        return {
            "candidates": [],
            "rejected": [],
            "status": f"invalid Atom response: {error}",
            "lookup": "title",
        }
    atom = "{http://www.w3.org/2005/Atom}"
    arxiv = "{http://arxiv.org/schemas/atom}"
    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for entry in root.findall(f"{atom}entry"):
        entry_id = str(entry.findtext(f"{atom}id") or "")
        arxiv_id = arxiv_id_from_text(entry_id)
        record = {
            "title": " ".join(str(entry.findtext(f"{atom}title") or "").split()),
            "year": str(entry.findtext(f"{atom}published") or "")[:4],
            "authors": [
                str(author.findtext(f"{atom}name") or "")
                for author in entry.findall(f"{atom}author")
            ],
            "doi": str(entry.findtext(f"{arxiv}doi") or ""),
        }
        matched, score, reason = arxiv_record_matches(paper, record)
        pdf_url = ""
        for link in entry.findall(f"{atom}link"):
            href = str(link.attrib.get("href") or "")
            if (
                str(link.attrib.get("title") or "").lower() == "pdf"
                or "application/pdf" in str(link.attrib.get("type") or "").lower()
                or "/pdf/" in href.lower()
            ):
                pdf_url = safe_candidate_url(href)
                if pdf_url:
                    parsed_pdf = urllib.parse.urlparse(pdf_url)
                    if parsed_pdf.scheme == "http" and parsed_pdf.netloc.lower().endswith("arxiv.org"):
                        pdf_url = parsed_pdf._replace(scheme="https").geturl()
                    break
        if not pdf_url and arxiv_id:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        if not matched or not pdf_url:
            rejected.append(
                {
                    "arxiv_id": arxiv_id,
                    "title": record["title"],
                    "reason": reason if not matched else "no PDF link",
                    "match_score": score,
                }
            )
            continue
        candidates.append(
            {
                "url": pdf_url,
                "source": "arXiv API",
                "title": record["title"],
                "year": record["year"],
                "doi": record["doi"],
                "match_score": score,
                "match_reason": reason,
                "arxiv_id": arxiv_id,
            }
        )
    candidates.sort(key=lambda item: -float(item.get("match_score") or 0.0))
    return {
        "candidates": candidates[:3],
        "rejected": rejected[:10],
        "status": status,
        "lookup": "title",
    }


def semantic_scholar_author_surnames(record: dict[str, Any]) -> set[str]:
    surnames: set[str] = set()
    for author in record.get("authors", []) or []:
        if not isinstance(author, dict):
            continue
        normalized = normalize_title(str(author.get("name") or ""))
        if normalized:
            surnames.add(normalized.split()[-1])
    return surnames


def crossref_record_year(record: dict[str, Any]) -> str:
    for key in ("published-print", "published-online", "published", "issued"):
        date_parts = (record.get(key) or {}).get("date-parts", [])
        if date_parts and date_parts[0]:
            return str(date_parts[0][0] or "")
    return ""


def crossref_record_matches(
    paper: dict[str, Any],
    record: dict[str, Any],
) -> tuple[bool, float, str]:
    titles = record.get("title") or []
    observed_title = str(titles[0] if isinstance(titles, list) and titles else titles or "")
    expected_title = normalize_title(str(paper.get("title") or ""))
    normalized_observed = normalize_title(observed_title)
    title_score = (
        SequenceMatcher(None, expected_title, normalized_observed).ratio()
        if expected_title and normalized_observed
        else 0.0
    )
    if title_score < 0.93:
        return False, title_score, "title similarity below strict threshold"
    expected_year = str(paper.get("year") or "").strip()
    observed_year = crossref_record_year(record)
    year_match = bool(expected_year and observed_year and expected_year == observed_year)
    if expected_year and observed_year and not year_match:
        return False, title_score, "publication year mismatch"
    expected_authors = set(normalized_author_surnames(paper))
    observed_authors = {
        normalize_title(str(author.get("family") or author.get("name") or "")).split()[-1]
        for author in record.get("author", []) or []
        if isinstance(author, dict)
        and normalize_title(str(author.get("family") or author.get("name") or ""))
    }
    author_match = bool(
        expected_authors and observed_authors and expected_authors & observed_authors
    )
    if expected_authors and observed_authors and not author_match:
        return False, title_score, "author mismatch"
    if not year_match and not author_match:
        return False, title_score, "exact title lacks matching year or author evidence"
    return True, round(title_score, 4), "strict title plus year/author match"


def crossref_doi_candidates(paper: dict[str, Any]) -> dict[str, Any]:
    """Recover DOI metadata through strict Crossref bibliographic matching."""
    global _CROSSREF_LAST_REQUEST_AT
    title = " ".join(str(paper.get("title") or "").split())
    if not title:
        return {"matched_records": [], "rejected": [], "status": "missing title"}
    load_project_env()
    params = {
        "query.title": title,
        "rows": 10,
        "select": "DOI,title,author,published,published-online,published-print,issued,URL",
    }
    authors = " ".join(str(author) for author in paper.get("authors", []) or [])
    if authors:
        params["query.author"] = authors
    year = str(paper.get("year") or "").strip()
    if year.isdigit() and len(year) == 4:
        params["filter"] = f"from-pub-date:{year}-01-01,until-pub-date:{year}-12-31"
    email = str(
        os.environ.get("CROSSREF_MAILTO")
        or os.environ.get("UNPAYWALL_EMAIL")
        or ""
    ).strip()
    if email and "@" in email:
        params["mailto"] = email
    request = urllib.request.Request(
        f"{CROSSREF_WORKS_API}?{urllib.parse.urlencode(params)}",
        headers={
            "Accept": "application/json",
            "User-Agent": "Parallax-CLI/1.0",
        },
    )
    with _CROSSREF_REQUEST_LOCK:
        delay = 0.25 - (time.monotonic() - _CROSSREF_LAST_REQUEST_AT)
        if _CROSSREF_LAST_REQUEST_AT and delay > 0:
            time.sleep(delay)
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                payload = json.loads(response.read().decode("utf-8"))
            status = "ok"
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as error:
            return {"matched_records": [], "rejected": [], "status": str(error)}
        finally:
            _CROSSREF_LAST_REQUEST_AT = time.monotonic()
    records = ((payload or {}).get("message") or {}).get("items", [])
    matched_records: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for record in records or []:
        if not isinstance(record, dict):
            continue
        matched, score, reason = crossref_record_matches(paper, record)
        doi = doi_from_text(str(record.get("DOI") or ""))
        title_values = record.get("title") or []
        record_title = str(
            title_values[0]
            if isinstance(title_values, list) and title_values
            else title_values or ""
        )
        summary = {
            "title": record_title,
            "year": crossref_record_year(record),
            "doi": doi,
            "match_score": score,
            "match_reason": reason,
        }
        if matched and doi:
            matched_records.append(summary)
        else:
            rejected.append(summary)
    matched_records.sort(key=lambda item: -float(item.get("match_score") or 0.0))
    return {
        "matched_records": matched_records[:5],
        "rejected": rejected[:5],
        "status": status,
        "lookup": "bibliographic",
    }


def semantic_scholar_record_matches(
    paper: dict[str, Any],
    record: dict[str, Any],
    *,
    looked_up_by_doi: bool = False,
) -> tuple[bool, float, str]:
    expected_doi = doi_from_text(paper_identity_text(paper))
    external_ids = record.get("externalIds") or {}
    observed_doi = doi_from_text(str(external_ids.get("DOI") or ""))
    if expected_doi and observed_doi and expected_doi != observed_doi:
        return False, 0.0, "conflicting DOI"
    if expected_doi and looked_up_by_doi:
        observed_doi = observed_doi or expected_doi
    expected_title = normalize_title(str(paper.get("title") or ""))
    observed_title = normalize_title(str(record.get("title") or ""))
    title_score = (
        SequenceMatcher(None, expected_title, observed_title).ratio()
        if expected_title and observed_title
        else 0.0
    )
    score = paper_match_score(
        paper,
        str(record.get("title") or ""),
        record.get("year"),
        observed_doi,
    )
    if expected_doi and observed_doi == expected_doi:
        return title_score >= 0.75, score, "exact DOI plus matching title"
    if score < 0.93:
        return False, score, "title similarity below strict threshold"
    expected_year = str(paper.get("year") or "").strip()
    observed_year = str(record.get("year") or "").strip()
    if expected_year and observed_year and expected_year != observed_year:
        return False, score, "publication year mismatch"
    expected_authors = set(normalized_author_surnames(paper))
    observed_authors = semantic_scholar_author_surnames(record)
    if expected_authors and observed_authors and not expected_authors & observed_authors:
        return False, score, "author mismatch"
    secondary_match = bool(
        (expected_year and observed_year == expected_year)
        or (expected_authors and observed_authors and expected_authors & observed_authors)
    )
    if not secondary_match:
        return False, score, "exact title lacks matching year or author evidence"
    return True, score, "strict title plus year/author match"


def semantic_scholar_pdf_candidates(paper: dict[str, Any]) -> dict[str, Any]:
    """Resolve identity-matched open-access PDF candidates through S2AG."""
    fields = "title,year,authors,externalIds,openAccessPdf,url"
    expected_doi = doi_from_text(paper_identity_text(paper))
    lookup_steps: list[str] = []
    statuses: list[str] = []
    record_batches: list[tuple[list[dict[str, Any]], bool]] = []
    if expected_doi:
        paper_id = urllib.parse.quote(f"DOI:{expected_doi}", safe=":")
        url = f"{SEMANTIC_SCHOLAR_GRAPH_API}/paper/{paper_id}?fields={fields}"
        payload, status = semantic_scholar_request_json(url)
        statuses.append(f"doi: {status}")
        lookup_steps.append("doi")
        if payload:
            record_batches.append(([payload], True))

    doi_has_pdf = any(
        safe_candidate_url((record.get("openAccessPdf") or {}).get("url"))
        for records, _looked_up_by_doi in record_batches
        for record in records
        if isinstance(record, dict)
        and isinstance(record.get("openAccessPdf") or {}, dict)
    )
    if not doi_has_pdf:
        title = " ".join(str(paper.get("title") or "").split())
        if not title:
            return {
                "candidates": [],
                "status": "; ".join(statuses) or "missing paper title",
                "lookup": "_then_".join(lookup_steps) or "none",
            }
        params = urllib.parse.urlencode(
            {"query": title, "limit": 10, "fields": fields}
        )
        url = f"{SEMANTIC_SCHOLAR_GRAPH_API}/paper/search?{params}"
        payload, status = semantic_scholar_request_json(url)
        statuses.append(f"title: {status}")
        lookup_steps.append("title")
        record_batches.append((list(payload.get("data", []) or []), False))

    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    matched_records: list[dict[str, Any]] = []
    for records, looked_up_by_doi in record_batches:
        for record in records:
            if not isinstance(record, dict):
                continue
            matched, score, reason = semantic_scholar_record_matches(
                paper,
                record,
                looked_up_by_doi=looked_up_by_doi,
            )
            open_access = record.get("openAccessPdf") or {}
            pdf_url = safe_candidate_url(
                open_access.get("url") if isinstance(open_access, dict) else ""
            )
            external_ids = record.get("externalIds") or {}
            observed_doi = doi_from_text(str(external_ids.get("DOI") or ""))
            observed_arxiv = str(external_ids.get("ArXiv") or "").strip()
            if not matched:
                rejected.append(
                    {
                        "paper_id": record.get("paperId"),
                        "title": record.get("title"),
                        "reason": reason,
                        "match_score": score,
                    }
                )
                continue
            matched_records.append(
                {
                    "paper_id": record.get("paperId"),
                    "title": record.get("title"),
                    "year": record.get("year"),
                    "doi": observed_doi,
                    "arxiv_id": observed_arxiv,
                    "has_open_access_pdf": bool(pdf_url),
                    "match_score": score,
                    "match_reason": reason,
                }
            )
            source = "Semantic Scholar openAccessPdf"
            if not pdf_url and observed_arxiv:
                pdf_url = safe_candidate_url(
                    f"https://arxiv.org/pdf/{observed_arxiv}.pdf"
                )
                source = "Semantic Scholar matched arXiv identifier"
            if not pdf_url:
                rejected.append(
                    {
                        "paper_id": record.get("paperId"),
                        "title": record.get("title"),
                        "reason": "identity matched but no openAccessPdf or arXiv URL",
                        "match_score": score,
                        "doi": observed_doi,
                    }
                )
                continue
            append_candidate(
                candidates,
                url=pdf_url,
                source=source,
                title=str(record.get("title") or ""),
                year=record.get("year"),
                doi=str(observed_doi or expected_doi or ""),
                match_score=score,
            )
    candidates.sort(key=lambda item: -float(item.get("match_score") or 0.0))
    return {
        "candidates": candidates[:3],
        "rejected": rejected[:10],
        "matched_records": matched_records[:5],
        "status": "; ".join(statuses) or "no lookup performed",
        "lookup": "_then_".join(lookup_steps) or "none",
    }


def unpaywall_pdf_candidates(paper: dict[str, Any]) -> dict[str, Any]:
    """Resolve DOI-matched repository and publisher OA locations via Unpaywall."""
    load_project_env()
    expected_doi = doi_from_text(paper_identity_text(paper))
    if not expected_doi:
        return {"candidates": [], "status": "missing DOI", "lookup": "none"}
    email = str(os.environ.get("UNPAYWALL_EMAIL") or "").strip()
    if not email or "@" not in email:
        return {
            "candidates": [],
            "status": "UNPAYWALL_EMAIL is not configured",
            "lookup": "doi",
        }
    encoded_doi = urllib.parse.quote(expected_doi, safe="/")
    query = urllib.parse.urlencode({"email": email})
    url = f"{UNPAYWALL_API}/{encoded_doi}?{query}"
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "Parallax-CLI/1.0",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        return {"candidates": [], "status": f"HTTP {error.code}", "lookup": "doi"}
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as error:
        return {"candidates": [], "status": str(error), "lookup": "doi"}
    if not isinstance(payload, dict):
        return {"candidates": [], "status": "invalid response", "lookup": "doi"}
    observed_doi = doi_from_text(str(payload.get("doi") or ""))
    if observed_doi and observed_doi != expected_doi:
        return {
            "candidates": [],
            "status": "identity mismatch: conflicting DOI",
            "lookup": "doi",
        }

    locations: list[dict[str, Any]] = []
    best = payload.get("best_oa_location")
    if isinstance(best, dict):
        locations.append(best)
    for location in payload.get("oa_locations", []) or []:
        if isinstance(location, dict) and location not in locations:
            locations.append(location)
    candidates: list[dict[str, Any]] = []
    for location in locations:
        host_type = str(location.get("host_type") or "OA location")
        version = str(location.get("version") or "").strip()
        source = f"Unpaywall {host_type}"
        if version:
            source += f" ({version})"
        for key in ("url_for_pdf", "url", "landing_page_url"):
            append_candidate(
                candidates,
                url=location.get(key),
                source=source,
                title=str(payload.get("title") or paper.get("title") or ""),
                year=paper.get("year"),
                doi=expected_doi,
                match_score=1.0,
            )
    return {
        "candidates": candidates[:8],
        "status": "ok",
        "lookup": "doi",
        "is_oa": bool(payload.get("is_oa")),
        "oa_status": str(payload.get("oa_status") or ""),
    }


def preflight_pdf_access(paper: dict[str, Any]) -> dict[str, Any]:
    """Conservatively hide only DOI papers confirmed unavailable by both OA indexes."""
    if str(paper.get("arxiv_id") or "").strip():
        return {
            "status": "resolvable",
            "reason": "An arXiv identifier is available.",
            "sources": ["arxiv"],
        }
    expected_doi = doi_from_text(paper_identity_text(paper))
    if not expected_doi:
        with ThreadPoolExecutor(max_workers=2) as executor:
            semantic_future = executor.submit(semantic_scholar_pdf_candidates, paper)
            crossref_future = executor.submit(crossref_doi_candidates, paper)
            semantic = semantic_future.result()
            crossref = crossref_future.result()
        if semantic.get("candidates"):
            return {
                "status": "resolvable",
                "reason": "Semantic Scholar resolved an identity-matched open-access route.",
                "sources": ["semantic_scholar"],
            }
        semantic_status = str(semantic.get("status") or "")
        semantic_conclusive = any(
            part.strip().endswith("ok")
            for part in semantic_status.split(";")
            if part.strip()
        )
        crossref_conclusive = str(crossref.get("status") or "") == "ok"
        doi_sources = {
            "semantic_scholar": {
                doi_from_text(str(record.get("doi") or ""))
                for record in semantic.get("matched_records", []) or []
                if isinstance(record, dict)
                and doi_from_text(str(record.get("doi") or ""))
            },
            "crossref": {
                doi_from_text(str(record.get("doi") or ""))
                for record in crossref.get("matched_records", []) or []
                if isinstance(record, dict)
                and doi_from_text(str(record.get("doi") or ""))
            },
        }
        recovered_dois = set().union(*doi_sources.values())
        recovered_doi = next(iter(recovered_dois)) if len(recovered_dois) == 1 else ""
        recovered_doi_sources = [
            source for source, dois in doi_sources.items() if recovered_doi in dois
        ]
        if len(recovered_dois) > 1:
            return {
                "status": "unknown",
                "reason": "Trusted metadata sources returned conflicting DOI matches.",
                "sources": ["semantic_scholar", "crossref"],
            }
        if not recovered_doi or not (semantic_conclusive or crossref_conclusive):
            return {
                "status": "unknown",
                "reason": (
                    "No DOI was visible and strict metadata identity resolution did not "
                    "produce a conclusive DOI-backed record."
                ),
                "sources": (
                    [
                        source
                        for source, available in (
                            ("semantic_scholar", semantic_conclusive),
                            ("crossref", crossref_conclusive),
                        )
                        if available
                    ]
                ),
            }
        enriched_paper = dict(paper)
        enriched_paper["doi"] = recovered_doi
        unpaywall = unpaywall_pdf_candidates(enriched_paper)
        if unpaywall.get("candidates"):
            return {
                "status": "resolvable",
                "reason": "Unpaywall resolved an OA route after strict title identity matching.",
                "sources": recovered_doi_sources + ["unpaywall"],
            }
        if (
            str(unpaywall.get("status") or "") == "ok"
            and unpaywall.get("is_oa") is False
        ):
            return {
                "status": "confirmed_unavailable",
                "reason": (
                    "Semantic Scholar strictly matched the title/year/author record but "
                    "exposed no PDF, and Unpaywall reports no OA location for its DOI."
                ),
                "sources": recovered_doi_sources + ["unpaywall"],
                "resolved_doi": recovered_doi,
            }
        return {
            "status": "unknown",
            "reason": "The recovered DOI did not produce a conclusive OA availability result.",
            "sources": recovered_doi_sources,
        }
    with ThreadPoolExecutor(max_workers=2) as executor:
        semantic_future = executor.submit(semantic_scholar_pdf_candidates, paper)
        unpaywall_future = executor.submit(unpaywall_pdf_candidates, paper)
        semantic = semantic_future.result()
        unpaywall = unpaywall_future.result()
    if semantic.get("candidates") or unpaywall.get("candidates"):
        sources = []
        if semantic.get("candidates"):
            sources.append("semantic_scholar")
        if unpaywall.get("candidates"):
            sources.append("unpaywall")
        return {
            "status": "resolvable",
            "reason": "At least one indexed open-access route is available.",
            "sources": sources,
        }
    semantic_status = str(semantic.get("status") or "")
    semantic_conclusive = bool(semantic_status) and all(
        part.strip().endswith("ok")
        for part in semantic_status.split(";")
        if part.strip()
    )
    unpaywall_conclusive = (
        str(unpaywall.get("status") or "") == "ok"
        and unpaywall.get("is_oa") is False
    )
    if semantic_conclusive and unpaywall_conclusive:
        return {
            "status": "confirmed_unavailable",
            "reason": (
                "Unpaywall reports no OA location and Semantic Scholar exposes no "
                "open-access PDF for the DOI or matching title."
            ),
            "sources": ["unpaywall", "semantic_scholar"],
        }
    return {
        "status": "unknown",
        "reason": "The supported OA indexes did not return a conclusive joint result.",
        "sources": [],
    }


def captured_pdf_candidates(paper: dict[str, Any]) -> list[dict[str, Any]]:
    """Build identity-safe seeds without calling scholarly-data APIs."""
    candidates: list[dict[str, Any]] = []
    title = str(paper.get("title") or "")
    year = paper.get("year")
    doi = str(paper.get("doi") or "")
    arxiv_id = str(paper.get("arxiv_id") or "") or arxiv_id_from_text(
        " ".join(str(paper.get(key) or "") for key in ("url", "pdf_url", "title"))
    )
    if arxiv_id:
        append_candidate(
            candidates,
            url=f"https://arxiv.org/pdf/{arxiv_id}.pdf",
            source="captured arXiv identifier",
            title=title,
            year=year,
            doi=doi,
            match_score=1.0,
        )
    for key in ("pdf_url", "url", "source_page_url"):
        url = str(paper.get(key) or "")
        if url:
            append_candidate(
                candidates,
                url=url,
                source=f"captured {key}",
                title=title,
                year=year,
                doi=doi,
                match_score=1.0,
            )
            parsed = urllib.parse.urlparse(url)
            if "openreview.net" in parsed.netloc.lower():
                openreview_id = dict(
                    urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
                ).get("id")
                if openreview_id:
                    attachment_url = "https://openreview.net/attachment?" + urllib.parse.urlencode(
                        {"id": openreview_id, "name": "pdf"}
                    )
                    append_candidate(
                        candidates,
                        url=attachment_url,
                        source="OpenReview PDF attachment",
                        title=title,
                        year=year,
                        doi=doi,
                        match_score=1.0,
                    )
    for attachment in paper.get("attachments", []) or []:
        if not isinstance(attachment, dict):
            continue
        url = str(attachment.get("url") or "")
        if url:
            append_candidate(
                candidates,
                url=url,
                source="captured attachment",
                title=title,
                year=year,
                doi=doi,
                match_score=1.0,
            )
    for result_link in paper.get("result_links", []) or []:
        if not isinstance(result_link, dict) or not result_link.get("direct_pdf_link"):
            continue
        append_candidate(
            candidates,
            url=result_link.get("href"),
            source="captured search-result PDF link",
            title=title,
            year=year,
            doi=doi,
            match_score=1.0,
        )
    return candidates


def alternate_pdf_candidates(
    paper: dict[str, Any],
    *,
    failed_url: str = "",
    failure_detail: str = "",
    include_llm: bool = True,
    trusted_recovery: dict[str, Any] | None = None,
) -> dict[str, Any]:
    paper = recovery_paper_identity(paper)
    if trusted_recovery is None:
        candidates = captured_pdf_candidates(paper)
        with ThreadPoolExecutor(max_workers=4) as executor:
            arxiv_future = executor.submit(arxiv_pdf_candidates, paper)
            semantic_scholar_future = executor.submit(
                semantic_scholar_pdf_candidates,
                paper,
            )
            unpaywall_future = executor.submit(unpaywall_pdf_candidates, paper)
            crossref_future = executor.submit(crossref_doi_candidates, paper)
            arxiv = arxiv_future.result()
            semantic_scholar = semantic_scholar_future.result()
            unpaywall = unpaywall_future.result()
            crossref = crossref_future.result()
        if not doi_from_text(paper_identity_text(paper)):
            recovered_dois = {
                doi_from_text(str(record.get("doi") or ""))
                for source in (semantic_scholar, crossref)
                for record in source.get("matched_records", []) or []
                if isinstance(record, dict)
                and doi_from_text(str(record.get("doi") or ""))
            }
            recovered_doi = next(iter(recovered_dois)) if len(recovered_dois) == 1 else ""
            if recovered_doi:
                doi_enriched_paper = dict(paper)
                doi_enriched_paper["doi"] = recovered_doi
                unpaywall = unpaywall_pdf_candidates(doi_enriched_paper)
                unpaywall["doi_source"] = "strict_metadata_identity_match"
            elif len(recovered_dois) > 1:
                unpaywall = {
                    "candidates": [],
                    "status": "conflicting DOI matches",
                    "lookup": "none",
                    "conflicting_dois": sorted(recovered_dois),
                }
    else:
        candidates = [
            dict(candidate)
            for candidate in trusted_recovery.get("candidates", []) or []
            if isinstance(candidate, dict)
        ]
        arxiv = dict(trusted_recovery.get("arxiv") or {})
        semantic_scholar = dict(
            trusted_recovery.get("semantic_scholar") or {}
        )
        unpaywall = dict(trusted_recovery.get("unpaywall") or {})
        crossref = dict(trusted_recovery.get("crossref") or {})

    for candidate in arxiv.get("candidates", []) or []:
        append_candidate(
            candidates,
            url=candidate.get("url"),
            source=str(candidate.get("source") or "arXiv API"),
            title=str(candidate.get("title") or ""),
            year=candidate.get("year"),
            doi=str(candidate.get("doi") or ""),
            match_score=float(candidate.get("match_score") or 0.0),
        )
    for candidate in semantic_scholar.get("candidates", []) or []:
        append_candidate(
            candidates,
            url=candidate.get("url"),
            source=str(candidate.get("source") or "Semantic Scholar openAccessPdf"),
            title=str(candidate.get("title") or ""),
            year=candidate.get("year"),
            doi=str(candidate.get("doi") or ""),
            match_score=float(candidate.get("match_score") or 0.0),
        )
    for candidate in unpaywall.get("candidates", []) or []:
        append_candidate(
            candidates,
            url=candidate.get("url"),
            source=str(candidate.get("source") or "Unpaywall OA location"),
            title=str(candidate.get("title") or ""),
            year=candidate.get("year"),
            doi=str(candidate.get("doi") or ""),
            match_score=float(candidate.get("match_score") or 0.0),
        )
    llm_result: dict[str, Any] = {}
    llm_source = "not requested"
    if include_llm:
        llm_result, llm_source = rank_pdf_candidates_with_claude(
            paper,
            candidates,
            failed_url=failed_url,
            failure_detail=failure_detail,
        )
    for candidate in (llm_result or {}).get("web_candidates", []) or []:
        score = paper_match_score(
            paper,
            str(candidate.get("title") or ""),
            candidate.get("year"),
            str(candidate.get("doi") or ""),
        )
        if score < 0.86:
            continue
        append_candidate(
            candidates,
            url=candidate.get("url"),
            source=str(candidate.get("source") or "LLM web search"),
            title=str(candidate.get("title") or ""),
            year=candidate.get("year"),
            doi=str(candidate.get("doi") or ""),
            match_score=score,
        )
    ordered_urls = [
        safe_candidate_url(value)
        for value in (llm_result or {}).get("ordered_urls", [])
    ]
    candidates.sort(
        key=lambda item: -float(item.get("match_score") or 0.0)
    )
    ordered_urls.extend(item["url"] for item in candidates)
    failed_safe = safe_candidate_url(failed_url)
    ordered_urls = [
        url
        for url in dict.fromkeys(ordered_urls)
        if url and url != failed_safe
    ]
    return {
        "urls": ordered_urls[:8],
        "sources": {item["url"]: item["source"] for item in candidates},
        "candidates": candidates,
        "search_queries": list((llm_result or {}).get("search_queries", []) or []),
        "arxiv": arxiv,
        "semantic_scholar": semantic_scholar,
        "unpaywall": unpaywall,
        "crossref": crossref,
        "llm": llm_result or {},
        "llm_source": llm_source,
    }
