"""Authoritative citation metadata resolution with a persistent local cache."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable

from literature.semantic_scholar_client import request_json as semantic_scholar_request_json


DEFAULT_CACHE = (
    Path(".project_cli")
    / "interactions"
    / "literature_review"
    / "citation-metadata-cache.json"
)


def now() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def compact(value: Any) -> str:
    return " ".join(str(value or "").split())


def normalized(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", compact(value).lower()).strip()


TRUNCATED_METADATA_RE = re.compile(
    r"(?:\u2026|\.{3}|\bet\s+al\.?\b)",
    re.IGNORECASE,
)


def metadata_value_is_truncated(value: Any) -> bool:
    """Return whether captured citation metadata contains an abbreviation marker."""
    values = value if isinstance(value, (list, tuple, set)) else [value]
    return any(TRUNCATED_METADATA_RE.search(compact(item)) for item in values)


def citation_metadata_issues(paper: dict[str, Any]) -> list[str]:
    """List metadata defects that make a formal attribution unsafe to export."""
    issues = []
    if not compact(paper.get("title")):
        issues.append("missing title")
    authors = paper.get("authors") or []
    if not authors:
        issues.append("missing authors")
    elif metadata_value_is_truncated(authors):
        issues.append("truncated authors")
    if not compact(paper.get("year")):
        issues.append("missing year")
    venue = paper.get("venue")
    if venue and metadata_value_is_truncated(venue):
        issues.append("truncated venue")
    if not compact(
        paper.get("item_type") or paper.get("itemType") or paper.get("type")
    ):
        issues.append("missing item type")
    return issues


def merge_authoritative_metadata(
    primary: dict[str, Any],
    fallback: dict[str, Any],
) -> dict[str, Any]:
    """Fill missing or abbreviated primary fields from a matched fallback record."""
    merged = dict(primary)
    for field, value in fallback.items():
        if field == "source" or not value:
            continue
        current = merged.get(field)
        if not current or metadata_value_is_truncated(current):
            merged[field] = value
    sources = [
        compact(source)
        for source in (primary.get("source"), fallback.get("source"))
        if compact(source)
    ]
    if sources:
        merged["source"] = "+".join(dict.fromkeys(sources))
    return merged


def arxiv_id(paper: dict[str, Any]) -> str:
    explicit = compact(paper.get("arxiv_id"))
    if explicit:
        return explicit
    text = " ".join(
        compact(paper.get(key))
        for key in ("url", "pdf_url", "source_page_url", "local_pdf_path")
    )
    match = re.search(
        r"(?i)(?:(?:arxiv[:/.])|(?:^|[/_ -]))(\d{4}\.\d{4,5})(?:v\d+)?(?:\b|\.)",
        text,
    )
    return match.group(1) if match else ""


def stable_identity(paper: dict[str, Any]) -> tuple[str, str]:
    doi = compact(paper.get("doi")).lower()
    placeholder_doi = bool(
        doi == "10.1145/1122445.1122456"
        or re.search(
            r"(?:nnnn|xxxx)|10\.\d{4,9}/(?:doi|placeholder)(?:\b|[._/-])",
            doi,
            re.I,
        )
    )
    if doi and not placeholder_doi:
        return "doi", doi
    identifier = arxiv_id(paper)
    if identifier:
        return "arxiv", identifier
    semantic_id = compact(
        paper.get("semantic_scholar_id")
        or (paper.get("external_ids") or {}).get("semantic_scholar")
    )
    if semantic_id:
        return "semantic_scholar", semantic_id
    title = normalized(paper.get("title"))
    year = compact(paper.get("year"))
    return "title", f"{title}|{year}"


def read_cache(path: Path = DEFAULT_CACHE) -> dict[str, Any]:
    if not path.exists():
        return {"version": 1, "records": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"version": 1, "records": {}}
    if not isinstance(data, dict):
        return {"version": 1, "records": {}}
    data.setdefault("version", 1)
    data.setdefault("records", {})
    return data


def write_cache(cache: dict[str, Any], path: Path = DEFAULT_CACHE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(cache, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def fetch_url(url: str, *, accept: str, timeout: float = 6.0) -> bytes:
    request = urllib.request.Request(
        url,
        headers={
            "Accept": accept,
            "User-Agent": "HumanGenAICollaborationCLI/0.1 (citation metadata)",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def crossref_metadata(doi: str, timeout: float = 6.0) -> dict[str, Any]:
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="")
    payload = json.loads(
        fetch_url(url, accept="application/json", timeout=timeout).decode("utf-8")
    )
    item = payload.get("message") or {}
    titles = item.get("title") or []
    authors = []
    for author in item.get("author", []) or []:
        if not isinstance(author, dict):
            continue
        name = " ".join(
            part
            for part in (
                compact(author.get("given")),
                compact(author.get("family")),
            )
            if part
        )
        if name:
            authors.append(name)
    date_parts = (
        (item.get("published-print") or {}).get("date-parts")
        or (item.get("published-online") or {}).get("date-parts")
        or (item.get("issued") or {}).get("date-parts")
        or []
    )
    year = str(date_parts[0][0]) if date_parts and date_parts[0] else ""
    containers = item.get("container-title") or []
    item_type = compact(item.get("type")).lower()
    type_map = {
        "proceedings-article": "conferencePaper",
        "journal-article": "journalArticle",
        "book-chapter": "bookSection",
        "posted-content": "preprint",
    }
    return {
        "title": compact(titles[0]) if titles else "",
        "authors": authors,
        "year": year,
        "venue": compact(containers[0]) if containers else "",
        "doi": compact(item.get("DOI") or doi).lower(),
        "url": compact(item.get("URL")),
        "item_type": type_map.get(item_type, item_type),
        "source": "crossref",
    }


def arxiv_metadata(identifier: str, timeout: float = 6.0) -> dict[str, Any]:
    url = "https://export.arxiv.org/api/query?id_list=" + urllib.parse.quote(
        identifier
    )
    root = ET.fromstring(
        fetch_url(url, accept="application/atom+xml", timeout=timeout)
    )
    namespace = {"atom": "http://www.w3.org/2005/Atom"}
    entry = root.find("atom:entry", namespace)
    if entry is None:
        return {}
    authors = [
        compact(author.findtext("atom:name", default="", namespaces=namespace))
        for author in entry.findall("atom:author", namespace)
    ]
    published = compact(entry.findtext("atom:published", default="", namespaces=namespace))
    return {
        "title": compact(entry.findtext("atom:title", default="", namespaces=namespace)),
        "authors": [author for author in authors if author],
        "year": published[:4] if re.match(r"\d{4}", published) else "",
        "venue": f"arXiv preprint arXiv:{identifier}",
        "url": f"https://arxiv.org/abs/{identifier}",
        "arxiv_id": identifier,
        "item_type": "preprint",
        "source": "arxiv",
    }


def semantic_scholar_metadata(
    identifier: str,
    timeout: float = 6.0,
) -> dict[str, Any]:
    fields = "title,authors,year,venue,externalIds,url,publicationTypes"
    url = (
        "https://api.semanticscholar.org/graph/v1/paper/"
        + urllib.parse.quote(identifier, safe=":")
        + "?fields="
        + urllib.parse.quote(fields)
    )
    item, status = semantic_scholar_request_json(url, timeout=timeout)
    if status != "ok":
        raise OSError(f"Semantic Scholar metadata lookup failed: {status}")
    return semantic_scholar_item_metadata(item)


def semantic_scholar_item_metadata(item: dict[str, Any]) -> dict[str, Any]:
    external_ids = item.get("externalIds") or {}
    types = item.get("publicationTypes") or []
    return {
        "title": compact(item.get("title")),
        "authors": [
            compact(author.get("name"))
            for author in item.get("authors", []) or []
            if isinstance(author, dict) and author.get("name")
        ],
        "year": str(item.get("year") or ""),
        "venue": compact(item.get("venue")),
        "doi": compact(external_ids.get("DOI")).lower(),
        "arxiv_id": compact(external_ids.get("ArXiv")),
        "url": compact(item.get("url")),
        "semantic_scholar_id": compact(item.get("paperId")),
        "item_type": compact(types[0]).lower() if types else "",
        "source": "semantic_scholar",
    }


def semantic_scholar_title_candidates(
    title: str,
    timeout: float = 6.0,
) -> list[dict[str, Any]]:
    """Return metadata candidates; identity acceptance happens locally."""
    fields = "title,authors,year,venue,externalIds,url,publicationTypes"
    query = urllib.parse.urlencode(
        {"query": compact(title), "limit": 8, "fields": fields}
    )
    url = f"https://api.semanticscholar.org/graph/v1/paper/search?{query}"
    payload, status = semantic_scholar_request_json(url, timeout=timeout)
    if status != "ok":
        raise OSError(f"Semantic Scholar title lookup failed: {status}")
    return [
        semantic_scholar_item_metadata(item)
        for item in payload.get("data", []) or []
        if isinstance(item, dict)
    ]


def author_surnames(authors: Any) -> list[str]:
    values = authors if isinstance(authors, (list, tuple, set)) else [authors]
    surnames = []
    for value in values:
        tokens = normalized(value).split()
        if tokens:
            surnames.append(tokens[-1])
    return surnames


def strict_title_candidate_match(
    paper: dict[str, Any],
    candidate: dict[str, Any],
) -> tuple[bool, float, str]:
    """Verify a title-search result without relying on an LLM judgment."""
    expected_title = normalized(paper.get("title"))
    candidate_title = normalized(candidate.get("title"))
    if not expected_title or not candidate_title:
        return False, 0.0, "missing title"
    expected_tokens = set(expected_title.split())
    candidate_tokens = set(candidate_title.split())
    token_union = expected_tokens | candidate_tokens
    token_overlap = (
        len(expected_tokens & candidate_tokens) / len(token_union)
        if token_union
        else 0.0
    )
    title_similarity = SequenceMatcher(
        None,
        expected_title,
        candidate_title,
    ).ratio()
    exact_title = expected_title == candidate_title
    if not exact_title and not (title_similarity >= 0.97 and token_overlap >= 0.9):
        return False, title_similarity, "title mismatch"

    expected_year = compact(paper.get("year"))[:4]
    candidate_year = compact(candidate.get("year"))[:4]
    if expected_year and candidate_year:
        try:
            if abs(int(expected_year) - int(candidate_year)) > 1:
                return False, title_similarity, "year mismatch"
        except ValueError:
            if expected_year != candidate_year:
                return False, title_similarity, "year mismatch"

    expected_authors = author_surnames(paper.get("authors") or [])
    candidate_authors = author_surnames(candidate.get("authors") or [])
    if expected_authors:
        if not candidate_authors or expected_authors[0] != candidate_authors[0]:
            return False, title_similarity, "first-author mismatch"
        overlap_count = len(set(expected_authors) & set(candidate_authors))
        required_overlap = min(2, len(set(expected_authors)))
        if overlap_count < required_overlap:
            return False, title_similarity, "author overlap too low"

    score = title_similarity
    if exact_title:
        score += 0.02
    if expected_year and expected_year == candidate_year:
        score += 0.01
    if expected_authors and candidate_authors:
        score += min(0.02, 0.02 * len(set(expected_authors) & set(candidate_authors)) / len(set(expected_authors)))
    return True, min(1.0, score), "title, year, and known authors matched"


def recover_title_identity(
    paper: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    matches = []
    for candidate in candidates:
        accepted, score, rationale = strict_title_candidate_match(paper, candidate)
        if accepted:
            matches.append((score, candidate, rationale))
    matches.sort(key=lambda item: item[0], reverse=True)
    if not matches:
        return {}, {"status": "not_found", "candidate_count": len(candidates)}
    if len(matches) > 1 and matches[0][0] - matches[1][0] < 0.02:
        return {}, {
            "status": "ambiguous",
            "candidate_count": len(candidates),
            "matching_candidates": len(matches),
        }
    score, candidate, rationale = matches[0]
    recovered_identity = stable_identity(candidate)
    if recovered_identity[0] == "title":
        return {}, {
            "status": "matched_without_stable_identifier",
            "confidence": round(score, 3),
            "rationale": rationale,
        }
    return candidate, {
        "status": "verified_match",
        "confidence": round(score, 3),
        "rationale": rationale,
        "identity": {
            "type": recovered_identity[0],
            "value": recovered_identity[1],
        },
    }


def field_conflict(field: str, current: Any, resolved: Any) -> bool:
    if not current or not resolved:
        return False
    if field == "authors":
        def surnames(values: Any) -> list[str]:
            return [
                normalized(value).split()[-1]
                for value in values or []
                if normalized(value)
            ]

        current_names = surnames(current)
        resolved_names = surnames(resolved)
        return bool(
            current_names
            and resolved_names
            and current_names != resolved_names
        )
    if field == "url":
        current_arxiv = re.search(r"(\d{4}\.\d{4,5})", compact(current))
        resolved_arxiv = re.search(r"(\d{4}\.\d{4,5})", compact(resolved))
        if (
            current_arxiv
            and resolved_arxiv
            and current_arxiv.group(1) == resolved_arxiv.group(1)
        ):
            return False
    return normalized(current) != normalized(resolved)


def resolve_paper_metadata(
    paper: dict[str, Any],
    *,
    cache: dict[str, Any],
    allow_network: bool = True,
    timeout: float = 6.0,
    fetchers: dict[str, Callable[..., Any]] | None = None,
) -> dict[str, Any]:
    identity_type, identity_value = stable_identity(paper)
    cache_key = f"{identity_type}:{identity_value}"
    cached = (cache.get("records") or {}).get(cache_key)
    fetchers = fetchers or {
        "doi": crossref_metadata,
        "arxiv": arxiv_metadata,
        "semantic_scholar": semantic_scholar_metadata,
        "title_search": semantic_scholar_title_candidates,
    }
    authoritative = {}
    errors = []
    identity_recovery: dict[str, Any] = {}
    if isinstance(cached, dict) and cached.get("metadata"):
        authoritative = dict(cached["metadata"])
        authoritative["source"] = cached.get("source") or authoritative.get("source")

    cached_needs_refresh = bool(authoritative and citation_metadata_issues(authoritative))
    if (
        allow_network
        and identity_type in fetchers
        and identity_value
        and (not authoritative or cached_needs_refresh)
    ):
        try:
            refreshed = fetchers[identity_type](
                identity_value,
                timeout=timeout,
            )
        except (
            urllib.error.URLError,
            TimeoutError,
            json.JSONDecodeError,
            ET.ParseError,
            OSError,
        ) as exc:
            errors.append(compact(exc))
        else:
            if refreshed:
                authoritative = refreshed

    if (
        allow_network
        and identity_type == "title"
        and identity_value
        and "title_search" in fetchers
        and (not authoritative or citation_metadata_issues(authoritative))
    ):
        try:
            candidates = fetchers["title_search"](
                compact(paper.get("title")),
                timeout=timeout,
            )
        except (
            urllib.error.URLError,
            TimeoutError,
            json.JSONDecodeError,
            ET.ParseError,
            OSError,
        ) as exc:
            errors.append(compact(exc))
        else:
            authoritative, identity_recovery = recover_title_identity(
                paper,
                candidates if isinstance(candidates, list) else [],
            )
            recovered_doi = compact(authoritative.get("doi")).lower()
            recovered_arxiv = arxiv_id(authoritative)
            if recovered_doi and "doi" in fetchers:
                try:
                    published = fetchers["doi"](
                        recovered_doi,
                        timeout=timeout,
                    )
                except (
                    urllib.error.URLError,
                    TimeoutError,
                    json.JSONDecodeError,
                    ET.ParseError,
                    OSError,
                ) as exc:
                    errors.append(compact(exc))
                else:
                    if published:
                        authoritative = merge_authoritative_metadata(
                            published,
                            authoritative,
                        )
            elif recovered_arxiv and "arxiv" in fetchers:
                try:
                    preprint = fetchers["arxiv"](
                        recovered_arxiv,
                        timeout=timeout,
                    )
                except (
                    urllib.error.URLError,
                    TimeoutError,
                    json.JSONDecodeError,
                    ET.ParseError,
                    OSError,
                ) as exc:
                    errors.append(compact(exc))
                else:
                    if preprint:
                        authoritative = merge_authoritative_metadata(
                            preprint,
                            authoritative,
                        )

    # Crossref and arXiv remain the primary identity-specific sources. Semantic
    # Scholar is only a matched fallback for the same DOI/arXiv identifier.
    source_names = compact(authoritative.get("source")).lower().split("+")
    needs_semantic_enrichment = (
        identity_type == "arxiv" and "semantic_scholar" not in source_names
    )
    if (
        allow_network
        and identity_type in {"doi", "arxiv"}
        and "semantic_scholar" in fetchers
        and (
            not authoritative
            or citation_metadata_issues(authoritative)
            or needs_semantic_enrichment
        )
    ):
        semantic_identifier = (
            f"DOI:{identity_value}"
            if identity_type == "doi"
            else f"ARXIV:{identity_value}"
        )
        try:
            fallback = fetchers["semantic_scholar"](
                semantic_identifier,
                timeout=timeout,
            )
        except (
            urllib.error.URLError,
            TimeoutError,
            json.JSONDecodeError,
            ET.ParseError,
            OSError,
        ) as exc:
            errors.append(compact(exc))
        else:
            if fallback:
                authoritative = merge_authoritative_metadata(
                    authoritative,
                    fallback,
                )
                # An exact ARXIV lookup can expose the DOI of the published
                # version. Crossref then becomes authoritative for publication
                # year, venue, item type, and the complete contributor list.
                published_doi = compact(fallback.get("doi")).lower()
                if identity_type == "arxiv" and published_doi and "doi" in fetchers:
                    try:
                        published = fetchers["doi"](
                            published_doi,
                            timeout=timeout,
                        )
                    except (
                        urllib.error.URLError,
                        TimeoutError,
                        json.JSONDecodeError,
                        ET.ParseError,
                        OSError,
                    ) as exc:
                        errors.append(compact(exc))
                    else:
                        if published:
                            authoritative = merge_authoritative_metadata(
                                published,
                                authoritative,
                            )

    resolved_arxiv = arxiv_id(authoritative) or (
        identity_value if identity_type == "arxiv" else ""
    )
    if resolved_arxiv:
        authoritative = merge_authoritative_metadata(
            authoritative,
            {
                "arxiv_id": resolved_arxiv,
                "url": f"https://arxiv.org/abs/{resolved_arxiv}",
                "venue": f"arXiv preprint arXiv:{resolved_arxiv}",
                "item_type": "preprint",
                "source": "arxiv_identity",
            },
        )

    if authoritative and (
        not cached
        or authoritative != (cached.get("metadata") if isinstance(cached, dict) else {})
    ):
        cache.setdefault("records", {})[cache_key] = {
            "source": authoritative.get("source"),
            "resolved_at": now(),
            "metadata": authoritative,
        }

    fields = (
        "title",
        "authors",
        "year",
        "venue",
        "doi",
        "url",
        "arxiv_id",
        "semantic_scholar_id",
        "item_type",
    )
    conflicts = []
    changed = []
    for field in fields:
        resolved = authoritative.get(field)
        current = paper.get(field)
        if not resolved:
            continue
        if field_conflict(field, current, resolved):
            conflicts.append(
                {
                    "field": field,
                    "current": current,
                    "authoritative": resolved,
                    "source": authoritative.get("source"),
                    "resolution": "authoritative_applied",
                }
            )
        if current != resolved:
            paper[field] = resolved
            changed.append(field)

    issues = citation_metadata_issues(paper)
    resolved_identity_type, resolved_identity_value = stable_identity(paper)
    required = {
        "title": bool(paper.get("title")),
        "authors": bool(paper.get("authors"))
        and not metadata_value_is_truncated(paper.get("authors")),
        "year": bool(paper.get("year")),
        "stable_identity": resolved_identity_type != "title",
        "item_type": bool(paper.get("item_type")),
        "venue_not_truncated": not metadata_value_is_truncated(paper.get("venue")),
    }
    complete = all(required.values())
    source = compact(authoritative.get("source"))
    status = (
        "verified"
        if complete and source
        else "complete_fallback"
        if complete
        else "incomplete"
    )
    resolution = {
        "status": status,
        "identity": {
            "type": resolved_identity_type,
            "value": resolved_identity_value,
        },
        "initial_identity": {"type": identity_type, "value": identity_value},
        "identity_recovery": identity_recovery,
        "source": source or "captured_metadata",
        "required_fields": required,
        "conflicts": conflicts,
        "changed_fields": changed,
        "issues": issues,
        "error": "; ".join(error for error in errors if error),
        "resolved_at": now(),
    }
    paper["citation_metadata"] = resolution
    return resolution


def resolve_review_metadata(
    review: dict[str, Any],
    papers: list[dict[str, Any]],
    *,
    cache_path: Path = DEFAULT_CACHE,
    allow_network: bool = True,
    timeout: float = 6.0,
    fetchers: dict[str, Callable[..., Any]] | None = None,
) -> dict[str, Any]:
    cache = read_cache(cache_path)
    records = []
    for paper in papers:
        resolution = resolve_paper_metadata(
            paper,
            cache=cache,
            allow_network=allow_network,
            timeout=timeout,
            fetchers=fetchers,
        )
        records.append({"paper_id": paper.get("id"), **resolution})
    write_cache(cache, cache_path)
    return {
        "review_id": review.get("review_id"),
        "status": (
            "blocked"
            if any(record["status"] == "incomplete" for record in records)
            else "ready"
        ),
        "verified": sum(record["status"] == "verified" for record in records),
        "fallback_complete": sum(
            record["status"] == "complete_fallback" for record in records
        ),
        "incomplete": sum(record["status"] == "incomplete" for record in records),
        "conflicts": sum(len(record.get("conflicts") or []) for record in records),
        "auto_resolved_conflicts": sum(
            len(record.get("conflicts") or [])
            for record in records
        ),
        "records": records,
    }
