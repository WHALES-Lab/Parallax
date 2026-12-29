"""Corpus-first ingestion and readiness assessment for Literature-review work."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from uuid import uuid4

from literature.literature_review import (
    annotation_quality_assessment,
    annotation_signature,
    annotation_user_comment,
    append_review_event,
    attach_annotation_interpretation,
    current_review_papers,
    doi_from_text,
    extract_pdf_annotations,
    mark_paper,
    normalize_title,
    now,
    upsert_paper,
    write_review_state,
)


DEFAULT_LITERATURE_CORPUS_DIR = Path("literature_papers")
MIN_CORPUS_PAPERS = 3
MIN_SYNTHESIS_EVIDENCE_PAPERS = 2
ORGANIZATION_PROMPT_THRESHOLD = 6


def corpus_pdf_paths(root: Path) -> list[Path]:
    """Return a stable, recursive list of PDFs in a user-supplied corpus."""
    root = root.expanduser()
    if not root.is_dir():
        return []
    return sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.casefold() == ".pdf"
        ),
        key=lambda path: str(path.relative_to(root)).casefold(),
    )


def _clean_filename_title(path: Path) -> str:
    title = re.sub(r"[_-]+", " ", path.stem)
    title = re.sub(r"^\s*(?:paper|article|pdf)[-_ ]*\d*\s*", "", title, flags=re.I)
    return " ".join(title.split()).strip() or path.stem


def _usable_metadata_title(value: str) -> bool:
    """Reject common PDF-generator placeholders and non-title metadata."""
    title = " ".join(str(value or "").split()).strip()
    if not title:
        return False
    normalized = normalize_title(title)
    alphabetic_tokens = re.findall(r"[A-Za-z]{2,}", normalized)
    if len(alphabetic_tokens) < 3:
        return False
    lowered = title.casefold()
    if re.search(r"\.(?:doc|docx|odt|rtf)\b", lowered):
        return False
    if any(
        marker in lowered
        for marker in (
            "microsoft word",
            "untitled document",
            "full text pdf",
        )
    ):
        return False
    generic = re.sub(r"[^a-z]+", " ", lowered).strip()
    return generic not in {
        "article",
        "document",
        "final manuscript",
        "manuscript",
        "paper",
        "preprint",
        "submitted manuscript",
        "untitled",
    }


def _first_page_title(identity: dict[str, Any]) -> str:
    """Return a conservative title candidate from the first PDF page."""
    lines = [
        " ".join(line.split()).strip()
        for line in str(identity.get("first_page_text") or "").splitlines()
        if " ".join(line.split()).strip()
    ]
    def non_title_line(line: str) -> bool:
        lowered = line.casefold()
        return bool(
            "@" in line
            or re.search(r"https?://", line, re.I)
            or lowered.startswith(("org/", "this article has "))
            or re.search(
                r"\b(?:university|institute|research lab|department|school of|"
                r"copyright|digital object identifier|manuscript received|"
                r"date of publication|personal use is permitted)\b",
                line,
                re.I,
            )
            or lowered.startswith(("abstract", "keywords", "ieee transactions"))
            or re.fullmatch(r"\d+", line)
        )

    for index, line in enumerate(lines[:18]):
        lowered = line.casefold()
        if lowered in {"abstract", "introduction", "keywords"}:
            break
        if non_title_line(line):
            continue
        if _usable_metadata_title(line) and 3 <= len(line.split()) <= 32:
            candidate = line
            next_line = lines[index + 1] if index + 1 < len(lines) else ""
            following = lines[index + 2] if index + 2 < len(lines) else ""
            continuation_starter = bool(re.match(
                r"^(?:through|for|of|with|and|in|to|from|toward|towards)\b",
                next_line,
                re.I,
            ))
            next_looks_like_author = bool(not continuation_starter and (
                re.search(r"[∗†‡§@]", next_line)
                or ("," in next_line and len(next_line.split()) <= 20)
                or (
                    (
                        non_title_line(following)
                        or re.search(r"\b(?:research|laboratory|lab)\b", following, re.I)
                    )
                    and 2 <= len(next_line.split()) <= 6
                    and not re.search(
                        r"\b(?:framework|interaction|interface|system|model|"
                        r"visualization|communication|integration|design)\b",
                        next_line,
                        re.I,
                    )
                )
            ))
            continuation = bool(
                next_line
                and not non_title_line(next_line)
                and not next_looks_like_author
                and len((candidate + " " + next_line).split()) <= 32
                and (
                    re.search(
                        r"\b(?:for|of|with|and|in|to|from|through|toward|towards|"
                        r"large|intertwined)$",
                        candidate,
                        re.I,
                    )
                    or continuation_starter
                    or len(candidate.split()) <= 10
                )
            )
            if continuation:
                candidate = f"{candidate} {next_line}"
            return candidate
    return ""


def _placeholder_doi(value: str) -> bool:
    normalized = str(value or "").casefold()
    return bool(
        normalized
        and (
            normalized == "10.1145/1122445.1122456"
            or "nnnn" in normalized
            or "xxxx" in normalized
            or re.search(r"10\.\d{4,9}/(?:doi|placeholder)(?:\b|[._/-])", normalized)
        )
    )


def _automatic_zotero_collection(value: Any) -> bool:
    return bool(
        re.fullmatch(
            r"zotero-import-\d{8}-\d{6}(?:-\d+)?",
            str(value or "").strip(),
            re.I,
        )
    )


def _pdf_identity(path: Path) -> dict[str, Any]:
    """Read bounded local metadata without requiring network lookups."""
    try:
        from literature.paper_pdf_recovery import extract_pdf_identity

        identity = extract_pdf_identity(path, max_pages=2)
    except Exception as error:  # A malformed PDF must not block the rest of the corpus.
        return {"ok": False, "error": str(error)}
    return identity if isinstance(identity, dict) else {"ok": False}


def _authors_from_metadata(value: str) -> list[str]:
    value = " ".join(str(value or "").split()).strip()
    if not value:
        return []
    return [
        author.strip()
        for author in re.split(r"\s+and\s+|\s*;\s*", value, flags=re.I)
        if author.strip()
    ]


def _year_from_identity(identity: dict[str, Any]) -> str:
    text = " ".join(
        str(identity.get(key) or "")
        for key in ("metadata_title", "first_page_text")
    )
    years = re.findall(r"\b(?:19|20)\d{2}\b", text[:8000])
    return years[0] if years else ""


def folder_category(root: Path, path: Path) -> str:
    """Use the first relative subfolder as an explicit researcher category."""
    relative_parent = path.parent.relative_to(root)
    if relative_parent == Path("."):
        return ""
    return relative_parent.parts[0].replace("_", " ").replace("-", " ").strip()


def _import_saved_annotations(paper: dict[str, Any], path: Path) -> int:
    result = extract_pdf_annotations(path)
    if not result.get("ok"):
        return 0
    existing = {
        annotation_signature(annotation)
        for annotation in paper.get("annotations", []) or []
        if isinstance(annotation, dict)
    }
    added = 0
    for raw in result.get("annotations", []) or []:
        if not isinstance(raw, dict):
            continue
        annotation = attach_annotation_interpretation(
            {"time": now(), "source_path": str(path), **raw}
        )
        signature = annotation_signature(annotation)
        if signature in existing:
            continue
        paper.setdefault("annotations", []).append(annotation)
        existing.add(signature)
        added += 1
    if added:
        paper["reading_status"] = "read"
        if str(paper.get("status") or "") == "unread":
            paper["status"] = "read"
        paper["updated_at"] = now()
    return added


def refresh_local_pdf_identity(
    paper: dict[str, Any],
    path: Path,
    identity: dict[str, Any] | None = None,
) -> bool:
    """Repair stale local-corpus identity fields from the PDF itself."""
    identity = identity if isinstance(identity, dict) else _pdf_identity(path)
    metadata_title = " ".join(str(identity.get("metadata_title") or "").split())
    page_title = _first_page_title(identity)
    current_title = str(paper.get("title") or "")
    current_verified_on_page = bool(
        _usable_metadata_title(current_title)
        and normalize_title(current_title)
        and (
            normalize_title(current_title)
            in normalize_title(identity.get("first_page_text") or "")
            or (
                page_title
                and normalize_title(page_title) in normalize_title(current_title)
            )
        )
    )
    changed = False
    if page_title and current_title != page_title and not current_verified_on_page:
        if current_title and current_title not in paper.setdefault("identity_aliases", []):
            paper["identity_aliases"].append(current_title)
        paper.setdefault("metadata_history", []).append(
            {
                "field": "title",
                "replaced": current_title,
                "authoritative": page_title,
                "source": "local_pdf_first_page",
                "time": now(),
            }
        )
        paper["title"] = page_title
        citation_metadata = (
            paper.get("citation_metadata")
            if isinstance(paper.get("citation_metadata"), dict)
            else {}
        )
        initial_identity = (
            citation_metadata.get("initial_identity")
            if isinstance(citation_metadata.get("initial_identity"), dict)
            else {}
        )
        stale_resolution = bool(
            str(initial_identity.get("type") or "") == "doi"
            and _placeholder_doi(str(initial_identity.get("value") or ""))
        )
        if stale_resolution:
            for field in citation_metadata.get("changed_fields", []) or []:
                if field in {
                    "authors",
                    "year",
                    "venue",
                    "url",
                    "semantic_scholar_id",
                    "item_type",
                }:
                    paper.pop(field, None)
            paper.pop("citation_metadata", None)
        changed = True
    filename_arxiv = re.search(
        r"(?<!\d)(\d{4}\.\d{4,5})(?!\d)",
        path.stem,
    )
    arxiv_id = str(
        identity.get("metadata_arxiv")
        or identity.get("first_page_arxiv")
        or (filename_arxiv.group(1) if filename_arxiv else "")
    )
    if arxiv_id and str(paper.get("arxiv_id") or "") != arxiv_id:
        paper["arxiv_id"] = arxiv_id
        changed = True
    if _placeholder_doi(str(paper.get("doi") or "")):
        paper.pop("doi", None)
        changed = True
    paper["local_title_source"] = (
        "pdf_metadata" if _usable_metadata_title(metadata_title)
        else "pdf_first_page" if page_title
        else "filename"
    )
    return changed


def index_literature_corpus(
    review: dict[str, Any],
    root: Path,
) -> dict[str, Any]:
    """Index local PDFs into the same paper records used by browser and Zotero paths."""
    root = root.expanduser().resolve()
    pdf_paths = corpus_pdf_paths(root)
    paper_ids: list[str] = []
    created_ids: list[str] = []
    updated_ids: list[str] = []
    annotation_count = 0
    metadata_failures: list[str] = []
    category_counts: dict[str, int] = {}

    for path in pdf_paths:
        identity = _pdf_identity(path)
        metadata_title = " ".join(str(identity.get("metadata_title") or "").split())
        page_title = _first_page_title(identity)
        title = (
            metadata_title
            if _usable_metadata_title(metadata_title)
            else page_title
            if page_title
            else _clean_filename_title(path)
        )
        doi_values = [
            str(value)
            for value in (
                list(identity.get("metadata_dois") or [])
                + list(identity.get("first_page_dois") or [])
            )
            if not _placeholder_doi(str(value))
        ]
        filename_arxiv = re.search(
            r"(?<!\d)(\d{4}\.\d{4,5})(?!\d)",
            path.stem,
        )
        arxiv_id = str(
            identity.get("metadata_arxiv")
            or identity.get("first_page_arxiv")
            or (filename_arxiv.group(1) if filename_arxiv else "")
        )
        category = folder_category(root, path)
        paper_data = {
            "title": title,
            "authors": _authors_from_metadata(identity.get("metadata_author", "")),
            "year": _year_from_identity(identity),
            "doi": doi_values[0] if doi_values else doi_from_text(str(path)),
            "arxiv_id": arxiv_id,
            "source_path": str(path),
            "local_pdf_path": str(path),
            "tags": ["local-corpus"],
            "provenance": [
                {
                    "kind": "local_corpus",
                    "review_id": str(review.get("review_id") or ""),
                    "source": "user_folder",
                    "folder": str(root),
                    "relative_path": str(path.relative_to(root)),
                    "category": category,
                }
            ],
        }
        paper, created = upsert_paper(review, paper_data, source="local_corpus")
        refresh_local_pdf_identity(paper, path, identity)
        paper["corpus_root"] = str(root)
        paper["corpus_relative_path"] = str(path.relative_to(root))
        paper["corpus_relevance"] = "user_supplied_related_work"
        if category:
            categories = list(paper.get("literature_categories") or [])
            if category not in categories:
                categories.append(category)
            paper["literature_categories"] = categories
            category_counts[category] = category_counts.get(category, 0) + 1
        annotation_count += _import_saved_annotations(paper, path)
        paper_ids.append(str(paper.get("id") or ""))
        (created_ids if created else updated_ids).append(str(paper.get("id") or ""))
        if not identity.get("ok"):
            metadata_failures.append(str(path.relative_to(root)))

    corpus_record = {
        "corpus_id": f"LCOR-{uuid4().hex[:12]}",
        "root": str(root),
        "indexed_at": now(),
        "pdf_count": len(pdf_paths),
        "paper_ids": list(dict.fromkeys(paper_ids)),
        "created_paper_ids": list(dict.fromkeys(created_ids)),
        "updated_paper_ids": list(dict.fromkeys(updated_ids)),
        "saved_annotations_imported": annotation_count,
        "folder_categories": category_counts,
        "metadata_failures": metadata_failures,
    }
    review.setdefault("folder_corpora", []).append(corpus_record)
    review["active_folder_corpus_id"] = corpus_record["corpus_id"]
    review["workflow_origin"] = "corpus_first"
    review["current_step"] = "corpus_assessment"
    if paper_ids:
        review["pending_zotero_import"] = {
            "status": "pending",
            "paper_ids": list(dict.fromkeys(paper_ids)),
            "ready_paper_ids": list(dict.fromkeys(paper_ids)),
            "failed_paper_ids": [],
            "source": "local_corpus",
            "updated_at": now(),
        }
    append_review_event({"type": "local_corpus_indexed", **corpus_record})
    write_review_state(review)
    return corpus_record


def active_corpus_record(review: dict[str, Any]) -> dict[str, Any]:
    active_id = str(review.get("active_folder_corpus_id") or "")
    records = [record for record in review.get("folder_corpora", []) or [] if isinstance(record, dict)]
    if active_id:
        for record in reversed(records):
            if str(record.get("corpus_id") or "") == active_id:
                return record
    return records[-1] if records else {}


def _usable_annotation_count(paper: dict[str, Any]) -> int:
    return sum(
        1
        for annotation in paper.get("annotations", []) or []
        if isinstance(annotation, dict)
        and annotation_quality_assessment(annotation).get("usable_page_evidence")
    )


def _has_substantive_comment(paper: dict[str, Any]) -> bool:
    return any(
        len(annotation_user_comment(annotation).strip()) >= 16
        for annotation in paper.get("annotations", []) or []
        if isinstance(annotation, dict)
    )


def assess_literature_corpus(review: dict[str, Any]) -> dict[str, Any]:
    """Identify the next evidence gap without treating paper count as evidence quality."""
    corpus = active_corpus_record(review)
    papers = current_review_papers(review)
    annotated = [paper for paper in papers if _usable_annotation_count(paper)]
    cited = [paper for paper in papers if str(paper.get("status") or "") == "cite"]
    cited_annotated = [paper for paper in annotated if str(paper.get("status") or "") == "cite"]
    commented = [paper for paper in annotated if _has_substantive_comment(paper)]
    cited_commented = [
        paper
        for paper in cited_annotated
        if _has_substantive_comment(paper)
    ]
    categories = sorted(
        {
            str(category)
            for paper in papers
            for category in paper.get("literature_categories", []) or []
            if str(category).strip() and not _automatic_zotero_collection(category)
        }
    )
    requested_categories = [
        str(item.get("name") or "").strip()
        for item in review.get("synthesis_categories", []) or []
        if isinstance(item, dict) and str(item.get("name") or "").strip()
    ]
    if not requested_categories and len(categories) >= 2:
        review["synthesis_categories"] = [
            {
                "name": category,
                "paper_ids": [
                    str(paper.get("id") or "")
                    for paper in papers
                    if category in {
                        str(value)
                        for value in paper.get("literature_categories", []) or []
                    }
                ],
                "source": "folder_or_zotero_organization",
            }
            for category in categories
        ]
        requested_categories = list(categories)
    topic = str(review.get("topic") or "")
    research_gap_requested = bool(
        re.search(r"\b(?:research\s+gap|knowledge\s+gap|design\s+gap|state\s+the\s+gap)\b", topic, re.I)
        or re.search(r"\b(?:research\s+gap|state\s+this\s+gap)\b", str(review.get("prompt") or ""), re.I)
    )
    current_contribution = dict(review.get("current_contribution") or {})
    contribution_positioning_requested = bool(
        current_contribution.get("artifact")
        or current_contribution.get("capabilities")
    )

    missing: list[str] = []
    next_step = "synthesis"
    status = "sufficient"
    reason = (
        "The folder has enough cited, annotated evidence for a grounded "
        "Related Work section."
    )
    if len(papers) < MIN_CORPUS_PAPERS:
        status = "insufficient"
        next_step = "search"
        missing.append("paper_coverage")
        reason = (
            f"The folder contains {len(papers)} unique paper(s); collect at least "
            f"{MIN_CORPUS_PAPERS} before assessing topic coverage."
        )
    elif len(annotated) < MIN_SYNTHESIS_EVIDENCE_PAPERS:
        status = "partial"
        next_step = "zotero_or_pdf"
        missing.extend(["page_annotations", "paper_judgments"])
        reason = (
            f"The folder contains {len(papers)} papers, but only {len(annotated)} "
            "have usable page-level annotations."
        )
    elif not cited:
        status = "partial"
        next_step = "citation_decisions"
        missing.append("cite_judgments")
        reason = "Usable annotations are available, but no papers have been selected for citation."
    elif len(cited_annotated) < MIN_SYNTHESIS_EVIDENCE_PAPERS:
        status = "partial"
        next_step = "citation_decisions"
        missing.append("cited_annotation_evidence")
        reason = (
            f"Only {len(cited_annotated)} cited paper(s) have usable annotations; "
            f"at least {MIN_SYNTHESIS_EVIDENCE_PAPERS} are needed."
        )
    # Section organization is confirmed after the evidence plan. It is not a
    # prerequisite for offering synthesis once the citation evidence is ready.

    report = {
        "status": status,
        "next_step": next_step,
        "reason": reason,
        "missing_requirements": missing,
        "paper_count": len(papers),
        "folder_paper_count": len(corpus.get("paper_ids", []) or []),
        "paper_ids": [str(paper.get("id") or "") for paper in papers],
        "annotated_paper_ids": [str(paper.get("id") or "") for paper in annotated],
        "cited_paper_ids": [str(paper.get("id") or "") for paper in cited],
        "cited_annotated_paper_ids": [str(paper.get("id") or "") for paper in cited_annotated],
        "commented_paper_ids": [str(paper.get("id") or "") for paper in commented],
        "cited_commented_paper_ids": [
            str(paper.get("id") or "") for paper in cited_commented
        ],
        "categories": requested_categories or categories,
        "research_gap_requested": research_gap_requested,
        "contribution_positioning_requested": contribution_positioning_requested,
        "researcher_comments_optional": True,
        "current_contribution": current_contribution,
        "assessed_at": now(),
    }
    review["corpus_assessment"] = report
    review["current_step"] = next_step
    write_review_state(review)
    return report


def assign_literature_categories(
    review: dict[str, Any],
    categories: list[str],
) -> dict[str, list[str]]:
    """Assign user-defined sections by deterministic title/annotation similarity."""
    cleaned = list(
        dict.fromkeys(
            " ".join(str(category).split()).strip()
            for category in categories
            if str(category).strip()
        )
    )
    assignments: dict[str, list[str]] = {category: [] for category in cleaned}
    if not cleaned:
        return assignments
    for paper in current_review_papers(review):
        blob = normalize_title(
            " ".join(
                [
                    str(paper.get("title") or ""),
                    str(paper.get("abstract") or ""),
                    " ".join(str(tag) for tag in paper.get("tags", []) or []),
                ]
            )
        )
        scored = []
        blob_tokens = set(blob.split())
        for category in cleaned:
            tokens = set(normalize_title(category).split())
            overlap = len(tokens & blob_tokens) / max(1, len(tokens))
            scored.append((overlap, category))
        score, category = max(scored, key=lambda item: (item[0], -cleaned.index(item[1])))
        # Keep every paper available even when metadata is sparse. The first
        # category is a transparent fallback that the researcher can revise.
        paper["literature_categories"] = [category]
        paper["category_assignment"] = {
            "source": "deterministic_title_match" if score > 0 else "user_structure_fallback",
            "score": round(score, 3),
            "updated_at": now(),
        }
        assignments[category].append(str(paper.get("id") or ""))
    review["synthesis_categories"] = [
        {"name": category, "paper_ids": assignments[category]}
        for category in cleaned
    ]
    append_review_event(
        {
            "type": "literature_categories_defined",
            "categories": cleaned,
            "assignments": assignments,
        }
    )
    write_review_state(review)
    return assignments


def apply_literature_section_plan(
    review: dict[str, Any],
    sections: list[dict[str, Any]],
    *,
    instruction: str,
    rationale: str = "",
    source: str = "user_natural_language_confirmed",
) -> dict[str, list[str]]:
    """Persist a researcher-confirmed ordered section plan and paper mapping."""
    papers = current_review_papers(review)
    papers_by_id = {
        str(paper.get("id") or ""): paper
        for paper in papers
        if str(paper.get("id") or "")
    }
    normalized_sections = []
    assignments: dict[str, list[str]] = {}
    for index, raw_section in enumerate(sections[:8], start=1):
        if not isinstance(raw_section, dict):
            continue
        title = " ".join(str(raw_section.get("title") or "").split()).strip()
        if not title or title in assignments:
            continue
        paper_ids = list(
            dict.fromkeys(
                str(value).strip()
                for value in raw_section.get("paper_ids", []) or []
                if str(value).strip() in papers_by_id
            )
        )
        if not paper_ids:
            continue
        focus = " ".join(str(raw_section.get("focus") or "").split()).strip()
        assignments[title] = paper_ids
        normalized_sections.append(
            {
                "name": title,
                "order": index,
                "focus": focus,
                "paper_ids": paper_ids,
                "source": source,
            }
        )
    if not normalized_sections:
        return {}
    affected_ids = {
        paper_id
        for paper_ids in assignments.values()
        for paper_id in paper_ids
    }
    for paper_id in affected_ids:
        paper = papers_by_id[paper_id]
        paper["literature_categories"] = [
            section["name"]
            for section in normalized_sections
            if paper_id in section["paper_ids"]
        ]
        paper["category_assignment"] = {
            "source": source,
            "instruction": instruction,
            "updated_at": now(),
        }
    review["synthesis_categories"] = normalized_sections
    review["corpus_organization_status"] = "user_confirmed"
    review["corpus_organization"] = {
        "instruction": instruction,
        "rationale": rationale,
        "source": source,
        "confirmed_at": now(),
    }
    append_review_event(
        {
            "type": "literature_organization_confirmed",
            "instruction": instruction,
            "rationale": rationale,
            "sections": normalized_sections,
        }
    )
    write_review_state(review)
    return assignments


def apply_corpus_citation_decisions(
    review: dict[str, Any],
    cited_paper_ids: list[str],
) -> None:
    selected = {str(value) for value in cited_paper_ids if value}
    for paper in current_review_papers(review):
        paper_id = str(paper.get("id") or "")
        if paper_id in selected:
            mark_paper(
                review,
                paper_id,
                "cite",
                "User selected this folder paper for the synthesis range.",
            )
        elif str(paper.get("status") or "") not in {"reject", "maybe"}:
            mark_paper(
                review,
                paper_id,
                "read",
                "Folder paper retained as read but outside the citation range.",
            )
    ordered_ids = [
        str(value)
        for value in cited_paper_ids
        if str(value) in selected
    ]
    review["synthesis_citation_range"] = {
        "paper_ids": list(dict.fromkeys(ordered_ids)),
        "source": "explicit_user_selection",
        "confirmed_at": now(),
    }
    write_review_state(review)


def synthesis_citation_range_paper_ids(review: dict[str, Any]) -> list[str]:
    """Return the confirmed cite range, reconciled with current paper judgments."""
    corpus_first = str(review.get("workflow_origin") or "") == "corpus_first"
    cited_ids = [
        str(paper.get("id") or "")
        for paper in current_review_papers(review)
        if str(paper.get("id") or "")
        and str(paper.get("status") or "") == "cite"
        and (
            not corpus_first
            or any(
                annotation_quality_assessment(annotation).get(
                    "usable_page_evidence"
                )
                for annotation in paper.get("annotations", []) or []
                if isinstance(annotation, dict)
            )
        )
    ]
    cited_set = set(cited_ids)
    confirmed_ids = [
        str(value)
        for value in (review.get("synthesis_citation_range") or {}).get(
            "paper_ids", []
        )
        if str(value) in cited_set
    ]
    return list(dict.fromkeys([*confirmed_ids, *cited_ids]))
