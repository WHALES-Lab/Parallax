"""Evidence-constrained academic synthesis for the literature-review workflow."""

from __future__ import annotations

import json
import os
import re
from difflib import SequenceMatcher
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from literature.annotation_context import enrich_annotation_context
from literature.citation_outputs import (
    citation_number_map,
    format_citation,
    format_reference,
    merge_bibliography,
    normalize_style,
    render_bibtex,
    write_submission_outputs,
)
from literature.citation_metadata import citation_metadata_issues
from core.evidence_package import (
    build_evidence_package as build_common_evidence_package,
    record_evidence_package,
    select_supporting_episodes,
)
from core.grounding_pipeline import (
    attach_evidence_package,
    canonical_task_relation,
    grounding_pipeline_relations,
)
from literature.literature_review import current_review_papers, refresh_literature_common_ground
from core.local_llm import (
    DEFAULT_ANTHROPIC_MODEL,
    claude_generate,
    claude_generate_messages,
    parse_json_object,
)


ACADEMIC_WRITER_MODEL = os.environ.get(
    "ACADEMIC_WRITER_MODEL",
    os.environ.get("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL),
)


def now() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def compact(value: Any, limit: int = 1200) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[: max(0, limit - 3)].rstrip() + "..."


def compact_complete(value: Any, limit: int = 1200) -> str:
    """Bound planner-facing prose without creating an unfinished sentence."""
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    bounded = text[:limit].rstrip()
    sentence_end = max(
        bounded.rfind("."),
        bounded.rfind("?"),
        bounded.rfind("!"),
    )
    if sentence_end >= max(80, limit // 3):
        return bounded[: sentence_end + 1].rstrip()
    word_end = bounded.rfind(" ")
    bounded = bounded[:word_end].rstrip() if word_end > 0 else bounded
    return bounded.rstrip(" ,;:") + "."


def preferred_complete_text(*values: Any, limit: int = 1200) -> str:
    """Prefer a complete source field when an older derived field was truncated."""
    fallback = ""
    for value in values:
        candidate = " ".join(str(value or "").split()).strip()
        if not candidate:
            continue
        fallback = fallback or candidate
        if not candidate.endswith(("...", "…")):
            return compact_complete(candidate, limit)
    if not fallback:
        return ""
    return compact_complete(re.sub(r"(?:\.{3}|…)$", "", fallback).rstrip(), limit)


SOURCE_LOCAL_NUMERIC_CITATION_RE = re.compile(
    r"\[\s*\d+[A-Za-z]?"
    r"(?:\s*(?:,|;|[-\u2013\u2014])\s*\d+[A-Za-z]?)*\s*\]"
)


def strip_source_local_numeric_citations(value: Any) -> str:
    """Remove reference-list numbers copied from a source paper.

    Literature output uses verified Pandoc citations added by this module. Numeric
    markers copied inside highlights, such as ``[80]`` or ``[27, 63]``, refer to
    the source paper's bibliography and must not leak into the synthesized prose.
    """
    text = str(value or "")
    text = SOURCE_LOCAL_NUMERIC_CITATION_RE.sub("", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return " ".join(text.split()).strip()


def normalize_source_author_voice(value: Any) -> str:
    """Recast copied source-author first person as attributed third person."""
    text = str(value or "")
    text = re.sub(
        r"\bwe\b",
        lambda match: (
            "The cited authors"
            if match.group(0)[:1].isupper()
            else "the cited authors"
        ),
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\bour\b", "their", text, flags=re.IGNORECASE)
    text = re.sub(r"\bus\b", "them", text, flags=re.IGNORECASE)
    text = re.sub(
        r"\bthis\s+(?:paper|study|article|work)\b",
        "the cited work",
        text,
        flags=re.IGNORECASE,
    )
    return " ".join(text.split()).strip()


def normalize_source_discourse(value: Any) -> str:
    """Remove source-local transitions that are unsuitable in synthesized prose."""
    text = " ".join(str(value or "").split()).strip()
    text = re.sub(
        r"^(?:as\s+)?(?:another\s+)?example,?\s+consider\s+",
        "The cited work examines ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"^(?:as\s+(?:mentioned|noted|described)(?:\s+above)?|"
        r"as\s+discussed\s+(?:earlier|above)),?\s+",
        "",
        text,
        flags=re.IGNORECASE,
    )
    return text[:1].upper() + text[1:] if text else ""


def heading_word_count(value: Any) -> int:
    return len(re.findall(r"\b[\w'-]+\b", str(value or "")))


def concise_heading(value: Any, fallback: str = "Related Work") -> str:
    words = re.findall(r"\S+", " ".join(str(value or fallback).split()))[:8]
    while words and words[-1].casefold().strip(" ,:;-") in {
        "and",
        "or",
        "for",
        "of",
        "in",
        "on",
        "with",
    }:
        words.pop()
    return " ".join(words) or fallback


def normalize_academic_title(value: Any) -> str:
    title = " ".join(str(value or "").split())
    title = re.sub(
        r"\bHuman[- ]Ai\b",
        lambda match: (
            "human-AI" if match.group(0)[:1].islower() else "Human-AI"
        ),
        title,
        flags=re.IGNORECASE,
    )
    title = re.sub(r"\bXai\b", "XAI", title, flags=re.IGNORECASE)
    title = re.sub(r"\bGenai\b", "GenAI", title, flags=re.IGNORECASE)
    title = re.sub(r"\bGui\b", "GUI", title, flags=re.IGNORECASE)
    title = re.sub(r"\bUi\b", "UI", title, flags=re.IGNORECASE)
    title = re.sub(
        r"\bLlm(s)?\b",
        lambda match: "LLM" + (match.group(1) or ""),
        title,
        flags=re.IGNORECASE,
    )
    return title


def thematic_heading(scope: Any, claims: list[dict[str, Any]] | None = None) -> str:
    normalized_scope = normalize_academic_title(scope)
    normalized_scope = re.sub(
        r"\s+since\s+(?:19|20)\d{2}\b.*$",
        "",
        normalized_scope,
        flags=re.IGNORECASE,
    ).strip(" ,:;-")
    lowered = normalized_scope.lower()
    if "interactive system" in lowered and "human-ai collaboration" in lowered:
        return "Roles, Agency, and Evaluation in Collaborative AI"
    if "human-computer interaction" in lowered and "artificial intelligence" in lowered:
        return "Interaction Techniques for Human-AI Systems"
    if "interaction history" in lowered:
        return "Interaction Histories for Task Continuity"
    if "workflow provenance" in lowered:
        return "Provenance for Coordinating Collaborative Work"
    if "continuity" in lowered or "task resumption" in lowered:
        return "Records and Context for Resuming Work"
    if claims:
        claim_text = " ".join(
            str(claim.get("text") or "") for claim in claims
        ).lower()
        if "learning-to-defer" in claim_text or "learning to defer" in claim_text:
            return "Limits of Learning-to-Defer Collaboration"
        if "mixed-initiative" in claim_text or "mixed initiative" in claim_text:
            return "Mixed-Initiative Collaboration"
    if len(normalized_scope.split()) <= 2 or re.fullmatch(
        r"topic\s*\d+",
        normalized_scope,
        re.I,
    ):
        return "Evidence Across Prior Work"
    titled = normalize_academic_title(normalized_scope.title())
    titled = re.sub(
        r"\b(And|Or|For|Of|In|On|With|Since)\b",
        lambda match: match.group(1).lower(),
        titled,
    )
    return concise_heading(titled or "Related Work")


def claim_text_quality_issues(value: Any) -> list[str]:
    text = compact(value, 1200)
    issues: list[str] = []
    if not text:
        return ["claim text is empty"]
    if text.endswith("...") or text.endswith("…"):
        issues.append("claim ends with an unfinished ellipsis")
    if SOURCE_LOCAL_NUMERIC_CITATION_RE.search(text):
        issues.append("claim retains a source-local numeric citation marker")
    match = re.search(
        r"\b(?:suggests|shows|indicates|argues|finds)\s+that\s+([^.!?]+)[.!?]",
        text,
        flags=re.IGNORECASE,
    )
    if match:
        clause = match.group(1).strip()
        verb_pattern = (
            r"\b(?:is|are|was|were|be|been|being|has|have|had|can|could|may|might|"
            r"must|should|will|would|does|do|did|supports?|enables?|improves?|"
            r"reduces?|provides?|requires?|allows?|helps?|changes?|affects?|"
            r"demonstrates?|reveals?|offers?|creates?|captures?|records?)\b"
        )
        inflected_verb = re.search(
            r"(?<!\bthe )(?<!\ban )(?<!\ba )\b[a-z]{4,}(?:ed|ing)\b",
            clause,
            flags=re.IGNORECASE,
        )
        if (
            not re.search(verb_pattern, clause, flags=re.IGNORECASE)
            and not inflected_verb
        ):
            issues.append("claim contains an incomplete 'that' clause")
    return issues


GENERIC_OPENING_PATTERNS = (
    r"^in (?:today's|the) (?:rapidly )?(?:evolving|changing) (?:world|landscape)",
    r"^in recent years\b",
    r"^with the (?:rapid )?(?:rise|advent|growth|development) of\b",
    r"^as (?:artificial intelligence|ai) continues to\b",
    r"^(?:artificial intelligence|ai) (?:has|is) (?:rapidly |increasingly )",
    r"^a growing body of (?:research|literature|work)\b",
    r"^the (?:rapid|recent) (?:advancement|development|growth) of\b",
    r"^human-ai collaboration (?:has become|is becoming) increasingly\b",
    r"^the selected (?:evidence|papers|literature|work)\b",
    r"^this (?:section|related work|literature review) (?:discusses|reviews|examines)\b",
    r"^as (?:another )?example\b",
    r"^as (?:mentioned|noted|described)(?:\s+above)?\b",
)


def normalized_quality_tokens(value: Any) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", str(value or "").casefold())
    ignored = {
        "a", "an", "and", "about", "for", "from", "in", "of", "on", "or",
        "related", "review", "section", "since", "the", "to", "work", "write",
    }
    normalized = []
    for token in tokens:
        if token in ignored or re.fullmatch(r"(?:19|20)\d{2}", token):
            continue
        normalized.append(token[:-1] if len(token) > 4 and token.endswith("s") else token)
    return normalized


def heading_too_close_to_query(value: Any, packet: dict[str, Any]) -> bool:
    heading = re.sub(r"^related work\s*:\s*", "", str(value or ""), flags=re.IGNORECASE)
    heading_tokens = normalized_quality_tokens(heading)
    if not heading_tokens:
        return True
    heading_set = set(heading_tokens)
    for source in (packet.get("scope"), packet.get("request")):
        source_tokens = normalized_quality_tokens(source)
        if not source_tokens:
            continue
        source_set = set(source_tokens)
        overlap = len(heading_set & source_set)
        containment = overlap / max(1, min(len(heading_set), len(source_set)))
        length_ratio = min(len(heading_set), len(source_set)) / max(
            1, max(len(heading_set), len(source_set))
        )
        similarity = SequenceMatcher(
            None,
            " ".join(heading_tokens),
            " ".join(source_tokens),
        ).ratio()
        if (containment >= 0.9 and length_ratio >= 0.7) or similarity >= 0.84:
            return True
    return False


def sentence_quality_issues(value: Any, *, opening: bool = False) -> list[str]:
    text = " ".join(str(value or "").split()).strip()
    issues = claim_text_quality_issues(text)
    if not text:
        return list(dict.fromkeys(issues))
    if not re.search(r"[.!?][\"'’”)]*$", text):
        issues.append("sentence lacks terminal punctuation")
    if len(re.findall(r"\b[\w'-]+\b", text)) < 5:
        issues.append("sentence is too short to be a complete scholarly statement")
    if re.search(
        r"\b(?:although|because|including|such as|whereas|while|which|that|and|or|but|to)[.!?]$",
        text,
        flags=re.IGNORECASE,
    ):
        issues.append("sentence ends with an incomplete clause")
    if opening and any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in GENERIC_OPENING_PATTERNS):
        issues.append("paragraph uses a generic opening")
    if re.search(
        r"^(?:this|the) (?:paper|study|article|work) (?:discusses|presents|proposes|examines|explores)\b",
        text,
        flags=re.IGNORECASE,
    ):
        issues.append("sentence uses paper-by-paper summary framing")
    if re.search(
        r"\b(?:the selected evidence|the evidence packet|the annotations? (?:do|does) not "
        r"establish|coverage (?:is|remains) unresolved|the user proposed)\b",
        text,
        flags=re.IGNORECASE,
    ):
        issues.append("sentence exposes internal evidence-audit language")
    if re.search(r"\b(?:P|E|C|A|RB|TH|UT|RG|IG)-?\d{3,}\b", text):
        issues.append("sentence exposes an internal workflow ID")
    return list(dict.fromkeys(issues))


def sentences_are_repetitive(left: Any, right: Any) -> bool:
    left_tokens = normalized_quality_tokens(left)
    right_tokens = normalized_quality_tokens(right)
    if len(left_tokens) < 5 or len(right_tokens) < 5:
        return False
    left_text = " ".join(left_tokens)
    right_text = " ".join(right_tokens)
    if left_text == right_text:
        return True
    ratio = SequenceMatcher(None, left_text, right_text).ratio()
    overlap = len(set(left_tokens) & set(right_tokens)) / max(
        1, min(len(set(left_tokens)), len(set(right_tokens)))
    )
    return ratio >= 0.88 or (ratio >= 0.8 and overlap >= 0.85)


def paragraph_sentences(paragraph: dict[str, Any]) -> list[dict[str, Any]]:
    values = paragraph.get("sentences", []) or []
    return [value for value in values if isinstance(value, dict)]


def cited_sentence_text(text: Any, citation: str) -> str:
    value = strip_source_local_numeric_citations(text)
    if not value:
        return ""
    match = re.search(r"([.!?])([\"'’”)]*)$", value)
    if not citation:
        return value
    if match:
        stem = value[: match.start()].rstrip()
        return f"{stem} {citation}{match.group(1)}{match.group(2)}"
    return f"{value} {citation}."


def slug(value: Any, fallback: str = "paper") -> str:
    text = re.sub(r"[^A-Za-z0-9]+", "", str(value or ""))
    return text or fallback


def author_family_name(author: Any) -> str:
    text = " ".join(str(author or "").split()).strip()
    if not text:
        return "anon"
    if "," in text:
        return slug(text.split(",", 1)[0], "anon").lower()
    return slug(text.split()[-1], "anon").lower()


def citation_keys(papers: list[dict[str, Any]]) -> dict[str, str]:
    used: set[str] = set()
    keys: dict[str, str] = {}
    for paper in papers:
        paper_id = str(paper.get("id") or "")
        authors = paper.get("authors") or []
        first_author = authors[0] if isinstance(authors, list) and authors else ""
        year = slug(paper.get("year"), "nd").lower()
        title_word = next(
            (
                slug(word).lower()
                for word in str(paper.get("title") or "").split()
                if len(slug(word)) >= 4
            ),
            "paper",
        )
        base = f"{author_family_name(first_author)}{year}{title_word}"
        key = base
        suffix = 2
        while key in used:
            key = f"{base}{suffix}"
            suffix += 1
        used.add(key)
        keys[paper_id] = key
    return keys


def evidence_relation(relations: set[str]) -> str:
    canonical_relations = {canonical_task_relation(value) for value in relations}
    if "direct" in canonical_relations:
        return "direct"
    if "contextual" in canonical_relations:
        return "contextual"
    return "unrelated"


def paper_has_annotations(paper: dict[str, Any]) -> bool:
    return any(
        isinstance(annotation, dict)
        for annotation in paper.get("annotations", []) or []
    )


def synthesis_bibliography_papers(
    review: dict[str, Any],
    selection: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return cite-tagged papers in the task range, including unannotated ones."""
    eligible_ids = {
        str(paper_id)
        for paper_id in selection.get("eligible_session_paper_ids", []) or []
    }
    included_ids = {
        str(paper_id)
        for paper_id in selection.get("included_paper_ids", []) or []
    }
    excluded_ids = {
        str(paper_id)
        for paper_id in selection.get("excluded_paper_ids", []) or []
    }
    papers = []
    for paper in review.get("papers", []) or []:
        if not isinstance(paper, dict):
            continue
        paper_id = str(paper.get("id") or "")
        if not paper_id or str(paper.get("status") or "") != "cite":
            continue
        if eligible_ids and paper_id not in eligible_ids:
            continue
        if included_ids and paper_id not in included_ids:
            continue
        if paper_id in excluded_ids:
            continue
        papers.append(paper)
    return papers


def packet_paper(
    paper: dict[str, Any],
    citation_key: str,
) -> dict[str, Any]:
    annotated = paper_has_annotations(paper)
    return {
        "paper_id": str(paper.get("id") or ""),
        "citation_key": citation_key,
        "title": str(paper.get("title") or paper.get("id") or ""),
        "authors": [str(author) for author in paper.get("authors", []) or []],
        "year": paper.get("year") or "",
        "venue": str(paper.get("venue") or ""),
        "doi": str(paper.get("doi") or ""),
        "url": str(paper.get("url") or paper.get("pdf_url") or ""),
        "arxiv_id": str(paper.get("arxiv_id") or ""),
        "item_type": str(
            paper.get("item_type")
            or paper.get("itemType")
            or paper.get("type")
            or "article"
        ),
        "annotation_status": "annotated" if annotated else "not annotated",
        "has_annotations": annotated,
        "metadata_resolution": paper.get("citation_metadata") or {},
    }


def compact_excluded_evidence_for_package(
    excluded: list[Any],
    *,
    threshold: int = 120,
) -> list[Any]:
    """Represent large exclusion histories as auditable reason summaries."""
    if len(excluded) <= threshold:
        return list(excluded)
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for record in excluded:
        if not isinstance(record, dict):
            key = ("", "other")
            evidence_id = str(record)
        else:
            paper_id = str(record.get("paper_id") or "")
            reason = str(
                record.get("reason")
                or record.get("exclusion_reason")
                or record.get("category")
                or "other"
            )
            key = (paper_id, reason)
            evidence_id = str(
                record.get("evidence_id")
                or record.get("observation_id")
                or record.get("annotation_id")
                or record.get("item_id")
                or ""
            )
        summary = groups.setdefault(
            key,
            {
                "record_type": "excluded_evidence_summary",
                "paper_id": key[0],
                "reason": key[1],
                "count": 0,
                "sample_evidence_ids": [],
            },
        )
        summary["count"] += 1
        if evidence_id and len(summary["sample_evidence_ids"]) < 5:
            summary["sample_evidence_ids"].append(evidence_id)
    summaries = list(groups.values())
    if len(summaries) <= threshold:
        return summaries
    # A very broad paper history can still exceed the package budget when
    # grouped by paper. Collapse once more by reason while retaining counts.
    by_reason: dict[str, dict[str, Any]] = {}
    for summary in summaries:
        reason = str(summary.get("reason") or "other")
        aggregate = by_reason.setdefault(
            reason,
            {
                "record_type": "excluded_evidence_summary",
                "reason": reason,
                "count": 0,
                "paper_ids": [],
                "sample_evidence_ids": [],
            },
        )
        aggregate["count"] += int(summary.get("count") or 0)
        paper_id = str(summary.get("paper_id") or "")
        if paper_id and paper_id not in aggregate["paper_ids"]:
            aggregate["paper_ids"].append(paper_id)
        for evidence_id in summary.get("sample_evidence_ids", []) or []:
            if (
                evidence_id not in aggregate["sample_evidence_ids"]
                and len(aggregate["sample_evidence_ids"]) < 5
            ):
                aggregate["sample_evidence_ids"].append(evidence_id)
    return list(by_reason.values())[:threshold]


def build_evidence_packet(
    review: dict[str, Any],
    selection: dict[str, Any],
) -> dict[str, Any]:
    selected_ids = {
        str(paper_id)
        for paper_id in selection.get("selected_paper_ids", []) or []
    }
    eligible_session_ids = {
        str(paper_id)
        for paper_id in selection.get("eligible_session_paper_ids", []) or []
    }
    if eligible_session_ids:
        outside_session = selected_ids - eligible_session_ids
        if outside_session:
            raise ValueError(
                "Selected papers fall outside the current literature-review "
                "session: " + ", ".join(sorted(outside_session))
            )
    selected_papers = [
        paper
        for paper in review.get("papers", []) or []
        if isinstance(paper, dict)
        and str(paper.get("id") or "") in selected_ids
        and str(paper.get("status") or "") == "cite"
        and paper_has_annotations(paper)
    ]
    bibliography_source_papers = synthesis_bibliography_papers(review, selection)
    keys = citation_keys(bibliography_source_papers)
    bibliography_papers = [
        packet_paper(paper, keys[str(paper.get("id") or "")])
        for paper in bibliography_source_papers
    ]
    bibliography_by_id = {
        str(paper.get("paper_id") or ""): paper
        for paper in bibliography_papers
    }
    packet_papers = [
        bibliography_by_id[str(paper.get("id") or "")]
        for paper in selected_papers
        if str(paper.get("id") or "") in bibliography_by_id
    ]
    evidence_paper_ids = {
        str(paper.get("paper_id") or "") for paper in packet_papers
    }
    annotations_by_id: dict[tuple[str, str], dict[str, Any]] = {}
    for paper in selected_papers:
        paper_id = str(paper.get("id") or "")
        for annotation in paper.get("annotations", []) or []:
            if not isinstance(annotation, dict):
                continue
            for field in (
                "annotation_id",
                "annotation_record_id",
                "zotero_annotation_key",
                "key",
            ):
                annotation_id = str(annotation.get(field) or "")
                if annotation_id:
                    annotations_by_id[(paper_id, annotation_id)] = annotation

    by_ref: dict[str, dict[str, Any]] = {}
    selected_observations = [
        observation
        for observation in selection.get("selected_evidence", []) or []
        if isinstance(observation, dict)
        and str(observation.get("paper_id") or "") in evidence_paper_ids
    ]
    for observation in selected_observations:
        if not isinstance(observation, dict):
            continue
        paper_id = str(observation.get("paper_id") or "")
        if paper_id not in evidence_paper_ids:
            continue
        relation = str(observation.get("task_relation") or "direct")
        observation_stance = str(observation.get("task_stance") or "neutral")
        assessment_by_id = {
            str(assessment.get("annotation_id") or ""): assessment
            for assessment in observation.get("annotation_task_evidence", []) or []
            if isinstance(assessment, dict)
        }
        themes = {
            str(theme)
            for theme in observation.get("themes", []) or []
            if str(theme)
        }
        refs = [
            ref
            for ref in observation.get("evidence_refs", []) or []
            if isinstance(ref, dict)
        ]
        for ref in refs:
            annotation_id = str(ref.get("annotation_id") or "")
            source_annotation = annotations_by_id.get(
                (paper_id, annotation_id),
                {},
            )
            source_interpretation = (
                source_annotation.get("interpretation")
                if isinstance(source_annotation.get("interpretation"), dict)
                else {}
            )
            assessment = assessment_by_id.get(annotation_id, {})
            raw_ref_relation = str(assessment.get("relation") or relation)
            ref_relation = canonical_task_relation(raw_ref_relation)
            ref_stance = str(
                assessment.get("stance")
                or (
                    "contradicts"
                    if raw_ref_relation == "contradictory"
                    or any(
                        item.get("stance") == "contradicts"
                        for item in assessment.get("facet_relations", []) or []
                        if isinstance(item, dict)
                    )
                    else observation_stance
                )
            )
            relevant_judgments = [
                item for item in assessment.get("facet_relations") or []
                if item.get("facet") and canonical_task_relation(item.get("relation")) in {"direct", "contextual"}
            ]
            ref_facets = {item["facet"] for item in relevant_judgments}
            page = str(ref.get("page") or "")
            identity = f"{paper_id}|{annotation_id}|{page}"
            record = by_ref.setdefault(
                identity,
                {
                    "paper_id": paper_id,
                    "citation_key": keys.get(paper_id, paper_id),
                    "annotation_id": annotation_id,
                    "page": page,
                    "text": compact_complete(
                        source_annotation.get("quoted_text")
                        or source_annotation.get("text")
                        or ref.get("text")
                        or ref.get("summary")
                        or observation.get("content_interpretation")
                        or observation.get("claim"),
                        1600,
                    ),
                    "interpretation": preferred_complete_text(
                        source_interpretation.get("claim_candidate"),
                        source_interpretation.get("summary"),
                        ref.get("claim_candidate"),
                        ref.get("summary"),
                        observation.get("content_interpretation"),
                        observation.get("claim"),
                        source_annotation.get("quoted_text")
                        or source_annotation.get("text")
                        or ref.get("text"),
                        limit=1000,
                    ),
                    "researcher_comment": compact_complete(
                        source_annotation.get("user_comment")
                        or source_annotation.get("comment"),
                        600,
                    ),
                    "claim_candidate": preferred_complete_text(
                        source_interpretation.get("claim_candidate"),
                        ref.get("claim_candidate"),
                        source_interpretation.get("summary"),
                        ref.get("summary"),
                        observation.get("content_interpretation"),
                        observation.get("claim"),
                        source_annotation.get("quoted_text")
                        or source_annotation.get("text")
                        or ref.get("text"),
                        limit=900,
                    ),
                    "evidence_kind": str(ref.get("evidence_kind") or "descriptive_passage"),
                    "scope_limit": compact_complete(
                        source_interpretation.get("scope_limit")
                        or source_annotation.get("scope_limit")
                        or ref.get("scope_limit"),
                        500,
                    ),
                    "relations": set(),
                    "stances": set(),
                    "facet_findings": [],
                    "facets": set(),
                    "source_path": str(ref.get("source_path") or ""),
                },
            )
            record["relations"].add(ref_relation)
            record["stances"].add(ref_stance)
            record["facets"].update(ref_facets if assessment.get("facet_relations") else themes)
            for judgment in relevant_judgments:
                details = {
                    key: judgment[key] for key in ("supported_claim", "comparison_quote", "boundary_quote")
                    if judgment.get(key)
                }
                if details:
                    finding = {
                        "facet": judgment["facet"],
                        "relation": canonical_task_relation(judgment["relation"]),
                        "stance": judgment.get("stance") or "neutral",
                        **details,
                    }
                    if finding not in record["facet_findings"]:
                        record["facet_findings"].append(finding)

    evidence = []
    evidence_id_by_identity = {}
    for index, (identity, record) in enumerate(by_ref.items(), start=1):
        evidence_id = f"E{index:03d}"
        evidence_id_by_identity[identity] = evidence_id
        evidence.append(
            {
                "evidence_id": evidence_id,
                "paper_id": record["paper_id"],
                "citation_key": record["citation_key"],
                "annotation_id": record["annotation_id"],
                "page": record["page"],
                "text": record["text"],
                "interpretation": record["interpretation"],
                "researcher_comment": record["researcher_comment"],
                "claim_candidate": record["claim_candidate"],
                "evidence_kind": record["evidence_kind"],
                "scope_limit": record["scope_limit"],
                "relation": evidence_relation(record["relations"]),
                "stance": (
                    "contradicts"
                    if "contradicts" in record["stances"]
                    else "supports"
                    if "supports" in record["stances"]
                    else "neutral"
                ),
                "facet_findings": record["facet_findings"],
                "facets": sorted(record["facets"]),
                "source_path": record["source_path"],
                "readback_ids": [],
            }
        )
    readback_by_identity: dict[str, dict[str, Any]] = {}
    for observation in selected_observations:
        paper_id = str(observation.get("paper_id") or "")
        evidence_ids = []
        for ref in observation.get("evidence_refs", []) or []:
            if not isinstance(ref, dict):
                continue
            identity = (
                f"{paper_id}|{str(ref.get('annotation_id') or '')}|"
                f"{str(ref.get('page') or '')}"
            )
            evidence_id = evidence_id_by_identity.get(identity)
            if evidence_id:
                evidence_ids.append(evidence_id)
        interpretation = compact(
            observation.get("content_interpretation")
            or observation.get("claim"),
            900,
        )
        relation = str(observation.get("task_relation") or "direct")
        identity = (
            f"{paper_id}|{relation}|{interpretation}|"
            + ",".join(sorted(set(evidence_ids)))
        )
        record = readback_by_identity.setdefault(
            identity,
            {
                "paper_id": paper_id,
                "observed_fact": compact(observation.get("observed_fact"), 500),
                "interpretation": interpretation,
                "relation": relation,
                "facets": set(),
                "evidence_ids": set(),
                "observation_ids": set(),
                "source_claim_ids": set(),
                "claim_candidates": set(
                    str(value)
                    for value in observation.get("claim_candidates", []) or []
                    if str(value)
                ),
                "evidence_kinds": set(
                    str(value)
                    for value in observation.get("evidence_kinds", []) or []
                    if str(value)
                ),
                "scope_limits": set(
                    str(value)
                    for value in observation.get("scope_limits", []) or []
                    if str(value)
                ),
                "inferred_intent": str(observation.get("inferred_intent") or ""),
                "intent_confidence": (
                    (observation.get("intent_inference") or {}).get("confidence")
                    if isinstance(observation.get("intent_inference"), dict)
                    else observation.get("confidence")
                ),
            },
        )
        record["facets"].update(
            str(theme)
            for theme in observation.get("themes", []) or []
            if str(theme)
        )
        record["claim_candidates"].update(
            str(value)
            for value in observation.get("claim_candidates", []) or []
            if str(value)
        )
        record["evidence_kinds"].update(
            str(value)
            for value in observation.get("evidence_kinds", []) or []
            if str(value)
        )
        record["scope_limits"].update(
            str(value)
            for value in observation.get("scope_limits", []) or []
            if str(value)
        )
        record["evidence_ids"].update(evidence_ids)
        if not record["claim_candidates"] and interpretation:
            record["claim_candidates"].add(interpretation)
        if observation.get("observation_id"):
            record["observation_ids"].add(str(observation["observation_id"]))
        if observation.get("claim_id"):
            record["source_claim_ids"].add(str(observation["claim_id"]))

    semantic_readback = []
    evidence_map = {
        str(item.get("evidence_id") or ""): item
        for item in evidence
    }
    for index, record in enumerate(readback_by_identity.values(), start=1):
        readback_id = f"RB{index:03d}"
        evidence_ids = sorted(record["evidence_ids"])
        semantic_readback.append(
            {
                "readback_id": readback_id,
                "paper_id": record["paper_id"],
                "observation_ids": sorted(record["observation_ids"]),
                "source_claim_ids": sorted(record["source_claim_ids"]),
                "observed_fact": record["observed_fact"],
                "interpretation": record["interpretation"],
                "claim_candidates": sorted(record["claim_candidates"]),
                "evidence_kinds": sorted(record["evidence_kinds"]),
                "scope_limits": sorted(record["scope_limits"]),
                "relation": record["relation"],
                "facets": sorted(record["facets"]),
                "inferred_intent": record["inferred_intent"],
                "intent_confidence": record["intent_confidence"],
                "evidence_ids": evidence_ids,
            }
        )
        for evidence_id in evidence_ids:
            if evidence_id in evidence_map:
                evidence_map[evidence_id]["readback_ids"].append(readback_id)
    evidence_ids_by_annotation: dict[str, list[str]] = {}
    for item in evidence:
        annotation_id = str(item.get("annotation_id") or "")
        if annotation_id:
            evidence_ids_by_annotation.setdefault(annotation_id, []).append(
                str(item.get("evidence_id") or "")
            )
    contradiction_groups = []
    for group in selection.get("contradiction_groups", []) or []:
        if not isinstance(group, dict):
            continue
        contradiction_groups.append(
            {
                **group,
                "support_evidence_ids": list(
                    dict.fromkeys(
                        evidence_id
                        for annotation_id in group.get("support_annotation_ids", []) or []
                        for evidence_id in evidence_ids_by_annotation.get(str(annotation_id), [])
                    )
                ),
                "contradiction_evidence_ids": list(
                    dict.fromkeys(
                        evidence_id
                        for annotation_id in group.get("contradiction_annotation_ids", []) or []
                        for evidence_id in evidence_ids_by_annotation.get(str(annotation_id), [])
                    )
                ),
            }
        )
    comparative_by_facet: dict[str, dict[str, set[str]]] = {}
    for item in evidence:
        if str(item.get("relation") or "") not in {"direct", "contextual"}:
            continue
        paper_id = str(item.get("paper_id") or "")
        evidence_id = str(item.get("evidence_id") or "")
        for facet in item.get("facets", []) or []:
            facet_key = str(facet or "").strip()
            if not facet_key:
                continue
            record = comparative_by_facet.setdefault(
                facet_key,
                {"paper_ids": set(), "evidence_ids": set()},
            )
            record["paper_ids"].add(paper_id)
            record["evidence_ids"].add(evidence_id)
    comparative_opportunities = [
        {
            "facet": facet,
            "paper_ids": sorted(record["paper_ids"]),
            "evidence_ids": sorted(record["evidence_ids"]),
        }
        for facet, record in sorted(comparative_by_facet.items())
        if len(record["paper_ids"]) >= 2
    ]
    evidence_status = str(
        (selection.get("evidence_sufficiency") or {}).get("status") or "unknown"
    )
    if evidence_status == "limited":
        evidence_status = "partial"
    direct_evidence_count = sum(
        1 for item in evidence if str(item.get("relation") or "") == "direct"
    )
    contextual_evidence_count = sum(
        1 for item in evidence if str(item.get("relation") or "") == "contextual"
    )
    evidence_papers_count = len(
        {
            str(item.get("paper_id") or "")
            for item in evidence
            if str(item.get("paper_id") or "")
        }
    )
    evidence_units_per_paper = (
        round(len(evidence) / evidence_papers_count, 2)
        if evidence_papers_count
        else 0.0
    )
    evidence_density = (
        "sparse"
        if len(evidence) <= max(2, evidence_papers_count)
        or direct_evidence_count == 0
        else "moderate"
        if len(evidence) < 2 * evidence_papers_count
        else "rich"
    )
    coverage_by_facet = {
        " ".join(str(row.get("facet") or "").casefold().split()): row
        for row in selection.get("claim_coverage_matrix", []) or []
        if isinstance(row, dict) and str(row.get("facet") or "").strip()
    }
    evidence_ids_by_annotation: dict[str, list[str]] = {}
    for item in evidence:
        annotation_id = str(item.get("annotation_id") or "")
        evidence_id = str(item.get("evidence_id") or "")
        if annotation_id and evidence_id:
            evidence_ids_by_annotation.setdefault(annotation_id, []).append(evidence_id)
    gap_adjudications = []
    gap_adjudication_by_id = {}
    for verdict in selection.get("gap_adjudications", []) or []:
        if not isinstance(verdict, dict) or not verdict.get("target_id"):
            continue
        normalized = {
            **verdict,
            "supporting_evidence_ids": list(
                dict.fromkeys(
                    evidence_id
                    for annotation_id in verdict.get("supporting_annotation_ids", []) or []
                    for evidence_id in evidence_ids_by_annotation.get(str(annotation_id), [])
                )
            ),
            "counterevidence_ids": list(
                dict.fromkeys(
                    evidence_id
                    for annotation_id in verdict.get("counterevidence_ids", []) or []
                    for evidence_id in evidence_ids_by_annotation.get(str(annotation_id), [])
                )
            ),
        }
        gap_adjudications.append(normalized)
        gap_adjudication_by_id[str(normalized["target_id"])] = normalized
    research_gap_targets = []
    for target in selection.get("research_gap_targets", []) or review.get(
        "research_gap_targets", []
    ) or []:
        if not isinstance(target, dict):
            continue
        facet = " ".join(str(target.get("facet") or "").split())
        coverage = coverage_by_facet.get(facet.casefold(), {})
        research_gap_targets.append(
            {
                **target,
                "coverage_status": (
                    "unresolved"
                    if str(
                        (gap_adjudication_by_id.get(str(target.get("target_id") or "")) or {}).get("status")
                    ) == "challenged"
                    else str(
                        (gap_adjudication_by_id.get(str(target.get("target_id") or "")) or {}).get("status")
                        or coverage.get("status")
                        or "uncovered"
                    )
                ),
                "direct_paper_ids": list(coverage.get("direct_paper_ids") or []),
                "contextual_paper_ids": list(
                    coverage.get("contextual_paper_ids") or []
                ),
            }
        )
    claim_evidence_paper_ids = {
        str(item.get("paper_id") or "")
        for item in evidence
        if str(item.get("paper_id") or "")
    }
    requested_section_structure = []
    for item in review.get("synthesis_categories", []) or []:
        if not isinstance(item, dict) or not str(item.get("name") or "").strip():
            continue
        section_paper_ids = [
            str(paper_id)
            for paper_id in item.get("paper_ids", []) or []
            if str(paper_id) in claim_evidence_paper_ids
        ]
        if not section_paper_ids:
            continue
        requested_section_structure.append(
            {
                "name": str(item.get("name") or ""),
                "order": len(requested_section_structure) + 1,
                "focus": compact(item.get("focus"), 360),
                "paper_ids": section_paper_ids,
            }
        )
    case_payload = {
        "selection_id": str(selection.get("id") or ""),
        "review_id": str(
            selection.get("review_id") or review.get("review_id") or ""
        ),
        "eligible_session_paper_ids": sorted(eligible_session_ids),
        "request": str(selection.get("request") or ""),
        "original_prompt": str(review.get("prompt") or selection.get("request") or ""),
        "scope": str(selection.get("scope") or ""),
        "workflow_origin": str(review.get("workflow_origin") or "search_first"),
        "source": dict(review.get("source") or {}),
        "literature_scope": list(
            selection.get("literature_scope")
            or review.get("literature_scope")
            or []
        ),
        "current_contribution": dict(
            selection.get("current_contribution")
            or review.get("current_contribution")
            or {}
        ),
        "positive_constraints": list(selection.get("positive_constraints", []) or []),
        "negative_constraints": list(selection.get("negative_constraints", []) or []),
        "unresolved_facets": list(selection.get("unresolved_scope_facets", []) or []),
        "evidence_status": evidence_status,
        "evidence_profile": {
            "density": evidence_density,
            "paper_count": evidence_papers_count,
            "evidence_unit_count": len(evidence),
            "direct_evidence_count": direct_evidence_count,
            "contextual_evidence_count": contextual_evidence_count,
            "evidence_units_per_paper": evidence_units_per_paper,
            "writing_strategy": (
                "concise_evidence_bounded_synthesis"
                if evidence_density == "sparse"
                else "focused_thematic_synthesis"
                if evidence_density == "moderate"
                else "full_thematic_synthesis"
            ),
        },
        "citation_metadata": selection.get("citation_metadata") or {},
        "claim_coverage_matrix": selection.get("claim_coverage_matrix") or [],
        "research_gap_targets": research_gap_targets,
        "gap_adjudications": gap_adjudications,
        "paper_evidence_review": list(selection.get("paper_evidence_review") or []),
        "relevant_but_insufficient_paper_ids": list(
            selection.get("relevant_but_insufficient_paper_ids") or []
        ),
        "requested_synthesis_themes": [
            {
                "theme_id": str(item.get("theme_id") or f"UT-{index:03d}"),
                "name": compact(item.get("name"), 160),
                "source_basis": "explicit_user_prompt",
                "priority": "required",
            }
            for index, item in enumerate(
                selection.get("requested_synthesis_themes")
                or review.get("requested_synthesis_themes")
                or [],
                start=1,
            )
            if isinstance(item, dict) and compact(item.get("name"), 160)
        ],
        "contradiction_groups": contradiction_groups,
        "comparative_opportunities": comparative_opportunities,
        "requested_section_structure": requested_section_structure,
        "organization_guidance": {
            "instruction": compact(
                (review.get("corpus_organization") or {}).get("instruction"),
                1200,
            ),
            "rationale": compact(
                (review.get("corpus_organization") or {}).get("rationale"),
                500,
            ),
            "source": str(
                (review.get("corpus_organization") or {}).get("source") or ""
            ),
        },
        "papers": packet_papers,
        "bibliography_papers": bibliography_papers,
        "bibliography_only_paper_ids": [
            str(paper.get("paper_id") or "")
            for paper in bibliography_papers
            if str(paper.get("paper_id") or "") not in evidence_paper_ids
        ],
        "semantic_readback": semantic_readback,
        "annotations": evidence,
        "evidence": evidence,
    }
    common_ground = refresh_literature_common_ground(review, selection=selection)
    raw_event_refs = list(
        dict.fromkeys(
            str(event_id)
            for observation in selected_observations
            for event_id in (
                observation.get("event_ids")
                or observation.get("event_refs")
                or observation.get("evidence_event_ids")
                or []
            )
            if event_id
        )
    )
    artifact_refs = list(
        dict.fromkeys(
            str(ref)
            for observation in selected_observations
            for ref in observation.get("artifact_refs") or []
            if ref
        )
    )
    artifact_refs.extend(
        str(item.get("source_path") or "")
        for item in evidence
        if item.get("source_path")
    )
    annotation_relations = [
        {
            "relation_id": f"ER-{item.get('evidence_id')}",
            "subject_id": item.get("evidence_id"),
            "paper_id": item.get("paper_id"),
            "annotation_id": item.get("annotation_id"),
            "relation": item.get("relation"),
            "facets": item.get("facets") or [],
        }
        for item in evidence
    ]
    relations = [
        *grounding_pipeline_relations(
            review,
            str(selection.get("grounding_pipeline_id") or ""),
        ),
        *annotation_relations,
    ]
    supporting_episodes = select_supporting_episodes(
        review.get("interaction_episodes") or [],
        selected_observations,
        raw_event_refs,
    )
    package_exclusions = compact_excluded_evidence_for_package(
        selection.get("excluded") or []
    )
    package = build_common_evidence_package(
        case_id="literature_review",
        session_id=str(review.get("review_id") or selection.get("review_id") or ""),
        task_state=review.get("task_state") or selection.get("task_state") or {},
        request=str(selection.get("request") or ""),
        selected_observations=selected_observations,
        supporting_episodes=supporting_episodes,
        artifact_refs=artifact_refs,
        raw_event_refs=raw_event_refs,
        evidence_relations=relations,
        explicit_judgments=common_ground.get("explicit_judgments") or [],
        excluded_evidence=package_exclusions,
        sufficiency=selection.get("evidence_sufficiency") or {},
        provenance={
            "selection_id": str(selection.get("id") or ""),
            "grounding_pipeline_id": str(selection.get("grounding_pipeline_id") or ""),
            "review_id": str(review.get("review_id") or ""),
            "selected_paper_ids": list(selection.get("selected_paper_ids") or []),
            "selected_annotation_ids": list(selection.get("selected_annotation_ids") or []),
            "selected_claim_ids": list(selection.get("selected_claim_ids") or []),
        },
        case_payload=case_payload,
        common_ground=common_ground,
    )
    record_evidence_package(review, package)
    attach_evidence_package(
        review,
        pipeline_id=str(selection.get("grounding_pipeline_id") or ""),
        package=package,
    )
    # Root aliases preserve existing writers and exported artifact readers while
    # case_payload remains the canonical workflow-specific representation.
    return {**package, **case_payload, "packet_id": package["package_id"]}


def deterministic_claim_plan(packet: dict[str, Any]) -> dict[str, Any]:
    claims = []
    evidence_by_id = {
        str(item.get("evidence_id") or ""): item
        for item in packet.get("evidence", []) or []
    }
    opportunities = packet.get("comparative_opportunities", []) or []
    if opportunities:
        opportunity = opportunities[0]
        chosen = []
        seen_papers = set()
        candidates = [
            evidence_by_id[str(evidence_id)]
            for evidence_id in opportunity.get("evidence_ids", []) or []
            if str(evidence_id) in evidence_by_id
        ]
        for evidence in sorted(candidates, key=lambda item: item.get("relation") != "direct"):
            paper_id = str(evidence.get("paper_id") or "")
            if not paper_id or paper_id in seen_papers:
                continue
            seen_papers.add(paper_id)
            chosen.append(evidence)
            if len(chosen) == 2:
                break
        if len(chosen) == 2:
            comparison_parts = [
                normalize_source_author_voice(
                    strip_source_local_numeric_citations(
                        preferred_complete_text(
                            item.get("claim_candidate"),
                            item.get("interpretation"),
                            item.get("text"),
                            limit=420,
                        )
                    )
                ).rstrip(".?!")
                for item in chosen
            ]
            comparison_parts = [
                value[:1].lower() + value[1:] if value else value
                for value in comparison_parts
            ]
            claims.append(
                {
                    "claim_id": "C001",
                    "text": (
                        "Across the cited studies, one line of work reports that "
                        + comparison_parts[0]
                        + ", while another reports that "
                        + comparison_parts[1]
                        + "."
                    ),
                    "readback_ids": list(
                        dict.fromkeys(
                            readback_id
                            for item in chosen
                            for readback_id in item.get("readback_ids", []) or []
                        )
                    ),
                    "evidence_ids": [str(item.get("evidence_id") or "") for item in chosen],
                    "claim_type": "comparison",
                    "certainty": "qualified",
                    "priority": "mandatory",
                }
            )
    claim_offset = len(claims)
    for index, evidence in enumerate(packet.get("evidence", []) or [], start=1):
        relation = str(evidence.get("relation") or "direct")
        stance = str(evidence.get("stance") or "neutral")
        claim_type = (
            "limitation"
            if stance == "contradicts"
            else "background"
            if relation == "contextual"
            else "synthesis"
        )
        text = preferred_complete_text(
            evidence.get("claim_candidate"),
            evidence.get("interpretation"),
            evidence.get("text"),
            limit=420,
        )
        text = strip_source_local_numeric_citations(text)
        text = normalize_source_author_voice(text)
        text = normalize_source_discourse(text)
        text = re.sub(r"^Evidence for [^:]+:\s*", "", text, flags=re.IGNORECASE)
        if relation == "contextual":
            contextual_text = text.rstrip(".?!")
            if contextual_text:
                contextual_text = contextual_text[:1].lower() + contextual_text[1:]
            contextual_prefixes = (
                "The cited work indicates that ",
                "A complementary account suggests that ",
                "Related analysis highlights that ",
            )
            text = (
                contextual_prefixes[(index - 1) % len(contextual_prefixes)]
                + contextual_text
                + "."
            )
        elif stance == "contradicts":
            text = "The selected evidence identifies a limitation: " + text
        claims.append(
            {
                "claim_id": f"C{index + claim_offset:03d}",
                "text": text,
                "readback_ids": list(evidence.get("readback_ids", []) or []),
                "evidence_ids": [evidence["evidence_id"]],
                "claim_type": claim_type,
                "certainty": (
                    "qualified"
                    if relation != "direct" or stance == "contradicts"
                    else "supported"
                ),
                "priority": "optional",
            }
        )
    contribution = packet.get("current_contribution") or {}
    artifact = re.sub(
        r"^(?:a|an|the)\s+",
        "",
        compact_complete(contribution.get("artifact"), 180),
        flags=re.I,
    )
    if artifact and packet.get("evidence"):
        direct_evidence = [
            item
            for item in packet.get("evidence", []) or []
            if str(item.get("relation") or "direct") == "direct"
        ]
        positioning_evidence = (direct_evidence or list(packet.get("evidence", []) or []))[:2]
        def capability_infinitive(value: Any) -> str:
            phrase = compact_complete(value, 180).rstrip(". ")
            if not phrase:
                return ""
            first, separator, remainder = phrase.partition(" ")
            lowered = first.casefold()
            if lowered == "goes":
                first = "go"
            elif lowered == "does":
                first = "do"
            elif lowered == "has":
                first = "have"
            elif lowered.endswith("s") and not lowered.endswith("ss"):
                first = first[:-1]
            return first + (separator + remainder if separator else "")

        capabilities = [
            capability_infinitive(value)
            for value in contribution.get("capabilities", []) or []
        ]
        capability_text = "; to ".join(
            value for value in capabilities if value
        )
        position_text = (
            "Building on these documented approaches, the present work investigates "
            f"the proposed {artifact}"
        )
        if capability_text:
            position_text += f", which is intended to {capability_text}"
        position_text = position_text.rstrip(". ") + "."
        claims.append(
            {
                "claim_id": f"C{len(claims) + 1:03d}",
                "text": position_text,
                "readback_ids": list(
                    dict.fromkeys(
                        readback_id
                        for item in positioning_evidence
                        for readback_id in item.get("readback_ids", []) or []
                    )
                ),
                "evidence_ids": [
                    str(item.get("evidence_id") or "")
                    for item in positioning_evidence
                ],
                "claim_type": "positioning",
                "certainty": "qualified",
                "priority": "mandatory",
            }
        )
    section_heading = thematic_heading(packet.get("scope"), claims)
    requested_sections = packet.get("requested_section_structure", []) or []
    if requested_sections:
        def claim_papers(claim: dict[str, Any]) -> set[str]:
            return {
                str(evidence_by_id.get(str(evidence_id), {}).get("paper_id") or "")
                for evidence_id in claim.get("evidence_ids", []) or []
                if str(evidence_by_id.get(str(evidence_id), {}).get("paper_id") or "")
            }

        def section_affinity(
            requested: dict[str, Any],
            claim: dict[str, Any],
        ) -> int:
            section_tokens = set(
                normalized_quality_tokens(
                    " ".join(
                        [
                            str(requested.get("name") or ""),
                            str(requested.get("focus") or ""),
                        ]
                    )
                )
            )
            claim_context = [str(claim.get("text") or "")]
            for evidence_id in claim.get("evidence_ids", []) or []:
                evidence = evidence_by_id.get(str(evidence_id), {})
                claim_context.extend(
                    [
                        str(evidence.get("claim_candidate") or ""),
                        str(evidence.get("interpretation") or ""),
                        str(evidence.get("text") or ""),
                        " ".join(str(value) for value in evidence.get("facets", []) or []),
                    ]
                )
            return len(
                section_tokens
                & set(normalized_quality_tokens(" ".join(claim_context)))
            )

        requested_paper_sets = [
            {
                str(paper_id)
                for paper_id in requested.get("paper_ids", []) or []
                if str(paper_id)
            }
            for requested in requested_sections
        ]
        claim_paper_sets = [claim_papers(claim) for claim in claims]
        candidates: dict[int, list[int]] = {}
        for section_index, requested in enumerate(requested_sections):
            requested_papers = requested_paper_sets[section_index]
            matching = [
                claim_index
                for claim_index, paper_ids in enumerate(claim_paper_sets)
                if requested_papers & paper_ids
            ]
            candidates[section_index] = sorted(
                matching,
                key=lambda claim_index: (
                    0
                    if claims[claim_index].get("claim_type")
                    in {"synthesis", "background", "limitation"}
                    else 1
                    if claims[claim_index].get("claim_type") == "comparison"
                    else 2,
                    -section_affinity(requested, claims[claim_index]),
                    len(claims[claim_index].get("evidence_ids", []) or []),
                    claim_index,
                ),
            )

        # Reserve one distinct grounded claim for every confirmed subsection
        # before distributing the rest. This prevents an earlier subsection
        # from consuming every annotation from a paper shared by later sections.
        claim_owner: dict[int, int] = {}

        def reserve_claim(section_index: int, visited: set[int]) -> bool:
            for claim_index in candidates.get(section_index, []):
                if claim_index not in claim_owner:
                    claim_owner[claim_index] = section_index
                    return True
            for claim_index in candidates.get(section_index, []):
                if claim_index in visited:
                    continue
                visited.add(claim_index)
                current_owner = claim_owner.get(claim_index)
                if current_owner is not None and reserve_claim(current_owner, visited):
                    claim_owner[claim_index] = section_index
                    return True
            return False

        for section_index in sorted(
            range(len(requested_sections)),
            key=lambda value: (len(candidates.get(value, [])), value),
        ):
            reserve_claim(section_index, set())

        section_claims: list[list[dict[str, Any]]] = [
            [] for _ in requested_sections
        ]
        assigned_claim_indexes: set[int] = set()
        for claim_index, section_index in claim_owner.items():
            section_claims[section_index].append(claims[claim_index])
            assigned_claim_indexes.add(claim_index)

        for claim_index, claim in enumerate(claims):
            if claim_index in assigned_claim_indexes:
                continue
            eligible_sections = [
                section_index
                for section_index, requested_papers in enumerate(requested_paper_sets)
                if requested_papers & claim_paper_sets[claim_index]
            ]
            if not eligible_sections and claim.get("claim_type") == "positioning":
                eligible_sections = [len(requested_sections) - 1]
            if not eligible_sections:
                continue
            destination = max(
                eligible_sections,
                key=lambda section_index: (
                    section_affinity(requested_sections[section_index], claim)
                    - (3 * len(section_claims[section_index])),
                    -len(section_claims[section_index]),
                    -section_index,
                ),
            )
            section_claims[destination].append(claim)
            assigned_claim_indexes.add(claim_index)

        structured_sections = []
        for section_index, requested in enumerate(requested_sections):
            ordered_claims = sorted(
                section_claims[section_index],
                key=lambda claim: claims.index(claim),
            )
            if ordered_claims:
                structured_sections.append(
                    {
                        "title": str(requested.get("name") or "")[:80],
                        "claims": ordered_claims,
                    }
                )
        if structured_sections:
            return attach_argument_plan({
                "title": f"Related Work: {section_heading}",
                "sections": structured_sections,
            }, packet)
    fallback_plan = {
        "title": f"Related Work: {section_heading}",
        "sections": [
            {
                "title": section_heading,
                "claims": claims,
            }
        ],
    }
    if not packet.get("requested_synthesis_themes"):
        fallback_plan["theme_plan"] = inferred_argument_themes(packet)
    return attach_argument_plan(fallback_plan, packet)


def inferred_argument_themes(packet: dict[str, Any]) -> list[dict[str, Any]]:
    """Choose specific cross-paper facets for a deterministic fallback plan."""
    density = str((packet.get("evidence_profile") or {}).get("density") or "")
    limit = 4 if density == "rich" else 3 if density == "moderate" else 2
    generic_tokens = {
        "ai",
        "artificial",
        "collaboration",
        "computer",
        "genai",
        "hci",
        "human",
        "intelligence",
        "interaction",
        "research",
        "system",
    }
    candidates = []
    for opportunity in packet.get("comparative_opportunities", []) or []:
        if not isinstance(opportunity, dict):
            continue
        paper_ids = list(
            dict.fromkeys(
                str(value) for value in opportunity.get("paper_ids", []) or [] if str(value)
            )
        )
        evidence_ids = list(
            dict.fromkeys(
                str(value)
                for value in opportunity.get("evidence_ids", []) or []
                if str(value)
            )
        )
        facet = compact(opportunity.get("facet"), 180)
        tokens = set(normalized_quality_tokens(facet))
        distinctive = tokens - generic_tokens
        if (
            len(paper_ids) < 2
            or not evidence_ids
            or not distinctive
            or len(facet.split()) > 8
        ):
            continue
        titled_facet = re.sub(
            r"\b(And|Or|For|Of|In|On|With|By)\b",
            lambda match: match.group(1).lower(),
            facet.title(),
        )
        candidates.append(
            {
                "title": concise_heading(normalize_academic_title(titled_facet)),
                "paper_ids": paper_ids,
                "evidence_ids": evidence_ids,
                "tokens": tokens,
            }
        )

    selected = []
    for candidate in candidates:
        if any(
            candidate["title"].casefold() == item["title"].casefold()
            or (
                len(candidate["tokens"] & item["tokens"])
                / max(1, min(len(candidate["tokens"]), len(item["tokens"])))
                >= 0.8
            )
            for item in selected
        ):
            continue
        selected.append(candidate)
        if len(selected) == limit:
            break
    return [
        {
            "theme_id": f"TH-{index:03d}",
            "title": item["title"],
            "source_basis": "deterministic_evidence_grouping",
            "requested_theme_id": "",
            "relationship": "synthesis",
            "paper_ids": item["paper_ids"],
            "evidence_ids": item["evidence_ids"],
        }
        for index, item in enumerate(selected, start=1)
    ]


def organize_sections_for_requested_themes(
    plan: dict[str, Any],
    packet: dict[str, Any],
    evidence_map: dict[str, dict[str, Any]],
    themes: list[dict[str, Any]] | None = None,
) -> None:
    """Turn grounded themes into real, non-duplicated sections."""
    if packet.get("requested_section_structure"):
        return
    requested = [
        item
        for item in (
            themes
            if themes is not None
            else packet.get("requested_synthesis_themes", []) or []
        )
        if isinstance(item, dict) and str(item.get("theme_id") or "")
    ]
    if len(requested) < 2:
        return

    raw_sections = [
        section
        for section in plan.get("sections", []) or []
        if isinstance(section, dict)
    ]
    claim_records = [
        (claim, str(section.get("theme_id") or ""))
        for section in raw_sections
        for claim in section.get("claims", []) or []
        if isinstance(claim, dict)
    ]
    if not claim_records:
        return

    requested_by_id = {
        str(item.get("theme_id") or ""): item for item in requested
    }
    evidence_hints: dict[str, set[str]] = {
        theme_id: set() for theme_id in requested_by_id
    }
    for theme in plan.get("theme_plan", []) or []:
        if not isinstance(theme, dict):
            continue
        requested_theme_id = str(
            theme.get("requested_theme_id") or theme.get("theme_id") or ""
        )
        if requested_theme_id not in evidence_hints:
            continue
        evidence_hints[requested_theme_id].update(
            str(value)
            for value in theme.get("evidence_ids", []) or []
            if str(value) in evidence_map
        )

    paper_titles = {
        str(paper.get("paper_id") or ""): str(paper.get("title") or "")
        for paper in packet.get("papers", []) or []
        if isinstance(paper, dict)
    }

    def claim_tokens(claim: dict[str, Any]) -> set[str]:
        context = [str(claim.get("text") or "")]
        for evidence_id in claim.get("evidence_ids", []) or []:
            evidence = evidence_map.get(str(evidence_id), {})
            context.extend(
                [
                    str(evidence.get("claim_candidate") or ""),
                    str(evidence.get("interpretation") or ""),
                    str(evidence.get("text") or ""),
                    " ".join(str(value) for value in evidence.get("facets", []) or []),
                    paper_titles.get(str(evidence.get("paper_id") or ""), ""),
                ]
            )
        return set(normalized_quality_tokens(" ".join(context)))

    claim_token_sets = [claim_tokens(claim) for claim, _ in claim_records]
    theme_token_sets = {
        theme_id: set(
            normalized_quality_tokens(
                " ".join(
                    str(theme.get(field) or "")
                    for field in ("name", "title", "focus", "description")
                )
            )
        )
        for theme_id, theme in requested_by_id.items()
    }

    def affinity(theme_id: str, claim_index: int) -> int:
        claim, source_theme_id = claim_records[claim_index]
        evidence_ids = {
            str(value) for value in claim.get("evidence_ids", []) or []
        }
        score = 0
        if source_theme_id == theme_id:
            score += 1000
        score += 100 * len(evidence_ids & evidence_hints[theme_id])
        score += 5 * len(theme_token_sets[theme_id] & claim_token_sets[claim_index])
        return score

    candidates = {
        theme_id: sorted(
            [
                claim_index
                for claim_index in range(len(claim_records))
                if affinity(theme_id, claim_index) > 0
                and claim_records[claim_index][0].get("claim_type") != "positioning"
            ],
            key=lambda claim_index: (
                -affinity(theme_id, claim_index),
                1
                if claim_records[claim_index][0].get("claim_type") == "positioning"
                else 0,
                claim_index,
            ),
        )
        for theme_id in requested_by_id
    }
    claim_owner: dict[int, str] = {}

    def reserve_claim(theme_id: str, visited: set[int]) -> bool:
        for claim_index in candidates[theme_id]:
            if claim_index not in claim_owner:
                claim_owner[claim_index] = theme_id
                return True
        for claim_index in candidates[theme_id]:
            if claim_index in visited:
                continue
            visited.add(claim_index)
            current_owner = claim_owner.get(claim_index)
            if current_owner and reserve_claim(current_owner, visited):
                claim_owner[claim_index] = theme_id
                return True
        return False

    requested_order = list(requested_by_id)
    for theme_id in sorted(
        requested_by_id,
        key=lambda value: (len(candidates[value]), requested_order.index(value)),
    ):
        if candidates[theme_id]:
            reserve_claim(theme_id, set())

    active_theme_ids = [
        theme_id for theme_id in requested_by_id if theme_id in claim_owner.values()
    ]
    if not active_theme_ids:
        return
    for claim_index, (claim, _) in enumerate(claim_records):
        if claim_index in claim_owner:
            continue
        if claim.get("claim_type") == "positioning":
            claim_owner[claim_index] = active_theme_ids[-1]
            continue
        owned_counts = {
            theme_id: sum(
                1 for owner in claim_owner.values() if owner == theme_id
            )
            for theme_id in active_theme_ids
        }
        scored = [
            (affinity(theme_id, claim_index), theme_id)
            for theme_id in active_theme_ids
        ]
        best_score, best_theme_id = max(
            scored,
            key=lambda item: (
                item[0],
                -owned_counts[item[1]],
                -active_theme_ids.index(item[1]),
            ),
        )
        if best_score > 0:
            claim_owner[claim_index] = best_theme_id
        elif claim.get("claim_type") == "comparison":
            claim_owner[claim_index] = active_theme_ids[-1]

    organized_sections = []
    for theme_id, theme in requested_by_id.items():
        assigned_claims = [
            claim_records[claim_index][0]
            for claim_index in range(len(claim_records))
            if claim_owner.get(claim_index) == theme_id
        ]
        if not assigned_claims:
            continue
        organized_sections.append(
            {
                "theme_id": theme_id,
                "title": concise_heading(
                    normalize_academic_title(
                        theme.get("name") or theme.get("title") or "Related Work"
                    )
                ),
                "claims": assigned_claims,
            }
        )
    if organized_sections:
        plan["sections"] = organized_sections


def attach_argument_plan(
    plan: dict[str, Any],
    packet: dict[str, Any],
) -> dict[str, Any]:
    """Attach a deterministic, provenance-bounded theme and gap plan."""
    evidence_map = {
        str(item.get("evidence_id") or ""): item
        for item in packet.get("evidence", []) or []
    }
    requested = list(packet.get("requested_synthesis_themes", []) or [])
    prior_theme_plan = [
        item
        for item in plan.get("theme_plan", []) or []
        if isinstance(item, dict) and str(item.get("theme_id") or "")
    ]
    organize_sections_for_requested_themes(
        plan,
        packet,
        evidence_map,
        themes=requested or prior_theme_plan,
    )
    requested_by_id = {
        str(item.get("theme_id") or ""): item
        for item in requested
        if isinstance(item, dict) and str(item.get("theme_id") or "")
    }
    prior_theme_by_id = {
        str(item.get("theme_id") or ""): item for item in prior_theme_plan
    }
    theme_plan = []
    for index, section in enumerate(plan.get("sections", []) or [], start=1):
        evidence_ids = list(
            dict.fromkeys(
                str(evidence_id)
                for claim in section.get("claims", []) or []
                for evidence_id in claim.get("evidence_ids", []) or []
                if str(evidence_id) in evidence_map
            )
        )
        paper_ids = list(
            dict.fromkeys(
                str(evidence_map[evidence_id].get("paper_id") or "")
                for evidence_id in evidence_ids
                if evidence_map[evidence_id].get("paper_id")
            )
        )
        section_theme_id = str(section.get("theme_id") or "")
        requested_theme = requested_by_id.get(section_theme_id, {})
        if not requested_theme and len(requested) == 1 and index == 1:
            requested_theme = requested[0]
        prior_theme = prior_theme_by_id.get(section_theme_id, {})
        theme_id = str(
            requested_theme.get("theme_id")
            or prior_theme.get("theme_id")
            or f"TH-{index:03d}"
        )
        section["theme_id"] = theme_id
        theme_plan.append(
            {
                "theme_id": theme_id,
                "title": compact(
                    requested_theme.get("name")
                    or prior_theme.get("title")
                    or section.get("title"),
                    120,
                ),
                "source_basis": (
                    "explicit_user_prompt"
                    if requested_theme
                    else str(
                        prior_theme.get("source_basis")
                        or "deterministic_evidence_grouping"
                    )
                ),
                "requested_theme_id": str(requested_theme.get("theme_id") or ""),
                "relationship": str(prior_theme.get("relationship") or "synthesis"),
                "coverage_status": (
                    "supported" if len(set(paper_ids)) >= 2
                    else "partial" if paper_ids
                    else "unresolved"
                ),
                "paper_ids": paper_ids,
                "evidence_ids": evidence_ids,
            }
        )
    mapped_requested_ids = {
        str(theme.get("requested_theme_id") or "")
        for theme in theme_plan
        if str(theme.get("requested_theme_id") or "")
    }
    for requested_theme in requested:
        requested_theme_id = str(requested_theme.get("theme_id") or "")
        if not requested_theme_id or requested_theme_id in mapped_requested_ids:
            continue
        theme_plan.append(
            {
                "theme_id": requested_theme_id,
                "title": compact(requested_theme.get("name"), 120),
                "source_basis": "explicit_user_prompt",
                "requested_theme_id": requested_theme_id,
                "relationship": "synthesis",
                "coverage_status": "unresolved",
                "paper_ids": [],
                "evidence_ids": [],
            }
        )
        mapped_requested_ids.add(requested_theme_id)
    gap_plan = []
    gap_verdicts = {
        str(item.get("target_id") or ""): item
        for item in packet.get("gap_adjudications", []) or []
        if isinstance(item, dict) and item.get("target_id")
    }
    for target in packet.get("research_gap_targets", []) or []:
        gap_id = str(target.get("target_id") or f"RG-{len(gap_plan) + 1:03d}")
        verdict = gap_verdicts.get(gap_id) or {}
        verdict_status = str(verdict.get("status") or "").lower()
        coverage_status = (
            "unresolved"
            if verdict_status == "challenged"
            else verdict_status
            if verdict_status in {"supported", "partial", "unresolved"}
            else ""
        )
        evidence_ids = [
            str(value)
            for value in (
                verdict.get("supporting_evidence_ids")
                or target.get("evidence_ids")
                or []
            )
            if str(value) in evidence_map
        ]
        counterevidence_ids = [
            str(value)
            for value in verdict.get("counterevidence_ids", []) or []
            if str(value) in evidence_map
        ]
        paper_ids = list(
            dict.fromkeys(
                str(evidence_map[value].get("paper_id") or "")
                for value in evidence_ids
                if evidence_map[value].get("paper_id")
            )
        )
        gap_plan.append(
            {
                "gap_id": gap_id,
                "statement": compact(target.get("statement") or target.get("facet"), 300),
                "source_basis": "explicit_user_prompt",
                "coverage_status": (
                    coverage_status
                    if coverage_status
                    else "supported"
                    if str(target.get("coverage_status") or "") == "direct"
                    and len(paper_ids) >= 2
                    else "partial" if evidence_ids
                    else "unresolved"
                ),
                "paper_ids": paper_ids,
                "evidence_ids": evidence_ids,
                "counterevidence_ids": counterevidence_ids,
                "reasoning": compact_complete(
                    verdict.get("reason")
                    or (
                        "Prior work provides qualified support for this proposed gap."
                        if evidence_ids
                        else "This proposed gap remains unresolved."
                    ),
                    360,
                ),
            }
        )
    for gap in gap_plan:
        if not gap.get("evidence_ids"):
            continue
        gap_evidence_ids = set(gap.get("evidence_ids", []) or [])
        gap_counterevidence_ids = set(gap.get("counterevidence_ids", []) or [])
        existing_claim = next(
            (
                claim
                for section in plan.get("sections", []) or []
                for claim in section.get("claims", []) or []
                if gap_evidence_ids & set(claim.get("evidence_ids", []) or [])
                and claim.get("claim_type") in {"comparison", "limitation"}
            ),
            None,
        )
        if existing_claim is not None and not gap_counterevidence_ids:
            existing_claim["gap_ids"] = list(
                dict.fromkeys(
                    [*existing_claim.get("gap_ids", []), str(gap["gap_id"])]
                )
            )
            continue
        positioning_claim = next(
            (
                claim
                for section in plan.get("sections", []) or []
                for claim in section.get("claims", []) or []
                if claim.get("claim_type") == "positioning"
            ),
            None,
        )
        if positioning_claim is not None:
            positioning_evidence_ids = list(
                dict.fromkeys(
                    [
                        *(positioning_claim.get("evidence_ids", []) or []),
                        *gap_evidence_ids,
                        *gap_counterevidence_ids,
                    ]
                )
            )
            positioning_claim["gap_ids"] = list(
                dict.fromkeys(
                    [
                        *(positioning_claim.get("gap_ids", []) or []),
                        str(gap["gap_id"]),
                    ]
                )
            )
            positioning_claim["evidence_ids"] = positioning_evidence_ids
            positioning_claim["readback_ids"] = list(
                dict.fromkeys(
                    [
                        *(positioning_claim.get("readback_ids", []) or []),
                        *[
                            readback_id
                            for evidence_id in positioning_evidence_ids
                            for readback_id in evidence_map.get(
                                evidence_id, {}
                            ).get("readback_ids", []) or []
                        ],
                    ]
                )
            )
            positioning_claim["certainty"] = "qualified"
            continue
        evidence_ids = list(gap_evidence_ids | gap_counterevidence_ids)
        readback_ids = list(
            dict.fromkeys(
                str(readback_id)
                for evidence_id in evidence_ids
                for readback_id in evidence_map.get(evidence_id, {}).get(
                    "readback_ids", []
                )
                if str(readback_id)
            )
        )
        target_section = (plan.get("sections", []) or [{}])[-1]
        gap_claim_papers = {
            str(evidence_map.get(evidence_id, {}).get("paper_id") or "")
            for evidence_id in evidence_ids
            if evidence_map.get(evidence_id, {}).get("paper_id")
        }
        if gap_counterevidence_ids:
            claim_text = (
                "The documented approaches and counterexamples delimit the scope "
                "of this research direction."
            )
        else:
            claim_text = (
                "Taken together, these documented boundaries motivate further "
                "investigation of this research direction."
            )
        target_section.setdefault("claims", []).append(
            {
                "claim_id": f"C{sum(len(section.get('claims', []) or []) for section in plan.get('sections', []) or []) + 1:03d}",
                "text": claim_text,
                "readback_ids": readback_ids,
                "evidence_ids": evidence_ids,
                "gap_ids": [str(gap["gap_id"])],
                "claim_type": (
                    "comparison"
                    if gap_counterevidence_ids and len(gap_claim_papers) >= 2
                    else "limitation"
                ),
                "certainty": "qualified",
            }
        )
    positioned_gap_ids = [
        str(gap.get("gap_id") or "")
        for gap in gap_plan
        if gap.get("coverage_status") in {"supported", "partial"}
        and str(gap.get("gap_id") or "")
    ]
    if positioned_gap_ids:
        for section in plan.get("sections", []) or []:
            for claim in section.get("claims", []) or []:
                if claim.get("claim_type") == "positioning":
                    claim["gap_ids"] = list(
                        dict.fromkeys(
                            [*claim.get("gap_ids", []), *positioned_gap_ids]
                        )
                    )
                    gap_evidence = list(
                        dict.fromkeys(
                            evidence_id
                            for gap in gap_plan
                            if str(gap.get("gap_id") or "") in positioned_gap_ids
                            for evidence_id in [
                                *(gap.get("evidence_ids", []) or []),
                                *(gap.get("counterevidence_ids", []) or []),
                            ]
                        )
                    )[:8]
                    claim["evidence_ids"] = list(
                        dict.fromkeys(
                            [*(claim.get("evidence_ids", []) or []), *gap_evidence]
                        )
                    )
                    claim["readback_ids"] = list(
                        dict.fromkeys(
                            [
                                *(claim.get("readback_ids", []) or []),
                                *[
                                    readback_id
                                    for evidence_id in gap_evidence
                                    for readback_id in evidence_map.get(
                                        evidence_id, {}
                                    ).get("readback_ids", []) or []
                                ],
                            ]
                        )
                    )
                    claim["certainty"] = "qualified"
    plan["theme_plan"] = theme_plan
    plan["gap_plan"] = gap_plan
    return plan


def cited_passage(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "paper_id": item.get("paper_id"),
        "evidence_id": item.get("evidence_id"),
        "page": item.get("page"),
        "stance": item.get("stance"),
        **({"facet_findings": item["facet_findings"]} if item.get("facet_findings") else {}),
        "text": strip_source_local_numeric_citations(item.get("text")),
    }


def direct_passages(packet: dict[str, Any]) -> list[dict[str, Any]]:
    """Keep the source passage and its stance together at the point of writing."""
    return [
        cited_passage(item)
        for item in packet.get("evidence", []) or []
        if isinstance(item, dict) and item.get("relation") == "direct" and item.get("text")
    ]


def claim_planner_packet(packet: dict[str, Any]) -> dict[str, Any]:
    """Return the bounded evidence view needed for claim planning."""
    paper_fields = (
        "paper_id",
        "citation_key",
        "title",
        "authors",
        "year",
        "venue",
    )
    evidence_fields = (
        "evidence_id",
        "paper_id",
        "annotation_id",
        "page",
        "text",
        "interpretation",
        "researcher_comment",
        "claim_candidate",
        "evidence_kind",
        "facet_findings",
        "scope_limit",
        "source_context",
        "relation",
        "stance",
        "facets",
        "readback_ids",
    )
    readback_fields = (
        "readback_id",
        "paper_id",
        "interpretation",
        "claim_candidates",
        "evidence_kinds",
        "scope_limits",
        "relation",
        "facets",
        "evidence_ids",
    )

    def selected_fields(
        record: dict[str, Any],
        fields: tuple[str, ...],
    ) -> dict[str, Any]:
        selected = {
            field: record.get(field)
            for field in fields
            if record.get(field) not in (None, "", [], {})
        }
        for field in ("text", "interpretation", "claim_candidate"):
            if field in selected:
                selected[field] = strip_source_local_numeric_citations(
                    selected[field]
                )
        if "claim_candidates" in selected:
            selected["claim_candidates"] = [
                strip_source_local_numeric_citations(value)
                for value in selected["claim_candidates"]
            ]
        return selected

    return {
        "schema_version": str(packet.get("schema_version") or ""),
        "package_id": str(packet.get("package_id") or packet.get("packet_id") or ""),
        "request": str(packet.get("request") or ""),
        "original_prompt": str(packet.get("original_prompt") or packet.get("request") or ""),
        "scope": str(packet.get("scope") or ""),
        "literature_scope": list(packet.get("literature_scope") or []),
        "current_contribution": dict(packet.get("current_contribution") or {}),
        "positive_constraints": list(packet.get("positive_constraints") or []),
        "negative_constraints": list(packet.get("negative_constraints") or []),
        "unresolved_facets": list(packet.get("unresolved_facets") or []),
        "evidence_status": str(packet.get("evidence_status") or ""),
        "evidence_profile": dict(packet.get("evidence_profile") or {}),
        "claim_coverage_matrix": list(packet.get("claim_coverage_matrix") or []),
        "research_gap_targets": list(packet.get("research_gap_targets") or []),
        "gap_adjudications": list(packet.get("gap_adjudications") or []),
        "paper_evidence_review": list(packet.get("paper_evidence_review") or []),
        "relevant_but_insufficient_paper_ids": list(
            packet.get("relevant_but_insufficient_paper_ids") or []
        ),
        "requested_synthesis_themes": list(packet.get("requested_synthesis_themes") or []),
        "requested_section_structure": list(packet.get("requested_section_structure") or []),
        "organization_guidance": dict(packet.get("organization_guidance") or {}),
        "contradiction_groups": list(packet.get("contradiction_groups") or []),
        "comparative_opportunities": list(packet.get("comparative_opportunities") or []),
        "papers": [
            selected_fields(paper, paper_fields)
            for paper in packet.get("papers", []) or []
            if isinstance(paper, dict)
        ],
        "semantic_readback": [
            selected_fields(item, readback_fields)
            for item in packet.get("semantic_readback", []) or []
            if isinstance(item, dict)
        ],
        "evidence": [
            selected_fields(item, evidence_fields)
            for item in packet.get("evidence", []) or []
            if isinstance(item, dict)
        ],
        "direct_passages_for_request": direct_passages(packet),
    }


def claim_plan_prompt(packet: dict[str, Any]) -> str:
    planner_packet = claim_planner_packet(packet)
    return f"""Act as a scholarly Related Work argument planner. Infer an appropriate
academic style from the research domain in the request and papers; do not assume CHI,
HCI, or any fixed venue unless the task explicitly requires it.

Use only the evidence packet below. For each question, use the corresponding
facet_findings with their attributed passages. Keep the reported comparator, outcome
and conclusion boundary together. Source text controls if an interpretation overreaches.
Do not use outside papers, facts, or citations.
The top-level common envelope is authoritative for provenance, exclusions,
sufficiency, and evidence relations. Literature-specific papers, annotations,
citation metadata, and claim coverage are canonically stored in case_payload;
top-level compatibility aliases refer to the same bounded evidence.
Return only JSON:
{{
  "title": "short section title",
  "theme_plan": [
    {{
      "theme_id": "TH-001 or the required UT-... ID",
      "title": "one-line conceptual theme",
      "source_basis": "explicit_user_prompt|llm_evidence_synthesis",
      "requested_theme_id": "UT-001 or empty",
      "relationship": "converges|diverges|complements|extends|boundary|mixed",
      "coverage_status": "supported|partial|unresolved",
      "paper_ids": ["P001", "P002"],
      "evidence_ids": ["E001", "E002"]
    }}
  ],
  "gap_plan": [
    {{
      "gap_id": "RG-001 or IG-001",
      "statement": "one-line potential gap",
      "source_basis": "explicit_user_prompt|llm_evidence_synthesis",
      "coverage_status": "supported|partial|unresolved",
      "paper_ids": ["P001", "P002"],
      "evidence_ids": ["E001", "E002"],
      "counterevidence_ids": ["E003"],
      "reasoning": "brief evidence-bounded explanation"
    }}
  ],
  "claim_pool": [
    {{
      "claim_id": "C001",
      "priority": "mandatory|optional|boundary_only|rejected",
      "text": "same evidence-grounded claim object assigned to a section"
    }}
  ],
  "sections": [
    {{
      "theme_id": "TH-001 or UT-001",
      "title": "thematic heading",
      "claims": [
        {{
          "claim_id": "C001",
          "text": "one evidence-supported scholarly claim",
          "readback_ids": ["RB001"],
          "evidence_ids": ["E001"],
          "gap_ids": ["RG-001 or IG-001 when this claim establishes a planned gap"],
          "claim_type": "synthesis|comparison|background|limitation|positioning",
          "certainty": "supported|qualified",
          "priority": "mandatory|optional|boundary_only|rejected"
        }}
      ]
    }}
  ]
}}

Rules:
- CLAIM-STRENGTH PREFLIGHT (highest priority): before including any claim, compare
  its subject, population, scope, modality, causality, and evaluative force with the
  cited evidence. Return the claim only when every material part is entailed at the
  same scope. Otherwise narrow it to the exact reported capability, method, finding,
  limitation, or design opportunity; if that cannot be done, mark it rejected.
- Do not use hedging to disguise an unsupported proposition. Adding "may," "might,"
  "suggests," or "appears" does not make an absence, causal claim, field-wide
  generalization, urgency claim, prevalence claim, or normative recommendation
  evidence-grounded.
- Unless the cited passage explicitly states them at the same scope, do not write
  universal or near-universal negatives (for example, "no existing framework,"
  "the literature lacks," "systems do not support," or "prior work omits"); causal
  or prevalence claims; or normative/urgency language such as "must," "requires,"
  "critical," or "pressing."
- For a partial gap verdict, state only the narrower limitation or opportunity
  explicitly established by its permitted supporting evidence. Never restate the
  researcher's broader proposed gap as a confirmed literature finding. For an
  unresolved or challenged gap, make no gap claim; position the current contribution
  as a formal extension of documented capabilities instead.
- If no argument goal is supplied, infer the organizing argument from the user's
  annotations and relationships among the papers; no explicit thesis is required.
  Follow an explicit goal when supplied without inventing supporting evidence.
- First construct a theme_plan from the selected annotations, researcher comments,
  semantic readback, and paper metadata. Every inferred theme needs evidence from at
  least one paper. Prefer a cross-paper theme whenever the evidence establishes a
  coherent relationship, but do not force unrelated papers into the same theme.
- Researcher comments are optional interpretive signals, not required paper evidence.
  When comments are absent, infer defensible themes and relationships from the selected
  page-level annotations and paper metadata, while grounding every substantive claim
  in quoted paper evidence.
- requested_synthesis_themes are researcher-authored constraints. Preserve every one,
  keep its theme_id, and use it as the primary organization. You may clarify wording
  only in the section title; you may not replace, merge away, or omit it.
- Mark a requested theme supported when it connects at least two papers, partial when
  only one paper supports it, and unresolved when no selected evidence supports it.
  Keep partial and unresolved requested themes in theme_plan, but do not invent claims.
- When requested_synthesis_themes is empty, prefer no more than four coherent conceptual
  themes whenever possible. This is a preference, not a quota; use fewer when appropriate
  and more only when needed for distinct annotation-supported themes. A single-paper theme is allowed when that is the strongest supported
  organization, but its title must express the concept rather than repeat the paper title.
- Read evidence_profile before deciding the number and breadth of themes. For sparse
  evidence, prefer one or two broader, defensible themes and a concise synthesis. For
  moderate or rich evidence, use additional themes only when they clarify real
  relationships in the evidence.
- Build gap_plan after theme_plan. Explicit research_gap_targets remain visible even
  when unresolved. For an inferred gap, require evidence from at least two papers;
  otherwise omit it. Mark a gap supported only when multiple papers establish the
  shared limitation or boundary, partial when evidence is narrower, and unresolved
  when a researcher-proposed gap is not established by this packet.
- gap_adjudications are the authoritative semantic verdicts. A planner may narrow a
  verdict but may never promote unresolved or challenged to partial/supported, or
  partial to supported. Use only the supporting_evidence_ids permitted by that verdict.
- Every supported or partial gap must be carried into at least one limitation or
  comparison or positioning claim through gap_ids. Unresolved gaps must not be
  asserted in claims.
- When current_contribution is present and at least one supported or partial gap is
  available, include one final positioning claim that explicitly names the proposed
  artifact and connects its capabilities to those gap_ids. Frame it as the present
  work's proposed response, not as a finding or contribution of prior literature.
- When current_contribution is present but the proposed gap is unresolved or challenged,
  still include a final positioning claim. Formally motivate the proposed artifact as a
  research direction that builds on the established capabilities; do not write audit
  language about what "the selected evidence" does or does not establish.
- Each section must reference its theme_id. Develop a cross-paper relationship when
  the theme has evidence from multiple papers; otherwise keep the single-paper scope explicit.
- Develop the available annotation-supported ideas rather than selecting only one
  headline claim per theme. Use the matched source_context to recover definitions,
  mechanisms, study setting, findings, and qualifications relevant to each highlight.
  Plan distinct explanatory claims where the passage supports them; keep the same
  evidence ID and page locator. Context clarifies and elaborates the user's selected
  passage, not a license to introduce unrelated topics or papers. When context is
  unavailable, rely on the highlight and never invent missing methodological details.
- Let the annotation-supported argument determine paragraph and claim counts.
  Compare conceptual roles, unit of analysis, methods, findings, or limitations when
  the annotations support those relationships. A coherent single-paper discussion
  is acceptable; no section needs a prescribed number of papers or comparison claims.
- Use semantic_readback to identify themes and formulate claims.
- Use raw evidence to verify each claim and attach page-level support.
- Every claim must reference one or more readback_ids and evidence_ids.
- Every claim_id must be globally unique across the entire plan, not merely within
  its subsection. If the same evidence contributes to two themes, formulate distinct
  theme-specific claims with distinct IDs instead of copying one claim object.
- Each readback_id must be linked to the claim's evidence_ids in the packet.
- A comparison claim needs evidence from at least two different papers.
- Treat comparative_opportunities as suggestions. Use a comparison only when the
  annotations establish a meaningful relationship relevant to the argument.
- Compare approaches, settings, mechanisms, methods, or evidence boundaries. Do not
  claim that outcomes differ unless the annotations directly report those outcomes.
- Absence of a detail is not evidence of absence. Never claim that a system lacks,
  omits, avoids, or does not require a mechanism merely because its annotation does
  not mention that mechanism.
- Contextual evidence supports only qualified background claims.
- Contradictory evidence supports limitations or contrasts, not positive support.
- Every contradiction group must be addressed by a comparison or limitation claim
  that references its contradiction_evidence_ids.
- Do not cover unresolved facets as established findings.
- Treat research_gap_targets as explicit researcher-proposed claims to examine, not
  as established findings. Address every target whose coverage_status is direct or
  contextual using its permitted evidence. Never assert an uncovered target as a
  demonstrated literature gap; retain it as unresolved instead.
- Treat current_contribution as the researcher's proposed artifact and capability
  target, not as a finding from the cited papers. Use it to position the present work
  only where selected evidence establishes the relevant limitation, boundary, or
  opportunity. Never turn an unsupported capability target into a literature-wide gap.
- Keep claims concise and synthesis-oriented; do not merely list paper titles.
- Organize prior work around conceptual themes, approaches, tensions, and design
  implications that are warranted by the evidence, rather than paper-by-paper summaries.
- When requested_section_structure is non-empty, it is a researcher-confirmed contract.
  Preserve every subsection name and its order exactly, and use each section's focus to
  shape its cross-paper synthesis. Do not rename, merge, reorder, or omit a confirmed
  section. Use only relevant accepted evidence within each section; treat
  organization_guidance as structural guidance, not as evidence for a literature claim.
- Make the relationship among themes legible and position the current research scope
  without inventing a contribution or claiming a gap unsupported by the evidence.
- Prefer concise, descriptive subsection titles; do not impose a word-count limit. A researcher-confirmed title must be preserved exactly even when it is longer.
- Avoid generic headings such as "Background," "Prior Work," or "Related Work."
- Treat dates and phrases such as "since 2020" as selection constraints, never as
  title language.
- The title and subsection headings must express an evidence-grounded conceptual
  argument. They must not copy, lightly paraphrase, or title-case the user's query.
- Do not force every evidence unit into the plan. Omit evidence that cannot support
  a complete, relevant claim or a coherent thematic relationship.
- Build an Evidence Claim Pool by assigning every candidate claim one priority:
  mandatory for the central cross-paper argument and final contribution positioning;
  optional for useful supporting detail; boundary_only for a qualification that should
  constrain another claim but normally remain out of the paper; rejected for fragments,
  unsupported absence inferences, field-level generalizations, and irrelevant detail.
  The prose writer is required to use mandatory claims only and may select optional ones.

Evidence packet:
{json.dumps(planner_packet, ensure_ascii=False, indent=2)}
"""


def claim_plan_repair_prompt(
    plan: dict[str, Any],
    errors: list[str],
    packet: dict[str, Any],
) -> str:
    """Build a bounded correction prompt without resending the full planner packet."""
    allowed_evidence = [
        {
            "evidence_id": item.get("evidence_id"),
            "paper_id": item.get("paper_id"),
            "relation": item.get("relation"),
            "stance": item.get("stance"),
            "readback_ids": item.get("readback_ids", []),
            "text": strip_source_local_numeric_citations(item.get("text", "")),
            "interpretation": strip_source_local_numeric_citations(
                item.get("interpretation", "")
            ),
            "claim_candidate": strip_source_local_numeric_citations(
                item.get("claim_candidate", "")
            ),
            "evidence_kind": item.get("evidence_kind", ""),
            "scope_limit": item.get("scope_limit", ""),
            "facet_findings": item.get("facet_findings", []),
            "researcher_comment": item.get("researcher_comment", ""),
            "source_context": item.get("source_context", {}),
        }
        for item in packet.get("evidence", []) or []
    ]
    return f"""Correct an evidence-grounded related-work claim plan that failed validation.

Return exactly one complete JSON object using the same schema as the supplied plan.
Every claim_id must be globally unique across all subsections; preserve an existing
ID only when it is already unique. Make only the changes required by the validation
errors. Remove a claim or gap if it cannot be repaired from the allowed evidence.
Preserve valid themes and claims.
Do not add outside facts, papers, evidence IDs, readback IDs, or citations.
Do not repair an unsupported claim merely by adding "may," "might," "suggests," or
"appears." Narrow it to what the cited passage explicitly reports, or remove it.
Never retain a universal negative, field-level generalization, causal implication,
prevalence statement, urgency claim, or normative recommendation unless its linked
evidence states that proposition at the same scope. A partial gap must be rewritten
as the exact bounded limitation or research opportunity supported by its authoritative
evidence verdict, not as the researcher's broader proposed gap.

Authoritative task and gap context:
{json.dumps({
    "original_prompt": packet.get("original_prompt") or packet.get("request"),
    "requested_themes": packet.get("requested_synthesis_themes") or [],
    "proposed_gaps": packet.get("research_gap_targets") or [],
    "current_contribution": packet.get("current_contribution") or {},
    "gap_adjudications": packet.get("gap_adjudications") or [],
}, ensure_ascii=False, indent=2)}

Validation errors:
{json.dumps(errors, ensure_ascii=False, indent=2)}

Allowed evidence links:
{json.dumps(allowed_evidence, ensure_ascii=False, indent=2)}

Invalid plan to repair:
{json.dumps(plan, ensure_ascii=False, indent=2)}
"""


def iter_claims(plan: dict[str, Any]) -> list[dict[str, Any]]:
    claims = []
    for section in plan.get("sections", []) or []:
        if not isinstance(section, dict):
            continue
        for claim in section.get("claims", []) or []:
            if isinstance(claim, dict):
                claims.append(claim)
    return claims


def canonicalize_claim_ids(plan: dict[str, Any]) -> dict[str, Any]:
    """Deduplicate equivalent claims and assign globally unique internal IDs.

    Claim IDs are generated workflow bookkeeping, not researcher-authored content.
    LLM planners sometimes restart numbering in each subsection, and deterministic
    organization can encounter the same paper in more than one requested section.
    Normalize those cases before validation without weakening evidence checks.
    """
    normalized = json.loads(json.dumps(plan))
    seen_signatures: dict[tuple[Any, ...], dict[str, Any]] = {}
    next_claim = 1
    for section in normalized.get("sections", []) or []:
        if not isinstance(section, dict):
            continue
        unique_claims = []
        for claim in section.get("claims", []) or []:
            if not isinstance(claim, dict):
                unique_claims.append(claim)
                continue
            signature = (
                " ".join(str(claim.get("text") or "").casefold().split()),
                tuple(
                    sorted(
                        str(value)
                        for value in claim.get("evidence_ids", []) or []
                    )
                ),
                tuple(
                    sorted(
                        str(value)
                        for value in claim.get("readback_ids", []) or []
                    )
                ),
                str(claim.get("claim_type") or "synthesis").casefold(),
            )
            existing = seen_signatures.get(signature)
            if existing is not None:
                existing["gap_ids"] = list(
                    dict.fromkeys(
                        [
                            *(existing.get("gap_ids", []) or []),
                            *(claim.get("gap_ids", []) or []),
                        ]
                    )
                )
                if claim.get("priority") == "mandatory":
                    existing["priority"] = "mandatory"
                continue
            claim["claim_id"] = f"C{next_claim:03d}"
            next_claim += 1
            seen_signatures[signature] = claim
            unique_claims.append(claim)
        section["claims"] = unique_claims
    return normalized


def validate_claim_plan(
    plan: dict[str, Any],
    packet: dict[str, Any],
) -> dict[str, Any]:
    evidence_map = {
        str(item.get("evidence_id") or ""): item
        for item in packet.get("evidence", []) or []
    }
    readback_map = {
        str(item.get("readback_id") or ""): item
        for item in packet.get("semantic_readback", []) or []
    }
    errors = []
    requested_section_titles = [
        str(item.get("name") or "").strip()
        for item in packet.get("requested_section_structure", []) or []
        if isinstance(item, dict) and str(item.get("name") or "").strip()
    ]
    valid_sections = []
    seen_claim_ids: set[str] = set()
    for section_index, section in enumerate(plan.get("sections", []) or [], start=1):
        if not isinstance(section, dict):
            errors.append(f"Section {section_index} is not an object.")
            continue
        valid_claims = []
        for claim_index, claim in enumerate(section.get("claims", []) or [], start=1):
            if not isinstance(claim, dict):
                errors.append(f"Section {section_index} claim {claim_index} is not an object.")
                continue
            claim_id = str(claim.get("claim_id") or f"C{section_index:02d}{claim_index:02d}")
            text = compact(claim.get("text"), 700)
            evidence_ids = list(
                dict.fromkeys(
                    str(value)
                    for value in claim.get("evidence_ids", []) or []
                    if str(value)
                )
            )
            readback_ids = list(
                dict.fromkeys(
                    str(value)
                    for value in claim.get("readback_ids", []) or []
                    if str(value)
                )
            )
            claim_type = str(claim.get("claim_type") or "synthesis").lower()
            certainty = str(claim.get("certainty") or "qualified").lower()
            priority = str(claim.get("priority") or "mandatory").lower()
            gap_ids = list(
                dict.fromkeys(
                    str(value)
                    for value in claim.get("gap_ids", []) or []
                    if str(value)
                )
            )
            claim_errors = []
            if priority not in {"mandatory", "optional", "boundary_only", "rejected"}:
                claim_errors.append("claim priority is not allowed")
            if not text:
                claim_errors.append("claim text is empty")
            claim_errors.extend(claim_text_quality_issues(text))
            if claim_id in seen_claim_ids:
                claim_errors.append("claim_id is duplicated")
            unknown = [value for value in evidence_ids if value not in evidence_map]
            if unknown:
                claim_errors.append("unknown evidence IDs: " + ", ".join(unknown))
            unknown_readback = [
                value for value in readback_ids if value not in readback_map
            ]
            if unknown_readback:
                claim_errors.append(
                    "unknown readback IDs: " + ", ".join(unknown_readback)
                )
            selected_evidence = [
                evidence_map[value]
                for value in evidence_ids
                if value in evidence_map
            ]
            if not selected_evidence:
                claim_errors.append("claim has no allowed evidence")
            selected_readback = [
                readback_map[value]
                for value in readback_ids
                if value in readback_map
            ]
            if not selected_readback:
                claim_errors.append("claim has no semantic readback")
            linked_evidence_ids = {
                str(evidence_id)
                for readback in selected_readback
                for evidence_id in readback.get("evidence_ids", []) or []
            }
            if evidence_ids and not set(evidence_ids).issubset(linked_evidence_ids):
                claim_errors.append(
                    "claim evidence is not linked to its semantic readback"
                )
            relations = {
                str(item.get("relation") or "")
                for item in selected_evidence
            }
            stances = {
                str(item.get("stance") or "neutral")
                for item in selected_evidence
            }
            if relations == {"contextual"} and claim_type not in {
                "background",
                "limitation",
                "comparison",
                "positioning",
            }:
                claim_errors.append("contextual-only evidence cannot support this claim type")
            if relations == {"contextual"}:
                cautious_markers = {
                    "suggest",
                    "indicate",
                    "may",
                    "might",
                    "can",
                    "points to",
                    "raises",
                    "highlights",
                    "appears",
                    "motivates",
                    "motivate",
                    "building on",
                    "provides a basis",
                    "offers a basis",
                    "within the reported setting",
                }
                certainty = "qualified"
                if not any(marker in text.lower() for marker in cautious_markers):
                    contextual_text = text.rstrip(".?!")
                    if contextual_text:
                        contextual_text = (
                            contextual_text[:1].lower() + contextual_text[1:]
                        )
                    text = "Within the reported setting, " + contextual_text + "."
            if "contradicts" in stances and claim_type not in {"comparison", "limitation"}:
                claim_errors.append("contradictory evidence is being used as positive support")
            paper_ids = {
                str(item.get("paper_id") or "")
                for item in selected_evidence
            }
            if claim_type == "comparison" and len(paper_ids) < 2:
                claim_errors.append("comparison claim has evidence from fewer than two papers")
            if claim_errors:
                errors.append(f"{claim_id}: " + "; ".join(claim_errors))
                continue
            seen_claim_ids.add(claim_id)
            valid_claims.append(
                {
                    "claim_id": claim_id,
                    "text": text,
                    "readback_ids": readback_ids,
                    "evidence_ids": evidence_ids,
                    "gap_ids": gap_ids,
                    "claim_type": claim_type,
                    "certainty": certainty,
                    "priority": priority,
                }
            )
        if valid_claims:
            section_title = compact(section.get("title") or "Related work", 100)
            valid_sections.append(
                {
                    "theme_id": str(section.get("theme_id") or ""),
                    "title": section_title,
                    "claims": valid_claims,
                }
            )
    title = normalize_academic_title(" ".join(
        str(
            plan.get("title")
            or f"Related Work: {packet.get('scope') or 'Literature Review'}"
        ).split()
    ))
    if title.lower() in {"short section title", "section title", "title"}:
        title = f"Related Work: {packet.get('scope') or 'Literature Review'}"
    # Topical overlap is expected in academic headings. Treat title similarity as
    # an editorial concern rather than invalidating an otherwise grounded plan.
    for section in valid_sections:
        if section["title"] in requested_section_titles:
            continue
        if str(section.get("title") or "").lower() in {
            "thematic heading",
            "section heading",
            "heading",
        }:
            section["title"] = thematic_heading(packet.get("scope"), section.get("claims"))
        normalized_scope = normalize_academic_title(packet.get("scope") or "")
        if (
            normalize_academic_title(section["title"]).casefold()
            == normalized_scope.casefold()
            or re.search(
                r"\bsince\s+(?:19|20)\d{2}\b",
                section["title"],
                re.IGNORECASE,
            )
        ):
            section["title"] = thematic_heading(
                packet.get("scope"), section.get("claims")
            )
        section["title"] = concise_heading(
            normalize_academic_title(section["title"])
        )
        generic_title = re.sub(
            r"^related work:\s*", "", title, flags=re.IGNORECASE
        )
        if generic_title.casefold() == normalized_scope.casefold() and re.search(
            r"\bsince\s+(?:19|20)\d{2}\b", normalized_scope, re.IGNORECASE
        ):
            title = "Related Work: " + thematic_heading(
                packet.get("scope"), section.get("claims")
            )
    if requested_section_titles:
        actual_section_titles = [
            str(section.get("title") or "") for section in valid_sections
        ]
        if actual_section_titles != requested_section_titles:
            errors.append(
                "Confirmed Related Work structure was not preserved. Expected: "
                + " | ".join(requested_section_titles)
                + "; received: "
                + (" | ".join(actual_section_titles) or "none")
            )
    valid_claims = [claim for section in valid_sections for claim in section.get("claims", []) or []]
    for group in packet.get("contradiction_groups", []) or []:
        contradiction_ids = set(group.get("contradiction_evidence_ids", []) or [])
        if not contradiction_ids:
            continue
        handled = any(
            contradiction_ids & set(claim.get("evidence_ids", []) or [])
            and claim.get("claim_type") in {"comparison", "limitation"}
            for claim in valid_claims
        )
        if not handled:
            errors.append(
                "Unaddressed contradictory evidence for facet "
                + str(group.get("facet") or "unknown")
            )
    selected_packet_papers = {
        str(item.get("paper_id") or "")
        for item in packet.get("evidence", []) or []
        if item.get("paper_id")
    }
    raw_theme_plan = list(plan.get("theme_plan", []) or [])
    requested_themes = {
        str(item.get("theme_id") or ""): item
        for item in packet.get("requested_synthesis_themes", []) or []
        if isinstance(item, dict) and item.get("theme_id")
    }
    if requested_themes and not raw_theme_plan:
        errors.append("The researcher-requested synthesis themes were not planned.")
    if not raw_theme_plan and valid_sections:
        derived_argument_plan = attach_argument_plan(
            {"title": title, "sections": json.loads(json.dumps(valid_sections))},
            packet,
        )
        raw_theme_plan = derived_argument_plan.get("theme_plan", [])
        valid_sections = list(derived_argument_plan.get("sections", []) or [])
    allowed_relationships = {
        "converges",
        "diverges",
        "complements",
        "extends",
        "boundary",
        "mixed",
        "synthesis",
    }
    valid_theme_plan = []
    seen_theme_ids: set[str] = set()
    mapped_requested_ids: set[str] = set()
    for index, theme in enumerate(raw_theme_plan, start=1):
        if not isinstance(theme, dict):
            errors.append(f"Theme {index} is not an object.")
            continue
        theme_id = str(theme.get("theme_id") or f"TH-{index:03d}")
        requested_theme_id = str(theme.get("requested_theme_id") or "")
        if theme_id in requested_themes and not requested_theme_id:
            requested_theme_id = theme_id
        title_text = compact(theme.get("title"), 160)
        evidence_ids = list(
            dict.fromkeys(
                str(value)
                for value in theme.get("evidence_ids", []) or []
                if str(value)
            )
        )
        unknown_evidence = [value for value in evidence_ids if value not in evidence_map]
        paper_ids = list(
            dict.fromkeys(
                str(evidence_map[value].get("paper_id") or "")
                for value in evidence_ids
                if value in evidence_map and evidence_map[value].get("paper_id")
            )
        )
        declared_papers = {
            str(value) for value in theme.get("paper_ids", []) or [] if str(value)
        }
        theme_errors = []
        if not title_text:
            theme_errors.append("title is empty")
        if theme_id in seen_theme_ids:
            theme_errors.append("theme_id is duplicated")
        if unknown_evidence:
            theme_errors.append("unknown evidence IDs: " + ", ".join(unknown_evidence))
        if declared_papers and declared_papers != set(paper_ids):
            theme_errors.append("paper_ids do not match the theme evidence")
        relationship = str(theme.get("relationship") or "synthesis").lower()
        if relationship not in allowed_relationships:
            theme_errors.append("relationship is not allowed")
        coverage_status = str(theme.get("coverage_status") or "").lower()
        expected_coverage = (
            "supported" if len(set(paper_ids)) >= 2
            else "partial" if paper_ids
            else "unresolved"
        )
        if coverage_status and coverage_status != expected_coverage:
            theme_errors.append("coverage_status does not match the theme evidence")
        coverage_status = expected_coverage
        if requested_theme_id:
            if requested_theme_id not in requested_themes:
                theme_errors.append("requested_theme_id is unknown")
            else:
                mapped_requested_ids.add(requested_theme_id)
        elif not paper_ids:
            theme_errors.append("inferred theme is not grounded in any selected paper")
        if theme_errors:
            errors.append(f"{theme_id}: " + "; ".join(theme_errors))
            continue
        seen_theme_ids.add(theme_id)
        valid_theme_plan.append(
            {
                "theme_id": theme_id,
                "title": title_text,
                "source_basis": (
                    "explicit_user_prompt"
                    if requested_theme_id
                    else "llm_evidence_synthesis"
                ),
                "requested_theme_id": requested_theme_id,
                "relationship": relationship,
                "coverage_status": coverage_status,
                "paper_ids": paper_ids,
                "evidence_ids": evidence_ids,
            }
        )
    missing_requested = set(requested_themes) - mapped_requested_ids
    if missing_requested:
        errors.append(
            "Researcher-requested themes were omitted: "
            + ", ".join(sorted(missing_requested))
        )
    valid_theme_ids = {item["theme_id"] for item in valid_theme_plan}
    section_theme_ids = {
        str(section.get("theme_id") or "") for section in valid_sections
    }
    for theme in valid_theme_plan:
        if (
            theme.get("requested_theme_id")
            and theme.get("coverage_status") in {"supported", "partial"}
            and theme.get("theme_id") not in section_theme_ids
        ):
            errors.append(
                "A grounded researcher-requested theme has no prose section: "
                + str(theme.get("theme_id") or "")
            )
    for section in valid_sections:
        section_theme_id = str(section.get("theme_id") or "")
        if valid_theme_plan and not section_theme_id:
            errors.append("A section is missing its theme_id: " + section["title"])
        elif section_theme_id and section_theme_id not in valid_theme_ids:
            errors.append("A section references an unknown theme_id: " + section_theme_id)

    raw_gap_plan = list(plan.get("gap_plan", []) or [])
    explicit_gap_targets = {
        str(item.get("target_id") or ""): item
        for item in packet.get("research_gap_targets", []) or []
        if isinstance(item, dict) and item.get("target_id")
    }
    authoritative_gap_verdicts = {
        str(item.get("target_id") or ""): item
        for item in packet.get("gap_adjudications", []) or []
        if isinstance(item, dict) and item.get("target_id")
    }
    if explicit_gap_targets and not raw_gap_plan:
        errors.append("The researcher-proposed gaps were not assessed.")
    valid_gap_plan = []
    seen_gap_ids: set[str] = set()
    covered_explicit_gaps: set[str] = set()
    for index, gap in enumerate(raw_gap_plan, start=1):
        if not isinstance(gap, dict):
            errors.append(f"Gap {index} is not an object.")
            continue
        gap_id = str(gap.get("gap_id") or f"IG-{index:03d}")
        statement = compact(gap.get("statement"), 360)
        source_basis = str(gap.get("source_basis") or "llm_evidence_synthesis")
        evidence_ids = list(
            dict.fromkeys(
                str(value)
                for value in gap.get("evidence_ids", []) or []
                if str(value)
            )
        )
        counterevidence_ids = list(
            dict.fromkeys(
                str(value)
                for value in gap.get("counterevidence_ids", []) or []
                if str(value)
            )
        )
        unknown_evidence = [value for value in evidence_ids if value not in evidence_map]
        unknown_counterevidence = [
            value for value in counterevidence_ids if value not in evidence_map
        ]
        paper_ids = list(
            dict.fromkeys(
                str(evidence_map[value].get("paper_id") or "")
                for value in evidence_ids
                if value in evidence_map and evidence_map[value].get("paper_id")
            )
        )
        coverage_status = str(gap.get("coverage_status") or "unresolved").lower()
        gap_errors = []
        if not statement:
            gap_errors.append("statement is empty")
        if gap_id in seen_gap_ids:
            gap_errors.append("gap_id is duplicated")
        if unknown_evidence:
            gap_errors.append("unknown evidence IDs: " + ", ".join(unknown_evidence))
        if unknown_counterevidence:
            gap_errors.append(
                "unknown counterevidence IDs: "
                + ", ".join(unknown_counterevidence)
            )
        if coverage_status not in {"supported", "partial", "unresolved"}:
            gap_errors.append("coverage_status is not allowed")
        if coverage_status == "supported" and len(set(paper_ids)) < 2:
            gap_errors.append("supported gap needs evidence from at least two papers")
        if source_basis != "explicit_user_prompt" and len(set(paper_ids)) < 2:
            gap_errors.append("inferred gap needs evidence from at least two papers")
        if gap_id in explicit_gap_targets or source_basis == "explicit_user_prompt":
            if gap_id not in explicit_gap_targets:
                gap_errors.append("explicit gap_id is unknown")
            else:
                covered_explicit_gaps.add(gap_id)
                source_basis = "explicit_user_prompt"
                verdict = authoritative_gap_verdicts.get(gap_id) or {}
                verdict_status = str(verdict.get("status") or "").lower()
                normalized_verdict_status = (
                    "unresolved" if verdict_status == "challenged" else verdict_status
                )
                allowed_rank = {"unresolved": 0, "partial": 1, "supported": 2}
                if (
                    normalized_verdict_status in allowed_rank
                    and coverage_status != normalized_verdict_status
                ):
                    gap_errors.append(
                        "coverage_status does not match the LLM evidence-adjudication verdict"
                    )
                allowed_gap_evidence = set(
                    verdict.get("supporting_evidence_ids", []) or []
                )
                if allowed_gap_evidence and set(evidence_ids) != allowed_gap_evidence:
                    gap_errors.append(
                        "gap evidence does not preserve the LLM adjudication support"
                    )
                allowed_counterevidence = set(
                    verdict.get("counterevidence_ids", []) or []
                )
                if set(counterevidence_ids) != allowed_counterevidence:
                    gap_errors.append(
                        "gap counterevidence does not preserve the LLM adjudication"
                    )
                if (
                    normalized_verdict_status in {"partial", "supported"}
                    and not allowed_gap_evidence
                ):
                    gap_errors.append(
                        "LLM gap verdict has no permitted supporting evidence"
                    )
        if gap_errors:
            errors.append(f"{gap_id}: " + "; ".join(gap_errors))
            continue
        seen_gap_ids.add(gap_id)
        valid_gap_plan.append(
            {
                "gap_id": gap_id,
                "statement": statement,
                "source_basis": source_basis,
                "coverage_status": coverage_status,
                "paper_ids": paper_ids,
                "evidence_ids": evidence_ids,
                "counterevidence_ids": counterevidence_ids,
                "reasoning": compact(gap.get("reasoning"), 360),
            }
        )
    missing_explicit_gaps = set(explicit_gap_targets) - covered_explicit_gaps
    if missing_explicit_gaps:
        errors.append(
            "Researcher-proposed gaps were omitted: "
            + ", ".join(sorted(missing_explicit_gaps))
        )
    valid_gap_ids = {item["gap_id"] for item in valid_gap_plan}
    for claim in valid_claims:
        unknown_gap_ids = set(claim.get("gap_ids", []) or []) - valid_gap_ids
        if unknown_gap_ids:
            errors.append(
                str(claim.get("claim_id") or "Claim")
                + " references unknown gap IDs: "
                + ", ".join(sorted(unknown_gap_ids))
            )
    for gap in valid_gap_plan:
        if gap.get("coverage_status") not in {"supported", "partial"}:
            continue
        handled = any(
            gap["gap_id"] in set(claim.get("gap_ids", []) or [])
            and claim.get("claim_type")
            in {"comparison", "limitation", "positioning"}
            for claim in valid_claims
        )
        if not handled:
            errors.append(
                "Planned gap is not carried into a limitation, comparison, or "
                "positioning claim: "
                + gap["gap_id"]
            )
    contribution = packet.get("current_contribution") or {}
    supported_gap_ids = {
        str(gap.get("gap_id") or "")
        for gap in valid_gap_plan
        if gap.get("coverage_status") in {"supported", "partial"}
    }
    artifact_tokens = set(
        normalized_quality_tokens(contribution.get("artifact") or "")
    )
    if contribution and artifact_tokens:
        required_overlap = min(2, len(artifact_tokens))
        positioned = any(
            claim.get("claim_type") == "positioning"
            and (
                not supported_gap_ids
                or bool(set(claim.get("gap_ids", []) or []) & supported_gap_ids)
            )
            and len(
                artifact_tokens
                & set(normalized_quality_tokens(claim.get("text") or ""))
            )
            >= required_overlap
            for claim in valid_claims
        )
        if not positioned:
            errors.append(
                "Current contribution is not explicitly positioned in the final argument."
            )
    validated = {
        "title": title,
        "theme_plan": valid_theme_plan,
        "gap_plan": valid_gap_plan,
        "claim_pool": valid_claims,
        "sections": valid_sections,
    }
    return {
        "valid": bool(iter_claims(validated)) and not errors,
        "errors": errors,
        "plan": validated,
    }


def repair_claim_plan(
    partial_plan: dict[str, Any],
    packet: dict[str, Any],
) -> dict[str, Any]:
    # Validation has already removed invalid claims from partial_plan. Preserve
    # that coherent subset. When the researcher confirmed a section structure,
    # restore only omitted sections from the deterministic evidence-bounded plan
    # instead of failing the entire article because one LLM response skipped a
    # heading.
    deterministic = deterministic_claim_plan(packet)
    partial_sections = [
        section
        for section in json.loads(
            json.dumps(partial_plan.get("sections", []) or [])
        )
        if section.get("claims")
    ]
    requested_sections = [
        item
        for item in packet.get("requested_section_structure", []) or []
        if isinstance(item, dict) and str(item.get("name") or "").strip()
    ]
    if requested_sections:
        def section_key(value: Any) -> str:
            return " ".join(str(value or "").casefold().split())

        partial_by_title = {
            section_key(section.get("title")): section
            for section in partial_sections
        }
        deterministic_by_title = {
            section_key(section.get("title")): section
            for section in deterministic.get("sections", []) or []
            if isinstance(section, dict) and section.get("claims")
        }
        restored_sections = []
        for requested in requested_sections:
            title = str(requested.get("name") or "").strip()
            source = (
                partial_by_title.get(section_key(title))
                or deterministic_by_title.get(section_key(title))
            )
            if not source:
                continue
            restored = json.loads(json.dumps(source))
            restored["title"] = title
            restored_sections.append(restored)
        partial_sections = restored_sections
    elif packet.get("requested_synthesis_themes"):
        deterministic_with_hints = {
            "title": deterministic.get("title"),
            "theme_plan": json.loads(
                json.dumps(partial_plan.get("theme_plan", []) or [])
            ),
            "sections": json.loads(
                json.dumps(deterministic.get("sections", []) or [])
            ),
        }
        deterministic_with_hints = attach_argument_plan(
            deterministic_with_hints,
            packet,
        )
        partial_by_theme = {
            str(section.get("theme_id") or ""): section
            for section in partial_sections
            if str(section.get("theme_id") or "")
        }
        deterministic_by_theme = {
            str(section.get("theme_id") or ""): section
            for section in deterministic_with_hints.get("sections", []) or []
            if str(section.get("theme_id") or "")
        }
        restored_sections = []
        for theme in packet.get("requested_synthesis_themes", []) or []:
            theme_id = str(theme.get("theme_id") or "")
            source = partial_by_theme.get(theme_id) or deterministic_by_theme.get(theme_id)
            if source and source.get("claims"):
                restored_sections.append(json.loads(json.dumps(source)))
        if restored_sections:
            partial_sections = restored_sections

    has_comparison = any(
        claim.get("claim_type") == "comparison"
        for section in partial_sections
        for claim in section.get("claims", []) or []
    )
    if packet.get("comparative_opportunities") and not has_comparison:
        comparison_claim = next(
            (
                json.loads(json.dumps(claim))
                for claim in iter_claims(deterministic)
                if claim.get("claim_type") == "comparison"
            ),
            None,
        )
        if comparison_claim is not None:
            comparison_evidence = set(
                comparison_claim.get("evidence_ids", []) or []
            )
            if not partial_sections:
                partial_sections = [
                    {
                        "title": thematic_heading(
                            packet.get("scope"), [comparison_claim]
                        ),
                        "claims": [],
                    }
                ]
            target_section = max(
                partial_sections,
                key=lambda section: len(
                    comparison_evidence
                    & {
                        str(evidence_id)
                        for claim in section.get("claims", []) or []
                        for evidence_id in claim.get("evidence_ids", []) or []
                    }
                ),
            )
            target_section.setdefault("claims", []).insert(0, comparison_claim)

    repaired = {
        "title": str(
            partial_plan.get("title")
            or deterministic["title"]
        ),
        "theme_plan": json.loads(
            json.dumps(partial_plan.get("theme_plan", []) or [])
        ),
        "sections": partial_sections,
    }
    return attach_argument_plan(repaired, packet)


def required_claim_passages(packet: dict[str, Any], plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Bind each mandatory writing claim to its source passages at handoff."""
    evidence = {item["evidence_id"]: item for item in packet.get("evidence", []) or []}
    claims = []
    for claim in iter_claims(plan):
        if claim.get("priority", "mandatory") != "mandatory":
            continue
        passages = [
            cited_passage(evidence[key]) for key in claim.get("evidence_ids", []) or []
            if key in evidence and evidence[key].get("text")
        ]
        if passages:
            claims.append({
                "claim_id": claim.get("claim_id"), "claim_type": claim.get("claim_type"),
                "claim": claim.get("text"), "certainty": claim.get("certainty"),
                "passages": passages,
                "counterevidence": [
                    cited_passage(evidence[key]) for key in claim.get("counterevidence_ids", []) or []
                    if key in evidence and evidence[key].get("text")
                ],
            })
    return claims


def prose_prompt(packet: dict[str, Any], plan: dict[str, Any]) -> str:
    readback_summary = [
        {
            "readback_id": item["readback_id"],
            "paper_id": item["paper_id"],
            "interpretation": strip_source_local_numeric_citations(
                item["interpretation"]
            ),
            "claim_candidates": [
                strip_source_local_numeric_citations(value)
                for value in item.get("claim_candidates", [])
            ],
            "evidence_kinds": item.get("evidence_kinds", []),
            "scope_limits": item.get("scope_limits", []),
            "relation": item["relation"],
            "facets": item["facets"],
            "evidence_ids": item["evidence_ids"],
        }
        for item in packet.get("semantic_readback", []) or []
    ]
    evidence_summary = [
        {
            "evidence_id": item["evidence_id"],
            "paper_id": item["paper_id"],
            "relation": item["relation"],
            "text": strip_source_local_numeric_citations(item["text"]),
            "claim_candidate": strip_source_local_numeric_citations(
                item.get("claim_candidate", "")
            ),
            "evidence_kind": item.get("evidence_kind", ""),
            "scope_limit": item.get("scope_limit", ""),
            "facet_findings": item.get("facet_findings", []),
            "researcher_comment": item.get("researcher_comment", ""),
            "source_context": item.get("source_context", {}),
        }
        for item in packet.get("evidence", []) or []
    ]
    papers = [
        {
            "paper_id": paper.get("paper_id"),
            "title": paper.get("title"),
            "authors": paper.get("authors"),
            "year": paper.get("year"),
        }
        for paper in packet.get("papers", []) or []
    ]
    return f"""Write a publication-ready Related Work section for the research task
below. Infer the appropriate formal academic style from the task's field and papers;
do not assume CHI, HCI, or any fixed venue unless explicitly requested.

Use the complete original request, requested themes, proposed gaps, current
contribution, gap adjudication verdicts, paragraph argument plan, accepted evidence
claims, and counterevidence below. Use semantic readback to organize the narrative
and raw evidence to preserve factual grounding. When using a facet finding,
keep its comparison and qualifiers together in the sentence or adjacent sentences.
Use the linked source passage to resolve conflicts with a suggested claim.
Do not add facts, papers, citations, methods, findings, or implications that are
not in the approved claim plan.
Treat each approved claim as a maximum semantic boundary: prose may improve flow and
connect claims, but it may not broaden the population or field, strengthen modality,
add causality or prevalence, convert an opportunity into a deficiency, or add urgency
or normative force.
The approved plan is authoritative. If a researcher-proposed gap was omitted from the
plan's gap_plan or is not linked to an approved claim, do not reintroduce it as a
literature finding. A partial or unresolved proposed gap may frame the present work's
research direction, but it must not be stated as an established absence across the
reviewed literature or field.
Do not write citation markers; the program adds verified citations.

Return only JSON:
{{
  "sections": [
    {{
      "theme_id": "theme ID from the claim plan",
      "title": "heading from the claim plan",
      "paragraphs": [
        {{
          "sentences": [
            {{
              "claim_ids": ["C001"],
              "text": "one complete scholarly sentence."
            }},
            {{
              "claim_ids": ["C002"],
              "text": "one complete synthesis or comparison sentence."
            }}
          ]
        }}
      ]
    }}
  ]
}}

Every mandatory claim_id must appear in at least one paragraph. Optional claims may be
used when they improve the argument. Do not write boundary_only or rejected claims as
substantive prose. Do not invent claim IDs.
Use cautious language for claims whose certainty is qualified.
- Attach claim_ids to individual sentences, never to a whole paragraph. Each sentence
  must be a complete grammatical statement with terminal punctuation.
- Write a connected scholarly narrative, not an evidence list or copied quotation.
- Synthesize relationships across papers where the approved claims permit it.
- When the plan contains a comparison claim, make the compared approaches, settings,
  mechanisms, or evidence boundaries explicit in the same paragraph.
- Write a developed Related Work section, not a compressed overview. Elaborate the
  approved claims using their matched annotation source_context: explain concepts,
  mechanisms, study settings, findings, qualifications, and relationships where supported.
  The same claim ID can support multiple distinct explanatory sentences; it is not a
  one-sentence quota. Keep each elaboration within that claim's evidence and source page.
- Give later subsections the same explanatory attention as the opening. Revisit useful
  optional claims before leaving a substantive theme as a single summary sentence.
  For a typical four-theme review with adequate evidence, roughly 700-1100 words total
  is a useful starting point, not a minimum or validation rule. Follow an explicit user
  length preference; use less when support is limited and never pad or repeat.
- Let the argument determine paragraph and sentence counts. A concise single paragraph
  is acceptable when it develops the annotation-supported theme; add depth only where
  distinct supported ideas warrant it. Do not pad the prose to satisfy a quota.
- Use the thematic subsection titles from the claim plan exactly. Prefer concise
  inferred titles; never shorten or rename a researcher-confirmed title.
- Open each subsection by framing the research theme, then synthesize how the cited
  work approaches it, where findings or assumptions converge or differ, and why the
  theme matters to the present research scope when the evidence supports that link.
- Move beyond an author-by-author sequence such as "Author A says X; Author B says Y."
  Use the approved claims to explain the distinct conceptual role of each line of work,
  including where relevant cognitive difficulty, interaction-modality space, and
  interface technique. Compare the works' unit of analysis, explanatory objective,
  and place in the communication process, then state the resulting relationship,
  boundary, or transition across papers. Do not invent a difference when the approved
  claims do not support one.
- Treat the confirmed section structure as a publication contract. Preserve every
  approved subsection title and its order exactly; do not merge, rename, reorder, or
  omit a subsection during drafting or revision.
- If current_contribution is present in the evidence packet, distinguish that proposed
  contribution from prior-work findings. The final paragraph must position the current
  artifact and capabilities in relation to the established trajectory. If a proposed
  gap remains unresolved, frame the contribution as a formal research direction or
  extension rather than asserting a field-wide deficiency.
- A contribution-positioning subsection must begin with a prior-work synthesis or
  boundary sentence grounded in cited paper evidence. Only after that cited bridge may
  it state what the current work develops. Do not leave the entire subsection uncited.
- First synthesize what existing work enables, then discuss directly evidenced
  limitations or boundaries, and finally position the current contribution.
- Use transitions that create an argument across sentences and subsections.
- Follow evidence_profile when setting the draft's scale. Sparse evidence should
  produce a shorter but complete scholarly section, not a padded outline. Combine
  compatible claims, avoid repeating the same annotation in different language, and
  state evidence boundaries briefly rather than filling them with generic prose.
- Paper metadata may help name and organize a theme, but it cannot support substantive
  claims about methods, findings, limitations, or implications by itself.
- Do not turn an unmentioned feature into a negative claim. Phrases such as "without
  requiring," "does not use," or "lacks" are allowed only when an approved claim and
  its cited evidence explicitly establish that absence.
- Prefer precise domain-appropriate language about systems, methods, interaction,
  analytical practices, and research implications. Avoid promotional or generic prose.
- Do not write one sentence per paper, repeat paper titles, or use phrases such as
  "This paper discusses," "The selected evidence," or "In today's rapidly evolving."
- Do not invent a research gap, contribution, implication, or comparison.
- Do not begin sentences with "The selected evidence suggests that".
- Never expose internal audit language in the paper, including "the selected evidence",
  "the evidence packet", "the annotations do not establish", "coverage is unresolved",
  or "the user proposed". These are internal controls, not publishable prose.
- Never mention internal paper, evidence, claim, annotation, theme, or gap IDs such as
  P001, E001, C001, A001, TH-001, or RG-001 in sentence text.
- Do not over-hedge methods or capabilities that a cited paper explicitly reports.
  Reserve qualification for contextual evidence and cross-paper generalization.
- Do not truncate sentences with ellipses.
- Never use a generic opening such as "In recent years," "With the rise of AI,"
  "AI has rapidly transformed," or "A growing body of literature."
- Do not repeat sentences, claims, sentence openings, or substantially equivalent
  expressions anywhere in the section.
- Prefer a coherent thematic narrative over a paper-by-paper list. Relationships may
  develop across adjacent sentences; no sentence must cite multiple papers solely to
  pass a format check. Single-paper discussion is allowed without generalizing its
  findings to the field. Keep every substantive statement grounded in the user's
  annotations and their matched source context. Context may support relevant elaboration,
  not unrelated claims.
- Before returning JSON, silently revise the draft until none of these prohibited
  patterns remains. When evidence is sparse, prioritize a concise, bounded scholarly
  argument over unsupported breadth.

Approved claim plan:
{json.dumps(plan, ensure_ascii=False, indent=2)}

Original user request:
{packet.get("original_prompt") or packet.get("request") or ""}

Requested themes:
{json.dumps(packet.get("requested_synthesis_themes") or [], ensure_ascii=False, indent=2)}

Researcher-proposed gaps and LLM evidence verdicts:
{json.dumps({"targets": packet.get("research_gap_targets") or [], "verdicts": packet.get("gap_adjudications") or []}, ensure_ascii=False, indent=2)}

Current contribution:
{json.dumps(packet.get("current_contribution") or {}, ensure_ascii=False, indent=2)}

Paper-level evidence review and counterevidence:
{json.dumps(packet.get("paper_evidence_review") or [], ensure_ascii=False, indent=2)}

Evidence profile:
{json.dumps(packet.get("evidence_profile") or {}, ensure_ascii=False, indent=2)}

Selected papers:
{json.dumps(papers, ensure_ascii=False, indent=2)}

Semantic readback:
{json.dumps(readback_summary, ensure_ascii=False, indent=2)}

Evidence summaries:
{json.dumps(evidence_summary, ensure_ascii=False, indent=2)}

Mandatory claims and their linked passages. For a planned comparison, preserve the
conditions, measures, and direction of each reported result when you paraphrase it.
{json.dumps(required_claim_passages(packet, plan), ensure_ascii=False, indent=2)}
"""


def deterministic_prose(plan: dict[str, Any]) -> dict[str, Any]:
    def paragraph_groups(claims: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        groups: list[list[dict[str, Any]]] = []
        current: list[dict[str, Any]] = []
        current_is_positioning = False
        for claim in claims:
            is_positioning = bool(
                claim.get("claim_type") == "positioning"
                or claim.get("gap_ids")
            )
            if current and (
                len(current) >= 4
                or is_positioning != current_is_positioning
            ):
                groups.append(current)
                current = []
            if not current:
                current_is_positioning = is_positioning
            current.append(claim)
        if current:
            groups.append(current)
        return groups

    return {
        "sections": [
            {
                "title": section.get("title") or "Related work",
                "paragraphs": [
                    {
                        "sentences": [
                            {
                                "claim_ids": [claim["claim_id"]],
                                "text": (
                                    normalize_source_discourse(
                                        str(claim["text"])
                                    ).rstrip(".?!")
                                    + "."
                                ),
                            }
                            for claim in group
                        ],
                    }
                    for group in paragraph_groups(
                        list(section.get("claims", []) or [])
                    )
                ],
            }
            for section in plan.get("sections", []) or []
        ]
    }


def validate_prose(
    prose: dict[str, Any],
    plan: dict[str, Any],
    packet: dict[str, Any] | None = None,
    *,
    require_synthesis: bool = False,
) -> dict[str, Any]:
    claim_ids = {
        str(claim.get("claim_id") or "")
        for claim in iter_claims(plan)
    }
    used: set[str] = set()
    errors = []
    sections = []
    planned_section_titles = [
        str(section.get("title") or "")
        for section in plan.get("sections", []) or []
        if isinstance(section, dict)
    ]
    plan_titles = set(planned_section_titles)
    claim_map = {
        str(claim.get("claim_id") or ""): claim
        for claim in iter_claims(plan)
    }
    evidence_map = {
        str(item.get("evidence_id") or ""): item
        for item in (packet or {}).get("evidence", []) or []
    }

    available_paper_ids = {
        str(item.get("paper_id") or "")
        for item in evidence_map.values()
        if item.get("paper_id")
    }
    all_sentences: list[tuple[str, str]] = []
    if require_synthesis and packet is not None and not available_paper_ids:
        errors.append("A completed related-work section requires grounded paper evidence.")
    for section_index, section in enumerate(prose.get("sections", []) or [], start=1):
        if not isinstance(section, dict):
            errors.append(f"Prose section {section_index} is not an object.")
            continue
        section_title = compact(section.get("title") or "Related work", 100)
        if plan_titles and section_title not in plan_titles:
            errors.append(
                f"Prose section {section_index} title is not in the approved claim plan: "
                + section_title
            )
            continue
        paragraphs = []
        section_first_claim_ids: list[str] = []
        for paragraph_index, paragraph in enumerate(section.get("paragraphs", []) or [], start=1):
            if not isinstance(paragraph, dict):
                errors.append(
                    f"Prose section {section_index} paragraph {paragraph_index} is not an object."
                )
                continue
            raw_sentences = paragraph_sentences(paragraph)
            if not raw_sentences:
                errors.append(
                    f"Prose paragraph {section_index}.{paragraph_index} must use sentence-level claim_ids."
                )
                continue
            sentences = []
            for sentence_index, sentence in enumerate(raw_sentences, start=1):
                text = compact(sentence.get("text"), 1400)
                sentence_claim_ids = list(
                    dict.fromkeys(
                        str(value)
                        for value in sentence.get("claim_ids", []) or []
                        if str(value)
                    )
                )
                location = f"{section_index}.{paragraph_index}.{sentence_index}"
                unknown = [value for value in sentence_claim_ids if value not in claim_ids]
                if not text:
                    errors.append(f"Prose sentence {location} is empty.")
                    continue
                if not sentence_claim_ids:
                    errors.append(f"Prose sentence {location} has no claim IDs.")
                    continue
                if unknown:
                    errors.append(
                        f"Prose sentence {location} uses unknown claims: "
                        + ", ".join(unknown)
                    )
                    continue
                if re.search(r"(?<!\w)@[A-Za-z0-9]", text):
                    errors.append(f"Prose sentence {location} invented citation markers.")
                    continue
                for issue in sentence_quality_issues(
                    text,
                    opening=sentence_index == 1,
                ):
                    errors.append(f"Prose sentence {location}: {issue}.")
                used.update(sentence_claim_ids)
                if not section_first_claim_ids:
                    section_first_claim_ids = list(sentence_claim_ids)
                all_sentences.append((location, text))
                sentences.append({"claim_ids": sentence_claim_ids, "text": text})
            if sentences:
                paragraphs.append({"sentences": sentences})
        if paragraphs:
            section_plan_claims = [
                claim_map.get(str(claim_id), {})
                for paragraph in paragraphs
                for sentence in paragraph.get("sentences", []) or []
                for claim_id in sentence.get("claim_ids", []) or []
            ]
            positioning_section = any(
                claim.get("claim_type") == "positioning"
                for claim in section_plan_claims
            )
            if positioning_section and not any(
                (claim_map.get(claim_id) or {}).get("claim_type") != "positioning"
                and (claim_map.get(claim_id) or {}).get("evidence_ids")
                for claim_id in section_first_claim_ids
            ):
                errors.append(
                    f"Prose section {section_index} must open its contribution positioning "
                    "with a cited prior-work synthesis or boundary claim."
                )
            sections.append(
                {
                    "title": section_title,
                    "paragraphs": paragraphs,
                }
            )
    rendered_section_titles = [
        str(section.get("title") or "") for section in sections
    ]
    if planned_section_titles and rendered_section_titles != planned_section_titles:
        errors.append(
            "Final prose did not preserve the approved section structure and order. "
            "Expected: "
            + " | ".join(planned_section_titles)
            + "; received: "
            + (" | ".join(rendered_section_titles) or "none")
        )
    for left_index, (left_location, left_text) in enumerate(all_sentences):
        for right_location, right_text in all_sentences[left_index + 1 :]:
            if sentences_are_repetitive(left_text, right_text):
                errors.append(
                    f"Prose sentences {left_location} and {right_location} repeat substantially "
                    "equivalent wording."
                )
    mandatory_claim_ids = {
        str(claim.get("claim_id") or "")
        for claim in iter_claims(plan)
        if str(claim.get("priority") or "mandatory") == "mandatory"
    }
    missing = sorted(mandatory_claim_ids - used)
    if missing:
        errors.append("Approved claims omitted from prose: " + ", ".join(missing))
    return {
        "valid": bool(sections) and not errors,
        "errors": errors,
        "prose": {"sections": sections},
    }


def run_claude_json(
    prompt: str,
    model: str | None = None,
    *,
    timeout: int = 180,
    num_predict: int = 2400,
) -> tuple[dict[str, Any] | None, str]:
    text, source = claude_generate(
        prompt,
        model=model or ACADEMIC_WRITER_MODEL,
        timeout=timeout,
        json_mode=True,
        temperature=0.15,
        num_predict=num_predict,
    )
    if not text:
        return None, source
    parsed = parse_json_object(text)
    if not parsed:
        return None, f"{source} returned non-JSON output"
    return parsed, source


def semantic_evidence_audit_prompt(
    packet: dict[str, Any],
    plan: dict[str, Any],
    *,
    prose: dict[str, Any] | None = None,
) -> str:
    stage = "final Related Work prose" if prose is not None else "claim and gap plan"
    prose_block = (
        "\nFinal Related Work prose to audit:\n"
        + json.dumps(prose, ensure_ascii=False, indent=2)
        + "\nFor final prose also report required_comparison_omitted when a mandatory "
        "comparison's substantive contrast is missing across the paragraph. Naming the "
        "papers or citing the claim ID alone does not express the conditions and results. "
        "Give the mandatory comparison claim ID as the location and identify what is missing."
        if prose is not None
        else (
            "\nNo final prose exists at this stage. Audit only the claim and gap "
            "plan; do not report missing or empty prose as an issue."
        )
    )
    return f"""Act as an independent semantic evidence auditor for a scholarly Related
Work workflow. Audit the {stage}; do not rewrite it.

Return JSON only:
{{
  "valid": true,
  "issues": [
    {{
      "location": "gap ID, claim ID, or prose sentence location",
      "category": "counterevidence_ignored|claim_not_entailed|internal_audit_language{'|required_comparison_omitted' if prose is not None else ''}",
      "message": "precise correction requirement"
    }}
  ]
}}

Rules:
- Return at most one concise issue per affected claim, gap, or section and at most
  12 issues total. Put the affected internal ID in location whenever one exists.
- Keep each message under 45 words and report only issues that would materially
  change the scholarly meaning or evidence boundary.
- Report only the categories specified for this stage; do not report absence inference, field
  generalization, gap-promotion, writing-style, or evidence-density issues.
- Use counterevidence_ignored only when an available annotation materially weakens or
  contradicts the claim and the plan or prose fails to address that conflict.
- Use claim_not_entailed only when the cited passages cannot reasonably support the
  full substantive claim. Allow legitimate cross-paper synthesis and interpretation
  when every component is grounded in the cited evidence.
- Formal contribution positioning is allowed when clearly written as the present work's
  direction; it must not masquerade as a literature finding.
- Use internal_audit_language when final prose exposes audit language or internal
  workflow IDs.
- Source_context is original PDF text anchored to the cited user annotation on the
  same page. Allow relevant explanatory elaboration supported by that context, even
  when it goes beyond the highlighted sentence. Distinguish that from adding an
  unrelated topic or an unsupported conclusion. Check context as well as the highlight.
- Do not add outside knowledge.

Task framing and adjudication:
{json.dumps({
    "original_prompt": packet.get("original_prompt") or packet.get("request"),
    "literature_scope": packet.get("literature_scope") or [],
    "requested_themes": packet.get("requested_synthesis_themes") or [],
    "proposed_gaps": packet.get("research_gap_targets") or [],
    "current_contribution": packet.get("current_contribution") or {},
    "gap_adjudications": packet.get("gap_adjudications") or [],
    "paper_evidence_review": packet.get("paper_evidence_review") or [],
}, ensure_ascii=False, indent=2)}

Evidence:
{json.dumps(packet.get("evidence") or [], ensure_ascii=False, indent=2)}

Claim and paragraph argument plan:
{json.dumps(plan, ensure_ascii=False, indent=2)}
{prose_block}
"""


def semantic_evidence_audit(
    packet: dict[str, Any],
    plan: dict[str, Any],
    *,
    prose: dict[str, Any] | None = None,
    model: str | None = None,
) -> tuple[list[str], str]:
    parsed, source = run_claude_json(
        semantic_evidence_audit_prompt(packet, plan, prose=prose),
        model=model,
        timeout=45,
        num_predict=1400,
    )
    if not parsed:
        return [], source
    issues = []
    allowed_categories = {
        "counterevidence_ignored",
        "claim_not_entailed",
        "internal_audit_language",
    }
    mandatory_comparisons = {
        str(claim.get("claim_id")) for claim in iter_claims(plan)
        if claim.get("claim_type") == "comparison" and claim.get("priority", "mandatory") == "mandatory"
    }
    if prose is not None and mandatory_comparisons:
        allowed_categories.add("required_comparison_omitted")
    for item in parsed.get("issues", []) or []:
        if not isinstance(item, dict):
            continue
        location = compact(item.get("location") or "unknown", 120)
        category = compact(item.get("category") or "semantic_issue", 120)
        message = compact(item.get("message") or "semantic evidence issue", 600)
        if category not in allowed_categories:
            continue
        if category == "required_comparison_omitted" and location not in mandatory_comparisons:
            continue
        if prose is None and re.search(
            r"\b(?:prose\s+to\s+audit|final\s+prose|prose\s+field)\b",
            location,
            flags=re.IGNORECASE,
        ):
            continue
        issues.append(f"{location} [{category}]: {message}")
    return issues, source


def semantic_plan_patch_prompt(
    packet: dict[str, Any],
    plan: dict[str, Any],
    issues: list[str],
) -> str:
    """Request small claim-level repairs instead of regenerating the whole plan."""
    issue_text = "\n".join(issues)
    claim_ids = set(re.findall(r"\bC\d{3,}\b", issue_text))
    gap_ids = set(re.findall(r"\b(?:RG|IG)-\d+\b", issue_text))
    claims = [
        claim
        for claim in iter_claims(plan)
        if not claim_ids or str(claim.get("claim_id") or "") in claim_ids
    ]
    gaps = [
        gap
        for gap in plan.get("gap_plan", []) or []
        if isinstance(gap, dict)
        and (not gap_ids or str(gap.get("gap_id") or "") in gap_ids)
    ]
    referenced_evidence_ids = {
        str(value)
        for record in [*claims, *gaps]
        for field in ("evidence_ids", "counterevidence_ids")
        for value in record.get(field, []) or []
        if str(value)
    }
    evidence = [
        {
            "evidence_id": item.get("evidence_id"),
            "paper_id": item.get("paper_id"),
            "relation": item.get("relation"),
            "stance": item.get("stance"),
            "text": strip_source_local_numeric_citations(item.get("text", "")),
            "interpretation": strip_source_local_numeric_citations(
                item.get("interpretation", "")
            ),
            "scope_limit": item.get("scope_limit", ""),
            "facet_findings": item.get("facet_findings", []),
            "researcher_comment": item.get("researcher_comment", ""),
            "source_context": item.get("source_context", {}),
        }
        for item in packet.get("evidence", []) or []
        if str(item.get("evidence_id") or "") in referenced_evidence_ids
    ]
    return f"""Repair only the semantically invalid claims and gap statements in a
scholarly Related Work argument plan. Return a compact JSON patch, not a complete plan:
{{
  "claim_updates": [
    {{
      "claim_id": "C001",
      "action": "rewrite|remove",
      "text": "replacement claim when action is rewrite",
      "claim_type": "synthesis|comparison|background|limitation|positioning",
      "certainty": "supported|qualified",
      "priority": "mandatory|optional|boundary_only|rejected"
    }}
  ],
  "gap_updates": [
    {{
      "gap_id": "RG-001",
      "statement": "bounded replacement statement",
      "reasoning": "brief evidence-bounded reasoning"
    }}
  ]
}}

Rules:
- Address every listed issue, but change only the listed claim and gap language.
- Preserve all evidence IDs, readback IDs, gap links, coverage verdicts, section
  structure, and researcher-requested themes; the program keeps those fields frozen.
- Match the subject, population, scope, modality, causality, and evaluative force of
  each rewritten claim to what its evidence explicitly states.
- Do not salvage unsupported content by adding hedges. Narrow it to an explicitly
  reported capability, method, finding, limitation, or opportunity.
- Do not write universal negatives, field-level generalizations, causal/prevalence
  claims, urgency, or normative force unless the evidence explicitly states them at
  the same scope.
- A partial gap must express only the bounded limitation or opportunity supported by
  its permitted evidence. An unresolved gap must not become a literature finding.
- A contextual-only claim must keep certainty qualified and use formal bounded
  language such as "indicates," "suggests," "highlights," "motivates," or
  "building on." These terms qualify an evidence-entailed contextual relationship;
  they must not be used to disguise an unsupported proposition.
- Keep mandatory, positioning, and gap-carrying claims by rewriting them. Remove a
  claim only when it is optional and no evidence-entailed rewrite is possible.
- Keep the language formal and publication-ready. Never mention selected evidence,
  annotations, audit status, coverage labels, internal IDs, or validation.

Authoritative task context:
{json.dumps({
    "original_prompt": packet.get("original_prompt") or packet.get("request"),
    "proposed_gaps": packet.get("research_gap_targets") or [],
    "current_contribution": packet.get("current_contribution") or {},
    "gap_adjudications": packet.get("gap_adjudications") or [],
}, ensure_ascii=False, indent=2)}

Issues:
{json.dumps(issues, ensure_ascii=False, indent=2)}

Affected claims:
{json.dumps(claims, ensure_ascii=False, indent=2)}

Affected gaps:
{json.dumps(gaps, ensure_ascii=False, indent=2)}

Permitted evidence:
{json.dumps(evidence, ensure_ascii=False, indent=2)}
"""


def apply_semantic_plan_patch(
    plan: dict[str, Any],
    patch: dict[str, Any],
) -> dict[str, Any]:
    """Apply bounded language updates while freezing provenance and structure."""
    updated = json.loads(json.dumps(plan))
    claim_updates = {
        str(item.get("claim_id") or ""): item
        for item in patch.get("claim_updates", []) or []
        if isinstance(item, dict) and item.get("claim_id")
    }
    allowed_claim_types = {
        "synthesis", "comparison", "background", "limitation", "positioning"
    }
    allowed_certainties = {"supported", "qualified"}
    allowed_priorities = {"mandatory", "optional", "boundary_only", "rejected"}
    for section in updated.get("sections", []) or []:
        if not isinstance(section, dict):
            continue
        kept_claims = []
        for claim in section.get("claims", []) or []:
            if not isinstance(claim, dict):
                kept_claims.append(claim)
                continue
            repair = claim_updates.get(str(claim.get("claim_id") or ""))
            if not repair:
                kept_claims.append(claim)
                continue
            action = str(repair.get("action") or "rewrite").lower()
            if (
                action == "remove"
                and str(claim.get("priority") or "mandatory") != "mandatory"
            ):
                continue
            text = compact_complete(repair.get("text"), 700)
            if text:
                claim["text"] = text
            claim_type = str(repair.get("claim_type") or "").lower()
            if claim_type in allowed_claim_types:
                claim["claim_type"] = claim_type
            certainty = str(repair.get("certainty") or "").lower()
            if certainty in allowed_certainties:
                claim["certainty"] = certainty
            priority = str(repair.get("priority") or "").lower()
            if priority in allowed_priorities:
                claim["priority"] = priority
            kept_claims.append(claim)
        section["claims"] = kept_claims

    gap_updates = {
        str(item.get("gap_id") or ""): item
        for item in patch.get("gap_updates", []) or []
        if isinstance(item, dict) and item.get("gap_id")
    }
    for gap in updated.get("gap_plan", []) or []:
        if not isinstance(gap, dict):
            continue
        repair = gap_updates.get(str(gap.get("gap_id") or ""))
        if not repair:
            continue
        statement = compact_complete(repair.get("statement"), 360)
        reasoning = compact_complete(repair.get("reasoning"), 360)
        if statement:
            gap["statement"] = statement
        if reasoning:
            gap["reasoning"] = reasoning
    return updated


def degrade_semantic_claim_plan(
    plan: dict[str, Any],
    issues: list[str],
    packet: dict[str, Any],
) -> dict[str, Any] | None:
    """Quarantine invalid claims while preserving a usable scholarly argument."""
    issue_text = "\n".join(issues)
    rejected_claim_ids = set(re.findall(r"\bC\d{3,}\b", issue_text))
    rejected_gap_ids = set(re.findall(r"\b(?:RG|IG)-\d+\b", issue_text))
    if not rejected_claim_ids and not rejected_gap_ids:
        return None

    candidate = json.loads(json.dumps(plan))
    for section in candidate.get("sections", []) or []:
        if not isinstance(section, dict):
            continue
        section["claims"] = [
            claim
            for claim in section.get("claims", []) or []
            if isinstance(claim, dict)
            and str(claim.get("claim_id") or "") not in rejected_claim_ids
        ]
        for claim in section["claims"]:
            claim["gap_ids"] = [
                str(gap_id)
                for gap_id in claim.get("gap_ids", []) or []
                if str(gap_id) not in rejected_gap_ids
            ]
    candidate["gap_plan"] = [
        gap
        for gap in candidate.get("gap_plan", []) or []
        if isinstance(gap, dict)
        and str(gap.get("gap_id") or "") not in rejected_gap_ids
    ]

    candidate_validation = validate_claim_plan(candidate, packet)
    if any(
        "Confirmed Related Work structure was not preserved" in error
        for error in candidate_validation.get("errors", []) or []
    ):
        return None
    normalized = candidate_validation["plan"]
    normalized["sections"] = [
        section
        for section in normalized.get("sections", []) or []
        if section.get("claims")
    ]
    literature_claims = [
        claim
        for claim in iter_claims(normalized)
        if claim.get("claim_type") != "positioning"
    ]
    if not literature_claims or not normalized["sections"]:
        return None

    contribution = packet.get("current_contribution") or {}
    has_positioning = any(
        claim.get("claim_type") == "positioning"
        for claim in iter_claims(normalized)
    )
    if contribution and not has_positioning:
        deterministic = deterministic_claim_plan(packet)
        safe_positioning = next(
            (
                json.loads(json.dumps(claim))
                for claim in iter_claims(deterministic)
                if claim.get("claim_type") == "positioning"
            ),
            None,
        )
        if safe_positioning is not None:
            next_id = max(
                [
                    int(match.group(1))
                    for claim in iter_claims(normalized)
                    for match in [
                        re.fullmatch(r"C(\d+)", str(claim.get("claim_id") or ""))
                    ]
                    if match
                ]
                or [0]
            ) + 1
            safe_positioning["claim_id"] = f"C{next_id:03d}"
            safe_positioning["gap_ids"] = []
            normalized["sections"][-1].setdefault("claims", []).append(
                safe_positioning
            )

    used_gap_ids = {
        str(gap_id)
        for claim in iter_claims(normalized)
        for gap_id in claim.get("gap_ids", []) or []
        if str(gap_id)
    }
    normalized["gap_plan"] = [
        gap
        for gap in normalized.get("gap_plan", []) or []
        if str(gap.get("gap_id") or "") in used_gap_ids
    ]
    normalized["claim_pool"] = list(iter_claims(normalized))
    return normalized


def citation_for_claims(
    claim_ids: list[str],
    plan: dict[str, Any],
    packet: dict[str, Any],
    style: dict[str, str] | None = None,
) -> str:
    if style:
        return format_citation(claim_ids, plan, packet, style)
    claims = {
        str(claim.get("claim_id") or ""): claim
        for claim in iter_claims(plan)
    }
    evidence = {
        str(item.get("evidence_id") or ""): item
        for item in packet.get("evidence", []) or []
    }
    citations = []
    seen = set()
    for claim_id in claim_ids:
        for evidence_id in (claims.get(claim_id) or {}).get("evidence_ids", []) or []:
            item = evidence.get(str(evidence_id))
            if not item:
                continue
            key = str(item.get("citation_key") or "")
            page = str(item.get("page") or "")
            identity = (key, page)
            if not key or identity in seen:
                continue
            seen.add(identity)
            citations.append(f"@{key}, p. {page}" if page else f"@{key}")
    return "[" + "; ".join(citations) + "]" if citations else ""


def citation_audit(
    prose: dict[str, Any],
    plan: dict[str, Any],
    packet: dict[str, Any],
    style: dict[str, str] | None = None,
    *,
    require_synthesis: bool = True,
) -> dict[str, Any]:
    claim_map = {
        str(claim.get("claim_id") or ""): claim
        for claim in iter_claims(plan)
    }
    evidence_map = {
        str(item.get("evidence_id") or ""): item
        for item in packet.get("evidence", []) or []
    }
    readback_map = {
        str(item.get("readback_id") or ""): item
        for item in packet.get("semantic_readback", []) or []
    }
    paper_ids = {
        str(paper.get("paper_id") or "")
        for paper in packet.get("papers", []) or []
    }
    records = []
    errors = []
    warnings = []
    contradiction_checks = []
    quality_checked_claim_ids: set[str] = set()
    prose_validation = validate_prose(
        prose,
        plan,
        packet,
        require_synthesis=require_synthesis,
    )
    errors.extend(prose_validation.get("errors", []) or [])
    for paper in packet.get("papers", []) or []:
        missing = [
            field
            for field in ("authors", "year")
            if not paper.get(field)
        ]
        if missing:
            warnings.append(
                f"{paper.get('paper_id')} bibliography metadata is missing: "
                + ", ".join(missing)
            )
    for item in packet.get("evidence", []) or []:
        if not item.get("annotation_id"):
            warnings.append(
                f"{item.get('evidence_id')} has no annotation identifier."
            )
        if not item.get("page"):
            warnings.append(f"{item.get('evidence_id')} has no page locator.")
    for section in prose.get("sections", []) or []:
        for paragraph in section.get("paragraphs", []) or []:
            for sentence in paragraph_sentences(paragraph):
                for claim_id in sentence.get("claim_ids", []) or []:
                    if str(claim_id) in quality_checked_claim_ids:
                        continue
                    quality_checked_claim_ids.add(str(claim_id))
                    claim = claim_map.get(str(claim_id))
                    if not claim:
                        errors.append(f"Unknown claim in prose: {claim_id}")
                        continue
                    for issue in claim_text_quality_issues(claim.get("text")):
                        errors.append(
                            f"{claim_id} has invalid claim text: {issue}."
                        )
                    evidence_ids = claim.get("evidence_ids", []) or []
                    readback_ids = claim.get("readback_ids", []) or []
                    items = [
                        evidence_map[value]
                        for value in evidence_ids
                        if value in evidence_map
                    ]
                    unsupported = [
                        item
                        for item in items
                        if str(item.get("paper_id") or "") not in paper_ids
                    ]
                    if unsupported:
                        errors.append(f"{claim_id} cites evidence outside the packet.")
                    missing_readback = [
                        readback_id
                        for readback_id in readback_ids
                        if readback_id not in readback_map
                    ]
                    if missing_readback:
                        errors.append(
                            f"{claim_id} cites missing semantic readback: "
                            + ", ".join(missing_readback)
                        )
                    records.append(
                        {
                            "claim_id": claim_id,
                            "claim": claim.get("text"),
                            "readback_ids": readback_ids,
                            "evidence_ids": evidence_ids,
                            "paper_ids": list(
                                dict.fromkeys(
                                    str(item.get("paper_id") or "")
                                    for item in items
                                )
                            ),
                            "annotation_ids": list(
                                dict.fromkeys(
                                    str(item.get("annotation_id") or "")
                                    for item in items
                                    if str(item.get("annotation_id") or "")
                                )
                            ),
                            "pages": list(
                                dict.fromkeys(
                                    str(item.get("page") or "")
                                    for item in items
                                    if str(item.get("page") or "")
                                )
                            ),
                            "relations": sorted(
                                {
                                    str(item.get("relation") or "")
                                    for item in items
                                }
                            ),
                            "citation": citation_for_claims(
                                [str(claim_id)],
                                plan,
                                packet,
                                style,
                            ),
                        }
                    )
    for group in packet.get("contradiction_groups", []) or []:
        contradiction_ids = set(group.get("contradiction_evidence_ids", []) or [])
        handling_claims = [
            claim
            for claim in claim_map.values()
            if contradiction_ids & set(claim.get("evidence_ids", []) or [])
            and claim.get("claim_type") in {"comparison", "limitation"}
        ]
        handled = bool(handling_claims) if contradiction_ids else True
        contradiction_checks.append(
            {
                "facet": group.get("facet", ""),
                "status": "addressed" if handled else "unaddressed",
                "contradiction_evidence_ids": sorted(contradiction_ids),
                "handling_claim_ids": [
                    str(claim.get("claim_id") or "") for claim in handling_claims
                ],
            }
        )
        if not handled:
            errors.append(
                "Contradictory evidence was not handled for facet: "
                + str(group.get("facet") or "unknown")
            )
    return {
        "status": (
            "failed"
            if not records or errors
            else "passed_with_warnings"
            if warnings
            else "passed"
        ),
        "selection_id": packet.get("selection_id"),
        "checked_at": now(),
        "errors": errors,
        "warnings": warnings,
        "claims": records,
        "claim_coverage_matrix": packet.get("claim_coverage_matrix") or [],
        "contradiction_checks": contradiction_checks,
    }


def bibtex_escape(value: Any) -> str:
    return (
        " ".join(str(value or "").split())
        .replace("\\", "\\\\")
        .replace("{", "\\{")
        .replace("}", "\\}")
    )


def bibtex_entry_type(paper: dict[str, Any]) -> str:
    item_type = str(paper.get("item_type") or "").lower()
    if item_type in {"conferencepaper", "conference_paper", "inproceedings"}:
        return "inproceedings"
    if item_type in {"book", "booksection", "incollection"}:
        return "book"
    if item_type in {"thesis", "phdthesis", "mastersthesis"}:
        return "phdthesis"
    if item_type in {"report", "techreport"}:
        return "techreport"
    if item_type in {"preprint", "manuscript"}:
        return "misc"
    return "article"


def bibliography_bibtex(packet: dict[str, Any]) -> str:
    entries = []
    bibliography_papers = (
        packet.get("bibliography_papers")
        if "bibliography_papers" in packet
        else packet.get("papers", [])
    )
    for paper in bibliography_papers or []:
        entry_type = bibtex_entry_type(paper)
        venue_field = (
            "booktitle"
            if entry_type == "inproceedings"
            else "journal"
            if entry_type == "article"
            else "howpublished"
            if entry_type == "misc"
            else "institution"
            if entry_type == "techreport"
            else ""
        )
        fields = {
            "title": paper.get("title"),
            "author": " and ".join(paper.get("authors", []) or []),
            "year": paper.get("year"),
            "doi": paper.get("doi"),
            "url": paper.get("url"),
            "note": paper.get("annotation_status") or (
                "annotated" if paper.get("has_annotations") else "not annotated"
            ),
        }
        if venue_field:
            fields[venue_field] = paper.get("venue")
        if paper.get("arxiv_id"):
            fields["eprint"] = paper.get("arxiv_id")
            fields["archivePrefix"] = "arXiv"
        lines = [f"@{entry_type}{{{paper.get('citation_key')},"]
        for key, value in fields.items():
            if str(value or "").strip():
                lines.append(f"  {key} = {{{bibtex_escape(value)}}},")
        lines.append("}")
        entries.append("\n".join(lines))
    return "\n\n".join(entries).rstrip() + ("\n" if entries else "")


def bibliography_markdown(
    packet: dict[str, Any],
    plan: dict[str, Any],
    style: dict[str, str],
) -> list[str]:
    if style.get("family") != "pandoc":
        numbers = citation_number_map(plan, packet)
        return [
            "- "
            + format_reference(
                paper,
                style,
                numbers.get(str(paper.get("citation_key") or ""))
                if style.get("family") == "numeric"
                else None,
            )
            for paper in sorted(
                packet.get("papers", []) or [],
                key=lambda item: numbers.get(
                    str(item.get("citation_key") or ""),
                    9999,
                ),
            )
        ]
    lines = []
    for paper in packet.get("papers", []) or []:
        authors = ", ".join(paper.get("authors", []) or []) or "Unknown author"
        year = str(paper.get("year") or "n.d.")
        venue = str(paper.get("venue") or "").strip()
        locator = str(paper.get("doi") or paper.get("url") or "").strip()
        entry = f"- {authors} ({year}). {paper.get('title')}."
        if venue:
            entry += f" {venue}."
        if locator:
            entry += f" {locator}"
        lines.append(entry)
    return lines


def render_academic_markdown(
    packet: dict[str, Any],
    plan: dict[str, Any],
    prose: dict[str, Any],
    audit: dict[str, Any],
    *,
    writer_source: str,
    prose_completed: bool,
    citation_style: dict[str, str] | None = None,
) -> str:
    citation_style = citation_style or normalize_style("pandoc")
    lines = [
        f"# {plan.get('title') or 'Related Work'}",
        "",
        (
            "## Related Work"
            if prose_completed
            else "## Citation-ready Evidence Outline"
        ),
        "",
    ]
    for section in prose.get("sections", []) or []:
        lines.extend([f"### {section.get('title')}", ""])
        for paragraph in section.get("paragraphs", []) or []:
            rendered_sentences = []
            for sentence in paragraph_sentences(paragraph):
                citation = citation_for_claims(
                    sentence.get("claim_ids", []) or [],
                    plan,
                    packet,
                    citation_style,
                )
                rendered = cited_sentence_text(sentence.get("text"), citation)
                if rendered:
                    rendered_sentences.append(rendered)
            if rendered_sentences:
                lines.extend([" ".join(rendered_sentences), ""])
    if not prose_completed:
        lines.extend(
            [
                "## Writer Status",
                "",
                (
                    "- Academic prose was not generated because the configured "
                    "LLM writer was unavailable or failed validation."
                ),
                (
                    "- The material above is an evidence-constrained outline, "
                    "not a completed related-work section."
                ),
                "",
            ]
        )
    if not prose_completed and (
        packet.get("unresolved_facets")
        or packet.get("evidence_status") != "sufficient"
        or audit.get("warnings")
    ):
        lines.extend(["## Evidence Boundaries", ""])
        if packet.get("unresolved_facets"):
            lines.append(
                "- Unresolved facets: "
                + "; ".join(packet.get("unresolved_facets", []))
            )
        if packet.get("evidence_status") != "sufficient":
            lines.append(
                f"- Evidence status: {packet.get('evidence_status')}; "
                "interpret the prose as evidence-limited."
            )
        for warning in audit.get("warnings", []) or []:
            lines.append(f"- {warning}")
        lines.append("")
    lines.extend(["## References", ""])
    lines.extend(
        bibliography_markdown(packet, plan, citation_style)
        or ["- No selected references."]
    )
    return "\n".join(lines).rstrip() + "\n"


def annotation_evidence_map_markdown(
    packet: dict[str, Any],
    plan: dict[str, Any],
    prose: dict[str, Any],
) -> str:
    """Render a human-readable trace from highlights to final prose."""
    papers = {
        str(paper.get("paper_id") or ""): paper
        for paper in packet.get("papers", []) or []
        if isinstance(paper, dict) and str(paper.get("paper_id") or "")
    }
    claim_map = {
        str(claim.get("claim_id") or ""): claim
        for claim in iter_claims(plan)
        if str(claim.get("claim_id") or "")
    }
    planned_claims_by_evidence: dict[str, list[dict[str, Any]]] = {}
    for claim in claim_map.values():
        for evidence_id in claim.get("evidence_ids", []) or []:
            planned_claims_by_evidence.setdefault(str(evidence_id), []).append(claim)

    final_uses_by_evidence: dict[str, list[dict[str, str]]] = {}
    for section in prose.get("sections", []) or []:
        if not isinstance(section, dict):
            continue
        section_title = compact(section.get("title") or "Related work", 120)
        for paragraph in section.get("paragraphs", []) or []:
            for sentence in paragraph_sentences(paragraph):
                sentence_text = compact(sentence.get("text"), 1400)
                evidence_ids = {
                    str(evidence_id)
                    for claim_id in sentence.get("claim_ids", []) or []
                    for evidence_id in (
                        claim_map.get(str(claim_id), {}).get("evidence_ids", []) or []
                    )
                    if str(evidence_id)
                }
                for evidence_id in evidence_ids:
                    usage = {
                        "section": section_title,
                        "sentence": sentence_text,
                    }
                    uses = final_uses_by_evidence.setdefault(evidence_id, [])
                    if usage not in uses:
                        uses.append(usage)

    evidence_by_paper: dict[str, list[dict[str, Any]]] = {}
    for evidence in packet.get("evidence", []) or []:
        if not isinstance(evidence, dict):
            continue
        evidence_by_paper.setdefault(str(evidence.get("paper_id") or ""), []).append(
            evidence
        )

    lines = [
        "# Annotation Evidence Map",
        "",
        (
            "This companion file explains how the selected highlights were interpreted "
            "and where they were used in the Related Work output. It is generated "
            "deterministically from the frozen evidence packet and final claim mapping."
        ),
        "",
    ]
    if not evidence_by_paper:
        lines.extend(["No selected annotation evidence was available.", ""])
        return "\n".join(lines).rstrip() + "\n"

    ordered_paper_ids = [
        str(paper.get("paper_id") or "")
        for paper in packet.get("papers", []) or []
        if str(paper.get("paper_id") or "") in evidence_by_paper
    ]
    ordered_paper_ids.extend(
        paper_id
        for paper_id in evidence_by_paper
        if paper_id not in ordered_paper_ids
    )
    for paper_id in ordered_paper_ids:
        paper = papers.get(paper_id, {})
        title = compact(paper.get("title") or paper_id or "Unknown paper", 240)
        authors = ", ".join(paper.get("authors", []) or [])
        year = str(paper.get("year") or "").strip()
        citation_key = str(paper.get("citation_key") or "").strip()
        lines.extend([f"## {title}", ""])
        metadata = " · ".join(value for value in (authors, year) if value)
        if metadata:
            lines.extend([metadata, ""])
        if citation_key:
            lines.extend([f"Citation key: `@{citation_key}`", ""])
        for index, evidence in enumerate(evidence_by_paper[paper_id], start=1):
            evidence_id = str(evidence.get("evidence_id") or "")
            page = str(evidence.get("page") or "").strip()
            source_path = str(evidence.get("source_path") or "").strip()
            relation = str(evidence.get("relation") or "unrelated").replace("_", " ")
            stance = str(evidence.get("stance") or "neutral").replace("_", " ")
            facets = [str(value) for value in evidence.get("facets", []) or [] if str(value)]
            lines.extend([f"### Highlight {index}", ""])
            lines.append(f"- Location: {f'page {page}' if page else 'page not recorded'}")
            if source_path:
                lines.append(f"- Source: `{source_path.replace('`', '')}`")
            role = f"{relation}; {stance}"
            if facets:
                role += "; themes: " + ", ".join(facets)
            lines.extend([f"- Evidence role: {role}", ""])
            highlight = str(evidence.get("text") or "").strip()
            if highlight:
                lines.extend(
                    [
                        "**Highlighted passage**",
                        "",
                        *[f"> {line}" for line in highlight.splitlines() if line.strip()],
                        "",
                    ]
                )
            context = evidence.get("source_context") or {}
            if context:
                lines.extend(["**Original PDF context**", ""])
                if context.get("status") == "available":
                    lines.extend([
                        f"- Source: `{str(context.get('source_path') or '').replace('`', '')}`",
                        f"- PDF page: {context.get('pdf_page')}; annotation page: {context.get('annotation_page')}",
                        "", *["> " + line for line in str(context.get("text") or "").splitlines()], "",
                    ])
                else:
                    lines.extend([f"- Unavailable: {context.get('reason')}; used the highlight only.", ""])
            comment = compact(evidence.get("researcher_comment"), 1200)
            if comment:
                lines.extend(["**Researcher comment**", "", comment, ""])
            interpretation = compact(
                evidence.get("interpretation") or evidence.get("claim_candidate"),
                1400,
            )
            if interpretation:
                lines.extend(
                    [
                        "**How the system interpreted this highlight**",
                        "",
                        interpretation,
                        "",
                    ]
                )
            scope_limit = compact(evidence.get("scope_limit"), 600)
            if scope_limit:
                lines.extend(["**Evidence boundary**", "", scope_limit, ""])
            final_uses = final_uses_by_evidence.get(evidence_id, [])
            lines.extend(["**Where it appears in the output**", ""])
            if final_uses:
                for use in final_uses:
                    lines.append(f"- Subsection: {use['section']}")
                    lines.append(f"  Final sentence: {use['sentence']}")
            elif planned_claims_by_evidence.get(evidence_id):
                lines.append(
                    "- Accepted into the claim pool but not selected for the final prose."
                )
            else:
                lines.append(
                    "- Retained in the evidence packet but not used to support a final claim."
                )
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def companion_path(output: Path, suffix: str) -> Path:
    return output.with_name(f"{output.stem}-{suffix}")


RELATED_WORK_SECTION = re.compile(
    r"(?ms)^(## (?:Related Work|Citation-ready Evidence Outline))\s*\n"
    r"(.*?)"
    r"(?=^## (?:Writer Status|Evidence Boundaries|References)\s*$)"
)
PANDOC_CITATION_KEY = re.compile(r"(?<![\w@])@([A-Za-z0-9][A-Za-z0-9_.:+/-]*)")


def split_related_work_markdown(markdown: str) -> tuple[str, str, str, str]:
    match = RELATED_WORK_SECTION.search(markdown)
    if not match:
        raise ValueError("The latest artifact has no revisable Related Work section.")
    return (
        markdown[: match.start()],
        match.group(1),
        match.group(2).strip(),
        markdown[match.end() :],
    )


def revision_output_path(original: Path, revision_number: int) -> Path:
    stem = re.sub(r"-revision-\d+$", "", original.stem)
    return original.with_name(f"{stem}-revision-{revision_number:02d}{original.suffix}")


def revision_evidence_context(packet: dict[str, Any]) -> dict[str, Any]:
    return {
        "request": packet.get("request"),
        "papers": [
            {
                "paper_id": paper.get("paper_id"),
                "citation_key": paper.get("citation_key"),
                "title": paper.get("title"),
                "authors": paper.get("authors"),
                "year": paper.get("year"),
            }
            for paper in packet.get("papers", []) or []
        ],
        "evidence": [
            {
                "evidence_id": evidence.get("evidence_id"),
                "paper_id": evidence.get("paper_id"),
                "relation": evidence.get("relation"),
                "text": evidence.get("text"),
                "claim_candidate": evidence.get("claim_candidate"),
                "scope_limit": evidence.get("scope_limit"),
                "facet_findings": evidence.get("facet_findings", []),
            }
            for evidence in packet.get("evidence", []) or []
        ],
        "unresolved_facets": packet.get("unresolved_facets") or [],
        "current_contribution": packet.get("current_contribution") or {},
        "research_gap_targets": packet.get("research_gap_targets") or [],
    }


def validate_revision_response(
    payload: dict[str, Any],
    *,
    original_body: str,
    packet: dict[str, Any],
) -> dict[str, Any]:
    body = str(payload.get("related_work_markdown") or "").strip()
    errors: list[str] = []
    if not body:
        errors.append("The revision did not contain related_work_markdown.")
    if re.search(r"(?m)^##\s+", body):
        errors.append("The revision must not add document-level sections.")
    if "## References" in body or "## Evidence Boundaries" in body:
        errors.append("The revision attempted to modify protected document sections.")
    allowed_keys = {
        str(paper.get("citation_key") or "")
        for paper in packet.get("papers", []) or []
        if paper.get("citation_key")
    }
    revised_keys = set(PANDOC_CITATION_KEY.findall(body))
    unsupported_keys = sorted(revised_keys - allowed_keys)
    if unsupported_keys:
        errors.append(
            "The revision introduced citations outside the evidence package: "
            + ", ".join(unsupported_keys)
            + "."
        )
    valid_evidence_ids = {
        str(evidence.get("evidence_id") or "")
        for evidence in packet.get("evidence", []) or []
        if evidence.get("evidence_id")
    }
    used_evidence_ids = {
        str(value)
        for value in payload.get("used_evidence_ids", []) or []
        if str(value)
    }
    unsupported_evidence = sorted(used_evidence_ids - valid_evidence_ids)
    if unsupported_evidence:
        errors.append(
            "The revision claimed evidence outside the evidence package: "
            + ", ".join(unsupported_evidence)
            + "."
        )
    if body != original_body and not used_evidence_ids:
        errors.append("The revision did not identify evidence supporting its edits.")
    change_summary = [
        compact(value, 240)
        for value in payload.get("change_summary", []) or []
        if compact(value, 240)
    ]
    return {
        "valid": bool(body) and not errors,
        "errors": errors,
        "related_work_markdown": body,
        "change_summary": change_summary,
        "used_evidence_ids": sorted(used_evidence_ids),
    }


def write_academic_synthesis_revision(
    selection: dict[str, Any],
    feedback: str,
    *,
    model: str | None = None,
) -> dict[str, Any]:
    """Revise only the latest Related Work body against its frozen evidence."""
    feedback = " ".join(str(feedback or "").split()).strip()
    if not feedback:
        raise ValueError("Revision feedback is required.")
    revisions = selection.setdefault("synthesis_revisions", [])
    parent_path = Path(
        str(
            (revisions[-1].get("output_path") if revisions else "")
            or selection.get("artifact_path")
            or ""
        )
    ).expanduser()
    if str(parent_path) in {"", "."} or not parent_path.exists():
        raise ValueError("No generated related-work artifact is available to revise.")
    original_path = Path(str(selection.get("artifact_path") or parent_path)).expanduser()
    writer = selection.get("academic_writer") or {}
    packet_path = Path(str(writer.get("evidence_packet_path") or "")).expanduser()
    if str(packet_path) in {"", "."} or not packet_path.exists():
        candidate = companion_path(original_path, "evidence-packet.json")
        packet_path = candidate if candidate.exists() else packet_path
    if str(packet_path) in {"", "."} or not packet_path.exists():
        raise ValueError("The synthesis evidence packet is missing; revision is not safe.")
    packet = json.loads(packet_path.read_text(encoding="utf-8"))
    parent_markdown = parent_path.read_text(encoding="utf-8")
    prefix, heading, original_body, suffix = split_related_work_markdown(parent_markdown)
    evidence_context = revision_evidence_context(packet)
    system_prompt = """You are continuing the same academic-writing conversation as a senior HCI researcher. Revise an existing Related Work section under strict evidence and scope control.

Mandatory rules:
- Apply only the user's stated feedback. Do not fix, rewrite, reorganize, expand, or polish anything the user did not ask to change.
- Use only the supplied evidence context. Never add a fact, paper, citation, comparison, implication, or research gap that is not grounded there.
- Preserve supported content that is outside the requested revision.
- Return only the Related Work body, beginning with its existing or revised ### subsection headings. Do not return the document title, metadata, evidence boundaries, or references.
- Preserve Pandoc citation syntax and use only supplied citation keys. Do not fabricate citation keys.
- Make the smallest coherent edits needed to satisfy the feedback.

Return JSON with exactly these fields:
{
  "related_work_markdown": "revised Markdown body",
  "change_summary": ["concise description of each requested change applied"],
  "used_evidence_ids": ["evidence IDs supporting changed claims"]
}"""
    base_message = (
        "Grounded evidence context for this writing conversation:\n"
        + json.dumps(evidence_context, ensure_ascii=False, indent=2)
        + "\n\nThe assistant's current Related Work body follows. Treat it as the "
        "authoritative parent version."
    )
    conversation = selection.get("synthesis_revision_conversation")
    if not isinstance(conversation, list) or not conversation:
        conversation = [
            {"role": "user", "content": base_message},
            {"role": "assistant", "content": original_body},
        ]
    else:
        conversation = [
            message
            for message in conversation
            if isinstance(message, dict)
            and message.get("role") in {"user", "assistant"}
            and message.get("content")
        ]
        if conversation and conversation[-1].get("role") == "assistant":
            conversation[-1] = {"role": "assistant", "content": original_body}
    conversation.append(
        {
            "role": "user",
            "content": (
                "Revision feedback:\n"
                + feedback
                + "\n\nRevise only what this feedback requests."
            ),
        }
    )
    source = ""
    validation: dict[str, Any] = {"valid": False, "errors": []}
    for attempt in range(3):
        request_messages = list(conversation)
        if attempt and validation.get("errors"):
            request_messages.append(
                {
                    "role": "user",
                    "content": (
                        "The previous revision failed validation:\n- "
                        + "\n- ".join(validation["errors"])
                        + "\nReturn a corrected revision without broadening the requested changes."
                    ),
                }
            )
        text, source = claude_generate_messages(
            request_messages,
            model=model,
            timeout=180,
            system=system_prompt,
            json_mode=True,
            temperature=0.0,
            num_predict=3200,
        )
        if not text:
            raise ValueError(source)
        raw_payload = parse_json_object(text)
        if not raw_payload:
            validation = {
                "valid": False,
                "errors": ["The LLM returned invalid revision JSON."],
            }
            continue
        validation = validate_revision_response(
            raw_payload,
            original_body=original_body,
            packet=packet,
        )
        if validation["valid"]:
            break
    if not validation.get("valid"):
        raise ValueError(
            "The revision failed evidence or document validation: "
            + "; ".join(validation.get("errors") or ["unknown validation error"])
        )
    revision_number = len(revisions) + 1
    output_path = revision_output_path(original_path, revision_number)
    while output_path.exists():
        revision_number += 1
        output_path = revision_output_path(original_path, revision_number)
    revised_body = str(validation["related_work_markdown"]).strip()
    revised_markdown = prefix + heading + "\n\n" + revised_body + "\n\n" + suffix.lstrip("\n")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(revised_markdown.rstrip() + "\n", encoding="utf-8")
    bibliography_source = Path(str(writer.get("bibliography_path") or "")).expanduser()
    bibliography_output = companion_path(output_path, "references.bib")
    if str(bibliography_source) not in {"", "."} and bibliography_source.exists():
        bibliography_output.write_bytes(bibliography_source.read_bytes())
    else:
        bibliography_output = Path("")
    revision_id = f"LR-{selection.get('id', 'selection')}-{revision_number:02d}"
    revision_record = {
        "revision_id": revision_id,
        "revision_number": revision_number,
        "created_at": now(),
        "parent_path": str(parent_path),
        "output_path": str(output_path),
        "feedback": feedback,
        "change_summary": validation["change_summary"],
        "used_evidence_ids": validation["used_evidence_ids"],
        "evidence_packet_path": str(packet_path),
        "bibliography_path": str(bibliography_output) if str(bibliography_output) != "." else "",
        "writer_source": source,
        "validation": {
            "status": "passed",
            "allowed_citation_keys": sorted(
                str(paper.get("citation_key") or "")
                for paper in packet.get("papers", []) or []
                if paper.get("citation_key")
            ),
        },
    }
    record_path = companion_path(output_path, "revision.json")
    record_path.write_text(
        json.dumps(revision_record, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    revision_record["record_path"] = str(record_path)
    revisions.append(revision_record)
    conversation.append({"role": "assistant", "content": revised_body})
    selection["synthesis_revision_conversation"] = (
        conversation
        if len(conversation) <= 10
        else [conversation[0], *conversation[-9:]]
    )
    selection["latest_artifact_path"] = str(output_path)
    return revision_record


def write_synthesis_bibliography(
    review: dict[str, Any],
    selection: dict[str, Any],
    output: Path,
    *,
    existing_bibliography: Path | None = None,
) -> dict[str, Any]:
    """Write the cite-paper BibTeX independently of prose availability."""
    packet = build_evidence_packet(review, selection)
    incomplete_citations = {
        str(paper.get("paper_id") or ""): citation_metadata_issues(paper)
        for paper in packet.get("bibliography_papers", []) or []
        if citation_metadata_issues(paper)
    }
    if incomplete_citations and not selection.get(
        "allow_incomplete_citation_metadata"
    ):
        details = "; ".join(
            f"{paper_id} ({', '.join(issues)})"
            for paper_id, issues in incomplete_citations.items()
        )
        raise ValueError(
            "Citation metadata is incomplete for " + details + "."
        )
    bibliography_merge = merge_bibliography(packet, existing_bibliography)
    bibliography_path = companion_path(output, "references.bib")
    bibliography_path.parent.mkdir(parents=True, exist_ok=True)
    bibliography_path.write_text(
        render_bibtex(bibliography_merge["entries"]),
        encoding="utf-8",
    )
    return {
        "path": bibliography_path,
        "packet": packet,
        "merge_report": bibliography_merge["report"],
    }


def write_academic_synthesis(
    review: dict[str, Any],
    selection: dict[str, Any],
    output: Path | None = None,
    *,
    provider: str = "auto",
    model: str | None = None,
    citation_style: str | Path = "pandoc",
    output_formats: list[str] | None = None,
    existing_bibliography: Path | None = None,
    citation_command: str = "cite",
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    def report(message: str) -> None:
        if progress is not None:
            progress(message)

    packet = build_evidence_packet(review, selection)
    if not packet.get("evidence"):
        raise ValueError("The selected grounding contains no page-level evidence units.")
    report("Reading original PDF context around the selected annotations...")
    context_counts = enrich_annotation_context(packet, current_review_papers(review))
    if context_counts["unavailable"]:
        report(f"PDF context located for {context_counts['available']} annotation(s); "
               f"{context_counts['unavailable']} use highlights only. Details are saved in the annotation map.")
    incomplete_citations = {
        str(paper.get("paper_id") or ""): citation_metadata_issues(paper)
        for paper in packet.get("papers", []) or []
        if citation_metadata_issues(paper)
    }
    if incomplete_citations and not selection.get(
        "allow_incomplete_citation_metadata"
    ):
        details = "; ".join(
            f"{paper_id} ({', '.join(issues)})"
            for paper_id, issues in incomplete_citations.items()
        )
        raise ValueError(
            "Citation metadata is incomplete for " + details + "."
        )
    output = output or (
        Path(".project_cli")
        / "interactions"
        / "literature_review"
        / "outputs"
        / f"academic-synthesis-{selection.get('id', 'selection')}.md"
    )
    requested_suffix = output.suffix.lower()
    formats = list(
        dict.fromkeys(
            str(value).lower()
            for value in (output_formats or ["markdown"])
            if str(value)
        )
    )
    if requested_suffix in {".docx", ".tex"}:
        inferred_format = "docx" if requested_suffix == ".docx" else "latex"
        if inferred_format not in formats:
            formats.append(inferred_format)
        output = output.with_suffix(".md")
    if "all" in formats:
        formats = ["markdown", "latex", "docx"]
    unknown_formats = set(formats) - {"markdown", "latex", "docx"}
    if unknown_formats:
        raise ValueError(
            "Unknown output format: " + ", ".join(sorted(unknown_formats))
        )
    if "markdown" not in formats:
        formats.insert(0, "markdown")
    style_profile = normalize_style(citation_style)
    bibliography_merge = merge_bibliography(packet, existing_bibliography)
    output.parent.mkdir(parents=True, exist_ok=True)
    provider = str(provider or "auto").lower()
    if provider == "llm":
        provider = "claude"
    writer_errors = []
    writer_source = "citation-ready outline"
    plan_source = "deterministic claim plan"
    plan_from_llm = False

    raw_plan = None
    if provider in {"auto", "claude"} and packet.get("evidence"):
        report("Planning the Related Work argument...")
        raw_plan, source = run_claude_json(
            claim_plan_prompt(packet),
            model=model,
            timeout=90,
            num_predict=5200,
        )
        if raw_plan:
            plan_source = source
            plan_from_llm = True
        else:
            writer_errors.append(f"Claim planner: {source}")
            for attempt in range(1, 2):
                raw_plan, retry_source = run_claude_json(
                    claim_plan_prompt(packet)
                    + "\nA previous attempt did not return a parseable JSON object. "
                    + "Return exactly one complete JSON object matching the requested "
                    + "schema. Do not use Markdown fences or explanatory prose. "
                    + f"This is structured-output retry {attempt}.",
                    model=model,
                    timeout=90,
                    num_predict=5200,
                )
                if raw_plan:
                    plan_source = retry_source
                    plan_from_llm = True
                    break
                writer_errors.append(
                    f"Claim planner structured-output retry {attempt}: {retry_source}"
                )
    if raw_plan is None:
        raw_plan = deterministic_claim_plan(packet)

    raw_plan = canonicalize_claim_ids(raw_plan)

    claim_validation = validate_claim_plan(raw_plan, packet)
    if not claim_validation["valid"]:
        writer_errors.extend(claim_validation["errors"])
        has_partial_claims = bool(iter_claims(claim_validation["plan"]))
        raw_plan = (
            repair_claim_plan(claim_validation["plan"], packet)
            if has_partial_claims
            else deterministic_claim_plan(packet)
        )
        raw_plan = canonicalize_claim_ids(raw_plan)
        claim_validation = validate_claim_plan(raw_plan, packet)
        plan_source = (
            f"{plan_source} + deterministic claim repair"
            if has_partial_claims
            else "deterministic claim plan"
        )
    if not claim_validation["valid"]:
        fallback_plan = canonicalize_claim_ids(deterministic_claim_plan(packet))
        fallback_validation = validate_claim_plan(fallback_plan, packet)
        if fallback_validation["valid"]:
            raw_plan = fallback_plan
            claim_validation = fallback_validation
            plan_source = "deterministic claim plan"
        else:
            raise ValueError(
                "A complete, evidence-grounded claim plan could not be produced: "
                + "; ".join(fallback_validation["errors"])
            )
    plan = claim_validation["plan"]

    semantic_audit_active = bool(
        provider in {"auto", "claude"}
        and packet.get("paper_evidence_review")
    )
    if semantic_audit_active:
        report("Checking the claim plan against the selected evidence...")
        semantic_plan_issues, semantic_source = semantic_evidence_audit(
            packet,
            plan,
            model=model,
        )
        if semantic_plan_issues:
            writer_errors.extend(
                "Semantic claim audit: " + issue for issue in semantic_plan_issues
            )
            report("Repairing affected arguments against the annotations and original context...")
            repair_patch, repair_source = run_claude_json(
                semantic_plan_patch_prompt(packet, plan, semantic_plan_issues),
                model=model, timeout=60, num_predict=3200,
            )
            if repair_patch and (repair_patch.get("claim_updates") or repair_patch.get("gap_updates")):
                candidate = validate_claim_plan(apply_semantic_plan_patch(plan, repair_patch), packet)
                if candidate["valid"]:
                    remaining_issues, _ = semantic_evidence_audit(packet, candidate["plan"], model=model)
                    plan = candidate["plan"]
                    semantic_plan_issues = remaining_issues
                    plan_source = f"{plan_source} + annotation-grounded repair"
                    writer_errors.extend("Semantic repair audit: " + issue for issue in remaining_issues)
            else:
                writer_errors.append(f"Targeted claim repair unavailable: {repair_source}")
            if semantic_plan_issues:
                degraded_plan = degrade_semantic_claim_plan(
                    plan,
                    semantic_plan_issues,
                    packet,
                )
                if degraded_plan is not None:
                    plan = degraded_plan
                    plan_source = f"{plan_source} + validated claim subset"
                    rejected_locations = sorted(
                        set(
                            re.findall(
                                r"\b(?:C\d{3,}|(?:RG|IG)-\d+)\b",
                                "\n".join(semantic_plan_issues),
                            )
                        )
                    )
                    writer_errors.append(
                        "Claim-level degradation: quarantined "
                        + (", ".join(rejected_locations) or "invalid claims")
                        + " and continued with the validated claims."
                    )
                else:
                    repair_patch, source = run_claude_json(
                        semantic_plan_patch_prompt(
                            packet,
                            plan,
                            semantic_plan_issues,
                        ),
                        model=model,
                        timeout=35,
                        num_predict=1800,
                    )
                    if not repair_patch:
                        raise ValueError(
                            "The claim plan remained semantically unsupported, no "
                            "sufficient validated claim subset remained, and the "
                            f"targeted repair was unavailable: {source}"
                        )
                    candidate_plan = apply_semantic_plan_patch(plan, repair_patch)
                    candidate_validation = validate_claim_plan(candidate_plan, packet)
                    if candidate_validation["valid"]:
                        plan = candidate_validation["plan"]
                        plan_source = source
                    else:
                        repair_issues = [
                            "Plan validation: " + error
                            for error in candidate_validation["errors"]
                        ]
                        writer_errors.extend(
                            f"Semantic claim patch: {error}"
                            for error in candidate_validation["errors"]
                        )
                        repaired_subset = degrade_semantic_claim_plan(
                            candidate_plan,
                            repair_issues,
                            packet,
                        )
                        if repaired_subset is not None:
                            plan = repaired_subset
                            plan_source = f"{source} + validated claim subset"
                            writer_errors.append(
                                "Claim-level degradation: the targeted repair still "
                                "contained invalid claims; continued with its validated "
                                "claim subset."
                            )
                        else:
                            raise ValueError(
                                "The claim plan remained semantically unsupported after "
                                "one targeted repair, and no sufficient validated claim "
                                "subset remained: "
                                + "; ".join(repair_issues)
                            )

    raw_prose = None
    prose_source = ""
    if provider in {"auto", "claude"}:
        report("Writing the Related Work section...")
        raw_prose, source = run_claude_json(
            prose_prompt(packet, plan),
            model=model,
            timeout=120,
            num_predict=6500,
        )
        if raw_prose:
            prose_source = source
        else:
            writer_errors.append(f"Prose writer: {source}")
    if raw_prose is None:
        raw_prose = deterministic_prose(plan)
    prose_validation = validate_prose(
        raw_prose,
        plan,
        packet,
        require_synthesis=provider in {"auto", "claude"},
    )
    if provider in {"auto", "claude"} and bool(prose_source):
        for attempt in range(1, 2):
            if prose_validation["valid"]:
                break
            attempt_errors = list(prose_validation["errors"])
            writer_errors.extend(
                f"Prose writer attempt {attempt}: {error}"
                for error in attempt_errors
            )
            corrected_prose, source = run_claude_json(
                prose_prompt(packet, plan)
                + "\nThe previous response failed the mandatory final-quality gate:\n- "
                + "\n- ".join(attempt_errors)
                + "\nRevise this invalid response directly:\n"
                + json.dumps(raw_prose, ensure_ascii=False, indent=2)
                + "\nReturn JSON only after the opening is specific, every sentence is "
                "complete, no expression is repeated, and every multi-paper theme "
                "develops a coherent argument grounded in the annotations, without mandatory "
                "paragraph counts or forced cross-paper sentences.",
                model=model,
                timeout=90,
                num_predict=6500,
            )
            if not corrected_prose:
                writer_errors.append(f"Prose writer revision {attempt}: {source}")
                break
            raw_prose = corrected_prose
            prose_source = source
            prose_validation = validate_prose(
                raw_prose,
                plan,
                packet,
                require_synthesis=True,
            )
    if semantic_audit_active and prose_validation["valid"]:
        report("Checking the completed prose against the selected evidence...")
        semantic_prose_issues, _ = semantic_evidence_audit(
            packet,
            plan,
            prose=prose_validation["prose"],
            model=model,
        )
        if semantic_prose_issues:
            writer_errors.extend(
                "Semantic prose audit: " + issue for issue in semantic_prose_issues
            )
            corrected_prose, source = run_claude_json(
                prose_prompt(packet, plan)
                + "\nThe previous draft failed an independent semantic evidence audit:\n- "
                + "\n- ".join(semantic_prose_issues)
                + "\nRevise only the affected claims. Keep the output a formal Related "
                + "Work section; never expose audit language in the prose.\nDraft:\n"
                + json.dumps(prose_validation["prose"], ensure_ascii=False, indent=2),
                model=model,
                timeout=90,
                num_predict=6500,
            )
            if corrected_prose:
                corrected_validation = validate_prose(
                    corrected_prose,
                    plan,
                    packet,
                    require_synthesis=True,
                )
                if corrected_validation["valid"]:
                    raw_prose = corrected_prose
                    prose_validation = corrected_validation
                    prose_source = source
                    writer_errors.append(
                        "Semantic prose revision applied; the corrected draft "
                        "passed deterministic citation and structure checks."
                    )
                else:
                    writer_errors.extend(
                        "Semantic prose revision validation: " + error
                        for error in corrected_validation["errors"]
                    )
            else:
                writer_errors.append(
                    "Semantic prose revision was unavailable; retained the original "
                    "LLM draft because it passed deterministic citation and structure "
                    "checks."
                )
    prose_completed = bool(prose_source) and prose_validation["valid"]
    if not prose_validation["valid"]:
        writer_errors.extend(prose_validation["errors"])
        raw_prose = deterministic_prose(plan)
        prose_validation = validate_prose(raw_prose, plan, packet)
        prose_completed = False
    if prose_completed:
        writer_source = prose_source
        if not plan_from_llm:
            writer_source += " + deterministic claim plan"
    elif provider == "deterministic":
        writer_source = "deterministic citation-ready outline"
    else:
        writer_source = "citation-ready outline (academic writer unavailable)"
    prose = prose_validation["prose"]
    audit = citation_audit(
        prose,
        plan,
        packet,
        style_profile,
        require_synthesis=prose_completed,
    )
    audit["writer_source"] = writer_source
    audit["writer_errors"] = writer_errors
    if writer_errors:
        audit["warnings"] = list(
            dict.fromkeys(
                list(audit.get("warnings", []) or [])
                + [f"Writer recovery: {error}" for error in writer_errors]
            )
        )
        if audit.get("status") == "passed":
            audit["status"] = "passed_with_warnings"
    audit["prose_completed"] = prose_completed
    audit["plan_source"] = plan_source
    audit["citation_style"] = style_profile
    audit["output_formats"] = formats
    audit["bibliography_merge"] = bibliography_merge["report"]

    claim_plan_path = companion_path(output, "claim-plan.json")
    evidence_packet_path = companion_path(output, "evidence-packet.json")
    audit_path = companion_path(output, "citation-audit.json")
    bibliography_path = companion_path(output, "references.bib")
    annotation_evidence_map_path = companion_path(
        output,
        "annotation-evidence-map.md",
    )
    output.write_text(
        render_academic_markdown(
            packet,
            plan,
            prose,
            audit,
            writer_source=writer_source,
            prose_completed=prose_completed,
            citation_style=style_profile,
        ),
        encoding="utf-8",
    )
    claim_plan_path.write_text(
        json.dumps(plan, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    evidence_packet_path.write_text(
        json.dumps(packet, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    audit_path.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    bibliography_path.write_text(
        render_bibtex(bibliography_merge["entries"]),
        encoding="utf-8",
    )
    annotation_evidence_map_path.write_text(
        annotation_evidence_map_markdown(packet, plan, prose),
        encoding="utf-8",
    )
    submission_outputs = write_submission_outputs(
        output,
        packet,
        plan,
        prose,
        style_profile,
        formats,
        citation_command=citation_command,
        merge_report=bibliography_merge["report"],
    )
    return {
        "output": output,
        "claim_plan": claim_plan_path,
        "evidence_packet": evidence_packet_path,
        "citation_audit": audit_path,
        "bibliography": bibliography_path,
        "annotation_evidence_map": annotation_evidence_map_path,
        "citation_style": style_profile,
        "output_formats": formats,
        "submission_outputs": submission_outputs,
        "bibliography_merge_report": submission_outputs.get(
            "bibliography_merge_report"
        ),
        "csl_json": submission_outputs.get("csl_json"),
        "latex": submission_outputs.get("latex"),
        "docx": submission_outputs.get("docx"),
        "writer_source": writer_source,
        "writer_errors": writer_errors,
        "prose_completed": prose_completed,
        "output_kind": (
            "academic_related_work"
            if prose_completed
            else "citation_ready_outline"
        ),
        "audit_status": audit.get("status"),
        "claim_count": len(iter_claims(plan)),
        "evidence_count": len(packet.get("evidence", [])),
        "theme_plan": list(plan.get("theme_plan", []) or []),
        "gap_plan": list(plan.get("gap_plan", []) or []),
    }
