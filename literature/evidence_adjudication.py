"""LLM-assisted annotation-to-task relation adjudication."""

from __future__ import annotations

import json
import os
import hashlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any

from core.decision_verification import reconcile_label_decision
from core.grounding_pipeline import (
    TASK_EVIDENCE_RELATIONS,
    TASK_EVIDENCE_STANCES,
    canonical_task_relation,
)
from core.local_llm import DEFAULT_ANTHROPIC_MODEL, claude_generate, parse_json_object
from core.semantic_observations import apply_explicit_precedence, semantic_observation


ALLOWED_RELATIONS = set(TASK_EVIDENCE_RELATIONS)
PAPER_EVIDENCE_RELATIONS = {
    "direct",
    "contextual",
    "relevant_but_insufficient_evidence",
    "unrelated",
}
ALLOWED_STANCES = set(TASK_EVIDENCE_STANCES)
DEFAULT_RELATION_CONFIDENCE = {
    "direct": 0.82,
    "contextual": 0.72,
    "unrelated": 0.85,
}
SEMANTIC_PROMOTION_THRESHOLDS = {
    "direct": 0.84,
    "contextual": 0.76,
}
MAX_ADJUDICATION_CANDIDATES = 32
ADJUDICATION_BATCH_SIZE = 8
DEFAULT_MODEL = os.environ.get(
    "EVIDENCE_ADJUDICATOR_MODEL",
    os.environ.get(
        "ACADEMIC_WRITER_MODEL",
        os.environ.get("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL),
    ),
)
PAPER_ADJUDICATION_CACHE_VERSION = "paper-evidence-v1"


def now() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def compact(value: Any, limit: int = 1400) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def concise_paper_reason(value: Any, relation: str) -> str:
    """Return a short, complete TUI explanation without ellipsis truncation."""
    text = " ".join(str(value or "").split()).strip()
    words = text.split()
    if text and len(words) <= 28 and len(text) <= 220 and not text.endswith(("...", "…")):
        return text if text.endswith((".", "!", "?")) else text + "."
    fallbacks = {
        "direct": (
            "Quoted page-level evidence directly supports a substantive claim "
            "in the requested Related Work."
        ),
        "contextual": (
            "Quoted evidence provides useful background or comparison without "
            "directly establishing the central claim."
        ),
        "relevant_but_insufficient_evidence": (
            "The paper is relevant, but its saved annotation is too limited "
            "to support a substantive claim."
        ),
        "unrelated": (
            "The saved annotations do not materially address the requested "
            "themes or proposed gap."
        ),
    }
    return fallbacks.get(relation, fallbacks["unrelated"])


def stable_annotation_id(annotation: dict[str, Any]) -> str:
    stable_key = (
        annotation.get("zotero_annotation_key")
        or annotation.get("annotation_id")
        or annotation.get("id")
    )
    if stable_key:
        return str(stable_key)
    identity_key = (
        annotation.get("zotero_annotation_key")
        or annotation.get("zotero_annotation_item_id")
        or annotation.get("annotation_id")
    )
    if identity_key:
        identity = f"key:{identity_key}"
    elif annotation.get("bounds"):
        identity = json.dumps(
            {
                "source_path": annotation.get("source_path"),
                "page": annotation.get("page"),
                "type": annotation.get("type"),
                "bounds": annotation.get("bounds"),
            },
            sort_keys=True,
        )
    else:
        identity = json.dumps(
            {
                "page": annotation.get("page"),
                "type": annotation.get("type"),
                "text": " ".join(str(annotation.get("text", "")).split()),
            },
            sort_keys=True,
        )
    return f"A-{hashlib.sha1(identity.encode('utf-8')).hexdigest()[:12]}"


def annotation_text_map(review: dict[str, Any]) -> dict[str, dict[str, Any]]:
    records = {}
    for paper in review.get("papers", []) or []:
        if not isinstance(paper, dict):
            continue
        for annotation in paper.get("annotations", []) or []:
            if not isinstance(annotation, dict):
                continue
            annotation_id = stable_annotation_id(annotation)
            if not annotation_id:
                continue
            records[annotation_id] = {
                "paper_id": str(paper.get("id") or ""),
                "paper_title": str(paper.get("title") or ""),
                "page": annotation.get("page")
                or annotation.get("page_index")
                or annotation.get("pageLabel"),
                "text": compact(
                    annotation.get("quoted_text")
                    or annotation.get("text")
                    or annotation.get("highlighted_text"),
                ),
                "comment": compact(
                    annotation.get("user_comment") or annotation.get("comment"),
                    500,
                ),
                "annotation_type": str(
                    annotation.get("annotation_type")
                    or annotation.get("type")
                    or "annotation"
                ),
                "color": str(annotation.get("color") or ""),
                "color_semantics": annotation.get("color_semantics") or {},
            }
    return records


def paper_adjudication_payload(
    review: dict[str, Any],
    selection: dict[str, Any],
) -> dict[str, Any]:
    """Build the whole-paper view used for final citation-range adjudication."""
    citation_ids = list(
        dict.fromkeys(
            str(value)
            for value in (
                selection.get("citation_range_paper_ids")
                or selection.get("included_paper_ids")
                or selection.get("selected_paper_ids")
                or []
            )
            if str(value)
        )
    )
    papers = []
    for paper in review.get("papers", []) or []:
        if not isinstance(paper, dict):
            continue
        paper_id = str(paper.get("id") or "")
        if paper_id not in citation_ids:
            continue
        annotations = []
        for annotation in paper.get("annotations", []) or []:
            if not isinstance(annotation, dict):
                continue
            annotations.append(
                {
                    "annotation_id": stable_annotation_id(annotation),
                    "page": annotation.get("page")
                    or annotation.get("page_index")
                    or annotation.get("pageLabel"),
                    "quoted_text": compact(
                        annotation.get("quoted_text")
                        or annotation.get("text")
                        or annotation.get("highlighted_text"),
                        1800,
                    ),
                    "researcher_comment": compact(
                        annotation.get("user_comment") or annotation.get("comment"),
                        700,
                    ),
                }
            )
        papers.append(
            {
                "paper_id": paper_id,
                "title": compact(paper.get("title"), 600),
                "abstract": compact(
                    paper.get("abstract")
                    or paper.get("abstract_note")
                    or paper.get("summary"),
                    2400,
                ),
                "user_citation_judgment": str(paper.get("status") or ""),
                "annotations": annotations,
            }
        )
    return {
        "original_request": str(review.get("prompt") or selection.get("request") or ""),
        "task_framing": {
            "literature_scope": review.get("literature_scope") or [],
            "desired_output": "Related Work section",
            "requested_themes": review.get("requested_synthesis_themes") or [],
            "proposed_gaps": review.get("research_gap_targets") or [],
            "current_contribution": review.get("current_contribution") or {},
        },
        "papers": papers,
    }


def paper_adjudication_prompt(payload: dict[str, Any]) -> str:
    return f"""Act as the Paper Evidence Adjudicator for a formal Related Work section.

Review each paper's title, abstract, page-level highlights, researcher comments, and
the complete task framing. Return JSON only:
{{
  "papers": [
    {{
      "paper_id": "P001",
      "relation": "direct|contextual|relevant_but_insufficient_evidence|unrelated",
      "reason": "one complete evidence-based sentence of at most 28 words",
      "supporting_annotation_ids": ["annotation ID"],
      "counterevidence_ids": ["annotation ID"],
      "confidence": 0.0
    }}
  ],
  "gap_verdicts": [
    {{
      "target_id": "RG-001",
      "status": "supported|partial|unresolved|challenged",
      "supporting_annotation_ids": ["annotation ID"],
      "counterevidence_ids": ["annotation ID"],
      "reason": "brief internal evidence judgment"
    }}
  ]
}}

Definitions:
- direct: quoted page-level evidence can support a substantive claim central to the task.
- contextual: quoted evidence supports background, comparison, taxonomy, method, or a
  bounded adjacent point useful to the Related Work argument.
- relevant_but_insufficient_evidence: the paper is relevant from its metadata or user
  judgment, but the saved annotations are fragments, title-only, or otherwise too weak
  to support a substantive claim. Keep it in the user's citation range, but do not use it
  as claim evidence.
- unrelated: neither the paper nor its annotations materially relate to the task.

Rules:
- User selection establishes citation intent, not evidentiary strength. Never silently
  remove a user-selected paper; classify it and explain the result.
- A researcher comment may interpret a quotation but cannot replace quoted paper text.
- Check for counterevidence, including work that may already provide part of a capability
  described by a proposed gap.
- proposed_gaps are hypotheses supplied by the researcher. They are not established facts.
- Mark a gap supported only when direct quoted evidence establishes the asserted boundary
  at the stated scope. Mark partial for narrower support, unresolved for insufficient
  support, and challenged when counterevidence materially conflicts with it.
- Absence of a feature from an annotation is not evidence that the paper, system, or field
  lacks that feature. Do not generalize one system's limitation to an entire field.
- Do not use outside knowledge.
- Keep each paper reason to at most 28 words. Do not include annotation IDs in the
  reason; the structured annotation-ID fields already preserve that provenance.
- Return one paper decision for every supplied paper and one verdict for every proposed gap.

Task and evidence:
{json.dumps(payload, ensure_ascii=False, indent=2)}
"""


def paper_adjudication_cache_key(
    payload: dict[str, Any],
    model: str,
) -> str:
    canonical = json.dumps(
        {
            "version": PAPER_ADJUDICATION_CACHE_VERSION,
            "model": model,
            "payload": payload,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def adjudicate_papers(
    review: dict[str, Any],
    selection: dict[str, Any],
    *,
    provider: str = "auto",
    model: str | None = None,
    timeout: int = 90,
) -> dict[str, Any]:
    """Use one whole-task LLM pass to classify papers and proposed gaps."""
    payload = paper_adjudication_payload(review, selection)
    papers = payload.get("papers", []) or []
    result = {
        "status": "not_needed" if not papers else "unavailable",
        "papers": [],
        "gap_verdicts": [],
        "source": "",
        "error": "",
    }
    if provider == "deterministic":
        result["status"] = "deterministic_only"
        return result
    if not papers:
        return result
    resolved_model = model or DEFAULT_MODEL
    cache_key = paper_adjudication_cache_key(payload, resolved_model)
    cache = review.setdefault("paper_evidence_adjudication_cache", {})
    cached = cache.get(cache_key)
    if isinstance(cached, dict) and cached.get("status") == "completed":
        reused = json.loads(json.dumps(cached))
        reused["source"] = "cached paper evidence adjudication"
        reused["cache_hit"] = True
        return reused
    text, source = claude_generate(
        paper_adjudication_prompt(payload),
        model=resolved_model,
        timeout=timeout,
        json_mode=True,
        temperature=0.0,
        num_predict=max(1800, min(5000, len(papers) * 450)),
    )
    result["source"] = source
    if not text:
        result["error"] = source
        return result
    parsed = parse_json_object(text)
    if not parsed:
        result["error"] = f"{source} returned non-JSON paper adjudication"
        return result
    allowed_papers = {str(item.get("paper_id") or "") for item in papers}
    allowed_annotations = {
        str(annotation.get("annotation_id") or "")
        for paper in papers
        for annotation in paper.get("annotations", []) or []
    }
    decisions = []
    for item in parsed.get("papers", []) or []:
        if not isinstance(item, dict):
            continue
        paper_id = str(item.get("paper_id") or "")
        relation = str(item.get("relation") or "").lower()
        if paper_id not in allowed_papers or relation not in PAPER_EVIDENCE_RELATIONS:
            continue
        try:
            confidence = max(0.0, min(1.0, float(item.get("confidence") or 0.0)))
        except (TypeError, ValueError):
            confidence = 0.0
        decisions.append(
            {
                "paper_id": paper_id,
                "relation": relation,
                "reason": concise_paper_reason(item.get("reason"), relation),
                "supporting_annotation_ids": [
                    str(value)
                    for value in item.get("supporting_annotation_ids", []) or []
                    if str(value) in allowed_annotations
                ],
                "counterevidence_ids": [
                    str(value)
                    for value in item.get("counterevidence_ids", []) or []
                    if str(value) in allowed_annotations
                ],
                "confidence": round(confidence, 3),
                "source": "llm",
            }
        )
    target_ids = {
        str(item.get("target_id") or "")
        for item in payload.get("task_framing", {}).get("proposed_gaps", []) or []
        if isinstance(item, dict)
    }
    gap_verdicts = []
    for item in parsed.get("gap_verdicts", []) or []:
        if not isinstance(item, dict):
            continue
        target_id = str(item.get("target_id") or "")
        status = str(item.get("status") or "").lower()
        if target_id not in target_ids or status not in {
            "supported", "partial", "unresolved", "challenged"
        }:
            continue
        gap_verdicts.append(
            {
                "target_id": target_id,
                "status": status,
                "supporting_annotation_ids": [
                    str(value)
                    for value in item.get("supporting_annotation_ids", []) or []
                    if str(value) in allowed_annotations
                ],
                "counterevidence_ids": [
                    str(value)
                    for value in item.get("counterevidence_ids", []) or []
                    if str(value) in allowed_annotations
                ],
                "reason": compact(item.get("reason"), 700),
                "source": "llm",
            }
        )
    if len(decisions) != len(papers):
        result["error"] = f"{source} did not classify every paper"
        return result
    result.update(
        {
            "status": "completed",
            "papers": decisions,
            "gap_verdicts": gap_verdicts,
        }
    )
    cache[cache_key] = {**result, "cached_at": now(), "cache_hit": False}
    while len(cache) > 8:
        cache.pop(next(iter(cache)))
    return result


def candidate_items(
    review: dict[str, Any],
    selection: dict[str, Any],
) -> list[dict[str, Any]]:
    annotations = annotation_text_map(review)
    papers = {
        str(paper.get("id") or ""): paper
        for paper in review.get("papers", []) or []
        if isinstance(paper, dict)
    }
    explicitly_included = set(selection.get("included_paper_ids", []) or [])
    explicitly_excluded = set(selection.get("excluded_paper_ids", []) or [])
    selected = set(selection.get("selected_paper_ids", []) or [])
    session_eligible = set(selection.get("eligible_session_paper_ids", []) or [])
    paper_priors = selection.get("paper_relevance_priors", {}) or {}
    items = []
    for diagnostic in selection.get("annotation_evidence_diagnostics", []) or []:
        if not isinstance(diagnostic, dict) or not (
            diagnostic.get("meaningful")
            or diagnostic.get("needs_llm_quality_review")
        ):
            continue
        paper_id = str(diagnostic.get("paper_id") or "")
        paper = papers.get(paper_id, {})
        paper_status = str(paper.get("status") or "unjudged")
        if paper_id in explicitly_excluded:
            continue
        if session_eligible and paper_id not in session_eligible:
            continue
        if explicitly_included:
            eligible = paper_id in explicitly_included
            eligibility = "explicit_include"
        else:
            eligible = paper_status == "cite" or paper_id in selected
            eligibility = "cite_judgment" if paper_status == "cite" else "selected"
        if not eligible:
            continue
        annotation_id = str(diagnostic.get("annotation_id") or "")
        source = annotations.get(annotation_id, {})
        page = source.get("page") or diagnostic.get("page")
        annotation_text = source.get("text") or ""
        if not page or not annotation_text:
            continue
        for relation in diagnostic.get("facet_relations", []) or []:
            if not isinstance(relation, dict):
                continue
            if relation.get("adjudication_source") in {
                "user_override",
                "hybrid_verification",
            }:
                # A validated relation is reusable until its annotation/facet
                # changes; rebuilding a synthesis plan must not call the LLM
                # again for the same evidence.
                continue
            confidence = float(relation.get("confidence") or 0)
            raw_relation = str(relation.get("relation") or "unrelated")
            relation_name = canonical_task_relation(raw_relation)
            deterministic_stance = str(
                relation.get("stance")
                or ("contradicts" if raw_relation == "contradictory" else "neutral")
            )
            if (
                not diagnostic.get("needs_llm_quality_review")
                and relation_name in {"direct", "unrelated"}
                and confidence >= 0.85
            ):
                # Clear direct evidence needs no model call. Apparently unrelated
                # evidence is intentionally reviewed because lexical/embedding
                # rules are most likely to miss useful semantic paraphrases here.
                if relation_name == "direct":
                    continue
            prior = paper_priors.get(paper_id, {}) or {}
            items.append(
                {
                    "annotation_id": annotation_id,
                    "paper_id": paper_id,
                    "paper_title": source.get("paper_title") or "",
                    "paper_status": paper_status,
                    "page": page,
                    "facet": str(relation.get("facet") or ""),
                    "annotation_text": annotation_text,
                    "user_comment": source.get("comment") or "",
                    "annotation_type": source.get("annotation_type") or "annotation",
                    "annotation_color": source.get("color") or "",
                    "color_semantics": source.get("color_semantics") or {},
                    "heuristic_relation": relation_name,
                    "deterministic_stance": deterministic_stance,
                    "heuristic_confidence": confidence,
                    "eligibility": eligibility,
                    "paper_prior": {
                        "matched": bool(prior.get("matched")),
                        "basis": list(prior.get("basis", []) or [])[:4],
                    },
                    "meaningful": bool(diagnostic.get("meaningful")),
                    "deterministic_meaningful": bool(
                        diagnostic.get("deterministic_meaningful")
                    ),
                    "needs_llm_quality_review": bool(
                        diagnostic.get("needs_llm_quality_review")
                    ),
                    "quality_confidence": float(
                        diagnostic.get("quality_confidence") or 0.0
                    ),
                    "page_level": bool(diagnostic.get("page_level", True)),
                }
            )
    priority = {
        "unrelated": 0,
        "contextual": 1,
        "direct": 2,
    }
    items.sort(
        key=lambda item: (
            priority.get(str(item.get("heuristic_relation") or ""), 5),
            -float(item.get("heuristic_confidence") or 0),
        )
    )
    return items[:MAX_ADJUDICATION_CANDIDATES]


def adjudication_prompt(
    scope: str,
    items: list[dict[str, Any]],
) -> str:
    return f"""You are checking whether saved paper annotations support a literature-synthesis task.

Task scope: {scope}

For each item, classify the annotation's relation to its specified facet.
Return JSON only:
{{
  "decisions": [
    {{
      "annotation_id": "A001",
      "facet": "interaction history",
      "relation": "direct|contextual|unrelated",
      "stance": "neutral|supports|contradicts",
      "confidence": 0.0,
      "meaningful_for_evidence": true,
      "quality_confidence": 0.0,
      "supported_claim": "the narrow claim this annotation can support",
      "comparison_quote": "exact passage naming the compared conditions, or empty",
      "boundary_quote": "exact passage limiting the finding, or empty",
      "rationale": "short evidence-based explanation"
    }}
  ]
}}

Definitions:
- direct: the annotation itself supports a claim about the facet.
- contextual: related background, but it does not directly support a facet claim.
- unrelated: no meaningful relation to the facet.
- stance is separate from relation. Use contradicts only when the passage takes
  a position against a task-relevant proposition; otherwise use supports or neutral.

Rules:
- Judge the annotation text, not only the paper title or discovery query.
- Evaluate meaningful_for_evidence from the quoted paper text. A user comment may
  explain a highlight, but it cannot substitute for quoted source evidence.
- Treat color_semantics as an explicit user convention that may clarify evidence
  purpose or priority; it cannot replace the quoted paper text.
- Mark meaningful_for_evidence false for fragments that cannot support any bounded
  paper claim. Use quality_confidence to express certainty in that judgment.
- Treat semantic paraphrases as support when the annotation entails a narrow claim
  about the facet even if it does not repeat the task keywords.
- Contextual evidence may be useful for framing, comparison, mechanisms, or methods
  without making a direct claim about the facet.
- The paper title, cite judgment, and paper prior establish eligibility only; they
  cannot replace support in the annotation text.
- Do not add outside knowledge.
- Use cautious claims for contextual evidence.
- supported_claim must be entailed by the annotation text. Leave it empty for
  unrelated evidence.
- For a comparison, keep the actual conditions, outcome, direction and strength
  together in supported_claim. Preserve uncertainty; failure to detect a difference
  does not establish equivalence. Do not supply a missing comparator or result.
- Copy comparison_quote and boundary_quote as short contiguous spans from
  annotation_text, preserving negation and qualifiers. Leave a field empty if the
  passage does not state it or the facet is unrelated.
- Return one decision for every input item.

Items:
{json.dumps(items, ensure_ascii=False, indent=2)}
"""


def annotation_text_digest(text: str) -> str:
    # The adjudicator sees the same bounded text as annotation_text_map.
    return hashlib.sha256(compact(text).encode("utf-8")).hexdigest()


def normalize_decisions(
    parsed: dict[str, Any],
    candidates: list[dict[str, Any]],
    *,
    source: str,
) -> list[dict[str, Any]]:
    candidates_by_key = {
        (str(item["annotation_id"]), str(item["facet"])): item
        for item in candidates
    }
    decisions = []
    for item in parsed.get("decisions", []) or []:
        if not isinstance(item, dict):
            continue
        identity = (
            str(item.get("annotation_id") or ""),
            str(item.get("facet") or ""),
        )
        relation = str(item.get("relation") or "").lower()
        stance = str(item.get("stance") or "neutral").lower()
        if identity not in candidates_by_key or relation not in ALLOWED_RELATIONS:
            continue
        if stance not in ALLOWED_STANCES:
            stance = "neutral"
        raw_confidence = item.get("confidence")
        try:
            confidence = (
                DEFAULT_RELATION_CONFIDENCE[relation]
                if raw_confidence in {None, ""}
                else max(0.0, min(1.0, float(raw_confidence)))
            )
        except (TypeError, ValueError):
            confidence = DEFAULT_RELATION_CONFIDENCE[relation]
        raw_quality_confidence = item.get("quality_confidence")
        try:
            quality_confidence = (
                0.5
                if raw_quality_confidence in {None, ""}
                else max(0.0, min(1.0, float(raw_quality_confidence)))
            )
        except (TypeError, ValueError):
            quality_confidence = 0.5
        meaningful_for_evidence = item.get("meaningful_for_evidence")
        if not isinstance(meaningful_for_evidence, bool):
            meaningful_for_evidence = None
        candidate = candidates_by_key[identity]
        source_text = " ".join(str(candidate.get("annotation_text") or "").split())
        supported_claim = item.get("supported_claim")
        if relation == "unrelated" or not isinstance(supported_claim, str):
            supported_claim = ""
        quotes = {}
        for field in ("comparison_quote", "boundary_quote"):
            value = item.get(field)
            if relation != "unrelated" and isinstance(value, str):
                quote = " ".join(value.split())
                if quote and quote in source_text:
                    quotes[field] = quote
        decisions.append(
            {
                "annotation_id": identity[0],
                "facet": identity[1],
                "relation": relation,
                "stance": stance,
                "confidence": round(confidence, 2),
                "meaningful_for_evidence": meaningful_for_evidence,
                "quality_confidence": round(quality_confidence, 2),
                **({"annotation_text_digest": annotation_text_digest(source_text)} if source_text else {}),
                **({"paper_id": candidate["paper_id"]} if candidate.get("paper_id") else {}),
                **quotes,
                # Clipping a claim can remove its final qualifier or reverse its meaning.
                "supported_claim": " ".join(supported_claim.split()),
                "rationale": compact(item.get("rationale"), 500),
                "source": "llm",
                "model_source": source,
                "created_at": now(),
            }
        )
    return decisions


def adjudicate_selection(
    review: dict[str, Any],
    selection: dict[str, Any],
    *,
    provider: str = "auto",
    model: str | None = None,
    timeout: int = 75,
) -> dict[str, Any]:
    candidates = candidate_items(review, selection)
    result = {
        "status": "not_needed" if not candidates else "unavailable",
        "candidate_count": len(candidates),
        "decisions": [],
        "uncertain": [],
        "source": "",
        "error": "",
    }
    if provider == "deterministic":
        result["status"] = "deterministic_only"
        return result
    if not candidates:
        return result
    batches = [
        candidates[offset : offset + ADJUDICATION_BATCH_SIZE]
        for offset in range(0, len(candidates), ADJUDICATION_BATCH_SIZE)
    ]

    def run_batch(batch: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str, str]:
        text, source = claude_generate(
            adjudication_prompt(str(selection.get("scope") or ""), batch),
            model=model or DEFAULT_MODEL,
            timeout=timeout,
            json_mode=True,
            temperature=0.0,
            num_predict=max(1200, min(2800, len(batch) * 300)),
        )
        if not text:
            return [], source, source
        parsed = parse_json_object(text)
        if not parsed:
            return [], source, f"{source} returned non-JSON adjudication"
        normalized = normalize_decisions(parsed, batch, source=source)
        if not normalized:
            return (
                [],
                source,
                f"{source} returned no valid adjudication decisions",
            )
        return normalized, source, ""

    llm_decisions: list[dict[str, Any]] = []
    batch_errors: list[str] = []
    sources: list[str] = []
    with ThreadPoolExecutor(max_workers=min(4, len(batches))) as executor:
        for normalized, source, error in executor.map(run_batch, batches):
            if source and source not in sources:
                sources.append(source)
            if error:
                batch_errors.append(error)
            llm_decisions.extend(normalized)
    if not llm_decisions:
        result["error"] = "; ".join(dict.fromkeys(batch_errors))
        return result
    source = ", ".join(sources) or "LLM"
    candidate_map = {
        (str(item.get("annotation_id") or ""), str(item.get("facet") or "")): item
        for item in candidates
    }
    decisions = []
    for llm_decision in llm_decisions:
        identity = (
            str(llm_decision.get("annotation_id") or ""),
            str(llm_decision.get("facet") or ""),
        )
        candidate = candidate_map.get(identity, {})
        verification = reconcile_label_decision(
            deterministic_label=str(
                candidate.get("heuristic_relation") or "unrelated"
            ),
            deterministic_confidence=float(
                candidate.get("heuristic_confidence") or 0.0
            ),
            llm_label=str(llm_decision.get("relation") or ""),
            llm_confidence=float(llm_decision.get("confidence") or 0.0),
            allowed_labels=ALLOWED_RELATIONS,
        )
        deterministic_relation = str(
            candidate.get("heuristic_relation") or "unrelated"
        )
        llm_relation = str(llm_decision.get("relation") or "")
        llm_confidence = float(llm_decision.get("confidence") or 0.0)
        deterministic_meaningful = bool(candidate.get("meaningful"))
        llm_quality = llm_decision.get("meaningful_for_evidence")
        llm_quality_confidence = float(
            llm_decision.get("quality_confidence") or 0.0
        )
        quality_override = bool(
            candidate.get("needs_llm_quality_review")
            and isinstance(llm_quality, bool)
            and llm_quality_confidence >= 0.75
        )
        final_meaningful = bool(llm_quality) if quality_override else deterministic_meaningful
        promotion_threshold = SEMANTIC_PROMOTION_THRESHOLDS.get(llm_relation)
        semantic_promotion = bool(
            verification.get("resolution") != "llm_assisted_ambiguous_override"
            and deterministic_relation in {
                "unrelated",
                "contextual",
            }
            and llm_relation in {"direct", "contextual"}
            and llm_relation != deterministic_relation
            and promotion_threshold is not None
            and llm_confidence >= promotion_threshold
            and str(llm_decision.get("supported_claim") or "").strip()
            and final_meaningful
            and candidate.get("page_level")
            and candidate.get("eligibility")
        )
        if semantic_promotion:
            verification = {
                **verification,
                "final_label": llm_relation,
                "final_confidence": round(min(0.9, llm_confidence), 3),
                "resolution": "llm_assisted_grounded_semantic_promotion",
                "needs_user_confirmation": False,
            }
        deterministic_stance = str(
            candidate.get("deterministic_stance") or "neutral"
        )
        llm_stance = str(llm_decision.get("stance") or "neutral")
        final_stance = (
            "contradicts"
            if llm_stance == "contradicts" and llm_confidence >= 0.86
            else deterministic_stance
        )
        decisions.append(
            {
                **llm_decision,
                "relation": verification["final_label"],
                "stance": final_stance,
                "confidence": verification["final_confidence"],
                "source": "hybrid_verification",
                "model_source": source,
                "deterministic_decision": verification["deterministic"],
                "llm_verification": {
                    **verification["llm"],
                    "suggested_claim": llm_decision.get("supported_claim", ""),
                    "rationale": llm_decision.get("rationale", ""),
                },
                "agreement": verification["agreement"],
                "agreement_score": verification["agreement_score"],
                "resolution": verification["resolution"],
                "needs_user_confirmation": verification[
                    "needs_user_confirmation"
                ],
                "meaningful_for_evidence": final_meaningful,
                "quality_confidence": (
                    round(llm_quality_confidence, 2)
                    if quality_override
                    else float(candidate.get("quality_confidence") or 0.0)
                ),
                "quality_resolution": (
                    "llm_assisted_borderline_override"
                    if quality_override
                    else "deterministic_retained"
                ),
            }
        )
    result.update(
        {
            "status": "partial" if batch_errors else "completed",
            "decisions": decisions,
            "uncertain": [
                decision
                for decision in decisions
                if 0.35 < decision["confidence"] < 0.8
                or decision.get("needs_user_confirmation")
            ],
            "source": source,
            "error": "; ".join(dict.fromkeys(batch_errors)),
            "agreement_count": sum(
                bool(decision.get("agreement")) for decision in decisions
            ),
            "disagreement_count": sum(
                not bool(decision.get("agreement")) for decision in decisions
            ),
            "agreement_rate": round(
                sum(bool(decision.get("agreement")) for decision in decisions)
                / len(decisions),
                3,
            ),
            "policy": (
                "Deterministic provenance, paper-range, and user-judgment gates are "
                "primary. The LLM may verify meaningfulness only for borderline "
                "page-level source passages, and may revise semantic relevance only "
                "with an entailed claim and relation-specific confidence threshold."
            ),
        }
    )
    return result


def reconcile_paper_annotation_decisions(
    review: dict[str, Any],
    selection: dict[str, Any],
    result: dict[str, Any],
    paper_result: dict[str, Any],
) -> dict[str, Any]:
    """Reconcile lexical rejection with two agreeing, source-linked judgments.

    Whole-paper relevance alone cannot promote an annotation. Both model passes
    must identify the same usable quotation, and the annotation pass must state
    a bounded supported claim. Corroboration grants contextual use only.
    """
    if paper_result.get("status") != "completed":
        return result
    candidates = {
        (item["annotation_id"], item["facet"]): item
        for item in candidate_items(review, selection)
    }
    papers = {
        str(item.get("paper_id") or ""): item
        for item in paper_result.get("papers", []) or []
    }
    decisions = []
    reconciled = set()
    for original in result.get("decisions", []) or []:
        decision = dict(original)
        identity = (str(decision.get("annotation_id") or ""), str(decision.get("facet") or ""))
        candidate = candidates.get(identity, {})
        paper = papers.get(str(candidate.get("paper_id") or ""), {})
        model = decision.get("llm_verification") or {}
        override = relation_decision(review, *identity) or {}
        if (
            decision.get("relation") == "unrelated"
            and override.get("source") != "user_override"
            and candidate.get("meaningful")
            and candidate.get("page_level")
            and candidate.get("eligibility")
            and decision.get("meaningful_for_evidence") is True
            and model.get("label") in {"direct", "contextual"}
            and float(model.get("confidence") or 0) >= 0.7
            and str(decision.get("supported_claim") or "").strip()
            and paper.get("relation") in {"direct", "contextual"}
            and float(paper.get("confidence") or 0) >= 0.8
            and identity[0] in (paper.get("supporting_annotation_ids") or [])
            and identity[0] not in (paper.get("counterevidence_ids") or [])
        ):
            decision.update(
                relation="contextual",
                confidence=min(float(model["confidence"]), float(paper["confidence"])),
                resolution="paper_annotation_corroborated_contextual",
                needs_user_confirmation=False,
                paper_corroboration={
                    "paper_id": candidate["paper_id"],
                    "relation": paper["relation"],
                    "reason": paper.get("reason", ""),
                    "supporting_annotation_id": identity[0],
                },
            )
            reconciled.add(identity)
        decisions.append(decision)
    if not reconciled:
        return result
    return {
        **result,
        "decisions": decisions,
        "uncertain": [
            item for item in result.get("uncertain", []) or []
            if (str(item.get("annotation_id") or ""), str(item.get("facet") or "")) not in reconciled
        ],
        "corroborated_annotation_count": len(reconciled),
    }


def persist_adjudication(
    review: dict[str, Any],
    selection: dict[str, Any],
    result: dict[str, Any],
) -> None:
    if not result.get("decisions"):
        return
    review.setdefault("evidence_adjudications", []).append(
        {
            "selection_id": selection.get("id"),
            "scope": selection.get("scope"),
            "source": result.get("source"),
            "created_at": now(),
            "decisions": result["decisions"],
        }
    )
    review["evidence_adjudications"] = review["evidence_adjudications"][-40:]
    quality_by_annotation: dict[str, dict[str, Any]] = {}
    for decision in result.get("decisions", []) or []:
        annotation_id = str(decision.get("annotation_id") or "")
        if not annotation_id or decision.get("meaningful_for_evidence") is None:
            continue
        existing = quality_by_annotation.get(annotation_id)
        if existing and float(existing.get("confidence") or 0) >= float(
            decision.get("quality_confidence") or 0
        ):
            continue
        quality_by_annotation[annotation_id] = {
            "meaningful_for_evidence": bool(
                decision.get("meaningful_for_evidence")
            ),
            "confidence": float(decision.get("quality_confidence") or 0.0),
            "resolution": str(decision.get("quality_resolution") or ""),
            "model_source": str(decision.get("model_source") or result.get("source") or ""),
            "created_at": now(),
        }
    if quality_by_annotation:
        for paper in review.get("papers", []) or []:
            for annotation in paper.get("annotations", []) or []:
                annotation_id = stable_annotation_id(annotation)
                if annotation_id in quality_by_annotation:
                    annotation["quality_verification"] = quality_by_annotation[
                        annotation_id
                    ]


def set_user_override(
    review: dict[str, Any],
    *,
    annotation_id: str,
    facet: str,
    relation: str,
    reason: str = "",
    persistence: str = "session",
) -> dict[str, Any]:
    if relation not in ALLOWED_RELATIONS:
        raise ValueError("invalid evidence relation override")
    record = {
        "annotation_id": annotation_id,
        "facet": facet,
        "relation": relation,
        "confidence": 1.0,
        "source": "user_override",
        "reason": compact(reason, 500),
        "persistence": persistence if persistence in {"task", "session"} else "session",
        "review_id": str(review.get("review_id") or ""),
        "created_at": now(),
    }
    overrides = review.setdefault("evidence_relation_overrides", [])
    overrides[:] = [
        item
        for item in overrides
        if not (
            str(item.get("annotation_id") or "") == annotation_id
            and str(item.get("facet") or "") == facet
        )
    ]
    overrides.append(record)
    correction = {
        "correction_id": f"LGC-{len(review.get('grounding_corrections', [])) + 1:04d}",
        "target_type": "annotation_facet_relation",
        "target_id": annotation_id,
        "facet": facet,
        "corrected_interpretation": relation,
        "scope": record["persistence"],
        "user_reason": record["reason"],
        "review_id": record["review_id"],
        "created_at": record["created_at"],
    }
    review.setdefault("grounding_corrections", []).append(correction)
    explicit_observation = semantic_observation(
        correction["correction_id"],
        "explicit",
        f"User classified annotation {annotation_id} as {relation} for {facet}.",
        entity_refs=[annotation_id],
        source_basis="user_correction",
        confidence=1.0,
        created_at=record["created_at"],
        observation_type="grounding_correction",
        semantic_role="grounding_correction",
        target_annotation_id=annotation_id,
        facet=facet,
        relation=relation,
        correction=correction,
    )
    observations = [
        observation
        for observation in review.get("semantic_observations", []) or []
        if isinstance(observation, dict)
        and observation.get("observation_id") != explicit_observation["observation_id"]
    ]
    review["semantic_observations"] = apply_explicit_precedence(
        [*observations, explicit_observation]
    )
    return record


def relation_decision(
    review: dict[str, Any],
    annotation_id: str,
    facet: str,
    *,
    annotation_text: str | None = None,
    paper_id: str = "",
) -> dict[str, Any] | None:
    def canonical_record(item: dict[str, Any]) -> dict[str, Any]:
        record = dict(item)
        raw_relation = str(record.get("relation") or "unrelated")
        record["relation"] = canonical_task_relation(raw_relation)
        record["stance"] = str(
            record.get("stance")
            or ("contradicts" if raw_relation == "contradictory" else "neutral")
        )
        return record

    for item in reversed(review.get("evidence_relation_overrides", []) or []):
        if (
            str(item.get("annotation_id") or "") == annotation_id
            and str(item.get("facet") or "") == facet
        ):
            return canonical_record(item)
    for adjudication in reversed(review.get("evidence_adjudications", []) or []):
        if str(adjudication.get("scope") or "") == "":
            continue
        for item in adjudication.get("decisions", []) or []:
            if (
                str(item.get("annotation_id") or "") == annotation_id
                and str(item.get("facet") or "") == facet
                and (not paper_id or not item.get("paper_id") or item["paper_id"] == paper_id)
                and (
                    annotation_text is None or not item.get("annotation_text_digest")
                    or item["annotation_text_digest"] == annotation_text_digest(annotation_text)
                )
                and float(item.get("confidence") or 0) >= 0.65
            ):
                return canonical_record(item)
    return None
