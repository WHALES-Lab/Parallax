"""Minimal literature-review workflow support for the chat CLI.

This v1 keeps the researcher in charge. The CLI initializes review state,
suggests first-round searches, opens an observed browser session, and stores
the resulting read-back as literature-review context.
"""

from __future__ import annotations

import json
import math
import re
import csv
import hashlib
import copy
import threading
import time
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, quote_plus, urlencode, unquote, urlparse
from uuid import uuid4

from core.interaction_events import append_interaction_event, canonical_interaction_event
from core.episode_segmentation import link_observations_to_episodes, segment_contextual_events
from literature.evidence_adjudication import relation_decision
from core.common_ground import update_common_ground
from literature.literature_request import clean_literature_scope
from core.grounding_pipeline import (
    canonical_task_relation,
    record_grounding_pipeline,
    task_evidence_relation,
)
from literature.pdf_bridge import (
    diff_saved_pdf_snapshots,
    extract_saved_pdf_annotations,
    snapshot_saved_pdf_annotations,
)
from core.task_semantics import (
    STOPWORDS as SEMANTIC_STOPWORDS,
    build_task_frame,
    classify_semantic_relation,
    evolve_task_state,
    extract_concepts,
    query_portfolio_summary,
    rank_query_portfolio,
    route_external_app_need,
    semantic_alias_present,
    semantic_similarity,
)
from core.session_logs import sync_literature_session_log
from core.semantic_observations import (
    apply_explicit_precedence,
    record_explicit_user_statement,
    semantic_observation,
)
from core.sufficiency import sufficiency_report


LIT_REVIEW_DIR = Path(".project_cli") / "interactions" / "literature_review"
LIT_REVIEW_STATE = LIT_REVIEW_DIR / "review-state.json"
LIT_REVIEW_EVENTS = LIT_REVIEW_DIR / "events.jsonl"
LIT_REVIEW_INTERACTION_EVENTS = LIT_REVIEW_DIR / "interaction-events.jsonl"
LIT_REVIEW_OUTPUTS = LIT_REVIEW_DIR / "outputs"
LIT_REVIEW_CHECKPOINTS = LIT_REVIEW_DIR / "checkpoints"
LIT_REVIEW_SESSIONS = LIT_REVIEW_DIR / "sessions"
LIT_REVIEW_NOTIFICATIONS = LIT_REVIEW_DIR / "lifecycle-notifications.json"


_LIT_REVIEW_STATE_LOCK = threading.RLock()


# An empty list means that no venue filter is active. Venue restrictions are
# added only when the user states them explicitly.
DEFAULT_VENUES: list[str] = []
DEFAULT_YEAR_RANGE = {"start": 2020, "end": 2026}


def now() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def compact_text(value: str, limit: int = 180) -> str:
    cleaned = " ".join(str(value or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3].rstrip() + "..."


def queue_literature_notification(
    notification: dict[str, Any],
    path: Path = LIT_REVIEW_NOTIFICATIONS,
) -> None:
    with _LIT_REVIEW_STATE_LOCK:
        notifications: list[dict[str, Any]] = []
        if path.exists():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(payload, list):
                    notifications = [item for item in payload if isinstance(item, dict)]
            except (OSError, json.JSONDecodeError):
                notifications = []
        notifications.append({"created_at": now(), **notification})
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        temp.write_text(
            json.dumps(notifications[-100:], indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        temp.replace(path)


def consume_literature_notifications(
    path: Path = LIT_REVIEW_NOTIFICATIONS,
) -> list[dict[str, Any]]:
    with _LIT_REVIEW_STATE_LOCK:
        if not path.exists():
            return []
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = []
        path.write_text("[]\n", encoding="utf-8")
        return [item for item in payload if isinstance(item, dict)] if isinstance(payload, list) else []


def extract_review_topic(prompt: str) -> str:
    text = " ".join(prompt.split()).strip()
    patterns = [
        r"^(?:i\s+am|we\s+are|i['’]m|we['’]re)\s+"
        r"(?:starting|beginning|conducting|planning)\s+"
        r"(?:some\s+|a\s+)?(?:new\s+)?(?:literature\s+re(?:vi|iv)ew|paper\s+search)"
        r"(?:\s+about|\s+on|\s+for)?\s*",
        r"^(?:i|we)\s+(?:want|plan|intend)\s+to\s+(?:do|start|conduct|begin)\s+"
        r"(?:some\s+|a\s+)?(?:new\s+)?(?:literature\s+re(?:vi|iv)ew|paper\s+search)"
        r"(?:\s+about|\s+on|\s+for)?\s*",
        r"^help me (?:do|with|conduct|start) (?:a )?(?:literature review|lit review|related work|paper search)(?: about| on| for)?\s*",
        r"^(?:do|conduct|start) (?:a )?(?:literature review|lit review|related work|paper search)(?: about| on| for)?\s*",
        r"^(?:find|search for|look for) (?:related work|papers|literature)(?: about| on| for)?\s*",
    ]
    lowered = text.lower()
    for pattern in patterns:
        match = re.match(pattern, lowered, flags=re.IGNORECASE)
        if match:
            topic = text[match.end() :].strip(" .,:;")
            topic = re.split(
                r"(?i)[,.，。!?！？]\s*(?:can|could|would|will)\s+you\b|"
                r"[,.，。!?！？]\s*please\b|"
                r"[,.，。;；]\s*(?:focus(?:ing)?\s+on|exclude|excluding|"
                r"include\s+only|limit(?:ed)?\s+to|published\s+since)\b|"
                r"[?？]",
                topic,
                maxsplit=1,
            )[0].strip(" .,:;")
            return clean_literature_scope(topic) or text
    return text


def extract_research_gap_targets(prompt: str) -> list[dict[str, Any]]:
    """Extract explicit, user-proposed research gaps without treating them as facts."""
    text = " ".join(str(prompt or "").split()).strip()
    if not text:
        return []

    gap_anchor = re.search(
        r"(?i)\b(?:research|knowledge|design)\s+gaps?\b\s*:?",
        text,
    )
    clarify_anchor = re.search(
        r"(?i)\b(?:to\s+clarify|specifically)\b\s*:?",
        text,
    )
    if not gap_anchor and not (
        clarify_anchor
        and len(re.findall(r"(?:^|\s)(?:\(?[1-9]\d*[.)])\s+", text)) >= 2
        and re.search(
            r"(?i)\b(?:lack|lacks|limited\s+(?:ability|capacity|power)|"
            r"underexplored|insufficient|need\s+for)\b",
            text[clarify_anchor.end() :],
        )
    ):
        return []
    anchor = gap_anchor or clarify_anchor
    tail = text[anchor.end() :].strip() if anchor else text
    numbered = list(
        re.finditer(r"(?:^|[;:]\s*|\s+)\(?([1-9]\d*)(?:\)|\.)\s*", tail)
    )
    statements: list[str] = []
    if numbered:
        for index, match in enumerate(numbered):
            end = numbered[index + 1].start() if index + 1 < len(numbered) else len(tail)
            statements.append(tail[match.end() : end])
    else:
        statements = re.split(
            r"(?i)\s*;\s*|\b(?:and\s+)?(?:there\s+is\s+)?(?:a\s+)?lack\s+of\b",
            tail,
        )

    targets: list[dict[str, Any]] = []
    for raw in statements:
        statement = re.split(
            r"(?i)\.\s+(?:use\s+only|if\s+|route\s+|before\s+|please\s+)",
            raw,
            maxsplit=1,
        )[0]
        statement = re.sub(r"(?i)^\s*(?:and\s+)?", "", statement)
        statement = " ".join(statement.strip(" .;:").split())
        statement = re.sub(r"(?i)\s*[,;]?\s+and$", "", statement).strip()
        if not statement:
            continue
        facet = re.sub(
            r"(?i)^(?:existing\s+(?:work|literature|studies)|researchers?|"
            r"current\s+(?:work|approaches|systems|methods))\s+",
            "",
            statement,
        )
        facet = re.sub(
            r"(?i)^(?:there\s+is\s+)?(?:a\s+)?lack(?:s|ing)?\s+"
            r"(?:(?:a|an|the)\s+)?(?:of\s+)?",
            "",
            facet,
        )
        facet = re.sub(
            r"(?i)^have\s+limited\s+(?:ability|capacity|power)\s+to\s+",
            "",
            facet,
        )
        facet = re.sub(
            r"(?i)^have\s+limited\s+predictive\s+power\s+(?:to\s+predict\s+|for\s+)?",
            "predictive power for ",
            facet,
        )
        facet = " ".join(facet.strip(" .;:").split()) or statement
        normalized = normalize_title(facet)
        if not normalized or any(
            normalize_title(str(item.get("facet") or "")) == normalized
            for item in targets
        ):
            continue
        targets.append(
            {
                "target_id": f"RG-{len(targets) + 1:03d}",
                "statement": statement,
                "facet": facet,
                "source_basis": "explicit_user_prompt",
                "epistemic_status": "proposed_gap",
            }
        )
    return targets[:8]


def extract_requested_synthesis_themes(prompt: str) -> list[dict[str, Any]]:
    """Extract only themes that the researcher explicitly requests as structure."""
    text = " ".join(str(prompt or "").split()).strip()
    if not text:
        return []
    anchor = re.search(
        r"(?i)\b(?:organize(?:d)?|structure(?:d)?|divide(?:d)?|split)\s+"
        r"(?:the\s+)?(?:related\s+work|review|section)\s+"
        r"(?:around|into|by)\s+|"
        r"\b(?:cover|use|include)\s+(?:the\s+following\s+)?themes?\s*:\s*|"
        r"\b(?:themes?|subsections?|sections?)\s*:\s*",
        text,
    )
    if not anchor:
        return []
    tail = text[anchor.end() :].strip()
    tail = re.split(
        r"(?i)\b(?:the\s+)?(?:research|knowledge|design)\s+gaps?\b\s*(?::|is\b)|"
        r"\b(?:current|new|our|my)\s+(?:research\s+)?contribution\b\s*(?::|is\b)|"
        r"\b(?:use\s+only|exclude|published\s+since)\b",
        tail,
        maxsplit=1,
    )[0].strip(" .;:")
    numbered = list(
        re.finditer(r"(?:^|[;:]\s*|\s+)\(?([1-9]\d*)(?:\)|\.)\s*", tail)
    )
    raw_themes: list[str]
    if numbered:
        raw_themes = [
            tail[
                match.end() : (
                    numbered[index + 1].start()
                    if index + 1 < len(numbered)
                    else len(tail)
                )
            ]
            for index, match in enumerate(numbered)
        ]
    else:
        raw_themes = re.split(r"\s*;\s*|\s*,\s*|\s+and\s+", tail)

    themes: list[dict[str, Any]] = []
    for raw in raw_themes:
        name = " ".join(raw.strip(" .;:").split())
        if not name or len(name.split()) > 14:
            continue
        normalized = normalize_title(name)
        if not normalized or any(
            normalize_title(str(item.get("name") or "")) == normalized
            for item in themes
        ):
            continue
        themes.append(
            {
                "theme_id": f"UT-{len(themes) + 1:03d}",
                "name": name,
                "source_basis": "explicit_user_prompt",
                "priority": "required",
            }
        )
    return themes[:8]


def extract_corpus_request_framing(
    prompt: str,
    *,
    folder_path: str = "",
) -> dict[str, Any]:
    """Separate a local corpus scope from the contribution it should motivate."""
    text = " ".join(str(prompt or "").split()).strip()
    if not text:
        return {}

    folder_match = re.search(
        r"(?i)\b(?:papers?|literature|related\s+work)\s+"
        r"(?:on|about|concerning|related\s+to)\s+(.+?)\s+"
        r"in\s+(?:the\s+)?(?:`[^`]+`|[\w./\\~-]+)\s+folder\b",
        text,
    )
    if not folder_match:
        return {}

    scope_text = folder_match.group(1).strip(" ,.;:")
    scope_parts = re.split(r"\s*(?:,|\band\b)\s+(?:the\s+)?", scope_text, flags=re.I)
    literature_scope: list[str] = []
    for raw in scope_parts:
        facet = re.sub(r"(?i)^(?:the|a|an)\s+", "", raw).strip(" ,.;:")
        facet = " ".join(facet.split())
        if facet and facet.casefold() not in {item.casefold() for item in literature_scope}:
            literature_scope.append(facet)

    contribution: dict[str, Any] = {}
    contribution_match = re.search(
        r"(?i)\b(?:motivates?|motivate|position(?:s|ing)?|supports?)\s+"
        r"(?:a|an|the)?\s*(?:new\s+)?research\s+contribution"
        r"(?:\s+of\s+(?:the|your|our)\s+current\s+work)?\s*:\s*(.+)$",
        text,
    )
    if contribution_match:
        statement = contribution_match.group(1).strip(" .;:")
        artifact_match = re.match(
            r"(?i)(?:developing|building|designing|creating|implementing)\s+"
            r"(?:a|an|the)\s+(.+?)(?=\s+(?:for|to)\s+"
            r"(?:analyz(?:e|ing)|predict(?:ing)?|support(?:ing)?|enable|enabling)\b|$)",
            statement,
        )
        artifact = " ".join(
            str(artifact_match.group(1) if artifact_match else statement).split()
        ).strip(" ,.;:")
        capability_tail = (
            statement[artifact_match.end() :].strip()
            if artifact_match
            else ""
        )
        capabilities: list[str] = []
        if capability_tail:
            capability_tail = re.sub(r"(?i)^(?:for|to)\s+", "", capability_tail)
            for raw in re.split(
                r"\s*(?:,\s*and|,|\band\b)\s+(?=(?:analyz(?:e|ing)|predict(?:ing)?|support(?:ing)?|enable|enabling)\b)",
                capability_tail,
                flags=re.I,
            ):
                capability = " ".join(raw.strip(" ,.;:").split())
                replacements = {
                    "analyzing": "analyze",
                    "predicting": "predict",
                    "supporting": "support",
                    "enabling": "enable",
                }
                first, separator, rest = capability.partition(" ")
                normalized_first = replacements.get(first.casefold(), first)
                capability = normalized_first + (separator + rest if separator else "")
                capability = re.sub(r"(?i)^analyze\s+the\s+", "analyze ", capability)
                if capability and capability.casefold() not in {
                    item.casefold() for item in capabilities
                }:
                    capabilities.append(capability)
        contribution = {
            "artifact": artifact,
            "capabilities": capabilities,
            "statement": statement,
            "source_basis": "explicit_user_prompt",
            "epistemic_status": "proposed_contribution",
        }

    source_path = folder_path.strip() or "literature_papers"
    return {
        "intent": "synthesize",
        "workflow_origin": "corpus_first",
        "source": {"type": "local_folder", "path": source_path},
        "literature_scope": literature_scope,
        "desired_output": "Related Work section",
        "current_contribution": contribution,
        "required_evidence": [
            "paper_judgments",
            "page_annotations",
            "researcher_interpretations",
        ],
    }


def keyword_candidates(topic: str) -> list[str]:
    frame = build_task_frame(
        f"find papers about {topic}",
        domain_hint="literature_review",
    )
    candidates = list(frame.get("scope_facets", []) or [])
    candidates.extend(
        concept
        for concept in extract_concepts(topic)
        if concept not in candidates
    )
    return list(dict.fromkeys(candidates))[:10]


def make_search_queries(topic: str) -> list[str]:
    frame = build_task_frame(f"find papers about {topic}", domain_hint="literature_review")
    portfolio = rank_query_portfolio(frame, max_queries=5)
    queries = [str(item.get("query") or "") for item in portfolio if item.get("query")]
    return queries or [topic]


def suggested_query_expansions(topic: str) -> list[str]:
    """Optional expansion terms for users to approve before searching."""
    expansion_map = {
        "CLI/chat interfaces": [
            "conversational interfaces",
            "command line interfaces",
            "AI assistant interfaces",
        ],
        "human-AI collaboration": [
            "human AI teaming",
            "mixed-initiative interaction",
            "AI-mediated collaboration",
        ],
        "interaction history": [
            "workflow provenance",
            "interaction traces",
            "persistent interaction memory",
        ],
        "workflow provenance": [
            "interaction history",
            "activity provenance",
            "workflow traces",
        ],
        "existing app handoff": [
            "cross-application workflows",
            "shared application state",
            "external-tool handoff",
        ],
    }
    expansions = []
    for concept in extract_concepts(topic):
        expansions.extend(expansion_map.get(concept, []))
    return list(dict.fromkeys(expansions))[:8]


def add_query_expansions(review: dict[str, Any], selected_terms: list[str]) -> None:
    base_terms = keyword_candidates(review.get("topic", ""))
    anchor = " ".join(f'"{term}"' if " " in term else term for term in base_terms[:2])
    new_queries = list(review.get("search_queries", []))
    for term in selected_terms:
        term = " ".join(str(term or "").split()).strip()
        if not term:
            continue
        query = f'{anchor} "{term}"' if anchor else f'"{term}"'
        new_queries.append(query)
    update_review_queries(review, new_queries)


def update_review_queries(review: dict[str, Any], queries: list[str]) -> None:
    cleaned = []
    for query in queries:
        query = " ".join(str(query or "").split()).strip()
        if query and query not in cleaned:
            cleaned.append(query)
    review["search_queries"] = cleaned[:8]
    review["updated_at"] = now()
    append_review_event({"type": "search_queries_updated", "queries": review["search_queries"]})


def scholar_url(query: str, year_range: dict[str, int] | None = None) -> str:
    year_range = year_range or DEFAULT_YEAR_RANGE
    params = f"q={quote_plus(query)}"
    if year_range.get("start"):
        params += f"&as_ylo={year_range['start']}"
    if year_range.get("end"):
        params += f"&as_yhi={year_range['end']}"
    return f"https://scholar.google.com/scholar?{params}"


def semantic_scholar_url(query: str, year_range: dict[str, int] | None = None) -> str:
    year_range = year_range or DEFAULT_YEAR_RANGE
    params = f"q={quote_plus(query)}"
    if year_range.get("start") and year_range.get("end"):
        params += f"&year={year_range['start']}-{year_range['end']}"
    return f"https://www.semanticscholar.org/search?{params}"


def search_url(query: str, year_range: dict[str, int] | None = None, source: str = "google_scholar") -> str:
    if source in {"google", "google_scholar", "scholar"}:
        return scholar_url(query, year_range)
    return semantic_scholar_url(query, year_range)


def initialize_review(
    prompt: str,
    search_request: dict[str, Any] | None = None,
    *,
    allow_review_replacement: bool = False,
    project_brief: dict[str, Any] | None = None,
) -> dict[str, Any]:
    search_request = search_request or {}
    corpus_framing = extract_corpus_request_framing(prompt)
    verified_facets = [
        " ".join(str(value or "").split()).strip(" ,.;:")
        for value in search_request.get("scope_facets", []) or []
        if str(value or "").strip()
    ]
    if corpus_framing.get("literature_scope"):
        verified_facets = list(corpus_framing["literature_scope"])
    verified_topic = " ".join(
        str(search_request.get("topic") or "").split()
    ).strip(" ,.;:")
    topic = verified_topic or (
        " and ".join(verified_facets)
        if verified_facets
        else extract_review_topic(prompt)
    )
    research_gap_targets = extract_research_gap_targets(prompt)
    requested_synthesis_themes = extract_requested_synthesis_themes(prompt)
    research_gap_facets = [str(item.get("facet") or "") for item in research_gap_targets]
    search_task_frame = build_task_frame(prompt, domain_hint="literature_review")
    search_task_frame.update(
        {
            "intent": "discover",
            "stage": "search",
            "desired_output": "paper candidates",
            "required_operations": ["discover_sources", "coverage_search"],
            "required_evidence": ["paper_candidates", "search_provenance"],
        }
    )
    if corpus_framing:
        search_task_frame.update(
            {
                "intent": "synthesize",
                "stage": "corpus_assessment",
                "desired_output": corpus_framing["desired_output"],
                "workflow_origin": "corpus_first",
                "source": dict(corpus_framing["source"]),
                "literature_scope": list(corpus_framing["literature_scope"]),
                "current_contribution": dict(
                    corpus_framing.get("current_contribution") or {}
                ),
                "required_operations": [
                    "inspect_local_corpus",
                    "assess_evidence_gaps",
                    "synthesize_sources",
                ],
                "required_evidence": list(corpus_framing["required_evidence"]),
            }
        )
    if verified_facets:
        search_task_frame["scope_facets"] = list(dict.fromkeys(verified_facets))[:8]
        search_task_frame["positive_constraints"] = list(dict.fromkeys(verified_facets))[:8]
    if research_gap_facets:
        search_task_frame["research_gap_targets"] = research_gap_facets
        search_task_frame["scope_facets"] = list(
            dict.fromkeys([*search_task_frame.get("scope_facets", []), *research_gap_facets])
        )[:8]
        search_task_frame["positive_constraints"] = list(
            dict.fromkeys([*search_task_frame.get("positive_constraints", []), *research_gap_facets])
        )[:8]
    if requested_synthesis_themes:
        search_task_frame["requested_synthesis_themes"] = [
            str(item.get("name") or "") for item in requested_synthesis_themes
        ]
    query_portfolio = rank_query_portfolio(search_task_frame, max_queries=5)
    queries = [str(item.get("query") or "") for item in query_portfolio if item.get("query")]
    if not queries:
        queries = [topic]
    review = {
        "review_id": f"R-{uuid4().hex[:12]}",
        "created_at": now(),
        "updated_at": now(),
        "prompt": prompt,
        "project_brief": dict(project_brief or {}),
        "workflow_origin": str(corpus_framing.get("workflow_origin") or "search_first"),
        "source": dict(corpus_framing.get("source") or {}),
        "literature_scope": list(corpus_framing.get("literature_scope") or verified_facets),
        "current_contribution": dict(corpus_framing.get("current_contribution") or {}),
        "research_gap_targets": research_gap_targets,
        "requested_synthesis_themes": requested_synthesis_themes,
        "topic": topic,
        "venues": list(search_request.get("venues") or DEFAULT_VENUES),
        "venue_scope": (
            "explicit" if search_request.get("venues") else "all"
        ),
        "year_range": dict(search_request.get("year_range") or DEFAULT_YEAR_RANGE),
        "keywords": keyword_candidates(topic),
        "inclusion_criteria": [
            "papers about human-AI interaction, interfaces, workflows, or research-support systems",
            "systems or studies where AI support is connected to user-facing work practices",
        ],
        "exclusion_criteria": [
            "model-only benchmark papers without user interaction",
            "papers unrelated to interface/workflow support",
        ],
        "current_step": "first_round_search",
        "current_search_round": 1,
        "search_queries": queries,
        "search_task_frame": search_task_frame,
        "search_request_analysis": search_request,
        "search_query_reasoning": query_portfolio,
        "search_sessions": [],
        "papers": [],
        "coverage_gaps": [],
        "semantic_observations": [],
        "interaction_episodes": [],
        "claim_evidence_ledger": [],
        "grounding_selections": [],
        "active_grounding_selection_id": "",
        "session_status": "active",
        "episodes": [],
        "evidence_checkpoints": [],
        "active_evidence_checkpoint_id": "",
        "task_state": {},
        "grounding_corrections": [],
    }
    review["task_state"] = evolve_task_state(
        None,
        search_task_frame,
        case_id=f"literature:{review['review_id']}",
    )
    write_review_state(
        review,
        allow_review_replacement=allow_review_replacement,
    )
    append_review_event(
        {
            "type": "review_initialized",
            "topic": topic,
            "queries": queries,
            "task_frame": search_task_frame,
            "query_reasoning": query_portfolio,
        }
    )
    sync_literature_session_log(review, sessions_root=LIT_REVIEW_SESSIONS)
    return review


def read_review_state(path: Path = LIT_REVIEW_STATE) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        review = json.loads(path.read_text(encoding="utf-8"))
        return ensure_review_schema(review)
    except json.JSONDecodeError:
        return None


def ensure_review_schema(review: dict[str, Any]) -> dict[str, Any]:
    """Add new research-state fields without invalidating older review files."""
    review_id = review_identifier(review)
    review.setdefault("project_brief", {})
    corpus_framing = extract_corpus_request_framing(str(review.get("prompt") or ""))
    review.setdefault(
        "workflow_origin",
        str(corpus_framing.get("workflow_origin") or "search_first"),
    )
    review.setdefault("source", dict(corpus_framing.get("source") or {}))
    review.setdefault(
        "literature_scope",
        list(corpus_framing.get("literature_scope") or []),
    )
    review.setdefault(
        "current_contribution",
        dict(corpus_framing.get("current_contribution") or {}),
    )
    review.setdefault(
        "research_gap_targets",
        extract_research_gap_targets(str(review.get("prompt") or "")),
    )
    review.setdefault(
        "requested_synthesis_themes",
        extract_requested_synthesis_themes(str(review.get("prompt") or "")),
    )
    review.setdefault("venues", [])
    review.setdefault(
        "venue_scope",
        "explicit" if review.get("venues") else "all",
    )
    review.setdefault("search_task_frame", {})
    review.setdefault("search_query_reasoning", [])
    review.setdefault("followup_query_plans", [])
    review.setdefault("semantic_observations", [])
    review.setdefault("interaction_episodes", [])
    review.setdefault("claim_evidence_ledger", [])
    review.setdefault("evidence_adjudications", [])
    review.setdefault("evidence_relation_overrides", [])
    review.setdefault("grounding_selections", [])
    review.setdefault("active_grounding_selection_id", "")
    review.setdefault("session_status", "active")
    review.setdefault("episodes", [])
    review.setdefault("evidence_checkpoints", [])
    review.setdefault("active_evidence_checkpoint_id", "")
    review.setdefault("task_state", {})
    review.setdefault("grounding_corrections", [])
    review.setdefault("common_ground_state", {})
    review.setdefault("common_ground_versions", [])
    review.setdefault("evidence_packages", [])
    review.setdefault("grounding_pipeline_runs", [])
    review.setdefault("pending_zotero_import", {})
    review.setdefault("folder_corpora", [])
    review.setdefault("active_folder_corpus_id", "")
    review.setdefault("workflow_origin", "search_first")
    review.setdefault("corpus_assessment", {})
    review.setdefault("synthesis_categories", [])
    review.setdefault("synthesis_citation_range", {})
    review.setdefault("unmatched_zotero_pdf_annotations", [])
    review.setdefault(
        "annotation_color_semantics",
        {
            "status": "unasked",
            "meanings": {},
            "observed_colors": [],
            "statement": "",
            "updated_at": "",
        },
    )
    search_sessions = [
        session
        for session in review.setdefault("search_sessions", [])
        if isinstance(session, dict)
    ]
    for session in search_sessions:
        session.setdefault("review_id", review_id)
    session_signatures = {
        (
            str(session.get("id") or ""),
            " ".join(str(session.get("query") or "").split()).lower(),
        )
        for session in search_sessions
    }
    active_selection_id = str(review.get("active_grounding_selection_id") or "")
    for selection in review.get("grounding_selections", []) or []:
        if not isinstance(selection, dict):
            continue
        sufficiency = selection.get("evidence_sufficiency")
        if isinstance(sufficiency, dict):
            if sufficiency.get("status") == "limited":
                sufficiency["status"] = "partial"
            sufficiency.setdefault(
                "supported_output_mode",
                str(sufficiency.get("output_mode") or "not_ready"),
            )
            sufficiency.setdefault(
                "recommended_next_work",
                str(sufficiency.get("recommended_action") or ""),
            )
        if (
            str(selection.get("id") or "") == active_selection_id
            and (selection.get("evidence_sufficiency") or {}).get("status") == "insufficient"
            and selection.get("artifact_path")
        ):
            selection.setdefault("artifact_kind", "evidence_limited_scaffold")
            if review.get("current_step") == "scoped_synthesis_written":
                review["current_step"] = "evidence_limited_scaffold_written"
    for paper in review.get("papers", []) or []:
        if not isinstance(paper, dict):
            continue
        paper.setdefault("sources", [])
        paper.setdefault("provenance", [])
        paper.setdefault("identity_aliases", [])
        paper.setdefault("metadata_history", [])
        paper.setdefault("external_ids", {})
        paper["annotations"] = [
            normalize_annotation_record(annotation)
            for annotation in paper.get("annotations", []) or []
            if isinstance(annotation, dict)
        ]
        paper.setdefault("review_ids", [])
        provenance_records = [
            item
            for item in paper.get("provenance", []) or []
            if isinstance(item, dict)
        ]
        added_from = paper.get("added_from")
        if isinstance(added_from, dict):
            provenance_records.append(added_from)
        belongs_to_current_review = review_id in paper["review_ids"]
        for provenance in provenance_records:
            if str(provenance.get("review_id") or "") == review_id:
                belongs_to_current_review = True
                continue
            signature = (
                str(provenance.get("search_session_id") or ""),
                " ".join(str(provenance.get("query") or "").split()).lower(),
            )
            if not provenance.get("review_id") and signature in session_signatures:
                provenance["review_id"] = review_id
                belongs_to_current_review = True
        if belongs_to_current_review and review_id not in paper["review_ids"]:
            paper["review_ids"].append(review_id)
        judgment = str(paper.get("status") or "unread")
        if judgment in {"cite", "maybe", "reject", "read"}:
            paper["reading_status"] = "read"
        elif paper.get("reading_status") not in {"read", "unread"}:
            note_kinds = {
                str(note.get("kind") or "")
                for note in paper.get("notes", [])
                if isinstance(note, dict)
            }
            paper["reading_status"] = (
                "read"
                if paper.get("status") == "read"
                or bool(paper.get("annotations"))
                or bool(note_kinds & {"reading-status", "read-opened"})
                else "unread"
            )
    review["unmatched_zotero_pdf_annotations"] = [
        normalize_annotation_record(annotation)
        for annotation in review.get("unmatched_zotero_pdf_annotations", []) or []
        if isinstance(annotation, dict)
    ]
    return review


def literature_artifact_states(review: dict[str, Any]) -> list[dict[str, Any]]:
    """Materialize current paper-review state for common-ground consolidation."""
    states: list[dict[str, Any]] = []
    for paper in review.get("papers", []) or []:
        if not isinstance(paper, dict):
            continue
        paper_id = str(paper.get("id") or "")
        if not paper_id:
            continue
        states.append(
            {
                "state_id": f"LPA-{paper_id}",
                "state_type": "paper_review_state",
                "entity_id": paper_id,
                "title": str(paper.get("title") or ""),
                "reading_status": str(paper.get("reading_status") or "unread"),
                "judgment": str(paper.get("status") or "unjudged"),
                "annotation_count": len(paper.get("annotations") or []),
                "tags": list(paper.get("tags") or []),
                "updated_at": str(
                    paper.get("updated_at")
                    or paper.get("last_read_at")
                    or review.get("updated_at")
                    or review.get("created_at")
                    or ""
                ),
                "provenance_refs": [paper_id],
            }
        )
    return states


def refresh_literature_common_ground(
    review: dict[str, Any],
    *,
    selection: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ensure_review_schema(review)
    selection = selection if isinstance(selection, dict) else {}
    session_id = review_identifier(review)
    selected_ids = list(selection.get("selected_observation_ids") or [])
    active_entities = [
        *(selection.get("selected_paper_ids") or []),
        *(selection.get("selected_scope_facets") or []),
    ]
    return update_common_ground(
        review,
        case_id="literature_review",
        session_id=session_id,
        task_state=review.get("task_state") or {},
        observations=review.get("semantic_observations") or [],
        artifact_states=literature_artifact_states(review),
        sufficiency=selection.get("evidence_sufficiency") or {},
        active_entities=active_entities,
        selected_observation_ids=selected_ids,
        extra_contradictions=selection.get("contradiction_groups") or [],
    )


def write_review_state(
    review: dict[str, Any],
    path: Path = LIT_REVIEW_STATE,
    *,
    allow_review_replacement: bool = False,
) -> None:
    with _LIT_REVIEW_STATE_LOCK:
        ensure_review_schema(review)
        if path.exists() and not allow_review_replacement:
            try:
                current = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                current = {}
            current_id = str(current.get("review_id") or "")
            incoming_id = str(review.get("review_id") or "")
            if current_id and incoming_id and current_id != incoming_id:
                raise RuntimeError(
                    "Refusing to overwrite active Literature-review state "
                    f"{current_id} with stale state {incoming_id}."
                )
        review["updated_at"] = now()
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            backup = path.with_name(f"{path.stem}.backup{path.suffix}")
            try:
                backup.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
            except OSError:
                pass
        temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        temp.write_text(
            json.dumps(review, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        temp.replace(path)


def append_review_event(event: dict[str, Any], path: Path = LIT_REVIEW_EVENTS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    event = {"timestamp": now(), **event}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=True) + "\n")


def review_identifier(review: dict[str, Any]) -> str:
    review_id = str(review.get("review_id") or "")
    if not review_id:
        review_id = f"R-{uuid4().hex[:12]}"
        review["review_id"] = review_id
    return review_id


def active_literature_episodes(
    review: dict[str, Any],
    kind: str | None = None,
) -> list[dict[str, Any]]:
    ensure_review_schema(review)
    active_statuses = {"active", "inactive", "finalizing"}
    return [
        episode
        for episode in review.get("episodes", [])
        if isinstance(episode, dict)
        and str(episode.get("status") or "") in active_statuses
        and (kind is None or str(episode.get("kind") or "") == kind)
    ]


def start_literature_episode(
    review: dict[str, Any],
    kind: str,
    metadata: dict[str, Any] | None = None,
    path: Path = LIT_REVIEW_STATE,
) -> dict[str, Any]:
    episode = {
        "id": f"LE-{uuid4().hex[:12]}",
        "review_id": review_identifier(review),
        "kind": str(kind),
        "status": "active",
        "started_at": now(),
        "updated_at": now(),
        "finalized_at": "",
        "finalization_reason": "",
        "checkpoint_ids": [],
        **copy.deepcopy(metadata or {}),
    }
    review.setdefault("episodes", []).append(episode)
    write_review_state(review, path)
    event_path = LIT_REVIEW_EVENTS if path == LIT_REVIEW_STATE else path.parent / "events.jsonl"
    append_review_event(
        {"type": "episode_started", "episode": episode},
        path=event_path,
    )
    return episode


def find_literature_episode(
    review: dict[str, Any],
    episode_id: str,
) -> dict[str, Any] | None:
    return next(
        (
            episode
            for episode in review.get("episodes", [])
            if isinstance(episode, dict)
            and str(episode.get("id") or "") == str(episode_id)
        ),
        None,
    )


def finalize_literature_episode(
    review: dict[str, Any],
    episode_id: str,
    reason: str,
    updates: dict[str, Any] | None = None,
    path: Path = LIT_REVIEW_STATE,
) -> dict[str, Any] | None:
    episode = find_literature_episode(review, episode_id)
    if not episode:
        return None
    if updates:
        episode.update(copy.deepcopy(updates))
    episode["status"] = "finalized"
    episode["updated_at"] = now()
    episode["finalized_at"] = now()
    episode["finalization_reason"] = str(reason)
    write_review_state(review, path)
    event_path = LIT_REVIEW_EVENTS if path == LIT_REVIEW_STATE else path.parent / "events.jsonl"
    append_review_event(
        {
            "type": "episode_finalized",
            "episode_id": episode_id,
            "kind": episode.get("kind"),
            "reason": reason,
        },
        path=event_path,
    )
    return episode


def finalize_literature_review_session(
    review: dict[str, Any],
    reason: str = "new_review_started",
    path: Path = LIT_REVIEW_STATE,
) -> Path:
    """Archive a whole review only at an explicit project-level boundary."""
    for episode in active_literature_episodes(review):
        episode["status"] = "finalized"
        episode["updated_at"] = now()
        episode["finalized_at"] = now()
        episode["finalization_reason"] = reason
    review["session_status"] = "finalized"
    review["finalized_at"] = now()
    review["finalization_reason"] = reason
    archive_root = (
        LIT_REVIEW_SESSIONS
        if path == LIT_REVIEW_STATE
        else path.parent / "sessions"
    )
    archive_path = archive_root / review_identifier(review) / "review-state.json"
    write_review_state(review, archive_path)
    event_path = LIT_REVIEW_EVENTS if path == LIT_REVIEW_STATE else path.parent / "events.jsonl"
    append_review_event(
        {
            "type": "review_session_finalized",
            "review_id": review_identifier(review),
            "reason": reason,
            "archive_path": str(archive_path),
        },
        path=event_path,
    )
    sync_literature_session_log(review, sessions_root=archive_root)
    return archive_path


def create_literature_evidence_checkpoint(
    review: dict[str, Any],
    reason: str,
    path: Path = LIT_REVIEW_STATE,
) -> dict[str, Any]:
    """Freeze the review evidence available to one downstream CLI action."""
    checkpoint_id = f"LC-{uuid4().hex[:12]}"
    checkpoint_dir = (
        LIT_REVIEW_CHECKPOINTS
        if path == LIT_REVIEW_STATE
        else path.parent / "checkpoints"
    )
    checkpoint_path = checkpoint_dir / f"{checkpoint_id}.json"
    active_episode_ids = [
        str(episode.get("id") or "")
        for episode in active_literature_episodes(review)
        if episode.get("id")
    ]
    paper_ids = [
        str(paper.get("id") or "")
        for paper in current_review_papers(review)
        if paper.get("id")
    ]
    checkpoint = {
        "id": checkpoint_id,
        "review_id": review_identifier(review),
        "created_at": now(),
        "reason": str(reason),
        "path": str(checkpoint_path),
        "active_episode_ids": active_episode_ids,
        "paper_ids": paper_ids,
        "paper_count": len(paper_ids),
        "semantic_observation_count": len(review.get("semantic_observations", []) or []),
        "interaction_episode_count": len(review.get("interaction_episodes", []) or []),
    }
    frozen_review = copy.deepcopy(review)
    frozen_review["evidence_checkpoints"] = list(
        frozen_review.get("evidence_checkpoints", [])
    )
    payload = {"checkpoint": checkpoint, "review": frozen_review}
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temp = checkpoint_path.with_name(f".{checkpoint_path.name}.{uuid4().hex}.tmp")
    temp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    temp.replace(checkpoint_path)
    review.setdefault("evidence_checkpoints", []).append(checkpoint)
    review["active_evidence_checkpoint_id"] = checkpoint_id
    for episode in active_literature_episodes(review):
        episode.setdefault("checkpoint_ids", []).append(checkpoint_id)
    write_review_state(review, path)
    event_path = LIT_REVIEW_EVENTS if path == LIT_REVIEW_STATE else path.parent / "events.jsonl"
    append_review_event(
        {"type": "evidence_checkpoint_created", **checkpoint},
        path=event_path,
    )
    return checkpoint


def append_review_interaction_events(
    review: dict[str, Any],
    events: list[dict[str, Any]],
    *,
    source: str,
    session_id: str = "",
    capture_level: str = "raw",
) -> int:
    review_id = review_identifier(review)
    case_id = f"literature:{review_id}"
    count = 0
    for event in events:
        if not isinstance(event, dict):
            continue
        event = dict(event)
        event.setdefault("workflow_stage", str(review.get("current_step") or ""))
        object_type = str(event.get("object_type") or "")
        object_id = str(event.get("object_id") or "")
        if not object_type and event.get("paper_id"):
            object_type = "paper"
            object_id = str(event.get("paper_id"))
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
        annotation = event.get("annotation") if isinstance(event.get("annotation"), dict) else {}
        if not annotation and isinstance(payload.get("annotation"), dict):
            annotation = payload["annotation"]
        paper_id = str(
            event.get("paper_id")
            or payload.get("paper_id")
            or annotation.get("paper_id")
            or annotation.get("zotero_parent_item_id")
            or (object_id if object_type == "paper" else "")
            or ""
        )
        artifact_type = str(event.get("artifact_type") or ("paper" if paper_id else "review"))
        artifact_id = str(event.get("artifact_id") or paper_id or review_id)
        wrapped = canonical_interaction_event(
            event,
            source=source,
            case_id=case_id,
            session_id=str(event.get("session_id") or session_id),
            review_id=review_id,
            capture_level=capture_level,
            object_type=object_type,
            object_id=object_id,
            artifact_type=artifact_type,
            artifact_id=artifact_id,
        )
        append_interaction_event(LIT_REVIEW_INTERACTION_EVENTS, wrapped)
        count += 1
    if count:
        review["interaction_event_count"] = int(review.get("interaction_event_count") or 0) + count
        rebuild_interaction_episodes(review)
    return count


def read_review_interaction_events(
    review: dict[str, Any],
    path: Path = LIT_REVIEW_INTERACTION_EVENTS,
) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    review_id = review_identifier(review)
    events = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if str(event.get("review_id") or "") == review_id:
                events.append(event)
    return events


def episode_paper_ids(review: dict[str, Any], events: list[dict[str, Any]]) -> list[str]:
    paper_ids = []
    for event in events:
        paper_id = literature_event_paper_identity(review, event)
        if paper_id and paper_id not in paper_ids:
            paper_ids.append(paper_id)
    return paper_ids


def literature_operation_family(event: dict[str, Any]) -> str:
    action = str(event.get("action") or event.get("type") or "").lower()
    source = str(event.get("source") or "").lower()
    payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
    has_paper_context = bool(
        event.get("paper_id")
        or payload.get("paper_id")
        or event.get("object_type") == "paper"
        or (isinstance(payload.get("annotation"), dict) and payload["annotation"].get("paper_id"))
    )
    if action in {
        "app_closed",
        "app_started",
        "episode_finalized",
        "episode_started",
        "session_finalized",
        "session_started",
        "workspace_closed",
        "workspace_opened",
    }:
        return "lifecycle"
    if "checkpoint" in action:
        return "checkpoint"
    if any(token in action for token in ("synthesis", "grounding", "claim_", "citation_audit")):
        return "synthesis"
    if (
        any(token in action for token in ("annotation", "highlight", "reader", "paper_open", "paper_read", "paper_mark"))
        or (has_paper_context and any(token in action for token in ("tag", "judgment", "status")))
        or "pdf" in source
    ):
        return "paper_reading"
    if any(token in action for token in ("import", "collection", "zotero_item", "library", "tag_")):
        return "collection_management"
    if (
        any(token in action for token in ("search", "candidate", "queue", "paper_selected", "result_"))
        or "browser" in source
        or "scholar" in source
    ):
        return "discovery"
    if "zotero" in source:
        return "collection_management"
    return "review_activity"


def literature_event_paper_identity(
    review: dict[str, Any],
    event: dict[str, Any],
) -> str:
    payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
    annotation = payload.get("annotation") if isinstance(payload.get("annotation"), dict) else {}
    parent_item_id = str(annotation.get("zotero_parent_item_id") or "")
    parent_title = normalize_title(str(annotation.get("zotero_parent_title") or ""))
    parent_doi = doi_from_text(str(annotation.get("zotero_parent_doi") or ""))
    parent_url = canonical_paper_url(str(annotation.get("zotero_parent_url") or ""))
    for paper in review.get("papers", []) or []:
        if not isinstance(paper, dict):
            continue
        if parent_item_id and parent_item_id == str(paper.get("zotero_item_id") or ""):
            return str(paper.get("id") or "")
        if parent_doi and parent_doi == doi_from_text(paper_identity_text(paper)):
            return str(paper.get("id") or "")
        if parent_url and parent_url in paper_identity_keys(paper).get("url", set()):
            return str(paper.get("id") or "")
        if parent_title and parent_title == normalize_title(str(paper.get("title") or "")):
            return str(paper.get("id") or "")
    candidates = (
        event.get("paper_id"),
        payload.get("paper_id"),
        annotation.get("paper_id"),
        annotation.get("zotero_parent_item_id"),
        event.get("object_id") if event.get("object_type") == "paper" else "",
    )
    for candidate in candidates:
        if not candidate:
            continue
        paper = find_paper(review, str(candidate))
        if paper:
            return str(paper.get("id") or candidate)
    return ""


def literature_activity_description(
    family: str,
    actions: list[str],
    paper_ids: list[str],
) -> str:
    labels = {
        "discovery": "Observed literature discovery and candidate selection activity.",
        "collection_management": "Observed changes to the literature collection or paper metadata.",
        "paper_reading": "Observed close-reading activity for the current paper.",
        "synthesis": "Observed synthesis preparation or evidence validation activity.",
        "checkpoint": "Recorded an explicit workflow checkpoint.",
        "lifecycle": "Recorded an application or workflow lifecycle transition.",
        "review_activity": "Observed literature-review activity.",
    }
    description = labels.get(family, labels["review_activity"])
    if paper_ids:
        description = f"{description[:-1]} involving {', '.join(paper_ids)}."
    if actions:
        return f"{description} Sequence: {' -> '.join(actions)}"
    return description


def rebuild_interaction_episodes(review: dict[str, Any]) -> list[dict[str, Any]]:
    """Build intent-free episodes from contextual activity boundaries."""
    events = sorted(
        read_review_interaction_events(review),
        key=lambda event: str(event.get("timestamp") or ""),
    )
    contexts: list[dict[str, Any]] = []
    for event in events:
        action = str(event.get("action") or event.get("type") or "observed")
        family = literature_operation_family(event)
        paper_id = literature_event_paper_identity(review, event)
        contexts.append(
            {
                "event": event,
                "event_id": str(event.get("event_id") or ""),
                "timestamp": str(event.get("timestamp") or ""),
                "action": action,
                "session_id": str(event.get("session_id") or ""),
                "workflow_stage": str(event.get("workflow_stage") or ""),
                "operation_family": family,
                "identity_scope": "paper" if family == "paper_reading" else "",
                "identity": paper_id,
                "identity_hard_boundary": family == "paper_reading",
                "standalone": family in {"lifecycle", "checkpoint"},
            }
        )
    checkpoint_times = [
        checkpoint.get("created_at") or checkpoint.get("timestamp")
        for checkpoint in review.get("evidence_checkpoints", []) or []
        if isinstance(checkpoint, dict)
    ]
    segments = segment_contextual_events(
        contexts,
        compatible_families={frozenset(("paper_reading", "review_activity"))},
        temporal_gap_seconds=15 * 60,
        external_boundary_timestamps=checkpoint_times,
    )
    active_session_ids = {
        str(episode.get("id") or "")
        for episode in active_literature_episodes(review)
    }
    episodes: list[dict[str, Any]] = []
    for segment in segments:
        segment_contexts = segment.get("contexts") or []
        chunk = [context["event"] for context in segment_contexts]
        event_ids = [str(event.get("event_id") or "") for event in chunk if event.get("event_id")]
        actions = [str(context.get("action") or "observed") for context in segment_contexts]
        families = list(
            dict.fromkeys(str(context.get("operation_family") or "review_activity") for context in segment_contexts)
        )
        primary_family = next((family for family in families if family != "review_activity"), families[0])
        sources = sorted({str(event.get("source") or "unknown") for event in chunk})
        action_counts = {action: actions.count(action) for action in sorted(set(actions))}
        explicit_outcomes = []
        for event in chunk:
            payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
            status = payload.get("status") or event.get("status")
            if status in {"cite", "maybe", "reject", "read", "unread"}:
                explicit_outcomes.append(str(status))
        episode_key = "|".join(event_ids) or "|".join(
            [str(chunk[0].get("timestamp") or ""), str(chunk[0].get("source") or "")]
        )
        paper_ids = episode_paper_ids(review, chunk)
        session_id = str(chunk[0].get("session_id") or "")
        object_refs = list(
            dict.fromkeys(
                str(context.get("identity") or "")
                for context in segment_contexts
                if context.get("identity")
            )
        )
        artifact_refs = list(
            dict.fromkeys(
                str(ref)
                for event in chunk
                for ref in event.get("artifact_refs") or []
                if ref
            )
        )
        episodes.append(
            {
                "episode_id": f"EP-{hashlib.sha1(episode_key.encode('utf-8')).hexdigest()[:12]}",
                "episode_schema_version": 2,
                "session_id": session_id,
                "started_at": str(chunk[0].get("timestamp") or ""),
                "ended_at": str(chunk[-1].get("timestamp") or ""),
                "sources": sources,
                "event_ids": event_ids,
                "operation_sequence": actions,
                "operation_families": families,
                "activity_type": primary_family,
                "activity_description": literature_activity_description(primary_family, actions, paper_ids),
                "action_counts": action_counts,
                "paper_ids": paper_ids,
                "object_refs": object_refs,
                "identity_status": list(
                    dict.fromkeys(
                        str(context.get("identity_status") or "observed")
                        for context in segment_contexts
                        if context.get("identity")
                    )
                ),
                "artifact_refs": artifact_refs,
                "explicit_outcomes": list(dict.fromkeys(explicit_outcomes)),
                "status": "active" if session_id in active_session_ids else "finalized",
                "opening_boundary": segment.get("opening_boundary") or {},
                "closing_boundary": segment.get("closing_boundary") or {},
                "provenance": {
                    "event_ids": event_ids,
                    "sources": sources,
                    "artifact_refs": artifact_refs,
                },
                "capture_boundary": "Only actions emitted by the active browser, PDF, or Zotero observer are included.",
            }
        )
    review["interaction_episodes"] = episodes
    return episodes


def next_paper_id(review: dict[str, Any]) -> str:
    numbers = []
    for paper in review.get("papers", []):
        match = re.fullmatch(r"P(\d+)", str(paper.get("id", "")))
        if match:
            numbers.append(int(match.group(1)))
    return f"P{max(numbers, default=0) + 1:03d}"


def normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(title or "").lower()).strip()


def find_paper(review: dict[str, Any], paper_ref: str) -> dict[str, Any] | None:
    needle = paper_ref.strip()
    if not needle:
        return None
    normalized = normalize_title(needle)
    for paper in review.get("papers", []):
        if paper.get("id") == needle:
            return paper
        if normalize_title(paper.get("title", "")) == normalized:
            return paper
    for paper in review.get("papers", []):
        if normalized and normalized in normalize_title(paper.get("title", "")):
            return paper
    return None


def arxiv_id_from_text(value: str) -> str:
    text = str(value or "").strip()
    explicit_patterns = (
        r"(?i)\barxiv\s*[:/_-]\s*(\d{4}\.\d{4,5})(?:v\d+)?\b",
        r"(?i)https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})(?:v\d+)?(?:\.pdf)?\b",
    )
    for pattern in explicit_patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1)
    bare = re.fullmatch(r"(?i)(\d{4}\.\d{4,5})(?:v\d+)?", text)
    return bare.group(1) if bare else ""


def doi_from_text(value: str) -> str:
    match = re.search(r"(?i)\b10\.\d{4,9}/[-._;()/:A-Z0-9]+\b", str(value or ""))
    return match.group(0).lower().rstrip(".,)") if match else ""


def semantic_scholar_id_from_text(value: str) -> str:
    text = str(value or "")
    match = re.search(r"(?i)semanticscholar\.org/(?:paper|reader)/[^/\s]+/([a-f0-9]{20,40})", text)
    if match:
        return match.group(1).lower()
    match = re.search(r"(?i)\b(?:corpusid[:\s]*)?(\d{5,12})\b", text)
    return f"corpus:{match.group(1)}" if match and "corpus" in text.lower() else ""


def normalized_author_surnames(paper: dict[str, Any]) -> set[str]:
    authors = paper.get("authors") or paper.get("author") or []
    if isinstance(authors, str):
        authors = re.split(r"\s+and\s+|;|,", authors)
    surnames = set()
    for author in authors:
        if isinstance(author, dict):
            value = str(author.get("lastName") or author.get("family") or author.get("name") or "")
        else:
            value = str(author or "")
        tokens = re.findall(r"[a-z0-9]+", value.lower())
        if tokens:
            surnames.add(tokens[-1])
    return surnames


def paper_identity_text(paper: dict[str, Any]) -> str:
    values = []
    for key in (
        "id",
        "title",
        "doi",
        "arxiv_id",
        "url",
        "pdf_url",
        "local_pdf_path",
        "bibtex_key",
        "semantic_scholar_id",
    ):
        if paper.get(key):
            values.append(str(paper.get(key)))
    for attachment in paper.get("attachments", []) or []:
        if isinstance(attachment, dict):
            values.extend(str(attachment.get(key) or "") for key in ("title", "path", "url"))
    values.extend(str(value) for value in paper.get("identity_aliases", []) or [] if value)
    return " ".join(value for value in values if value)


def paper_identity_keys(paper: dict[str, Any]) -> dict[str, set[str]]:
    text = paper_identity_text(paper)
    urls = {
        canonical_paper_url(str(paper.get(key) or ""))
        for key in ("url", "pdf_url")
        if paper.get(key)
    }
    urls.discard("")
    external_ids = paper.get("external_ids") if isinstance(paper.get("external_ids"), dict) else {}
    semantic_scholar_ids = {
        str(paper.get("semantic_scholar_id") or "").lower(),
        str(external_ids.get("semantic_scholar") or "").lower(),
        semantic_scholar_id_from_text(text),
    } - {""}
    titles = {
        normalize_title(
            clean_observed_paper_title(str(value or "")) or str(value or "")
        )
        for value in [paper.get("title"), *(paper.get("identity_aliases", []) or [])]
        if value
    } - {""}
    return {
        "doi": {doi_from_text(text)} - {""},
        "arxiv": {
            str(paper.get("arxiv_id") or "").strip(),
            arxiv_id_from_text(text),
        } - {""},
        "semantic_scholar": semantic_scholar_ids,
        "url": urls,
        "title": titles,
        "year": {str(paper.get("year") or "").strip()} - {""},
        "authors": normalized_author_surnames(paper),
    }


def identity_sets_overlap(left: dict[str, set[str]], right: dict[str, set[str]]) -> bool:
    for key in ("doi", "arxiv", "semantic_scholar", "url"):
        if left.get(key) and right.get(key) and left[key] & right[key]:
            return True
    left_title = next(iter(left.get("title", set())), "")
    right_title = next(iter(right.get("title", set())), "")
    if not left_title or not right_title:
        return False
    if left_title == right_title:
        return True
    shorter = min(left_title, right_title, key=len)
    longer = max(left_title, right_title, key=len)
    return len(shorter) >= 35 and len(shorter.split()) >= 5 and shorter in longer


def paper_identity_match(
    left: dict[str, Any],
    right: dict[str, Any],
) -> tuple[float, str]:
    left_keys = paper_identity_keys(left)
    right_keys = paper_identity_keys(right)
    for key, score in (("doi", 1.0), ("arxiv", 0.99), ("semantic_scholar", 0.99)):
        if left_keys.get(key) and right_keys.get(key) and left_keys[key] & right_keys[key]:
            return score, f"matching {key}"
    for key in ("doi", "arxiv", "semantic_scholar"):
        if left_keys.get(key) and right_keys.get(key) and not left_keys[key] & right_keys[key]:
            return 0.0, f"conflicting {key}"
    if left_keys.get("url") and right_keys.get("url") and left_keys["url"] & right_keys["url"]:
        return 0.96, "matching url"
    title_pairs = [
        (SequenceMatcher(None, left_title, right_title).ratio(), left_title, right_title)
        for left_title in left_keys.get("title", set())
        for right_title in right_keys.get("title", set())
    ]
    if not title_pairs:
        return 0.0, "insufficient identity metadata"
    similarity, left_title, right_title = max(title_pairs)
    years_match = bool(left_keys.get("year") & right_keys.get("year"))
    author_overlap = left_keys.get("authors", set()) & right_keys.get("authors", set())
    if left_title == right_title:
        return 0.95 + (0.02 if years_match or author_overlap else 0.0), "normalized title match"
    if similarity >= 0.93 and len(left_title.split()) >= 5 and len(right_title.split()) >= 5:
        return similarity, "high-confidence fuzzy title match"
    if similarity >= 0.86 and years_match and author_overlap:
        return min(0.95, similarity + 0.05), "title, year, and author match"
    return similarity, "identity match below merge threshold"


def find_matching_paper(review: dict[str, Any], paper_data: dict[str, Any]) -> dict[str, Any] | None:
    if paper_data.get("id"):
        paper = find_paper(review, str(paper_data["id"]))
        if paper:
            return paper
    ranked = []
    for paper in review.get("papers", []):
        score, reason = paper_identity_match(paper_data, paper)
        if score >= 0.93:
            ranked.append((score, reason, paper))
    if ranked:
        ranked.sort(key=lambda item: (-item[0], str(item[2].get("id") or "")))
        return ranked[0][2]
    return None


def find_paper_for_pdf_path(review: dict[str, Any], pdf_path: Path, paper_ref: str = "") -> dict[str, Any] | None:
    if paper_ref:
        paper = find_paper(review, paper_ref)
        if paper:
            return paper
    resolved = ""
    try:
        resolved = str(pdf_path.resolve())
    except OSError:
        resolved = str(pdf_path)
    path_text = f"{pdf_path.name} {pdf_path.stem} {resolved}"
    path_arxiv = arxiv_id_from_text(path_text)
    path_doi = doi_from_text(path_text)
    path_norm = normalize_title(pdf_path.stem)

    for paper in review.get("papers", []):
        local_path = str(paper.get("local_pdf_path") or "")
        if local_path:
            try:
                if Path(local_path).expanduser().resolve() == Path(resolved):
                    return paper
            except OSError:
                if local_path == resolved:
                    return paper
        for key in ("pdf_url", "url", "source_page_url"):
            value = str(paper.get(key) or "")
            if value and (pdf_path.name in value or path_arxiv and arxiv_id_from_text(value) == path_arxiv):
                return paper
        if path_doi and doi_from_text(str(paper.get("doi") or paper.get("url") or "")) == path_doi:
            return paper
        if path_arxiv and path_arxiv == arxiv_id_from_text(" ".join(str(paper.get(key) or "") for key in ("title", "url", "pdf_url"))):
            return paper
        for attachment in paper.get("attachments", []) or []:
            if not isinstance(attachment, dict):
                continue
            attachment_text = " ".join(str(attachment.get(key) or "") for key in ("title", "path", "url"))
            if pdf_path.name and pdf_path.name in attachment_text:
                return paper
            if path_arxiv and path_arxiv == arxiv_id_from_text(attachment_text):
                return paper
            if path_doi and path_doi == doi_from_text(attachment_text):
                return paper
    for paper in review.get("papers", []):
        title_norm = normalize_title(paper.get("title", ""))
        if path_norm and title_norm and (path_norm in title_norm or title_norm in path_norm):
            return paper
    return None


def upsert_paper(review: dict[str, Any], paper_data: dict[str, Any], source: str = "manual") -> tuple[dict[str, Any], bool]:
    title = str(paper_data.get("title") or "").strip()
    if not title:
        raise ValueError("paper title is required")
    existing = find_matching_paper(review, paper_data)
    created = existing is None
    if existing is None:
        existing = {
            "id": next_paper_id(review),
            "title": title,
            "authors": [],
            "year": "",
            "venue": "",
            "url": "",
            "status": "unread",
            "reading_status": "unread",
            "tags": [],
            "notes": [],
            "annotations": [],
            "sources": [],
            "identity_aliases": [],
            "metadata_history": [],
            "external_ids": {},
            "review_ids": [],
            "created_at": now(),
        }
        review.setdefault("papers", []).append(existing)

    review_id = review_identifier(review)
    if review_id not in existing.setdefault("review_ids", []):
        existing["review_ids"].append(review_id)
    incoming_snapshot = {
        key: copy.deepcopy(value)
        for key, value in paper_data.items()
        if key not in {"notes", "annotations"} and value not in ("", None, [], {})
    }
    match_score, match_reason = paper_identity_match(existing, paper_data)
    for key in ("title", "year", "venue", "url", "doi", "abstract", "bibtex_key", "pdf_url", "view_type", "source_page_url", "local_pdf_path", "semantic_scholar_id", "item_type", "arxiv_id"):
        value = paper_data.get(key)
        if key == "title" and value and existing.get(key):
            cleaned_existing = clean_observed_paper_title(str(existing.get(key) or ""))
            cleaned_incoming = clean_observed_paper_title(str(value))
            if (
                cleaned_existing
                and cleaned_existing == cleaned_incoming
                and str(existing.get(key)) != cleaned_existing
            ):
                existing[key] = cleaned_existing
                continue
        if key in {"url", "pdf_url", "source_page_url"} and value and existing.get(key):
            current_url = urlparse(str(existing.get(key) or ""))
            incoming_url = urlparse(str(value))
            same_resource = (
                current_url.scheme == incoming_url.scheme
                and current_url.netloc == incoming_url.netloc
                and current_url.path == incoming_url.path
            )
            if same_resource and not current_url.query and incoming_url.query:
                existing[key] = str(value)
                continue
        replace_abbreviated = bool(
            value
            and existing.get(key)
            and source.startswith("zotero")
            and re.search(r"(?:…|\.{3}|\bet\s+al\.?\b)", str(existing.get(key)), re.I)
            and not re.search(r"(?:…|\.{3}|\bet\s+al\.?\b)", str(value), re.I)
        )
        if replace_abbreviated:
            existing.setdefault("metadata_history", []).append(
                {
                    "field": key,
                    "replaced": copy.deepcopy(existing.get(key)),
                    "authoritative": copy.deepcopy(value),
                    "source": source,
                    "time": now(),
                }
            )
            existing[key] = value
        elif value and not existing.get(key):
            existing[key] = value
        elif value and existing.get(key) and str(value) != str(existing.get(key)):
            conflict = {
                "field": key,
                "kept": copy.deepcopy(existing.get(key)),
                "incoming": copy.deepcopy(value),
                "source": source,
                "time": now(),
            }
            if not any(
                item.get("field") == key
                and item.get("incoming") == value
                and item.get("source") == source
                for item in existing.setdefault("metadata_history", [])
                if isinstance(item, dict)
            ):
                existing["metadata_history"].append(conflict)
            if key == "title" and str(value) not in existing.setdefault("identity_aliases", []):
                existing["identity_aliases"].append(str(value))
    authors = paper_data.get("authors")
    if isinstance(authors, str):
        authors = [item.strip() for item in re.split(r"\s+and\s+|;", authors) if item.strip()]
    existing_authors = existing.get("authors") or []
    abbreviated_authors = bool(
        existing_authors
        and re.search(
            r"(?:…|\.{3}|\bet\s+al\.?\b)",
            " ".join(str(author) for author in existing_authors),
            re.I,
        )
    )
    incoming_authors_complete = bool(
        authors
        and not re.search(
            r"(?:…|\.{3}|\bet\s+al\.?\b)",
            " ".join(str(author) for author in authors),
            re.I,
        )
    )
    if authors and not existing_authors:
        existing["authors"] = authors
    elif source.startswith("zotero") and abbreviated_authors and incoming_authors_complete:
        existing.setdefault("metadata_history", []).append(
            {
                "field": "authors",
                "replaced": copy.deepcopy(existing_authors),
                "authoritative": copy.deepcopy(authors),
                "source": source,
                "time": now(),
            }
        )
        existing["authors"] = authors
    tags = paper_data.get("tags") or []
    if isinstance(tags, str):
        tags = [item.strip() for item in re.split(r"[,;]", tags) if item.strip()]
    for tag in tags:
        if tag and tag not in existing.setdefault("tags", []):
            existing["tags"].append(tag)
    status = str(paper_data.get("status") or "").strip().lower()
    if status in {"cite", "maybe", "reject", "read", "unread"}:
        existing["status"] = status
        if status in {"cite", "maybe", "reject", "read"}:
            existing["reading_status"] = "read"
        elif status == "unread":
            existing["reading_status"] = "unread"
    for note in paper_data.get("notes", []) or []:
        if isinstance(note, dict) and note.get("text"):
            existing_note_texts = {str(existing_note.get("text", "")) for existing_note in existing.get("notes", []) if isinstance(existing_note, dict)}
            if str(note.get("text")) not in existing_note_texts:
                existing.setdefault("notes", []).append(note)
    external_ids = paper_data.get("external_ids") if isinstance(paper_data.get("external_ids"), dict) else {}
    for key, value in external_ids.items():
        if value and not existing.setdefault("external_ids", {}).get(str(key)):
            existing["external_ids"][str(key)] = str(value)
    extracted_semantic_id = semantic_scholar_id_from_text(paper_identity_text(paper_data))
    if extracted_semantic_id and not existing.setdefault("external_ids", {}).get("semantic_scholar"):
        existing["external_ids"]["semantic_scholar"] = extracted_semantic_id
    source_record = {
        "source": source,
        "time": now(),
        "review_id": review_id,
        "identity_match": {"score": round(match_score, 3), "reason": match_reason},
        "incoming_metadata": incoming_snapshot,
    }
    if paper_data.get("source_path"):
        source_record["path"] = str(paper_data["source_path"])
    existing.setdefault("sources", []).append(source_record)
    for provenance in paper_data.get("provenance", []) or []:
        append_paper_provenance(existing, provenance)
    if isinstance(paper_data.get("added_from"), dict):
        append_paper_provenance(existing, paper_data["added_from"])
        if not existing.get("added_from"):
            existing["added_from"] = paper_data["added_from"]
    existing["updated_at"] = now()
    return existing, created


def provenance_signature(provenance: dict[str, Any]) -> str:
    return json.dumps(
        {
            "kind": provenance.get("kind"),
            "round": provenance.get("round"),
            "query": provenance.get("query"),
            "source": provenance.get("source"),
            "search_session_id": provenance.get("search_session_id"),
            "review_id": provenance.get("review_id"),
            "web_session_id": provenance.get("web_session_id"),
        },
        sort_keys=True,
    )


def append_paper_provenance(paper: dict[str, Any], provenance: dict[str, Any]) -> None:
    if not provenance:
        return
    provenance = {key: value for key, value in provenance.items() if value not in (None, "")}
    existing = paper.setdefault("provenance", [])
    signatures = {provenance_signature(item) for item in existing if isinstance(item, dict)}
    signature = provenance_signature(provenance)
    if signature not in signatures:
        existing.append(provenance)


def paper_belongs_to_current_review(
    review: dict[str, Any],
    paper: dict[str, Any],
) -> bool:
    """Return whether a paper was collected or imported for this review session."""
    review_id = str(review.get("review_id") or "")
    if not review_id or not review.get("search_sessions"):
        return True
    has_membership_evidence = any(
        candidate.get("review_ids")
        or any(
            isinstance(record, dict) and record.get("review_id")
            for record in candidate.get("provenance", []) or []
        )
        or any(
            isinstance(source, dict) and source.get("review_id")
            for source in candidate.get("sources", []) or []
        )
        for candidate in review.get("papers", []) or []
        if isinstance(candidate, dict)
    )
    if not has_membership_evidence:
        return True
    if review_id in {
        str(value)
        for value in paper.get("review_ids", []) or []
    }:
        return True
    provenance_records = [
        item
        for item in paper.get("provenance", []) or []
        if isinstance(item, dict)
    ]
    if isinstance(paper.get("added_from"), dict):
        provenance_records.append(paper["added_from"])
    if any(
        str(record.get("review_id") or "") == review_id
        for record in provenance_records
    ):
        return True
    return any(
        str(source.get("review_id") or "") == review_id
        for source in paper.get("sources", []) or []
        if isinstance(source, dict)
    )


def current_review_papers(review: dict[str, Any]) -> list[dict[str, Any]]:
    # An observed search defines the strongest session boundary. Zotero live
    # snapshots may contain every library item, so their review_id stamps must
    # not expand a search-scoped review to unrelated historical collections.
    search_paper_ids = {
        str(paper_id)
        for episode in review.get("episodes", []) or []
        if isinstance(episode, dict)
        and str(episode.get("kind") or "") == "search"
        for paper_id in episode.get("paper_ids", []) or []
        if str(paper_id)
    }
    corpus_first = str(review.get("workflow_origin") or "") == "corpus_first"
    corpus_paper_ids = {
        str(paper_id)
        for corpus in review.get("folder_corpora", []) or []
        if corpus_first and isinstance(corpus, dict)
        for paper_id in corpus.get("paper_ids", []) or []
        if str(paper_id)
    }
    review_id = str(review.get("review_id") or "")
    for paper in review.get("papers", []) or []:
        if not isinstance(paper, dict):
            continue
        provenance_records = [
            record
            for record in paper.get("provenance", []) or []
            if isinstance(record, dict)
        ]
        if isinstance(paper.get("added_from"), dict):
            provenance_records.append(paper["added_from"])
        if any(
            str(record.get("kind") or "") == "search"
            and (not review_id or str(record.get("review_id") or "") == review_id)
            for record in provenance_records
        ):
            search_paper_ids.add(str(paper.get("id") or ""))
        if corpus_first and any(
            str(record.get("kind") or "") == "local_corpus"
            and (not review_id or str(record.get("review_id") or "") == review_id)
            for record in provenance_records
        ):
            corpus_paper_ids.add(str(paper.get("id") or ""))
    search_paper_ids.discard("")
    corpus_paper_ids.discard("")
    scoped_paper_ids = search_paper_ids | corpus_paper_ids
    if scoped_paper_ids:
        return [
            paper
            for paper in review.get("papers", []) or []
            if isinstance(paper, dict)
            and str(paper.get("id") or "") in scoped_paper_ids
        ]
    return [
        paper
        for paper in review.get("papers", []) or []
        if isinstance(paper, dict)
        and paper_belongs_to_current_review(review, paper)
    ]


def mark_paper(review: dict[str, Any], paper_ref: str, status: str, reason: str = "") -> dict[str, Any]:
    status = status.lower().strip()
    if status not in {"cite", "maybe", "reject", "read", "unread"}:
        raise ValueError("status must be cite, maybe, reject, read, or unread")
    paper = find_paper(review, paper_ref)
    if not paper:
        raise ValueError(f"paper not found: {paper_ref}")
    current_status = str(paper.get("status") or "unread")
    if status == "read":
        paper["reading_status"] = "read"
        if current_status not in {"cite", "maybe", "reject"}:
            paper["status"] = "read"
    elif status == "unread":
        paper["reading_status"] = "unread"
        paper["status"] = "unread"
    else:
        paper["status"] = status
        paper["reading_status"] = "read"
    paper["updated_at"] = now()
    if status in {"cite", "maybe", "reject", "read"}:
        paper["read_at"] = now()
    if reason:
        paper.setdefault("notes", []).append(
            {
                "time": now(),
                "kind": "reading-status" if status == "read" else "decision",
                "text": reason,
            }
        )
    append_review_event({"type": "paper_marked", "paper_id": paper.get("id"), "status": status, "reason": reason})
    return paper


def add_paper_note(review: dict[str, Any], paper_ref: str, note: str, kind: str = "note") -> dict[str, Any]:
    paper = find_paper(review, paper_ref)
    if not paper:
        raise ValueError(f"paper not found: {paper_ref}")
    paper.setdefault("notes", []).append({"time": now(), "kind": kind, "text": note})
    paper["updated_at"] = now()
    append_review_event({"type": "paper_note_added", "paper_id": paper.get("id"), "kind": kind})
    return paper


def parse_bibtex_entries(text: str) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for match in re.finditer(r"@\w+\s*\{\s*([^,]+),", text):
        start = match.start()
        next_match = re.search(r"\n@\w+\s*\{", text[match.end() :])
        end = match.end() + next_match.start() if next_match else len(text)
        block = text[start:end]
        entry: dict[str, Any] = {"bibtex_key": match.group(1).strip()}
        for field in ("title", "author", "year", "booktitle", "journal", "url", "doi", "abstract"):
            field_match = re.search(
                rf"\b{field}\s*=\s*(?:\{{((?:[^{{}}]|\{{[^{{}}]*\}})*)\}}|\"([^\"]*)\")",
                block,
                flags=re.IGNORECASE | re.DOTALL,
            )
            if field_match:
                value = field_match.group(1) if field_match.group(1) is not None else field_match.group(2)
                entry[field] = " ".join(value.replace("\n", " ").split()).strip("{}")
        if entry.get("author"):
            entry["authors"] = [item.strip() for item in re.split(r"\s+and\s+", entry["author"]) if item.strip()]
        if entry.get("booktitle") and not entry.get("venue"):
            entry["venue"] = entry["booktitle"]
        if entry.get("journal") and not entry.get("venue"):
            entry["venue"] = entry["journal"]
        if entry.get("title"):
            entries.append(entry)
    return entries


def parse_zotero_csv(path: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            lowered = {str(key or "").lower().strip(): value for key, value in row.items()}
            title = lowered.get("title") or lowered.get("publication title") or lowered.get("item title")
            if not title:
                continue
            entries.append(
                {
                    "title": title,
                    "authors": lowered.get("author") or lowered.get("creators") or "",
                    "year": lowered.get("year") or lowered.get("date") or "",
                    "venue": lowered.get("publication title") or lowered.get("conference name") or lowered.get("proceedings title") or "",
                    "url": lowered.get("url") or "",
                    "doi": lowered.get("doi") or "",
                    "abstract": lowered.get("abstract note") or lowered.get("abstract") or "",
                    "tags": lowered.get("manual tags") or lowered.get("automatic tags") or "",
                }
            )
    return entries


def parse_zotero_json(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data if isinstance(data, list) else data.get("items", []) if isinstance(data, dict) else []
    entries = []
    for item in items:
        payload = item.get("data", item) if isinstance(item, dict) else {}
        if not isinstance(payload, dict) or not payload.get("title"):
            continue
        creators = payload.get("creators") or []
        authors = []
        for creator in creators:
            if not isinstance(creator, dict):
                continue
            name = creator.get("name") or " ".join(part for part in [creator.get("firstName"), creator.get("lastName")] if part)
            if name:
                authors.append(name)
        entries.append(
            {
                "title": payload.get("title", ""),
                "authors": authors,
                "year": str(payload.get("date", ""))[:4],
                "venue": payload.get("publicationTitle") or payload.get("conferenceName") or payload.get("proceedingsTitle") or "",
                "url": payload.get("url", ""),
                "doi": payload.get("DOI", ""),
                "abstract": payload.get("abstractNote", ""),
                "tags": [tag.get("tag", "") for tag in payload.get("tags", []) if isinstance(tag, dict)],
            }
        )
    return entries


def import_zotero_export(review: dict[str, Any], path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix in {".bib", ".bibtex"}:
        entries = parse_bibtex_entries(path.read_text(encoding="utf-8", errors="replace"))
    elif suffix == ".csv":
        entries = parse_zotero_csv(path)
    elif suffix == ".json":
        entries = parse_zotero_json(path)
    else:
        raise ValueError("supported Zotero import formats: .bib, .bibtex, .csv, .json")

    created = 0
    updated = 0
    imported_ids = []
    for entry in entries:
        entry["source_path"] = str(path)
        paper, was_created = upsert_paper(review, entry, source="zotero_export")
        imported_ids.append(paper["id"])
        if was_created:
            created += 1
        else:
            updated += 1
    review["current_step"] = "organize_saved_papers"
    write_review_state(review)
    result = {"path": str(path), "read": len(entries), "created": created, "updated": updated, "paper_ids": imported_ids}
    append_review_event({"type": "zotero_imported", **result})
    return result


def paper_from_zotero_bridge_item(item: dict[str, Any]) -> dict[str, Any]:
    notes = []
    for note in item.get("notes", []):
        if isinstance(note, dict) and note.get("text"):
            notes.append({"time": now(), "kind": "zotero-note", "text": note["text"]})
    tags = list(item.get("tags", []))
    for collection in item.get("collections", []):
        collection_tag = f"collection:{collection}"
        if collection_tag not in tags:
            tags.append(collection_tag)
    return {
        "title": item.get("title", ""),
        "authors": item.get("authors", []),
        "year": item.get("year", ""),
        "venue": item.get("venue", ""),
        "url": item.get("url", ""),
        "doi": item.get("doi", ""),
        "abstract": item.get("abstract", ""),
        "item_type": item.get("item_type", ""),
        "tags": tags,
        "notes": notes,
        "zotero_key": item.get("zotero_key", ""),
        "zotero_item_id": item.get("zotero_item_id"),
        "attachments": item.get("attachments", []),
        "source_path": "zotero_local_db",
    }


def upsert_zotero_bridge_items(review: dict[str, Any], items: list[dict[str, Any]], source: str = "zotero_bridge") -> dict[str, Any]:
    created = 0
    updated = 0
    ids = []
    for item in items:
        paper_data = paper_from_zotero_bridge_item(item)
        paper, was_created = upsert_paper(review, paper_data, source=source)
        if paper_data.get("zotero_key"):
            paper["zotero_key"] = paper_data["zotero_key"]
        if paper_data.get("zotero_item_id"):
            paper["zotero_item_id"] = paper_data["zotero_item_id"]
        if paper_data.get("attachments"):
            paper["attachments"] = paper_data["attachments"]
        collection_categories = [
            str(tag).split(":", 1)[1].strip()
            for tag in paper_data.get("tags", []) or []
            if str(tag).casefold().startswith("collection:")
            and str(tag).split(":", 1)[1].strip()
            and not re.fullmatch(
                r"zotero-import-\d{8}-\d{6}(?:-\d+)?",
                str(tag).split(":", 1)[1].strip(),
                re.I,
            )
        ]
        if collection_categories:
            paper["literature_categories"] = list(
                dict.fromkeys(
                    list(paper.get("literature_categories") or [])
                    + collection_categories
                )
            )
        for note in paper_data.get("notes", []):
            note_text = note.get("text", "")
            existing_note_texts = {existing.get("text", "") for existing in paper.get("notes", []) if isinstance(existing, dict)}
            if note_text and note_text not in existing_note_texts:
                paper.setdefault("notes", []).append(note)
        ids.append(paper["id"])
        if was_created:
            created += 1
        else:
            updated += 1
    review["current_step"] = "organize_saved_papers"
    append_review_interaction_events(
        review,
        [
            {
                "type": "paper_upserted",
                "object_type": "paper",
                "object_id": str(item.get("key") or item.get("itemID") or item.get("title") or ""),
                "paper": item,
            }
            for item in items
        ],
        source="zotero",
        session_id=f"{source}-{datetime.now().strftime('%Y%m%dT%H%M%S')}",
    )
    write_review_state(review)
    result = {"read": len(items), "created": created, "updated": updated, "paper_ids": ids}
    append_review_event({"type": "zotero_bridge_items_upserted", **result})
    return result


def paper_signature(paper: dict[str, Any]) -> str:
    return normalize_title(paper.get("title", "")) or str(paper.get("id", ""))


def snapshot_zotero_export(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "path": str(path), "papers": [], "mtime": None}
    suffix = path.suffix.lower()
    try:
        if suffix in {".bib", ".bibtex"}:
            papers = parse_bibtex_entries(path.read_text(encoding="utf-8", errors="replace"))
        elif suffix == ".csv":
            papers = parse_zotero_csv(path)
        elif suffix == ".json":
            papers = parse_zotero_json(path)
        else:
            papers = []
    except Exception as error:
        return {"exists": True, "path": str(path), "papers": [], "mtime": path.stat().st_mtime, "error": str(error)}
    return {"exists": True, "path": str(path), "papers": papers, "mtime": path.stat().st_mtime}


def diff_zotero_snapshots(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    before_by_title = {paper_signature(paper): paper for paper in before.get("papers", []) if paper_signature(paper)}
    after_by_title = {paper_signature(paper): paper for paper in after.get("papers", []) if paper_signature(paper)}
    added_keys = [key for key in after_by_title if key not in before_by_title]
    removed_keys = [key for key in before_by_title if key not in after_by_title]
    changed = []
    for key, after_paper in after_by_title.items():
        before_paper = before_by_title.get(key)
        if before_paper and json.dumps(before_paper, sort_keys=True) != json.dumps(after_paper, sort_keys=True):
            changed.append({"before": before_paper, "after": after_paper})
    return {
        "added": [after_by_title[key] for key in added_keys],
        "removed": [before_by_title[key] for key in removed_keys],
        "changed": changed,
        "before_count": len(before_by_title),
        "after_count": len(after_by_title),
    }


def apply_zotero_diff(review: dict[str, Any], export_path: Path, diff: dict[str, Any]) -> dict[str, Any]:
    created = 0
    updated = 0
    for paper_data in diff.get("added", []):
        paper_data["source_path"] = str(export_path)
        _, was_created = upsert_paper(review, paper_data, source="zotero_monitor_added")
        created += 1 if was_created else 0
        updated += 0 if was_created else 1
    for change in diff.get("changed", []):
        paper_data = dict(change.get("after") or {})
        paper_data["source_path"] = str(export_path)
        _, was_created = upsert_paper(review, paper_data, source="zotero_monitor_changed")
        created += 1 if was_created else 0
        updated += 0 if was_created else 1
    interaction_events = []
    for action, items in (
        ("paper_added", diff.get("added", [])),
        ("paper_removed", diff.get("removed", [])),
    ):
        for item in items or []:
            interaction_events.append(
                {
                    "type": action,
                    "object_type": "paper",
                    "object_id": str(item.get("id") or item.get("title") or ""),
                    "artifact_refs": [str(export_path)],
                    "paper": item,
                }
            )
    for change in diff.get("changed", []) or []:
        after_item = change.get("after") or {}
        interaction_events.append(
            {
                "type": "paper_updated",
                "object_type": "paper",
                "object_id": str(after_item.get("id") or after_item.get("title") or ""),
                "artifact_refs": [str(export_path)],
                "before": change.get("before") or {},
                "after": after_item,
            }
        )
    append_review_interaction_events(
        review,
        interaction_events,
        source="zotero",
        session_id=f"zotero-export-{datetime.now().strftime('%Y%m%dT%H%M%S')}",
    )
    review["current_step"] = "organize_saved_papers"
    write_review_state(review)
    result = {
        "created": created,
        "updated": updated,
        "removed": len(diff.get("removed", [])),
        "added": len(diff.get("added", [])),
        "changed": len(diff.get("changed", [])),
    }
    append_review_event({"type": "zotero_monitor_diff_applied", "export_path": str(export_path), **result})
    return result


def extract_pdf_annotations(path: Path) -> dict[str, Any]:
    return extract_saved_pdf_annotations(path)


def import_pdf_annotations(review: dict[str, Any], path: Path, paper_ref: str = "") -> dict[str, Any]:
    paths = sorted(path.glob("*.pdf")) if path.is_dir() else [path]
    imported = []
    errors = []
    for pdf_path in paths:
        result = extract_pdf_annotations(pdf_path)
        if not result.get("ok"):
            errors.append(result)
            continue
        annotations = result.get("annotations", [])
        if not annotations:
            imported.append({"path": str(pdf_path), "annotations": 0, "paper_id": None})
            continue
        paper = find_paper_for_pdf_path(review, pdf_path, paper_ref)
        if not paper:
            paper, _ = upsert_paper(review, {"title": pdf_path.stem, "source_path": str(pdf_path)}, source="pdf")
        for annotation in annotations:
            annotation = attach_annotation_interpretation({"time": now(), "source_path": str(pdf_path), **annotation})
            paper.setdefault("annotations", []).append(annotation)
        paper["updated_at"] = now()
        imported.append({"path": str(pdf_path), "annotations": len(annotations), "paper_id": paper.get("id")})
    review["current_step"] = "close_reading"
    write_review_state(review)
    append_review_event({"type": "pdf_annotations_imported", "imported": imported, "errors": errors})
    return {"imported": imported, "errors": errors}


def snapshot_pdf_annotations(path: Path) -> dict[str, Any]:
    return snapshot_saved_pdf_annotations(path)


ZOTERO_ANNOTATION_TYPE_NAMES = {
    "1": "highlight",
    "2": "note",
    "3": "image",
    "4": "ink",
    "5": "underline",
}


def normalized_annotation_type(annotation: dict[str, Any]) -> str:
    raw = str(
        annotation.get("annotation_type")
        or annotation.get("type")
        or "annotation"
    ).strip().casefold()
    if raw in ZOTERO_ANNOTATION_TYPE_NAMES:
        return ZOTERO_ANNOTATION_TYPE_NAMES[raw]
    aliases = {
        "area": "image",
        "image annotation": "image",
        "freehand": "ink",
        "text": "highlight",
    }
    return aliases.get(raw, raw or "annotation")


def annotation_quoted_text(annotation: dict[str, Any]) -> str:
    return " ".join(
        str(
            annotation.get("quoted_text")
            or annotation.get("text")
            or annotation.get("highlighted_text")
            or ""
        ).split()
    )


def annotation_user_comment(annotation: dict[str, Any]) -> str:
    return " ".join(
        str(
            annotation.get("user_comment")
            or annotation.get("comment")
            or annotation.get("note")
            or ""
        ).split()
    )


def annotation_record_id(annotation: dict[str, Any]) -> str:
    stable_key = (
        annotation.get("zotero_annotation_key")
        or annotation.get("zotero_annotation_item_id")
        or annotation.get("annotation_id")
    )
    if stable_key:
        return str(stable_key)
    seed = json.dumps(
        {
            "source_path": annotation.get("source_path"),
            "page": annotation.get("page"),
            "type": normalized_annotation_type(annotation),
            "bounds": annotation.get("bounds") or annotation.get("position"),
            "quoted_text": annotation_quoted_text(annotation),
        },
        sort_keys=True,
    )
    return f"A-{hashlib.sha1(seed.encode('utf-8')).hexdigest()[:12]}"


def normalize_annotation_record(
    annotation: dict[str, Any],
    *,
    previous: dict[str, Any] | None = None,
) -> dict[str, Any]:
    record = dict(annotation)
    quoted_text = annotation_quoted_text(record)
    user_comment = annotation_user_comment(record)
    record["quoted_text"] = quoted_text
    record["user_comment"] = user_comment
    record.setdefault("text", quoted_text)
    record.setdefault("comment", user_comment)
    record["annotation_type"] = normalized_annotation_type(record)
    record_id = annotation_record_id(record)
    record["annotation_record_id"] = record_id
    prior_revision = int((previous or {}).get("revision") or (1 if previous else 0))
    current_revision = int(record.get("revision") or 0)
    revision = max(current_revision, prior_revision + 1, 1)
    record["revision"] = revision
    record["revision_id"] = f"{record_id}:r{revision}"
    if previous:
        prior_revision_id = str(
            previous.get("revision_id")
            or f"{record_id}:r{max(prior_revision, 1)}"
        )
        record["supersedes"] = list(
            dict.fromkeys(
                [
                    *(record.get("supersedes") or []),
                    prior_revision_id,
                ]
            )
        )
        record["revision_lineage"] = [
            *(previous.get("revision_lineage") or []),
            {
                "revision_id": prior_revision_id,
                "quoted_text": annotation_quoted_text(previous),
                "user_comment": annotation_user_comment(previous),
                "color": str(previous.get("color") or ""),
                "date_modified": str(previous.get("date_modified") or ""),
            },
        ][-20:]
    else:
        record.setdefault("supersedes", [])
        record.setdefault("revision_lineage", [])
    return record


def annotation_signature(annotation: dict[str, Any]) -> str:
    return json.dumps(
        {
            "page": annotation.get("page"),
            "type": normalized_annotation_type(annotation),
            "quoted_text": annotation_quoted_text(annotation),
            "user_comment": annotation_user_comment(annotation),
            "color": str(annotation.get("color") or ""),
        },
        sort_keys=True,
    )


def annotation_identity(annotation: dict[str, Any]) -> str:
    stable_key = (
        annotation.get("zotero_annotation_key")
        or annotation.get("zotero_annotation_item_id")
        or annotation.get("annotation_id")
    )
    if stable_key:
        return f"key:{stable_key}"
    bounds = annotation.get("bounds")
    if bounds:
        return json.dumps(
            {
                "source_path": annotation.get("source_path"),
                "page": annotation.get("page"),
                "type": annotation.get("type"),
                "bounds": bounds,
            },
            sort_keys=True,
        )
    return annotation_signature(annotation)


def remove_review_annotation(
    review: dict[str, Any],
    annotation: dict[str, Any],
    paper_ref: str = "",
) -> str:
    target_identity = annotation_identity(annotation)
    source_path = Path(str(annotation.get("source_path") or ""))
    preferred = find_paper_for_pdf_path(review, source_path, paper_ref) if str(source_path) else None
    candidates = [preferred] if preferred else []
    candidates.extend(paper for paper in review.get("papers", []) if paper is not preferred)
    for paper in candidates:
        if not paper:
            continue
        existing = [
            item
            for item in paper.get("annotations", [])
            if isinstance(item, dict)
        ]
        kept = [item for item in existing if annotation_identity(item) != target_identity]
        if len(kept) != len(existing):
            paper["annotations"] = kept
            paper["updated_at"] = now()
            return str(paper.get("id") or "")
    return ""


ANNOTATION_THEME_DEFINITIONS: dict[str, dict[str, Any]] = {
    "motivation/problem": {
        "target": "research problem motivation challenge limitation and gap",
        "concepts": {"problem framing", "evidence gap"},
        "anchors": {
            "challenge", "challenges", "problem", "problems", "limitation",
            "limitations", "gap", "gaps", "need", "difficult", "barrier",
        },
    },
    "CLI/chat interface": {
        "target": "CLI chat and conversational interfaces",
        "concepts": {"CLI/chat interfaces", "LLM interfaces"},
        "anchors": {
            "cli", "command line", "command-line", "chat interface",
            "conversational interface", "chatbot", "terminal interface",
        },
    },
    "human-AI collaboration": {
        "target": "human-AI collaboration teaming and mixed-initiative work",
        "concepts": {"human-AI collaboration"},
        "anchors": {
            "human-ai collaboration", "human ai collaboration",
            "human-agent collaboration", "mixed-initiative", "human-ai team",
            "human ai team", "co-creation",
        },
    },
    "existing GUI/app handoff": {
        "target": "existing GUI application and external-tool handoff",
        "concepts": {"existing app handoff", "GUI agents"},
        "anchors": {
            "external app", "external tool", "existing application",
            "app handoff", "application handoff", "cross-application",
            "graphical user interface", "shared workspace",
        },
    },
    "interaction history": {
        "target": "interaction history trajectories over time and longitudinal interaction traces",
        "concepts": {"interaction history"},
        "anchors": {
            "interaction history", "interaction histories", "interaction trace",
            "interaction trajectory", "interaction memory", "longitudinal interaction",
            "multi-round interaction", "event history",
        },
    },
    "workflow provenance": {
        "target": "workflow provenance activity provenance workflow traces and audit trails",
        "concepts": {"workflow provenance"},
        "anchors": {
            "workflow provenance", "provenance", "activity provenance",
            "workflow trace", "workflow traces", "audit trail", "data lineage",
        },
    },
    "evaluation/method": {
        "target": "evaluation method experiment user study and benchmark",
        "concepts": {"method evidence"},
        "anchors": {
            "user study", "experiment", "evaluation", "participants", "survey",
            "benchmark", "interview", "analysis", "method", "methodology",
        },
    },
    "software engineering": {
        "target": "software engineering programming and coding agents",
        "concepts": {"software engineering agents"},
        "anchors": {
            "software engineering", "programming agent", "coding agent",
            "developer agent", "code generation", "program synthesis",
        },
    },
}
ANNOTATION_INTERPRETATION_VERSION = 3


def annotation_text(annotation: dict[str, Any]) -> str:
    """Return searchable annotation content while preserving source/comment fields."""
    return " ".join(
        value
        for value in (
            annotation_quoted_text(annotation),
            annotation_user_comment(annotation),
        )
        if value
    ).strip()


def annotation_claim_candidate(text: str, limit: int = 360) -> str:
    """Extract a bounded proposition without inventing content beyond the passage."""
    cleaned = " ".join(str(text or "").split()).strip()
    if not cleaned:
        return ""
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?。！？])\s+", cleaned)
        if sentence.strip()
    ]
    selected = []
    for sentence in sentences or [cleaned]:
        if len(sentence) < 18 and not selected:
            continue
        selected.append(sentence)
        if len(" ".join(selected)) >= 180 or len(selected) >= 2:
            break
    return compact_text(" ".join(selected) or cleaned, limit)


def annotation_evidence_kind(text: str, themes: list[str]) -> str:
    normalized = " ".join(str(text or "").lower().split())
    if "evaluation/method" in themes:
        if re.search(r"\b(?:result|results|found|finding|findings|rating|ratings)\b", normalized) or any(
            marker in normalized for marker in ("mean =", "m =")
        ):
            return "empirical_finding"
        return "method_or_evaluation"
    if re.search(r"\b(?:limitation|limitations|however|tradeoff|tradeoffs)\b", normalized) or "trade-off" in normalized:
        return "limitation_or_tension"
    if re.search(
        r"\b(?:introduce|introduces|introduced|present|presents|presented|"
        r"propose|proposes|proposed|system|systems|environment|environments|"
        r"framework|frameworks)\b",
        normalized,
    ):
        return "system_or_approach"
    if "motivation/problem" in themes:
        return "problem_or_motivation"
    if any(theme in themes for theme in ("workflow provenance", "interaction history")):
        return "mechanism_or_concept"
    return "descriptive_passage"


def annotation_anchor_matches(text: str, anchors: set[str]) -> list[str]:
    normalized = " ".join(str(text or "").lower().split())
    return sorted(
        anchor
        for anchor in anchors
        if re.search(
            rf"(?<![a-z0-9]){re.escape(anchor)}(?![a-z0-9])",
            normalized,
        )
    )


def interpret_annotation(annotation: dict[str, Any]) -> dict[str, Any]:
    text = annotation_text(annotation)
    quoted_text = annotation_quoted_text(annotation)
    user_comment = annotation_user_comment(annotation)
    normalized_text = " ".join(text.lower().split())
    concepts = set(extract_concepts(text))
    themes = []
    theme_reasoning = {}
    for theme, definition in ANNOTATION_THEME_DEFINITIONS.items():
        relation = classify_semantic_relation(str(definition["target"]), text)
        concept_match = bool(concepts & set(definition["concepts"]))
        anchor_matches = annotation_anchor_matches(
            normalized_text,
            definition.get("anchors", set()),
        )
        semantic_similarity = float(relation["semantic_similarity"])
        if anchor_matches or (
            concept_match and semantic_similarity >= 0.42
        ) or (
            relation["relation"] == "direct"
            and semantic_similarity >= 0.62
        ):
            themes.append(theme)
            theme_reasoning[theme] = {
                "concept_match": concept_match,
                "anchor_matches": anchor_matches,
                **relation,
            }
    claim_candidate = annotation_claim_candidate(quoted_text)
    evidence_kind = annotation_evidence_kind(quoted_text, themes)
    if not text:
        summary = f"{annotation.get('type', 'annotation')} saved on page {annotation.get('page', '?')}; no extractable text was available."
    elif not quoted_text and user_comment:
        summary = f"User comment: {compact_text(user_comment, 320)}"
    else:
        summary = claim_candidate or compact_text(quoted_text, 320)
    return {
        "themes": themes,
        "summary": summary,
        "claim_candidate": claim_candidate,
        "evidence_kind": evidence_kind,
        "scope_limit": "Interpret only within the setting and claim expressed by this saved passage.",
        "quoted_text_available": bool(quoted_text),
        "user_comment_available": bool(user_comment),
        "theme_reasoning": theme_reasoning,
        "analysis_source": "shared_semantic_theme_classifier",
        "analysis_version": ANNOTATION_INTERPRETATION_VERSION,
    }


def resolved_annotation_interpretation(annotation: dict[str, Any]) -> dict[str, Any]:
    current = annotation.get("interpretation") if isinstance(annotation.get("interpretation"), dict) else {}
    inferred = interpret_annotation(annotation)
    current_themes = [str(theme) for theme in current.get("themes", []) or [] if str(theme).strip()]
    current_is_stale_classifier_output = (
        current.get("analysis_source") == "shared_semantic_theme_classifier"
        and int(current.get("analysis_version") or 0) < ANNOTATION_INTERPRETATION_VERSION
    )
    if current_themes and not current_is_stale_classifier_output:
        return current
    if not current_is_stale_classifier_output and not inferred.get("themes"):
        return current or inferred
    annotation["interpretation"] = inferred
    return inferred


def attach_annotation_interpretation(
    annotation: dict[str, Any],
    *,
    previous: dict[str, Any] | None = None,
) -> dict[str, Any]:
    record = normalize_annotation_record(annotation, previous=previous)
    if not record.get("interpretation") or previous:
        record["interpretation"] = interpret_annotation(record)
    return record


def annotation_page_counts(annotations: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for annotation in annotations:
        page = annotation.get("page")
        if page in (None, ""):
            continue
        page_key = str(page)
        counts[page_key] = counts.get(page_key, 0) + 1
    return counts


def set_annotation_color_semantics(
    review: dict[str, Any],
    colors: list[str],
    *,
    meanings: dict[str, str] | None = None,
    statement: str = "",
    equal_importance: bool = False,
) -> dict[str, Any]:
    """Persist the user's color convention as explicit review evidence."""
    observed_colors = list(dict.fromkeys(str(color).strip() for color in colors if color))
    normalized_meanings = {
        str(color).strip(): " ".join(str(meaning).split())
        for color, meaning in (meanings or {}).items()
        if str(color).strip() and str(meaning).strip()
    }
    record = {
        "status": "uniform" if equal_importance else "defined",
        "meanings": normalized_meanings,
        "observed_colors": observed_colors,
        "statement": " ".join(statement.split()),
        "equal_importance": bool(equal_importance),
        "updated_at": now(),
    }
    review["annotation_color_semantics"] = record
    for paper in review.get("papers", []) or []:
        for annotation in paper.get("annotations", []) or []:
            color = str(annotation.get("color") or "").strip()
            if color not in observed_colors:
                continue
            annotation["color_semantics"] = {
                "meaning": normalized_meanings.get(color, "equal importance" if equal_importance else ""),
                "policy_status": record["status"],
                "policy_updated_at": record["updated_at"],
            }
    observation_key = f"{review.get('review_id') or ''}:{record['updated_at']}"
    observation_id = f"O-color-{hashlib.sha1(observation_key.encode('utf-8')).hexdigest()[:12]}"
    content = (
        "User stated that annotation colors have equal importance and no special meaning."
        if equal_importance
        else f"User defined annotation color meanings: {record['statement'] or normalized_meanings}."
    )
    explicit = semantic_observation(
        observation_id,
        "explicit",
        content,
        source_basis="user_statement",
        confidence=1.0,
        observation_type="annotation_color_semantics",
        semantic_role="annotation_interpretation_convention",
        color_semantics=record,
    )
    observations = [
        observation
        for observation in review.get("semantic_observations", []) or []
        if isinstance(observation, dict)
        and observation.get("observation_type") != "annotation_color_semantics"
    ]
    review["semantic_observations"] = apply_explicit_precedence(
        [*observations, explicit]
    )
    return record


def page_sort_key(value: str) -> tuple[int, Any]:
    text = str(value)
    return (0, int(text)) if text.isdigit() else (1, text)


def diff_pdf_annotation_snapshots(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    return diff_saved_pdf_snapshots(before, after)


def apply_pdf_annotation_diff(review: dict[str, Any], diff: dict[str, Any], paper_ref: str = "") -> dict[str, Any]:
    added_count = 0
    removed_count = 0
    updated_count = 0
    paper_ids: list[str] = []
    per_paper: dict[str, int] = {}
    updates = [item for item in diff.get("updated", []) if isinstance(item, dict)]
    update_before_by_after_identity = {
        annotation_identity(item.get("after") or {}): item.get("before") or {}
        for item in updates
        if isinstance(item.get("after"), dict)
    }
    stored_after_by_identity: dict[str, dict[str, Any]] = {}
    for annotation in diff.get("removed", []):
        removed_paper_id = remove_review_annotation(review, annotation, paper_ref)
        if removed_paper_id:
            removed_count += 1
            paper_ids.append(removed_paper_id)
    for update in updates:
        removed_paper_id = remove_review_annotation(review, update.get("before") or {}, paper_ref)
        if removed_paper_id:
            paper_ids.append(removed_paper_id)
    additions = list(diff.get("added", [])) + [item.get("after") or {} for item in updates]
    for annotation in additions:
        source_path = Path(str(annotation.get("source_path", "")))
        paper = find_paper_for_pdf_path(review, source_path, paper_ref)
        if not paper:
            paper, _ = upsert_paper(review, {"title": source_path.stem, "source_path": str(source_path)}, source="pdf_monitor")
        if not paper.get("local_pdf_path") and source_path.exists():
            paper["local_pdf_path"] = str(source_path)
        candidate_annotation = attach_annotation_interpretation(
            {"time": now(), **annotation},
            previous=update_before_by_after_identity.get(annotation_identity(annotation)),
        )
        existing_identities = {
            annotation_identity(existing)
            for existing in paper.get("annotations", [])
            if isinstance(existing, dict)
        }
        if annotation_identity(candidate_annotation) in existing_identities:
            continue
        paper.setdefault("annotations", []).append(candidate_annotation)
        stored_after_by_identity[annotation_identity(annotation)] = candidate_annotation
        paper["updated_at"] = now()
        added_count += 1
        paper_id = str(paper.get("id") or "")
        if paper_id:
            paper_ids.append(paper_id)
            per_paper[paper_id] = per_paper.get(paper_id, 0) + 1
    updated_count = sum(1 for item in updates if item.get("after"))
    added_count = max(0, added_count - updated_count)
    interaction_events = []
    for action, annotations in (
        ("annotation_added", diff.get("added", [])),
        ("annotation_removed", diff.get("removed", [])),
    ):
        for annotation in annotations or []:
            interaction_events.append({"type": action, "object_type": "annotation", "annotation": annotation})
    for update in updates:
        normalized_after = stored_after_by_identity.get(
            annotation_identity(update.get("after") or {}),
            normalize_annotation_record(
                update.get("after") or {},
                previous=update.get("before") or {},
            ),
        )
        interaction_events.append(
            {
                "type": "annotation_updated",
                "object_type": "annotation",
                "before": update.get("before") or {},
                "after": normalized_after,
                "revision_id": normalized_after.get("revision_id"),
                "supersedes": normalized_after.get("supersedes", []),
            }
        )
    append_review_interaction_events(
        review,
        interaction_events,
        source="pdf",
        session_id=str(diff.get("session_id") or f"pdf-{datetime.now().strftime('%Y%m%dT%H%M%S')}"),
    )
    review["current_step"] = "close_reading"
    write_review_state(review)
    added_annotations = [annotation for annotation in additions if isinstance(annotation, dict)]
    page_counts = annotation_page_counts(added_annotations)
    result = {
        "added_annotations": added_count,
        "updated_annotations": updated_count,
        "removed_annotations": removed_count,
        "errors": len(diff.get("errors", [])),
        "paper_ids": sorted(set(paper_ids)),
        "annotations_by_paper": per_paper,
        "pages_touched": sorted(page_counts, key=page_sort_key),
        "page_annotation_counts": page_counts,
    }
    append_review_event({"type": "pdf_annotation_monitor_diff_applied", **result})
    return result


def zotero_annotation_parent_match(
    candidate: dict[str, Any],
    annotation: dict[str, Any],
) -> tuple[int, str]:
    score = 0
    basis = ""
    parent_id = annotation.get("zotero_parent_item_id")
    if parent_id is not None and str(candidate.get("zotero_item_id", "")) == str(parent_id):
        score, basis = 100, "zotero_parent_item_id"
    parent_title = normalize_title(str(annotation.get("zotero_parent_title") or ""))
    candidate_title = normalize_title(str(candidate.get("title") or ""))
    if parent_title and candidate_title and (
        parent_title == candidate_title
        or parent_title in candidate_title
        or candidate_title in parent_title
    ) and score < 50:
        score, basis = 50, "normalized_title"
    parent_doi = doi_from_text(
        str(annotation.get("zotero_parent_doi") or annotation.get("zotero_parent_url") or "")
    )
    candidate_doi = doi_from_text(
        " ".join(str(candidate.get(key) or "") for key in ("doi", "url", "pdf_url"))
    )
    if parent_doi and parent_doi == candidate_doi and score < 90:
        score, basis = 90, "doi"
    parent_arxiv = arxiv_id_from_text(
        str(annotation.get("zotero_parent_url") or annotation.get("zotero_parent_title") or "")
    )
    candidate_arxiv = arxiv_id_from_text(
        " ".join(
            str(candidate.get(key) or "")
            for key in ("title", "url", "pdf_url", "local_pdf_path")
        )
    )
    if parent_arxiv and parent_arxiv == candidate_arxiv and score < 90:
        score, basis = 90, "arxiv_id"
    if score:
        if candidate.get("zotero_item_id") or candidate.get("zotero_key"):
            score += 20
        if candidate.get("local_pdf_path") or candidate.get("attachments"):
            score += 10
        if candidate.get("status") in {"cite", "maybe"}:
            score += 5
    return score, basis


def reconcile_unmatched_zotero_annotations(
    review: dict[str, Any],
    *,
    max_items: int = 25,
    time_budget_seconds: float = 0.2,
) -> dict[str, Any]:
    """Reattach unmatched Zotero evidence without delaying normal checkpoints."""
    started = time.monotonic()
    unmatched = [
        annotation
        for annotation in review.get("unmatched_zotero_pdf_annotations", []) or []
        if isinstance(annotation, dict)
    ]
    retained: list[dict[str, Any]] = []
    matched_ids: list[str] = []
    matched_records: list[tuple[str, dict[str, Any]]] = []
    processed = 0
    for annotation in unmatched:
        if processed >= max_items or time.monotonic() - started >= time_budget_seconds:
            retained.append(annotation)
            continue
        processed += 1
        paper = None
        best_score = 0
        best_basis = ""
        for candidate in review.get("papers", []) or []:
            if not isinstance(candidate, dict):
                continue
            score, basis = zotero_annotation_parent_match(candidate, annotation)
            if score > best_score:
                paper, best_score, best_basis = candidate, score, basis
        if not paper or best_score < 50:
            retained.append(annotation)
            continue
        record = normalize_annotation_record(annotation)
        record["reconciled_from_unmatched"] = True
        record["reconciled_at"] = now()
        record["paper_match"] = {
            "paper_id": str(paper.get("id") or ""),
            "basis": best_basis,
            "score": best_score,
        }
        identities = {
            annotation_identity(existing)
            for existing in paper.get("annotations", []) or []
            if isinstance(existing, dict)
        }
        if annotation_identity(record) not in identities:
            paper.setdefault("annotations", []).append(record)
            paper["updated_at"] = now()
            if paper.get("id"):
                paper_id = str(paper["id"])
                matched_ids.append(paper_id)
                matched_records.append((paper_id, record))
    review["unmatched_zotero_pdf_annotations"] = retained
    return {
        "processed": processed,
        "matched": len(matched_ids),
        "paper_ids": list(dict.fromkeys(matched_ids)),
        "annotations_by_paper": {
            paper_id: sum(1 for matched_paper_id, _record in matched_records if matched_paper_id == paper_id)
            for paper_id in dict.fromkeys(matched_ids)
        },
        "annotation_pages_by_paper": {
            paper_id: sorted(
                {
                    str(record.get("page"))
                    for matched_paper_id, record in matched_records
                    if matched_paper_id == paper_id and record.get("page") not in (None, "")
                },
                key=page_sort_key,
            )
            for paper_id in dict.fromkeys(matched_ids)
        },
        "annotation_colors_by_paper": {
            paper_id: list(
                dict.fromkeys(
                    str(record.get("color") or "")
                    for matched_paper_id, record in matched_records
                    if matched_paper_id == paper_id and record.get("color")
                )
            )
            for paper_id in dict.fromkeys(matched_ids)
        },
        "annotation_types_by_paper": {
            paper_id: list(
                dict.fromkeys(
                    normalized_annotation_type(record)
                    for matched_paper_id, record in matched_records
                    if matched_paper_id == paper_id
                )
            )
            for paper_id in dict.fromkeys(matched_ids)
        },
        "annotation_comment_counts_by_paper": {
            paper_id: sum(
                1
                for matched_paper_id, record in matched_records
                if matched_paper_id == paper_id and annotation_user_comment(record)
            )
            for paper_id in dict.fromkeys(matched_ids)
        },
        "remaining": len(retained),
        "elapsed_ms": round((time.monotonic() - started) * 1000, 1),
    }


def apply_zotero_pdf_annotation_diff(review: dict[str, Any], diff: dict[str, Any]) -> dict[str, Any]:
    added_count = 0
    removed_count = 0
    updated_count = 0
    unmatched = 0
    unmatched_items = []
    paper_ids: list[str] = []
    per_paper: dict[str, int] = {}
    pages_by_paper: dict[str, list[str]] = {}
    colors_by_paper: dict[str, list[str]] = {}
    types_by_paper: dict[str, list[str]] = {}
    comments_by_paper: dict[str, int] = {}
    stored_after_by_identity: dict[str, dict[str, Any]] = {}

    reconciliation = reconcile_unmatched_zotero_annotations(review)
    paper_ids.extend(reconciliation.get("paper_ids", []) or [])
    for paper_id, count in (reconciliation.get("annotations_by_paper", {}) or {}).items():
        per_paper[str(paper_id)] = int(per_paper.get(str(paper_id)) or 0) + int(count or 0)
    for target, source_key in (
        (pages_by_paper, "annotation_pages_by_paper"),
        (colors_by_paper, "annotation_colors_by_paper"),
        (types_by_paper, "annotation_types_by_paper"),
    ):
        for paper_id, values in (reconciliation.get(source_key, {}) or {}).items():
            target[str(paper_id)] = list(
                dict.fromkeys(list(target.get(str(paper_id), []) or []) + list(values or []))
            )
    for paper_id, count in (
        reconciliation.get("annotation_comment_counts_by_paper", {}) or {}
    ).items():
        comments_by_paper[str(paper_id)] = int(
            comments_by_paper.get(str(paper_id)) or 0
        ) + int(count or 0)

    updates = [item for item in diff.get("updated", []) if isinstance(item, dict)]
    update_before_by_after_identity = {
        annotation_identity(item.get("after") or {}): item.get("before") or {}
        for item in updates
        if isinstance(item.get("after"), dict)
    }
    for annotation in diff.get("removed", []):
        removed_paper_id = remove_review_annotation(review, annotation)
        if removed_paper_id:
            removed_count += 1
            paper_ids.append(removed_paper_id)
    for update in updates:
        removed_paper_id = remove_review_annotation(review, update.get("before") or {})
        if removed_paper_id:
            paper_ids.append(removed_paper_id)

    additions = list(diff.get("added", [])) + [item.get("after") or {} for item in updates]
    for annotation in additions:
        explicit_paper_id = str(annotation.get("paper_id") or "")
        paper = find_paper(review, explicit_paper_id) if explicit_paper_id else None
        best_score = 200 if paper else 0
        for candidate in review.get("papers", []):
            score, _basis = zotero_annotation_parent_match(candidate, annotation)
            if score > best_score:
                paper = candidate
                best_score = score
        if not paper:
            unmatched += 1
            unmatched_items.append(attach_annotation_interpretation({"time": now(), **annotation}))
            continue
        existing_signatures = {
            annotation_signature(existing)
            for existing in paper.get("annotations", [])
            if isinstance(existing, dict)
        }
        previous_annotation = update_before_by_after_identity.get(annotation_identity(annotation))
        candidate_annotation = attach_annotation_interpretation(
            {"time": now(), **annotation},
            previous=previous_annotation,
        )
        if annotation_signature(candidate_annotation) not in existing_signatures:
            paper.setdefault("annotations", []).append(candidate_annotation)
            paper["updated_at"] = now()
            added_count += 1
            paper_id = str(paper.get("id") or "")
            if paper_id:
                paper_ids.append(paper_id)
                per_paper[paper_id] = per_paper.get(paper_id, 0) + 1
                page = str(candidate_annotation.get("page") or "").strip()
                color = str(candidate_annotation.get("color") or "").strip()
                annotation_type = normalized_annotation_type(candidate_annotation)
                if page:
                    pages_by_paper.setdefault(paper_id, []).append(page)
                if color:
                    colors_by_paper.setdefault(paper_id, []).append(color)
                if annotation_type:
                    types_by_paper.setdefault(paper_id, []).append(annotation_type)
                if annotation_user_comment(candidate_annotation):
                    comments_by_paper[paper_id] = comments_by_paper.get(paper_id, 0) + 1
                stored_after_by_identity[annotation_identity(annotation)] = candidate_annotation
    updated_count = sum(1 for item in updates if item.get("after"))
    added_count = max(0, added_count - updated_count)
    if unmatched_items:
        existing_signatures = {
            annotation_signature(existing)
            for existing in review.get("unmatched_zotero_pdf_annotations", [])
            if isinstance(existing, dict)
        }
        for annotation in unmatched_items:
            if annotation_signature(annotation) not in existing_signatures:
                review.setdefault("unmatched_zotero_pdf_annotations", []).append(annotation)
    review["current_step"] = "close_reading"
    write_review_state(review)
    interaction_events = []
    for action, annotations in (
        ("annotation_added", diff.get("added", [])),
        ("annotation_removed", diff.get("removed", [])),
    ):
        for annotation in annotations or []:
            interaction_events.append({"type": action, "object_type": "annotation", "annotation": annotation})
    for update in updates:
        normalized_after = stored_after_by_identity.get(
            annotation_identity(update.get("after") or {}),
            normalize_annotation_record(
                update.get("after") or {},
                previous=update.get("before") or {},
            ),
        )
        interaction_events.append(
            {
                "type": "annotation_updated",
                "object_type": "annotation",
                "before": update.get("before") or {},
                "after": normalized_after,
                "revision_id": normalized_after.get("revision_id"),
                "supersedes": normalized_after.get("supersedes", []),
            }
        )
    append_review_interaction_events(
        review,
        interaction_events,
        source="zotero_pdf",
        session_id=str(diff.get("session_id") or f"zotero-pdf-{datetime.now().strftime('%Y%m%dT%H%M%S')}"),
    )
    added_annotations = [annotation for annotation in additions if isinstance(annotation, dict)]
    page_counts = annotation_page_counts(added_annotations)
    result = {
        "added_annotations": added_count,
        "updated_annotations": updated_count,
        "unmatched_annotations": unmatched,
        "stored_unmatched_annotations": len(unmatched_items),
        "removed_annotations": removed_count,
        "paper_ids": sorted(set(paper_ids)),
        "annotations_by_paper": per_paper,
        "annotation_pages_by_paper": {
            paper_id: sorted(set(pages), key=page_sort_key)
            for paper_id, pages in pages_by_paper.items()
        },
        "annotation_colors_by_paper": {
            paper_id: list(dict.fromkeys(colors))
            for paper_id, colors in colors_by_paper.items()
        },
        "annotation_types_by_paper": {
            paper_id: list(dict.fromkeys(types))
            for paper_id, types in types_by_paper.items()
        },
        "annotation_comment_counts_by_paper": comments_by_paper,
        "pages_touched": sorted(page_counts, key=page_sort_key),
        "page_annotation_counts": page_counts,
        "reconciled_unmatched_annotations": reconciliation["matched"],
        "reconciliation_elapsed_ms": reconciliation["elapsed_ms"],
    }
    append_review_event({"type": "zotero_pdf_annotation_diff_applied", **result})
    return result


def text_from_event(event: dict[str, Any]) -> str:
    return " | ".join(
        str(event.get(key, ""))
        for key in ("title", "text", "label", "nearbyText", "visibleText", "url")
        if event.get(key)
    )


def is_search_or_listing_url(url: str) -> bool:
    lower = url.lower()
    search_markers = [
        "scholar.google.com/scholar?",
        "google.com/search?",
        "google.com/sorry/",
        "about:blank",
        "__cf_chl_rt_tk",
        "/search?",
        "semanticscholar.org/search",
        "dl.acm.org/action/doSearch",
    ]
    return any(marker in lower for marker in search_markers)


def event_target_url(event: dict[str, Any]) -> str:
    href = str(event.get("href") or "").strip()
    if href.startswith(("http://", "https://")):
        return href
    return str(event.get("url") or "").strip()


def text_suggests_pdf(event: dict[str, Any]) -> bool:
    text = " ".join(
        str(event.get(key, ""))
        for key in ("text", "label", "nearbyText", "title")
        if event.get(key)
    ).lower()
    return bool(re.search(r"(^|\s|\|)\[?\s*pdf\s*\]?", text)) or "view pdf" in text or "download pdf" in text


def is_browser_interstitial_event(event: dict[str, Any]) -> bool:
    text = text_from_event(event).lower()
    fragments = [
        "security check required",
        "detected unusual activity",
        "enable javascript and cookies",
        "verification successful",
        "checking your browser",
        "just a moment",
        "cloudflare",
        "__cf_chl_rt_tk",
    ]
    return any(fragment in text for fragment in fragments)


def is_pdf_url(url: str) -> bool:
    parsed = urlparse(url)
    lower_host = parsed.netloc.lower()
    lower_path = unquote(parsed.path.lower())
    lower_query = parsed.query.lower()
    if lower_path.endswith(".pdf"):
        return True
    if "/pdf/" in lower_path or lower_path.endswith("/pdf"):
        return True
    if "pdf" in lower_query and any(host in lower_host for host in ("scholar.google", "dl.acm.org", "semanticscholar.org")):
        return True
    if lower_host == "arxiv.org" and lower_path.startswith("/pdf/"):
        return True
    if "dl.acm.org" in lower_host and "/doi/pdf/" in lower_path:
        return True
    if "semanticscholar.org" in lower_host and "/paper/" in lower_path and "pdf" in lower_query:
        return True
    if "semanticscholar.org" in lower_host and lower_path.startswith("/reader/"):
        return True
    return False


def is_semantic_scholar_error_event(event: dict[str, Any]) -> bool:
    text = text_from_event(event).lower()
    return (
        "semanticscholar.org" in text
        and "our servers are having a bit of trouble" in text
        and "error: 405" in text
    )


def is_probably_hash(value: str) -> bool:
    return bool(re.fullmatch(r"[a-f0-9]{20,}", value.strip().lower()))


def remove_pdf_prefix(title: str) -> str:
    return re.sub(r"^\s*\[?\s*pdf\s*\]?\s*", "", title, flags=re.IGNORECASE).strip(" -:")


def is_pdf_badge_or_provider_text(value: str) -> bool:
    low = " ".join(str(value or "").lower().split()).strip()
    if not low:
        return True
    if low in {"pdf", "[pdf]", "pdf arxiv.org", "arxiv.org", "techrxiv.org", "researchgate.net", "acm.org", "ssrn.com"}:
        return True
    if re.fullmatch(r"\[?\s*pdf\s*\]?\s*(?:[\w.-]+\.[a-z]{2,})?", low):
        return True
    return False


def title_from_pdf_url(url: str) -> str:
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    path = unquote(parsed.path.strip("/"))
    if host == "arxiv.org" and path.startswith("pdf/"):
        arxiv_id = path.removeprefix("pdf/").removesuffix(".pdf")
        return f"arXiv PDF {arxiv_id}".strip()
    if "ssrn.com" in host and re.search(r"(abstractid|abstract_id)=", parsed.query, flags=re.IGNORECASE):
        match = re.search(r"(?:abstractid|abstract_id)=(\d+)", parsed.query, flags=re.IGNORECASE)
        if match:
            return f"SSRN PDF {match.group(1)}"
    filename = Path(path).name
    if filename.lower().endswith(".pdf"):
        filename = filename[:-4]
    if is_probably_hash(filename):
        return ""
    title = filename.replace("_", " ").replace("-", " ").strip()
    return clean_observed_paper_title(title, url)


def title_candidates_from_text(value: str, url: str = "") -> list[str]:
    candidates = []
    if not isinstance(value, str):
        return candidates
    chunks = [chunk.strip() for chunk in re.split(r"\s{2,}|\|", value) if chunk.strip()]
    for chunk in chunks:
        if is_pdf_badge_or_provider_text(chunk):
            continue
        cleaned = clean_observed_paper_title(chunk, url)
        if cleaned and cleaned not in candidates:
            candidates.append(cleaned)
    return candidates


def clean_observed_paper_title(title: str, url: str = "") -> str:
    title = " ".join(str(title or "").split()).strip()
    title = remove_pdf_prefix(title)
    title = re.sub(
        r"\s*(?:Import to Zotero|Queued for Zotero|Remove from queue)\s*$",
        "",
        title,
        flags=re.IGNORECASE,
    ).strip()
    title = re.sub(r"^(?:arxiv\.org|techrxiv\.org|researchgate\.net|acm\.org|ssrn\.com)\s+", "", title, flags=re.IGNORECASE).strip()
    title = re.split(r"\s+[A-Z]{1,3}\s+[A-Z][A-Za-z'’-]+,\s+", title, maxsplit=1)[0].strip()
    for suffix in (
        "- Google Scholar",
        "| ACM Digital Library",
        "| SpringerLink",
        "| Semantic Scholar",
        "| arXiv.org",
        "- arXiv",
    ):
        title = title.replace(suffix, "").strip()
    title = re.sub(r"^\[\d{4}\.\d{4,5}\]\s*", "", title).strip()
    if title.startswith(("http://", "https://")) or not title:
        return ""
    if len(title) < 8:
        return ""
    title_stem = title[:-4] if title.lower().endswith(".pdf") else title
    if is_probably_hash(title_stem):
        return ""
    if title.count('"') >= 4:
        return ""
    low = title.lower()
    bad_titles = {
        "google scholar",
        "semantic scholar",
        "acm digital library",
        "springerlink",
        "arxiv.org",
        "search results",
        "allow all cookies",
        "acm is now open access",
        "just a moment...",
        "checking your browser",
        "checking your browser...",
        "please wait while your request is being verified",
        "skip to main content",
        "human verification",
        "123456789",
    }
    if low in bad_titles:
        return ""
    bad_fragments = [
        "checking your browser",
        "allow all cookies",
        "just a moment",
        "cloudflare",
        "@keyframes",
        "skip to main content",
        "sign in register search acm digital library",
        "acm is now open access",
        "information workers' productivity is significantly influenced",
        "stay connected with semantic scholar",
        "what is semantic scholar",
        "publishers blog",
        "العربية čeština dansk deutsch english español",
        "register add to cart home all journals",
        "search in: this journal",
        "all journals computer science journal",
        "add to cart",
        "show all authors",
        "article metrics",
        "related research",
        "citing papers",
        "references",
        "opens in a new tab",
        "view as html",
        "security check required",
        "detected unusual activity",
        "enable javascript and cookies",
        "verification successful",
        "waiting for www.researchgate.net",
    ]
    if any(fragment in low for fragment in bad_fragments):
        return ""
    bad_starts = (
        "abstract ",
        "vibe coding is an emerging",
        "the rapid advancement",
        "this paper ",
        "this article ",
        "we propose ",
        "we present ",
        "we introduce ",
        "in this paper ",
        "in this article ",
        "recent advances ",
    )
    if low.startswith(bad_starts):
        return ""
    if re.fullmatch(r"[\d\s]+", title):
        return ""
    word_count = len(title.split())
    if word_count < 3:
        return ""
    if word_count > 34:
        return ""
    if word_count > 24 and not any(mark in title for mark in (":", "?", "-")):
        return ""
    if low.endswith((" for", " in", " with", " of", " and", " to", " from", " the", " from the", " for to")):
        return ""
    if len(title.split()) > 26 and ("semantic scholar" in low or "learn more" in low):
        return ""
    if " - google search" in low:
        return ""
    return compact_text(title, 220)


def semantic_scholar_title_from_url(url: str) -> str:
    parsed = urlparse(url)
    if "semanticscholar.org" not in parsed.netloc.lower():
        return ""
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) < 2 or parts[0] != "paper":
        return ""
    slug = unquote(parts[1]).replace(":", "")
    if not slug:
        return ""
    title_part = slug
    # Semantic Scholar slugs usually end with one or more author surnames.
    pieces = title_part.split("-")
    if len(pieces) > 4:
        title_part = "-".join(pieces[:-2])
    title = title_part.replace("-", " ").strip()
    return clean_observed_paper_title(title, url)


def canonical_paper_url(url: str) -> str:
    parsed = urlparse(url)
    if "scholar.google" in parsed.netloc.lower() and parsed.path.endswith("/scholar_url"):
        params = dict(parse_qsl(parsed.query, keep_blank_values=True))
        target = params.get("url") or ""
        if target.startswith(("http://", "https://")):
            return canonical_paper_url(target)
    if "papers.ssrn.com" in parsed.netloc.lower():
        kept = [
            (key, value)
            for key, value in parse_qsl(parsed.query, keep_blank_values=True)
            if key.lower() in {"abstractid", "abstract_id"}
        ]
        return parsed._replace(query=urlencode(kept), fragment="").geturl()
    if "openreview.net" in parsed.netloc.lower():
        kept = [
            (key, value)
            for key, value in parse_qsl(parsed.query, keep_blank_values=True)
            if key.lower() in {"id", "name"}
        ]
        return parsed._replace(query=urlencode(kept), fragment="").geturl()
    return parsed._replace(query="", fragment="").geturl()


def title_quality(title: str) -> tuple[int, int]:
    low = title.lower()
    score = 0
    if "[pdf]" in low:
        score += 2
    if ":" in title:
        score += 2
    if len(title.split()) >= 8:
        score += 2
    if title.endswith((" for", " in", " with", " of", " and", " to")):
        score -= 2
    return score, len(title)


def title_from_event(event: dict[str, Any]) -> str:
    url = event_target_url(event)
    title_from_url = semantic_scholar_title_from_url(url)
    preferred = []
    event_type = event.get("type")
    if text_suggests_pdf(event):
        preferred.extend([event.get("text"), event.get("label"), event.get("nearbyText")])
    if event_type in {"click", "selection"}:
        preferred.extend([event.get("text"), event.get("label"), event.get("nearbyText")])
    preferred.append(event.get("title"))
    for value in preferred:
        for cleaned in title_candidates_from_text(value, url):
            if title_from_url and (
                cleaned.lower() in {'"cli" "chat" "human-ai collaboration"'}
                or "semantic scholar" in cleaned.lower()
                or len(cleaned.split()) > 24
            ):
                return title_from_url
            return cleaned
    if title_from_url:
        return title_from_url
    if is_pdf_url(url) or text_suggests_pdf(event):
        return title_from_pdf_url(url)
    return ""


def extract_candidate_papers_from_web_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates_by_url: dict[str, dict[str, Any]] = {}
    paper_url_patterns = [
        "dl.acm.org",
        "arxiv.org",
        "ieeexplore.ieee.org",
        "semanticscholar.org",
        "springer.com",
        "tandfonline.com",
        "sciencedirect.com",
        "researchgate.net",
    ]
    for event in events:
        source_url = str(event.get("url") or "")
        url = event_target_url(event)
        if not url or url == "about:blank":
            continue
        if is_semantic_scholar_error_event(event) or is_browser_interstitial_event(event):
            continue
        if not url.startswith(("http://", "https://")):
            continue
        url_is_pdf = is_pdf_url(url)
        pdf_view = url_is_pdf or (text_suggests_pdf(event) and not is_search_or_listing_url(url))
        if is_search_or_listing_url(url):
            continue
        if "semanticscholar.org" in url.lower() and any(marker in url.lower() for marker in {"/paper/", "#citing-papers", "#references"}):
            pass
        parsed_host = urlparse(url).netloc.lower()
        if parsed_host.endswith("scholar.googleusercontent.com"):
            continue
        if parsed_host in {"www.google.com", "google.com", "scholar.google.com"} and not pdf_view:
            continue
        if parsed_host.endswith("dl.acm.org") and urlparse(url).path.rstrip("/") in {"/citation.cfm", "/citation"}:
            continue
        if not any(pattern in url for pattern in paper_url_patterns) and not pdf_view:
            continue
        if event.get("type") in {"opened", "closed", "page_closed", "snapshot"} and "scholar.google.com" in url:
            continue
        candidate_title = title_from_event(event)
        if not candidate_title:
            continue
        canonical_url = canonical_paper_url(url)
        tags = ["web-observed"]
        if pdf_view:
            tags.append("pdf-viewed")
        candidate = {
            "title": candidate_title,
            "url": canonical_url,
            "source_page_url": canonical_paper_url(source_url) if source_url.startswith(("http://", "https://")) else source_url,
            "source_event_type": event.get("type", ""),
            "observed_at": event.get("timestamp", ""),
            "source_path": "observed_browser",
            "tags": tags,
        }
        if pdf_view:
            candidate["pdf_url"] = canonical_url
            candidate["view_type"] = "pdf"
        existing = candidates_by_url.get(canonical_url)
        if not existing or title_quality(candidate_title) > title_quality(existing.get("title", "")):
            candidates_by_url[canonical_url] = candidate
    return list(candidates_by_url.values())[:30]


def scholar_result_metadata(
    title: str,
    nearby_text: str,
) -> dict[str, Any]:
    """Parse the visible Google Scholar byline associated with one result title."""
    title = " ".join(str(title or "").split())
    nearby_text = " ".join(str(nearby_text or "").split())
    if not title or not nearby_text:
        return {}
    start = nearby_text.lower().find(title.lower())
    if start < 0:
        return {}
    remainder = nearby_text[start + len(title) :].lstrip(" |")
    remainder = re.sub(
        r"^(?:Import to Zotero|Queued for Zotero|Remove from queue)\s*",
        "",
        remainder,
        flags=re.IGNORECASE,
    )
    byline = re.split(
        r"\s(?:…|\.\.\.)\s|\sSave\s|\sCite\s|\sRelated articles\s|"
        r"\sImport to Zotero\s|\sQueued for Zotero\s|\sRemove from queue\s",
        remainder,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()
    parts = [part.strip() for part in byline.split(" - ") if part.strip()]
    if len(parts) < 2:
        return {}
    author_text = parts[0]
    publication = parts[1]
    authors = [
        author.strip()
        for author in re.split(r"\s*,\s*", author_text)
        if author.strip()
    ]
    if not authors or any(len(author.split()) > 8 for author in authors):
        authors = []
    year_match = re.search(r"\b(?:19|20)\d{2}\b", publication)
    year = year_match.group(0) if year_match else ""
    venue = re.sub(
        r",?\s*\b(?:19|20)\d{2}\b.*$",
        "",
        publication,
    ).strip(" ,-")
    arxiv_match = re.search(r"(?i)\barxiv:(\d{4}\.\d{4,5})\b", publication)
    metadata: dict[str, Any] = {
        "authors": authors,
        "year": year,
        "venue": venue,
    }
    if arxiv_match:
        metadata["arxiv_id"] = arxiv_match.group(1)
        metadata["item_type"] = "preprint"
    return {
        key: value
        for key, value in metadata.items()
        if value not in ("", [], None)
    }


def observed_paper_metadata(
    title: str,
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    best: dict[str, Any] = {}
    for event in events:
        if not isinstance(event, dict):
            continue
        metadata = scholar_result_metadata(
            title,
            str(event.get("nearbyText") or ""),
        )
        if len(metadata) > len(best):
            best = metadata
        if metadata.get("authors") and metadata.get("year"):
            return metadata
    return best


def enrich_review_metadata_from_web_events(
    review: dict[str, Any],
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    """Backfill missing citation metadata from this review's observed search trace."""
    updated: list[dict[str, Any]] = []
    for paper in current_review_papers(review):
        if paper.get("authors") and paper.get("year"):
            continue
        metadata = observed_paper_metadata(str(paper.get("title") or ""), events)
        changed = []
        for key in ("authors", "year", "venue", "arxiv_id", "item_type"):
            value = metadata.get(key)
            if value and not paper.get(key):
                paper[key] = value
                changed.append(key)
        if changed:
            paper["updated_at"] = now()
            paper.setdefault("sources", []).append(
                {
                    "source": "observed_scholar_metadata",
                    "time": now(),
                    "review_id": review_identifier(review),
                    "fields": changed,
                }
            )
            updated.append({"paper_id": paper.get("id"), "fields": changed})
    return {"updated": len(updated), "papers": updated}


def extract_review_decisions_from_web_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    captures_by_url: dict[str, dict[str, Any]] = {}
    failed_captures_by_url: dict[str, dict[str, Any]] = {}
    for event in events:
        if event.get("type") != "literature_pdf_capture":
            continue
        capture_url = event_target_url(event)
        local_path = str(event.get("local_pdf_path") or "").strip()
        if (
            event.get("status") == "captured"
            and capture_url
            and local_path
            and Path(local_path).is_file()
        ):
            captures_by_url[canonical_paper_url(capture_url)] = event
        elif capture_url:
            failed_captures_by_url[canonical_paper_url(capture_url)] = event

    decisions_by_url: dict[str, dict[str, Any]] = {}
    for event in events:
        if event.get("type") != "literature_review_decision":
            continue
        action = str(event.get("decision") or "").strip().lower()
        add_actions = {"unread", "add", "add_to_queue", "add-to-queue"}
        remove_actions = {"remove", "remove_from_queue", "remove-from-queue", "unqueue"}
        if action not in add_actions | remove_actions:
            continue
        url = event_target_url(event)
        if not url or not url.startswith(("http://", "https://")):
            continue
        canonical_url = canonical_paper_url(url)
        if action in remove_actions:
            decisions_by_url.pop(canonical_url, None)
            continue
        title = clean_observed_paper_title(str(event.get("paper_title") or event.get("title") or ""), url)
        if not title:
            title = title_from_pdf_url(url) or title_from_event(event)
        if not title:
            continue
        note = " ".join(str(event.get("note") or "").split())
        tags = ["web-observed", "browser-reviewed"]
        if is_pdf_url(canonical_url):
            tags.append("pdf-viewed")
        candidate = {
            "title": title,
            "url": canonical_url,
            "source_page_url": str(event.get("source_page_url") or canonical_url),
            "source_event_type": "literature_review_decision",
            "observed_at": event.get("timestamp", ""),
            "source_path": "observed_browser",
            "tags": tags,
            "status": "unread",
        }
        result_links = [
            dict(item)
            for item in event.get("result_links", []) or []
            if isinstance(item, dict)
            and str(item.get("href") or "").startswith(("http://", "https://"))
        ]
        if result_links:
            candidate["result_links"] = result_links
        observed_doi = doi_from_text(canonical_url)
        observed_arxiv = arxiv_id_from_text(canonical_url)
        if observed_doi:
            candidate["doi"] = observed_doi
        if observed_arxiv:
            candidate["arxiv_id"] = observed_arxiv
            candidate["item_type"] = "preprint"
        candidate.update(observed_paper_metadata(title, events))
        capture = captures_by_url.get(canonical_url)
        if capture:
            candidate["local_pdf_path"] = str(capture.get("local_pdf_path"))
            resolved_pdf_url = str(capture.get("resolved_pdf_url") or "").strip()
            candidate["browser_pdf_capture"] = {
                "captured_at": capture.get("timestamp"),
                "queued_url": capture.get("href") or canonical_url,
                "source_url": resolved_pdf_url or capture.get("href") or canonical_url,
                "http_status": capture.get("http_status"),
                "byte_count": capture.get("byte_count"),
                "resolution_method": capture.get("resolution_method"),
            }
            candidate["tags"].append("browser-pdf-captured")
            if resolved_pdf_url:
                candidate["pdf_url"] = canonical_paper_url(resolved_pdf_url)
                candidate["view_type"] = "pdf"
        elif canonical_url in failed_captures_by_url:
            failed_capture = failed_captures_by_url[canonical_url]
            candidate["browser_pdf_capture_attempt"] = {
                "status": "failed",
                "attempted_at": failed_capture.get("timestamp"),
                "queued_url": failed_capture.get("href") or canonical_url,
                "reason": failed_capture.get("reason")
                or "The fast browser-session PDF capture did not retrieve a PDF.",
            }
        if is_pdf_url(canonical_url):
            candidate.setdefault("pdf_url", canonical_url)
            candidate["view_type"] = "pdf"
        if note:
            candidate["notes"] = [{"time": now(), "kind": "browser-review-note", "text": note}]
        decisions_by_url[canonical_url] = candidate
    return list(decisions_by_url.values())


def better_titles_for_pdf_urls(events: list[dict[str, Any]]) -> dict[str, str]:
    titles: dict[str, str] = {}
    for event in events:
        url = event_target_url(event)
        if not url or not is_pdf_url(url):
            continue
        title = title_from_event(event)
        if not title or title.lower().startswith(("arxiv pdf ", "ssrn pdf ")):
            continue
        titles[canonical_paper_url(url)] = title
    return titles


def title_is_pdf_placeholder(title: str) -> bool:
    return bool(re.fullmatch(r"(?i)\s*(arxiv|ssrn)\s+pdf\s+[\w.:-]+\s*", str(title or "").strip()))


def repair_pdf_placeholder_titles(review: dict[str, Any], events: list[dict[str, Any]]) -> dict[str, Any]:
    titles_by_url = better_titles_for_pdf_urls(events)
    updated = []
    for paper in review.get("papers", []):
        current_title = str(paper.get("title") or "")
        if not title_is_pdf_placeholder(current_title):
            continue
        for key in ("pdf_url", "url"):
            url = str(paper.get(key) or "")
            better = titles_by_url.get(canonical_paper_url(url))
            if better and better != current_title:
                paper["title"] = better
                paper["updated_at"] = now()
                updated.append({"id": paper.get("id"), "old": current_title, "new": better})
                break
    if updated:
        write_review_state(review)
        append_review_event({"type": "pdf_placeholder_titles_repaired", "updated": updated})
    return {"updated": len(updated), "items": updated}


def search_provenance_from_session(search_session: dict[str, Any] | None) -> dict[str, Any]:
    if not search_session:
        return {}
    round_number = search_session.get("round")
    return {
        "kind": "search",
        "round": round_number,
        "round_label": search_session.get("round_label") or (f"R{round_number}" if round_number else ""),
        "query": search_session.get("query"),
        "source": search_session.get("source"),
        "search_session_id": search_session.get("id"),
        "review_id": search_session.get("review_id"),
        "web_session_id": search_session.get("session_id"),
        "added_at": now(),
    }


def import_web_observed_papers(
    review: dict[str, Any],
    events: list[dict[str, Any]] | None = None,
    candidates: list[dict[str, Any]] | None = None,
    search_session: dict[str, Any] | None = None,
) -> dict[str, Any]:
    candidates = candidates if candidates is not None else extract_candidate_papers_from_web_events(events or [])
    provenance = search_provenance_from_session(search_session)
    created = 0
    updated = 0
    ids = []
    for candidate in candidates:
        candidate = dict(candidate)
        if events:
            metadata = observed_paper_metadata(
                str(candidate.get("title") or ""),
                events,
            )
            for key, value in metadata.items():
                if value and not candidate.get(key):
                    candidate[key] = value
        if provenance:
            candidate["added_from"] = provenance
            candidate["provenance"] = [provenance]
        paper, was_created = upsert_paper(review, candidate, source="web_observed")
        ids.append(paper["id"])
        if was_created:
            created += 1
        else:
            updated += 1
    write_review_state(review)
    repaired = repair_pdf_placeholder_titles(review, events or []) if events is not None else {"updated": 0}
    metadata_result = (
        enrich_review_metadata_from_web_events(review, events or [])
        if events is not None
        else {"updated": 0}
    )
    if metadata_result.get("updated"):
        write_review_state(review)
    result = {
        "observed": len(candidates),
        "created": created,
        "updated": updated,
        "paper_ids": list(dict.fromkeys(ids)),
    }
    if repaired.get("updated"):
        result["title_repairs"] = repaired["updated"]
    if metadata_result.get("updated"):
        result["metadata_repairs"] = metadata_result["updated"]
    append_review_event({"type": "web_observed_papers_imported", **result})
    return result


def paper_reading_completion(paper: dict[str, Any]) -> str:
    explicit = str(paper.get("reading_status") or "")
    if explicit in {"read", "unread"}:
        return explicit
    note_kinds = {
        str(note.get("kind") or "")
        for note in paper.get("notes", [])
        if isinstance(note, dict)
    }
    if paper.get("status") == "read" or paper.get("annotations") or note_kinds & {"reading-status", "read-opened"}:
        return "read"
    return "unread"


def status_counts(review: dict[str, Any]) -> dict[str, int]:
    counts = {"cite": 0, "maybe": 0, "reject": 0, "unjudged": 0, "read": 0, "unread": 0}
    for paper in current_review_papers(review):
        status = paper.get("status") or "unread"
        if status in {"cite", "maybe", "reject"}:
            counts[status] += 1
        else:
            counts["unjudged"] += 1
        counts[paper_reading_completion(paper)] += 1
    return counts


def semantic_paper_note_text(note: dict[str, Any]) -> str:
    """Return user-authored paper content, excluding workflow bookkeeping."""
    kind = str(note.get("kind") or "").strip().casefold()
    operational_prefixes = (
        "zotero-import",
        "zotero-link",
        "pdf-downloaded",
        "read-opened",
        "reading-status",
        "citation-preference",
        "controlled-pdf",
        "zotero_pdf_reader",
    )
    if kind.startswith(operational_prefixes):
        return ""
    return str(note.get("text") or "")


def review_coverage_categories(review: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Derive coverage facets from this review instead of legacy project themes."""
    topic = str(review.get("topic") or review.get("prompt") or "").strip()
    frame = build_task_frame(topic, domain_hint="literature_review")
    known_concepts = extract_concepts(topic)
    facets: list[str] = []
    if known_concepts:
        facets.extend(known_concepts)
        for value in frame.get("scope_facets", []) or []:
            facet = str(value).strip()
            if facet and not extract_concepts(facet) and facet not in facets:
                facets.append(facet)
    if not facets and topic:
        facets = [topic]
    categories: dict[str, dict[str, Any]] = {}
    for facet in dict.fromkeys(facets):
        categories[facet] = {
            "target": facet,
            "concepts": set(extract_concepts(facet)),
        }
    return categories


def infer_coverage(review: dict[str, Any]) -> dict[str, list[str]]:
    categories = review_coverage_categories(review)
    coverage = {category: [] for category in categories}
    for paper in current_review_papers(review):
        blob = " ".join(
            [
                paper.get("title", ""),
                paper.get("abstract", ""),
                " ".join(paper.get("tags", [])),
                " ".join(
                    semantic_paper_note_text(note)
                    for note in paper.get("notes", [])
                    if isinstance(note, dict)
                ),
                " ".join(
                    annotation_text(annotation)
                    for annotation in paper.get("annotations", [])
                    if isinstance(annotation, dict)
                ),
            ]
        )
        concepts = set(extract_concepts(blob))
        for category, definition in categories.items():
            relation = classify_semantic_relation(
                str(definition["target"]),
                blob,
            )
            if concepts & set(definition["concepts"]) or (
                relation["relation"] == "direct"
                and float(relation["semantic_similarity"]) >= 0.3
            ):
                coverage[category].append(paper.get("id", ""))
    return coverage


THEME_CONCEPTS = {
    "CLI/chat interfaces": {"CLI/chat interfaces", "LLM interfaces"},
    "human-AI collaboration": {"human-AI collaboration"},
    "existing GUI apps": {"existing app handoff"},
    "interaction history": {"interaction history"},
    "workflow provenance": {"workflow provenance"},
    "sensemaking": {"sensemaking", "literature review", "paper discovery"},
    "software engineering agents": {"software engineering agents"},
    "GenUI": {"generative UI"},
    "GUI agents": {"GUI agents"},
}


def paper_blob(paper: dict[str, Any]) -> str:
    notes = " ".join(
        semantic_paper_note_text(note)
        for note in paper.get("notes", [])
        if isinstance(note, dict)
    )
    annotations = " ".join(
        str(annotation.get("text") or annotation.get("comment") or "")
        for annotation in paper.get("annotations", [])
        if isinstance(annotation, dict)
    )
    return " ".join(
        [
            str(paper.get("title", "")),
            str(paper.get("abstract", "")),
            " ".join(str(tag) for tag in paper.get("tags", [])),
            notes,
            annotations,
        ]
    ).lower()


def paper_themes(paper: dict[str, Any]) -> list[str]:
    blob = paper_blob(paper)
    concepts = set(extract_concepts(blob))
    themes = [
        theme
        for theme, expected_concepts in THEME_CONCEPTS.items()
        if concepts & expected_concepts
    ]
    return themes or ["other"]


def paper_annotation_pages(paper: dict[str, Any]) -> list[str]:
    pages = []
    for annotation in paper.get("annotations", []) or []:
        if not isinstance(annotation, dict):
            continue
        page = annotation.get("page")
        if page in (None, ""):
            continue
        page_text = str(page)
        if page_text not in pages:
            pages.append(page_text)
    return sorted(pages, key=page_sort_key)


def paper_annotation_theme_counts(paper: dict[str, Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for annotation in paper.get("annotations", []) or []:
        if not isinstance(annotation, dict):
            continue
        interpretation = resolved_annotation_interpretation(annotation)
        for theme in interpretation.get("themes", []) or []:
            counts[str(theme)] = counts.get(str(theme), 0) + 1
    return counts


def paper_evidence_summary(paper: dict[str, Any], limit: int = 220) -> str:
    annotations = [annotation for annotation in paper.get("annotations", []) or [] if isinstance(annotation, dict)]
    notes = [note for note in paper.get("notes", []) or [] if isinstance(note, dict) and note.get("text")]
    parts = []
    pages = paper_annotation_pages(paper)
    if annotations:
        parts.append(f"{len(annotations)} annotation(s)")
    if pages:
        parts.append("pages " + ", ".join(pages[:6]) + ("..." if len(pages) > 6 else ""))
    theme_counts = sorted(paper_annotation_theme_counts(paper).items(), key=lambda item: item[1], reverse=True)
    if theme_counts:
        parts.append("themes " + ", ".join(theme for theme, _count in theme_counts[:3]))
    snippets = []
    for annotation in annotations[-3:]:
        interpretation = resolved_annotation_interpretation(annotation)
        snippets.append(str(interpretation.get("summary") or annotation_text(annotation)))
    if not snippets:
        snippets = [str(note.get("text")) for note in notes[-2:]]
    if snippets:
        parts.append(compact_text(" / ".join(snippets), limit))
    return "; ".join(parts) if parts else ""


def semantic_observation_id(paper_id: str, theme: str) -> str:
    key = f"{paper_id}:{theme}".encode("utf-8")
    return f"O-{hashlib.sha1(key).hexdigest()[:12]}"


def semantic_claim_id(paper_id: str, theme: str) -> str:
    key = f"{paper_id}:{theme}:claim".encode("utf-8")
    return f"C-{hashlib.sha1(key).hexdigest()[:12]}"


def annotation_evidence_ref(annotation: dict[str, Any], paper_id: str) -> dict[str, Any]:
    interpretation = resolved_annotation_interpretation(annotation)
    quoted_text = annotation_quoted_text(annotation)
    user_comment = annotation_user_comment(annotation)
    return {
        "annotation_id": str(
            annotation.get("zotero_annotation_key")
            or annotation.get("annotation_id")
            or f"A-{hashlib.sha1(annotation_identity(annotation).encode('utf-8')).hexdigest()[:12]}"
        ),
        "page": annotation.get("page"),
        "source_path": annotation.get("source_path"),
        "paper_id": paper_id,
        "provenance_type": "saved_annotation",
        "text": quoted_text,
        "quoted_text": quoted_text,
        "user_comment": user_comment,
        "annotation_type": normalized_annotation_type(annotation),
        "color": str(annotation.get("color") or ""),
        "color_semantics": annotation.get("color_semantics") or {},
        "revision_id": str(annotation.get("revision_id") or ""),
        "summary": interpretation.get("summary"),
        "claim_candidate": interpretation.get("claim_candidate"),
        "evidence_kind": interpretation.get("evidence_kind"),
        "scope_limit": interpretation.get("scope_limit"),
    }


def rebuild_semantic_observations(
    review: dict[str, Any],
    paper_ids: list[str] | None = None,
    *,
    source: str = "readback",
    persist: bool = True,
) -> list[dict[str, Any]]:
    """Build structured, provenance-bearing observations from current paper evidence."""
    requested = {str(paper_id) for paper_id in paper_ids or [] if paper_id}
    generated: list[dict[str, Any]] = []
    for paper in review.get("papers", []):
        paper_id = str(paper.get("id") or "")
        if requested and paper_id not in requested:
            continue
        annotations = [
            annotation
            for annotation in paper.get("annotations", [])
            if isinstance(annotation, dict)
        ]
        theme_counts = paper_annotation_theme_counts(paper)
        unclassified_annotations = [
            annotation
            for annotation in annotations
            if not (resolved_annotation_interpretation(annotation).get("themes") or [])
        ]
        if unclassified_annotations:
            theme_counts["uncategorized annotation"] = len(unclassified_annotations)
        if not theme_counts and paper.get("status") in {"cite", "maybe", "reject", "read"}:
            theme_counts = {"review judgment": 1}
        for theme, count in sorted(theme_counts.items()):
            matching_annotations = []
            for annotation in annotations:
                interpretation = resolved_annotation_interpretation(annotation)
                annotation_themes = interpretation.get("themes") or []
                if (
                    theme in annotation_themes
                    or (theme == "uncategorized annotation" and not annotation_themes)
                ):
                    matching_annotations.append(annotation)
            evidence_refs = [
                annotation_evidence_ref(annotation, paper_id)
                for annotation in matching_annotations
            ]
            status = str(paper.get("status") or "unread")
            pages = sorted(
                {str(ref.get("page")) for ref in evidence_refs if ref.get("page") not in (None, "")},
                key=page_sort_key,
            )
            observed_fact = (
                f"User saved {len(evidence_refs)} annotation(s) related to {theme} in {paper_id}"
                + (f" on page(s) {', '.join(pages)}." if pages else ".")
                if evidence_refs
                else f"User explicitly marked {paper_id} as {status}."
            )
            content_summaries = [
                str(ref.get("claim_candidate") or ref.get("summary") or "")
                for ref in evidence_refs
                if ref.get("claim_candidate") or ref.get("summary")
            ]
            content_interpretation = (
                compact_text(" / ".join(content_summaries), 420)
                if content_summaries
                else (
                    f"The saved annotation content in {paper_id} has not yet been mapped to a review theme."
                    if theme == "uncategorized annotation"
                    else f"The available review judgment associates {paper_id} with {theme}."
                )
            )
            base_id = semantic_observation_id(paper_id, theme)
            claim_id = semantic_claim_id(paper_id, theme)
            common = {
                "paper_id": paper_id,
                "paper_title": str(paper.get("title") or ""),
                "themes": [theme],
                "status": status,
                "claim_id": claim_id,
                "evidence_summary": paper_evidence_summary(paper, limit=260),
                "source": source,
                "capture_level": "semantic",
                "claim_candidates": list(dict.fromkeys(content_summaries)),
                "evidence_kinds": list(
                    dict.fromkeys(
                        str(ref.get("evidence_kind") or "")
                        for ref in evidence_refs
                        if ref.get("evidence_kind")
                    )
                ),
                "scope_limits": list(
                    dict.fromkeys(
                        str(ref.get("scope_limit") or "")
                        for ref in evidence_refs
                        if ref.get("scope_limit")
                    )
                ),
                "provenance": {
                    "paper_id": paper_id,
                    "annotation_ids": [ref["annotation_id"] for ref in evidence_refs],
                    "pages": pages,
                    "source_paths": list(
                        dict.fromkeys(
                            str(ref.get("source_path"))
                            for ref in evidence_refs
                            if ref.get("source_path")
                        )
                    ),
                },
            }
            descriptive_id = f"{base_id}-D"
            generated.append(
                semantic_observation(
                    descriptive_id,
                    "descriptive",
                    observed_fact,
                    entity_refs=[paper_id],
                    artifact_refs=[
                        str(ref.get("source_path"))
                        for ref in evidence_refs
                        if ref.get("source_path")
                    ],
                    source_basis="artifact_state",
                    confidence=1.0,
                    observation_type="annotation_state" if evidence_refs else "judgment_state",
                    observed_fact=observed_fact,
                    **common,
                )
            )
            explicit_sources = [descriptive_id]
            if evidence_refs:
                annotation_id = f"{base_id}-E-annotation"
                annotation_content = compact_text(
                    " / ".join(
                        str(
                            ref.get("claim_candidate")
                            or ref.get("summary")
                            or ref.get("text")
                            or ""
                        )
                        for ref in evidence_refs
                        if ref.get("claim_candidate") or ref.get("summary") or ref.get("text")
                    ),
                    700,
                )
                generated.append(
                    semantic_observation(
                        annotation_id,
                        "explicit",
                        annotation_content or observed_fact,
                        entity_refs=[paper_id],
                        artifact_refs=[
                            str(ref.get("source_path"))
                            for ref in evidence_refs
                            if ref.get("source_path")
                        ],
                        source_basis="user_annotation",
                        confidence=1.0,
                        observation_type="annotation",
                        semantic_role="annotation_evidence",
                        content_interpretation=annotation_content,
                        claim=annotation_content,
                        evidence_refs=evidence_refs,
                        **common,
                    )
                )
                explicit_sources.append(annotation_id)
            if status in {"cite", "maybe", "reject"}:
                judgment_id = f"{base_id}-E-judgment"
                judgment_content = f"User explicitly marked {paper_id} as {status}."
                generated.append(
                    semantic_observation(
                        judgment_id,
                        "explicit",
                        judgment_content,
                        entity_refs=[paper_id],
                        source_basis="user_judgment",
                        confidence=1.0,
                        observation_type="explicit_judgment",
                        semantic_role="evidence_use_judgment",
                        judgment=status,
                        claim=judgment_content,
                        **common,
                    )
                )
                explicit_sources.append(judgment_id)
            interpretation_id = f"{base_id}-I-content"
            interpretation_alternatives = (
                []
                if content_summaries
                else ["The annotation theme may require further human clarification."]
            )
            generated.append(
                semantic_observation(
                    interpretation_id,
                    "inferred",
                    content_interpretation,
                    entity_refs=[paper_id],
                    source_basis="algorithmic_semantic_interpretation",
                    confidence=round(min(0.95, 0.55 + min(count, 3) * 0.1), 2),
                    alternatives=interpretation_alternatives,
                    derived_from=explicit_sources,
                    observation_type="task_interpretation",
                    semantic_role="evidence_interpretation",
                    content_interpretation=content_interpretation,
                    claim=content_interpretation,
                    **common,
                )
            )
            if status not in {"cite", "maybe", "reject"} and evidence_refs:
                alternatives = [
                    "The annotation may record a point to question rather than evidence the user endorses.",
                    "The user may be saving the passage only for later reading.",
                ]
                generated.append(
                    semantic_observation(
                        f"{base_id}-I-use",
                        "inferred",
                        "The paper may be retained for possible use in the review.",
                        entity_refs=[paper_id],
                        source_basis="algorithmic_annotation_use_inference",
                        confidence=0.62,
                        alternatives=alternatives,
                        derived_from=explicit_sources,
                        observation_type="intent_inference",
                        semantic_role="evidence_use_judgment",
                        inferred_intent="retain for possible use in the review",
                        intent_inference={
                            "label": "retain for possible use in the review",
                            "basis": "inferred from saved annotations",
                            "confidence": 0.62,
                            "alternatives": alternatives,
                        },
                        **common,
                    )
                )
    episodes = [
        episode
        for episode in review.get("interaction_episodes", []) or []
        if isinstance(episode, dict)
    ]
    paper_event_refs: dict[str, list[str]] = {}
    for episode in episodes:
        # Annotation observations should link to close-reading activity, not
        # every collection/import event that happened to mention the paper.
        # Collection snapshots can contain cumulative paper ID lists and would
        # otherwise attach hundreds of irrelevant GUI events to one highlight.
        if str(episode.get("activity_type") or "") != "paper_reading":
            continue
        for paper_id in episode.get("paper_ids") or []:
            paper_event_refs.setdefault(str(paper_id), []).extend(
                str(event_id)
                for event_id in episode.get("event_ids") or []
                if event_id
            )
    annotation_event_refs: dict[str, list[str]] = {}
    for event in read_review_interaction_events(review):
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
        annotation = payload.get("annotation") if isinstance(payload.get("annotation"), dict) else {}
        annotation_id = str(
            annotation.get("zotero_annotation_key")
            or annotation.get("annotation_id")
            or ""
        )
        event_id = str(event.get("event_id") or "")
        if annotation_id and event_id:
            annotation_event_refs.setdefault(annotation_id, []).append(event_id)
    for observation in generated:
        annotation_ids = [
            str(ref.get("annotation_id") or "")
            for ref in observation.get("evidence_refs", []) or []
            if isinstance(ref, dict) and ref.get("annotation_id")
        ]
        annotation_events = [
            event_id
            for annotation_id in annotation_ids
            for event_id in annotation_event_refs.get(annotation_id, [])
        ]
        observation["evidence_event_ids"] = list(
            dict.fromkeys(
                annotation_events
                or paper_event_refs.get(str(observation.get("paper_id") or ""), [])
            )
        )
    generated = link_observations_to_episodes(generated, episodes)
    for observation in generated:
        observation["episode_ids"] = list(observation.get("episode_refs") or [])
        observation["event_ids"] = list(observation.get("event_refs") or [])
    generated = apply_explicit_precedence(generated)
    existing = [
        observation
        for observation in review.get("semantic_observations", [])
        if isinstance(observation, dict)
    ]
    generated_ids = {item["observation_id"] for item in generated}
    preserved = [
        observation
        for observation in existing
        if observation.get("origin") == "user"
        or (
            observation.get("observation_id") not in generated_ids
            and (not requested or observation.get("paper_id") not in requested)
        )
    ]
    review["semantic_observations"] = preserved + generated
    rebuild_claim_evidence_ledger(review)
    # Grounding requests update task state immediately after this rebuild; wait
    # for that task version so one command does not create an intermediate CG.
    if not source.startswith("grounding:"):
        refresh_literature_common_ground(review)
    if persist:
        write_review_state(review)
        append_review_event(
            {
                "type": "semantic_observations_rebuilt",
                "source": source,
                "paper_ids": sorted(requested),
                "observation_count": len(generated),
            }
        )
    return generated


def rebuild_claim_evidence_ledger(review: dict[str, Any]) -> list[dict[str, Any]]:
    """Create an auditable claim layer without treating highlights as user endorsement."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for observation in review.get("semantic_observations", []) or []:
        if not isinstance(observation, dict):
            continue
        paper_id = str(observation.get("paper_id") or "")
        theme = str((observation.get("themes") or ["uncategorized"])[0])
        claim_id = str(observation.get("claim_id") or semantic_claim_id(paper_id, theme))
        grouped.setdefault(claim_id, []).append(observation)
    ledger = []
    for claim_id, observations in grouped.items():
        paper_id = str(next((item.get("paper_id") for item in observations if item.get("paper_id")), ""))
        theme = str(next(((item.get("themes") or [""])[0] for item in observations if item.get("themes")), "uncategorized"))
        evidence = [
            {
                "paper_id": paper_id,
                "annotation_id": str(ref.get("annotation_id") or ""),
                "page": ref.get("page"),
                "source_path": ref.get("source_path"),
                "summary": ref.get("summary"),
            }
            for observation in observations
            if observation.get("form") in {None, "explicit"}
            for ref in observation.get("evidence_refs", []) or []
            if isinstance(ref, dict) and ref.get("annotation_id")
        ]
        evidence = list(
            {
                str(item.get("annotation_id") or ""): item
                for item in evidence
            }.values()
        )
        explicit_judgment = next(
            (
                observation
                for observation in observations
                if observation.get("form") == "explicit"
                and observation.get("semantic_role") == "evidence_use_judgment"
            ),
            None,
        )
        status = str(
            (explicit_judgment or {}).get("judgment")
            or next((item.get("status") for item in observations if item.get("status")), "unread")
        )
        interpretation = next(
            (
                observation
                for observation in observations
                if observation.get("form") == "inferred"
                and observation.get("semantic_role") == "evidence_interpretation"
                and observation.get("validity_status") != "superseded"
            ),
            None,
        )
        annotation_record = next(
            (
                observation
                for observation in observations
                if observation.get("form") == "explicit"
                and observation.get("semantic_role") == "annotation_evidence"
            ),
            None,
        )
        claim_text = str(
            (interpretation or {}).get("content")
            or (annotation_record or {}).get("content")
            or next(
                (
                    item.get("content_interpretation") or item.get("claim") or item.get("content")
                    for item in observations
                    if item.get("content_interpretation") or item.get("claim") or item.get("content")
                ),
                "",
            )
        )
        if status == "reject":
            claim_status = "excluded"
            support_strength = "not_usable"
        elif status == "cite" and evidence:
            claim_status = "supported"
            support_strength = "explicitly_selected"
        elif evidence:
            claim_status = "provisional"
            support_strength = "observed_not_confirmed"
        else:
            claim_status = "ungrounded"
            support_strength = "judgment_without_passage"
        ledger.append(
            {
                "claim_id": claim_id,
                "claim": claim_text,
                "theme": theme,
                "paper_ids": [paper_id] if paper_id else [],
                "supporting_evidence": evidence if status != "reject" else [],
                "excluded_evidence": evidence if status == "reject" else [],
                "contradicting_evidence": [],
                "contradiction_status": "not_assessed",
                "source_observation_ids": [
                    str(observation.get("observation_id") or "")
                    for observation in observations
                    if observation.get("observation_id")
                ],
                "status": claim_status,
                "support_strength": support_strength,
                "user_endorsement": "explicit" if status == "cite" else "not_established",
                "updated_at": now(),
            }
        )
    review["claim_evidence_ledger"] = ledger
    return ledger


GROUNDING_STOPWORDS = {
    "a",
    "about",
    "all",
    "an",
    "and",
    "based",
    "draft",
    "for",
    "from",
    "in",
    "literature",
    "my",
    "of",
    "on",
    "only",
    "paper",
    "papers",
    "related",
    "review",
    "section",
    "synthesis",
    "the",
    "this",
    "to",
    "using",
    "work",
    "write",
}


def strip_grounding_source_phrases(value: str) -> str:
    cleaned = str(value or "")
    source_phrases = [
        r"based on (?:my|the) (?:saved )?highlights?",
        r"based on (?:my|the) highlighted sentences?",
        r"based on (?:my|the) (?:saved )?annotations?",
        r"based on (?:my|the) search(?:ing| history)?(?: and annotations?)?",
        r"based on (?:my|the) read-?back",
        r"based on (?:all )?(?:my|the )?(?:papers?|sources?) (?:that )?(?:i|we) (?:want|chose|selected|marked|plan) to cite",
        r"based on (?:all )?(?:my|the )?(?:cited|cite) papers?",
        r"(?:using|from) (?:my|the) zotero (?:folder|collection|library)",
    ]
    cleaned = re.sub(
        rf"(?i)\s*(?:,|;|，|；)?\s*(?:{'|'.join(source_phrases)})(?=\s*(?:,|;|，|；|$))",
        "",
        cleaned,
    )
    return cleaned.strip(" :,.。")


def extract_grounding_sources(request: str) -> list[str]:
    lower = " ".join(str(request or "").lower().split())
    sources = []
    if any(marker in lower for marker in ("highlight", "highlighted sentence")):
        sources.append("saved highlights")
    if "annotation" in lower:
        sources.append("saved annotations")
    if any(marker in lower for marker in ("searching", "search history", "my search")):
        sources.append("search history")
    if "readback" in lower or "read-back" in lower:
        sources.append("semantic read-back")
    if "zotero" in lower:
        sources.append("Zotero collection state")
    return sources


def evidence_request_text(request: str) -> str:
    """Remove standalone output directives only from the evidence-selection view."""
    n_words = r"\d+(?:\s*(?:[-–—]|to|至)\s*\d+)?"
    word_limit = (
        r"(?:use|write|limit (?:it|the (?:paragraph|response)) to|keep it (?:to|under))\s+"
        rf"(?:in\s+)?(?:at most\s+|about\s+)?{n_words}\s+words?"
    )
    citation = (
        r"(?:cite (?:each|every) (?:source|paper|study|claim)"
        r"(?: (?:next to|after|alongside) (?:the |each )?claim(?: it supports)?)?"
        r"|(?:use|include) (?:inline|in-text|author[-–]year) citations?"
        r"|place (?:an? )?(?:author[-–]year |in-text )?citations? (?:next to|after) "
        r"(?:the|each|every) (?:empirical )?claim(?: it supports)?)"
    )
    chinese_format = rf"(?:控制在|限于|限|用)\s*{n_words}\s*(?:个?词|字)(?:以内)?"
    cleaned = re.sub(
        rf"(?:^|(?<=[.!?;。！？；])\s*|[,，]\s*(?:and\s+)?|\s+and\s+)(?:please\s+|请)?"
        rf"(?:{word_limit}|{citation}|{chinese_format})(?=\s*[,.;!?。，；！？]|\s*$)",
        "", request, flags=re.I,
    )
    return cleaned.strip(" ,.;，。；")


def extract_grounding_scope(request: str, review: dict[str, Any]) -> str:
    text = " ".join(str(request or "").split()).strip()
    quoted = re.findall(r'"([^"]+)"|“([^”]+)”|\'([^\']+)\'', text)
    for groups in quoted:
        for value in groups:
            if value.strip():
                return value.strip()
    lower = text.lower()
    markers = [
        "focus only on",
        "focused only on",
        "only about",
        "focus on",
        "focused on",
        "scope to",
        "about",
        "regarding",
        "关于",
        "只写",
        "聚焦",
    ]
    for marker in markers:
        if marker == "about":
            # An explicit writing objective takes precedence over the project's
            # introductory "about ..." clause. Keep the original request intact.
            objective = re.search(
                r"\b(?:paragraph|section|review|synthesis)\s+"
                r"(?:explaining|examining|comparing|discussing)\s+"
                r"(.+?)(?=[.!?;](?:\s|$)|,\s*(?:include|exclude)\s+papers?\b|$)",
                text, re.I,
            )
            if objective:
                return objective.group(1).strip()
        index = lower.find(marker.lower())
        if index < 0:
            continue
        candidate = text[index + len(marker) :].strip(" :,.。")
        candidate = re.split(
            r"(?i)[,.，。!?！？]\s*(?:can|could|would|will)\s+you\b|"
            r"[,.，。!?！？]\s*please\b|[?？]",
            candidate,
            maxsplit=1,
        )[0].strip(" :,.。")
        candidate = re.split(
            r"(?i)\s*(?:;|；)\s*|\b(?:include|including|exclude|excluding|avoid|avoiding|without|do not include|but)\b|(?:包括|排除|避免|不要包括|不包括|但是)",
            candidate,
            maxsplit=1,
        )[0].strip(" :,.。")
        candidate = strip_grounding_source_phrases(candidate)
        if candidate:
            return " ".join(candidate.split())
    return str(review.get("topic") or text)


def grounding_terms(request: str, scope: str) -> list[str]:
    source = f"{scope} {request}".lower()
    tokens = re.findall(r"[a-z0-9][a-z0-9+/-]*|[\u4e00-\u9fff]{2,}", source)
    terms = []
    for token in tokens:
        cleaned = token.strip(" /-")
        if (len(cleaned) < 2 and not cleaned.isdigit()) or cleaned in GROUNDING_STOPWORDS:
            continue
        if cleaned not in terms:
            terms.append(cleaned)
    scope_phrase = " ".join(str(scope or "").lower().split())
    if len(scope_phrase) >= 4 and scope_phrase not in terms:
        terms.insert(0, scope_phrase)
    return terms[:20]


def observation_text(observation: dict[str, Any], paper: dict[str, Any]) -> str:
    refs = " ".join(
        " ".join([str(ref.get("summary") or ""), str(ref.get("text") or "")])
        for ref in observation.get("evidence_refs", [])
        if isinstance(ref, dict)
    )
    notes = " ".join(
        str(note.get("text") or "")
        for note in paper.get("notes", [])
        if isinstance(note, dict)
    )
    return " ".join(
        [
            str(observation.get("paper_title") or ""),
            str(observation.get("content") or ""),
            str(observation.get("claim") or ""),
            " ".join(str(theme) for theme in observation.get("themes", [])),
            str(observation.get("evidence_summary") or ""),
            str(paper.get("abstract") or ""),
            " ".join(str(tag) for tag in paper.get("tags", [])),
            notes,
            refs,
        ]
    ).lower()


def observation_scope_text(observation: dict[str, Any], paper: dict[str, Any]) -> str:
    refs = " ".join(
        " ".join([str(ref.get("summary") or ""), str(ref.get("text") or "")])
        for ref in observation.get("evidence_refs", [])
        if isinstance(ref, dict)
    )
    notes = " ".join(
        str(note.get("text") or "")
        for note in paper.get("notes", [])
        if isinstance(note, dict)
    )
    themes = " ".join(str(theme) for theme in observation.get("themes", []))
    if observation.get("evidence_refs"):
        return f"{themes} {observation.get('content') or ''} {refs}".lower()
    return " ".join(
        [
            str(observation.get("paper_title") or ""),
            str(observation.get("content") or ""),
            themes,
            str(paper.get("abstract") or ""),
            " ".join(str(tag) for tag in paper.get("tags", [])),
            notes,
        ]
    ).lower()


def infer_grounding_task_type(request: str, fallback: str) -> str:
    lower = request.lower()
    # Output-producing intents take precedence over incidental terms such as
    # "research gap". Match search commands as words so "research" cannot
    # silently reroute a synthesis request to follow-up discovery.
    if (
        re.search(r"\b(?:write|draft|synthesize|synthesis)\b", lower)
        or "related work" in lower
        or any(marker in lower for marker in {"写", "综述", "相关工作"})
    ):
        return "related_work"
    if (
        re.search(r"\b(?:find\s+more|search|discover)\b", lower)
        or any(marker in lower for marker in {"找更多", "搜索"})
    ):
        return "followup_search"
    if any(marker in lower for marker in {"compare", "contrast", "versus", "比较", "对比"}):
        return "comparison"
    if any(marker in lower for marker in {"explain", "summarize", "what did", "解释", "总结"}):
        return "explanation"
    return fallback


def extract_negative_constraints(request: str) -> list[str]:
    constraints = []
    patterns = [
        r"(?i)\b(?:exclude|excluding|avoid|avoiding|without|do not include|don't include|not including)\s+(.+?)(?=,|;|\.|\band\s+(?:exclude|excluding|avoid|avoiding|without)\b|\bbut\b|\bwhile\b|$)",
        r"(?:排除|避免|不要包括|不包括|不要)\s*([^，。；]+)",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, request):
            value = " ".join(match.group(1).strip(" :,-").split())
            if value and value not in constraints:
                constraints.append(value)
    return constraints


def extract_excluded_paper_ids(request: str, review: dict[str, Any]) -> list[str]:
    text = " ".join(str(request or "").split())
    exclusion_segments = []
    patterns = [
        r"(?i)\b(?:exclude|excluding|avoid|avoiding|without|omit|do not use|don't use|do not include|don't include)\s+(.+?)(?=;|\.|,\s*(?:include|use|using|draw from)\b|\band\s+(?:exclude|excluding|avoid|avoiding|without|omit)\b|\bbut\b|\bwhile\b|$)",
        r"(?:排除|避免使用|不要使用|不要包括|不包括)\s*([^。；]+)",
    ]
    for pattern in patterns:
        exclusion_segments.extend(match.group(1).strip() for match in re.finditer(pattern, text))
    excluded = []
    paper_map = {
        str(paper.get("id") or "").upper(): paper
        for paper in review.get("papers", [])
        if paper.get("id")
    }
    for segment in exclusion_segments:
        for paper_id in re.findall(r"(?i)\bP\d+\b", segment):
            normalized_id = paper_id.upper()
            if normalized_id in paper_map and normalized_id not in excluded:
                excluded.append(normalized_id)
        normalized_segment = normalize_title(segment)
        for paper_id, paper in paper_map.items():
            normalized_title = normalize_title(str(paper.get("title") or ""))
            if (
                len(normalized_title) >= 12
                and normalized_title in normalized_segment
                and paper_id not in excluded
            ):
                excluded.append(paper_id)
    return excluded


def extract_included_paper_ids(request: str, review: dict[str, Any]) -> list[str]:
    text = " ".join(str(request or "").split())
    inclusion_segments = []
    patterns = [
        r"(?i)\b(?:include|use|using|draw from)\s+(?:papers?\s+)?(.+?)(?=;|\.|,\s*(?:exclude|avoid|without)|\bbut\b|\bwhile\b|$)",
        r"(?:包括|使用|采用)\s*(?:论文|文章)?\s*([^。；]+?)(?=，?\s*(?:排除|不要使用|不包括)|$)",
    ]
    for pattern in patterns:
        inclusion_segments.extend(match.group(1).strip() for match in re.finditer(pattern, text))
    included = []
    paper_map = {
        str(paper.get("id") or "").upper(): paper
        for paper in review.get("papers", [])
        if paper.get("id")
    }
    for segment in inclusion_segments:
        for paper_id in re.findall(r"(?i)\bP\d+\b", segment):
            normalized_id = paper_id.upper()
            if normalized_id in paper_map and normalized_id not in included:
                included.append(normalized_id)
        normalized_segment = normalize_title(segment)
        for paper_id, paper in paper_map.items():
            normalized_title = normalize_title(str(paper.get("title") or ""))
            if (
                len(normalized_title) >= 12
                and normalized_title in normalized_segment
                and paper_id not in included
            ):
                included.append(paper_id)
    return included


def remove_paper_ids_from_constraint(constraint: str, paper_ids: list[str]) -> str:
    cleaned = str(constraint or "")
    for paper_id in paper_ids:
        cleaned = re.sub(rf"(?i)\b{re.escape(paper_id)}\b", " ", cleaned)
    cleaned = re.sub(r"(?i)\b(?:papers?|ids?)\b", " ", cleaned)
    cleaned = re.sub(r"(?:论文|文章)", " ", cleaned)
    cleaned = re.sub(r"(?i)(?:\s*(?:,|，|、|/|\band\b|\bor\b|和|与)\s*)+", " ", cleaned)
    return " ".join(cleaned.split()).strip(" :,-，、")


def extract_positive_constraints(request: str, scope: str) -> list[str]:
    constraints = [scope] if scope else []
    patterns = [
        r"(?i)\b(?:include|using|use|focused on|focus on)\s+(.+?)(?=,|;|\.|\bexclude\b|\bavoid\b|$)",
        r"(?:包括|使用|基于|聚焦于|关注)\s*([^，。；]+)",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, request):
            value = " ".join(match.group(1).strip(" :,-").split())
            if re.search(r"(?i)\bP\d+\b", value):
                value = remove_paper_ids_from_constraint(
                    value,
                    [paper_id.upper() for paper_id in re.findall(r"(?i)\bP\d+\b", value)],
                )
            if value and value not in constraints:
                constraints.append(value)
    return constraints[:8]


GROUNDING_CONCEPT_ALIASES = {
    "interaction history": [
        "interaction trace",
        "activity history",
        "trace capture",
        "shared task state",
        "persistent memory",
        "interaction memory",
        "interaction trajectory",
        "interaction trajectories",
        "workflow trajectory",
        "workflow trajectories",
        "human-ai workflow over time",
        "human ai workflow over time",
        "human-ai systems over time",
        "human ai systems over time",
        "multi-round interaction",
        "longitudinal interaction",
        "long-term interaction",
        "long term interaction",
        "long-term human-agent interaction",
        "long term human agent interaction",
    ],
    "workflow provenance": [
        "interaction trace",
        "activity history",
        "trace capture",
        "workflow trace",
        "activity provenance",
    ],
    "human-ai collaboration": [
        "human-agent collaboration",
        "mixed-initiative collaboration",
        "human ai systems",
    ],
}


def grounding_scope_aliases(scope: str) -> list[str]:
    normalized = " ".join(str(scope or "").lower().split())
    aliases = []
    for concept, values in GROUNDING_CONCEPT_ALIASES.items():
        if concept in normalized or normalized in concept:
            aliases.extend(values)
    return list(dict.fromkeys(aliases))


def retention_window_comparison(text: str) -> bool:
    """Recognize the two measurement windows in a learning/retention comparison."""
    return all(re.search(pattern, text, re.I) for pattern in (
        r"\b(?:recall(?:ed|ing)?|retention|remember(?:ed|ing)?|memory)\b",
        r"\b(?:immediate(?:ly)?|shortly after|during learning|acquisition|learning performance)\b",
        r"\b(?:delayed|long[- ]term|follow[- ]up|(?:days?|weeks?|months?) later)\b",
    ))


def retention_measurement_question(scope: str) -> bool:
    return retention_window_comparison(scope) and bool(re.search(
        r"\bwhy\s+(?:(?:we|researchers|studies)\s+)?(?:(?:should|must|need to)\s+)?"
        r"(?:measure|assess|evaluate|test)\b", scope, re.I,
    ))


def observed_retention_comparison(text: str) -> bool:
    if not retention_window_comparison(text):
        return False
    # A protocol or a prediction alone cannot establish a measured contrast.
    observed = re.search(
        r"\b(?:demonstrated|showed|found|differed|outperformed|improved|declined|"
        r"was equivalent|were equivalent|was similar|were similar)\b", text, re.I,
    )
    comparative = re.search(r"\b(?:whereas|although|while|in contrast|but|relative to)\b", text, re.I)
    hypothetical = re.search(r"\b(?:expect(?:ed)?|hypothesi[sz]ed|would|might|could)\b", text, re.I)
    prediction_only = re.search(r"\b(?:predict\w*|confiden\w*)\b", text, re.I) and not re.search(
        r"\b(?:actual|observed|measured)\b", text, re.I,
    )
    return bool(observed and comparative and not hypothetical and not prediction_only)


def grounding_scope_facets(scope: str) -> list[str]:
    normalized = " ".join(str(scope or "").split()).strip()
    if retention_measurement_question(normalized):
        return [normalized]
    objective = re.search(
        r"[.!?]\s+(?:explain|discuss|summarize) what (?:can be concluded|the evidence shows) "
        r"(?:about|regarding)\s+([^.!?]+)[.!?]*$", normalized, re.I,
    )
    if objective:
        normalized = objective.group(1).strip()
    atomic_aliases = {
        "interaction systems": (
            "interaction systems", "interaction system", "interactive systems", "interactive system",
        ),
        "interaction history": (
            "interaction histories", "interaction history", "interaction traces", "interaction trace",
        ),
        "workflow provenance": (
            "workflow provenance", "activity provenance", "workflow traces", "workflow trace",
        ),
        "task continuity": (
            "task continuity", "workflow continuity", "cross-session continuity", "continuity",
        ),
        "coordination": (
            "human-ai coordination", "human ai coordination", "workflow coordination", "coordination",
        ),
        "task resumption": (
            "task resumption", "workflow resumption", "resumability", "resume work", "resume task",
        ),
        "human-AI collaboration": (
            "human-ai collaboration", "human ai collaboration", "human-agent collaboration", "human ai teaming",
        ),
        "CLI/chat interfaces": (
            "cli/chat", "cli chat", "chat interface", "chat interfaces",
            "command-line interface", "command line interface", "conversational interface",
        ),
    }
    lowered = normalized.lower()
    atomic_matches = []
    for canonical, aliases in atomic_aliases.items():
        positions = [lowered.find(alias) for alias in aliases if alias in lowered]
        if positions:
            atomic_matches.append((min(positions), canonical))
    if atomic_matches:
        residual_chunks = [
            chunk.strip(" :,.。")
            for chunk in re.split(
                r"(?i)\s+(?:and|&)\s+|[,、；;]|\s*(?:以及|和|与)\s*",
                normalized,
            )
            if chunk.strip(" :,.。")
        ]
        for chunk in residual_chunks:
            lowered_chunk = chunk.lower()
            contains_known_facet = any(
                alias in lowered_chunk
                for aliases in atomic_aliases.values()
                for alias in aliases
            )
            if not contains_known_facet:
                atomic_matches.append((lowered.find(lowered_chunk), " ".join(chunk.split())))
        return list(
            dict.fromkeys(
                canonical
                for _position, canonical in sorted(atomic_matches)
            )
        )
    facets = [
        " ".join(value.strip(" :,.。").split())
        for value in re.split(r"(?i)\s+(?:and|&)\s+|[、；;]|\s*(?:以及|和|与)\s*", normalized)
        if value.strip(" :,.。")
    ]
    return list(dict.fromkeys(facets)) or ([normalized] if normalized else [])


def scope_phrase_match(scope_phrase: str, text: str) -> dict[str, Any]:
    normalized = " ".join(str(scope_phrase or "").lower().split())
    aliases = grounding_scope_aliases(normalized)
    atomic_terms = list(dict.fromkeys(
        token
        for token in re.findall(r"[a-z0-9][a-z0-9+/-]*|[\u4e00-\u9fff]{2,}", normalized)
        if token not in GROUNDING_STOPWORDS and token not in SEMANTIC_STOPWORDS
        and (len(token) >= 2 or token.isdigit())
    ))
    matched_terms = [
        term for term in atomic_terms
        if semantic_alias_present(term, text)
        or (term.isascii() and term.isalpha()
            and semantic_alias_present(term + "s", text))
    ]
    numeric_terms = [term for term in atomic_terms if term.isdigit()]
    coverage = len(matched_terms) / len(atomic_terms) if atomic_terms else 0.0
    exact = semantic_alias_present(normalized, text)
    alias_matches = [alias for alias in aliases if semantic_alias_present(alias, text)]
    semantic = classify_semantic_relation(normalized, text)
    numeric_consistent = all(term in matched_terms for term in numeric_terms)
    matched = exact or bool(alias_matches) or (
        coverage >= 0.6
        and numeric_consistent
    ) or (
        numeric_consistent
        and semantic["relation"] == "direct"
        and float(semantic["semantic_similarity"]) >= 0.34
    )
    contextual = numeric_consistent and (
        bool(matched_terms)
        or semantic["relation"] == "contextual"
    )
    return {
        "scope": normalized,
        "matched": matched,
        "exact": exact,
        "aliases": alias_matches,
        "matched_terms": matched_terms,
        "coverage": coverage,
        "numeric_consistent": numeric_consistent,
        "contextual": contextual,
        "semantic_relation": semantic["relation"],
        "semantic_similarity": semantic["semantic_similarity"],
        "shared_concepts": semantic["shared_concepts"],
    }


def annotation_quality_assessment(annotation: dict[str, Any]) -> dict[str, Any]:
    annotation_type = normalized_annotation_type(annotation)
    quoted_text = annotation_quoted_text(annotation)
    user_comment = annotation_user_comment(annotation)
    quote_words = re.findall(
        r"[a-zA-Z0-9][a-zA-Z0-9+/-]*|[\u4e00-\u9fff]",
        quoted_text,
    )
    comment_words = re.findall(
        r"[a-zA-Z0-9][a-zA-Z0-9+/-]*|[\u4e00-\u9fff]",
        user_comment,
    )
    has_page = annotation.get("page") not in (None, "")
    quote_is_substantive = bool(quoted_text) and (
        len(quoted_text) >= 24 or len(quote_words) >= 5
    )
    comment_is_substantive = bool(user_comment) and (
        len(user_comment) >= 16 or len(comment_words) >= 4
    )
    # A Zotero comment/note can explain the reader's thinking, but it is not a
    # quotation from the paper. Only a highlight with captured source text can
    # satisfy the review's "annotated" evidence policy.
    source_text_type = annotation_type == "highlight"
    deterministic_meaningful = bool(source_text_type and quote_is_substantive)
    usable_page_evidence = bool(
        source_text_type and quote_is_substantive and has_page
    )
    borderline = bool(
        quoted_text
        and has_page
        and source_text_type
        and not quote_is_substantive
        and (len(quoted_text) >= 10 or len(quote_words) >= 3)
    )
    llm_verification = annotation.get("quality_verification") or {}
    llm_meaningful = llm_verification.get("meaningful_for_evidence")
    try:
        llm_confidence = float(llm_verification.get("confidence") or 0.0)
    except (TypeError, ValueError):
        llm_confidence = 0.0
    llm_can_decide = bool(borderline and llm_meaningful is not None and llm_confidence >= 0.75)
    meaningful = (
        bool(llm_meaningful)
        if llm_can_decide
        else deterministic_meaningful
    )
    if llm_can_decide and bool(llm_meaningful):
        usable_page_evidence = True
    if llm_can_decide and not bool(llm_meaningful):
        usable_page_evidence = False
    quality = (
        "meaningful"
        if meaningful
        else "borderline"
        if borderline
        else "comment_only"
        if user_comment and not quoted_text
        else "brief"
        if quoted_text
        else "empty"
    )
    return {
        "quality": quality,
        "meaningful": meaningful,
        "deterministic_meaningful": deterministic_meaningful,
        "page_level": has_page,
        "usable_page_evidence": usable_page_evidence,
        "annotation_type": annotation_type,
        "source_quote_meaningful": quote_is_substantive,
        "comment_meaningful": comment_is_substantive,
        "character_count": len(quoted_text),
        "word_count": len(quote_words),
        "comment_character_count": len(user_comment),
        "has_user_comment": bool(user_comment),
        "needs_llm_quality_review": borderline and not llm_can_decide,
        "quality_decision_source": (
            "hybrid_llm_verification" if llm_can_decide else "deterministic"
        ),
        "quality_confidence": (
            round(llm_confidence, 2)
            if llm_can_decide
            else 0.9
            if quote_is_substantive
            else 0.82
            if comment_is_substantive
            else 0.58
            if borderline
            else 0.95
        ),
        "annotation_color": str(annotation.get("color") or ""),
        "color_semantics": annotation.get("color_semantics") or {},
    }


def classify_annotation_task_evidence(
    annotation: dict[str, Any],
    scope_facets: list[str],
    *,
    paper_prior: dict[str, Any] | None = None,
    review: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify annotation quality separately from task relevance."""
    quality = annotation_quality_assessment(annotation)
    # Task support must come from the paper passage. The user's comment is kept
    # as interpretation/provenance and cannot manufacture source support.
    quoted_text = annotation_quoted_text(annotation)
    evidence_text = quoted_text.lower()
    prior = paper_prior or {}
    annotation_id = str(
        annotation.get("annotation_id")
        or annotation.get("zotero_annotation_key")
        or annotation.get("id")
        or ""
    )
    facet_relations = []
    for facet in scope_facets:
        phrase = scope_phrase_match(facet, evidence_text)
        semantic = classify_semantic_relation(
            facet,
            evidence_text,
            paper_prior=float(
                (prior.get("facet_scores") or {}).get(facet)
                or prior.get("max_semantic_score")
                or 0
            ),
        )
        relation = str(semantic.get("relation") or "unrelated")
        stance = str(semantic.get("stance") or "neutral")
        observed_comparison = (
            retention_measurement_question(facet)
            and observed_retention_comparison(evidence_text)
        )
        confidence = semantic.get("confidence")
        if not phrase.get("numeric_consistent", True):
            canonical_relation = "unrelated"
        elif observed_comparison:
            canonical_relation = "direct"
            # Leave a heuristic promotion eligible for optional semantic review.
            if relation != "direct":
                confidence = 0.75
        elif phrase.get("exact") or relation == "direct":
            canonical_relation = "direct"
        elif (
            phrase.get("aliases")
            or phrase.get("matched_terms")
            or phrase.get("contextual")
            or relation == "contextual"
        ):
            canonical_relation = "contextual"
        else:
            canonical_relation = "unrelated"
        adjudicated = (
            relation_decision(
                review, annotation_id, facet, annotation_text=quoted_text,
                paper_id=str(annotation.get("paper_id") or ""),
            )
            if review and annotation_id
            else None
        )
        if adjudicated:
            confidence = adjudicated.get("confidence")
            raw_adjudicated_relation = str(
                adjudicated.get("relation") or canonical_relation
            )
            canonical_relation = canonical_task_relation(raw_adjudicated_relation)
            stance = str(
                adjudicated.get("stance")
                or (
                    "contradicts"
                    if raw_adjudicated_relation == "contradictory"
                    else stance
                )
            )
        facet_relations.append(
            {
                "facet": facet,
                "relation": canonical_relation,
                "stance": stance,
                "confidence": confidence,
                "semantic_similarity": semantic.get("semantic_similarity"),
                "token_coverage": semantic.get("token_coverage"),
                "shared_concepts": semantic.get("shared_concepts", []),
                "exact": bool(phrase.get("exact")),
                "alias_matches": list(phrase.get("aliases", []) or []),
                "matched_terms": list(phrase.get("matched_terms", []) or []),
                "reason": (
                    f"{adjudicated.get('source')} evidence adjudication"
                    if adjudicated
                    else
                    "exact task-facet statement"
                    if phrase.get("exact")
                    else "reported learning outcomes across both measurement windows"
                    if observed_comparison and canonical_relation == "direct"
                    else "direct semantic support"
                    if canonical_relation == "direct"
                    else "task-related evidence with a contradicting stance"
                    if stance == "contradicts"
                    else "partial or contextual task-facet relation"
                    if canonical_relation == "contextual"
                    else semantic.get("reason")
                ),
                "adjudication_source": (
                    adjudicated.get("source") if adjudicated else ""
                ),
                **{
                    key: adjudicated[key] for key in ("comparison_quote", "boundary_quote")
                    if adjudicated and adjudicated.get(key)
                },
                "supported_claim": (
                    adjudicated.get("supported_claim") if adjudicated else ""
                ),
            }
        )
    relation_order = {
        "direct": 3,
        "contextual": 2,
        "unrelated": 1,
    }
    strongest = max(
        facet_relations,
        key=lambda item: relation_order.get(str(item.get("relation")), 0),
        default={"relation": "unrelated"},
    )
    relation = str(strongest.get("relation") or "unrelated")
    direct_facets = [
        str(item.get("facet"))
        for item in facet_relations
        if item.get("relation") == "direct"
    ]
    supporting_direct_facets = [
        str(item.get("facet"))
        for item in facet_relations
        if item.get("relation") == "direct"
        and item.get("stance") != "contradicts"
    ]
    contextual_facets = [
        str(item.get("facet"))
        for item in facet_relations
        if item.get("relation") == "contextual"
    ]
    contradiction_facets = [
        str(item.get("facet"))
        for item in facet_relations
        if item.get("stance") == "contradicts"
    ]
    return {
        **quality,
        "relation": relation,
        "task_relevant": relation in {"direct", "contextual"},
        "direct_facets": direct_facets,
        "supporting_direct_facets": supporting_direct_facets,
        "contextual_facets": contextual_facets,
        "contradiction_facets": contradiction_facets,
        "facet_relations": facet_relations,
        "reason": (
            "meaningful annotation with direct task support"
            if quality["meaningful"] and relation == "direct"
            else "meaningful annotation with contextual task relevance"
            if quality["meaningful"] and relation == "contextual"
            else "meaningful task-related annotation with a contradicting stance"
            if quality["meaningful"] and contradiction_facets
            else "meaningful annotation, but unrelated to the current task scope"
            if quality["meaningful"]
            else "annotation content is too brief to assess reliably"
        ),
    }


def paper_search_provenance_text(paper: dict[str, Any]) -> str:
    records = []
    if isinstance(paper.get("added_from"), dict):
        records.append(paper.get("added_from"))
    records.extend(
        item
        for item in paper.get("provenance", []) or []
        if isinstance(item, dict)
    )
    return " ".join(
        str(record.get("query") or "")
        for record in records
        if str(record.get("kind") or "search") == "search"
    ).lower()


def paper_scope_relevance_prior(
    paper: dict[str, Any],
    scope_facets: list[str],
) -> dict[str, Any]:
    metadata_text = " ".join(
        [
            str(paper.get("title") or ""),
            str(paper.get("abstract") or ""),
            " ".join(str(tag) for tag in paper.get("tags", [])),
        ]
    ).lower()
    provenance_text = paper_search_provenance_text(paper)
    metadata_results = {
        facet: scope_phrase_match(facet, metadata_text)
        for facet in scope_facets
    }
    provenance_results = {
        facet: scope_phrase_match(facet, provenance_text)
        for facet in scope_facets
    }
    metadata_facets = [
        facet for facet, result in metadata_results.items() if result["matched"]
    ]
    provenance_facets = [
        facet for facet, result in provenance_results.items() if result["matched"]
    ]
    facet_scores = {
        facet: round(
            max(
                float(metadata_results[facet].get("semantic_similarity") or 0),
                float(provenance_results[facet].get("semantic_similarity") or 0),
                1.0 if facet in metadata_facets or facet in provenance_facets else 0.0,
            ),
            3,
        )
        for facet in scope_facets
    }
    basis = []
    if provenance_facets:
        basis.append("matching discovery query")
    if metadata_facets:
        basis.append("matching title/abstract/tags")
    if paper.get("status") == "cite":
        basis.append("explicit cite judgment")
    if paper.get("annotations"):
        basis.append("saved annotations")
    return {
        "matched": bool(metadata_facets or provenance_facets),
        "matched_facets": list(dict.fromkeys(metadata_facets + provenance_facets)),
        "metadata_facets": metadata_facets,
        "provenance_facets": provenance_facets,
        "facet_scores": facet_scores,
        "max_semantic_score": max(facet_scores.values(), default=0.0),
        "basis": basis,
    }


def scope_observation_to_task(
    observation: dict[str, Any],
    scope_facets: list[str],
    task_relation: str,
    *,
    allowed_annotation_ids: set[str] | None = None,
) -> dict[str, Any] | None:
    refs = [
        ref
        for ref in observation.get("evidence_refs", []) or []
        if isinstance(ref, dict)
    ]
    if not refs:
        return None
    matching_refs = []
    for ref in refs:
        annotation_id = str(ref.get("annotation_id") or "")
        if allowed_annotation_ids is not None:
            relevant = annotation_id in allowed_annotation_ids
        else:
            summary = " ".join(
                [str(ref.get("summary") or ""), str(ref.get("text") or "")]
            ).lower()
            results = [scope_phrase_match(facet, summary) for facet in scope_facets]
            if task_relation == "direct":
                relevant = any(result["matched"] for result in results)
            else:
                relevant = any(
                    result["matched"] or result.get("contextual")
                    for result in results
                )
        if relevant:
            matching_refs.append(ref)
    if not matching_refs:
        return None
    scoped = copy.deepcopy(observation)
    scoped["evidence_refs"] = matching_refs
    scoped["provenance"] = {
        **(scoped.get("provenance") or {}),
        "annotation_ids": [
            str(ref.get("annotation_id") or "")
            for ref in matching_refs
            if ref.get("annotation_id")
        ],
        "pages": list(
            dict.fromkeys(
                str(ref.get("page"))
                for ref in matching_refs
                if ref.get("page") not in (None, "")
            )
        ),
        "source_paths": list(
            dict.fromkeys(
                str(ref.get("source_path"))
                for ref in matching_refs
                if ref.get("source_path")
            )
        ),
    }
    summaries = [
        str(ref.get("claim_candidate") or ref.get("summary") or "")
        for ref in matching_refs
        if ref.get("claim_candidate") or ref.get("summary")
    ]
    if summaries:
        scoped["content_interpretation"] = compact_text(" / ".join(summaries), 420)
        scoped["claim"] = scoped["content_interpretation"]
        scoped["claim_candidates"] = list(dict.fromkeys(summaries))
    scoped["evidence_kinds"] = list(
        dict.fromkeys(
            str(ref.get("evidence_kind") or "")
            for ref in matching_refs
            if ref.get("evidence_kind")
        )
    )
    scoped["scope_limits"] = list(
        dict.fromkeys(
            str(ref.get("scope_limit") or "")
            for ref in matching_refs
            if ref.get("scope_limit")
        )
    )
    scoped["observed_fact"] = (
        f"User saved {len(matching_refs)} task-relevant annotation(s) in "
        f"{scoped.get('paper_id', '')}."
    )
    return scoped


def constraint_matches(text: str, constraint: str) -> bool:
    normalized = " ".join(constraint.lower().split())
    if normalized and normalized in text:
        return True
    normalized_text = normalize_title(text)
    normalized_constraint = normalize_title(constraint)
    if normalized_constraint and normalized_constraint in normalized_text:
        return True
    terms = [
        token
        for token in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]{2,}", normalized_constraint or constraint.lower())
        if token not in GROUNDING_STOPWORDS
        and token not in {"agent", "agents", "system", "systems", "only"}
    ]
    if not terms:
        return False
    matches = sum(1 for term in terms if term in normalized_text or term in text)
    return matches >= max(1, math.ceil(len(terms) * 0.6))


def negative_constraint_matches(
    paper: dict[str, Any],
    text: str,
    constraint: str,
) -> bool:
    normalized_constraint = normalize_title(constraint)
    if (
        "only" in normalized_constraint.split()
        and any(term in normalized_constraint for term in ("programming", "coding", "developer", "software"))
    ):
        explicit_scope_text = normalize_title(
            " ".join(
                [
                    str(paper.get("title") or ""),
                    " ".join(str(tag) for tag in paper.get("tags", [])),
                    " ".join(
                        annotation_text(annotation)
                        for annotation in paper.get("annotations", [])
                        if isinstance(annotation, dict)
                    ),
                ]
            )
        )
        return any(
            marker in explicit_scope_text
            for marker in (
                "programming only",
                "coding only",
                "developer only",
                "software engineering only",
                "only programming",
                "only coding",
            )
        )
    return constraint_matches(text, constraint)


def build_claim_coverage_matrix(
    scope_facets: list[str],
    selected_observations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate task evidence by facet without collapsing support and contradiction."""
    rows = []
    for facet in scope_facets:
        direct_papers: list[str] = []
        contextual_papers: list[str] = []
        contradictory_papers: list[str] = []
        observation_ids: list[str] = []
        annotation_ids: list[str] = []
        normalized_facet = " ".join(str(facet).lower().split())
        highlight_relations: list[dict[str, str]] = []
        for observation in selected_observations:
            paper_id = str(observation.get("paper_id") or "")
            ref_ids = list(dict.fromkeys(
                str(ref["annotation_id"]) for ref in observation.get("evidence_refs") or []
                if isinstance(ref, dict) and ref.get("annotation_id")
            ))
            assessments = observation.get("annotation_task_evidence") or []
            matches = [
                (str(assessment["annotation_id"]), item)
                for assessment in assessments
                if isinstance(assessment, dict) and str(assessment.get("annotation_id") or "") in ref_ids
                for item in assessment.get("facet_relations") or []
                if isinstance(item, dict) and " ".join(str(item.get("facet") or "").lower().split()) == normalized_facet
            ]
            if not any(isinstance(a, dict) and a.get("facet_relations") for a in assessments):
                # Older observations record facet membership but may not identify
                # which of several highlights supports it. Keep paper-level coverage.
                legacy_facets = {
                    " ".join(str(value).lower().split())
                    for field in ("direct_scope_facets", "contextual_scope_facets", "related_scope_facets")
                    for value in observation.get(field) or []
                }
                if normalized_facet in legacy_facets:
                    contextual = any(
                        normalized_facet == " ".join(str(value).lower().split())
                        for value in observation.get("contextual_scope_facets") or []
                    )
                    matches = [(ref_ids[0] if len(ref_ids) == 1 else "", {
                        "relation": "contextual" if contextual else observation.get("task_relation"),
                        "stance": observation.get("task_stance"),
                    })]
            for annotation_id, judgment in matches:
                raw_relation = judgment.get("relation")
                relation = canonical_task_relation(raw_relation)
                if relation == "unrelated":
                    continue
                stance = judgment.get("stance") or ("contradicts" if raw_relation == "contradictory" else "neutral")
                if stance == "contradicts":
                    target = contradictory_papers
                elif relation == "direct":
                    target = direct_papers
                else:
                    target = contextual_papers
                if paper_id and paper_id not in target:
                    target.append(paper_id)
                observation_id = str(observation.get("observation_id") or "")
                if observation_id and observation_id not in observation_ids:
                    observation_ids.append(observation_id)
                if annotation_id:
                    if annotation_id not in annotation_ids:
                        annotation_ids.append(annotation_id)
                    link = dict(paper_id=paper_id, annotation_id=annotation_id, relation=relation, stance=stance)
                    if link not in highlight_relations:
                        highlight_relations.append(link)
        status = (
            "contested"
            if contradictory_papers and direct_papers
            else "direct"
            if direct_papers
            else "contradictory_only"
            if contradictory_papers
            else "contextual"
            if contextual_papers
            else "uncovered"
        )
        rows.append(
            {
                "facet": facet,
                "status": status,
                "direct_paper_ids": direct_papers,
                "contextual_paper_ids": contextual_papers,
                "contradictory_paper_ids": contradictory_papers,
                "observation_ids": observation_ids,
                "annotation_ids": annotation_ids,
                "annotation_relations": highlight_relations,
            }
        )
    return rows


def build_contradiction_groups(
    coverage_matrix: list[dict[str, Any]],
    selected_observations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    observation_map = {
        str(item.get("observation_id") or ""): item
        for item in selected_observations
    }
    groups = []
    for row in coverage_matrix:
        if not row.get("contradictory_paper_ids"):
            continue
        links = row.get("annotation_relations")
        if links is None:
            # Rebuild older saved rows with the same per-highlight scoping rules.
            members = [
                observation_map[oid] for oid in row.get("observation_ids") or []
                if oid in observation_map
            ]
            rebuilt, = build_claim_coverage_matrix([row["facet"]], members)
            links = rebuilt["annotation_relations"]
        support_ids = [
            link["annotation_id"] for link in links
            if link["stance"] != "contradicts" and link["relation"] == "direct"
        ]
        contradiction_ids = [
            link["annotation_id"] for link in links if link["stance"] == "contradicts"
        ]
        groups.append(
            {
                "facet": row.get("facet"),
                "status": row.get("status"),
                "support_annotation_ids": list(dict.fromkeys(support_ids)),
                "contradiction_annotation_ids": list(dict.fromkeys(contradiction_ids)),
                "support_paper_ids": row.get("direct_paper_ids", []),
                "contradictory_paper_ids": row.get("contradictory_paper_ids", []),
                "required_treatment": "comparison_or_limitation",
            }
        )
    return groups


def assess_grounding_sufficiency(
    task_type: str,
    selected_observations: list[dict[str, Any]],
    selected_paper_ids: list[str],
    positive_constraints: list[str],
    unresolved_constraints: list[str],
    *,
    scope_facets: list[str] | None = None,
    direct_scope_facets: list[str] | None = None,
    contextual_scope_facets: list[str] | None = None,
    selected_paper_statuses: dict[str, str] | None = None,
    contradictory_paper_ids: list[str] | None = None,
) -> dict[str, Any]:
    annotation_ids = {
        str(ref.get("annotation_id") or "")
        for observation in selected_observations
        for ref in observation.get("evidence_refs", []) or []
        if isinstance(ref, dict) and ref.get("annotation_id")
    }
    scope_facets = list(scope_facets or [])
    direct_scope_facets = list(direct_scope_facets or [])
    contextual_scope_facets = [
        facet
        for facet in list(contextual_scope_facets or [])
        if facet not in direct_scope_facets
    ]
    uncovered_scope_facets = [
        facet
        for facet in scope_facets
        if facet not in direct_scope_facets
        and facet not in contextual_scope_facets
    ]
    selected_paper_statuses = dict(selected_paper_statuses or {})
    contradictory_paper_ids = list(contradictory_paper_ids or [])
    satisfied_requirements = []
    missing_requirements = []
    if selected_paper_ids:
        satisfied_requirements.append("paper_range")
    else:
        missing_requirements.append("paper_range")
    cited_papers = [
        paper_id
        for paper_id in selected_paper_ids
        if selected_paper_statuses.get(paper_id) == "cite"
    ]
    requires_cite_judgment = task_type in {
        "related_work",
        "comparison",
        "explanation",
    }
    all_selected_are_cited = bool(selected_paper_ids) and len(cited_papers) == len(
        selected_paper_ids
    )
    if not requires_cite_judgment or all_selected_are_cited:
        satisfied_requirements.append("cite_judgment")
    else:
        missing_requirements.append("cite_judgment")
    if annotation_ids:
        satisfied_requirements.append("annotation_evidence")
    elif task_type in {"related_work", "comparison", "explanation"}:
        missing_requirements.append("annotation_evidence")
    if not uncovered_scope_facets and not unresolved_constraints:
        satisfied_requirements.append("facet_coverage")
    else:
        missing_requirements.append("facet_coverage")
    if contradictory_paper_ids:
        missing_requirements.append("contradiction_resolution")
    else:
        satisfied_requirements.append("contradiction_status")
    reasons = []
    if not selected_paper_ids:
        reasons.append("No papers satisfy the current scope and exclusion constraints.")
    if unresolved_constraints or uncovered_scope_facets:
        reasons.append("Some requested positive constraints have no matching evidence.")
    if contextual_scope_facets:
        reasons.append(
            "Some task facets are supported only by contextual evidence: "
            + ", ".join(contextual_scope_facets)
            + "."
        )
    if task_type in {"related_work", "comparison"} and len(selected_paper_ids) < 2:
        reasons.append("Fewer than two papers are available for synthesis or comparison.")
    if task_type in {"related_work", "comparison", "explanation"} and not annotation_ids:
        reasons.append("No page-level annotation evidence is available for the selected scope.")
    if requires_cite_judgment and selected_paper_ids and not all_selected_are_cited:
        reasons.append("Some selected papers do not have an explicit cite judgment.")
    if contradictory_paper_ids:
        reasons.append(
            "Contradictory evidence requires explicit comparison, qualification, or resolution."
        )
    if (
        not selected_paper_ids
        or (
            task_type in {"related_work", "comparison", "explanation"}
            and not annotation_ids
        )
        or uncovered_scope_facets
    ):
        status = "insufficient"
    elif reasons or missing_requirements:
        status = "partial"
    else:
        status = "sufficient"
    if task_type == "followup_search" and selected_paper_ids:
        output_mode = "search_seed_ready"
    elif status == "sufficient":
        output_mode = "full_synthesis"
    elif selected_paper_ids and annotation_ids:
        output_mode = "evidence_limited_synthesis"
    else:
        output_mode = "not_ready"
    recommended_next_work = (
        "Run a targeted follow-up search for the unresolved constraints."
        if uncovered_scope_facets or unresolved_constraints or not selected_paper_ids
        else "Resolve contradictory evidence before making a single-direction claim."
        if contradictory_paper_ids
        else "Confirm cite judgments for the selected paper range."
        if "cite_judgment" in missing_requirements
        else "Proceed with a partial synthesis that labels contextual support."
        if contextual_scope_facets or status == "partial"
        else "Proceed with the requested task using the selected evidence."
    )
    return sufficiency_report(
        status,
        satisfied_requirements=satisfied_requirements,
        missing_requirements=missing_requirements,
        direct_coverage=direct_scope_facets,
        contextual_coverage=contextual_scope_facets,
        unresolved_facets=[*uncovered_scope_facets, *unresolved_constraints],
        uncertainties=reasons,
        recommended_next_work=recommended_next_work,
        supported_output_mode=output_mode,
        unresolved_constraints=unresolved_constraints,
        selected_paper_count=len(selected_paper_ids),
        selected_annotation_count=len(annotation_ids),
        positive_constraint_count=len(positive_constraints),
        facet_coverage={
            "direct": direct_scope_facets,
            "contextual": contextual_scope_facets,
            "uncovered": uncovered_scope_facets,
        },
        contradictory_paper_ids=contradictory_paper_ids,
        cite_judgment_paper_ids=cited_papers,
    )


def build_grounding_selection(
    review: dict[str, Any],
    request: str,
    *,
    task_type: str = "related_work",
    persist: bool = False,
) -> dict[str, Any]:
    ensure_review_schema(review)
    request = " ".join(str(request or "").split()).strip()
    task_type = infer_grounding_task_type(request, task_type)
    content_request = evidence_request_text(request)
    scope = extract_grounding_scope(content_request, review)
    positive_constraints = extract_positive_constraints(content_request, scope)
    included_paper_ids = extract_included_paper_ids(request, review)
    excluded_paper_ids = extract_excluded_paper_ids(request, review)
    negative_constraints = []
    for constraint in extract_negative_constraints(request):
        cleaned_constraint = remove_paper_ids_from_constraint(constraint, excluded_paper_ids)
        if cleaned_constraint and cleaned_constraint not in negative_constraints:
            negative_constraints.append(cleaned_constraint)
    grounding_sources = extract_grounding_sources(request)
    observations = rebuild_semantic_observations(
        review,
        source=f"grounding:{task_type}",
        persist=persist,
    )
    review_topic = " ".join(str(review.get("topic") or "").lower().split())
    normalized_scope = " ".join(scope.lower().split())
    research_gap_targets = [
        dict(item)
        for item in review.get("research_gap_targets", []) or []
        if isinstance(item, dict) and str(item.get("facet") or "").strip()
    ]
    requested_synthesis_themes = [
        dict(item)
        for item in review.get("requested_synthesis_themes", []) or []
        if isinstance(item, dict) and str(item.get("name") or "").strip()
    ]
    research_gap_facets = [
        " ".join(str(item.get("facet") or "").split())
        for item in research_gap_targets
    ]
    literature_scope = [
        " ".join(str(item or "").split())
        for item in review.get("literature_scope", []) or []
        if str(item or "").strip()
    ]
    current_contribution = dict(review.get("current_contribution") or {})
    scope_facets = list(
        dict.fromkeys(
            [
                *(literature_scope or grounding_scope_facets(scope)),
                *research_gap_facets,
            ]
        )
    )[:8]
    positive_constraints = list(
        dict.fromkeys([*positive_constraints, *research_gap_facets])
    )[:8]
    terms = grounding_terms(" ".join(positive_constraints), scope)
    task_frame = build_task_frame(request, domain_hint="literature_review")
    task_frame["scope_facets"] = scope_facets
    task_frame["positive_constraints"] = positive_constraints
    task_frame["negative_constraints"] = negative_constraints
    task_frame["research_gap_targets"] = research_gap_facets
    task_frame["requested_synthesis_themes"] = [
        str(item.get("name") or "") for item in requested_synthesis_themes
    ]
    task_frame["workflow_origin"] = str(review.get("workflow_origin") or "search_first")
    task_frame["source"] = dict(review.get("source") or {})
    task_frame["literature_scope"] = literature_scope
    task_frame["current_contribution"] = current_contribution
    task_frame["stage"] = task_type
    review["task_state"] = evolve_task_state(
        review.get("task_state"),
        task_frame,
        case_id=f"literature:{review_identifier(review)}",
    )
    task_frame = dict(review["task_state"]["current_frame"])
    review["semantic_observations"] = record_explicit_user_statement(
        list(review.get("semantic_observations") or []),
        request,
        namespace=f"literature:{review_identifier(review)}",
        entity_refs=scope_facets,
    )
    lower_request = request.lower()
    focused = (
        normalized_scope != review_topic
        or bool(research_gap_targets)
        or any(
            marker in lower_request
            for marker in (
                "focus on",
                "focus only",
                "focused on",
                "focused only",
                "only about",
                "scope to",
                "regarding",
                "关于",
                "只写",
                "聚焦",
            )
        )
    )
    all_paper_map = {
        str(paper.get("id") or ""): paper
        for paper in review.get("papers", [])
    }
    paper_map = {
        str(paper.get("id") or ""): paper
        for paper in current_review_papers(review)
    }
    out_of_session_paper_ids = [
        paper_id
        for paper_id in all_paper_map
        if paper_id not in paper_map
    ]
    observations = [
        observation
        for observation in observations
        if str(observation.get("paper_id") or "") in paper_map
    ]
    review_frame = build_task_frame(
        str(review.get("topic") or ""),
        domain_hint="literature_review",
    )
    normalized_scope_facets = {
        " ".join(str(facet).lower().split())
        for facet in scope_facets
    }
    review_domain_facets = [
        facet
        for facet in review_frame.get("scope_facets", []) or []
        if " ".join(str(facet).lower().split()) not in normalized_scope_facets
        and facet != "software engineering agents"
    ]
    paper_relevance_priors = {
        paper_id: paper_scope_relevance_prior(paper, scope_facets)
        for paper_id, paper in paper_map.items()
    }
    paper_domain_priors = {
        paper_id: paper_scope_relevance_prior(paper, review_domain_facets)
        for paper_id, paper in paper_map.items()
    }
    reasoning: dict[str, Any] = {}
    ranked: list[tuple[float, dict[str, Any]]] = []
    for observation in observations:
        observation_id = str(observation.get("observation_id") or "")
        paper_id = str(observation.get("paper_id") or "")
        paper = paper_map.get(paper_id, {})
        status = str(paper.get("status") or observation.get("status") or "unread")
        blob = observation_text(observation, paper)
        title = str(paper.get("title") or "").lower()
        theme_blob = " ".join(str(theme) for theme in observation.get("themes", [])).lower()
        matched_terms = []
        score = 0.0
        paper_prior = paper_relevance_priors.get(paper_id, {})
        annotation_assessments = [
            {
                "annotation_id": str(ref.get("annotation_id") or ""),
                "page": ref.get("page"),
                **classify_annotation_task_evidence(
                    ref,
                    scope_facets,
                    paper_prior=paper_prior,
                    review=review,
                ),
            }
            for ref in observation.get("evidence_refs", []) or []
            if isinstance(ref, dict)
        ]
        matched_scope_facets = list(
            dict.fromkeys(
                facet
                for assessment in annotation_assessments
                for facet in assessment.get("direct_facets", []) or []
            )
        )
        supporting_scope_facets = list(
            dict.fromkeys(
                facet
                for assessment in annotation_assessments
                for facet in assessment.get("supporting_direct_facets", []) or []
            )
        )
        contextual_scope_facets_for_observation = list(
            dict.fromkeys(
                facet
                for assessment in annotation_assessments
                for facet in assessment.get("contextual_facets", []) or []
                if facet not in matched_scope_facets
            )
        )
        facet_relation_records = [
            relation
            for assessment in annotation_assessments
            for relation in assessment.get("facet_relations", []) or []
            if isinstance(relation, dict)
        ]
        exact_scope_match = any(
            bool(relation.get("exact"))
            for relation in facet_relation_records
        )
        alias_scope_matches = [
            alias
            for relation in facet_relation_records
            for alias in relation.get("alias_matches", []) or []
        ]
        matched_scope_terms = [
            term
            for relation in facet_relation_records
            for term in relation.get("matched_terms", []) or []
        ]
        scope_coverage = max(
            (
                float(relation.get("token_coverage") or 0)
                for relation in facet_relation_records
            ),
            default=0.0,
        )
        scope_match = bool(matched_scope_facets)
        contradictory_scope_match = any(
            relation.get("stance") == "contradicts"
            for relation in facet_relation_records
        )
        annotation_context_match = bool(contextual_scope_facets_for_observation)
        adjudicated_context_match = any(
            relation.get("relation") == "contextual"
            and relation.get("adjudication_source") in {
                "hybrid_verification",
                "user_override",
            }
            and float(relation.get("confidence") or 0) >= 0.65
            for relation in facet_relation_records
        )
        explicitly_included = paper_id in included_paper_ids
        meaningful_annotation_count = sum(
            1
            for assessment in annotation_assessments
            if assessment.get("meaningful")
        )
        task_relevant_annotation_count = sum(
            1
            for assessment in annotation_assessments
            if assessment.get("meaningful") and assessment.get("task_relevant")
        )
        has_page_evidence = any(
            bool(assessment.get("usable_page_evidence"))
            for assessment in annotation_assessments
        )
        matched_negative_constraints = [
            constraint
            for constraint in negative_constraints
            if negative_constraint_matches(paper, blob, constraint)
        ]
        if exact_scope_match:
            score += 4.0
            matched_terms.append(normalized_scope)
        else:
            for relation in facet_relation_records:
                if relation.get("exact"):
                    score += 2.5
                    matched_terms.append(str(relation.get("facet") or ""))
        if alias_scope_matches:
            score += 3.0
            matched_terms.extend(alias_scope_matches)
        for term in terms:
            if term == normalized_scope:
                continue
            if term in blob:
                score += 1.0
                matched_terms.append(term)
                if term in title:
                    score += 0.75
                if term in theme_blob:
                    score += 1.0
        score += 0.8 if status == "cite" else 0.4 if status == "maybe" else 0.0
        if paper_prior.get("matched"):
            score += 1.5
        excluded_reason = ""
        if paper_id in excluded_paper_ids:
            excluded_reason = "explicitly excluded for this task"
        elif included_paper_ids and paper_id not in included_paper_ids:
            excluded_reason = "outside the explicit paper inclusion range"
        elif status == "reject":
            excluded_reason = "paper is marked reject"
        elif matched_negative_constraints:
            excluded_reason = "matched negative constraint: " + "; ".join(matched_negative_constraints)
        selected = False
        task_relation = "unrelated"
        task_stance = "neutral"
        selection_reason = excluded_reason
        if not excluded_reason and task_type == "related_work":
            if explicitly_included and has_page_evidence and (scope_match or annotation_context_match):
                selected = True
                task_relation = (
                    "direct"
                    if scope_match
                    else "contextual"
                )
                task_stance = "contradicts" if contradictory_scope_match else "neutral"
                selection_reason = (
                    "explicitly included by the user with contradictory scope evidence"
                    if contradictory_scope_match
                    else "explicitly included by the user with direct scope evidence"
                    if scope_match
                    else "explicitly included by the user as contextual annotation evidence"
                )
            elif explicitly_included and not has_page_evidence:
                selection_reason = "explicitly included, but no page-level annotation evidence is available"
            elif explicitly_included:
                selection_reason = (
                    "explicitly included paper with meaningful annotation evidence, but the annotation is unrelated to the task scope"
                    if meaningful_annotation_count
                    else "explicitly included paper, but this annotation is unrelated to the task scope"
                )
            elif status == "cite" and has_page_evidence and scope_match:
                selected = True
                task_relation = "direct"
                task_stance = "contradicts" if contradictory_scope_match else "neutral"
                selection_reason = (
                    "cite paper with annotation evidence that contradicts the task-scope proposition"
                    if contradictory_scope_match
                    else "cite paper with annotation evidence that directly matches the task scope"
                )
            elif (
                status == "cite"
                and has_page_evidence
                and annotation_context_match
                and (
                    paper_prior.get("matched")
                    or adjudicated_context_match
                )
            ):
                selected = True
                task_relation = "contextual"
                selection_reason = (
                    "cite paper with LLM-verified contextual annotation evidence"
                    if adjudicated_context_match
                    else "cite paper with annotations and a matching paper-level relevance prior"
                )
            elif status != "cite":
                selection_reason = "not explicitly included and paper judgment is not cite"
            elif not has_page_evidence:
                selection_reason = "cite paper has no page-level annotation evidence"
            else:
                selection_reason = (
                    "meaningful annotation evidence is available, but it is unrelated to the current task scope"
                    if meaningful_annotation_count and not task_relevant_annotation_count
                    else "no task-scope match in annotation evidence or paper-level relevance prior"
                )
        elif not excluded_reason:
            selected = (
                (not focused and status in {"cite", "maybe"})
                or (
                    not focused
                    and not any(
                        paper.get("status") in {"cite", "maybe"}
                        for paper in paper_map.values()
                    )
                )
                or (
                    focused
                    and (
                        scope_match
                        or (paper_prior.get("matched") and has_page_evidence)
                    )
                    and score >= 1.0
                )
            )
            if selected:
                task_relation = "direct" if scope_match else "contextual"
                selection_reason = (
                    "matched current task scope"
                    if focused and scope_match
                    else "matching paper-level relevance prior with annotation evidence"
                    if focused
                    else "included by cite/maybe judgment for broad request"
                )
            elif not selection_reason:
                selection_reason = (
                    "no task-scope match in paper or annotation evidence"
                    if focused
                    else "lower-ranked evidence"
                )
        reasoning[observation_id] = {
            "paper_id": paper_id,
            "score": round(score, 2),
            "matched_terms": list(dict.fromkeys(matched_terms)),
            "matched_negative_constraints": matched_negative_constraints,
            "matched_scope_facets": list(dict.fromkeys(matched_scope_facets)),
            "supporting_scope_facets": list(
                dict.fromkeys(supporting_scope_facets)
            ),
            "contextual_scope_facets": contextual_scope_facets_for_observation,
            "paper_relevance_prior": paper_prior,
            "task_relation": task_relation,
            "task_stance": task_stance,
            "explicitly_included": explicitly_included,
            "has_page_evidence": has_page_evidence,
            "annotation_evidence": annotation_assessments,
            "meaningful_annotation_count": meaningful_annotation_count,
            "task_relevant_annotation_count": task_relevant_annotation_count,
            "annotation_context_match": annotation_context_match,
            "adjudicated_context_match": adjudicated_context_match,
            "contradictory_scope_match": contradictory_scope_match,
            "scope_coverage": round(scope_coverage, 2),
            "status": status,
            "selected": selected,
            "reason": selection_reason or "lower-ranked evidence",
        }
        if selected:
            ranked.append((score, observation))
    selection_mode = "direct_scope"
    if not ranked and task_type == "followup_search" and grounding_sources:
        contextual = []
        for observation in observations:
            observation_id = str(observation.get("observation_id") or "")
            item_reasoning = reasoning.get(observation_id, {})
            if (
                observation.get("evidence_refs")
                and item_reasoning.get("status") in {"cite", "maybe", "read"}
                and not item_reasoning.get("matched_negative_constraints")
                and item_reasoning.get("paper_id") not in excluded_paper_ids
                and item_reasoning.get("status") != "reject"
            ):
                contextual_score = 1.0 + 0.2 * len(observation.get("evidence_refs", []))
                contextual.append((contextual_score, observation))
        contextual.sort(
            key=lambda item: (
                -item[0],
                str(item[1].get("paper_id") or ""),
                str(item[1].get("observation_id") or ""),
            )
        )
        ranked = contextual[:6]
        if ranked:
            selection_mode = "contextual_grounding"
            for score, observation in ranked:
                item_reasoning = reasoning.get(str(observation.get("observation_id") or ""), {})
                item_reasoning.update(
                    {
                        "score": round(score, 2),
                        "selected": True,
                        "task_relation": "contextual",
                        "task_stance": "neutral",
                        "reason": "selected as contextual highlight evidence; no direct task-scope statement was found",
                    }
                )
    ranked.sort(
        key=lambda item: (
            -item[0],
            str(item[1].get("paper_id") or ""),
            str(item[1].get("observation_id") or ""),
        )
    )
    if task_type == "related_work":
        scoped_ranked = []
        for score, observation in ranked:
            observation_id = str(observation.get("observation_id") or "")
            task_relation = str(reasoning.get(observation_id, {}).get("task_relation") or "unrelated")
            allowed_annotation_ids = {
                str(assessment.get("annotation_id") or "")
                for assessment in reasoning.get(observation_id, {}).get(
                    "annotation_evidence", []
                )
                if assessment.get("meaningful")
                and assessment.get("task_relevant")
                and str(assessment.get("annotation_id") or "")
            }
            scoped_observation = scope_observation_to_task(
                observation,
                scope_facets,
                task_relation,
                allowed_annotation_ids=allowed_annotation_ids,
            )
            if scoped_observation is None:
                reasoning[observation_id]["selected"] = False
                reasoning[observation_id]["reason"] = (
                    "paper is relevant, but this annotation has no direct or contextual relation to the task scope"
                )
                continue
            scoped_ranked.append((score, scoped_observation))
        ranked = scoped_ranked
    selected_observations = [
        {
            **observation,
            "task_relation": reasoning.get(str(observation.get("observation_id") or ""), {}).get(
                "task_relation",
                "direct",
            ),
            "task_stance": reasoning.get(
                str(observation.get("observation_id") or ""), {}
            ).get("task_stance", "neutral"),
            "selection_reason": reasoning.get(str(observation.get("observation_id") or ""), {}).get(
                "reason",
                "",
            ),
            "annotation_task_evidence": reasoning.get(
                str(observation.get("observation_id") or ""),
                {},
            ).get("annotation_evidence", []),
            "direct_scope_facets": reasoning.get(
                str(observation.get("observation_id") or ""),
                {},
            ).get("supporting_scope_facets", []),
            "related_scope_facets": reasoning.get(
                str(observation.get("observation_id") or ""),
                {},
            ).get("matched_scope_facets", []),
            "contextual_scope_facets": reasoning.get(
                str(observation.get("observation_id") or ""),
                {},
            ).get("contextual_scope_facets", []),
        }
        for _score, observation in ranked
    ]
    selected_observation_ids = [
        str(observation.get("observation_id") or "")
        for observation in selected_observations
    ]
    selected_paper_ids = list(
        dict.fromkeys(
            str(observation.get("paper_id") or "")
            for observation in selected_observations
            if observation.get("paper_id")
        )
    )
    selected_annotation_ids = list(
        dict.fromkeys(
            str(ref.get("annotation_id") or "")
            for observation in selected_observations
            for ref in observation.get("evidence_refs", [])
            if isinstance(ref, dict) and ref.get("annotation_id")
        )
    )
    selected_claim_ids = list(
        dict.fromkeys(
            str(observation.get("claim_id") or "")
            for observation in selected_observations
            if observation.get("claim_id")
        )
    )
    selected_blobs = [
        observation_scope_text(observation, paper_map.get(str(observation.get("paper_id") or ""), {}))
        for observation in selected_observations
    ]
    selected_scope_facets = {
        facet
        for observation_id in selected_observation_ids
        if reasoning.get(observation_id, {}).get("task_relation") == "direct"
        and reasoning.get(observation_id, {}).get("task_stance") != "contradicts"
        for facet in reasoning.get(observation_id, {}).get("supporting_scope_facets", [])
    }
    contextual_scope_facets = {
        facet
        for observation_id in selected_observation_ids
        if reasoning.get(observation_id, {}).get("task_relation") == "contextual"
        for facet in reasoning.get(observation_id, {}).get("contextual_scope_facets", [])
    }
    contextual_scope_facets -= selected_scope_facets
    contextual_only_scope_facets = sorted(contextual_scope_facets)
    unresolved_scope_facets = [
        facet
        for facet in scope_facets
        if focused
        and " ".join(facet.lower().split()) not in selected_scope_facets
        and " ".join(facet.lower().split()) not in contextual_scope_facets
    ]
    direct_paper_ids = list(
        dict.fromkeys(
            str(observation.get("paper_id") or "")
            for observation in selected_observations
            if observation.get("task_relation") == "direct"
            and observation.get("task_stance") != "contradicts"
        )
    )
    contextual_paper_ids = list(
        dict.fromkeys(
            str(observation.get("paper_id") or "")
            for observation in selected_observations
            if canonical_task_relation(observation.get("task_relation"))
            == "contextual"
        )
    )
    contradictory_paper_ids = list(
        dict.fromkeys(
            str(observation.get("paper_id") or "")
            for observation in selected_observations
            if observation.get("task_stance") == "contradicts"
        )
    )
    claim_coverage_matrix = build_claim_coverage_matrix(
        scope_facets,
        selected_observations,
    )
    # Keep readiness and the exported coverage matrix on one source of truth.
    # Earlier per-observation sets can differ in casing or relation
    # normalization even though the matrix has already established coverage.
    unresolved_scope_facets = [
        str(row.get("facet") or "")
        for row in claim_coverage_matrix
        if row.get("facet")
        and str(row.get("status") or "") in {"uncovered", "contradictory_only"}
    ]
    selected_scope_facets = {
        " ".join(str(row.get("facet") or "").lower().split())
        for row in claim_coverage_matrix
        if str(row.get("status") or "") in {"direct", "contested"}
    }
    contextual_scope_facets = {
        " ".join(str(row.get("facet") or "").lower().split())
        for row in claim_coverage_matrix
        if str(row.get("status") or "") == "contextual"
    }
    contextual_only_scope_facets = sorted(contextual_scope_facets)
    direct_paper_ids = list(
        dict.fromkeys(
            str(paper_id)
            for row in claim_coverage_matrix
            for paper_id in row.get("direct_paper_ids", []) or []
            if paper_id
        )
    )
    contextual_paper_ids = list(
        dict.fromkeys(
            str(paper_id)
            for row in claim_coverage_matrix
            for paper_id in row.get("contextual_paper_ids", []) or []
            if paper_id
        )
    )
    contradictory_paper_ids = list(
        dict.fromkeys(
            str(paper_id)
            for row in claim_coverage_matrix
            for paper_id in row.get("contradictory_paper_ids", []) or []
            if paper_id
        )
    )
    contradiction_groups = build_contradiction_groups(
        claim_coverage_matrix,
        selected_observations,
    )
    if contextual_paper_ids and direct_paper_ids:
        selection_mode = "mixed_direct_contextual"
    elif contextual_paper_ids:
        selection_mode = "contextual_grounding"
    elif included_paper_ids:
        selection_mode = "explicit_papers"
    unresolved_constraints = [
        constraint
        for constraint in positive_constraints
        if constraint != scope and not any(constraint_matches(blob, constraint) for blob in selected_blobs)
    ]
    unresolved_constraints.extend(
        f"scope facet: {facet}"
        for facet in unresolved_scope_facets
        if f"scope facet: {facet}" not in unresolved_constraints
    )
    candidate_reading_paper_ids = []
    for paper_id, paper in paper_map.items():
        if (
            paper_id in selected_paper_ids
            or paper_id in excluded_paper_ids
            or paper.get("status") == "reject"
        ):
            continue
        metadata_blob = " ".join(
            [
                str(paper.get("title") or ""),
                str(paper.get("abstract") or ""),
                " ".join(str(tag) for tag in paper.get("tags", [])),
            ]
        ).lower()
        if not any(scope_phrase_match(facet, metadata_blob)["matched"] for facet in scope_facets):
            continue
        if review_domain_facets and not paper_domain_priors.get(paper_id, {}).get("matched"):
            continue
        if any(negative_constraint_matches(paper, metadata_blob, constraint) for constraint in negative_constraints):
            continue
        candidate_reading_paper_ids.append(paper_id)
    evidence_sufficiency = assess_grounding_sufficiency(
        task_type,
        selected_observations,
        selected_paper_ids,
        positive_constraints,
        unresolved_constraints,
        scope_facets=scope_facets if focused else [],
        direct_scope_facets=sorted(selected_scope_facets),
        contextual_scope_facets=contextual_only_scope_facets,
        selected_paper_statuses={
            paper_id: str((paper_map.get(paper_id) or {}).get("status") or "unread")
            for paper_id in selected_paper_ids
        },
        contradictory_paper_ids=contradictory_paper_ids,
    )
    contextual_action_paper_ids = [
        paper_id
        for paper_id in contextual_paper_ids
        if not unresolved_scope_facets
        or any(
            facet in paper_relevance_priors.get(paper_id, {}).get("matched_facets", [])
            for facet in unresolved_scope_facets
        )
    ]
    action_paper_ids = list(
        dict.fromkeys(
            contextual_action_paper_ids
            + [
                paper_id
                for paper_id in included_paper_ids
                if paper_id not in selected_paper_ids and paper_id not in excluded_paper_ids
            ]
            + candidate_reading_paper_ids
        )
    )
    if not direct_paper_ids and action_paper_ids:
        evidence_sufficiency["reasons"].insert(
            0,
            "Relevant or explicitly included papers are available, but matching direct page-level evidence has not been captured yet.",
        )
        evidence_sufficiency["recommended_action"] = (
            "Read or add scope-specific annotations for "
            + ", ".join(action_paper_ids[:5])
            + " before running synthesis again."
        )
        evidence_sufficiency["recommended_next_work"] = evidence_sufficiency[
            "recommended_action"
        ]
    if task_type == "related_work" and unresolved_scope_facets:
        evidence_sufficiency["status"] = "insufficient"
        evidence_sufficiency["recommended_action"] = (
            "Add direct annotation evidence for "
            + ", ".join(unresolved_scope_facets)
            + (
                " in " + ", ".join(action_paper_ids[:5])
                if action_paper_ids
                else ""
            )
            + " before running synthesis again."
        )
        evidence_sufficiency["recommended_next_work"] = evidence_sufficiency[
            "recommended_action"
        ]
        evidence_sufficiency["missing_requirements"] = list(
            dict.fromkeys(
                [
                    *evidence_sufficiency.get("missing_requirements", []),
                    "facet_coverage",
                ]
            )
        )
    elif task_type == "followup_search" and selection_mode == "contextual_grounding":
        evidence_sufficiency["status"] = "partial"
        evidence_sufficiency["output_mode"] = "search_seed_ready"
        evidence_sufficiency["supported_output_mode"] = "search_seed_ready"
        evidence_sufficiency.setdefault("reasons", []).insert(
            0,
            "The selected highlights provide contextual concepts, but do not directly state the requested scope.",
        )
    review["task_state"]["resolved_requirements"] = sorted(selected_scope_facets)
    review["task_state"]["unresolved_requirements"] = list(
        dict.fromkeys([*unresolved_scope_facets, *unresolved_constraints])
    )
    if review["task_state"].get("versions"):
        review["task_state"]["versions"][-1]["grounding_outcome"] = {
            "selected_paper_ids": selected_paper_ids,
            "resolved_scope_facets": sorted(selected_scope_facets),
            "contextual_scope_facets": contextual_only_scope_facets,
            "unresolved_scope_facets": unresolved_scope_facets,
            "sufficiency": evidence_sufficiency.get("status", "unknown"),
        }
    excluded = []
    for paper_id, paper in paper_map.items():
        if paper_id in selected_paper_ids:
            continue
        paper_reasons = [
            item
            for item in reasoning.values()
            if item.get("paper_id") == paper_id
        ]
        best = max(
            paper_reasons,
            key=lambda item: (
                bool(item.get("has_page_evidence")),
                int(item.get("meaningful_annotation_count") or 0),
                float(item.get("score") or 0),
            ),
            default={},
        )
        excluded.append(
            {
                "paper_id": paper_id,
                "title": str(paper.get("title") or ""),
                "reason": (
                    "explicitly excluded for this task"
                    if paper_id in excluded_paper_ids
                    else "outside the explicit paper inclusion range"
                    if included_paper_ids and paper_id not in included_paper_ids
                    else "explicitly included, but no page-level annotation evidence is available"
                    if paper_id in included_paper_ids and not paper.get("annotations")
                    else str(best.get("reason") or "no semantic evidence available")
                ),
                "score": float(best.get("score") or 0),
            }
        )
    for paper_id in out_of_session_paper_ids:
        paper = all_paper_map[paper_id]
        excluded.append(
            {
                "paper_id": paper_id,
                "title": str(paper.get("title") or ""),
                "reason": "outside the current literature-review session",
                "score": 0.0,
            }
        )
    annotation_diagnostics_by_id: dict[str, dict[str, Any]] = {}
    for observation_id, item in reasoning.items():
        for assessment in item.get("annotation_evidence", []) or []:
            annotation_id = str(assessment.get("annotation_id") or "")
            if not annotation_id:
                continue
            diagnostic = {
                **assessment,
                "paper_id": str(item.get("paper_id") or ""),
                "observation_id": observation_id,
                "selected_for_task": bool(item.get("selected"))
                and bool(assessment.get("task_relevant")),
            }
            existing = annotation_diagnostics_by_id.get(annotation_id)
            if not existing or (
                diagnostic["selected_for_task"]
                and not existing.get("selected_for_task")
            ):
                annotation_diagnostics_by_id[annotation_id] = diagnostic
    annotation_diagnostics = list(annotation_diagnostics_by_id.values())
    meaningful_annotation_count = sum(
        1 for item in annotation_diagnostics if item.get("meaningful")
    )
    task_relevant_annotation_count = sum(
        1
        for item in annotation_diagnostics
        if item.get("meaningful") and item.get("task_relevant")
    )
    meaningful_but_unrelated_paper_ids = list(
        dict.fromkeys(
            str(item.get("paper_id") or "")
            for item in annotation_diagnostics
            if item.get("meaningful") and not item.get("task_relevant")
        )
    )
    citation_range_paper_ids = [
        paper_id
        for paper_id in (
            included_paper_ids
            if included_paper_ids
            else list(paper_map)
        )
        if str((paper_map.get(paper_id) or {}).get("status") or "") == "cite"
        and paper_id not in excluded_paper_ids
    ]
    evidence_matched_paper_ids = list(
        dict.fromkeys(
            [
                *direct_paper_ids,
                *contextual_paper_ids,
                *contradictory_paper_ids,
            ]
        )
    )
    contextual_or_unmatched_paper_ids = [
        paper_id
        for paper_id in citation_range_paper_ids
        if paper_id not in direct_paper_ids
    ]
    selection = {
        "id": f"G-{uuid4().hex[:12]}",
        "created_at": now(),
        "request": request,
        "task_type": task_type,
        "task_frame": task_frame,
        "task_state": copy.deepcopy(review.get("task_state") or {}),
        "scope": scope,
        "literature_scope": literature_scope,
        "current_contribution": current_contribution,
        "research_gap_targets": research_gap_targets,
        "requested_synthesis_themes": requested_synthesis_themes,
        "positive_constraints": positive_constraints,
        "negative_constraints": negative_constraints,
        "included_paper_ids": included_paper_ids,
        "excluded_paper_ids": excluded_paper_ids,
        "citation_range_paper_ids": citation_range_paper_ids,
        "evidence_matched_paper_ids": evidence_matched_paper_ids,
        "contextual_or_unmatched_paper_ids": contextual_or_unmatched_paper_ids,
        "inclusion_mode": "explicit_papers" if included_paper_ids else "default_relevant_cite_with_annotations",
        "grounding_sources": grounding_sources,
        "review_id": str(review.get("review_id") or ""),
        "session_scoped": bool(review.get("review_id")),
        "eligible_session_paper_ids": list(paper_map),
        "out_of_session_paper_ids": out_of_session_paper_ids,
        "selection_mode": selection_mode,
        "terms": terms,
        "candidate_observation_ids": [
            str(observation.get("observation_id") or "")
            for observation in observations
        ],
        "selected_observation_ids": selected_observation_ids,
        "selected_paper_ids": selected_paper_ids,
        "selected_annotation_ids": selected_annotation_ids,
        "selected_claim_ids": selected_claim_ids,
        "direct_paper_ids": direct_paper_ids,
        "contextual_paper_ids": contextual_paper_ids,
        "contradictory_paper_ids": contradictory_paper_ids,
        "claim_coverage_matrix": claim_coverage_matrix,
        "contradiction_groups": contradiction_groups,
        "selected_scope_facets": sorted(selected_scope_facets),
        "contextual_scope_facets": sorted(contextual_scope_facets),
        "contextual_only_scope_facets": contextual_only_scope_facets,
        "unresolved_scope_facets": unresolved_scope_facets,
        "candidate_reading_paper_ids": candidate_reading_paper_ids,
        "selected_evidence": selected_observations,
        "annotation_evidence_diagnostics": annotation_diagnostics,
        "meaningful_annotation_count": meaningful_annotation_count,
        "task_relevant_annotation_count": task_relevant_annotation_count,
        "meaningful_but_unrelated_paper_ids": meaningful_but_unrelated_paper_ids,
        "excluded": excluded,
        "selection_reasoning": reasoning,
        "paper_relevance_priors": paper_relevance_priors,
        "evidence_sufficiency": evidence_sufficiency,
        "unresolved_ambiguities": (
            (
                ["The selected highlights are contextual rather than direct evidence for the requested scope."]
                if selection_mode == "contextual_grounding"
                else []
            )
            + (
                ["Some explicitly included papers are also explicitly excluded; exclusion takes precedence."]
                if set(included_paper_ids) & set(excluded_paper_ids)
                else []
            )
            + (
                ["The request does not identify a narrower scope than the overall review topic."]
                if not focused and task_type in {"related_work", "comparison"}
                else []
            )
        ),
        "confirmed_by_user": False,
    }
    common_ground = refresh_literature_common_ground(review, selection=selection)
    selection["common_ground_id"] = common_ground.get("common_ground_id")
    selection["common_ground_version"] = common_ground.get("common_ground_id")
    relation_records: list[dict[str, Any]] = []
    relation_modes: set[str] = set()
    observation_map = {
        str(observation.get("observation_id") or ""): observation
        for observation in observations
        if isinstance(observation, dict)
    }
    for observation_id, item in reasoning.items():
        observation = observation_map.get(str(observation_id), {})
        facet_relations = [
            relation
            for assessment in item.get("annotation_evidence") or []
            if isinstance(assessment, dict)
            for relation in assessment.get("facet_relations") or []
            if isinstance(relation, dict)
        ]
        confidence = max(
            [float(relation.get("confidence") or 0.0) for relation in facet_relations]
            or [min(1.0, max(0.0, float(item.get("scope_coverage") or 0.0)))]
        )
        adjudications = [
            relation
            for relation in facet_relations
            if relation.get("adjudication_source")
        ]
        adjudication_sources = {
            str(relation.get("adjudication_source") or "").lower()
            for relation in adjudications
        }
        decision_mode = (
            "user_corrected"
            if any("user" in source or "correction" in source for source in adjudication_sources)
            else "hybrid_deterministic_llm"
            if adjudications
            else "deterministic"
        )
        relation_modes.add(decision_mode)
        relation_records.append(
            task_evidence_relation(
                evidence_id=str(observation_id),
                relation=str(item.get("task_relation") or "unrelated"),
                confidence=confidence,
                rationale=str(item.get("reason") or ""),
                decision_mode=decision_mode,
                deterministic_decision={
                    "score": item.get("score"),
                    "scope_coverage": item.get("scope_coverage"),
                    "matched_scope_facets": item.get("matched_scope_facets") or [],
                    "paper_relevance_prior": item.get("paper_relevance_prior") or {},
                },
                llm_verification={"adjudications": adjudications},
                entity_refs=[str(item.get("paper_id") or "")],
                artifact_refs=list(observation.get("artifact_refs") or []),
                provenance_refs=[
                    str(observation_id),
                    *(observation.get("episode_ids") or observation.get("episode_refs") or []),
                    *(observation.get("event_ids") or observation.get("event_refs") or []),
                    *(
                        str(assessment.get("annotation_id") or "")
                        for assessment in item.get("annotation_evidence") or []
                        if isinstance(assessment, dict)
                    ),
                ],
                paper_id=str(item.get("paper_id") or ""),
                selected=bool(item.get("selected")),
            )
        )
    selected_relation_confidences = [
        float(record.get("confidence") or 0.0)
        for record in relation_records
        if record.get("evidence_id") in selected_observation_ids
    ]
    pipeline = record_grounding_pipeline(
        review,
        case_id="literature_review",
        session_id=review_identifier(review),
        task_state=review.get("task_state") or {},
        request=request,
        task_frame=task_frame,
        relations=relation_records,
        candidate_evidence_ids=list(selection.get("candidate_observation_ids") or []),
        selected_evidence_ids=selected_observation_ids,
        excluded_evidence=excluded,
        selection_id=str(selection.get("id") or ""),
        selection_confidence=(
            sum(selected_relation_confidences) / len(selected_relation_confidences)
            if selected_relation_confidences
            else 0.0
        ),
        selection_rationale=(
            "Apply task-evidence relations, explicit paper range, user judgments, "
            "annotation eligibility, and exclusion constraints."
        ),
        sufficiency=evidence_sufficiency,
        relation_decision_mode=(
            "user_corrected"
            if "user_corrected" in relation_modes
            else "hybrid_deterministic_llm"
            if "hybrid_deterministic_llm" in relation_modes
            else "deterministic"
        ),
        relation_rationale=(
            "Classify each semantic observation against the task facets, with "
            "LLM adjudication retained as auxiliary verification when available."
        ),
        provenance={
            "common_ground_id": common_ground.get("common_ground_id"),
            "grounding_correction_ids": [
                str(item.get("correction_id") or "")
                for item in review.get("grounding_corrections") or []
                if isinstance(item, dict)
            ],
        },
    )
    selection["grounding_pipeline_id"] = pipeline["pipeline_id"]
    selection["task_evidence_relation_ids"] = [
        str(record.get("relation_id") or "") for record in relation_records
    ]
    return selection


def create_grounding_selection(
    review: dict[str, Any],
    request: str,
    *,
    task_type: str = "related_work",
) -> dict[str, Any]:
    selection = build_grounding_selection(
        review,
        request,
        task_type=task_type,
        persist=True,
    )
    review.setdefault("grounding_selections", []).append(selection)
    review["active_grounding_selection_id"] = selection["id"]
    review["current_step"] = "grounding_selected"
    write_review_state(review)
    append_review_event(
        {
            "type": "grounding_selection_created",
            "selection_id": selection["id"],
            "task_type": task_type,
            "scope": selection["scope"],
            "literature_scope": selection.get("literature_scope", []),
            "current_contribution": selection.get("current_contribution", {}),
            "research_gap_targets": selection.get("research_gap_targets", []),
            "positive_constraints": selection["positive_constraints"],
            "negative_constraints": selection["negative_constraints"],
            "included_paper_ids": selection["included_paper_ids"],
            "excluded_paper_ids": selection["excluded_paper_ids"],
            "inclusion_mode": selection["inclusion_mode"],
            "grounding_sources": selection["grounding_sources"],
            "task_frame": selection.get("task_frame", {}),
            "selection_mode": selection["selection_mode"],
            "evidence_sufficiency": selection["evidence_sufficiency"],
            "selected_paper_ids": selection["selected_paper_ids"],
            "direct_paper_ids": selection["direct_paper_ids"],
            "contextual_paper_ids": selection["contextual_paper_ids"],
            "contradictory_paper_ids": selection.get("contradictory_paper_ids", []),
            "meaningful_annotation_count": selection.get("meaningful_annotation_count", 0),
            "task_relevant_annotation_count": selection.get("task_relevant_annotation_count", 0),
            "selected_observation_ids": selection["selected_observation_ids"],
            "selected_claim_ids": selection["selected_claim_ids"],
            "selected_scope_facets": selection["selected_scope_facets"],
            "contextual_only_scope_facets": selection.get("contextual_only_scope_facets", []),
            "unresolved_scope_facets": selection["unresolved_scope_facets"],
            "candidate_reading_paper_ids": selection["candidate_reading_paper_ids"],
            "paper_relevance_priors": selection["paper_relevance_priors"],
        }
    )
    return selection


def annotation_evidence_id(annotation: dict[str, Any]) -> str:
    return str(
        annotation.get("zotero_annotation_key")
        or annotation.get("annotation_id")
        or f"A-{hashlib.sha1(annotation_identity(annotation).encode('utf-8')).hexdigest()[:12]}"
    )


def grounded_review_view(
    review: dict[str, Any],
    selection: dict[str, Any],
) -> dict[str, Any]:
    selected_paper_ids = {
        str(paper_id)
        for paper_id in selection.get("selected_paper_ids", [])
    }
    selected_annotation_ids = {
        str(annotation_id)
        for annotation_id in selection.get("selected_annotation_ids", [])
    }
    scoped = copy.deepcopy(review)
    scoped["topic"] = str(selection.get("scope") or review.get("topic") or "")
    scoped["prompt"] = str(selection.get("request") or review.get("prompt") or "")
    scoped["papers"] = [
        paper
        for paper in scoped.get("papers", [])
        if str(paper.get("id") or "") in selected_paper_ids
    ]
    for paper in scoped["papers"]:
        paper["annotations"] = [
            annotation
            for annotation in paper.get("annotations", [])
            if isinstance(annotation, dict)
            and annotation_evidence_id(annotation) in selected_annotation_ids
        ]
    scoped["semantic_observations"] = [
        copy.deepcopy(observation)
        for observation in selection.get("selected_evidence", [])
        if isinstance(observation, dict)
    ]
    selected_claim_ids = {
        str(claim_id)
        for claim_id in selection.get("selected_claim_ids", [])
    }
    original_claims = {
        str(claim.get("claim_id") or ""): claim
        for claim in review.get("claim_evidence_ledger", []) or []
        if isinstance(claim, dict) and str(claim.get("claim_id") or "") in selected_claim_ids
    }
    scoped_claims = []
    for observation in scoped["semantic_observations"]:
        claim_id = str(observation.get("claim_id") or "")
        claim = copy.deepcopy(original_claims.get(claim_id, {}))
        claim["claim_id"] = claim_id
        claim["claim"] = str(
            observation.get("content_interpretation")
            or observation.get("claim")
            or ""
        )
        claim["paper_ids"] = [str(observation.get("paper_id") or "")]
        selected_evidence = [
            {
                "paper_id": str(observation.get("paper_id") or ""),
                "annotation_id": str(ref.get("annotation_id") or ""),
                "page": ref.get("page"),
                "source_path": ref.get("source_path"),
                "summary": ref.get("summary"),
            }
            for ref in observation.get("evidence_refs", []) or []
            if isinstance(ref, dict)
            and str(ref.get("annotation_id") or "") in selected_annotation_ids
        ]
        task_relation = str(observation.get("task_relation") or "direct")
        task_stance = str(observation.get("task_stance") or "neutral")
        claim["task_relation"] = task_relation
        claim["stance"] = task_stance
        if task_stance == "contradicts":
            claim["supporting_evidence"] = []
            claim["contradicting_evidence"] = selected_evidence
            claim["contradiction_status"] = "contradicted"
            claim["status"] = "contested"
            claim["support_strength"] = "contradictory_evidence"
        else:
            claim["supporting_evidence"] = selected_evidence
        scoped_claims.append(claim)
    scoped["claim_evidence_ledger"] = scoped_claims
    scoped["interaction_episodes"] = [
        copy.deepcopy(episode)
        for episode in review.get("interaction_episodes", []) or []
        if isinstance(episode, dict)
        and set(str(value) for value in episode.get("paper_ids", []) or []) & selected_paper_ids
    ]
    scoped["grounding_selection"] = copy.deepcopy(selection)
    return scoped


def theme_clusters(review: dict[str, Any]) -> dict[str, list[str]]:
    clusters: dict[str, list[str]] = {theme: [] for theme in THEME_CONCEPTS}
    clusters["other"] = []
    for paper in review.get("papers", []):
        if paper.get("status") == "reject":
            continue
        for theme in paper_themes(paper):
            clusters.setdefault(theme, []).append(str(paper.get("id") or ""))
    return {theme: ids for theme, ids in clusters.items() if ids}


def status_theme_counts(review: dict[str, Any], status: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for paper in review.get("papers", []):
        if paper.get("status", "unread") != status:
            continue
        for theme in paper_themes(paper):
            counts[theme] = counts.get(theme, 0) + 1
    return counts


def adaptive_search_recommendations(review: dict[str, Any]) -> dict[str, Any]:
    cite_counts = status_theme_counts(review, "cite")
    maybe_counts = status_theme_counts(review, "maybe")
    reject_counts = status_theme_counts(review, "reject")
    coverage = infer_coverage(review)
    weak = [category for category, ids in coverage.items() if not ids]
    topic = str(review.get("topic") or "")
    reasons: list[str] = []

    rejected_se = reject_counts.get("software engineering agents", 0)
    useful_se = cite_counts.get("software engineering agents", 0) + maybe_counts.get("software engineering agents", 0)
    useful_interface = (
        cite_counts.get("CLI/chat interfaces", 0)
        + cite_counts.get("human-AI collaboration", 0)
        + cite_counts.get("workflow provenance", 0)
        + maybe_counts.get("CLI/chat interfaces", 0)
        + maybe_counts.get("workflow provenance", 0)
    )
    if rejected_se >= 2 and useful_interface >= 1:
        reasons.append("Several software-engineering-agent papers were rejected or deprioritized, so the next search should move broader than coding agents.")
    for facet in weak[:3]:
        reasons.append(f"Coverage for {facet} is weak.")
    if not reasons:
        reasons.append("No sharp search correction emerged yet; search should broaden around the main topic and known gaps.")
    frame = build_task_frame(
        f"find more papers about {topic}",
        domain_hint="literature_review",
    )
    if rejected_se >= 2 and useful_interface >= 1:
        frame["negative_constraints"] = list(
            dict.fromkeys(
                list(frame.get("negative_constraints", []))
                + ["programming-only agents"]
            )
        )
    positive_texts = []
    negative_texts = []
    for paper in review.get("papers", []) or []:
        evidence = " ".join(
            [
                str(paper.get("title") or ""),
                str(paper.get("abstract") or ""),
                " ".join(
                    annotation_text(annotation)
                    for annotation in paper.get("annotations", []) or []
                    if isinstance(annotation, dict)
                ),
            ]
        )
        if paper.get("status") in {"cite", "maybe"}:
            positive_texts.append(evidence)
        elif paper.get("status") == "reject":
            negative_texts.append(evidence)
    portfolio = rank_query_portfolio(
        frame,
        positive_texts=positive_texts,
        negative_texts=negative_texts,
        unresolved_facets=weak,
        previous_queries=list(review.get("search_queries", []) or []),
        max_queries=6,
    )
    summary = query_portfolio_summary(portfolio)
    return {
        **summary,
        "reasons": reasons,
        "weak_categories": weak,
        "task_frame": frame,
    }


def update_adaptive_search_queries(review: dict[str, Any]) -> dict[str, Any]:
    recommendations = adaptive_search_recommendations(review)
    merged = list(review.get("search_queries", []))
    for query in recommendations.get("queries", []):
        if query not in merged:
            merged.append(query)
    update_review_queries(review, merged)
    review["adaptive_search"] = {"updated_at": now(), **recommendations}
    write_review_state(review)
    append_review_event({"type": "adaptive_search_queries_updated", **recommendations})
    return recommendations


def recommend_next_step(review: dict[str, Any]) -> dict[str, Any]:
    scoped_papers = current_review_papers(review)
    paper_count = len(scoped_papers)
    search_count = len(review.get("search_sessions", []))

    def has_annotation_evidence(paper: dict[str, Any]) -> bool:
        return any(
            annotation_quality_assessment(annotation).get("usable_page_evidence")
            for annotation in paper.get("annotations", []) or []
            if isinstance(annotation, dict)
        )

    def has_readable_artifact(paper: dict[str, Any]) -> bool:
        local_path = str(paper.get("local_pdf_path") or "").strip()
        return bool(
            (local_path and Path(local_path).expanduser().is_file())
            or paper.get("zotero_key")
            or paper.get("zotero_item_id")
        )

    cited_papers = [
        paper for paper in scoped_papers if str(paper.get("status") or "") == "cite"
    ]
    synthesis_papers = [paper for paper in cited_papers if has_annotation_evidence(paper)]
    synthesis_task_frame = build_task_frame(
        f"write related work about {review.get('topic', '')}",
        domain_hint="literature_review",
    )
    synthesis_routing_review = copy.deepcopy(review)
    synthesis_routing_review["papers"] = copy.deepcopy(scoped_papers)
    synthesis_route = route_external_app_need(
        synthesis_task_frame,
        literature_review=synthesis_routing_review,
    )
    synthesis_ready = (
        len(synthesis_papers) >= 2
        and str(synthesis_route.get("route") or "") == "internal"
        and str(synthesis_route.get("need") or "") == "not_needed"
    )
    coverage = infer_coverage(review)
    weak = [category for category, ids in coverage.items() if len(ids) == 0]

    def finalize(recommendation: dict[str, Any]) -> dict[str, Any]:
        step = str(recommendation.get("step") or "")
        task_prompt = {
            "search": f"find papers about {review.get('topic', '')}",
            "zotero_or_pdf": f"read and annotate papers about {review.get('topic', '')}",
            "citation_decisions": f"choose which papers to cite about {review.get('topic', '')}",
            "organize_corpus": f"organize related work about {review.get('topic', '')}",
            "citation_expansion": (
                f"find more papers for evidence gaps about {review.get('topic', '')}"
            ),
            "synthesis": f"write related work about {review.get('topic', '')}",
        }.get(step, str(review.get("topic") or ""))
        task_frame = build_task_frame(task_prompt, domain_hint="literature_review")
        task_frame["explicit_apps"] = []
        recommendation["task_frame"] = task_frame
        if not recommendation.get("app_route"):
            recommendation["app_route"] = route_external_app_need(
                task_frame,
                literature_review=review,
            )
        return recommendation

    if str(review.get("workflow_origin") or "") == "corpus_first":
        # Imported lazily to keep the shared review schema independent of the
        # corpus adapter while still using one next-step contract.
        from literature.literature_corpus import assess_literature_corpus

        corpus_assessment = assess_literature_corpus(review)
        corpus_step = str(corpus_assessment.get("next_step") or "")
        if corpus_step:
            recommendation = {
                "step": corpus_step,
                "reason": str(corpus_assessment.get("reason") or ""),
                "paper_ids": list(corpus_assessment.get("paper_ids") or []),
                "weak_categories": list(corpus_assessment.get("missing_requirements") or []),
                "corpus_assessment": corpus_assessment,
            }
            if corpus_step == "search":
                recommendation["query_index"] = min(search_count, 4)
            return finalize(recommendation)

    if search_count == 0:
        return finalize({
            "step": "search",
            "reason": "Start with an observed search to collect paper candidates.",
            "query_index": 0,
        })
    if synthesis_ready:
        synthesis_ids = [str(paper.get("id") or "") for paper in synthesis_papers]
        bibliography_only_ids = [
            str(paper.get("id") or "")
            for paper in cited_papers
            if not has_annotation_evidence(paper)
        ]
        reason = (
            f"Ready to plan synthesis: {len(synthesis_ids)} cite-selected papers have "
            "annotations. Review their evidence and confirm the Related Work "
            "structure before generating. Final citation coverage depends on that review."
        )
        if bibliography_only_ids:
            reason += (
                " Cited papers without annotations will remain bibliography-only: "
                + ", ".join(bibliography_only_ids)
                + "."
            )
        return finalize({
            "step": "synthesis",
            "reason": reason,
            "paper_ids": synthesis_ids,
            "bibliography_only_paper_ids": bibliography_only_ids,
            "weak_categories": weak,
            "app_route": synthesis_route,
        })
    if paper_count < 3:
        return finalize({
            "step": "search",
            "reason": (
                f"Only {paper_count} papers are in the review state. "
                "That is usually too small for reliable coverage analysis, gap finding, or a useful related-work synthesis."
            ),
            "query_index": min(search_count, 4),
            "warning": "Proceeding to Zotero/PDF reading is allowed, but the analysis may be incomplete until more papers are collected.",
        })
    if not synthesis_ready:
        papers_needing_evidence = [
            str(paper.get("id") or "")
            for paper in scoped_papers
            if str(paper.get("status") or "") != "reject"
            and (
                not has_annotation_evidence(paper)
                or str(paper.get("status") or "") != "cite"
            )
        ]
        if not papers_needing_evidence:
            papers_needing_evidence = [
                str(paper.get("id") or "")
                for paper in scoped_papers
                if paper.get("reading_status", paper.get("status")) == "unread"
            ]
        readable_ids = [
            paper_id
            for paper_id in papers_needing_evidence
            if has_readable_artifact(
                next(
                    paper
                    for paper in scoped_papers
                    if str(paper.get("id") or "") == paper_id
                )
            )
        ]
        manual_pdf_ids = [
            paper_id
            for paper_id in papers_needing_evidence
            if paper_id not in readable_ids
        ]
        recommended_reading_ids = readable_ids or manual_pdf_ids
        target_label = ", ".join(recommended_reading_ids[:5])
        if len(recommended_reading_ids) > 5:
            target_label += f", and {len(recommended_reading_ids) - 5} more"
        reason = (
            f"{len(synthesis_papers)} cited papers currently have annotations; at least "
            f"2 are needed. Read and annotate: {target_label}."
        )
        if readable_ids and manual_pdf_ids:
            reason += " Manual PDF access is still needed for: " + ", ".join(
                manual_pdf_ids
            ) + "."
        elif manual_pdf_ids and not readable_ids:
            reason = (
                f"{len(synthesis_papers)} cited papers currently have annotations; at least "
                "2 are needed. Add or download PDFs for: "
                + ", ".join(manual_pdf_ids)
                + "."
            )
        if len(synthesis_papers) >= 2:
            reason = (
                f"{len(synthesis_papers)} cited papers have annotations, but the current topic still "
                "lacks sufficient task-relevant evidence. Add topic-specific annotations or revise "
                f"the cited range: {', '.join(str(paper.get('id') or '') for paper in synthesis_papers)}."
            )
        return finalize({
            "step": "zotero_or_pdf",
            "reason": reason,
            "weak_categories": weak,
            "paper_ids": (
                [str(paper.get("id") or "") for paper in synthesis_papers]
                if len(synthesis_papers) >= 2
                else recommended_reading_ids
            ),
            "manual_pdf_paper_ids": manual_pdf_ids,
        })
    if paper_count < 8:
        return finalize({
            "step": "search",
            "reason": (
                f"The current {paper_count} papers have enough initial reading evidence to support a more targeted search round."
            ),
            "query_index": min(search_count, 4),
        })
    if weak:
        adaptive = adaptive_search_recommendations(review)
        return finalize({
            "step": "citation_expansion",
            "reason": f"Weak coverage: {', '.join(weak[:3])}. Adaptive search can target these gaps.",
            "weak_categories": weak,
            "adaptive_queries": adaptive.get("queries", []),
        })
    return finalize(
        {
            "step": "synthesis",
            "reason": "The collection has enough judged papers to draft a synthesis.",
            "weak_categories": weak,
        }
    )


def render_next_step(review: dict[str, Any]) -> str:
    recommendation = recommend_next_step(review)
    step = recommendation["step"]
    lines = [f"Recommended next step: {step}", f"- Reason: {recommendation['reason']}"]
    app_route = recommendation.get("app_route") or {}
    if app_route:
        lines.append(
            f"- Capability route: {app_route.get('route')} "
            f"({app_route.get('need')}, confidence {app_route.get('confidence')})"
        )
    if step == "search":
        query_index = int(recommendation.get("query_index") or 0)
        analysis = review_task_analysis(review, query_index)
        lines.append(f"- Open observed search: {analysis['suggested_url']}")
    elif step == "zotero_or_pdf":
        lines.append("- Observe Zotero while you save/tag papers with `/literature-observe-zotero <export.bib|csv|json>`.")
        lines.append("- Observe PDF reading while you annotate with `/literature-observe-pdf <pdf-or-folder> [paper]`.")
        lines.append("- You can also import existing artifacts with `/literature-import-zotero ...` or `/literature-import-pdf-annotations ...`.")
    elif step == "citation_expansion":
        lines.append("- Use ResearchRabbit, Connected Papers, or Semantic Scholar from the strongest seed papers.")
        lines.append("- Record new papers with Zotero import or `/literature-add-paper`.")
    else:
        lines.append("- Generate outputs with `/literature-synthesis`.")
    return "\n".join(lines)


def render_paper_table(review: dict[str, Any]) -> str:
    if not review.get("papers"):
        return "No papers recorded yet."
    lines = ["Recorded papers:"]
    for paper in review.get("papers", []):
        authors = ", ".join(paper.get("authors", [])[:3])
        year = paper.get("year", "")
        venue = paper.get("venue", "")
        lines.append(
            f"- {paper.get('id')} [{paper.get('status', 'unread')}] {paper.get('title', '')}"
            + (f" ({year})" if year else "")
            + (f" - {authors}" if authors else "")
            + (f" - {venue}" if venue else "")
        )
    return "\n".join(lines)


def synthesis_markdown(review: dict[str, Any]) -> str:
    counts = status_counts(review)
    coverage = infer_coverage(review)
    lines = [
        "# Literature Review Synthesis",
        "",
        f"Generated: {now()}",
        f"Topic: {review.get('topic', '')}",
        "",
        "## Collection",
        "",
        f"- Total papers: {len(review.get('papers', []))}",
        f"- Reading complete: {counts.get('read', 0)}",
        f"- Unread: {counts.get('unread', 0)}",
        f"- Cite: {counts.get('cite', 0)}",
        f"- Maybe: {counts.get('maybe', 0)}",
        f"- Reject: {counts.get('reject', 0)}",
        f"- Unjudged: {counts.get('unjudged', 0)}",
        "",
        "## Coverage Map",
        "",
    ]
    for category, ids in coverage.items():
        lines.append(f"- {category}: {len(ids)} paper(s) {', '.join(ids[:8])}")
    lines.extend(["", "## Cite Papers", ""])
    cite_papers = [paper for paper in review.get("papers", []) if paper.get("status") == "cite"]
    if not cite_papers:
        lines.append("- None marked cite yet.")
    for paper in cite_papers:
        lines.append(f"### {paper.get('id')} - {paper.get('title', '')}")
        if paper.get("authors"):
            lines.append(f"- Authors: {', '.join(paper.get('authors', []))}")
        if paper.get("year") or paper.get("venue"):
            lines.append(f"- Venue/year: {paper.get('venue', '')} {paper.get('year', '')}".strip())
        for note in paper.get("notes", [])[:4]:
            if isinstance(note, dict) and note.get("text"):
                lines.append(f"- Note: {note['text']}")
        for annotation in paper.get("annotations", [])[:4]:
            text = annotation.get("text") or f"{annotation.get('type', 'annotation')} on page {annotation.get('page')}"
            lines.append(f"- Annotation: {compact_text(text, 220)}")
        lines.append("")
    lines.extend(
        [
            "## Gap Statement",
            "",
            "Few collected papers directly connect CLI/chat as a coordination layer with read-back from mature existing applications. Use this as a working gap unless later searches find direct prior work.",
            "",
            "## Suggested Next Searches",
            "",
        ]
    )
    for query in review.get("search_queries", [])[:5]:
        lines.append(f"- {query}")
    return "\n".join(lines).rstrip() + "\n"


def paper_matrix_rows(review: dict[str, Any]) -> list[list[str]]:
    rows = []
    for paper in review.get("papers", []):
        rows.append(
            [
                str(paper.get("id") or ""),
                str(paper.get("status") or "unread"),
                compact_text(str(paper.get("title") or ""), 90),
                str(paper.get("year") or ""),
                compact_text(str(paper.get("venue") or ""), 35),
                ", ".join(paper_themes(paper)[:3]),
                str(len(paper.get("annotations", []) or [])),
                compact_text(paper_evidence_summary(paper) or "; ".join(str(note.get("text", "")) for note in paper.get("notes", []) if isinstance(note, dict)), 160),
            ]
        )
    return rows


def markdown_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        escaped = [str(cell).replace("|", "\\|").replace("\n", " ") for cell in row]
        lines.append("| " + " | ".join(escaped) + " |")
    return lines


def citation_groups(review: dict[str, Any]) -> dict[str, list[str]]:
    groups = {
        "Core citations": [],
        "Background / maybe": [],
        "Rejected or out of scope": [],
        "Unread / needs review": [],
    }
    for paper in review.get("papers", []):
        paper_id = str(paper.get("id") or "")
        status = str(paper.get("status") or "unread")
        if status == "cite":
            groups["Core citations"].append(paper_id)
        elif status == "maybe":
            groups["Background / maybe"].append(paper_id)
        elif status == "reject":
            groups["Rejected or out of scope"].append(paper_id)
        else:
            groups["Unread / needs review"].append(paper_id)
    return groups


def gap_analysis(review: dict[str, Any]) -> list[str]:
    coverage = infer_coverage(review)
    adaptive = adaptive_search_recommendations(review)
    gaps = []
    for category, ids in coverage.items():
        if not ids:
            gaps.append(f"- {category}: no direct evidence yet.")
        elif len(ids) == 1:
            gaps.append(f"- {category}: only one supporting paper ({ids[0]}), so coverage is thin.")
    for reason in adaptive.get("reasons", [])[:4]:
        gaps.append(f"- Search implication: {reason}")
    if not gaps:
        gaps.append("- No major coverage gaps detected from the current coding, but this should be checked against the final argument.")
    return gaps


def draft_related_work_section(review: dict[str, Any]) -> list[str]:
    clusters = theme_clusters(review)
    judged_ids = {
        str(paper.get("id") or "")
        for paper in review.get("papers", [])
        if paper.get("status") in {"cite", "maybe"}
    }
    fallback_ids = {
        str(paper.get("id") or "")
        for paper in review.get("papers", [])
        if paper.get("status") != "reject"
    }
    eligible_ids = judged_ids or fallback_ids
    evidence_clusters = {
        theme: [paper_id for paper_id in ids if paper_id in eligible_ids]
        for theme, ids in clusters.items()
    }
    evidence_clusters = {
        theme: ids
        for theme, ids in evidence_clusters.items()
        if ids
    }
    if not evidence_clusters:
        return [
            "The current review state does not yet contain non-rejected papers with enough coded evidence to draft a related-work section.",
            "Collect, annotate, and mark papers before treating this section as evidence-backed prose.",
        ]

    lines = [
        (
            f"The current review contains {len(eligible_ids)} "
            f"{'judged cite/maybe paper' if judged_ids else 'non-rejected candidate paper'}"
            f"{'' if len(eligible_ids) == 1 else 's'} across {len(evidence_clusters)} evidence-derived theme cluster"
            f"{'' if len(evidence_clusters) == 1 else 's'}."
        ),
        "",
    ]
    for theme, ids in sorted(evidence_clusters.items(), key=lambda item: (-len(item[1]), item[0])):
        paper_descriptions = []
        evidence_descriptions = []
        for paper_id in ids[:4]:
            paper = find_paper(review, paper_id) or {}
            title = compact_text(str(paper.get("title") or paper_id), 90)
            paper_descriptions.append(f"{title} ({paper_id})")
            evidence = paper_evidence_summary(paper, limit=170)
            if evidence:
                evidence_descriptions.append(f"{paper_id}: {evidence}")
        paragraph = (
            f"The {theme} cluster is represented by "
            + "; ".join(paper_descriptions)
            + "."
        )
        if evidence_descriptions:
            paragraph += " Recorded notes and annotations indicate: " + " / ".join(evidence_descriptions) + "."
        lines.append(paragraph)

    coverage = infer_coverage(review)
    missing = [category for category, ids in coverage.items() if not ids]
    thin = [f"{category} ({ids[0]})" for category, ids in coverage.items() if len(ids) == 1]
    if missing:
        lines.append(
            "The current collection has no directly coded evidence for "
            + ", ".join(missing)
            + "; claims about these areas should remain open research gaps until additional papers are reviewed."
        )
    if thin:
        lines.append(
            "Coverage remains thin for "
            + ", ".join(thin)
            + ", so these parts of the argument currently depend on a single paper."
        )
    return lines


def structured_review_markdown(review: dict[str, Any]) -> str:
    counts = status_counts(review)
    clusters = theme_clusters(review)
    groups = citation_groups(review)
    adaptive = adaptive_search_recommendations(review)
    lines = [
        "# Structured Literature Review Artifact",
        "",
        f"Generated: {now()}",
        f"Topic: {review.get('topic', '')}",
        "",
        "## Review State",
        "",
        f"- Total papers: {len(review.get('papers', []))}",
        f"- Reading complete: {counts.get('read', 0)}",
        f"- Unread: {counts.get('unread', 0)}",
        f"- Cite: {counts.get('cite', 0)}",
        f"- Maybe: {counts.get('maybe', 0)}",
        f"- Reject: {counts.get('reject', 0)}",
        f"- Unjudged: {counts.get('unjudged', 0)}",
        "",
        "## Paper Matrix",
        "",
    ]
    lines.extend(markdown_table(["ID", "Status", "Title", "Year", "Venue", "Themes", "Ann.", "Evidence notes"], paper_matrix_rows(review)))
    lines.extend(["", "## Paper-Level Evidence Read-Back", ""])
    for paper in review.get("papers", []):
        summary = paper_evidence_summary(paper, limit=260)
        if summary:
            lines.append(f"- {paper.get('id')}: {summary}")
    if not any(paper_evidence_summary(paper) for paper in review.get("papers", [])):
        lines.append("- No annotation or note evidence has been attached to papers yet.")
    lines.extend(["", "## Claim-Evidence Ledger", ""])
    claims = [
        claim
        for claim in review.get("claim_evidence_ledger", []) or []
        if isinstance(claim, dict)
    ]
    if claims:
        for claim in claims:
            supporting = claim.get("supporting_evidence") or []
            refs = ", ".join(
                f"{ref.get('paper_id')} p.{ref.get('page', '?')} [{ref.get('annotation_id', '')}]"
                for ref in supporting
            )
            lines.append(
                f"- {claim.get('claim_id')}: {claim.get('claim')} "
                f"(status={claim.get('status')}; evidence={refs or 'none'}; contradictions={claim.get('contradiction_status')})"
            )
    else:
        lines.append("- No claim-level evidence has been derived yet.")
    lines.extend(["", "## Interaction Episodes", ""])
    episodes = [
        episode
        for episode in review.get("interaction_episodes", []) or []
        if isinstance(episode, dict)
    ]
    if episodes:
        for episode in episodes[-12:]:
            lines.append(
                f"- {episode.get('episode_id')}: {episode.get('activity_description', 'Observed review activity.')} "
                f"(status={episode.get('status', 'finalized')}; papers={', '.join(episode.get('paper_ids', [])) or 'none'})"
            )
    else:
        lines.append("- No observer-backed interaction episodes are available.")
    lines.extend(["", "## Theme Clusters", ""])
    for theme, ids in clusters.items():
        lines.append(f"### {theme}")
        for paper_id in ids:
            paper = find_paper(review, paper_id) or {}
            lines.append(f"- {paper_id}: {paper.get('title', '')}")
        lines.append("")
    lines.extend(["## Citation Groups", ""])
    for group, ids in groups.items():
        lines.append(f"### {group}")
        if not ids:
            lines.append("- None")
        for paper_id in ids:
            paper = find_paper(review, paper_id) or {}
            lines.append(f"- {paper_id}: {paper.get('title', '')}")
        lines.append("")
    lines.extend(["## Gap Analysis", ""])
    lines.extend(gap_analysis(review))
    lines.extend(["", "## Adaptive Next Searches", ""])
    for reason in adaptive.get("reasons", [])[:5]:
        lines.append(f"- Reason: {reason}")
    for query in adaptive.get("queries", [])[:6]:
        lines.append(f"- Query: {query}")
    lines.extend(["", "## Draft Related Work Section", ""])
    lines.extend(draft_related_work_section(review))
    return "\n".join(lines).rstrip() + "\n"


def scoped_review_markdown(
    review: dict[str, Any],
    selection: dict[str, Any],
) -> str:
    scoped = grounded_review_view(review, selection)
    body = structured_review_markdown(scoped)
    audit_lines = [
        "# Task-Conditioned Literature Synthesis",
        "",
        f"Generated: {now()}",
        f"Request: {selection.get('request', '')}",
        f"Scope: {selection.get('scope', '')}",
        f"Grounding selection: {selection.get('id', '')}",
        "",
        "## Grounding Selection",
        "",
        f"- Candidate semantic observations: {len(selection.get('candidate_observation_ids', []))}",
        f"- Selected semantic observations: {len(selection.get('selected_observation_ids', []))}",
        f"- Selected papers: {', '.join(selection.get('selected_paper_ids', [])) or 'None'}",
        f"- Selected annotations: {', '.join(selection.get('selected_annotation_ids', [])) or 'None'}",
        f"- Selected claims: {', '.join(selection.get('selected_claim_ids', [])) or 'None'}",
        (
            "- Annotation evidence: "
            f"{selection.get('meaningful_annotation_count', 0)} meaningful; "
            f"{selection.get('task_relevant_annotation_count', 0)} task-relevant"
        ),
        f"- Covered scope facets: {'; '.join(selection.get('selected_scope_facets', [])) or 'None'}",
        f"- Contextual-only scope facets: {'; '.join(selection.get('contextual_only_scope_facets', [])) or 'None'}",
        f"- Unresolved scope facets: {'; '.join(selection.get('unresolved_scope_facets', [])) or 'None'}",
        f"- Candidate papers to read/annotate: {', '.join(selection.get('candidate_reading_paper_ids', [])) or 'None'}",
        f"- Positive constraints: {'; '.join(selection.get('positive_constraints', [])) or 'None'}",
        f"- Negative constraints: {'; '.join(selection.get('negative_constraints', [])) or 'None'}",
        f"- Inclusion mode: {selection.get('inclusion_mode', 'default_relevant_cite_with_annotations')}",
        f"- Papers explicitly included: {', '.join(selection.get('included_paper_ids', [])) or 'None'}",
        f"- Papers excluded for this task: {', '.join(selection.get('excluded_paper_ids', [])) or 'None'}",
        f"- Grounding sources: {'; '.join(selection.get('grounding_sources', [])) or 'Review state'}",
        f"- Selection mode: {selection.get('selection_mode', 'direct_scope')}",
        f"- Direct-support papers: {', '.join(selection.get('direct_paper_ids', [])) or 'None'}",
        f"- Contextual papers: {', '.join(selection.get('contextual_paper_ids', [])) or 'None'}",
        f"- Evidence sufficiency: {(selection.get('evidence_sufficiency') or {}).get('status', 'unknown')}",
        f"- Supported output mode: {(selection.get('evidence_sufficiency') or {}).get('output_mode', 'unknown')}",
        "",
        "### Included Evidence",
        "",
    ]
    if selection.get("selected_evidence"):
        for observation in selection.get("selected_evidence", []):
            audit_lines.append(
                f"- {observation.get('observation_id')}: observed={observation.get('observed_fact', '')}; "
                f"interpreted={observation.get('content_interpretation') or observation.get('claim')} "
                f"[paper={observation.get('paper_id')}, confidence={observation.get('confidence')}]"
            )
    else:
        audit_lines.append("- No evidence matched the current task scope.")
    audit_lines.extend(["", "### Meaningful Evidence Outside The Task Scope", ""])
    meaningful_outside_scope = [
        item
        for item in selection.get("annotation_evidence_diagnostics", []) or []
        if item.get("meaningful") and not item.get("task_relevant")
    ]
    if meaningful_outside_scope:
        for item in meaningful_outside_scope:
            audit_lines.append(
                f"- {item.get('paper_id')} annotation {item.get('annotation_id')} "
                f"(page {item.get('page')}): meaningful, but unrelated to the current task scope."
            )
    else:
        audit_lines.append("- None")
    audit_lines.extend(["", "### Excluded Papers", ""])
    if selection.get("excluded"):
        for item in selection.get("excluded", []):
            audit_lines.append(
                f"- {item.get('paper_id')}: {item.get('reason')} (score={item.get('score')})"
            )
    else:
        audit_lines.append("- None")
    sufficiency = selection.get("evidence_sufficiency") or {}
    audit_lines.extend(["", "### Evidence Sufficiency", ""])
    for reason in sufficiency.get("reasons", []) or []:
        audit_lines.append(f"- Limitation: {reason}")
    audit_lines.append(f"- Recommended action: {sufficiency.get('recommended_action', '')}")
    body_lines = body.splitlines()
    if body_lines and body_lines[0].startswith("# "):
        body_lines = body_lines[1:]
    return "\n".join(audit_lines + ["", "## Scoped Review Artifact", ""] + body_lines).rstrip() + "\n"


def write_structured_review_artifact(review: dict[str, Any], output: Path | None = None) -> Path:
    review_id = review_identifier(review)
    output = output or LIT_REVIEW_OUTPUTS / f"structured-literature-review-{review_id}.md"
    scoped_review = copy.deepcopy(review)
    scoped_review["papers"] = copy.deepcopy(current_review_papers(review))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(structured_review_markdown(scoped_review), encoding="utf-8")
    append_review_event(
        {
            "type": "structured_review_artifact_written",
            "path": str(output),
            "review_id": review_id,
            "paper_ids": [
                str(paper.get("id") or "")
                for paper in scoped_review["papers"]
            ],
        }
    )
    return output


def write_scoped_review_artifact(
    review: dict[str, Any],
    selection: dict[str, Any],
    output: Path | None = None,
) -> Path:
    output = output or LIT_REVIEW_OUTPUTS / f"scoped-literature-review-{selection.get('id', 'selection')}.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(scoped_review_markdown(review, selection), encoding="utf-8")
    append_review_event(
        {
            "type": "scoped_review_artifact_written",
            "path": str(output),
            "selection_id": selection.get("id"),
            "request": selection.get("request"),
            "selected_paper_ids": selection.get("selected_paper_ids", []),
        }
    )
    return output


def write_synthesis(review: dict[str, Any], output: Path | None = None) -> Path:
    output = output or LIT_REVIEW_OUTPUTS / "literature-review-synthesis.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(synthesis_markdown(review), encoding="utf-8")
    append_review_event({"type": "synthesis_written", "path": str(output)})
    return output


def review_task_analysis(review: dict[str, Any], query_index: int = 0, source: str = "google_scholar") -> dict[str, Any]:
    queries = review.get("search_queries") or []
    query = queries[min(query_index, max(0, len(queries) - 1))] if queries else review.get("topic", "")
    return {
        "task": "literature review search",
        "task_type": "research_search",
        "suggested_url": search_url(query, review.get("year_range"), source),
        "prefill_query": query,
        "known_constraints": {
            "topic": review.get("topic", ""),
            "venues": review.get("venues", []),
            "venue_scope": review.get(
                "venue_scope",
                "explicit" if review.get("venues") else "all",
            ),
            "year_range": review.get("year_range", {}),
            "query": query,
            "source": source,
        },
        "observation_goals": [
            f"record search query and filters on {source.replace('_', ' ')}",
            "record opened result pages and paper pages",
            "record papers the user imports to Zotero and adds to the review memory/reading queue",
            "record gaps or repeated searches that suggest the next search direction",
        ],
        "memory_schema": [
            "search platform",
            "query",
            "filters",
            "opened papers",
            "saved/maybe/rejected papers if visible",
            "next search gaps",
        ],
    }


def record_search_session(
    review: dict[str, Any],
    web_context: dict[str, Any],
    query_index: int = 0,
    path: Path = LIT_REVIEW_STATE,
) -> dict[str, Any]:
    queries = review.get("search_queries") or []
    query = queries[min(query_index, max(0, len(queries) - 1))] if queries else review.get("topic", "")
    round_number = int(review.get("current_search_round") or 1)
    session = {
        "id": len(review.setdefault("search_sessions", [])) + 1,
        "review_id": review_identifier(review),
        "created_at": now(),
        "query": query,
        "round": round_number,
        "round_label": "first-round" if round_number == 1 else f"round {round_number}",
        "web_context_id": web_context.get("id"),
        "event_count": web_context.get("event_count", 0),
        "last_url": web_context.get("last_url"),
        "summary_lines": web_context.get("summary_lines", []),
        "status": "pending_review",
    }
    review["search_sessions"].append(session)
    review["current_search_round"] = round_number
    review["current_step"] = "review_search_results"
    write_review_state(review, path)
    event_path = LIT_REVIEW_EVENTS if path == LIT_REVIEW_STATE else path.parent / "events.jsonl"
    append_review_event(
        {"type": "search_session_recorded", "session": session},
        path=event_path,
    )
    return session


def render_review_plan(review: dict[str, Any]) -> str:
    lines = [
        "Literature review workflow initialized.",
        f"- Topic: {review.get('topic', '')}",
        f"- Venues: {', '.join(review.get('venues', [])) or 'All venues'}",
        f"- Years: {review.get('year_range', {}).get('start')} - {review.get('year_range', {}).get('end')}",
        f"- Current step: {review.get('current_step', '')}",
        "",
        "Suggested first-round searches:",
    ]
    for index, query in enumerate(review.get("search_queries", []), start=1):
        lines.append(f"{index}. {query}")
    lines.extend(
        [
            "",
            "Read-back focus:",
            "- which searches were tried",
            "- which papers/pages were opened",
            "- what the user saved, marked maybe, or rejected",
            "- what coverage gaps remain",
        ]
    )
    return "\n".join(lines)


def render_review_context(review: dict[str, Any]) -> str:
    active_episodes = active_literature_episodes(review)
    lines = [
        "Literature review context:",
        f"- Topic: {review.get('topic', '')}",
        f"- Review session: {review_identifier(review)} ({review.get('session_status', 'active')})",
        f"- Step: {review.get('current_step', '')}",
        f"- Search sessions: {len(review.get('search_sessions', []))}",
        f"- Active episodes: {len(active_episodes)}",
    ]
    for episode in active_episodes:
        lines.append(
            f"  - {episode.get('id')}: {episode.get('kind')} ({episode.get('status')})"
        )
    checkpoints = review.get("evidence_checkpoints", []) or []
    if checkpoints:
        lines.append(f"- Latest evidence checkpoint: {checkpoints[-1].get('id')}")
    for session in review.get("search_sessions", [])[-3:]:
        lines.append(f"  - Search {session.get('id')}: {session.get('query')} ({session.get('event_count', 0)} events)")
        for summary in session.get("summary_lines", [])[:3]:
            lines.append(f"    - {summary}")
    return "\n".join(lines)
