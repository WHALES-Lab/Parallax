"""Registered datasets and natural-language resolution for Gephi case studies."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = (
    PROJECT_ROOT
    / "datasets"
    / "gephi"
    / "university_patent"
)
LEGACY_DATASET_ROOT = (
    PROJECT_ROOT
    / ".project_cli"
    / "datasets"
    / "university_patent"
)
VISUALIZATION_PRESET_ROOT = PROJECT_ROOT / "config" / "gephi_visualization_presets"
AUTHORED_VISUALIZATION_SEED = 42

UNIVERSITY_TECHNOLOGY_CASE: dict[str, Any] = {
    "case_id": "university-science-technology",
    "label": "University science-to-technology comparison",
    "graph_role": "science_topic_to_cpc_group",
    "relation_model": "multiplex_citations",
    "citation_relations": [
        "paper_paper",
        "patent_paper",
        "patent_patent",
    ],
    "sample": "top_0_5_percent_cited_papers",
    "datasets": {
        "harvard": {
            "label": "University A",
            "case_role": "university_a",
            "aliases": [
                "harvard",
                "harvard university",
                "university a",
                "uni a",
                "univ a",
                "school a",
                "哈佛",
                "大学a",
                "学校a",
            ],
            "overview": DATASET_ROOT
            / "harvard"
            / "harvard-science-technology-overview.gexf",
            "raw": DATASET_ROOT
            / "harvard"
            / "harvard-paper-patent-sample.gexf",
            "paper": DATASET_ROOT
            / "harvard"
            / "citation-only"
            / "top-0-5-percent"
            / "harvard-paper-citations.gexf",
            "paper_domain": DATASET_ROOT
            / "harvard"
            / "citation-only"
            / "top-0-5-percent"
            / "harvard-paper-domain-citations.gexf",
            "paper_field": DATASET_ROOT
            / "harvard"
            / "citation-only"
            / "top-0-5-percent"
            / "harvard-paper-field-citations.gexf",
            "paper_subfield": DATASET_ROOT
            / "harvard"
            / "citation-only"
            / "top-0-5-percent"
            / "harvard-paper-subfield-citations.gexf",
            "patent": DATASET_ROOT
            / "harvard"
            / "citation-only"
            / "top-0-5-percent"
            / "harvard-patent-citations.gexf",
            "visualization_presets": {
                AUTHORED_VISUALIZATION_SEED: VISUALIZATION_PRESET_ROOT
                / "seed-42-harvard-overview.json.gz",
            },
        },
        "stanford": {
            "label": "University B",
            "case_role": "university_b",
            "aliases": [
                "stanford",
                "stanford university",
                "university b",
                "uni b",
                "univ b",
                "school b",
                "斯坦福",
                "大学b",
                "学校b",
            ],
            "overview": DATASET_ROOT
            / "stanford"
            / "stanford-science-technology-overview.gexf",
            "raw": DATASET_ROOT
            / "stanford"
            / "stanford-paper-patent-sample.gexf",
            "paper": DATASET_ROOT
            / "stanford"
            / "citation-only"
            / "top-0-5-percent"
            / "stanford-paper-citations.gexf",
            "paper_domain": DATASET_ROOT
            / "stanford"
            / "citation-only"
            / "top-0-5-percent"
            / "stanford-paper-domain-citations.gexf",
            "paper_field": DATASET_ROOT
            / "stanford"
            / "citation-only"
            / "top-0-5-percent"
            / "stanford-paper-field-citations.gexf",
            "paper_subfield": DATASET_ROOT
            / "stanford"
            / "citation-only"
            / "top-0-5-percent"
            / "stanford-paper-subfield-citations.gexf",
            "patent": DATASET_ROOT
            / "stanford"
            / "citation-only"
            / "top-0-5-percent"
            / "stanford-patent-citations.gexf",
            "visualization_presets": {
                AUTHORED_VISUALIZATION_SEED: VISUALIZATION_PRESET_ROOT
                / "seed-42-stanford-overview.json.gz",
            },
        },
    },
}


def gephi_display_text(value: str) -> str:
    """Use university names at presentation boundaries, including legacy labels."""
    return re.sub(
        r"\b(?:University|Uni)\s+([AB])\b",
        lambda match: {"a": "Harvard", "b": "Stanford"}[match.group(1).lower()],
        str(value), flags=re.IGNORECASE,
    )


def _normalized_prompt(prompt: str) -> str:
    normalized = " ".join(re.sub(r"[_\-–—]", " ", prompt.casefold()).split())
    # Resolve abbreviated paired references such as 'University B with A'.
    normalized = re.sub(r"\b(uni(?:versity|v)?|school)\s+([ab])\s+(and|with|versus|vs)\s+([ab])\b", r"\1 \2 \3 university \4", normalized)
    return normalized


def is_gephi_network_comparison(
    prompt: str, *, active_gephi: bool = False, saved_gephi: bool = False,
) -> bool:
    """Resolve comparison intent against live or saved graph context.

    A named university can be the reference, not a request to open that file.
    Saved context supports explicit graph/data references after Gephi closes;
    bare pronouns only resolve automatically while Gephi is active.
    """
    normalized = _normalized_prompt(prompt)
    comparison = bool(re.search(r"\b(?:compar(?:e|ing|ison)|contrast|similar\w*|common|shared|differences?|differ|versus|vs)\b", normalized))
    if not comparison:
        return False
    if re.search(r"\b(?:literature|related work|annotations?|highlights?|p\d{3}|papers? (?:i|we) (?:read|cited))\b", normalized):
        return False
    mentioned = set(_mentioned_datasets(prompt))
    if len(mentioned) > 1:
        return True
    graph_reference = bool(re.search(
        r"\b(?:universit(?:y|ies)|networks?|graphs?|datasets?|data sets?)\b", normalized,
    ))
    data_reference = bool(re.search(r"\bdata\b", normalized))
    if re.search(r"\b(?:papers?|articles?)\b", normalized) and not (graph_reference or data_reference):
        return False
    current_reference = bool(re.search(r"\b(?:this|these|those|it|them|they|both|current)\b", normalized))
    saved_reference = bool(re.search(r"\b(?:explored|saved|captured|previous|earlier)\b", normalized))
    if active_gephi:
        return graph_reference or bool(mentioned) or current_reference
    return saved_gephi and (
        graph_reference or (data_reference and (bool(mentioned) or saved_reference or current_reference))
    )


def _mentions_papers_and_patents(prompt: str) -> bool:
    papers = bool(re.search(r"\b(?:papers?|publications?|articles?)\b", prompt)) or "论文" in prompt
    patents = bool(re.search(r"\bpatents?\b", prompt)) or "专利" in prompt
    return papers and patents


def _mentioned_datasets(prompt: str) -> list[str]:
    normalized = _normalized_prompt(prompt)
    return [key for _, key in _dataset_mentions_with_positions(normalized)]


def _dataset_mentions_with_positions(prompt: str) -> list[tuple[int, str]]:
    normalized = _normalized_prompt(prompt)
    mentioned: list[tuple[int, str]] = []
    for key, dataset in UNIVERSITY_TECHNOLOGY_CASE["datasets"].items():
        positions = [
            normalized.find(_normalized_prompt(alias))
            for alias in dataset["aliases"]
            if _normalized_prompt(alias) in normalized
        ]
        if positions:
            mentioned.append((min(positions), key))
    return sorted(mentioned)


def _explicit_transfer_direction(
    prompt: str,
) -> tuple[str, str] | None:
    """Return source and target for explicit A-to-B transfer phrasing."""

    normalized = _normalized_prompt(prompt)
    mentions = _dataset_mentions_with_positions(normalized)
    if len({key for _, key in mentions}) < 2:
        return None
    separators = list(
        re.finditer(
            r"\b(?:to|into|onto)\b|"
            r"(?:apply|copy|move|transfer|reuse)\s+to|"
            r"(?:应用|复制|迁移|转移)到|到",
            normalized,
        )
    )
    for separator in separators:
        before = [item for item in mentions if item[0] < separator.start()]
        after = [item for item in mentions if item[0] >= separator.end()]
        if before and after and before[-1][1] != after[0][1]:
            return before[-1][1], after[0][1]
    return None


def _requested_variant(prompt: str) -> str:
    normalized = _normalized_prompt(prompt)
    if any(
        marker in normalized
        for marker in {"subfield level", "sub field level", "by subfield", "subfield node", "子领域"}
    ):
        return "paper_subfield"
    if any(
        marker in normalized
        for marker in {"domain level", "by domain", "domain node", "领域层级"}
    ):
        return "paper_domain"
    if any(
        marker in normalized
        for marker in {"field level", "by field", "field node", "学科层级"}
    ):
        return "paper_field"
    # Explicit restrictions outrank a broad mention of both kinds of records.
    paper_only = bool(re.search(
        r"\b(?:pure papers?|papers? only|only papers?|papers? to papers?|within papers?)\b", normalized,
    )) or any(marker in normalized for marker in {"纯paper", "纯论文"})
    patent_only = bool(re.search(
        r"\b(?:pure patents?|patents? only|only patents?|patents? to patents?|within patents?)\b", normalized,
    )) or any(marker in normalized for marker in {"纯patent", "纯专利"})
    if paper_only and not patent_only:
        return "paper"
    if patent_only and not paper_only:
        return "patent"
    if re.search(r"\b(?:raw|paper level|record level|full graph|individual papers? and patents?)\b", normalized) or any(
        marker in normalized for marker in {"原始", "完整图"}
    ):
        return "raw"
    # "paper patent citation" describes the combined relationship, not the
    # patent-only network merely because it contains "patent citation".
    if _mentions_papers_and_patents(normalized):
        return "overview"
    if re.search(r"\bpapers? citations?\b", normalized) or "论文引用" in normalized:
        return "paper"
    if re.search(r"\bpatents? citations?\b", normalized) or "专利引用" in normalized:
        return "patent"
    return "overview"


def requested_gephi_visualization_seed(prompt: str) -> int | None:
    normalized = _normalized_prompt(prompt)
    patterns = (
        r"(?:visualization|visualisation|preset) seed\s*(\d+)",
        r"(?:apply|use|load|restore|reproduce|replay)\s+(?:(?:visualization|visualisation|preset)\s+)?seed\s*(\d+)",
        r"(?:可视化|视觉|预设)(?:种子|seed)\s*(\d+)",
        r"(?:应用|使用|加载|恢复|复现)(?:可视化|视觉|预设)?(?:种子|seed)\s*(\d+)",
    )
    for pattern in patterns:
        match = re.search(pattern, normalized)
        if match:
            return int(match.group(1))
    return None


def gephi_visualization_preset_for_path(
    path: str | Path,
    seed: int,
) -> dict[str, Any] | None:
    metadata = gephi_case_metadata_for_path(path)
    if metadata.get("variant") != "overview":
        return None
    dataset = UNIVERSITY_TECHNOLOGY_CASE["datasets"].get(
        str(metadata.get("dataset_key") or ""),
        {},
    )
    preset_path = (dataset.get("visualization_presets") or {}).get(int(seed))
    if not preset_path:
        return None
    return {
        "seed": int(seed),
        "path": str(Path(preset_path)),
        "case_id": metadata.get("case_id", ""),
        "dataset_key": metadata.get("dataset_key", ""),
        "variant": metadata.get("variant", ""),
    }


def resolve_gephi_case_request(prompt: str) -> dict[str, Any] | None:
    """Resolve a Gephi case request without relying on transient CLI history."""

    mentioned = _mentioned_datasets(prompt)
    if not mentioned:
        return None
    normalized = _normalized_prompt(prompt)
    gephi_action_markers = {
        "open",
        "load",
        "show",
        "inspect",
        "analyze",
        "analyse",
        "explore",
        "visualize",
        "visualise",
        "draw",
        "compare",
        "comparison",
        "contrast",
        "same way",
        "same layout",
        "same settings",
        "same method",
        "same modifications",
        "same changes",
        "apply the same",
        "apply",
        "reuse",
        "transfer",
        "gephi",
        "network",
        "graph",
        "打开",
        "分析",
        "探索",
        "可视化",
        "比较",
        "对比",
        "同样",
        "相同",
    }
    research_exploration = bool(
        _mentions_papers_and_patents(normalized)
        and re.search(r"\b(?:understand|investigate|study|examine|look into|look at|see how|map)\b", normalized)
        and re.search(r"\b(?:citations?|cited|cite|links?|connect\w*|relationships?|relate\w*)\b", normalized)
    )
    if not research_exploration and not any(marker in normalized for marker in gephi_action_markers):
        return None
    compare_markers = {
        "compare",
        "comparison",
        "contrast",
        "versus",
        " vs ",
        "difference",
        "differences",
        "differ",
        "differs",
        "对比",
        "比较",
        "差异",
    }
    same_way_markers = {
        "same way",
        "same layout",
        "same settings",
        "same method",
        "same approach",
        "same modifications",
        "same changes",
        "apply the same",
        "reuse setup",
        "reuse configuration",
        "reuse analysis",
        "同样",
        "相同",
        "复用",
    }
    action = (
        "compare"
        if len(set(mentioned)) > 1
        and any(marker in f" {normalized} " for marker in compare_markers)
        else "observe"
    )
    target_key = mentioned[-1]
    reference_key = ""
    if len(set(mentioned)) > 1:
        transfer_direction = _explicit_transfer_direction(prompt)
        if transfer_direction:
            reference_key, target_key = transfer_direction
        elif any(marker in normalized for marker in same_way_markers):
            target_key = mentioned[0]
            reference_key = mentioned[-1]
        elif action == "compare":
            reference_key, target_key = mentioned[0], mentioned[-1]
    dataset = UNIVERSITY_TECHNOLOGY_CASE["datasets"][target_key]
    variant = _requested_variant(prompt)
    target_path = Path(dataset[variant])
    graph_role = {
        "paper": "paper_citation_network",
        "paper_domain": "paper_domain_citation_network",
        "paper_field": "paper_field_citation_network",
        "paper_subfield": "paper_subfield_citation_network",
        "patent": "patent_citation_network",
    }.get(variant, UNIVERSITY_TECHNOLOGY_CASE["graph_role"])
    citation_relations = {
        "paper": ["paper_paper"],
        "paper_domain": ["paper_paper"],
        "paper_field": ["paper_paper"],
        "paper_subfield": ["paper_paper"],
        "patent": ["patent_patent"],
    }.get(
        variant,
        list(UNIVERSITY_TECHNOLOGY_CASE["citation_relations"]),
    )
    return {
        "case_id": UNIVERSITY_TECHNOLOGY_CASE["case_id"],
        "case_label": UNIVERSITY_TECHNOLOGY_CASE["label"],
        "graph_role": graph_role,
        "relation_model": UNIVERSITY_TECHNOLOGY_CASE["relation_model"],
        "citation_relations": citation_relations,
        "sample": UNIVERSITY_TECHNOLOGY_CASE["sample"],
        "action": action,
        "variant": variant,
        "target_key": target_key,
        "target_label": dataset["label"],
        "target_case_role": dataset["case_role"],
        "target_path": str(target_path),
        "reference_key": reference_key,
        "reference_label": (
            UNIVERSITY_TECHNOLOGY_CASE["datasets"][reference_key]["label"]
            if reference_key
            else ""
        ),
        "visualization_seed": requested_gephi_visualization_seed(prompt),
        "prompt": prompt,
    }


def gephi_case_metadata_for_path(path: str | Path) -> dict[str, Any]:
    resolved = Path(path).expanduser().resolve()
    for key, dataset in UNIVERSITY_TECHNOLOGY_CASE["datasets"].items():
        for variant in (
            "overview",
            "raw",
            "paper",
            "paper_domain",
            "paper_field",
            "paper_subfield",
            "patent",
        ):
            candidate = Path(dataset[variant]).expanduser().resolve()
            legacy_candidate = LEGACY_DATASET_ROOT / candidate.relative_to(DATASET_ROOT)
            if resolved in {candidate, legacy_candidate.resolve()}:
                graph_role = {
                    "paper": "paper_citation_network",
                    "paper_domain": "paper_domain_citation_network",
                    "paper_field": "paper_field_citation_network",
                    "paper_subfield": "paper_subfield_citation_network",
                    "patent": "patent_citation_network",
                }.get(variant, UNIVERSITY_TECHNOLOGY_CASE["graph_role"])
                citation_relations = {
                    "paper": ["paper_paper"],
                    "paper_domain": ["paper_paper"],
                    "paper_field": ["paper_paper"],
                    "paper_subfield": ["paper_paper"],
                    "patent": ["patent_patent"],
                }.get(
                    variant,
                    list(UNIVERSITY_TECHNOLOGY_CASE["citation_relations"]),
                )
                return {
                    "case_id": UNIVERSITY_TECHNOLOGY_CASE["case_id"],
                    "case_label": UNIVERSITY_TECHNOLOGY_CASE["label"],
                    "graph_role": graph_role,
                    "relation_model": UNIVERSITY_TECHNOLOGY_CASE[
                        "relation_model"
                    ],
                    "citation_relations": citation_relations,
                    "sample": UNIVERSITY_TECHNOLOGY_CASE["sample"],
                    "dataset_key": key,
                    "dataset_label": dataset["label"],
                    "case_role": dataset["case_role"],
                    "variant": variant,
                }
    return {}


def prompt_mentions_registered_gephi_case(prompt: str) -> bool:
    return resolve_gephi_case_request(prompt) is not None
