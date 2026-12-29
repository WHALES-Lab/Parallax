"""Gephi artifact observation prototype.

Gephi is a Java desktop app, so the reliable v1 integration observes graph
artifacts and exports before/after the user works in Gephi. This captures the
semantic result of the GUI session without depending on fragile click-level
automation for a Java UI.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from core.decision_verification import reconcile_label_decision, set_agreement_score
from network.gephi_comparison import (
    ComparisonUnavailable, captured_scope, filter_signature, paired_calculations,
)
from core.common_ground import update_common_ground
from core.evidence_package import (
    DEFAULT_EVIDENCE_BUDGET,
    build_evidence_package as build_common_evidence_package,
    record_evidence_package,
    select_supporting_episodes,
)
from core.grounding_pipeline import (
    TASK_EVIDENCE_RELATIONS,
    TASK_EVIDENCE_STANCES,
    attach_evidence_package,
    canonical_task_relation,
    grounding_pipeline_relations,
    record_grounding_pipeline,
    task_evidence_relation,
)
from core.episode_segmentation import link_observations_to_episodes, segment_contextual_events
from core.interaction_events import append_interaction_event, canonical_interaction_event
from network.gephi_cases import (
    gephi_case_metadata_for_path,
    gephi_visualization_preset_for_path,
    is_gephi_network_comparison,
    gephi_display_text,
    requested_gephi_visualization_seed,
    resolve_gephi_case_request,
)
from network.gephi_paths import (
    GEPHI_BRIDGE_VERSION,
    gephi_bridge_installation_status,
    gephi_executable,
    repair_gephi_bridge_module_config,
    resolve_gephi_app,
    resolve_gephi_userdir,
    write_gephi_bridge_config,
)
from core.local_llm import (
    analyze_gephi_followup_with_claude,
    plan_gephi_actions_with_llm,
    plan_gephi_transfer_alternative_with_llm,
    plan_gephi_appearance_with_claude,
    plan_gephi_layout_with_claude,
    verify_semantic_relations_with_claude,
)
from core.memory_utils import normalized_summary_lines
from core.platform_runtime import (
    application_has_visible_window,
    launch_application,
    platform_key,
    process_running,
)
from core.semantic_observations import (
    apply_explicit_precedence,
    record_explicit_user_statement,
    semantic_observation,
    semantic_observation_text,
)
from core.session_logs import sync_gephi_session_log
from core.sufficiency import sufficiency_report
from core.task_semantics import (
    build_task_frame,
    classify_semantic_relation,
    evolve_task_state,
    semantic_similarity,
)


GEPHI_INTERACTIONS_DIR = Path(".project_cli") / "interactions" / "gephi"
GEPHI_SESSION = GEPHI_INTERACTIONS_DIR / "gephi-session.json"
GEPHI_MEMORY = GEPHI_INTERACTIONS_DIR / "gephi-memory.json"
GEPHI_HISTORY = GEPHI_INTERACTIONS_DIR / "gephi-history.json"
GEPHI_DEBUG = GEPHI_INTERACTIONS_DIR / "gephi-debug.json"
GEPHI_BRIDGE_EVENTS = GEPHI_INTERACTIONS_DIR / "gephi-bridge-events.jsonl"
GEPHI_ACTIVE_SESSION = GEPHI_INTERACTIONS_DIR / "active-session.json"
GEPHI_NOTIFICATIONS = GEPHI_INTERACTIONS_DIR / "lifecycle-notifications.json"
GEPHI_SESSIONS_DIR = GEPHI_INTERACTIONS_DIR / "sessions"
GEPHI_TRANSFERS_DIR = GEPHI_INTERACTIONS_DIR / "transfers"
GEPHI_PROCEDURES_DIR = GEPHI_INTERACTIONS_DIR / "procedures"
GEPHI_GENERATED_DIR = GEPHI_INTERACTIONS_DIR / "generated"
CPC_GROUP_TITLES = Path("datasets") / "gephi" / "cpc-group-titles.json"
GEPHI_EXPORT_PREFS = (
    resolve_gephi_userdir()
    / "config"
    / "Preferences"
    / "org"
    / "gephi"
    / "desktop"
    / "io"
    / "export.properties"
)
GEPHI_MONITOR_POLL_SECONDS = 1.5
GEPHI_LIVE_SNAPSHOT_TIMEOUT_SECONDS = 6.0
GEPHI_HEARTBEAT_STALE_SECONDS = 30.0
GEPHI_TRANSFER_MIN_LAYOUT_ITERATIONS = 20
GEPHI_OBSERVED_LAYOUT_REPLAY_ITERATIONS = 200
GRAPH_EXTENSIONS = {".gexf", ".graphml", ".csv", ".tsv", ".gephi"}
EXPORT_EXTENSIONS = {".png", ".jpg", ".jpeg", ".svg", ".pdf"}

GEPHI_COLOR_PALETTE = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#6A3D9A",
    "#8C564B",
    "#2F6B5F",
    "#C44E52",
    "#4C78A8",
    "#79706E",
    "#332288",
    "#88CCEE",
    "#44AA99",
    "#117733",
    "#999933",
    "#DDCC77",
    "#CC6677",
    "#882255",
]
GEPHI_NAMED_COLORS = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "pink": "#CC79A7",
    "yellow": "#E69F00",
    "light blue": "#56B4E9",
    "purple": "#6A3D9A",
    "brown": "#8C564B",
    "teal": "#2F6B5F",
    "red": "#C44E52",
    "gray": "#79706E",
    "grey": "#79706E",
    "蓝色": "#0072B2",
    "橙色": "#D55E00",
    "绿色": "#009E73",
    "粉色": "#CC79A7",
    "黄色": "#E69F00",
    "紫色": "#6A3D9A",
    "红色": "#C44E52",
    "灰色": "#79706E",
}
GEPHI_LOW_PRIORITY_COLOR_ATTRIBUTES = {
    "id",
    "label",
    "title",
    "full_title",
    "hover_label",
    "authors",
    "author",
    "url",
    "doi",
}
GEPHI_FALLBACK_LAYOUT_SCHEMA = [
    {
        "algorithm": "ForceAtlas 2",
        "properties": [
            {"key": "scalingRatio", "type": "number", "minimum": 0.1, "maximum": 10000.0, "default": 2.0},
            {"key": "gravity", "type": "number", "minimum": 0.0, "maximum": 100.0, "default": 1.0},
            {"key": "strongGravityMode", "type": "boolean", "default": False},
            {"key": "outboundAttractionDistribution", "type": "boolean", "default": False},
            {"key": "adjustSizes", "type": "boolean", "default": False},
            {"key": "barnesHutOptimize", "type": "boolean", "default": True},
            {"key": "barnesHutTheta", "type": "number", "minimum": 0.1, "maximum": 2.0, "default": 1.2},
            {"key": "edgeWeightInfluence", "type": "number", "minimum": 0.0, "maximum": 5.0, "default": 1.0},
            {"key": "jitterTolerance", "type": "number", "minimum": 0.01, "maximum": 10.0, "default": 1.0},
            {"key": "linLogMode", "type": "boolean", "default": False},
        ],
    }
]

GEPHI_ACTION_OPERATION_CATALOG = [
    {
        "operation_id": "run_modularity",
        "family": "statistics",
        "executable": True,
        "effect": "Compute a deterministic weighted Modularity partition and its score.",
    },
    {
        "operation_id": "run_pagerank",
        "family": "statistics",
        "executable": True,
        "effect": "Compute PageRank and add the resulting node attribute.",
    },
    {
        "operation_id": "run_clustering",
        "family": "statistics",
        "executable": True,
        "effect": "Compute the clustering coefficient when the graph is within the execution limit.",
    },
    {
        "operation_id": "run_graph_distance",
        "family": "statistics",
        "executable": True,
        "effect": "Compute graph diameter and average path length when the graph is within the execution limit.",
    },
    {
        "operation_id": "apply_node_partition_color",
        "family": "appearance",
        "executable": True,
        "effect": "Color nodes using a categorical attribute that exists in the live graph.",
    },
    {
        "operation_id": "apply_appearance",
        "family": "appearance",
        "executable": True,
        "effect": "Apply a schema-validated node or edge coloring request.",
    },
    {
        "operation_id": "apply_node_size",
        "family": "appearance",
        "executable": True,
        "effect": "Scale node sizes from a numeric attribute available in the live graph.",
    },
    {
        "operation_id": "apply_visualization",
        "family": "visualization",
        "executable": True,
        "effect": "Change verified label, edge, overlap, centering, or global node display settings.",
    },
    {
        "operation_id": "run_layout",
        "family": "layout",
        "executable": True,
        "effect": "Run a schema-validated, bounded Gephi layout.",
    },
    {
        "operation_id": "select_highest_degree_node",
        "family": "selection",
        "executable": True,
        "effect": "Deterministically select the node with the highest total degree in the live graph.",
    },
    {
        "operation_id": "summarize_graph",
        "family": "analysis",
        "executable": True,
        "effect": "Answer from the current whole-graph snapshot and derived statistics.",
    },
    {
        "operation_id": "summarize_selection",
        "family": "analysis",
        "executable": True,
        "effect": "Answer from the latest captured node or area selection.",
    },
    {
        "operation_id": "compare_datasets",
        "family": "analysis",
        "executable": True,
        "effect": "Compare task-relevant evidence from compatible Gephi sessions.",
    },
    {
        "operation_id": "apply_new_filter",
        "family": "filter",
        "executable": False,
        "effect": "Reserved until arbitrary predicates can be compiled and verified safely.",
    },
    {
        "operation_id": "export_graph",
        "family": "output",
        "executable": False,
        "effect": "Reserved until bridge-side exporter selection and file verification are implemented.",
    },
]

PAPER_NODE_TYPES = {
    "paper",
    "science_topic",
    "science_field",
    "paper_topic",
    "paper_domain",
    "paper_field",
    "paper_subfield",
}
PATENT_NODE_TYPES = {
    "patent",
    "cpc_section",
    "cpc_class",
    "cpc_subclass",
    "cpc_group",
    "cpc_subgroup",
    "technology",
}


def update_gephi_task_state(
    session: dict[str, Any],
    request: str,
) -> dict[str, Any]:
    existing = session.get("task_state") if isinstance(session.get("task_state"), dict) else {}
    versions = existing.get("versions", []) or []
    if versions and str(versions[-1].get("request") or "") == str(request):
        return existing
    frame = build_task_frame(request, domain_hint="gephi")
    state = evolve_task_state(
        existing,
        frame,
        case_id=f"gephi:{session.get('session_id') or 'prospective'}",
    )
    session["task_state"] = state
    session["semantic_observations"] = record_explicit_user_statement(
        list(session.get("semantic_observations") or []),
        request,
        namespace=f"gephi:{session.get('session_id') or 'prospective'}",
        entity_refs=list((state.get("current_frame") or {}).get("scope_facets") or []),
    )
    return state


def gephi_artifact_states(session: dict[str, Any]) -> list[dict[str, Any]]:
    """Materialize current graph/workspace state for common-ground consolidation."""
    session_id = str(session.get("session_id") or "")
    timestamp = str(
        session.get("updated_at")
        or session.get("finalized_at")
        or session.get("created_at")
        or ""
    )
    dataset = session.get("dataset") or {}
    snapshot = session.get("workspace_snapshot") or session.get("after") or {}
    states: list[dict[str, Any]] = [
        {
            "state_id": f"GDA-{session_id}",
            "state_type": "dataset_state",
            "entity_id": str(dataset.get("dataset_id") or session_id),
            "label": str(dataset.get("label") or session.get("target") or ""),
            "node_count": dataset.get("node_count")
            or (dataset.get("profile") or {}).get("node_count")
            or snapshot.get("node_count"),
            "edge_count": dataset.get("edge_count")
            or (dataset.get("profile") or {}).get("edge_count")
            or snapshot.get("edge_count"),
            "updated_at": timestamp,
            "provenance_refs": [session_id],
        },
        {
            "state_id": f"GWS-{session_id}",
            "state_type": "workspace_state",
            "entity_id": session_id,
            "node_count": snapshot.get("node_count"),
            "edge_count": snapshot.get("edge_count"),
            "selected_node_ids": list(
                snapshot.get("selected_node_ids")
                or session.get("latest_selected_node_ids")
                or []
            )[:200],
            "updated_at": timestamp,
            "provenance_refs": [session_id],
        },
    ]
    for state_type, key in (
        ("procedure_state", "procedure_state"),
        ("transfer_state", "transfer_plan"),
    ):
        value = session.get(key) or {}
        if value:
            states.append(
                {
                    "state_id": f"{state_type.upper()}-{session_id}",
                    "state_type": state_type,
                    "entity_id": session_id,
                    "value": _bounded_gephi_value(value, limit=400),
                    "updated_at": timestamp,
                    "provenance_refs": [session_id],
                }
            )
    appearance = session.get("appearance_edits") or []
    layout = session.get("layout_edits") or []
    if appearance or layout:
        states.append(
            {
                "state_id": f"GVIS-{session_id}",
                "state_type": "visualization_configuration",
                "entity_id": session_id,
                "appearance_edits": _bounded_gephi_value(appearance[-20:], limit=300),
                "layout_edits": _bounded_gephi_value(layout[-20:], limit=300),
                "updated_at": timestamp,
                "provenance_refs": [session_id],
            }
        )
    return states


def refresh_gephi_common_ground(
    session: dict[str, Any],
    *,
    selection: dict[str, Any] | None = None,
) -> dict[str, Any]:
    selection = selection if isinstance(selection, dict) else {}
    return update_common_ground(
        session,
        case_id="gephi",
        session_id=str(session.get("session_id") or ""),
        task_state=session.get("task_state") or {},
        observations=session.get("semantic_observations") or [],
        artifact_states=gephi_artifact_states(session),
        sufficiency=selection.get("evidence_sufficiency") or {},
        active_entities=[
            *(selection.get("selected_node_ids") or []),
            *((session.get("task_state") or {}).get("active_facets") or []),
        ],
        selected_observation_ids=selection.get("selected_observation_ids") or [],
    )


def record_gephi_ground_pipeline(
    session: dict[str, Any],
    selection: dict[str, Any],
) -> dict[str, Any]:
    """Normalize Gephi relation/ranking output into the shared Ground pipeline."""
    if selection.get("grounding_pipeline_id"):
        return next(
            (
                run
                for run in session.get("grounding_pipeline_runs") or []
                if run.get("pipeline_id") == selection.get("grounding_pipeline_id")
            ),
            {},
        )
    reasoning = selection.get("selection_reasoning") or {}
    observation_map = {
        str(observation.get("observation_id") or ""): observation
        for observation in [
            *(session.get("semantic_observations") or []),
            *(selection.get("observations") or []),
        ]
        if isinstance(observation, dict) and observation.get("observation_id")
    }
    candidate_ids = list(
        dict.fromkeys(
            [
                *[str(value) for value in reasoning if value],
                *[
                    str(value)
                    for value in selection.get("selected_observation_ids") or []
                    if value
                ],
            ]
        )
    )
    relations: list[dict[str, Any]] = []
    modes: set[str] = set()
    for observation_id in candidate_ids:
        item = reasoning.get(observation_id) or {}
        observation = observation_map.get(observation_id, {})
        auxiliary = item.get("auxiliary_verification") or {}
        correction = item.get("user_correction") or {}
        decision_mode = (
            "user_corrected"
            if correction
            else "hybrid_deterministic_llm"
            if auxiliary.get("llm", {}).get("available")
            or auxiliary.get("source") not in {None, "", "not_requested", "not_needed"}
            else "deterministic"
        )
        modes.add(decision_mode)
        relation = str(
            item.get("relation") or observation.get("semantic_relation") or ""
        )
        if not relation:
            relation = (
                "contextual"
                if item.get("selected_candidate")
                or observation_id in selection.get("selected_observation_ids", [])
                else "unrelated"
            )
        confidence = float(
            item.get("confidence")
            or observation.get("confidence")
            or selection.get("selection_confidence")
            or 0.0
        )
        relations.append(
            task_evidence_relation(
                evidence_id=observation_id,
                relation=relation,
                confidence=confidence,
                rationale=str(
                    item.get("reason")
                    or "Selected from the task-relevant Gephi read-back context."
                ),
                decision_mode=decision_mode,
                deterministic_decision={
                    "relation": (auxiliary.get("deterministic") or {}).get("label")
                    or item.get("relation"),
                    "confidence": (auxiliary.get("deterministic") or {}).get("confidence")
                    or item.get("confidence"),
                    "matched_operations": item.get("matched_operations") or [],
                    "operation_coverage": item.get("operation_coverage"),
                    "recency": item.get("recency"),
                    "score": item.get("score"),
                },
                llm_verification=auxiliary,
                user_correction=correction,
                entity_refs=list(observation.get("entity_refs") or observation.get("node_ids") or []),
                artifact_refs=list(observation.get("artifact_refs") or []),
                provenance_refs=[
                    observation_id,
                    *(observation.get("episode_ids") or observation.get("episode_refs") or []),
                    *(observation.get("event_ids") or observation.get("evidence_event_ids") or []),
                    *(observation.get("artifact_refs") or []),
                ],
                observation_type=str(observation.get("observation_type") or ""),
                selected=observation_id in selection.get("selected_observation_ids", []),
            )
        )
    common_ground = session.get("common_ground_state") or {}
    pipeline = record_grounding_pipeline(
        session,
        case_id="gephi",
        session_id=str(session.get("session_id") or selection.get("session_id") or ""),
        task_state=selection.get("task_state") or session.get("task_state") or {},
        request=str(selection.get("request") or ""),
        task_frame=selection.get("task_frame") or {},
        relations=relations,
        candidate_evidence_ids=candidate_ids,
        selected_evidence_ids=list(selection.get("selected_observation_ids") or []),
        excluded_evidence=list(selection.get("excluded") or []),
        selection_id=str(selection.get("selection_id") or ""),
        selection_confidence=float(selection.get("selection_confidence") or 0.0),
        selection_rationale=(
            "Rank task-evidence relations by semantic relevance, required operation "
            "coverage, recency, node-type scope, and explicit corrections."
        ),
        sufficiency=selection.get("evidence_sufficiency") or {},
        relation_decision_mode=(
            "user_corrected"
            if "user_corrected" in modes
            else "hybrid_deterministic_llm"
            if "hybrid_deterministic_llm" in modes
            else "deterministic"
        ),
        relation_rationale=(
            "Classify each Gephi observation against task facets and required "
            "operations; the LLM verifies only ambiguous relations."
        ),
        provenance={
            "common_ground_id": common_ground.get("common_ground_id"),
            "grounding_correction_ids": [
                str(item.get("correction_id") or "")
                for item in session.get("grounding_corrections") or []
                if isinstance(item, dict)
            ],
            "source_session_ids": [
                str(item.get("session_id") or "")
                for item in selection.get("source_sessions") or []
                if isinstance(item, dict)
            ],
        },
    )
    selection["grounding_pipeline_id"] = pipeline.get("pipeline_id")
    selection["task_evidence_relation_ids"] = [
        str(item.get("relation_id") or "") for item in relations
    ]
    return pipeline


def record_gephi_grounding_correction(
    session: dict[str, Any],
    *,
    target_type: str,
    target_id: str,
    action: str,
    reason: str = "",
    persistence: str = "session",
) -> dict[str, Any]:
    allowed_types = {"observation", "context_component", "insight"}
    allowed_actions = set(TASK_EVIDENCE_RELATIONS) | {
        "exclude",
        "include",
        "not_insight",
        "confirmed_insight",
    }
    if target_type not in allowed_types:
        raise ValueError("target_type must be observation, context_component, or insight")
    if action not in allowed_actions:
        raise ValueError("unsupported Gephi grounding correction action")
    corrections = session.setdefault("grounding_corrections", [])
    record = {
        "correction_id": f"GGC-{len(corrections) + 1:04d}",
        "session_id": str(session.get("session_id") or ""),
        "target_type": target_type,
        "target_id": str(target_id),
        "action": action,
        "reason": " ".join(str(reason or "").split()),
        "persistence": persistence if persistence in {"task", "session"} else "session",
        "created_at": now(),
    }
    corrections.append(record)
    explicit_observation = semantic_observation(
        record["correction_id"],
        "explicit",
        (
            f"User corrected {target_type} {target_id} as {action}."
            + (f" Reason: {record['reason']}" if record["reason"] else "")
        ),
        entity_refs=[str(target_id)],
        source_basis="user_correction",
        confidence=1.0,
        observation_type="grounding_correction",
        semantic_role="grounding_correction",
        target_observation_id=str(target_id) if target_type == "observation" else "",
        correction_action=action,
        correction=record,
    )
    observations = [
        observation
        for observation in session.get("semantic_observations", []) or []
        if isinstance(observation, dict)
        and observation.get("observation_id") != explicit_observation["observation_id"]
    ]
    session["semantic_observations"] = apply_explicit_precedence(
        [*observations, explicit_observation]
    )
    return record


def gephi_correction_for(
    session: dict[str, Any],
    target_type: str,
    target_id: str,
) -> dict[str, Any] | None:
    for correction in reversed(session.get("grounding_corrections", []) or []):
        if (
            str(correction.get("target_type") or "") == target_type
            and str(correction.get("target_id") or "") == str(target_id)
        ):
            return correction
    return None
TABLE_EXTENSIONS = {".csv", ".tsv"}

_GEPHI_LIFECYCLE_LOCK = threading.RLock()
_GEPHI_WATCHER_STARTED = False


def now() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def absolute_path(path: Path) -> Path:
    return path.expanduser().resolve()


def file_record(path: Path, root: Path | None = None) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path),
        "relative_path": str(path.relative_to(root)) if root and path.is_relative_to(root) else path.name,
        "name": path.name,
        "extension": path.suffix.lower(),
        "size_bytes": stat.st_size,
        "modified_at": datetime.fromtimestamp(stat.st_mtime).replace(microsecond=0).isoformat(),
        "sha256": file_hash(path),
    }


def metadata_file_record(path: Path, root: Path | None = None) -> dict[str, Any]:
    stat = path.stat()
    modified_at = (
        datetime.fromtimestamp(stat.st_mtime)
        .replace(microsecond=0)
        .isoformat()
    )
    return {
        "path": str(path),
        "relative_path": (
            str(path.relative_to(root))
            if root and path.is_relative_to(root)
            else path.name
        ),
        "name": path.name,
        "extension": path.suffix.lower(),
        "size_bytes": stat.st_size,
        "modified_at": modified_at,
        "sha256": f"metadata:{stat.st_size}:{stat.st_mtime_ns}",
        "content_hash_deferred": True,
    }


def strip_namespace(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def element_attrs(element: ET.Element) -> dict[str, str]:
    return {strip_namespace(key): value for key, value in element.attrib.items()}


def child_named(element: ET.Element, name: str) -> ET.Element | None:
    for child in element:
        if strip_namespace(child.tag) == name:
            return child
    return None


def parse_gexf(path: Path) -> dict[str, Any]:
    root = ET.parse(path).getroot()
    nodes: dict[str, dict[str, Any]] = {}
    edges: dict[str, dict[str, Any]] = {}
    attributes: set[str] = set()
    edge_attributes: set[str] = set()
    attribute_titles: dict[str, dict[str, str]] = {"node": {}, "edge": {}}
    for container in root.iter():
        if strip_namespace(container.tag) != "attributes":
            continue
        element_class = str(element_attrs(container).get("class") or "node").lower()
        if element_class not in attribute_titles:
            continue
        for definition in container:
            if strip_namespace(definition.tag) != "attribute":
                continue
            definition_attrs = element_attrs(definition)
            attribute_id = str(definition_attrs.get("id") or "")
            if attribute_id:
                attribute_titles[element_class][attribute_id] = str(
                    definition_attrs.get("title") or attribute_id
                )
    viz_fields: set[str] = set()
    default_edge_type = ""
    for element in root.iter():
        tag = strip_namespace(element.tag)
        attrs = element_attrs(element)
        if tag == "graph":
            default_edge_type = str(
                attrs.get("defaultedgetype")
                or attrs.get("defaultEdgeType")
                or ""
            ).lower()
        elif tag == "node":
            node_id = attrs.get("id") or attrs.get("label") or f"node-{len(nodes) + 1}"
            node = {
                "id": node_id,
                "label": attrs.get("label", ""),
                "attributes": {},
                "viz": {},
            }
            for child in element:
                child_tag = strip_namespace(child.tag)
                child_attrs = element_attrs(child)
                if child_tag in {"attvalue", "attvalues"}:
                    for value in child.iter():
                        if strip_namespace(value.tag) == "attvalue":
                            value_attrs = element_attrs(value)
                            raw_key = value_attrs.get("for") or value_attrs.get("id") or "attribute"
                            key = attribute_titles["node"].get(raw_key, raw_key)
                            node["attributes"][key] = value_attrs.get("value", "")
                            attributes.add(key)
                elif child_tag in {"position", "color", "size"}:
                    node["viz"][child_tag] = child_attrs
                    viz_fields.add(child_tag)
            nodes[node_id] = node
        elif tag == "edge":
            edge_id = attrs.get("id") or f"{attrs.get('source', '')}->{attrs.get('target', '')}:{len(edges) + 1}"
            edge = {
                "id": edge_id,
                "source": attrs.get("source", ""),
                "target": attrs.get("target", ""),
                "weight": attrs.get("weight", ""),
                "label": attrs.get("label", ""),
                "type": attrs.get("type", "") or default_edge_type,
                "attributes": {},
                "viz": {},
            }
            for child in element:
                child_tag = strip_namespace(child.tag)
                child_attrs = element_attrs(child)
                if child_tag in {"attvalue", "attvalues"}:
                    for value in child.iter():
                        if strip_namespace(value.tag) != "attvalue":
                            continue
                        value_attrs = element_attrs(value)
                        raw_key = (
                            value_attrs.get("for")
                            or value_attrs.get("id")
                            or "attribute"
                        )
                        key = attribute_titles["edge"].get(raw_key, raw_key)
                        edge["attributes"][key] = value_attrs.get("value", "")
                        edge_attributes.add(key)
                elif child_tag in {"color", "thickness", "shape"}:
                    edge["viz"][child_tag] = child_attrs
            edges[edge_id] = edge
    return {
        "format": "gexf",
        "node_count": len(nodes),
        "edge_count": len(edges),
        "attribute_keys": sorted(attributes),
        "node_attribute_keys": sorted(attributes),
        "edge_attribute_keys": sorted(edge_attributes),
        "viz_fields": sorted(viz_fields),
        "nodes": nodes,
        "edges": edges,
    }


def parse_graphml(path: Path) -> dict[str, Any]:
    root = ET.parse(path).getroot()
    nodes: dict[str, dict[str, Any]] = {}
    edges: dict[str, dict[str, Any]] = {}
    data_keys: set[str] = set()
    key_names: dict[str, str] = {}
    for element in root.iter():
        tag = strip_namespace(element.tag)
        attrs = element_attrs(element)
        if tag == "key" and attrs.get("id"):
            key_names[attrs["id"]] = attrs.get("attr.name") or attrs.get("id", "")
        elif tag == "node":
            node_id = attrs.get("id") or f"node-{len(nodes) + 1}"
            data = {}
            for child in element:
                if strip_namespace(child.tag) == "data":
                    child_attrs = element_attrs(child)
                    key = key_names.get(child_attrs.get("key", ""), child_attrs.get("key", "data"))
                    data[key] = (child.text or "").strip()
                    data_keys.add(key)
            nodes[node_id] = {"id": node_id, "attributes": data}
        elif tag == "edge":
            edge_id = attrs.get("id") or f"{attrs.get('source', '')}->{attrs.get('target', '')}:{len(edges) + 1}"
            edges[edge_id] = {
                "id": edge_id,
                "source": attrs.get("source", ""),
                "target": attrs.get("target", ""),
                "directed": attrs.get("directed", ""),
            }
    return {
        "format": "graphml",
        "node_count": len(nodes),
        "edge_count": len(edges),
        "attribute_keys": sorted(data_keys),
        "nodes": nodes,
        "edges": edges,
    }


def parse_table(path: Path) -> dict[str, Any]:
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        rows = list(reader)
    return {
        "format": "tsv" if delimiter == "\t" else "csv",
        "row_count": len(rows),
        "columns": reader.fieldnames or [],
        "sample_rows": rows[:5],
    }


def read_table_rows(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        rows = [{key: value for key, value in row.items()} for row in reader]
    return rows, reader.fieldnames or []


def first_matching_column(columns: list[str], candidates: list[str]) -> str | None:
    normalized = {column.lower().strip().replace(" ", "_"): column for column in columns}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    return None


def edge_columns(columns: list[str]) -> tuple[str | None, str | None]:
    source = first_matching_column(columns, ["source", "source_id", "src", "from", "from_id", "node1"])
    target = first_matching_column(columns, ["target", "target_id", "dst", "to", "to_id", "node2"])
    return source, target


def node_id_column(columns: list[str]) -> str | None:
    return first_matching_column(columns, ["id", "node_id", "node", "name", "label"])


def classify_node_edge_tables(paths: list[Path]) -> tuple[Path | None, Path | None, list[str]]:
    table_paths = [path for path in paths if path.suffix.lower() in TABLE_EXTENSIONS]
    diagnostics: list[str] = []
    node_path: Path | None = None
    edge_path: Path | None = None
    for path in table_paths:
        try:
            _, columns = read_table_rows(path)
        except OSError as error:
            diagnostics.append(f"Could not read {path}: {error}")
            continue
        source, target = edge_columns(columns)
        if source and target and edge_path is None:
            edge_path = path
        elif node_id_column(columns) and node_path is None:
            node_path = path
    if not edge_path and len(table_paths) == 2:
        diagnostics.append("Could not identify an edge table. Expected source/target columns.")
    if edge_path and not node_path:
        diagnostics.append("No node table detected; nodes will be inferred from edge endpoints.")
    return node_path, edge_path, diagnostics


def make_gexf_id(value: str) -> str:
    cleaned = " ".join(str(value or "").split())
    return cleaned or "unknown"


def add_attvalues(parent: ET.Element, attributes: dict[str, str]) -> None:
    if not attributes:
        return
    attvalues = ET.SubElement(parent, "attvalues")
    for key, value in attributes.items():
        if value not in (None, ""):
            ET.SubElement(attvalues, "attvalue", {"for": key, "value": str(value)})


def declare_attributes(graph: ET.Element, class_name: str, keys: list[str]) -> None:
    if not keys:
        return
    attributes_el = ET.SubElement(graph, "attributes", {"class": class_name})
    for key in keys:
        ET.SubElement(attributes_el, "attribute", {"id": key, "title": key, "type": "string"})


def node_color(attributes: dict[str, str]) -> dict[str, str]:
    category = str(attributes.get("type") or attributes.get("domain") or "").lower()
    palette = {
        "system": {"r": "71", "g": "118", "b": "181"},
        "app": {"r": "91", "g": "155", "b": "99"},
        "readback": {"r": "190", "g": "94", "b": "84"},
        "coordination": {"r": "71", "g": "118", "b": "181"},
        "science": {"r": "116", "g": "99", "b": "175"},
        "creative": {"r": "208", "g": "139", "b": "57"},
        "data": {"r": "82", "g": "141", "b": "154"},
    }
    return palette.get(category, {"r": "120", "g": "120", "b": "120"})


def circular_positions(node_ids: list[str], radius: float = 450.0) -> dict[str, tuple[float, float]]:
    if not node_ids:
        return {}
    positions = {}
    for index, node_id in enumerate(node_ids):
        angle = (2 * math.pi * index) / len(node_ids)
        positions[node_id] = (radius * math.cos(angle), radius * math.sin(angle))
    return positions


def generate_gexf_from_tables(
    node_file: Path | None,
    edge_file: Path,
    output: Path | None = None,
    label: str = "",
) -> dict[str, Any]:
    edge_rows, edge_headers = read_table_rows(edge_file)
    source_column, target_column = edge_columns(edge_headers)
    if not source_column or not target_column:
        return {"ok": False, "error": f"Edge file must contain source/target columns: {edge_file}"}

    node_rows: list[dict[str, str]] = []
    node_headers: list[str] = []
    id_column: str | None = None
    if node_file:
        node_rows, node_headers = read_table_rows(node_file)
        id_column = node_id_column(node_headers)
        if not id_column:
            return {"ok": False, "error": f"Node file must contain an id/name/label column: {node_file}"}

    nodes: dict[str, dict[str, str]] = {}
    if node_rows and id_column:
        for row in node_rows:
            node_id = make_gexf_id(row.get(id_column, ""))
            if not node_id:
                continue
            nodes[node_id] = {key: value for key, value in row.items() if key != id_column}

    edges = []
    degree: dict[str, int] = {}
    for index, row in enumerate(edge_rows, start=1):
        source = make_gexf_id(row.get(source_column, ""))
        target = make_gexf_id(row.get(target_column, ""))
        if not source or not target:
            continue
        nodes.setdefault(source, {})
        nodes.setdefault(target, {})
        degree[source] = degree.get(source, 0) + 1
        degree[target] = degree.get(target, 0) + 1
        edges.append(
            {
                "id": str(index),
                "source": source,
                "target": target,
                "attributes": {key: value for key, value in row.items() if key not in {source_column, target_column}},
            }
        )

    if not output:
        GEPHI_GENERATED_DIR.mkdir(parents=True, exist_ok=True)
        stem = label.strip().lower().replace(" ", "_") if label.strip() else edge_file.stem
        safe_stem = "".join(char for char in stem if char.isalnum() or char in {"_", "-"}) or "network"
        output = GEPHI_GENERATED_DIR / f"{safe_stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.gexf"
    output.parent.mkdir(parents=True, exist_ok=True)

    ET.register_namespace("viz", "http://www.gexf.net/1.2draft/viz")
    gexf = ET.Element("gexf", {"xmlns": "http://www.gexf.net/1.2draft", "version": "1.2"})
    graph = ET.SubElement(gexf, "graph", {"mode": "static", "defaultedgetype": "directed"})
    node_attr_keys = sorted({key for attributes in nodes.values() for key in attributes})
    edge_attr_keys = sorted({key for edge in edges for key in edge["attributes"] if key not in {"weight", "label", "relationship"}})
    declare_attributes(graph, "node", node_attr_keys)
    declare_attributes(graph, "edge", edge_attr_keys)
    positions = circular_positions(sorted(nodes))
    graph_nodes = ET.SubElement(graph, "nodes")
    for node_id, attributes in sorted(nodes.items()):
        display_label = attributes.get("label") or attributes.get("name") or node_id
        node_el = ET.SubElement(graph_nodes, "node", {"id": node_id, "label": display_label})
        add_attvalues(node_el, attributes)
        x, y = positions.get(node_id, (0.0, 0.0))
        ET.SubElement(
            node_el,
            "{http://www.gexf.net/1.2draft/viz}position",
            {"x": f"{x:.2f}", "y": f"{y:.2f}", "z": "0.0"},
        )
        ET.SubElement(node_el, "{http://www.gexf.net/1.2draft/viz}color", node_color(attributes))
        ET.SubElement(
            node_el,
            "{http://www.gexf.net/1.2draft/viz}size",
            {"value": f"{12 + min(degree.get(node_id, 0), 10) * 3:.1f}"},
        )
    graph_edges = ET.SubElement(graph, "edges")
    for edge in edges:
        attributes = edge["attributes"]
        edge_attrs = {
            "id": edge["id"],
            "source": edge["source"],
            "target": edge["target"],
        }
        if attributes.get("relationship"):
            edge_attrs["label"] = str(attributes["relationship"])
        elif attributes.get("label"):
            edge_attrs["label"] = str(attributes["label"])
        if attributes.get("weight"):
            try:
                edge_attrs["weight"] = str(float(attributes["weight"]))
            except ValueError:
                pass
        stored_edge_attributes = {key: value for key, value in attributes.items() if key not in {"weight", "label", "relationship"}}
        edge_el = ET.SubElement(
            graph_edges,
            "edge",
            edge_attrs,
        )
        add_attvalues(edge_el, stored_edge_attributes)
    ET.ElementTree(gexf).write(output, encoding="utf-8", xml_declaration=True)
    return {
        "ok": True,
        "output": str(output),
        "node_file": str(node_file) if node_file else None,
        "edge_file": str(edge_file),
        "node_count": len(nodes),
        "edge_count": len(edges),
    }


def summarize_graph_artifact(path: Path) -> dict[str, Any]:
    record = file_record(path, path.parent)
    suffix = path.suffix.lower()
    try:
        if suffix == ".gexf":
            record["graph"] = parse_gexf(path)
        elif suffix == ".graphml":
            record["graph"] = parse_graphml(path)
        elif suffix in {".csv", ".tsv"}:
            record["table"] = parse_table(path)
        else:
            record["graph"] = {"format": suffix.lstrip(".") or "unknown", "semantic_parse_supported": False}
    except Exception as error:  # noqa: BLE001 - keep observer resilient for arbitrary graph files.
        record["parse_error"] = str(error)
    return record


def watched_files(target: Path) -> list[Path]:
    root = target.parent if target.parent.exists() else Path(".")
    files: list[Path] = []
    if target.exists() and target.is_file():
        files.append(target)
    for path in root.iterdir():
        if path.is_file() and path.suffix.lower() in GRAPH_EXTENSIONS | EXPORT_EXTENSIONS and path not in files:
            files.append(path)
    return sorted(files)


def gephi_export_roots(target: Path) -> list[Path]:
    roots = [target.parent if target.parent.exists() else Path("."), Path.home() / "Downloads", Path.home() / "Desktop"]
    if GEPHI_EXPORT_PREFS.exists():
        for line in GEPHI_EXPORT_PREFS.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("VectorialFileExporterUI_Last_Path="):
                export_path = Path(line.split("=", 1)[1]).expanduser()
                roots.append(export_path.parent)
    unique_roots: list[Path] = []
    for root in roots:
        try:
            resolved = root.resolve()
        except OSError:
            continue
        if resolved.exists() and resolved.is_dir() and resolved not in unique_roots:
            unique_roots.append(resolved)
    return unique_roots


def watched_export_files(target: Path) -> list[Path]:
    files: list[Path] = []
    for root in gephi_export_roots(target):
        try:
            children = list(root.iterdir())
        except OSError:
            continue
        for path in children:
            if path.is_file() and path.suffix.lower() in EXPORT_EXTENSIONS and path not in files:
                files.append(path)
    return sorted(files)


def snapshot_workspace(target: Path, extra_watch_paths: list[Path] | None = None) -> dict[str, Any]:
    root = target.parent if target.parent.exists() else Path(".")
    graphs = []
    exports = []
    paths = watched_files(target)
    for export_path in watched_export_files(target):
        if export_path not in paths:
            paths.append(export_path)
    for extra_path in extra_watch_paths or []:
        if extra_path.exists() and extra_path.is_file() and extra_path not in paths:
            paths.append(extra_path)
    semantic_paths = {
        str(target.resolve())
        if target.exists()
        else str(target.absolute()),
        *(
            str(path.resolve())
            for path in extra_watch_paths or []
            if path.exists()
        ),
    }
    for path in sorted(paths):
        if path.suffix.lower() in EXPORT_EXTENSIONS:
            exports.append(file_record(path, root))
        elif str(path.resolve()) not in semantic_paths:
            record = metadata_file_record(path, root)
            record["semantic_parse_deferred"] = True
            graphs.append(record)
        else:
            graphs.append(summarize_graph_artifact(path))
    return {
        "created_at": now(),
        "target": str(target),
        "root": str(root),
        "export_roots": [str(path) for path in gephi_export_roots(target)],
        "graphs": graphs,
        "exports": exports,
    }


def graph_by_path(snapshot: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {item["path"]: item for item in snapshot.get("graphs", [])}


def export_by_path(snapshot: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {item["path"]: item for item in snapshot.get("exports", [])}


def diff_node_edges(before_graph: dict[str, Any], after_graph: dict[str, Any]) -> dict[str, Any]:
    before = before_graph.get("graph") or {}
    after = after_graph.get("graph") or {}
    diff: dict[str, Any] = {}
    before_table = before_graph.get("table") or {}
    after_table = after_graph.get("table") or {}
    if before_table or after_table:
        if before_table.get("row_count") != after_table.get("row_count"):
            diff["row_count"] = {"before": before_table.get("row_count", 0), "after": after_table.get("row_count", 0)}
        before_columns = set(before_table.get("columns") or [])
        after_columns = set(after_table.get("columns") or [])
        if before_columns != after_columns:
            diff["columns_added"] = sorted(after_columns - before_columns)
            diff["columns_removed"] = sorted(before_columns - after_columns)
    for count_key in ("node_count", "edge_count"):
        if before.get(count_key) != after.get(count_key):
            diff[count_key] = {"before": before.get(count_key, 0), "after": after.get(count_key, 0)}
    before_nodes = before.get("nodes") if isinstance(before.get("nodes"), dict) else {}
    after_nodes = after.get("nodes") if isinstance(after.get("nodes"), dict) else {}
    if before_nodes or after_nodes:
        before_ids = set(before_nodes)
        after_ids = set(after_nodes)
        diff["nodes_added"] = sorted(after_ids - before_ids)[:25]
        diff["nodes_removed"] = sorted(before_ids - after_ids)[:25]
        changed_nodes = []
        for node_id in sorted(before_ids & after_ids):
            if before_nodes[node_id] != after_nodes[node_id]:
                changed_nodes.append(node_id)
        diff["nodes_changed"] = changed_nodes[:25]
        diff["nodes_changed_count"] = len(changed_nodes)
    before_edges = before.get("edges") if isinstance(before.get("edges"), dict) else {}
    after_edges = after.get("edges") if isinstance(after.get("edges"), dict) else {}
    if before_edges or after_edges:
        before_ids = set(before_edges)
        after_ids = set(after_edges)
        diff["edges_added"] = sorted(after_ids - before_ids)[:25]
        diff["edges_removed"] = sorted(before_ids - after_ids)[:25]
        changed_edges = []
        for edge_id in sorted(before_ids & after_ids):
            if before_edges[edge_id] != after_edges[edge_id]:
                changed_edges.append(edge_id)
        diff["edges_changed"] = changed_edges[:25]
        diff["edges_changed_count"] = len(changed_edges)
    before_attrs = set(before.get("attribute_keys") or [])
    after_attrs = set(after.get("attribute_keys") or [])
    if before_attrs != after_attrs:
        diff["attributes_added"] = sorted(after_attrs - before_attrs)
        diff["attributes_removed"] = sorted(before_attrs - after_attrs)
    before_viz = set(before.get("viz_fields") or [])
    after_viz = set(after.get("viz_fields") or [])
    if before_viz != after_viz:
        diff["viz_fields_added"] = sorted(after_viz - before_viz)
        diff["viz_fields_removed"] = sorted(before_viz - after_viz)
    return {key: value for key, value in diff.items() if value not in ([], {}, 0, None)}


def diff_snapshots(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    before_graphs = graph_by_path(before)
    after_graphs = graph_by_path(after)
    before_exports = export_by_path(before)
    after_exports = export_by_path(after)
    before_paths = set(before_graphs)
    after_paths = set(after_graphs)
    export_before_paths = set(before_exports)
    export_after_paths = set(after_exports)
    changed_graphs = []
    for path in sorted(before_paths & after_paths):
        if before_graphs[path].get("sha256") != after_graphs[path].get("sha256"):
            changed_graphs.append(
                {
                    "path": path,
                    "before_hash": before_graphs[path].get("sha256"),
                    "after_hash": after_graphs[path].get("sha256"),
                    "semantic_diff": diff_node_edges(before_graphs[path], after_graphs[path]),
                }
            )
    changed_exports = []
    for path in sorted(export_before_paths & export_after_paths):
        if before_exports[path].get("sha256") != after_exports[path].get("sha256"):
            changed_exports.append({"path": path, "before": before_exports[path], "after": after_exports[path]})
    return {
        "graphs_added": [after_graphs[path] for path in sorted(after_paths - before_paths)],
        "graphs_removed": [before_graphs[path] for path in sorted(before_paths - after_paths)],
        "graphs_changed": changed_graphs,
        "exports_added": [after_exports[path] for path in sorted(export_after_paths - export_before_paths)],
        "exports_removed": [before_exports[path] for path in sorted(export_before_paths - export_after_paths)],
        "exports_changed": changed_exports,
    }


def summarize_gephi_diff(diff: dict[str, Any]) -> dict[str, Any]:
    lines = []
    for graph in diff.get("graphs_added", []):
        graph_info = graph.get("graph") or graph.get("table") or {}
        counts = []
        if "node_count" in graph_info:
            counts.append(f"{graph_info['node_count']} nodes")
        if "edge_count" in graph_info:
            counts.append(f"{graph_info['edge_count']} edges")
        if "row_count" in graph_info:
            counts.append(f"{graph_info['row_count']} rows")
        suffix = f" ({', '.join(counts)})" if counts else ""
        lines.append(f"Added graph artifact: {graph['name']}{suffix}")
    for graph in diff.get("graphs_removed", []):
        lines.append(f"Removed graph artifact: {graph['name']}")
    for graph in diff.get("graphs_changed", []):
        semantic = graph.get("semantic_diff") or {}
        pieces = []
        for key, label in (
            ("node_count", "node count"),
            ("edge_count", "edge count"),
            ("row_count", "row count"),
            ("nodes_changed_count", "changed nodes"),
            ("edges_changed_count", "changed edges"),
        ):
            value = semantic.get(key)
            if isinstance(value, dict):
                pieces.append(f"{label} {value.get('before')} -> {value.get('after')}")
            elif value:
                pieces.append(f"{label}: {value}")
        if semantic.get("attributes_added"):
            pieces.append("attributes added: " + ", ".join(semantic["attributes_added"]))
        if semantic.get("columns_added"):
            pieces.append("columns added: " + ", ".join(semantic["columns_added"]))
        if semantic.get("viz_fields_added"):
            pieces.append("visual fields added: " + ", ".join(semantic["viz_fields_added"]))
        detail = "; ".join(pieces) if pieces else "file content changed"
        lines.append(f"Changed graph artifact: {Path(graph['path']).name} ({detail})")
    for export in diff.get("exports_added", []):
        lines.append(f"Created export: {export['name']} ({export['size_bytes']} bytes)")
    for export in diff.get("exports_changed", []):
        after = export.get("after") or {}
        lines.append(f"Updated export: {after.get('name', Path(export['path']).name)} ({after.get('size_bytes', 0)} bytes)")
    for export in diff.get("exports_removed", []):
        lines.append(f"Removed export: {export['name']}")
    if not lines:
        lines.append("No graph artifact or export changes were detected.")
    lines = normalized_summary_lines(lines)
    return {"event_count": max(len(lines), 0), "summary_lines": lines}


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def read_bridge_events(started_at: str, path: Path = GEPHI_BRIDGE_EVENTS) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    events = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            event_time = str(event.get("time") or event.get("created_at") or "")
            if not event_time or event_time >= started_at:
                events.append(event)
    return events


def summarize_bridge_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {
        "layout": [],
        "appearance": [],
        "selection": [],
        "filter": [],
        "export": [],
        "graph_edit": [],
        "other": [],
    }
    for event in events:
        event_type = str(event.get("type") or event.get("action") or "other")
        if event_type.startswith("layout"):
            grouped["layout"].append(event)
        elif event_type.startswith("appearance"):
            grouped["appearance"].append(event)
        elif event_type.startswith("selection"):
            grouped["selection"].append(event)
        elif event_type.startswith("filter"):
            grouped["filter"].append(event)
        elif event_type.startswith("export"):
            grouped["export"].append(event)
        elif event_type.startswith("graph") or event_type in {"node_renamed", "node_moved", "edge_changed"}:
            grouped["graph_edit"].append(event)
        else:
            grouped["other"].append(event)
    lines = []
    if grouped["layout"]:
        layout_runs = [
            event
            for event in grouped["layout"]
            if str(event.get("type") or "") == "layout_run"
            and event.get("running") is not False
        ]
        layout_sequence_count = len(layout_runs) or 1
        names = [str(event.get("layout") or event.get("name") or event.get("algorithm") or "layout") for event in grouped["layout"][:3]]
        lines.append(
            f"Recorded layout sequences: {layout_sequence_count} "
            f"({', '.join(dict.fromkeys(names))})"
        )
    if grouped["appearance"]:
        names = [str(event.get("appearance") or event.get("property") or event.get("name") or "appearance") for event in grouped["appearance"][:3]]
        lines.append(f"Recorded appearance actions: {len(grouped['appearance'])} ({', '.join(names)})")
    if grouped["selection"]:
        latest = grouped["selection"][-1]
        lines.append(
            f"Recorded node selections: {len(grouped['selection'])} "
            f"(latest selected {latest.get('selected_count', len(latest.get('node_ids') or []))})"
        )
    if grouped["filter"]:
        latest = grouped["filter"][-1]
        lines.append(f"Recorded filter changes: {len(grouped['filter'])} (latest query: {latest.get('query') or 'none'})")
    if grouped["export"]:
        names = [Path(str(event.get("path") or event.get("file") or "export")).name for event in grouped["export"][:3]]
        lines.append(f"Recorded export actions: {len(grouped['export'])} ({', '.join(names)})")
    if grouped["graph_edit"]:
        lines.append(f"Recorded graph edit actions: {len(grouped['graph_edit'])}")
    if grouped["other"]:
        lines.append(f"Recorded other Gephi bridge actions: {len(grouped['other'])}")
    return {
        "event_count": len(events),
        "grouped": grouped,
        "summary_lines": normalized_summary_lines(lines),
    }


def is_gephi_running() -> bool:
    return gephi_process_status() is not False


def gephi_process_status() -> bool | None:
    patterns = ["org\\.gephi"]
    app_bundle = resolve_gephi_app()
    if app_bundle is not None:
        patterns.insert(0, re.escape(str(app_bundle)))
    running = process_running(
        ("Gephi", "gephi", "gephi64.exe", "gephi.exe"),
        command_patterns=patterns,
    )
    return running


def gephi_setup_command() -> str:
    executable = str(sys.executable or "").strip().strip('"')
    python = str(Path(executable).resolve())
    bootstrap = str((Path(__file__).resolve().parents[1] / "scripts" / "bootstrap.py"))
    prefix = "& " if platform_key() == "windows" else ""
    return f'{prefix}"{python}" "{bootstrap}" --case gephi'


def gephi_bridge_recovery_guidance() -> str:
    return (
        "Close Gephi completely, run:\n"
        f"  {gephi_setup_command()}\n"
        "Then reopen the graph from the CLI."
    )


def has_visible_gephi_window() -> bool | None:
    return application_has_visible_window("Gephi")


def start_enter_listener(done: threading.Event, result: dict[str, str]) -> None:
    def wait_for_enter() -> None:
        try:
            input()
        except EOFError:
            pass
        result["reason"] = "enter"
        done.set()

    threading.Thread(target=wait_for_enter, daemon=True).start()


def open_gephi(
    target: Path,
    bridge_path: Path = GEPHI_BRIDGE_EVENTS,
    command_path: Path | None = None,
) -> tuple[bool, str]:
    installation = resolve_gephi_app()
    if installation is None:
        return (
            False,
            "Could not find Gephi. Install it in a standard location or set "
            "GEPHI_APP_PATH to the app bundle, installation root, or launcher.",
        )
    target = absolute_path(target)
    bridge_path = absolute_path(bridge_path)
    try:
        write_gephi_bridge_config(
            Path(__file__).resolve().parents[1],
            events_path=bridge_path,
            commands_path=command_path,
        )
    except OSError as error:
        return False, f"Could not configure the Gephi bridge: {error}"
    # Use the same profile that bootstrap installs the bridge into. Relying on
    # the launcher default can select a different NetBeans userdir, especially
    # on Windows installations or machines with migrated Gephi profiles.
    userdir = resolve_gephi_userdir()
    arguments = [
        "--userdir",
        str(userdir),
        f"-J-DborrowedSurface.bridge.path={bridge_path}",
    ]
    # The NetBeans Windows launcher otherwise attaches to the CLI console and
    # prints launcher diagnostics into the collaboration transcript.
    if platform_key() == "windows":
        arguments.extend(["--console", "suppress"])
    if command_path is not None:
        arguments.extend(
            [
                f"-J-DborrowedSurface.bridge.command.path="
                f"{absolute_path(command_path)}"
            ]
        )
    if target.exists():
        arguments.extend(["--open", str(target)])
    try:
        executable = gephi_executable(installation)
    except ValueError as error:
        return False, str(error)
    return launch_application(
        "Gephi",
        executable=executable,
        arguments=arguments,
        new_instance=True,
    )


def monitor_until_done(target: Path, extra_watch_paths: list[Path] | None = None) -> tuple[str, list[dict[str, Any]]]:
    done = threading.Event()
    result = {"reason": "enter"}
    start_enter_listener(done, result)
    timeline = []
    seen_running = False
    last_hashes: dict[str, str] = {}
    while not done.is_set():
        if is_gephi_running():
            seen_running = True
        elif seen_running:
            result["reason"] = "app_closed"
            done.set()
            break
        paths = watched_files(target)
        for export_path in watched_export_files(target):
            if export_path not in paths:
                paths.append(export_path)
        for extra_path in extra_watch_paths or []:
            if extra_path.exists() and extra_path.is_file() and extra_path not in paths:
                paths.append(extra_path)
        for path in sorted(paths):
            try:
                current_hash = file_hash(path)
            except OSError:
                continue
            previous_hash = last_hashes.get(str(path))
            if previous_hash and previous_hash != current_hash:
                timeline.append({"time": now(), "type": "file_changed", "path": str(path)})
            elif previous_hash is None:
                timeline.append({"time": now(), "type": "file_seen", "path": str(path)})
            last_hashes[str(path)] = current_hash
        time.sleep(GEPHI_MONITOR_POLL_SECONDS)
    return result["reason"], timeline


def wait_for_bridge_handshake(path: Path, started_at: str, timeout_seconds: float = 4.0) -> dict[str, Any] | None:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        for event in read_bridge_events(started_at, path):
            if event.get("type") == "bridge_started":
                return event
        time.sleep(0.2)
    return None


def expected_gephi_graph_counts(target: Path) -> dict[str, Any]:
    if not target.exists() or not target.is_file():
        return {
            "node_count": 0,
            "edge_count": 0,
            "status": "target_missing",
        }
    try:
        if target.suffix.lower() == ".gexf":
            graph = parse_gexf(target)
        elif target.suffix.lower() == ".graphml":
            graph = parse_graphml(target)
        else:
            return {
                "node_count": 0,
                "edge_count": 0,
                "status": "count_unavailable",
            }
    except Exception as error:  # noqa: BLE001 - report readiness without crashing.
        return {
            "node_count": 0,
            "edge_count": 0,
            "status": "parse_failed",
            "error": str(error),
        }
    return {
        "node_count": int(graph.get("node_count") or len(graph.get("nodes") or {})),
        "edge_count": int(graph.get("edge_count") or len(graph.get("edges") or {})),
        "status": "available",
    }


def wait_for_gephi_readiness(
    bridge_path: Path,
    workspace_snapshot_path: Path,
    started_at: str,
    target: Path,
    *,
    timeout_seconds: float = 20.0,
) -> dict[str, Any]:
    expected = expected_gephi_graph_counts(target)
    deadline = time.time() + max(0.0, timeout_seconds)
    handshake: dict[str, Any] | None = None
    latest_snapshot: dict[str, Any] = {}
    while True:
        events = read_bridge_events(started_at, bridge_path)
        if handshake is None:
            handshake = next(
                (
                    event
                    for event in events
                    if event.get("type") == "bridge_started"
                ),
                None,
            )
        latest_snapshot = read_json_object(workspace_snapshot_path)
        node_count = int(latest_snapshot.get("node_count") or 0)
        edge_count = int(latest_snapshot.get("edge_count") or 0)
        expected_nodes = int(expected.get("node_count") or 0)
        expected_edges = int(expected.get("edge_count") or 0)
        counts_match = (
            expected.get("status") != "available"
            or (
                node_count == expected_nodes
                and edge_count == expected_edges
            )
        )
        handshake_version = str((handshake or {}).get("bridge_version") or "")
        version_mismatch = bool(
            handshake_version and handshake_version != GEPHI_BRIDGE_VERSION
        )
        if node_count > 0 and counts_match and not version_mismatch:
            return {
                "status": "ready",
                "verified": True,
                "bridge_connected": bool(handshake),
                "handshake": handshake,
                "workspace_node_count": node_count,
                "workspace_edge_count": edge_count,
                "expected": expected,
                "reason": "The Gephi bridge captured a non-empty workspace.",
            }
        if time.time() >= deadline:
            break
        time.sleep(0.2)
    workspace_nodes = int(latest_snapshot.get("node_count") or 0)
    workspace_edges = int(latest_snapshot.get("edge_count") or 0)
    handshake_version = str((handshake or {}).get("bridge_version") or "")
    version_mismatch = bool(
        handshake_version and handshake_version != GEPHI_BRIDGE_VERSION
    )
    status = (
        "bridge_version_mismatch"
        if version_mismatch
        else "graph_count_mismatch"
        if handshake and workspace_nodes > 0
        else
        "awaiting_import_confirmation"
        if handshake and expected_nodes > 0
        else "bridge_unavailable"
        if not handshake
        else "empty_workspace"
    )
    reason = {
        "bridge_version_mismatch": (
            f"Gephi loaded bridge {handshake_version}; version "
            f"{GEPHI_BRIDGE_VERSION} is required."
        ),
        "graph_count_mismatch": (
            "The bridge captured a non-empty workspace, but its graph counts "
            f"({workspace_nodes} nodes, {workspace_edges} edges) do not match "
            f"the requested artifact ({expected_nodes} nodes, "
            f"{int(expected.get('edge_count') or 0)} edges)."
        ),
        "awaiting_import_confirmation": (
            "The bridge is connected, but the workspace is still empty. "
            "Confirm Gephi's Import Report."
        ),
        "bridge_unavailable": (
            "The Gephi bridge did not load, so live read-back and graph "
            "commands are unavailable."
        ),
        "empty_workspace": "The bridge captured an empty workspace.",
    }[status]
    return {
        "status": status,
        "verified": False,
        "bridge_connected": bool(handshake),
        "handshake": handshake,
        "workspace_node_count": workspace_nodes,
        "workspace_edge_count": workspace_edges,
        "expected": expected,
        "reason": reason,
    }


def ensure_active_gephi_workspace_ready(
    *,
    timeout_seconds: float = 1.0,
) -> dict[str, Any]:
    """Refresh import readiness before sending a live graph command."""
    active = read_active_gephi_session()
    if not active:
        return {"ok": False, "error": "No active Gephi live observation."}
    readiness = active.get("readiness")
    # Older test fixtures and sessions predate readiness tracking. Their
    # command/checkpoint handshake remains the source of truth.
    if not isinstance(readiness, dict):
        return {"ok": True, "readiness": {"verified": True, "legacy": True}}
    if readiness.get("verified"):
        return {"ok": True, "readiness": readiness}
    required_paths = (
        active.get("bridge_path"),
        active.get("workspace_snapshot_path"),
        active.get("opened_target"),
    )
    if not all(required_paths):
        return {
            "ok": False,
            "readiness": readiness,
            "error": str(readiness.get("reason") or "The Gephi graph import is not ready."),
        }
    refreshed = wait_for_gephi_readiness(
        Path(str(active["bridge_path"])),
        Path(str(active["workspace_snapshot_path"])),
        str(active.get("created_at") or ""),
        Path(str(active["opened_target"])),
        timeout_seconds=timeout_seconds,
    )
    active["readiness"] = refreshed
    active["bridge_handshake"] = refreshed.get("handshake") or active.get(
        "bridge_handshake"
    )
    if refreshed.get("verified"):
        active["readiness_verified_at"] = now()
    _write_active_gephi_session(active)
    if refreshed.get("verified"):
        return {"ok": True, "readiness": refreshed}
    reason = str(refreshed.get("reason") or "The Gephi graph import is not ready.")
    status = str(refreshed.get("status") or "")
    if status in {"bridge_unavailable", "bridge_version_mismatch"}:
        error = f"{reason}\n{gephi_bridge_recovery_guidance()}"
    elif status == "graph_count_mismatch":
        error = (
            f"{reason} Close the unexpected workspace or import the requested "
            "graph, then retry this action."
        )
    else:
        error = (
            f"{reason} Confirm the Import Report in Gephi and wait until the "
            "graph is visible, then retry this action."
        )
    return {
        "ok": False,
        "readiness": refreshed,
        "error": error,
    }


def canonicalize_gephi_events(
    bridge_events: list[dict[str, Any]],
    monitor_timeline: list[dict[str, Any]],
    session_id: str,
    target: Path,
) -> list[dict[str, Any]]:
    events = []
    case_id = f"gephi:{session_id}"
    artifact_id = str(target)
    for raw in bridge_events:
        node_ids = raw.get("node_ids") if isinstance(raw.get("node_ids"), list) else []
        action = str(raw.get("type") or "")
        object_type = (
            "node_selection"
            if action == "selection_changed"
            else "graph_filter"
            if action == "filter_changed"
            else "graph_layout"
            if action.startswith("layout")
            else "graph_appearance"
            if action.startswith("appearance")
            else "gephi_workspace"
        )
        events.append(
            canonical_interaction_event(
                raw,
                source="gephi-bridge",
                case_id=case_id,
                session_id=session_id,
                object_type=object_type,
                object_id=",".join(str(value) for value in node_ids[:20]) or str(raw.get("workspace") or ""),
                artifact_type="graph",
                artifact_id=artifact_id,
                artifact_refs=[str(target)],
            )
        )
    for raw in monitor_timeline:
        events.append(
            canonical_interaction_event(
                raw,
                source="gephi-artifact-monitor",
                case_id=case_id,
                session_id=session_id,
                object_type="file",
                object_id=str(raw.get("path") or ""),
                artifact_type="graph_file",
                artifact_id=str(raw.get("path") or target),
                artifact_refs=[str(raw.get("path") or target)],
            )
        )
    return sorted(events, key=lambda event: str(event.get("timestamp") or ""))


def read_json_object(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return value if isinstance(value, dict) else {}


def normalize_graph_payload(graph: dict[str, Any]) -> dict[str, Any]:
    raw_nodes = graph.get("nodes") or {}
    raw_edges = graph.get("edges") or {}
    if isinstance(raw_nodes, list):
        nodes = {
            str(node.get("id") or f"node-{index}"): node
            for index, node in enumerate(raw_nodes)
            if isinstance(node, dict)
        }
    else:
        nodes = raw_nodes if isinstance(raw_nodes, dict) else {}
    if isinstance(raw_edges, list):
        edges = {
            str(edge.get("id") or f"edge-{index}"): edge
            for index, edge in enumerate(raw_edges)
            if isinstance(edge, dict)
        }
    else:
        edges = raw_edges if isinstance(raw_edges, dict) else {}
    return {
        **graph,
        "node_count": int(graph.get("node_count") or len(nodes)),
        "edge_count": int(graph.get("edge_count") or len(edges)),
        "nodes": nodes,
        "edges": edges,
    }


def gephi_node_family(node_id: str, node: dict[str, Any] | None = None) -> str:
    """Map graph-specific node types onto the two analysis families."""
    node = node if isinstance(node, dict) else {}
    attributes = node.get("attributes")
    attributes = attributes if isinstance(attributes, dict) else {}
    node_type = str(attributes.get("node_type") or node.get("node_type") or "").casefold()
    if node_type in PAPER_NODE_TYPES or node_type.startswith("paper_"):
        return "paper"
    if node_type in PATENT_NODE_TYPES or node_type.startswith("cpc_"):
        return "patent"
    prefix = str(node_id or "").split(":", 1)[0].casefold()
    if prefix in {"paper", "science"}:
        return "paper"
    if prefix in {"patent", "technology", "cpc"}:
        return "patent"
    return "unknown"


def infer_gephi_node_type_scope(
    request: str,
    *,
    llm_label: str = "",
    llm_confidence: float = 0.0,
) -> dict[str, Any]:
    """Infer whether selected-subgraph analysis should use paper, patent, or both."""
    lower = " ".join(str(request or "").casefold().split())
    paper_markers = {
        "paper", "papers", "publication", "publications", "author", "authors",
        "science topic", "science topics", "research topic", "research field",
        "scientific field", "paper node", "paper nodes", "论文", "文章", "作者",
        "科学主题", "研究主题", "学科",
    }
    patent_markers = {
        "patent", "patents", "cpc", "technology", "technological",
        "invention", "inventions", "patent node", "patent nodes", "专利",
        "技术", "发明",
    }
    cross_markers = {
        "paper-patent", "paper patent", "science-to-technology",
        "science to technology", "between papers and patents",
        "cross-type", "cross type", "论文和专利", "论文与专利", "科学与技术",
    }
    paper_requested = any(marker in lower for marker in paper_markers)
    patent_requested = any(marker in lower for marker in patent_markers)
    cross_requested = any(marker in lower for marker in cross_markers)
    if cross_requested:
        deterministic_label = "mixed"
        deterministic_confidence = 0.95
        reason = (
            "The request asks about a relationship spanning paper/science "
            "and patent/technology nodes."
        )
    elif paper_requested and patent_requested:
        deterministic_label = "mixed"
        deterministic_confidence = 0.93
        reason = "The request explicitly names both paper/science and patent/technology nodes."
    elif paper_requested:
        deterministic_label = "paper"
        deterministic_confidence = 0.9
        reason = "The request explicitly limits the analysis to paper, science, or author evidence."
    elif patent_requested:
        deterministic_label = "patent"
        deterministic_confidence = 0.9
        reason = (
            "The request explicitly limits the analysis to patent, CPC, "
            "or technology evidence."
        )
    else:
        deterministic_label = "mixed"
        deterministic_confidence = 0.55
        reason = "No node family was specified, so the mixed brush selection is retained."
    verification = reconcile_label_decision(
        deterministic_label=deterministic_label,
        deterministic_confidence=deterministic_confidence,
        llm_label=str(llm_label or ""),
        llm_confidence=llm_confidence,
        allowed_labels={"paper", "patent", "mixed"},
    )
    final_label = str(verification["final_label"])
    return {
        "scope": final_label,
        "allowed_families": (
            [final_label]
            if final_label != "mixed"
            else ["paper", "patent", "unknown"]
        ),
        "confidence": verification["final_confidence"],
        "reason": (
            reason
            if final_label == deterministic_label
            else "The LLM resolved an otherwise ambiguous node-family request."
        ),
        "source": verification["resolution"],
        "auxiliary_verification": verification,
    }


def filter_gephi_node_ids(
    graph: dict[str, Any],
    node_ids: list[str] | set[str],
    scope: str,
) -> list[str]:
    graph = normalize_graph_payload(graph)
    nodes = graph.get("nodes") or {}
    raw = list(dict.fromkeys(str(value) for value in node_ids if str(value)))
    if scope == "mixed":
        return [node_id for node_id in raw if node_id in nodes]
    return [
        node_id
        for node_id in raw
        if node_id in nodes and gephi_node_family(node_id, nodes.get(node_id)) == scope
    ]


def filter_gephi_graph_by_node_family(
    graph: dict[str, Any],
    scope: str,
) -> dict[str, Any]:
    graph = normalize_graph_payload(graph)
    if scope == "mixed":
        return graph
    nodes = {
        str(node_id): node
        for node_id, node in (graph.get("nodes") or {}).items()
        if gephi_node_family(str(node_id), node) == scope
    }
    edges = {
        str(edge_id): edge
        for edge_id, edge in (graph.get("edges") or {}).items()
        if str(edge.get("source") or "") in nodes
        and str(edge.get("target") or "") in nodes
    }
    return {
        **graph,
        "nodes": nodes,
        "edges": edges,
        "node_count": len(nodes),
        "edge_count": len(edges),
    }


def gephi_node_type_filter_summary(
    graph: dict[str, Any],
    raw_node_ids: list[str],
    scope_decision: dict[str, Any],
) -> tuple[list[str], dict[str, Any]]:
    graph = normalize_graph_payload(graph)
    nodes = graph.get("nodes") or {}
    supplied_ids = list(dict.fromkeys(str(value) for value in raw_node_ids if str(value)))
    raw_ids = [node_id for node_id in supplied_ids if node_id in nodes]
    scope = str(scope_decision.get("scope") or "mixed")
    if not nodes:
        raw_ids = supplied_ids
        filtered_ids = supplied_ids if scope == "mixed" else []
    else:
        filtered_ids = filter_gephi_node_ids(graph, raw_ids, scope)
    raw_counts = Counter(
        gephi_node_family(node_id, nodes.get(node_id)) for node_id in raw_ids
    )
    filtered_counts = Counter(
        gephi_node_family(node_id, nodes.get(node_id)) for node_id in filtered_ids
    )
    return filtered_ids, {
        **scope_decision,
        "applied": scope != "mixed",
        "raw_selected_node_count": len(raw_ids),
        "filtered_selected_node_count": len(filtered_ids),
        "excluded_node_count": len(raw_ids) - len(filtered_ids),
        "raw_node_type_counts": dict(sorted(raw_counts.items())),
        "filtered_node_type_counts": dict(sorted(filtered_counts.items())),
    }


def _graph_from_snapshot(snapshot: dict[str, Any], target: str) -> tuple[dict[str, Any], str]:
    graphs = snapshot.get("graphs") or []
    for record in graphs:
        if record.get("path") == target and isinstance(record.get("graph"), dict):
            return normalize_graph_payload(record["graph"]), str(record.get("path") or target)
    for record in graphs:
        if isinstance(record.get("graph"), dict) and (record["graph"].get("nodes") or record["graph"].get("edges")):
            return normalize_graph_payload(record["graph"]), str(record.get("path") or "")
    return {}, target


def graph_for_gephi_readback(
    after: dict[str, Any],
    target: str,
    workspace_snapshot: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    if workspace_snapshot and (workspace_snapshot.get("nodes") or workspace_snapshot.get("edges")):
        return normalize_graph_payload(workspace_snapshot), "workspace-snapshot.json"
    return _graph_from_snapshot(after, target)


def gephi_graph_profile(graph: dict[str, Any]) -> dict[str, Any]:
    graph = normalize_graph_payload(graph)
    nodes = graph.get("nodes") or {}
    edges = graph.get("edges") or {}
    directed_values: set[bool] = set()
    weights: list[float] = []
    node_attribute_keys: set[str] = set(graph.get("attribute_keys") or [])
    edge_attribute_keys: set[str] = set()
    for node in nodes.values():
        attributes = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
        node_attribute_keys.update(str(key) for key in attributes)
    for edge in edges.values():
        attributes = edge.get("attributes") if isinstance(edge.get("attributes"), dict) else {}
        edge_attribute_keys.update(str(key) for key in attributes)
        raw_directed = edge.get("directed")
        if isinstance(raw_directed, bool):
            directed_values.add(raw_directed)
        elif str(raw_directed).lower() in {"true", "false"}:
            directed_values.add(str(raw_directed).lower() == "true")
        elif str(edge.get("type") or "").lower() in {"directed", "undirected"}:
            directed_values.add(str(edge.get("type") or "").lower() == "directed")
        try:
            if edge.get("weight") not in (None, ""):
                weights.append(float(edge["weight"]))
        except (TypeError, ValueError):
            pass
    edge_mode = (
        "mixed"
        if len(directed_values) > 1
        else "directed"
        if directed_values == {True}
        else "undirected"
        if directed_values == {False}
        else "unknown"
    )
    weight_mode = (
        "weighted"
        if weights and any(abs(value - 1.0) > 1e-9 for value in weights)
        else "unweighted"
        if weights
        else "unknown"
    )
    node_count = len(nodes)
    edge_count = len(edges)
    denominator = (
        node_count * (node_count - 1)
        if edge_mode == "directed"
        else node_count * (node_count - 1) / 2
    )
    return {
        "node_count": node_count,
        "edge_count": edge_count,
        "density": round(edge_count / denominator, 6) if denominator else 0.0,
        "average_degree": round((2 * edge_count) / node_count, 4) if node_count else 0.0,
        "edge_mode": edge_mode,
        "weight_mode": weight_mode,
        "attribute_keys": sorted(node_attribute_keys | edge_attribute_keys),
        "node_attribute_keys": sorted(node_attribute_keys),
        "edge_attribute_keys": sorted(edge_attribute_keys),
        "has_graph": bool(nodes or edges),
    }


CPC_SECTION_LABELS = {
    "A": "Human necessities",
    "B": "Performing operations; transporting",
    "C": "Chemistry; metallurgy",
    "D": "Textiles; paper",
    "E": "Fixed constructions",
    "F": "Mechanical engineering; lighting; heating; weapons; blasting",
    "G": "Physics",
    "H": "Electricity",
    "Y": "Cross-sectional technologies",
}

CPC_SUBCLASS_LABELS = {
    "A61B": "Diagnosis; surgery; identification",
    "A61F": "Implantable filters, prostheses, and orthopaedic devices",
    "A61K": "Preparations for medical, dental, or toiletry purposes",
    "A61P": "Specific therapeutic activity of chemical compounds",
    "C07D": "Heterocyclic compounds",
    "C07K": "Peptides",
    "C12N": "Microorganisms, enzymes, and genetic engineering",
    "C12Q": "Measuring or testing involving enzymes or microorganisms",
    "G01N": "Investigating or analysing materials",
    "G06F": "Electric digital data processing",
    "G06N": "Computing arrangements based on specific computational models",
    "G06Q": "Data processing for administrative or commercial purposes",
    "G06T": "Image data processing or generation",
    "G06V": "Image or video recognition or understanding",
    "G10L": "Speech analysis or synthesis; speech recognition",
    "G16B": "Bioinformatics",
    "G16H": "Healthcare informatics",
    "H01L": "Semiconductor devices",
    "H04B": "Transmission",
    "H04L": "Transmission of digital information",
    "H04N": "Pictorial communication",
    "H04W": "Wireless communication networks",
}

_CPC_TITLE_CACHE: dict[str, dict[str, str]] | None = None


def _load_cpc_group_titles() -> dict[str, dict[str, str]]:
    """Load the tracked CPC labels used by the bundled Gephi datasets."""
    global _CPC_TITLE_CACHE
    if _CPC_TITLE_CACHE is not None:
        return _CPC_TITLE_CACHE
    try:
        payload = json.loads(CPC_GROUP_TITLES.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        payload = {}
    records = payload.get("titles") if isinstance(payload, dict) else {}
    _CPC_TITLE_CACHE = {
        str(code): {
            "title": str((record or {}).get("title") or ""),
            "matched_symbol": str((record or {}).get("matched_symbol") or code),
            "match": str((record or {}).get("match") or "exact"),
        }
        for code, record in (records or {}).items()
        if isinstance(record, dict) and (record or {}).get("title")
    }
    return _CPC_TITLE_CACHE


def cpc_group_name(
    code: str,
    attributes: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Return a verified CPC title, preferring a node-captured exact label."""
    normalized = "".join(str(code or "").strip().upper().split())
    attributes = attributes if isinstance(attributes, dict) else {}
    for key in ("cpc_title", "cpc_name", "classification_title"):
        title = " ".join(str(attributes.get(key) or "").split())
        if title:
            return {
                "title": title,
                "matched_symbol": normalized,
                "match": "captured_exact",
            }
    record = _load_cpc_group_titles().get(normalized)
    if record:
        return dict(record)
    subclass = normalized[:4]
    if subclass in CPC_SUBCLASS_LABELS:
        return {
            "title": CPC_SUBCLASS_LABELS[subclass],
            "matched_symbol": subclass,
            "match": "subclass_fallback",
        }
    section = normalized[:1]
    return {
        "title": CPC_SECTION_LABELS.get(section, "Patent technology"),
        "matched_symbol": section,
        "match": "section_fallback",
    }


def readable_cpc_label(code: str) -> str:
    normalized = "".join(str(code or "").strip().upper().split())
    if not normalized:
        return "Unknown CPC group"
    description = CPC_SUBCLASS_LABELS.get(normalized[:4])
    if description:
        return f"{normalized}: {description}"
    section = CPC_SECTION_LABELS.get(normalized[:1], "Patent technology")
    return f"{normalized}: {section}"


def is_selected_cpc_ranking_request(request: str) -> bool:
    """Recognize requests for a ranked CPC-group list from the active selection."""
    normalized = " ".join(str(request or "").casefold().split())
    ranking = bool(
        re.search(
            r"\b(?:top|first|highest(?:-weight)?|largest|leading|dominant|"
            r"prominent|rank(?:ed|ing)?|most\s+(?:cited|connected|frequent|"
            r"represented|citation-linked|common|prevalent|prominent|"
            r"citation\s+pairs?))\b",
            normalized,
        )
        or re.search(
            r"\b(?:list|return|show|give|provide|display)\b.*"
            r"\b(?:\d{1,3}|one|two|three|four|five|six|seven|eight|nine|ten|"
            r"twenty)\b",
            normalized,
        )
    )
    cpc = bool(
        re.search(
            r"\bcpc(?:\s+(?:groups?|categor(?:y|ies)|classifications?|codes?))?\b",
            normalized,
        )
        or re.search(
            r"\bpatent\s+(?:cpc|classification\s+(?:groups?|categor(?:y|ies)|codes?))\b",
            normalized,
        )
    )
    selected = any(
        marker in normalized
        for marker in (
            "selected",
            "selection",
            "cluster",
            "area",
            "region",
            "brush",
            "brushed",
            "lasso",
            "lassoed",
            "neighborhood",
            "subgraph",
            "current focus",
        )
    )
    return ranking and cpc and selected


def _requested_cpc_ranking_limit(request: str, default_limit: int) -> int:
    normalized = " ".join(str(request or "").casefold().split())
    numeric = re.search(r"\b(?:top|first|leading|the)\s+(\d{1,3})\b", normalized)
    if not numeric:
        numeric = re.search(
            r"\b(\d{1,3})\s+(?:(?:highest|largest|leading|top)\s+)?"
            r"(?:(?:patent\s+)?cpc|patent\s+classification)",
            normalized,
        )
    if numeric:
        return max(1, min(int(numeric.group(1)), 100))
    number_words = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
        "twenty": 20,
    }
    word = re.search(
        r"\b(?:top|first|leading)?\s*"
        r"(one|two|three|four|five|six|seven|eight|nine|ten|twenty)\b",
        normalized,
    )
    return number_words.get(word.group(1), default_limit) if word else default_limit


def selected_cpc_group_ranking(
    graph: dict[str, Any],
    selected_node_ids: list[str] | tuple[str, ...] | set[str],
    request: str = "",
    *,
    default_limit: int = 10,
) -> dict[str, Any]:
    """Rank CPC groups inside a selection using captured node attributes."""
    graph = normalize_graph_payload(graph)
    nodes = graph.get("nodes") or {}
    edges = graph.get("edges") or {}
    selected_set = {str(value) for value in selected_node_ids if str(value)}
    normalized_request = " ".join(str(request or "").casefold().split())
    limit = _requested_cpc_ranking_limit(request, default_limit)
    rank_by = (
        "patent_count"
        if any(
            marker in normalized_request
            for marker in ("by patent count", "number of patents", "most patents")
        )
        else "raw_link_count"
    )

    def numeric(attributes: dict[str, Any], key: str) -> float:
        try:
            return float(attributes.get(key) or 0.0)
        except (TypeError, ValueError):
            return 0.0

    selected_cross_citations: dict[str, float] = {}
    selected_cross_edges = 0
    for edge in edges.values():
        if not isinstance(edge, dict):
            continue
        source = str(edge.get("source") or "")
        target = str(edge.get("target") or "")
        if source not in selected_set or target not in selected_set:
            continue
        source_node = nodes.get(source) if isinstance(nodes.get(source), dict) else {}
        target_node = nodes.get(target) if isinstance(nodes.get(target), dict) else {}
        source_family = gephi_node_family(source, source_node)
        target_family = gephi_node_family(target, target_node)
        if {source_family, target_family} != {"paper", "patent"}:
            continue
        patent_node_id = source if source_family == "patent" else target
        edge_attributes = edge.get("attributes")
        edge_attributes = edge_attributes if isinstance(edge_attributes, dict) else {}
        raw_count = numeric(edge_attributes, "raw_link_count")
        if not raw_count:
            raw_count = numeric(edge, "raw_link_count")
        if not raw_count:
            raw_count = numeric(edge_attributes, "fractional_weight")
        if not raw_count:
            raw_count = numeric(edge, "weight") or 1.0
        selected_cross_citations[patent_node_id] = (
            selected_cross_citations.get(patent_node_id, 0.0) + raw_count
        )
        selected_cross_edges += 1
    use_selected_cross_edges = selected_cross_edges > 0

    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw_node_id in selected_set:
        node_id = str(raw_node_id)
        node = nodes.get(node_id)
        if not isinstance(node, dict) or gephi_node_family(node_id, node) != "patent":
            continue
        attributes = node.get("attributes")
        attributes = attributes if isinstance(attributes, dict) else {}
        node_type = str(attributes.get("node_type") or node.get("node_type") or "").casefold()
        if node_type and node_type not in PATENT_NODE_TYPES and not node_type.startswith("cpc_"):
            continue
        code = "".join(
            str(
                attributes.get("cpc_group")
                or attributes.get("classification")
                or node.get("label")
                or node_id.split(":", 1)[-1]
            ).upper().split()
        )
        if not code or code in seen:
            continue
        seen.add(code)
        name = cpc_group_name(code, attributes)
        node_raw_citation_pairs = int(numeric(attributes, "raw_link_count"))
        records.append(
            {
                "node_id": node_id,
                "cpc_group": code,
                "name": name["title"],
                "name_match": name["match"],
                "name_symbol": name["matched_symbol"],
                "patent_count": int(numeric(attributes, "patent_count")),
                "raw_citation_pairs": int(
                    selected_cross_citations.get(node_id, 0.0)
                    if use_selected_cross_edges
                    else node_raw_citation_pairs
                ),
                "node_total_raw_citation_pairs": node_raw_citation_pairs,
                "fractional_weight": round(numeric(attributes, "fractional_weight"), 4),
            }
        )
    secondary = "raw_citation_pairs" if rank_by == "patent_count" else "patent_count"
    records.sort(
        key=lambda item: (
            -float(item[rank_by if rank_by != "raw_link_count" else "raw_citation_pairs"]),
            -float(item[secondary]),
            str(item["cpc_group"]),
        )
    )
    items = records[:limit]
    return {
        "scope": "selected_patent_cpc_groups",
        "ranking_metric": rank_by,
        "ranking_label": (
            "patent count" if rank_by == "patent_count" else "raw citation pairs"
        ),
        "ranking_basis": (
            "selected_cluster_cross_edges"
            if rank_by == "raw_link_count" and use_selected_cross_edges
            else "captured_node_attribute"
        ),
        "requested_limit": limit,
        "available_group_count": len(records),
        "returned_group_count": len(items),
        "items": items,
        "boundary": (
            "Only CPC-group nodes captured in the latest selected area are ranked; "
            "paper/science nodes are used only to delimit internal cross-type citation "
            "edges and are excluded from the returned list."
        ),
    }


def science_technology_profile(
    graph: dict[str, Any],
    node_scope: list[str] | set[str] | None = None,
    *,
    top_n: int = 8,
) -> dict[str, Any]:
    """Summarize a science-topic to exact-CPC-group graph using edge weights."""

    graph = normalize_graph_payload(graph)
    nodes = graph.get("nodes") or {}
    edges = graph.get("edges") or {}
    scope = {str(value) for value in node_scope or []}
    scoped = bool(scope)

    def node_type(node: dict[str, Any]) -> str:
        attributes = node.get("attributes")
        attributes = attributes if isinstance(attributes, dict) else {}
        return str(attributes.get("node_type") or "").casefold()

    def classification(node: dict[str, Any]) -> str:
        attributes = node.get("attributes")
        attributes = attributes if isinstance(attributes, dict) else {}
        return str(
            attributes.get("classification")
            or node.get("label")
            or node.get("id")
            or ""
        )

    science_nodes = {
        node_id: node
        for node_id, node in nodes.items()
        if node_type(node) in {"science_topic", "science_field"}
    }
    technology_nodes = {
        node_id: node
        for node_id, node in nodes.items()
        if node_type(node) in {"cpc_group", "cpc_subclass"}
    }
    if not science_nodes or not technology_nodes:
        return {
            "status": "not_applicable",
            "graph_role": "unknown",
            "boundary": (
                "No science_topic and cpc_group node types were found in "
                "the captured graph."
            ),
        }

    field_weights: dict[str, float] = {}
    technology_weights: dict[str, float] = {}
    connections: list[dict[str, Any]] = []
    for edge in edges.values():
        source = str(edge.get("source") or "")
        target = str(edge.get("target") or "")
        if scoped and (source not in scope or target not in scope):
            continue
        if source in technology_nodes and target in science_nodes:
            source, target = target, source
        if source not in science_nodes or target not in technology_nodes:
            continue
        edge_attributes = edge.get("attributes")
        edge_attributes = (
            edge_attributes if isinstance(edge_attributes, dict) else {}
        )
        try:
            weight = float(
                edge_attributes.get("fractional_weight")
                or edge.get("weight")
                or 1.0
            )
        except (TypeError, ValueError):
            weight = 1.0
        if weight <= 0:
            continue
        field = classification(science_nodes[source])
        technology_code = classification(technology_nodes[target]).upper()
        field_weights[field] = field_weights.get(field, 0.0) + weight
        technology_weights[technology_code] = (
            technology_weights.get(technology_code, 0.0) + weight
        )
        connections.append(
            {
                "science_topic": field,
                "cpc_group": technology_code,
                "technology": readable_cpc_label(technology_code),
                "weight": round(weight, 6),
            }
        )
    total_weight = sum(field_weights.values())
    if total_weight <= 0:
        return {
            "status": "insufficient",
            "graph_role": "science_topic_to_cpc_group",
            "scope": "selected_nodes" if scoped else "whole_graph",
            "boundary": (
                "The required node types were present, but no positive "
                "science-to-technology edge weights were available in scope."
            ),
        }

    def ranked_distribution(
        weights: dict[str, float],
        *,
        technology: bool = False,
    ) -> list[dict[str, Any]]:
        result = []
        for name, weight in sorted(
            weights.items(),
            key=lambda item: (-item[1], item[0]),
        )[:top_n]:
            result.append(
                {
                    "key": name,
                    "label": readable_cpc_label(name) if technology else name,
                    "weight": round(weight, 6),
                    "share": round(weight / total_weight, 6),
                }
            )
        return result

    top_connections = sorted(
        connections,
        key=lambda item: (-float(item["weight"]), item["science_topic"], item["cpc_group"]),
    )[:top_n]
    for connection in top_connections:
        connection["share"] = round(float(connection["weight"]) / total_weight, 6)
    claims = [
        (
            f"{connection['science_topic']} is most strongly linked to "
            f"{connection['technology']} within the captured scope "
            f"({connection['share']:.1%} of fractional edge weight)."
        )
        for connection in top_connections[:3]
    ]
    return {
        "status": "ready",
        "graph_role": "science_topic_to_cpc_group",
        "scope": "selected_nodes" if scoped else "whole_graph",
        "total_fractional_weight": round(total_weight, 6),
        "science_topic_count": len(field_weights),
        "technology_group_count": len(technology_weights),
        "science_topic_shares": {
            key: round(value / total_weight, 6)
            for key, value in sorted(field_weights.items())
        },
        "technology_area_shares": {
            key: round(value / total_weight, 6)
            for key, value in sorted(technology_weights.items())
        },
        "technology_labels": {
            key: readable_cpc_label(key)
            for key in sorted(technology_weights)
        },
        "science_topics": ranked_distribution(field_weights),
        "technology_areas": ranked_distribution(
            technology_weights,
            technology=True,
        ),
        "top_connections": top_connections,
        "claims": claims,
        "boundary": (
            "Shares describe fractional paper-to-patent citation edge weight "
            "in the captured graph. They do not establish causal technology "
            "impact or research quality."
        ),
    }


def multiplex_citation_profile(
    graph: dict[str, Any],
    *,
    top_n: int = 6,
) -> dict[str, Any]:
    graph = normalize_graph_payload(graph)
    nodes = graph.get("nodes") or {}
    edges = graph.get("edges") or {}

    def type_of(node_id: str) -> str:
        node = nodes.get(node_id) or {}
        attributes = node.get("attributes")
        attributes = attributes if isinstance(attributes, dict) else {}
        value = str(attributes.get("node_type") or "").casefold()
        if value in {"paper", "science_topic", "science_field"}:
            return "paper"
        if value in {"patent", "cpc_group", "cpc_subclass"}:
            return "patent"
        prefix = node_id.split(":", 1)[0].casefold()
        if prefix in {"paper", "science"}:
            return "paper"
        if prefix in {"patent", "technology"}:
            return "patent"
        return "unknown"

    def label_of(node_id: str) -> str:
        node = nodes.get(node_id) or {}
        label = str(node.get("label") or node_id)
        attributes = node.get("attributes")
        attributes = attributes if isinstance(attributes, dict) else {}
        if str(attributes.get("node_type") or "") in {"cpc_group", "cpc_subclass"}:
            return readable_cpc_label(
                str(attributes.get("classification") or label)
            )
        return label

    node_counts = Counter(type_of(str(node_id)) for node_id in nodes)
    relations: dict[str, dict[str, Any]] = {
        key: {"edge_count": 0, "total_weight": 0.0, "links": []}
        for key in ("paper_paper", "patent_paper", "patent_patent")
    }
    for edge in edges.values():
        source = str(edge.get("source") or "")
        target = str(edge.get("target") or "")
        source_type = type_of(source)
        target_type = type_of(target)
        attributes = edge.get("attributes")
        attributes = attributes if isinstance(attributes, dict) else {}
        relation = str(
            attributes.get("citation_relation")
            or attributes.get("edge_type")
            or ""
        )
        if relation not in relations:
            relation = (
                "paper_paper"
                if source_type == target_type == "paper"
                else "patent_patent"
                if source_type == target_type == "patent"
                else "patent_paper"
                if {source_type, target_type} == {"paper", "patent"}
                else ""
            )
        if not relation:
            continue
        try:
            weight = float(
                attributes.get("fractional_weight")
                or edge.get("weight")
                or 1.0
            )
        except (TypeError, ValueError):
            weight = 1.0
        item = relations[relation]
        item["edge_count"] += 1
        item["total_weight"] += max(0.0, weight)
        item["links"].append(
            {
                "source": source,
                "source_label": label_of(source),
                "target": target,
                "target_label": label_of(target),
                "weight": round(weight, 6),
            }
        )

    possible = {
        "paper_paper": node_counts["paper"] * max(node_counts["paper"] - 1, 0),
        "patent_paper": node_counts["paper"] * node_counts["patent"],
        "patent_patent": node_counts["patent"] * max(node_counts["patent"] - 1, 0),
    }
    for relation, item in relations.items():
        item["total_weight"] = round(float(item["total_weight"]), 6)
        item["density"] = round(
            int(item["edge_count"]) / possible[relation], 8
        ) if possible[relation] else 0.0
        item["top_links"] = sorted(
            item.pop("links"),
            key=lambda link: (
                -float(link["weight"]),
                link["source_label"],
                link["target_label"],
            ),
        )[:top_n]
    available = [
        relation
        for relation, item in relations.items()
        if int(item["edge_count"]) > 0
    ]
    claims = []
    relation_labels = {
        "paper_paper": "paper-to-paper",
        "patent_paper": "patent-to-paper",
        "patent_patent": "patent-to-patent",
    }
    for relation in available:
        item = relations[relation]
        claims.append(
            f"Captured {item['edge_count']} {relation_labels[relation]} "
            f"citation edge(s), with relation-specific density "
            f"{item['density']:.6f}."
        )
    return {
        "status": "ready" if available else "not_applicable",
        "node_counts": {
            "paper": node_counts["paper"],
            "patent": node_counts["patent"],
        },
        "available_relations": available,
        "relations": relations,
        "same_type_edge_count": (
            relations["paper_paper"]["edge_count"]
            + relations["patent_patent"]["edge_count"]
        ),
        "claims": claims,
        "boundary": (
            "Relation densities are normalized by possible directed pairs "
            "within each node partition. Citation counts are descriptive and "
            "do not establish research quality or causal impact."
        ),
    }


def infer_gephi_semantic_profile(
    label: str,
    graph_profile: dict[str, Any],
) -> dict[str, Any]:
    keys = [str(value) for value in graph_profile.get("attribute_keys") or []]
    normalized_keys = {key.casefold(): key for key in keys}

    def matching(markers: set[str]) -> list[str]:
        return sorted(
            original
            for normalized, original in normalized_keys.items()
            if any(marker in normalized for marker in markers)
        )

    lower_label = label.casefold()
    network_kinds = {
        "collaboration": {"collaboration", "coauthor", "co-author", "publication", "researcher"},
        "citation": {"citation", "reference", "paper"},
        "communication": {"email", "message", "communication"},
        "social": {"friend", "social", "follower"},
        "organizational": {"university", "department", "organization", "institution"},
    }
    network_kind = "unknown"
    for candidate, markers in network_kinds.items():
        if any(marker in lower_label for marker in markers):
            network_kind = candidate
            break
    roles = {
        "community": matching({"community", "cluster", "modularity", "group", "topic"}),
        "identity": matching({"id", "name", "label", "author", "title"}),
        "time": matching({"year", "date", "time", "timestamp", "period"}),
        "weight": matching({"weight", "count", "strength", "frequency"}),
        "organization": matching({"university", "department", "institution", "organization", "affiliation"}),
        "category": matching({"type", "category", "class", "discipline", "field"}),
    }
    schema_basis = json.dumps(
        {
            "edge_mode": graph_profile.get("edge_mode"),
            "weight_mode": graph_profile.get("weight_mode"),
            "attributes": sorted(normalized_keys),
            "roles": roles,
        },
        sort_keys=True,
    )
    return {
        "network_kind": network_kind,
        "attribute_roles": roles,
        "schema_fingerprint": hashlib.sha1(schema_basis.encode("utf-8")).hexdigest()[:12],
        "temporal": bool(roles["time"]),
        "community_available": bool(roles["community"]),
        "weight_attribute_available": bool(roles["weight"]),
    }


def _session_graph(session: dict[str, Any]) -> dict[str, Any]:
    workspace_snapshot = session.get("workspace_snapshot")
    if isinstance(workspace_snapshot, dict) and (
        workspace_snapshot.get("nodes") or workspace_snapshot.get("edges")
    ):
        return normalize_graph_payload(workspace_snapshot)
    graph, _ = graph_for_gephi_readback(
        session.get("after") if isinstance(session.get("after"), dict) else {},
        str(session.get("target") or ""),
    )
    return graph


def build_gephi_dataset_descriptor(
    target: str | Path,
    graph: dict[str, Any] | None = None,
    *,
    label: str = "",
) -> dict[str, Any]:
    target_path = absolute_path(Path(target))
    path_identity = str(target_path).casefold()
    dataset_id = f"GD-{hashlib.sha1(path_identity.encode('utf-8')).hexdigest()[:12]}"
    revision = ""
    if target_path.exists() and target_path.is_file():
        try:
            revision = file_hash(target_path)
        except OSError:
            revision = ""
    case_metadata = gephi_case_metadata_for_path(target_path)
    clean_label = " ".join(
        (
            (
                f"{case_metadata.get('dataset_label')} "
                f"{case_metadata.get('variant')}"
                if case_metadata
                else label
            )
            or target_path.stem
            or "Gephi dataset"
        ).split()
    )
    profile = gephi_graph_profile(graph or {})
    semantic_profile = infer_gephi_semantic_profile(clean_label, profile)
    if case_metadata.get("graph_role") in {
        "science_topic_to_cpc_group",
        "science_field_to_cpc_subclass",
    }:
        semantic_profile = {
            **semantic_profile,
            "network_kind": "science_technology",
            "graph_role": case_metadata["graph_role"],
        }
    domain_profile = science_technology_profile(graph or {})
    citation_profile = multiplex_citation_profile(graph or {})
    return {
        "dataset_id": dataset_id,
        "label": clean_label,
        "path": str(target_path),
        "artifact_revision": revision,
        "case": case_metadata,
        "profile": {
            **profile,
            "semantic_profile": semantic_profile,
            "domain_profile": domain_profile,
            "citation_profile": citation_profile,
        },
    }


def _event_payload(event: dict[str, Any]) -> dict[str, Any]:
    payload = event.get("payload")
    return payload if isinstance(payload, dict) else event


def _session_bridge_events(session: dict[str, Any]) -> list[dict[str, Any]]:
    bridge = session.get("bridge_events")
    if isinstance(bridge, dict) and isinstance(bridge.get("events"), list):
        return [event for event in bridge["events"] if isinstance(event, dict)]
    return []


def _verified_live_appearance_configuration(
    session: dict[str, Any],
) -> dict[str, Any]:
    """Return the latest command-applied color plan only when its result was verified."""
    edits = session.get("appearance_edits") or []
    for edit in reversed(edits):
        if not isinstance(edit, dict):
            continue
        plan = edit.get("plan") or {}
        if not isinstance(plan, dict) or plan.get("action") not in {"apply", "undo"}:
            continue
        if (edit.get("verification") or {}).get("status") != "verified":
            return {}
        if plan.get("action") == "undo":
            return {}
        node = plan.get("node") if isinstance(plan.get("node"), dict) else None
        edge = plan.get("edge") if isinstance(plan.get("edge"), dict) else None
        if not node and not edge:
            return {}
        return {
            "source": "verified_live_edit",
            "edit_id": str(edit.get("edit_id") or ""),
            "plan_id": str(plan.get("plan_id") or edit.get("edit_id") or ""),
            "request": str(edit.get("request") or ""),
            "node": node,
            "edge": edge,
        }
    return {}


def _observed_gephi_layout_execution(
    session: dict[str, Any], algorithm: str,
) -> dict[str, Any]:
    """Recover a UI Run with position evidence; its iteration count is unknown.

    Replay uses a bounded budget, never an invented historical iteration count.
    Selecting an algorithm or dragging nodes alone does not constitute a run.
    """
    if not algorithm:
        return {}
    expected = _normalized_layout_identifier(algorithm)
    started: dict[str, Any] = {}
    running = False
    movement_samples = 0
    for event in _session_bridge_events(session):
        payload = _event_payload(event)
        kind = str(event.get("type") or "")
        event_algorithm = _normalized_layout_identifier(payload.get("layout"))
        if kind == "layout_run":
            if payload.get("running") is True:
                started = event if event_algorithm == expected else {}
                movement_samples = 0
                running = bool(started)
            elif payload.get("running") is False:
                running = False
        elif kind == "layout_selected" and event_algorithm != expected:
            started, running, movement_samples = {}, False, 0
        elif kind == "layout_position_changed" and running and event_algorithm == expected:
            try:
                moved = int(payload.get("changed_nodes") or 0)
            except (TypeError, ValueError):
                moved = 0
            movement_samples += int(moved > 0)
    if not started or not movement_samples:
        return {}
    return {
        "iterations": GEPHI_OBSERVED_LAYOUT_REPLAY_ITERATIONS,
        "timeout_seconds": 90,
        "source": "observed_layout_run",
        "source_event_time": str(started.get("time") or ""),
        "movement_samples": movement_samples,
        "replay_policy": "bounded_reexecution; original UI iteration count was not captured",
    }


def _upgrade_gephi_layout_history(record: dict[str, Any], session: dict[str, Any]) -> dict[str, Any]:
    """Enrich legacy cached context in memory without rewriting saved evidence."""
    context = record.get("history_context") or {}
    configuration = context.get("configuration_context") or {}
    layout = configuration.get("layout") or {}
    if layout.get("execution") or not layout.get("algorithm"):
        return record
    execution = _observed_gephi_layout_execution(session, str(layout["algorithm"]))
    if not execution:
        return record
    return {**record, "history_context": {**context, "configuration_context": {
        **configuration, "layout": {**layout, "execution": execution},
    }}}


def build_gephi_history_context(session: dict[str, Any]) -> dict[str, Any]:
    workspace = session.get("workspace_snapshot")
    workspace = workspace if isinstance(workspace, dict) else {}
    bridge_events = _session_bridge_events(session)
    canonical_events = session.get("canonical_events")
    canonical_events = canonical_events if isinstance(canonical_events, list) else []

    layout_events = [
        event
        for event in bridge_events
        if str(event.get("type") or "").startswith("layout")
    ]
    latest_layout = _event_payload(layout_events[-1]) if layout_events else {}
    layout_name = str(
        workspace.get("active_layout")
        or latest_layout.get("layout")
        or ""
    )
    layout_properties = workspace.get("layout_configuration")
    if not isinstance(layout_properties, dict) or not layout_properties:
        layout_properties = latest_layout.get("layout_properties")
    layout_properties = layout_properties if isinstance(layout_properties, dict) else {}
    verified_layout_execution: dict[str, Any] = {}
    for edit in reversed(session.get("layout_edits") or []):
        if not isinstance(edit, dict):
            continue
        plan = edit.get("plan") or {}
        verification = edit.get("verification") or {}
        if verification.get("status") != "verified" or not isinstance(plan, dict):
            continue
        try:
            iterations = int(plan.get("iterations") or 0)
            timeout_seconds = int(plan.get("timeout_seconds") or 90)
        except (TypeError, ValueError):
            continue
        if iterations > 0:
            verified_layout_execution = {
                "iterations": iterations,
                "timeout_seconds": max(1, min(timeout_seconds, 120)),
                "source_edit_id": str(edit.get("edit_id") or ""),
            }
            break

    if not verified_layout_execution:
        verified_layout_execution = _observed_gephi_layout_execution(session, layout_name)

    filter_configuration = workspace.get("active_filter")
    if not isinstance(filter_configuration, dict):
        filter_events = [
            event
            for event in bridge_events
            if str(event.get("type") or "") == "filter_changed"
        ]
        filter_configuration = _event_payload(filter_events[-1]) if filter_events else {}

    visualization_configuration = workspace.get("visualization_configuration")
    visualization_configuration = (
        visualization_configuration
        if isinstance(visualization_configuration, dict)
        else {}
    )
    appearance_configuration = workspace.get("appearance_configuration")
    appearance_configuration = (
        appearance_configuration
        if isinstance(appearance_configuration, dict)
        else {}
    )
    appearance_functions = [
        function
        for group in ("node_functions", "edge_functions")
        for function in appearance_configuration.get(group) or []
        if isinstance(function, dict)
    ]
    replayable_appearance_functions = [
        function
        for function in appearance_functions
        if function.get("applied") is not False
    ]
    verified_live_appearance = _verified_live_appearance_configuration(session)
    verified_live_descriptor_count = sum(
        1
        for key in ("node", "edge")
        if isinstance(verified_live_appearance.get(key), dict)
    )
    if verified_live_appearance:
        appearance_configuration = {
            **appearance_configuration,
            "verified_live_edit": verified_live_appearance,
        }
    appearance_events = [
        event
        for event in bridge_events
        if str(event.get("type") or "").startswith("appearance")
    ]
    observations = [
        observation
        for observation in session.get("semantic_observations", []) or []
        if isinstance(observation, dict)
    ]
    episodes = [
        episode
        for episode in session.get("interaction_episodes", []) or []
        if isinstance(episode, dict)
    ]
    procedure_steps = []
    for episode in episodes:
        actions = [str(action) for action in episode.get("actions") or []]
        if not actions:
            continue
        procedure_steps.append(
            {
                "episode_id": str(episode.get("episode_id") or ""),
                "activity_type": str(episode.get("activity_type") or "graph_activity"),
                "actions": actions,
                "observed_sequence": str(episode.get("observed_sequence") or ""),
                "activity_description": str(episode.get("activity_description") or ""),
            }
        )
    insight_observations = [
        observation
        for observation in observations
        if observation.get("observation_type")
        in {"selection", "workspace_snapshot", "artifact_snapshot", "graph_state"}
        or observation.get("metrics")
    ]
    dataset_bound_node_ids = list(
        dict.fromkeys(
            str(node_id)
            for observation in observations
            for node_id in observation.get("node_ids") or []
        )
    )
    configuration_event_ids = [
        str(event.get("event_id") or "")
        for event in canonical_events
        if str(event.get("action") or "").startswith(("layout", "appearance", "filter"))
    ]
    graph_metrics = advanced_graph_metrics(_session_graph(session))
    domain_profile = science_technology_profile(_session_graph(session))
    citation_profile = multiplex_citation_profile(_session_graph(session))
    bridge_statistics = [
        (event.get("result") or {}).get("metrics") or {}
        for event in bridge_events
        if event.get("type") == "command_completed"
        and event.get("command_type") == "run_statistics"
    ]
    subset_profiles = [
        profile
        for sequence, observation in enumerate(observations, start=1)
        if observation.get("observation_type") == "selection"
        if (profile := build_structural_subset_profile(observation, sequence))
    ]
    return {
        "configuration_context": {
            "layout": {
                "algorithm": layout_name,
                "properties": layout_properties,
                "execution": verified_layout_execution,
            },
            "filter": filter_configuration,
            "visualization": visualization_configuration,
            "appearance": appearance_configuration,
            "appearance_replayability": {
                "captured_function_count": len(appearance_functions),
                "replayable_function_count": (
                    verified_live_descriptor_count
                    or len(replayable_appearance_functions)
                ),
                "rejected_function_count": (
                    len(appearance_functions)
                    - len(replayable_appearance_functions)
                ),
                "verified_live_descriptor_count": verified_live_descriptor_count,
                "policy": (
                    "Prefer command-applied color rules verified against resulting "
                    "node and edge state; otherwise replay only native functions "
                    "matched to captured element state."
                ),
            },
            "appearance_change_count": len(appearance_events),
            "evidence_event_ids": [value for value in configuration_event_ids if value],
            "capture_fidelity": {
                "layout": "full_parameters" if layout_properties else "algorithm_only" if layout_name else "not_captured",
                "filter": "query_and_properties" if filter_configuration else "not_captured",
                "visualization": "rendering_configuration" if visualization_configuration else "change_detection_only",
                "attribute_mapping": (
                    "verified_command_applied_mapping"
                    if verified_live_appearance
                    else
                    "applied_mapping_with_transformer_parameters"
                    if replayable_appearance_functions
                    else "captured_but_not_proven_applied"
                    if appearance_functions
                    else "not_captured"
                ),
            },
        },
        "exploration_context": {
            "procedure_steps": procedure_steps,
            "execution_state": session.get("procedure_state") or {},
            "episode_ids": [
                str(episode.get("episode_id") or "")
                for episode in episodes
                if episode.get("episode_id")
            ],
            "observation_ids": [
                str(observation.get("observation_id") or "")
                for observation in observations
                if observation.get("observation_type") in {"layout", "filter", "selection"}
            ],
        },
        "insight_context": {
            "claims": [
                {
                    "observation_id": str(observation.get("observation_id") or ""),
                    "observed_fact": str(observation.get("observed_fact") or ""),
                    "interpretation": str(
                        observation.get("structural_interpretation")
                        or observation.get("claim")
                        or ""
                    ),
                    "metrics": observation.get("metrics") or {},
                    "artifact_refs": observation.get("artifact_refs") or [],
                    "confidence": observation.get("confidence"),
                }
                for observation in insight_observations
            ],
            "observation_ids": [
                str(observation.get("observation_id") or "")
                for observation in insight_observations
                if observation.get("observation_id")
            ],
            "graph_metrics": graph_metrics,
            "domain_profile": domain_profile,
            "citation_profile": citation_profile,
            "selected_subset_profiles": subset_profiles,
            "latest_selected_subset_profile": (
                subset_profiles[-1] if subset_profiles else {}
            ),
            "gephi_statistics": bridge_statistics[-1] if bridge_statistics else {},
            "metric_boundary": (
                "Structural metrics are computed from the captured graph; domain meaning "
                "requires user interpretation."
            ),
        },
        "dataset_bound_context": {
            "node_ids": dataset_bound_node_ids,
            "coordinates_transferable": False,
            "selection_transferable": False,
        },
    }


def _history_record(session: dict[str, Any]) -> dict[str, Any]:
    dataset = session.get("dataset")
    if not isinstance(dataset, dict) or not dataset.get("dataset_id"):
        dataset = build_gephi_dataset_descriptor(
            str(session.get("target") or "unknown-gephi-dataset"),
            _session_graph(session),
            label=str(session.get("dataset_label") or ""),
        )
    context = session.get("history_context")
    if not isinstance(context, dict):
        context = build_gephi_history_context(session)
    session_id = str(session.get("session_id") or "")
    if not session_id:
        basis = f"{session.get('created_at', '')}|{session.get('target', '')}"
        session_id = f"gephi-legacy-{hashlib.sha1(basis.encode('utf-8')).hexdigest()[:10]}"
    return _upgrade_gephi_layout_history({
        "session_id": session_id,
        "created_at": str(session.get("created_at") or ""),
        "session_path": str(
            Path(str(session.get("session_dir") or GEPHI_INTERACTIONS_DIR))
            / "session.json"
        ),
        "target": str(session.get("target") or ""),
        "note": str(session.get("note") or ""),
        "mode": str(session.get("mode") or ""),
        "dataset": dataset,
        "history_context": context,
        "capture_validation_status": str(
            (session.get("capture_validation") or {}).get("status") or ""
        ),
    }, session)


def domain_profile_from_history_record(record: dict[str, Any]) -> dict[str, Any]:
    context_profile = (
        (record.get("history_context") or {}).get("insight_context") or {}
    ).get("domain_profile")
    if isinstance(context_profile, dict) and context_profile:
        return context_profile
    dataset_profile = (
        (record.get("dataset") or {}).get("profile") or {}
    ).get("domain_profile")
    if isinstance(dataset_profile, dict) and dataset_profile:
        return dataset_profile
    target = Path(
        str(record.get("target") or (record.get("dataset") or {}).get("path") or "")
    ).expanduser()
    metadata = gephi_case_metadata_for_path(target)
    if metadata.get("variant") != "overview" or not target.exists():
        return {}
    try:
        return science_technology_profile(parse_gexf(target))
    except (OSError, ET.ParseError):
        return {}


def citation_profile_from_history_record(record: dict[str, Any]) -> dict[str, Any]:
    context_profile = (
        (record.get("history_context") or {}).get("insight_context") or {}
    ).get("citation_profile")
    if isinstance(context_profile, dict) and context_profile:
        return context_profile
    dataset_profile = (
        (record.get("dataset") or {}).get("profile") or {}
    ).get("citation_profile")
    if isinstance(dataset_profile, dict) and dataset_profile:
        return dataset_profile
    target = Path(
        str(record.get("target") or (record.get("dataset") or {}).get("path") or "")
    ).expanduser()
    if target.suffix.lower() != ".gexf" or not target.exists():
        return {}
    try:
        return multiplex_citation_profile(parse_gexf(target))
    except (OSError, ET.ParseError):
        return {}


def read_gephi_history(path: Path = GEPHI_HISTORY) -> dict[str, Any]:
    history = read_json_object(path)
    sessions = history.get("sessions")
    if not isinstance(sessions, list):
        sessions = []
    return {
        "schema_version": 1,
        "updated_at": str(history.get("updated_at") or ""),
        "sessions": [record for record in sessions if isinstance(record, dict)],
    }


def register_gephi_session(
    session: dict[str, Any],
    path: Path = GEPHI_HISTORY,
) -> dict[str, Any]:
    history = read_gephi_history(path)
    record = _history_record(session)
    sessions = [
        item
        for item in history["sessions"]
        if str(item.get("session_id") or "") != record["session_id"]
    ]
    sessions.append(record)
    sessions.sort(key=lambda item: str(item.get("created_at") or ""))
    history.update({"updated_at": now(), "sessions": sessions[-100:]})
    write_json(path, history)
    return history


def read_gephi_history_sessions(path: Path = GEPHI_HISTORY) -> list[dict[str, Any]]:
    records = list(read_gephi_history(path).get("sessions") or [])
    if not records and GEPHI_SESSIONS_DIR.exists():
        for session_path in sorted(GEPHI_SESSIONS_DIR.glob("*/session.json")):
            session = read_json_object(session_path)
            if session:
                records.append(_history_record(session))
    current = read_json_object(GEPHI_SESSION)
    if current and current.get("capture_status") != "live":
        current_record = _history_record(current)
        if not any(
            str(record.get("session_id") or "") == current_record["session_id"]
            for record in records
        ):
            records.append(current_record)
    for index, record in enumerate(records):
        layout = ((record.get("history_context") or {}).get("configuration_context") or {}).get("layout") or {}
        if layout.get("algorithm") and not layout.get("execution") and record.get("session_path"):
            session = read_json_object(Path(str(record["session_path"])))
            if session.get("session_id") == record.get("session_id"):
                records[index] = _upgrade_gephi_layout_history(record, session)
    records.sort(key=lambda item: str(item.get("created_at") or ""))
    return records


def classify_gephi_followup_intent(
    request: str,
    *,
    use_llm: bool = False,
) -> dict[str, Any]:
    lower = " ".join(request.lower().split())
    node_type_filter = infer_gephi_node_type_scope(request)
    configuration_markers = {
        "same layout",
        "same visualization",
        "same visualisation",
        "same visual encoding",
        "same configuration",
        "same settings",
        "same modifications",
        "same changes",
        "apply the same modifications",
        "apply the same changes",
        "reuse layout",
        "reuse the layout",
        "apply the layout",
        "颜色设置",
        "视觉编码",
        "相同布局",
        "同样布局",
        "相同设置",
        "同样设置",
        "复用布局",
    }
    method_markers = {
        "same method",
        "same exploration method",
        "same exploration procedure",
        "same approach",
        "same workflow",
        "same analysis",
        "repeat the analysis",
        "reuse the method",
        "reuse exploration",
        "reuse the exploration",
        "analyze it like",
        "analyse it like",
        "相同方法",
        "同样方法",
        "同样方式",
        "相同方式",
        "沿用分析",
        "按照之前",
        "像之前一样",
    }
    broad_reuse_markers = {
        "same way",
        "analyze it like",
        "analyse it like",
        "同样方式",
        "相同方式",
        "像之前一样",
    }
    comparison_markers = {
        "compare",
        "in common",
        "common features",
        "shared features",
        "similarities",
        "comparison",
        "contrast",
        "difference between",
        "different from",
        "versus",
        " vs ",
        "比较",
        "对比",
        "差异",
        "不同",
        "analogous",
        "structurally similar",
        "similar structure",
        "counterpart",
        "类似结构",
        "结构相似",
        "对应子图",
    }
    configuration = any(marker in lower or marker in request for marker in configuration_markers)
    method = any(marker in lower or marker in request for marker in method_markers)
    configuration = configuration or bool(
        re.search(
            r"\b(?:reuse|apply|repeat|use|copy)\b.*\b(?:layout|settings?|configuration|appearance|palette|visual encoding|colou?rs?)\b",
            lower,
        )
    )
    method = method or bool(
        re.search(
            r"\b(?:reuse|repeat|apply|use)\b.*\b(?:analysis|method|procedure|workflow|approach)\b",
            lower,
        )
    )
    broad_reuse = any(
        marker in lower or marker in request for marker in broad_reuse_markers
    )
    broad_reuse = broad_reuse or bool(
        re.search(
            r"\b(?:apply|do|repeat|run)\s+(?:the\s+)?same\b.{0,48}\b"
            r"(?:analysis|analyses|analy[sz]e|alayzes?|setup|workflow|approach|method)\b",
            lower,
        )
    )
    if broad_reuse:
        configuration = True
        method = True
    comparison = (
        any(marker in lower or marker in request for marker in comparison_markers)
        or is_gephi_network_comparison(request, active_gephi=True)
    )
    context_types = []
    if configuration:
        context_types.append("configuration")
    if method:
        context_types.append("exploration")
    if comparison:
        context_types.append("insight")
    if not context_types:
        context_types.append("current")
    if len(context_types) > 1:
        intent = "hybrid_followup"
    elif configuration:
        intent = "configuration_transfer"
    elif method:
        intent = "exploration_method_transfer"
    elif comparison:
        intent = "cross_dataset_comparison"
    else:
        intent = "current_dataset_analysis"
    components = []
    if configuration:
        if any(marker in lower for marker in {"layout", "布局"}):
            components.append("layout")
        if any(marker in lower for marker in {"visual", "color", "colour", "palette", "appearance", "size", "颜色", "大小", "编码"}):
            components.extend(["visualization", "appearance"])
        if any(marker in lower for marker in {"filter", "筛选", "过滤"}):
            components.append("filter")
        if not components:
            components = ["layout", "visualization", "appearance", "filter"]
    deterministic = {
        "intent": intent,
        "requested_context_types": context_types,
        "configuration_components": components,
        "analysis_operations": [],
        "comparison_dimensions": [],
        "reference_hints": [],
        "requires_reference_session": bool(
            {"configuration", "exploration", "insight"} & set(context_types)
        ),
        "confidence": 0.93 if context_types != ["current"] else 0.68,
        "rationale": (
            "The request asks to reuse or compare historical Gephi work."
            if context_types != ["current"]
            else "No explicit cross-session transfer signal was detected."
        ),
        "source": "deterministic",
        "node_type_scope": node_type_filter["scope"],
        "node_type_filter": node_type_filter,
    }
    if not use_llm:
        return deterministic
    llm_result, llm_source = analyze_gephi_followup_with_claude(request)
    if not isinstance(llm_result, dict):
        return {
            **deterministic,
            "source": "deterministic_fallback",
            "llm_status": llm_source,
        }
    valid_contexts = {"configuration", "exploration", "insight"}
    llm_contexts = [
        str(value)
        for value in llm_result.get("requested_context_types") or []
        if str(value) in valid_contexts
    ]
    valid_components = {"layout", "visualization", "appearance", "filter"}
    llm_components = [
        str(value)
        for value in llm_result.get("configuration_components") or []
        if str(value) in valid_components
    ]
    try:
        node_scope_llm_confidence = float(llm_result.get("confidence") or 0.0)
    except (TypeError, ValueError):
        node_scope_llm_confidence = 0.0
    node_type_filter = infer_gephi_node_type_scope(
        request,
        llm_label=str(llm_result.get("node_type_scope") or ""),
        llm_confidence=node_scope_llm_confidence,
    )
    valid_intents = {
        "configuration_transfer",
        "exploration_method_transfer",
        "cross_dataset_comparison",
        "hybrid_followup",
        "current_dataset_analysis",
    }
    llm_intent = str(llm_result.get("intent") or "")
    try:
        llm_confidence = float(llm_result.get("confidence") or 0.0)
    except (TypeError, ValueError):
        llm_confidence = 0.0
    verification = reconcile_label_decision(
        deterministic_label=str(deterministic["intent"]),
        deterministic_confidence=float(deterministic["confidence"]),
        llm_label=llm_intent,
        llm_confidence=llm_confidence,
        allowed_labels=valid_intents,
    )
    llm_assisted = verification["resolution"] == "llm_assisted_ambiguous_override"
    if llm_assisted:
        final_contexts = llm_contexts or context_types
        final_components = llm_components or components
    else:
        final_contexts = context_types
        final_components = components
    if "current" in final_contexts and len(final_contexts) > 1:
        final_contexts = [value for value in final_contexts if value != "current"]
    resolved_intent = str(verification["final_label"])
    if len(final_contexts) > 1:
        resolved_intent = "hybrid_followup"
    return {
        **deterministic,
        "intent": resolved_intent,
        "requested_context_types": list(dict.fromkeys(final_contexts)),
        "configuration_components": list(dict.fromkeys(final_components)),
        "analysis_operations": [
            str(value) for value in llm_result.get("analysis_operations") or []
        ],
        "comparison_dimensions": [
            str(value) for value in llm_result.get("comparison_dimensions") or []
        ],
        "reference_hints": [
            str(value) for value in llm_result.get("reference_hints") or []
        ],
        "requires_reference_session": bool(
            {"configuration", "exploration", "insight"} & set(final_contexts)
        ),
        "confidence": verification["final_confidence"],
        "rationale": (
            str(llm_result.get("rationale") or deterministic["rationale"])
            if llm_assisted
            else deterministic["rationale"]
        ),
        "source": "hybrid_semantic_router",
        "node_type_scope": node_type_filter["scope"],
        "node_type_filter": node_type_filter,
        "llm_status": llm_source,
        "auxiliary_verification": {
            **verification,
            "context_agreement_score": set_agreement_score(
                context_types,
                llm_contexts,
            ),
            "configuration_agreement_score": set_agreement_score(
                components,
                llm_components,
            ),
            "llm_requested_context_types": llm_contexts,
            "llm_configuration_components": llm_components,
            "llm_rationale": str(llm_result.get("rationale") or ""),
        },
    }


def resolve_reference_gephi_session(
    records: list[dict[str, Any]],
    current_session: dict[str, Any] | None,
    request: str,
    *,
    requested_context_types: set[str] | None = None,
) -> dict[str, Any] | None:
    current_record = _history_record(current_session) if current_session else None
    current_session_id = str((current_record or {}).get("session_id") or "")
    current_dataset_id = str(
        ((current_record or {}).get("dataset") or {}).get("dataset_id") or ""
    )
    requested_context_types = set(requested_context_types or [])

    def reusable_context_score(record: dict[str, Any]) -> int:
        if requested_context_types == {"insight"}:
            # Comparison uses the latest capture; richer layout history is only
            # a selection criterion for configuration/procedure reuse.
            return 0
        context = record.get("history_context") or {}
        configuration = context.get("configuration_context") or {}
        exploration = context.get("exploration_context") or {}
        layout = configuration.get("layout") or {}
        appearance = configuration.get("appearance") or {}
        replayability = configuration.get("appearance_replayability") or {}
        verified_appearance = (
            appearance.get("verified_live_edit")
            if isinstance(appearance, dict)
            else None
        )
        try:
            replayable_appearance_count = int(
                replayability.get("replayable_function_count") or 0
            )
        except (TypeError, ValueError, AttributeError):
            replayable_appearance_count = 0
        score = 0
        if isinstance(layout, dict) and layout.get("algorithm"):
            score += 1
        if isinstance(layout, dict) and (layout.get("execution") or {}).get("iterations"):
            score += 6
        if isinstance(verified_appearance, dict) and (
            verified_appearance.get("node") or verified_appearance.get("edge")
        ):
            score += 6
        elif replayable_appearance_count > 0:
            score += 3
        if configuration.get("visualization"):
            score += 1
        if configuration.get("filter"):
            score += 1
        procedure_steps = exploration.get("procedure_steps") or []
        score += min(4, len(procedure_steps) // 4)
        if str(record.get("capture_validation_status") or "") == "passed":
            score += 2
        return score

    def supports_requested_context(record: dict[str, Any]) -> bool:
        context = record.get("history_context") or {}
        checks = []
        if "configuration" in requested_context_types:
            configuration = context.get("configuration_context") or {}
            checks.append(
                any(
                    bool(configuration.get(component))
                    for component in (
                        "layout",
                        "visualization",
                        "appearance",
                        "filter",
                    )
                )
            )
        if "exploration" in requested_context_types:
            exploration = context.get("exploration_context") or {}
            checks.append(bool(exploration.get("procedure_steps")))
        if "insight" in requested_context_types:
            insight = context.get("insight_context") or {}
            checks.append(
                bool(insight.get("claims"))
                or bool(insight.get("domain_profile"))
                or bool(insight.get("citation_profile"))
                or bool(insight.get("graph_metrics"))
                or bool(((record.get("dataset") or {}).get("profile") or {}).get("has_graph"))
            )
        return all(checks) if checks else True

    def reference_priority(record: dict[str, Any]) -> tuple:
        configuration = (record.get("history_context") or {}).get("configuration_context") or {}
        appearance = configuration.get("appearance") or {}
        live = appearance.get("verified_live_edit") or {}
        # Prefer the latest executed setup over an older, longer history. Empty
        # transfer shells still rank below a session with verified operations.
        executed = bool(live.get("node") or live.get("edge") or ((configuration.get("layout") or {}).get("execution") or {}).get("iterations"))
        return (executed if requested_context_types != {"insight"} else False,
                str(record.get("created_at") or ""), reusable_context_score(record))

    candidates = [
        record
        for record in records
        if str(record.get("session_id") or "") != current_session_id
        and supports_requested_context(record)
        and (
            not current_dataset_id
            or str((record.get("dataset") or {}).get("dataset_id") or "")
            != current_dataset_id
        )
    ]
    if not candidates:
        return None
    normalized_request = re.sub(
        r"[^a-z0-9\u4e00-\u9fff]+", " ", request.lower()
    ).strip()
    normalized_request = re.sub(r"\buni\s+([ab])\b", r"university \1", normalized_request)
    explicit_matches = []
    for record in candidates:
        dataset = record.get("dataset") or {}
        case_metadata = gephi_case_metadata_for_path(
            str(record.get("target") or dataset.get("path") or "")
        )
        case_role = str(case_metadata.get("case_role") or "")
        role_alias = {
            "university_a": "University A",
            "university_b": "University B",
        }.get(case_role, "")
        labels = {
            str(dataset.get("label") or ""),
            Path(str(dataset.get("path") or "")).stem,
            str(case_metadata.get("dataset_label") or ""),
            str(case_metadata.get("dataset_key") or ""),
            case_role.replace("_", " "),
            role_alias,
        }
        score = max(
            (
                len(normalized)
                for label in labels
                if (
                    normalized := re.sub(
                        r"[^a-z0-9\u4e00-\u9fff]+",
                        " ",
                        label.lower(),
                    ).strip()
                )
                and normalized in normalized_request
            ),
            default=0,
        )
        if score:
            explicit_matches.append((score, record))
    if explicit_matches:
        explicit_matches.sort(
            key=lambda item: (
                item[0],
                reference_priority(item[1]),
            ),
            reverse=True,
        )
        return {
            **explicit_matches[0][1],
            "resolution": "explicit_dataset_reference",
        }
    selected = max(
        candidates,
        key=reference_priority,
    )
    return {**selected, "resolution": "previous_distinct_dataset"}


def compare_gephi_datasets(
    reference_dataset: dict[str, Any],
    current_dataset: dict[str, Any],
    reference_context: dict[str, Any] | None = None,
    current_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    reference = reference_dataset.get("profile") or {}
    current = current_dataset.get("profile") or {}
    checks = []

    def add_check(name: str, status: str, detail: str) -> None:
        checks.append({"check": name, "status": status, "detail": detail})

    if not reference.get("has_graph") or not current.get("has_graph"):
        add_check(
            "graph_available",
            "unknown",
            "One graph profile is unavailable; compatibility will be rechecked after capture.",
        )
    else:
        add_check("graph_available", "pass", "Both sessions contain graph structure.")
    reference_mode = str(reference.get("edge_mode") or "unknown")
    current_mode = str(current.get("edge_mode") or "unknown")
    if "unknown" in {reference_mode, current_mode}:
        add_check("edge_direction", "unknown", "Directedness is not available for both graphs.")
    elif reference_mode == current_mode:
        add_check("edge_direction", "pass", f"Both graphs are {reference_mode}.")
    else:
        add_check(
            "edge_direction",
            "fail",
            f"Reference is {reference_mode}; current is {current_mode}.",
        )
    reference_weight = str(reference.get("weight_mode") or "unknown")
    current_weight = str(current.get("weight_mode") or "unknown")
    if "unknown" in {reference_weight, current_weight}:
        add_check("edge_weight", "unknown", "Edge weighting is not available for both graphs.")
    elif reference_weight == current_weight:
        add_check("edge_weight", "pass", f"Both graphs are {reference_weight}.")
    else:
        add_check(
            "edge_weight",
            "warn",
            f"Reference is {reference_weight}; current is {current_weight}. Normalize weight-dependent encodings and metrics.",
        )
    reference_attributes = set(reference.get("attribute_keys") or [])
    current_attributes = set(current.get("attribute_keys") or [])
    shared_attributes = sorted(reference_attributes & current_attributes)
    add_check(
        "shared_attributes",
        "pass" if shared_attributes else "warn",
        (
            "Shared attributes: " + ", ".join(shared_attributes[:20])
            if shared_attributes
            else "No shared node attributes were detected; attribute mappings cannot transfer directly."
        ),
    )
    reference_nodes = int(reference.get("node_count") or 0)
    current_nodes = int(current.get("node_count") or 0)
    size_ratio = (
        max(reference_nodes, current_nodes) / min(reference_nodes, current_nodes)
        if reference_nodes and current_nodes
        else 1.0
    )
    add_check(
        "graph_scale",
        "warn" if size_ratio >= 4 else "pass",
        (
            f"Node-count ratio is {size_ratio:.2f}; use normalized visual encodings."
            if size_ratio >= 4
            else f"Node-count ratio is {size_ratio:.2f}."
        ),
    )
    reference_semantics = reference.get("semantic_profile") or {}
    current_semantics = current.get("semantic_profile") or {}
    reference_kind = str(reference_semantics.get("network_kind") or "unknown")
    current_kind = str(current_semantics.get("network_kind") or "unknown")
    if "unknown" in {reference_kind, current_kind}:
        add_check(
            "network_semantics",
            "unknown",
            "The scientific network type is not explicit for both datasets.",
        )
    elif reference_kind == current_kind:
        add_check(
            "network_semantics",
            "pass",
            f"Both datasets are classified as {reference_kind} networks.",
        )
    else:
        add_check(
            "network_semantics",
            "fail",
            f"Reference is {reference_kind}; current is {current_kind}. Scientific comparisons are not directly equivalent.",
        )
    reference_roles = reference_semantics.get("attribute_roles") or {}
    current_roles = current_semantics.get("attribute_roles") or {}
    shared_roles = sorted(
        role
        for role in set(reference_roles) | set(current_roles)
        if reference_roles.get(role) and current_roles.get(role)
    )
    add_check(
        "semantic_attribute_roles",
        "pass" if shared_roles else "warn",
        (
            "Shared semantic roles: " + ", ".join(shared_roles)
            if shared_roles
            else "No equivalent semantic attribute roles were inferred."
        ),
    )
    required_attributes: set[str] = set()
    configuration = (reference_context or {}).get("configuration_context") or {}
    appearance = configuration.get("appearance") or {}
    for function_group in ("node_functions", "edge_functions"):
        for function in appearance.get(function_group) or []:
            if not isinstance(function, dict) or function.get("applied") is False:
                continue
            attribute = str(
                function.get("attribute_id")
                or function.get("attribute_title")
                or ""
            )
            if attribute:
                required_attributes.add(attribute)
    verified_live_appearance = appearance.get("verified_live_edit") or {}
    if isinstance(verified_live_appearance, dict):
        for element_type in ("node", "edge"):
            descriptor = verified_live_appearance.get(element_type) or {}
            if isinstance(descriptor, dict) and descriptor.get("attribute"):
                required_attributes.add(str(descriptor["attribute"]))
    missing_required = sorted(required_attributes - current_attributes)
    if required_attributes:
        add_check(
            "appearance_attribute_mapping",
            "warn" if missing_required else "pass",
            (
                "Missing appearance attributes in the current graph: "
                + ", ".join(missing_required)
                if missing_required
                else "All captured appearance attributes exist in the current graph."
            ),
        )
    component_compatibility = {
        "layout": "blocked" if any(
            check["check"] == "graph_available" and check["status"] == "unknown"
            for check in checks
        ) else "ready",
        "visualization": "ready",
        "appearance": "needs_adaptation" if missing_required else "ready",
        "filter": "needs_adaptation" if not shared_attributes else "ready",
        "scientific_comparison": (
            "blocked"
            if any(
                check["check"] in {"edge_direction", "network_semantics"}
                and check["status"] == "fail"
                for check in checks
            )
            else "needs_normalization"
            if any(check["status"] in {"warn", "unknown"} for check in checks)
            else "ready"
        ),
    }
    status = (
        "incompatible"
        if any(check["status"] == "fail" for check in checks)
        else "partial"
        if any(check["status"] in {"warn", "unknown"} for check in checks)
        else "compatible"
    )
    return {
        "status": status,
        "checks": checks,
        "shared_attributes": shared_attributes,
        "shared_semantic_roles": shared_roles,
        "required_attributes": sorted(required_attributes),
        "missing_required_attributes": missing_required,
        "component_compatibility": component_compatibility,
        "requires_user_confirmation": status == "incompatible",
    }


def resolve_exploration_method_dependencies(
    reference_context: dict[str, Any],
) -> dict[str, Any]:
    exploration = reference_context.get("exploration_context") or {}
    procedure_steps = exploration.get("procedure_steps") or []
    flattened_actions = [
        str(action)
        for step in procedure_steps
        if isinstance(step, dict)
        for action in step.get("actions") or []
    ]
    component_markers = {
        "layout": ("layout_",),
        "filter": ("filter_",),
        "appearance": ("appearance_",),
    }
    dependencies = []
    for component, prefixes in component_markers.items():
        evidence_actions = [
            action
            for action in flattened_actions
            if action.startswith(prefixes)
        ]
        if not evidence_actions:
            continue
        dependencies.append(
            {
                "component": component,
                "required_by": "reuse_exploration_procedure",
                "reason": (
                    f"The historical exploration procedure used {component} "
                    "before or during structural inspection."
                ),
                "evidence_actions": list(dict.fromkeys(evidence_actions)),
            }
        )
    analytical_operations = []
    if any(action.startswith("layout_") for action in flattened_actions):
        analytical_operations.append("spatialize_graph")
    if any(action.startswith("filter_") for action in flattened_actions):
        analytical_operations.append("restrict_analysis_population")
    if any(action.startswith("appearance_") for action in flattened_actions):
        analytical_operations.append("encode_structure_for_inspection")
    if any(action == "selection_changed" for action in flattened_actions):
        analytical_operations.append("select_structural_subset")
    return {
        "dependencies": dependencies,
        "analytical_operations": analytical_operations,
        "source_actions": flattened_actions,
        "policy": (
            "Reuse only configuration demonstrated as part of the historical "
            "analysis sequence; omit unrelated rendering state."
        ),
    }


def _configuration_transfer_action(
    component: str,
    configuration: dict[str, Any],
    compatibility: dict[str, Any],
    reference_session_id: str,
    *,
    dependency: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = configuration.get(component) or {}
    if component == "appearance":
        replayability = configuration.get("appearance_replayability") or {}
        if (
            replayability.get("captured_function_count")
            and not replayability.get("replayable_function_count")
        ):
            payload = {}
    component_status = (compatibility.get("component_compatibility") or {}).get(
        component,
        "ready",
    )
    return {
        "action": f"reuse_{component}_configuration",
        "context_type": "configuration",
        "source_session_id": reference_session_id,
        "status": (
            "unavailable"
            if not payload
            else "planned"
            if component_status == "ready"
            else component_status
        ),
        "payload": payload,
        "selection_basis": (
            "exploration_method_dependency"
            if dependency
            else "explicit_followup_intent"
        ),
        "dependency_of": str((dependency or {}).get("required_by") or ""),
        "dependency_reason": str((dependency or {}).get("reason") or ""),
        "dependency_evidence_actions": list(
            (dependency or {}).get("evidence_actions") or []
        ),
    }


def build_gephi_transfer_plan(
    current_session: dict[str, Any],
    request: str,
    records: list[dict[str, Any]] | None = None,
    *,
    intent: dict[str, Any] | None = None,
    use_llm: bool = False,
) -> dict[str, Any]:
    task_state = update_gephi_task_state(current_session, request)
    current_record = _history_record(current_session)
    intent = intent or classify_gephi_followup_intent(request, use_llm=use_llm)
    history_records = list(records if records is not None else read_gephi_history_sessions())
    reference = (
        resolve_reference_gephi_session(
            history_records,
            current_session,
            request,
            requested_context_types=set(intent.get("requested_context_types") or []),
        )
        if intent["requires_reference_session"]
        else None
    )
    reference_context = (reference or {}).get("history_context") or {}
    current_context = current_record.get("history_context") or {}
    compatibility = (
        compare_gephi_datasets(
            reference.get("dataset") or {},
            current_record["dataset"],
            reference_context,
            current_context,
        )
        if reference
        else {
            "status": "not_applicable" if not intent["requires_reference_session"] else "missing_reference",
            "checks": [],
            "shared_attributes": [],
            "requires_user_confirmation": False,
        }
    )
    actions = []
    requested = set(intent["requested_context_types"])
    method_dependencies = (
        resolve_exploration_method_dependencies(reference_context)
        if "exploration" in requested and reference
        else {
            "dependencies": [],
            "analytical_operations": [],
            "source_actions": [],
            "policy": "",
        }
    )
    added_configuration_components: set[str] = set()
    if "configuration" in requested and reference:
        configuration = reference_context.get("configuration_context") or {}
        components = intent.get("configuration_components") or [
            "layout",
            "visualization",
            "appearance",
            "filter",
        ]
        for component in components:
            actions.append(
                _configuration_transfer_action(
                    component,
                    configuration,
                    compatibility,
                    str(reference.get("session_id") or ""),
                )
            )
            added_configuration_components.add(component)
    if "exploration" in requested and reference:
        procedure = (reference_context.get("exploration_context") or {}).get("procedure_steps") or []
        configuration = reference_context.get("configuration_context") or {}
        for dependency in method_dependencies.get("dependencies") or []:
            component = str(dependency.get("component") or "")
            if not component or component in added_configuration_components:
                continue
            actions.append(
                _configuration_transfer_action(
                    component,
                    configuration,
                    compatibility,
                    str(reference.get("session_id") or ""),
                    dependency=dependency,
                )
            )
            added_configuration_components.add(component)
        actions.append(
            {
                "action": "reuse_exploration_procedure",
                "context_type": "exploration",
                "source_session_id": reference.get("session_id", ""),
                "status": "planned" if procedure else "unavailable",
                "payload": {"procedure_steps": procedure},
            }
        )
    if "insight" in requested and reference:
        actions.append(
            {
                "action": "compare_grounded_insights",
                "context_type": "insight",
                "source_session_id": reference.get("session_id", ""),
                "status": (
                    "planned"
                    if (compatibility.get("component_compatibility") or {}).get(
                        "scientific_comparison"
                    )
                    in {"ready", "needs_normalization"}
                    else "blocked"
                ),
                "payload": {
                    "reference_claim_count": len(
                        (reference_context.get("insight_context") or {}).get("claims") or []
                    ),
                    "current_claim_count": len(
                        (current_record["history_context"].get("insight_context") or {}).get("claims") or []
                    ),
                },
            }
        )
    correction_exclusions = []
    for action in actions:
        action_name = str(action.get("action") or "")
        component = action_name.removeprefix("reuse_").removesuffix("_configuration")
        targets = [
            action_name,
            component,
            str(action.get("context_type") or ""),
        ]
        correction = next(
            (
                gephi_correction_for(current_session, "context_component", target)
                for target in targets
                if target
                and gephi_correction_for(
                    current_session,
                    "context_component",
                    target,
                )
            ),
            None,
        )
        if not correction:
            continue
        action["user_correction"] = correction
        if correction.get("action") in {"exclude", "not_insight"}:
            action["status"] = "excluded_by_user"
            correction_exclusions.append(
                {
                    "context_type": action_name or action.get("context_type", ""),
                    "reason": str(correction.get("reason") or "Excluded by the user."),
                    "correction_id": correction.get("correction_id", ""),
                }
            )
    excluded_types = [
        context_type
        for context_type in ("configuration", "exploration", "insight")
        if context_type not in requested
        and not any(
            action.get("context_type") == context_type
            for action in actions
        )
    ]
    return {
        "transfer_plan_id": f"GTP-{uuid4().hex[:12]}",
        "created_at": now(),
        "request": request,
        "task_state": task_state,
        "followup_intent": intent,
        "current_session_id": current_record["session_id"],
        "current_dataset": current_record["dataset"],
        "reference_session_id": str((reference or {}).get("session_id") or ""),
        "reference_dataset": (reference or {}).get("dataset") or {},
        "reference_resolution": str((reference or {}).get("resolution") or ""),
        "compatibility": compatibility,
        "method_dependency_resolution": method_dependencies,
        "actions": actions,
        "excluded_context": [
            {
                "context_type": context_type,
                "reason": "Not requested by the current follow-up intent.",
            }
            for context_type in excluded_types
        ]
        + correction_exclusions
        + [
            {
                "context_type": "dataset_bound_node_ids_and_coordinates",
                "reason": "Node identities, selections, and coordinates do not transfer across datasets.",
            }
        ],
        "execution_mode": "bridge_command_execution_with_readback",
        "ready": (
            not intent["requires_reference_session"]
            or bool(reference)
            and compatibility.get("status") != "incompatible"
        ),
        "requires_user_confirmation": bool(
            compatibility.get("requires_user_confirmation")
        ),
    }


def prepare_gephi_followup_plan(
    target: str | Path,
    request: str,
    records: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    intent = classify_gephi_followup_intent(request, use_llm=True)
    if not intent["requires_reference_session"]:
        return None
    target_path = absolute_path(Path(target))
    graph = {}
    if target_path.exists() and target_path.suffix.lower() in {".gexf", ".graphml"}:
        artifact = summarize_graph_artifact(target_path)
        graph = artifact.get("graph") if isinstance(artifact.get("graph"), dict) else {}
    prospective = {
        "session_id": f"gephi-prospective-{uuid4().hex[:8]}",
        "created_at": now(),
        "target": str(target_path),
        "note": request,
        "dataset": build_gephi_dataset_descriptor(target_path, graph),
        "workspace_snapshot": graph,
        "semantic_observations": [],
        "interaction_episodes": [],
    }
    return build_gephi_transfer_plan(
        prospective,
        request,
        records,
        intent=intent,
    )


def build_gephi_execution_package(
    plan: dict[str, Any] | None,
) -> dict[str, Any]:
    plan = plan or {}
    procedure_id = f"GP-{uuid4().hex[:12]}"
    commands: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []
    configuration: dict[str, Any] = {}
    layout_execution: dict[str, Any] = {}
    verified_appearance: dict[str, Any] = {}
    configuration_actions = {
        "reuse_layout_configuration": "layout",
        "reuse_visualization_configuration": "visualization",
        "reuse_appearance_configuration": "appearance",
        "reuse_filter_configuration": "filter",
    }
    for action in plan.get("actions") or []:
        action_name = str(action.get("action") or "")
        if (
            action_name in configuration_actions
            and action.get("status") == "planned"
            and isinstance(action.get("payload"), dict)
        ):
            component = configuration_actions[action_name]
            payload = action["payload"]
            if component == "layout":
                payload = dict(payload)
                execution = payload.pop("execution", {})
                if isinstance(execution, dict):
                    layout_execution = dict(execution)
            live_edit = payload.get("verified_live_edit") if component == "appearance" else None
            if isinstance(live_edit, dict) and (
                isinstance(live_edit.get("node"), dict)
                or isinstance(live_edit.get("edge"), dict)
            ):
                verified_appearance = live_edit
            else:
                configuration[component] = payload
    if configuration:
        step_id = f"{procedure_id}-configuration"
        steps.append(
            {
                "step_id": step_id,
                "operation": "apply_configuration",
                "status": "queued",
                "automated": True,
                "source_session_id": plan.get("reference_session_id", ""),
                "components": sorted(configuration),
                "completion_evidence": [],
            }
        )
        commands.append(
            {
                "command_id": f"GC-{uuid4().hex[:12]}",
                "type": "apply_configuration",
                "procedure_step_id": step_id,
                "payload": {
                    **configuration,
                    "execute_layout": False,
                },
            }
        )
    if "layout" in configuration and layout_execution.get("iterations"):
        layout = configuration["layout"]
        step_id = f"{procedure_id}-layout"
        steps.append(
            {
                "step_id": step_id,
                "operation": "run_layout",
                "status": "queued",
                "automated": True,
                "source_session_id": plan.get("reference_session_id", ""),
                "components": ["layout"],
                "completion_evidence": [],
            }
        )
        commands.append(
            {
                "command_id": f"GC-{uuid4().hex[:12]}",
                "type": "run_layout",
                "procedure_step_id": step_id,
                "payload": {
                    "layout": {
                        "algorithm": str(layout.get("algorithm") or ""),
                        "properties": dict(layout.get("properties") or {}),
                    },
                    "iterations": max(
                        GEPHI_TRANSFER_MIN_LAYOUT_ITERATIONS,
                        int(layout_execution["iterations"]),
                    ),
                    "layout_timeout_seconds": int(
                        layout_execution.get("timeout_seconds") or 90
                    ),
                    "preserve_seed_anchors": False,
                },
            }
        )
    if verified_appearance:
        step_id = f"{procedure_id}-appearance"
        steps.append(
            {
                "step_id": step_id,
                "operation": "apply_appearance_configuration",
                "status": "queued",
                "automated": True,
                "source_session_id": plan.get("reference_session_id", ""),
                "components": ["appearance"],
                "completion_evidence": [],
            }
        )
        commands.append(
            {
                "command_id": f"GC-{uuid4().hex[:12]}",
                "type": "apply_colors",
                "procedure_step_id": step_id,
                "payload": {
                    "plan_id": str(
                        verified_appearance.get("plan_id")
                        or verified_appearance.get("edit_id")
                        or ""
                    ),
                    "node": verified_appearance.get("node"),
                    "edge": verified_appearance.get("edge"),
                },
            }
        )
    requested = set(
        (plan.get("followup_intent") or {}).get("requested_context_types") or []
    )
    if {"exploration", "insight"} & requested:
        step_id = f"{procedure_id}-statistics"
        steps.append(
            {
                "step_id": step_id,
                "operation": "compute_comparable_statistics",
                "status": "queued",
                "automated": True,
                "metrics": [
                    "modularity",
                    "clustering",
                    "pagerank",
                    "graph_distance",
                ],
                "completion_evidence": [],
            }
        )
        commands.append(
            {
                "command_id": f"GC-{uuid4().hex[:12]}",
                "type": "run_statistics",
                "procedure_step_id": step_id,
                "payload": {
                    "metrics": [
                        "modularity",
                        "clustering",
                        "pagerank",
                        "graph_distance",
                    ],
                    "max_expensive_nodes": 5000,
                },
            }
        )
    for action in plan.get("actions") or []:
        if action.get("action") != "reuse_exploration_procedure":
            continue
        for index, historical_step in enumerate(
            (action.get("payload") or {}).get("procedure_steps") or [],
            start=1,
        ):
            actions = [str(value) for value in historical_step.get("actions") or []]
            user_actions = [
                value
                for value in actions
                if value
                not in {
                    "layout_run",
                    "layout_selected",
                    "layout_changed",
                    "filter_changed",
                }
            ]
            if not user_actions:
                continue
            steps.append(
                {
                    "step_id": f"{procedure_id}-observed-{index}",
                    "operation": "observe_reused_exploration_step",
                    "status": "awaiting_observation",
                    "automated": False,
                    "expected_actions": user_actions,
                    "historical_step": historical_step,
                    "completion_evidence": [],
                }
            )
    blocked_actions = [
        str(action.get("action") or "")
        for action in plan.get("actions") or []
        if action.get("status") in {"blocked", "needs_adaptation"}
    ]
    for index, action_name in enumerate(blocked_actions, start=1):
        steps.append(
            {
                "step_id": f"{procedure_id}-blocked-{index}",
                "operation": action_name,
                "status": "blocked",
                "automated": False,
                "completion_evidence": [],
            }
        )
    return {
        "procedure_id": procedure_id,
        "transfer_plan_id": plan.get("transfer_plan_id", ""),
        "created_at": now(),
        "status": "queued" if commands else "awaiting_observation" if steps else "not_applicable",
        "commands": commands,
        "steps": steps,
    }


def assess_gephi_transfer_materiality(
    plan: dict[str, Any] | None,
) -> dict[str, Any]:
    plan = plan or {}
    compatibility = plan.get("compatibility") or {}
    intent = plan.get("followup_intent") or {}
    requested_types = set(intent.get("requested_context_types") or [])
    requested_components = set(
        intent.get("configuration_components")
        or (
            ["layout", "visualization", "appearance", "filter"]
            if "configuration" in requested_types
            else []
        )
    )
    if "exploration" in requested_types:
        requested_components.add("exploration")
    if "insight" in requested_types:
        requested_components.add("insight")
    component_for_action = {
        "reuse_layout_configuration": "layout",
        "reuse_visualization_configuration": "visualization",
        "reuse_appearance_configuration": "appearance",
        "reuse_filter_configuration": "filter",
        "reuse_exploration_procedure": "exploration",
        "compare_grounded_insights": "insight",
    }
    action_statuses: dict[str, set[str]] = {}
    for action in plan.get("actions") or []:
        if not isinstance(action, dict):
            continue
        action_name = str(action.get("action") or "")
        component = component_for_action.get(
            action_name,
            str(action.get("context_type") or ""),
        )
        if not component:
            continue
        if not requested_types:
            requested_components.add(component)
        action_statuses.setdefault(component, set()).add(
            str(action.get("status") or "unavailable")
        )
    direct_components = {
        component
        for component in requested_components
        if "planned" in action_statuses.get(component, set())
    }
    blocked_components = {
        component
        for component in requested_components
        if "blocked" in action_statuses.get(component, set())
    }
    adaptation_components = {
        component
        for component in requested_components
        if "needs_adaptation" in action_statuses.get(component, set())
        and component not in direct_components
    }
    unavailable_components = {
        component
        for component in requested_components
        if not action_statuses.get(component)
        or action_statuses.get(component, set())
        <= {"unavailable", "excluded_by_user", "excluded_incompatible"}
    }
    direct_coverage = (
        len(direct_components) / len(requested_components)
        if requested_components
        else 1.0
    )
    compatibility_failure = compatibility.get("status") == "incompatible"
    material = bool(
        compatibility_failure
        or blocked_components
        or direct_coverage < 0.6
    )
    nonblocking_gaps = sorted(
        (adaptation_components | unavailable_components) - blocked_components
    )
    reasons = []
    if compatibility_failure:
        reasons.append("dataset compatibility contains a failed check")
    if blocked_components:
        reasons.append(
            "blocked requested operations: " + ", ".join(sorted(blocked_components))
        )
    if direct_coverage < 0.6:
        reasons.append(
            f"only {direct_coverage:.0%} of requested operation families can transfer directly"
        )
    return {
        "material": material,
        "requested_components": sorted(requested_components),
        "direct_components": sorted(direct_components),
        "adaptation_components": sorted(adaptation_components),
        "blocked_components": sorted(blocked_components),
        "unavailable_components": sorted(unavailable_components),
        "nonblocking_gaps": nonblocking_gaps,
        "direct_coverage": round(direct_coverage, 3),
        "reasons": reasons,
    }


def gephi_transfer_requires_choice(plan: dict[str, Any] | None) -> bool:
    return bool(assess_gephi_transfer_materiality(plan).get("material"))


def compatible_only_gephi_transfer_plan(
    plan: dict[str, Any],
) -> dict[str, Any]:
    result = json.loads(json.dumps(plan))
    for action in result.get("actions") or []:
        if action.get("status") in {"needs_adaptation", "blocked"}:
            action["status"] = "excluded_incompatible"
    result["selection_mode"] = "compatible_only"
    result["requires_user_confirmation"] = False
    result["ready"] = True
    return result


def generate_gephi_alternative_transfer_plan(
    plan: dict[str, Any],
    target: str | Path,
    *,
    clarification: str = "",
    use_llm: bool = True,
) -> dict[str, Any]:
    target_path = absolute_path(Path(target))
    artifact = summarize_graph_artifact(target_path) if target_path.exists() else {}
    target_graph = artifact.get("graph") if isinstance(artifact.get("graph"), dict) else {}
    normalized_graph = normalize_graph_payload(target_graph)
    graph_available = bool(normalized_graph.get("nodes")) and bool(normalized_graph.get("edges"))
    original_actions = [
        action
        for action in plan.get("actions") or []
        if isinstance(action, dict)
    ]
    operation_catalog: list[dict[str, Any]] = []
    source_actions: dict[str, dict[str, Any]] = {}
    component_for_action = {
        "reuse_layout_configuration": "layout",
        "reuse_visualization_configuration": "visualization",
        "reuse_appearance_configuration": "appearance",
        "reuse_filter_configuration": "filter",
        "reuse_exploration_procedure": "exploration",
        "compare_grounded_insights": "insight",
    }
    for action in original_actions:
        action_name = str(action.get("action") or "")
        component = component_for_action.get(action_name, str(action.get("context_type") or ""))
        if action.get("status") != "planned" or not action_name:
            continue
        operation_id = f"direct:{action_name}"
        source_actions[operation_id] = action
        operation_catalog.append(
            {
                "operation_id": operation_id,
                "component": component,
                "mode": "direct",
                "executable": True,
                "effect": f"Reuse the validated {component} behavior from the reference graph.",
            }
        )

    requested_types = set(
        (plan.get("followup_intent") or {}).get("requested_context_types") or []
    )
    requested_components = list(
        (plan.get("followup_intent") or {}).get("configuration_components") or []
    ) if "configuration" in requested_types else []
    if "exploration" in requested_types:
        requested_components.append("exploration")
    if "insight" in requested_types:
        requested_components.append("insight")
    requested_components = list(dict.fromkeys(requested_components))

    appearance_request = (
        "Color nodes and edges using the most informative semantic attributes "
        "available in the target graph."
    )
    appearance_candidate = (
        build_gephi_appearance_plan(
            appearance_request,
            target_graph,
            use_llm=False,
        )
        if graph_available
        else {"valid": False}
    )
    if "appearance" in requested_components and appearance_candidate.get("valid"):
        operation_catalog.append(
            {
                "operation_id": "adapt:appearance",
                "component": "appearance",
                "mode": "validated_adaptation",
                "executable": True,
                "effect": "Rebuild semantic coloring from attributes that exist in the target graph.",
            }
        )
    if graph_available and ({"exploration", "insight"} & set(requested_components)):
        operation_catalog.append(
            {
                "operation_id": "adapt:normalized_statistics",
                "component": "exploration" if "exploration" in requested_components else "insight",
                "mode": "validated_adaptation",
                "executable": True,
                "effect": "Compute the same bounded topology statistics on the target graph.",
            }
        )
    if not use_llm:
        llm_plan = {
            "selected_operation_ids": [
                item["operation_id"] for item in operation_catalog if item.get("executable")
            ],
            "goal_summary": "Preserve the transferable analytical procedure on the target graph.",
            "appearance_request": appearance_request,
            "expected_effect": "A target-safe analysis with comparable layout, encoding, and structural measures.",
            "rationale": "The plan uses only validated target operations.",
            "confidence": 1.0,
        }
        llm_source = "deterministic_test_plan"
    else:
        llm_plan, llm_source = plan_gephi_transfer_alternative_with_llm(
            str(plan.get("request") or ""),
            {
                "reference_dataset": plan.get("reference_dataset") or {},
                "current_dataset": plan.get("current_dataset") or {},
                "compatibility": plan.get("compatibility") or {},
                "requested_components": requested_components,
            },
            operation_catalog,
            clarification,
        )
        if not llm_plan:
            return {
                "ok": False,
                "error": f"The LLM could not produce an alternative plan: {llm_source}",
                "operation_catalog": operation_catalog,
            }

    catalog_by_id = {
        str(item["operation_id"]): item
        for item in operation_catalog
        if item.get("executable")
    }
    selected_ids = [
        str(value)
        for value in (llm_plan or {}).get("selected_operation_ids") or []
        if str(value) in catalog_by_id
    ]
    selected_components = {
        str(catalog_by_id[value].get("component") or "")
        for value in selected_ids
    }
    for component in requested_components:
        if component in selected_components:
            continue
        candidate = next(
            (
                item
                for item in operation_catalog
                if item.get("executable") and item.get("component") == component
            ),
            None,
        )
        if candidate:
            selected_ids.append(str(candidate["operation_id"]))
            selected_components.add(component)
    selected_ids = list(dict.fromkeys(selected_ids))

    actions: list[dict[str, Any]] = []
    preview_steps: list[dict[str, Any]] = []
    for operation_id in selected_ids:
        catalog_item = catalog_by_id[operation_id]
        if operation_id in source_actions:
            action = json.loads(json.dumps(source_actions[operation_id]))
            actions.append(action)
        elif operation_id == "adapt:appearance":
            requested_appearance = str(
                (llm_plan or {}).get("appearance_request") or appearance_request
            )
            adapted_appearance = build_gephi_appearance_plan(
                requested_appearance,
                target_graph,
                use_llm=False,
            )
            if not adapted_appearance.get("valid"):
                continue
            actions.append(
                {
                    "action": "reuse_appearance_configuration",
                    "context_type": "configuration",
                    "source_session_id": plan.get("reference_session_id", ""),
                    "status": "planned",
                    "selection_basis": "llm_alternative_validated_against_target_schema",
                    "payload": {"verified_live_edit": adapted_appearance},
                }
            )
        preview_steps.append(
            {
                "component": str(catalog_item.get("component") or "analysis"),
                "operation": operation_id,
                "adaptation": str(catalog_item.get("mode") or ""),
                "expected_effect": str(catalog_item.get("effect") or ""),
                "validation": "executable",
            }
        )

    alternative = json.loads(json.dumps(plan))
    alternative["transfer_plan_id"] = f"GTP-{uuid4().hex[:12]}"
    alternative["created_at"] = now()
    alternative["actions"] = actions
    alternative["selection_mode"] = "llm_alternative"
    alternative["alternative_plan"] = {
        "goal_summary": str((llm_plan or {}).get("goal_summary") or ""),
        "expected_effect": str((llm_plan or {}).get("expected_effect") or ""),
        "rationale": str((llm_plan or {}).get("rationale") or ""),
        "clarification": clarification,
        "source": llm_source,
        "preview_steps": preview_steps,
    }
    alternative["followup_intent"] = json.loads(
        json.dumps(plan.get("followup_intent") or {})
    )
    if "adapt:normalized_statistics" in selected_ids:
        context_types = list(
            alternative["followup_intent"].get("requested_context_types") or []
        )
        if "exploration" not in context_types:
            context_types.append("exploration")
        alternative["followup_intent"]["requested_context_types"] = context_types
    alternative["compatibility"] = {
        **(plan.get("compatibility") or {}),
        "status": "adapted",
        "requires_user_confirmation": False,
    }
    alternative["requires_user_confirmation"] = False
    alternative["ready"] = True
    execution = build_gephi_execution_package(alternative)
    blocked_steps = [
        step
        for step in execution.get("steps") or []
        if step.get("status") == "blocked"
    ]
    covered_components = {
        str(item.get("component") or "") for item in preview_steps
    }
    coverage = (
        len(covered_components & set(requested_components)) / len(requested_components)
        if requested_components
        else 1.0
    )
    executable = bool(execution.get("commands")) and not blocked_steps and coverage >= 0.6
    alternative["alternative_plan"]["validation"] = {
        "status": "executable" if executable else "rejected",
        "requested_components": requested_components,
        "covered_components": sorted(covered_components),
        "operation_coverage": round(coverage, 3),
        "command_count": len(execution.get("commands") or []),
        "blocked_step_count": len(blocked_steps),
    }
    if not executable:
        return {
            "ok": False,
            "error": "No alternative met the executable-operation and similarity requirements.",
            "plan": alternative,
            "operation_catalog": operation_catalog,
        }
    return {"ok": True, "plan": alternative, "execution": execution}


def evaluate_gephi_procedure_state(
    procedure: dict[str, Any],
    bridge_events: list[dict[str, Any]],
) -> dict[str, Any]:
    result = json.loads(json.dumps(procedure))
    command_events = {
        str(event.get("procedure_step_id") or ""): event
        for event in bridge_events
        if event.get("type") in {"command_completed", "command_failed"}
        and event.get("procedure_step_id")
    }
    observed_actions = {
        str(event.get("type") or "")
        for event in bridge_events
    }
    for step in result.get("steps") or []:
        step_id = str(step.get("step_id") or "")
        command_event = command_events.get(step_id)
        if command_event:
            event_result = command_event.get("result") or {}
            warnings = event_result.get("warnings") or []
            step["status"] = (
                "completed_with_warnings"
                if command_event.get("type") == "command_completed" and warnings
                else "completed"
                if command_event.get("type") == "command_completed"
                else "failed"
            )
            step["completion_evidence"] = [
                str(command_event.get("event_id") or command_event.get("time") or "")
            ]
            step["result"] = event_result
            if command_event.get("message"):
                step["error"] = command_event["message"]
            continue
        expected = set(step.get("expected_actions") or [])
        matched = sorted(expected & observed_actions)
        if expected and matched:
            step["status"] = "completed"
            step["completion_evidence"] = matched
        elif step.get("status") == "queued":
            step["status"] = "not_executed"
    statuses = {str(step.get("status") or "") for step in result.get("steps") or []}
    if "failed" in statuses:
        overall = "failed"
    elif statuses and statuses <= {"completed"}:
        overall = "completed"
    elif statuses & {"completed", "completed_with_warnings"}:
        overall = "partial"
    elif statuses & {"awaiting_observation", "queued"}:
        overall = "awaiting_observation"
    elif statuses & {"blocked", "not_executed"}:
        overall = "blocked"
    else:
        overall = "not_applicable"
    result["status"] = overall
    result["evaluated_at"] = now()
    return result


def write_gephi_bridge_commands(
    path: Path,
    procedure: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(command, separators=(",", ":"))
        for command in procedure.get("commands") or []
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def prepare_plain_gephi_case_graph(
    target: str | Path,
    session_dir: str | Path,
) -> dict[str, Any]:
    """Create a session-local case graph without authored visualization state."""

    source = absolute_path(Path(target))
    metadata = gephi_case_metadata_for_path(source)
    if (
        metadata.get("relation_model") != "multiplex_citations"
        or source.suffix.lower() != ".gexf"
        or not source.exists()
    ):
        return {
            "source_target": str(source),
            "opened_target": str(source),
            "plain_initial_graph": False,
            "removed_visual_elements": 0,
            "removed_layout_attributes": 0,
        }

    destination_dir = absolute_path(Path(session_dir))
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / f"{source.stem}-plain.gexf"
    tree = ET.parse(source)
    root = tree.getroot()
    visual_attribute_ids: set[str] = set()
    visual_attribute_markers = {
        "layout_anchor",
        "layout_cluster",
        "layout_role",
        "forceatlas_seed_anchor",
        "visual_layout_cluster",
        "visual_layout_role",
    }
    removed_layout_attributes = 0

    for parent in root.iter():
        if parent.tag.rsplit("}", 1)[-1] != "attributes":
            continue
        for child in list(parent):
            if child.tag.rsplit("}", 1)[-1] != "attribute":
                continue
            attribute_id = str(child.get("id") or "")
            title = str(child.get("title") or "")
            if attribute_id in visual_attribute_markers or title in visual_attribute_markers:
                visual_attribute_ids.add(attribute_id)
                parent.remove(child)
                removed_layout_attributes += 1

    removed_visual_elements = 0
    removed_layout_values = 0
    for parent in root.iter():
        for child in list(parent):
            tag = str(child.tag)
            local_name = tag.rsplit("}", 1)[-1]
            namespace = tag[1:].split("}", 1)[0] if tag.startswith("{") else ""
            if namespace.rstrip("/").endswith("/viz"):
                parent.remove(child)
                removed_visual_elements += 1
            elif (
                local_name == "attvalue"
                and str(child.get("for") or "") in visual_attribute_ids
            ):
                parent.remove(child)
                removed_layout_values += 1

    namespace = str(root.tag)[1:].split("}", 1)[0] if str(root.tag).startswith("{") else ""
    if namespace:
        ET.register_namespace("", namespace)
    ET.register_namespace("viz", "http://gexf.net/1.3/viz")
    tree.write(destination, encoding="utf-8", xml_declaration=True)
    return {
        "source_target": str(source),
        "opened_target": str(destination),
        "plain_initial_graph": True,
        "removed_visual_elements": removed_visual_elements,
        "removed_layout_attributes": removed_layout_attributes,
        "removed_layout_values": removed_layout_values,
        "case_id": metadata.get("case_id", ""),
        "dataset_key": metadata.get("dataset_key", ""),
        "variant": metadata.get("variant", ""),
    }


def apply_gephi_case_visualization_defaults(
    procedure: dict[str, Any],
    target: str | Path,
) -> dict[str, Any]:
    """Add interaction behavior without pre-configuring the case visualization."""

    metadata = gephi_case_metadata_for_path(target)
    if metadata.get("relation_model") != "multiplex_citations":
        return procedure
    commands = procedure.setdefault("commands", [])
    interaction_defaults = {
        "auto_select_neighbors": True,
        "cross_partition_focus": True,
        "lighten_non_selected_auto": True,
        "hide_non_selected_edges": False,
        "edge_selection_color": False,
        "node_label_color_mode": "SELF",
        "node_label_rgba": -12434878,  # Opaque #424242, independent of node fill.
        "node_label_font_size": 16.0,
        "node_label_font_bold": False,
        "show_node_labels": False,
        "hide_non_selected_node_labels": True,
        "priority_node_labels": True,
        "avoid_node_label_overlap": True,
        "node_label_fit_to_node_size": False,
        "semantic_legend_enabled": False,
    }
    existing_visualization = next(
        (
            command["payload"]["visualization"]
            for command in commands
            if command.get("type") == "apply_configuration"
            and isinstance(command.get("payload"), dict)
            and isinstance(command["payload"].get("visualization"), dict)
        ),
        None,
    )
    if existing_visualization is not None:
        for key, value in interaction_defaults.items():
            existing_visualization.setdefault(key, value)
        # Older captured setups forced dark selection edges. Keep the current
        # interaction presentation even when reusing those historical settings.
        for key in ("edge_selection_color", "node_label_color_mode", "node_label_rgba"):
            existing_visualization[key] = interaction_defaults[key]
    else:
        procedure_id = str(
            procedure.get("procedure_id") or f"GP-{uuid4().hex[:12]}"
        )
        step_id = f"{procedure_id}-case-visualization"
        procedure.setdefault("steps", []).insert(
            0,
            {
                "step_id": step_id,
                "operation": "enable_case_interactions",
                "status": "queued",
                "automated": True,
                "components": ["interaction"],
                "completion_evidence": [],
            },
        )
        commands.insert(
            0,
            {
                "command_id": f"GC-{uuid4().hex[:12]}",
                "type": "apply_configuration",
                "procedure_step_id": step_id,
                "payload": {
                    "visualization": interaction_defaults,
                },
            },
        )
    return procedure


def subgraph_metrics(
    graph: dict[str, Any],
    selected_node_ids: list[str],
    *,
    node_family_scope: str = "mixed",
) -> dict[str, Any]:
    graph = normalize_graph_payload(graph)
    nodes = graph.get("nodes") or {}
    edges = graph.get("edges") or {}
    eligible_nodes = {
        node_id
        for node_id, node in nodes.items()
        if node_family_scope == "mixed"
        or gephi_node_family(str(node_id), node) == node_family_scope
    }
    selected = {
        str(value)
        for value in selected_node_ids
        if str(value) in eligible_nodes
    }
    internal_edges = []
    boundary_edges = []
    internal_pairs: set[tuple[str, str]] = set()
    self_loop_count = 0
    eligible_edge_count = 0
    internal_degree = {node_id: 0 for node_id in selected}
    boundary_degree = {node_id: 0 for node_id in selected}
    for edge in edges.values():
        source = str(edge.get("source") or "")
        target = str(edge.get("target") or "")
        if source not in eligible_nodes or target not in eligible_nodes:
            continue
        eligible_edge_count += 1
        source_selected = source in selected
        target_selected = target in selected
        if source_selected and target_selected:
            internal_edges.append(edge)
            if source == target:
                self_loop_count += 1
            else:
                directed = edge.get("directed") is True or str(
                    edge.get("directed") or ""
                ).lower() in {"true", "1", "yes"}
                internal_pairs.add(
                    (source, target) if directed else tuple(sorted((source, target)))
                )
            internal_degree[source] = internal_degree.get(source, 0) + 1
            internal_degree[target] = internal_degree.get(target, 0) + 1
        elif source_selected or target_selected:
            boundary_edges.append(edge)
            selected_id = source if source_selected else target
            boundary_degree[selected_id] = boundary_degree.get(selected_id, 0) + 1
    node_count = len(selected)
    directed_graph = any(
        edge.get("directed") is True
        or str(edge.get("directed") or "").lower() in {"true", "1", "yes"}
        for edge in edges.values()
    )
    possible_pairs = (
        node_count * (node_count - 1)
        if directed_graph
        else node_count * (node_count - 1) / 2
    )
    density = (
        len(internal_pairs) / possible_pairs
        if possible_pairs
        else 0.0
    )
    labels = {
        node_id: str((nodes.get(node_id) or {}).get("label") or node_id)
        for node_id in selected
    }
    top_internal = sorted(selected, key=lambda node_id: (-internal_degree.get(node_id, 0), node_id))[:8]
    bridge_nodes = sorted(selected, key=lambda node_id: (-boundary_degree.get(node_id, 0), node_id))
    bridge_nodes = [node_id for node_id in bridge_nodes if boundary_degree.get(node_id, 0) > 0][:8]
    community_keys = {"community", "cluster", "modularity_class", "modularity class", "topic"}
    attribute_distributions: dict[str, dict[str, int]] = {}
    for node_id in selected:
        attrs = (nodes.get(node_id) or {}).get("attributes")
        if not isinstance(attrs, dict):
            continue
        for key, value in attrs.items():
            if str(key).lower() in community_keys and str(value):
                distribution = attribute_distributions.setdefault(str(key), {})
                distribution[str(value)] = distribution.get(str(value), 0) + 1
    return {
        "selected_node_count": node_count,
        "internal_edge_count": len(internal_edges),
        "unique_internal_pair_count": len(internal_pairs),
        "self_loop_count": self_loop_count,
        "parallel_internal_edge_count": max(
            0,
            len(internal_edges) - self_loop_count - len(internal_pairs),
        ),
        "boundary_edge_count": len(boundary_edges),
        "density": round(density, 4),
        "density_mode": "directed" if directed_graph else "undirected",
        "whole_graph_node_count": len(eligible_nodes),
        "whole_graph_edge_count": eligible_edge_count,
        "selected_node_ratio": (
            round(node_count / len(eligible_nodes), 4) if eligible_nodes else 0.0
        ),
        "node_family_scope": node_family_scope,
        "top_internal_nodes": [
            {"node_id": node_id, "label": labels[node_id], "internal_degree": internal_degree.get(node_id, 0)}
            for node_id in top_internal
        ],
        "bridge_nodes": [
            {"node_id": node_id, "label": labels[node_id], "boundary_edges": boundary_degree.get(node_id, 0)}
            for node_id in bridge_nodes
        ],
        "internal_edge_ids": [str(edge.get("id") or "") for edge in internal_edges],
        "boundary_edge_ids": [str(edge.get("id") or "") for edge in boundary_edges],
        "community_attribute_distributions": attribute_distributions,
        "community_detection_status": (
            "used_existing_attributes" if attribute_distributions else "not_run"
        ),
        "domain_profile": science_technology_profile(graph, selected),
    }


def build_structural_subset_profile(
    observation: dict[str, Any],
    sequence: int,
) -> dict[str, Any] | None:
    metrics = observation.get("metrics") or {}
    selected_nodes = int(metrics.get("selected_node_count") or 0)
    if selected_nodes <= 0:
        return None
    internal_edges = int(metrics.get("internal_edge_count") or 0)
    boundary_edges = int(metrics.get("boundary_edge_count") or 0)
    incident_edges = internal_edges + boundary_edges
    denominator = 2 * internal_edges + boundary_edges
    structural_metrics = {
        "selected_node_count": selected_nodes,
        "selected_node_ratio": round(
            float(metrics.get("selected_node_ratio") or 0.0),
            4,
        ),
        "internal_edge_count": internal_edges,
        "boundary_edge_count": boundary_edges,
        "density": round(float(metrics.get("density") or 0.0), 4),
        "internal_average_degree": round(
            (2 * internal_edges) / selected_nodes,
            4,
        ),
        "boundary_edge_ratio": round(
            boundary_edges / incident_edges,
            4,
        )
        if incident_edges
        else 0.0,
        "conductance": round(
            boundary_edges / denominator,
            4,
        )
        if denominator
        else 0.0,
        "community_attribute_distributions": (
            metrics.get("community_attribute_distributions") or {}
        ),
        "domain_profile": metrics.get("domain_profile") or {},
    }
    source_id = str(observation.get("observation_id") or f"selection-{sequence}")
    return {
        "profile_id": f"GSP-{hashlib.sha1(source_id.encode('utf-8')).hexdigest()[:12]}",
        "source_observation_id": source_id,
        "sequence": sequence,
        "observed_fact": str(observation.get("observed_fact") or ""),
        "interpretation": str(
            observation.get("structural_interpretation")
            or observation.get("claim")
            or ""
        ),
        "intent": str(
            (observation.get("intent_inference") or {}).get("label")
            if isinstance(observation.get("intent_inference"), dict)
            else observation.get("inferred_intent")
            or ""
        ),
        "metrics": structural_metrics,
        "evidence_event_ids": [
            str(value) for value in observation.get("evidence_event_ids") or []
        ],
        "artifact_refs": [
            str(value) for value in observation.get("artifact_refs") or []
        ],
        "capture_level": str(observation.get("capture_level") or ""),
        "dataset_bound_values_removed": [
            "node_ids",
            "edge_ids",
            "coordinates",
            "node_labels",
        ],
    }


def _structural_candidate_groups(
    graph: dict[str, Any],
    *,
    max_groups: int = 200,
) -> list[dict[str, Any]]:
    graph = normalize_graph_payload(graph)
    nodes = graph.get("nodes") or {}
    edges = graph.get("edges") or {}
    community_markers = {
        "community",
        "cluster",
        "modularity_class",
        "modularity class",
        "topic",
    }
    attribute_groups: dict[tuple[str, str], set[str]] = {}
    for node_id, node in nodes.items():
        attributes = node.get("attributes") or {}
        if not isinstance(attributes, dict):
            continue
        for key, value in attributes.items():
            if str(key).casefold() in community_markers and str(value):
                attribute_groups.setdefault((str(key), str(value)), set()).add(
                    str(node_id)
                )
    candidates = [
        {
            "candidate_id": f"attribute:{key}:{value}",
            "grouping": "captured_attribute",
            "grouping_key": key,
            "label": value,
            "node_ids": sorted(members),
        }
        for (key, value), members in attribute_groups.items()
        if len(members) >= 2 and len(members) < len(nodes)
    ]
    if candidates:
        candidates.sort(key=lambda item: (-len(item["node_ids"]), item["candidate_id"]))
        return candidates[:max_groups]

    adjacency: dict[str, set[str]] = {str(node_id): set() for node_id in nodes}
    for edge in edges.values():
        source = str(edge.get("source") or "")
        target = str(edge.get("target") or "")
        if source in adjacency and target in adjacency and source != target:
            adjacency[source].add(target)
            adjacency[target].add(source)
    remaining = set(adjacency)
    components: list[list[str]] = []
    while remaining:
        seed = min(remaining)
        remaining.remove(seed)
        stack = [seed]
        component = []
        while stack:
            current = stack.pop()
            component.append(current)
            for neighbor in adjacency[current]:
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    stack.append(neighbor)
        if len(component) >= 2 and len(component) < len(nodes):
            components.append(sorted(component))
    components.sort(key=lambda item: (-len(item), item[0]))
    return [
        {
            "candidate_id": f"component:{index:04d}",
            "grouping": "connected_component",
            "grouping_key": "component",
            "label": f"Connected component {index}",
            "node_ids": component,
        }
        for index, component in enumerate(components[:max_groups], start=1)
    ]


def match_structural_analogues(
    graph: dict[str, Any],
    reference_profile: dict[str, Any] | None,
    *,
    max_candidates: int = 5,
) -> dict[str, Any]:
    if not reference_profile:
        return {
            "status": "missing_reference_subset",
            "candidates": [],
            "boundary": "A captured historical subset profile is required.",
        }
    reference_metrics = reference_profile.get("metrics") or {}
    metric_weights = {
        "selected_node_ratio": 0.25,
        "density": 0.25,
        "boundary_edge_ratio": 0.20,
        "conductance": 0.20,
        "internal_average_degree": 0.10,
    }
    if not any(metric in reference_metrics for metric in metric_weights):
        return {
            "status": "invalid_reference_subset",
            "candidates": [],
            "boundary": "The historical subset has no comparable structural metrics.",
        }
    scored = []
    for candidate in _structural_candidate_groups(graph):
        metrics = subgraph_metrics(graph, candidate["node_ids"])
        profile = build_structural_subset_profile(
            {
                "observation_id": candidate["candidate_id"],
                "metrics": metrics,
                "capture_level": "derived_current_graph_candidate",
            },
            1,
        )
        candidate_metrics = (profile or {}).get("metrics") or {}
        distance = 0.0
        used_weight = 0.0
        differences = {}
        for metric, weight in metric_weights.items():
            if metric not in reference_metrics or metric not in candidate_metrics:
                continue
            reference_value = float(reference_metrics.get(metric) or 0.0)
            candidate_value = float(candidate_metrics.get(metric) or 0.0)
            if metric == "internal_average_degree":
                difference = abs(candidate_value - reference_value) / max(
                    abs(candidate_value),
                    abs(reference_value),
                    1.0,
                )
            else:
                difference = min(1.0, abs(candidate_value - reference_value))
            distance += weight * difference
            used_weight += weight
            differences[metric] = round(difference, 4)
        normalized_distance = distance / used_weight if used_weight else 1.0
        scored.append(
            {
                **candidate,
                "similarity": round(max(0.0, 1.0 - normalized_distance), 4),
                "metrics": candidate_metrics,
                "metric_differences": differences,
                "reason": "Ranked by identity-free distance over subset size, density, boundary share, conductance, and internal degree.",
            }
        )
    scored.sort(
        key=lambda item: (-float(item["similarity"]), item["candidate_id"])
    )
    return {
        "status": "ready" if scored else "no_candidate_groups",
        "reference_profile_id": reference_profile.get("profile_id", ""),
        "metric_weights": metric_weights,
        "candidates": scored[:max_candidates],
        "boundary": (
            "Matching uses structural statistics only. Historical node IDs, "
            "coordinates, labels, and domain identities are never transferred."
        ),
    }


def select_task_relevant_subset_profile(
    profiles: list[dict[str, Any]],
    request: str,
    *,
    prefer_latest: bool,
) -> dict[str, Any] | None:
    if not profiles:
        return None
    scored = []
    total = len(profiles)
    for index, profile in enumerate(profiles):
        semantic_text = " ".join(
            [
                str(profile.get("observed_fact") or ""),
                str(profile.get("interpretation") or ""),
                str(profile.get("intent") or ""),
            ]
        )
        semantic_score = semantic_similarity(request, semantic_text)
        recency_score = (index + 1) / total
        score = semantic_score * 0.7 + recency_score * (
            0.3 if prefer_latest else 0.1
        )
        scored.append((score, index, profile, semantic_score, recency_score))
    score, _, selected, semantic_score, recency_score = max(
        scored,
        key=lambda item: (item[0], item[1]),
    )
    return {
        **selected,
        "selection_reasoning": {
            "score": round(score, 4),
            "semantic_similarity": semantic_score,
            "recency": round(recency_score, 4),
            "policy": (
                "Prefer the latest current-session selection."
                if prefer_latest
                else "Select the historical subset most relevant to the follow-up task."
            ),
        },
    }


def subset_profiles_from_history_context(
    context: dict[str, Any],
) -> list[dict[str, Any]]:
    insight = context.get("insight_context") or {}
    existing = [
        profile
        for profile in insight.get("selected_subset_profiles") or []
        if isinstance(profile, dict)
    ]
    if existing:
        return existing
    migrated = []
    for sequence, claim in enumerate(insight.get("claims") or [], start=1):
        if not isinstance(claim, dict):
            continue
        metrics = claim.get("metrics") or {}
        if not metrics.get("selected_node_count"):
            continue
        profile = build_structural_subset_profile(
            {
                "observation_id": claim.get("observation_id", ""),
                "observed_fact": claim.get("observed_fact", ""),
                "structural_interpretation": claim.get("interpretation", ""),
                "metrics": metrics,
                "artifact_refs": claim.get("artifact_refs") or [],
                "capture_level": "migrated_historical_selection",
            },
            sequence,
        )
        if profile:
            migrated.append(profile)
    return migrated


def task_scoped_subset_profiles_from_session(
    session: dict[str, Any],
    node_family_scope: str,
) -> list[dict[str, Any]]:
    """Recompute captured selection profiles without changing their raw read-back."""
    graph = _session_graph(session)
    if not graph:
        return []
    profiles = []
    for sequence, observation in enumerate(
        session.get("semantic_observations") or [],
        start=1,
    ):
        if observation.get("observation_type") != "selection":
            continue
        raw_ids = [str(value) for value in observation.get("node_ids") or []]
        filtered_ids = filter_gephi_node_ids(graph, raw_ids, node_family_scope)
        if not filtered_ids:
            continue
        scoped_observation = {
            **observation,
            "metrics": subgraph_metrics(
                graph,
                filtered_ids,
                node_family_scope=node_family_scope,
            ),
        }
        profile = build_structural_subset_profile(scoped_observation, sequence)
        if profile:
            profile["node_type_filter"] = {
                "scope": node_family_scope,
                "raw_selected_node_count": len(raw_ids),
                "filtered_selected_node_count": len(filtered_ids),
            }
            profiles.append(profile)
    return profiles


def session_for_history_record(record: dict[str, Any]) -> dict[str, Any]:
    session_path = Path(str(record.get("session_path") or "")).expanduser()
    session = read_json_object(session_path) if str(session_path) else {}
    return session if session else {}


def graph_from_history_record(record: dict[str, Any]) -> dict[str, Any]:
    session = session_for_history_record(record)
    graph = _session_graph(session) if session else {}
    if graph:
        return graph
    target = Path(
        str(record.get("target") or (record.get("dataset") or {}).get("path") or "")
    ).expanduser()
    if target.suffix.casefold() == ".gexf" and target.exists():
        try:
            return parse_gexf(target)
        except (OSError, ET.ParseError):
            return {}
    return {}


def build_selected_subset_comparison(
    reference_profile: dict[str, Any] | None,
    current_profile: dict[str, Any] | None,
    reference_label: str,
    current_label: str,
) -> dict[str, Any]:
    if not reference_profile or not current_profile:
        return {
            "status": "awaiting_current_selection"
            if reference_profile and not current_profile
            else "missing_reference_subset"
            if current_profile and not reference_profile
            else "insufficient",
            "reference_profile": reference_profile or {},
            "current_profile": current_profile or {},
            "claims": [],
            "boundary": (
                "A structural subset must be captured in both sessions before "
                "subset-level comparison is generated."
            ),
        }
    reference_metrics = reference_profile.get("metrics") or {}
    current_metrics = current_profile.get("metrics") or {}
    comparable_metrics = {
        "selected_node_ratio": "relative subset size",
        "density": "internal density",
        "internal_average_degree": "internal average degree",
        "boundary_edge_ratio": "boundary-edge share",
        "conductance": "conductance",
    }
    claims = []
    rows = []
    for metric, display in comparable_metrics.items():
        if metric not in reference_metrics or metric not in current_metrics:
            continue
        reference_value = float(reference_metrics.get(metric) or 0.0)
        current_value = float(current_metrics.get(metric) or 0.0)
        difference = current_value - reference_value
        direction = (
            "higher"
            if difference > 1e-9
            else "lower"
            if difference < -1e-9
            else "equal"
        )
        rows.append(
            {
                "metric": metric,
                "display": display,
                "reference_value": reference_value,
                "current_value": current_value,
                "difference": round(difference, 6),
            }
        )
        claims.append(
            {
                "claim": (
                    f"The selected subset in {current_label} has {direction} "
                    f"{display} than the historical subset in {reference_label} "
                    f"({current_value:.4f} vs {reference_value:.4f})."
                ),
                "metric": metric,
                "reference_value": reference_value,
                "current_value": current_value,
                "difference": round(difference, 6),
                "reference_profile_id": reference_profile.get("profile_id", ""),
                "current_profile_id": current_profile.get("profile_id", ""),
                "evidence_type": "captured_selection_structural_profile",
            }
        )
    return {
        "status": "ready",
        "reference_label": reference_label,
        "current_label": current_label,
        "reference_profile": reference_profile,
        "current_profile": current_profile,
        "metrics": rows,
        "claims": claims,
        "boundary": (
            "Subset profiles exclude node identities and coordinates. Claims "
            "describe structural differences, not domain meaning or causality."
        ),
    }


def advanced_graph_metrics(graph: dict[str, Any]) -> dict[str, Any]:
    graph = normalize_graph_payload(graph)
    nodes = graph.get("nodes") or {}
    edges = graph.get("edges") or {}
    node_ids = sorted(str(value) for value in nodes)
    adjacency: dict[str, set[str]] = {node_id: set() for node_id in node_ids}
    weighted_degree = {node_id: 0.0 for node_id in node_ids}
    valid_edges: list[tuple[str, str, float]] = []
    for edge in edges.values():
        source = str(edge.get("source") or "")
        target = str(edge.get("target") or "")
        if source not in adjacency or target not in adjacency or source == target:
            continue
        try:
            weight = float(edge.get("weight") or 1.0)
        except (TypeError, ValueError):
            weight = 1.0
        adjacency[source].add(target)
        adjacency[target].add(source)
        weighted_degree[source] += weight
        weighted_degree[target] += weight
        valid_edges.append((source, target, weight))
    degrees = {node_id: len(neighbors) for node_id, neighbors in adjacency.items()}
    components: list[list[str]] = []
    remaining = set(node_ids)
    while remaining:
        seed = min(remaining)
        stack = [seed]
        component: list[str] = []
        remaining.remove(seed)
        while stack:
            current = stack.pop()
            component.append(current)
            for neighbor in adjacency[current]:
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    stack.append(neighbor)
        components.append(sorted(component))
    local_clustering: dict[str, float] = {}
    for node_id, neighbors in adjacency.items():
        neighbor_list = sorted(neighbors)
        possible = len(neighbor_list) * (len(neighbor_list) - 1) / 2
        linked = 0
        for index, left in enumerate(neighbor_list):
            for right in neighbor_list[index + 1 :]:
                if right in adjacency[left]:
                    linked += 1
        local_clustering[node_id] = linked / possible if possible else 0.0
    degree_pairs = [
        (degrees[source], degrees[target])
        for source, target, _ in valid_edges
    ]
    assortativity = _pearson_correlation(
        [float(left) for left, _ in degree_pairs],
        [float(right) for _, right in degree_pairs],
    )
    node_count = len(node_ids)
    raw_edge_count = len(edges)
    structural_edge_count = len(valid_edges)
    max_degree = max(degrees.values(), default=0)
    centralization_denominator = (node_count - 1) * (node_count - 2)
    degree_centralization = (
        sum(max_degree - value for value in degrees.values())
        / centralization_denominator
        if centralization_denominator > 0
        else 0.0
    )
    community_key = ""
    community_markers = {
        "community",
        "cluster",
        "modularity_class",
        "modularity class",
        "topic",
    }
    for node in nodes.values():
        attributes = node.get("attributes") or {}
        for key in attributes:
            if str(key).casefold() in community_markers:
                community_key = str(key)
                break
        if community_key:
            break
    memberships: dict[str, str] = {}
    if community_key:
        for node_id, node in nodes.items():
            value = str((node.get("attributes") or {}).get(community_key) or "")
            if value:
                memberships[str(node_id)] = value
    community_profiles: list[dict[str, Any]] = []
    if memberships:
        groups: dict[str, set[str]] = {}
        for node_id, community in memberships.items():
            groups.setdefault(community, set()).add(node_id)
        for community, members in groups.items():
            internal = 0
            boundary = 0
            for source, target, _ in valid_edges:
                source_inside = source in members
                target_inside = target in members
                if source_inside and target_inside:
                    internal += 1
                elif source_inside or target_inside:
                    boundary += 1
            possible = len(members) * (len(members) - 1) / 2
            community_profiles.append(
                {
                    "community": community,
                    "node_count": len(members),
                    "node_ratio": round(len(members) / node_count, 4) if node_count else 0.0,
                    "internal_edge_count": internal,
                    "boundary_edge_count": boundary,
                    "density": round(internal / possible, 4) if possible else 0.0,
                    "conductance": round(
                        boundary / (2 * internal + boundary),
                        4,
                    )
                    if internal or boundary
                    else 0.0,
                }
            )
        community_profiles.sort(
            key=lambda item: (-item["node_count"], str(item["community"]))
        )
    cross_community_edges = sum(
        1
        for source, target, _ in valid_edges
        if source in memberships
        and target in memberships
        and memberships[source] != memberships[target]
    )
    top_nodes = sorted(
        node_ids,
        key=lambda node_id: (-degrees[node_id], node_id),
    )[:10]
    return {
        "node_count": node_count,
        "edge_count": raw_edge_count,
        "structural_edge_count": structural_edge_count,
        "self_loop_count": raw_edge_count - structural_edge_count,
        "density": round(
            (2 * structural_edge_count) / (node_count * (node_count - 1)),
            6,
        )
        if node_count > 1
        else 0.0,
        "average_degree": round(
            sum(degrees.values()) / node_count,
            4,
        )
        if node_count
        else 0.0,
        "average_weighted_degree": round(
            sum(weighted_degree.values()) / node_count,
            4,
        )
        if node_count
        else 0.0,
        "average_clustering": round(
            sum(local_clustering.values()) / node_count,
            4,
        )
        if node_count
        else 0.0,
        "degree_centralization": round(degree_centralization, 4),
        "degree_assortativity": (
            round(assortativity, 4) if assortativity is not None else None
        ),
        "component_count": len(components),
        "largest_component_ratio": round(
            max((len(component) for component in components), default=0) / node_count,
            4,
        )
        if node_count
        else 0.0,
        "community_attribute": community_key,
        "community_count": len(community_profiles),
        "community_profiles": community_profiles,
        "cross_community_edge_ratio": round(
            cross_community_edges / structural_edge_count,
            4,
        )
        if structural_edge_count
        else 0.0,
        "top_degree_nodes": [
            {
                "node_id": node_id,
                "label": str((nodes[node_id] or {}).get("label") or node_id),
                "degree": degrees[node_id],
                "weighted_degree": round(weighted_degree[node_id], 4),
            }
            for node_id in top_nodes
        ],
        "method": (
            "undirected structural projection of captured workspace; density and "
            "degree exclude self-loops"
        ),
    }


def _pearson_correlation(
    left: list[float],
    right: list[float],
) -> float | None:
    if len(left) < 2 or len(left) != len(right):
        return None
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    numerator = sum(
        (left_value - left_mean) * (right_value - right_mean)
        for left_value, right_value in zip(left, right)
    )
    left_variance = sum((value - left_mean) ** 2 for value in left)
    right_variance = sum((value - right_mean) ** 2 for value in right)
    denominator = math.sqrt(left_variance * right_variance)
    return numerator / denominator if denominator else None


def match_analogous_communities(
    reference_metrics: dict[str, Any],
    current_metrics: dict[str, Any],
) -> list[dict[str, Any]]:
    reference = list(reference_metrics.get("community_profiles") or [])
    current = list(current_metrics.get("community_profiles") or [])
    candidates: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
    for reference_community in reference:
        for current_community in current:
            differences = [
                abs(
                    float(reference_community.get(field) or 0.0)
                    - float(current_community.get(field) or 0.0)
                )
                for field in ("node_ratio", "density", "conductance")
            ]
            score = max(0.0, 1.0 - sum(differences) / len(differences))
            candidates.append((score, reference_community, current_community))
    matches: list[dict[str, Any]] = []
    used_reference: set[str] = set()
    used_current: set[str] = set()
    for score, reference_community, current_community in sorted(
        candidates,
        key=lambda item: item[0],
        reverse=True,
    ):
        reference_id = str(reference_community.get("community") or "")
        current_id = str(current_community.get("community") or "")
        if reference_id in used_reference or current_id in used_current:
            continue
        used_reference.add(reference_id)
        used_current.add(current_id)
        matches.append(
            {
                "reference_community": reference_id,
                "current_community": current_id,
                "similarity": round(score, 4),
                "basis": ["node_ratio", "density", "conductance"],
                "reference_metrics": reference_community,
                "current_metrics": current_community,
            }
        )
    return matches


def build_scientific_graph_comparison(
    reference_metrics: dict[str, Any],
    current_metrics: dict[str, Any],
    reference_label: str,
    current_label: str,
) -> dict[str, Any]:
    claims: list[dict[str, Any]] = []
    comparisons = {
        "density": "network density",
        "average_clustering": "average local clustering",
        "degree_centralization": "degree centralization",
        "cross_community_edge_ratio": "cross-community edge share",
        "largest_component_ratio": "largest-component share",
    }
    for metric, display in comparisons.items():
        if metric not in reference_metrics or metric not in current_metrics:
            continue
        reference_value = float(reference_metrics.get(metric) or 0.0)
        current_value = float(current_metrics.get(metric) or 0.0)
        difference = current_value - reference_value
        direction = "higher" if difference > 0 else "lower" if difference < 0 else "equal"
        claims.append(
            {
                "claim": (
                    f"{current_label} has {direction} {display} than {reference_label} "
                    f"({current_value:.4f} vs {reference_value:.4f})."
                ),
                "metric": metric,
                "reference_value": reference_value,
                "current_value": current_value,
                "difference": round(difference, 6),
                "evidence_type": "captured_graph_metric",
            }
        )
    return {
        "claims": claims,
        "analogous_communities": match_analogous_communities(
            reference_metrics,
            current_metrics,
        ),
        "boundary": (
            "Claims describe captured structural differences. They do not establish "
            "causal or substantive domain explanations without user interpretation."
        ),
    }


def compare_science_technology_profiles(
    reference_profile: dict[str, Any],
    current_profile: dict[str, Any],
    reference_label: str,
    current_label: str,
) -> dict[str, Any]:
    if (
        reference_profile.get("status") != "ready"
        or current_profile.get("status") != "ready"
    ):
        return {
            "status": "insufficient",
            "claims": [],
            "metrics": [],
            "boundary": (
                "Both datasets need a captured science-topic to CPC-group "
                "profile before domain comparison."
            ),
        }

    metrics: list[dict[str, Any]] = []
    for category, share_key, top_key in (
        ("science_topic", "science_topic_shares", "science_topics"),
        ("technology_area", "technology_area_shares", "technology_areas"),
    ):
        reference_shares = reference_profile.get(share_key) or {}
        current_shares = current_profile.get(share_key) or {}
        reference_values = {
            str(item.get("key") or ""): item
            for item in reference_profile.get(top_key) or []
        }
        current_values = {
            str(item.get("key") or ""): item
            for item in current_profile.get(top_key) or []
        }
        for value_key in sorted(
            set(reference_shares) | set(current_shares),
            key=lambda value: (
                -max(
                    float(reference_shares.get(value) or 0.0),
                    float(current_shares.get(value) or 0.0),
                ),
                value,
            ),
        )[:8]:
            reference_share = float(reference_shares.get(value_key) or 0.0)
            current_share = float(current_shares.get(value_key) or 0.0)
            label = str(
                (current_values.get(value_key) or reference_values.get(value_key) or {}).get(
                    "label"
                )
                or (current_profile.get("technology_labels") or {}).get(value_key)
                or (reference_profile.get("technology_labels") or {}).get(value_key)
                or value_key
            )
            metrics.append(
                {
                    "category": category,
                    "key": value_key,
                    "label": label,
                    "reference_value": round(reference_share, 6),
                    "current_value": round(current_share, 6),
                    "difference": round(current_share - reference_share, 6),
                }
            )
    strongest_differences = sorted(
        metrics,
        key=lambda item: (-abs(float(item["difference"])), item["label"]),
    )[:6]
    claims = []
    for item in strongest_differences:
        direction = "higher" if item["difference"] > 0 else "lower"
        claims.append(
            {
                "claim": (
                    f"{current_label} has a {direction} captured "
                    f"{item['category'].replace('_', ' ')} share for "
                    f"{item['label']} than {reference_label} "
                    f"({item['current_value']:.1%} vs "
                    f"{item['reference_value']:.1%})."
                ),
                "metric": f"{item['category']}:{item['key']}",
                "reference_value": item["reference_value"],
                "current_value": item["current_value"],
                "difference": item["difference"],
                "evidence_type": "fractional_paper_patent_edge_share",
            }
        )
    return {
        "status": "ready",
        "claims": claims,
        "metrics": metrics,
        "reference_top_connections": reference_profile.get("top_connections") or [],
        "current_top_connections": current_profile.get("top_connections") or [],
        "boundary": (
            "The comparison is descriptive and normalized within each "
            "captured university graph. It does not establish causal impact "
            "or compare absolute publication volume."
        ),
    }


def compare_multiplex_citation_profiles(
    reference_profile: dict[str, Any],
    current_profile: dict[str, Any],
    reference_label: str,
    current_label: str,
) -> dict[str, Any]:
    if (
        reference_profile.get("status") != "ready"
        or current_profile.get("status") != "ready"
    ):
        return {
            "status": "insufficient",
            "metrics": [],
            "claims": [],
            "boundary": "Both datasets need typed citation relations.",
        }
    metrics = []
    claims = []
    labels = {
        "paper_paper": "paper-to-paper citation density",
        "patent_paper": "patent-to-paper citation density",
        "patent_patent": "patent-to-patent citation density",
    }
    for relation, display in labels.items():
        reference_item = (
            reference_profile.get("relations") or {}
        ).get(relation) or {}
        current_item = (
            current_profile.get("relations") or {}
        ).get(relation) or {}
        reference_value = float(reference_item.get("density") or 0.0)
        current_value = float(current_item.get("density") or 0.0)
        difference = current_value - reference_value
        metric = {
            "relation": relation,
            "display": display,
            "reference_value": reference_value,
            "current_value": current_value,
            "difference": round(difference, 8),
            "reference_edge_count": int(reference_item.get("edge_count") or 0),
            "current_edge_count": int(current_item.get("edge_count") or 0),
        }
        metrics.append(metric)
        direction = "higher" if difference > 0 else "lower" if difference < 0 else "equal"
        claims.append(
            {
                "claim": (
                    f"{current_label} has {direction} {display} than "
                    f"{reference_label} ({current_value:.6f} vs "
                    f"{reference_value:.6f})."
                ),
                "metric": f"citation_density:{relation}",
                "reference_value": reference_value,
                "current_value": current_value,
                "difference": round(difference, 8),
                "evidence_type": "typed_citation_relation",
            }
        )
    return {
        "status": "ready",
        "metrics": metrics,
        "claims": claims,
        "boundary": (
            "Densities are normalized independently by possible directed "
            "pairs in each relation, preventing the largest citation class "
            "from dominating the comparison."
        ),
    }


def build_gephi_semantic_observations(
    canonical_events: list[dict[str, Any]],
    after: dict[str, Any],
    target: str,
    workspace_snapshot: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    observations: list[dict[str, Any]] = []
    observation_sequence = 0
    graph, graph_source = graph_for_gephi_readback(after, target, workspace_snapshot)

    def add(
        observed_fact: str,
        structural_interpretation: str,
        intent: str,
        *,
        event: dict[str, Any] | None = None,
        nodes: list[str] | None = None,
        edges: list[str] | None = None,
        confidence: float = 0.8,
        intent_confidence: float = 0.65,
        alternatives: list[str] | None = None,
        source: str = "interaction",
        refs: list[str] | None = None,
        observation_type: str = "graph_state",
        metrics: dict[str, Any] | None = None,
    ) -> None:
        nonlocal observation_sequence
        observation_sequence += 1
        base_id = f"GO-{observation_sequence:04d}"
        event_ids = [str(event.get("event_id"))] if event and event.get("event_id") else []
        artifact_refs = refs or list((event or {}).get("artifact_refs") or [])
        entity_refs = [*(nodes or []), *(edges or [])]
        common = {
            "node_ids": nodes or [],
            "edge_ids": edges or [],
            "evidence_event_ids": event_ids,
            "source_action": str((event or {}).get("action") or ""),
            "capture_level": str((event or {}).get("capture_level") or "artifact_snapshot"),
            "event_timestamp": str((event or {}).get("timestamp") or ""),
            "metrics": metrics or {},
            "source": source,
        }
        descriptive = semantic_observation(
            f"{base_id}-D",
            "descriptive",
            observed_fact,
            entity_refs=entity_refs,
            artifact_refs=artifact_refs,
            event_ids=event_ids,
            source_basis="bridge_event" if event else "artifact_state",
            confidence=confidence,
            observation_type=observation_type,
            observed_fact=observed_fact,
            claim=observed_fact,
            **common,
        )
        inferred = semantic_observation(
            f"{base_id}-I",
            "inferred",
            structural_interpretation,
            entity_refs=entity_refs,
            artifact_refs=artifact_refs,
            event_ids=event_ids,
            source_basis="algorithmic_graph_interpretation",
            confidence=intent_confidence,
            uncertainty=alternatives or [],
            alternatives=alternatives or [],
            derived_from=[descriptive["observation_id"]],
            observation_type=f"{observation_type}_interpretation",
            semantic_role="task_interpretation",
            structural_interpretation=structural_interpretation,
            intent_inference={
                "label": intent,
                "basis": "inferred from Gephi descriptive observations",
                "confidence": intent_confidence,
                "alternatives": alternatives or [],
            },
            claim=structural_interpretation,
            inferred_intent=intent,
            **common,
        )
        observations.extend([descriptive, inferred])

    for event in canonical_events:
        action = str(event.get("action") or "")
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else event
        if action in {"citation_focus_locked", "citation_focus_switched"}:
            focus_id = str(
                payload.get("node_id")
                or event.get("node_id")
                or next(
                    iter(payload.get("node_ids") or event.get("node_ids") or []),
                    "",
                )
            )
            if not focus_id:
                continue
            graph_node = (graph.get("nodes") or {}).get(focus_id) or {}
            label = str(
                payload.get("node_label")
                or event.get("node_label")
                or graph_node.get("label")
                or focus_id
            )
            node_type = str(
                payload.get("node_type")
                or event.get("node_type")
                or graph_node.get("node_type")
                or (graph_node.get("attributes") or {}).get("node_type")
                or "unknown"
            )
            metrics = subgraph_metrics(graph, [focus_id])
            metrics.update(
                {
                    "focus_node_id": focus_id,
                    "focus_node_label": label,
                    "focus_node_type": node_type,
                    "neighbor_count": int(
                        payload.get("neighbor_count")
                        or event.get("neighbor_count")
                        or 0
                    ),
                    "connector_count": int(
                        payload.get("connector_count")
                        or event.get("connector_count")
                        or 0
                    ),
                }
            )
            add(
                f"The user clicked and locked node '{label}' ({focus_id}) in Gephi.",
                (
                    f"The current focus is a {node_type} node with "
                    f"{metrics['neighbor_count']} neighboring node(s) and "
                    f"{metrics['connector_count']} connector(s)."
                ),
                "inspect the clicked node and its citation neighborhood",
                event=event,
                nodes=[focus_id],
                edges=metrics.get("boundary_edge_ids", []),
                confidence=0.99,
                intent_confidence=0.92,
                alternatives=[
                    "The click may establish visual focus without requesting analysis."
                ],
                observation_type="selection",
                metrics=metrics,
            )
        elif action == "citation_focus_unlocked":
            focus_id = str(payload.get("node_id") or event.get("node_id") or "")
            add(
                "The user cleared the locked Gephi node focus.",
                "No clicked-node focus remains active for follow-up grounding.",
                "return to the full graph view",
                event=event,
                nodes=[],
                confidence=0.99,
                intent_confidence=0.9,
                observation_type="selection_clear",
                metrics={"cleared_node_id": focus_id},
            )
        elif action == "selection_changed":
            node_ids = [str(value) for value in payload.get("node_ids") or event.get("node_ids") or []]
            labels = payload.get("node_labels") or event.get("node_labels") or {}
            label_values = [str(labels.get(node_id) or node_id) for node_id in node_ids[:8]]
            mode = str(
                payload.get("selection_mode")
                or event.get("selection_mode")
                or payload.get("mode")
                or event.get("mode")
                or "unknown"
            )
            metrics = subgraph_metrics(graph, node_ids)
            event_subgraph = payload.get("subgraph") if isinstance(payload.get("subgraph"), dict) else {}
            for key in ("node_count", "internal_edge_count", "boundary_edge_count"):
                if key in event_subgraph:
                    metric_key = "selected_node_count" if key == "node_count" else key
                    metrics[metric_key] = int(event_subgraph.get(key) or 0)
            focus_context = (
                payload.get("focus_context")
                if isinstance(payload.get("focus_context"), dict)
                else {}
            )
            if focus_context:
                metrics["focus_node_metrics"] = list(
                    focus_context.get("focus_node_metrics") or []
                )
                metrics["related_science_topics"] = list(
                    focus_context.get("related_science_topics")
                    or focus_context.get("related_science_fields")
                    or []
                )
                metrics["related_cpc_groups"] = list(
                    focus_context.get("related_cpc_groups")
                    or focus_context.get("related_cpc_subclasses")
                    or []
                )
                metrics["cross_relation_edge_count"] = int(
                    focus_context.get("cross_relation_edge_count") or 0
                )
                metrics["highlighted_node_ids"] = list(
                    focus_context.get("highlighted_node_ids") or []
                )
                metrics["unrelated_elements"] = str(
                    focus_context.get("unrelated_elements") or ""
                )
            metrics["selection_mode"] = mode
            origin = str(payload.get("selection_origin") or event.get("selection_origin") or "unknown")
            metrics["selection_origin"] = origin
            observed = (
                f"Sampled Gephi state contains {len(node_ids)} selected node(s) in {mode} mode"
                f": {', '.join(label_values)}."
                if node_ids
                else "Sampled Gephi state shows that the active node selection was cleared."
            )
            if origin == "click_focus" and len(node_ids) == 1:
                observed = f"The clicked node remains locked: {label_values[0]} ({node_ids[0]}). Highlighted neighbors are presentation context, not a brush selection."
            elif mode == "custom":
                observed += " Custom mode may be set by a plugin; the user's gesture is not established by this mode alone."
            structural = (
                (
                    f"The focus links to {len(metrics['related_science_topics'])} science topic(s) "
                    f"and {len(metrics['related_cpc_groups'])} exact CPC group(s) through "
                    f"{metrics['cross_relation_edge_count']} paper-patent relation edge(s)."
                    if focus_context
                    else f"The selected subgraph has {metrics['internal_edge_count']} internal edge(s), "
                    f"{metrics['boundary_edge_count']} boundary edge(s), and density {metrics['density']}."
                )
                if node_ids
                else "No selected subgraph remains for structural analysis."
            )
            add(
                observed,
                structural,
                (
                    "inspect science-to-technology relationships"
                    if focus_context
                    else "inspect a node subset or possible community"
                ),
                event=event,
                nodes=node_ids,
                edges=metrics.get("internal_edge_ids", []) + metrics.get("boundary_edge_ids", []),
                confidence=0.98,
                intent_confidence=0.7,
                alternatives=[
                    "The selection may be intended for appearance editing rather than community inspection.",
                    "The selection may be temporary or exploratory.",
                ],
                observation_type="selection",
                metrics=metrics,
            )
        elif action == "filter_changed":
            query = str(payload.get("query") or event.get("query") or "")
            filtering = bool(payload.get("filtering", event.get("filtering", False)))
            visible_nodes = int(payload.get("visible_node_count") or event.get("visible_node_count") or 0)
            visible_edges = int(payload.get("visible_edge_count") or event.get("visible_edge_count") or 0)
            filtered_nodes = int(payload.get("filtered_out_node_count") or event.get("filtered_out_node_count") or 0)
            graph_node_count = len(
                graph.get("nodes") if isinstance(graph.get("nodes"), dict) else {}
            )
            if (
                graph_node_count > 0
                and not filtering
                and not query
                and visible_nodes == 0
            ):
                # Gephi emits an empty, unfiltered sample while switching from
                # the initial workspace to the imported graph. It is lifecycle
                # noise, not evidence that the loaded graph became empty.
                continue
            add(
                f"Sampled filter state is '{query or 'none'}' with filtering={filtering}.",
                f"The visible graph contains {visible_nodes} node(s) and {visible_edges} edge(s); {filtered_nodes} node(s) are filtered out.",
                "narrow the visible network",
                event=event,
                confidence=0.94,
                intent_confidence=0.82,
                alternatives=["The filter may be used for temporary inspection rather than defining the intended analysis scope."],
                observation_type="filter",
                metrics={
                    "visible_node_count": visible_nodes,
                    "visible_edge_count": visible_edges,
                    "filtered_out_node_count": filtered_nodes,
                    "properties": payload.get("properties") or {},
                    "query_tree": payload.get("query_tree") or {},
                },
            )
        elif action.startswith("layout"):
            layout = str(payload.get("layout") or event.get("layout") or "layout")
            add(
                f"Gephi emitted '{action}' for layout '{layout}'.",
                f"The graph's spatial arrangement was explored or changed with {layout}.",
                "inspect spatial network structure",
                event=event,
                intent_confidence=0.72,
                alternatives=["The layout may have been run only to improve readability."],
                observation_type="layout",
            )
        elif action.startswith("appearance"):
            add(
                f"Sampled Gephi state detected '{action}'.",
                "Node or edge visual encoding changed.",
                "encode network attributes visually",
                event=event,
                intent_confidence=0.62,
                alternatives=["The visual change may be cosmetic rather than analytically meaningful."],
                observation_type="appearance",
            )

    artifact_path = graph_source
    nodes = graph.get("nodes") if isinstance(graph.get("nodes"), dict) else {}
    edges = graph.get("edges") if isinstance(graph.get("edges"), dict) else {}
    if nodes or edges:
        degree = {str(node_id): 0 for node_id in nodes}
        for edge in edges.values():
            source_id = str(edge.get("source") or "")
            target_id = str(edge.get("target") or "")
            degree[source_id] = degree.get(source_id, 0) + 1
            degree[target_id] = degree.get(target_id, 0) + 1
        ranked = sorted(degree, key=lambda node_id: (-degree[node_id], node_id))[:10]
        labels = {
            node_id: str((nodes.get(node_id) or {}).get("label") or node_id)
            for node_id in ranked
        }
        top = ", ".join(f"{labels[node_id]} ({degree[node_id]})" for node_id in ranked[:5])
        add(
            f"Captured graph state contains {len(nodes)} nodes and {len(edges)} edges.",
            f"Highest-degree nodes in the captured state are: {top or 'none'}.",
            "understand graph scale and structurally prominent nodes",
            nodes=ranked,
            confidence=1.0,
            intent_confidence=0.45,
            alternatives=["Graph-level prominence does not by itself establish user interest."],
            source="artifact",
            refs=[artifact_path],
            observation_type="workspace_snapshot" if workspace_snapshot else "artifact_snapshot",
        )
        domain_profile = science_technology_profile(graph)
        if domain_profile.get("status") == "ready":
            top_connections = domain_profile.get("top_connections") or []
            connection_summary = "; ".join(
                (
                    f"{item.get('science_topic')} -> "
                    f"{item.get('technology')} "
                    f"({float(item.get('share') or 0.0):.1%})"
                )
                for item in top_connections[:3]
            )
            add(
                (
                    "Captured a science-topic to CPC-group graph with "
                    f"{domain_profile.get('science_topic_count', 0)} science "
                    "topics and "
                    f"{domain_profile.get('technology_group_count', 0)} "
                    "exact technology groups."
                ),
                (
                    "Strongest captured science-to-technology links by "
                    f"fractional edge weight: {connection_summary}."
                ),
                "compare how university research connects to patented technology",
                confidence=1.0,
                intent_confidence=0.6,
                alternatives=[
                    "The graph may be used for configuration testing rather than substantive interpretation."
                ],
                source="artifact",
                refs=[artifact_path],
                observation_type="domain_profile",
                metrics={"domain_profile": domain_profile},
            )
        citation_profile = multiplex_citation_profile(graph)
        if citation_profile.get("status") == "ready":
            relation_summary = ", ".join(
                (
                    f"{relation}="
                    f"{(citation_profile.get('relations') or {}).get(relation, {}).get('edge_count', 0)}"
                )
                for relation in citation_profile.get("available_relations") or []
            )
            add(
                f"Captured multiplex citation relations: {relation_summary}.",
                (
                    "The graph contains separately typed within-science, "
                    "cross science-technology, and within-technology citation "
                    "structure where those relations are available."
                ),
                "compare paper-paper, patent-paper, and patent-patent structure",
                confidence=1.0,
                intent_confidence=0.62,
                source="artifact",
                refs=[artifact_path],
                observation_type="citation_profile",
                metrics={"citation_profile": citation_profile},
            )
        community_keys = {"community", "cluster", "modularity_class", "modularity class", "topic"}
        groups: dict[str, list[str]] = {}
        used_key = ""
        for node_id, node in nodes.items():
            attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
            for key, value in attrs.items():
                if str(key).lower() in community_keys and str(value):
                    used_key = str(key)
                    groups.setdefault(str(value), []).append(str(node_id))
                    break
        if groups:
            sizes = ", ".join(f"{name}: {len(ids)}" for name, ids in sorted(groups.items())[:12])
            add(
                f"Captured graph state includes the existing grouping attribute '{used_key}'.",
                f"Existing attribute groups are distributed as {sizes}.",
                "compare existing community assignments",
                nodes=[node_id for ids in groups.values() for node_id in ids],
                confidence=1.0,
                intent_confidence=0.45,
                alternatives=["The attribute may predate the current session and may not reflect the user's current intent."],
                source="artifact",
                refs=[artifact_path],
                observation_type="workspace_snapshot" if workspace_snapshot else "artifact_snapshot",
            )
    return apply_explicit_precedence(observations)


def gephi_operation_family(event: dict[str, Any]) -> str:
    action = str(event.get("action") or event.get("type") or "").lower()
    if action in {"bridge_started", "bridge_stopped", "app_closed", "workspace_closed", "workspace_opened"}:
        return "lifecycle"
    if "checkpoint" in action:
        return "checkpoint"
    if action.startswith("layout") or "layout_configuration" in action:
        return "layout_configuration"
    if action.startswith("filter"):
        return "filter_selection"
    if action == "selection_changed" or any(
        token in action for token in ("citation_focus", "hover", "inspect_selection", "subgraph")
    ):
        return "cluster_exploration"
    if action.startswith("appearance") or any(
        token in action for token in ("apply_colors", "undo_colors", "visual_encoding")
    ):
        return "appearance_editing"
    if action.startswith("export"):
        return "export"
    if any(token in action for token in ("node_added", "node_removed", "edge_added", "edge_removed", "graph_edit")):
        return "graph_editing"
    return "graph_activity"


def gephi_activity_description(family: str, actions: list[str], node_ids: list[str]) -> str:
    labels = {
        "layout_configuration": "Observed a graph layout or configuration sequence.",
        "filter_selection": "Observed graph filtering activity.",
        "cluster_exploration": "Observed node or subgraph exploration activity.",
        "appearance_editing": "Observed graph appearance editing activity.",
        "graph_editing": "Observed graph structure editing activity.",
        "export": "Observed graph export activity.",
        "checkpoint": "Recorded an explicit graph-analysis checkpoint.",
        "lifecycle": "Recorded a Gephi lifecycle transition.",
        "graph_activity": "Observed Gephi graph activity.",
    }
    description = labels.get(family, labels["graph_activity"])
    if node_ids:
        description = f"{description[:-1]} involving {len(node_ids)} node(s)."
    return f"{description} Sequence: {' -> '.join(actions)}" if actions else description


def build_gephi_interaction_episodes(
    canonical_events: list[dict[str, Any]],
    diff: dict[str, Any] | None = None,
    *,
    finalize: bool = True,
) -> list[dict[str, Any]]:
    relevant = [
        event
        for event in canonical_events
        if event.get("source") == "gephi-bridge"
        and event.get("action") != "bridge_warning"
    ]
    if not relevant and not diff:
        return []
    contexts: list[dict[str, Any]] = []
    previous_stable_selection_ids: list[str] = []
    for event in relevant:
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
        action = str(event.get("action") or event.get("type") or "observed")
        family = gephi_operation_family(event)
        node_ids = [
            str(value)
            for value in payload.get("node_ids") or event.get("node_ids") or []
            if value is not None
        ]
        selection_stable = bool(
            action == "selection_changed"
            or action in {"citation_focus_locked", "citation_focus_switched", "citation_focus_framed"}
        ) and "hover" not in action
        context = {
            "event": event,
            "event_id": str(event.get("event_id") or ""),
            "timestamp": str(event.get("timestamp") or ""),
            "action": action,
            "session_id": str(event.get("session_id") or ""),
            "workflow_stage": str(event.get("workflow_stage") or ""),
            "workspace": str(payload.get("workspace") or event.get("workspace") or ""),
            "operation_family": family,
            "identity_scope": "graph",
            "identity": str(event.get("artifact_id") or ""),
            "identity_hard_boundary": True,
            "selection_ids": node_ids,
            "selection_stable": selection_stable,
            "previous_stable_selection_ids": list(previous_stable_selection_ids),
            "standalone": family in {"lifecycle", "checkpoint"},
        }
        contexts.append(context)
        if selection_stable and node_ids:
            previous_stable_selection_ids = list(node_ids)
    segments = segment_contextual_events(
        contexts,
        compatible_families={
            frozenset(("filter_selection", "cluster_exploration")),
            frozenset(("cluster_exploration", "graph_activity")),
        },
        temporal_gap_seconds=5 * 60,
        selection_similarity_threshold=0.7,
    )
    episodes: list[dict[str, Any]] = []
    for segment in segments:
        segment_contexts = segment.get("contexts") or []
        chunk = [context["event"] for context in segment_contexts]
        actions = [str(context.get("action") or "observed") for context in segment_contexts]
        families = list(
            dict.fromkeys(str(context.get("operation_family") or "graph_activity") for context in segment_contexts)
        )
        primary_family = next((family for family in families if family != "graph_activity"), families[0])
        node_ids = list(
            dict.fromkeys(
                str(value)
                for context in segment_contexts
                for value in context.get("selection_ids") or []
            )
        )
        event_ids = [str(event.get("event_id") or "") for event in chunk if event.get("event_id")]
        artifact_refs = list(
            dict.fromkeys(
                str(ref)
                for event in chunk
                for ref in event.get("artifact_refs") or []
                if ref
            )
        )
        explicit_outcomes = list(
            dict.fromkeys(
                str((event.get("payload") or {}).get("status") or event.get("status") or "")
                for event in chunk
                if (event.get("payload") or {}).get("status") or event.get("status")
            )
        )
        key = "|".join(event_ids) or "|".join(
            (str(chunk[0].get("timestamp") or ""), str(chunk[0].get("action") or ""))
        )
        episodes.append(
            {
                "episode_id": f"GEP-{hashlib.sha1(key.encode('utf-8')).hexdigest()[:12]}",
                "episode_schema_version": 2,
                "session_id": str(chunk[0].get("session_id") or ""),
                "started_at": str(chunk[0].get("timestamp") or ""),
                "ended_at": str(chunk[-1].get("timestamp") or ""),
                "workspace": str((chunk[-1].get("payload") or {}).get("workspace") or chunk[-1].get("workspace") or ""),
                "event_ids": event_ids,
                "operation_sequence": actions,
                "actions": actions,
                "operation_families": families,
                "activity_type": primary_family,
                "activity_description": gephi_activity_description(primary_family, actions, node_ids),
                "node_ids": node_ids,
                "object_refs": node_ids,
                "artifact_refs": artifact_refs,
                "explicit_outcomes": explicit_outcomes,
                "observed_sequence": " -> ".join(actions),
                "status": "finalized",
                "opening_boundary": segment.get("opening_boundary") or {},
                "closing_boundary": segment.get("closing_boundary") or {},
                "provenance": {"event_ids": event_ids, "artifact_refs": artifact_refs},
                "capture_boundary": "Episodes aggregate bridge events and sampled app state; raw pointer trajectories are not available.",
            }
        )
    export_records = list((diff or {}).get("exports_added", []) or [])
    export_records.extend(
        item.get("after") or {}
        for item in (diff or {}).get("exports_changed", []) or []
        if isinstance(item, dict)
    )
    if export_records:
        paths = [str(item.get("path") or "") for item in export_records if item.get("path")]
        key = "|".join(paths)
        episodes.append(
            {
                "episode_id": f"GEP-{hashlib.sha1(key.encode('utf-8')).hexdigest()[:12]}",
                "episode_schema_version": 2,
                "session_id": "",
                "started_at": "",
                "ended_at": "",
                "workspace": "",
                "event_ids": [],
                "operation_sequence": ["export_created_or_updated"],
                "actions": ["export_created_or_updated"],
                "operation_families": ["export"],
                "activity_type": "export",
                "activity_description": f"Observed creation or update of {len(paths)} graph export artifact(s).",
                "node_ids": [],
                "object_refs": [],
                "artifact_refs": paths,
                "explicit_outcomes": ["artifact_created_or_updated"],
                "observed_sequence": "export_created_or_updated",
                "status": "finalized",
                "opening_boundary": {"kind": "artifact", "reasons": ["export_artifact_changed"], "score": 100},
                "closing_boundary": {"kind": "artifact", "reasons": ["export_artifact_recorded"], "score": 100},
                "provenance": {"event_ids": [], "artifact_refs": paths},
                "capture_boundary": "The export episode is based on artifact creation or modification, not a captured export-button click.",
            }
        )
    if not finalize:
        active_candidates = [episode for episode in episodes if episode.get("activity_type") != "lifecycle"]
        if active_candidates:
            active_candidates[-1]["status"] = "active"
    return episodes


def validate_gephi_session_capture(
    handshake: dict[str, Any] | None,
    bridge_events: list[dict[str, Any]],
    workspace_snapshot: dict[str, Any],
    diff: dict[str, Any],
    procedure_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    event_types = {str(event.get("type") or "") for event in bridge_events}
    capabilities = set((handshake or {}).get("capabilities") or [])
    required_capabilities = {
        "selection.subgraph",
        "filter.visible_graph",
        "workspace.snapshot",
    }
    checks = [
        {
            "check": "bridge_handshake",
            "status": "pass" if handshake else "fail",
            "detail": f"Bridge version {(handshake or {}).get('bridge_version', 'not detected')}.",
        },
        {
            "check": "required_capabilities",
            "status": "pass" if required_capabilities <= capabilities else "fail",
            "detail": "Missing: " + ", ".join(sorted(required_capabilities - capabilities))
            if required_capabilities - capabilities
            else "Selection subgraph, visible filter graph, and workspace snapshot are declared.",
        },
        {
            "check": "workspace_snapshot",
            "status": "pass" if workspace_snapshot.get("nodes") is not None and workspace_snapshot.get("edges") is not None else "fail",
            "detail": f"{workspace_snapshot.get('node_count', 0)} nodes, {workspace_snapshot.get('edge_count', 0)} edges.",
        },
    ]
    exercised = {
        "selection": "selection_changed" in event_types,
        "filter": "filter_changed" in event_types,
        "layout": any(event_type.startswith("layout") for event_type in event_types),
        "appearance": any(event_type.startswith("appearance") for event_type in event_types),
        "export": bool(diff.get("exports_added") or diff.get("exports_changed")),
    }
    for name, observed in exercised.items():
        checks.append(
            {
                "check": f"{name}_exercise",
                "status": "pass" if observed else "not_exercised",
                "detail": f"{name.capitalize()} evidence {'was' if observed else 'was not'} observed in this session.",
            }
        )
    procedure_state = procedure_state or {}
    if procedure_state.get("commands"):
        completed_commands = sum(
            event.get("type") == "command_completed"
            for event in bridge_events
        )
        failed_commands = sum(
            event.get("type") == "command_failed"
            for event in bridge_events
        )
        checks.append(
            {
                "check": "transfer_command_readback",
                "status": (
                    "fail"
                    if failed_commands
                    else "pass"
                    if completed_commands
                    else "not_exercised"
                ),
                "detail": (
                    f"{completed_commands} command(s) completed; "
                    f"{failed_commands} command(s) failed."
                ),
            }
        )
    failures = [item for item in checks if item["status"] == "fail"]
    not_exercised = [item for item in checks if item["status"] == "not_exercised"]
    status = "failed" if failures else "partial" if not_exercised else "passed"
    return {
        "status": status,
        "checks": checks,
        "exercised": exercised,
        "manual_validation_complete": status == "passed",
        "note": "A passed result requires one session that exercises selection, filter, layout, appearance, and export. Pointer trajectories are outside the capture contract.",
    }


def assess_gephi_grounding_sufficiency(
    selection: dict[str, Any],
) -> dict[str, Any]:
    required_operations = set(selection.get("required_operations") or [])
    resolved_operations = set(selection.get("resolved_operations") or [])
    unresolved_operations = set(selection.get("unresolved_operations") or [])
    selected_node_ids = list(selection.get("selected_node_ids") or [])
    metrics = selection.get("subgraph_metrics") or {}
    node_type_filter = selection.get("node_type_filter") or {}
    task_frame = selection.get("task_frame") or {}
    frame_operations = set(task_frame.get("required_operations") or [])
    all_required = required_operations | frame_operations | unresolved_operations
    satisfied = sorted(resolved_operations)
    missing = sorted(unresolved_operations | (all_required - resolved_operations))
    uncertainties = []
    hard_missing = []

    needs_selection = bool(
        all_required
        & {"select_subgraph", "community_inspection"}
    )
    if needs_selection:
        if selected_node_ids:
            satisfied.append("selection_state")
        else:
            missing.append("selection_state")
            hard_missing.append("selection_state")

    needs_topology = bool(
        all_required
        & {
            "inspect_topology",
            "community_analysis",
            "community_inspection",
            "run_statistics",
            "compare_datasets",
        }
    )
    topology_available = bool(
        metrics
        and any(
            key in metrics
            for key in (
                "selected_node_count",
                "internal_edge_count",
                "boundary_edge_count",
                "density",
                "average_degree",
            )
        )
    )
    graph_metrics = selection.get("graph_metrics") or {}
    if not topology_available and isinstance(graph_metrics, dict):
        topology_available = bool(graph_metrics.get("current") or graph_metrics.get("reference"))
    if needs_topology:
        if topology_available:
            satisfied.append("topology_metrics")
        else:
            missing.append("topology_metrics")
            hard_missing.append("topology_metrics")

    scope = str(node_type_filter.get("scope") or "mixed")
    scope_confidence = float(node_type_filter.get("confidence") or 0.0)
    explicit_scope = scope_confidence >= 0.85
    filtered_count = int(
        node_type_filter.get("filtered_selected_node_count")
        or len(selected_node_ids)
    )
    if explicit_scope:
        if not needs_selection or filtered_count > 0:
            satisfied.append("node_type_scope")
        else:
            missing.append("node_type_scope")
            hard_missing.append("node_type_scope")
    elif scope_confidence and scope_confidence < 0.7:
        uncertainties.append("Node-type scope was inferred with low confidence.")

    transfer_plan = selection.get("transfer_plan") or {}
    compatibility = transfer_plan.get("compatibility") or {}
    compatibility_status = str(compatibility.get("status") or "not_applicable")
    cross_session = bool(selection.get("cross_session"))
    if cross_session or "compare_datasets" in all_required:
        if compatibility_status in {
            "incompatible",
            "missing_reference",
            "unknown",
            "not_applicable",
        }:
            missing.append("dataset_compatibility")
            hard_missing.append("dataset_compatibility")
        elif compatibility_status == "partial":
            satisfied.append("dataset_compatibility")
            uncertainties.append("Dataset compatibility is partial and may require normalization.")
        else:
            satisfied.append("dataset_compatibility")
        source_session_ids = {
            str(item.get("session_id") or "")
            for item in selection.get("source_sessions") or []
            if isinstance(item, dict) and item.get("session_id")
        }
        if len(source_session_ids) >= 2:
            satisfied.append("cross_session_evidence")
        else:
            missing.append("cross_session_evidence")
            hard_missing.append("cross_session_evidence")

    has_task_evidence = bool(
        selection.get("observations")
        or selection.get("selected_observation_ids")
        or topology_available
    )
    if not has_task_evidence:
        missing.append("task_relevant_evidence")
        hard_missing.append("task_relevant_evidence")
    if float(selection.get("selection_confidence") or 0.0) < 0.6:
        uncertainties.append("Task-conditioned evidence selection has low confidence.")

    satisfied = list(dict.fromkeys(satisfied))
    missing = list(dict.fromkeys(missing))
    hard_missing = list(dict.fromkeys(hard_missing))
    if hard_missing:
        status = "insufficient"
    elif missing or uncertainties:
        status = "partial"
    else:
        status = "sufficient"
    if "selection_state" in hard_missing:
        next_work = "Select or lasso a node cluster in Gephi, then run the analysis again."
    elif "topology_metrics" in hard_missing:
        next_work = "Capture the graph or selected-subgraph topology metrics in Gephi."
    elif "dataset_compatibility" in hard_missing:
        next_work = "Choose structurally compatible datasets or confirm an explicit normalization plan."
    elif "node_type_scope" in hard_missing:
        next_work = f"Select at least one {scope} node in Gephi for this analysis."
    elif "cross_session_evidence" in hard_missing:
        next_work = "Capture both the reference and current Gephi sessions before comparing them."
    elif missing:
        next_work = "Complete the unresolved Gephi operations: " + ", ".join(missing) + "."
    else:
        next_work = "Proceed with the grounded Gephi analysis."
    return sufficiency_report(
        status,
        satisfied_requirements=satisfied,
        missing_requirements=missing,
        direct_coverage=sorted(resolved_operations),
        contextual_coverage=[
            str(item.get("observation_id") or "")
            for item in selection.get("observations") or []
            if item.get("observation_id")
        ],
        unresolved_facets=sorted(unresolved_operations),
        uncertainties=uncertainties,
        recommended_next_work=next_work,
        supported_output_mode=(
            "full_graph_analysis"
            if status == "sufficient"
            else "bounded_graph_analysis"
            if status == "partial"
            else "not_ready"
        ),
        hard_missing_requirements=hard_missing,
        selection_available=bool(selected_node_ids),
        topology_metrics_available=topology_available,
        dataset_compatibility=compatibility_status,
        node_type_scope=scope,
        cross_session_evidence=cross_session,
    )


def latest_gephi_selection_observation(
    observations: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Reduce selection events while preserving a live click lock.

    Gephi can briefly publish an empty native selection while the bridge is
    switching into its locked focus presentation. Only an explicit unlock may
    clear a bridge-managed click lock; ordinary selections still clear when
    their sampled node set becomes empty.
    """
    active: dict[str, Any] | None = None
    click_lock_active = False
    for observation in observations:
        action = str(observation.get("source_action") or "")
        observation_type = str(observation.get("observation_type") or "")
        node_ids = [str(value) for value in observation.get("node_ids") or []]
        claim = str(observation.get("claim") or "").lower()
        is_selection = observation_type == "selection" or bool(
            node_ids and any(marker in claim for marker in {"focus", "select"})
        )
        if action in {"citation_focus_locked", "citation_focus_switched"}:
            if node_ids:
                active = observation
                click_lock_active = True
            continue
        if action == "citation_focus_unlocked" or observation_type == "selection_clear":
            active = None
            click_lock_active = False
            continue
        if not is_selection:
            continue
        if node_ids and (observation.get("metrics") or {}).get("selection_origin") == "click_focus":
            active = observation
            click_lock_active = True
            continue
        if node_ids:
            active = observation
            mode = str(
                (observation.get("metrics") or {}).get("selection_mode") or ""
            ).casefold()
            if action == "selection_changed" and (
                len(node_ids) > 1 or mode in {"rectangle", "custom"}
            ):
                click_lock_active = False
        elif not click_lock_active:
            active = None
    return active


def build_gephi_grounding_selection(
    session: dict[str, Any],
    request: str,
    *,
    use_llm: bool = False,
    followup_intent: dict[str, Any] | None = None,
) -> dict[str, Any]:
    observations = [
        observation
        for observation in session.get("semantic_observations") or []
        if isinstance(observation, dict)
        and observation.get("validity_status") != "superseded"
        and observation.get("semantic_role") != "task_request"
    ]
    # Bridge 0.34 distinguishes the clicked node from its highlighted neighbors.
    # The checkpoint is newer than the accumulated interaction observations.
    workspace = session.get("workspace_snapshot") or {}
    context = workspace.get("selection_context")
    snapshot_time = _gephi_local_timestamp(workspace.get("captured_at"))
    newer_selection_event = snapshot_time is not None and any(
        (_gephi_local_timestamp(item.get("event_timestamp")) or 0) > snapshot_time
        for item in observations
        if item.get("source_action") in {"selection_changed", "citation_focus_locked", "citation_focus_switched", "citation_focus_unlocked"}
    )
    if isinstance(context, dict) and not newer_selection_event:
        focus = str(context.get("focus_node_id") or "")
        clicked = context.get("kind") == "clicked_node" and bool(focus)
        ids = [focus] if clicked else [str(value) for value in workspace.get("selected_node_ids") or []]
        observations.append({
            "observation_id": "GO-checkpoint-selection",
            "observation_type": "selection" if ids else "selection_clear",
            "source_action": "citation_focus_locked" if clicked else "selection_changed",
            "node_ids": ids,
            "claim": "Latest checkpoint: clicked node focus." if clicked else "Latest checkpoint: native selection.",
            "observed_fact": f"The latest Gephi checkpoint contains {len(ids)} explicitly selected node(s).",
            "capture_level": "app_state_snapshot",
            "evidence_event_ids": [],
            "metrics": {"selection_mode": "click_focus" if clicked else "native"},
        })
    task_state = update_gephi_task_state(session, request)
    task_frame = task_state.get("current_frame") or build_task_frame(
        request,
        domain_hint="gephi",
    )
    followup_intent = followup_intent or classify_gephi_followup_intent(
        request,
        use_llm=use_llm,
    )
    node_type_filter = dict(
        followup_intent.get("node_type_filter")
        or infer_gephi_node_type_scope(request)
    )
    required_operations = set(task_frame.get("required_operations", []) or [])
    explicit_selection_requested = gephi_selection_requested(request)
    if explicit_selection_requested:
        required_operations.add("select_subgraph")
    task_target = " ".join(
        task_frame.get("scope_facets", [])
        or [request]
    )
    operation_by_type = {
        "selection": {"select_subgraph", "community_inspection", "inspect_topology"},
        "filter": {"filter_graph", "community_inspection", "inspect_topology"},
        "layout": {"run_layout", "graph_visualization"},
        "appearance": {"graph_visualization"},
        "graph": {"inspect_topology", "community_analysis", "run_statistics", "graph_visualization"},
        "workspace_snapshot": {"inspect_topology", "community_analysis", "run_statistics", "graph_visualization"},
        "artifact_snapshot": {"inspect_topology", "community_analysis", "run_statistics", "graph_visualization"},
        "export": {"graph_visualization"},
    }
    observation_text: dict[str, str] = {}
    deterministic_relations: dict[str, dict[str, Any]] = {}
    verification_items = []
    for index, observation in enumerate(observations):
        observation_id = str(
            observation.get("observation_id") or f"GO-{index + 1:04d}"
        )
        haystack = " ".join(
            [
                semantic_observation_text(observation),
                " ".join(str(value) for value in observation.get("node_ids") or []),
            ]
        )
        relation = classify_semantic_relation(task_target, haystack)
        observation_text[observation_id] = haystack
        deterministic_relations[observation_id] = relation
        if (
            float(relation.get("confidence") or 0.0) < 0.72
            or relation.get("relation") == "contextual"
        ):
            verification_items.append(
                {
                    "item_id": observation_id,
                    "captured_evidence": haystack[:1800],
                    "deterministic_relation": relation.get("relation", ""),
                    "deterministic_confidence": relation.get("confidence", 0.0),
                }
            )
    llm_decisions, llm_source = (
        verify_semantic_relations_with_claude(
            task_target,
            verification_items[:12],
            domain="Gephi grounding",
        )
        if use_llm and verification_items
        else ([], "not_requested" if not use_llm else "not_needed")
    )
    llm_by_id = {
        str(item.get("item_id") or ""): item for item in llm_decisions
    }
    scored: list[tuple[float, int, dict[str, Any]]] = []
    selection_reasoning: dict[str, dict[str, Any]] = {}
    for index, observation in enumerate(observations):
        observation_id = str(observation.get("observation_id") or f"GO-{index + 1:04d}")
        correction = gephi_correction_for(session, "observation", observation_id)
        relation = dict(deterministic_relations[observation_id])
        llm_decision = llm_by_id.get(observation_id, {})
        verification = reconcile_label_decision(
            deterministic_label=str(relation.get("relation") or "unrelated"),
            deterministic_confidence=float(relation.get("confidence") or 0.0),
            llm_label=str(llm_decision.get("relation") or ""),
            llm_confidence=float(llm_decision.get("confidence") or 0.0),
            allowed_labels=set(TASK_EVIDENCE_RELATIONS),
        )
        deterministic_stance = str(relation.get("stance") or "neutral")
        if deterministic_stance not in TASK_EVIDENCE_STANCES:
            deterministic_stance = "neutral"
        llm_stance = str(llm_decision.get("stance") or "neutral")
        if llm_stance not in TASK_EVIDENCE_STANCES:
            llm_stance = "neutral"
        final_stance = (
            "contradicts"
            if verification["llm"]["available"]
            and llm_stance == "contradicts"
            and float(llm_decision.get("confidence") or 0.0) >= 0.86
            else deterministic_stance
        )
        relation.update(
            {
                "relation": verification["final_label"],
                "stance": final_stance,
                "confidence": verification["final_confidence"],
                "auxiliary_verification": {
                    **verification,
                    "source": llm_source,
                    "llm_rationale": llm_decision.get("rationale", ""),
                },
            }
        )
        raw_correction_action = str((correction or {}).get("action") or "")
        correction_relation = canonical_task_relation(raw_correction_action)
        if correction and correction_relation in TASK_EVIDENCE_RELATIONS:
            relation = {
                **relation,
                "relation": correction_relation,
                "stance": (
                    "contradicts"
                    if raw_correction_action == "contradictory"
                    else relation.get("stance", "neutral")
                ),
                "confidence": 1.0,
                "reason": str(correction.get("reason") or "User-corrected relation."),
                "source": "user_correction",
                "auxiliary_verification": {
                    **(relation.get("auxiliary_verification") or {}),
                    "resolution": "user_override",
                    "needs_user_confirmation": False,
                },
            }
        observation_type = str(observation.get("observation_type") or "")
        supported_operations = set(operation_by_type.get(observation_type, set()))
        selection_like_observation = bool(
            observation_type == "selection"
            or (
                observation.get("node_ids")
                and any(
                    marker in str(observation.get("claim") or "").lower()
                    for marker in {"focus", "select", "brush", "lasso"}
                )
            )
        )
        if selection_like_observation:
            supported_operations.update(
                {"select_subgraph", "community_inspection", "inspect_topology"}
            )
        matched_operations = sorted(required_operations & supported_operations)
        operation_score = (
            len(matched_operations) / len(required_operations)
            if required_operations
            else 0.0
        )
        recency_score = (index + 1) / max(len(observations), 1)
        relation_weight = {
            "direct": 4.0,
            "contextual": 2.0,
            "unrelated": 0.0,
        }.get(str(relation.get("relation") or ""), 0.0)
        score = (
            relation_weight
            + 3.0 * operation_score
            + 0.35 * recency_score
            + (0.75 if observation.get("node_ids") and "select_subgraph" in required_operations else 0.0)
        )
        selected_candidate = (
            relation["relation"] in {"direct", "contextual"}
            or operation_score >= 0.5
        )
        if correction and correction.get("action") == "include":
            selected_candidate = True
            score = max(score, 8.0)
        elif correction and correction.get("action") in {"exclude", "not_insight"}:
            selected_candidate = False
            score = -1.0
        selection_reasoning[observation_id] = {
            **relation,
            "observation_type": observation_type,
            "supported_operations": sorted(supported_operations),
            "matched_operations": matched_operations,
            "operation_coverage": round(operation_score, 3),
            "recency": round(recency_score, 3),
            "score": round(score, 3),
            "selected_candidate": selected_candidate,
            "user_correction": correction or {},
            "reason": (
                f"{relation['reason']}; matched operations: "
                + (", ".join(matched_operations) or "none")
            ),
        }
        if selected_candidate:
            scored.append((score, index, observation))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    eligible_selection_observations = [
        observation
        for observation in observations
        if not (
            (gephi_correction_for(
                session,
                "observation",
                str(observation.get("observation_id") or ""),
            ) or {}).get("action")
            in {"exclude", "not_insight"}
        )
        if observation.get("observation_type") in {"selection", "selection_clear"}
        or (
            observation.get("node_ids")
            and any(marker in str(observation.get("claim") or "").lower() for marker in {"focus", "select"})
        )
    ]
    latest_selection = latest_gephi_selection_observation(
        eligible_selection_observations
    )
    selection_observations = [
        observation
        for observation in eligible_selection_observations
        if observation.get("node_ids")
    ]
    needs_selection_state = bool(
        required_operations
        & {"select_subgraph", "community_inspection", "inspect_topology"}
    )
    if needs_selection_state and latest_selection:
        selected = [latest_selection]
        selected.extend(
            item[2]
            for item in scored
            if item[2] is not latest_selection
            and item[2].get("observation_type") in {"filter", "layout"}
            and selection_reasoning.get(str(item[2].get("observation_id") or ""), {}).get(
                "selected_candidate"
            )
        )
        selected = selected[:5]
    else:
        selected = [item[2] for item in scored[:6]]
    selected_ids = {item["observation_id"] for item in selected}
    node_source = latest_selection if latest_selection in selected else None
    raw_node_ids = list(
        dict.fromkeys(
            str(value)
            for item in ([node_source] if node_source else [])
            if item
            for value in item.get("node_ids") or []
        )
    )
    raw_edge_ids = list(
        dict.fromkeys(
            str(value)
            for item in selected
            for value in item.get("edge_ids") or []
        )
    )
    event_ids = list(dict.fromkeys(str(value) for item in selected for value in item.get("evidence_event_ids") or []))
    artifact_refs = list(dict.fromkeys(str(value) for item in selected for value in item.get("artifact_refs") or []))
    workspace_snapshot = session.get("workspace_snapshot") if isinstance(session.get("workspace_snapshot"), dict) else {}
    graph = _session_graph(session)
    node_ids, node_type_filter = gephi_node_type_filter_summary(
        graph,
        raw_node_ids,
        node_type_filter,
    )
    node_family_scope = str(node_type_filter.get("scope") or "mixed")
    single_family_profile_boundary = (
        "Cross-type science-to-technology profiling is disabled for a "
        "single node-family task."
    )
    metrics = (
        subgraph_metrics(
            graph,
            node_ids,
            node_family_scope=node_family_scope,
        )
        if graph and node_ids
        else (node_source or {}).get("metrics", {}) if node_family_scope == "mixed" else {}
    )
    analysis_graph = filter_gephi_graph_by_node_family(graph, node_family_scope)
    analysis_edges = analysis_graph.get("edges") or {}
    edge_ids = (
        [edge_id for edge_id in raw_edge_ids if edge_id in analysis_edges]
        if graph
        else raw_edge_ids if node_family_scope == "mixed" else []
    )
    domain_profile = (
        {
            "status": "not_applicable",
            "scope": f"{node_family_scope}_only",
            "boundary": single_family_profile_boundary,
        }
        if node_family_scope != "mixed"
        else science_technology_profile(analysis_graph, node_ids)
        if node_ids
        else science_technology_profile(analysis_graph)
    )
    citation_profile = multiplex_citation_profile(analysis_graph)
    graph_metrics = advanced_graph_metrics(analysis_graph) if analysis_graph else {}
    previous_selection = selection_observations[-2] if len(selection_observations) >= 2 else None
    previous_ids = set(
        filter_gephi_node_ids(
            graph,
            (previous_selection or {}).get("node_ids") or [],
            node_family_scope,
        )
    )
    current_ids = set(node_ids)
    comparison = {
        "previous_selection_observation_id": (previous_selection or {}).get("observation_id", ""),
        "nodes_added_since_previous": sorted(current_ids - previous_ids),
        "nodes_removed_since_previous": sorted(previous_ids - current_ids),
        "overlap_count": len(current_ids & previous_ids),
    } if previous_selection else {}
    matched_operations = {
        operation
        for observation in selected
        for operation in selection_reasoning.get(
            str(observation.get("observation_id") or ""),
            {},
        ).get("matched_operations", [])
    }
    if graph_metrics and "inspect_topology" in required_operations:
        matched_operations.add("inspect_topology")
    if graph_metrics and "run_statistics" in required_operations:
        matched_operations.add("run_statistics")
    if (
        "community_analysis" in required_operations
        and int(graph_metrics.get("community_count") or 0) > 0
    ):
        matched_operations.add("community_analysis")
    if workspace_snapshot and "graph_visualization" in required_operations:
        matched_operations.add("graph_visualization")
    unresolved_operations = sorted(required_operations - matched_operations)
    selected_scores = [
        float(
            selection_reasoning.get(
                str(observation.get("observation_id") or ""),
                {},
            ).get("score")
            or 0
        )
        for observation in selected
    ]
    selection_confidence = min(
        0.98,
        0.35
        + 0.09 * min(len(selected), 4)
        + 0.25 * (1.0 - len(unresolved_operations) / max(len(required_operations), 1))
        + 0.04 * min(max(selected_scores, default=0.0), 4.0),
    )
    task_state["resolved_requirements"] = sorted(matched_operations)
    task_state["unresolved_requirements"] = unresolved_operations
    if task_state.get("versions"):
        task_state["versions"][-1]["grounding_outcome"] = {
            "selected_observation_ids": [
                str(item.get("observation_id") or "") for item in selected
            ],
            "resolved_operations": sorted(matched_operations),
            "unresolved_operations": unresolved_operations,
            "selection_confidence": round(selection_confidence, 2),
            "node_type_scope": node_family_scope,
            "raw_selected_node_count": len(raw_node_ids),
            "filtered_selected_node_count": len(node_ids),
        }
    verification_records = [
        item.get("auxiliary_verification")
        for item in selection_reasoning.values()
        if isinstance(item.get("auxiliary_verification"), dict)
        and (item.get("auxiliary_verification") or {}).get("llm", {}).get(
            "available"
        )
    ]
    selection = {
        "selection_id": f"GS-{uuid4().hex[:12]}",
        "session_id": session.get("session_id", ""),
        "created_at": now(),
        "request": request,
        "task_frame": task_frame,
        "task_state": task_state,
        "grounding_corrections": session.get("grounding_corrections") or [],
        "task_target": task_target,
        "required_operations": sorted(required_operations),
        "resolved_operations": sorted(matched_operations),
        "unresolved_operations": unresolved_operations,
        "selection_confidence": round(selection_confidence, 2),
        "selection_reasoning": selection_reasoning,
        "auxiliary_verification": {
            "source": llm_source,
            "checked_count": len(verification_records),
            "agreement_count": sum(
                bool(item.get("agreement")) for item in verification_records
            ),
            "disagreement_count": sum(
                not bool(item.get("agreement")) for item in verification_records
            ),
            "needs_user_confirmation": any(
                bool(item.get("needs_user_confirmation"))
                for item in verification_records
            ),
            "policy": "Deterministic classification is primary; the LLM may change only a low-confidence decision with high-confidence verification.",
        },
        "selected_observation_ids": [item["observation_id"] for item in selected],
        "raw_selected_node_ids": raw_node_ids,
        "selected_node_ids": node_ids,
        "raw_selected_edge_ids": raw_edge_ids,
        "selected_edge_ids": edge_ids,
        "selected_event_ids": event_ids,
        "selected_artifact_refs": artifact_refs,
        "subgraph_metrics": metrics,
        "node_type_filter": node_type_filter,
        "domain_profile": domain_profile,
        "citation_profile": citation_profile,
        "graph_metrics": {"current": graph_metrics} if graph_metrics else {},
        "selection_comparison": comparison,
        "graph_source": "workspace_snapshot" if workspace_snapshot else "selection_event_snapshot",
        "community_detection_note": (
            "Existing community attributes were used."
            if (
                metrics.get("community_detection_status") == "used_existing_attributes"
                or int(graph_metrics.get("community_count") or 0) > 0
            )
            else "No community detection was run; install/use a proven Gephi statistic or graph-analysis library before making community-membership claims."
        ),
        "capture_boundary": (
            "Selected nodes are sampled Gephi app state; mouse trajectories and "
            "transient intermediate selections are not recorded."
            if node_ids
            else "Graph and filter state are sampled from Gephi and the graph "
            "artifact; no node selection was claimed for this task."
        ),
        "excluded": [
            {
                "observation_id": item["observation_id"],
                "reason": selection_reasoning.get(
                    str(item.get("observation_id") or ""),
                    {},
                ).get("reason", "Not relevant to the current request."),
            }
            for item in observations
            if item.get("observation_id") not in selected_ids
        ],
        "observations": selected,
    }
    selection["evidence_sufficiency"] = assess_gephi_grounding_sufficiency(selection)
    common_ground = refresh_gephi_common_ground(session, selection=selection)
    selection["common_ground_id"] = common_ground.get("common_ground_id")
    selection["common_ground_version"] = common_ground.get("common_ground_id")
    record_gephi_ground_pipeline(session, selection)
    return selection


def build_cross_session_gephi_grounding_selection(
    current_session: dict[str, Any],
    request: str,
    records: list[dict[str, Any]] | None = None,
    *,
    use_llm: bool = False,
    auto_compute: bool = False,
) -> dict[str, Any]:
    history_records = list(records if records is not None else read_gephi_history_sessions())
    plan = build_gephi_transfer_plan(
        current_session,
        request,
        history_records,
        use_llm=use_llm,
    )
    intent = plan["followup_intent"]
    if not intent.get("requires_reference_session") or not plan.get("reference_session_id"):
        if auto_compute and "insight" in intent.get("requested_context_types", []) and intent.get("requires_reference_session"):
            raise ComparisonUnavailable("No matching reference session is available. Capture and save the other university's graph before comparing these datasets.")
        selection = build_gephi_grounding_selection(
            current_session,
            request,
            use_llm=use_llm,
            followup_intent=intent,
        )
        selection["transfer_plan"] = plan
        selection["cross_session"] = False
        selection["source_sessions"] = [
            {
                "role": "current",
                "session_id": selection.get("session_id", ""),
                "dataset": _history_record(current_session)["dataset"],
                "selected_context_types": ["current"],
            }
        ]
        return selection

    current_record = _history_record(current_session)
    reference = next(
        (
            record
            for record in history_records
            if str(record.get("session_id") or "") == plan["reference_session_id"]
        ),
        {},
    )
    reference_context = reference.get("history_context") or {}
    current_context = current_record.get("history_context") or {}
    selected_observations: list[dict[str, Any]] = []
    selected_event_ids: list[str] = []
    selected_artifact_refs: list[str] = []

    def add_observation(
        *,
        role: str,
        session_id: str,
        dataset: dict[str, Any],
        context_type: str,
        observed_fact: str,
        interpretation: str,
        evidence_ids: list[str] | None = None,
        artifact_refs: list[str] | None = None,
        metrics: dict[str, Any] | None = None,
        source_id: str = "",
        capture_level: str = "historical_readback",
    ) -> None:
        observation_id = (
            f"{session_id}:{source_id}"
            if source_id
            else f"GX-{len(selected_observations) + 1:04d}"
        )
        selected_observations.append(
            {
                "observation_id": observation_id,
                "source_observation_id": source_id,
                "source_session_id": session_id,
                "source_dataset_id": str(dataset.get("dataset_id") or ""),
                "source_dataset_label": str(dataset.get("label") or ""),
                "source_role": role,
                "context_type": context_type,
                "observation_type": context_type,
                "observed_fact": observed_fact,
                "structural_interpretation": interpretation,
                "claim": interpretation,
                "evidence_event_ids": evidence_ids or [],
                "artifact_refs": artifact_refs or [],
                "metrics": metrics or {},
                "capture_level": capture_level,
            }
        )
        selected_event_ids.extend(evidence_ids or [])
        selected_artifact_refs.extend(artifact_refs or [])

    requested = set(intent.get("requested_context_types") or [])
    effective_requested = set(requested)
    reference_session_id = str(reference.get("session_id") or "")
    reference_dataset = reference.get("dataset") or {}
    current_session_id = str(current_record.get("session_id") or "")
    current_dataset = current_record.get("dataset") or {}
    reference_subset_profile: dict[str, Any] | None = None
    current_subset_profile: dict[str, Any] | None = None
    node_type_filter = dict(
        intent.get("node_type_filter") or infer_gephi_node_type_scope(request)
    )
    node_family_scope = str(node_type_filter.get("scope") or "mixed")
    single_family_profile_boundary = (
        "Cross-type science-to-technology profiling is disabled for a "
        "single node-family task."
    )
    current_graph = _session_graph(current_session)
    reference_analysis_graph = filter_gephi_graph_by_node_family(
        graph_from_history_record(reference),
        node_family_scope,
    )
    current_analysis_graph = filter_gephi_graph_by_node_family(
        current_graph,
        node_family_scope,
    )

    dependency_components = {
        str(item.get("component") or "")
        for item in (
            plan.get("method_dependency_resolution") or {}
        ).get("dependencies") or []
        if item.get("component")
    }
    if dependency_components:
        effective_requested.add("configuration")
    if "configuration" in requested or dependency_components:
        configuration = reference_context.get("configuration_context") or {}
        components = list(
            dict.fromkeys(
                [
                    *(
                        intent.get("configuration_components")
                        or (
                            [
                                "layout",
                                "visualization",
                                "appearance",
                                "filter",
                            ]
                            if "configuration" in requested
                            else []
                        )
                    ),
                    *sorted(dependency_components),
                ]
            )
        )
        for component in components:
            payload = configuration.get(component) or {}
            if not payload:
                continue
            dependency = next(
                (
                    item
                    for item in (
                        plan.get("method_dependency_resolution") or {}
                    ).get("dependencies") or []
                    if item.get("component") == component
                ),
                {},
            )
            add_observation(
                role="reference",
                session_id=reference_session_id,
                dataset=reference_dataset,
                context_type="configuration",
                observed_fact=f"Reference session captured {component} configuration: {json.dumps(payload, sort_keys=True)}.",
                interpretation=(
                    f"The {component} configuration is eligible for transfer after "
                    "compatibility screening"
                    + (
                        " because it is a dependency of the historical exploration method."
                        if dependency
                        else "."
                    )
                ),
                evidence_ids=configuration.get("evidence_event_ids") or [],
                source_id=f"configuration-{component}",
            )

    if "exploration" in requested:
        exploration = reference_context.get("exploration_context") or {}
        for index, step in enumerate(exploration.get("procedure_steps") or [], start=1):
            add_observation(
                role="reference",
                session_id=reference_session_id,
                dataset=reference_dataset,
                context_type="exploration",
                observed_fact=f"Reference exploration step {index}: {step.get('observed_sequence') or ' -> '.join(step.get('actions') or [])}.",
                interpretation=str(step.get("interpretation") or step.get("intent") or ""),
                source_id=str(step.get("episode_id") or f"procedure-{index}"),
            )

    if "insight" in requested:
        for role, record, context in (
            ("reference", reference, reference_context),
            ("current", current_record, current_context),
        ):
            dataset = record.get("dataset") or {}
            session_id = str(record.get("session_id") or "")
            for index, claim in enumerate(
                (context.get("insight_context") or {}).get("claims") or [],
                start=1,
            ):
                if (
                    node_family_scope != "mixed"
                    and (claim.get("metrics") or {}).get("selected_node_count")
                ):
                    continue
                add_observation(
                    role=role,
                    session_id=session_id,
                    dataset=dataset,
                    context_type="insight",
                    observed_fact=str(claim.get("observed_fact") or ""),
                    interpretation=str(claim.get("interpretation") or ""),
                    artifact_refs=[
                        str(value) for value in claim.get("artifact_refs") or []
                    ],
                    metrics=claim.get("metrics") or {},
                    source_id=str(claim.get("observation_id") or f"insight-{index}"),
                )
        reference_graph_metrics = (
            advanced_graph_metrics(reference_analysis_graph)
            if node_family_scope != "mixed" and reference_analysis_graph
            else
            (reference_context.get("insight_context") or {}).get("graph_metrics")
            or reference_dataset.get("profile")
            or {}
        )
        current_graph_metrics = (
            advanced_graph_metrics(current_analysis_graph)
            if node_family_scope != "mixed" and current_analysis_graph
            else
            (current_context.get("insight_context") or {}).get("graph_metrics")
            or advanced_graph_metrics(current_graph)
        )
        for role, session_id, dataset, metrics in (
            (
                "reference",
                reference_session_id,
                reference_dataset,
                reference_graph_metrics,
            ),
            (
                "current",
                current_session_id,
                current_dataset,
                current_graph_metrics,
            ),
        ):
            if not metrics:
                continue
            add_observation(
                role=role,
                session_id=session_id,
                dataset=dataset,
                context_type="insight",
                observed_fact=(
                    f"Captured graph metrics for {dataset.get('label') or dataset.get('dataset_id')}: "
                    f"density={metrics.get('density')}, "
                    f"clustering={metrics.get('average_clustering')}, "
                    f"centralization={metrics.get('degree_centralization')}."
                ),
                interpretation=(
                    "These captured structural metrics support normalized cross-dataset comparison."
                ),
                metrics=metrics,
                source_id="advanced-graph-metrics",
                capture_level="derived_from_captured_graph",
            )
        reference_session = session_for_history_record(reference)
        reference_subset_profiles = (
            task_scoped_subset_profiles_from_session(
                reference_session,
                node_family_scope,
            )
            if node_family_scope != "mixed" and reference_session
            else subset_profiles_from_history_context(reference_context)
        )
        current_subset_profiles = (
            task_scoped_subset_profiles_from_session(
                current_session,
                node_family_scope,
            )
            if node_family_scope != "mixed"
            else subset_profiles_from_history_context(current_context)
        )
        reference_subset_profile = select_task_relevant_subset_profile(
            reference_subset_profiles,
            request,
            prefer_latest=False,
        )
        current_subset_profile = select_task_relevant_subset_profile(
            current_subset_profiles,
            request,
            prefer_latest=True,
        )
        for role, session_id, dataset, profile in (
            (
                "reference",
                reference_session_id,
                reference_dataset,
                reference_subset_profile,
            ),
            (
                "current",
                current_session_id,
                current_dataset,
                current_subset_profile,
            ),
        ):
            if not profile:
                continue
            metrics = profile.get("metrics") or {}
            add_observation(
                role=role,
                session_id=session_id,
                dataset=dataset,
                context_type="insight",
                observed_fact=(
                    f"Selected-subset profile for "
                    f"{dataset.get('label') or dataset.get('dataset_id')}: "
                    f"{metrics.get('selected_node_count', 0)} nodes, "
                    f"density={metrics.get('density')}, "
                    f"conductance={metrics.get('conductance')}."
                ),
                interpretation=(
                    "This dataset-independent structural profile is eligible "
                    "for selected-subset comparison."
                ),
                evidence_ids=profile.get("evidence_event_ids") or [],
                artifact_refs=profile.get("artifact_refs") or [],
                metrics=metrics,
                source_id=str(profile.get("profile_id") or "subset-profile"),
                capture_level=str(
                    profile.get("capture_level")
                    or "derived_from_captured_selection"
                ),
            )

    corrected_observations = []
    correction_exclusions = []
    for observation in selected_observations:
        observation_id = str(observation.get("observation_id") or "")
        source_id = str(observation.get("source_observation_id") or "")
        correction = (
            gephi_correction_for(current_session, "observation", observation_id)
            or gephi_correction_for(current_session, "observation", source_id)
            or gephi_correction_for(current_session, "insight", source_id)
        )
        if correction and correction.get("action") in {"exclude", "not_insight"}:
            correction_exclusions.append(
                {
                    "observation_id": observation_id,
                    "reason": str(correction.get("reason") or "Excluded by the user."),
                    "correction_id": correction.get("correction_id", ""),
                }
            )
            continue
        if correction:
            observation["user_correction"] = correction
            raw_action = str(correction.get("action") or "")
            canonical_action = canonical_task_relation(raw_action)
            if (
                canonical_action in TASK_EVIDENCE_RELATIONS
                or raw_action == "confirmed_insight"
            ):
                observation["semantic_relation"] = canonical_action
                if raw_action == "contradictory":
                    observation["stance"] = "contradicts"
        corrected_observations.append(observation)
    selected_observations = corrected_observations
    selected_event_ids = [
        str(value)
        for observation in selected_observations
        for value in observation.get("evidence_event_ids") or []
    ]
    selected_artifact_refs = [
        str(value)
        for observation in selected_observations
        for value in observation.get("artifact_refs") or []
    ]
    selected_ids = [
        str(observation.get("observation_id") or "")
        for observation in selected_observations
    ]
    raw_current_selected_ids = [
        str(value)
        for value in (current_session.get("workspace_snapshot") or {}).get(
            "selected_node_ids",
            [],
        )
    ]
    if not raw_current_selected_ids:
        latest_selection_observation = next(
            (
                observation
                for observation in reversed(
                    current_session.get("semantic_observations") or []
                )
                if observation.get("observation_type") == "selection"
                and observation.get("node_ids")
            ),
            {},
        )
        raw_current_selected_ids = [
            str(value)
            for value in latest_selection_observation.get("node_ids") or []
        ]
    current_selected_ids, node_type_filter = gephi_node_type_filter_summary(
        current_graph,
        raw_current_selected_ids,
        node_type_filter,
    )
    current_metrics = (
        subgraph_metrics(
            current_graph,
            current_selected_ids,
            node_family_scope=node_family_scope,
        )
        if current_graph and current_selected_ids
        else {}
    )
    structural_analogue_matching = (
        match_structural_analogues(current_analysis_graph, reference_subset_profile)
        if "insight" in requested and reference_subset_profile
        else {
            "status": "not_requested" if "insight" not in requested else "missing_reference_subset",
            "candidates": [],
            "boundary": "Structural analogue matching requires a task-relevant historical selection.",
        }
    )
    reference_profile = reference_dataset.get("profile") or {}
    current_profile = current_dataset.get("profile") or {}
    reference_graph_metrics = (
        advanced_graph_metrics(reference_analysis_graph)
        if node_family_scope != "mixed" and reference_analysis_graph
        else
        (reference_context.get("insight_context") or {}).get("graph_metrics")
        or reference_dataset.get("profile")
        or {}
    )
    current_graph_metrics = (
        advanced_graph_metrics(current_analysis_graph)
        if node_family_scope != "mixed" and current_analysis_graph
        else
        (current_context.get("insight_context") or {}).get("graph_metrics")
        or advanced_graph_metrics(current_graph)
        or current_dataset.get("profile")
    )
    reference_domain_profile = (
        {
            "status": "not_applicable",
            "scope": f"{node_family_scope}_only",
            "boundary": single_family_profile_boundary,
        }
        if node_family_scope != "mixed"
        else
        (reference_context.get("insight_context") or {}).get("domain_profile")
        or (reference_dataset.get("profile") or {}).get("domain_profile")
        or domain_profile_from_history_record(reference)
        or {}
    )
    current_domain_profile = (
        {
            "status": "not_applicable",
            "scope": f"{node_family_scope}_only",
            "boundary": single_family_profile_boundary,
        }
        if node_family_scope != "mixed"
        else
        (current_context.get("insight_context") or {}).get("domain_profile")
        or (current_dataset.get("profile") or {}).get("domain_profile")
        or science_technology_profile(current_graph)
    )
    reference_citation_profile = (
        multiplex_citation_profile(reference_analysis_graph)
        if node_family_scope != "mixed" and reference_analysis_graph
        else
        (reference_context.get("insight_context") or {}).get("citation_profile")
        or (reference_dataset.get("profile") or {}).get("citation_profile")
        or citation_profile_from_history_record(reference)
        or {}
    )
    current_citation_profile = (
        multiplex_citation_profile(current_analysis_graph)
        if node_family_scope != "mixed" and current_analysis_graph
        else
        (current_context.get("insight_context") or {}).get("citation_profile")
        or (current_dataset.get("profile") or {}).get("citation_profile")
        or multiplex_citation_profile(current_graph)
    )
    scientific_comparison = (
        build_scientific_graph_comparison(
            reference_graph_metrics,
            current_graph_metrics,
            str(reference_dataset.get("label") or "reference dataset"),
            str(current_dataset.get("label") or "current dataset"),
        )
        if "insight" in requested
        and reference_graph_metrics
        and current_graph_metrics
        else {}
    )
    selected_subset_comparison = (
        build_selected_subset_comparison(
            reference_subset_profile,
            current_subset_profile,
            str(reference_dataset.get("label") or "reference dataset"),
            str(current_dataset.get("label") or "current dataset"),
        )
        if "insight" in requested
        else {}
    )
    domain_comparison = (
        compare_science_technology_profiles(
            reference_domain_profile,
            current_domain_profile,
            str(reference_dataset.get("label") or "reference dataset"),
            str(current_dataset.get("label") or "current dataset"),
        )
        if "insight" in requested
        else {}
    )
    citation_comparison = (
        compare_multiplex_citation_profiles(
            reference_citation_profile,
            current_citation_profile,
            str(reference_dataset.get("label") or "reference dataset"),
            str(current_dataset.get("label") or "current dataset"),
        )
        if "insight" in requested
        else {}
    )
    resolved_operations = sorted(
        {
            action["action"]
            for action in plan.get("actions") or []
            if action.get("status") == "planned"
        }
    )
    unresolved_operations = sorted(
        {
            action["action"]
            for action in plan.get("actions") or []
            if action.get("status") != "planned"
        }
    )
    task_state = plan.get("task_state") or {}
    task_state["resolved_requirements"] = resolved_operations
    task_state["unresolved_requirements"] = unresolved_operations
    if task_state.get("versions"):
        task_state["versions"][-1]["grounding_outcome"] = {
            "selected_observation_ids": selected_ids,
            "resolved_operations": resolved_operations,
            "unresolved_operations": unresolved_operations,
            "structural_analogue_status": structural_analogue_matching.get(
                "status",
                "not_requested",
            ),
            "node_type_scope": node_family_scope,
            "raw_selected_node_count": len(raw_current_selected_ids),
            "filtered_selected_node_count": len(current_selected_ids),
        }
    selection = {
        "selection_id": f"GS-{uuid4().hex[:12]}",
        "session_id": current_session_id,
        "created_at": now(),
        "request": request,
        "task_frame": (plan.get("task_state") or {}).get("current_frame")
        or build_task_frame(request, domain_hint="gephi"),
        "task_state": plan.get("task_state") or {},
        "grounding_corrections": current_session.get("grounding_corrections") or [],
        "task_target": request,
        "required_operations": [
            action.get("action", "") for action in plan.get("actions") or []
        ],
        "resolved_operations": resolved_operations,
        "unresolved_operations": unresolved_operations,
        "selection_confidence": intent.get("confidence", 0.7),
        "auxiliary_verification": intent.get("auxiliary_verification") or {},
        "selection_reasoning": {
            observation_id: {
                "selected_candidate": True,
                "reason": "Selected from the context type requested by the follow-up intent.",
            }
            for observation_id in selected_ids
        },
        "selected_observation_ids": selected_ids,
        "raw_selected_node_ids": raw_current_selected_ids,
        "selected_node_ids": current_selected_ids,
        "selected_edge_ids": [],
        "selected_event_ids": list(dict.fromkeys(selected_event_ids)),
        "selected_artifact_refs": list(dict.fromkeys(selected_artifact_refs)),
        "subgraph_metrics": current_metrics,
        "node_type_filter": node_type_filter,
        "domain_profile": current_domain_profile,
        "citation_profile": current_citation_profile,
        "selection_comparison": {},
        "dataset_comparison": {
            "reference": {
                "dataset_id": reference_dataset.get("dataset_id", ""),
                "label": reference_dataset.get("label", ""),
                **reference_profile,
            },
            "current": {
                "dataset_id": current_dataset.get("dataset_id", ""),
                "label": current_dataset.get("label", ""),
                **current_profile,
            },
            "scientific_comparison": scientific_comparison,
        },
        "graph_metrics": {
            "reference": reference_graph_metrics,
            "current": current_graph_metrics,
        },
        "scientific_comparison": scientific_comparison,
        "domain_profiles": {
            "reference": reference_domain_profile,
            "current": current_domain_profile,
        },
        "domain_comparison": domain_comparison,
        "citation_profiles": {
            "reference": reference_citation_profile,
            "current": current_citation_profile,
        },
        "citation_comparison": citation_comparison,
        "selected_subset_comparison": selected_subset_comparison,
        "structural_analogue_matching": structural_analogue_matching,
        "graph_source": "cross_session_history",
        "community_detection_note": (
            "Existing community attributes were used."
            if current_metrics.get("community_detection_status") == "used_existing_attributes"
            else "No new community-membership claim was generated beyond captured evidence."
        ),
        "capture_boundary": (
            "Historical configuration, procedures, and insights were selected by follow-up intent. "
            "Dataset-bound node identities, coordinates, and selections were not transferred."
        ),
        "excluded": [*(plan.get("excluded_context") or []), *correction_exclusions],
        "observations": selected_observations,
        "transfer_plan": plan,
        "cross_session": bool(
            reference_session_id
            and current_session_id
            and reference_session_id != current_session_id
        ),
        "source_sessions": [
            {
                "role": "reference",
                "session_id": reference_session_id,
                "dataset": reference_dataset,
                "selected_context_types": sorted(effective_requested),
            },
            {
                "role": "current",
                "session_id": current_session_id,
                "dataset": current_dataset,
                "selected_context_types": ["insight"] if "insight" in requested else [],
            },
        ],
    }
    if auto_compute and "insight" in requested:
        complete_gephi_comparison(current_session, selection, reference)
    selection["evidence_sufficiency"] = assess_gephi_grounding_sufficiency(selection)
    common_ground = refresh_gephi_common_ground(
        current_session,
        selection=selection,
    )
    selection["common_ground_id"] = common_ground.get("common_ground_id")
    selection["common_ground_version"] = common_ground.get("common_ground_id")
    record_gephi_ground_pipeline(current_session, selection)
    return selection


def complete_gephi_comparison(
    current_session: dict[str, Any], selection: dict[str, Any], reference: dict[str, Any],
) -> None:
    """Backfill both sides from captured evidence under a shared method contract."""
    requested_case = resolve_gephi_case_request(str(selection.get("request") or ""))
    if requested_case and requested_case["action"] == "compare":
        requested_keys = {requested_case["reference_key"], requested_case["target_key"]}
        actual_keys = set()
        for source in (reference, current_session):
            dataset = source.get("dataset") or {}
            metadata = gephi_case_metadata_for_path(str(source.get("target") or dataset.get("path") or ""))
            identity = resolve_gephi_case_request("analyze " + str(dataset.get("label") or ""))
            actual_keys.add(metadata.get("dataset_key") or (identity or {}).get("target_key"))
        if actual_keys != requested_keys:
            raise ComparisonUnavailable("The available sessions do not match both named universities. Open the requested target and save the matching reference snapshot.")
    reference_session = session_for_history_record(reference)
    # Never replace a missing historical snapshot with today's file at the same path.
    snapshots = {
        "reference": _session_graph(reference_session) if reference_session else {},
        "current": _session_graph(current_session),
    }
    if any(not graph.get("nodes") for graph in snapshots.values()):
        raise ComparisonUnavailable("Both sessions need a saved graph snapshot for automatic comparison; a historical summary alone cannot be recalculated.")
    request = str(selection.get("request") or "").casefold()
    selected = bool(re.search(r"\b(?:selected|selection|brushed|lassoed)\b", request)) or any(term in request for term in ("选中", "框选", "圈选"))
    whole = bool(re.search(r"\b(?:whole|entire|full)\b", request)) or "完整网络" in request
    filters = {role: graph.get("active_filter") for role, graph in snapshots.items()}
    filtering = any(isinstance(value, dict) and value.get("filtering") for value in filters.values())
    visible = "visible" in request or "可见" in request
    scope = "selected_subset" if selected else "visible_graph" if (filtering or visible) and not whole else "whole_graph"
    checks = []
    if not whole:
        signatures = {role: filter_signature(value.get("query")) if isinstance(value, dict) and value.get("filtering") else None for role, value in filters.items()}
        if signatures["reference"] != signatures["current"]:
            raise ComparisonUnavailable("The two snapshots have different active filters. Apply equivalent filters to both, or explicitly compare the whole graphs.")
        checks.append({"check": "filter_predicate", "status": "pass" if all(isinstance(value, dict) for value in filters.values()) else "unknown",
                       "detail": "Captured active filter predicates match." if all(isinstance(value, dict) for value in filters.values()) else "Filter metadata is incomplete; original sampling and data definitions remain unverified."})
    else:
        checks.append({"check": "filter_predicate", "status": "pass", "detail": "Explicit whole-graph request uses both complete snapshots, independent of display filters."})
    family = str((selection.get("node_type_filter") or {}).get("scope") or "mixed")
    graphs = {role: filter_gephi_graph_by_node_family(captured_scope(graph, scope), family) for role, graph in snapshots.items()}
    datasets = {}
    for role in graphs:
        source = reference if role == "reference" else current_session
        saved_profile = (source.get("dataset") or {}).get("profile") or {}
        datasets[role] = {**(source.get("dataset") or {}), "profile": {**saved_profile, **gephi_graph_profile(graphs[role])}}
    compatibility = compare_gephi_datasets(datasets["reference"], datasets["current"], reference.get("history_context"), current_session.get("history_context"))
    checks.extend(compatibility["checks"])
    failures = [check["detail"] for check in checks if check["status"] == "fail"]
    if failures:
        raise ComparisonUnavailable("The captured networks are not directly comparable: " + " ".join(failures))
    if selection.get("transfer_plan"):
        selection["transfer_plan"]["compatibility"] = {**compatibility, "checks": checks}
    cache_dir = Path(str(current_session.get("session_dir") or GEPHI_INTERACTIONS_DIR)) / "comparison-cache"
    run = paired_calculations(graphs["reference"], graphs["current"], cache_dir)
    run.update({"scope": scope, "node_family": family, "checks": checks,
                "sources": {"reference": {"session_id": reference.get("session_id"), "session_path": reference.get("session_path")},
                            "current": {"session_id": current_session.get("session_id"), "snapshot_path": current_session.get("workspace_snapshot_path")}},
                "steps": ["checked_captured_scopes", "filled_or_reused_metrics_for_both_graphs", "verified_matching_methods", "compared_available_metrics"]})
    metrics = {role: result["metrics"] for role, result in run["results"].items()}
    labels = {role: str(datasets[role].get("label") or role) for role in datasets}
    comparisons = {
        "density": "network density",
        "average_clustering": "average clustering", "degree_centralization": "degree centralization",
        "largest_component_ratio": "largest-component share", "modularity": "modularity",
        "cross_community_edge_ratio": "cross-community edge share",
        "pagerank_max_relative_to_uniform": "maximum PageRank relative to uniform",
        "max_betweenness": "maximum normalized betweenness",
        "node_count": "node count", "structural_edge_count": "unique structural edge count",
        "average_degree": "average degree", "component_count": "component count", "community_count": "community count",
    }
    bounded = {"density", "average_clustering", "degree_centralization", "largest_component_ratio", "cross_community_edge_ratio", "max_betweenness"}
    claims = []
    for key, display in comparisons.items():
        if key not in run["comparable_metrics"]:
            continue
        left, right = metrics["reference"][key], metrics["current"][key]
        similar = math.isclose(left, right, rel_tol=0.05, abs_tol=1e-9)
        relation = "similar" if similar else "higher" if right > left else "lower"
        claims.append({"metric": key, "reference_value": left, "current_value": right,
                       "difference": right - left, "relationship": relation, "bounded_ratio": key in bounded,
                       "claim": f"{labels['current']} has {relation} {display} compared with {labels['reference']} ({right:.4f} vs {left:.4f}).",
                       "evidence_type": "paired_snapshot_calculation"})
    scientific = {"status": run["status"], "claims": claims, "analogous_communities": match_analogous_communities(metrics["reference"], metrics["current"]),
                  "boundary": run["boundary"] + " Similar means a difference <=5% of the larger absolute value (absolute tolerance 1e-9); this is a descriptive threshold."}
    selection.update({"automatic_comparison": run, "graph_metrics": metrics, "scientific_comparison": scientific,
                      "community_detection_note": "Both captured scopes use the same seeded NetworkX Louvain procedure; original Gephi partitions are retained separately."})
    selection["dataset_comparison"] = {**{role: {**datasets[role], **metrics[role]} for role in metrics}, "scientific_comparison": scientific}
    # Regenerate domain evidence from the same scope as the new structural evidence.
    domain = {role: science_technology_profile(graph) if family == "mixed" else {"status": "not_applicable"} for role, graph in graphs.items()}
    citations = {role: multiplex_citation_profile(graph) for role, graph in graphs.items()}
    selection.update({"domain_profiles": domain, "citation_profiles": citations,
                      "domain_profile": domain["current"], "citation_profile": citations["current"],
                      "domain_comparison": compare_science_technology_profiles(domain["reference"], domain["current"], labels["reference"], labels["current"]),
                      "citation_comparison": compare_multiplex_citation_profiles(citations["reference"], citations["current"], labels["reference"], labels["current"])})
    for observation in selection.get("observations", []):
        if observation.get("source_observation_id") == "advanced-graph-metrics":
            role = observation["source_role"]
            observation.update({"metrics": metrics[role], "observed_fact": f"Recalculated {scope} metrics: density={metrics[role]['density']}, clustering={metrics[role]['average_clustering']}.",
                                "structural_interpretation": run["boundary"]})
    completed = {"inspect_topology", "compare_datasets", "run_statistics"}
    if all(result["metrics"].get("community_count") for result in run["results"].values()):
        completed.add("community_analysis")
    selection["resolved_operations"] = sorted(set(selection.get("resolved_operations", [])) | completed)
    selection["unresolved_operations"] = sorted(set(selection.get("unresolved_operations", [])) - completed)
    task_state = selection.get("task_state") or {}
    task_state["resolved_requirements"] = selection["resolved_operations"]
    task_state["unresolved_requirements"] = selection["unresolved_operations"]
    if task_state.get("versions"):
        task_state["versions"][-1].setdefault("grounding_outcome", {}).update(
            resolved_operations=selection["resolved_operations"],
            unresolved_operations=selection["unresolved_operations"],
        )
    selection["selected_artifact_refs"] = list(dict.fromkeys([
        *selection.get("selected_artifact_refs", []),
        *(result["artifact"] for result in run["results"].values() if result["artifact"]),
    ]))


def _bounded_gephi_value(
    value: Any,
    *,
    limit: int = 240,
    depth: int = 0,
) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if depth >= 5:
        text = " ".join(str(value).split())
        return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."
    if isinstance(value, dict):
        return {
            str(key): _bounded_gephi_value(
                item,
                limit=limit,
                depth=depth + 1,
            )
            for key, item in list(value.items())[:14]
        }
    if isinstance(value, list):
        return [
            _bounded_gephi_value(item, limit=limit, depth=depth + 1)
            for item in value[:8]
        ]
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _compact_gephi_metrics(metrics: Any) -> dict[str, Any]:
    if not isinstance(metrics, dict):
        return {}
    scalar_keys = {
        "selected_node_count",
        "selected_node_ratio",
        "internal_edge_count",
        "boundary_edge_count",
        "density",
        "internal_average_degree",
        "boundary_edge_ratio",
        "conductance",
        "whole_graph_node_count",
        "whole_graph_edge_count",
        "cross_relation_edge_count",
        "visible_node_count",
        "visible_edge_count",
        "filtered_out_node_count",
        "community_detection_status",
    }
    compact = {
        key: metrics[key]
        for key in scalar_keys
        if key in metrics and not isinstance(metrics[key], (dict, list))
    }
    for key in (
        "top_internal_nodes",
        "bridge_nodes",
        "community_attribute_distributions",
        "related_science_topics",
        "related_cpc_groups",
        "properties",
        "query_tree",
    ):
        if metrics.get(key):
            compact[key] = _bounded_gephi_value(metrics[key], limit=160)
    domain_profile = metrics.get("domain_profile") or {}
    if isinstance(domain_profile, dict) and domain_profile:
        compact["domain_profile"] = _compact_domain_profile(domain_profile)
    return compact


def _compact_advanced_graph_metrics(metrics: Any) -> dict[str, Any]:
    if not isinstance(metrics, dict):
        return {}
    scalar_keys = (
        "node_count",
        "edge_count",
        "structural_edge_count",
        "self_loop_count",
        "density",
        "average_degree",
        "average_weighted_degree",
        "average_clustering",
        "degree_centralization",
        "degree_assortativity",
        "component_count",
        "largest_component_ratio",
        "community_attribute",
        "community_count",
        "cross_community_edge_ratio",
        "method",
    )
    compact = {key: metrics.get(key) for key in scalar_keys if key in metrics}
    compact["top_degree_nodes"] = [
        {
            "node_id": item.get("node_id"),
            "label": _bounded_gephi_value(item.get("label") or "", limit=120),
            "degree": item.get("degree"),
            "weighted_degree": item.get("weighted_degree"),
        }
        for item in (metrics.get("top_degree_nodes") or [])[:6]
        if isinstance(item, dict)
    ]
    compact["largest_communities"] = [
        {
            key: item.get(key)
            for key in (
                "community",
                "node_count",
                "node_ratio",
                "internal_edge_count",
                "boundary_edge_count",
                "density",
                "conductance",
            )
            if key in item
        }
        for item in (metrics.get("community_profiles") or [])[:6]
        if isinstance(item, dict)
    ]
    return compact


def _compact_dataset_descriptor(dataset: Any) -> dict[str, Any]:
    if not isinstance(dataset, dict):
        return {}
    profile = dataset.get("profile") or {}
    case = dataset.get("case") or {}
    return {
        "dataset_id": dataset.get("dataset_id"),
        "label": dataset.get("label"),
        "case_role": case.get("case_role"),
        "case_dataset_label": case.get("dataset_label"),
        "node_count": dataset.get("node_count") or profile.get("node_count"),
        "edge_count": dataset.get("edge_count") or profile.get("edge_count"),
        "node_types": _bounded_gephi_value(profile.get("node_types") or {}),
        "edge_types": _bounded_gephi_value(profile.get("edge_types") or {}),
        "attribute_names": list(profile.get("attribute_names") or [])[:30],
    }


def _compact_transfer_plan(plan: Any) -> dict[str, Any]:
    if not isinstance(plan, dict):
        return {}
    compatibility = plan.get("compatibility") or {}
    return {
        "transfer_plan_id": plan.get("transfer_plan_id"),
        "reference_session_id": plan.get("reference_session_id"),
        "current_session_id": plan.get("current_session_id"),
        "reference_dataset": _compact_dataset_descriptor(
            plan.get("reference_dataset") or {}
        ),
        "current_dataset": _compact_dataset_descriptor(
            plan.get("current_dataset") or {}
        ),
        "followup_intent": _bounded_gephi_value(
            plan.get("followup_intent") or {}, limit=180
        ),
        "compatibility": {
            key: _bounded_gephi_value(value, limit=180)
            for key, value in compatibility.items()
            if key
            in {
                "status",
                "score",
                "compatible",
                "incompatible",
                "warnings",
                "rationale",
            }
        },
        "actions": _bounded_gephi_value(plan.get("actions") or {}, limit=180),
        "excluded_context": _bounded_gephi_value(
            plan.get("excluded_context") or {}, limit=180
        ),
        "method_dependency_resolution": _bounded_gephi_value(
            plan.get("method_dependency_resolution") or {}, limit=180
        ),
    }


def _compact_domain_profile(profile: Any) -> dict[str, Any]:
    if not isinstance(profile, dict):
        return {}
    scalar_keys = {
        "status",
        "graph_role",
        "scope",
        "total_fractional_weight",
        "science_topic_count",
        "technology_group_count",
        "boundary",
    }
    compact = {key: profile.get(key) for key in scalar_keys if key in profile}
    for key in ("science_topic_shares", "technology_area_shares"):
        if profile.get(key):
            compact[key] = _bounded_gephi_value(profile[key], limit=140)
    for key in ("top_connections", "claims"):
        if profile.get(key):
            compact[key] = _bounded_gephi_value(
                list(profile[key])[:5], limit=140
            )
    return compact


def _compact_citation_profile(profile: Any) -> dict[str, Any]:
    if not isinstance(profile, dict):
        return {}
    compact = {
        key: _bounded_gephi_value(value, limit=140)
        for key, value in profile.items()
        if key
        in {
            "status",
            "node_counts",
            "available_relations",
            "same_type_edge_count",
            "boundary",
        }
    }
    for key in ("relations", "claims"):
        if profile.get(key):
            compact[key] = _bounded_gephi_value(
                list(profile[key])[:5], limit=140
            )
    return compact


def _compact_subset_profile(profile: Any) -> dict[str, Any]:
    if not isinstance(profile, dict):
        return {}
    return {
        key: _bounded_gephi_value(value, limit=180)
        for key, value in profile.items()
        if key
        in {
            "profile_id",
            "source_observation_id",
            "observed_fact",
            "interpretation",
            "intent",
            "capture_level",
            "selection_reasoning",
        }
    } | {"metrics": _compact_gephi_metrics(profile.get("metrics") or {})}


def _compact_structural_analogues(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    candidates = []
    for candidate in payload.get("candidates") or []:
        if not isinstance(candidate, dict):
            continue
        candidates.append(
            {
                "candidate_id": candidate.get("candidate_id"),
                "grouping": candidate.get("grouping"),
                "grouping_key": candidate.get("grouping_key"),
                "label": candidate.get("label"),
                "node_count": len(candidate.get("node_ids") or []),
                "similarity": candidate.get("similarity"),
                "metrics": _compact_gephi_metrics(candidate.get("metrics") or {}),
                "metric_differences": _bounded_gephi_value(
                    candidate.get("metric_differences") or {},
                    limit=160,
                ),
                "reason": _bounded_gephi_value(
                    candidate.get("reason") or "",
                    limit=180,
                ),
            }
        )
        if len(candidates) >= 5:
            break
    return {
        "status": payload.get("status"),
        "reference_profile_id": payload.get("reference_profile_id"),
        "metric_weights": payload.get("metric_weights") or {},
        "candidates": candidates,
        "boundary": payload.get("boundary"),
    }


def _compact_subset_comparison(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    return {
        "status": payload.get("status"),
        "reference_label": payload.get("reference_label"),
        "current_label": payload.get("current_label"),
        "reference_profile": _compact_subset_profile(
            payload.get("reference_profile") or {}
        ),
        "current_profile": _compact_subset_profile(
            payload.get("current_profile") or {}
        ),
        "metrics": _bounded_gephi_value(payload.get("metrics") or [], limit=180),
        "claims": _bounded_gephi_value(payload.get("claims") or [], limit=180),
        "boundary": payload.get("boundary"),
    }


def _compact_gephi_comparison(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    compact = {
        key: payload.get(key)
        for key in ("status", "boundary")
        if key in payload
    }
    for key in (
        "claims",
        "metrics",
        "analogous_communities",
        "reference_top_connections",
        "current_top_connections",
    ):
        if payload.get(key):
            compact[key] = _bounded_gephi_value(
                list(payload[key])[:8], limit=220
            )
    return compact


def _compact_evidence_relation(relation: Any) -> dict[str, Any]:
    if not isinstance(relation, dict):
        return {}
    return {
        key: _bounded_gephi_value(relation.get(key), limit=180)
        for key in (
            "schema_version",
            "relation_id",
            "evidence_id",
            "subject_id",
            "relation",
            "confidence",
            "rationale",
            "reason",
            "decision_mode",
            "selected",
            "observation_type",
            "provenance_refs",
        )
        if relation.get(key) not in (None, "", [], {})
    }


def _gephi_package_relation_id(relation: dict[str, Any]) -> str:
    return str(
        relation.get("evidence_id")
        or relation.get("subject_id")
        or relation.get("observation_id")
        or ""
    )


def _compact_gephi_package_records(
    *,
    relations: list[dict[str, Any]],
    excluded: list[dict[str, Any]],
    selected_observation_ids: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Bound one LLM turn while retaining full audit records in the pipeline."""
    relation_limit = max(
        0,
        min(
            80,
            int(DEFAULT_EVIDENCE_BUDGET["evidence_relations"]),
        )
        - len(selected_observation_ids),
    )
    exclusion_limit = min(
        40,
        int(DEFAULT_EVIDENCE_BUDGET["excluded_evidence"]),
    )
    matching_relations = [
        item
        for item in relations
        if _gephi_package_relation_id(item) in selected_observation_ids
        or bool(item.get("selected"))
    ]
    compact_relations = [
        _compact_evidence_relation(item)
        for item in matching_relations[-relation_limit:]
    ]
    compact_excluded = [
        {
            key: _bounded_gephi_value(item.get(key), limit=180)
            for key in (
                "observation_id",
                "evidence_id",
                "reason",
                "relation",
                "source_role",
            )
            if item.get(key) not in (None, "", [], {})
        }
        for item in excluded[-exclusion_limit:]
        if isinstance(item, dict)
    ]
    return compact_relations, compact_excluded, {
        "policy": "task_selected_relations_and_recent_exclusion_sample",
        "relations_total": len(relations),
        "relations_included": len(compact_relations),
        "relations_omitted": max(0, len(relations) - len(compact_relations)),
        "excluded_total": len(excluded),
        "excluded_included": len(compact_excluded),
        "excluded_omitted": max(0, len(excluded) - len(compact_excluded)),
        "full_audit_location": "GroundingSelection and GroundPipeline records",
    }


def build_gephi_selection_output(session: dict[str, Any], selection: dict[str, Any]) -> dict[str, Any]:
    """Use complete captured data, never the bounded LLM evidence packet."""
    from network.gephi_selection_output import build_selection_output

    if selection.get("cross_session"):
        return {}
    output = build_selection_output(_session_graph(session), selection.get("selected_node_ids") or [])
    if output:
        snapshot = session.get("workspace_snapshot") or {}
        output["source"] = {
            "session_id": session.get("session_id"), "captured_at": snapshot.get("captured_at"),
            "snapshot_path": session.get("workspace_snapshot_path"), "active_filter": snapshot.get("active_filter"),
            "selected_node_ids": selection.get("selected_node_ids"),
        }
    return output


def build_gephi_conversation_evidence(
    session: dict[str, Any],
    selection: dict[str, Any],
) -> dict[str, Any]:
    """Build a bounded, provenance-bearing packet for one grounded LLM turn."""
    node_type_filter = selection.get("node_type_filter") or {}
    request_text = str(selection.get("request") or "").casefold()
    domain_requested = any(
        term in request_text
        for term in (
            "science",
            "technology",
            "topic",
            "field",
            "domain",
            "cpc",
            "patent",
        )
    )
    citation_requested = any(
        term in request_text
        for term in ("citation", "citing", "cited", "paper-patent")
    )
    subset_requested = bool(selection.get("selected_node_ids")) or any(
        term in request_text
        for term in ("selected", "selection", "cluster", "neighborhood", "lasso", "brush")
    )
    structural_requested = any(
        term in request_text
        for term in (
            "graph structure",
            "topology",
            "density",
            "clustering",
            "component",
            "centrality",
            "layout",
            "forceatlas",
        )
    )
    broad_comparison = (
        bool(selection.get("cross_session"))
        and not domain_requested
        and not citation_requested
        and not subset_requested
        and not structural_requested
    )
    node_family_scope = str(node_type_filter.get("scope") or "mixed")
    graph = filter_gephi_graph_by_node_family(
        _session_graph(session),
        node_family_scope,
    )
    nodes = graph.get("nodes") or {}
    edges = graph.get("edges") or {}
    selected_ids = [
        str(value)
        for value in selection.get("selected_node_ids", []) or []
        if str(value)
    ]
    selected_set = set(selected_ids)
    cpc_group_ranking = (
        selected_cpc_group_ranking(
            _session_graph(session),
            selection.get("raw_selected_node_ids") or selected_ids,
            selection.get("request", ""),
        )
        if is_selected_cpc_ranking_request(str(selection.get("request") or ""))
        else {}
    )
    incident: dict[str, list[dict[str, Any]]] = {
        node_id: [] for node_id in selected_ids
    }
    degree: dict[str, int] = {node_id: 0 for node_id in selected_ids}
    weighted_degree: dict[str, float] = {node_id: 0.0 for node_id in selected_ids}
    for edge in edges.values():
        if not isinstance(edge, dict):
            continue
        source = str(edge.get("source") or "")
        target = str(edge.get("target") or "")
        if source not in selected_set and target not in selected_set:
            continue
        try:
            weight = float(edge.get("weight") or 1.0)
        except (TypeError, ValueError):
            weight = 1.0
        edge_attributes = edge.get("attributes") or {}
        if not isinstance(edge_attributes, dict):
            edge_attributes = {}
        relation = {
            "edge_id": str(edge.get("id") or ""),
            "source_id": source,
            "source_label": str((nodes.get(source) or {}).get("label") or source),
            "target_id": target,
            "target_label": str((nodes.get(target) or {}).get("label") or target),
            "weight": round(weight, 4),
            "edge_type": str(
                edge_attributes.get("citation_relation")
                or edge_attributes.get("edge_type")
                or edge.get("type")
                or ""
            ),
            "internal_to_selection": source in selected_set and target in selected_set,
        }
        for node_id in (source, target):
            if node_id in selected_set:
                degree[node_id] += 1
                weighted_degree[node_id] += weight
                if len(incident[node_id]) < 30:
                    incident[node_id].append(relation)

    def node_record(node_id: str) -> dict[str, Any]:
        node = nodes.get(node_id) or {}
        return {
            "node_id": node_id,
            "label": str(node.get("label") or node_id),
            "size": node.get("size"),
            "degree_in_captured_graph": degree.get(node_id, 0),
            "weighted_connectivity": round(weighted_degree.get(node_id, 0.0), 4),
            "attributes": _bounded_gephi_value(node.get("attributes") or {}),
            "incident_relations": incident.get(node_id, []),
        }

    ranked_ids = sorted(
        selected_ids,
        key=lambda node_id: (
            -weighted_degree.get(node_id, 0.0),
            -degree.get(node_id, 0),
            node_id,
        ),
    )
    selected_nodes = [node_record(node_id) for node_id in ranked_ids[:30]]
    observations = []
    for observation in selection.get("observations", []) or []:
        if not isinstance(observation, dict):
            continue
        observation_metrics = observation.get("metrics") or {}
        if (
            node_family_scope != "mixed"
            and observation.get("observation_type") == "selection"
        ):
            observation_node_ids = filter_gephi_node_ids(
                graph,
                observation.get("node_ids") or [],
                node_family_scope,
            )
            observation_metrics = (
                subgraph_metrics(
                    graph,
                    observation_node_ids,
                    node_family_scope=node_family_scope,
                )
                if observation_node_ids
                else {}
            )
        observations.append(
            {
                "observation_id": observation.get("observation_id"),
                "form": observation.get("form"),
                "content": observation.get("content")
                or observation.get("observed_fact")
                or observation.get("structural_interpretation"),
                "type": observation.get("observation_type"),
                "source_basis": observation.get("source_basis"),
                "confidence": observation.get("confidence"),
                "uncertainty": observation.get("uncertainty") or [],
                "entity_refs": (observation.get("entity_refs") or [])[:100],
                "episode_ids": (
                    observation.get("episode_ids")
                    or observation.get("episode_refs")
                    or []
                )[:30],
                "source_role": observation.get("source_role") or "current",
                "source_session_id": observation.get("source_session_id")
                or session.get("session_id"),
                "source_dataset_id": observation.get("source_dataset_id"),
                "source_dataset_label": observation.get("source_dataset_label"),
                "context_type": observation.get("context_type"),
                "observed_fact": observation.get("observed_fact"),
                "structural_interpretation": observation.get(
                    "structural_interpretation"
                ),
                "semantic_relation": observation.get("semantic_relation"),
                "capture_level": observation.get("capture_level"),
                "event_timestamp": observation.get("event_timestamp"),
                "metrics": _compact_gephi_metrics(
                    observation_metrics
                ),
                "node_type_scope": node_family_scope,
                "evidence_event_ids": (
                    observation.get("evidence_event_ids") or []
                )[:30],
                "artifact_refs": (observation.get("artifact_refs") or [])[:20],
            }
        )
    prior_dialogue = [
        {
            "question": str(turn.get("question") or ""),
            "answer": str(turn.get("answer") or "")[:1200],
            "selection_id": str(turn.get("selection_id") or ""),
        }
        for turn in (session.get("grounded_conversation") or [])[-6:]
        if isinstance(turn, dict)
    ]
    selected_readback: list[dict[str, Any]] = []
    included_observation_ids: set[str] = set()
    source_session_ids = [
        str((item or {}).get("session_id") or "")
        for item in selection.get("source_sessions") or []
        if isinstance(item, dict) and item.get("session_id")
    ]
    if not source_session_ids:
        source_session_ids = [str(session.get("session_id") or "")]

    def readback_priority(item: dict[str, Any], sequence: int) -> tuple[int, int]:
        observation_id = str(item.get("observation_id") or "")
        metrics = item.get("metrics") or {}
        priority = 0
        if ":GSP-" in observation_id or observation_id.startswith("GSP-"):
            priority += 100
        if observation_id.endswith("advanced-graph-metrics"):
            priority += 90
        if isinstance(metrics, dict) and metrics.get("selected_node_count"):
            priority += 80
        if item.get("context_type") == "insight":
            priority += 20
        return priority, sequence

    per_source_budget = max(1, 8 // max(1, len(source_session_ids)))
    for source_session_id in source_session_ids:
        candidates = [
            (sequence, item)
            for sequence, item in enumerate(observations)
            if str(item.get("source_session_id") or "") == source_session_id
        ]
        candidates.sort(
            key=lambda pair: readback_priority(pair[1], pair[0]),
            reverse=True,
        )
        for _, candidate in candidates[:per_source_budget]:
            selected_readback.append(candidate)
            candidate_id = str(candidate.get("observation_id") or "")
            if candidate_id:
                included_observation_ids.add(candidate_id)
    for observation in observations:
        observation_id = str(observation.get("observation_id") or "")
        if observation_id and observation_id in included_observation_ids:
            continue
        selected_readback.append(observation)
        if observation_id:
            included_observation_ids.add(observation_id)
        if len(selected_readback) >= 8:
            break
    dataset = session.get("dataset") or {}
    source_sessions = []
    for source in selection.get("source_sessions") or []:
        if not isinstance(source, dict):
            continue
        source_dataset = source.get("dataset") or {}
        source_profile = source_dataset.get("profile") or {}
        source_sessions.append(
            {
                "role": source.get("role"),
                "session_id": source.get("session_id"),
                "dataset": {
                    "dataset_id": source_dataset.get("dataset_id"),
                    "label": source_dataset.get("label"),
                    "case_role": (source_dataset.get("case") or {}).get(
                        "case_role"
                    ),
                    "case_dataset_label": (source_dataset.get("case") or {}).get(
                        "dataset_label"
                    ),
                    "node_count": source_dataset.get("node_count")
                    or source_profile.get("node_count"),
                    "edge_count": source_dataset.get("edge_count")
                    or source_profile.get("edge_count"),
                },
                "selected_context_types": source.get(
                    "selected_context_types"
                )
                or [],
            }
        )
    case_payload = {
        "session_id": session.get("session_id"),
        "dataset": {
            "dataset_id": dataset.get("dataset_id"),
            "label": dataset.get("label"),
            "case_role": (dataset.get("case") or {}).get("case_role"),
            "case_dataset_label": (dataset.get("case") or {}).get(
                "dataset_label"
            ),
            "node_count": dataset.get("node_count")
            or (dataset.get("profile") or {}).get("node_count")
            or len(nodes),
            "edge_count": dataset.get("edge_count")
            or (dataset.get("profile") or {}).get("edge_count")
            or len(edges),
        },
        "selected_nodes": selected_nodes,
        "metrics": _compact_gephi_metrics(selection.get("subgraph_metrics") or {}),
        "dataset_compatibility": _compact_transfer_plan(
            selection.get("transfer_plan") or {}
        ).get("compatibility", {}),
        "transfer_plan": _compact_transfer_plan(
            selection.get("transfer_plan") or {}
        ),
        "latest_selection": {
            "applies_to": "current_session",
            "selection_id": selection.get("selection_id"),
            "node_type_filter": _bounded_gephi_value(node_type_filter),
            "raw_selected_node_count": len(
                selection.get("raw_selected_node_ids") or selected_ids
            ),
            "kind": (
                "single_node"
                if len(selected_ids) == 1
                else "area_or_cluster"
                if len(selected_ids) > 1
                else "none"
            ),
            "selected_node_count": len(selected_ids),
            "selected_node_ids": selected_ids[:100],
            "selected_nodes": selected_nodes,
            "node_details_truncated": len(selected_ids) > len(selected_nodes),
            "subgraph_metrics": _compact_gephi_metrics(
                selection.get("subgraph_metrics") or {}
            ),
            "domain_profile": _compact_domain_profile(
                selection.get("domain_profile") or {}
            ),
            "citation_profile": _compact_citation_profile(
                selection.get("citation_profile") or {}
            ),
            "selected_cpc_group_ranking": cpc_group_ranking,
        },
        "selected_readback": selected_readback[:8],
        "comparison_context": _bounded_gephi_value(
            {
                "selection_comparison": selection.get("selection_comparison") or {},
            }
        ),
        "cross_session_evidence": _bounded_gephi_value(
            {
                "enabled": bool(selection.get("cross_session")),
                "source_sessions": source_sessions,
                "followup_intent": (
                    selection.get("transfer_plan") or {}
                ).get("followup_intent")
                or {},
                "graph_metrics": {
                    role: _compact_advanced_graph_metrics(metrics)
                    for role, metrics in (
                        selection.get("graph_metrics") or {}
                    ).items()
                },
                "scientific_comparison": _compact_gephi_comparison(
                    selection.get("scientific_comparison") or {}
                ),
                **({"automatic_calculation": {
                    "scope": selection["automatic_comparison"]["scope"],
                    "method": selection["automatic_comparison"]["method"],
                    "checks": selection["automatic_comparison"]["checks"],
                    "scale_ratio": selection["automatic_comparison"]["scale_ratio"],
                    "boundary": selection["automatic_comparison"]["boundary"],
                    "node_roles": {
                        role: {
                            "pagerank": result["metrics"].get("top_pagerank_nodes", [])[:3],
                            "betweenness": result["metrics"].get("top_betweenness_nodes", [])[:3],
                            "failures": result["failures"],
                        } for role, result in selection["automatic_comparison"]["results"].items()
                    },
                }} if selection.get("automatic_comparison") else {}),
                **({"domain_profiles": {
                    role: _compact_domain_profile(profile)
                    for role, profile in (
                        selection.get("domain_profiles") or {}
                    ).items()
                }} if domain_requested or broad_comparison else {}),
                **({"domain_comparison": _compact_gephi_comparison(
                    selection.get("domain_comparison") or {}
                )} if domain_requested or broad_comparison else {}),
                **({"citation_profiles": {
                    role: _compact_citation_profile(profile)
                    for role, profile in (
                        selection.get("citation_profiles") or {}
                    ).items()
                }} if citation_requested or broad_comparison else {}),
                **({"citation_comparison": _compact_gephi_comparison(
                    selection.get("citation_comparison") or {}
                )} if citation_requested or broad_comparison else {}),
                **({"selected_subset_comparison": _compact_subset_comparison(
                    selection.get("selected_subset_comparison") or {}
                )} if subset_requested else {}),
                **({"structural_analogue_matching": _compact_structural_analogues(
                    selection.get("structural_analogue_matching") or {}
                )} if subset_requested else {}),
            }
        ),
        "provenance": {
            "selected_observation_ids": selection.get("selected_observation_ids") or [],
            "selected_event_ids": selection.get("selected_event_ids") or [],
            "selected_artifact_refs": selection.get("selected_artifact_refs") or [],
            "capture_boundary": selection.get("capture_boundary") or "",
            "selection_confidence": selection.get("selection_confidence"),
            "node_type_filter": _bounded_gephi_value(node_type_filter),
        },
        "prior_grounded_dialogue": prior_dialogue,
    }
    legacy_provenance = dict(case_payload.pop("provenance", {}) or {})
    common_ground = refresh_gephi_common_ground(session, selection=selection)
    raw_event_refs = list(
        dict.fromkeys(
            str(value)
            for value in selection.get("selected_event_ids") or []
            if value
        )
    )
    artifact_refs = list(
        dict.fromkeys(
            str(value)
            for value in selection.get("selected_artifact_refs") or []
            if value
        )
    )
    selected_observations = selected_readback[:8]
    supporting_episodes_all = select_supporting_episodes(
        session.get("interaction_episodes") or [],
        selection.get("observations") or [],
        raw_event_refs,
    )
    supporting_episode_limit = int(
        DEFAULT_EVIDENCE_BUDGET["supporting_episodes"]
    )
    supporting_episodes = supporting_episodes_all[-supporting_episode_limit:]
    reasoning = selection.get("selection_reasoning") or {}
    pipeline_relations = grounding_pipeline_relations(
        session,
        str(selection.get("grounding_pipeline_id") or ""),
    )
    selected_observation_ids = {
        str(item.get("observation_id") or "")
        for item in selected_observations
        if item.get("observation_id")
    }
    evidence_relations, excluded_evidence, package_compaction = (
        _compact_gephi_package_records(
            relations=pipeline_relations,
            excluded=[
                item
                for item in selection.get("excluded") or []
                if isinstance(item, dict)
            ],
            selected_observation_ids=selected_observation_ids,
        )
    )
    for observation in selected_observations:
        observation_id = str(observation.get("observation_id") or "")
        decision = reasoning.get(observation_id) or {}
        evidence_relations.append(
            {
                "relation_id": f"ER-{observation_id}",
                "subject_id": observation_id,
                "relation": observation.get("semantic_relation")
                or decision.get("relation")
                or "contextual",
                "confidence": decision.get("score")
                or selection.get("selection_confidence"),
                "reason": decision.get("reason") or "selected Gephi read-back",
            }
        )
    package_compaction["supporting_episodes_total"] = len(
        supporting_episodes_all
    )
    package_compaction["supporting_episodes_included"] = len(
        supporting_episodes
    )
    package_compaction["supporting_episodes_omitted"] = max(
        0,
        len(supporting_episodes_all) - len(supporting_episodes),
    )
    package = build_common_evidence_package(
        case_id="gephi",
        session_id=str(session.get("session_id") or ""),
        task_state=session.get("task_state") or {},
        request=str(selection.get("request") or ""),
        selected_observations=selected_observations,
        supporting_episodes=supporting_episodes,
        artifact_refs=artifact_refs[: int(DEFAULT_EVIDENCE_BUDGET["artifact_refs"])],
        raw_event_refs=raw_event_refs[: int(DEFAULT_EVIDENCE_BUDGET["raw_event_refs"])],
        evidence_relations=evidence_relations,
        explicit_judgments=list(
            common_ground.get("explicit_judgments") or []
        )[-int(DEFAULT_EVIDENCE_BUDGET["explicit_judgments"]):],
        excluded_evidence=excluded_evidence,
        sufficiency=selection.get("evidence_sufficiency") or {},
        provenance={
            **legacy_provenance,
            "selection_id": str(selection.get("selection_id") or ""),
            "grounding_pipeline_id": str(selection.get("grounding_pipeline_id") or ""),
            "source_session_ids": source_session_ids,
            "package_compaction": package_compaction,
        },
        case_payload=case_payload,
        common_ground=common_ground,
    )
    record_evidence_package(session, package)
    attach_evidence_package(
        session,
        pipeline_id=str(selection.get("grounding_pipeline_id") or ""),
        package=package,
    )
    return {**case_payload, **package, "packet_id": package["package_id"]}


def gephi_comparison_metric_rows(
    selection: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    scientific = selection.get("scientific_comparison") or {}
    whole_graph_names = {
        "density": "Network density",
        "average_clustering": "Average clustering",
        "degree_centralization": "Degree centralization",
        "cross_community_edge_ratio": "Cross-community edge share",
        "largest_component_ratio": "Largest-component share",
    }
    for claim in scientific.get("claims") or []:
        metric = str(claim.get("metric") or "")
        rows.append(
            {
                "scope": (selection.get("automatic_comparison") or {}).get("scope", "whole_graph"),
                "metric": metric,
                "display": whole_graph_names.get(metric, metric.replace("_", " ").title()),
                "reference_value": float(claim.get("reference_value") or 0.0),
                "current_value": float(claim.get("current_value") or 0.0),
                "difference": float(claim.get("difference") or 0.0),
                "bounded_ratio": claim.get("bounded_ratio", True),
                "evidence_type": str(claim.get("evidence_type") or ""),
            }
        )
    subset = selection.get("selected_subset_comparison") or {}
    for row in subset.get("metrics") or []:
        metric = str(row.get("metric") or "")
        rows.append(
            {
                "scope": "selected_subset",
                "metric": metric,
                "display": str(row.get("display") or metric.replace("_", " ").title()),
                "reference_value": float(row.get("reference_value") or 0.0),
                "current_value": float(row.get("current_value") or 0.0),
                "difference": float(row.get("difference") or 0.0),
                "bounded_ratio": metric != "internal_average_degree",
                "evidence_type": "captured_selection_structural_profile",
            }
        )
    domain = selection.get("domain_comparison") or {}
    for item in domain.get("metrics") or []:
        category = str(item.get("category") or "domain")
        rows.append(
            {
                "scope": category,
                "metric": f"{category}:{item.get('key', '')}",
                "display": str(item.get("label") or item.get("key") or ""),
                "reference_value": float(item.get("reference_value") or 0.0),
                "current_value": float(item.get("current_value") or 0.0),
                "difference": float(item.get("difference") or 0.0),
                "bounded_ratio": True,
                "evidence_type": "fractional_paper_patent_edge_share",
            }
        )
    citation = selection.get("citation_comparison") or {}
    for item in citation.get("metrics") or []:
        relation = str(item.get("relation") or "citation")
        rows.append(
            {
                "scope": "citation_relation",
                "metric": f"citation_density:{relation}",
                "display": str(item.get("display") or relation),
                "reference_value": float(item.get("reference_value") or 0.0),
                "current_value": float(item.get("current_value") or 0.0),
                "difference": float(item.get("difference") or 0.0),
                "bounded_ratio": True,
                "evidence_type": "typed_citation_relation",
            }
        )
    return rows


def render_gephi_comparison_svg(rows, reference_label, current_label, palettes=None) -> str:
    from network.gephi_comparison_chart import render_comparison_svg
    return render_comparison_svg(rows, gephi_display_text(reference_label), gephi_display_text(current_label), palettes)


def gephi_comparison_palettes(session, selection):
    from network.gephi_chart_style import captured_palette
    plan = selection.get("transfer_plan") or {}
    reference_id = str(plan.get("reference_session_id") or "")
    root = Path(session["session_dir"]).parent if session.get("session_dir") else GEPHI_SESSIONS_DIR
    reference = read_json_object(root / reference_id / "session.json") if reference_id and Path(reference_id).name == reference_id else {}
    palettes = {}
    scope = (selection.get("automatic_comparison") or {}).get("scope", "whole_graph")
    for role, source in (("reference", reference), ("current", session)):
        graph = _session_graph(source) if source else {}
        snapshot = source.get("workspace_snapshot") or {}
        ids = snapshot.get("selected_node_ids") if scope == "selected_subset" else snapshot.get("visible_node_ids") if scope == "visible_graph" else None
        palettes[role] = {**captured_palette(graph, ids), "scope": scope, "session_id": source.get("session_id", "")}
    return palettes


def write_gephi_comparison_artifacts(
    session: dict[str, Any],
    selection: dict[str, Any],
    report_path: Path,
) -> dict[str, str]:
    rows = gephi_comparison_metric_rows(selection)
    if not selection.get("cross_session") or not rows:
        return {}
    stem = report_path.stem
    csv_path = report_path.with_name(f"{stem}-comparison-metrics.csv")
    chart_path = report_path.with_name(f"{stem}-comparison-chart.svg")
    provenance_path = report_path.with_name(f"{stem}-comparison-provenance.json")
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "scope",
                "metric",
                "display",
                "reference_value",
                "current_value",
                "difference",
                "evidence_type",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: row.get(key, "")
                    for key in writer.fieldnames
                }
            )
    transfer_plan = selection.get("transfer_plan") or {}
    reference_dataset = transfer_plan.get("reference_dataset") or {}
    current_dataset = transfer_plan.get("current_dataset") or {}
    palettes = gephi_comparison_palettes(session, selection)
    chart_path.write_text(
        render_gephi_comparison_svg(
            rows,
            str(reference_dataset.get("label") or "Reference"),
            str(current_dataset.get("label") or "Current"),
            palettes,
        ),
        encoding="utf-8",
    )
    scientific_claims = list(
        (selection.get("scientific_comparison") or {}).get("claims") or []
    )
    subset_claims = list(
        (selection.get("selected_subset_comparison") or {}).get("claims") or []
    )
    domain_claims = list(
        (selection.get("domain_comparison") or {}).get("claims") or []
    )
    citation_claims = list(
        (selection.get("citation_comparison") or {}).get("claims") or []
    )
    provenance = {
        "artifact_id": f"GCA-{uuid4().hex[:12]}",
        "created_at": now(),
        "request": selection.get("request", ""),
        "automatic_comparison": selection.get("automatic_comparison") or {},
        "report": str(report_path),
        "chart": str(chart_path),
        "chart_palettes": palettes,
        "metrics_csv": str(csv_path),
        "source_sessions": selection.get("source_sessions") or [],
        "reference_dataset": reference_dataset,
        "current_dataset": current_dataset,
        "transfer_plan_id": transfer_plan.get("transfer_plan_id", ""),
        "procedure_state": session.get("procedure_state") or {},
        "claim_provenance": [
            {
                **claim,
                "scope": (selection.get("automatic_comparison") or {}).get("scope", "whole_graph"),
                "source_sessions": [
                    transfer_plan.get("reference_session_id", ""),
                    transfer_plan.get("current_session_id", ""),
                ],
            }
            for claim in scientific_claims
        ]
        + [
            {
                **claim,
                "scope": "selected_subset",
                "source_sessions": [
                    transfer_plan.get("reference_session_id", ""),
                    transfer_plan.get("current_session_id", ""),
                ],
            }
            for claim in subset_claims
        ]
        + [
            {
                **claim,
                "scope": "science_technology_domain",
                "source_sessions": [
                    transfer_plan.get("reference_session_id", ""),
                    transfer_plan.get("current_session_id", ""),
                ],
            }
            for claim in domain_claims
        ]
        + [
            {
                **claim,
                "scope": "citation_relation",
                "source_sessions": [
                    transfer_plan.get("reference_session_id", ""),
                    transfer_plan.get("current_session_id", ""),
                ],
            }
            for claim in citation_claims
        ],
        "selected_observation_ids": selection.get("selected_observation_ids") or [],
        "selected_event_ids": selection.get("selected_event_ids") or [],
        "selected_artifact_refs": selection.get("selected_artifact_refs") or [],
        "metric_definitions": {
            "density": (
                "Unique non-self-loop internal node pairs divided by possible "
                "directed or undirected pairs; parallel edges do not inflate density."
            ),
            "average_clustering": "Mean local clustering in the captured graph.",
            "degree_centralization": "Freeman-style normalized degree centralization.",
            "selected_node_ratio": "Selected nodes divided by whole-graph nodes.",
            "boundary_edge_ratio": "Boundary edges divided by selected-subgraph incident edges.",
            "conductance": "Boundary edges divided by twice internal edges plus boundary edges.",
            "science_topic_share": (
                "A science topic's paper-to-patent citation edge "
                "weight divided by total edge weight in that university graph."
            ),
            "technology_area_share": (
                "An exact CPC group's paper-to-patent citation edge "
                "weight divided by total edge weight in that university graph."
            ),
            "citation_relation_density": (
                "Observed directed edges divided by possible directed pairs "
                "within paper-paper, patent-paper, or patent-patent relation."
            ),
        },
        "evidence_boundaries": [
            str((selection.get("scientific_comparison") or {}).get("boundary") or ""),
            str((selection.get("selected_subset_comparison") or {}).get("boundary") or ""),
            str((selection.get("domain_comparison") or {}).get("boundary") or ""),
            str((selection.get("citation_comparison") or {}).get("boundary") or ""),
            str(selection.get("capture_boundary") or ""),
        ],
    }
    write_json(provenance_path, provenance)
    artifacts = {
        "report": str(report_path),
        "metrics_csv": str(csv_path),
        "comparison_chart": str(chart_path),
        "provenance": str(provenance_path),
    }
    if selection.get("automatic_comparison"):
        distribution_path = report_path.with_name(f"{stem}-degree-distributions.csv")
        with distribution_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["dataset_role", "degree", "count", "node_share", "normalized_degree"])
            writer.writeheader()
            for role, metrics in selection["graph_metrics"].items():
                for row in metrics["degree_distribution"]:
                    writer.writerow({"dataset_role": role, **row})
        artifacts["degree_distributions"] = str(distribution_path)
    return artifacts


def write_scoped_gephi_analysis(
    session: dict[str, Any],
    selection: dict[str, Any],
    output: str | Path | None = None,
) -> dict[str, Any]:
    request = str(selection.get("request") or "Analyze the selected Gephi context")
    output_path = (
        Path(output)
        if output
        else Path(session.get("session_dir") or GEPHI_INTERACTIONS_DIR)
        / "scoped-analysis.md"
    )
    task_frame = selection.get("task_frame") or {}
    lines = [
        f"# Gephi analysis: {request}",
        "",
        "## Task-conditioned selection",
        "",
        f"- Intent: {task_frame.get('intent', 'analyze')}",
        f"- Scope facets: {', '.join(task_frame.get('scope_facets', [])) or 'None'}",
        f"- Required operations: {', '.join(selection.get('required_operations', [])) or 'None'}",
        f"- Resolved operations: {', '.join(selection.get('resolved_operations', [])) or 'None'}",
        f"- Unresolved operations: {', '.join(selection.get('unresolved_operations', [])) or 'None'}",
        f"- Selection confidence: {selection.get('selection_confidence', 'unknown')}",
    ]
    sufficiency = selection.get("evidence_sufficiency") or {}
    if sufficiency:
        lines.extend(
            [
                f"- Evidence sufficiency: {sufficiency.get('status', 'unknown')}",
                f"- Missing requirements: {', '.join(sufficiency.get('missing_requirements', [])) or 'None'}",
                f"- Supported output mode: {sufficiency.get('supported_output_mode', 'not_ready')}",
            ]
        )
    node_type_filter = selection.get("node_type_filter") or {}
    if node_type_filter:
        lines.append(
            f"- Node-type analysis scope: {node_type_filter.get('scope', 'mixed')} "
            f"({node_type_filter.get('filtered_selected_node_count', 0)} of "
            f"{node_type_filter.get('raw_selected_node_count', 0)} brushed nodes retained)"
        )
    verification = selection.get("auxiliary_verification") or {}
    if verification.get("checked_count"):
        lines.extend(
            [
                f"- LLM verification: {verification.get('checked_count', 0)} ambiguous relation(s) checked",
                f"- Algorithm/LLM agreement: {verification.get('agreement_count', 0)}/{verification.get('checked_count', 0)}",
                f"- User confirmation needed: {bool(verification.get('needs_user_confirmation'))}",
            ]
        )
    transfer_plan = selection.get("transfer_plan") or {}
    if transfer_plan:
        intent = transfer_plan.get("followup_intent") or {}
        reference_dataset = transfer_plan.get("reference_dataset") or {}
        current_dataset = transfer_plan.get("current_dataset") or {}
        lines.extend(
            [
                "",
                "## Historical context transfer",
                "",
                f"- Follow-up intent: {intent.get('intent', 'current_dataset_analysis')}",
                f"- Selected context: {', '.join(intent.get('requested_context_types', [])) or 'current'}",
                f"- Reference dataset: {reference_dataset.get('label') or reference_dataset.get('dataset_id') or 'None'}",
                f"- Current dataset: {current_dataset.get('label') or current_dataset.get('dataset_id') or 'Unknown'}",
                f"- Compatibility: {(transfer_plan.get('compatibility') or {}).get('status', 'not_applicable')}",
                f"- Execution mode: {transfer_plan.get('execution_mode', 'grounding_only')}",
            ]
        )
        intent_verification = intent.get("auxiliary_verification") or {}
        if intent_verification:
            lines.extend(
                [
                    f"- Intent verification resolution: {intent_verification.get('resolution', 'deterministic_only')}",
                    f"- Intent agreement: {intent_verification.get('agreement')}",
                    f"- Context agreement score: {intent_verification.get('context_agreement_score')}",
                ]
            )
        for action in transfer_plan.get("actions") or []:
            basis = str(action.get("selection_basis") or "")
            lines.append(
                f"- {action.get('action', '')}: {action.get('status', 'unknown')} "
                f"(source session {action.get('source_session_id', '')}"
                + (f"; basis={basis}" if basis else "")
                + ")"
            )
        dependencies = (
            transfer_plan.get("method_dependency_resolution") or {}
        ).get("dependencies") or []
        if dependencies:
            lines.extend(["", "### Exploration method dependencies", ""])
            for dependency in dependencies:
                lines.append(
                    f"- {dependency.get('component', '')}: "
                    f"{dependency.get('reason', '')} "
                    f"[evidence={', '.join(dependency.get('evidence_actions') or [])}]"
                )
        excluded = transfer_plan.get("excluded_context") or []
        if excluded:
            lines.extend(["", "### Context excluded from transfer", ""])
            for item in excluded:
                lines.append(
                    f"- {item.get('context_type', '')}: {item.get('reason', '')}"
                )
        procedure = session.get("procedure_state") or {}
        if procedure:
            lines.extend(
                [
                    "",
                    "### Procedure execution",
                    "",
                    f"- Status: {procedure.get('status', 'unknown')}",
                ]
            )
            for step in procedure.get("steps") or []:
                lines.append(
                    f"- {step.get('operation', '')}: {step.get('status', 'unknown')}"
                )
    lines.extend(["", "## Grounded observations", ""])
    observations = selection.get("observations") or []
    if observations:
        for observation in observations:
            source = ""
            if observation.get("source_session_id"):
                source = (
                    f"; source={observation.get('source_role', '')}:"
                    f"{observation.get('source_dataset_label') or observation.get('source_dataset_id', '')}"
                )
            lines.append(
                f"- Observed: {observation.get('observed_fact', observation.get('claim', ''))} "
                f"[{observation.get('observation_id', '')}; capture={observation.get('capture_level', 'unknown')}{source}]"
            )
            interpretation = observation.get("structural_interpretation") or observation.get("claim")
            if interpretation:
                lines.append(f"  Structural interpretation: {interpretation}")
            intent = observation.get("intent_inference") if isinstance(observation.get("intent_inference"), dict) else {}
            if intent:
                lines.append(
                    f"  Intent inference ({intent.get('confidence', '?')}): {intent.get('label', '')}"
                )
    else:
        lines.append("- No relevant semantic observation was available.")
    node_ids = selection.get("selected_node_ids") or []
    if node_ids:
        lines.extend(["", "## Selected nodes", "", ", ".join(str(value) for value in node_ids)])
    metrics = selection.get("subgraph_metrics") or {}
    if metrics:
        lines.extend(
            [
                "",
                "## Selected subgraph metrics",
                "",
                f"- Selected nodes: {metrics.get('selected_node_count', 0)} "
                f"of {metrics.get('whole_graph_node_count', 0)}",
                f"- Internal edges: {metrics.get('internal_edge_count', 0)}",
                f"- Boundary edges: {metrics.get('boundary_edge_count', 0)}",
                f"- Internal density: {metrics.get('density', 0)}",
                f"- Community analysis: {selection.get('community_detection_note', '')}",
                "",
                "### Structurally prominent selected nodes",
                "",
            ]
        )
        top_nodes = metrics.get("top_internal_nodes") or []
        lines.extend(
            f"- {item.get('label') or item.get('node_id')} ({item.get('node_id')}): internal degree {item.get('internal_degree', 0)}"
            for item in top_nodes
        )
        if not top_nodes:
            lines.append("- None available.")
        lines.extend(["", "### Boundary nodes", ""])
        bridge_nodes = metrics.get("bridge_nodes") or []
        lines.extend(
            f"- {item.get('label') or item.get('node_id')} ({item.get('node_id')}): {item.get('boundary_edges', 0)} boundary edge(s)"
            for item in bridge_nodes
        )
        if not bridge_nodes:
            lines.append("- None detected.")
        distributions = metrics.get("community_attribute_distributions") or {}
        if distributions:
            lines.extend(["", "### Existing grouping attributes", ""])
            for attribute, distribution in distributions.items():
                lines.append(
                    f"- {attribute}: "
                    + ", ".join(f"{value}={count}" for value, count in sorted(distribution.items()))
                )
    domain_profile = selection.get("domain_profile") or {}
    if domain_profile.get("status") == "ready":
        lines.extend(
            [
                "",
                "## Science-to-technology readback",
                "",
                "### Leading science topics",
                "",
            ]
        )
        for item in domain_profile.get("science_topics") or []:
            lines.append(
                f"- {item.get('label')}: "
                f"{float(item.get('share') or 0.0):.1%} of fractional edge weight"
            )
        lines.extend(["", "### Leading technology areas", ""])
        for item in domain_profile.get("technology_areas") or []:
            lines.append(
                f"- {item.get('label')}: "
                f"{float(item.get('share') or 0.0):.1%} of fractional edge weight"
            )
        lines.extend(["", "### Strongest topic-to-technology links", ""])
        for item in domain_profile.get("top_connections") or []:
            lines.append(
                f"- {item.get('science_topic')} -> {item.get('technology')}: "
                f"{float(item.get('share') or 0.0):.1%}"
            )
        lines.extend(["", f"Boundary: {domain_profile.get('boundary', '')}"])
    citation_profile = selection.get("citation_profile") or {}
    if citation_profile.get("status") == "ready":
        lines.extend(["", "## Multiplex citation readback", ""])
        relation_labels = {
            "paper_paper": "Paper -> paper",
            "patent_paper": "Patent -> paper",
            "patent_patent": "Patent -> patent",
        }
        for relation in (
            "paper_paper",
            "patent_paper",
            "patent_patent",
        ):
            item = (citation_profile.get("relations") or {}).get(relation) or {}
            lines.append(
                f"- {relation_labels[relation]}: "
                f"{item.get('edge_count', 0)} edge(s); "
                f"relation density={float(item.get('density') or 0.0):.6f}"
            )
            for link in item.get("top_links") or []:
                lines.append(
                    f"  - {link.get('source_label')} -> "
                    f"{link.get('target_label')} "
                    f"(weight={link.get('weight', 0)})"
                )
        lines.extend(["", f"Boundary: {citation_profile.get('boundary', '')}"])
    comparison = selection.get("selection_comparison") or {}
    if comparison:
        lines.extend(
            [
                "",
                "## Comparison with previous selection",
                "",
                f"- Added nodes: {', '.join(comparison.get('nodes_added_since_previous', [])) or 'None'}",
                f"- Removed nodes: {', '.join(comparison.get('nodes_removed_since_previous', [])) or 'None'}",
                f"- Overlap: {comparison.get('overlap_count', 0)} node(s)",
            ]
        )
    dataset_comparison = selection.get("dataset_comparison") or {}
    if dataset_comparison:
        reference_profile = dataset_comparison.get("reference") or {}
        current_profile = dataset_comparison.get("current") or {}
        lines.extend(
            [
                "",
                "## Dataset-level comparison",
                "",
                "| Dataset | Nodes | Edges | Density | Average degree |",
                "| --- | ---: | ---: | ---: | ---: |",
                f"| {reference_profile.get('label') or 'Reference'} | "
                f"{reference_profile.get('node_count', 0)} | "
                f"{reference_profile.get('edge_count', 0)} | "
                f"{reference_profile.get('density', 0)} | "
                f"{reference_profile.get('average_degree', 0)} |",
                f"| {current_profile.get('label') or 'Current'} | "
                f"{current_profile.get('node_count', 0)} | "
                f"{current_profile.get('edge_count', 0)} | "
                f"{current_profile.get('density', 0)} | "
                f"{current_profile.get('average_degree', 0)} |",
            ]
        )
    subset_comparison = selection.get("selected_subset_comparison") or {}
    if subset_comparison:
        lines.extend(["", "## Selected-subset comparison", ""])
        if subset_comparison.get("status") == "ready":
            lines.extend(
                [
                    "| Metric | Historical subset | Current subset | Difference |",
                    "| --- | ---: | ---: | ---: |",
                ]
            )
            for row in subset_comparison.get("metrics") or []:
                lines.append(
                    f"| {row.get('display', row.get('metric', ''))} | "
                    f"{row.get('reference_value', 0):.4f} | "
                    f"{row.get('current_value', 0):.4f} | "
                    f"{row.get('difference', 0):+.4f} |"
                )
            lines.extend(["", "### Subset-level findings", ""])
            for claim in subset_comparison.get("claims") or []:
                lines.append(
                    f"- {claim.get('claim', '')} "
                    f"[reference={claim.get('reference_profile_id', '')}; "
                    f"current={claim.get('current_profile_id', '')}]"
                )
        else:
            lines.append(
                f"- Status: {subset_comparison.get('status', 'insufficient')}"
            )
            lines.append(f"- {subset_comparison.get('boundary', '')}")
    analogue_matching = selection.get("structural_analogue_matching") or {}
    if analogue_matching:
        lines.extend(["", "## Structural analogue matching", ""])
        lines.append(f"- Status: {analogue_matching.get('status', 'not_requested')}")
        for candidate in analogue_matching.get("candidates") or []:
            metrics = candidate.get("metrics") or {}
            lines.append(
                f"- {candidate.get('label') or candidate.get('candidate_id')}: "
                f"similarity={float(candidate.get('similarity') or 0.0):.3f}; "
                f"nodes={metrics.get('selected_node_count', 0)}; "
                f"density={float(metrics.get('density') or 0.0):.4f}; "
                f"conductance={float(metrics.get('conductance') or 0.0):.4f}"
            )
        lines.append(f"- Boundary: {analogue_matching.get('boundary', '')}")
    scientific = selection.get("scientific_comparison") or {}
    if scientific:
        automatic = selection.get("automatic_comparison") or {}
        if automatic:
            method = automatic["method"]
            lines.extend([
                "", "## Automatic paired calculations", "",
                f"- Scope: {automatic['scope']}; node family: {automatic['node_family']}.",
                f"- Method: {method['projection']}; {method['weights']}.",
                f"- Community detection: {method['community']}, resolution={method['resolution']}, seed={method['seed']}.",
                f"- Backend: NetworkX {method['networkx_version']}; SciPy {method['scipy_version']}.",
                f"- Node-count ratio: {automatic['scale_ratio']:.3f}. Normalization does not fully remove size effects.",
                "", "### Comparability checks", "",
            ])
            for check in automatic["checks"]:
                lines.append(f"- {check['check']}: {check['status']} — {check['detail']}")
            lines.extend(["", "### Calculated metrics", "", "| Metric | Reference | Current | Difference |", "|---|---:|---:|---:|"])
            for claim in scientific["claims"]:
                lines.append(f"| {claim['metric']} | {claim['reference_value']:.6g} | {claim['current_value']:.6g} | {claim['difference']:+.6g} |")
            for role, result in automatic["results"].items():
                lines.extend(["", f"### {role.title()} calculation", "",
                              f"- Cache: {'reused' if result['cache_hit'] else 'computed'}.",
                              f"- Fingerprint: {result['fingerprint']}",
                              f"- Betweenness: {result['metrics']['betweenness_method']}."])
                for metric, failure in result["failures"].items():
                    lines.append(f"- Unavailable {metric}: {failure}")
                for key, value_key in (("top_pagerank_nodes", "pagerank"), ("top_betweenness_nodes", "betweenness")):
                    lines.extend(["", f"Top nodes by {value_key}:", ""])
                    for item in result["metrics"].get(key, [])[:5]:
                        label = str(item["label"]).replace("\n", " ")
                        lines.append(f"- {label}: {item[value_key]:.6g}")
        lines.extend(["", "## Grounded scientific comparison", ""])
        for claim in scientific.get("claims") or []:
            lines.append(
                f"- {claim.get('claim', '')} "
                f"[metric={claim.get('metric', '')}; evidence={claim.get('evidence_type', '')}]"
            )
        matches = scientific.get("analogous_communities") or []
        if matches:
            lines.extend(["", "### Analogous communities", ""])
            for match in matches:
                lines.append(
                    f"- Reference {match.get('reference_community')} -> "
                    f"current {match.get('current_community')}: "
                    f"similarity {match.get('similarity')}"
                )
        lines.extend(["", f"Boundary: {scientific.get('boundary', '')}"])
    domain_comparison = selection.get("domain_comparison") or {}
    if domain_comparison:
        lines.extend(["", "## Science-to-technology comparison", ""])
        if domain_comparison.get("status") == "ready":
            for claim in domain_comparison.get("claims") or []:
                lines.append(
                    f"- {claim.get('claim', '')} "
                    f"[metric={claim.get('metric', '')}; "
                    f"evidence={claim.get('evidence_type', '')}]"
                )
        else:
            lines.append(
                f"- Status: {domain_comparison.get('status', 'insufficient')}"
            )
        lines.extend(
            ["", f"Boundary: {domain_comparison.get('boundary', '')}"]
        )
    citation_comparison = selection.get("citation_comparison") or {}
    if citation_comparison:
        lines.extend(["", "## Multiplex citation comparison", ""])
        if citation_comparison.get("status") == "ready":
            for claim in citation_comparison.get("claims") or []:
                lines.append(
                    f"- {claim.get('claim', '')} "
                    f"[metric={claim.get('metric', '')}; "
                    f"evidence={claim.get('evidence_type', '')}]"
                )
        else:
            lines.append(
                f"- Status: {citation_comparison.get('status', 'insufficient')}"
            )
        lines.extend(
            ["", f"Boundary: {citation_comparison.get('boundary', '')}"]
        )
    comparison_rows = gephi_comparison_metric_rows(selection)
    if selection.get("cross_session") and comparison_rows:
        chart_name = f"{output_path.stem}-comparison-chart.svg"
        lines.extend(
            [
                "",
                "## Comparison visualization",
                "",
                f"![University network comparison]({chart_name})",
                "",
                "The chart plots only ratio metrics on a shared 0-1 scale.",
            ]
        )
    lines.extend(
        [
            "",
            "## Evidence boundary",
            "",
            f"This analysis used {len(observations)} observations, {len(selection.get('selected_event_ids') or [])} interaction events, "
            f"and {len(selection.get('selected_artifact_refs') or [])} artifacts. Unselected session evidence was excluded.",
            f"Capture boundary: {selection.get('capture_boundary', '')}",
            "",
        ]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    artifacts = write_gephi_comparison_artifacts(
        session,
        selection,
        output_path,
    )
    return {
        "ok": True,
        "output": str(output_path),
        "selection": selection,
        "text": "\n".join(lines),
        "artifacts": artifacts,
    }


def _gephi_reproduction_code(
    *,
    selection_filename: str,
    snapshot_filename: str,
) -> str:
    """Return dependency-free code that reproduces selected-subgraph metrics."""
    return f'''#!/usr/bin/env python3
"""Reproduce the deterministic metrics used by one grounded Gephi answer."""

from __future__ import annotations

import json
from pathlib import Path


BASE = Path.cwd()
SELECTION_PATH = BASE / {selection_filename!r}
SNAPSHOT_PATH = BASE / {snapshot_filename!r}


def indexed_records(value, prefix):
    if isinstance(value, dict):
        return {{str(key): record for key, record in value.items() if isinstance(record, dict)}}
    if isinstance(value, list):
        return {{
            str(record.get("id") or f"{{prefix}}-{{index}}"): record
            for index, record in enumerate(value)
            if isinstance(record, dict)
        }}
    return {{}}


def node_family(node_id, node):
    attributes = node.get("attributes") if isinstance(node.get("attributes"), dict) else {{}}
    node_type = str(attributes.get("node_type") or node.get("node_type") or "").casefold()
    if node_type in {{
        "paper", "science_topic", "science_field", "paper_topic",
        "paper_domain", "paper_field", "paper_subfield",
    }} or node_type.startswith("paper_"):
        return "paper"
    if node_type in {{
        "patent", "cpc_section", "cpc_class", "cpc_subclass",
        "cpc_group", "cpc_subgroup", "technology",
    }} or node_type.startswith("cpc_"):
        return "patent"
    prefix = str(node_id).split(":", 1)[0].casefold()
    if prefix in {{"paper", "science"}}:
        return "paper"
    if prefix in {{"patent", "technology", "cpc"}}:
        return "patent"
    return "unknown"


selection = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
snapshot = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
nodes = indexed_records(snapshot.get("nodes"), "node")
edges = indexed_records(snapshot.get("edges"), "edge")
scope = str((selection.get("node_type_filter") or {{}}).get("scope") or "mixed")
eligible = {{
    node_id
    for node_id, node in nodes.items()
    if scope == "mixed" or node_family(node_id, node) == scope
}}
selected = {{
    str(node_id)
    for node_id in selection.get("selected_node_ids", [])
    if str(node_id) in eligible
}}

internal_edges = []
boundary_edges = []
internal_pairs = set()
self_loops = 0
eligible_edge_count = 0
incident_degree = {{node_id: 0 for node_id in selected}}
weighted_connectivity = {{node_id: 0.0 for node_id in selected}}
directed_graph = False

for edge_id, edge in edges.items():
    source = str(edge.get("source") or "")
    target = str(edge.get("target") or "")
    if source not in eligible or target not in eligible:
        continue
    eligible_edge_count += 1
    directed = edge.get("directed") is True or str(edge.get("directed") or "").lower() in {{"true", "1", "yes"}}
    directed_graph = directed_graph or directed
    try:
        weight = float(edge.get("weight") or 1.0)
    except (TypeError, ValueError):
        weight = 1.0
    source_selected = source in selected
    target_selected = target in selected
    if source_selected and target_selected:
        internal_edges.append(edge_id)
        if source == target:
            self_loops += 1
        else:
            internal_pairs.add((source, target) if directed else tuple(sorted((source, target))))
    elif source_selected or target_selected:
        boundary_edges.append(edge_id)
    if source_selected:
        incident_degree[source] += 1
        weighted_connectivity[source] += weight
    if target_selected:
        incident_degree[target] += 1
        weighted_connectivity[target] += weight

node_count = len(selected)
possible_pairs = node_count * (node_count - 1)
if not directed_graph:
    possible_pairs /= 2
density = len(internal_pairs) / possible_pairs if possible_pairs else 0.0

result = {{
    "node_family_scope": scope,
    "selected_node_count": node_count,
    "whole_graph_node_count": len(eligible),
    "whole_graph_edge_count": eligible_edge_count,
    "internal_edge_count": len(internal_edges),
    "unique_internal_pair_count": len(internal_pairs),
    "self_loop_count": self_loops,
    "boundary_edge_count": len(boundary_edges),
    "density": round(density, 4),
    "density_mode": "directed" if directed_graph else "undirected",
    "selected_nodes": [
        {{
            "node_id": node_id,
            "label": nodes.get(node_id, {{}}).get("label", node_id),
            "degree_in_captured_graph": incident_degree[node_id],
            "weighted_connectivity": round(weighted_connectivity[node_id], 4),
            "attributes": nodes.get(node_id, {{}}).get("attributes", {{}}),
        }}
        for node_id in sorted(selected)
    ],
}}
print(json.dumps(result, indent=2, ensure_ascii=False))
'''


def write_grounded_gephi_answer_artifact(
    session: dict[str, Any],
    selection: dict[str, Any],
    answer: dict[str, Any],
    *,
    answer_id: str,
    evidence_packet_path: str | Path,
    output: str | Path | None = None,
) -> dict[str, Any]:
    """Write an auditable answer, calculation explanation, and reproduction code."""
    session_dir = Path(str(session.get("session_dir") or GEPHI_INTERACTIONS_DIR))
    output_path = (
        Path(output).expanduser()
        if output
        else session_dir / f"{answer_id}-analysis.md"
    )
    if not output_path.suffix:
        output_path = output_path.with_suffix(".md")
    selection_path = session_dir / f"{selection.get('selection_id', 'selection')}.json"
    snapshot_path = Path(
        str(session.get("workspace_snapshot_path") or session_dir / "workspace-snapshot.json")
    )
    try:
        selection_reference = str(selection_path.resolve().relative_to(output_path.parent.resolve()))
    except ValueError:
        selection_reference = str(selection_path.resolve())
    try:
        snapshot_reference = str(snapshot_path.resolve().relative_to(output_path.parent.resolve()))
    except ValueError:
        snapshot_reference = str(snapshot_path.resolve())
    code = _gephi_reproduction_code(
        selection_filename=selection_reference,
        snapshot_filename=snapshot_reference,
    )
    selected_ids = [str(value) for value in selection.get("selected_node_ids") or []]
    metrics = selection.get("subgraph_metrics") or {}
    has_calculations = bool(selected_ids and metrics)
    dataset = session.get("dataset") or {}
    target = str(session.get("target") or "").strip()
    dataset_label = str(
        dataset.get("label")
        or dataset.get("dataset_id")
        or (Path(target).stem if target else "Unknown Gephi dataset")
    )
    method_summary = (
        "Direct read-back plus deterministic selected-subgraph metrics"
        if has_calculations
        else "Direct read-back; no derived graph metric was required"
    )
    lines = [
        f"# Grounded Gephi Analysis: {answer.get('answer_id') or answer_id}",
        "",
        f"Generated: {now()}",
        f"Request: {selection.get('request', '')}",
        f"Dataset: {dataset_label}",
        f"Grounding selection: {selection.get('selection_id', '')}",
        f"Method: {method_summary}",
        "",
        "## Grounded Answer",
        "",
        str(answer.get("answer") or "No answer was generated.").strip(),
        "",
        "## How This Result Was Produced",
        "",
        "1. The Gephi bridge captured the current workspace and selection state.",
        "2. The grounding pipeline selected only observations relevant to the current request.",
        "3. Node identity, labels, types, and stored attributes were read directly from the captured graph state.",
    ]
    if has_calculations:
        lines.extend(
            [
                "4. Structural values were calculated deterministically from the selected node IDs and captured edges.",
                "5. The LLM received the bounded evidence package and expressed the result in natural language; it did not calculate or alter the graph metrics.",
                "",
                "### Calculation Definitions",
                "",
                "- **Degree in captured graph:** number of captured edges incident to the selected node.",
                "- **Weighted connectivity:** sum of the captured weights of those incident edges.",
                "- **Internal edges:** edges whose source and target are both selected.",
                "- **Boundary edges:** edges with exactly one selected endpoint.",
                "- **Density:** unique non-self internal node pairs divided by all possible selected-node pairs; the denominator follows the graph's directedness.",
                "",
                "### Reported Structural Values",
                "",
                f"- Selected nodes: {metrics.get('selected_node_count', len(selected_ids))}",
                f"- Internal edges: {metrics.get('internal_edge_count', 0)}",
                f"- Boundary edges: {metrics.get('boundary_edge_count', 0)}",
                f"- Density: {metrics.get('density', 0)} ({metrics.get('density_mode', 'unknown')})",
            ]
        )
    else:
        lines.extend(
            [
                "4. No derived graph metric was needed for this answer; the result is a semantic explanation of directly captured values.",
                "5. The LLM received the bounded evidence package and expressed those values in natural language.",
            ]
        )
    lines.extend(
        [
            "",
            "## Reproducible Code",
            "",
            "The following code uses only the Python standard library. Run it with the directory containing this Markdown file as the current working directory.",
            "",
            "```python",
            code.rstrip(),
            "```",
            "",
            "## Inputs and Provenance",
            "",
            f"- Workspace snapshot: `{snapshot_reference}`",
            f"- Grounding selection: `{selection_reference}`",
            f"- Evidence package: `{evidence_packet_path}`",
            f"- Selected node IDs: {', '.join(selected_ids) or 'None'}",
            f"- Node-type scope: {(selection.get('node_type_filter') or {}).get('scope', 'mixed')}",
            "",
            "## Evidence Boundary",
            "",
            "The reproduction script recalculates structural values from the captured workspace snapshot. It does not retrieve external graph data or infer missing attributes.",
        ]
    )
    limitations = answer.get("limitations") or []
    if limitations:
        lines.extend(["", "### Limitations", ""])
        lines.extend(f"- {item}" for item in limitations)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "ok": True,
        "output": str(output_path),
        "code_embedded": True,
        "method_summary": method_summary,
        "has_calculations": has_calculations,
    }


def build_readable_memory(session: dict[str, Any]) -> dict[str, Any]:
    summary = session.get("summary", {})
    dataset = session.get("dataset") or {}
    dataset_profile = dataset.get("profile") or {}
    history_context = session.get("history_context") or {}
    insight_context = history_context.get("insight_context") or {}
    bridge_events = session.get("bridge_events") or {}
    return {
        "created_at": session.get("created_at", now()),
        "summary": {
            "what_happened": f"Observed Gephi session for {session.get('target', '')}",
            "completion_reason": session.get("completion_reason", ""),
            "changes": summary.get("summary_lines", []),
        },
        "target": session.get("target", ""),
        "dataset": {
            "dataset_id": dataset.get("dataset_id"),
            "label": dataset.get("label"),
            "path": dataset.get("path"),
            "node_count": dataset.get("node_count")
            or dataset_profile.get("node_count"),
            "edge_count": dataset.get("edge_count")
            or dataset_profile.get("edge_count"),
        },
        "generated_artifact": session.get("generated_artifact"),
        "bridge_events": {
            "path": bridge_events.get("path"),
            "event_count": bridge_events.get("event_count", 0),
            "grouped_counts": bridge_events.get("grouped_counts") or {},
        },
        "semantic_observation_count": len(
            session.get("semantic_observations") or []
        ),
        "interaction_episode_count": len(
            session.get("interaction_episodes") or []
        ),
        "history_context": _bounded_gephi_value(
            {
                "configuration_context": history_context.get(
                    "configuration_context"
                )
                or {},
                "exploration_context": history_context.get(
                    "exploration_context"
                )
                or {},
                "graph_metrics": insight_context.get("graph_metrics") or {},
                "domain_profile": insight_context.get("domain_profile") or {},
                "citation_profile": insight_context.get("citation_profile") or {},
                "latest_selected_subset_profile": insight_context.get(
                    "latest_selected_subset_profile"
                )
                or {},
            }
        ),
        "transfer_plan": _bounded_gephi_value(
            session.get("transfer_plan") or {}
        ),
        "capture_validation": session.get("capture_validation", {}),
        "workspace_snapshot": {
            "path": session.get("workspace_snapshot_path", ""),
            "captured": bool(session.get("workspace_snapshot")),
            "node_count": (session.get("workspace_snapshot") or {}).get("node_count", 0),
            "edge_count": (session.get("workspace_snapshot") or {}).get("edge_count", 0),
        },
        "diff": session.get("diff", {}),
        "debug": {
            "details_path": str(GEPHI_DEBUG),
            "note": "Detailed before/after snapshots and event streams remain in the session directory; gephi-debug.json stores their paths and summaries.",
        },
    }


def summarize_gephi_session(
    diff: dict[str, Any],
    generated_artifact: dict[str, Any] | None,
    bridge_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    summary = summarize_gephi_diff(diff)
    lines = summary.get("summary_lines", [])
    if generated_artifact:
        generated_line = (
            f"Generated graph for Gephi: {Path(str(generated_artifact.get('output', 'graph'))).name} "
            f"({generated_artifact.get('node_count', 0)} nodes, {generated_artifact.get('edge_count', 0)} edges)"
        )
        if lines == ["No graph artifact or export changes were detected."]:
            lines = [generated_line, "No saved graph artifact or export changes were detected after Gephi opened."]
        else:
            lines = [generated_line, *lines]
    bridge_lines = (bridge_summary or {}).get("summary_lines") or []
    if bridge_lines:
        lines.extend(bridge_lines)
    elif bridge_summary is not None:
        lines.append("No Gephi bridge actions were recorded; install/enable the Gephi bridge to capture layout and appearance actions.")
    lines = normalized_summary_lines(lines)
    return {"event_count": len(lines), "summary_lines": lines}


def read_active_gephi_session(path: Path | None = None) -> dict[str, Any] | None:
    active = read_json_object(path or GEPHI_ACTIVE_SESSION)
    return active if active.get("session_id") else None


def _write_active_gephi_session(
    active: dict[str, Any],
    path: Path | None = None,
) -> None:
    active["updated_at"] = now()
    write_json(path or GEPHI_ACTIVE_SESSION, active)


def _clear_active_gephi_session(path: Path | None = None) -> None:
    target = path or GEPHI_ACTIVE_SESSION
    try:
        target.unlink()
    except FileNotFoundError:
        pass


def _queue_gephi_notification(payload: dict[str, Any]) -> None:
    current = read_json_object(GEPHI_NOTIFICATIONS)
    notifications = [
        item for item in current.get("notifications") or [] if isinstance(item, dict)
    ]
    notifications.append({"time": now(), **payload})
    write_json(GEPHI_NOTIFICATIONS, {"notifications": notifications[-20:]})


def consume_gephi_lifecycle_notifications() -> list[dict[str, Any]]:
    with _GEPHI_LIFECYCLE_LOCK:
        current = read_json_object(GEPHI_NOTIFICATIONS)
        notifications = [
            item
            for item in current.get("notifications") or []
            if isinstance(item, dict)
        ]
        if notifications:
            write_json(GEPHI_NOTIFICATIONS, {"notifications": []})
        return notifications


def gephi_lifecycle_notifications_pending() -> bool:
    with _GEPHI_LIFECYCLE_LOCK:
        current = read_json_object(GEPHI_NOTIFICATIONS)
        return any(
            isinstance(item, dict)
            for item in current.get("notifications") or []
        )


def _gephi_transfer_component(step: dict[str, Any]) -> dict[str, str]:
    operation = str(step.get("operation") or "transfer_step")
    labels = {
        "apply_configuration": "Configuration settings",
        "run_layout": "Layout execution",
        "apply_appearance_configuration": "Appearance",
        "compute_comparable_statistics": "Exploration metrics",
    }
    components = [str(value) for value in step.get("components") or [] if value]
    label = (
        labels.get(operation)
        or " / ".join(components)
        or operation.replace("_", " ").title()
    )
    status = str(step.get("status") or "unknown")
    user_status = {
        "verified": "verified",
        "completed": "verified",
        "completed_with_warnings": "completed with warnings",
        "completed_unverified": "not verified",
        "verification_failed": "not verified",
        "failed": "failed",
        "blocked": "blocked",
    }.get(status, status.replace("_", " "))
    return {
        "operation": operation,
        "label": label,
        "status": user_status,
        "detail": str((step.get("verification") or {}).get("detail") or ""),
    }


def _record_gephi_transfer_baseline(active: dict[str, Any]) -> None:
    if not active.get("prepared_transfer_plan"):
        return
    snapshot = read_json_object(
        Path(str(active.get("workspace_snapshot_path") or ""))
    )
    if not snapshot.get("nodes"):
        return
    baseline_path = (
        Path(str(active.get("session_dir") or ""))
        / "transfer-before-workspace.json"
    )
    write_json(baseline_path, snapshot)
    active["transfer_baseline_path"] = str(baseline_path)


def _gephi_transfer_command_verification(
    command: dict[str, Any],
    event: dict[str, Any],
    before_snapshot: dict[str, Any],
    after_snapshot: dict[str, Any],
) -> dict[str, Any]:
    if event.get("type") != "command_completed":
        return {
            "status": "failed",
            "detail": str(event.get("message") or "The bridge command failed."),
        }
    command_type = str(command.get("type") or "")
    payload = command.get("payload") or {}
    result = event.get("result") or {}
    warnings = [str(value) for value in result.get("warnings") or [] if value]

    if command_type == "run_layout":
        verification = _verify_gephi_layout_plan(
            payload.get("layout") or {},
            _gephi_position_signature(before_snapshot),
            after_snapshot,
        )
        detail = (
            f"{verification.get('moved_nodes', 0)}/"
            f"{verification.get('checked_nodes', 0)} node positions changed."
        )
        return {
            **verification,
            "status": (
                "verified"
                if verification.get("status") == "verified" and not warnings
                else "completed_with_warnings"
                if verification.get("status") == "verified"
                else "verification_failed"
            ),
            "detail": detail,
            "warnings": warnings,
        }

    if command_type == "apply_colors":
        graph = normalize_graph_payload(after_snapshot)
        node = _verify_gephi_color_descriptor(
            payload.get("node"), graph.get("nodes") or {}
        )
        edge = _verify_gephi_color_descriptor(
            payload.get("edge"), graph.get("edges") or {}
        )
        statuses = {node.get("status"), edge.get("status")} - {"not_requested"}
        verified = bool(statuses) and statuses <= {"verified"}
        return {
            "status": (
                "verified"
                if verified and not warnings
                else "completed_with_warnings"
                if verified
                else "verification_failed"
            ),
            "detail": (
                f"Verified {node.get('matched', 0)}/{node.get('checked', 0)} nodes "
                f"and {edge.get('matched', 0)}/{edge.get('checked', 0)} edges."
            ),
            "node": node,
            "edge": edge,
            "warnings": warnings,
        }

    if command_type == "run_statistics":
        metrics = result.get("metrics") or {}
        verified = isinstance(metrics, dict) and bool(metrics)
        return {
            "status": "verified" if verified else "verification_failed",
            "detail": (
                f"Computed {len(metrics)} statistic result(s)."
                if verified
                else "No statistic results were returned."
            ),
            "metrics": sorted(metrics) if isinstance(metrics, dict) else [],
        }

    if command_type == "apply_configuration":
        checks: list[bool] = []
        details: list[str] = []
        expected_layout = payload.get("layout")
        if isinstance(expected_layout, dict):
            expected_algorithm = _normalized_layout_identifier(
                expected_layout.get("algorithm")
            )
            actual_algorithm = _normalized_layout_identifier(
                after_snapshot.get("active_layout")
            )
            layout_ok = (
                bool(expected_algorithm)
                and expected_algorithm == actual_algorithm
            )
            actual_properties = {
                _normalized_layout_identifier(key): value
                for key, value in (
                    after_snapshot.get("layout_configuration") or {}
                ).items()
            }
            for key, expected in (expected_layout.get("properties") or {}).items():
                actual = actual_properties.get(_normalized_layout_identifier(key))
                if isinstance(expected, (int, float)) and not isinstance(
                    expected, bool
                ):
                    try:
                        matched = math.isclose(
                            float(actual),
                            float(expected),
                            rel_tol=1e-5,
                            abs_tol=1e-5,
                        )
                    except (TypeError, ValueError):
                        matched = False
                else:
                    matched = actual == expected
                layout_ok = layout_ok and matched
            checks.append(layout_ok)
            details.append(
                "layout settings match" if layout_ok else "layout settings differ"
            )
        expected_visualization = payload.get("visualization")
        if isinstance(expected_visualization, dict):
            actual_visualization = (
                after_snapshot.get("visualization_configuration") or {}
            )
            visualization_ok = all(
                key == "center_on_graph" or actual_visualization.get(key) == expected
                for key, expected in expected_visualization.items()
            )
            checks.append(visualization_ok)
            details.append(
                "display settings match"
                if visualization_ok
                else "display settings differ"
            )
        expected_filter = payload.get("filter")
        if isinstance(expected_filter, dict) and (
            expected_filter.get("filtering") or expected_filter.get("selecting")
        ):
            filter_ok = bool(after_snapshot.get("active_filter"))
            checks.append(filter_ok)
            details.append(
                "filter is active" if filter_ok else "filter is not active"
            )
        verified = bool(checks) and all(checks)
        return {
            "status": (
                "verified"
                if verified and not warnings
                else "completed_with_warnings"
                if verified
                else "verification_failed"
            ),
            "detail": (
                "; ".join(details)
                or "No resulting state was available to verify."
            ),
            "warnings": warnings,
        }

    return {
        "status": "completed_unverified",
        "detail": "The command completed, but no result verifier is defined.",
    }


def _queue_gephi_transfer_completion_if_ready(
    active: dict[str, Any],
    bridge_events: list[dict[str, Any]],
) -> bool:
    plan = active.get("prepared_transfer_plan")
    if not isinstance(plan, dict) or not plan:
        return False
    if active.get("transfer_completion_notification"):
        return False
    procedure_path = Path(str(active.get("procedure_state_path") or ""))
    procedure = read_json_object(procedure_path)
    commands = [
        command
        for command in procedure.get("commands") or []
        if isinstance(command, dict) and command.get("command_id")
    ]
    if not commands:
        return False
    terminal_events = {
        str(event.get("command_id") or ""): event
        for event in bridge_events
        if event.get("type") in {"command_completed", "command_failed"}
        and event.get("command_id")
    }
    if not all(str(command["command_id"]) in terminal_events for command in commands):
        return False
    after_snapshot = read_json_object(
        Path(str(active.get("workspace_snapshot_path") or ""))
    )
    latest_event_time = max(
        (
            _gephi_local_timestamp(event.get("time")) or 0.0
            for event in terminal_events.values()
        ),
        default=0.0,
    )
    snapshot_time = (
        _gephi_local_timestamp(after_snapshot.get("captured_at")) or 0.0
    )
    if latest_event_time and snapshot_time and snapshot_time < latest_event_time:
        return False
    before_snapshot = read_json_object(
        Path(str(active.get("transfer_baseline_path") or ""))
    )
    evaluated = evaluate_gephi_procedure_state(procedure, bridge_events)
    commands_by_step = {
        str(command.get("procedure_step_id") or ""): command
        for command in commands
    }
    for step in evaluated.get("steps") or []:
        if not isinstance(step, dict) or not step.get("automated"):
            continue
        step_id = str(step.get("step_id") or "")
        command = commands_by_step.get(step_id)
        if not command:
            continue
        event = terminal_events.get(str(command.get("command_id") or "")) or {}
        verification = _gephi_transfer_command_verification(
            command,
            event,
            before_snapshot,
            after_snapshot,
        )
        step["verification"] = verification
        step["status"] = str(
            verification.get("status") or "completed_unverified"
        )
    write_json(procedure_path, evaluated)
    automated_steps = [
        step
        for step in evaluated.get("steps") or []
        if isinstance(step, dict) and step.get("automated")
    ]
    components = [_gephi_transfer_component(step) for step in automated_steps]
    component_statuses = {item["status"] for item in components}
    if "failed" in component_statuses or "blocked" in component_statuses:
        status = "failed"
    elif component_statuses & {"completed with warnings", "not verified"}:
        status = "partial"
    else:
        status = "verified"
    reference = plan.get("reference_dataset") or {}
    target_metadata = gephi_case_metadata_for_path(str(active.get("target") or ""))
    completion = {
        "status": status,
        "reference_dataset": str(
            reference.get("label")
            or reference.get("dataset_id")
            or "prior session"
        ),
        "dataset": str(
            target_metadata.get("dataset_label")
            or Path(str(active.get("target") or "current dataset")).stem
        ),
        "components": components,
        "completed_at": now(),
    }
    active["transfer_completion_notification"] = completion
    active["procedure_state"] = evaluated
    _write_active_gephi_session(active)
    _queue_gephi_notification(
        {
            "type": "gephi_transfer_completed",
            "session_id": str(active.get("session_id") or ""),
            **completion,
        }
    )
    return True


def _append_gephi_bridge_command(path: Path, command: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(command, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _gephi_schema_attribute_names(workspace_snapshot: dict[str, Any]) -> set[str]:
    graph = normalize_graph_payload(workspace_snapshot)
    return {
        str(key)
        for node in (graph.get("nodes") or {}).values()
        for key in (node.get("attributes") or {})
    }


def _gephi_attribute_for_role(
    workspace_snapshot: dict[str, Any],
    role: str,
) -> str:
    aliases = {
        "community_partition": {
            "community",
            "cluster",
            "modularity_class",
            "modularity class",
            "modularityclass",
        },
        "pagerank": {"pagerank", "page_rank", "page rank"},
        "clustering": {
            "clustering",
            "clustering_coefficient",
            "clustering coefficient",
        },
    }
    expected = aliases.get(role, set())
    for attribute in _gephi_schema_attribute_names(workspace_snapshot):
        canonical = re.sub(r"[^a-z0-9]+", "_", attribute.casefold()).strip("_")
        if attribute.casefold() in expected or canonical in {
            re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")
            for value in expected
        }:
            return attribute
    return ""


def gephi_action_operation_catalog() -> list[dict[str, Any]]:
    return json.loads(json.dumps(GEPHI_ACTION_OPERATION_CATALOG))


def is_highest_degree_node_request(request: str) -> bool:
    normalized = " ".join(str(request or "").casefold().split())
    node_target = bool(re.search(r"\b(?:node|vertex)\b", normalized))
    degree_rank = bool(
        re.search(
            r"\b(?:highest|largest|maximum|max|greatest|top)\s*(?:-|\s)?degree\b",
            normalized,
        )
        or re.search(
            r"\b(?:node|vertex)\s+with\s+the\s+(?:highest|largest|maximum|greatest)\s+(?:total\s+)?degree\b",
            normalized,
        )
        or re.search(
            r"\bmost\s+(?:highly\s+)?connected\s+(?:node|vertex)\b",
            normalized,
        )
        or re.search(
            r"\b(?:node|vertex)\s+with\s+the\s+most\s+(?:links|edges|connections)\b",
            normalized,
        )
    )
    largest_with_degree = bool(
        node_target
        and re.search(r"\b(?:largest|biggest|top)\s+(?:node|vertex)\b", normalized)
        and re.search(r"\b(?:degree|connections?|edges?|links?)\b", normalized)
    )
    return bool(degree_rank or largest_with_degree)


def gephi_selection_requested(request: str) -> bool:
    """Recognize references to the user's existing node or area selection."""
    normalized = " ".join(str(request or "").casefold().split())
    return bool(
        re.search(
            r"\b(?:selected|selection|clicked|chosen|picked|focused|hovered|highlighted|"
            r"brushed|brushing|lassoed|lasso|subgraph)\b|"
            r"\b(?:this|that|current)\s+(?:node|vertex|cluster|community|area|region|"
            r"neighbou?rhood)\b|\bfocus on\b",
            normalized,
        )
        or any(marker in normalized for marker in (
            "框选", "圈选", "选择的", "选中的", "刚刚点", "刚点", "刚选择", "这个节点", "这个区域",
        ))
    )


def is_gephi_guidance_request(request: str) -> bool:
    """Keep explicit requests for instructions out of live mutation routes."""
    normalized = " ".join(str(request or "").casefold().split())
    return bool(re.search(
        r"^(?:please\s+)?(?:how\s+(?:(?:do|can|should|would)\s+(?:i|we)\b|to\b)|"
        r"(?:(?:can|could|would)\s+you\s+)?(?:explain|tell me|show me)\s+how\b|"
        r"(?:give me\s+)?(?:instructions|a tutorial)\s+(?:for|on|to)\b)",
        normalized,
    ))


def is_gephi_selection_inspection_request(request: str) -> bool:
    """Identify questions about captured selection facts, not new graph edits."""
    normalized = " ".join(str(request or "").casefold().split())
    if not gephi_selection_requested(normalized) or is_gephi_guidance_request(normalized):
        return False
    edit_verb = (
        r"(?:(?:re)?colou?r(?:ing)?|paint(?:ing)?|shad(?:e|ing)|apply|run|compute|calculate|"
        r"resize|size|hide|filter|export|compare|contrast|change|set|undo|restore|revert|"
        r"use|using|make|making|encode|encoding|map|mapping)"
    )
    if re.search(
        rf"^(?:please\s+)?(?:(?:can|could|would)\s+you\s+)?(?:please\s+)?{edit_verb}\b",
        normalized,
    ):
        return False
    # A combined request can still ask for an edit after inspecting the selection.
    if re.search(
        rf"\b(?:and|then)\s+(?:please\s+)?{edit_verb}\b", normalized,
    ):
        return False
    return bool(
        re.search(
            r"^(?:please\s+)?(?:(?:can|could|would)\s+you\s+)?"
            r"(?:what|why|who|which|how many|how much|tell me|describe|describing|"
            r"explain|explaining|summari[sz]e|summari[sz]ing|analy[sz]e|analy[sz]ing|inspect|inspecting)\b",
            normalized,
        )
        or re.search(r"\b(?:info(?:rmation)?|details|attributes|properties)\b", normalized)
    )


def build_gephi_action_plan(
    request: str,
    workspace_snapshot: dict[str, Any] | None = None,
    *,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Build a validated, ordered plan for an active Gephi request."""
    snapshot = workspace_snapshot if isinstance(workspace_snapshot, dict) else {}
    normalized = " ".join(str(request or "").casefold().split())
    cross_session = bool(
        re.search(
            r"\b(?:compare|comparison|contrast|versus|vs\.?|differ|differs|difference|different|same way)\b",
            normalized,
        )
        and (
            re.search(
                r"\b(?:university|universities|harvard|stanford|datasets?|networks?|graphs?)\b",
                normalized,
            )
            or "current" in normalized
            and "previous" in normalized
        )
    )
    target_scope = (
        "cross_session"
        if cross_session
        else "current_selection"
        if gephi_selection_requested(request)
        else "whole_graph"
    )
    if is_gephi_guidance_request(request) or is_gephi_selection_inspection_request(request):
        operations = ["summarize_selection"] if is_gephi_selection_inspection_request(request) else []
        return {
            "plan_id": f"GAPN-{uuid4().hex[:12]}",
            "schema_version": "gephi-action-plan/v1", "created_at": now(),
            "request": request, "target_scope": target_scope, "goal_summary": request,
            "steps": [{"operation_id": operation} for operation in operations],
            "operation_ids": operations, "source": "deterministic", "confidence": 0.96,
            "rationale": "Read captured selection facts or explain instructions without changing the graph.",
            "valid": True, "errors": [],
        }
    color_requested = is_gephi_appearance_edit_request(request)
    layout_requested = is_gephi_layout_edit_request(request)
    node_size_requested = bool(
        re.search(
            r"\b(?:size|scale|resize|rank)\s+(?:all\s+)?(?:the\s+)?(?:nodes?|vertices)\s+(?:by|according to|using)\b",
            normalized,
        )
        or re.search(
            r"\b(?:node|vertex)\s+sizes?\s+(?:by|according to|using|represent|to represent)\b",
            normalized,
        )
        or re.search(
            r"\b(?:map|encode)\b.*\b(?:as|to|using)\b.*\b(?:node|vertex)\s+sizes?\b",
            normalized,
        )
        or re.search(
            r"\b(?:make|vary|set)\b.*\b(?:node|vertex)\s+sizes?\b.*\b(?:proportional|based on|according to)\b",
            normalized,
        )
        or re.search(
            r"\b(?:node|vertex)\s+sizes?\b.*\b(?:proportional to|based on|vary with|encode)\b",
            normalized,
        )
        or any(
            marker in normalized
            for marker in {"节点大小按", "按节点", "节点尺寸按", "用节点大小表示"}
        )
    )
    highest_degree_node_requested = is_highest_degree_node_request(request)
    visualization_requested = bool(
        re.search(
            r"\b(?:show|hide|display|remove|enable|disable)\b.*\b(?:labels?|edges?)\b",
            normalized,
        )
        or re.search(
            r"\b(?:increase|decrease|enlarge|shrink|thicken|thin)\b.*\b(?:labels?|edges?|nodes?)\b",
            normalized,
        )
        or re.search(
            r"\b(?:labels?|edges?|nodes?)\b.*\b(?:larger|smaller|bigger|thicker|thinner|visible|hidden|overlap)\b",
            normalized,
        )
        or re.search(r"\b(?:avoid|prevent)\b.*\boverlapping?\b.*\blabels?\b", normalized)
        or any(
            marker in normalized
            for marker in {
                "显示标签",
                "隐藏标签",
                "标签变大",
                "标签变小",
                "避免标签重叠",
                "显示边",
                "隐藏边",
                "边变粗",
                "边变细",
                "节点变大",
                "节点变小",
                "居中显示",
            }
        )
    )
    filter_predicate_requested = bool(
        re.search(
            r"\b(?:only|above|below|greater than|less than|at least|at most|where|whose|with)\b",
            normalized,
        )
        or re.search(r"\b(?:weight|degree|type|category|attribute)\b", normalized)
    )
    filter_requested = bool(
        re.search(
            r"\b(?:filter|keep only|show only|hide all|exclude)\b.*\b(?:nodes?|edges?|graph|network)\b",
            normalized,
        )
        or any(marker in normalized for marker in {"过滤节点", "筛选节点", "只保留", "排除节点"})
    ) and (not visualization_requested or filter_predicate_requested)
    export_requested = bool(
        re.search(
            r"\b(?:export|save|write)\b.*\b(?:graph|network|gexf|graphml|png|pdf|csv)\b",
            normalized,
        )
        or any(marker in normalized for marker in {"导出图", "导出网络", "保存图文件"})
    )
    modularity_requested = bool(
        re.search(
            r"\b(?:modularity|communit(?:y|ies)|community\s+(?:class|partition|structure|assignment)|community detection|detect communities|find communities)\b",
            normalized,
        )
        or any(
            marker in normalized
            for marker in {
                "模块度",
                "社区",
                "社群",
                "社区发现",
                "社区划分",
                "社群划分",
                "社区结构",
            }
        )
    )
    pagerank_requested = bool(re.search(r"\bpage[\s-]*rank\b", normalized))
    clustering_requested = bool(
        re.search(
            r"\b(?:clustering coefficients?|average clustering|local clustering|triangle-based clustering|triangle clustering)\b",
            normalized,
        )
        or "聚类系数" in normalized
    )
    distance_requested = bool(
        re.search(r"\b(?:graph|network)\s+(?:distances?|diameter)\b", normalized)
        or re.search(
            r"\b(?:average path length|shortest-path(?: distance)? analysis|path lengths?|network distances?|graph distances?)\b",
            normalized,
        )
        or re.search(r"\bdistances?\b.*\b(?:graph|network)\b", normalized)
        or bool(
            re.search(r"\bdiameter\b", normalized)
            and re.search(r"\b(?:compute|calculate|measure|find|run)\b", normalized)
        )
        or any(marker in normalized for marker in {"网络直径", "平均路径长度"})
    )
    whole_graph_analysis_requested = bool(
        re.search(
            r"\b(?:summarize|summarise|describe|explain)\b.*\b(?:whole|overall|current|entire)?\s*(?:graph|network|structure)\b",
            normalized,
        )
        or re.search(
            r"\b(?:overview|main patterns?|global structure)\b.*\b(?:graph|network)\b",
            normalized,
        )
        or re.search(
            r"\bwhat (?:are|is)\b.*\b(?:main patterns?|overall structure)\b.*\b(?:graph|network)\b",
            normalized,
        )
    )
    community_attribute = _gephi_attribute_for_role(snapshot, "community_partition")
    pagerank_attribute = _gephi_attribute_for_role(snapshot, "pagerank")
    steps: list[dict[str, Any]] = []

    def add(operation_id: str, **details: Any) -> None:
        if any(item.get("operation_id") == operation_id for item in steps):
            return
        steps.append({"operation_id": operation_id, **details})

    if layout_requested:
        add("run_layout")
    if highest_degree_node_requested:
        add("select_highest_degree_node", metric="total_degree")
    if modularity_requested and target_scope != "current_selection" and not community_attribute:
        add("run_modularity", metric="modularity", produces="community_partition")
    if pagerank_requested and not pagerank_attribute:
        add("run_pagerank", metric="pagerank", produces="pagerank")
    if clustering_requested:
        add("run_clustering", metric="clustering")
    if distance_requested:
        add("run_graph_distance", metric="graph_distance")
    if color_requested and not (
        node_size_requested
        and not re.search(r"\b(?:colou?r(?:ing)?|hue|palette|fill|shad(?:e|ing)|paint(?:ing)?)\b", normalized)
    ):
        add(
            "apply_node_partition_color"
            if modularity_requested
            else "apply_appearance",
            requires="community_partition" if modularity_requested else "graph_schema",
        )
    if node_size_requested:
        add("apply_node_size", requires="numeric_node_attribute")
    if visualization_requested:
        add("apply_visualization", requires="visualization_configuration")
    if filter_requested:
        add("apply_new_filter", requires="filter_predicate_compiler")
    if export_requested:
        add("export_graph", requires="bridge_exporter")
    if cross_session:
        add("compare_datasets")
    elif target_scope == "current_selection" and not (
        layout_requested or color_requested or node_size_requested or visualization_requested
    ):
        add("summarize_selection")
    elif any(
        (
            modularity_requested,
            pagerank_requested,
            clustering_requested,
            distance_requested,
        )
    ) and not (
        layout_requested or color_requested or node_size_requested or visualization_requested
    ):
        add("summarize_graph")
    elif whole_graph_analysis_requested:
        add("summarize_graph")

    deterministic_confidence = 0.96 if steps else 0.55
    llm_result: dict[str, Any] = {}
    llm_source = "not_needed"
    ambiguous_action = bool(
        re.search(
            r"\b(?:apply|run|execute|compute|calculate|measure|detect|find|rank|(?:re)?colou?r(?:ing)?|paint(?:ing)?|shad(?:e|ing)|encode|map|represent|show|hide|size|resize|arrange|rearrange|organize|organise|spatialize|spatialise|describe|summarize|summarise|compare|contrast|restore|revert|undo)\b",
            normalized,
        )
        or any(marker in normalized for marker in {"运行", "计算", "上色", "着色", "编码", "描述", "总结"})
    )
    if use_llm and ambiguous_action and deterministic_confidence < 0.8:
        candidate, llm_source = plan_gephi_actions_with_llm(
            request,
            gephi_action_operation_catalog(),
            {
                "node_attributes": sorted(_gephi_schema_attribute_names(snapshot)),
                "community_attribute": community_attribute,
                "pagerank_attribute": pagerank_attribute,
            },
        )
        if isinstance(candidate, dict) and float(candidate.get("confidence") or 0.0) >= 0.78:
            llm_result = candidate
            target_scope = str(candidate.get("target_scope") or target_scope)
            catalog_by_id = {
                str(item["operation_id"]): item
                for item in GEPHI_ACTION_OPERATION_CATALOG
                if item.get("executable")
            }
            for operation_id in candidate.get("selected_operation_ids") or []:
                if operation_id in catalog_by_id:
                    add(operation_id)

    operation_ids = [str(item.get("operation_id") or "") for item in steps]
    if "apply_node_partition_color" in operation_ids and not community_attribute and "run_modularity" not in operation_ids:
        steps.insert(
            operation_ids.index("apply_node_partition_color"),
            {
                "operation_id": "run_modularity",
                "metric": "modularity",
                "produces": "community_partition",
            },
        )
    if "summarize_selection" in operation_ids and target_scope != "current_selection":
        target_scope = "current_selection"
    step_priority = {
        "run_modularity": 10,
        "run_pagerank": 10,
        "run_clustering": 10,
        "run_graph_distance": 10,
        "run_layout": 20,
        "select_highest_degree_node": 20,
        "apply_node_partition_color": 30,
        "apply_appearance": 30,
        "apply_node_size": 30,
        "apply_visualization": 30,
        "apply_new_filter": 30,
        "export_graph": 40,
        "summarize_selection": 40,
        "summarize_graph": 40,
        "compare_datasets": 40,
    }
    steps.sort(key=lambda item: step_priority.get(str(item.get("operation_id") or ""), 99))
    catalog_by_id = {
        str(item["operation_id"]): item
        for item in GEPHI_ACTION_OPERATION_CATALOG
    }
    errors = []
    for step in steps:
        operation_id = str(step.get("operation_id") or "")
        descriptor = catalog_by_id.get(operation_id)
        if descriptor and descriptor.get("executable"):
            continue
        if descriptor:
            errors.append(
                f"{operation_id} is not executable in the current bridge: "
                f"{descriptor.get('effect', 'the required executor is unavailable')}"
            )
        else:
            errors.append(f"Unsupported Gephi operation: {operation_id}")
    return {
        "plan_id": f"GAPN-{uuid4().hex[:12]}",
        "schema_version": "gephi-action-plan/v1",
        "created_at": now(),
        "request": request,
        "target_scope": target_scope,
        "goal_summary": str(llm_result.get("goal_summary") or request),
        "steps": steps,
        "operation_ids": [str(item.get("operation_id") or "") for item in steps],
        "source": llm_source if llm_result else "deterministic",
        "confidence": max(
            deterministic_confidence,
            float(llm_result.get("confidence") or 0.0),
        ),
        "rationale": str(llm_result.get("rationale") or "Validated against the active Gephi operation catalog."),
        "valid": not errors,
        "errors": errors,
    }


def is_gephi_action_plan_request(request: str) -> bool:
    plan = build_gephi_action_plan(request, {}, use_llm=False)
    return bool(plan.get("steps"))


def highest_degree_node_from_snapshot(
    workspace_snapshot: dict[str, Any],
) -> dict[str, Any]:
    """Return the deterministic highest-total-degree node from a bridge snapshot."""
    graph = normalize_graph_payload(workspace_snapshot)
    nodes = graph.get("nodes") or {}
    if not nodes:
        return {}
    incident_counts: Counter[str] = Counter()
    for edge in (graph.get("edges") or {}).values():
        if not isinstance(edge, dict):
            continue
        source = str(edge.get("source") or "")
        target = str(edge.get("target") or "")
        if source:
            incident_counts[source] += 1
        if target:
            incident_counts[target] += 1
    ranked: list[tuple[int, str, dict[str, Any]]] = []
    for raw_node_id, raw_node in nodes.items():
        node_id = str(raw_node_id)
        node = raw_node if isinstance(raw_node, dict) else {}
        try:
            degree = int(node.get("degree"))
        except (TypeError, ValueError):
            degree = int(incident_counts.get(node_id, 0))
        ranked.append((degree, node_id, node))
    degree, node_id, node = min(
        ranked,
        key=lambda item: (-item[0], item[1]),
    )
    return {
        "node_id": node_id,
        "label": str(node.get("label") or node_id),
        "total_degree": degree,
        "size": node.get("size"),
        "attributes": node.get("attributes")
        if isinstance(node.get("attributes"), dict)
        else {},
        "ranking_scope": "whole_graph",
        "tie_breaker": "node_id ascending",
    }


def execute_live_gephi_highest_degree_selection(
    request: str,
    *,
    timeout_seconds: float = GEPHI_LIVE_SNAPSHOT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    reconciliation = reconcile_active_gephi_session()
    if not reconciliation.get("active") and not read_active_gephi_session():
        return {"ok": False, "error": "No active Gephi live observation."}
    readiness = ensure_active_gephi_workspace_ready(timeout_seconds=1.0)
    if not readiness.get("ok"):
        return {
            "ok": False,
            "error": readiness.get("error") or "The Gephi graph import is not ready.",
        }
    before_checkpoint = capture_live_gephi_checkpoint(
        timeout_seconds=timeout_seconds
    )
    if not before_checkpoint.get("ok") or not before_checkpoint.get("live"):
        return {
            "ok": False,
            "error": before_checkpoint.get("error")
            or "A live Gephi checkpoint is unavailable.",
        }
    before_session = before_checkpoint.get("session") or {}
    node = highest_degree_node_from_snapshot(
        before_session.get("workspace_snapshot") or {}
    )
    if not node:
        return {"ok": False, "error": "The current graph has no nodes."}
    active = read_active_gephi_session()
    if not active:
        return {
            "ok": False,
            "error": "The Gephi session ended before the node could be selected.",
        }
    command_id = f"GCMD-{uuid4().hex[:12]}"
    _append_gephi_bridge_command(
        Path(str(active["command_path"])),
        {
            "command_id": command_id,
            "type": "select_nodes",
            "payload": {"node_ids": [node["node_id"]]},
        },
    )
    acknowledgment = _wait_for_gephi_command(active, command_id, timeout_seconds)
    command_result = (acknowledgment or {}).get("result") or {}
    selected_ids = {
        str(value) for value in command_result.get("selected_node_ids") or []
    }
    if (
        not acknowledgment
        or acknowledgment.get("type") != "command_completed"
        or node["node_id"] not in selected_ids
    ):
        return {
            "ok": False,
            "error": str(
                (acknowledgment or {}).get("message")
                or "Gephi did not verify the requested node selection."
            ),
            "acknowledgment": acknowledgment,
        }
    after_checkpoint = capture_live_gephi_checkpoint(
        timeout_seconds=timeout_seconds
    )
    after_session = (
        after_checkpoint.get("session")
        if after_checkpoint.get("ok") and after_checkpoint.get("live")
        else before_session
    ) or before_session
    record = {
        "selection_id": f"GNS-{uuid4().hex[:12]}",
        "created_at": now(),
        "request": request,
        "method": "maximum captured total degree; ties resolved by node ID",
        "node": node,
        "command_id": command_id,
        "command_result": command_result,
        "before_checkpoint_id": before_checkpoint.get("checkpoint_id"),
        "after_checkpoint_id": after_checkpoint.get("checkpoint_id"),
        "verification": {"status": "verified", "selected_node_ids": sorted(selected_ids)},
    }
    after_session.setdefault("deterministic_node_selections", []).append(record)
    after_session["deterministic_node_selections"] = after_session[
        "deterministic_node_selections"
    ][-20:]
    persist_gephi_session_state(after_session)
    session_dir = Path(
        str(after_session.get("session_dir") or GEPHI_SESSION.parent)
    )
    write_json(session_dir / f"{record['selection_id']}.json", record)
    return {
        "ok": True,
        "record": record,
        "session": after_session,
    }


def execute_live_gephi_statistics(
    metrics: list[str],
    *,
    request: str = "",
    timeout_seconds: float = GEPHI_LIVE_SNAPSHOT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    allowed = {"modularity", "pagerank", "clustering", "graph_distance"}
    requested = list(dict.fromkeys(str(value) for value in metrics if str(value) in allowed))
    if not requested:
        return {"ok": False, "error": "No supported Gephi statistic was requested."}
    reconciliation = reconcile_active_gephi_session()
    if not reconciliation.get("active") and not read_active_gephi_session():
        return {"ok": False, "error": "No active Gephi live observation."}
    readiness = ensure_active_gephi_workspace_ready(timeout_seconds=1.0)
    if not readiness.get("ok"):
        return {
            "ok": False,
            "error": readiness.get("error") or "The Gephi graph import is not ready.",
            "readiness": readiness.get("readiness") or {},
        }
    before_checkpoint = capture_live_gephi_checkpoint(timeout_seconds=timeout_seconds)
    if not before_checkpoint.get("ok") or not before_checkpoint.get("live"):
        return {"ok": False, "error": before_checkpoint.get("error") or "A live Gephi checkpoint is unavailable."}
    active = read_active_gephi_session()
    if not active:
        return {"ok": False, "error": "The Gephi session ended before statistics could run."}
    command_id = f"GCMD-{uuid4().hex[:12]}"
    _append_gephi_bridge_command(
        Path(str(active["command_path"])),
        {
            "command_id": command_id,
            "type": "run_statistics",
            "payload": {"metrics": requested},
        },
    )
    acknowledgment = _wait_for_gephi_command(active, command_id, timeout_seconds)
    if not acknowledgment or acknowledgment.get("type") != "command_completed":
        return {
            "ok": False,
            "error": str((acknowledgment or {}).get("message") or "Gephi did not acknowledge the statistics operation."),
            "acknowledgment": acknowledgment,
        }
    after_checkpoint: dict[str, Any] = {}
    after_session: dict[str, Any] = {}
    generated_attributes: dict[str, str] = {}
    for attempt in range(3):
        after_checkpoint = capture_live_gephi_checkpoint(timeout_seconds=timeout_seconds)
        if not after_checkpoint.get("ok") or not after_checkpoint.get("live"):
            return {"ok": False, "error": after_checkpoint.get("error") or "Post-statistics checkpoint failed."}
        after_session = after_checkpoint.get("session") or before_checkpoint.get("session") or {}
        snapshot = after_session.get("workspace_snapshot") or {}
        generated_attributes = {
            "community_partition": _gephi_attribute_for_role(snapshot, "community_partition"),
            "pagerank": _gephi_attribute_for_role(snapshot, "pagerank"),
            "clustering": _gephi_attribute_for_role(snapshot, "clustering"),
        }
        expected_ready = (
            ("modularity" not in requested or bool(generated_attributes["community_partition"]))
            and ("pagerank" not in requested or bool(generated_attributes["pagerank"]))
        )
        if expected_ready:
            break
        if attempt < 2:
            time.sleep(0.25)
    command_result = acknowledgment.get("result") or {}
    result_metrics = command_result.get("metrics") or {}
    missing_outputs = []
    if "modularity" in requested and not generated_attributes["community_partition"]:
        missing_outputs.append("community_partition")
    if "pagerank" in requested and not generated_attributes["pagerank"]:
        missing_outputs.append("pagerank")
    record = {
        "statistics_id": f"GST-{uuid4().hex[:12]}",
        "created_at": now(),
        "request": request,
        "metrics_requested": requested,
        "command_id": command_id,
        "command_result": command_result,
        "generated_attributes": generated_attributes,
        "before_checkpoint_id": before_checkpoint.get("checkpoint_id"),
        "after_checkpoint_id": after_checkpoint.get("checkpoint_id"),
        "verification": {
            "status": "verified" if not missing_outputs else "partial",
            "missing_outputs": missing_outputs,
            "result_metrics": result_metrics,
        },
    }
    after_session.setdefault("statistics_runs", []).append(record)
    after_session["statistics_runs"] = after_session["statistics_runs"][-20:]
    persist_gephi_session_state(after_session)
    session_dir = Path(str(after_session.get("session_dir") or GEPHI_SESSION.parent))
    write_json(session_dir / f"{record['statistics_id']}.json", record)
    return {
        "ok": not missing_outputs,
        "error": "" if not missing_outputs else "Gephi completed the statistic, but the generated attribute was not visible in the verified checkpoint: " + ", ".join(missing_outputs),
        "record": record,
        "session": after_session,
    }


def _numeric_node_attribute_for_request(
    request: str,
    workspace_snapshot: dict[str, Any],
) -> str:
    schema = gephi_appearance_schema_summary(workspace_snapshot)
    numeric = [
        item
        for item in schema.get("node_attributes") or []
        if item.get("kind") == "numeric" and float(item.get("coverage") or 0.0) > 0.0
    ]
    requested = _requested_appearance_attribute(request, numeric)
    if requested:
        return requested
    normalized = " ".join(str(request or "").casefold().split())
    aliases = [
        ("pagerank", ("pagerank", "page rank")),
        ("clustering", ("clustering coefficient", "average clustering", "local clustering")),
        ("citation", ("citation", "citations", "引用")),
        ("paper_count", ("paper count", "papers", "论文数量")),
        ("patent_count", ("patent count", "patents", "专利数量")),
        ("raw_link_count", ("raw citation pairs", "citation pairs", "link count")),
        ("degree", ("degree", "connectivity", "连接数", "度数")),
    ]
    for role, markers in aliases:
        if not any(marker in normalized for marker in markers):
            continue
        if role == "degree":
            return "__degree__"
        candidates = [
            str(item.get("attribute") or "")
            for item in numeric
            if role in re.sub(
                r"[^a-z0-9]+",
                "_",
                str(item.get("attribute") or "").casefold(),
            ).strip("_")
        ]
        if candidates:
            return candidates[0]
        if role == "citation":
            citation_candidates = [
                str(item.get("attribute") or "")
                for item in numeric
                if "citation" in str(item.get("attribute") or "").casefold()
                or "link" in str(item.get("attribute") or "").casefold()
            ]
            if citation_candidates:
                return citation_candidates[0]
    return ""


def _requested_node_size_range(request: str) -> tuple[float, float]:
    normalized = " ".join(str(request or "").casefold().split())
    range_match = re.search(
        r"(?:between|from)\s+(\d+(?:\.\d+)?)\s+(?:and|to|-)\s+(\d+(?:\.\d+)?)",
        normalized,
    )
    if range_match:
        minimum, maximum = (float(range_match.group(1)), float(range_match.group(2)))
        if 0.1 <= minimum < maximum <= 500.0:
            return minimum, maximum
    minimum_match = re.search(r"(?:minimum|min(?:imum)? size)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)", normalized)
    maximum_match = re.search(r"(?:maximum|max(?:imum)? size)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)", normalized)
    minimum = float(minimum_match.group(1)) if minimum_match else 12.0
    maximum = float(maximum_match.group(1)) if maximum_match else 72.0
    if not (0.1 <= minimum < maximum <= 500.0):
        return 12.0, 72.0
    return minimum, maximum


def execute_live_gephi_node_size_edit(
    request: str,
    *,
    timeout_seconds: float = GEPHI_LIVE_SNAPSHOT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    reconciliation = reconcile_active_gephi_session()
    if not reconciliation.get("active") and not read_active_gephi_session():
        return {"ok": False, "error": "No active Gephi live observation."}
    readiness = ensure_active_gephi_workspace_ready(timeout_seconds=1.0)
    if not readiness.get("ok"):
        return {"ok": False, "error": readiness.get("error") or "The Gephi graph import is not ready."}
    before_checkpoint = capture_live_gephi_checkpoint(timeout_seconds=timeout_seconds)
    if not before_checkpoint.get("ok") or not before_checkpoint.get("live"):
        return {"ok": False, "error": before_checkpoint.get("error") or "A live Gephi checkpoint is unavailable."}
    session = before_checkpoint.get("session") or {}
    snapshot = session.get("workspace_snapshot") or {}
    graph = normalize_graph_payload(snapshot)
    attribute = _numeric_node_attribute_for_request(request, snapshot)
    if not attribute:
        return {
            "ok": False,
            "error": "No requested numeric node attribute is available. Specify an existing numeric attribute such as citation count, paper count, degree, or PageRank.",
        }
    degree_counts: Counter[str] = Counter()
    if attribute == "__degree__":
        for edge in (graph.get("edges") or {}).values():
            source = str(edge.get("source") or "")
            target = str(edge.get("target") or "")
            if source:
                degree_counts[source] += 1
            if target:
                degree_counts[target] += 1
    node_values: dict[str, float] = {}
    for node_id, node in (graph.get("nodes") or {}).items():
        raw_value = (
            node.get("degree", degree_counts.get(str(node_id), 0))
            if attribute == "__degree__"
            else (node.get("attributes") or {}).get(attribute)
        )
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            node_values[str(node_id)] = max(0.0, value)
    if not node_values:
        return {"ok": False, "error": f"The node attribute {attribute} has no usable numeric values."}
    minimum_size, maximum_size = _requested_node_size_range(request)
    transformed = {node_id: math.sqrt(value) for node_id, value in node_values.items()}
    low, high = min(transformed.values()), max(transformed.values())
    expected_sizes = {
        node_id: (
            (minimum_size + maximum_size) / 2.0
            if high <= low
            else minimum_size + ((value - low) / (high - low)) * (maximum_size - minimum_size)
        )
        for node_id, value in transformed.items()
    }
    active = read_active_gephi_session()
    if not active:
        return {"ok": False, "error": "The Gephi session ended before node sizing could be applied."}
    command_id = f"GCMD-{uuid4().hex[:12]}"
    _append_gephi_bridge_command(
        Path(str(active["command_path"])),
        {
            "command_id": command_id,
            "type": "apply_visualization_preset",
            "payload": {
                "nodes": {
                    node_id: {"size": round(size, 4)}
                    for node_id, size in expected_sizes.items()
                }
            },
        },
    )
    acknowledgment = _wait_for_gephi_command(active, command_id, timeout_seconds)
    if not acknowledgment or acknowledgment.get("type") != "command_completed":
        return {"ok": False, "error": str((acknowledgment or {}).get("message") or "Gephi did not acknowledge the node-size edit.")}
    after_checkpoint = capture_live_gephi_checkpoint(timeout_seconds=timeout_seconds)
    if not after_checkpoint.get("ok") or not after_checkpoint.get("live"):
        return {"ok": False, "error": after_checkpoint.get("error") or "Post-sizing verification checkpoint failed."}
    after_session = after_checkpoint.get("session") or session
    after_nodes = normalize_graph_payload(after_session.get("workspace_snapshot") or {}).get("nodes") or {}
    checked = 0
    matched = 0
    for node_id, expected in expected_sizes.items():
        if node_id not in after_nodes:
            continue
        checked += 1
        try:
            actual = float(after_nodes[node_id].get("size"))
        except (TypeError, ValueError):
            continue
        if abs(actual - expected) <= max(0.25, expected * 0.02):
            matched += 1
    ratio = matched / checked if checked else 0.0
    verification = {
        "status": "verified" if ratio >= 0.95 else "failed",
        "checked_nodes": checked,
        "matched_nodes": matched,
        "match_ratio": round(ratio, 4),
    }
    record = {
        "edit_id": f"GSE-{uuid4().hex[:12]}",
        "created_at": now(),
        "request": request,
        "attribute": "degree" if attribute == "__degree__" else attribute,
        "transform": "sqrt_min_max",
        "minimum_size": minimum_size,
        "maximum_size": maximum_size,
        "command_id": command_id,
        "command_result": acknowledgment.get("result") or {},
        "before_checkpoint_id": before_checkpoint.get("checkpoint_id"),
        "after_checkpoint_id": after_checkpoint.get("checkpoint_id"),
        "verification": verification,
    }
    after_session.setdefault("node_size_edits", []).append(record)
    after_session["node_size_edits"] = after_session["node_size_edits"][-20:]
    persist_gephi_session_state(after_session)
    session_dir = Path(str(after_session.get("session_dir") or GEPHI_SESSION.parent))
    write_json(session_dir / f"{record['edit_id']}.json", record)
    return {
        "ok": verification["status"] == "verified",
        "error": "" if verification["status"] == "verified" else "Gephi acknowledged the node-size edit, but the resulting sizes could not be verified.",
        "record": record,
        "session": after_session,
    }


def _gephi_visualization_descriptor(
    request: str,
    workspace_snapshot: dict[str, Any],
) -> dict[str, Any]:
    normalized = " ".join(str(request or "").casefold().split())
    current = workspace_snapshot.get("visualization_configuration") or {}
    descriptor: dict[str, Any] = {}
    if re.search(r"\b(?:show|display|enable)\b.*\bnode labels?\b", normalized) or "显示标签" in normalized:
        descriptor["show_node_labels"] = True
    if re.search(r"\b(?:hide|remove|disable)\b.*\bnode labels?\b", normalized) or "隐藏标签" in normalized:
        descriptor["show_node_labels"] = False
    if re.search(r"\b(?:show|display|enable)\b.*\bedges?\b", normalized) or "显示边" in normalized:
        descriptor["show_edges"] = True
    if re.search(r"\b(?:hide|remove|disable)\b.*\bedges?\b", normalized) or "隐藏边" in normalized:
        descriptor["show_edges"] = False
    if re.search(r"\b(?:larger|bigger|increase|enlarge)\b.*\blabels?\b|\blabels?\b.*\b(?:larger|bigger)\b", normalized) or "标签变大" in normalized:
        descriptor["node_label_scale"] = min(20.0, max(0.1, float(current.get("node_label_scale") or 1.0) * 1.5))
        descriptor["show_node_labels"] = True
    if re.search(r"\b(?:smaller|decrease|shrink)\b.*\blabels?\b|\blabels?\b.*\bsmaller\b", normalized) or "标签变小" in normalized:
        descriptor["node_label_scale"] = min(20.0, max(0.1, float(current.get("node_label_scale") or 1.0) * 0.75))
    if re.search(r"\b(?:thicker|thicken|increase)\b.*\bedges?\b|\bedges?\b.*\bthicker\b", normalized) or "边变粗" in normalized:
        descriptor["edge_scale"] = min(20.0, max(0.1, float(current.get("edge_scale") or 1.0) * 1.5))
        descriptor["show_edges"] = True
    if re.search(r"\b(?:thinner|thin|decrease)\b.*\bedges?\b|\bedges?\b.*\bthinner\b", normalized) or "边变细" in normalized:
        descriptor["edge_scale"] = min(20.0, max(0.1, float(current.get("edge_scale") or 1.0) * 0.75))
    if re.search(r"\b(?:larger|bigger|increase|enlarge)\b.*\bnodes?\b|\bnodes?\b.*\b(?:larger|bigger)\b", normalized) or "节点变大" in normalized:
        descriptor["node_scale"] = min(20.0, max(0.1, float(current.get("node_scale") or 1.0) * 1.5))
    if re.search(r"\b(?:smaller|decrease|shrink)\b.*\bnodes?\b|\bnodes?\b.*\bsmaller\b", normalized) or "节点变小" in normalized:
        descriptor["node_scale"] = min(20.0, max(0.1, float(current.get("node_scale") or 1.0) * 0.75))
    if (
        "avoid" in normalized
        and "label" in normalized
        and "overlap" in normalized
    ) or "避免标签重叠" in normalized:
        descriptor["avoid_node_label_overlap"] = True
    if re.search(r"\b(?:center|centre|fit)\b.*\b(?:graph|view|canvas)\b", normalized) or "居中显示" in normalized:
        descriptor["center_on_graph"] = True
    return descriptor


def execute_live_gephi_visualization_edit(
    request: str,
    *,
    timeout_seconds: float = GEPHI_LIVE_SNAPSHOT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    reconciliation = reconcile_active_gephi_session()
    if not reconciliation.get("active") and not read_active_gephi_session():
        return {"ok": False, "error": "No active Gephi live observation."}
    readiness = ensure_active_gephi_workspace_ready(timeout_seconds=1.0)
    if not readiness.get("ok"):
        return {"ok": False, "error": readiness.get("error") or "The Gephi graph import is not ready."}
    before_checkpoint = capture_live_gephi_checkpoint(timeout_seconds=timeout_seconds)
    if not before_checkpoint.get("ok") or not before_checkpoint.get("live"):
        return {"ok": False, "error": before_checkpoint.get("error") or "A live Gephi checkpoint is unavailable."}
    session = before_checkpoint.get("session") or {}
    snapshot = session.get("workspace_snapshot") or {}
    descriptor = _gephi_visualization_descriptor(request, snapshot)
    if not descriptor:
        return {"ok": False, "error": "No supported label, edge, overlap, centering, or global node display change was found in the request."}
    active = read_active_gephi_session()
    if not active:
        return {"ok": False, "error": "The Gephi session ended before the display edit was applied."}
    command_id = f"GCMD-{uuid4().hex[:12]}"
    _append_gephi_bridge_command(
        Path(str(active["command_path"])),
        {
            "command_id": command_id,
            "type": "apply_configuration",
            "payload": {"visualization": descriptor},
        },
    )
    acknowledgment = _wait_for_gephi_command(active, command_id, timeout_seconds)
    if not acknowledgment or acknowledgment.get("type") != "command_completed":
        return {"ok": False, "error": str((acknowledgment or {}).get("message") or "Gephi did not acknowledge the display edit.")}
    after_checkpoint = capture_live_gephi_checkpoint(timeout_seconds=timeout_seconds)
    if not after_checkpoint.get("ok") or not after_checkpoint.get("live"):
        return {"ok": False, "error": after_checkpoint.get("error") or "Post-display verification checkpoint failed."}
    after_session = after_checkpoint.get("session") or session
    actual = (after_session.get("workspace_snapshot") or {}).get("visualization_configuration") or {}
    mismatches = []
    for key, expected in descriptor.items():
        if key == "center_on_graph":
            continue
        observed = actual.get(key)
        if isinstance(expected, float):
            try:
                matched = abs(float(observed) - expected) <= max(0.01, abs(expected) * 0.02)
            except (TypeError, ValueError):
                matched = False
        else:
            matched = observed == expected
        if not matched:
            mismatches.append(key)
    verification = {
        "status": "verified" if not mismatches else "failed",
        "mismatches": mismatches,
        "actual": {key: actual.get(key) for key in descriptor if key != "center_on_graph"},
    }
    record = {
        "edit_id": f"GVE-{uuid4().hex[:12]}",
        "created_at": now(),
        "request": request,
        "descriptor": descriptor,
        "command_id": command_id,
        "command_result": acknowledgment.get("result") or {},
        "before_checkpoint_id": before_checkpoint.get("checkpoint_id"),
        "after_checkpoint_id": after_checkpoint.get("checkpoint_id"),
        "verification": verification,
    }
    after_session.setdefault("visualization_edits", []).append(record)
    after_session["visualization_edits"] = after_session["visualization_edits"][-20:]
    persist_gephi_session_state(after_session)
    session_dir = Path(str(after_session.get("session_dir") or GEPHI_SESSION.parent))
    write_json(session_dir / f"{record['edit_id']}.json", record)
    return {
        "ok": verification["status"] == "verified",
        "error": "" if verification["status"] == "verified" else "Gephi acknowledged the display edit, but the resulting configuration could not be verified: " + ", ".join(mismatches),
        "record": record,
        "session": after_session,
    }


def is_gephi_visualization_seed_request(request: str) -> bool:
    seed = requested_gephi_visualization_seed(request)
    if seed is None:
        return False
    normalized = " ".join(str(request or "").casefold().split())
    return any(
        marker in normalized
        for marker in {
            "visualization seed",
            "visualisation seed",
            "preset seed",
            "apply seed",
            "use seed",
            "load seed",
            "restore seed",
            "reproduce seed",
            "replay seed",
            "replay visualization seed",
            "replay visualisation seed",
            "replay preset seed",
            "应用种子",
            "使用种子",
            "加载种子",
            "恢复种子",
            "复现种子",
            "可视化种子",
            "预设种子",
        }
    )


def _signed_rgba_from_gexf(viz: dict[str, Any]) -> int | None:
    color = viz.get("color") if isinstance(viz, dict) else None
    if not isinstance(color, dict):
        return None
    try:
        red = max(0, min(255, int(float(color.get("r", 0)))))
        green = max(0, min(255, int(float(color.get("g", 0)))))
        blue = max(0, min(255, int(float(color.get("b", 0)))))
        raw_alpha = float(color.get("a", 1.0))
        alpha = int(raw_alpha * 255.0) if raw_alpha <= 1.0 else int(raw_alpha)
        alpha = max(0, min(255, alpha))
    except (TypeError, ValueError):
        return None
    unsigned = (alpha << 24) | (red << 16) | (green << 8) | blue
    return unsigned - (1 << 32) if unsigned >= (1 << 31) else unsigned


def load_gephi_visualization_seed(
    seed: int,
    target: str | Path,
) -> dict[str, Any]:
    source = absolute_path(Path(target))
    if not source.exists():
        return {
            "valid": False,
            "seed": int(seed),
            "error": f"Registered graph is missing: {source}",
        }
    reference = gephi_visualization_preset_for_path(source, int(seed))
    if not reference:
        metadata = gephi_case_metadata_for_path(source)
        return {
            "valid": False,
            "seed": int(seed),
            "error": (
                f"Visualization seed {seed} is not registered for "
                f"{metadata.get('dataset_label') or source.name} "
                f"{metadata.get('variant') or 'graph'}."
            ),
        }
    preset_path = Path(str(reference["path"]))
    if not preset_path.exists():
        return {
            "valid": False,
            "seed": int(seed),
            "error": f"Visualization preset is missing: {preset_path}",
        }
    try:
        with gzip.open(preset_path, "rt", encoding="utf-8") as handle:
            preset = json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        return {
            "valid": False,
            "seed": int(seed),
            "error": f"Visualization preset could not be read: {error}",
        }
    metadata = gephi_case_metadata_for_path(source)
    checks = {
        "seed": int(preset.get("seed") or -1) == int(seed),
        "case_id": str(preset.get("case_id") or "")
        == str(metadata.get("case_id") or ""),
        "dataset_key": str(preset.get("dataset_key") or "")
        == str(metadata.get("dataset_key") or ""),
        "variant": str(preset.get("variant") or "")
        == str(metadata.get("variant") or ""),
        "source_graph_sha256": hashlib.sha256(source.read_bytes()).hexdigest()
        == str(preset.get("source_graph_sha256") or ""),
    }
    if not all(checks.values()):
        failed = ", ".join(key for key, matched in checks.items() if not matched)
        return {
            "valid": False,
            "seed": int(seed),
            "error": (
                "Visualization seed replay was blocked because the registered "
                f"graph does not match the preset: {failed}."
            ),
            "compatibility": checks,
        }
    graph = parse_gexf(source)
    positions = preset.get("positions") or {}
    graph_nodes = graph.get("nodes") or {}
    graph_edges = graph.get("edges") or {}
    preset_node_styles = preset.get("node_styles") or {}
    preset_edge_styles = preset.get("edge_styles") or {}
    count_checks = {
        "nodes": len(graph_nodes) == int(preset.get("node_count") or 0),
        "edges": len(graph_edges) == int(preset.get("edge_count") or 0),
        "position_ids": set(graph_nodes) == set(positions),
    }
    if not all(count_checks.values()):
        failed = ", ".join(key for key, matched in count_checks.items() if not matched)
        return {
            "valid": False,
            "seed": int(seed),
            "error": f"Visualization seed topology validation failed: {failed}.",
            "compatibility": {**checks, **count_checks},
        }
    node_states: dict[str, dict[str, Any]] = {}
    for node_id, node in graph_nodes.items():
        position = positions[node_id]
        viz = node.get("viz") or {}
        preset_style = preset_node_styles.get(node_id) or {}
        state: dict[str, Any] = {
            "x": float(position[0]),
            "y": float(position[1]),
            "z": float(position[2]) if len(position) > 2 else 0.0,
        }
        size = preset_style.get("size")
        if size in {None, ""}:
            size = (viz.get("size") or {}).get("value")
        if size not in {None, ""}:
            state["size"] = float(size)
        color = preset_style.get("color_rgba")
        if color is None:
            color = _signed_rgba_from_gexf(viz)
        if color is not None:
            state["color_rgba"] = int(color)
        node_states[node_id] = state
    edge_states: dict[str, dict[str, Any]] = {}
    for edge_id, edge in graph_edges.items():
        preset_style = preset_edge_styles.get(edge_id) or {}
        color = preset_style.get("color_rgba")
        if color is None:
            color = _signed_rgba_from_gexf(edge.get("viz") or {})
        if color is not None:
            edge_states[edge_id] = {"color_rgba": int(color)}
    return {
        "valid": True,
        "seed": int(seed),
        "preset_path": str(preset_path),
        "source_target": str(source),
        "case_id": preset.get("case_id"),
        "dataset_key": preset.get("dataset_key"),
        "variant": preset.get("variant"),
        "source_graph_sha256": preset.get("source_graph_sha256"),
        "authored_from_session": preset.get("authored_from_session"),
        "node_count": len(node_states),
        "edge_count": len(graph_edges),
        "styled_edge_count": len(edge_states),
        "layout": preset.get("layout") or {},
        "visualization": preset.get("visualization") or {},
        "nodes": node_states,
        "edges": edge_states,
        "compatibility": {**checks, **count_checks},
    }


def _verify_gephi_visualization_seed(
    preset: dict[str, Any],
    workspace_snapshot: dict[str, Any],
) -> dict[str, Any]:
    graph = normalize_graph_payload(workspace_snapshot)
    actual_nodes = graph.get("nodes") or {}
    actual_edges = graph.get("edges") or {}
    position_mismatches = 0
    size_mismatches = 0
    node_color_mismatches = 0
    for node_id, expected in (preset.get("nodes") or {}).items():
        actual = actual_nodes.get(node_id)
        if not actual:
            position_mismatches += 1
            size_mismatches += 1
            node_color_mismatches += 1
            continue
        if math.dist(
            (float(expected["x"]), float(expected["y"])),
            (float(actual.get("x") or 0.0), float(actual.get("y") or 0.0)),
        ) > 0.1:
            position_mismatches += 1
        if "size" in expected and not math.isclose(
            float(expected["size"]),
            float(actual.get("size") or 0.0),
            rel_tol=1e-4,
            abs_tol=0.05,
        ):
            size_mismatches += 1
        if "color_rgba" in expected and not _rgba_values_close(
            int(expected["color_rgba"]),
            int(actual.get("color_rgba") or 0),
        ):
            node_color_mismatches += 1
    edge_color_mismatches = sum(
        1
        for edge_id, expected in (preset.get("edges") or {}).items()
        if edge_id not in actual_edges
        or not _rgba_values_close(
            int(expected["color_rgba"]),
            int(actual_edges[edge_id].get("color_rgba") or 0),
        )
    )
    actual_layout = str(workspace_snapshot.get("active_layout") or "")
    expected_layout = str((preset.get("layout") or {}).get("algorithm") or "")
    layout_matches = _normalized_layout_identifier(actual_layout) == _normalized_layout_identifier(
        expected_layout
    )
    actual_visualization = workspace_snapshot.get("visualization_configuration") or {}
    visualization_checks: dict[str, bool] = {}
    for key, expected in (preset.get("visualization") or {}).items():
        if key == "center_on_graph" or key not in actual_visualization:
            continue
        actual = actual_visualization.get(key)
        if isinstance(expected, (int, float)) and not isinstance(expected, bool):
            try:
                matched = math.isclose(
                    float(expected),
                    float(actual),
                    rel_tol=1e-4,
                    abs_tol=1e-4,
                )
            except (TypeError, ValueError):
                matched = False
        else:
            matched = str(expected).casefold() == str(actual).casefold()
        visualization_checks[str(key)] = matched
    verified = (
        len(actual_nodes) == int(preset.get("node_count") or 0)
        and len(actual_edges) == int(preset.get("edge_count") or 0)
        and position_mismatches == 0
        and size_mismatches == 0
        and node_color_mismatches == 0
        and edge_color_mismatches == 0
        and layout_matches
        and all(visualization_checks.values())
    )
    return {
        "status": "verified" if verified else "failed",
        "seed": int(preset.get("seed") or 0),
        "node_count": len(actual_nodes),
        "edge_count": len(actual_edges),
        "position_mismatches": position_mismatches,
        "size_mismatches": size_mismatches,
        "node_color_mismatches": node_color_mismatches,
        "edge_color_mismatches": edge_color_mismatches,
        "layout_expected": expected_layout,
        "layout_actual": actual_layout,
        "layout_matches": layout_matches,
        "visualization": visualization_checks,
    }


def execute_live_gephi_visualization_seed(
    seed: int,
    *,
    checkpoint_timeout_seconds: float = GEPHI_LIVE_SNAPSHOT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    reconciliation = reconcile_active_gephi_session()
    if not reconciliation.get("active") and not read_active_gephi_session():
        return {"ok": False, "error": "No active Gephi live observation."}
    active = read_active_gephi_session()
    if not active:
        return {"ok": False, "error": "No active Gephi live observation."}
    capabilities = set((active.get("bridge_handshake") or {}).get("capabilities") or [])
    if "visualization.preset_replay" not in capabilities:
        return {
            "ok": False,
            "error": (
                "The active Gephi bridge does not support visualization seed "
                "replay. Restart Gephi after installing bridge v0.29."
            ),
        }
    before_checkpoint = capture_live_gephi_checkpoint(
        timeout_seconds=checkpoint_timeout_seconds
    )
    if not before_checkpoint.get("ok") or not before_checkpoint.get("live"):
        return {
            "ok": False,
            "error": before_checkpoint.get("error")
            or "A live Gephi checkpoint is unavailable.",
        }
    session = before_checkpoint.get("session") or {}
    target = session.get("target") or active.get("target") or ""
    preset = load_gephi_visualization_seed(int(seed), target)
    if not preset.get("valid"):
        return {"ok": False, "error": preset.get("error", "Invalid preset."), "preset": preset}
    command_id = f"GCMD-{uuid4().hex[:12]}"
    _append_gephi_bridge_command(
        Path(str(active["command_path"])),
        {
            "command_id": command_id,
            "type": "apply_visualization_preset",
            "payload": {
                "seed": int(seed),
                "nodes": preset["nodes"],
                "edges": preset["edges"],
                "layout": preset["layout"],
                "visualization": preset["visualization"],
            },
        },
    )
    acknowledgment = _wait_for_gephi_command(active, command_id, 45.0)
    if not acknowledgment or acknowledgment.get("type") != "command_completed":
        return {
            "ok": False,
            "error": str(
                (acknowledgment or {}).get("message")
                or "Gephi did not complete visualization seed replay."
            ),
            "acknowledgment": acknowledgment,
        }
    after_checkpoint = capture_live_gephi_checkpoint(
        timeout_seconds=checkpoint_timeout_seconds
    )
    if not after_checkpoint.get("ok") or not after_checkpoint.get("live"):
        return {
            "ok": False,
            "error": after_checkpoint.get("error")
            or "Post-replay verification checkpoint failed.",
        }
    after_session = after_checkpoint.get("session") or session
    verification = _verify_gephi_visualization_seed(
        preset,
        after_session.get("workspace_snapshot") or {},
    )
    record = {
        "replay_id": f"GVR-{uuid4().hex[:12]}",
        "created_at": now(),
        "seed": int(seed),
        "preset_path": preset.get("preset_path"),
        "source_graph_sha256": preset.get("source_graph_sha256"),
        "authored_from_session": preset.get("authored_from_session"),
        "dataset_key": preset.get("dataset_key"),
        "variant": preset.get("variant"),
        "command_id": command_id,
        "command_result": acknowledgment.get("result") or {},
        "before_checkpoint_id": before_checkpoint.get("checkpoint_id"),
        "after_checkpoint_id": after_checkpoint.get("checkpoint_id"),
        "verification": verification,
    }
    after_session.setdefault("visualization_seed_replays", []).append(record)
    after_session["visualization_seed_replays"] = after_session[
        "visualization_seed_replays"
    ][-20:]
    persist_gephi_session_state(after_session)
    session_dir = Path(str(after_session.get("session_dir") or GEPHI_SESSION.parent))
    write_json(session_dir / f"{record['replay_id']}.json", record)
    return {
        "ok": verification.get("status") == "verified",
        "error": ""
        if verification.get("status") == "verified"
        else "The preset was applied, but the resulting state did not match seed 42.",
        "record": record,
        "session": after_session,
    }


def _normalized_layout_identifier(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())


def is_gephi_layout_edit_request(request: str) -> bool:
    normalized = " ".join(str(request or "").casefold().split())
    if any(
        marker in normalized
        for marker in {
            "same layout",
            "reuse layout",
            "reuse the layout",
            "apply previous layout",
            "复用布局",
            "相同布局",
        }
    ):
        return False
    layout_markers = {
        "layout",
        "forceatlas",
        "force atlas",
        "force directed",
        "scaling ratio",
        "scalingratio",
        "gravity",
        "repulsion",
        "prevent overlap",
        "adjust sizes",
        "spread nodes",
        "more spread out",
        "closer together",
        "arrange the graph",
        "arrange this graph",
        "arrange the network",
        "rearrange the graph",
        "rearrange the network",
        "organize the graph",
        "organise the graph",
        "spatialize the graph",
        "spatialise the graph",
        "barnes hut",
        "linlog",
        "布局",
        "斥力",
        "重力",
        "防止重叠",
        "避免重叠",
    }
    action_markers = {
        "apply",
        "run",
        "use",
        "change",
        "set",
        "adjust",
        "increase",
        "decrease",
        "make",
        "spread",
        "arrange",
        "rearrange",
        "organize",
        "organise",
        "spatialize",
        "spatialise",
        "enable",
        "disable",
        "执行",
        "应用",
        "使用",
        "修改",
        "调整",
        "增加",
        "减少",
        "打开",
        "关闭",
    }
    return any(marker in normalized for marker in layout_markers) and any(
        marker in normalized for marker in action_markers
    )


def gephi_layout_schema_summary(
    workspace_snapshot: dict[str, Any],
) -> dict[str, Any]:
    raw_schema = workspace_snapshot.get("layout_schema")
    raw_layouts = raw_schema if isinstance(raw_schema, list) else []
    if not raw_layouts:
        raw_layouts = GEPHI_FALLBACK_LAYOUT_SCHEMA
    layouts = []
    fallback_by_algorithm = {
        _normalized_layout_identifier(item.get("algorithm")): item
        for item in GEPHI_FALLBACK_LAYOUT_SCHEMA
    }
    for raw_layout in raw_layouts:
        if not isinstance(raw_layout, dict):
            continue
        algorithm = str(raw_layout.get("algorithm") or raw_layout.get("name") or "")
        if not algorithm:
            continue
        raw_properties = raw_layout.get("properties") or []
        if isinstance(raw_properties, dict):
            raw_properties = [
                {"key": key, "current": value}
                for key, value in raw_properties.items()
            ]
        properties = []
        fallback_layout = fallback_by_algorithm.get(
            _normalized_layout_identifier(algorithm),
            {},
        )
        fallback_properties = {
            _normalized_layout_identifier(item.get("key")): item
            for item in fallback_layout.get("properties") or []
        }
        for raw_property in raw_properties:
            if not isinstance(raw_property, dict):
                continue
            key = str(
                raw_property.get("key")
                or raw_property.get("canonical_name")
                or raw_property.get("property_name")
                or raw_property.get("name")
                or ""
            )
            if not key:
                continue
            property_name = str(raw_property.get("property_name") or "")
            fallback = (
                fallback_properties.get(_normalized_layout_identifier(key))
                or fallback_properties.get(_normalized_layout_identifier(property_name))
            )
            if not fallback:
                normalized_key = _normalized_layout_identifier(
                    re.sub(r"\.name$", "", key, flags=re.IGNORECASE).rsplit(".", 1)[-1]
                )
                fallback_matches = [
                    (fallback_key, candidate)
                    for fallback_key, candidate in fallback_properties.items()
                    if fallback_key
                    and (
                        fallback_key == normalized_key
                        or fallback_key in normalized_key
                        or normalized_key in fallback_key
                    )
                ]
                fallback = max(
                    fallback_matches,
                    key=lambda item: len(item[0]),
                    default=("", {}),
                )[1]
            value_type = str(raw_property.get("type") or "").casefold()
            if "bool" in value_type:
                value_type = "boolean"
            elif any(marker in value_type for marker in ("int", "float", "double", "number")):
                value_type = "number"
            elif value_type not in {"boolean", "number", "string"}:
                current = raw_property.get("current", raw_property.get("default"))
                value_type = (
                    "boolean"
                    if isinstance(current, bool)
                    else "number"
                    if isinstance(current, (int, float))
                    else "string"
                )
            properties.append(
                {
                    "key": key,
                    "property_name": property_name,
                    "type": value_type,
                    "minimum": raw_property.get("minimum", fallback.get("minimum")),
                    "maximum": raw_property.get("maximum", fallback.get("maximum")),
                    "default": raw_property.get("default", fallback.get("default")),
                    "current": raw_property.get("current"),
                    "writable": raw_property.get("writable", True),
                }
            )
        layouts.append({"algorithm": algorithm, "properties": properties})
    return {
        "active_layout": str(workspace_snapshot.get("active_layout") or ""),
        "current_properties": (
            workspace_snapshot.get("layout_configuration")
            if isinstance(workspace_snapshot.get("layout_configuration"), dict)
            else {}
        ),
        "available_layouts": layouts,
        "execution_limits": {"maximum_iterations": 5000, "maximum_timeout_seconds": 120},
    }


def _layout_property_lookup(layout: dict[str, Any]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for descriptor in layout.get("properties") or []:
        if not isinstance(descriptor, dict) or descriptor.get("writable") is False:
            continue
        key = str(descriptor.get("key") or "")
        key_without_name = re.sub(r"\.name$", "", key, flags=re.IGNORECASE)
        key_leaf = key_without_name.rsplit(".", 1)[-1]
        for value in (
            key,
            key_without_name,
            key_leaf,
            descriptor.get("property_name"),
        ):
            normalized = _normalized_layout_identifier(value)
            if normalized:
                lookup[normalized] = descriptor
    semantic_aliases = {
        "scalingratio": ("scaling", "repulsionstrength"),
        "gravity": ("gravity",),
        "stronggravitymode": ("strongergravity",),
        "outboundattractiondistribution": (
            "distributedattraction",
            "dissuadehubs",
            "attractiondistrib",
        ),
        "adjustsizes": ("preventoverlap", "adjustbysizes"),
        "barneshutoptimize": (
            "barneshutoptimization",
            "approximaterepulsion",
        ),
        "barneshuttheta": ("approximation",),
        "edgeweightinfluence": ("edgeweightinfluence",),
        "jittertolerance": ("tolerancespeed",),
        "linlogmode": ("linlogmode",),
    }
    for semantic_key, aliases in semantic_aliases.items():
        descriptor = next((lookup.get(alias) for alias in aliases if lookup.get(alias)), None)
        if descriptor:
            lookup[semantic_key] = descriptor
    return lookup


def _coerce_layout_property_value(
    value: Any,
    descriptor: dict[str, Any],
) -> Any:
    value_type = str(descriptor.get("type") or "string")
    if value_type == "boolean":
        if isinstance(value, bool):
            return value
        normalized = str(value or "").casefold().strip()
        if normalized in {"true", "yes", "on", "1", "enabled"}:
            return True
        if normalized in {"false", "no", "off", "0", "disabled"}:
            return False
        raise ValueError(f"Expected a boolean for {descriptor.get('key', '')}.")
    if value_type == "number":
        if isinstance(value, bool):
            raise ValueError(f"Expected a number for {descriptor.get('key', '')}.")
        numeric = float(value)
        minimum = descriptor.get("minimum")
        maximum = descriptor.get("maximum")
        if minimum is not None and numeric < float(minimum):
            raise ValueError(f"{descriptor.get('key', '')} must be at least {minimum}.")
        if maximum is not None and numeric > float(maximum):
            raise ValueError(f"{descriptor.get('key', '')} must be at most {maximum}.")
        return numeric
    return str(value)


def _number_after_layout_alias(request: str, aliases: tuple[str, ...]) -> float | None:
    for alias in aliases:
        match = re.search(
            rf"{re.escape(alias)}\s*(?:=|:|to|at|为|到)?\s*(-?\d+(?:\.\d+)?)",
            request,
            flags=re.IGNORECASE,
        )
        if match:
            return float(match.group(1))
    return None


def build_gephi_layout_plan(
    request: str,
    workspace_snapshot: dict[str, Any],
    *,
    use_llm: bool = True,
) -> dict[str, Any]:
    schema = gephi_layout_schema_summary(workspace_snapshot)
    layouts = schema["available_layouts"]
    normalized_request = _normalized_layout_identifier(request)
    explicit_matches = [
        layout
        for layout in layouts
        if _normalized_layout_identifier(layout.get("algorithm")) in normalized_request
    ]
    explicit_layout = max(
        explicit_matches,
        key=lambda layout: len(_normalized_layout_identifier(layout.get("algorithm"))),
        default=None,
    )
    forceatlas_semantics = {
        "force directed",
        "scaling ratio",
        "scalingratio",
        "gravity",
        "repulsion",
        "prevent overlap",
        "adjust sizes",
        "spread nodes",
        "more spread out",
        "closer together",
        "barnes hut",
        "linlog",
        "斥力",
        "重力",
        "防止重叠",
        "避免重叠",
    }
    has_deterministic_layout_signal = bool(
        explicit_layout
        or any(
            marker in str(request or "").casefold()
            for marker in forceatlas_semantics
        )
    )
    llm_plan: dict[str, Any] = {}
    llm_source = "not_used"
    if use_llm and not has_deterministic_layout_signal:
        candidate, llm_source = plan_gephi_layout_with_claude(request, schema)
        if isinstance(candidate, dict):
            llm_plan = candidate
    llm_algorithm = _normalized_layout_identifier(llm_plan.get("algorithm"))
    llm_layout = next(
        (
            layout
            for layout in layouts
            if _normalized_layout_identifier(layout.get("algorithm")) == llm_algorithm
        ),
        None,
    )
    active_layout = _normalized_layout_identifier(schema.get("active_layout"))
    current_layout = next(
        (
            layout
            for layout in layouts
            if _normalized_layout_identifier(layout.get("algorithm")) == active_layout
        ),
        None,
    )
    semantic_layout = None
    if any(
        marker in str(request or "").casefold()
        for marker in forceatlas_semantics
    ):
        semantic_layout = next(
            (
                layout
                for layout in layouts
                if _normalized_layout_identifier(layout.get("algorithm"))
                == "forceatlas2"
            ),
            None,
        )
    selected_layout = explicit_layout or semantic_layout or current_layout or llm_layout or (
        layouts[0] if layouts else None
    )
    errors: list[str] = []
    if not selected_layout:
        errors.append("No executable Gephi layout algorithm is available.")
        return {
            "plan_id": f"GLP-{uuid4().hex[:12]}",
            "request": request,
            "schema": schema,
            "valid": False,
            "errors": errors,
        }
    property_lookup = _layout_property_lookup(selected_layout)
    properties: dict[str, Any] = {}
    ignored_llm_properties: list[str] = []
    for key, value in (llm_plan.get("properties") or {}).items() if isinstance(llm_plan.get("properties"), dict) else []:
        descriptor = property_lookup.get(_normalized_layout_identifier(key))
        if not descriptor:
            ignored_llm_properties.append(str(key))
            continue
        try:
            properties[str(descriptor["key"])] = _coerce_layout_property_value(value, descriptor)
        except (TypeError, ValueError):
            ignored_llm_properties.append(str(key))

    numeric_aliases = {
        "scalingRatio": ("scaling ratio", "scalingratio", "scaling", "repulsion", "斥力", "缩放"),
        "gravity": ("gravity", "重力"),
        "barnesHutTheta": ("barnes hut theta", "barneshuttheta", "theta"),
        "edgeWeightInfluence": ("edge weight influence", "edgeweightinfluence", "边权重影响"),
        "jitterTolerance": ("jitter tolerance", "jittertolerance", "抖动容差"),
    }
    for canonical_key, aliases in numeric_aliases.items():
        descriptor = property_lookup.get(_normalized_layout_identifier(canonical_key))
        value = _number_after_layout_alias(request, aliases)
        if not descriptor or value is None:
            continue
        try:
            properties[str(descriptor["key"])] = _coerce_layout_property_value(value, descriptor)
        except ValueError as error:
            errors.append(str(error))

    lower = " ".join(request.casefold().split())
    boolean_requests = {
        "adjustSizes": (
            {"prevent overlap", "avoid overlap", "adjust sizes", "防止重叠", "避免重叠"},
            {"allow overlap", "disable overlap prevention", "允许重叠"},
        ),
        "strongGravityMode": (
            {"strong gravity", "stronggravity", "强重力"},
            {"disable strong gravity", "normal gravity", "关闭强重力"},
        ),
        "barnesHutOptimize": (
            {"barnes hut", "barneshut", "enable approximation"},
            {"disable barnes hut", "disable approximation"},
        ),
        "linLogMode": (
            {"linlog", "lin log", "enable linlog"},
            {"disable linlog", "关闭 linlog"},
        ),
        "outboundAttractionDistribution": (
            {"dissuade hubs", "outbound attraction distribution"},
            {"disable dissuade hubs", "disable outbound attraction distribution"},
        ),
    }
    for canonical_key, (positive, negative) in boolean_requests.items():
        descriptor = property_lookup.get(_normalized_layout_identifier(canonical_key))
        if not descriptor:
            continue
        requested_value = (
            False
            if any(marker in lower for marker in negative)
            else True
            if any(marker in lower for marker in positive)
            else None
        )
        if requested_value is not None:
            properties[str(descriptor["key"])] = requested_value

    current_properties = schema.get("current_properties") or {}
    scaling_descriptor = property_lookup.get("scalingratio")
    scaling_already_set = bool(
        scaling_descriptor
        and any(
            _normalized_layout_identifier(key)
            == _normalized_layout_identifier(scaling_descriptor.get("key"))
            for key in properties
        )
    )
    if scaling_descriptor and not scaling_already_set:
        qualitative = None
        if any(marker in lower for marker in {"stronger repulsion", "more spread out", "spread nodes", "增加斥力", "更分散"}):
            qualitative = "increase"
        elif any(marker in lower for marker in {"weaker repulsion", "closer together", "减少斥力", "更紧密"}):
            qualitative = "decrease"
        if qualitative:
            descriptor_key = _normalized_layout_identifier(scaling_descriptor.get("key"))
            descriptor_name = _normalized_layout_identifier(
                scaling_descriptor.get("property_name")
            )
            current = next(
                (
                    value
                    for key, value in current_properties.items()
                    if _normalized_layout_identifier(key)
                    in {"scalingratio", descriptor_key, descriptor_name}
                ),
                scaling_descriptor.get("default") or 2.0,
            )
            proposed = float(current) * (2.0 if qualitative == "increase" else 0.5)
            try:
                properties[str(scaling_descriptor["key"])] = _coerce_layout_property_value(
                    proposed,
                    scaling_descriptor,
                )
            except ValueError as error:
                errors.append(str(error))

    iteration_match = re.search(r"(\d+)\s*(?:iterations?|迭代)", lower)
    raw_iterations = (
        int(iteration_match.group(1))
        if iteration_match
        else llm_plan.get("iterations", 20)
    )
    timeout_match = re.search(r"(?:timeout|time limit|超时)\s*(?:=|:|to|为)?\s*(\d+)", lower)
    raw_timeout = (
        int(timeout_match.group(1))
        if timeout_match
        else llm_plan.get("timeout_seconds", 90)
    )
    try:
        iterations = int(raw_iterations)
    except (TypeError, ValueError):
        iterations = 20
    try:
        timeout_seconds = int(raw_timeout)
    except (TypeError, ValueError):
        timeout_seconds = 90
    if not 1 <= iterations <= 5000:
        errors.append("Layout iterations must be between 1 and 5000.")
    if not 1 <= timeout_seconds <= 120:
        errors.append("Layout timeout must be between 1 and 120 seconds.")
    return {
        "plan_id": f"GLP-{uuid4().hex[:12]}",
        "created_at": now(),
        "request": request,
        "algorithm": str(selected_layout["algorithm"]),
        "properties": properties,
        "iterations": iterations,
        "timeout_seconds": timeout_seconds,
        "schema": schema,
        "source": llm_source if llm_plan else "deterministic_fallback",
        "llm_rationale": str(llm_plan.get("rationale") or ""),
        "ignored_llm_properties": ignored_llm_properties,
        "valid": not errors,
        "errors": errors,
    }


def _gephi_position_signature(
    workspace_snapshot: dict[str, Any],
) -> dict[str, tuple[float, float]]:
    graph = normalize_graph_payload(workspace_snapshot)
    positions = {}
    for node_id, node in (graph.get("nodes") or {}).items():
        try:
            positions[str(node_id)] = (float(node.get("x") or 0.0), float(node.get("y") or 0.0))
        except (TypeError, ValueError):
            continue
    return positions


def _verify_gephi_layout_plan(
    plan: dict[str, Any],
    before_positions: dict[str, tuple[float, float]],
    workspace_snapshot: dict[str, Any],
) -> dict[str, Any]:
    actual_algorithm = str(workspace_snapshot.get("active_layout") or "")
    algorithm_matches = _normalized_layout_identifier(actual_algorithm) == _normalized_layout_identifier(
        plan.get("algorithm")
    )
    actual_properties = workspace_snapshot.get("layout_configuration") or {}
    normalized_actual = {
        _normalized_layout_identifier(key): value
        for key, value in actual_properties.items()
    }
    property_results = {}
    for key, expected in (plan.get("properties") or {}).items():
        actual = normalized_actual.get(_normalized_layout_identifier(key))
        if isinstance(expected, bool):
            matched = actual is expected or str(actual).casefold() == str(expected).casefold()
        elif isinstance(expected, (int, float)):
            try:
                matched = math.isclose(float(actual), float(expected), rel_tol=1e-5, abs_tol=1e-5)
            except (TypeError, ValueError):
                matched = False
        else:
            matched = str(actual) == str(expected)
        property_results[str(key)] = {"expected": expected, "actual": actual, "matched": matched}
    after_positions = _gephi_position_signature(workspace_snapshot)
    shared_nodes = set(before_positions) & set(after_positions)
    changed_nodes = sum(
        1
        for node_id in shared_nodes
        if math.dist(before_positions[node_id], after_positions[node_id]) > 1e-3
    )
    position_change_ratio = changed_nodes / len(shared_nodes) if shared_nodes else 0.0
    properties_match = all(item["matched"] for item in property_results.values())
    status = (
        "verified"
        if algorithm_matches and properties_match and shared_nodes and (changed_nodes > 0 or len(shared_nodes) == 1)
        else "failed"
    )
    return {
        "status": status,
        "algorithm_expected": str(plan.get("algorithm") or ""),
        "algorithm_actual": actual_algorithm,
        "algorithm_matches": algorithm_matches,
        "properties": property_results,
        "checked_nodes": len(shared_nodes),
        "moved_nodes": changed_nodes,
        "position_change_ratio": round(position_change_ratio, 4),
    }


def execute_live_gephi_layout_edit(
    request: str,
    *,
    use_llm: bool = True,
    checkpoint_timeout_seconds: float = GEPHI_LIVE_SNAPSHOT_TIMEOUT_SECONDS,
    cancel_event: threading.Event | None = None,
    progress_callback: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    reconciliation = reconcile_active_gephi_session()
    if not reconciliation.get("active") and not read_active_gephi_session():
        return {"ok": False, "error": "No active Gephi live observation."}
    readiness = ensure_active_gephi_workspace_ready(timeout_seconds=1.0)
    if not readiness.get("ok"):
        return {
            "ok": False,
            "error": readiness.get("error") or "The Gephi graph import is not ready.",
            "readiness": readiness.get("readiness") or {},
        }
    before_checkpoint = capture_live_gephi_checkpoint(
        timeout_seconds=checkpoint_timeout_seconds
    )
    if not before_checkpoint.get("ok") or not before_checkpoint.get("live"):
        return {
            "ok": False,
            "error": before_checkpoint.get("error") or "A live Gephi checkpoint is unavailable.",
        }
    session = before_checkpoint.get("session") or {}
    snapshot = session.get("workspace_snapshot") or {}
    plan = build_gephi_layout_plan(request, snapshot, use_llm=use_llm)
    if not plan.get("valid"):
        return {"ok": False, "error": " ".join(plan.get("errors") or []), "plan": plan}
    if cancel_event is not None and cancel_event.is_set():
        return {"ok": False, "cancelled": True, "error": "", "plan": plan}
    active = read_active_gephi_session()
    if not active:
        return {"ok": False, "error": "The Gephi session ended before the layout was applied.", "plan": plan}
    before_positions = _gephi_position_signature(snapshot)
    command_id = f"GCMD-{uuid4().hex[:12]}"
    execution_started = time.monotonic()
    session_dir = Path(str(active.get("session_dir") or GEPHI_SESSION.parent))
    cancel_path = session_dir / f"{command_id}.layout-cancel"
    cancel_path.unlink(missing_ok=True)
    _append_gephi_bridge_command(
        Path(str(active["command_path"])),
        {
            "command_id": command_id,
            "type": "run_layout",
            "payload": {
                "layout": {
                    "algorithm": plan["algorithm"],
                    "properties": plan["properties"],
                },
                "iterations": plan["iterations"],
                "layout_timeout_seconds": plan["timeout_seconds"],
                "preserve_seed_anchors": False,
                "cancel_path": str(cancel_path),
            },
        },
    )
    acknowledgment = _wait_for_gephi_command(
        active,
        command_id,
        float(plan["timeout_seconds"]) + 15.0,
        cancel_event=cancel_event,
        cancel_path=cancel_path,
        progress_callback=progress_callback,
    )
    if not acknowledgment or acknowledgment.get("type") != "command_completed":
        return {
            "ok": False,
            "error": str((acknowledgment or {}).get("message") or "Gephi did not complete the layout command."),
            "plan": plan,
            "acknowledgment": acknowledgment,
        }
    cancel_path.unlink(missing_ok=True)
    command_result = acknowledgment.get("result") or {}
    execution_seconds = round(time.monotonic() - execution_started, 3)
    cancelled = any(
        str(value).startswith("layout_cancelled")
        for value in command_result.get("applied") or []
    )
    after_checkpoint = capture_live_gephi_checkpoint(
        timeout_seconds=checkpoint_timeout_seconds
    )
    if not after_checkpoint.get("ok") or not after_checkpoint.get("live"):
        return {
            "ok": False,
            "error": after_checkpoint.get("error") or "Post-layout verification checkpoint failed.",
            "plan": plan,
        }
    after_session = after_checkpoint.get("session") or session
    verification = _verify_gephi_layout_plan(
        plan,
        before_positions,
        after_session.get("workspace_snapshot") or {},
    )
    if cancelled:
        verification["status"] = "cancelled"
    record = {
        "edit_id": f"GLE-{uuid4().hex[:12]}",
        "created_at": now(),
        "request": request,
        "plan": plan,
        "command_id": command_id,
        "command_result": command_result,
        "before_checkpoint_id": before_checkpoint.get("checkpoint_id"),
        "after_checkpoint_id": after_checkpoint.get("checkpoint_id"),
        "verification": verification,
        "status": "cancelled" if cancelled else verification.get("status"),
        "cancelled": cancelled,
        "execution_seconds": execution_seconds,
    }
    after_session.setdefault("layout_edits", []).append(record)
    after_session["layout_edits"] = after_session["layout_edits"][-20:]
    persist_gephi_session_state(after_session)
    record_dir = Path(str(after_session.get("session_dir") or GEPHI_SESSION.parent))
    write_json(record_dir / f"{record['edit_id']}.json", record)
    return {
        "ok": not cancelled and verification.get("status") == "verified",
        "cancelled": cancelled,
        "error": "" if cancelled or verification.get("status") == "verified" else "Gephi completed the layout, but the resulting state could not be fully verified.",
        "record": record,
        "session": after_session,
    }


def is_gephi_appearance_edit_request(request: str) -> bool:
    if is_gephi_guidance_request(request) or is_gephi_selection_inspection_request(request):
        return False
    normalized = " ".join(str(request or "").casefold().split())
    undo_markers = {
        "undo color",
        "undo the color",
        "revert color",
        "restore color",
        "previous color",
        "原来的配色",
        "恢复配色",
        "撤销配色",
        "撤销颜色",
    }
    edit_markers = {
        "color the",
        "colour the",
        "color nodes",
        "colour nodes",
        "color edges",
        "colour edges",
        "recolor",
        "recolour",
        "apply color",
        "community-based coloring",
        "community based coloring",
        "different node color",
        "different colors",
        "paint nodes",
        "paint the nodes",
        "paint vertices",
        "shade nodes",
        "shade the vertices",
        "encode nodes",
        "encode the nodes",
        "change the color",
        "change colors",
        "配色",
        "上色",
        "节点颜色",
        "边的颜色",
        "边颜色",
        "颜色编码",
        "不同颜色",
        "节点着色",
        "为节点配色",
        "给所有节点着色",
        "给节点着色",
    }
    if (
        any(marker in normalized for marker in undo_markers | edit_markers)
        or re.search(
            r"\b(?:undo|revert|restore|bring back)\b.*\b(?:colou?r|colou?rs|coloring|colouring)\b",
            normalized,
        )
    ):
        return True
    color_action = bool(
        re.search(r"\b(?:(?:re)?colou?r(?:ing)?|paint(?:ing)?|shad(?:e|ing))\b", normalized)
        or re.search(
            r"\b(?:map|encode|represent)\b.*\b(?:colou?rs?|hue|palette|fill)\b",
            normalized,
        )
        or re.search(
            r"\b(?:node|vertex|edge|link)\s+colou?rs?\b.*\b(?:by|to|using|according to)\b",
            normalized,
        )
        or any(marker in normalized for marker in {"着色", "配色", "颜色编码"})
    )
    appearance_target = bool(
        re.search(r"\b(?:nodes?|edges?)\b", normalized)
        or any(
            marker in normalized
            for marker in {
                "semantic categor",
                "node type",
                "edge type",
                "community",
                "partition",
                "vertices",
                "vertex",
                "community assignment",
                "modularity",
                "group",
                "社区",
                "社群",
            }
        )
    )
    return color_action and appearance_target


def _appearance_undo_request(request: str) -> bool:
    normalized = " ".join(str(request or "").casefold().split())
    return bool(
        re.search(
            r"\b(?:undo|revert|restore|bring back)\b.*\b(?:colou?r|colou?rs|coloring|colouring)\b",
            normalized,
        )
    ) or any(
        marker in normalized
        for marker in {
            "undo color",
            "undo the color",
            "revert color",
            "restore color",
            "previous color",
            "原来的配色",
            "恢复配色",
            "撤销配色",
            "撤销颜色",
        }
    )


def _hex_to_signed_rgba(value: str, *, alpha: int = 255) -> int:
    cleaned = str(value or "").strip().lstrip("#")
    if not re.fullmatch(r"[0-9A-Fa-f]{6}", cleaned):
        raise ValueError(f"Invalid color: {value}")
    unsigned = (max(0, min(255, alpha)) << 24) | int(cleaned, 16)
    return unsigned - (1 << 32) if unsigned >= (1 << 31) else unsigned


def _appearance_attribute_summary(
    elements: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    values: dict[str, list[Any]] = {}
    for element in elements.values():
        attributes = element.get("attributes") or {}
        if not isinstance(attributes, dict):
            continue
        for key, value in attributes.items():
            if value in (None, ""):
                continue
            values.setdefault(str(key), []).append(value)
    total = max(1, len(elements))
    summaries = []
    for attribute, observed in values.items():
        normalized_values = list(dict.fromkeys(str(value) for value in observed))
        numeric_values: list[float] = []
        for value in observed:
            if isinstance(value, bool):
                numeric_values = []
                break
            try:
                numeric_values.append(float(value))
            except (TypeError, ValueError):
                numeric_values = []
                break
        semantic_category = any(
            marker in re.sub(r"[^a-z0-9]+", "_", attribute.casefold())
            for marker in {
                "type",
                "category",
                "class",
                "community",
                "modularity",
                "cluster",
                "group",
                "domain",
                "topic",
                "field",
                "section",
            }
        )
        summaries.append(
            {
                "attribute": attribute,
                "coverage": round(len(observed) / total, 4),
                "unique_count": len(normalized_values),
                "kind": "numeric" if numeric_values and not semantic_category else "categorical",
                "values": normalized_values[:20],
                "values_truncated": len(normalized_values) > 20,
                "minimum": min(numeric_values) if numeric_values else None,
                "maximum": max(numeric_values) if numeric_values else None,
            }
        )
    return sorted(
        summaries,
        key=lambda item: (-float(item["coverage"]), int(item["unique_count"]), item["attribute"]),
    )


def gephi_appearance_schema_summary(
    workspace_snapshot: dict[str, Any],
) -> dict[str, Any]:
    graph = normalize_graph_payload(workspace_snapshot)
    node_attributes = _appearance_attribute_summary(graph.get("nodes") or {})
    edge_attributes = _appearance_attribute_summary(graph.get("edges") or {})
    current = workspace_snapshot.get("appearance_configuration") or {}
    current_functions = []
    if isinstance(current, dict):
        for group in ("node_functions", "edge_functions"):
            for function in current.get(group) or []:
                if not isinstance(function, dict):
                    continue
                current_functions.append(
                    {
                        "element_type": function.get("element_type"),
                        "function_type": function.get("function_type"),
                        "attribute": function.get("attribute_id")
                        or function.get("attribute_title"),
                        "applied": function.get("applied"),
                    }
                )
    return {
        "node_count": graph.get("node_count", 0),
        "edge_count": graph.get("edge_count", 0),
        "node_attributes": node_attributes,
        "edge_attributes": edge_attributes,
        "current_appearance_functions": current_functions[:30],
    }


def _requested_appearance_attribute(
    request: str,
    summaries: list[dict[str, Any]],
) -> str:
    normalized = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", request.casefold())
    tokens = set(normalized.split())
    matches: list[tuple[int, str]] = []
    for summary in summaries:
        attribute = str(summary.get("attribute") or "")
        words = set(re.sub(r"[^a-z0-9]+", " ", attribute.casefold()).split())
        if not words:
            continue
        score = len(words & tokens)
        if attribute.casefold() in request.casefold():
            score += 5
        if score:
            matches.append((score, attribute))
    return max(matches)[1] if matches else ""


def _default_appearance_attribute(
    summaries: list[dict[str, Any]],
    *,
    element_type: str,
) -> str:
    priorities = (
        ["semantic_group", "domain", "topic", "field", "community", "modularity_class", "node_type", "type"]
        if element_type == "node"
        else ["edge_type", "citation_relation", "relation", "type"]
    )
    candidates = [
        item
        for item in summaries
        if item.get("kind") == "categorical"
        and float(item.get("coverage") or 0.0) >= 0.6
        and 2 <= int(item.get("unique_count") or 0) <= len(GEPHI_COLOR_PALETTE)
        and str(item.get("attribute") or "").casefold() not in GEPHI_LOW_PRIORITY_COLOR_ATTRIBUTES
    ]
    for preferred in priorities:
        for candidate in candidates:
            name = re.sub(
                r"[^a-z0-9]+",
                "_",
                str(candidate.get("attribute") or "").casefold(),
            ).strip("_")
            if preferred == name or preferred in name:
                return str(candidate["attribute"])
    return str(candidates[0]["attribute"]) if candidates else ""


def _valid_color_preferences(
    raw: Any,
    categories: list[str],
) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    valid = {}
    category_lookup = {value.casefold(): value for value in categories}
    for key, value in raw.items():
        matched = category_lookup.get(str(key).casefold())
        color = str(value or "").upper()
        if matched and re.fullmatch(r"#[0-9A-F]{6}", color):
            valid[matched] = color
    return valid


def _requested_category_colors(
    request: str,
    categories: list[str],
) -> dict[str, str]:
    normalized = request.casefold()
    color_occurrences: list[tuple[int, str]] = []
    for match in re.finditer(r"#[0-9a-f]{6}", normalized):
        color_occurrences.append((match.start(), match.group(0).upper()))
    for name, color in sorted(
        GEPHI_NAMED_COLORS.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        for match in re.finditer(re.escape(name), normalized):
            color_occurrences.append((match.start(), color))
    preferences: dict[str, str] = {}
    for category in categories:
        labels = {category.casefold(), category.casefold().replace("_", " ")}
        category_lower = category.casefold()
        if any(marker in category_lower for marker in {"paper", "science", "topic", "field"}):
            labels.update({"paper", "science", "论文", "科学"})
        if any(marker in category_lower for marker in {"patent", "cpc", "technology"}):
            labels.update({"patent", "technology", "专利", "技术"})
        positions = [
            match.start()
            for label in labels
            if label
            for match in re.finditer(re.escape(label), normalized)
        ]
        candidates = [
            (
                0 if color_position >= category_position else 1,
                abs(color_position - category_position),
                color,
            )
            for category_position in positions
            for color_position, color in color_occurrences
            if abs(color_position - category_position) <= 32
        ]
        if candidates:
            preferences[category] = min(candidates, key=lambda item: item[:2])[2]
    return preferences


def _color_descriptor(
    attribute: str,
    summaries: list[dict[str, Any]],
    preferences: Any,
    *,
    element_type: str,
) -> dict[str, Any] | None:
    summary = next(
        (item for item in summaries if str(item.get("attribute") or "") == attribute),
        None,
    )
    if not summary:
        return None
    if summary.get("kind") == "numeric":
        return {
            "mode": "ranking",
            "attribute": attribute,
            "minimum": float(summary.get("minimum") or 0.0),
            "maximum": float(summary.get("maximum") or 0.0),
            "min_rgba": _hex_to_signed_rgba("#D9EAF7" if element_type == "node" else "#D7DEE8", alpha=210),
            "max_rgba": _hex_to_signed_rgba("#005A8D" if element_type == "node" else "#343A46", alpha=235),
        }
    categories = [str(value) for value in summary.get("values") or []]
    if summary.get("values_truncated") or not (2 <= len(categories) <= len(GEPHI_COLOR_PALETTE)):
        return None
    preferred = _valid_color_preferences(preferences, categories)
    colors: dict[str, int] = {}
    used = set(preferred.values())
    palette = [color for color in GEPHI_COLOR_PALETTE if color not in used] + GEPHI_COLOR_PALETTE
    palette_index = 0
    for category in categories:
        color = preferred.get(category)
        if not color:
            color = palette[palette_index % len(palette)]
            palette_index += 1
        colors[category] = _hex_to_signed_rgba(
            color,
            alpha=245 if element_type == "node" else 205,
        )
    return {
        "mode": "partition",
        "attribute": attribute,
        "category_colors": colors,
        "default_rgba": _hex_to_signed_rgba("#9AA0A6", alpha=180),
    }


def build_gephi_appearance_plan(
    request: str,
    workspace_snapshot: dict[str, Any],
    *,
    use_llm: bool = True,
) -> dict[str, Any]:
    schema = gephi_appearance_schema_summary(workspace_snapshot)
    if _appearance_undo_request(request):
        return {
            "plan_id": f"GAP-{uuid4().hex[:12]}",
            "action": "undo",
            "request": request,
            "schema": schema,
            "source": "deterministic",
            "valid": True,
            "errors": [],
        }
    llm_plan: dict[str, Any] = {}
    llm_source = "not_used"
    if use_llm:
        candidate, llm_source = plan_gephi_appearance_with_claude(request, schema)
        if isinstance(candidate, dict):
            llm_plan = candidate
    node_summaries = schema["node_attributes"]
    edge_summaries = schema["edge_attributes"]
    normalized_request = " ".join(request.casefold().split())
    mentions_nodes = any(
        marker in normalized_request
        for marker in {"node", "nodes", "vertex", "vertices", "节点", "点的颜色"}
    )
    mentions_edges = any(marker in normalized_request for marker in {"edge", "edges", "link", "links", "边", "连线"})
    include_nodes = mentions_nodes or not mentions_edges
    include_edges = mentions_edges or not mentions_nodes
    explicit_node = _requested_appearance_attribute(request, node_summaries)
    explicit_edge = _requested_appearance_attribute(request, edge_summaries)
    llm_node = str(llm_plan.get("node_attribute") or "")
    llm_edge = str(llm_plan.get("edge_attribute") or "")
    available_nodes = {str(item["attribute"]) for item in node_summaries}
    available_edges = {str(item["attribute"]) for item in edge_summaries}
    node_attribute = (
        explicit_node
        or (llm_node if llm_node in available_nodes else "")
        or _default_appearance_attribute(node_summaries, element_type="node")
    ) if include_nodes else ""
    edge_attribute = (
        explicit_edge
        or (llm_edge if llm_edge in available_edges else "")
        or _default_appearance_attribute(edge_summaries, element_type="edge")
    ) if include_edges else ""
    node_descriptor = _color_descriptor(
        node_attribute,
        node_summaries,
        {
            **_valid_color_preferences(
                llm_plan.get("node_color_preferences"),
                next(
                    (
                        [str(value) for value in item.get("values") or []]
                        for item in node_summaries
                        if str(item.get("attribute") or "") == node_attribute
                    ),
                    [],
                ),
            ),
            **_requested_category_colors(
                request,
                next(
                    (
                        [str(value) for value in item.get("values") or []]
                        for item in node_summaries
                        if str(item.get("attribute") or "") == node_attribute
                    ),
                    [],
                ),
            ),
        },
        element_type="node",
    ) if node_attribute else None
    edge_descriptor = _color_descriptor(
        edge_attribute,
        edge_summaries,
        {
            **_valid_color_preferences(
                llm_plan.get("edge_color_preferences"),
                next(
                    (
                        [str(value) for value in item.get("values") or []]
                        for item in edge_summaries
                        if str(item.get("attribute") or "") == edge_attribute
                    ),
                    [],
                ),
            ),
            **_requested_category_colors(
                request,
                next(
                    (
                        [str(value) for value in item.get("values") or []]
                        for item in edge_summaries
                        if str(item.get("attribute") or "") == edge_attribute
                    ),
                    [],
                ),
            ),
        },
        element_type="edge",
    ) if edge_attribute else None
    if include_edges and not edge_descriptor and int(schema.get("edge_count") or 0) > 0:
        edge_descriptor = {
            "mode": "uniform",
            "attribute": "",
            "default_rgba": _hex_to_signed_rgba("#4B5563", alpha=205),
        }
    errors = []
    if include_nodes and not node_descriptor:
        errors.append("No suitable node coloring attribute is available. Run Modularity or specify an existing node attribute.")
    # Explicit column identifiers must not silently fall back to another attribute.
    for match in re.finditer(
        r"\b(?:by|based on|according to|using)\s+(?:(?:the|their|its)\s+)?"
        r"(?:`([^`]+)`|([a-zA-Z]\w*_\w+))", request,
        re.IGNORECASE,
    ):
        requested_column = match.group(1) or match.group(2)
        available = (available_nodes if include_nodes else set()) | (available_edges if include_edges else set())
        if requested_column.casefold() not in {attribute.casefold() for attribute in available}:
            errors.append(f"Requested coloring attribute '{requested_column}' is absent from the live graph schema.")
    return {
        "plan_id": f"GAP-{uuid4().hex[:12]}",
        "action": "apply",
        "request": request,
        "created_at": now(),
        "schema": schema,
        "node": node_descriptor,
        "edge": edge_descriptor,
        "source": llm_source if llm_plan else "deterministic_fallback",
        "llm_rationale": str(llm_plan.get("rationale") or ""),
        "valid": not errors,
        "errors": errors,
    }


def _verify_gephi_color_descriptor(
    descriptor: dict[str, Any] | None,
    elements: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if not descriptor:
        return {"checked": 0, "matched": 0, "status": "not_requested"}
    checked = 0
    matched = 0
    attribute = str(descriptor.get("attribute") or "")
    for element in elements.values():
        attributes = element.get("attributes") or {}
        value = attributes.get(attribute) if isinstance(attributes, dict) else None
        expected = None
        if descriptor.get("mode") == "partition":
            expected = (descriptor.get("category_colors") or {}).get(str(value))
            if expected is None:
                expected = descriptor.get("default_rgba")
        elif descriptor.get("mode") == "ranking":
            try:
                numeric_value = float(value)
                minimum = float(descriptor.get("minimum") or 0.0)
                maximum = float(descriptor.get("maximum") or minimum)
                ratio = 0.5 if maximum <= minimum else max(
                    0.0,
                    min(1.0, (numeric_value - minimum) / (maximum - minimum)),
                )
                left = int(descriptor.get("min_rgba") or 0) & 0xFFFFFFFF
                right = int(descriptor.get("max_rgba") or 0) & 0xFFFFFFFF
                channels = []
                for shift in (24, 16, 8, 0):
                    channels.append(
                        round(((left >> shift) & 0xFF) + (((right >> shift) & 0xFF) - ((left >> shift) & 0xFF)) * ratio)
                    )
                unsigned = (
                    (channels[0] << 24)
                    | (channels[1] << 16)
                    | (channels[2] << 8)
                    | channels[3]
                )
                expected = unsigned - (1 << 32) if unsigned >= (1 << 31) else unsigned
            except (TypeError, ValueError):
                expected = None
        if expected is None:
            continue
        checked += 1
        if _rgba_values_close(
            int(element.get("color_rgba") or 0),
            int(expected),
        ):
            matched += 1
    ratio = matched / checked if checked else 0.0
    return {
        "checked": checked,
        "matched": matched,
        "match_ratio": round(ratio, 4),
        "status": "verified" if checked and ratio >= 0.95 else "failed",
    }


def _rgba_values_close(left: int, right: int, tolerance: int = 2) -> bool:
    left_unsigned = int(left) & 0xFFFFFFFF
    right_unsigned = int(right) & 0xFFFFFFFF
    return all(
        abs(((left_unsigned >> shift) & 0xFF) - ((right_unsigned >> shift) & 0xFF))
        <= tolerance
        for shift in (24, 16, 8, 0)
    )


def _color_signatures_match(
    actual: dict[str, dict[str, int]],
    expected: dict[str, dict[str, int]],
) -> bool:
    if set(actual) != set(expected):
        return False
    for group in actual:
        if set(actual[group]) != set(expected[group]):
            return False
        if any(
            not _rgba_values_close(actual[group][item_id], expected[group][item_id])
            for item_id in actual[group]
        ):
            return False
    return True


def _gephi_color_signature(workspace_snapshot: dict[str, Any]) -> dict[str, dict[str, int]]:
    graph = normalize_graph_payload(workspace_snapshot)
    return {
        "nodes": {
            node_id: int(node.get("color_rgba") or 0)
            for node_id, node in (graph.get("nodes") or {}).items()
        },
        "edges": {
            edge_id: int(edge.get("color_rgba") or 0)
            for edge_id, edge in (graph.get("edges") or {}).items()
        },
    }


def execute_live_gephi_appearance_edit(
    request: str,
    *,
    use_llm: bool = True,
    timeout_seconds: float = GEPHI_LIVE_SNAPSHOT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    reconciliation = reconcile_active_gephi_session()
    if not reconciliation.get("active") and not read_active_gephi_session():
        return {"ok": False, "error": "No active Gephi live observation."}
    readiness = ensure_active_gephi_workspace_ready(timeout_seconds=1.0)
    if not readiness.get("ok"):
        return {
            "ok": False,
            "error": readiness.get("error") or "The Gephi graph import is not ready.",
            "readiness": readiness.get("readiness") or {},
        }
    before_checkpoint = capture_live_gephi_checkpoint(timeout_seconds=timeout_seconds)
    if not before_checkpoint.get("ok") or not before_checkpoint.get("live"):
        return {"ok": False, "error": before_checkpoint.get("error") or "A live Gephi checkpoint is unavailable."}
    session = before_checkpoint.get("session") or {}
    snapshot = session.get("workspace_snapshot") or {}
    before_color_signature = _gephi_color_signature(snapshot)
    plan = build_gephi_appearance_plan(request, snapshot, use_llm=use_llm)
    if (
        plan.get("action") == "apply"
        and not plan.get("node")
        and any("node coloring attribute" in str(error) for error in plan.get("errors") or [])
    ):
        active = read_active_gephi_session()
        if active:
            statistics_command_id = f"GCMD-{uuid4().hex[:12]}"
            _append_gephi_bridge_command(
                Path(str(active["command_path"])),
                {
                    "command_id": statistics_command_id,
                    "type": "run_statistics",
                    "payload": {"metrics": ["modularity"]},
                },
            )
            statistics_ack = _wait_for_gephi_command(
                active,
                statistics_command_id,
                timeout_seconds,
            )
            if statistics_ack and statistics_ack.get("type") == "command_completed":
                modularity_checkpoint = capture_live_gephi_checkpoint(
                    timeout_seconds=timeout_seconds,
                )
                if modularity_checkpoint.get("ok") and modularity_checkpoint.get("live"):
                    session = modularity_checkpoint.get("session") or session
                    snapshot = session.get("workspace_snapshot") or snapshot
                    plan = build_gephi_appearance_plan(
                        request,
                        snapshot,
                        use_llm=use_llm,
                    )
                    plan["derived_grouping"] = "modularity"
    if not plan.get("valid"):
        return {"ok": False, "error": " ".join(plan.get("errors") or []), "plan": plan}
    active = read_active_gephi_session()
    if not active:
        return {"ok": False, "error": "The Gephi session ended before the appearance edit was applied.", "plan": plan}
    command_id = f"GCMD-{uuid4().hex[:12]}"
    command_type = "undo_colors" if plan.get("action") == "undo" else "apply_colors"
    _append_gephi_bridge_command(
        Path(str(active["command_path"])),
        {
            "command_id": command_id,
            "type": command_type,
            "payload": {
                "plan_id": plan["plan_id"],
                "node": plan.get("node"),
                "edge": plan.get("edge"),
            },
        },
    )
    acknowledgment = _wait_for_gephi_command(active, command_id, timeout_seconds)
    if not acknowledgment or acknowledgment.get("type") != "command_completed":
        return {
            "ok": False,
            "error": str((acknowledgment or {}).get("message") or "Gephi did not acknowledge the appearance edit."),
            "plan": plan,
            "acknowledgment": acknowledgment,
        }
    after_checkpoint = capture_live_gephi_checkpoint(timeout_seconds=timeout_seconds)
    if not after_checkpoint.get("ok") or not after_checkpoint.get("live"):
        return {"ok": False, "error": after_checkpoint.get("error") or "Post-edit verification checkpoint failed.", "plan": plan}
    after_session = after_checkpoint.get("session") or session
    graph = normalize_graph_payload((after_session.get("workspace_snapshot") or {}))
    command_result = acknowledgment.get("result") or {}
    if plan.get("action") == "undo":
        prior_edits = session.get("appearance_edits") or []
        expected_signature = (
            (prior_edits[-1].get("before_color_signature") or {})
            if prior_edits and isinstance(prior_edits[-1], dict)
            else {}
        )
        actual_signature = _gephi_color_signature(
            after_session.get("workspace_snapshot") or {}
        )
        signature_matches = bool(expected_signature) and _color_signatures_match(
            actual_signature,
            expected_signature,
        )
        verification = {
            "status": "verified" if signature_matches else "failed",
            "restored_nodes": int(command_result.get("restored_nodes") or 0),
            "restored_edges": int(command_result.get("restored_edges") or 0),
            "color_signature_matches": signature_matches,
        }
    else:
        node_verification = _verify_gephi_color_descriptor(plan.get("node"), graph.get("nodes") or {})
        edge_verification = _verify_gephi_color_descriptor(plan.get("edge"), graph.get("edges") or {})
        statuses = {node_verification["status"], edge_verification["status"]} - {"not_requested"}
        verification = {
            "status": "verified" if statuses and statuses <= {"verified"} else "failed",
            "node": node_verification,
            "edge": edge_verification,
        }
    record = {
        "edit_id": f"GAE-{uuid4().hex[:12]}",
        "created_at": now(),
        "request": request,
        "plan": plan,
        "command_id": command_id,
        "command_result": command_result,
        "before_checkpoint_id": before_checkpoint.get("checkpoint_id"),
        "after_checkpoint_id": after_checkpoint.get("checkpoint_id"),
        "verification": verification,
        "before_color_signature": before_color_signature,
    }
    after_session.setdefault("appearance_edits", []).append(record)
    after_session["appearance_edits"] = after_session["appearance_edits"][-20:]
    persist_gephi_session_state(after_session)
    session_dir = Path(str(after_session.get("session_dir") or GEPHI_SESSION.parent))
    write_json(session_dir / f"{record['edit_id']}.json", record)
    return {
        "ok": verification.get("status") == "verified",
        "error": "" if verification.get("status") == "verified" else "Gephi acknowledged the edit, but the resulting colors could not be verified.",
        "record": record,
        "session": after_session,
    }


def _wait_for_gephi_command(
    active: dict[str, Any],
    command_id: str,
    timeout_seconds: float = GEPHI_LIVE_SNAPSHOT_TIMEOUT_SECONDS,
    *,
    cancel_event: threading.Event | None = None,
    cancel_path: Path | None = None,
    progress_callback: Callable[[float], None] | None = None,
) -> dict[str, Any] | None:
    bridge_path = Path(str(active.get("bridge_path") or ""))
    started = time.monotonic()
    deadline = started + max(0.0, timeout_seconds)
    cancellation_signaled = False
    while time.monotonic() <= deadline:
        elapsed = time.monotonic() - started
        if progress_callback is not None:
            progress_callback(elapsed)
        if (
            cancel_event is not None
            and cancel_event.is_set()
            and cancel_path is not None
            and not cancellation_signaled
        ):
            cancel_path.parent.mkdir(parents=True, exist_ok=True)
            cancel_path.write_text(now() + "\n", encoding="utf-8")
            cancellation_signaled = True
        for event in read_bridge_events(str(active.get("created_at") or ""), bridge_path):
            if str(event.get("command_id") or "") != command_id:
                continue
            if event.get("type") in {"command_completed", "command_failed"}:
                return event
        time.sleep(0.1)
    return None


def _materialize_active_gephi_session(
    active: dict[str, Any],
    *,
    capture_status: str,
    completion_reason: str,
    checkpoint_id: str = "",
) -> dict[str, Any]:
    session_id = str(active["session_id"])
    session_dir = Path(str(active["session_dir"]))
    target_path = Path(str(active["target"]))
    opened_target_path = Path(
        str(active.get("opened_target") or active["target"])
    )
    bridge_path = Path(str(active["bridge_path"]))
    workspace_snapshot_path = Path(str(active["workspace_snapshot_path"]))
    raw_events_path = Path(str(active["raw_events_path"]))
    output = Path(str(active.get("output") or absolute_path(GEPHI_SESSION)))
    extra_watch_paths = [
        Path(str(value)) for value in active.get("extra_watch_paths") or []
    ]
    before = read_json_object(Path(str(active["before_path"])))
    if capture_status == "live":
        after = {**before, "created_at": now()}
        diff = {
            "graphs_added": [],
            "graphs_removed": [],
            "graphs_changed": [],
            "exports_added": [],
            "exports_removed": [],
            "exports_changed": [],
        }
    else:
        after = snapshot_workspace(target_path, extra_watch_paths)
        diff = diff_snapshots(before, after)
    bridge_events = read_bridge_events(str(active.get("created_at") or ""), bridge_path)
    procedure_path = Path(str(active["procedure_state_path"]))
    procedure = evaluate_gephi_procedure_state(
        read_json_object(procedure_path),
        bridge_events,
    )
    write_json(procedure_path, procedure)
    handshake = active.get("bridge_handshake") or next(
        (event for event in bridge_events if event.get("type") == "bridge_started"),
        None,
    )
    capabilities = list((handshake or {}).get("capabilities") or [])
    mode = "gephi-bridge" if handshake else "artifact-only"
    canonical_events = canonicalize_gephi_events(
        bridge_events,
        [],
        session_id,
        target_path,
    )
    workspace_snapshot = read_json_object(workspace_snapshot_path)
    if capture_status == "live":
        readiness = dict(active.get("readiness") or {})
        readiness.update(
            {
                "status": "ready" if workspace_snapshot else readiness.get("status", "unknown"),
                "verified": bool(handshake and workspace_snapshot),
                "bridge_connected": bool(handshake),
                "workspace_node_count": int(workspace_snapshot.get("node_count") or 0),
                "workspace_edge_count": int(workspace_snapshot.get("edge_count") or 0),
                "reason": "Live checkpoint acknowledged by the Gephi bridge.",
            }
        )
    else:
        readiness = wait_for_gephi_readiness(
            bridge_path,
            workspace_snapshot_path,
            str(active.get("created_at") or ""),
            opened_target_path,
            timeout_seconds=0,
        )
    if handshake and not readiness.get("handshake"):
        readiness["handshake"] = handshake
        readiness["bridge_connected"] = True
    interaction_episodes = build_gephi_interaction_episodes(
        canonical_events,
        diff,
        finalize=capture_status != "live",
    )
    semantic_observations = build_gephi_semantic_observations(
        canonical_events,
        after,
        str(target_path),
        workspace_snapshot,
    )
    explicit_semantic_observations = [
        observation
        for observation in active.get("explicit_semantic_observations") or []
        if isinstance(observation, dict) and observation.get("form") == "explicit"
    ]
    semantic_observations = apply_explicit_precedence(
        [*semantic_observations, *explicit_semantic_observations]
    )
    semantic_observations = link_observations_to_episodes(
        semantic_observations,
        interaction_episodes,
    )
    capture_validation = validate_gephi_session_capture(
        handshake,
        bridge_events,
        workspace_snapshot,
        diff,
        procedure,
    )
    bridge_summary = summarize_bridge_events(bridge_events)
    summary = summarize_gephi_session(
        diff,
        active.get("generated_artifact"),
        bridge_summary,
    )
    if not handshake:
        summary["summary_lines"].append(
            "Artifact-only mode: unsaved GUI actions could not be captured."
        )
    elif workspace_snapshot:
        summary["summary_lines"].append(
            "Captured unsaved Gephi workspace state: "
            f"{workspace_snapshot.get('node_count', 0)} nodes, "
            f"{workspace_snapshot.get('edge_count', 0)} edges."
        )
    if capture_status == "live":
        if checkpoint_id:
            summary["summary_lines"].append(
                f"Live checkpoint {checkpoint_id} captured for task-conditioned analysis."
            )
        else:
            summary["summary_lines"].append(
                "Current continuous Gephi read-back materialized for task-conditioned analysis."
            )
    else:
        passed = sum(
            1
            for item in capture_validation["checks"]
            if item["status"] == "pass"
        )
        summary["summary_lines"].append(
            f"Gephi capture validation: {capture_validation['status']} "
            f"({passed} checks passed)."
        )
    summary["summary_lines"] = normalized_summary_lines(summary["summary_lines"])
    summary["event_count"] = len(summary["summary_lines"])
    captured_graph, _ = graph_for_gephi_readback(
        after,
        str(target_path),
        workspace_snapshot,
    )
    dataset = build_gephi_dataset_descriptor(
        target_path,
        captured_graph,
        label=str(active.get("note") or ""),
    )
    session = {
        "session_id": session_id,
        "session_dir": str(session_dir),
        "created_at": str(active.get("created_at") or ""),
        "capture_status": capture_status,
        "checkpoint_id": checkpoint_id,
        "finalized": capture_status == "finalized",
        "mode": mode,
        "capabilities": capabilities,
        "capture_model": {
            "app_event": "Direct Gephi lifecycle/property event.",
            "state_sample": "Periodic sampled application state, not a raw pointer gesture.",
            "app_state_diff": "Difference detected between sampled Gephi graph states.",
            "artifact_snapshot": "Saved graph/export artifact observed outside Gephi.",
        },
        "bridge_handshake": handshake,
        "readiness": readiness,
        "bridge_command_path": str(active.get("command_path") or ""),
        "procedure_state": procedure,
        "note": str(active.get("note") or ""),
        "target": str(target_path),
        "opened_target": str(opened_target_path),
        "initial_graph": active.get("initial_graph") or {},
        "dataset": dataset,
        "generated_artifact": active.get("generated_artifact"),
        "launch_detail": str(active.get("launch_detail") or ""),
        "watched_inputs": [str(path) for path in extra_watch_paths],
        "completion_reason": completion_reason,
        "summary": summary,
        "bridge_events": {
            "path": str(bridge_path),
            "event_count": bridge_summary["event_count"],
            "grouped_counts": {
                key: len(value) for key, value in bridge_summary["grouped"].items()
            },
            "events": bridge_events,
        },
        "raw_events_path": str(raw_events_path),
        "canonical_events": canonical_events,
        "workspace_snapshot_path": str(workspace_snapshot_path),
        "workspace_snapshot": workspace_snapshot,
        "semantic_observations": semantic_observations,
        "interaction_episodes": interaction_episodes,
        "capture_validation": capture_validation,
        "diff": diff,
        "task_state": active.get("task_state") or {},
        "grounding_corrections": active.get("grounding_corrections") or [],
        "grounded_conversation": active.get("grounded_conversation") or [],
        "appearance_edits": active.get("appearance_edits") or [],
        "layout_edits": active.get("layout_edits") or [],
        "statistics_runs": active.get("statistics_runs") or [],
        "node_size_edits": active.get("node_size_edits") or [],
        "visualization_edits": active.get("visualization_edits") or [],
        "visualization_seed_replays": active.get("visualization_seed_replays") or [],
        "transfer_completion": active.get("transfer_completion_notification") or {},
        "common_ground_state": active.get("common_ground_state") or {},
        "common_ground_versions": active.get("common_ground_versions") or [],
        "evidence_packages": active.get("evidence_packages") or [],
        "grounding_pipeline_runs": active.get("grounding_pipeline_runs") or [],
        "memory_path": str(GEPHI_MEMORY),
        "debug_path": str(GEPHI_DEBUG),
    }
    session["history_context"] = build_gephi_history_context(session)
    transfer_plan = active.get("prepared_transfer_plan")
    if isinstance(transfer_plan, dict) and transfer_plan:
        session["transfer_plan"] = transfer_plan
        session["transfer_plan_path"] = str(
            session_dir / f"{transfer_plan['transfer_plan_id']}.json"
        )
    refresh_gephi_common_ground(session)
    debug = {
        "created_at": now(),
        "session_started_at": str(active.get("created_at") or ""),
        "capture_status": capture_status,
        "checkpoint_id": checkpoint_id,
        "target": str(target_path),
        "opened_target": str(opened_target_path),
        "initial_graph": active.get("initial_graph") or {},
        "generated_artifact": active.get("generated_artifact"),
        "launch_detail": str(active.get("launch_detail") or ""),
        "before_path": str(active.get("before_path") or ""),
        "after_path": str(session_dir / "after.json"),
        "artifact_counts": {
            "before_graphs": len(before.get("graphs") or []),
            "after_graphs": len(after.get("graphs") or []),
            "before_exports": len(before.get("exports") or []),
            "after_exports": len(after.get("exports") or []),
        },
        "bridge_events": {
            "path": str(bridge_path),
            "summary": bridge_summary,
        },
        "workspace_snapshot_path": str(workspace_snapshot_path),
        "workspace_snapshot": {
            "captured": bool(workspace_snapshot),
            "node_count": int(workspace_snapshot.get("node_count") or 0),
            "edge_count": int(workspace_snapshot.get("edge_count") or 0),
            "selected_node_count": len(
                workspace_snapshot.get("selected_node_ids") or []
            ),
        },
        "readiness": readiness,
        "interaction_episode_count": len(interaction_episodes),
        "procedure_state": procedure,
        "capture_validation": capture_validation,
        "diff": diff,
    }
    if capture_status == "finalized":
        raw_events_path.write_text("", encoding="utf-8")
        for event in canonical_events:
            append_interaction_event(raw_events_path, event)
        write_json(session_dir / "after.json", after)
        write_json(session_dir / "artifact-diff.json", diff)
        write_json(
            session_dir / "semantic-readback.json",
            {
                "observations": semantic_observations,
                "interaction_episodes": interaction_episodes,
            },
        )
        write_json(
            session_dir / "interaction-episodes.json",
            {"episodes": interaction_episodes},
        )
        write_json(session_dir / "capture-validation.json", capture_validation)
        if session.get("transfer_plan"):
            write_json(
                Path(str(session["transfer_plan_path"])),
                session["transfer_plan"],
            )
        write_json(session_dir / "session.json", session)
        write_json(output, session)
        register_gephi_session(session)
        write_json(GEPHI_MEMORY, build_readable_memory(session))
        write_json(GEPHI_DEBUG, debug)
    sync_gephi_session_log(session)
    return session


def observe_gephi(
    target: str | Path,
    note: str = "",
    output: Path = GEPHI_SESSION,
    generated_artifact: dict[str, Any] | None = None,
    prepared_transfer_plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    session_started_at = now()
    session_id = f"gephi-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:8]}"
    session_dir = absolute_path(GEPHI_SESSIONS_DIR / session_id)
    session_dir.mkdir(parents=True, exist_ok=True)
    bridge_path = session_dir / "bridge-events.jsonl"
    command_path = session_dir / "bridge-commands.jsonl"
    workspace_snapshot_path = session_dir / "workspace-snapshot.json"
    raw_events_path = session_dir / "raw-events.jsonl"
    target_path = absolute_path(Path(target))
    initial_graph = prepare_plain_gephi_case_graph(target_path, session_dir)
    opened_target_path = Path(str(initial_graph["opened_target"]))
    extra_watch_paths = []
    if generated_artifact:
        for key in ("node_file", "edge_file"):
            value = generated_artifact.get(key)
            if value:
                extra_watch_paths.append(absolute_path(Path(str(value))))
    if opened_target_path != target_path:
        extra_watch_paths.append(opened_target_path)
    before = snapshot_workspace(target_path, extra_watch_paths)
    write_json(session_dir / "before.json", before)
    procedure = apply_gephi_case_visualization_defaults(
        build_gephi_execution_package(prepared_transfer_plan),
        target_path,
    )
    write_gephi_bridge_commands(command_path, {"commands": []})
    write_json(session_dir / "procedure-state.json", procedure)
    ok, launch_detail = open_gephi(opened_target_path, bridge_path, command_path)
    if not ok:
        return {"ok": False, "error": launch_detail, "output": str(output)}
    print(f"Gephi launched for: {target_path}")
    print("If Gephi shows an import report, confirm it to load the generated graph.")
    readiness = wait_for_gephi_readiness(
        bridge_path,
        workspace_snapshot_path,
        session_started_at,
        opened_target_path,
    )
    handshake = readiness.get("handshake")
    if readiness.get("verified"):
        write_gephi_bridge_commands(command_path, procedure)
        print(
            "Gephi workspace ready: "
            f"{readiness.get('workspace_node_count', 0)} nodes, "
            f"{readiness.get('workspace_edge_count', 0)} edges."
        )
        print(
            "The bridge will record selections, filters, layouts, appearance, "
            "and graph actions."
        )
    elif readiness.get("bridge_connected"):
        print(f"Gephi import is not ready yet: {readiness.get('reason', '')}")
        print(
            "The observation will continue, but no loaded graph is claimed "
            "until a non-empty workspace snapshot is captured."
        )

        def release_commands_when_ready() -> None:
            delayed_readiness = wait_for_gephi_readiness(
                bridge_path,
                workspace_snapshot_path,
                session_started_at,
                opened_target_path,
                timeout_seconds=600,
            )
            if delayed_readiness.get("verified"):
                write_gephi_bridge_commands(command_path, procedure)

        threading.Thread(
            target=release_commands_when_ready,
            name=f"{session_id}-readiness",
            daemon=True,
        ).start()
    else:
        print(f"Gephi readiness is unverified: {readiness.get('reason', '')}")
        print(
            "This session will retain artifact-level changes, but unsaved GUI "
            "state cannot be claimed as captured."
        )
    print("Edit the graph, run layouts, save/export if you want artifact diffs.")
    print("Done signal: close Gephi, or return here and press Enter.")
    completion_reason, monitor_timeline = monitor_until_done(
        opened_target_path,
        extra_watch_paths,
    )
    after = snapshot_workspace(target_path, extra_watch_paths)
    diff = diff_snapshots(before, after)
    bridge_events = read_bridge_events(session_started_at, bridge_path)
    procedure = evaluate_gephi_procedure_state(procedure, bridge_events)
    write_json(session_dir / "procedure-state.json", procedure)
    if handshake is None:
        handshake = next((event for event in bridge_events if event.get("type") == "bridge_started"), None)
    capabilities = list((handshake or {}).get("capabilities") or [])
    mode = "gephi-bridge" if handshake else "artifact-only"
    canonical_events = canonicalize_gephi_events(bridge_events, monitor_timeline, session_id, target_path)
    for event in canonical_events:
        append_interaction_event(raw_events_path, event)
    workspace_snapshot = read_json_object(workspace_snapshot_path)
    readiness = wait_for_gephi_readiness(
        bridge_path,
        workspace_snapshot_path,
        session_started_at,
        opened_target_path,
        timeout_seconds=0,
    )
    if handshake and not readiness.get("handshake"):
        readiness["handshake"] = handshake
        readiness["bridge_connected"] = True
    interaction_episodes = build_gephi_interaction_episodes(
        canonical_events,
        diff,
        finalize=True,
    )
    semantic_observations = build_gephi_semantic_observations(
        canonical_events,
        after,
        str(target_path),
        workspace_snapshot,
    )
    semantic_observations = link_observations_to_episodes(
        semantic_observations,
        interaction_episodes,
    )
    capture_validation = validate_gephi_session_capture(
        handshake,
        bridge_events,
        workspace_snapshot,
        diff,
        procedure,
    )
    bridge_summary = summarize_bridge_events(bridge_events)
    summary = summarize_gephi_session(diff, generated_artifact, bridge_summary)
    if not handshake:
        summary["summary_lines"].append(
            "Artifact-only mode: node selections, filters, and other unsaved GUI actions could not be captured."
        )
        summary["event_count"] = len(summary["summary_lines"])
    elif workspace_snapshot:
        summary["summary_lines"].append(
            f"Captured unsaved Gephi workspace state: {workspace_snapshot.get('node_count', 0)} nodes, "
            f"{workspace_snapshot.get('edge_count', 0)} edges."
        )
        summary["event_count"] = len(summary["summary_lines"])
    summary["summary_lines"].append(
        f"Gephi capture validation: {capture_validation['status']} "
        f"({sum(1 for item in capture_validation['checks'] if item['status'] == 'pass')} checks passed)."
    )
    summary["event_count"] = len(summary["summary_lines"])
    captured_graph, _ = graph_for_gephi_readback(
        after,
        str(target_path),
        workspace_snapshot,
    )
    dataset = build_gephi_dataset_descriptor(
        target_path,
        captured_graph,
        label=note,
    )
    session = {
        "session_id": session_id,
        "session_dir": str(session_dir),
        "created_at": session_started_at,
        "mode": mode,
        "capabilities": capabilities,
        "capture_model": {
            "app_event": "Direct Gephi lifecycle/property event.",
            "state_sample": "Periodic sampled application state, not a raw pointer gesture.",
            "app_state_diff": "Difference detected between sampled Gephi graph states.",
            "artifact_snapshot": "Saved graph/export artifact observed outside Gephi.",
        },
        "bridge_handshake": handshake,
        "readiness": readiness,
        "bridge_command_path": str(command_path),
        "procedure_state": procedure,
        "note": note,
        "target": str(target_path),
        "opened_target": str(opened_target_path),
        "initial_graph": initial_graph,
        "dataset": dataset,
        "generated_artifact": generated_artifact,
        "launch_detail": launch_detail,
        "watched_inputs": [str(path) for path in extra_watch_paths],
        "completion_reason": completion_reason,
        "summary": summary,
        "bridge_events": {
            "path": str(bridge_path),
            "event_count": bridge_summary["event_count"],
            "grouped_counts": {key: len(value) for key, value in bridge_summary["grouped"].items()},
            "events": bridge_events,
        },
        "raw_events_path": str(raw_events_path),
        "canonical_events": canonical_events,
        "workspace_snapshot_path": str(workspace_snapshot_path),
        "workspace_snapshot": workspace_snapshot,
        "semantic_observations": semantic_observations,
        "interaction_episodes": interaction_episodes,
        "capture_validation": capture_validation,
        "diff": diff,
        "task_state": {},
        "grounding_corrections": [],
        "grounded_conversation": [],
        "common_ground_state": {},
        "common_ground_versions": [],
        "evidence_packages": [],
        "grounding_pipeline_runs": [],
        "memory_path": str(GEPHI_MEMORY),
        "debug_path": str(GEPHI_DEBUG),
    }
    session["history_context"] = build_gephi_history_context(session)
    final_intent = classify_gephi_followup_intent(note, use_llm=True)
    final_transfer_plan = (
        build_gephi_transfer_plan(session, note, intent=final_intent)
        if final_intent.get("requires_reference_session")
        else None
    )
    if final_transfer_plan:
        session["transfer_plan"] = final_transfer_plan
        transfer_path = session_dir / f"{final_transfer_plan['transfer_plan_id']}.json"
        session["transfer_plan_path"] = str(transfer_path)
        write_json(transfer_path, final_transfer_plan)
    elif prepared_transfer_plan:
        session["transfer_plan"] = prepared_transfer_plan
        transfer_path = session_dir / f"{prepared_transfer_plan['transfer_plan_id']}.json"
        session["transfer_plan_path"] = str(transfer_path)
        write_json(transfer_path, prepared_transfer_plan)
    refresh_gephi_common_ground(session)
    debug = {
        "created_at": now(),
        "session_started_at": session_started_at,
        "target": str(target_path),
        "opened_target": str(opened_target_path),
        "initial_graph": initial_graph,
        "generated_artifact": generated_artifact,
        "launch_detail": launch_detail,
        "watched_inputs": [str(path) for path in extra_watch_paths],
        "before": before,
        "after": after,
        "monitor_timeline": monitor_timeline,
        "bridge_events": {
            "path": str(bridge_path),
            "summary": bridge_summary,
            "events": bridge_events,
        },
        "workspace_snapshot_path": str(workspace_snapshot_path),
        "workspace_snapshot": workspace_snapshot,
        "readiness": readiness,
        "interaction_episodes": interaction_episodes,
        "procedure_state": procedure,
        "capture_validation": capture_validation,
        "diff": diff,
    }
    write_json(session_dir / "after.json", after)
    write_json(session_dir / "artifact-diff.json", diff)
    write_json(
        session_dir / "semantic-readback.json",
        {"observations": semantic_observations, "interaction_episodes": interaction_episodes},
    )
    write_json(session_dir / "interaction-episodes.json", {"episodes": interaction_episodes})
    write_json(session_dir / "capture-validation.json", capture_validation)
    write_json(session_dir / "session.json", session)
    write_json(output, session)
    register_gephi_session(session)
    write_json(GEPHI_MEMORY, build_readable_memory(session))
    write_json(GEPHI_DEBUG, debug)
    sync_gephi_session_log(session)
    return {
        "ok": True,
        "output": str(output),
        "session_output": str(session_dir / "session.json"),
        "session_id": session_id,
        "mode": mode,
        "capabilities": capabilities,
        "capture_validation": capture_validation,
        "memory": str(GEPHI_MEMORY),
        "debug": str(GEPHI_DEBUG),
        "summary": summary,
        "diff": diff,
        "generated_artifact": generated_artifact,
        "dataset": dataset,
        "transfer_plan": session.get("transfer_plan"),
        "procedure_state": procedure,
        "history": str(GEPHI_HISTORY),
    }


def start_gephi_observation(
    target: str | Path,
    note: str = "",
    output: Path = GEPHI_SESSION,
    generated_artifact: dict[str, Any] | None = None,
    prepared_transfer_plan: dict[str, Any] | None = None,
    visualization_seed: int | None = None,
) -> dict[str, Any]:
    with _GEPHI_LIFECYCLE_LOCK:
        reconcile_active_gephi_session()
        existing = read_active_gephi_session()
        if existing:
            return {
                "ok": False,
                "error": (
                    "A Gephi live observation is already active for "
                    f"{existing.get('target', 'another dataset')}."
                ),
                "active_session": existing,
            }
        bridge_status = gephi_bridge_installation_status()
        if (
            not bridge_status.get("ok")
            and bridge_status.get("installed_version") == GEPHI_BRIDGE_VERSION
            and gephi_process_status() is not True
        ):
            bridge_status = repair_gephi_bridge_module_config()
        if not bridge_status.get("ok"):
            return {
                "ok": False,
                "setup_required": True,
                "bridge_status": bridge_status,
                "error": (
                    f"{bridge_status.get('reason', 'The Gephi bridge is not ready.')}\n"
                    f"{gephi_bridge_recovery_guidance()}"
                ),
            }
        if gephi_process_status() is True:
            return {
                "ok": False,
                "app_already_running": True,
                "error": (
                    "Gephi is already running outside the current observation. "
                    "Close it completely, then reopen the graph from the CLI so "
                    "the live bridge can attach to this session."
                ),
            }
        session_started_at = now()
        session_id = (
            f"gephi-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:8]}"
        )
        session_dir = absolute_path(GEPHI_SESSIONS_DIR / session_id)
        session_dir.mkdir(parents=True, exist_ok=True)
        bridge_path = session_dir / "bridge-events.jsonl"
        command_path = session_dir / "bridge-commands.jsonl"
        workspace_snapshot_path = session_dir / "workspace-snapshot.json"
        raw_events_path = session_dir / "raw-events.jsonl"
        heartbeat_path = session_dir / "bridge-heartbeat.json"
        target_path = absolute_path(Path(target))
        initial_graph = prepare_plain_gephi_case_graph(target_path, session_dir)
        opened_target_path = Path(str(initial_graph["opened_target"]))
        extra_watch_paths: list[Path] = []
        if generated_artifact:
            for key in ("node_file", "edge_file"):
                value = generated_artifact.get(key)
                if value:
                    extra_watch_paths.append(absolute_path(Path(str(value))))
        if opened_target_path != target_path:
            extra_watch_paths.append(opened_target_path)
        before = snapshot_workspace(target_path, extra_watch_paths)
        before_path = session_dir / "before.json"
        write_json(before_path, before)
        procedure = apply_gephi_case_visualization_defaults(
            build_gephi_execution_package(prepared_transfer_plan),
            target_path,
        )
        procedure_path = session_dir / "procedure-state.json"
        write_json(procedure_path, procedure)
        write_gephi_bridge_commands(command_path, {"commands": []})
        ok, launch_detail = open_gephi(
            opened_target_path,
            bridge_path,
            command_path,
        )
        if not ok:
            return {"ok": False, "error": launch_detail, "output": str(output)}
        active = {
            "schema_version": 1,
            "session_id": session_id,
            "session_dir": str(session_dir),
            "created_at": session_started_at,
            "status": "starting",
            "target": str(target_path),
            "opened_target": str(opened_target_path),
            "initial_graph": initial_graph,
            "note": note,
            "output": str(absolute_path(output)),
            "bridge_path": str(bridge_path),
            "command_path": str(command_path),
            "workspace_snapshot_path": str(workspace_snapshot_path),
            "heartbeat_path": str(heartbeat_path),
            "raw_events_path": str(raw_events_path),
            "before_path": str(before_path),
            "procedure_state_path": str(procedure_path),
            "extra_watch_paths": [str(path) for path in extra_watch_paths],
            "generated_artifact": generated_artifact,
            "prepared_transfer_plan": prepared_transfer_plan,
            "requested_visualization_seed": visualization_seed,
            "launch_detail": launch_detail,
            "checkpoint_count": 0,
        }
        _write_active_gephi_session(active)
        sync_gephi_session_log(active)
        readiness = wait_for_gephi_readiness(
            bridge_path,
            workspace_snapshot_path,
            session_started_at,
            opened_target_path,
        )
        active["readiness"] = readiness
        active["bridge_handshake"] = readiness.get("handshake")
        if readiness.get("verified"):
            active["readiness_verified_at"] = now()
        active["status"] = "active"
        if readiness.get("verified"):
            _record_gephi_transfer_baseline(active)
            _write_active_gephi_session(active)
            write_gephi_bridge_commands(command_path, procedure)
        else:
            def release_commands_when_ready() -> None:
                delayed = wait_for_gephi_readiness(
                    bridge_path,
                    workspace_snapshot_path,
                    session_started_at,
                    opened_target_path,
                    timeout_seconds=600,
                )
                if not delayed.get("verified"):
                    return
                with _GEPHI_LIFECYCLE_LOCK:
                    current = read_active_gephi_session()
                    if current and current.get("session_id") == session_id:
                        current["readiness"] = delayed
                        current["bridge_handshake"] = delayed.get("handshake")
                        current["readiness_verified_at"] = now()
                        _record_gephi_transfer_baseline(current)
                        _write_active_gephi_session(current)
                for command in procedure.get("commands") or []:
                    _append_gephi_bridge_command(command_path, command)
                case_metadata = gephi_case_metadata_for_path(target_path) or {}
                _queue_gephi_notification(
                    {
                        "type": "gephi_import_ready",
                        "session_id": session_id,
                        "dataset": str(
                            case_metadata.get("dataset_label")
                            or case_metadata.get("university")
                            or target_path.stem
                        ),
                        "node_count": int(
                            delayed.get("workspace_node_count") or 0
                        ),
                        "edge_count": int(
                            delayed.get("workspace_edge_count") or 0
                        ),
                    }
                )
                if visualization_seed is not None:
                    execute_live_gephi_visualization_seed(visualization_seed)

            threading.Thread(
                target=release_commands_when_ready,
                name=f"{session_id}-readiness",
                daemon=True,
            ).start()
        _write_active_gephi_session(active)
        seed_replay_result = None
        if visualization_seed is not None and readiness.get("verified"):
            seed_replay_result = execute_live_gephi_visualization_seed(
                visualization_seed
            )
        return {
            "ok": True,
            "active": True,
            "session_id": session_id,
            "session_dir": str(session_dir),
            "target": str(target_path),
            "mode": "gephi-bridge" if active.get("bridge_handshake") else "artifact-only",
            "readiness": readiness,
            "visualization_seed": visualization_seed,
            "visualization_seed_result": seed_replay_result,
            "output": str(output),
        }


def _gephi_local_timestamp(value: Any) -> float | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def materialize_fresh_active_gephi_readback(
    *,
    max_heartbeat_age_seconds: float = 3.5,
    snapshot_event_tolerance_seconds: float = 0.35,
) -> dict[str, Any]:
    """Use continuous bridge state when it is current, without a snapshot command."""
    active = read_active_gephi_session()
    if not active:
        return {"ok": False, "fresh": False, "reason": "no_active_session"}
    heartbeat_path = Path(str(active.get("heartbeat_path") or ""))
    if not heartbeat_path.exists():
        return {"ok": True, "fresh": False, "reason": "heartbeat_missing"}
    heartbeat_age = max(0.0, time.time() - heartbeat_path.stat().st_mtime)
    if heartbeat_age > max_heartbeat_age_seconds:
        return {
            "ok": True,
            "fresh": False,
            "reason": "heartbeat_stale",
            "heartbeat_age_seconds": round(heartbeat_age, 3),
        }
    snapshot_path = Path(str(active.get("workspace_snapshot_path") or ""))
    snapshot = read_json_object(snapshot_path)
    if not snapshot or int(snapshot.get("node_count") or 0) <= 0:
        return {"ok": True, "fresh": False, "reason": "snapshot_missing"}
    snapshot_time = _gephi_local_timestamp(snapshot.get("captured_at"))
    if snapshot_time is None:
        try:
            snapshot_time = snapshot_path.stat().st_mtime
        except OSError:
            return {"ok": True, "fresh": False, "reason": "snapshot_time_missing"}
    state_event_types = {
        "selection_changed",
        "citation_focus_locked",
        "citation_focus_switched",
        "citation_focus_unlocked",
        "filter_changed",
        "layout_selected",
        "layout_changed",
        "layout_run",
        "layout_stopped",
        "layout_position_changed",
        "appearance_node_changed",
        "appearance_edge_changed",
        "graph_topology_changed",
        "graph_labels_changed",
        "node_renamed",
        "workspace_selected",
        "command_completed",
        "command_failed",
    }
    bridge_events = read_bridge_events(
        str(active.get("created_at") or ""),
        Path(str(active.get("bridge_path") or "")),
    )
    newer_events = []
    for event in bridge_events:
        if str(event.get("type") or "") not in state_event_types:
            continue
        event_time = _gephi_local_timestamp(event.get("time"))
        if event_time is not None and event_time > snapshot_time + snapshot_event_tolerance_seconds:
            newer_events.append(str(event.get("type") or ""))
    if newer_events:
        return {
            "ok": True,
            "fresh": False,
            "reason": "snapshot_lags_events",
            "newer_event_types": sorted(set(newer_events)),
        }
    session = _materialize_active_gephi_session(
        active,
        capture_status="live",
        completion_reason="continuous_readback",
    )
    session["continuous_readback"] = {
        "source": "bridge_workspace_snapshot",
        "snapshot_captured_at": snapshot.get("captured_at"),
        "heartbeat_age_seconds": round(heartbeat_age, 3),
        "forced_checkpoint": False,
    }
    active["last_continuous_readback_at"] = now()
    _write_active_gephi_session(active)
    return {
        "ok": True,
        "fresh": True,
        "source": "continuous_readback",
        "session": session,
        "heartbeat_age_seconds": round(heartbeat_age, 3),
    }


def capture_live_gephi_checkpoint(
    *,
    timeout_seconds: float = GEPHI_LIVE_SNAPSHOT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    with _GEPHI_LIFECYCLE_LOCK:
        reconciled = reconcile_active_gephi_session()
        if reconciled.get("finalized"):
            return {
                "ok": True,
                "live": False,
                "finalized": True,
                "session": reconciled.get("session"),
            }
        active = read_active_gephi_session()
        if not active:
            return {"ok": False, "error": "No active Gephi live observation."}
        checkpoint_number = int(active.get("checkpoint_count") or 0) + 1
        checkpoint_id = f"GC-{checkpoint_number:04d}-{uuid4().hex[:6]}"
        command_id = f"GCMD-{uuid4().hex[:12]}"
        _append_gephi_bridge_command(
            Path(str(active["command_path"])),
            {
                "command_id": command_id,
                "type": "capture_snapshot",
                "payload": {"checkpoint_id": checkpoint_id},
            },
        )
        acknowledgment = _wait_for_gephi_command(
            active,
            command_id,
            timeout_seconds,
        )
        bridge_available = bool(active.get("bridge_handshake"))
        if bridge_available and (
            acknowledgment is None or acknowledgment.get("type") != "command_completed"
        ):
            reconciled_after_wait = reconcile_active_gephi_session()
            if reconciled_after_wait.get("finalized"):
                return {
                    "ok": True,
                    "live": False,
                    "finalized": True,
                    "session": reconciled_after_wait.get("session"),
                }
            return {
                "ok": False,
                "error": "Gephi did not acknowledge the live snapshot request.",
                "command_id": command_id,
                "acknowledgment": acknowledgment,
            }
        session = _materialize_active_gephi_session(
            active,
            capture_status="live",
            completion_reason="live_checkpoint",
            checkpoint_id=checkpoint_id,
        )
        checkpoint_dir = Path(str(active["session_dir"])) / "checkpoints"
        checkpoint_path = checkpoint_dir / f"{checkpoint_id}.json"
        write_json(checkpoint_path, session)
        write_json(Path(str(active.get("output") or GEPHI_SESSION)), session)
        active["checkpoint_count"] = checkpoint_number
        active["latest_checkpoint_id"] = checkpoint_id
        active["latest_checkpoint_path"] = str(checkpoint_path)
        active["last_snapshot_command_id"] = command_id
        _write_active_gephi_session(active)
        return {
            "ok": True,
            "live": True,
            "checkpoint_id": checkpoint_id,
            "checkpoint_path": str(checkpoint_path),
            "acknowledgment": acknowledgment,
            "session": session,
        }


def finalize_active_gephi_session(reason: str = "app_closed") -> dict[str, Any]:
    with _GEPHI_LIFECYCLE_LOCK:
        active = read_active_gephi_session()
        if not active:
            return {"ok": False, "error": "No active Gephi observation."}
        session = _materialize_active_gephi_session(
            active,
            capture_status="finalized",
            completion_reason=reason,
        )
        episode_counts = Counter(
            str(episode.get("activity_type") or "")
            for episode in session.get("interaction_episodes") or []
            if isinstance(episode, dict)
        )
        session_bridge_events = _session_bridge_events(session)
        layout_run_count = sum(
            str(event.get("type") or "") == "layout_run"
            and event.get("running") is not False
            for event in session_bridge_events
        )
        if not layout_run_count and any(
            str(event.get("type") or "").startswith("layout")
            for event in session_bridge_events
        ):
            layout_run_count = 1
        dataset = session.get("dataset") or {}
        case = dataset.get("case") or {}
        _clear_active_gephi_session()
        _queue_gephi_notification(
            {
                "type": "gephi_session_finalized",
                "session_id": session.get("session_id", ""),
                "dataset": dataset.get("label", ""),
                "case_role": case.get("case_role", ""),
                "reason": reason,
                "session_path": str(
                    Path(str(session.get("session_dir") or "")) / "session.json"
                ),
                "summary": {
                    "layout_episodes": int(layout_run_count),
                    "appearance_episodes": int(episode_counts["appearance_editing"]),
                    "selection_episodes": int(episode_counts["cluster_exploration"]),
                    "filter_episodes": int(episode_counts["filter_selection"]),
                    "analysis_turns": len(session.get("grounded_conversation") or []),
                },
            }
        )
        return {"ok": True, "finalized": True, "session": session}


def reconcile_active_gephi_session() -> dict[str, Any]:
    with _GEPHI_LIFECYCLE_LOCK:
        active = read_active_gephi_session()
        if not active:
            return {"ok": True, "active": False}
        bridge_events = read_bridge_events(
            str(active.get("created_at") or ""),
            Path(str(active.get("bridge_path") or "")),
        )
        _queue_gephi_transfer_completion_if_ready(active, bridge_events)
        latest_bridge_lifecycle = next(
            (
                event
                for event in reversed(bridge_events)
                if str(event.get("type") or "")
                in {"bridge_started", "bridge_stopped"}
            ),
            None,
        )
        heartbeat_path = Path(str(active.get("heartbeat_path") or ""))
        heartbeat_mtime: float | None = None
        heartbeat_age: float | None = None
        if heartbeat_path.exists():
            try:
                heartbeat_mtime = heartbeat_path.stat().st_mtime
                heartbeat_age = max(0.0, time.time() - heartbeat_mtime)
            except OSError:
                heartbeat_mtime = None
                heartbeat_age = None

        if latest_bridge_lifecycle and str(
            latest_bridge_lifecycle.get("type") or ""
        ) == "bridge_stopped":
            stopped_at = _gephi_local_timestamp(
                latest_bridge_lifecycle.get("time")
                or latest_bridge_lifecycle.get("created_at")
            )
            heartbeat_after_stop = bool(
                heartbeat_mtime is not None
                and stopped_at is not None
                and heartbeat_mtime > stopped_at
            )
            if not heartbeat_after_stop:
                return finalize_active_gephi_session("app_closed")

        # The bridge heartbeat is the authoritative liveness signal. Process
        # names and visible-window inspection vary across OS versions and app
        # launchers, so use those checks only after the bridge is stale.
        if (
            heartbeat_age is not None
            and heartbeat_age <= GEPHI_HEARTBEAT_STALE_SECONDS
        ):
            return {
                "ok": True,
                "active": True,
                "session_id": active.get("session_id"),
            }

        if heartbeat_age is not None:
            stale = heartbeat_age > GEPHI_HEARTBEAT_STALE_SECONDS
        else:
            try:
                started = datetime.fromisoformat(str(active.get("created_at") or ""))
                stale = (
                    datetime.now() - started
                ).total_seconds() > GEPHI_HEARTBEAT_STALE_SECONDS
            except ValueError:
                stale = False
        if stale:
            running = is_gephi_running()
            visible_window = (
                has_visible_gephi_window()
                if running is True
                else None
            )
            if running is False or (
                running is True and visible_window is False
            ):
                return finalize_active_gephi_session("bridge_disconnected")
        return {
            "ok": True,
            "active": True,
            "session_id": active.get("session_id"),
        }


def start_gephi_lifecycle_watcher(poll_seconds: float = 0.75) -> None:
    global _GEPHI_WATCHER_STARTED
    with _GEPHI_LIFECYCLE_LOCK:
        if _GEPHI_WATCHER_STARTED:
            return
        _GEPHI_WATCHER_STARTED = True

    def watch() -> None:
        while True:
            try:
                reconcile_active_gephi_session()
            except Exception:
                pass
            time.sleep(max(0.2, poll_seconds))

    threading.Thread(
        target=watch,
        name="gephi-lifecycle-watcher",
        daemon=True,
    ).start()


def read_gephi_session(path: Path = GEPHI_SESSION) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def persist_gephi_session_state(session: dict[str, Any]) -> None:
    """Persist case-local task/correction state without changing captured evidence."""
    write_json(GEPHI_SESSION, session)
    session_dir = Path(str(session.get("session_dir") or ""))
    if str(session_dir) not in {"", "."}:
        write_json(session_dir / "session.json", session)
    active = read_active_gephi_session()
    if active and str(active.get("session_id") or "") == str(session.get("session_id") or ""):
        active["task_state"] = session.get("task_state") or {}
        active["grounding_corrections"] = session.get("grounding_corrections") or []
        active["grounded_conversation"] = session.get("grounded_conversation") or []
        active["appearance_edits"] = session.get("appearance_edits") or []
        active["layout_edits"] = session.get("layout_edits") or []
        active["statistics_runs"] = session.get("statistics_runs") or []
        active["node_size_edits"] = session.get("node_size_edits") or []
        active["visualization_edits"] = session.get("visualization_edits") or []
        active["visualization_seed_replays"] = session.get(
            "visualization_seed_replays"
        ) or []
        active["transfer_completion_notification"] = session.get(
            "transfer_completion"
        ) or active.get("transfer_completion_notification") or {}
        active["common_ground_state"] = session.get("common_ground_state") or {}
        active["common_ground_versions"] = session.get("common_ground_versions") or []
        active["evidence_packages"] = session.get("evidence_packages") or []
        active["grounding_pipeline_runs"] = session.get("grounding_pipeline_runs") or []
        active["explicit_semantic_observations"] = [
            observation
            for observation in session.get("semantic_observations") or []
            if isinstance(observation, dict) and observation.get("form") == "explicit"
        ]
        _write_active_gephi_session(active)
    if session.get("capture_status") != "live":
        register_gephi_session(session)
    sync_gephi_session_log(session)


def render_gephi_context(session: dict[str, Any]) -> str:
    lines = ["Observed Gephi context:"]
    dataset = session.get("dataset") or {}
    if dataset:
        lines.append(
            f"Dataset: {dataset.get('label', '')} ({dataset.get('dataset_id', '')})"
        )
    generated = session.get("generated_artifact") or {}
    if generated:
        lines.append(
            f"Generated graph: {Path(str(generated.get('output', ''))).name} "
            f"({generated.get('node_count', 0)} nodes, {generated.get('edge_count', 0)} edges)"
        )
    summary_lines = session.get("summary", {}).get("summary_lines", [])
    for index, line in enumerate(summary_lines, start=1):
        lines.append(f"{index}. {line}")
    lines.append("")
    lines.append(f"Mode: {session.get('mode', '')}")
    readiness = session.get("readiness") or {}
    if readiness:
        lines.append(
            "Import readiness: "
            f"{readiness.get('status', 'unverified')} "
            f"({readiness.get('reason', '')})"
        )
    if session.get("workspace_snapshot"):
        snapshot = session["workspace_snapshot"]
        lines.append(
            f"Unsaved workspace snapshot: {snapshot.get('node_count', 0)} nodes, "
            f"{snapshot.get('edge_count', 0)} edges"
        )
    lines.append(f"Interaction episodes: {len(session.get('interaction_episodes', []))}")
    transfer_plan = session.get("transfer_plan") or {}
    if transfer_plan:
        intent = transfer_plan.get("followup_intent") or {}
        reference = transfer_plan.get("reference_dataset") or {}
        lines.append(
            "Historical grounding: "
            f"{intent.get('intent', '')} from "
            f"{reference.get('label') or reference.get('dataset_id') or 'no reference'} "
            f"({(transfer_plan.get('compatibility') or {}).get('status', '')})"
        )
    if session.get("capture_validation"):
        lines.append(f"Capture validation: {session['capture_validation'].get('status', '')}")
    lines.append(f"Target: {session.get('target', '')}")
    lines.append(f"Completion: {session.get('completion_reason', '')}")
    if session.get("memory_path"):
        lines.append(f"Memory: {session['memory_path']}")
    if session.get("debug_path"):
        lines.append(f"Debug: {session['debug_path']}")
    return "\n".join(lines)
