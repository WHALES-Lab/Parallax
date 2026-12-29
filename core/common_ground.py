"""Versioned, case-local common-ground materialization.

Common ground is a derived view over task state, semantic observations, and
artifact state. It is deliberately not a second source of truth: every item
retains references to the records from which it was consolidated.
"""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import datetime
from typing import Any

from core.grounding_pipeline import canonical_task_relation


COMMON_GROUND_SCHEMA_VERSION = "1.0"
VALID_CASE_IDS = {"literature_review", "gephi"}


def now() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def _unique(values: list[Any]) -> list[Any]:
    result: list[Any] = []
    seen: set[str] = set()
    for value in values:
        marker = json.dumps(value, sort_keys=True, ensure_ascii=True, default=str)
        if marker in seen:
            continue
        seen.add(marker)
        result.append(value)
    return result


def _observation_form(observation: dict[str, Any]) -> str:
    form = str(observation.get("form") or "")
    if form in {"descriptive", "explicit", "inferred"}:
        return form
    basis = str(observation.get("source_basis") or "").lower()
    role = str(observation.get("semantic_role") or "").lower()
    if basis.startswith("user_") or role in {
        "annotation_evidence",
        "evidence_use_judgment",
        "grounding_correction",
        "task_request",
    }:
        return "explicit"
    if observation.get("observed_fact") and not (
        observation.get("structural_interpretation")
        or observation.get("inferred_intent")
    ):
        return "descriptive"
    return "inferred"


def _observation_item(observation: dict[str, Any]) -> dict[str, Any]:
    observation_id = str(observation.get("observation_id") or "")
    content = " ".join(
        str(
            observation.get("content")
            or observation.get("observed_fact")
            or observation.get("content_interpretation")
            or observation.get("structural_interpretation")
            or observation.get("claim")
            or ""
        ).split()
    )
    return {
        "item_id": observation_id,
        "content": content,
        "form": _observation_form(observation),
        "semantic_role": str(observation.get("semantic_role") or ""),
        "entity_refs": list(observation.get("entity_refs") or []),
        "artifact_refs": list(observation.get("artifact_refs") or []),
        "confidence": observation.get("confidence"),
        "validity_status": str(observation.get("validity_status") or "current"),
        "provenance_refs": _unique(
            [
                observation_id,
                *(observation.get("derived_from") or []),
                *(observation.get("episode_ids") or observation.get("episode_refs") or []),
                *(observation.get("event_ids") or observation.get("event_refs") or []),
                *(observation.get("artifact_refs") or []),
            ]
        ),
    }


def _conflict_key(observation: dict[str, Any]) -> tuple[str, tuple[str, ...]]:
    role = str(observation.get("semantic_role") or observation.get("observation_type") or "")
    entities = tuple(sorted(str(value) for value in observation.get("entity_refs") or []))
    return role, entities


def _artifact_key(state: dict[str, Any]) -> tuple[str, str]:
    return (
        str(state.get("state_type") or state.get("type") or "artifact_state"),
        str(state.get("entity_id") or state.get("artifact_id") or state.get("id") or ""),
    )


def _artifact_time(state: dict[str, Any]) -> str:
    return str(state.get("updated_at") or state.get("created_at") or "")


def _content_signature(state: dict[str, Any]) -> str:
    ignored = {
        "common_ground_id",
        "previous_common_ground_id",
        "updated_at",
        "content_hash",
    }
    payload = {key: value for key, value in state.items() if key not in ignored}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=True, default=str).encode("utf-8")
    ).hexdigest()


def update_common_ground(
    container: dict[str, Any],
    *,
    case_id: str,
    session_id: str,
    task_state: dict[str, Any] | None,
    observations: list[dict[str, Any]] | None,
    artifact_states: list[dict[str, Any]] | None = None,
    sufficiency: dict[str, Any] | None = None,
    active_entities: list[str] | None = None,
    selected_observation_ids: list[str] | None = None,
    extra_contradictions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Consolidate one immutable common-ground version into ``container``."""
    if case_id not in VALID_CASE_IDS:
        raise ValueError(f"Unsupported common-ground case: {case_id}")
    if not session_id:
        raise ValueError("Common ground requires a session_id")
    current = container.get("common_ground_state") or {}
    if current and (
        str(current.get("case_id") or "") != case_id
        or str(current.get("session_id") or "") != session_id
    ):
        raise ValueError("Common ground cannot combine evidence across cases or sessions")

    task_state = task_state if isinstance(task_state, dict) else {}
    observations = [item for item in observations or [] if isinstance(item, dict)]
    selected_ids = {str(value) for value in selected_observation_ids or [] if value}
    explicit_keys = {
        _conflict_key(item)
        for item in observations
        if _observation_form(item) == "explicit"
        and str(item.get("validity_status") or "current") == "current"
    }

    established: list[dict[str, Any]] = []
    explicit: list[dict[str, Any]] = []
    accepted: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    contradictions: list[dict[str, Any]] = copy.deepcopy(
        current.get("contradictions") or []
    )
    superseded: list[dict[str, Any]] = copy.deepcopy(
        current.get("superseded_items") or []
    )
    provenance_refs: list[str] = []

    for observation in observations:
        item = _observation_item(observation)
        observation_id = str(observation.get("observation_id") or "")
        form = item["form"]
        validity = item["validity_status"]
        provenance_refs.extend(item["provenance_refs"])
        raw_relation = str(
            observation.get("task_relation")
            or observation.get("semantic_relation")
            or ""
        )
        relation = canonical_task_relation(raw_relation)
        if validity == "superseded":
            superseded.append({**item, "reason": "superseded observation"})
            continue
        if (
            validity == "contradicted"
            or raw_relation == "contradictory"
            or item.get("stance") == "contradicts"
        ):
            contradictions.append({**item, "reason": "contradictory evidence"})
            continue
        provisional = validity == "uncertain" or bool(
            observation.get("provisional") or observation.get("uncertainty")
        )
        if provisional:
            unresolved.append(
                {
                    "question_id": f"UQ-{observation_id or len(unresolved) + 1}",
                    "content": item["content"],
                    "reason": "provisional evidence",
                    "observation_id": observation_id,
                    "confidence": observation.get("confidence"),
                    "alternatives": list(observation.get("alternatives") or []),
                    "provenance_refs": item["provenance_refs"],
                }
            )
        elif form == "descriptive":
            established.append(item)
        elif form == "explicit":
            explicit.append(item)
        elif form == "inferred":
            confidence = float(observation.get("confidence") or 0.0)
            ambiguous = bool(
                observation.get("uncertainty") or observation.get("alternatives")
            )
            conflicts_with_explicit = _conflict_key(observation) in explicit_keys
            if confidence >= 0.85 and not ambiguous and not conflicts_with_explicit:
                accepted.append(item)
            else:
                unresolved.append(
                    {
                        "question_id": f"UQ-{observation_id or len(unresolved) + 1}",
                        "content": item["content"],
                        "reason": (
                            "conflicts with explicit human evidence"
                            if conflicts_with_explicit
                            else "provisional or ambiguous inferred observation"
                        ),
                        "observation_id": observation_id,
                        "confidence": observation.get("confidence"),
                        "alternatives": list(observation.get("alternatives") or []),
                        "provenance_refs": item["provenance_refs"],
                    }
                )

    latest_artifacts: dict[tuple[str, str], dict[str, Any]] = {}
    older_artifacts: list[dict[str, Any]] = []
    for state in [item for item in artifact_states or [] if isinstance(item, dict)]:
        key = _artifact_key(state)
        previous = latest_artifacts.get(key)
        if previous is None or _artifact_time(state) >= _artifact_time(previous):
            if previous is not None:
                older_artifacts.append(previous)
            latest_artifacts[key] = copy.deepcopy(state)
        else:
            older_artifacts.append(copy.deepcopy(state))
    prior_artifacts = {
        _artifact_key(item): item
        for item in current.get("current_artifact_states", []) or []
        if isinstance(item, dict)
    }
    for key, previous in prior_artifacts.items():
        latest = latest_artifacts.get(key)
        if latest is not None and previous != latest:
            older_artifacts.append(
                {**copy.deepcopy(previous), "superseded_by": latest.get("state_id") or latest.get("id")}
            )
    for item in older_artifacts:
        superseded.append({**item, "reason": "newer artifact state available"})
    current_artifacts = list(latest_artifacts.values())
    for artifact in current_artifacts:
        provenance_refs.extend(artifact.get("provenance_refs") or [])

    frame = task_state.get("current_frame") or {}
    sufficiency = sufficiency if isinstance(sufficiency, dict) else {}
    resolved_requirements = {
        str(value)
        for value in [
            *(task_state.get("resolved_requirements") or []),
            *(sufficiency.get("satisfied_requirements") or []),
        ]
        if value
    }
    for requirement in task_state.get("unresolved_requirements") or []:
        if str(requirement) in resolved_requirements:
            continue
        unresolved.append(
            {
                "question_id": f"REQ-{hashlib.sha1(str(requirement).encode()).hexdigest()[:10]}",
                "content": str(requirement),
                "reason": "unresolved task requirement",
                "provenance_refs": [str(task_state.get("active_version_id") or "")],
            }
        )
    for requirement in [
        *(sufficiency.get("missing_requirements") or []),
        *(sufficiency.get("unresolved_facets") or []),
    ]:
        unresolved.append(
            {
                "question_id": f"GAP-{hashlib.sha1(str(requirement).encode()).hexdigest()[:10]}",
                "content": str(requirement),
                "reason": "evidence sufficiency gap",
                "provenance_refs": [str(task_state.get("active_version_id") or "")],
            }
        )
    contradictions.extend(copy.deepcopy(extra_contradictions or []))

    entities = [str(value) for value in active_entities or [] if value]
    entities.extend(str(value) for value in frame.get("scope_facets") or [] if value)
    for observation in observations:
        observation_id = str(observation.get("observation_id") or "")
        if selected_ids and observation_id not in selected_ids:
            continue
        entities.extend(str(value) for value in observation.get("entity_refs") or [] if value)

    candidate = {
        "schema_version": COMMON_GROUND_SCHEMA_VERSION,
        "case_id": case_id,
        "session_id": session_id,
        "task_state_version": str(task_state.get("active_version_id") or ""),
        "established_facts": _unique(established),
        "explicit_judgments": _unique(explicit),
        "accepted_interpretations": _unique(accepted),
        "current_artifact_states": _unique(current_artifacts),
        "active_entities": list(dict.fromkeys(entities)),
        "unresolved_questions": _unique(unresolved),
        "contradictions": _unique(contradictions),
        "superseded_items": _unique(superseded),
        "provenance_refs": list(dict.fromkeys(value for value in provenance_refs if value)),
        "precedence_policy": [
            "explicit_correction",
            "explicit_judgment",
            "descriptive_observation",
            "inferred_observation",
        ],
    }
    signature = _content_signature(candidate)
    if current and str(current.get("content_hash") or "") == signature:
        return current

    versions = [item for item in container.get("common_ground_versions") or [] if isinstance(item, dict)]
    version_number = len(versions) + 1
    candidate.update(
        {
            "common_ground_id": f"CG-{version_number:04d}",
            "previous_common_ground_id": str(current.get("common_ground_id") or ""),
            "updated_at": now(),
            "content_hash": signature,
        }
    )
    snapshot = copy.deepcopy(candidate)
    versions.append(snapshot)
    container["common_ground_versions"] = versions
    container["common_ground_state"] = snapshot
    return snapshot
