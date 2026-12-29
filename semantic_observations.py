"""Shared schema and precedence rules for semantic observations."""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Any


SEMANTIC_OBSERVATION_FORMS = {"descriptive", "explicit", "inferred"}


def observation_timestamp() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def semantic_observation(
    observation_id: str,
    form: str,
    content: str,
    *,
    entity_refs: list[str] | None = None,
    artifact_refs: list[str] | None = None,
    episode_ids: list[str] | None = None,
    event_ids: list[str] | None = None,
    source_basis: str,
    confidence: float,
    uncertainty: list[str] | None = None,
    derived_from: list[str] | None = None,
    created_at: str = "",
    supersedes: list[str] | None = None,
    alternatives: list[str] | None = None,
    **metadata: Any,
) -> dict[str, Any]:
    if form not in SEMANTIC_OBSERVATION_FORMS:
        raise ValueError(f"Unsupported semantic observation form: {form}")
    if form == "inferred" and not derived_from:
        raise ValueError("Inferred observations require derived_from provenance.")
    alternatives = list(dict.fromkeys(str(value) for value in alternatives or [] if value))
    uncertainty = list(dict.fromkeys(str(value) for value in uncertainty or alternatives if value))
    record = {
        "observation_id": str(observation_id),
        "form": form,
        "content": " ".join(str(content or "").split()),
        "entity_refs": list(dict.fromkeys(str(value) for value in entity_refs or [] if value)),
        "artifact_refs": list(dict.fromkeys(str(value) for value in artifact_refs or [] if value)),
        "episode_ids": list(dict.fromkeys(str(value) for value in episode_ids or [] if value)),
        "event_ids": list(dict.fromkeys(str(value) for value in event_ids or [] if value)),
        "source_basis": str(source_basis),
        "confidence": round(max(0.0, min(1.0, float(confidence))), 3),
        "uncertainty": uncertainty,
        "derived_from": list(dict.fromkeys(str(value) for value in derived_from or [] if value)),
        "created_at": str(created_at or observation_timestamp()),
        "supersedes": list(dict.fromkeys(str(value) for value in supersedes or [] if value)),
        "validity_status": str(metadata.pop("validity_status", "current")),
        **metadata,
    }
    if form == "inferred":
        record["alternatives"] = alternatives
    return record


def semantic_observation_text(observation: dict[str, Any]) -> str:
    return " ".join(
        str(value or "")
        for value in (
            observation.get("content"),
            observation.get("observed_fact"),
            observation.get("content_interpretation"),
            observation.get("structural_interpretation"),
            observation.get("claim"),
            observation.get("inferred_intent"),
            (observation.get("intent_inference") or {}).get("label")
            if isinstance(observation.get("intent_inference"), dict)
            else "",
        )
        if value
    )


def record_explicit_user_statement(
    observations: list[dict[str, Any]],
    statement: str,
    *,
    namespace: str,
    entity_refs: list[str] | None = None,
    created_at: str = "",
) -> list[dict[str, Any]]:
    """Record a user statement as explicit task evidence without duplicating it."""
    normalized = " ".join(str(statement or "").split())
    if not normalized:
        return observations
    digest = hashlib.sha1(
        f"{namespace}|{normalized}".encode("utf-8")
    ).hexdigest()[:12]
    observation = semantic_observation(
        f"US-{digest}",
        "explicit",
        normalized,
        entity_refs=entity_refs,
        source_basis="user_statement",
        confidence=1.0,
        created_at=created_at,
        observation_type="user_statement",
        semantic_role="task_request",
        origin="user",
    )
    retained = [
        item
        for item in observations
        if isinstance(item, dict)
        and item.get("observation_id") != observation["observation_id"]
    ]
    return apply_explicit_precedence([*retained, observation])


def apply_explicit_precedence(
    observations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Supersede conflicting inferred judgments with explicit human records."""
    records = [dict(observation) for observation in observations]
    inferred_by_entity: dict[str, list[dict[str, Any]]] = {}
    source_observations_by_annotation: dict[str, set[str]] = {}
    for observation in records:
        observation_id = str(observation.get("observation_id") or "")
        for ref in observation.get("evidence_refs") or []:
            if not isinstance(ref, dict):
                continue
            annotation_id = str(ref.get("annotation_id") or "")
            if annotation_id and observation_id:
                source_observations_by_annotation.setdefault(annotation_id, set()).add(
                    observation_id
                )
        if observation.get("form") != "inferred":
            continue
        if observation.get("semantic_role") != "evidence_use_judgment":
            continue
        for entity in observation.get("entity_refs") or []:
            inferred_by_entity.setdefault(str(entity), []).append(observation)
    for explicit in records:
        if explicit.get("form") != "explicit":
            continue
        if explicit.get("semantic_role") not in {"evidence_use_judgment", "grounding_correction"}:
            continue
        superseded = []
        target_id = str(explicit.get("target_observation_id") or "")
        candidates = []
        for entity in explicit.get("entity_refs") or []:
            candidates.extend(inferred_by_entity.get(str(entity), []))
        if target_id:
            candidates.extend(
                observation
                for observation in records
                if observation.get("form") == "inferred"
                and (
                    str(observation.get("observation_id") or "") == target_id
                    or target_id in (observation.get("derived_from") or [])
                )
            )
        target_annotation_id = str(explicit.get("target_annotation_id") or "")
        if target_annotation_id:
            source_ids = source_observations_by_annotation.get(
                target_annotation_id,
                set(),
            )
            candidates.extend(
                observation
                for observation in records
                if observation.get("form") == "inferred"
                and source_ids.intersection(observation.get("derived_from") or [])
            )
        for inferred in candidates:
            inferred_id = str(inferred.get("observation_id") or "")
            if not inferred_id or inferred_id in superseded:
                continue
            inferred["validity_status"] = "superseded"
            inferred["superseded_by"] = str(explicit.get("observation_id") or "")
            superseded.append(inferred_id)
        explicit["supersedes"] = list(
            dict.fromkeys([*(explicit.get("supersedes") or []), *superseded])
        )
    return records
