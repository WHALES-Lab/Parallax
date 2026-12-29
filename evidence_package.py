"""Shared evidence-package envelope for grounded agent operations."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Any


EVIDENCE_PACKAGE_SCHEMA_VERSION = "1.0"
DEFAULT_EVIDENCE_BUDGET = {
    "selected_observations": 80,
    "supporting_episodes": 40,
    "artifact_refs": 80,
    "raw_event_refs": 300,
    "evidence_relations": 200,
    "explicit_judgments": 80,
    "excluded_evidence": 200,
    "max_serialized_bytes": 750_000,
}


class EvidencePackageBudgetError(ValueError):
    """Raised when a package cannot be represented without silent evidence loss."""


def now() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def _dedupe_records(values: list[Any] | None) -> list[Any]:
    result: list[Any] = []
    seen: set[str] = set()
    for value in values or []:
        marker = json.dumps(value, sort_keys=True, ensure_ascii=True, default=str)
        if marker in seen:
            continue
        seen.add(marker)
        result.append(value)
    return result


def select_supporting_episodes(
    episodes: list[dict[str, Any]] | None,
    selected_observations: list[dict[str, Any]] | None,
    raw_event_refs: list[str] | None = None,
) -> list[dict[str, Any]]:
    episode_ids: set[str] = set()
    event_ids = {str(value) for value in raw_event_refs or [] if value}
    for observation in selected_observations or []:
        if not isinstance(observation, dict):
            continue
        episode_ids.update(
            str(value)
            for value in observation.get("episode_ids")
            or observation.get("episode_refs")
            or []
            if value
        )
        event_ids.update(
            str(value)
            for value in observation.get("event_ids")
            or observation.get("event_refs")
            or observation.get("evidence_event_ids")
            or []
            if value
        )
    selected = []
    for episode in episodes or []:
        if not isinstance(episode, dict):
            continue
        episode_id = str(episode.get("episode_id") or episode.get("id") or "")
        episode_events = {
            str(value) for value in episode.get("event_ids") or [] if value
        }
        if episode_id in episode_ids or bool(event_ids & episode_events):
            selected.append(episode)
    return selected


def build_evidence_package(
    *,
    case_id: str,
    session_id: str,
    task_state: dict[str, Any] | None,
    request: str,
    selected_observations: list[dict[str, Any]] | None,
    supporting_episodes: list[dict[str, Any]] | None,
    artifact_refs: list[Any] | None,
    raw_event_refs: list[Any] | None,
    evidence_relations: list[dict[str, Any]] | None,
    explicit_judgments: list[dict[str, Any]] | None,
    excluded_evidence: list[Any] | None,
    sufficiency: dict[str, Any] | None,
    provenance: dict[str, Any] | None,
    case_payload: dict[str, Any] | None,
    common_ground: dict[str, Any] | None,
    budget: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Build and validate a case-isolated common evidence envelope."""
    if case_id not in {"literature_review", "gephi"}:
        raise ValueError(f"Unsupported evidence-package case: {case_id}")
    if not session_id:
        raise ValueError("Evidence packages require a session_id")
    common_ground = common_ground if isinstance(common_ground, dict) else {}
    if common_ground and (
        str(common_ground.get("case_id") or "") != case_id
        or str(common_ground.get("session_id") or "") != session_id
    ):
        raise ValueError("Evidence package cannot reference cross-case common ground")
    selected = _dedupe_records(selected_observations)
    for observation in selected:
        observation_case = str(observation.get("case_id") or "") if isinstance(observation, dict) else ""
        if observation_case and observation_case != case_id:
            raise ValueError("Evidence package cannot combine observations across cases")

    limits = {**DEFAULT_EVIDENCE_BUDGET, **(budget or {})}
    fields = {
        "selected_observations": selected,
        "supporting_episodes": _dedupe_records(supporting_episodes),
        "artifact_refs": _dedupe_records(artifact_refs),
        "raw_event_refs": _dedupe_records(raw_event_refs),
        "evidence_relations": _dedupe_records(evidence_relations),
        "explicit_judgments": _dedupe_records(explicit_judgments),
        "excluded_evidence": _dedupe_records(excluded_evidence),
    }
    exceeded = {
        name: {"count": len(values), "limit": limits[name]}
        for name, values in fields.items()
        if name in limits and len(values) > limits[name]
    }
    if exceeded:
        raise EvidencePackageBudgetError(
            "Evidence package exceeds record budget: "
            + ", ".join(
                f"{name}={item['count']}>{item['limit']}"
                for name, item in exceeded.items()
            )
        )

    task_state = task_state if isinstance(task_state, dict) else {}
    package_basis = {
        "case_id": case_id,
        "session_id": session_id,
        "task_state_version": str(task_state.get("active_version_id") or ""),
        "request": " ".join(str(request or "").split()),
        "common_ground_id": str(common_ground.get("common_ground_id") or ""),
        "selected_observation_ids": [
            str(item.get("observation_id") or item.get("item_id") or "")
            for item in selected
            if isinstance(item, dict)
        ],
    }
    package_id = "EP-" + hashlib.sha1(
        json.dumps(package_basis, sort_keys=True, ensure_ascii=True).encode("utf-8")
    ).hexdigest()[:12]
    package = {
        "schema_version": EVIDENCE_PACKAGE_SCHEMA_VERSION,
        "package_id": package_id,
        "case_id": case_id,
        "session_id": session_id,
        "task_state_version": package_basis["task_state_version"],
        "request": package_basis["request"],
        **fields,
        "sufficiency": sufficiency or {},
        "provenance": {
            **(provenance or {}),
            "common_ground_id": package_basis["common_ground_id"],
            "common_ground_schema_version": common_ground.get("schema_version") or "",
        },
        "case_payload": case_payload or {},
        "created_at": now(),
    }
    serialized_bytes = len(
        json.dumps(package, sort_keys=True, ensure_ascii=True, default=str).encode("utf-8")
    )
    if serialized_bytes > limits["max_serialized_bytes"]:
        raise EvidencePackageBudgetError(
            f"Evidence package is {serialized_bytes} bytes; limit is "
            f"{limits['max_serialized_bytes']} bytes"
        )
    package["budget"] = {
        "limits": limits,
        "counts": {name: len(values) for name, values in fields.items()},
        "serialized_bytes": serialized_bytes,
        "within_budget": True,
    }
    return package


def record_evidence_package(container: dict[str, Any], package: dict[str, Any]) -> None:
    """Persist a compact package index without copying the full prompt payload."""
    record = {
        "package_id": package.get("package_id"),
        "schema_version": package.get("schema_version"),
        "case_id": package.get("case_id"),
        "session_id": package.get("session_id"),
        "task_state_version": package.get("task_state_version"),
        "common_ground_id": (package.get("provenance") or {}).get("common_ground_id"),
        "request": package.get("request"),
        "sufficiency_status": (package.get("sufficiency") or {}).get("status"),
        "counts": (package.get("budget") or {}).get("counts") or {},
        "created_at": package.get("created_at"),
    }
    records = [
        item
        for item in container.setdefault("evidence_packages", [])
        if isinstance(item, dict) and item.get("package_id") != record["package_id"]
    ]
    records.append(record)
    container["evidence_packages"] = records[-200:]
