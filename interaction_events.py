"""Canonical interaction-event helpers shared across observed applications."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4


INTERACTION_SCHEMA_VERSION = 1

RECORD_KINDS = {
    "interaction",
    "artifact_state",
    "lifecycle",
    "agent_action",
}

ACTORS = {"human", "agent", "system"}

ENVELOPE_FIELDS = {
    "schema_version",
    "event_id",
    "record_kind",
    "case_id",
    "session_id",
    "review_id",
    "app",
    "actor",
    "source",
    "action",
    "object_type",
    "object_id",
    "artifact_type",
    "artifact_id",
    "artifact_refs",
    "capture_level",
    "timestamp",
    "before_state",
    "after_state",
    "payload",
}

LIFECYCLE_ACTIONS = {
    "app_closed",
    "app_started",
    "bridge_started",
    "bridge_stopped",
    "bridge_warning",
    "episode_finalized",
    "episode_started",
    "gephi_session_finalized",
    "session_finalized",
    "session_started",
}

ARTIFACT_STATE_ACTIONS = {
    "annotation_added",
    "annotation_removed",
    "annotation_updated",
    "file_changed",
    "file_seen",
    "paper_added",
    "paper_removed",
    "paper_updated",
    "paper_upserted",
    "snapshot",
}


def now() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def _normalized_source(value: str) -> str:
    return str(value or "").strip().lower().replace("_", "-")


def infer_event_app(source: str) -> str:
    """Map adapter-specific source names to a stable application vocabulary."""
    normalized = _normalized_source(source)
    if "gephi" in normalized:
        return "gephi"
    if "zotero" in normalized:
        return "zotero"
    if normalized == "pdf" or "pdf-reader" in normalized:
        return "pdf"
    if normalized in {"web", "browser", "chrome", "playwright"} or "browser" in normalized:
        return "browser"
    if normalized in {"cli", "command-line"}:
        return "cli"
    return normalized


def infer_event_actor(event: dict[str, Any], source: str, action: str) -> str:
    """Infer who caused a record while allowing adapters to state it explicitly."""
    explicit = str(event.get("actor") or "").strip().lower()
    if explicit == "user":
        explicit = "human"
    if explicit in ACTORS:
        return explicit
    normalized_source = _normalized_source(source)
    if event.get("command_id") or action in {"command_completed", "command_failed"}:
        return "agent"
    if "monitor" in normalized_source or action in LIFECYCLE_ACTIONS:
        return "system"
    if infer_event_app(source) in {"browser", "zotero", "pdf", "gephi"}:
        return "human"
    return "system"


def infer_record_kind(event: dict[str, Any], source: str, action: str, actor: str) -> str:
    explicit = str(event.get("record_kind") or "").strip().lower()
    if explicit in RECORD_KINDS:
        return explicit
    if action in LIFECYCLE_ACTIONS or action.endswith(("_started", "_stopped", "_finalized")):
        return "lifecycle"
    if actor == "agent" or event.get("command_id"):
        return "agent_action"
    if action in ARTIFACT_STATE_ACTIONS or "monitor" in _normalized_source(source):
        return "artifact_state"
    return "interaction"


def _state_value(event: dict[str, Any], canonical_key: str, legacy_key: str) -> dict[str, Any]:
    value = event.get(canonical_key)
    if not isinstance(value, dict):
        value = event.get(legacy_key)
    return dict(value) if isinstance(value, dict) else {}


def _string_list(values: Any) -> list[str]:
    if isinstance(values, (str, Path)):
        values = [values]
    if not isinstance(values, (list, tuple, set)):
        return []
    return [str(value) for value in values if str(value)]


def _schema_version(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return INTERACTION_SCHEMA_VERSION


def canonical_interaction_event(
    event: dict[str, Any],
    *,
    source: str,
    case_id: str = "",
    session_id: str = "",
    review_id: str = "",
    app: str = "",
    actor: str = "",
    record_kind: str = "",
    capture_level: str = "raw",
    object_type: str = "",
    object_id: str = "",
    artifact_type: str = "",
    artifact_id: str = "",
    artifact_refs: list[str] | None = None,
    before_state: dict[str, Any] | None = None,
    after_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Wrap a source event without removing its backward-compatible fields.

    Source adapters retain their original fields at the top level and in
    ``payload``. The stable envelope lets shared episode and grounding code
    inspect events without depending on application-specific event contracts.
    """
    original = dict(event)
    action = str(original.get("action") or original.get("type") or "observed")
    timestamp = str(original.get("timestamp") or original.get("time") or now())
    resolved_source = str(original.get("source") or source)
    resolved_app = str(original.get("app") or app or infer_event_app(resolved_source))
    resolved_actor = str(original.get("actor") or actor or "").strip().lower()
    if resolved_actor == "user":
        resolved_actor = "human"
    if resolved_actor not in ACTORS:
        resolved_actor = infer_event_actor(original, resolved_source, action)
    resolved_record_kind = str(original.get("record_kind") or record_kind or "").strip().lower()
    if resolved_record_kind not in RECORD_KINDS:
        resolved_record_kind = infer_record_kind(
            original,
            resolved_source,
            action,
            resolved_actor,
        )
    derived_payload = {
        key: value
        for key, value in original.items()
        if key not in ENVELOPE_FIELDS
    }
    explicit_payload = original.get("payload") if isinstance(original.get("payload"), dict) else {}
    payload = {**derived_payload, **explicit_payload}
    resolved_before_state = (
        dict(before_state)
        if isinstance(before_state, dict)
        else _state_value(original, "before_state", "before")
    )
    resolved_after_state = (
        dict(after_state)
        if isinstance(after_state, dict)
        else _state_value(original, "after_state", "after")
    )
    return {
        **original,
        "schema_version": _schema_version(
            original.get("schema_version") or INTERACTION_SCHEMA_VERSION
        ),
        "event_id": str(original.get("event_id") or f"E-{uuid4().hex}"),
        "record_kind": resolved_record_kind,
        "case_id": str(original.get("case_id") or case_id),
        "session_id": str(original.get("session_id") or session_id),
        "review_id": str(original.get("review_id") or review_id),
        "app": resolved_app,
        "actor": resolved_actor,
        "source": resolved_source,
        "action": action,
        "object_type": str(original.get("object_type") or object_type),
        "object_id": str(original.get("object_id") or object_id),
        "artifact_type": str(original.get("artifact_type") or artifact_type),
        "artifact_id": str(original.get("artifact_id") or artifact_id),
        "artifact_refs": _string_list(original.get("artifact_refs") or artifact_refs or []),
        "capture_level": str(original.get("capture_level") or capture_level),
        "timestamp": timestamp,
        "before_state": resolved_before_state,
        "after_state": resolved_after_state,
        "payload": payload,
    }


def append_interaction_event(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=True) + "\n")
