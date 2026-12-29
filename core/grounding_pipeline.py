"""Inspectable four-stage Ground pipeline shared by both case studies."""

from __future__ import annotations

import copy
import hashlib
from datetime import datetime
from typing import Any
from uuid import uuid4


GROUNDING_PIPELINE_SCHEMA_VERSION = "1.0"
GROUNDING_STAGE_SCHEMA_VERSION = "1.0"
GROUNDING_RELATION_SCHEMA_VERSION = "1.0"
TASK_EVIDENCE_RELATIONS = frozenset({"direct", "contextual", "unrelated"})
TASK_EVIDENCE_STANCES = frozenset({"neutral", "supports", "contradicts"})
LEGACY_RELATION_ALIASES = {
    "contradictory": "direct",
    "method_background": "contextual",
    "explicit_contextual": "contextual",
    "uncertain": "unrelated",
}
GROUNDING_STAGE_ORDER = (
    "task_frame",
    "task_evidence_relations",
    "grounding_selection",
    "sufficiency_and_evidence_package",
)


def now() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def _unique_strings(values: list[Any] | None) -> list[str]:
    return list(dict.fromkeys(str(value) for value in values or [] if value))


def _request_id(request: str) -> str:
    normalized = " ".join(str(request or "").split())
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:12]
    return f"REQ-{digest}"


def canonical_task_relation(value: Any) -> str:
    """Normalize current and legacy task-relation labels to the shared contract."""
    raw_relation = str(value or "unrelated")
    relation = LEGACY_RELATION_ALIASES.get(raw_relation, raw_relation)
    return relation if relation in TASK_EVIDENCE_RELATIONS else "unrelated"


def task_evidence_relation(
    *,
    evidence_id: str,
    relation: str,
    confidence: float,
    rationale: str,
    provenance_refs: list[str] | None = None,
    decision_mode: str = "deterministic",
    deterministic_decision: dict[str, Any] | None = None,
    llm_verification: dict[str, Any] | None = None,
    user_correction: dict[str, Any] | None = None,
    entity_refs: list[str] | None = None,
    artifact_refs: list[str] | None = None,
    **case_metadata: Any,
) -> dict[str, Any]:
    """Create one normalized relation between a task and candidate evidence."""
    raw_relation = str(relation or "unrelated")
    canonical_relation = canonical_task_relation(raw_relation)
    if raw_relation == "contradictory" and "stance" not in case_metadata:
        case_metadata["stance"] = "contradicts"
    if raw_relation == "uncertain" and "uncertainty" not in case_metadata:
        case_metadata["uncertainty"] = "relation unresolved"
    return {
        "schema_version": GROUNDING_RELATION_SCHEMA_VERSION,
        "relation_id": f"TER-{uuid4().hex[:12]}",
        "evidence_id": str(evidence_id),
        "relation": canonical_relation,
        "confidence": round(max(0.0, min(1.0, float(confidence or 0.0))), 3),
        "rationale": " ".join(str(rationale or "").split()),
        "decision_mode": str(decision_mode or "deterministic"),
        "deterministic_decision": copy.deepcopy(deterministic_decision or {}),
        "llm_verification": copy.deepcopy(llm_verification or {}),
        "user_correction": copy.deepcopy(user_correction or {}),
        "entity_refs": _unique_strings(entity_refs),
        "artifact_refs": _unique_strings(artifact_refs),
        "provenance_refs": _unique_strings(provenance_refs),
        **copy.deepcopy(case_metadata),
    }


def _stage(
    pipeline_id: str,
    name: str,
    *,
    input_ids: list[str],
    output: dict[str, Any],
    decision_mode: str,
    confidence: float,
    rationale: str,
    provenance: dict[str, Any],
    status: str = "completed",
) -> dict[str, Any]:
    return {
        "schema_version": GROUNDING_STAGE_SCHEMA_VERSION,
        "stage_id": f"{pipeline_id}:{name}",
        "stage": name,
        "status": status,
        "created_at": now(),
        "input_ids": _unique_strings(input_ids),
        "output": copy.deepcopy(output),
        "decision": {
            "mode": str(decision_mode or "deterministic"),
            "confidence": round(max(0.0, min(1.0, float(confidence or 0.0))), 3),
            "rationale": " ".join(str(rationale or "").split()),
        },
        "provenance": copy.deepcopy(provenance),
    }


def record_grounding_pipeline(
    container: dict[str, Any],
    *,
    case_id: str,
    session_id: str,
    task_state: dict[str, Any] | None,
    request: str,
    task_frame: dict[str, Any],
    relations: list[dict[str, Any]],
    candidate_evidence_ids: list[str],
    selected_evidence_ids: list[str],
    excluded_evidence: list[dict[str, Any]],
    selection_id: str,
    selection_confidence: float,
    selection_rationale: str,
    sufficiency: dict[str, Any],
    relation_decision_mode: str,
    relation_rationale: str,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist one ordered pipeline run; package materialization completes stage 4."""
    if case_id not in {"literature_review", "gephi"}:
        raise ValueError(f"Unsupported Ground pipeline case: {case_id}")
    if not session_id:
        raise ValueError("Ground pipeline requires a session_id")
    task_state = task_state if isinstance(task_state, dict) else {}
    pipeline_id = f"GP-{uuid4().hex[:12]}"
    request_id = _request_id(request)
    task_version = str(task_state.get("active_version_id") or "")
    relation_ids = [str(item.get("relation_id") or "") for item in relations]
    relation_confidence = (
        sum(float(item.get("confidence") or 0.0) for item in relations) / len(relations)
        if relations
        else 0.0
    )
    base_provenance = {
        "case_id": case_id,
        "session_id": session_id,
        "task_state_version": task_version,
        **copy.deepcopy(provenance or {}),
    }
    stages = [
        _stage(
            pipeline_id,
            "task_frame",
            input_ids=[request_id, task_version],
            output={"task_frame": task_frame},
            decision_mode=str(task_frame.get("analysis_source") or "deterministic"),
            confidence=float(task_frame.get("confidence") or 0.0),
            rationale=str(task_frame.get("rationale") or "Parsed the current request into a task frame."),
            provenance=base_provenance,
        ),
        _stage(
            pipeline_id,
            "task_evidence_relations",
            input_ids=[task_version, *candidate_evidence_ids],
            output={
                "relations": relations,
                "candidate_evidence_ids": _unique_strings(candidate_evidence_ids),
            },
            decision_mode=relation_decision_mode,
            confidence=relation_confidence,
            rationale=relation_rationale,
            provenance=base_provenance,
        ),
        _stage(
            pipeline_id,
            "grounding_selection",
            input_ids=[task_version, *relation_ids],
            output={
                "selection_id": selection_id,
                "selected_evidence_ids": _unique_strings(selected_evidence_ids),
                "excluded_evidence": copy.deepcopy(excluded_evidence),
            },
            decision_mode="deterministic_policy_over_relations",
            confidence=selection_confidence,
            rationale=selection_rationale,
            provenance=base_provenance,
        ),
        _stage(
            pipeline_id,
            "sufficiency_and_evidence_package",
            input_ids=[selection_id, *selected_evidence_ids],
            output={
                "sufficiency": copy.deepcopy(sufficiency),
                "evidence_package_id": "",
                "evidence_package_status": "pending",
            },
            decision_mode="deterministic_sufficiency_contract",
            confidence=1.0 if sufficiency.get("status") == "sufficient" else 0.75,
            rationale="Evaluate task-specific requirements before materializing the bounded Agent evidence package.",
            provenance=base_provenance,
            status="pending_package",
        ),
    ]
    run = {
        "schema_version": GROUNDING_PIPELINE_SCHEMA_VERSION,
        "pipeline_id": pipeline_id,
        "case_id": case_id,
        "session_id": session_id,
        "task_state_version": task_version,
        "request": " ".join(str(request or "").split()),
        "request_id": request_id,
        "selection_id": selection_id,
        "status": "awaiting_evidence_package",
        "created_at": now(),
        "stage_order": list(GROUNDING_STAGE_ORDER),
        "stages": stages,
    }
    records = [
        item
        for item in container.setdefault("grounding_pipeline_runs", [])
        if isinstance(item, dict) and item.get("pipeline_id") != pipeline_id
    ]
    records.append(run)
    container["grounding_pipeline_runs"] = records[-100:]
    return run


def attach_evidence_package(
    container: dict[str, Any],
    *,
    pipeline_id: str,
    package: dict[str, Any],
) -> dict[str, Any] | None:
    """Complete Stage 4 after the bounded EvidencePackage actually exists."""
    for run in reversed(container.get("grounding_pipeline_runs") or []):
        if not isinstance(run, dict) or str(run.get("pipeline_id") or "") != pipeline_id:
            continue
        if str(run.get("case_id") or "") != str(package.get("case_id") or ""):
            raise ValueError("Ground pipeline cannot attach a cross-case evidence package")
        stage = next(
            (
                item
                for item in run.get("stages") or []
                if item.get("stage") == "sufficiency_and_evidence_package"
            ),
            None,
        )
        if not isinstance(stage, dict):
            raise ValueError("Ground pipeline has no Stage 4 record")
        stage["status"] = "completed"
        stage["completed_at"] = now()
        stage.setdefault("output", {})["evidence_package_id"] = str(
            package.get("package_id") or ""
        )
        stage["output"]["evidence_package_status"] = "materialized"
        stage["output"]["evidence_package_budget"] = copy.deepcopy(
            package.get("budget") or {}
        )
        stage.setdefault("provenance", {})["common_ground_id"] = str(
            (package.get("provenance") or {}).get("common_ground_id") or ""
        )
        run["status"] = "completed"
        run["completed_at"] = now()
        run["evidence_package_id"] = str(package.get("package_id") or "")
        return run
    return None


def grounding_pipeline_relations(
    container: dict[str, Any],
    pipeline_id: str,
) -> list[dict[str, Any]]:
    for run in reversed(container.get("grounding_pipeline_runs") or []):
        if not isinstance(run, dict) or str(run.get("pipeline_id") or "") != pipeline_id:
            continue
        stage = next(
            (
                item
                for item in run.get("stages") or []
                if isinstance(item, dict) and item.get("stage") == "task_evidence_relations"
            ),
            {},
        )
        return copy.deepcopy((stage.get("output") or {}).get("relations") or [])
    return []


def validate_grounding_pipeline(run: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if run.get("schema_version") != GROUNDING_PIPELINE_SCHEMA_VERSION:
        errors.append("unsupported pipeline schema version")
    stages = [item for item in run.get("stages") or [] if isinstance(item, dict)]
    names = [str(item.get("stage") or "") for item in stages]
    if names != list(GROUNDING_STAGE_ORDER):
        errors.append("Ground stages are missing or out of order")
    for stage in stages:
        for field in ("input_ids", "output", "decision", "provenance", "schema_version"):
            if field not in stage:
                errors.append(f"{stage.get('stage')}: missing {field}")
    return errors
