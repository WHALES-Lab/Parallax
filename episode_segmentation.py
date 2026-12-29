"""Contextual, intent-free segmentation of canonical interaction events."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Iterable


LIFECYCLE_ACTIONS = {
    "app_closed",
    "app_started",
    "bridge_started",
    "bridge_stopped",
    "episode_finalized",
    "episode_started",
    "session_finalized",
    "session_started",
    "workspace_closed",
    "workspace_opened",
}


def parsed_timestamp(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None


def seconds_between(first: dict[str, Any], second: dict[str, Any]) -> float | None:
    first_time = parsed_timestamp(first.get("timestamp"))
    second_time = parsed_timestamp(second.get("timestamp"))
    if not first_time or not second_time:
        return None
    try:
        return abs((second_time - first_time).total_seconds())
    except TypeError:
        return None


def selection_similarity(first: Iterable[Any], second: Iterable[Any]) -> float:
    left = {str(value) for value in first if str(value)}
    right = {str(value) for value in second if str(value)}
    if not left and not right:
        return 1.0
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def inherit_pending_identities(contexts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach unidentified adjacent events only when their context is unambiguous."""
    resolved = [dict(context) for context in contexts]
    for index, context in enumerate(resolved):
        if context.get("identity") or not context.get("identity_scope"):
            continue
        previous_identity = ""
        next_identity = ""
        for candidate in reversed(resolved[:index]):
            if candidate.get("standalone") or candidate.get("session_id") != context.get("session_id"):
                break
            if candidate.get("operation_family") != context.get("operation_family"):
                break
            if candidate.get("identity"):
                previous_identity = str(candidate["identity"])
                break
        for candidate in resolved[index + 1 :]:
            if candidate.get("standalone") or candidate.get("session_id") != context.get("session_id"):
                break
            if candidate.get("operation_family") != context.get("operation_family"):
                break
            if candidate.get("identity"):
                next_identity = str(candidate["identity"])
                break
        inherited = ""
        if previous_identity and next_identity and previous_identity == next_identity:
            inherited = previous_identity
        elif previous_identity and not next_identity:
            inherited = previous_identity
        elif next_identity and not previous_identity:
            inherited = next_identity
        if inherited:
            context["identity"] = inherited
            context["identity_status"] = "inherited_from_adjacent_context"
    previous_identity = ""
    previous_key: tuple[str, str, str] | None = None
    for context in resolved:
        key = (
            str(context.get("session_id") or ""),
            str(context.get("operation_family") or ""),
            str(context.get("identity_scope") or ""),
        )
        if context.get("standalone") or key != previous_key:
            previous_identity = ""
        context["previous_known_identity"] = previous_identity
        if context.get("identity"):
            previous_identity = str(context["identity"])
        previous_key = key
    return resolved


def _external_boundary_crossed(
    previous: dict[str, Any],
    current: dict[str, Any],
    boundary_times: list[datetime],
) -> bool:
    previous_time = parsed_timestamp(previous.get("timestamp"))
    current_time = parsed_timestamp(current.get("timestamp"))
    if not previous_time or not current_time:
        return False
    try:
        start, end = sorted((previous_time, current_time))
        return any(start < boundary <= end for boundary in boundary_times)
    except TypeError:
        return False


def _boundary_decision(
    previous: dict[str, Any],
    current: dict[str, Any],
    *,
    compatible_families: set[frozenset[str]],
    temporal_gap_seconds: float,
    selection_similarity_threshold: float,
    boundary_times: list[datetime],
) -> tuple[bool, str, list[str], int]:
    reasons: list[str] = []
    hard = False
    previous_action = str(previous.get("action") or "")
    current_action = str(current.get("action") or "")
    previous_family = str(previous.get("operation_family") or "unknown")
    current_family = str(current.get("operation_family") or "unknown")
    if previous.get("standalone") or current.get("standalone"):
        hard = True
        reasons.append("standalone_lifecycle_or_checkpoint")
    previous_session = str(previous.get("session_id") or "")
    current_session = str(current.get("session_id") or "")
    if previous_session and current_session and previous_session != current_session:
        hard = True
        reasons.append("session_changed")
    previous_stage = str(previous.get("workflow_stage") or "")
    current_stage = str(current.get("workflow_stage") or "")
    if previous_stage and current_stage and previous_stage != current_stage:
        hard = True
        reasons.append("workflow_stage_changed")
    previous_workspace = str(previous.get("workspace") or "")
    current_workspace = str(current.get("workspace") or "")
    if previous_workspace and current_workspace and previous_workspace != current_workspace:
        hard = True
        reasons.append("workspace_changed")
    previous_identity = str(
        previous.get("identity")
        or current.get("previous_known_identity")
        or ""
    )
    current_identity = str(current.get("identity") or "")
    same_identity_scope = (
        previous.get("identity_scope")
        and previous.get("identity_scope") == current.get("identity_scope")
    )
    if (
        same_identity_scope
        and previous.get("identity_hard_boundary")
        and current.get("identity_hard_boundary")
        and previous_identity
        and current_identity
        and previous_identity != current_identity
    ):
        hard = True
        reasons.append(f"{previous.get('identity_scope')}_changed")
    comparison_selection_ids = (
        current.get("previous_stable_selection_ids")
        or previous.get("selection_ids")
        or []
    )
    if (
        current.get("selection_stable")
        and comparison_selection_ids
        and current.get("selection_ids")
        and selection_similarity(
            comparison_selection_ids,
            current.get("selection_ids") or [],
        )
        < selection_similarity_threshold
    ):
        hard = True
        reasons.append("stable_selection_changed")
    if _external_boundary_crossed(previous, current, boundary_times):
        hard = True
        reasons.append("explicit_checkpoint")
    known_family_transition = (
        previous_family not in {"", "unknown", "lifecycle"}
        and current_family not in {"", "unknown", "lifecycle"}
        and previous_family != current_family
    )
    compatible = frozenset((previous_family, current_family)) in compatible_families
    if known_family_transition and not compatible:
        hard = True
        reasons.append("operation_family_changed")
    if hard:
        return True, "hard", list(dict.fromkeys(reasons)), 100

    score = 0
    gap = seconds_between(previous, current)
    if gap is not None and gap > temporal_gap_seconds:
        score += 2
        reasons.append("temporal_gap")
        if gap > temporal_gap_seconds * 3:
            score += 2
            reasons.append("extended_temporal_gap")
    if known_family_transition:
        score += 3
        reasons.append("operation_family_changed")
    if same_identity_scope and previous_identity and current_identity:
        if previous_identity != current_identity:
            score += 4
            reasons.append(f"{previous.get('identity_scope')}_changed")
        else:
            score -= 3
            reasons.append("same_context_identity")
    if compatible:
        score -= 2
        reasons.append("compatible_operation_families")
    if previous_action == current_action and gap is not None and gap <= 5:
        score -= 2
        reasons.append("debounced_repeated_action")
    return score >= 4, "soft", list(dict.fromkeys(reasons)), score


def _merge_short_fragments(
    segments: list[dict[str, Any]],
    *,
    compatible_families: set[frozenset[str]],
) -> list[dict[str, Any]]:
    if len(segments) < 2:
        return segments
    merged: list[dict[str, Any]] = []
    for segment in segments:
        if not merged:
            merged.append(segment)
            continue
        previous = merged[-1]
        opening = segment.get("opening_boundary") or {}
        previous_families = {
            str(context.get("operation_family") or "unknown")
            for context in previous.get("contexts") or []
        }
        current_families = {
            str(context.get("operation_family") or "unknown")
            for context in segment.get("contexts") or []
        }
        family_pairs = {
            frozenset((left, right))
            for left in previous_families
            for right in current_families
        }
        compatible = bool(family_pairs & compatible_families) or previous_families == current_families
        short_fragment = len(segment.get("contexts") or []) == 1
        if opening.get("kind") == "soft" and short_fragment and compatible:
            previous["contexts"].extend(segment["contexts"])
            previous.setdefault("merged_boundaries", []).append(opening)
        else:
            merged.append(segment)
    return merged


def segment_contextual_events(
    contexts: list[dict[str, Any]],
    *,
    compatible_families: set[frozenset[str]] | None = None,
    temporal_gap_seconds: float = 600,
    selection_similarity_threshold: float = 0.7,
    external_boundary_timestamps: Iterable[Any] = (),
) -> list[dict[str, Any]]:
    """Two-pass segmentation using hard boundaries, context scoring, and merging."""
    if not contexts:
        return []
    compatible = compatible_families or set()
    ordered = sorted(
        enumerate(contexts),
        key=lambda item: (str(item[1].get("timestamp") or ""), item[0]),
    )
    normalized = inherit_pending_identities([context for _, context in ordered])
    boundary_times = [
        parsed
        for parsed in (parsed_timestamp(value) for value in external_boundary_timestamps)
        if parsed is not None
    ]
    segments: list[dict[str, Any]] = []
    current = {
        "contexts": [normalized[0]],
        "opening_boundary": {
            "kind": "start",
            "reasons": ["first_event"],
            "score": 100,
        },
    }
    for context in normalized[1:]:
        previous = current["contexts"][-1]
        split, kind, reasons, score = _boundary_decision(
            previous,
            context,
            compatible_families=compatible,
            temporal_gap_seconds=temporal_gap_seconds,
            selection_similarity_threshold=selection_similarity_threshold,
            boundary_times=boundary_times,
        )
        if split:
            segments.append(current)
            current = {
                "contexts": [context],
                "opening_boundary": {
                    "kind": kind,
                    "reasons": reasons or ["context_score"],
                    "score": score,
                },
            }
        else:
            current["contexts"].append(context)
    segments.append(current)
    segments = _merge_short_fragments(segments, compatible_families=compatible)
    for index, segment in enumerate(segments):
        next_boundary = (
            segments[index + 1].get("opening_boundary")
            if index + 1 < len(segments)
            else {"kind": "stream_end", "reasons": ["stream_end"], "score": 0}
        )
        segment["closing_boundary"] = dict(next_boundary or {})
    return segments


def link_observations_to_episodes(
    observations: list[dict[str, Any]],
    episodes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Attach semantic observations to activity provenance without changing meaning."""
    event_to_episode: dict[str, str] = {}
    for episode in episodes:
        episode_id = str(episode.get("episode_id") or "")
        for event_id in episode.get("event_ids") or []:
            if event_id and episode_id:
                event_to_episode[str(event_id)] = episode_id
    linked = []
    for observation in observations:
        item = dict(observation)
        event_ids = [
            str(value)
            for value in (
                item.get("evidence_event_ids")
                or item.get("event_refs")
                or item.get("event_ids")
                or []
            )
            if value
        ]
        episode_refs = list(
            dict.fromkeys(
                event_to_episode[event_id]
                for event_id in event_ids
                if event_id in event_to_episode
            )
        )
        item["episode_refs"] = episode_refs
        item["event_refs"] = event_ids
        item["episode_ids"] = episode_refs
        item["event_ids"] = event_ids
        linked.append(item)
    return linked
