"""Deterministic-primary reconciliation for optional LLM verification."""

from __future__ import annotations

from typing import Any


def bounded_confidence(value: Any, default: float = 0.0) -> float:
    try:
        return round(max(0.0, min(1.0, float(value))), 3)
    except (TypeError, ValueError):
        return round(default, 3)


def reconcile_label_decision(
    *,
    deterministic_label: str,
    deterministic_confidence: float,
    llm_label: str = "",
    llm_confidence: float = 0.0,
    allowed_labels: set[str] | None = None,
    ambiguity_threshold: float = 0.68,
    llm_override_threshold: float = 0.82,
) -> dict[str, Any]:
    """Combine two labels while preserving deterministic authority by default."""
    deterministic_label = str(deterministic_label or "unknown")
    llm_label = str(llm_label or "")
    deterministic_confidence = bounded_confidence(deterministic_confidence)
    llm_confidence = bounded_confidence(llm_confidence)
    allowed = set(allowed_labels or [])
    llm_available = bool(llm_label) and (not allowed or llm_label in allowed)
    agreement = llm_available and llm_label == deterministic_label
    final_label = deterministic_label
    resolution = "deterministic_only"
    needs_user_confirmation = False

    if agreement:
        resolution = "verified_agreement"
        final_confidence = min(
            0.98,
            0.70 * deterministic_confidence + 0.30 * llm_confidence + 0.05,
        )
    elif llm_available:
        if (
            deterministic_confidence <= ambiguity_threshold
            and llm_confidence >= llm_override_threshold
        ):
            final_label = llm_label
            resolution = "llm_assisted_ambiguous_override"
            final_confidence = min(
                0.9,
                0.55 * llm_confidence + 0.45 * (1.0 - deterministic_confidence),
            )
        else:
            resolution = "deterministic_retained_after_disagreement"
            final_confidence = max(
                0.35,
                0.80 * deterministic_confidence - 0.10 * llm_confidence,
            )
            needs_user_confirmation = deterministic_confidence < 0.78
    else:
        final_confidence = deterministic_confidence

    return {
        "final_label": final_label,
        "final_confidence": bounded_confidence(final_confidence),
        "resolution": resolution,
        "algorithm_primary": True,
        "algorithm_weight": 0.70,
        "llm_weight": 0.30,
        "agreement": bool(agreement),
        "agreement_score": 1.0 if agreement else 0.0 if llm_available else None,
        "needs_user_confirmation": needs_user_confirmation,
        "deterministic": {
            "label": deterministic_label,
            "confidence": deterministic_confidence,
        },
        "llm": {
            "available": llm_available,
            "label": llm_label if llm_available else "",
            "confidence": llm_confidence if llm_available else 0.0,
        },
    }


def set_agreement_score(left: list[str], right: list[str]) -> float:
    left_set = {str(value) for value in left if str(value)}
    right_set = {str(value) for value in right if str(value)}
    if not left_set and not right_set:
        return 1.0
    union = left_set | right_set
    return round(len(left_set & right_set) / len(union), 3) if union else 1.0
