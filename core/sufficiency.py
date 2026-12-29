"""Shared sufficiency report contract for grounded workflow tasks."""

from __future__ import annotations

from typing import Any


SUFFICIENCY_STATUSES = {"sufficient", "partial", "insufficient"}


def sufficiency_report(
    status: str,
    *,
    satisfied_requirements: list[str] | None = None,
    missing_requirements: list[str] | None = None,
    direct_coverage: list[str] | None = None,
    contextual_coverage: list[str] | None = None,
    unresolved_facets: list[str] | None = None,
    uncertainties: list[str] | None = None,
    recommended_next_work: str = "",
    supported_output_mode: str = "not_ready",
    **legacy: Any,
) -> dict[str, Any]:
    if status == "limited":
        status = "partial"
    if status not in SUFFICIENCY_STATUSES:
        raise ValueError(f"Unsupported sufficiency status: {status}")
    report = {
        "status": status,
        "satisfied_requirements": list(dict.fromkeys(satisfied_requirements or [])),
        "missing_requirements": list(dict.fromkeys(missing_requirements or [])),
        "direct_coverage": list(dict.fromkeys(direct_coverage or [])),
        "contextual_coverage": list(dict.fromkeys(contextual_coverage or [])),
        "unresolved_facets": list(dict.fromkeys(unresolved_facets or [])),
        "uncertainties": list(dict.fromkeys(uncertainties or [])),
        "recommended_next_work": str(recommended_next_work or ""),
        "supported_output_mode": str(supported_output_mode or "not_ready"),
        **legacy,
    }
    # Transitional aliases keep older artifact readers working while all new
    # producers and UI surfaces use the normalized names above.
    report.setdefault("output_mode", report["supported_output_mode"])
    report.setdefault("recommended_action", report["recommended_next_work"])
    report.setdefault("reasons", report["uncertainties"])
    return report
