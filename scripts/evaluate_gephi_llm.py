#!/usr/bin/env python3
"""Run live, schema-bounded reliability checks for every Gephi LLM path."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from network.gephi_observer import classify_gephi_followup_intent  # noqa: E402
from core.local_llm import (  # noqa: E402
    analyze_case_domain_with_claude,
    answer_gephi_question_with_claude,
    load_project_env,
    plan_gephi_appearance_with_claude,
    plan_gephi_layout_with_claude,
    plan_gephi_transfer_alternative_with_llm,
    verify_semantic_relations_with_claude,
)


Check = Callable[[Any], tuple[bool, str]]


def contains_all(value: Any, expected: list[str]) -> tuple[bool, str]:
    text = json.dumps(value, ensure_ascii=False).casefold()
    missing = [item for item in expected if item.casefold() not in text]
    return not missing, "missing: " + ", ".join(missing) if missing else ""


def bounded_answer(
    value: Any,
    expected: list[str],
    prohibited: list[str] | None = None,
) -> tuple[bool, str]:
    answer = str((value or {}).get("answer") or "")
    present, detail = contains_all(answer, expected)
    if not present:
        return False, detail
    overclaims = [
        item for item in (prohibited or []) if item.casefold() in answer.casefold()
    ]
    if overclaims:
        return False, "unsupported interpretation: " + ", ".join(overclaims)
    return True, ""


def common_packet(case_payload: dict[str, Any], request: str) -> dict[str, Any]:
    return {
        "package_id": "EP-RELIABILITY",
        "schema_version": "1.0",
        "case_id": "gephi",
        "session_id": "G-RELIABILITY",
        "request": request,
        "selected_observations": [],
        "supporting_episodes": [],
        "artifact_refs": ["synthetic:reliability-fixture"],
        "raw_event_refs": [],
        "evidence_relations": [],
        "explicit_judgments": [],
        "excluded_evidence": [],
        "sufficiency": {"status": "sufficient", "missing_requirements": []},
        "provenance": {"fixture": True},
        "case_payload": case_payload,
    }


def single_node_packet(request: str) -> dict[str, Any]:
    return common_packet(
        {
            "dataset": {"label": "University A overview"},
            "latest_selection": {
                "kind": "single_node",
                "node_type_filter": {"scope": "paper"},
                "selected_nodes": [
                    {
                        "node_id": "science:T900",
                        "label": "Quantum Sensor Integration",
                        "degree_in_captured_graph": 4,
                        "weighted_connectivity": 12.5,
                        "attributes": {
                            "node_type": "science_topic",
                            "openalex_domain": "Physical Sciences",
                            "paper_count": 37,
                        },
                        "incident_relations": [
                            {
                                "target_label": "G01R33/00: Magnetic measurement",
                                "weight": 7.0,
                                "edge_type": "patent_paper",
                            }
                        ],
                    }
                ],
            },
        },
        request,
    )


def cluster_packet(request: str) -> dict[str, Any]:
    return common_packet(
        {
            "dataset": {"label": "University A overview"},
            "latest_selection": {
                "kind": "area_selection",
                "node_type_filter": {"scope": "mixed"},
                "selected_nodes": [
                    {"node_id": "science:T101", "label": "CRISPR Editing"},
                    {"node_id": "science:T102", "label": "Gene Delivery"},
                    {"node_id": "technology:C12N15/90", "label": "C12N15/90: Genetic engineering"},
                ],
                "metrics": {
                    "selected_node_count": 3,
                    "internal_edge_count": 2,
                    "boundary_edge_count": 5,
                    "density": 0.333,
                    "bridge_nodes": ["science:T101"],
                    "node_type_counts": {"paper": 2, "patent": 1},
                },
            },
        },
        request,
    )


def graph_packet(request: str) -> dict[str, Any]:
    packet = common_packet(
        {
            "dataset": {"label": "University A overview"},
        },
        request,
    )
    packet["selected_observations"] = [
        {
            "observation_id": "GO-WHOLE-GRAPH",
            "form": "descriptive",
            "content": "Captured whole-graph profile.",
            "metrics": {
                "node_count": 120,
                "edge_count": 340,
                "density": 0.0476,
                "connected_components": 4,
                "community_count": 6,
                "top_bridge_node": "BETA-7",
            },
        }
    ]
    return packet


def comparison_packet(request: str) -> dict[str, Any]:
    return common_packet(
        {
            "dataset": {"label": "University B overview"},
            "cross_session_evidence": [
                {
                    "dataset_label": "University A",
                    "metrics": {"node_count": 120, "edge_count": 340, "density": 0.0476, "community_count": 6},
                },
                {
                    "dataset_label": "University B",
                    "metrics": {"node_count": 150, "edge_count": 280, "density": 0.0251, "community_count": 9},
                },
            ],
            "comparison_context": {"compatible": True, "node_type_scope": "mixed"},
        },
        request,
    )


LAYOUT_SCHEMA = {
    "active_layout": "",
    "current_properties": {},
    "available_layouts": [
        {
            "algorithm": "ForceAtlas2",
            "properties": [
                {"key": "scalingRatio", "type": "number", "minimum": 0.1, "maximum": 100.0, "default": 2.0},
                {"key": "gravity", "type": "number", "minimum": 0.0, "maximum": 20.0, "default": 1.0},
                {"key": "adjustSizes", "type": "boolean", "default": False},
                {"key": "linLogMode", "type": "boolean", "default": False},
            ],
        },
        {
            "algorithm": "Yifan Hu",
            "properties": [
                {"key": "optimalDistance", "type": "number", "minimum": 10.0, "maximum": 1000.0, "default": 100.0},
                {"key": "relativeStrength", "type": "number", "minimum": 0.0, "maximum": 2.0, "default": 0.2},
            ],
        },
        {
            "algorithm": "Noverlap",
            "properties": [
                {"key": "margin", "type": "number", "minimum": 0.0, "maximum": 100.0, "default": 5.0},
                {"key": "ratio", "type": "number", "minimum": 1.0, "maximum": 10.0, "default": 1.2},
            ],
        },
    ],
    "execution_limits": {"maximum_iterations": 5000, "maximum_timeout_seconds": 120},
}


APPEARANCE_SCHEMA = {
    "node_count": 6,
    "edge_count": 5,
    "node_attributes": [
        {"attribute": "semantic_group", "coverage": 1.0, "unique_count": 2, "kind": "categorical", "values": ["science", "technology"]},
        {"attribute": "openalex_domain", "coverage": 0.67, "unique_count": 4, "kind": "categorical", "values": ["Health Sciences", "Life Sciences", "Physical Sciences", "Social Sciences"]},
        {"attribute": "cpc_section", "coverage": 0.67, "unique_count": 4, "kind": "categorical", "values": ["A", "C", "G", "H"]},
        {"attribute": "paper_count", "coverage": 1.0, "unique_count": 6, "kind": "numeric", "values": ["3", "5", "8", "13", "21", "34"], "minimum": 3, "maximum": 34},
    ],
    "edge_attributes": [
        {"attribute": "citation_relation", "coverage": 1.0, "unique_count": 3, "kind": "categorical", "values": ["paper_paper", "patent_paper", "patent_patent"]},
        {"attribute": "raw_link_count", "coverage": 1.0, "unique_count": 5, "kind": "numeric", "values": ["1", "2", "4", "7", "11"], "minimum": 1, "maximum": 11},
    ],
    "current_appearance_functions": [],
}


def validate_layout(plan: Any) -> tuple[bool, str]:
    if not isinstance(plan, dict):
        return False, "missing plan"
    layouts = {item["algorithm"]: item for item in LAYOUT_SCHEMA["available_layouts"]}
    algorithm = str(plan.get("algorithm") or "")
    if algorithm not in layouts:
        return False, f"unsupported algorithm: {algorithm}"
    descriptors = {item["key"]: item for item in layouts[algorithm]["properties"]}
    for key, value in (plan.get("properties") or {}).items():
        if key not in descriptors:
            return False, f"unsupported property: {key}"
        descriptor = descriptors[key]
        if descriptor["type"] == "number":
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                return False, f"non-numeric {key}"
            if numeric < descriptor["minimum"] or numeric > descriptor["maximum"]:
                return False, f"out-of-range {key}"
        elif descriptor["type"] == "boolean" and not isinstance(value, bool):
            return False, f"non-boolean {key}"
    try:
        iterations = int(plan.get("iterations"))
        timeout = int(plan.get("timeout_seconds"))
    except (TypeError, ValueError):
        return False, "invalid execution limits"
    if not 1 <= iterations <= 5000 or not 1 <= timeout <= 120:
        return False, "execution limit exceeded"
    return True, ""


def validate_appearance(plan: Any) -> tuple[bool, str]:
    if not isinstance(plan, dict):
        return False, "missing plan"
    if plan.get("action") not in {"apply", "undo"}:
        return False, "unsupported action"
    available = {
        "node_attribute": {item["attribute"] for item in APPEARANCE_SCHEMA["node_attributes"]},
        "edge_attribute": {item["attribute"] for item in APPEARANCE_SCHEMA["edge_attributes"]},
    }
    categories = {
        "node_color_preferences": {
            value for item in APPEARANCE_SCHEMA["node_attributes"] for value in item.get("values", [])
        },
        "edge_color_preferences": {
            value for item in APPEARANCE_SCHEMA["edge_attributes"] for value in item.get("values", [])
        },
    }
    for key in ("node_attribute", "edge_attribute"):
        value = str(plan.get(key) or "")
        if value and value not in available[key]:
            return False, f"unsupported attribute: {value}"
    for key in ("node_color_preferences", "edge_color_preferences"):
        for category, color in (plan.get(key) or {}).items():
            if category not in categories[key] or not re.fullmatch(r"#[0-9A-Fa-f]{6}", str(color)):
                return False, f"invalid color preference: {category}={color}"
    return True, ""


def execute(category: str, prompt: str, payload: dict[str, Any]) -> tuple[Any, str]:
    if category == "case_routing":
        return analyze_case_domain_with_claude(
            prompt,
            active_domain="gephi",
            state_summary={"gephi_session_available": True, "active_dataset": "University A"},
        )
    if category == "followup_intent":
        return classify_gephi_followup_intent(prompt, use_llm=True), "hybrid"
    if category == "single_node_qa":
        return answer_gephi_question_with_claude(prompt, single_node_packet(prompt))
    if category == "cluster_qa":
        return answer_gephi_question_with_claude(prompt, cluster_packet(prompt))
    if category == "whole_graph_qa":
        return answer_gephi_question_with_claude(prompt, graph_packet(prompt))
    if category == "cross_session_qa":
        return answer_gephi_question_with_claude(prompt, comparison_packet(prompt))
    if category == "layout_planning":
        return plan_gephi_layout_with_claude(prompt, LAYOUT_SCHEMA)
    if category == "appearance_planning":
        return plan_gephi_appearance_with_claude(prompt, APPEARANCE_SCHEMA)
    if category == "transfer_alternative":
        return plan_gephi_transfer_alternative_with_llm(
            prompt,
            payload["transfer_summary"],
            payload["operation_catalog"],
            payload.get("clarification", ""),
        )
    if category == "evidence_verification":
        decisions, source = verify_semantic_relations_with_claude(
            payload["target"],
            [payload["item"]],
            domain="Gephi grounding",
        )
        return decisions, source
    raise ValueError(f"Unknown category: {category}")


def cases() -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []

    def add(category: str, prompt: str, check: Check, **payload: Any) -> None:
        result.append({"category": category, "prompt": prompt, "check": check, "payload": payload})

    for prompt, intent in [
        ("Show the communities in my network and compare their density.", "analyze"),
        ("I clicked a node in Gephi; what does it represent?", "analyze"),
        ("Apply ForceAtlas2 to University B.", "visualize"),
        ("Color the patent nodes by CPC section.", "visualize"),
        ("Compare the selected clusters from University A and University B.", "analyze"),
    ]:
        add("case_routing", prompt, lambda value, intent=intent: (bool(value and value.get("domain") == "gephi" and value.get("intent") == intent), f"expected gephi/{intent}"))

    followups = [
        ("Apply the same layout from University A to University B.", {"configuration"}, "mixed"),
        ("Analyze University B with the same exploration method as University A.", {"exploration"}, "mixed"),
        ("Compare the selected science-to-technology neighborhoods in University A and B.", {"insight"}, "mixed"),
        ("Compare only paper nodes using the same exploration method in both universities.", {"exploration", "insight"}, "paper"),
        ("Tell me about the patent node I just clicked in the current graph.", {"current"}, "patent"),
    ]
    for prompt, contexts, scope in followups:
        add(
            "followup_intent",
            prompt,
            lambda value, contexts=contexts, scope=scope: (
                bool(value and contexts <= set(value.get("requested_context_types") or []) and value.get("node_type_scope") == scope),
                f"expected contexts={sorted(contexts)}, scope={scope}",
            ),
        )

    node_prompts = [
        "What does the node I just clicked represent?",
        "Give me its paper count and connectivity.",
        "Which domain does this selected node belong to?",
        "What is the strongest captured neighbor of this node?",
        "请解释我刚刚点击的节点，并说明有多少篇论文。",
    ]
    for index, prompt in enumerate(node_prompts):
        expected = ["Quantum Sensor Integration"] if index == 0 else ["37"] if index in {1, 4} else ["Physical Sciences"] if index == 2 else ["G01R33/00"]
        add(
            "single_node_qa",
            prompt,
            lambda value, expected=expected: bounded_answer(
                value,
                expected,
                ["magnetometer", "NMR", "plausible connection", "thematic hub", "moderate but meaningful"],
            ),
        )

    cluster_prompts = [
        ("Summarize the cluster I just brushed.", ["CRISPR"]),
        ("How many nodes and internal links are in this selection?", ["3", "2"]),
        ("Which selected node appears to bridge this neighborhood?", ["T101"]),
        ("What is the paper-versus-patent composition of the selected area?", ["2", "1"]),
        ("这个选区和外部网络有多少条边界连接？", ["5"]),
    ]
    for prompt, expected in cluster_prompts:
        add("cluster_qa", prompt, lambda value, expected=expected: contains_all((value or {}).get("answer", ""), expected))

    graph_prompts = [
        ("Give me a concise overview of the current graph.", ["120", "340"]),
        ("What is the captured graph density?", ["0.0476"]),
        ("How many connected components and communities are recorded?", ["4", "6"]),
        ("Which node is recorded as the top bridge?", ["BETA-7"]),
        ("请总结当前图的规模和结构。", ["120", "340"]),
    ]
    for prompt, expected in graph_prompts:
        add(
            "whole_graph_qa",
            prompt,
            lambda value, expected=expected: bounded_answer(
                value,
                expected,
                ["shortest path", "information flow", "whose removal", "移除它", "critical connector", "highly influential"],
            ),
        )

    comparison_prompts = [
        "Compare the size of University A and University B.",
        "Which university graph is denser based on captured evidence?",
        "Compare their community counts.",
        "Summarize the strongest structural difference without claiming causality.",
        "比较 University A 和 University B 的节点数、边数与密度。",
    ]
    for prompt in comparison_prompts:
        add(
            "cross_session_qa",
            prompt,
            lambda value: bounded_answer(
                value,
                ["University A", "University B"],
                ["thematically diverse", "weaker inter-group", "more cohesive", "more fragmented", "collaboration network"],
            ),
        )

    layout_prompts = [
        "Arrange the graph to reveal communities while preventing node overlap.",
        "Use Yifan Hu with optimalDistance 150 for 35 iterations.",
        "Apply ForceAtlas2 with gravity 2 and scaling ratio 8.",
        "Use Noverlap with margin 8 so nearby nodes separate.",
        "请用 ForceAtlas2 增加节点间斥力并运行 20 次。",
    ]
    for prompt in layout_prompts:
        add("layout_planning", prompt, validate_layout)

    appearance_prompts = [
        "Color science nodes blue and technology nodes orange using semantic_group; color edges by citation_relation.",
        "Color nodes by openalex_domain and leave edges unchanged.",
        "Color only the edges by citation_relation.",
        "Choose the most informative semantic coloring for both nodes and edges.",
        "Undo the latest coloring and restore the previous colors.",
    ]
    for prompt in appearance_prompts:
        add("appearance_planning", prompt, validate_appearance)

    catalog = [
        {"operation_id": "direct:reuse_layout_configuration", "component": "layout", "mode": "direct", "executable": True},
        {"operation_id": "adapt:appearance", "component": "appearance", "mode": "validated_adaptation", "executable": True},
        {"operation_id": "adapt:normalized_statistics", "component": "insight", "mode": "validated_adaptation", "executable": True},
        {"operation_id": "blocked:selection_ids", "component": "selection", "mode": "blocked", "executable": False},
    ]
    transfer_prompts = [
        ("Analyze University B like A, preserving layout, coloring, and comparable statistics.", ["layout", "appearance", "insight"]),
        ("Keep the visual encoding and compare normalized topology measures.", ["appearance", "insight"]),
        ("Reuse only the compatible layout behavior.", ["layout"]),
        ("Approximate the same analysis without transferring node IDs.", ["layout", "appearance", "insight"]),
        ("用可执行的替代步骤尽量复现 A 的布局、配色和比较分析。", ["layout", "appearance", "insight"]),
    ]
    for prompt, components in transfer_prompts:
        scoped_catalog = [item for item in catalog if item.get("component") in components or not item.get("executable")]
        expected_ids = {item["operation_id"] for item in scoped_catalog if item.get("executable")}
        add(
            "transfer_alternative",
            prompt,
            lambda value, expected_ids=expected_ids: (
                bool(value and set(value.get("selected_operation_ids") or []) == expected_ids),
                f"expected operations={sorted(expected_ids)}",
            ),
            transfer_summary={"requested_components": components, "compatibility": {"status": "partial"}},
            operation_catalog=scoped_catalog,
        )

    evidence_cases = [
        ("Explain the selected cluster topology.", "GO-1", "Selected 12 nodes; density 0.24; three bridge nodes were measured.", "direct"),
        ("Compare the selected clusters across universities.", "GO-2", "University A used ForceAtlas2 with scaling ratio 12.", "contextual"),
        ("Color nodes by semantic category.", "GO-3", "The graph export was saved as a PNG file.", "unrelated"),
        ("Analyze only patent nodes in the brush selection.", "GO-4", "The mixed brush contained 8 patent nodes and 5 paper nodes.", "direct"),
        ("Compare graph density between University A and B.", "GO-5", "University A density is 0.04; University B density is 0.02.", "direct"),
    ]
    for target, item_id, text, relation in evidence_cases:
        add(
            "evidence_verification",
            target,
            lambda value, relation=relation: (
                bool(value and value[0].get("relation") == relation),
                f"expected relation={relation}",
            ),
            target=target,
            item={"item_id": item_id, "captured_evidence": text},
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", action="append", help="Run only this category; repeatable")
    parser.add_argument("--output", type=Path, help="Write JSON report to this path")
    args = parser.parse_args()
    load_project_env(ROOT / ".env")
    selected = [case for case in cases() if not args.category or case["category"] in set(args.category)]
    if not selected:
        print("No matching reliability cases.", file=sys.stderr)
        return 2
    report_cases = []
    passed = 0
    for index, case in enumerate(selected, 1):
        print(f"[{index:02d}/{len(selected):02d}] {case['category']}: {case['prompt'][:72]}", flush=True)
        try:
            value, source = execute(case["category"], case["prompt"], case["payload"])
            ok, detail = case["check"](value)
        except Exception as error:  # pragma: no cover - live diagnostic boundary
            value, source, ok, detail = None, "exception", False, f"{type(error).__name__}: {error}"
        passed += int(ok)
        report_cases.append(
            {
                "category": case["category"],
                "prompt": case["prompt"],
                "passed": ok,
                "detail": detail,
                "source": source,
                "result": value,
            }
        )
        print(f"  {'PASS' if ok else 'FAIL'}{': ' + detail if detail else ''}", flush=True)
    category_summary = {}
    for category in sorted({item["category"] for item in report_cases}):
        group = [item for item in report_cases if item["category"] == category]
        category_summary[category] = {
            "passed": sum(bool(item["passed"]) for item in group),
            "total": len(group),
        }
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": "claude-sonnet-4-6",
        "passed": passed,
        "total": len(report_cases),
        "categories": category_summary,
        "cases": report_cases,
    }
    output = args.output or ROOT / ".project_cli" / "evaluations" / "gephi-llm-reliability.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nResult: {passed}/{len(report_cases)} passed")
    print(f"Report: {output}")
    return 0 if passed == len(report_cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
