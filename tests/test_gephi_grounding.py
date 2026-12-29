import json
import gzip
import hashlib
import subprocess
import sys
import tempfile
import unittest
import copy
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import cli
from core.evidence_package import EvidencePackageBudgetError
from network.gephi_cases import resolve_gephi_case_request
from network.gephi_paths import GEPHI_BRIDGE_VERSION

from network.gephi_observer import (
    advanced_graph_metrics,
    assess_gephi_grounding_sufficiency,
    assess_gephi_transfer_materiality,
    apply_gephi_case_visualization_defaults,
    build_cross_session_gephi_grounding_selection,
    build_gephi_execution_package,
    build_gephi_conversation_evidence,
    build_gephi_appearance_plan,
    build_gephi_action_plan,
    build_gephi_layout_plan,
    build_gephi_grounding_selection,
    build_gephi_history_context,
    build_gephi_interaction_episodes,
    build_gephi_semantic_observations,
    build_gephi_transfer_plan,
    build_readable_memory,
    capture_live_gephi_checkpoint,
    canonicalize_gephi_events,
    classify_gephi_followup_intent,
    compare_multiplex_citation_profiles,
    compare_gephi_datasets,
    compatible_only_gephi_transfer_plan,
    evaluate_gephi_procedure_state,
    finalize_active_gephi_session,
    execute_live_gephi_appearance_edit,
    execute_live_gephi_highest_degree_selection,
    execute_live_gephi_layout_edit,
    execute_live_gephi_node_size_edit,
    execute_live_gephi_statistics,
    execute_live_gephi_visualization_edit,
    execute_live_gephi_visualization_seed,
    generate_gephi_alternative_transfer_plan,
    gephi_graph_profile,
    gephi_setup_command,
    gephi_transfer_requires_choice,
    infer_gephi_node_type_scope,
    highest_degree_node_from_snapshot,
    is_selected_cpc_ranking_request,
    is_highest_degree_node_request,
    is_gephi_appearance_edit_request,
    is_gephi_layout_edit_request,
    is_gephi_visualization_seed_request,
    latest_gephi_selection_observation,
    load_gephi_visualization_seed,
    _materialize_active_gephi_session,
    _queue_gephi_transfer_completion_if_ready,
    materialize_fresh_active_gephi_readback,
    match_analogous_communities,
    match_structural_analogues,
    multiplex_citation_profile,
    open_gephi,
    parse_gexf,
    prepare_plain_gephi_case_graph,
    persist_gephi_session_state,
    read_gephi_history_sessions,
    reconcile_active_gephi_session,
    record_gephi_grounding_correction,
    resolve_reference_gephi_session,
    selected_cpc_group_ranking,
    subgraph_metrics,
    snapshot_workspace,
    start_gephi_observation,
    summarize_bridge_events,
    validate_gephi_session_capture,
    write_grounded_gephi_answer_artifact,
    write_scoped_gephi_analysis,
)


def synthetic_snapshot() -> dict:
    return {
        "graphs": [
            {
                "path": "/tmp/network.gexf",
                "graph": {
                    "nodes": {
                        "a": {"id": "a", "label": "Alpha", "attributes": {"community": "one"}},
                        "b": {"id": "b", "label": "Beta", "attributes": {"community": "one"}},
                        "c": {"id": "c", "label": "Gamma", "attributes": {"community": "two"}},
                    },
                    "edges": {
                        "e1": {"id": "e1", "source": "a", "target": "b"},
                        "e2": {"id": "e2", "source": "a", "target": "c"},
                    },
                },
            }
        ]
    }


def synthetic_workspace_snapshot() -> dict:
    graph = synthetic_snapshot()["graphs"][0]["graph"]
    return {
        "capture_level": "app_state_snapshot",
        "node_count": 3,
        "edge_count": 2,
        "nodes": list(graph["nodes"].values()),
        "edges": list(graph["edges"].values()),
        "selected_node_ids": ["a", "b"],
    }


def synthetic_multiplex_graph(*, both_paper_directions: bool = False) -> dict:
    edges = {
        "paper-1": {
            "id": "paper-1",
            "source": "paper:W1",
            "target": "paper:W2",
            "weight": 1.0,
            "attributes": {
                "edge_type": "paper_paper",
                "fractional_weight": "1.0",
            },
        },
        "cross-1": {
            "id": "cross-1",
            "source": "patent:US1",
            "target": "paper:W1",
            "weight": 1.0,
            "attributes": {"edge_type": "patent_paper"},
        },
        "patent-1": {
            "id": "patent-1",
            "source": "patent:US1",
            "target": "patent:US2",
            "weight": 1.0,
            "attributes": {"edge_type": "patent_patent"},
        },
    }
    if both_paper_directions:
        edges["paper-2"] = {
            "id": "paper-2",
            "source": "paper:W2",
            "target": "paper:W1",
            "weight": 1.0,
            "attributes": {"edge_type": "paper_paper"},
        }
    return {
        "nodes": {
            "paper:W1": {
                "id": "paper:W1",
                "label": "Paper one",
                "attributes": {"node_type": "paper"},
            },
            "paper:W2": {
                "id": "paper:W2",
                "label": "Paper two",
                "attributes": {"node_type": "paper"},
            },
            "patent:US1": {
                "id": "patent:US1",
                "label": "Patent one",
                "attributes": {"node_type": "patent"},
            },
            "patent:US2": {
                "id": "patent:US2",
                "label": "Patent two",
                "attributes": {"node_type": "patent"},
            },
        },
        "edges": edges,
    }


def workflow_session(
    session_id: str,
    dataset_id: str,
    label: str,
    created_at: str,
    *,
    directed: bool = False,
) -> dict:
    snapshot = synthetic_workspace_snapshot()
    for edge in snapshot["edges"]:
        edge["directed"] = directed
        edge["weight"] = 1.0
    snapshot["active_layout"] = "ForceAtlas2"
    snapshot["layout_configuration"] = {
        "scalingRatio": 2.0,
        "gravity": 1.0,
    }
    snapshot["visualization_configuration"] = {
        "node_scale": 1.0,
        "show_edges": True,
    }
    snapshot["appearance_configuration"] = {
        "node_functions": [
            {
                "attribute_id": "community",
                "function_type": "partition",
                "transformer_class": "NodeColorTransformer",
            }
        ],
        "edge_functions": [],
    }
    snapshot["active_filter"] = {
        "filtering": True,
        "query": {"name": "Degree Range", "properties": {"range": "[2, 20]"}},
    }
    session = {
        "session_id": session_id,
        "session_dir": f"/tmp/{session_id}",
        "created_at": created_at,
        "target": f"/tmp/{label.lower().replace(' ', '-')}.gexf",
        "note": label,
        "dataset": {
            "dataset_id": dataset_id,
            "label": label,
            "path": f"/tmp/{label.lower().replace(' ', '-')}.gexf",
            "profile": {
                "node_count": 3,
                "edge_count": 2,
                "density": 0.666667,
                "average_degree": 1.3333,
                "edge_mode": "directed" if directed else "undirected",
                "weight_mode": "unweighted",
                "attribute_keys": ["community"],
                "has_graph": True,
            },
        },
        "workspace_snapshot": snapshot,
        "canonical_events": [
            {
                "event_id": f"{session_id}-layout",
                "action": "layout_run",
                "payload": {"layout": "ForceAtlas2"},
            },
            {
                "event_id": f"{session_id}-filter",
                "action": "filter_changed",
                "payload": {"query": "Degree Range"},
            },
        ],
        "bridge_events": {
            "events": [
                {
                    "type": "layout_run",
                    "layout": "ForceAtlas2",
                    "layout_properties": {"scalingRatio": 2.0, "gravity": 1.0},
                },
                {
                    "type": "filter_changed",
                    "query": "Degree Range",
                    "properties": {"range": "[2, 20]"},
                },
            ]
        },
        "semantic_observations": [
            {
                "observation_id": "GO-0001",
                "observation_type": "layout",
                "observed_fact": "ForceAtlas2 was run.",
                "structural_interpretation": "The graph was spatially organized.",
                "claim": "The graph was spatially organized.",
                "evidence_event_ids": [f"{session_id}-layout"],
                "artifact_refs": [f"/tmp/{label}.gexf"],
            },
            {
                "observation_id": "GO-0002",
                "observation_type": "workspace_snapshot",
                "observed_fact": "The graph contains three nodes and two edges.",
                "structural_interpretation": f"{label} contains a sparse collaboration structure.",
                "claim": f"{label} contains a sparse collaboration structure.",
                "evidence_event_ids": [],
                "artifact_refs": [f"/tmp/{label}.gexf"],
                "metrics": {"node_count": 3, "edge_count": 2},
            },
        ],
        "interaction_episodes": [
            {
                "episode_id": f"{session_id}-episode",
                "actions": ["layout_run", "filter_changed", "selection_changed"],
                "observed_sequence": "layout_run -> filter_changed -> selection_changed",
                "structural_interpretation": "The user laid out, filtered, and inspected the graph.",
                "intent_inference": {"label": "inspect filtered network structure"},
            }
        ],
    }
    session["history_context"] = build_gephi_history_context(session)
    return session


def add_structural_selection(
    session: dict,
    *,
    observation_id: str,
    density: float,
    internal_edges: int,
    boundary_edges: int,
) -> dict:
    session["semantic_observations"].append(
        {
            "observation_id": observation_id,
            "observation_type": "selection",
            "observed_fact": "The user selected a community-like subset.",
            "structural_interpretation": "The selected subset was inspected as a possible community.",
            "intent_inference": {"label": "inspect a node subset or possible community"},
            "node_ids": ["a", "b"],
            "edge_ids": ["e1"],
            "evidence_event_ids": [f"{session['session_id']}-selection"],
            "artifact_refs": [session["target"]],
            "capture_level": "state_sample",
            "metrics": {
                "selected_node_count": 2,
                "selected_node_ratio": 0.6667,
                "internal_edge_count": internal_edges,
                "boundary_edge_count": boundary_edges,
                "density": density,
                "community_attribute_distributions": {
                    "community": {"one": 2}
                },
            },
        }
    )
    session["history_context"] = build_gephi_history_context(session)
    return session


class GephiGroundingTests(unittest.TestCase):
    def test_highest_degree_node_uses_captured_degree_and_stable_tie_break(self) -> None:
        snapshot = {
            "nodes": [
                {"id": "b", "label": "Beta", "degree": 7, "attributes": {}},
                {"id": "a", "label": "Alpha", "degree": 7, "attributes": {}},
                {"id": "c", "label": "Gamma", "degree": 3, "attributes": {}},
            ],
            "edges": [],
        }

        result = highest_degree_node_from_snapshot(snapshot)

        self.assertEqual(result["node_id"], "a")
        self.assertEqual(result["label"], "Alpha")
        self.assertEqual(result["total_degree"], 7)

    def test_highest_degree_node_request_accepts_equivalent_english_prompts(self) -> None:
        prompts = [
            "Highlight the largest node and tell me its total degree.",
            "Find the node with the highest degree.",
            "Select the maximum-degree vertex.",
            "Show me the most connected node.",
            "Pick the node with the most edges.",
        ]
        for prompt in prompts:
            with self.subTest(prompt=prompt):
                self.assertTrue(is_highest_degree_node_request(prompt))
                plan = build_gephi_action_plan(prompt, {}, use_llm=False)
                self.assertIn(
                    "select_highest_degree_node",
                    plan["operation_ids"],
                )

    def test_highest_degree_selection_executes_verified_bridge_command(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            command_path = root / "commands.jsonl"
            session = {
                "session_id": "gephi-live-test",
                "session_dir": str(root),
                "workspace_snapshot": {
                    "nodes": [
                        {"id": "a", "label": "Alpha", "degree": 2},
                        {"id": "b", "label": "Beta", "degree": 9},
                    ],
                    "edges": [],
                },
            }
            active = {
                "session_id": "gephi-live-test",
                "command_path": str(command_path),
            }
            before = {"ok": True, "live": True, "checkpoint_id": "before", "session": session}
            after = {"ok": True, "live": True, "checkpoint_id": "after", "session": session}
            acknowledgment = {
                "type": "command_completed",
                "result": {"selected_node_ids": ["b"], "selected_count": 1},
            }
            with (
                patch(
                    "network.gephi_observer.reconcile_active_gephi_session",
                    return_value={"active": True},
                ),
                patch(
                    "network.gephi_observer.ensure_active_gephi_workspace_ready",
                    return_value={"ok": True},
                ),
                patch(
                    "network.gephi_observer.capture_live_gephi_checkpoint",
                    side_effect=[before, after],
                ),
                patch(
                    "network.gephi_observer.read_active_gephi_session",
                    return_value=active,
                ),
                patch(
                    "network.gephi_observer._wait_for_gephi_command",
                    return_value=acknowledgment,
                ),
                patch("network.gephi_observer.persist_gephi_session_state"),
            ):
                result = execute_live_gephi_highest_degree_selection(
                    "Select the highest-degree node."
                )

            command = json.loads(command_path.read_text(encoding="utf-8"))

        self.assertTrue(result["ok"])
        self.assertEqual(result["record"]["node"]["node_id"], "b")
        self.assertEqual(command["type"], "select_nodes")
        self.assertEqual(command["payload"]["node_ids"], ["b"])

    def test_gephi_fallback_answers_from_selected_node_attributes(self) -> None:
        answer = cli.deterministic_gephi_answer_fallback(
            {
                "case_payload": {
                    "latest_selection": {
                        "selected_nodes": [
                            {
                                "node_id": "a",
                                "label": "Alpha",
                                "degree_in_captured_graph": 9,
                                "attributes": {"node_type": "science_topic"},
                            }
                        ]
                    }
                }
            },
            "LLM unavailable: certificate verification failed",
        )

        self.assertIsNotNone(answer)
        self.assertIn("Alpha", answer["answer"])
        self.assertIn("total degree 9", answer["answer"])
        self.assertIn("node_type=science_topic", answer["answer"])

    def test_graph_profile_includes_node_and_edge_attributes(self) -> None:
        graph = synthetic_workspace_snapshot()
        graph["edges"][0]["attributes"] = {"edge_type": "paper_paper"}

        profile = gephi_graph_profile(graph)

        self.assertIn("community", profile["node_attribute_keys"])
        self.assertIn("edge_type", profile["edge_attribute_keys"])
        self.assertIn("edge_type", profile["attribute_keys"])

    def test_reference_resolution_ignores_session_without_requested_history(self) -> None:
        valid = workflow_session(
            "G-valid",
            "D-valid",
            "University A",
            "2026-08-01T10:00:00",
        )
        failed = workflow_session(
            "G-failed",
            "D-failed",
            "Analyze University B in the same way as University A",
            "2026-08-02T10:00:00",
        )
        failed["history_context"]["exploration_context"]["procedure_steps"] = []
        current = workflow_session(
            "G-current",
            "D-current",
            "University B",
            "2026-08-03T10:00:00",
        )

        reference = resolve_reference_gephi_session(
            [valid, failed],
            current,
            "Analyze University B in the same way as University A",
            requested_context_types={"exploration"},
        )

        self.assertEqual(reference["session_id"], "G-valid")

    def test_reference_resolution_prefers_verified_replay_over_newer_transfer_shell(self) -> None:
        rich = workflow_session(
            "G-rich",
            "D-source",
            "University A",
            "2026-08-01T10:00:00",
        )
        rich_configuration = rich["history_context"]["configuration_context"]
        rich_configuration["layout"]["execution"] = {"iterations": 20}
        rich_configuration["appearance"]["verified_live_edit"] = {
            "edit_id": "GAE-rich",
            "node": {
                "mode": "partition",
                "attribute": "community",
                "category_colors": {"one": -16776961},
            },
        }
        newer_shell = workflow_session(
            "G-newer-shell",
            "D-source",
            "University A",
            "2026-08-02T10:00:00",
        )
        current = workflow_session(
            "G-current",
            "D-target",
            "University B",
            "2026-08-03T10:00:00",
        )

        reference = resolve_reference_gephi_session(
            [rich, newer_shell],
            current,
            "Apply the same analysis from University A to University B",
            requested_context_types={"configuration", "exploration"},
        )

        self.assertEqual(reference["session_id"], "G-rich")

    def test_whole_graph_nodes_are_not_reported_as_a_user_selection(self) -> None:
        session = {
            "session_id": "G-current",
            "semantic_observations": [
                {
                    "observation_id": "GO-graph",
                    "observation_type": "graph",
                    "observed_fact": "The graph contains three nodes and two edges.",
                    "claim": "The graph contains Alice, Bob, and Carol.",
                    "node_ids": ["a", "b", "c"],
                }
            ],
            "workspace_snapshot": synthetic_workspace_snapshot(),
        }

        selection = build_gephi_grounding_selection(
            session,
            "summarize the selected neighborhood and graph structure",
        )

        self.assertEqual(selection["selected_node_ids"], [])
        self.assertIn("select_subgraph", selection["unresolved_operations"])
        pipeline = session["grounding_pipeline_runs"][-1]
        self.assertEqual(pipeline["pipeline_id"], selection["grounding_pipeline_id"])
        self.assertEqual(pipeline["stages"][1]["stage"], "task_evidence_relations")

    def test_semantic_readback_drops_transient_empty_import_filter_sample(self) -> None:
        events = [
            {
                "event_id": "E-empty",
                "action": "filter_changed",
                "capture_level": "state_sample",
                "payload": {
                    "query": "",
                    "filtering": False,
                    "visible_node_count": 0,
                    "visible_edge_count": 0,
                },
            },
            {
                "event_id": "E-loaded",
                "action": "filter_changed",
                "capture_level": "state_sample",
                "payload": {
                    "query": "",
                    "filtering": False,
                    "visible_node_count": 3,
                    "visible_edge_count": 2,
                },
            },
        ]

        observations = build_gephi_semantic_observations(
            events,
            {},
            "/tmp/network.gexf",
            synthetic_workspace_snapshot(),
        )

        filters = [
            item for item in observations if item["observation_type"] == "filter"
        ]
        self.assertEqual(len(filters), 1)
        self.assertEqual(filters[0]["metrics"]["visible_node_count"], 3)

    def test_ambiguous_gephi_relation_uses_auxiliary_verification(self) -> None:
        session = {
            "session_id": "G-current",
            "semantic_observations": [
                {
                    "observation_id": "GO-1",
                    "observation_type": "selection",
                    "observed_fact": "Selected the structurally similar neighborhood.",
                    "node_ids": ["a", "b"],
                }
            ],
            "workspace_snapshot": synthetic_workspace_snapshot(),
        }
        with (
            patch(
                "network.gephi_observer.classify_semantic_relation",
                return_value={
                    "relation": "contextual",
                    "confidence": 0.55,
                    "reason": "partial overlap",
                },
            ),
            patch(
                "network.gephi_observer.verify_semantic_relations_with_claude",
                return_value=(
                    [
                        {
                            "item_id": "GO-1",
                            "relation": "direct",
                            "confidence": 0.9,
                            "rationale": "The observation is the requested neighborhood.",
                        }
                    ],
                    "Claude (test)",
                ),
            ),
        ):
            selection = build_gephi_grounding_selection(
                session,
                "analyze the structurally similar neighborhood",
                use_llm=True,
            )

        reasoning = selection["selection_reasoning"]["GO-1"]
        self.assertEqual(reasoning["relation"], "direct")
        self.assertEqual(
            reasoning["auxiliary_verification"]["resolution"],
            "llm_assisted_ambiguous_override",
        )
        self.assertEqual(selection["auxiliary_verification"]["checked_count"], 1)

    def test_gephi_relation_rejects_a_fourth_llm_relation_label(self) -> None:
        session = {
            "session_id": "G-three-relations",
            "semantic_observations": [
                {
                    "observation_id": "GO-1",
                    "observation_type": "selection",
                    "observed_fact": "Selected a workflow neighborhood.",
                    "node_ids": ["a", "b"],
                }
            ],
            "workspace_snapshot": synthetic_workspace_snapshot(),
        }
        with (
            patch(
                "network.gephi_observer.classify_semantic_relation",
                return_value={
                    "relation": "contextual",
                    "stance": "neutral",
                    "confidence": 0.55,
                    "reason": "partial overlap",
                },
            ),
            patch(
                "network.gephi_observer.verify_semantic_relations_with_claude",
                return_value=(
                    [
                        {
                            "item_id": "GO-1",
                            "relation": "contradictory",
                            "stance": "contradicts",
                            "confidence": 0.95,
                            "rationale": "Invalid legacy relation label.",
                        }
                    ],
                    "LLM (test)",
                ),
            ),
        ):
            selection = build_gephi_grounding_selection(
                session,
                "analyze the selected workflow neighborhood",
                use_llm=True,
            )

        reasoning = selection["selection_reasoning"]["GO-1"]
        self.assertEqual(reasoning["relation"], "contextual")
        self.assertEqual(reasoning["stance"], "neutral")
        self.assertFalse(reasoning["auxiliary_verification"]["llm"]["available"])

    def test_gephi_keeps_contradiction_as_stance_not_relation(self) -> None:
        session = {
            "session_id": "G-stance",
            "semantic_observations": [
                {
                    "observation_id": "GO-1",
                    "observation_type": "selection",
                    "observed_fact": "The selected cluster does not preserve continuity.",
                    "node_ids": ["a", "b"],
                }
            ],
            "workspace_snapshot": synthetic_workspace_snapshot(),
        }
        with (
            patch(
                "network.gephi_observer.classify_semantic_relation",
                return_value={
                    "relation": "direct",
                    "stance": "neutral",
                    "confidence": 0.65,
                    "reason": "task overlap",
                },
            ),
            patch(
                "network.gephi_observer.verify_semantic_relations_with_claude",
                return_value=(
                    [
                        {
                            "item_id": "GO-1",
                            "relation": "direct",
                            "stance": "contradicts",
                            "confidence": 0.9,
                            "rationale": "The evidence directly negates the target claim.",
                        }
                    ],
                    "LLM (test)",
                ),
            ),
        ):
            selection = build_gephi_grounding_selection(
                session,
                "analyze whether the selection preserves continuity",
                use_llm=True,
            )

        reasoning = selection["selection_reasoning"]["GO-1"]
        self.assertEqual(reasoning["relation"], "direct")
        self.assertEqual(reasoning["stance"], "contradicts")

    def test_user_correction_overrides_gephi_observation_selection(self) -> None:
        session = {
            "session_id": "G-current",
            "semantic_observations": [
                {
                    "observation_id": "GO-1",
                    "observation_type": "selection",
                    "observed_fact": "Selected a workflow provenance cluster.",
                    "node_ids": ["a", "b"],
                }
            ],
            "workspace_snapshot": synthetic_workspace_snapshot(),
        }
        record_gephi_grounding_correction(
            session,
            target_type="observation",
            target_id="GO-1",
            action="exclude",
            reason="This was an accidental selection.",
        )

        selection = build_gephi_grounding_selection(
            session,
            "analyze the selected workflow provenance cluster",
        )

        self.assertEqual(selection["selected_observation_ids"], [])
        self.assertTrue(selection["task_state"]["case_id"].startswith("gephi:"))
        self.assertEqual(
            selection["selection_reasoning"]["GO-1"]["user_correction"]["action"],
            "exclude",
        )

    def test_structural_analogue_matching_uses_metrics_not_reference_ids(self) -> None:
        graph = synthetic_snapshot()["graphs"][0]["graph"]
        reference_profile = {
            "profile_id": "GSP-reference",
            "metrics": {
                "selected_node_ratio": 0.67,
                "density": 1.0,
                "boundary_edge_ratio": 0.5,
                "conductance": 0.3333,
                "internal_average_degree": 1.0,
            },
        }

        result = match_structural_analogues(graph, reference_profile)

        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["candidates"][0]["label"], "one")
        self.assertNotIn("reference_node_ids", result["candidates"][0])
        self.assertIn("identities are never transferred", result["boundary"])

    def test_university_case_gets_interactions_without_visual_presets(self) -> None:
        procedure = {
            "procedure_id": "GP-test",
            "steps": [],
            "commands": [],
        }
        target = Path(
            ".project_cli/datasets/university_patent/harvard/"
            "harvard-science-technology-overview.gexf"
        )

        result = apply_gephi_case_visualization_defaults(procedure, target)

        self.assertEqual(len(result["commands"]), 1)
        command = result["commands"][0]
        visualization = command["payload"]["visualization"]
        self.assertTrue(visualization["auto_select_neighbors"])
        self.assertTrue(visualization["cross_partition_focus"])
        self.assertFalse(visualization["edge_selection_color"])
        self.assertEqual(visualization["node_label_color_mode"], "SELF")
        self.assertEqual(visualization["node_label_rgba"] & 0xffffffff, 0xff424242)
        self.assertTrue(visualization["lighten_non_selected_auto"])
        self.assertFalse(visualization["hide_non_selected_edges"])
        self.assertFalse(visualization["show_node_labels"])
        self.assertTrue(visualization["hide_non_selected_node_labels"])
        self.assertTrue(visualization["priority_node_labels"])
        self.assertTrue(visualization["avoid_node_label_overlap"])
        self.assertFalse(visualization["node_label_fit_to_node_size"])
        self.assertFalse(visualization["semantic_legend_enabled"])
        for preset in {
            "node_scale",
            "edge_scale",
            "edge_color_mode",
            "center_on_graph",
            "background_rgba",
        }:
            self.assertNotIn(preset, visualization)
        self.assertFalse(
            any(command.get("type") == "run_layout" for command in result["commands"])
        )
        self.assertEqual(
            result["steps"][0]["operation"],
            "enable_case_interactions",
        )

    def test_case_defaults_do_not_override_transferred_visualization(self) -> None:
        procedure = {
            "procedure_id": "GP-test",
            "steps": [],
            "commands": [
                {
                    "type": "apply_configuration",
                    "payload": {
                        "visualization": {"edge_color_mode": "TARGET", "edge_selection_color": True,
                                          "node_label_color_mode": "OBJECT"}
                    },
                }
            ],
        }
        target = Path(
            ".project_cli/datasets/university_patent/stanford/"
            "stanford-science-technology-overview.gexf"
        )

        result = apply_gephi_case_visualization_defaults(procedure, target)

        self.assertEqual(len(result["commands"]), 1)
        self.assertFalse(result["commands"][0]["payload"]["visualization"]["edge_selection_color"])
        self.assertEqual(result["commands"][0]["payload"]["visualization"]["node_label_color_mode"], "SELF")
        self.assertEqual(
            result["commands"][0]["payload"]["visualization"][
                "edge_color_mode"
            ],
            "TARGET",
        )
        self.assertTrue(
            result["commands"][0]["payload"]["visualization"][
                "cross_partition_focus"
            ]
        )

    def test_case_preserves_explicitly_transferred_layout(self) -> None:
        procedure = {
            "procedure_id": "GP-test",
            "steps": [],
            "commands": [
                {
                    "type": "run_layout",
                    "payload": {
                        "layout": {
                            "algorithm": "Fruchterman Reingold",
                            "properties": {"area": 1000.0},
                        },
                        "iterations": 10,
                    },
                }
            ],
        }
        target = Path(
            ".project_cli/datasets/university_patent/harvard/citation-only/"
            "top-0-5-percent/harvard-paper-citations.gexf"
        )

        result = apply_gephi_case_visualization_defaults(procedure, target)

        layouts = [
            command
            for command in result["commands"]
            if command.get("type") == "run_layout"
        ]
        self.assertEqual(len(layouts), 1)
        self.assertEqual(
            layouts[0]["payload"]["layout"]["algorithm"],
            "Fruchterman Reingold",
        )
        self.assertEqual(layouts[0]["payload"]["iterations"], 10)
        self.assertFalse(layouts[0]["payload"].get("preserve_seed_anchors", False))
        visualization = next(
            command["payload"]["visualization"]
            for command in result["commands"]
            if command.get("type") == "apply_configuration"
            and "visualization" in command.get("payload", {})
        )
        self.assertNotIn("node_scale", visualization)
        self.assertTrue(visualization["auto_select_neighbors"])

    def test_all_paper_category_graphs_start_without_visual_presets(self) -> None:
        for level in ("domain", "field", "subfield"):
            with self.subTest(level=level):
                procedure = {
                    "procedure_id": f"GP-{level}",
                    "steps": [],
                    "commands": [],
                }
                target = Path(
                    ".project_cli/datasets/university_patent/harvard/"
                    "citation-only/top-0-5-percent/"
                    f"harvard-paper-{level}-citations.gexf"
                )

                result = apply_gephi_case_visualization_defaults(
                    procedure, target
                )

                visualization = result["commands"][0]["payload"][
                    "visualization"
                ]
                self.assertNotIn("node_scale", visualization)
                self.assertNotIn("edge_scale", visualization)
                self.assertFalse(
                    any(
                        command.get("type") == "run_layout"
                        for command in result["commands"]
                    )
                )

    def test_plain_case_copy_strips_visual_state_but_keeps_graph_data(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "case.gexf"
            source.write_text(
                """<?xml version="1.0" encoding="UTF-8"?>
<gexf xmlns="http://gexf.net/1.3" xmlns:viz="http://gexf.net/1.3/viz" version="1.3">
  <graph mode="static" defaultedgetype="directed">
    <attributes class="node">
      <attribute id="topic" title="topic" type="string" />
      <attribute id="layout_anchor" title="forceatlas_seed_anchor" type="boolean" />
    </attributes>
    <nodes>
      <node id="n1" label="One"><attvalues><attvalue for="topic" value="HCI" /><attvalue for="layout_anchor" value="true" /></attvalues><viz:position x="1" y="2" z="0" /><viz:size value="50" /><viz:color r="1" g="2" b="3" /></node>
      <node id="n2" label="Two" />
    </nodes>
    <edges><edge id="e1" source="n1" target="n2" weight="4"><viz:thickness value="3" /></edge></edges>
  </graph>
</gexf>""",
                encoding="utf-8",
            )
            with patch(
                "network.gephi_observer.gephi_case_metadata_for_path",
                return_value={
                    "relation_model": "multiplex_citations",
                    "case_id": "case",
                    "dataset_key": "a",
                    "variant": "overview",
                },
            ):
                result = prepare_plain_gephi_case_graph(source, root / "session")

            opened = Path(result["opened_target"])
            content = opened.read_text(encoding="utf-8")
            graph = parse_gexf(opened)
            self.assertTrue(result["plain_initial_graph"])
            self.assertEqual(result["removed_visual_elements"], 4)
            self.assertEqual(result["removed_layout_attributes"], 1)
            self.assertNotIn("position", content)
            self.assertNotIn("layout_anchor", content)
            self.assertEqual(len(graph["nodes"]), 2)
            self.assertEqual(len(graph["edges"]), 1)
            self.assertEqual(graph["nodes"]["n1"]["attributes"]["topic"], "HCI")
            self.assertEqual(graph["edges"]["e1"]["weight"], "4")

    def test_gephi_launcher_passes_graph_through_netbeans_open_option(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "network.gexf"
            target.write_text("<gexf />", encoding="utf-8")
            bridge = Path(temporary) / "bridge.jsonl"
            command = Path(temporary) / "commands.jsonl"
            with (
                patch(
                    "network.gephi_observer.resolve_gephi_app",
                    return_value=Path("/Custom Apps/Gephi.app"),
                ),
                patch(
                    "network.gephi_observer.gephi_executable",
                    return_value=Path("/Custom Apps/Gephi.app"),
                ),
                patch(
                    "network.gephi_observer.resolve_gephi_userdir",
                    return_value=Path("/profiles/gephi/0.11"),
                ),
                patch("network.gephi_observer.write_gephi_bridge_config") as config,
                patch(
                    "network.gephi_observer.launch_application",
                    return_value=(True, "launched"),
                ) as launch,
            ):
                ok, _ = open_gephi(target, bridge, command)
            self.assertTrue(ok)
            self.assertEqual(config.call_args.kwargs["events_path"], bridge.resolve())
            self.assertEqual(config.call_args.kwargs["commands_path"], command)
            launched = launch.call_args.kwargs
            self.assertEqual(launched["executable"], Path("/Custom Apps/Gephi.app"))
            self.assertTrue(launched["new_instance"])
            arguments = launched["arguments"]
            self.assertIn("--userdir", arguments)
            self.assertEqual(
                Path(arguments[arguments.index("--userdir") + 1]),
                Path("/profiles/gephi/0.11"),
            )
            self.assertIn("--open", arguments)
            self.assertEqual(
                Path(arguments[arguments.index("--open") + 1]),
                target.resolve(),
            )

    def test_gephi_observation_stops_before_launch_when_bridge_is_stale(self):
        with (
            patch("network.gephi_observer.reconcile_active_gephi_session"),
            patch("network.gephi_observer.read_active_gephi_session", return_value=None),
            patch(
                "network.gephi_observer.gephi_bridge_installation_status",
                return_value={
                    "ok": False,
                    "status": "stale",
                    "reason": (
                        "Gephi bridge 0.28 is installed; version "
                        f"{GEPHI_BRIDGE_VERSION} is required."
                    ),
                },
            ),
            patch("network.gephi_observer.open_gephi") as launch,
        ):
            result = start_gephi_observation("graph.gexf")

        self.assertFalse(result["ok"])
        self.assertTrue(result["setup_required"])
        self.assertIn(
            f"version {GEPHI_BRIDGE_VERSION} is required",
            result["error"],
        )
        launch.assert_not_called()

    def test_gephi_observation_requires_fresh_cli_launch(self):
        with (
            patch("network.gephi_observer.reconcile_active_gephi_session"),
            patch("network.gephi_observer.read_active_gephi_session", return_value=None),
            patch(
                "network.gephi_observer.gephi_bridge_installation_status",
                return_value={"ok": True, "status": "ready"},
            ),
            patch("network.gephi_observer.gephi_process_status", return_value=True),
            patch("network.gephi_observer.open_gephi") as launch,
        ):
            result = start_gephi_observation("graph.gexf")

        self.assertFalse(result["ok"])
        self.assertTrue(result["app_already_running"])
        self.assertIn("already running", result["error"])
        launch.assert_not_called()

    def test_gephi_observation_repairs_current_bridge_config_before_reopen(self):
        stale_config = {
            "ok": False,
            "status": "disabled_or_stale_config",
            "installed_version": GEPHI_BRIDGE_VERSION,
            "reason": "The Gephi bridge module configuration is disabled or outdated.",
        }
        with (
            patch("network.gephi_observer.reconcile_active_gephi_session"),
            patch("network.gephi_observer.read_active_gephi_session", return_value=None),
            patch(
                "network.gephi_observer.gephi_bridge_installation_status",
                return_value=stale_config,
            ),
            patch(
                "network.gephi_observer.repair_gephi_bridge_module_config",
                return_value={
                    "ok": True,
                    "status": "ready",
                    "installed_version": GEPHI_BRIDGE_VERSION,
                    "auto_repaired": True,
                },
            ) as repair,
            patch(
                "network.gephi_observer.gephi_process_status",
                side_effect=[False, True],
            ),
            patch("network.gephi_observer.open_gephi") as launch,
        ):
            result = start_gephi_observation("graph.gexf")

        repair.assert_called_once_with()
        self.assertFalse(result["ok"])
        self.assertTrue(result["app_already_running"])
        self.assertNotIn("setup_required", result)
        launch.assert_not_called()

    def test_windows_gephi_launcher_suppresses_console_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "network.gexf"
            target.write_text("<gexf />", encoding="utf-8")
            with (
                patch(
                    "network.gephi_observer.resolve_gephi_app",
                    return_value=Path("C:/Program Files/Gephi"),
                ),
                patch(
                    "network.gephi_observer.gephi_executable",
                    return_value=Path("C:/Program Files/Gephi/bin/gephi64.exe"),
                ),
                patch(
                    "network.gephi_observer.resolve_gephi_userdir",
                    return_value=Path("C:/Users/researcher/AppData/Roaming/.gephi/0.11"),
                ),
                patch("network.gephi_observer.platform_key", return_value="windows"),
                patch("network.gephi_observer.write_gephi_bridge_config"),
                patch(
                    "network.gephi_observer.launch_application",
                    return_value=(True, "launched"),
                ) as launch,
            ):
                ok, _ = open_gephi(target)

            self.assertTrue(ok)
            arguments = list(launch.call_args.kwargs["arguments"])
            self.assertIn("--userdir", arguments)
            self.assertEqual(
                Path(arguments[arguments.index("--userdir") + 1]),
                Path("C:/Users/researcher/AppData/Roaming/.gephi/0.11"),
            )
            self.assertEqual(
                arguments[arguments.index("--console") + 1],
                "suppress",
            )

    def test_windows_gephi_repair_command_has_one_quoting_layer(self):
        with (
            patch(
                "network.gephi_observer.sys.executable",
                '"/tmp/Python Runtime/python.exe"',
            ),
            patch("network.gephi_observer.platform_key", return_value="windows"),
        ):
            command = gephi_setup_command()

        self.assertTrue(command.startswith('& "'))
        normalized = command.replace("\\", "/")
        self.assertIn('Python Runtime/python.exe"', normalized)
        self.assertNotIn('& ""', command)
        self.assertIn('" --case gephi', command)

    def test_linux_gephi_launcher_passes_session_bridge_and_graph(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / "network.gexf"
            target.write_text("<gexf />", encoding="utf-8")
            bridge = root / "session" / "bridge-events.jsonl"
            commands = root / "session" / "bridge-commands.jsonl"
            with (
                patch(
                    "network.gephi_observer.resolve_gephi_app",
                    return_value=Path("/opt/gephi"),
                ),
                patch(
                    "network.gephi_observer.gephi_executable",
                    return_value=Path("/opt/gephi/bin/gephi"),
                ),
                patch(
                    "network.gephi_observer.resolve_gephi_userdir",
                    return_value=Path("/home/researcher/.gephi/0.11"),
                ),
                patch("network.gephi_observer.platform_key", return_value="linux"),
                patch("network.gephi_observer.write_gephi_bridge_config") as config,
                patch(
                    "network.gephi_observer.launch_application",
                    return_value=(True, "launched"),
                ) as launch,
            ):
                ok, _ = open_gephi(target, bridge, commands)

            self.assertTrue(ok)
            config.assert_called_once()
            self.assertEqual(config.call_args.kwargs["events_path"], bridge.resolve())
            self.assertEqual(config.call_args.kwargs["commands_path"], commands)
            launched = launch.call_args.kwargs
            self.assertEqual(launched["executable"], Path("/opt/gephi/bin/gephi"))
            arguments = list(launched["arguments"])
            self.assertIn("--userdir", arguments)
            self.assertEqual(
                Path(arguments[arguments.index("--userdir") + 1]),
                Path("/home/researcher/.gephi/0.11"),
            )
            self.assertNotIn("--console", arguments)
            self.assertEqual(
                Path(arguments[arguments.index("--open") + 1]),
                target.resolve(),
            )

    def test_canonical_events_preserve_selection_payload(self) -> None:
        events = canonicalize_gephi_events(
        [
            {
                "time": "2026-07-26T10:00:00",
                "type": "selection_changed",
                "capture_level": "state_sample",
                "selection_mode": "rectangle",
                "node_ids": ["a", "b"],
                "node_labels": {"a": "Alpha", "b": "Beta"},
                "focus_context": {
                    "active": True,
                    "focus_node_metrics": [
                        {
                            "id": "a",
                            "paper_count": 3,
                            "patent_count": 4,
                            "citation_weight": 5.5,
                        }
                    ],
                    "related_science_fields": [],
                    "related_cpc_subclasses": [{"id": "b", "label": "G06F"}],
                    "highlighted_node_ids": ["a", "b"],
                    "cross_relation_edge_count": 2,
                    "unrelated_elements": "faded_not_hidden",
                },
            }
        ],
        [],
        "session-1",
        Path("/tmp/network.gexf"),
    )
        self.assertEqual(events[0]["session_id"], "session-1")
        self.assertEqual(events[0]["action"], "selection_changed")
        self.assertEqual(events[0]["payload"]["node_ids"], ["a", "b"])
        self.assertEqual(
            events[0]["payload"]["focus_context"]["cross_relation_edge_count"],
            2,
        )
        self.assertEqual(events[0]["capture_level"], "state_sample")
        self.assertEqual(events[0]["object_type"], "node_selection")


    def test_semantic_readback_joins_interaction_and_artifact_evidence(self) -> None:
        events = canonicalize_gephi_events(
        [
            {
                "type": "selection_changed",
                "capture_level": "state_sample",
                "selection_mode": "custom",
                "node_ids": ["a", "b"],
                "node_labels": {"a": "Alpha", "b": "Beta"},
                "focus_context": {
                    "focus_node_metrics": [
                        {"id": "a", "citation_weight": 5.5}
                    ],
                    "related_science_fields": [],
                    "related_cpc_subclasses": [
                        {"id": "technology:G06F", "label": "G06F"}
                    ],
                    "highlighted_node_ids": ["a", "technology:G06F"],
                    "cross_relation_edge_count": 3,
                    "unrelated_elements": "faded_not_hidden",
                },
            },
            {"type": "filter_changed", "query": "Degree Range", "filtering": True},
        ],
        [],
        "session-1",
        Path("/tmp/network.gexf"),
        )
        observations = build_gephi_semantic_observations(events, synthetic_snapshot(), "/tmp/network.gexf")
        self.assertTrue(any("Alpha" in observation.get("observed_fact", "") for observation in observations))
        self.assertTrue(any("Degree Range" in observation.get("observed_fact", "") for observation in observations))
        self.assertTrue(any("highest-degree nodes" in observation.get("claim", "").lower() for observation in observations))
        self.assertTrue(
            any(
                "community"
                in f"{observation.get('observed_fact', '')} {observation.get('claim', '')}".lower()
                for observation in observations
            )
        )
        selection_observation = next(
            item
            for item in observations
            if item["observation_type"] == "selection"
            and item["form"] == "descriptive"
        )
        selection_interpretation = next(
            item
            for item in observations
            if item["observation_type"] == "selection_interpretation"
            and item["form"] == "inferred"
        )
        self.assertEqual(selection_observation["capture_level"], "state_sample")
        self.assertTrue(selection_interpretation["alternatives"])
        self.assertEqual(
            selection_interpretation["derived_from"],
            [selection_observation["observation_id"]],
        )
        self.assertNotIn("brush", selection_observation["observed_fact"].lower())
        self.assertEqual(
            selection_observation["metrics"]["cross_relation_edge_count"], 3
        )
        self.assertEqual(
            selection_observation["metrics"]["selection_mode"],
            "custom",
        )
        self.assertEqual(
            selection_observation["metrics"]["related_cpc_groups"][0][
                "label"
            ],
            "G06F",
        )

    def test_subgraph_metrics_distinguish_internal_and_boundary_edges(self) -> None:
        metrics = subgraph_metrics(synthetic_workspace_snapshot(), ["a", "b"])

        self.assertEqual(metrics["selected_node_count"], 2)
        self.assertEqual(metrics["internal_edge_count"], 1)
        self.assertEqual(metrics["boundary_edge_count"], 1)
        self.assertEqual(metrics["density"], 1.0)
        self.assertEqual(metrics["bridge_nodes"][0]["node_id"], "a")
        self.assertEqual(metrics["community_detection_status"], "used_existing_attributes")

    def test_gephi_sufficiency_blocks_missing_selected_cluster(self) -> None:
        report = assess_gephi_grounding_sufficiency(
            {
                "task_frame": {"required_operations": ["select_subgraph"]},
                "required_operations": ["select_subgraph"],
                "resolved_operations": [],
                "unresolved_operations": ["select_subgraph"],
                "selected_node_ids": [],
                "selected_observation_ids": ["GO-graph-D"],
                "observations": [{"observation_id": "GO-graph-D"}],
                "selection_confidence": 0.9,
            }
        )

        self.assertEqual(report["status"], "insufficient")
        self.assertIn("selection_state", report["missing_requirements"])
        self.assertEqual(report["supported_output_mode"], "not_ready")
        self.assertIn("lasso", report["recommended_next_work"].lower())

    def test_gephi_sufficiency_distinguishes_partial_and_sufficient(self) -> None:
        partial = assess_gephi_grounding_sufficiency(
            {
                "required_operations": ["run_layout"],
                "resolved_operations": [],
                "unresolved_operations": ["run_layout"],
                "observations": [{"observation_id": "GO-layout-D"}],
                "selection_confidence": 0.9,
            }
        )
        sufficient = assess_gephi_grounding_sufficiency(
            {
                "task_frame": {"required_operations": ["select_subgraph"]},
                "required_operations": ["select_subgraph"],
                "resolved_operations": ["select_subgraph"],
                "unresolved_operations": [],
                "selected_node_ids": ["a", "b"],
                "selected_observation_ids": ["GO-selection-D"],
                "observations": [{"observation_id": "GO-selection-D"}],
                "subgraph_metrics": {"selected_node_count": 2},
                "selection_confidence": 0.9,
            }
        )

        self.assertEqual(partial["status"], "partial")
        self.assertEqual(partial["supported_output_mode"], "bounded_graph_analysis")
        self.assertEqual(sufficient["status"], "sufficient")
        self.assertIn("selection_state", sufficient["satisfied_requirements"])

    def test_subgraph_density_handles_directed_parallel_edges_and_self_loops(self) -> None:
        snapshot = synthetic_workspace_snapshot()
        snapshot["edges"] = [
            {"id": "e1", "source": "a", "target": "b", "directed": True},
            {"id": "e2", "source": "a", "target": "b", "directed": True},
            {"id": "e3", "source": "b", "target": "a", "directed": True},
            {"id": "e4", "source": "a", "target": "a", "directed": True},
        ]

        metrics = subgraph_metrics(snapshot, ["a", "b", "c"])

        self.assertEqual(metrics["internal_edge_count"], 4)
        self.assertEqual(metrics["unique_internal_pair_count"], 2)
        self.assertEqual(metrics["self_loop_count"], 1)
        self.assertEqual(metrics["parallel_internal_edge_count"], 1)
        self.assertEqual(metrics["density_mode"], "directed")
        self.assertEqual(metrics["density"], 0.3333)


    def test_grounding_selection_prefers_focused_subgraph(self) -> None:
        session = {
        "session_id": "session-1",
        "semantic_observations": [
            {
                "observation_id": "GO-0001",
                "claim": "User focused 2 nodes via brush: Alpha, Beta.",
                "inferred_intent": "inspect a node subset or community",
                "node_ids": ["a", "b"],
                "edge_ids": [],
                "evidence_event_ids": ["E-1"],
                "artifact_refs": ["/tmp/network.gexf"],
            },
            {
                "observation_id": "GO-0002",
                "claim": "User changed visual encoding in Gephi.",
                "inferred_intent": "encode network attributes visually",
                "node_ids": [],
                "edge_ids": [],
                "evidence_event_ids": ["E-2"],
                "artifact_refs": ["/tmp/network.gexf"],
            },
        ],
    }
        selection = build_gephi_grounding_selection(session, "Explain the community I just focused on")
        self.assertEqual(selection["selected_node_ids"], ["a", "b"])
        self.assertEqual(selection["selected_observation_ids"][0], "GO-0001")
        self.assertIn("community_inspection", selection["required_operations"])
        self.assertIn("GO-0001", selection["selection_reasoning"])
        self.assertGreater(selection["selection_confidence"], 0.5)
        self.assertTrue(any(item["observation_id"] == "GO-0002" for item in selection["excluded"]))

    def test_grounding_uses_latest_selection_and_workspace_metrics(self) -> None:
        session = {
            "session_id": "session-1",
            "workspace_snapshot": synthetic_workspace_snapshot(),
            "semantic_observations": [
                {
                    "observation_id": "GO-0001",
                    "observation_type": "selection",
                    "observed_fact": "Selected Alpha.",
                    "claim": "One selected node.",
                    "inferred_intent": "inspect subset",
                    "node_ids": ["a"],
                    "edge_ids": [],
                    "evidence_event_ids": ["E-1"],
                    "artifact_refs": ["workspace-snapshot.json"],
                },
                {
                    "observation_id": "GO-0002",
                    "observation_type": "selection",
                    "observed_fact": "Selected Alpha and Beta.",
                    "claim": "Two selected nodes.",
                    "inferred_intent": "inspect possible community",
                    "node_ids": ["a", "b"],
                    "edge_ids": [],
                    "evidence_event_ids": ["E-2"],
                    "artifact_refs": ["workspace-snapshot.json"],
                },
            ],
        }
        selection = build_gephi_grounding_selection(session, "Explain the community I just focused on")

        self.assertEqual(selection["selected_node_ids"], ["a", "b"])
        self.assertEqual(selection["subgraph_metrics"]["internal_edge_count"], 1)
        self.assertEqual(selection["selection_comparison"]["nodes_added_since_previous"], ["b"])
        self.assertIn("Existing community attributes", selection["community_detection_note"])

    def test_mixed_brush_selection_filters_to_papers_for_paper_analysis(self) -> None:
        raw_node_ids = ["paper:W1", "patent:US1", "paper:W2", "patent:US2"]
        session = {
            "session_id": "mixed-selection",
            "workspace_snapshot": {
                **synthetic_multiplex_graph(),
                "selected_node_ids": raw_node_ids,
            },
            "semantic_observations": [
                {
                    "observation_id": "GO-mixed",
                    "observation_type": "selection",
                    "observed_fact": "Selected a mixed science-technology neighborhood.",
                    "claim": "Four nodes are selected.",
                    "node_ids": raw_node_ids,
                    "edge_ids": ["paper-1", "cross-1", "patent-1"],
                    "evidence_event_ids": ["E-mixed"],
                }
            ],
        }
        original = copy.deepcopy(session)

        selection = build_gephi_grounding_selection(
            session,
            "Calculate statistics for the paper nodes in the selected area",
        )
        packet = build_gephi_conversation_evidence(session, selection)

        self.assertEqual(selection["node_type_filter"]["scope"], "paper")
        self.assertEqual(selection["raw_selected_node_ids"], raw_node_ids)
        self.assertEqual(selection["selected_node_ids"], ["paper:W1", "paper:W2"])
        self.assertEqual(selection["selected_edge_ids"], ["paper-1"])
        self.assertEqual(selection["subgraph_metrics"]["selected_node_count"], 2)
        self.assertEqual(selection["subgraph_metrics"]["internal_edge_count"], 1)
        self.assertEqual(selection["subgraph_metrics"]["boundary_edge_count"], 0)
        self.assertEqual(packet["latest_selection"]["selected_node_count"], 2)
        self.assertEqual(
            {node["node_id"] for node in packet["latest_selection"]["selected_nodes"]},
            {"paper:W1", "paper:W2"},
        )
        non_request_observations = [
            item
            for item in session["semantic_observations"]
            if item.get("semantic_role") != "task_request"
        ]
        request_observation = next(
            item
            for item in session["semantic_observations"]
            if item.get("semantic_role") == "task_request"
        )
        self.assertEqual(non_request_observations, original["semantic_observations"])
        self.assertEqual(request_observation["form"], "explicit")
        self.assertEqual(request_observation["source_basis"], "user_statement")

    def test_mixed_brush_selection_filters_to_patents_for_patent_analysis(self) -> None:
        raw_node_ids = ["paper:W1", "patent:US1", "paper:W2", "patent:US2"]
        session = {
            "session_id": "mixed-selection",
            "workspace_snapshot": {
                **synthetic_multiplex_graph(),
                "selected_node_ids": raw_node_ids,
            },
            "semantic_observations": [
                {
                    "observation_id": "GO-mixed",
                    "observation_type": "selection",
                    "claim": "Selected paper and patent nodes.",
                    "node_ids": raw_node_ids,
                    "edge_ids": ["paper-1", "cross-1", "patent-1"],
                    "evidence_event_ids": ["E-mixed"],
                }
            ],
        }

        selection = build_gephi_grounding_selection(
            session,
            "Summarize citation statistics for the selected CPC patent groups",
        )

        self.assertEqual(selection["node_type_filter"]["scope"], "patent")
        self.assertEqual(selection["selected_node_ids"], ["patent:US1", "patent:US2"])
        self.assertEqual(selection["selected_edge_ids"], ["patent-1"])
        self.assertEqual(selection["subgraph_metrics"]["internal_edge_count"], 1)
        self.assertEqual(selection["node_type_filter"]["excluded_node_count"], 2)

    def test_selected_cluster_top_cpc_groups_are_filtered_and_ranked_deterministically(self) -> None:
        nodes = {
            "science:T1": {
                "id": "science:T1",
                "label": "Science topic",
                "attributes": {"node_type": "science_topic"},
            }
        }
        selected_ids = ["science:T1"]
        for index in range(12):
            code = f"A61B5/{index:02d}"
            node_id = f"technology:{code}"
            nodes[node_id] = {
                "id": node_id,
                "label": code,
                "attributes": {
                    "node_type": "cpc_group",
                    "cpc_group": code,
                    "cpc_title": f"Verified group {index}",
                    "patent_count": str(index + 1),
                    "raw_link_count": str((index + 1) * 10),
                },
            }
            selected_ids.append(node_id)
        graph = {"nodes": nodes, "edges": {}}
        request = (
            "Please filter and return the top 10 patent CPC groups and their "
            "names based on the selected cluster"
        )

        ranking = selected_cpc_group_ranking(graph, selected_ids, request)

        self.assertTrue(is_selected_cpc_ranking_request(request))
        self.assertEqual(ranking["ranking_metric"], "raw_link_count")
        self.assertEqual(ranking["available_group_count"], 12)
        self.assertEqual(ranking["returned_group_count"], 10)
        self.assertEqual(ranking["items"][0]["cpc_group"], "A61B5/11")
        self.assertEqual(ranking["items"][0]["name"], "Verified group 11")
        self.assertEqual(ranking["items"][0]["raw_citation_pairs"], 120)
        self.assertNotIn("science:T1", {item["node_id"] for item in ranking["items"]})

    def test_selected_cpc_ranking_intent_accepts_equivalent_english_phrasings(self) -> None:
        prompts = [
            "Please filter and return the top 10 patent CPC groups and their names based on the selected cluster.",
            "Show the top ten CPC groups and their titles in the area I brushed.",
            "Within the current selection, rank the 10 patent CPC groups with the most citation pairs and list their names.",
            "List the first 10 CPC groups from this cluster, including each group name.",
            "Which CPC groups are most citation linked in the selected neighborhood? Return the top 10 with names.",
            "From the lassoed region, give me ten leading patent classification groups and their titles.",
            "Filter the selected cluster to patent CPC groups, then show the 10 highest groups and names.",
            "Display 10 CPC categories with the largest citation-pair counts in this subgraph and include titles.",
            "What are the top 10 patent CPC groups represented in the current focus? Include names.",
            "Give the ten most connected CPC groups in this selected area, with their names.",
            "Return the ten most common CPC classifications among the selected nodes, with names.",
            "Identify 10 dominant CPC codes in this brushed region and provide their titles.",
            "List the 10 highest-weight patent classification groups in the current subgraph.",
        ]
        graph = {
            "nodes": {
                f"technology:A61B5/{index:02d}": {
                    "id": f"technology:A61B5/{index:02d}",
                    "attributes": {
                        "node_type": "cpc_group",
                        "cpc_group": f"A61B5/{index:02d}",
                        "raw_link_count": str(index),
                    },
                }
                for index in range(12)
            },
            "edges": {},
        }
        for prompt in prompts:
            with self.subTest(prompt=prompt):
                self.assertTrue(is_selected_cpc_ranking_request(prompt))
                self.assertEqual(infer_gephi_node_type_scope(prompt)["scope"], "patent")
                ranking = selected_cpc_group_ranking(graph, list(graph["nodes"]), prompt)
                self.assertEqual(ranking["requested_limit"], 10)
                self.assertEqual(ranking["returned_group_count"], 10)

    def test_equivalent_selected_cpc_ranking_prompts_bypass_filter_executor(self) -> None:
        prompts = [
            "Please filter and return the top 10 patent CPC groups and their names based on the selected cluster.",
            "Show the top ten CPC groups and their titles in the area I brushed.",
            "Filter the selected cluster to patent CPC groups, then show the 10 highest groups and names.",
            "From the lassoed region, give me ten leading patent classification groups and their titles.",
            "Display 10 CPC categories with the largest citation-pair counts in this subgraph and include titles.",
        ]
        decision = {
            "explicit": False,
            "route": "gephi",
            "action": "confirm",
            "task_frame": {"domain": "gephi"},
        }
        for prompt in prompts:
            with self.subTest(prompt=prompt):
                state = copy.deepcopy(cli.DEFAULT_STATE)
                with (
                    patch("cli.semantic_external_app_decision", return_value=decision),
                    patch("cli.read_review_state", return_value=None),
                    patch(
                        "cli.read_active_gephi_session",
                        return_value={"session_id": "gephi-active"},
                    ),
                    patch("cli.resolve_gephi_case_request", return_value=None),
                    patch("cli.record_semantic_route_decision"),
                    patch("cli.command_gephi_action") as action,
                    patch("cli.command_gephi_analyze") as analyze,
                ):
                    cli.handle_natural_prompt(state, prompt)

                analyze.assert_called_once_with(state, [prompt])
                action.assert_not_called()

    def test_selected_cpc_ranking_intent_does_not_capture_other_gephi_requests(self) -> None:
        prompts = [
            "Color the selected nodes by CPC group.",
            "Filter the graph to CPC group nodes.",
            "Return the top 10 papers in the selected cluster.",
            "List the top 10 CPC groups in the whole graph.",
            "Describe the patent CPC groups in this cluster.",
        ]
        for prompt in prompts:
            with self.subTest(prompt=prompt):
                self.assertFalse(is_selected_cpc_ranking_request(prompt))

    def test_selected_cpc_ranking_uses_patent_count_when_explicitly_requested(self) -> None:
        graph = {
            "nodes": {
                "technology:G06F3/01": {
                    "id": "technology:G06F3/01",
                    "label": "G06F3/01",
                    "attributes": {
                        "node_type": "cpc_group",
                        "cpc_group": "G06F3/01",
                        "patent_count": "8",
                        "raw_link_count": "2",
                    },
                },
                "technology:H04L9/00": {
                    "id": "technology:H04L9/00",
                    "label": "H04L9/00",
                    "attributes": {
                        "node_type": "cpc_group",
                        "cpc_group": "H04L9/00",
                        "patent_count": "3",
                        "raw_link_count": "20",
                    },
                },
            },
            "edges": {},
        }
        ranking = selected_cpc_group_ranking(
            graph,
            list(graph["nodes"]),
            "Rank the selected CPC groups by patent count",
        )

        self.assertEqual(ranking["ranking_metric"], "patent_count")
        self.assertEqual(ranking["items"][0]["cpc_group"], "G06F3/01")

    def test_selected_cpc_ranking_uses_only_cross_edges_inside_cluster(self) -> None:
        graph = {
            "nodes": {
                "science:T1": {
                    "id": "science:T1",
                    "attributes": {"node_type": "science_topic"},
                },
                "science:T2": {
                    "id": "science:T2",
                    "attributes": {"node_type": "science_topic"},
                },
                "technology:G06F3/01": {
                    "id": "technology:G06F3/01",
                    "label": "G06F3/01",
                    "attributes": {
                        "node_type": "cpc_group",
                        "cpc_group": "G06F3/01",
                        "raw_link_count": "100",
                    },
                },
                "technology:H04L9/00": {
                    "id": "technology:H04L9/00",
                    "label": "H04L9/00",
                    "attributes": {
                        "node_type": "cpc_group",
                        "cpc_group": "H04L9/00",
                        "raw_link_count": "20",
                    },
                },
            },
            "edges": {
                "inside-low-global": {
                    "id": "inside-low-global",
                    "source": "science:T1",
                    "target": "technology:H04L9/00",
                    "attributes": {"edge_type": "patent_paper", "raw_link_count": "12"},
                },
                "inside-high-global": {
                    "id": "inside-high-global",
                    "source": "science:T1",
                    "target": "technology:G06F3/01",
                    "attributes": {"edge_type": "patent_paper", "raw_link_count": "3"},
                },
                "outside-selection": {
                    "id": "outside-selection",
                    "source": "science:T2",
                    "target": "technology:G06F3/01",
                    "attributes": {"edge_type": "patent_paper", "raw_link_count": "80"},
                },
            },
        }
        ranking = selected_cpc_group_ranking(
            graph,
            ["science:T1", "technology:G06F3/01", "technology:H04L9/00"],
            "Return the top 10 CPC groups in the selected cluster",
        )

        self.assertEqual(ranking["ranking_basis"], "selected_cluster_cross_edges")
        self.assertEqual(ranking["items"][0]["cpc_group"], "H04L9/00")
        self.assertEqual(ranking["items"][0]["raw_citation_pairs"], 12)
        self.assertEqual(ranking["items"][1]["raw_citation_pairs"], 3)
        self.assertEqual(ranking["items"][1]["node_total_raw_citation_pairs"], 100)

    def test_conversation_packet_carries_selected_cpc_ranking_for_followup(self) -> None:
        graph = {
            "nodes": {
                f"technology:A61B5/{index:02d}": {
                    "id": f"technology:A61B5/{index:02d}",
                    "label": f"A61B5/{index:02d}",
                    "attributes": {
                        "node_type": "cpc_group",
                        "cpc_group": f"A61B5/{index:02d}",
                        "cpc_title": f"Group {index}",
                        "patent_count": str(index + 1),
                        "raw_link_count": str(index + 2),
                    },
                }
                for index in range(11)
            },
            "edges": {},
        }
        selected_ids = list(graph["nodes"])
        session = {
            "session_id": "cpc-ranking-followup",
            "workspace_snapshot": {**graph, "selected_node_ids": selected_ids},
            "semantic_observations": [
                {
                    "observation_id": "GO-cpc-cluster",
                    "observation_type": "selection",
                    "claim": "Selected a cluster containing CPC groups.",
                    "node_ids": selected_ids,
                    "edge_ids": [],
                    "evidence_event_ids": ["E-cpc-cluster"],
                }
            ],
            "grounded_conversation": [
                {
                    "question": "What does this cluster represent?",
                    "answer": "It contains selected CPC groups.",
                    "selection_id": "GS-prior",
                }
            ],
        }
        request = (
            "Please return the top 10 patent CPC groups and their names "
            "based on the selected cluster"
        )
        selection = build_gephi_grounding_selection(session, request)
        packet = build_gephi_conversation_evidence(session, selection)
        ranking = packet["latest_selection"]["selected_cpc_group_ranking"]

        self.assertEqual(selection["node_type_filter"]["scope"], "patent")
        self.assertEqual(ranking["returned_group_count"], 10)
        self.assertEqual(ranking["available_group_count"], 11)
        self.assertEqual(packet["prior_grounded_dialogue"][0]["selection_id"], "GS-prior")

    def test_terminal_renderer_prints_ranked_cpc_list(self) -> None:
        ranking = {
            "ranking_label": "raw citation pairs",
            "requested_limit": 10,
            "available_group_count": 1,
            "items": [
                {
                    "cpc_group": "A61B5/00",
                    "name": "Measuring for diagnostic purposes",
                    "patent_count": 4,
                    "raw_citation_pairs": 21,
                }
            ],
        }
        with patch("builtins.print") as mocked_print:
            cli.render_selected_cpc_group_ranking(ranking)
        output = "\n".join(
            str(call.args[0]) for call in mocked_print.call_args_list if call.args
        )

        self.assertIn("Top 1 selected CPC groups by raw citation pairs", output)
        self.assertIn("A61B5/00", output)
        self.assertIn("Measuring for diagnostic purposes", output)
        self.assertIn("Only 1 CPC group(s)", output)

    def test_node_type_filter_supports_aggregated_paper_and_cpc_nodes(self) -> None:
        graph = {
            "nodes": {
                "science:T1": {
                    "id": "science:T1",
                    "label": "Interaction Design",
                    "attributes": {"node_type": "science_topic"},
                },
                "technology:G06F": {
                    "id": "technology:G06F",
                    "label": "G06F",
                    "attributes": {"node_type": "cpc_group"},
                },
            },
            "edges": {
                "cross": {
                    "id": "cross",
                    "source": "science:T1",
                    "target": "technology:G06F",
                }
            },
        }
        session = {
            "session_id": "overview-selection",
            "workspace_snapshot": {
                **graph,
                "selected_node_ids": ["science:T1", "technology:G06F"],
            },
            "semantic_observations": [
                {
                    "observation_id": "GO-overview",
                    "observation_type": "selection",
                    "claim": "Selected science and technology categories.",
                    "node_ids": ["science:T1", "technology:G06F"],
                    "edge_ids": ["cross"],
                }
            ],
        }

        paper_selection = build_gephi_grounding_selection(
            copy.deepcopy(session),
            "Count the selected science topics",
        )
        patent_selection = build_gephi_grounding_selection(
            copy.deepcopy(session),
            "Count the selected CPC groups",
        )

        self.assertEqual(paper_selection["selected_node_ids"], ["science:T1"])
        self.assertEqual(patent_selection["selected_node_ids"], ["technology:G06F"])

    def test_cross_type_followup_keeps_mixed_brush_selection(self) -> None:
        raw_node_ids = ["paper:W1", "patent:US1", "paper:W2", "patent:US2"]
        session = {
            "session_id": "mixed-selection",
            "workspace_snapshot": {
                **synthetic_multiplex_graph(),
                "selected_node_ids": raw_node_ids,
            },
            "semantic_observations": [
                {
                    "observation_id": "GO-mixed",
                    "observation_type": "selection",
                    "claim": "Selected a science-to-technology neighborhood.",
                    "node_ids": raw_node_ids,
                    "edge_ids": ["paper-1", "cross-1", "patent-1"],
                    "evidence_event_ids": ["E-mixed"],
                }
            ],
        }

        selection = build_gephi_grounding_selection(
            session,
            "Analyze the paper-patent relationships in the selected neighborhood",
        )

        self.assertEqual(selection["node_type_filter"]["scope"], "mixed")
        self.assertEqual(selection["selected_node_ids"], raw_node_ids)
        self.assertEqual(selection["subgraph_metrics"]["selected_node_count"], 4)
        self.assertEqual(selection["subgraph_metrics"]["internal_edge_count"], 3)

    def test_unspecified_node_family_defaults_to_mixed_and_llm_can_resolve_ambiguity(self) -> None:
        deterministic = infer_gephi_node_type_scope("Summarize the selected cluster")
        verified = infer_gephi_node_type_scope(
            "Summarize the selected cluster",
            llm_label="paper",
            llm_confidence=0.95,
        )

        self.assertEqual(deterministic["scope"], "mixed")
        self.assertEqual(verified["scope"], "paper")
        self.assertEqual(
            verified["source"],
            "llm_assisted_ambiguous_override",
        )

    def test_cross_session_selection_uses_same_paper_scope_for_both_datasets(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        root = Path(temp_dir.name)
        raw_ids = ["paper:W1", "patent:US1", "paper:W2", "patent:US2"]

        def session_payload(session_id: str, label: str) -> dict:
            graph = synthetic_multiplex_graph()
            workspace = {**graph, "selected_node_ids": raw_ids}
            observations = [
                {
                    "observation_id": f"GO-{session_id}",
                    "observation_type": "selection",
                    "observed_fact": f"Selected a mixed neighborhood in {label}.",
                    "claim": "Mixed selection.",
                    "node_ids": raw_ids,
                    "edge_ids": ["paper-1", "cross-1", "patent-1"],
                    "evidence_event_ids": [f"E-{session_id}"],
                    "metrics": subgraph_metrics(graph, raw_ids),
                }
            ]
            session = {
                "session_id": session_id,
                "created_at": "2026-08-13T12:00:00",
                "target": str(root / f"{session_id}.gexf"),
                "dataset": {
                    "dataset_id": f"dataset-{session_id}",
                    "label": label,
                    "profile": {},
                },
                "workspace_snapshot": workspace,
                "semantic_observations": observations,
                "history_context": {},
            }
            session["history_context"] = build_gephi_history_context(session)
            return session

        reference_session = session_payload("university-a", "University A")
        reference_dir = root / "university-a"
        reference_dir.mkdir()
        reference_path = reference_dir / "session.json"
        reference_path.write_text(json.dumps(reference_session), encoding="utf-8")
        reference_record = {
            "session_id": "university-a",
            "created_at": "2026-08-13T12:00:00",
            "session_path": str(reference_path),
            "target": reference_session["target"],
            "dataset": reference_session["dataset"],
            "history_context": reference_session["history_context"],
        }
        current_session = session_payload("university-b", "University B")
        current_session["created_at"] = "2026-08-13T13:00:00"

        with patch(
            "network.gephi_observer.build_gephi_transfer_plan",
            return_value={
                "followup_intent": {
                    "intent": "cross_dataset_comparison",
                    "requested_context_types": ["insight"],
                    "requires_reference_session": True,
                    "confidence": 0.9,
                    "node_type_scope": "paper",
                    "node_type_filter": infer_gephi_node_type_scope(
                        "Compare paper citation patterns"
                    ),
                },
                "task_state": {},
                "reference_session_id": "university-a",
                "reference_dataset": reference_session["dataset"],
                "current_dataset": current_session["dataset"],
                "actions": [],
                "excluded_context": [],
                "compatibility": {"status": "compatible"},
                "ready": True,
                "requires_user_confirmation": False,
            },
        ):
            selection = build_cross_session_gephi_grounding_selection(
                current_session,
                "Compare University A and B paper citation patterns in the selected areas",
                [reference_record],
            )

        self.assertEqual(selection["node_type_filter"]["scope"], "paper")
        self.assertEqual(selection["selected_node_ids"], ["paper:W1", "paper:W2"])
        comparison = selection["selected_subset_comparison"]
        self.assertEqual(comparison["status"], "ready")
        self.assertEqual(comparison["reference_profile"]["metrics"]["selected_node_count"], 2)
        self.assertEqual(comparison["current_profile"]["metrics"]["selected_node_count"], 2)

    def test_interaction_episode_separates_incompatible_operation_families(self) -> None:
        events = canonicalize_gephi_events(
            [
                {"time": "2026-07-26T10:00:00", "type": "filter_changed", "workspace": "W"},
                {"time": "2026-07-26T10:00:10", "type": "layout_run", "workspace": "W"},
                {
                    "time": "2026-07-26T10:00:20",
                    "type": "selection_changed",
                    "workspace": "W",
                    "node_ids": ["a", "b"],
                },
            ],
            [],
            "session-1",
            Path("/tmp/network.gexf"),
        )
        episodes = build_gephi_interaction_episodes(events)

        self.assertEqual(len(episodes), 3)
        self.assertEqual(
            [episode["activity_type"] for episode in episodes],
            ["filter_selection", "layout_configuration", "cluster_exploration"],
        )
        self.assertEqual(episodes[-1]["node_ids"], ["a", "b"])
        for episode in episodes:
            self.assertNotIn("structural_interpretation", episode)
            self.assertNotIn("intent_inference", episode)

    def test_filter_and_selection_form_one_compatible_exploration_episode(self) -> None:
        events = canonicalize_gephi_events(
            [
                {"time": "2026-07-26T10:00:00", "type": "filter_changed", "workspace": "W"},
                {
                    "time": "2026-07-26T10:00:10",
                    "type": "selection_changed",
                    "workspace": "W",
                    "node_ids": ["a", "b"],
                },
            ],
            [],
            "session-compatible",
            Path("/tmp/network.gexf"),
        )
        episodes = build_gephi_interaction_episodes(events)

        self.assertEqual(len(episodes), 1)
        self.assertEqual(episodes[0]["operation_families"], ["filter_selection", "cluster_exploration"])
        self.assertEqual(episodes[0]["node_ids"], ["a", "b"])

        active = build_gephi_interaction_episodes(events, finalize=False)
        self.assertEqual(active[-1]["status"], "active")

    def test_scoped_analysis_contains_only_selected_observations(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        session = {"session_dir": temp_dir.name}
        selection = {
        "request": "Explain selected nodes",
        "observations": [
            {
                "observation_id": "GO-0001",
                "observed_fact": "Selected Alpha and Beta.",
                "structural_interpretation": "The selected nodes share one internal edge.",
                "capture_level": "state_sample",
            }
        ],
        "selected_node_ids": ["a", "b"],
        "selected_event_ids": ["E-1"],
        "selected_artifact_refs": ["/tmp/network.gexf"],
        "subgraph_metrics": subgraph_metrics(synthetic_workspace_snapshot(), ["a", "b"]),
        "community_detection_note": "Existing community attributes were used.",
        "capture_boundary": "Sampled state.",
    }
        result = write_scoped_gephi_analysis(session, selection)
        text = Path(result["output"]).read_text(encoding="utf-8")
        self.assertIn("Selected Alpha and Beta.", text)
        self.assertIn("1 interaction events", text)
        self.assertIn("Internal edges: 1", text)
        self.assertIn("Boundary edges: 1", text)

    def test_grounded_answer_artifact_exports_explanation_and_runnable_code(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            session_dir = Path(temporary)
            snapshot_path = session_dir / "workspace-snapshot.json"
            snapshot = synthetic_workspace_snapshot()
            snapshot_path.write_text(json.dumps(snapshot), encoding="utf-8")
            selection = {
                "selection_id": "GS-repro",
                "request": "What does the selected cluster represent?",
                "selected_node_ids": ["a", "b"],
                "node_type_filter": {"scope": "mixed"},
                "subgraph_metrics": subgraph_metrics(snapshot, ["a", "b"]),
            }
            (session_dir / "GS-repro.json").write_text(
                json.dumps(selection),
                encoding="utf-8",
            )
            packet_path = session_dir / "GS-repro-conversation-evidence.json"
            packet_path.write_text("{}", encoding="utf-8")
            result = write_grounded_gephi_answer_artifact(
                {
                    "session_dir": str(session_dir),
                    "workspace_snapshot_path": str(snapshot_path),
                    "target": "/tmp/example.gexf",
                },
                selection,
                {
                    "answer": "Alpha and Beta form a connected pair.",
                    "limitations": ["Only the captured graph is used."],
                },
                answer_id="GA-repro",
                evidence_packet_path=packet_path,
            )

            markdown = Path(result["output"]).read_text(encoding="utf-8")
            self.assertIn("## Grounded Answer", markdown)
            self.assertIn("## How This Result Was Produced", markdown)
            self.assertIn("Internal edges: 1", markdown)
            self.assertIn("The LLM received the bounded evidence package", markdown)
            self.assertIn("## Reproducible Code", markdown)
            code = markdown.split("```python\n", 1)[1].split("\n```", 1)[0]
            runnable = session_dir / "embedded-reproduction-test.py"
            runnable.write_text(code + "\n", encoding="utf-8")
            completed = subprocess.run(
                [sys.executable, runnable],
                check=True,
                capture_output=True,
                text=True,
                cwd=session_dir,
            )
            reproduced = json.loads(completed.stdout)
            self.assertEqual(reproduced["selected_node_count"], 2)
            self.assertEqual(reproduced["internal_edge_count"], 1)
            self.assertEqual(reproduced["boundary_edge_count"], 1)
            self.assertEqual(reproduced["density"], 1.0)

    def test_grounded_answer_artifact_labels_direct_readback_without_fake_calculation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            session_dir = Path(temporary)
            snapshot_path = session_dir / "workspace-snapshot.json"
            snapshot_path.write_text(
                json.dumps({"nodes": [], "edges": []}),
                encoding="utf-8",
            )
            selection = {
                "selection_id": "GS-direct",
                "request": "Which dataset is open?",
                "selected_node_ids": [],
            }
            (session_dir / "GS-direct.json").write_text(
                json.dumps(selection),
                encoding="utf-8",
            )
            result = write_grounded_gephi_answer_artifact(
                {
                    "session_dir": str(session_dir),
                    "workspace_snapshot_path": str(snapshot_path),
                    "dataset": {"label": "University B overview"},
                },
                selection,
                {"answer": "University B overview is open.", "limitations": []},
                answer_id="GA-direct",
                evidence_packet_path=session_dir / "evidence.json",
            )

            markdown = Path(result["output"]).read_text(encoding="utf-8")
            self.assertFalse(result["has_calculations"])
            self.assertIn("no derived graph metric was required", markdown.lower())
            self.assertNotIn("### Reported Structural Values", markdown)

    def test_embedded_gephi_reproduction_code_is_portable_across_platform_modes(self) -> None:
        for platform_name in ("macos", "windows", "linux"):
            with self.subTest(platform=platform_name), tempfile.TemporaryDirectory() as temporary:
                session_dir = Path(temporary) / "Gephi session with spaces"
                output_dir = session_dir / "analysis records"
                session_dir.mkdir(parents=True)
                snapshot = synthetic_workspace_snapshot()
                snapshot_path = session_dir / "workspace-snapshot.json"
                snapshot_path.write_text(json.dumps(snapshot), encoding="utf-8")
                selection = {
                    "selection_id": "GS-portable",
                    "request": "Explain the selected nodes",
                    "selected_node_ids": ["a", "b"],
                    "node_type_filter": {"scope": "mixed"},
                    "subgraph_metrics": subgraph_metrics(snapshot, ["a", "b"]),
                }
                (session_dir / "GS-portable.json").write_text(
                    json.dumps(selection),
                    encoding="utf-8",
                )
                output_path = output_dir / "grounded answer.md"
                with patch("network.gephi_observer.platform_key", return_value=platform_name):
                    result = write_grounded_gephi_answer_artifact(
                        {
                            "session_dir": str(session_dir),
                            "workspace_snapshot_path": str(snapshot_path),
                            "dataset": {"label": "University B overview"},
                        },
                        selection,
                        {"answer": "The selected nodes are connected.", "limitations": []},
                        answer_id="GA-portable",
                        evidence_packet_path=session_dir / "evidence packet.json",
                        output=output_path,
                    )

                self.assertEqual(Path(result["output"]), output_path)
                self.assertTrue(result["code_embedded"])
                self.assertEqual(list(output_dir.glob("*.py")), [])
                markdown = output_path.read_text(encoding="utf-8")
                code = markdown.split("```python\n", 1)[1].split("\n```", 1)[0]
                extracted = output_dir / "portability-check.py"
                extracted.write_text(code + "\n", encoding="utf-8")
                completed = subprocess.run(
                    [sys.executable, extracted.name],
                    check=True,
                    capture_output=True,
                    text=True,
                    cwd=output_dir,
                )
                reproduced = json.loads(completed.stdout)
                self.assertEqual(reproduced["selected_node_count"], 2)
                self.assertEqual(reproduced["internal_edge_count"], 1)
                self.assertEqual(reproduced["boundary_edge_count"], 1)


    def test_bridge_summary_exposes_selection_and_filter_groups(self) -> None:
        summary = summarize_bridge_events(
        [
            {"type": "selection_changed", "node_ids": ["a"], "selected_count": 1},
            {"type": "filter_changed", "query": "Degree", "filtering": True},
        ]
    )
        self.assertEqual(len(summary["grouped"]["selection"]), 1)
        self.assertEqual(len(summary["grouped"]["filter"]), 1)
        self.assertTrue(json.dumps(summary))

    def test_bridge_summary_counts_layout_sequence_not_low_level_events(self) -> None:
        summary = summarize_bridge_events(
            [
                {"type": "layout_selected", "layout": "ForceAtlas 2"},
                {"type": "layout_changed", "layout": "ForceAtlas 2"},
                {"type": "layout_run", "layout": "ForceAtlas 2", "running": True},
                {"type": "layout_stopped", "layout": "ForceAtlas 2", "running": False},
                {"type": "layout_position_changed", "layout": "ForceAtlas 2"},
            ]
        )

        self.assertIn(
            "Recorded layout sequences: 1",
            summary["summary_lines"][0],
        )

    def test_capture_validation_requires_all_demo_actions(self) -> None:
        handshake = {
            "bridge_version": "0.3",
            "capabilities": [
                "selection.subgraph",
                "filter.visible_graph",
                "workspace.snapshot",
            ],
        }
        bridge_events = [
            {"type": "selection_changed"},
            {"type": "filter_changed"},
            {"type": "layout_run"},
            {"type": "appearance_node_changed"},
        ]
        validation = validate_gephi_session_capture(
            handshake,
            bridge_events,
            synthetic_workspace_snapshot(),
            {"exports_added": [{"path": "/tmp/network.png"}]},
        )

        self.assertEqual(validation["status"], "passed")
        self.assertTrue(validation["manual_validation_complete"])

    def test_followup_intent_separates_configuration_method_and_comparison(self) -> None:
        configuration = classify_gephi_followup_intent(
            "Open University B with the same layout and visual encoding as University A"
        )
        method = classify_gephi_followup_intent(
            "Analyze University B using the same method as before"
        )
        comparison = classify_gephi_followup_intent(
            "Compare University B with University A"
        )

        self.assertEqual(configuration["intent"], "configuration_transfer")
        self.assertEqual(configuration["requested_context_types"], ["configuration"])
        self.assertEqual(method["intent"], "exploration_method_transfer")
        self.assertEqual(method["requested_context_types"], ["exploration"])
        self.assertEqual(comparison["intent"], "cross_dataset_comparison")
        self.assertEqual(comparison["requested_context_types"], ["insight"])

    def test_same_way_reuses_configuration_and_exploration(self) -> None:
        intent = classify_gephi_followup_intent(
            "Analyze University B in the same way as University A"
        )

        self.assertEqual(intent["intent"], "hybrid_followup")
        self.assertEqual(
            intent["requested_context_types"],
            ["configuration", "exploration"],
        )
        self.assertEqual(
            intent["configuration_components"],
            ["layout", "visualization", "appearance", "filter"],
        )

    def test_apply_the_same_is_broad_reuse_even_with_misspelled_analysis(self) -> None:
        intent = classify_gephi_followup_intent(
            "Apply the same alayzes I did in University A to University B"
        )

        self.assertEqual(intent["intent"], "hybrid_followup")
        self.assertEqual(
            intent["requested_context_types"],
            ["configuration", "exploration"],
        )

    def test_same_exploration_method_is_not_reduced_to_comparison_only(self) -> None:
        intent = classify_gephi_followup_intent(
            "Compare only paper nodes using the same exploration method in both universities"
        )

        self.assertEqual(intent["intent"], "hybrid_followup")
        self.assertEqual(
            intent["requested_context_types"],
            ["exploration", "insight"],
        )
        self.assertEqual(intent["node_type_scope"], "paper")

    def test_history_context_keeps_configuration_procedure_and_insight_separate(self) -> None:
        session = workflow_session(
            "session-a",
            "GD-A",
            "University A",
            "2026-07-01T10:00:00",
        )
        context = session["history_context"]

        self.assertEqual(
            context["configuration_context"]["layout"]["algorithm"],
            "ForceAtlas2",
        )
        self.assertEqual(
            context["exploration_context"]["procedure_steps"][0]["actions"],
            ["layout_run", "filter_changed", "selection_changed"],
        )
        self.assertEqual(
            context["insight_context"]["claims"][0]["observation_id"],
            "GO-0002",
        )
        self.assertFalse(
            context["dataset_bound_context"]["coordinates_transferable"]
        )

    def test_transfer_plan_uses_previous_distinct_dataset_and_excludes_node_state(self) -> None:
        reference = workflow_session(
            "session-a",
            "GD-A",
            "University A",
            "2026-07-01T10:00:00",
        )
        current = workflow_session(
            "session-b",
            "GD-B",
            "University B",
            "2026-07-02T10:00:00",
        )
        records = [
            {
                "session_id": reference["session_id"],
                "created_at": reference["created_at"],
                "dataset": reference["dataset"],
                "history_context": reference["history_context"],
                "note": reference["note"],
            }
        ]

        plan = build_gephi_transfer_plan(
            current,
            "Use the same layout settings as University A",
            records,
        )

        self.assertEqual(plan["reference_session_id"], "session-a")
        self.assertEqual(
            plan["followup_intent"]["requested_context_types"],
            ["configuration"],
        )
        self.assertTrue(
            any(action["action"] == "reuse_layout_configuration" for action in plan["actions"])
        )
        self.assertTrue(
            any(
                item["context_type"] == "dataset_bound_node_ids_and_coordinates"
                for item in plan["excluded_context"]
            )
        )
        self.assertNotIn(
            "insight",
            {
                action.get("context_type")
                for action in plan["actions"]
            },
        )

    def test_reference_resolution_understands_university_a_alias(self) -> None:
        harvard_path = resolve_gephi_case_request("Open University A")[
            "target_path"
        ]
        reference = workflow_session(
            "session-a",
            "GD-A",
            "Harvard overview",
            "2026-07-01T10:00:00",
        )
        reference["target"] = harvard_path
        reference["dataset"]["path"] = harvard_path
        reference["note"] = ""
        current = workflow_session(
            "session-b",
            "GD-B",
            "Stanford overview",
            "2026-07-02T10:00:00",
        )
        record = {
            "session_id": reference["session_id"],
            "created_at": reference["created_at"],
            "target": reference["target"],
            "dataset": reference["dataset"],
            "history_context": reference["history_context"],
            "note": "",
        }

        resolved = resolve_reference_gephi_session(
            [record],
            current,
            "Compare University B with University A",
            requested_context_types={"insight"},
        )

        self.assertEqual(resolved["session_id"], "session-a")
        self.assertEqual(resolved["resolution"], "explicit_dataset_reference")

    def test_incompatible_direction_requires_confirmation(self) -> None:
        reference = workflow_session(
            "session-a",
            "GD-A",
            "University A",
            "2026-07-01T10:00:00",
            directed=False,
        )
        current = workflow_session(
            "session-b",
            "GD-B",
            "University B",
            "2026-07-02T10:00:00",
            directed=True,
        )

        compatibility = compare_gephi_datasets(
            reference["dataset"],
            current["dataset"],
        )

        self.assertEqual(compatibility["status"], "incompatible")
        self.assertTrue(compatibility["requires_user_confirmation"])

    def test_uncertain_transfer_requires_choice_and_compatible_mode_excludes_risky_actions(self) -> None:
        plan = {
            "compatibility": {"status": "partial"},
            "actions": [
                {"action": "reuse_layout_configuration", "status": "planned"},
                {"action": "reuse_filter_configuration", "status": "needs_adaptation"},
            ],
        }

        self.assertTrue(gephi_transfer_requires_choice(plan))
        compatible = compatible_only_gephi_transfer_plan(plan)
        self.assertEqual(compatible["selection_mode"], "compatible_only")
        self.assertEqual(compatible["actions"][0]["status"], "planned")
        self.assertEqual(
            compatible["actions"][1]["status"],
            "excluded_incompatible",
        )

    def test_partial_warning_with_full_operation_coverage_does_not_interrupt(self) -> None:
        plan = {
            "compatibility": {"status": "partial"},
            "followup_intent": {
                "requested_context_types": ["configuration"],
                "configuration_components": ["layout", "appearance"],
            },
            "actions": [
                {"action": "reuse_layout_configuration", "status": "planned"},
                {"action": "reuse_appearance_configuration", "status": "planned"},
            ],
        }

        assessment = assess_gephi_transfer_materiality(plan)

        self.assertFalse(assessment["material"])
        self.assertEqual(assessment["direct_coverage"], 1.0)
        self.assertFalse(gephi_transfer_requires_choice(plan))

    def test_single_nonblocking_gap_among_four_settings_continues_automatically(self) -> None:
        plan = {
            "compatibility": {"status": "partial"},
            "followup_intent": {
                "requested_context_types": ["configuration"],
                "configuration_components": [
                    "layout",
                    "visualization",
                    "appearance",
                    "filter",
                ],
            },
            "actions": [
                {"action": "reuse_layout_configuration", "status": "planned"},
                {"action": "reuse_visualization_configuration", "status": "planned"},
                {"action": "reuse_appearance_configuration", "status": "planned"},
                {"action": "reuse_filter_configuration", "status": "needs_adaptation"},
            ],
        }

        assessment = assess_gephi_transfer_materiality(plan)

        self.assertFalse(assessment["material"])
        self.assertEqual(assessment["direct_coverage"], 0.75)
        self.assertEqual(assessment["nonblocking_gaps"], ["filter"])
        self.assertFalse(gephi_transfer_requires_choice(plan))

    def test_failed_compatibility_check_interrupts_even_with_full_action_coverage(self) -> None:
        plan = {
            "compatibility": {"status": "incompatible"},
            "followup_intent": {
                "requested_context_types": ["configuration"],
                "configuration_components": ["layout"],
            },
            "actions": [
                {"action": "reuse_layout_configuration", "status": "planned"},
            ],
        }

        assessment = assess_gephi_transfer_materiality(plan)

        self.assertTrue(assessment["material"])
        self.assertTrue(gephi_transfer_requires_choice(plan))

    def test_alternative_transfer_plan_is_target_validated_and_executable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "stanford.gexf"
            target.write_text(
                """<?xml version="1.0" encoding="UTF-8"?>
<gexf xmlns="http://gexf.net/1.3" version="1.3">
  <graph mode="static" defaultedgetype="directed">
    <attributes class="node">
      <attribute id="community" title="community" type="string"/>
      <attribute id="node_type" title="node_type" type="string"/>
    </attributes>
    <attributes class="edge">
      <attribute id="relation" title="relation" type="string"/>
    </attributes>
    <nodes>
      <node id="n1" label="One"><attvalues><attvalue for="community" value="A"/><attvalue for="node_type" value="paper"/></attvalues></node>
      <node id="n2" label="Two"><attvalues><attvalue for="community" value="B"/><attvalue for="node_type" value="paper"/></attvalues></node>
    </nodes>
    <edges><edge id="e1" source="n1" target="n2"><attvalues><attvalue for="relation" value="citation"/></attvalues></edge></edges>
  </graph>
</gexf>""",
                encoding="utf-8",
            )
            plan = {
                "transfer_plan_id": "GTP-original",
                "request": "Analyze Stanford in the same way as Harvard",
                "reference_session_id": "harvard-session",
                "reference_dataset": {"label": "Harvard"},
                "current_dataset": {"label": "Stanford"},
                "compatibility": {"status": "partial"},
                "followup_intent": {
                    "requested_context_types": ["configuration", "exploration"],
                    "configuration_components": ["layout", "appearance", "filter"],
                },
                "actions": [
                    {
                        "action": "reuse_layout_configuration",
                        "context_type": "configuration",
                        "status": "planned",
                        "payload": {"algorithm": "ForceAtlas 2", "properties": {}},
                    },
                    {
                        "action": "reuse_appearance_configuration",
                        "context_type": "configuration",
                        "status": "needs_adaptation",
                        "payload": {},
                    },
                    {
                        "action": "reuse_filter_configuration",
                        "context_type": "configuration",
                        "status": "needs_adaptation",
                        "payload": {},
                    },
                    {
                        "action": "reuse_exploration_procedure",
                        "context_type": "exploration",
                        "status": "planned",
                        "payload": {"procedure_steps": []},
                    },
                ],
            }

            result = generate_gephi_alternative_transfer_plan(
                plan,
                target,
                use_llm=False,
            )

        self.assertTrue(result["ok"])
        alternative = result["plan"]
        validation = alternative["alternative_plan"]["validation"]
        self.assertEqual(validation["status"], "executable")
        self.assertGreaterEqual(validation["operation_coverage"], 0.6)
        self.assertGreater(validation["command_count"], 0)
        self.assertFalse(
            any(step.get("status") == "blocked" for step in result["execution"]["steps"])
        )
        appearance = next(
            action
            for action in alternative["actions"]
            if action.get("action") == "reuse_appearance_configuration"
        )
        descriptor = appearance["payload"]["verified_live_edit"]
        self.assertTrue(descriptor["valid"])
        self.assertIn(descriptor["node"]["attribute"], {"community", "node_type"})

    def test_cross_session_comparison_uses_insights_not_configuration(self) -> None:
        reference = workflow_session(
            "session-a",
            "GD-A",
            "University A",
            "2026-07-01T10:00:00",
        )
        current = workflow_session(
            "session-b",
            "GD-B",
            "University B",
            "2026-07-02T10:00:00",
        )
        records = [
            {
                "session_id": reference["session_id"],
                "created_at": reference["created_at"],
                "dataset": reference["dataset"],
                "history_context": reference["history_context"],
                "note": reference["note"],
            }
        ]

        selection = build_cross_session_gephi_grounding_selection(
            current,
            "Compare University B with University A",
            records,
        )

        self.assertTrue(selection["cross_session"])
        self.assertEqual(
            {item["source_role"] for item in selection["observations"]},
            {"reference", "current"},
        )
        self.assertEqual(
            {item["context_type"] for item in selection["observations"]},
            {"insight"},
        )
        self.assertEqual(
            selection["dataset_comparison"]["reference"]["dataset_id"],
            "GD-A",
        )
        self.assertNotIn(
            "configuration",
            {item["context_type"] for item in selection["observations"]},
        )

    def test_cross_session_analysis_renders_transfer_provenance(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        reference = workflow_session(
            "session-a",
            "GD-A",
            "University A",
            "2026-07-01T10:00:00",
        )
        current = workflow_session(
            "session-b",
            "GD-B",
            "University B",
            "2026-07-02T10:00:00",
        )
        current["session_dir"] = temp_dir.name
        records = [
            {
                "session_id": reference["session_id"],
                "created_at": reference["created_at"],
                "dataset": reference["dataset"],
                "history_context": reference["history_context"],
                "note": reference["note"],
            }
        ]
        selection = build_cross_session_gephi_grounding_selection(
            current,
            "Compare University B with University A",
            records,
        )

        result = write_scoped_gephi_analysis(current, selection)
        output = Path(result["output"]).read_text(encoding="utf-8")

        self.assertIn("## Historical context transfer", output)
        self.assertIn("Reference dataset: University A", output)
        self.assertIn("source=reference:University A", output)
        self.assertIn("source=current:University B", output)
        self.assertIn("## Dataset-level comparison", output)

    def test_execution_package_turns_transfer_actions_into_bridge_commands(self) -> None:
        reference = workflow_session(
            "session-a",
            "GD-A",
            "University A",
            "2026-07-01T10:00:00",
        )
        current = workflow_session(
            "session-b",
            "GD-B",
            "University B",
            "2026-07-02T10:00:00",
        )
        records = [
            {
                "session_id": reference["session_id"],
                "created_at": reference["created_at"],
                "dataset": reference["dataset"],
                "history_context": reference["history_context"],
                "note": reference["note"],
            }
        ]
        plan = build_gephi_transfer_plan(
            current,
            "Use the same method as University A",
            records,
        )

        procedure = build_gephi_execution_package(plan)

        self.assertTrue(
            any(command["type"] == "apply_configuration" for command in procedure["commands"])
        )
        self.assertTrue(
            any(command["type"] == "run_statistics" for command in procedure["commands"])
        )
        self.assertTrue(
            any(step["status"] == "awaiting_observation" for step in procedure["steps"])
        )
        dependency_actions = [
            action
            for action in plan["actions"]
            if action.get("selection_basis") == "exploration_method_dependency"
        ]
        self.assertEqual(
            {action["action"] for action in dependency_actions},
            {
                "reuse_layout_configuration",
                "reuse_filter_configuration",
            },
        )

    def test_transfer_replays_verified_layout_with_a_finite_iteration_limit(self) -> None:
        plan = {
            "transfer_plan_id": "GTP-test",
            "reference_session_id": "session-a",
            "followup_intent": {"requested_context_types": ["configuration"]},
            "actions": [
                {
                    "action": "reuse_layout_configuration",
                    "status": "planned",
                    "payload": {
                        "algorithm": "ForceAtlas 2",
                        "properties": {"ForceAtlas2.scalingRatio.name": 20.0},
                        "execution": {
                            "iterations": 20,
                            "timeout_seconds": 90,
                            "source_edit_id": "GLE-source",
                        },
                    },
                }
            ],
        }

        procedure = build_gephi_execution_package(plan)
        configuration = next(
            command
            for command in procedure["commands"]
            if command["type"] == "apply_configuration"
        )
        layout = next(
            command
            for command in procedure["commands"]
            if command["type"] == "run_layout"
        )

        self.assertFalse(configuration["payload"]["execute_layout"])
        self.assertNotIn("execution", configuration["payload"]["layout"])
        self.assertEqual(layout["payload"]["iterations"], 20)
        self.assertEqual(layout["payload"]["layout_timeout_seconds"], 90)

    def test_transfer_raises_smoke_test_layout_to_twenty_iterations(self) -> None:
        procedure = build_gephi_execution_package(
            {
                "reference_session_id": "session-a",
                "followup_intent": {"requested_context_types": ["configuration"]},
                "actions": [
                    {
                        "action": "reuse_layout_configuration",
                        "status": "planned",
                        "payload": {
                            "algorithm": "ForceAtlas 2",
                            "properties": {},
                            "execution": {
                                "iterations": 2,
                                "timeout_seconds": 90,
                                "source_edit_id": "GLE-smoke-test",
                            },
                        },
                    }
                ],
            }
        )

        layout = next(
            command
            for command in procedure["commands"]
            if command["type"] == "run_layout"
        )
        self.assertEqual(layout["payload"]["iterations"], 20)

    def test_transfer_never_starts_unbounded_layout_without_execution_evidence(self) -> None:
        procedure = build_gephi_execution_package(
            {
                "reference_session_id": "session-a",
                "followup_intent": {"requested_context_types": ["configuration"]},
                "actions": [
                    {
                        "action": "reuse_layout_configuration",
                        "status": "planned",
                        "payload": {
                            "algorithm": "ForceAtlas 2",
                            "properties": {},
                        },
                    }
                ],
            }
        )

        configuration = next(
            command
            for command in procedure["commands"]
            if command["type"] == "apply_configuration"
        )
        self.assertFalse(configuration["payload"]["execute_layout"])
        self.assertFalse(
            any(command["type"] == "run_layout" for command in procedure["commands"])
        )

    def test_verified_live_appearance_edit_transfers_as_apply_colors(self) -> None:
        reference = workflow_session(
            "session-a",
            "GD-A",
            "University A",
            "2026-07-01T10:00:00",
        )
        reference["appearance_edits"] = [
            {
                "edit_id": "GAE-verified",
                "request": "Color nodes by community",
                "verification": {"status": "verified"},
                "plan": {
                    "plan_id": "GAP-verified",
                    "action": "apply",
                    "node": {
                        "mode": "partition",
                        "attribute": "community",
                        "category_colors": {"one": -16776961, "two": -65536},
                        "default_rgba": -8355712,
                    },
                    "edge": None,
                },
            }
        ]
        reference["history_context"] = build_gephi_history_context(reference)
        current = workflow_session(
            "session-b",
            "GD-B",
            "University B",
            "2026-07-02T10:00:00",
        )
        records = [
            {
                "session_id": reference["session_id"],
                "created_at": reference["created_at"],
                "dataset": reference["dataset"],
                "history_context": reference["history_context"],
                "note": reference["note"],
            }
        ]

        plan = build_gephi_transfer_plan(
            current,
            "Apply the same modifications to University B",
            records,
        )
        appearance_action = next(
            action
            for action in plan["actions"]
            if action["action"] == "reuse_appearance_configuration"
        )
        procedure = build_gephi_execution_package(plan)
        color_command = next(
            command for command in procedure["commands"] if command["type"] == "apply_colors"
        )

        self.assertEqual(appearance_action["status"], "planned")
        self.assertEqual(
            appearance_action["payload"]["verified_live_edit"]["edit_id"],
            "GAE-verified",
        )
        self.assertEqual(color_command["payload"]["node"]["attribute"], "community")
        self.assertFalse(
            any(
                "appearance" in command.get("payload", {})
                for command in procedure["commands"]
                if command["type"] == "apply_configuration"
            )
        )

    def test_history_context_keeps_verified_layout_execution_boundary(self) -> None:
        session = workflow_session(
            "session-a",
            "GD-A",
            "University A",
            "2026-07-01T10:00:00",
        )
        session["layout_edits"] = [
            {
                "edit_id": "GLE-verified",
                "verification": {"status": "verified"},
                "plan": {
                    "algorithm": "ForceAtlas 2",
                    "iterations": 42,
                    "timeout_seconds": 75,
                },
            }
        ]

        context = build_gephi_history_context(session)

        self.assertEqual(
            context["configuration_context"]["layout"]["execution"],
            {
                "iterations": 42,
                "timeout_seconds": 75,
                "source_edit_id": "GLE-verified",
            },
        )

    def test_procedure_state_advances_from_bridge_readback_and_observation(self) -> None:
        procedure = {
            "procedure_id": "GP-test",
            "steps": [
                {
                    "step_id": "GP-test-configuration",
                    "operation": "apply_configuration",
                    "status": "queued",
                },
                {
                    "step_id": "GP-test-observed",
                    "operation": "observe_reused_exploration_step",
                    "status": "awaiting_observation",
                    "expected_actions": ["selection_changed"],
                },
            ],
        }
        evaluated = evaluate_gephi_procedure_state(
            procedure,
            [
                {
                    "type": "command_completed",
                    "procedure_step_id": "GP-test-configuration",
                    "time": "2026-07-30T10:00:00",
                    "result": {"applied": ["layout"]},
                },
                {"type": "selection_changed"},
            ],
        )

        self.assertEqual(evaluated["status"], "completed")
        self.assertEqual(
            {step["status"] for step in evaluated["steps"]},
            {"completed"},
        )

    def test_advanced_metrics_and_community_matching_are_structural(self) -> None:
        reference_metrics = advanced_graph_metrics(synthetic_workspace_snapshot())
        current = synthetic_workspace_snapshot()
        current["nodes"][2]["attributes"]["community"] = "one"
        current_metrics = advanced_graph_metrics(current)

        matches = match_analogous_communities(reference_metrics, current_metrics)

        self.assertEqual(reference_metrics["community_count"], 2)
        self.assertEqual(current_metrics["community_count"], 1)
        self.assertTrue(matches)
        self.assertIn("conductance", matches[0]["basis"])

    def test_advanced_metrics_distinguish_raw_edges_from_structural_projection(self) -> None:
        graph = synthetic_workspace_snapshot()
        graph["edges"].append({
            "id": "loop",
            "source": "a",
            "target": "a",
            "weight": 3,
        })

        metrics = advanced_graph_metrics(graph)

        self.assertEqual(metrics["edge_count"], 3)
        self.assertEqual(metrics["structural_edge_count"], 2)
        self.assertEqual(metrics["self_loop_count"], 1)

    def test_semantic_router_merges_llm_context_types(self) -> None:
        with patch(
            "network.gephi_observer.analyze_gephi_followup_with_claude",
            return_value=(
                {
                    "intent": "hybrid_followup",
                    "requested_context_types": ["configuration", "insight"],
                    "configuration_components": ["layout", "appearance"],
                    "analysis_operations": ["statistics", "comparison"],
                    "comparison_dimensions": ["clustering"],
                    "reference_hints": ["University A"],
                    "requires_reference_session": True,
                    "confidence": 0.9,
                    "rationale": "Reuse settings and compare structure.",
                },
                "Claude (test)",
            ),
        ):
            intent = classify_gephi_followup_intent(
                "Apply the prior setup and investigate University B",
                use_llm=True,
            )

        self.assertEqual(intent["intent"], "hybrid_followup")
        self.assertEqual(
            set(intent["requested_context_types"]),
            {"configuration", "insight"},
        )
        self.assertEqual(intent["source"], "hybrid_semantic_router")
        self.assertEqual(
            intent["auxiliary_verification"]["resolution"],
            "llm_assisted_ambiguous_override",
        )

    def test_history_subset_profile_removes_dataset_bound_identity(self) -> None:
        session = add_structural_selection(
            workflow_session(
                "session-a",
                "GD-A",
                "University A",
                "2026-07-01T10:00:00",
            ),
            observation_id="GO-selection-a",
            density=1.0,
            internal_edges=1,
            boundary_edges=1,
        )

        profile = session["history_context"]["insight_context"][
            "latest_selected_subset_profile"
        ]

        self.assertEqual(profile["metrics"]["density"], 1.0)
        self.assertNotIn("node_ids", profile)
        self.assertNotIn("edge_ids", profile)
        self.assertIn("node_ids", profile["dataset_bound_values_removed"])

    def test_cross_session_selection_compares_structural_subset_profiles(self) -> None:
        reference = add_structural_selection(
            workflow_session(
                "session-a",
                "GD-A",
                "University A",
                "2026-07-01T10:00:00",
            ),
            observation_id="GO-selection-a",
            density=1.0,
            internal_edges=1,
            boundary_edges=1,
        )
        current = add_structural_selection(
            workflow_session(
                "session-b",
                "GD-B",
                "University B",
                "2026-07-02T10:00:00",
            ),
            observation_id="GO-selection-b",
            density=0.0,
            internal_edges=0,
            boundary_edges=2,
        )
        records = [
            {
                "session_id": reference["session_id"],
                "created_at": reference["created_at"],
                "dataset": reference["dataset"],
                "history_context": reference["history_context"],
                "note": reference["note"],
            }
        ]

        selection = build_cross_session_gephi_grounding_selection(
            current,
            "Compare the selected community in University B with University A",
            records,
        )

        comparison = selection["selected_subset_comparison"]
        self.assertEqual(comparison["status"], "ready")
        self.assertTrue(comparison["claims"])
        self.assertEqual(
            comparison["reference_profile"]["metrics"]["density"],
            1.0,
        )
        self.assertEqual(
            comparison["current_profile"]["metrics"]["density"],
            0.0,
        )
        packet = build_gephi_conversation_evidence(current, selection)
        cross_session = packet["cross_session_evidence"]
        self.assertTrue(cross_session["enabled"])
        self.assertEqual(len(cross_session["source_sessions"]), 2)
        self.assertIn("reference", cross_session["graph_metrics"])
        self.assertIn("current", cross_session["graph_metrics"])
        self.assertEqual(
            cross_session["selected_subset_comparison"]["status"],
            "ready",
        )
        self.assertEqual(
            {item["source_role"] for item in packet["selected_readback"]},
            {"reference", "current"},
        )

    def test_comparison_output_writes_chart_csv_and_provenance(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        reference = add_structural_selection(
            workflow_session(
                "session-a",
                "GD-A",
                "University A",
                "2026-07-01T10:00:00",
            ),
            observation_id="GO-selection-a",
            density=1.0,
            internal_edges=1,
            boundary_edges=1,
        )
        current = add_structural_selection(
            workflow_session(
                "session-b",
                "GD-B",
                "University B",
                "2026-07-02T10:00:00",
            ),
            observation_id="GO-selection-b",
            density=0.0,
            internal_edges=0,
            boundary_edges=2,
        )
        current["session_dir"] = temp_dir.name
        records = [
            {
                "session_id": reference["session_id"],
                "created_at": reference["created_at"],
                "dataset": reference["dataset"],
                "history_context": reference["history_context"],
                "note": reference["note"],
            }
        ]
        selection = build_cross_session_gephi_grounding_selection(
            current,
            "Compare the selected community in University B with University A",
            records,
        )

        result = write_scoped_gephi_analysis(current, selection)

        self.assertEqual(
            set(result["artifacts"]),
            {
                "report",
                "metrics_csv",
                "comparison_chart",
                "provenance",
            },
        )
        for path in result["artifacts"].values():
            self.assertTrue(Path(path).exists())
        report = Path(result["output"]).read_text(encoding="utf-8")
        self.assertIn("## Selected-subset comparison", report)
        self.assertIn("comparison-chart.svg", report)
        chart = Path(result["artifacts"]["comparison_chart"]).read_text(
            encoding="utf-8"
        )
        self.assertIn("<svg", chart)
        self.assertIn("University Network Comparison", chart)
        self.assertNotIn("nan", chart.lower())
        provenance = json.loads(
            Path(result["artifacts"]["provenance"]).read_text(encoding="utf-8")
        )
        self.assertTrue(provenance["claim_provenance"])

    def test_multiplex_profile_separates_relation_specific_density(self) -> None:
        profile = multiplex_citation_profile(synthetic_multiplex_graph())

        self.assertEqual(profile["status"], "ready")
        self.assertEqual(
            set(profile["available_relations"]),
            {"paper_paper", "patent_paper", "patent_patent"},
        )
        self.assertEqual(profile["same_type_edge_count"], 2)
        self.assertEqual(profile["relations"]["paper_paper"]["density"], 0.5)
        self.assertEqual(profile["relations"]["patent_paper"]["density"], 0.25)
        self.assertEqual(profile["relations"]["patent_patent"]["density"], 0.5)

    def test_multiplex_comparison_uses_relation_specific_metrics(self) -> None:
        reference = multiplex_citation_profile(synthetic_multiplex_graph())
        current = multiplex_citation_profile(
            synthetic_multiplex_graph(both_paper_directions=True)
        )

        comparison = compare_multiplex_citation_profiles(
            reference,
            current,
            "University A",
            "University B",
        )

        self.assertEqual(comparison["status"], "ready")
        paper_metric = next(
            metric
            for metric in comparison["metrics"]
            if metric["relation"] == "paper_paper"
        )
        self.assertEqual(paper_metric["reference_value"], 0.5)
        self.assertEqual(paper_metric["current_value"], 1.0)
        self.assertIn("independently", comparison["boundary"])

    def test_parse_and_report_preserve_typed_citation_edges(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            temporary_path = Path(temporary)
            graph_path = temporary_path / "multiplex.gexf"
            graph_path.write_text(
                """<?xml version=\"1.0\" encoding=\"UTF-8\"?>
<gexf xmlns=\"http://gexf.net/1.3\" version=\"1.3\">
  <graph mode=\"static\" defaultedgetype=\"directed\">
    <attributes class=\"node\"><attribute id=\"node_type\" title=\"node_type\" type=\"string\"/></attributes>
    <attributes class=\"edge\"><attribute id=\"edge_type\" title=\"citation_relation\" type=\"string\"/></attributes>
    <nodes>
      <node id=\"paper:W1\" label=\"Paper\"><attvalues><attvalue for=\"node_type\" value=\"paper\"/></attvalues></node>
      <node id=\"patent:US1\" label=\"Patent\"><attvalues><attvalue for=\"node_type\" value=\"patent\"/></attvalues></node>
    </nodes>
    <edges><edge id=\"e1\" source=\"patent:US1\" target=\"paper:W1\" weight=\"1\"><attvalues><attvalue for=\"edge_type\" value=\"patent_paper\"/></attvalues></edge></edges>
  </graph>
</gexf>
""",
                encoding="utf-8",
            )
            parsed = parse_gexf(graph_path)
            profile = multiplex_citation_profile(parsed)
            session = {"session_dir": temporary, "session_id": "multiplex-test"}
            selection = {
                "request": "Compare citation relations",
                "task_frame": {"intent": "compare", "scope_facets": ["citations"]},
                "citation_profile": profile,
                "observations": [],
                "selected_event_ids": [],
                "selected_artifact_refs": [str(graph_path)],
                "capture_boundary": "Test graph only.",
            }
            result = write_scoped_gephi_analysis(session, selection)
            report = Path(result["output"]).read_text(encoding="utf-8")

        self.assertEqual(
            parsed["edges"]["e1"]["attributes"]["citation_relation"],
            "patent_paper",
        )
        self.assertIn("citation_relation", gephi_graph_profile(parsed)["edge_attribute_keys"])
        self.assertIn("## Multiplex citation readback", report)
        self.assertIn("Patent -> paper: 1 edge(s)", report)


class GephiLiveLifecycleTests(unittest.TestCase):
    def test_fresh_continuous_readback_avoids_snapshot_command(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            heartbeat = root / "heartbeat.json"
            heartbeat.write_text("{}", encoding="utf-8")
            captured_at = datetime.now().isoformat(timespec="milliseconds")
            snapshot = root / "workspace.json"
            snapshot.write_text(
                json.dumps(
                    {
                        "captured_at": captured_at,
                        "node_count": 2,
                        "edge_count": 1,
                        "selected_node_ids": ["paper:1"],
                        "nodes": [{"id": "paper:1"}, {"id": "paper:2"}],
                        "edges": [{"id": "e1", "source": "paper:1", "target": "paper:2"}],
                    }
                ),
                encoding="utf-8",
            )
            active = {
                "session_id": "gephi-live-fresh",
                "created_at": captured_at,
                "heartbeat_path": str(heartbeat),
                "workspace_snapshot_path": str(snapshot),
                "bridge_path": str(root / "events.jsonl"),
            }
            materialized = {"session_id": "gephi-live-fresh"}
            with (
                patch("network.gephi_observer.read_active_gephi_session", return_value=active),
                patch("network.gephi_observer.read_bridge_events", return_value=[]),
                patch(
                    "network.gephi_observer._materialize_active_gephi_session",
                    return_value=materialized,
                ) as materialize,
                patch("network.gephi_observer._write_active_gephi_session"),
            ):
                result = materialize_fresh_active_gephi_readback()

        self.assertTrue(result["fresh"])
        self.assertEqual(result["source"], "continuous_readback")
        self.assertFalse(result["session"]["continuous_readback"]["forced_checkpoint"])
        materialize.assert_called_once()

    def test_transfer_completion_is_queued_after_all_bridge_commands_finish(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            procedure_path = root / "procedure.json"
            baseline_path = root / "transfer-before-workspace.json"
            workspace_path = root / "workspace.json"
            baseline_path.write_text(
                json.dumps(
                    {
                        "captured_at": "2026-07-01T10:00:00",
                        "nodes": [
                            {"id": "a", "x": 0, "y": 0, "attributes": {"community": "one"}},
                            {"id": "b", "x": 1, "y": 1, "attributes": {"community": "two"}},
                        ],
                        "edges": [],
                    }
                ),
                encoding="utf-8",
            )
            workspace_path.write_text(
                json.dumps(
                    {
                        "captured_at": "2026-07-01T10:00:03",
                        "active_layout": "ForceAtlas 2",
                        "layout_configuration": {},
                        "nodes": [
                            {
                                "id": "a",
                                "x": 10,
                                "y": 10,
                                "color_rgba": -16776961,
                                "attributes": {"community": "one"},
                            },
                            {
                                "id": "b",
                                "x": 20,
                                "y": 20,
                                "color_rgba": -65536,
                                "attributes": {"community": "two"},
                            },
                        ],
                        "edges": [],
                    }
                ),
                encoding="utf-8",
            )
            procedure_path.write_text(
                json.dumps(
                    {
                        "commands": [
                            {
                                "command_id": "GC-layout",
                                "type": "run_layout",
                                "procedure_step_id": "step-layout",
                                "payload": {
                                    "layout": {
                                        "algorithm": "ForceAtlas 2",
                                        "properties": {},
                                    },
                                    "iterations": 20,
                                },
                            },
                            {
                                "command_id": "GC-colors",
                                "type": "apply_colors",
                                "procedure_step_id": "step-colors",
                                "payload": {
                                    "node": {
                                        "mode": "partition",
                                        "attribute": "community",
                                        "category_colors": {
                                            "one": -16776961,
                                            "two": -65536,
                                        },
                                    }
                                },
                            },
                        ],
                        "steps": [
                            {
                                "step_id": "step-layout",
                                "operation": "run_layout",
                                "components": ["layout"],
                                "automated": True,
                                "status": "queued",
                            },
                            {
                                "step_id": "step-colors",
                                "operation": "apply_appearance_configuration",
                                "components": ["appearance"],
                                "automated": True,
                                "status": "queued",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            active = {
                "session_id": "gephi-transfer",
                "target": resolve_gephi_case_request("Open Stanford")["target_path"],
                "procedure_state_path": str(procedure_path),
                "workspace_snapshot_path": str(workspace_path),
                "transfer_baseline_path": str(baseline_path),
                "prepared_transfer_plan": {
                    "reference_dataset": {"label": "University A"},
                },
            }
            events = [
                {
                    "type": "command_completed",
                    "command_id": "GC-layout",
                    "procedure_step_id": "step-layout",
                    "event_id": "GE-layout",
                    "time": "2026-07-01T10:00:01",
                    "result": {
                        "applied": ["layout_iterations_completed:20"],
                        "warnings": [],
                    },
                },
                {
                    "type": "command_completed",
                    "command_id": "GC-colors",
                    "procedure_step_id": "step-colors",
                    "event_id": "GE-colors",
                    "time": "2026-07-01T10:00:02",
                    "result": {"changed_nodes": 2, "changed_edges": 0},
                },
            ]
            with (
                patch("network.gephi_observer._write_active_gephi_session"),
                patch("network.gephi_observer._queue_gephi_notification") as queue,
            ):
                queued = _queue_gephi_transfer_completion_if_ready(active, events)

        self.assertTrue(queued)
        self.assertEqual(active["transfer_completion_notification"]["status"], "verified")
        notice = queue.call_args.args[0]
        self.assertEqual(notice["type"], "gephi_transfer_completed")
        self.assertEqual(notice["reference_dataset"], "University A")
        self.assertEqual(notice["dataset"], "University B")
        self.assertEqual(
            [component["status"] for component in notice["components"]],
            ["verified", "verified"],
        )

    def test_transfer_command_acknowledgement_without_result_state_is_not_verified(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            procedure_path = root / "procedure.json"
            procedure_path.write_text(
                json.dumps(
                    {
                        "commands": [
                            {
                                "command_id": "GC-layout",
                                "type": "run_layout",
                                "procedure_step_id": "step-layout",
                                "payload": {
                                    "layout": {
                                        "algorithm": "ForceAtlas 2",
                                        "properties": {},
                                    },
                                    "iterations": 20,
                                },
                            }
                        ],
                        "steps": [
                            {
                                "step_id": "step-layout",
                                "operation": "run_layout",
                                "automated": True,
                                "status": "queued",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            active = {
                "session_id": "gephi-transfer",
                "target": resolve_gephi_case_request("Open Stanford")["target_path"],
                "procedure_state_path": str(procedure_path),
                "workspace_snapshot_path": str(root / "missing-workspace.json"),
                "transfer_baseline_path": str(root / "missing-baseline.json"),
                "prepared_transfer_plan": {
                    "reference_dataset": {"label": "University A"},
                },
            }
            events = [
                {
                    "type": "command_completed",
                    "command_id": "GC-layout",
                    "procedure_step_id": "step-layout",
                    "event_id": "GE-layout",
                    "result": {
                        "applied": ["layout_iterations_completed:20"],
                        "warnings": [],
                    },
                }
            ]
            with (
                patch("network.gephi_observer._write_active_gephi_session"),
                patch("network.gephi_observer._queue_gephi_notification"),
            ):
                queued = _queue_gephi_transfer_completion_if_ready(active, events)

        self.assertTrue(queued)
        self.assertEqual(active["transfer_completion_notification"]["status"], "partial")
        self.assertEqual(
            active["transfer_completion_notification"]["components"][0]["status"],
            "not verified",
        )

    def test_visualization_seed_request_requires_an_explicit_replay_phrase(self) -> None:
        self.assertTrue(
            is_gephi_visualization_seed_request("Apply visualization seed 42")
        )
        self.assertTrue(is_gephi_visualization_seed_request("恢复预设种子 42"))
        self.assertFalse(is_gephi_visualization_seed_request("The sample seed is 42"))

    def test_visualization_seed_loader_validates_graph_identity_and_styles(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            graph_path = root / "overview.gexf"
            graph_path.write_text(
                """<?xml version="1.0" encoding="UTF-8"?>
<gexf xmlns="http://gexf.net/1.3" xmlns:viz="http://gexf.net/1.3/viz" version="1.3">
  <graph mode="static" defaultedgetype="directed">
    <nodes>
      <node id="n1" label="One"><viz:size value="50"/><viz:color r="1" g="2" b="3" a="0.94"/></node>
      <node id="n2" label="Two"><viz:size value="80"/><viz:color r="4" g="5" b="6" a="1"/></node>
    </nodes>
    <edges><edge id="e1" source="n1" target="n2"><viz:color r="7" g="8" b="9" a="0.72"/></edge></edges>
  </graph>
</gexf>""",
                encoding="utf-8",
            )
            preset_path = root / "seed.json.gz"
            preset = {
                "schema_version": 1,
                "seed": 42,
                "case_id": "case",
                "dataset_key": "harvard",
                "variant": "overview",
                "source_graph_sha256": hashlib.sha256(graph_path.read_bytes()).hexdigest(),
                "node_count": 2,
                "edge_count": 1,
                "layout": {"algorithm": "ForceAtlas 2", "properties": {}},
                "visualization": {"node_scale": 1.0},
                "positions": {"n1": [10, 20, 0], "n2": [30, 40, 0]},
            }
            with gzip.open(preset_path, "wt", encoding="utf-8") as handle:
                json.dump(preset, handle)
            metadata = {
                "case_id": "case",
                "dataset_key": "harvard",
                "dataset_label": "Harvard",
                "variant": "overview",
            }
            with (
                patch(
                    "network.gephi_observer.gephi_visualization_preset_for_path",
                    return_value={"path": str(preset_path), "seed": 42},
                ),
                patch(
                    "network.gephi_observer.gephi_case_metadata_for_path",
                    return_value=metadata,
                ),
            ):
                loaded = load_gephi_visualization_seed(42, graph_path)
                graph_path.write_text(
                    graph_path.read_text(encoding="utf-8") + "\n",
                    encoding="utf-8",
                )
                stale = load_gephi_visualization_seed(42, graph_path)

        self.assertTrue(loaded["valid"])
        self.assertEqual(loaded["nodes"]["n1"]["x"], 10.0)
        self.assertEqual(loaded["nodes"]["n1"]["size"], 50.0)
        self.assertIn("color_rgba", loaded["nodes"]["n1"])
        self.assertIn("color_rgba", loaded["edges"]["e1"])
        self.assertFalse(stale["valid"])
        self.assertIn("source_graph_sha256", stale["error"])

    def test_live_layout_request_is_detected_without_matching_layout_questions(self) -> None:
        self.assertTrue(
            is_gephi_layout_edit_request(
                "Apply ForceAtlas2 with scaling ratio 24 and prevent overlap"
            )
        )
        self.assertTrue(is_gephi_layout_edit_request("把布局的重力调整到 1.5"))
        self.assertTrue(is_gephi_layout_edit_request("Make the nodes more spread out"))
        self.assertFalse(is_gephi_layout_edit_request("What layout is currently active?"))
        self.assertFalse(is_gephi_layout_edit_request("Apply the same layout as University A"))

    def test_layout_plan_validates_forceatlas_parameters_and_limits(self) -> None:
        plan = build_gephi_layout_plan(
            "Apply ForceAtlas2 with scaling ratio 24, gravity 1.5, "
            "prevent overlap, and run 250 iterations",
            synthetic_workspace_snapshot(),
            use_llm=False,
        )

        self.assertTrue(plan["valid"])
        self.assertEqual(plan["algorithm"], "ForceAtlas 2")
        self.assertEqual(plan["properties"]["scalingRatio"], 24.0)
        self.assertEqual(plan["properties"]["gravity"], 1.5)
        self.assertTrue(plan["properties"]["adjustSizes"])
        self.assertEqual(plan["iterations"], 250)

        invalid = build_gephi_layout_plan(
            "Apply ForceAtlas2 with scaling ratio 50000 and run 9000 iterations",
            synthetic_workspace_snapshot(),
            use_llm=False,
        )
        self.assertFalse(invalid["valid"])
        self.assertTrue(any("at most" in error for error in invalid["errors"]))
        self.assertTrue(any("iterations" in error for error in invalid["errors"]))

    def test_layout_plan_defaults_to_twenty_bounded_iterations(self) -> None:
        plan = build_gephi_layout_plan(
            "Apply ForceAtlas2 with scaling ratio 12 and gravity 1.0",
            synthetic_workspace_snapshot(),
            use_llm=False,
        )

        self.assertTrue(plan["valid"])
        self.assertEqual(plan["iterations"], 20)

    def test_layout_plan_maps_live_gephi_property_keys_and_prefers_specific_layout(self) -> None:
        snapshot = synthetic_workspace_snapshot()
        snapshot["layout_schema"] = [
            {
                "algorithm": "Force Atlas",
                "properties": [
                    {
                        "key": "forceAtlas.gravity.name",
                        "property_name": "Gravity",
                        "type": "java.lang.Double",
                        "current": 30.0,
                    }
                ],
            },
            {
                "algorithm": "ForceAtlas 2",
                "properties": [
                    {
                        "key": "ForceAtlas2.scalingRatio.name",
                        "property_name": "Scaling",
                        "type": "java.lang.Double",
                        "current": 10.0,
                    },
                    {
                        "key": "ForceAtlas2.adjustSizes.name",
                        "property_name": "Prevent Overlap",
                        "type": "java.lang.Boolean",
                        "current": False,
                    },
                ],
            },
        ]

        plan = build_gephi_layout_plan(
            "Apply ForceAtlas2 with scaling ratio 12 and prevent overlap",
            snapshot,
            use_llm=False,
        )

        self.assertTrue(plan["valid"])
        self.assertEqual(plan["algorithm"], "ForceAtlas 2")
        self.assertEqual(plan["properties"]["ForceAtlas2.scalingRatio.name"], 12.0)
        self.assertTrue(plan["properties"]["ForceAtlas2.adjustSizes.name"])

        qualitative = build_gephi_layout_plan(
            "Make the nodes more spread out",
            snapshot,
            use_llm=False,
        )
        self.assertTrue(qualitative["valid"])
        self.assertEqual(qualitative["algorithm"], "ForceAtlas 2")
        self.assertIn("ForceAtlas2.scalingRatio.name", qualitative["properties"])

        invalid = build_gephi_layout_plan(
            "Apply ForceAtlas2 with scaling ratio 50000",
            snapshot,
            use_llm=False,
        )
        self.assertFalse(invalid["valid"])
        self.assertTrue(any("at most" in error for error in invalid["errors"]))

    def test_live_coloring_request_is_detected(self) -> None:
        self.assertTrue(
            is_gephi_appearance_edit_request(
                "Color the nodes by community and edges by edge type"
            )
        )
        self.assertTrue(is_gephi_appearance_edit_request("恢复原来的配色"))
        self.assertTrue(
            is_gephi_appearance_edit_request(
                "Color science and technology nodes by their semantic categories."
            )
        )
        self.assertFalse(
            is_gephi_appearance_edit_request(
                "Explain the color pattern in the selected cluster"
            )
        )

    def test_modularity_coloring_paraphrases_share_one_compound_plan(self) -> None:
        snapshot = synthetic_workspace_snapshot()
        for node in snapshot["nodes"]:
            node["attributes"] = {"node_type": "paper"}
        prompts = [
            "Color nodes by modularity class.",
            "Use the modularity partition to color every node.",
            "Give each detected community a different node color.",
            "Shade the vertices according to their community assignment.",
            "Apply community-based coloring to the graph.",
            "Map community membership to node color.",
            "Recolor all vertices from the detected modularity groups.",
        ]

        for prompt in prompts:
            with self.subTest(prompt=prompt):
                plan = build_gephi_action_plan(prompt, snapshot, use_llm=False)
                self.assertTrue(plan["valid"])
                self.assertEqual(plan["target_scope"], "whole_graph")
                self.assertIn("run_modularity", plan["operation_ids"])
                self.assertIn(
                    "apply_node_partition_color",
                    plan["operation_ids"],
                )
                self.assertLess(
                    plan["operation_ids"].index("run_modularity"),
                    plan["operation_ids"].index("apply_node_partition_color"),
                )

    def test_modularity_coloring_paraphrases_with_existing_partition_skip_statistics(self) -> None:
        snapshot = synthetic_workspace_snapshot()
        prompts = [
            "Color the graph by modularity class.",
            "Partition-color all vertices using their community IDs.",
            "Encode node hue with the detected community assignment.",
            "Paint each modularity group in a distinct color.",
            "Visualize communities as different node colors.",
            "Map the existing community partition to node colors.",
            "Use a separate color for every existing community.",
        ]

        for prompt in prompts:
            with self.subTest(prompt=prompt):
                plan = build_gephi_action_plan(prompt, snapshot, use_llm=False)
                self.assertEqual(plan["target_scope"], "whole_graph")
                self.assertNotIn("run_modularity", plan["operation_ids"])
                self.assertIn("apply_node_partition_color", plan["operation_ids"])

    def test_node_size_and_display_requests_build_executable_plans(self) -> None:
        snapshot = synthetic_workspace_snapshot()
        size_prompts = [
            "Size nodes by degree.",
            "Scale vertex size according to connectivity.",
            "Use node size to represent degree.",
            "Make node sizes proportional to citation count.",
            "Vary vertex size based on paper count.",
        ]
        display_prompts = [
            "Show node labels.",
            "Make the edges thicker.",
            "Avoid overlapping labels.",
            "Increase the label size.",
            "Hide all graph edges.",
        ]
        for prompt in size_prompts:
            with self.subTest(prompt=prompt):
                self.assertIn(
                    "apply_node_size",
                    build_gephi_action_plan(prompt, snapshot, use_llm=False)["operation_ids"],
                )
        for prompt in display_prompts:
            with self.subTest(prompt=prompt):
                self.assertIn(
                    "apply_visualization",
                    build_gephi_action_plan(prompt, snapshot, use_llm=False)["operation_ids"],
                )

    def test_all_gephi_action_families_accept_five_english_phrasings(self) -> None:
        prompts_by_operation = {
            "run_modularity": [
                "Run community detection.",
                "Compute a modularity partition.",
                "Find the communities in this network.",
                "Detect community structure across the graph.",
                "Calculate modularity for the current graph.",
            ],
            "run_pagerank": [
                "Run PageRank.",
                "Compute page rank for all nodes.",
                "Rank the graph with PageRank.",
                "Calculate node PageRank scores.",
                "Find important nodes using PageRank.",
            ],
            "run_clustering": [
                "Compute the clustering coefficient.",
                "Run average clustering analysis.",
                "Calculate local clustering for the nodes.",
                "Measure triangle-based clustering.",
                "Find the graph clustering coefficients.",
            ],
            "run_graph_distance": [
                "Compute the network diameter.",
                "Calculate average path length.",
                "Run shortest-path distance analysis.",
                "Measure distances across the graph.",
                "Find the diameter and path lengths.",
            ],
            "apply_node_partition_color": [
                "Color nodes by modularity class.",
                "Give every detected community a separate node color.",
                "Shade vertices according to their community assignment.",
                "Map modularity groups to different node colors.",
                "Use the community partition to recolor the nodes.",
            ],
            "apply_appearance": [
                "Color nodes by semantic group.",
                "Map node colors to domain.",
                "Use different colors for each node type.",
                "Encode edge type using edge color.",
                "Recolor vertices according to field.",
            ],
            "apply_node_size": [
                "Size nodes by degree.",
                "Map PageRank to node size.",
                "Make node sizes proportional to citation count.",
                "Encode paper count as vertex size.",
                "Vary node size based on connectivity.",
            ],
            "apply_visualization": [
                "Show node labels.",
                "Hide all edges.",
                "Make the edge lines thicker.",
                "Increase the label size.",
                "Prevent node label overlap.",
            ],
            "run_layout": [
                "Apply ForceAtlas2.",
                "Run a force-directed layout.",
                "Arrange this graph with Force Atlas 2.",
                "Spread the nodes out using ForceAtlas2.",
                "Set the layout to Force Atlas 2.",
            ],
            "summarize_graph": [
                "Summarize the current graph.",
                "Describe the whole network.",
                "What are the main patterns in this graph?",
                "Explain the overall graph structure.",
                "Give me an overview of this network.",
            ],
            "summarize_selection": [
                "What does the node I just clicked represent?",
                "Describe the selected cluster.",
                "Analyze the brushed neighborhood.",
                "Summarize my current selection.",
                "What is in the lassoed area?",
            ],
            "compare_datasets": [
                "Compare Harvard and Stanford.",
                "Contrast University A with University B.",
                "How do these two university networks differ?",
                "Compare the current dataset to the previous dataset.",
                "What differs between the Harvard and Stanford graphs?",
            ],
            "apply_new_filter": [
                "Filter the graph to paper nodes.",
                "Keep only patent nodes in the network.",
                "Show only edges above weight 3.",
                "Exclude isolated nodes from the graph.",
                "Hide all technology nodes.",
            ],
            "export_graph": [
                "Export the graph as GEXF.",
                "Save this network as GraphML.",
                "Write the graph to a CSV file.",
                "Export the current visualization as PNG.",
                "Save the network to PDF.",
            ],
        }
        unsupported = {"apply_new_filter", "export_graph"}

        for operation_id, prompts in prompts_by_operation.items():
            self.assertGreaterEqual(len(prompts), 5)
            for prompt in prompts:
                with self.subTest(operation_id=operation_id, prompt=prompt):
                    plan = build_gephi_action_plan(prompt, {}, use_llm=False)
                    self.assertIn(operation_id, plan["operation_ids"])
                    self.assertEqual(plan["valid"], operation_id not in unsupported)

    def test_gephi_case_opening_accepts_five_english_phrasings(self) -> None:
        prompts = [
            "Open Harvard in Gephi.",
            "Load the University A graph.",
            "Show me Harvard's network.",
            "Explore the University A dataset in Gephi.",
            "Inspect the Harvard overview graph.",
        ]

        for prompt in prompts:
            with self.subTest(prompt=prompt):
                resolved = resolve_gephi_case_request(prompt)
                self.assertIsNotNone(resolved)
                self.assertEqual(resolved["target_key"], "harvard")
                self.assertEqual(resolved["action"], "observe")

    def test_gephi_transfer_accepts_five_english_phrasings(self) -> None:
        prompts = [
            "Analyze University B in the same way as University A.",
            "Apply the same settings from Harvard to Stanford.",
            "Reuse the Harvard layout for Stanford.",
            "Use the same exploration method on University B.",
            "Repeat the University A analysis for University B.",
        ]

        for prompt in prompts:
            with self.subTest(prompt=prompt):
                intent = classify_gephi_followup_intent(prompt, use_llm=False)
                self.assertTrue(
                    set(intent["requested_context_types"])
                    & {"configuration", "exploration"}
                )

    def test_visualization_seed_replay_accepts_five_english_phrasings(self) -> None:
        prompts = [
            "Apply visualization seed 42.",
            "Use preset seed 42.",
            "Load seed 42.",
            "Restore visualization seed 42.",
            "Replay preset seed 42.",
        ]

        for prompt in prompts:
            with self.subTest(prompt=prompt):
                self.assertTrue(is_gephi_visualization_seed_request(prompt))

    def test_coloring_undo_accepts_five_english_phrasings(self) -> None:
        prompts = [
            "Undo the coloring.",
            "Undo the color changes.",
            "Revert the node colors.",
            "Restore the previous coloring.",
            "Bring back the previous colors.",
        ]

        for prompt in prompts:
            with self.subTest(prompt=prompt):
                plan = build_gephi_appearance_plan(
                    prompt,
                    synthetic_workspace_snapshot(),
                    use_llm=False,
                )
                self.assertEqual(plan["action"], "undo")
                self.assertTrue(plan["valid"])

    def test_filter_and_export_requests_report_explicit_capability_gaps(self) -> None:
        snapshot = synthetic_workspace_snapshot()
        cases = {
            "Filter the graph to keep only paper nodes.": "apply_new_filter",
            "Export the network as a GraphML file.": "export_graph",
        }
        for prompt, operation_id in cases.items():
            with self.subTest(prompt=prompt):
                plan = build_gephi_action_plan(prompt, snapshot, use_llm=False)
                self.assertFalse(plan["valid"])
                self.assertIn(operation_id, plan["operation_ids"])
                self.assertTrue(
                    any(operation_id in error for error in plan["errors"])
                )

    def test_existing_community_attribute_skips_recomputing_modularity(self) -> None:
        plan = build_gephi_action_plan(
            "Paint nodes according to the existing community partition.",
            synthetic_workspace_snapshot(),
            use_llm=False,
        )

        self.assertNotIn("run_modularity", plan["operation_ids"])
        self.assertIn("apply_node_partition_color", plan["operation_ids"])

    def test_global_community_summary_does_not_require_a_selection(self) -> None:
        plan = build_gephi_action_plan(
            "Describe the largest communities found by the modularity analysis.",
            {"nodes": [], "edges": []},
            use_llm=False,
        )

        self.assertEqual(plan["target_scope"], "whole_graph")
        self.assertIn("run_modularity", plan["operation_ids"])
        self.assertIn("summarize_graph", plan["operation_ids"])
        self.assertNotIn("summarize_selection", plan["operation_ids"])

    def test_selected_community_summary_keeps_selection_scope(self) -> None:
        plan = build_gephi_action_plan(
            "Describe the community I just selected.",
            synthetic_workspace_snapshot(),
            use_llm=False,
        )

        self.assertEqual(plan["target_scope"], "current_selection")
        self.assertEqual(plan["operation_ids"], ["summarize_selection"])

    def test_statistics_execution_verifies_generated_modularity_attribute(self) -> None:
        before_snapshot = synthetic_workspace_snapshot()
        for node in before_snapshot["nodes"]:
            node["attributes"] = {"node_type": "paper"}
        after_snapshot = copy.deepcopy(before_snapshot)
        for index, node in enumerate(after_snapshot["nodes"]):
            node["attributes"]["Modularity Class"] = index % 2
        before_session = {
            "session_id": "gephi-statistics",
            "session_dir": "/tmp/gephi-statistics",
            "workspace_snapshot": before_snapshot,
        }
        after_session = {
            **before_session,
            "workspace_snapshot": after_snapshot,
        }
        active = {
            "session_id": "gephi-statistics",
            "command_path": "/tmp/gephi-statistics/commands.jsonl",
        }
        with (
            patch("network.gephi_observer.reconcile_active_gephi_session", return_value={"active": True}),
            patch("network.gephi_observer.ensure_active_gephi_workspace_ready", return_value={"ok": True}),
            patch("network.gephi_observer.read_active_gephi_session", return_value=active),
            patch(
                "network.gephi_observer.capture_live_gephi_checkpoint",
                side_effect=[
                    {"ok": True, "live": True, "checkpoint_id": "before", "session": before_session},
                    {"ok": True, "live": True, "checkpoint_id": "after", "session": after_session},
                ],
            ),
            patch("network.gephi_observer._append_gephi_bridge_command") as append_command,
            patch(
                "network.gephi_observer._wait_for_gephi_command",
                return_value={
                    "type": "command_completed",
                    "result": {"metrics": {"modularity": 0.42}},
                },
            ),
            patch("network.gephi_observer.persist_gephi_session_state"),
            patch("network.gephi_observer.write_json"),
        ):
            result = execute_live_gephi_statistics(
                ["modularity"],
                request="Run modularity",
            )

        self.assertTrue(result["ok"])
        self.assertEqual(
            result["record"]["generated_attributes"]["community_partition"],
            "Modularity Class",
        )
        self.assertEqual(append_command.call_args.args[1]["type"], "run_statistics")

    def test_node_size_execution_uses_visualization_preset_and_verifies_sizes(self) -> None:
        before_snapshot = synthetic_workspace_snapshot()
        for node in before_snapshot["nodes"]:
            node["size"] = 1.0
        after_snapshot = copy.deepcopy(before_snapshot)
        expected = {"a": 72.0, "b": 12.0, "c": 12.0}
        for node in after_snapshot["nodes"]:
            node["size"] = expected[node["id"]]
        before_session = {
            "session_id": "gephi-size",
            "session_dir": "/tmp/gephi-size",
            "workspace_snapshot": before_snapshot,
        }
        after_session = {**before_session, "workspace_snapshot": after_snapshot}
        active = {"session_id": "gephi-size", "command_path": "/tmp/gephi-size/commands.jsonl"}
        with (
            patch("network.gephi_observer.reconcile_active_gephi_session", return_value={"active": True}),
            patch("network.gephi_observer.ensure_active_gephi_workspace_ready", return_value={"ok": True}),
            patch("network.gephi_observer.read_active_gephi_session", return_value=active),
            patch(
                "network.gephi_observer.capture_live_gephi_checkpoint",
                side_effect=[
                    {"ok": True, "live": True, "checkpoint_id": "before", "session": before_session},
                    {"ok": True, "live": True, "checkpoint_id": "after", "session": after_session},
                ],
            ),
            patch("network.gephi_observer._append_gephi_bridge_command") as append_command,
            patch(
                "network.gephi_observer._wait_for_gephi_command",
                return_value={"type": "command_completed", "result": {"changed_nodes": 3}},
            ),
            patch("network.gephi_observer.persist_gephi_session_state"),
            patch("network.gephi_observer.write_json"),
        ):
            result = execute_live_gephi_node_size_edit("Size nodes by degree.")

        self.assertTrue(result["ok"])
        self.assertEqual(result["record"]["attribute"], "degree")
        self.assertEqual(
            append_command.call_args.args[1]["type"],
            "apply_visualization_preset",
        )

    def test_visualization_execution_verifies_label_and_edge_changes(self) -> None:
        before_snapshot = synthetic_workspace_snapshot()
        before_snapshot["visualization_configuration"] = {
            "show_node_labels": False,
            "edge_scale": 1.0,
        }
        after_snapshot = copy.deepcopy(before_snapshot)
        after_snapshot["visualization_configuration"] = {
            "show_node_labels": True,
            "show_edges": True,
            "edge_scale": 1.5,
        }
        before_session = {
            "session_id": "gephi-display",
            "session_dir": "/tmp/gephi-display",
            "workspace_snapshot": before_snapshot,
        }
        after_session = {**before_session, "workspace_snapshot": after_snapshot}
        active = {"session_id": "gephi-display", "command_path": "/tmp/gephi-display/commands.jsonl"}
        with (
            patch("network.gephi_observer.reconcile_active_gephi_session", return_value={"active": True}),
            patch("network.gephi_observer.ensure_active_gephi_workspace_ready", return_value={"ok": True}),
            patch("network.gephi_observer.read_active_gephi_session", return_value=active),
            patch(
                "network.gephi_observer.capture_live_gephi_checkpoint",
                side_effect=[
                    {"ok": True, "live": True, "checkpoint_id": "before", "session": before_session},
                    {"ok": True, "live": True, "checkpoint_id": "after", "session": after_session},
                ],
            ),
            patch("network.gephi_observer._append_gephi_bridge_command") as append_command,
            patch(
                "network.gephi_observer._wait_for_gephi_command",
                return_value={"type": "command_completed", "result": {"applied": ["visualization"]}},
            ),
            patch("network.gephi_observer.persist_gephi_session_state"),
            patch("network.gephi_observer.write_json"),
        ):
            result = execute_live_gephi_visualization_edit(
                "Show node labels and make the edges thicker."
            )

        self.assertTrue(result["ok"])
        self.assertEqual(append_command.call_args.args[1]["type"], "apply_configuration")

    def test_clicked_focus_becomes_a_single_node_selection_observation(self) -> None:
        events = canonicalize_gephi_events(
            [
                {
                    "type": "citation_focus_locked",
                    "capture_level": "app_event",
                    "node_id": "a",
                    "node_ids": ["a"],
                    "node_label": "Alpha",
                    "node_type": "paper",
                    "neighbor_count": 2,
                    "connector_count": 3,
                }
            ],
            [],
            "session-click",
            Path("/tmp/network.gexf"),
        )

        observations = build_gephi_semantic_observations(
            events,
            synthetic_snapshot(),
            "/tmp/network.gexf",
        )
        selection = next(
            item
            for item in observations
            if item["observation_type"] == "selection"
            and item["form"] == "descriptive"
        )

        self.assertEqual(selection["node_ids"], ["a"])
        self.assertIn("Alpha", selection["observed_fact"])
        self.assertEqual(selection["metrics"]["focus_node_type"], "paper")

    def test_clicked_focus_survives_transient_empty_selection_until_unlock(self) -> None:
        locked_events = [
            {
                "type": "citation_focus_locked",
                "capture_level": "app_event",
                "node_id": "a",
                "node_ids": ["a"],
                "node_label": "Alpha",
                "node_type": "paper",
                "neighbor_count": 2,
                "connector_count": 3,
            },
            {
                "type": "selection_changed",
                "capture_level": "state_sample",
                "selection_mode": "direct",
                "node_ids": [],
                "node_labels": {},
            },
        ]

        def grounded_selection(events):
            canonical = canonicalize_gephi_events(
                events,
                [],
                "session-click-race",
                Path("/tmp/network.gexf"),
            )
            observations = build_gephi_semantic_observations(
                canonical,
                synthetic_snapshot(),
                "/tmp/network.gexf",
            )
            return build_gephi_grounding_selection(
                {
                    "session_id": "session-click-race",
                    "workspace_snapshot": synthetic_workspace_snapshot(),
                    "semantic_observations": observations,
                },
                "What does the node I just clicked represent?",
            )

        locked = grounded_selection(locked_events)
        self.assertEqual(locked["selected_node_ids"], ["a"])

        unlocked = grounded_selection(
            [
                *locked_events,
                {
                    "type": "citation_focus_unlocked",
                    "capture_level": "app_event",
                    "node_id": "a",
                    "reason": "canvas_click",
                },
            ]
        )
        self.assertEqual(unlocked["selected_node_ids"], [])
        self.assertIn(
            "selection_state",
            unlocked["evidence_sufficiency"]["missing_requirements"],
        )

    def test_native_cluster_selection_supersedes_clicked_focus(self) -> None:
        clicked = {
            "observation_id": "GO-click",
            "observation_type": "selection",
            "source_action": "citation_focus_locked",
            "node_ids": ["a"],
            "claim": "The user clicked and locked node Alpha.",
            "metrics": {},
        }
        cluster = {
            "observation_id": "GO-cluster",
            "observation_type": "selection",
            "source_action": "selection_changed",
            "node_ids": ["a", "b", "c"],
            "claim": "The user selected a three-node cluster.",
            "metrics": {"selection_mode": "rectangle"},
        }

        latest = latest_gephi_selection_observation([clicked, cluster])

        self.assertIsNotNone(latest)
        self.assertEqual(latest["observation_id"], "GO-cluster")
        self.assertEqual(latest["node_ids"], ["a", "b", "c"])

    def test_cluster_selection_clears_prior_click_lock_for_later_empty_state(self) -> None:
        observations = [
            {
                "observation_type": "selection",
                "source_action": "citation_focus_locked",
                "node_ids": ["a"],
                "claim": "The user clicked and locked node Alpha.",
                "metrics": {},
            },
            {
                "observation_type": "selection",
                "source_action": "selection_changed",
                "node_ids": ["a", "b"],
                "claim": "The user selected two nodes.",
                "metrics": {"selection_mode": "custom"},
            },
            {
                "observation_type": "selection_clear",
                "source_action": "selection_changed",
                "node_ids": [],
                "claim": "The active selection was cleared.",
                "metrics": {"selection_mode": "custom"},
            },
        ]

        self.assertIsNone(latest_gephi_selection_observation(observations))

    def test_appearance_plan_uses_real_node_and_edge_attributes(self) -> None:
        snapshot = synthetic_workspace_snapshot()
        for edge in snapshot["edges"]:
            edge["attributes"] = {
                "edge_type": "internal" if edge["id"] == "e1" else "bridge"
            }

        plan = build_gephi_appearance_plan(
            "Color nodes by community and edges by edge type",
            snapshot,
            use_llm=False,
        )

        self.assertTrue(plan["valid"])
        self.assertEqual(plan["node"]["attribute"], "community")
        self.assertEqual(plan["edge"]["attribute"], "edge_type")
        self.assertEqual(set(plan["node"]["category_colors"]), {"one", "two"})
        self.assertEqual(set(plan["edge"]["category_colors"]), {"internal", "bridge"})

    def test_node_only_coloring_does_not_modify_edges(self) -> None:
        snapshot = synthetic_workspace_snapshot()

        plan = build_gephi_appearance_plan(
            "Color the nodes by community",
            snapshot,
            use_llm=False,
        )

        self.assertTrue(plan["valid"])
        self.assertIsNotNone(plan["node"])
        self.assertIsNone(plan["edge"])

    def test_explicit_category_colors_override_default_palette(self) -> None:
        snapshot = synthetic_workspace_snapshot()
        for node, node_type in zip(snapshot["nodes"], ["paper", "paper", "patent"]):
            node["attributes"] = {"node_type": node_type}

        plan = build_gephi_appearance_plan(
            "Color paper nodes blue and patent nodes orange",
            snapshot,
            use_llm=False,
        )

        self.assertTrue(plan["valid"])
        colors = plan["node"]["category_colors"]
        self.assertNotEqual(colors["paper"], colors["patent"])
        self.assertEqual(colors["paper"] & 0xFFFFFF, 0x0072B2)
        self.assertEqual(colors["patent"] & 0xFFFFFF, 0xD55E00)

    def test_live_appearance_execution_waits_and_verifies_snapshot(self) -> None:
        before_snapshot = synthetic_workspace_snapshot()
        plan = build_gephi_appearance_plan(
            "Color nodes by community and edges by edge type",
            {
                **before_snapshot,
                "edges": [
                    {**edge, "attributes": {"edge_type": edge_type}}
                    for edge, edge_type in zip(
                        before_snapshot["edges"],
                        ["internal", "bridge"],
                    )
                ],
            },
            use_llm=False,
        )
        after_snapshot = copy.deepcopy(before_snapshot)
        node_colors = plan["node"]["category_colors"]
        for node in after_snapshot["nodes"]:
            node["color_rgba"] = node_colors[node["attributes"]["community"]]
        edge_colors = plan["edge"]["category_colors"]
        for edge, edge_type in zip(after_snapshot["edges"], ["internal", "bridge"]):
            edge["attributes"] = {"edge_type": edge_type}
            edge["color_rgba"] = edge_colors[edge_type]
        before_session = {
            "session_id": "gephi-live-color",
            "session_dir": "/tmp/gephi-live-color",
            "workspace_snapshot": {
                **before_snapshot,
                "edges": [
                    {**edge, "attributes": {"edge_type": edge_type}}
                    for edge, edge_type in zip(
                        before_snapshot["edges"],
                        ["internal", "bridge"],
                    )
                ],
            },
        }
        after_session = {
            **before_session,
            "workspace_snapshot": after_snapshot,
        }
        active = {
            "session_id": "gephi-live-color",
            "command_path": "/tmp/gephi-live-color/commands.jsonl",
        }
        with (
            patch("network.gephi_observer.reconcile_active_gephi_session", return_value={"active": True}),
            patch("network.gephi_observer.read_active_gephi_session", return_value=active),
            patch(
                "network.gephi_observer.capture_live_gephi_checkpoint",
                side_effect=[
                    {"ok": True, "live": True, "checkpoint_id": "before", "session": before_session},
                    {"ok": True, "live": True, "checkpoint_id": "after", "session": after_session},
                ],
            ),
            patch("network.gephi_observer.build_gephi_appearance_plan", return_value=plan),
            patch("network.gephi_observer._append_gephi_bridge_command") as append_command,
            patch(
                "network.gephi_observer._wait_for_gephi_command",
                return_value={
                    "type": "command_completed",
                    "result": {"changed_nodes": 3, "changed_edges": 2},
                },
            ),
            patch("network.gephi_observer.persist_gephi_session_state"),
            patch("network.gephi_observer.write_json"),
        ):
            result = execute_live_gephi_appearance_edit(
                "Color nodes by community and edges by edge type",
                use_llm=False,
            )

        self.assertTrue(result["ok"])
        self.assertEqual(result["record"]["verification"]["status"], "verified")
        self.assertEqual(append_command.call_args.args[1]["type"], "apply_colors")

    def test_live_layout_execution_waits_and_verifies_snapshot(self) -> None:
        before_snapshot = synthetic_workspace_snapshot()
        for node in before_snapshot["nodes"]:
            node["x"] = 0.0
            node["y"] = 0.0
        plan = build_gephi_layout_plan(
            "Apply ForceAtlas2 with scaling ratio 24 and run 100 iterations",
            before_snapshot,
            use_llm=False,
        )
        after_snapshot = copy.deepcopy(before_snapshot)
        after_snapshot["active_layout"] = "ForceAtlas 2"
        after_snapshot["layout_configuration"] = {"scalingRatio": 24.0}
        for index, node in enumerate(after_snapshot["nodes"], start=1):
            node["x"] = float(index * 10)
            node["y"] = float(index * -5)
        before_session = {
            "session_id": "gephi-live-layout",
            "session_dir": "/tmp/gephi-live-layout",
            "workspace_snapshot": before_snapshot,
        }
        after_session = {
            **before_session,
            "workspace_snapshot": after_snapshot,
        }
        active = {
            "session_id": "gephi-live-layout",
            "command_path": "/tmp/gephi-live-layout/commands.jsonl",
        }
        with (
            patch("network.gephi_observer.reconcile_active_gephi_session", return_value={"active": True}),
            patch("network.gephi_observer.read_active_gephi_session", return_value=active),
            patch(
                "network.gephi_observer.capture_live_gephi_checkpoint",
                side_effect=[
                    {"ok": True, "live": True, "checkpoint_id": "before", "session": before_session},
                    {"ok": True, "live": True, "checkpoint_id": "after", "session": after_session},
                ],
            ),
            patch("network.gephi_observer.build_gephi_layout_plan", return_value=plan),
            patch("network.gephi_observer._append_gephi_bridge_command") as append_command,
            patch(
                "network.gephi_observer._wait_for_gephi_command",
                return_value={
                    "type": "command_completed",
                    "result": {"applied": ["layout:ForceAtlas 2", "layout_iterations_completed:100"], "warnings": []},
                },
            ),
            patch("network.gephi_observer.persist_gephi_session_state") as persist,
            patch("network.gephi_observer.write_json"),
        ):
            result = execute_live_gephi_layout_edit(
                "Apply ForceAtlas2 with scaling ratio 24 and run 100 iterations",
                use_llm=False,
            )

        self.assertTrue(result["ok"])
        self.assertEqual(result["record"]["verification"]["status"], "verified")
        self.assertEqual(result["record"]["verification"]["moved_nodes"], 3)
        command = append_command.call_args.args[1]
        self.assertEqual(command["type"], "run_layout")
        self.assertEqual(command["payload"]["iterations"], 100)
        self.assertEqual(command["payload"]["layout"]["properties"]["scalingRatio"], 24.0)
        self.assertTrue(command["payload"]["cancel_path"].endswith(".layout-cancel"))
        self.assertEqual(persist.call_args.args[0]["layout_edits"][0]["plan"]["algorithm"], "ForceAtlas 2")

    def test_live_layout_cancellation_retains_checkpoint_and_records_provenance(self) -> None:
        before_snapshot = synthetic_workspace_snapshot()
        after_snapshot = copy.deepcopy(before_snapshot)
        after_snapshot["active_layout"] = "ForceAtlas 2"
        after_session = {
            "session_id": "gephi-cancelled-layout",
            "session_dir": "/tmp/gephi-cancelled-layout",
            "workspace_snapshot": after_snapshot,
        }
        before_session = {**after_session, "workspace_snapshot": before_snapshot}
        active = {
            "session_id": "gephi-cancelled-layout",
            "session_dir": "/tmp/gephi-cancelled-layout",
            "command_path": "/tmp/gephi-cancelled-layout/commands.jsonl",
        }
        plan = build_gephi_layout_plan(
            "Apply ForceAtlas2 and run 500 iterations",
            before_snapshot,
            use_llm=False,
        )
        with (
            patch("network.gephi_observer.reconcile_active_gephi_session", return_value={"active": True}),
            patch("network.gephi_observer.read_active_gephi_session", return_value=active),
            patch(
                "network.gephi_observer.capture_live_gephi_checkpoint",
                side_effect=[
                    {"ok": True, "live": True, "checkpoint_id": "before", "session": before_session},
                    {"ok": True, "live": True, "checkpoint_id": "after", "session": after_session},
                ],
            ),
            patch("network.gephi_observer.build_gephi_layout_plan", return_value=plan),
            patch("network.gephi_observer._append_gephi_bridge_command"),
            patch(
                "network.gephi_observer._wait_for_gephi_command",
                return_value={
                    "type": "command_completed",
                    "result": {
                        "applied": ["layout:ForceAtlas 2", "layout_cancelled_by_user"],
                        "warnings": ["Layout was cancelled; the latest graph state was retained."],
                    },
                },
            ),
            patch("network.gephi_observer.persist_gephi_session_state") as persist,
            patch("network.gephi_observer.write_json"),
        ):
            result = execute_live_gephi_layout_edit(
                "Apply ForceAtlas2 and run 500 iterations",
                use_llm=False,
            )

        self.assertFalse(result["ok"])
        self.assertTrue(result["cancelled"])
        self.assertEqual(result["record"]["status"], "cancelled")
        self.assertEqual(result["record"]["verification"]["status"], "cancelled")
        self.assertTrue(persist.call_args.args[0]["layout_edits"][0]["cancelled"])

    def test_live_visualization_seed_replay_is_checkpointed_and_verified(self) -> None:
        before_snapshot = synthetic_workspace_snapshot()
        after_snapshot = copy.deepcopy(before_snapshot)
        after_snapshot["active_layout"] = "ForceAtlas 2"
        after_snapshot["visualization_configuration"] = {
            "node_scale": 1.0,
            "semantic_legend_enabled": True,
        }
        node_states = {}
        for index, node in enumerate(after_snapshot["nodes"], start=1):
            node.update(
                {
                    "x": float(index * 10),
                    "y": float(index * -5),
                    "z": 0.0,
                    "size": float(50 + index),
                    "color_rgba": -16777216 + index,
                }
            )
            node_states[node["id"]] = {
                key: node[key]
                for key in ("x", "y", "z", "size", "color_rgba")
            }
        edge_states = {}
        for index, edge in enumerate(after_snapshot["edges"], start=1):
            edge["color_rgba"] = -33554432 + index
            edge_states[edge["id"]] = {"color_rgba": edge["color_rgba"]}
        preset = {
            "valid": True,
            "seed": 42,
            "preset_path": "/tmp/seed-42.json.gz",
            "source_graph_sha256": "abc",
            "authored_from_session": "gephi-authored",
            "dataset_key": "harvard",
            "variant": "overview",
            "node_count": 3,
            "edge_count": 2,
            "layout": {"algorithm": "ForceAtlas 2", "properties": {}},
            "visualization": {
                "node_scale": 1.0,
                "semantic_legend_enabled": True,
            },
            "nodes": node_states,
            "edges": edge_states,
        }
        before_session = {
            "session_id": "gephi-seed",
            "session_dir": "/tmp/gephi-seed",
            "target": "/tmp/harvard-overview.gexf",
            "workspace_snapshot": before_snapshot,
        }
        after_session = {**before_session, "workspace_snapshot": after_snapshot}
        active = {
            "session_id": "gephi-seed",
            "command_path": "/tmp/gephi-seed/commands.jsonl",
            "bridge_handshake": {
                "capabilities": ["visualization.preset_replay"]
            },
        }
        with (
            patch("network.gephi_observer.reconcile_active_gephi_session", return_value={"active": True}),
            patch("network.gephi_observer.read_active_gephi_session", return_value=active),
            patch(
                "network.gephi_observer.capture_live_gephi_checkpoint",
                side_effect=[
                    {"ok": True, "live": True, "checkpoint_id": "before", "session": before_session},
                    {"ok": True, "live": True, "checkpoint_id": "after", "session": after_session},
                ],
            ),
            patch("network.gephi_observer.load_gephi_visualization_seed", return_value=preset),
            patch("network.gephi_observer._append_gephi_bridge_command") as append_command,
            patch(
                "network.gephi_observer._wait_for_gephi_command",
                return_value={
                    "type": "command_completed",
                    "result": {"changed_nodes": 3, "changed_edges": 2},
                },
            ),
            patch("network.gephi_observer.persist_gephi_session_state") as persist,
            patch("network.gephi_observer.write_json"),
        ):
            result = execute_live_gephi_visualization_seed(42)

        self.assertTrue(result["ok"])
        self.assertEqual(result["record"]["verification"]["status"], "verified")
        command = append_command.call_args.args[1]
        self.assertEqual(command["type"], "apply_visualization_preset")
        self.assertEqual(command["payload"]["seed"], 42)
        self.assertEqual(len(command["payload"]["nodes"]), 3)
        self.assertEqual(
            persist.call_args.args[0]["visualization_seed_replays"][0]["seed"],
            42,
        )

    def test_live_appearance_undo_verifies_previous_color_signature(self) -> None:
        snapshot = synthetic_workspace_snapshot()
        for node, color in zip(snapshot["nodes"], [-16776961, -65536, -16711936]):
            node["color_rgba"] = color
        for edge, color in zip(snapshot["edges"], [-16777216, -8355712]):
            edge["color_rgba"] = color
        signature = {
            "nodes": {node["id"]: node["color_rgba"] for node in snapshot["nodes"]},
            "edges": {edge["id"]: edge["color_rgba"] for edge in snapshot["edges"]},
        }
        session = {
            "session_id": "gephi-live-undo",
            "session_dir": "/tmp/gephi-live-undo",
            "workspace_snapshot": snapshot,
            "appearance_edits": [{"before_color_signature": signature}],
        }
        active = {
            "session_id": "gephi-live-undo",
            "command_path": "/tmp/gephi-live-undo/commands.jsonl",
        }
        with (
            patch("network.gephi_observer.reconcile_active_gephi_session", return_value={"active": True}),
            patch("network.gephi_observer.read_active_gephi_session", return_value=active),
            patch(
                "network.gephi_observer.capture_live_gephi_checkpoint",
                side_effect=[
                    {"ok": True, "live": True, "checkpoint_id": "before", "session": session},
                    {"ok": True, "live": True, "checkpoint_id": "after", "session": session},
                ],
            ),
            patch("network.gephi_observer._append_gephi_bridge_command") as append_command,
            patch(
                "network.gephi_observer._wait_for_gephi_command",
                return_value={
                    "type": "command_completed",
                    "result": {"restored_nodes": 3, "restored_edges": 2},
                },
            ),
            patch("network.gephi_observer.persist_gephi_session_state"),
            patch("network.gephi_observer.write_json"),
        ):
            result = execute_live_gephi_appearance_edit(
                "restore the previous coloring",
                use_llm=False,
            )

        self.assertTrue(result["ok"])
        self.assertEqual(append_command.call_args.args[1]["type"], "undo_colors")
        self.assertTrue(result["record"]["verification"]["color_signature_matches"])

    def test_gephi_context_json_checkpoints_active_session(self) -> None:
        state = copy.deepcopy(cli.DEFAULT_STATE)
        session = {
            "session_id": "gephi-json",
            "dataset": {"label": "University B"},
        }
        with (
            patch(
                "cli.read_active_gephi_session",
                return_value={"session_id": "gephi-json"},
            ),
            patch(
                "cli.capture_live_gephi_checkpoint",
                return_value={
                    "ok": True,
                    "live": True,
                    "checkpoint_path": "/tmp/GC-json.json",
                    "session": session,
                },
            ) as capture,
            patch("builtins.print") as output,
        ):
            cli.command_gephi_context(state, ["json"])

        capture.assert_called_once()
        rendered = output.call_args_list[-1].args[0]
        self.assertEqual(json.loads(rendered)["session_id"], "gephi-json")

    def test_workspace_snapshot_parses_only_the_active_graph(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            active = root / "active.gexf"
            sibling = root / "sibling.gexf"
            graph_text = (
                "<gexf xmlns='http://gexf.net/1.3'><graph>"
                "<nodes><node id='a'/></nodes><edges/></graph></gexf>"
            )
            active.write_text(graph_text, encoding="utf-8")
            sibling.write_text(graph_text, encoding="utf-8")

            snapshot = snapshot_workspace(active)
            records = {Path(item["path"]).name: item for item in snapshot["graphs"]}

        self.assertIn("graph", records["active.gexf"])
        self.assertNotIn("graph", records["sibling.gexf"])
        self.assertTrue(records["sibling.gexf"]["semantic_parse_deferred"])
        self.assertTrue(records["sibling.gexf"]["content_hash_deferred"])
        self.assertTrue(records["sibling.gexf"]["sha256"].startswith("metadata:"))

    def test_readable_memory_keeps_event_summary_without_event_payloads(self) -> None:
        memory = build_readable_memory(
            {
                "session_id": "gephi-memory",
                "dataset": {"label": "University B"},
                "bridge_events": {
                    "path": "/tmp/events.jsonl",
                    "event_count": 2,
                    "grouped_counts": {"selection": 2},
                    "events": [{"large": "payload"}, {"large": "payload"}],
                },
                "semantic_observations": [{"observation_id": "GO-1"}],
                "interaction_episodes": [{"episode_id": "GE-1"}],
            }
        )

        self.assertNotIn("events", memory["bridge_events"])
        self.assertEqual(memory["bridge_events"]["event_count"], 2)
        self.assertEqual(memory["semantic_observation_count"], 1)
        self.assertEqual(memory["interaction_episode_count"], 1)

    def test_conversation_packet_contains_clicked_node_and_neighbors(self) -> None:
        session = {
            "session_id": "gephi-conversation",
            "dataset": {
                "label": "Harvard overview",
                "case": {
                    "case_role": "university_a",
                    "dataset_label": "Harvard",
                },
            },
            "workspace_snapshot": synthetic_workspace_snapshot(),
            "grounded_conversation": [
                {
                    "question": "What is this area?",
                    "answer": "It contains Alpha and Beta.",
                    "selection_id": "GS-prior",
                }
            ],
        }
        selection = {
            "selection_id": "GS-current",
            "selected_node_ids": ["a"],
            "selected_observation_ids": ["GO-1"],
            "selected_event_ids": ["GE-1"],
            "subgraph_metrics": {"selected_node_count": 1, "boundary_edge_count": 2},
            "observations": [
                {
                    "observation_id": "GO-1",
                    "observation_type": "selection",
                    "observed_fact": "Alpha was selected.",
                    "capture_level": "state_sample",
                }
            ],
        }

        packet = build_gephi_conversation_evidence(session, selection)

        latest = packet["latest_selection"]
        self.assertEqual(packet["case_id"], "gephi")
        self.assertEqual(packet["schema_version"], "1.0")
        self.assertEqual(packet["case_payload"]["latest_selection"], latest)
        self.assertTrue(packet["provenance"]["common_ground_id"].startswith("CG-"))
        self.assertEqual(packet["dataset"]["case_role"], "university_a")
        self.assertEqual(packet["dataset"]["case_dataset_label"], "Harvard")
        self.assertEqual(latest["kind"], "single_node")
        self.assertEqual(latest["selected_nodes"][0]["label"], "Alpha")
        self.assertEqual(latest["selected_nodes"][0]["degree_in_captured_graph"], 2)
        self.assertEqual(len(latest["selected_nodes"][0]["incident_relations"]), 2)
        self.assertEqual(packet["prior_grounded_dialogue"][0]["selection_id"], "GS-prior")

    def test_conversation_packet_identifies_area_selection(self) -> None:
        packet = build_gephi_conversation_evidence(
            {
                "session_id": "gephi-area",
                "dataset": {"label": "University A"},
                "workspace_snapshot": synthetic_workspace_snapshot(),
            },
            {
                "selection_id": "GS-area",
                "selected_node_ids": ["a", "b"],
                "selected_observation_ids": ["GO-area"],
                "subgraph_metrics": {
                    "selected_node_count": 2,
                    "internal_edge_count": 1,
                    "boundary_edge_count": 1,
                    "density": 1.0,
                },
                "observations": [],
            },
        )

        latest = packet["latest_selection"]
        self.assertEqual(latest["kind"], "area_or_cluster")
        self.assertEqual(latest["selected_node_count"], 2)
        self.assertEqual(latest["subgraph_metrics"]["internal_edge_count"], 1)

    def test_conversation_packet_compacts_large_grounding_audit(self) -> None:
        selected_observation = {
            "observation_id": "GO-267",
            "observation_type": "selection",
            "observed_fact": "The latest Stanford cluster was selected.",
            "node_ids": ["a", "b"],
            "evidence_event_ids": ["GE-latest"],
        }
        relations = [
            {
                "relation_id": f"ER-{index}",
                "evidence_id": f"GO-{index}",
                "relation": "direct" if index == 267 else "unrelated",
                "selected": index == 267,
            }
            for index in range(268)
        ]
        session = {
            "session_id": "gephi-large-audit",
            "dataset": {"label": "Stanford overview"},
            "workspace_snapshot": synthetic_workspace_snapshot(),
            "semantic_observations": [selected_observation],
            "grounding_pipeline_runs": [
                {
                    "pipeline_id": "GP-large",
                    "case_id": "gephi",
                    "stages": [
                        {
                            "stage": "task_evidence_relations",
                            "output": {"relations": relations},
                        },
                        {
                            "stage": "sufficiency_and_evidence_package",
                            "output": {},
                            "provenance": {},
                        },
                    ],
                }
            ],
        }
        selection = {
            "selection_id": "GS-large",
            "grounding_pipeline_id": "GP-large",
            "request": "What does the cluster I selected represent?",
            "selected_node_ids": ["a", "b"],
            "selected_observation_ids": ["GO-267"],
            "selected_event_ids": ["GE-latest"],
            "observations": [selected_observation],
            "excluded": [
                {
                    "observation_id": f"GO-{index}",
                    "reason": "Not relevant to the current cluster question.",
                }
                for index in range(264)
            ],
            "evidence_sufficiency": {"status": "sufficient"},
        }

        packet = build_gephi_conversation_evidence(session, selection)

        self.assertLessEqual(len(packet["evidence_relations"]), 80)
        self.assertEqual(len(packet["excluded_evidence"]), 40)
        compaction = packet["provenance"]["package_compaction"]
        self.assertEqual(compaction["relations_total"], 268)
        self.assertEqual(compaction["excluded_total"], 264)
        self.assertGreater(compaction["relations_omitted"], 0)
        self.assertEqual(compaction["excluded_omitted"], 224)
        self.assertEqual(
            len(
                session["grounding_pipeline_runs"][0]["stages"][0]["output"][
                    "relations"
                ]
            ),
            268,
        )

    def test_active_gephi_routes_natural_dialogue_before_generic_router(self) -> None:
        state = copy.deepcopy(cli.DEFAULT_STATE)
        decision = {
            "explicit": False,
            "route": "gephi",
            "action": "confirm",
            "task_frame": {"domain": "gephi"},
        }
        with (
            patch("cli.semantic_external_app_decision", return_value=decision),
            patch("cli.read_review_state", return_value=None),
            patch(
                "cli.read_active_gephi_session",
                return_value={"session_id": "gephi-active"},
            ),
            patch("cli.resolve_gephi_case_request", return_value=None),
            patch("cli.record_semantic_route_decision"),
            patch("cli.command_gephi_analyze") as analyze,
            patch("cli.handle_semantic_external_app_route") as generic_route,
        ):
            cli.handle_natural_prompt(
                state,
                "Give me more info based on the node that I just clicked in Gephi.",
            )

        analyze.assert_called_once()
        generic_route.assert_not_called()

    def test_active_gephi_routes_community_coloring_to_action_planner(self) -> None:
        state = copy.deepcopy(cli.DEFAULT_STATE)
        decision = {
            "explicit": False,
            "route": "gephi",
            "action": "confirm",
            "task_frame": {"domain": "gephi"},
        }
        with (
            patch("cli.semantic_external_app_decision", return_value=decision),
            patch("cli.read_review_state", return_value=None),
            patch("cli.read_active_gephi_session", return_value={"session_id": "gephi-active"}),
            patch(
                "cli.read_gephi_session",
                return_value={"workspace_snapshot": {"nodes": [], "edges": []}},
            ),
            patch("cli.resolve_gephi_case_request", return_value=None),
            patch("cli.record_semantic_route_decision"),
            patch("cli.command_gephi_action") as action,
            patch("cli.command_gephi_appearance") as appearance,
            patch("cli.command_gephi_analyze") as analyze,
        ):
            cli.handle_natural_prompt(
                state,
                "Can you color the nodes by community and edges by relation type?",
            )

        action.assert_called_once()
        appearance.assert_not_called()
        analyze.assert_not_called()

    def test_active_gephi_routes_modularity_coloring_to_action_planner(self) -> None:
        state = copy.deepcopy(cli.DEFAULT_STATE)
        decision = {
            "explicit": False,
            "route": "gephi",
            "action": "confirm",
            "task_frame": {"domain": "gephi"},
        }
        with (
            patch("cli.semantic_external_app_decision", return_value=decision),
            patch("cli.read_review_state", return_value=None),
            patch("cli.read_active_gephi_session", return_value={"session_id": "gephi-active"}),
            patch("cli.read_gephi_session", return_value={"workspace_snapshot": {"nodes": [], "edges": []}}),
            patch("cli.resolve_gephi_case_request", return_value=None),
            patch("cli.record_semantic_route_decision"),
            patch("cli.command_gephi_action") as action,
            patch("cli.command_gephi_appearance") as appearance,
            patch("cli.command_gephi_analyze") as analyze,
        ):
            cli.handle_natural_prompt(
                state,
                "Use a different color for each modularity community.",
            )

        action.assert_called_once()
        appearance.assert_not_called()
        analyze.assert_not_called()

    def test_active_gephi_dispatches_every_action_family_to_its_executor(self) -> None:
        cases = {
            "Run community detection.": "action",
            "Compute PageRank for every node.": "action",
            "Calculate the clustering coefficient.": "action",
            "Measure the network diameter.": "action",
            "Color nodes by modularity class.": "action",
            "Color nodes by semantic group.": "appearance",
            "Make node sizes proportional to citation count.": "action",
            "Show node labels.": "action",
            "Apply ForceAtlas2.": "layout",
            "Summarize the current graph.": "analyze",
            "Describe the selected cluster.": "analyze",
            "Compare the current dataset to the previous dataset.": "analyze",
            "Filter the graph to paper nodes.": "action",
            "Export the graph as GEXF.": "action",
            "Replay preset seed 42.": "seed",
            "Highlight the largest node and tell me its total degree.": "action",
        }
        decision = {
            "explicit": False,
            "route": "gephi",
            "action": "confirm",
            "task_frame": {"domain": "gephi"},
        }

        for prompt, expected in cases.items():
            with self.subTest(prompt=prompt, expected=expected):
                state = copy.deepcopy(cli.DEFAULT_STATE)
                with (
                    patch("cli.semantic_external_app_decision", return_value=decision),
                    patch("cli.read_review_state", return_value=None),
                    patch(
                        "cli.read_active_gephi_session",
                        return_value={"session_id": "gephi-active"},
                    ),
                    patch(
                        "cli.read_gephi_session",
                        return_value={"workspace_snapshot": {}},
                    ),
                    patch("cli.resolve_gephi_case_request", return_value=None),
                    patch("cli.record_semantic_route_decision"),
                    patch("cli.command_gephi_action") as action,
                    patch("cli.command_gephi_layout") as layout,
                    patch("cli.command_gephi_appearance") as appearance,
                    patch("cli.command_gephi_analyze") as analyze,
                    patch("cli.command_gephi_visualization_seed") as seed,
                ):
                    cli.handle_natural_prompt(state, prompt)

                handlers = {
                    "action": action,
                    "layout": layout,
                    "appearance": appearance,
                    "analyze": analyze,
                    "seed": seed,
                }
                handlers[expected].assert_called_once()
                for name, handler in handlers.items():
                    if name != expected:
                        handler.assert_not_called()

    def test_active_gephi_action_preempts_existing_literature_review(self) -> None:
        state = copy.deepcopy(cli.DEFAULT_STATE)
        with (
            patch(
                "cli.read_review_state",
                return_value={"topic": "unrelated literature review"},
            ),
            patch(
                "cli.read_active_gephi_session",
                return_value={"session_id": "gephi-active"},
            ),
            patch(
                "cli.read_gephi_session",
                return_value={"workspace_snapshot": {}},
            ),
            patch("cli.resolve_gephi_case_request", return_value=None),
            patch("cli.semantic_external_app_decision") as semantic_route,
            patch("cli.dispatch_literature_natural_action") as literature_route,
            patch("cli.record_semantic_route_decision"),
            patch("cli.command_gephi_action") as gephi_action,
        ):
            cli.handle_natural_prompt(
                state,
                "Highlight the largest node and tell me the total degree.",
            )

        gephi_action.assert_called_once()
        semantic_route.assert_not_called()
        literature_route.assert_not_called()

    def test_active_gephi_node_followup_preempts_literature_highlight_route(self) -> None:
        state = copy.deepcopy(cli.DEFAULT_STATE)
        with (
            patch(
                "cli.read_review_state",
                return_value={"topic": "unrelated literature review"},
            ),
            patch(
                "cli.read_active_gephi_session",
                return_value={"session_id": "gephi-active"},
            ),
            patch(
                "cli.read_gephi_session",
                return_value={"workspace_snapshot": {}},
            ),
            patch("cli.resolve_gephi_case_request", return_value=None),
            patch("cli.semantic_external_app_decision") as semantic_route,
            patch("cli.dispatch_literature_natural_action") as literature_route,
            patch("cli.record_semantic_route_decision"),
            patch("cli.command_gephi_analyze") as gephi_analyze,
        ):
            cli.handle_natural_prompt(
                state,
                "Tell me more information about this node.",
            )

        gephi_analyze.assert_called_once()
        semantic_route.assert_not_called()
        literature_route.assert_not_called()

    def test_active_gephi_uses_allowlisted_llm_plan_for_ambiguous_action(self) -> None:
        state = copy.deepcopy(cli.DEFAULT_STATE)
        decision = {
            "explicit": False,
            "route": "gephi",
            "action": "confirm",
            "task_frame": {"domain": "gephi"},
        }
        llm_plan = {
            "target_scope": "whole_graph",
            "selected_operation_ids": ["run_layout"],
            "goal_summary": "Improve the spatial organization of the graph.",
            "confidence": 0.91,
            "rationale": "The request concerns spatial organization.",
        }
        with (
            patch("cli.semantic_external_app_decision", return_value=decision),
            patch("cli.read_review_state", return_value=None),
            patch(
                "cli.read_active_gephi_session",
                return_value={"session_id": "gephi-active"},
            ),
            patch("cli.read_gephi_session", return_value={"workspace_snapshot": {}}),
            patch("cli.resolve_gephi_case_request", return_value=None),
            patch("cli.record_semantic_route_decision"),
            patch(
                "network.gephi_observer.plan_gephi_actions_with_llm",
                return_value=(llm_plan, "LLM (test)"),
            ) as planner,
            patch("cli.command_gephi_layout") as layout,
            patch("cli.command_gephi_analyze") as analyze,
        ):
            cli.handle_natural_prompt(
                state,
                "Organize the spatial view for easier inspection.",
            )

        planner.assert_called_once()
        layout.assert_called_once()
        analyze.assert_not_called()

    def test_compound_statistics_request_runs_every_required_metric(self) -> None:
        state = copy.deepcopy(cli.DEFAULT_STATE)
        result = {
            "ok": True,
            "record": {
                "metrics_requested": ["pagerank", "clustering", "graph_distance"],
                "command_result": {"metrics": {}},
                "generated_attributes": {"pagerank": "PageRank"},
                "verification": {"status": "verified"},
            },
        }
        with (
            patch("cli.reconcile_active_gephi_session", return_value={"active": True}),
            patch("cli.read_gephi_session", return_value={"workspace_snapshot": {}}),
            patch("cli.execute_live_gephi_statistics", return_value=result) as statistics,
            patch("cli.render_gephi_statistics_result"),
            patch("cli.command_gephi_analyze") as analyze,
            patch("cli.log_event"),
        ):
            cli.command_gephi_action(
                state,
                ["Compute PageRank, clustering coefficient, and network diameter."],
            )

        statistics.assert_called_once_with(
            ["pagerank", "clustering", "graph_distance"],
            request="Compute PageRank, clustering coefficient, and network diameter.",
        )
        analyze.assert_called_once()

    def test_highest_degree_action_selects_node_without_llm_analysis(self) -> None:
        state = copy.deepcopy(cli.DEFAULT_STATE)
        result = {
            "ok": True,
            "record": {
                "selection_id": "GNS-test",
                "node": {"node_id": "a", "label": "Alpha", "total_degree": 9},
            },
        }
        with (
            patch("cli.reconcile_active_gephi_session", return_value={"active": True}),
            patch("cli.read_gephi_session", return_value={"workspace_snapshot": {}}),
            patch(
                "cli.execute_live_gephi_highest_degree_selection",
                return_value=result,
            ) as select_node,
            patch("cli.render_gephi_highest_degree_result"),
            patch("cli.command_gephi_analyze") as analyze,
            patch("cli.log_event"),
        ):
            cli.command_gephi_action(
                state,
                ["Highlight the largest node and tell me its total degree."],
            )

        select_node.assert_called_once_with(
            "Highlight the largest node and tell me its total degree."
        )
        analyze.assert_not_called()

    def test_pagerank_node_sizing_runs_statistic_before_size_edit(self) -> None:
        state = copy.deepcopy(cli.DEFAULT_STATE)
        statistics_result = {
            "ok": True,
            "record": {
                "metrics_requested": ["pagerank"],
                "command_result": {"metrics": {}},
                "generated_attributes": {"pagerank": "PageRank"},
                "verification": {"status": "verified"},
            },
        }
        size_result = {
            "ok": True,
            "record": {"edit_id": "GSE-test"},
        }
        calls = []

        def run_statistics(*args, **kwargs):
            calls.append("statistics")
            return statistics_result

        def run_size(*args, **kwargs):
            calls.append("size")
            return size_result

        with (
            patch("cli.reconcile_active_gephi_session", return_value={"active": True}),
            patch("cli.read_gephi_session", return_value={"workspace_snapshot": {}}),
            patch("cli.execute_live_gephi_statistics", side_effect=run_statistics),
            patch("cli.execute_live_gephi_node_size_edit", side_effect=run_size),
            patch("cli.render_gephi_statistics_result"),
            patch("cli.render_gephi_node_size_result"),
            patch("cli.log_event"),
        ):
            cli.command_gephi_action(state, ["Map PageRank to node size."])

        self.assertEqual(calls, ["statistics", "size"])

    def test_modularity_action_runs_statistics_before_partition_coloring(self) -> None:
        state = copy.deepcopy(cli.DEFAULT_STATE)
        snapshot = synthetic_workspace_snapshot()
        for node in snapshot["nodes"]:
            node["attributes"] = {"node_type": "paper"}
        statistics_result = {
            "ok": True,
            "record": {
                "metrics_requested": ["modularity"],
                "command_result": {"metrics": {"modularity": 0.42}},
                "generated_attributes": {"community_partition": "Modularity Class"},
                "verification": {"status": "verified"},
            },
        }
        with (
            patch("cli.reconcile_active_gephi_session", return_value={"active": True}),
            patch("cli.read_gephi_session", return_value={"workspace_snapshot": snapshot}),
            patch("cli.execute_live_gephi_statistics", return_value=statistics_result) as statistics,
            patch("cli.render_gephi_statistics_result"),
            patch("cli.command_gephi_appearance") as appearance,
            patch("cli.command_gephi_analyze"),
            patch("cli.log_event"),
        ):
            cli.command_gephi_action(
                state,
                ["Color nodes by modularity class."],
            )

        statistics.assert_called_once_with(
            ["modularity"],
            request="Color nodes by modularity class.",
        )
        appearance.assert_called_once()
        self.assertIn(
            "Color nodes by modularity class",
            appearance.call_args.args[1][0],
        )

    def test_active_gephi_routes_layout_request_to_live_layout_edit(self) -> None:
        state = copy.deepcopy(cli.DEFAULT_STATE)
        decision = {
            "explicit": False,
            "route": "gephi",
            "action": "confirm",
            "task_frame": {"domain": "gephi"},
        }
        with (
            patch("cli.semantic_external_app_decision", return_value=decision),
            patch("cli.read_review_state", return_value=None),
            patch("cli.read_active_gephi_session", return_value={"session_id": "gephi-active"}),
            patch("cli.resolve_gephi_case_request", return_value=None),
            patch("cli.record_semantic_route_decision"),
            patch("cli.command_gephi_layout") as layout,
            patch("cli.command_gephi_appearance") as appearance,
            patch("cli.command_gephi_analyze") as analyze,
        ):
            cli.handle_natural_prompt(
                state,
                "Apply ForceAtlas2 with gravity 1.5 and prevent overlap",
            )

        layout.assert_called_once()
        appearance.assert_not_called()
        analyze.assert_not_called()

    def test_active_gephi_routes_visualization_seed_before_other_gephi_actions(self) -> None:
        state = copy.deepcopy(cli.DEFAULT_STATE)
        decision = {
            "explicit": False,
            "route": "gephi",
            "action": "confirm",
            "task_frame": {"domain": "gephi"},
        }
        with (
            patch("cli.semantic_external_app_decision", return_value=decision),
            patch("cli.read_review_state", return_value=None),
            patch("cli.read_active_gephi_session", return_value={"session_id": "gephi-active"}),
            patch("cli.resolve_gephi_case_request", return_value=None),
            patch("cli.record_semantic_route_decision"),
            patch("cli.command_gephi_visualization_seed") as seed,
            patch("cli.command_gephi_layout") as layout,
            patch("cli.command_gephi_appearance") as appearance,
            patch("cli.command_gephi_analyze") as analyze,
        ):
            cli.handle_natural_prompt(
                state,
                "Apply visualization seed 42",
            )

        seed.assert_called_once()
        layout.assert_not_called()
        appearance.assert_not_called()
        analyze.assert_not_called()

    def test_active_gephi_does_not_capture_explicit_literature_request(self) -> None:
        state = copy.deepcopy(cli.DEFAULT_STATE)
        decision = {
            "explicit": False,
            "route": "literature_search",
            "action": "confirm",
            "task_frame": {"domain": "literature_review", "intent": "discover"},
        }
        with (
            patch("cli.semantic_external_app_decision", return_value=decision),
            patch("cli.read_review_state", return_value=None),
            patch("cli.classify_literature_project_request", return_value={"mode": "new_project"}),
            patch(
                "cli.read_active_gephi_session",
                return_value={"session_id": "gephi-active"},
            ),
            patch("cli.resolve_gephi_case_request", return_value=None),
            patch("cli.command_gephi_analyze") as analyze,
            patch("cli.handle_semantic_external_app_route", return_value=True) as generic_route,
        ):
            cli.handle_natural_prompt(
                state,
                "Find literature review papers about network visualization.",
            )

        analyze.assert_not_called()
        generic_route.assert_called_once()

    def test_closed_gephi_returns_natural_dialogue_to_normal_cli(self) -> None:
        state = copy.deepcopy(cli.DEFAULT_STATE)
        decision = {
            "explicit": False,
            "route": "internal",
            "action": "continue",
            "task_frame": {"domain": "gephi"},
        }
        with (
            patch("cli.semantic_external_app_decision", return_value=decision),
            patch("cli.read_review_state", return_value=None),
            patch("cli.read_active_gephi_session", return_value=None),
            patch("cli.read_gephi_session", return_value={"capture_status": "finalized"}),
            patch("cli.resolve_gephi_case_request", return_value=None),
            patch("cli.command_gephi_analyze") as analyze,
            patch("builtins.print") as output,
        ):
            cli.handle_natural_prompt(
                state,
                "Tell me more about the node I clicked earlier.",
            )

        analyze.assert_not_called()
        rendered = " ".join(
            str(argument)
            for call in output.call_args_list
            for argument in call.args
        )
        self.assertIn("Recorded your prompt as collaboration context", rendered)

    def test_same_modifications_are_classified_as_configuration_transfer(self) -> None:
        intent = classify_gephi_followup_intent(
            "Apply the same modifications to University B",
            use_llm=False,
        )

        self.assertEqual(intent["intent"], "configuration_transfer")
        self.assertIn("configuration", intent["requested_context_types"])

    def test_persisted_dialogue_is_carried_into_next_live_checkpoint(self) -> None:
        session = {
            "session_id": "gephi-active",
            "session_dir": "/tmp/gephi-active",
            "capture_status": "live",
            "grounded_conversation": [
                {
                    "question": "What is this node?",
                    "answer": "It is Alpha.",
                    "selection_id": "GS-one",
                }
            ],
            "statistics_runs": [{"statistics_id": "GST-one"}],
            "node_size_edits": [{"edit_id": "GSE-one"}],
            "visualization_edits": [{"edit_id": "GVE-one"}],
        }
        active = {"session_id": "gephi-active"}
        with (
            patch("network.gephi_observer.write_json"),
            patch("network.gephi_observer.read_active_gephi_session", return_value=active),
            patch("network.gephi_observer._write_active_gephi_session") as write_active,
            patch("network.gephi_observer.sync_gephi_session_log"),
        ):
            persist_gephi_session_state(session)

        self.assertEqual(
            active["grounded_conversation"][0]["selection_id"],
            "GS-one",
        )
        self.assertEqual(active["statistics_runs"][0]["statistics_id"], "GST-one")
        self.assertEqual(active["node_size_edits"][0]["edit_id"], "GSE-one")
        self.assertEqual(active["visualization_edits"][0]["edit_id"], "GVE-one")
        write_active.assert_called_once_with(active)

    def test_cli_stops_selected_subgraph_analysis_when_no_selection_was_captured(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            session = {
                "session_id": "gephi-live-cli",
                "session_dir": temporary,
                "semantic_observations": [{"observation_id": "GO-graph"}],
            }
            selection = {
                "selection_id": "GS-missing-selection",
                "selected_observation_ids": ["GO-graph"],
                "selected_node_ids": [],
                "unresolved_operations": ["select_subgraph"],
            }
            state = copy.deepcopy(cli.DEFAULT_STATE)
            with (
                patch(
                    "cli.reconcile_active_gephi_session",
                    return_value={"ok": True, "active": True},
                ),
                patch(
                    "cli.read_active_gephi_session",
                    return_value={"session_id": "gephi-live-cli"},
                ),
                patch(
                    "cli.capture_live_gephi_checkpoint",
                    return_value={
                        "ok": True,
                        "live": True,
                        "checkpoint_id": "GC-live",
                        "session": session,
                    },
                ),
                patch(
                    "cli.route_external_app_need",
                    return_value={"route": "internal", "need": "sufficient"},
                ),
                patch("cli.read_gephi_history_sessions", return_value=[]),
                patch(
                    "cli.build_cross_session_gephi_grounding_selection",
                    return_value=selection,
                ),
                patch("cli.persist_gephi_session_state"),
                patch("cli.write_scoped_gephi_analysis") as write_analysis,
                patch("builtins.print") as output,
            ):
                cli.command_gephi_analyze(
                    state,
                    ["Explain", "the", "selected", "cluster"],
                )

            write_analysis.assert_not_called()
            rendered = " ".join(
                str(argument)
                for call in output.call_args_list
                for argument in call.args
            )
            self.assertIn("No captured Gephi node selection", rendered)

    def test_cli_analysis_uses_live_checkpoint_before_grounding(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            session = {
                "session_id": "gephi-live-cli",
                "session_dir": temporary,
                "semantic_observations": [{"observation_id": "GO-1"}],
                "workspace_snapshot": {"selected_node_ids": ["a"]},
            }
            selection = {
                "selection_id": "GS-live",
                "selected_observation_ids": ["GO-1"],
            }
            state = copy.deepcopy(cli.DEFAULT_STATE)
            with (
                patch(
                    "cli.reconcile_active_gephi_session",
                    return_value={"ok": True, "active": True},
                ),
                patch("cli.read_active_gephi_session", return_value={"session_id": "gephi-live-cli"}),
                patch(
                    "cli.capture_live_gephi_checkpoint",
                    return_value={
                        "ok": True,
                        "live": True,
                        "checkpoint_id": "GC-live",
                        "checkpoint_path": str(Path(temporary) / "checkpoint.json"),
                        "session": session,
                    },
                ) as capture,
                patch("cli.route_external_app_need", return_value={"route": "internal", "need": "sufficient"}),
                patch("cli.read_gephi_history_sessions", return_value=[]),
                patch(
                    "cli.build_cross_session_gephi_grounding_selection",
                    return_value=selection,
                ) as build_selection,
                patch(
                    "cli.write_scoped_gephi_analysis",
                    return_value={
                        "text": "live analysis",
                        "output": str(Path(temporary) / "analysis.md"),
                        "artifacts": {},
                    },
                ) as write_analysis,
                patch(
                    "cli.answer_gephi_question_with_claude",
                    return_value=(
                        {
                            "answer": "Alpha is the selected node.",
                            "evidence_used": ["latest selection"],
                            "limitations": [],
                            "confidence": 0.9,
                        },
                        "Claude (test)",
                    ),
                ) as answer_question,
                patch("cli.render_grounded_gephi_answer") as render_answer,
                patch("cli.persist_gephi_session_state"),
            ):
                cli.command_gephi_analyze(state, ["Explain", "the", "selected", "cluster"])

            capture.assert_called_once()
            self.assertIs(build_selection.call_args.args[0], session)
            self.assertTrue((Path(temporary) / "GS-live.json").exists())
            answer_question.assert_called_once()
            render_answer.assert_called_once()
            write_analysis.assert_not_called()
            self.assertEqual(session["grounded_conversation"][0]["selection_id"], "GS-live")
            self.assertTrue((Path(temporary) / "GA-live.json").exists())
            self.assertTrue(
                (Path(temporary) / "GS-live-conversation-evidence.json").exists()
            )
            self.assertEqual(
                session["grounded_conversation"][0]["answer_path"],
                str(Path(temporary) / "GA-live.json"),
            )
            self.assertTrue((Path(temporary) / "GA-live-analysis.md").exists())
            self.assertFalse(
                (Path(temporary) / "GA-live-analysis-reproduce.py").exists()
            )
            self.assertEqual(
                session["grounded_conversation"][0]["analysis_artifact_path"],
                str(Path(temporary) / "GA-live-analysis.md"),
            )
            self.assertTrue(
                session["grounded_conversation"][0][
                    "reproduction_code_embedded"
                ]
            )

    def test_cli_analysis_uses_captured_node_fallback_when_llm_ssl_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            session = {
                "session_id": "gephi-ssl-fallback-cli",
                "session_dir": temporary,
            }
            selection = {
                "selection_id": "GS-ssl-fallback",
                "selected_observation_ids": ["GO-ssl-fallback"],
                "selected_node_ids": ["node-a"],
                "evidence_sufficiency": {"status": "sufficient"},
            }
            evidence_packet = {
                "case_payload": {
                    "latest_selection": {
                        "selected_nodes": [
                            {
                                "node_id": "node-a",
                                "label": "Alpha",
                                "degree_in_captured_graph": 17,
                                "attributes": {
                                    "type": "science_topic",
                                    "domain": "Health Sciences",
                                },
                            }
                        ]
                    }
                }
            }
            state = copy.deepcopy(cli.DEFAULT_STATE)
            with (
                patch(
                    "cli.reconcile_active_gephi_session",
                    return_value={"ok": True, "active": False, "session": session},
                ),
                patch("cli.read_active_gephi_session", return_value=None),
                patch(
                    "cli.route_external_app_need",
                    return_value={"route": "internal", "need": "sufficient"},
                ),
                patch("cli.read_gephi_history_sessions", return_value=[]),
                patch(
                    "cli.build_cross_session_gephi_grounding_selection",
                    return_value=selection,
                ),
                patch(
                    "cli.build_gephi_conversation_evidence",
                    return_value=evidence_packet,
                ),
                patch(
                    "cli.answer_gephi_question_with_claude",
                    return_value=(
                        None,
                        "LLM unavailable: [SSL: CERTIFICATE_VERIFY_FAILED]",
                    ),
                ),
                patch("cli.render_grounded_gephi_answer") as render_answer,
                patch("cli.persist_gephi_session_state"),
            ):
                cli.command_gephi_analyze(
                    state,
                    ["Tell", "me", "more", "information", "about", "this", "node"],
                )

        rendered_answer = render_answer.call_args.args[0]
        self.assertIn("Alpha (node-a) has total degree 17", rendered_answer["answer"])
        self.assertIn("type=science_topic", rendered_answer["answer"])
        self.assertIn("domain=Health Sciences", rendered_answer["answer"])
        self.assertIn(
            "deterministic captured-evidence fallback",
            session["grounded_conversation"][0]["model_source"],
        )

    def test_cli_analysis_prefers_fresh_continuous_readback(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            session = {
                "session_id": "gephi-live-fresh-cli",
                "session_dir": temporary,
                "semantic_observations": [{"observation_id": "GO-1"}],
                "workspace_snapshot": {"selected_node_ids": ["a"]},
            }
            selection = {
                "selection_id": "GS-fresh",
                "selected_observation_ids": ["GO-1"],
                "selected_node_ids": ["a"],
                "evidence_sufficiency": {"status": "sufficient"},
            }
            state = copy.deepcopy(cli.DEFAULT_STATE)
            with (
                patch(
                    "cli.reconcile_active_gephi_session",
                    return_value={"ok": True, "active": True},
                ),
                patch(
                    "cli.read_active_gephi_session",
                    return_value={"session_id": "gephi-live-fresh-cli"},
                ),
                patch(
                    "cli.materialize_fresh_active_gephi_readback",
                    return_value={
                        "ok": True,
                        "fresh": True,
                        "source": "continuous_readback",
                        "session": session,
                    },
                ),
                patch("cli.capture_live_gephi_checkpoint") as capture,
                patch(
                    "cli.route_external_app_need",
                    return_value={"route": "internal", "need": "sufficient"},
                ),
                patch("cli.read_gephi_history_sessions", return_value=[]),
                patch(
                    "cli.build_cross_session_gephi_grounding_selection",
                    return_value=selection,
                ),
                patch("cli.build_gephi_conversation_evidence", return_value={}),
                patch(
                    "cli.answer_gephi_question_with_claude",
                    return_value=(
                        {
                            "answer": "Alpha is selected.",
                            "evidence_used": ["current selection"],
                            "limitations": [],
                            "confidence": 0.9,
                        },
                        "Claude (test)",
                    ),
                ),
                patch("cli.render_grounded_gephi_answer"),
                patch("cli.persist_gephi_session_state"),
            ):
                cli.command_gephi_analyze(state, ["Explain", "the", "selected", "node"])

        capture.assert_not_called()
        self.assertEqual(
            session["grounded_conversation"][0]["live_readback_source"],
            "continuous_readback",
        )

    def test_cli_analysis_reports_evidence_budget_without_crashing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            session = {
                "session_id": "gephi-budget-cli",
                "session_dir": temporary,
            }
            selection = {
                "selection_id": "GS-budget",
                "selected_node_ids": ["a"],
                "evidence_sufficiency": {"status": "sufficient"},
            }
            state = copy.deepcopy(cli.DEFAULT_STATE)
            with (
                patch(
                    "cli.reconcile_active_gephi_session",
                    return_value={"ok": True, "active": False, "session": session},
                ),
                patch("cli.read_active_gephi_session", return_value=None),
                patch(
                    "cli.route_external_app_need",
                    return_value={"route": "internal", "need": "sufficient"},
                ),
                patch("cli.read_gephi_history_sessions", return_value=[]),
                patch(
                    "cli.build_cross_session_gephi_grounding_selection",
                    return_value=selection,
                ),
                patch(
                    "cli.build_gephi_conversation_evidence",
                    side_effect=EvidencePackageBudgetError("synthetic overflow"),
                ),
                patch("cli.answer_gephi_question_with_claude") as answer,
                patch("cli.persist_gephi_session_state"),
                patch("builtins.print") as output,
            ):
                cli.command_gephi_analyze(
                    state,
                    ["Explain", "the", "selected", "cluster"],
                )

        rendered = "\n".join(
            " ".join(str(value) for value in call.args)
            for call in output.call_args_list
        )
        self.assertIn("too large", rendered)
        self.assertIn("selection and full audit history were preserved", rendered)
        answer.assert_not_called()

    def test_live_materializer_uses_small_selection_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / "small.gexf"
            target.write_text(
                """<?xml version="1.0" encoding="UTF-8"?>
<gexf xmlns="http://gexf.net/1.3" version="1.3">
  <graph mode="static" defaultedgetype="undirected">
    <nodes><node id="a" label="Alpha"/><node id="b" label="Beta"/></nodes>
    <edges><edge id="e1" source="a" target="b" weight="2"/></edges>
  </graph>
</gexf>
""",
                encoding="utf-8",
            )
            session_dir = root / "session"
            session_dir.mkdir()
            before_path = session_dir / "before.json"
            before_path.write_text(
                json.dumps({"graphs": [], "exports": []}),
                encoding="utf-8",
            )
            procedure_path = session_dir / "procedure-state.json"
            procedure_path.write_text(
                json.dumps({"procedure_id": "GP-test", "steps": [], "commands": []}),
                encoding="utf-8",
            )
            workspace_path = session_dir / "workspace-snapshot.json"
            workspace = synthetic_workspace_snapshot()
            workspace["selected_node_ids"] = ["a", "b"]
            workspace_path.write_text(json.dumps(workspace), encoding="utf-8")
            bridge_path = session_dir / "bridge-events.jsonl"
            events = [
                {
                    "time": "2026-08-08T10:00:01",
                    "type": "bridge_started",
                    "capabilities": ["workspace.snapshot", "selection.nodes"],
                },
                {
                    "time": "2026-08-08T10:00:02",
                    "type": "selection_changed",
                    "selection_mode": "rectangle",
                    "node_ids": ["a", "b"],
                    "node_labels": {"a": "Alpha", "b": "Beta"},
                },
            ]
            bridge_path.write_text(
                "\n".join(json.dumps(event) for event in events) + "\n",
                encoding="utf-8",
            )
            active = {
                "session_id": "gephi-live-small",
                "session_dir": str(session_dir),
                "created_at": "2026-08-08T10:00:00",
                "target": str(target),
                "bridge_path": str(bridge_path),
                "workspace_snapshot_path": str(workspace_path),
                "raw_events_path": str(session_dir / "raw-events.jsonl"),
                "output": str(root / "current.json"),
                "before_path": str(before_path),
                "procedure_state_path": str(procedure_path),
                "command_path": str(session_dir / "commands.jsonl"),
                "extra_watch_paths": [],
                "note": "Small live graph",
            }

            session = _materialize_active_gephi_session(
                active,
                capture_status="live",
                completion_reason="live_checkpoint",
                checkpoint_id="GC-test",
            )

            self.assertEqual(session["capture_status"], "live")
            self.assertEqual(session["workspace_snapshot"]["selected_node_ids"], ["a", "b"])
            selection = next(
                observation
                for observation in session["semantic_observations"]
                if observation.get("observation_type") == "selection"
            )
            self.assertEqual(selection["node_ids"], ["a", "b"])

    def test_live_checkpoint_appends_acknowledged_snapshot_command(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            active_path = root / "active-session.json"
            session_path = root / "gephi-session.json"
            command_path = root / "commands.jsonl"
            command_path.write_text("", encoding="utf-8")
            active = {
                "session_id": "gephi-live-test",
                "session_dir": str(root / "session"),
                "created_at": "2026-08-08T10:00:00",
                "command_path": str(command_path),
                "output": str(session_path),
                "checkpoint_count": 0,
                "bridge_handshake": {"bridge_version": "0.16"},
            }
            active_path.write_text(json.dumps(active), encoding="utf-8")
            materialized = {
                "session_id": "gephi-live-test",
                "capture_status": "live",
                "semantic_observations": [],
            }
            with (
                patch("network.gephi_observer.GEPHI_ACTIVE_SESSION", active_path),
                patch("network.gephi_observer.GEPHI_SESSION", session_path),
                patch(
                    "network.gephi_observer.reconcile_active_gephi_session",
                    return_value={"ok": True, "active": True},
                ),
                patch(
                    "network.gephi_observer._wait_for_gephi_command",
                    return_value={"type": "command_completed"},
                ),
                patch(
                    "network.gephi_observer._materialize_active_gephi_session",
                    return_value=materialized,
                ),
            ):
                result = capture_live_gephi_checkpoint()

            self.assertTrue(result["ok"])
            self.assertTrue(result["live"])
            command = json.loads(command_path.read_text(encoding="utf-8"))
            self.assertEqual(command["type"], "capture_snapshot")
            self.assertEqual(
                command["payload"]["checkpoint_id"],
                result["checkpoint_id"],
            )
            saved_active = json.loads(active_path.read_text(encoding="utf-8"))
            self.assertEqual(saved_active["checkpoint_count"], 1)
            self.assertTrue(Path(result["checkpoint_path"]).exists())

    def test_bridge_stopped_triggers_automatic_finalization(self) -> None:
        active = {
            "session_id": "gephi-live-test",
            "created_at": "2026-08-08T10:00:00",
            "bridge_path": "/tmp/bridge-events.jsonl",
        }
        finalized = {"ok": True, "finalized": True, "session": {"session_id": "gephi-live-test"}}
        with (
            patch("network.gephi_observer.read_active_gephi_session", return_value=active),
            patch(
                "network.gephi_observer.read_bridge_events",
                return_value=[{"type": "bridge_stopped"}],
            ),
            patch(
                "network.gephi_observer.finalize_active_gephi_session",
                return_value=finalized,
            ) as finalize,
        ):
            result = reconcile_active_gephi_session()

        self.assertTrue(result["finalized"])
        finalize.assert_called_once_with("app_closed")

    def test_stale_bridge_without_visible_gephi_window_finalizes(self) -> None:
        active = {
            "session_id": "gephi-live-test",
            "created_at": "2026-08-08T10:00:00",
            "bridge_path": "/tmp/bridge-events.jsonl",
            "heartbeat_path": "/tmp/missing-gephi-heartbeat.json",
        }
        finalized = {
            "ok": True,
            "finalized": True,
            "session": {"session_id": "gephi-live-test"},
        }
        with (
            patch("network.gephi_observer.read_active_gephi_session", return_value=active),
            patch("network.gephi_observer.read_bridge_events", return_value=[]),
            patch("network.gephi_observer.is_gephi_running", return_value=True),
            patch("network.gephi_observer.has_visible_gephi_window", return_value=False),
            patch(
                "network.gephi_observer.finalize_active_gephi_session",
                return_value=finalized,
            ) as finalize,
        ):
            result = reconcile_active_gephi_session()

        self.assertTrue(result["finalized"])
        finalize.assert_called_once_with("bridge_disconnected")

    def test_fresh_heartbeat_ignores_false_missing_window_signal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            heartbeat = Path(temporary) / "heartbeat.json"
            heartbeat.write_text("{}", encoding="utf-8")
            active = {
                "session_id": "gephi-live-test",
                "created_at": "2026-08-08T10:00:00",
                "bridge_path": "/tmp/bridge-events.jsonl",
                "heartbeat_path": str(heartbeat),
                "readiness": {"verified": True},
            }
            with (
                patch("network.gephi_observer.read_active_gephi_session", return_value=active),
                patch("network.gephi_observer.read_bridge_events", return_value=[]),
                patch("network.gephi_observer.is_gephi_running") as running,
                patch("network.gephi_observer.has_visible_gephi_window") as visible,
                patch("network.gephi_observer.finalize_active_gephi_session") as finalize,
            ):
                result = reconcile_active_gephi_session()

        self.assertTrue(result["active"])
        running.assert_not_called()
        visible.assert_not_called()
        finalize.assert_not_called()

    def test_latest_bridge_start_supersedes_earlier_stop(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            heartbeat = Path(temporary) / "heartbeat.json"
            heartbeat.write_text("{}", encoding="utf-8")
            active = {
                "session_id": "gephi-live-test",
                "created_at": "2026-08-08T10:00:00",
                "bridge_path": "/tmp/bridge-events.jsonl",
                "heartbeat_path": str(heartbeat),
            }
            with (
                patch("network.gephi_observer.read_active_gephi_session", return_value=active),
                patch(
                    "network.gephi_observer.read_bridge_events",
                    return_value=[
                        {"type": "bridge_started"},
                        {"type": "bridge_stopped"},
                        {"type": "bridge_started"},
                    ],
                ),
                patch("network.gephi_observer.finalize_active_gephi_session") as finalize,
            ):
                result = reconcile_active_gephi_session()

        self.assertTrue(result["active"])
        finalize.assert_not_called()

    def test_heartbeat_newer_than_stop_event_keeps_session_active(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            heartbeat = Path(temporary) / "heartbeat.json"
            heartbeat.write_text("{}", encoding="utf-8")
            stopped_at = datetime.fromtimestamp(
                heartbeat.stat().st_mtime - 1
            ).isoformat(timespec="microseconds")
            active = {
                "session_id": "gephi-live-test",
                "created_at": "2026-08-08T10:00:00",
                "bridge_path": "/tmp/bridge-events.jsonl",
                "heartbeat_path": str(heartbeat),
            }
            with (
                patch("network.gephi_observer.read_active_gephi_session", return_value=active),
                patch(
                    "network.gephi_observer.read_bridge_events",
                    return_value=[
                        {"type": "bridge_stopped", "time": stopped_at}
                    ],
                ),
                patch("network.gephi_observer.finalize_active_gephi_session") as finalize,
            ):
                result = reconcile_active_gephi_session()

        self.assertTrue(result["active"])
        finalize.assert_not_called()

    def test_unknown_process_visibility_does_not_finalize_ready_session(self) -> None:
        active = {
            "session_id": "gephi-live-test",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "bridge_path": "/tmp/bridge-events.jsonl",
            "heartbeat_path": "/tmp/missing-gephi-heartbeat.json",
            "readiness": {"verified": True},
        }
        with (
            patch("network.gephi_observer.read_active_gephi_session", return_value=active),
            patch("network.gephi_observer.read_bridge_events", return_value=[]),
            patch("network.gephi_observer.is_gephi_running", return_value=None),
            patch("network.gephi_observer.has_visible_gephi_window") as visible,
            patch("network.gephi_observer.finalize_active_gephi_session") as finalize,
        ):
            result = reconcile_active_gephi_session()

        self.assertTrue(result["active"])
        visible.assert_not_called()
        finalize.assert_not_called()

    def test_newly_ready_session_ignores_transient_missing_window_signal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            heartbeat = Path(temporary) / "heartbeat.json"
            heartbeat.write_text("{}", encoding="utf-8")
            active = {
                "session_id": "gephi-live-test",
                "created_at": "2026-08-08T10:00:00",
                "readiness_verified_at": datetime.now().isoformat(timespec="seconds"),
                "bridge_path": "/tmp/bridge-events.jsonl",
                "heartbeat_path": str(heartbeat),
                "readiness": {"verified": True},
            }
            with (
                patch("network.gephi_observer.read_active_gephi_session", return_value=active),
                patch("network.gephi_observer.read_bridge_events", return_value=[]),
                patch("network.gephi_observer.is_gephi_running", return_value=True),
                patch("network.gephi_observer.has_visible_gephi_window", return_value=False),
                patch("network.gephi_observer.finalize_active_gephi_session") as finalize,
            ):
                result = reconcile_active_gephi_session()

        self.assertTrue(result["active"])
        finalize.assert_not_called()

    def test_finalization_clears_active_registry_and_queues_notice(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            active_path = root / "active-session.json"
            notification_path = root / "notifications.json"
            active_path.write_text(
                json.dumps({"session_id": "gephi-live-test"}),
                encoding="utf-8",
            )
            session = {
                "session_id": "gephi-live-test",
                "session_dir": str(root / "session"),
                "dataset": {"label": "Small test graph"},
            }
            with (
                patch("network.gephi_observer.GEPHI_ACTIVE_SESSION", active_path),
                patch("network.gephi_observer.GEPHI_NOTIFICATIONS", notification_path),
                patch(
                    "network.gephi_observer._materialize_active_gephi_session",
                    return_value=session,
                ),
            ):
                result = finalize_active_gephi_session("app_closed")

            self.assertTrue(result["finalized"])
            self.assertFalse(active_path.exists())
            notices = json.loads(notification_path.read_text(encoding="utf-8"))
            self.assertEqual(
                notices["notifications"][0]["type"],
                "gephi_session_finalized",
            )

    def test_live_checkpoint_is_not_registered_as_history(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            history_path = root / "history.json"
            current_path = root / "current.json"
            current_path.write_text(
                json.dumps(
                    {
                        "session_id": "gephi-live-test",
                        "capture_status": "live",
                        "dataset": {"label": "Live graph"},
                    }
                ),
                encoding="utf-8",
            )
            with (
                patch("network.gephi_observer.GEPHI_SESSION", current_path),
                patch("network.gephi_observer.GEPHI_SESSIONS_DIR", root / "sessions"),
            ):
                records = read_gephi_history_sessions(history_path)

            self.assertEqual(records, [])


if __name__ == "__main__":
    unittest.main()
