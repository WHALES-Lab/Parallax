from __future__ import annotations

import unittest
from unittest.mock import patch

from core.task_semantics import (
    build_task_frame,
    classify_semantic_relation,
    evolve_task_state,
    extract_concepts,
    rank_query_portfolio,
    route_external_app_need,
)


def annotated_cite_review(count: int = 2) -> dict:
    return {
        "papers": [
            {
                "id": f"P{index + 1:03d}",
                "status": "cite",
                "reading_status": "read",
                "annotations": [
                    {
                        "page": index + 1,
                        "text": "Workflow provenance records interaction history.",
                    }
                ],
            }
            for index in range(count)
        ],
        "search_sessions": [{"id": "S-1"}],
    }


class TaskSemanticsTests(unittest.TestCase):
    def test_whole_graph_community_request_does_not_require_selection(self) -> None:
        frame = build_task_frame(
            "Describe the largest communities found by the modularity analysis.",
            domain_hint="gephi",
        )

        self.assertIn("community_analysis", frame["required_operations"])
        self.assertNotIn("community_inspection", frame["required_operations"])
        self.assertNotIn("selection_state", frame["required_evidence"])

    def test_selected_community_request_requires_selection(self) -> None:
        frame = build_task_frame(
            "Describe the community I just selected.",
            domain_hint="gephi",
        )

        self.assertIn("community_inspection", frame["required_operations"])
        self.assertIn("selection_state", frame["required_evidence"])

    def test_existing_modularity_partition_satisfies_global_community_route(self) -> None:
        frame = build_task_frame(
            "Describe the largest communities found by modularity.",
            domain_hint="gephi",
        )
        session = {
            "workspace_snapshot": {
                "nodes": [
                    {"id": "a", "attributes": {"Modularity Class": 0}},
                    {"id": "b", "attributes": {"Modularity Class": 1}},
                ],
                "edges": [],
            }
        }

        decision = route_external_app_need(frame, gephi_session=session)

        self.assertEqual(decision["route"], "internal")
        self.assertNotIn("selection_state", decision["missing_evidence"])

    def test_short_cli_alias_requires_a_token_boundary(self) -> None:
        self.assertNotIn(
            "CLI/chat interfaces",
            extract_concepts("interactive systems for clinical handoffs"),
        )
        self.assertIn(
            "CLI/chat interfaces",
            extract_concepts("a CLI interface for clinical handoffs"),
        )

    def test_versioned_task_state_replaces_scope_and_is_case_local(self) -> None:
        first = evolve_task_state(
            None,
            build_task_frame("analyze interaction history", domain_hint="literature_review"),
            case_id="literature:R1",
        )
        second = evolve_task_state(
            first,
            build_task_frame("instead focus only on workflow provenance", domain_hint="literature_review"),
            case_id="literature:R1",
        )
        isolated = evolve_task_state(
            second,
            build_task_frame("compare selected graph clusters", domain_hint="gephi"),
            case_id="gephi:G1",
        )

        self.assertEqual(second["versions"][-1]["update_mode"], "replace")
        self.assertNotIn("interaction history", second["active_facets"])
        self.assertEqual(isolated["versions"][0]["previous_version_id"], "")
        self.assertTrue(isolated["case_id"].startswith("gephi:"))

    def test_explicit_paper_search_routes_without_another_inference_check(self) -> None:
        frame = build_task_frame("find papers about interaction history")
        decision = route_external_app_need(frame)

        self.assertEqual(decision["route"], "literature_search")
        self.assertTrue(decision["explicit"])
        self.assertEqual(decision["action"], "continue")

    def test_research_topic_planning_starts_literature_discovery(self) -> None:
        frame = build_task_frame(
            "I am now planning to do sth related to interaction history "
            "in human-AI workflows"
        )
        decision = route_external_app_need(frame)

        self.assertEqual(frame["domain"], "literature_review")
        self.assertEqual(frame["intent"], "discover")
        self.assertEqual(frame["stage"], "search")
        self.assertEqual(
            frame["scope_facets"],
            ["interaction history", "human-ai workflows"],
        )
        self.assertEqual(decision["route"], "literature_search")

    def test_starting_literature_review_is_discovery_not_synthesis(self) -> None:
        frame = build_task_frame(
            "I am starting a literature review about how interaction history and "
            "workflow provenance support continuity and task resumption in human-AI "
            "collaboration. Focus on work since 2020 and exclude programming-only agents."
        )

        self.assertEqual(frame["domain"], "literature_review")
        self.assertEqual(frame["intent"], "discover")
        self.assertEqual(frame["stage"], "search")
        self.assertIn("interaction history", frame["scope_facets"])
        self.assertIn("workflow provenance", frame["scope_facets"])
        self.assertEqual(frame["negative_constraints"], ["programming-only agents"])

    def test_active_gephi_case_does_not_override_new_research_topic(self) -> None:
        import cli

        state = {"events": [{"type": "gephi-analyze"}]}
        gephi_fixture = {
            "workspace_snapshot": {"node_count": 2, "edge_count": 1},
        }
        with (
            patch("cli.read_review_state", return_value=None),
            patch("cli.read_gephi_session", return_value=gephi_fixture),
        ):
            decision = cli.semantic_external_app_decision(
                state,
                "I am now planning to do sth related to interaction history "
                "in human-AI workflows",
            )

        self.assertEqual(decision["task_frame"]["domain"], "literature_review")
        self.assertEqual(decision["route"], "literature_search")

    def test_claude_resolves_ambiguous_topic_request_as_literature_discovery(self) -> None:
        import cli

        prompt = (
            "I am lookging for sth about the interaction history in human-AI "
            "workflows, can you help me out?"
        )
        with (
            patch("cli.read_review_state", return_value=None),
            patch("cli.read_gephi_session", return_value={}),
            patch(
                "cli.analyze_case_domain_with_claude",
                return_value=(
                    {
                        "domain": "literature_review",
                        "intent": "discover",
                        "confidence": 0.94,
                        "rationale": "The user is introducing a research topic.",
                    },
                    "Claude (test)",
                ),
            ),
        ):
            decision = cli.semantic_external_app_decision({"events": []}, prompt)

        frame = decision["task_frame"]
        self.assertEqual(frame["domain"], "literature_review")
        self.assertEqual(frame["intent"], "discover")
        self.assertEqual(
            frame["scope_facets"],
            ["interaction history", "human-ai workflows"],
        )
        self.assertEqual(decision["route"], "literature_search")
        self.assertEqual(
            decision["case_domain_verification"]["resolution"],
            "llm_assisted_ambiguous_override",
        )

    def test_elliptical_followup_can_inherit_active_gephi_case(self) -> None:
        import cli

        state = {"events": [{"type": "gephi-analyze"}]}
        with (
            patch("cli.read_review_state", return_value=None),
            patch("cli.read_gephi_session", return_value={}),
        ):
            decision = cli.semantic_external_app_decision(
                state,
                "continue with this",
            )

        self.assertEqual(decision["task_frame"]["domain"], "gephi")
        self.assertEqual(decision["route"], "gephi")

    def test_normal_routing_hides_capability_diagnostics(self) -> None:
        import cli

        decision = {
            "task_frame": {"domain": "literature_review", "intent": "discover"},
            "route": "literature_search",
            "explicit": False,
            "action": "confirm",
        }
        state = {"events": [], "route_decisions": [], "decision_verifications": []}
        with (
            patch.dict("os.environ", {"COLLAB_SHOW_ROUTING": ""}, clear=False),
            patch("cli.render_semantic_route_decision") as render,
            patch("cli.interactive_available", return_value=False),
        ):
            handled = cli.handle_semantic_external_app_route(
                state,
                "find papers about interaction history",
                decision,
            )

        self.assertTrue(handled)
        render.assert_not_called()

    def test_synthesis_routes_internally_when_grounding_is_available(self) -> None:
        frame = build_task_frame(
            "write related work about interaction history and workflow provenance"
        )
        decision = route_external_app_need(
            frame,
            literature_review=annotated_cite_review(),
        )

        self.assertEqual(decision["route"], "internal")
        self.assertEqual(decision["need"], "not_needed")

    def test_synthesis_infers_external_search_when_collection_is_too_small(self) -> None:
        frame = build_task_frame("write related work about interaction history")
        decision = route_external_app_need(frame, literature_review={"papers": []})

        self.assertEqual(decision["route"], "literature_search")
        self.assertFalse(decision["explicit"])
        self.assertEqual(decision["action"], "confirm")

    def test_irrelevant_cite_annotations_do_not_satisfy_app_router(self) -> None:
        frame = build_task_frame("write related work about workflow provenance")
        review = annotated_cite_review()
        for paper in review["papers"]:
            paper["annotations"][0]["text"] = "Image rendering uses a GPU texture cache."
        decision = route_external_app_need(frame, literature_review=review)

        self.assertEqual(decision["route"], "literature_search")
        self.assertEqual(decision["need"], "required")

    def test_graph_capability_gap_routes_to_gephi(self) -> None:
        frame = build_task_frame("compare bridge nodes between two communities")
        decision = route_external_app_need(frame, gephi_session={})

        self.assertEqual(frame["scope_facets"], ["community structure", "bridge structure"])
        self.assertEqual(decision["route"], "gephi")
        self.assertIn("community_assignments", decision["missing_evidence"])
        self.assertIn("topology_metrics", decision["missing_evidence"])

    def test_cross_dataset_comparison_does_not_become_layout_execution(self) -> None:
        frame = build_task_frame(
            "Compare Harvard and Stanford based on the graph structure and "
            "the transferred layout settings.",
            domain_hint="gephi",
        )

        self.assertEqual(frame["intent"], "compare")
        self.assertIn("compare_datasets", frame["required_operations"])
        self.assertIn("inspect_topology", frame["required_operations"])
        self.assertNotIn("run_layout", frame["required_operations"])

    def test_selection_alone_does_not_satisfy_whole_graph_community_analysis(self) -> None:
        frame = build_task_frame("compare bridge nodes between two communities")
        session = {
            "workspace_snapshot": {"nodes": [], "edges": []},
            "semantic_observations": [
                {
                    "observation_type": "selection",
                    "node_ids": ["a", "b"],
                }
            ],
        }
        decision = route_external_app_need(frame, gephi_session=session)

        self.assertEqual(decision["route"], "gephi")
        self.assertIn("community_assignments", decision["missing_evidence"])

    def test_router_uses_fresh_common_ground_and_sufficiency(self) -> None:
        frame = build_task_frame("write related work about workflow provenance")
        review = {
            "review_id": "R-1",
            "task_state": {"active_version_id": "TV-0001"},
            "common_ground_state": {
                "common_ground_id": "CG-0001",
                "case_id": "literature_review",
                "session_id": "R-1",
                "task_state_version": "TV-0001",
                "current_artifact_states": [],
            },
            "grounding_pipeline_runs": [
                {
                    "pipeline_id": "GP-1",
                    "request": "write related work about workflow provenance",
                    "stages": [
                        {
                            "stage": "sufficiency_and_evidence_package",
                            "output": {"sufficiency": {"status": "sufficient"}},
                        }
                    ],
                }
            ],
            "papers": [],
        }
        decision = route_external_app_need(frame, literature_review=review)

        self.assertEqual(decision["route"], "internal")
        self.assertTrue(decision["routing_context"]["common_ground_fresh"])
        self.assertEqual(
            decision["routing_context"]["sufficiency_source"]["source"],
            "grounding_pipeline",
        )

    def test_router_targets_missing_gephi_selection_from_sufficiency(self) -> None:
        frame = build_task_frame("analyze the selected cluster in Gephi")
        session = {
            "session_id": "S-1",
            "task_state": {"active_version_id": "TV-0001"},
            "dataset": {"dataset_id": "D-1"},
            "workspace_snapshot": {"node_count": 10, "edge_count": 12},
            "common_ground_state": {
                "common_ground_id": "CG-1",
                "case_id": "gephi",
                "session_id": "S-1",
                "task_state_version": "TV-0001",
                "current_artifact_states": [
                    {
                        "state_type": "dataset_state",
                        "entity_id": "D-1",
                        "node_count": 10,
                        "edge_count": 12,
                    }
                ],
            },
            "grounding_pipeline_runs": [
                {
                    "pipeline_id": "GP-1",
                    "request": "analyze the selected cluster in Gephi",
                    "stages": [
                        {
                            "stage": "sufficiency_and_evidence_package",
                            "output": {
                                "sufficiency": {
                                    "status": "insufficient",
                                    "missing_requirements": ["selection_state"],
                                }
                            },
                        }
                    ],
                }
            ],
        }
        decision = route_external_app_need(frame, gephi_session=session)

        self.assertEqual(decision["route"], "gephi")
        self.assertEqual(decision["missing_evidence"], ["selection_state"])

    def test_router_rejects_sufficient_common_ground_for_old_dataset(self) -> None:
        frame = build_task_frame("analyze the selected cluster in Gephi")
        session = {
            "session_id": "S-1",
            "task_state": {"active_version_id": "TV-0001"},
            "dataset": {"dataset_id": "D-new"},
            "workspace_snapshot": {"node_count": 10, "edge_count": 12},
            "common_ground_state": {
                "common_ground_id": "CG-old",
                "case_id": "gephi",
                "session_id": "S-1",
                "task_state_version": "TV-0001",
                "current_artifact_states": [
                    {"state_type": "dataset_state", "entity_id": "D-old"}
                ],
            },
            "grounding_pipeline_runs": [
                {
                    "pipeline_id": "GP-old",
                    "request": "analyze the selected cluster in Gephi",
                    "stages": [
                        {
                            "stage": "sufficiency_and_evidence_package",
                            "output": {"sufficiency": {"status": "sufficient"}},
                        }
                    ],
                }
            ],
        }
        decision = route_external_app_need(frame, gephi_session=session)

        self.assertFalse(decision["routing_context"]["common_ground_fresh"])
        self.assertEqual(decision["route"], "gephi")
        self.assertIn("selection_state", decision["missing_evidence"])

    def test_router_flags_repeated_unresolved_route(self) -> None:
        frame = build_task_frame("analyze the selected cluster in Gephi")
        session = {"session_id": "S-1", "workspace_snapshot": {}}
        first = route_external_app_need(frame, gephi_session=session)
        decision = route_external_app_need(
            frame,
            gephi_session=session,
            route_history=[first, first],
        )

        self.assertEqual(decision["route"], "gephi")
        self.assertEqual(decision["action"], "confirm")
        self.assertTrue(decision["routing_context"]["loop_guard"]["triggered"])
        self.assertEqual(decision["routing_context"]["loop_guard"]["repeat_count"], 2)

    def test_selection_only_snapshot_does_not_claim_topology_evidence(self) -> None:
        frame = build_task_frame("analyze graph topology")
        session = {
            "workspace_snapshot": {"selected_node_ids": ["a"]},
            "semantic_observations": [{"observation_id": "GO-1"}],
        }
        decision = route_external_app_need(frame, gephi_session=session)

        self.assertEqual(decision["route"], "gephi")
        self.assertIn("topology_metrics", decision["missing_evidence"])

    def test_semantic_relation_distinguishes_support_contradiction_and_noise(self) -> None:
        target = "workflow provenance and interaction history"
        direct = classify_semantic_relation(
            target,
            "The system records workflow provenance and interaction history.",
        )
        contradictory = classify_semantic_relation(
            target,
            "The system does not preserve workflow provenance.",
        )
        unrelated = classify_semantic_relation(
            target,
            "Image rendering uses a GPU texture cache.",
        )

        self.assertEqual(direct["relation"], "direct")
        self.assertEqual(contradictory["relation"], "direct")
        self.assertEqual(contradictory["stance"], "contradicts")
        self.assertEqual(unrelated["relation"], "unrelated")

    def test_incidental_negation_is_not_treated_as_task_contradiction(self) -> None:
        relation = classify_semantic_relation(
            "interaction history and workflow provenance",
            (
                "This gap is not a criticism of prior human-agent collaboration "
                "systems; it motivates a different interaction architecture."
            ),
        )

        self.assertNotEqual(relation["stance"], "contradicts")

    def test_highlight_summary_is_readback_not_an_external_reading_request(self) -> None:
        frame = build_task_frame(
            "summarize what my highlights say about interaction history"
        )
        decision = route_external_app_need(
            frame,
            literature_review=annotated_cite_review(count=1),
        )

        self.assertEqual(frame["intent"], "summarize")
        self.assertEqual(frame["stage"], "readback")
        self.assertEqual(decision["route"], "internal")

    def test_excluding_form_is_removed_from_scope_and_queries(self) -> None:
        frame = build_task_frame(
            "find papers about interaction history in human-AI collaboration, "
            "excluding programming-only agents"
        )
        portfolio = rank_query_portfolio(
            frame,
            positive_texts=["Human-AI workflow trajectories over time."],
            max_queries=8,
        )

        self.assertEqual(frame["negative_constraints"], ["programming-only agents"])
        self.assertNotIn("software engineering agents", frame["scope_facets"])
        self.assertTrue(
            all("excluding programming-only agents" not in item["query"] for item in portfolio)
        )
        self.assertTrue(all("-programming -coding" in item["query"] for item in portfolio))
        survey = next(item["query"] for item in portfolio if item["strategy"] == "survey")
        self.assertIn('"human-AI collaboration"', survey)

    def test_query_portfolio_uses_hard_negatives_and_multiple_strategies(self) -> None:
        frame = build_task_frame(
            "find papers about interaction history, exclude programming-only agents"
        )
        portfolio = rank_query_portfolio(
            frame,
            positive_texts=["Workflow provenance supports human-agent collaboration."],
            negative_texts=["A coding agent edits software repositories."],
            unresolved_facets=["existing app handoff"],
        )

        queries = [item["query"] for item in portfolio]
        self.assertTrue(queries)
        self.assertTrue(all("-programming -coding" in query for query in queries))
        self.assertTrue(
            all('"software engineering agents"' not in query for query in queries)
        )
        self.assertGreaterEqual(len({item["strategy"] for item in portfolio}), 3)

    def test_query_portfolio_prioritizes_user_prompt_over_inferred_novelty(self) -> None:
        frame = build_task_frame(
            "find papers about interaction history in human-AI workflows",
            domain_hint="literature_review",
        )
        portfolio = rank_query_portfolio(
            frame,
            positive_texts=[
                "A prior highlight discusses CLI interfaces and method evidence."
            ],
            previous_queries=['"interaction history" workflow'],
            max_queries=6,
        )

        self.assertEqual(portfolio[0]["strategy"], "prompt_fidelity")
        self.assertIn('"interaction history"', portfolio[0]["query"])
        self.assertIn('"human-ai workflows"', portfolio[0]["query"])
        self.assertNotIn(
            '"interaction history in human-AI workflows"',
            portfolio[0]["query"],
        )
        self.assertGreater(portfolio[0]["prompt_priority"], 0)
        self.assertNotEqual(portfolio[0]["strategy"], "evidence_expansion")

    def test_query_portfolio_preserves_human_ai_collaboration_compound(self) -> None:
        frame = build_task_frame(
            "Find papers about interaction history and workflow provenance in "
            "human-AI collaboration",
            domain_hint="literature_review",
        )

        portfolio = rank_query_portfolio(frame, max_queries=5)

        self.assertIn('"human AI collaboration"', portfolio[0]["query"])
        self.assertNotIn('"human AI"', portfolio[0]["query"])

    def test_query_portfolio_preserves_explicit_application_domain(self) -> None:
        frame = build_task_frame(
            "human-AI collaboration in video games",
            domain_hint="literature_review",
        )

        portfolio = rank_query_portfolio(frame, max_queries=5)

        self.assertEqual(
            frame["scope_facets"],
            ["human-AI collaboration", "video games"],
        )
        self.assertEqual(
            portfolio[0]["query"],
            '"human-AI collaboration" "video games"',
        )
        self.assertEqual(portfolio[0]["strategy"], "prompt_fidelity")

    def test_command_and_natural_language_queries_preserve_scoped_domains(self) -> None:
        cases = [
            (
                "mixed-initiative interaction in clinical decision making",
                ["mixed-initiative interaction", "clinical decision making"],
                '"mixed-initiative interaction" "clinical decision making"',
            ),
            (
                "AI-assisted decision making among emergency physicians",
                ["ai-assisted decision making", "emergency physicians"],
                '"ai-assisted decision making" "emergency physicians"',
            ),
            (
                "human-AI teaming across disaster response organizations",
                ["human-ai teaming", "disaster response organizations"],
                '"human-ai teaming" "disaster response organizations"',
            ),
            (
                "workflow provenance within scientific discovery tools",
                ["workflow provenance", "scientific discovery tools"],
                '"workflow provenance" "scientific discovery tools"',
            ),
            (
                "Start a literature review about human-AI collaboration in video games.",
                ["human-AI collaboration", "video games"],
                '"human-AI collaboration" "video games"',
            ),
            (
                "Find papers about mixed-initiative interaction in clinical decision making.",
                ["mixed-initiative interaction", "clinical decision making"],
                '"mixed-initiative interaction" "clinical decision making"',
            ),
            (
                "I am looking for recent work on AI-assisted decision making among emergency physicians.",
                ["ai-assisted decision making", "emergency physicians"],
                '"ai-assisted decision making" "emergency physicians"',
            ),
            (
                "Help me do a literature review on human-AI teaming across disaster response organizations.",
                ["human-ai teaming", "disaster response organizations"],
                '"human-ai teaming" "disaster response organizations"',
            ),
            (
                "I want to conduct a literature review about workflow provenance within scientific discovery tools.",
                ["workflow provenance", "scientific discovery tools"],
                '"workflow provenance" "scientific discovery tools"',
            ),
            (
                "Can you find papers about conversational agents for older adults?",
                ["conversational agents", "older adults"],
                '"conversational agents" "older adults"',
            ),
            (
                "I am starting a literature review about explainable AI for medical imaging.",
                ["explainable ai", "medical imaging"],
                '"explainable ai" "medical imaging"',
            ),
        ]

        for prompt, expected_facets, expected_query in cases:
            with self.subTest(prompt=prompt):
                frame = build_task_frame(prompt, domain_hint="literature_review")
                portfolio = rank_query_portfolio(frame, max_queries=5)
                self.assertEqual(frame["scope_facets"], expected_facets)
                self.assertEqual(portfolio[0]["query"], expected_query)

    def test_previous_prompt_aligned_query_is_not_removed_for_low_novelty(self) -> None:
        frame = build_task_frame(
            "find papers about interaction history in human-AI workflows",
            domain_hint="literature_review",
        )
        portfolio = rank_query_portfolio(
            frame,
            previous_queries=[
                '"interaction history" "human-ai workflows"',
                '"interaction history" workflow',
            ],
            max_queries=4,
        )

        self.assertEqual(portfolio[0]["strategy"], "prompt_fidelity")
        self.assertEqual(
            portfolio[0]["query"],
            '"interaction history" "human-ai workflows"',
        )
        self.assertEqual(portfolio[0]["novelty"], 0.0)

    def test_natural_latest_work_request_preserves_all_explicit_facets(self) -> None:
        frame = build_task_frame(
            "I am looking for some latest work about human-ai interaction, "
            "and multiagent system, can you help me with this?",
            domain_hint="literature_review",
        )
        portfolio = rank_query_portfolio(frame, max_queries=4)

        self.assertEqual(frame["intent"], "discover")
        self.assertEqual(
            frame["scope_facets"],
            ["human-ai interaction", "multiagent system"],
        )
        self.assertEqual(
            portfolio[0]["query"],
            '"human-ai interaction" "multiagent system"',
        )

    def test_natural_literature_review_kickoff_handles_typo_and_second_facet(self) -> None:
        frame = build_task_frame(
            "I want to do some literature reivew about human-ai communication, "
            "and interactive system. Can you help me with that?"
        )
        portfolio = rank_query_portfolio(frame, max_queries=4)

        self.assertEqual(frame["domain"], "literature_review")
        self.assertEqual(frame["intent"], "discover")
        self.assertEqual(
            frame["scope_facets"],
            ["human-ai communication", "interactive system"],
        )
        self.assertEqual(
            portfolio[0]["query"],
            '"human-ai communication" "interactive system"',
        )

    def test_relational_literature_prompt_does_not_leak_narration_into_queries(self) -> None:
        prompt = (
            "I am starting a new literature review about how interaction system and "
            "workflow provenance support continuity, coordination, and task resumption "
            "in human-AI collaboration. Focus on work published since 2020, and exclude "
            "papers that only study programming or coding agents. Can you help me find "
            "relevant papers?"
        )
        frame = build_task_frame(prompt, domain_hint="literature_review")
        portfolio = rank_query_portfolio(frame, max_queries=8)

        self.assertEqual(
            frame["scope_facets"],
            [
                "interaction system",
                "workflow provenance",
                "continuity",
                "coordination",
                "task resumption",
                "human-AI collaboration",
            ],
        )
        self.assertEqual(
            frame["positive_constraints"],
            [
                "interaction system and workflow provenance support continuity, "
                "coordination, and task resumption in human-AI collaboration"
            ],
        )
        self.assertTrue(portfolio)
        self.assertEqual(portfolio[0]["strategy"], "prompt_fidelity")
        self.assertIn('"interaction system"', portfolio[0]["query"])
        self.assertIn('"workflow provenance"', portfolio[0]["query"])
        self.assertTrue(all(item["sanity_passed"] for item in portfolio))
        self.assertTrue(all("how interaction" not in item["query"] for item in portfolio))
        self.assertTrue(all("published since" not in item["query"] for item in portfolio))
        self.assertTrue(all("-programming -coding" in item["query"] for item in portfolio))


if __name__ == "__main__":
    unittest.main()
