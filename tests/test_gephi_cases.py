import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import cli
from network.gephi_cases import (
    UNIVERSITY_TECHNOLOGY_CASE,
    gephi_case_metadata_for_path,
    gephi_visualization_preset_for_path,
    requested_gephi_visualization_seed,
    resolve_gephi_case_request,
)
from network.gephi_observer import (
    compare_science_technology_profiles,
    is_gephi_running,
    load_gephi_visualization_seed,
    science_technology_profile,
    wait_for_gephi_readiness,
)
from network.gephi_paths import GEPHI_BRIDGE_VERSION


def domain_graph(field: str, technology: str, weight: float) -> dict:
    return {
        "nodes": {
            f"science:{field}": {
                "id": f"science:{field}",
                "label": field,
                "attributes": {
                    "node_type": "science_topic",
                    "classification": field,
                },
            },
            f"technology:{technology}": {
                "id": f"technology:{technology}",
                "label": technology,
                "attributes": {
                    "node_type": "cpc_group",
                    "classification": technology,
                },
            },
        },
        "edges": {
            "e1": {
                "id": "e1",
                "source": f"science:{field}",
                "target": f"technology:{technology}",
                "weight": weight,
            }
        },
    }


class GephiCaseTests(unittest.TestCase):
    def test_uncertain_transfer_can_confirm_validated_alternative(self) -> None:
        original = {"transfer_plan_id": "GTP-original"}
        alternative = {
            "transfer_plan_id": "GTP-alternative",
            "alternative_plan": {
                "goal_summary": "Preserve the analysis goal.",
                "expected_effect": "Comparable target analysis.",
                "preview_steps": [],
                "validation": {"operation_coverage": 1.0},
            },
        }
        with (
            patch("cli.interactive_available", return_value=True),
            patch("cli.choose_action", return_value="alternative"),
            patch(
                "cli.generate_gephi_alternative_transfer_plan",
                return_value={"ok": True, "plan": alternative},
            ),
            patch("cli.render_gephi_alternative_plan") as render,
            patch("cli.confirm_action", return_value=True),
            patch("cli.ui_working"),
        ):
            mode, selected = cli.choose_gephi_transfer_plan(
                original,
                Path("/tmp/stanford.gexf"),
            )

        self.assertEqual(mode, "alternative")
        self.assertEqual(selected["transfer_plan_id"], "GTP-alternative")
        render.assert_called_once_with(alternative)

    def test_rejected_alternative_can_fall_back_to_plain_graph(self) -> None:
        alternative = {
            "alternative_plan": {
                "goal_summary": "Preserve the analysis goal.",
                "expected_effect": "Comparable target analysis.",
                "preview_steps": [],
                "validation": {"operation_coverage": 1.0},
            }
        }
        with (
            patch("cli.interactive_available", return_value=True),
            patch("cli.choose_action", side_effect=["alternative", "plain"]),
            patch(
                "cli.generate_gephi_alternative_transfer_plan",
                return_value={"ok": True, "plan": alternative},
            ),
            patch("cli.render_gephi_alternative_plan"),
            patch("cli.confirm_action", return_value=False),
            patch("cli.ui_working"),
        ):
            mode, selected = cli.choose_gephi_transfer_plan(
                {"transfer_plan_id": "GTP-original"},
                Path("/tmp/stanford.gexf"),
            )

        self.assertEqual(mode, "plain")
        self.assertIsNone(selected)

    def test_nonblocking_transfer_gap_skips_menu_and_opens_with_compatible_settings(self) -> None:
        state = json.loads(json.dumps(cli.DEFAULT_STATE))
        plan = {
            "transfer_plan_id": "GTP-partial",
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
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "stanford.gexf"
            target.write_text("<gexf />", encoding="utf-8")
            with (
                patch("cli.read_active_gephi_session", return_value=None),
                patch("cli.read_gephi_history_sessions", return_value=[]),
                patch("cli.prepare_gephi_followup_plan", return_value=plan),
                patch("cli.render_gephi_transfer_preview"),
                patch("cli.choose_gephi_transfer_plan") as choose_transfer,
                patch(
                    "cli.start_gephi_observation",
                    return_value={
                        "ok": True,
                        "session_id": "gephi-stanford",
                        "readiness": {"verified": True},
                    },
                ) as start,
                patch("cli.render_gephi_observation_started"),
                patch("builtins.print"),
            ):
                cli.command_observe_gephi(
                    state,
                    [str(target), "same", "way", "as", "Harvard"],
                    skip_confirmation=True,
                )

        choose_transfer.assert_not_called()
        selected = start.call_args.kwargs["prepared_transfer_plan"]
        self.assertEqual(selected["selection_mode"], "automatic_compatible_only")
        filter_action = next(
            action
            for action in selected["actions"]
            if action["action"] == "reuse_filter_configuration"
        )
        self.assertEqual(filter_action["status"], "excluded_incompatible")

    def test_cancelled_layout_reports_retained_state_without_failure(self) -> None:
        state = {"events": []}
        with (
            patch(
                "cli.execute_gephi_layout_with_status",
                return_value={
                    "ok": False,
                    "cancelled": True,
                    "record": {"edit_id": "GLE-cancelled"},
                },
            ),
            patch("cli.log_event") as log_event,
            patch("builtins.print") as output,
        ):
            cli.command_gephi_layout(
                state,
                ["Apply", "ForceAtlas2", "for", "500", "iterations"],
            )

        rendered = "\n".join(
            " ".join(str(value) for value in call.args) for call in output.call_args_list
        )
        self.assertIn("latest stable graph state was retained", rendered)
        self.assertNotIn("layout edit failed", rendered)
        self.assertEqual(log_event.call_args.args[1], "gephi-layout-cancelled")

    def test_layout_cancellation_wait_is_bounded(self) -> None:
        release = threading.Event()
        worker = threading.Thread(target=release.wait, daemon=True)
        worker.start()
        try:
            completed = cli.wait_for_gephi_layout_cancellation(
                worker,
                timeout_seconds=0.01,
            )
        finally:
            release.set()
            worker.join(1.0)

        self.assertFalse(completed)

    def test_pending_layout_cancellation_returns_control_to_cli(self) -> None:
        state = {"events": []}
        with (
            patch(
                "cli.execute_gephi_layout_with_status",
                return_value={
                    "ok": False,
                    "cancelled": True,
                    "cancellation_pending": True,
                },
            ),
            patch("cli.log_event"),
            patch("builtins.print") as output,
        ):
            cli.command_gephi_layout(
                state,
                ["Apply", "ForceAtlas2", "for", "500", "iterations"],
            )

        rendered = "\n".join(
            " ".join(str(value) for value in call.args)
            for call in output.call_args_list
        )
        self.assertIn("finishing in the background", rendered)
        self.assertIn("latest stable graph state remains available", rendered)

    def test_visualization_seed_42_is_explicit_and_registered_for_overviews(self) -> None:
        request = resolve_gephi_case_request(
            "Open Harvard and apply visualization seed 42"
        )

        self.assertEqual(request["visualization_seed"], 42)
        self.assertEqual(
            requested_gephi_visualization_seed("恢复可视化种子 42"),
            42,
        )
        preset = gephi_visualization_preset_for_path(
            request["target_path"],
            42,
        )
        self.assertIsNotNone(preset)
        self.assertTrue(preset["path"].endswith("seed-42-harvard-overview.json.gz"))

    def test_registered_overviews_are_plain_but_seed_retains_authored_styles(self) -> None:
        for prompt in ("Open University A", "Open University B"):
            with self.subTest(prompt=prompt):
                request = resolve_gephi_case_request(prompt)
                source = Path(request["target_path"])
                text = source.read_text(encoding="utf-8")
                self.assertNotIn("<viz:position", text)
                self.assertNotIn("<viz:color", text)
                self.assertNotIn("<viz:size", text)

                preset = load_gephi_visualization_seed(42, source)
                self.assertTrue(preset["valid"], preset)
                self.assertEqual(len(preset["nodes"]), preset["node_count"])
                self.assertTrue(all("size" in node for node in preset["nodes"].values()))
                self.assertTrue(
                    all("color_rgba" in node for node in preset["nodes"].values())
                )
                self.assertGreater(preset["styled_edge_count"], 0)
        self.assertIsNone(
            resolve_gephi_case_request("Open Harvard")["visualization_seed"]
        )
        self.assertIsNone(
            requested_gephi_visualization_seed("Open Harvard with sample seed 42")
        )

    def test_registered_case_uses_top_half_percent_sample(self) -> None:
        self.assertEqual(
            UNIVERSITY_TECHNOLOGY_CASE["sample"],
            "top_0_5_percent_cited_papers",
        )
        for dataset in UNIVERSITY_TECHNOLOGY_CASE["datasets"].values():
            for variant in (
                "paper",
                "paper_domain",
                "paper_field",
                "paper_subfield",
                "patent",
            ):
                self.assertIn("top-0-5-percent", str(dataset[variant]))

    def test_all_registered_user_study_graphs_are_packaged(self) -> None:
        from zipfile import ZipFile

        directory = Path(__file__).resolve().parents[1] / "datasets" / "gephi"
        bundle = self.enterContext(ZipFile(directory / "university_patent.zip"))
        for dataset in UNIVERSITY_TECHNOLOGY_CASE["datasets"].values():
            for variant in (
                "overview",
                "raw",
                "paper",
                "paper_domain",
                "paper_field",
                "paper_subfield",
                "patent",
            ):
                with self.subTest(dataset=dataset["label"], variant=variant):
                    path = Path(dataset[variant])
                    self.assertIn(
                        "datasets/gephi/university_patent",
                        path.as_posix(),
                    )
                    entry = bundle.getinfo(path.relative_to(directory).as_posix())
                    self.assertGreater(entry.file_size, 0)
                    if (directory / "university_patent").exists():
                        self.assertTrue(path.is_file(), str(path))
                        self.assertEqual(path.stat().st_size, entry.file_size)

    def test_resolves_harvard_overview(self) -> None:
        result = resolve_gephi_case_request("Open Harvard in Gephi")
        self.assertEqual(result["target_key"], "harvard")
        self.assertEqual(result["variant"], "overview")
        self.assertTrue(result["target_path"].endswith("overview.gexf"))

    def test_research_exploration_uses_same_overview_as_explicit_open(self) -> None:
        templates = (
            "I want to explore {school}'s data about paper patent citation today and visualize this complex relationship.",
            "I'd like to explore how {school}'s papers are cited by patents and visualize the relationships.",
            "Can we visualize paper-to-patent citations for {school}?",
            "Let's investigate the relationship between patents and papers from {school}.",
            "I'd like to understand how {school}'s publications connect to patents.",
            "I want to study paper and patent citation links at {school} today.",
            "Visualise {school}'s paper–patent citation data.",
        )
        for school, alias in (("Harvard", "University A"), ("Stanford", "University B")):
            expected = resolve_gephi_case_request(f"Open {alias} in Gephi")
            for template in templates:
                request = template.format(school=school)
                with self.subTest(request=request):
                    result = resolve_gephi_case_request(request)
                    self.assertIsNotNone(result)
                    for key in ("action", "variant", "target_key", "target_path", "citation_relations"):
                        self.assertEqual(result[key], expected[key])

    def test_explicit_network_variants_override_general_research_subject(self) -> None:
        cases = {
            "Explore Harvard paper and patent citation data, using the raw graph.": "raw",
            "Visualize Stanford paper-patent relations at record level.": "raw",
            "Explore Harvard paper-patent data, but open the paper-only network.": "paper",
            "Explore Stanford paper-patent data, using only patents.": "patent",
            "Open Harvard's paper citation network.": "paper",
            "Open Stanford's patent citations.": "patent",
            "Explore Harvard's paper-to-paper citations.": "paper",
            "Explore Stanford's patent-to-patent citations.": "patent",
            "Draw Harvard's paper and patent citation relationships.": "overview",
        }
        for request, variant in cases.items():
            with self.subTest(request=request):
                self.assertEqual(resolve_gephi_case_request(request)["variant"], variant)

    def test_exploration_dispatch_preserves_request_and_bypasses_generic_router(self) -> None:
        for school, target in (("Harvard", "harvard"), ("Stanford", "stanford")):
            request = f"I want to explore {school}'s data about paper patent citation today and visualize this complex relationship."
            with (
                self.subTest(school=school),
                patch("cli.read_active_gephi_session", return_value=None),
                patch("cli.read_gephi_session", return_value=None),
                patch("cli.record_semantic_route_decision"),
                patch("cli.command_observe_gephi") as observe,
                patch("cli.semantic_external_app_decision") as generic_route,
            ):
                cli.handle_natural_prompt(json.loads(json.dumps(cli.DEFAULT_STATE)), request)
            observe.assert_called_once()
            args = observe.call_args.args[1]
            self.assertTrue(args[0].endswith(f"{target}-science-technology-overview.gexf"))
            self.assertEqual(args[1], request)
            generic_route.assert_not_called()

    def test_resolves_harvard_pure_paper_network(self) -> None:
        result = resolve_gephi_case_request(
            "Open the pure paper citation network for Harvard in Gephi"
        )
        self.assertEqual(result["variant"], "paper")
        self.assertEqual(result["graph_role"], "paper_citation_network")
        self.assertEqual(result["citation_relations"], ["paper_paper"])
        self.assertTrue(result["target_path"].endswith("paper-citations.gexf"))

    def test_resolves_three_paper_classification_levels(self) -> None:
        cases = {
            "Open Harvard domain-level paper network in Gephi": (
                "paper_domain",
                "harvard-paper-domain-citations.gexf",
            ),
            "Open Harvard field-level paper network in Gephi": (
                "paper_field",
                "harvard-paper-field-citations.gexf",
            ),
            "Open Harvard subfield-level paper network in Gephi": (
                "paper_subfield",
                "harvard-paper-subfield-citations.gexf",
            ),
        }
        for prompt, (variant, suffix) in cases.items():
            with self.subTest(variant=variant):
                result = resolve_gephi_case_request(prompt)
                self.assertEqual(result["variant"], variant)
                self.assertEqual(result["citation_relations"], ["paper_paper"])
                self.assertTrue(result["target_path"].endswith(suffix))
                metadata = gephi_case_metadata_for_path(result["target_path"])
                self.assertEqual(metadata["variant"], variant)

    def test_resolves_stanford_pure_patent_network(self) -> None:
        result = resolve_gephi_case_request("打开斯坦福纯patent引用图")
        self.assertEqual(result["variant"], "patent")
        self.assertEqual(result["graph_role"], "patent_citation_network")
        self.assertEqual(result["citation_relations"], ["patent_patent"])
        metadata = gephi_case_metadata_for_path(result["target_path"])
        self.assertEqual(metadata["variant"], "patent")

    def test_same_way_uses_stanford_as_target_and_harvard_as_reference(self) -> None:
        result = resolve_gephi_case_request(
            "Analyze Stanford in the same way as Harvard"
        )
        self.assertEqual(result["action"], "observe")
        self.assertEqual(result["target_key"], "stanford")
        self.assertEqual(result["reference_key"], "harvard")

    def test_same_modifications_resolves_university_b_transfer_target(self) -> None:
        result = resolve_gephi_case_request(
            "Apply the same modifications to University B"
        )

        self.assertEqual(result["action"], "observe")
        self.assertEqual(result["target_key"], "stanford")

    def test_explicit_source_to_target_transfer_keeps_direction(self) -> None:
        result = resolve_gephi_case_request(
            "Can you apply the same analyses I have done in University A "
            "to University B in Gephi?"
        )

        self.assertEqual(result["action"], "observe")
        self.assertEqual(result["reference_key"], "harvard")
        self.assertEqual(result["target_key"], "stanford")

    def test_from_to_layout_and_coloring_transfer_keeps_direction(self) -> None:
        result = resolve_gephi_case_request(
            "Apply the layout and coloring from University A to University B"
        )

        self.assertEqual(result["reference_key"], "harvard")
        self.assertEqual(result["target_key"], "stanford")

    def test_compare_resolves_both_registered_datasets(self) -> None:
        result = resolve_gephi_case_request("Compare Harvard and Stanford")
        self.assertEqual(result["action"], "compare")
        self.assertEqual(result["reference_key"], "harvard")
        self.assertEqual(result["target_key"], "stanford")

    def test_university_mention_without_graph_action_is_not_routed(self) -> None:
        self.assertIsNone(
            resolve_gephi_case_request("Find papers written by Harvard researchers")
        )

    def test_natural_language_dispatch_opens_registered_target(self) -> None:
        import cli

        state = json.loads(json.dumps(cli.DEFAULT_STATE))
        decision = {
            "explicit": False,
            "route": "internal",
            "action": "continue",
        }
        with (
            patch("cli.read_review_state", return_value=None),
            patch("cli.semantic_external_app_decision", return_value=decision) as semantic_route,
            patch("cli.read_active_gephi_session", return_value=None),
            patch("cli.read_gephi_session", return_value=None),
            patch("cli.record_semantic_route_decision"),
            patch("cli.command_observe_gephi") as observe,
        ):
            cli.handle_natural_prompt(
                state,
                "Analyze Stanford in the same way as Harvard",
            )
        arguments = observe.call_args.args[1]
        semantic_route.assert_not_called()
        self.assertTrue(arguments[0].endswith("stanford-science-technology-overview.gexf"))
        self.assertIn("same way as Harvard", arguments[1])

    def test_active_university_b_prompt_uses_grounded_dialogue_without_reopening(self) -> None:
        import cli

        state = json.loads(json.dumps(cli.DEFAULT_STATE))
        request = resolve_gephi_case_request(
            "Tell me what the University B network shows"
        )
        decision = {
            "explicit": False,
            "route": "internal",
            "action": "continue",
            "task_frame": {"domain": "gephi"},
        }
        with (
            patch("cli.read_review_state", return_value=None),
            patch("cli.semantic_external_app_decision", return_value=decision),
            patch(
                "cli.read_active_gephi_session",
                return_value={
                    "session_id": "gephi-b",
                    "target": request["target_path"],
                },
            ),
            patch("cli.record_semantic_route_decision"),
            patch("cli.command_gephi_analyze") as analyze,
            patch("cli.command_observe_gephi") as observe,
        ):
            cli.handle_natural_prompt(
                state,
                "Tell me what the University B network shows",
            )

        analyze.assert_called_once()
        observe.assert_not_called()

    def test_active_university_a_defers_opening_university_b_until_close(self) -> None:
        import cli

        state = json.loads(json.dumps(cli.DEFAULT_STATE))
        harvard = resolve_gephi_case_request("Open Harvard")
        stanford = resolve_gephi_case_request("Open Stanford")
        with (
            patch(
                "cli.read_active_gephi_session",
                return_value={
                    "session_id": "gephi-harvard",
                    "target": harvard["target_path"],
                },
            ),
            patch("cli.prepare_gephi_followup_plan") as prepare,
            patch("cli.start_gephi_observation") as start,
        ):
            cli.command_observe_gephi(
                state,
                [
                    stanford["target_path"],
                    "Analyze Stanford in the same way as Harvard",
                ],
            )

        pending = state["pending_gephi_transition"]
        self.assertEqual(pending["from_session_id"], "gephi-harvard")
        self.assertEqual(pending["target_label"], "Stanford")
        prepare.assert_not_called()
        start.assert_not_called()

    def test_prompt_identifies_active_gephi_dataset(self) -> None:
        import cli

        harvard = resolve_gephi_case_request("Open Harvard")
        with patch(
            "cli.read_active_gephi_session",
            return_value={"session_id": "gephi-harvard", "target": harvard["target_path"]},
        ):
            prompt = cli.cli_prompt({})

        self.assertIn("gephi:Harvard>", prompt)

    def test_finalized_a_session_continues_deferred_b_transition(self) -> None:
        import cli

        state = json.loads(json.dumps(cli.DEFAULT_STATE))
        state["pending_gephi_transition"] = {
            "from_session_id": "gephi-harvard",
            "target_label": "University B",
            "args": ["stanford.gexf", "same way as Harvard"],
        }
        notification = {
            "type": "gephi_session_finalized",
            "session_id": "gephi-harvard",
            "dataset": "University A",
            "reason": "app_closed",
            "session_path": "/tmp/harvard/session.json",
        }
        with (
            patch("cli.command_observe_gephi") as observe,
            patch("builtins.print"),
            patch("cli.save_state"),
        ):
            handled = cli.report_gephi_lifecycle_notifications(
                state,
                [notification],
            )

        self.assertTrue(handled)
        self.assertIsNone(state["pending_gephi_transition"])
        observe.assert_called_once_with(
            state,
            ["stanford.gexf", "same way as Harvard"],
            skip_confirmation=True,
        )

    def test_gephi_started_panel_hides_internal_session_details(self) -> None:
        import cli

        result = {
            "session_id": "gephi-internal-id",
            "mode": "gephi-bridge",
            "readiness": {
                "verified": True,
                "workspace_node_count": 120,
                "workspace_edge_count": 340,
            },
        }
        with (
            patch("cli.RICH_AVAILABLE", False),
            patch("builtins.print") as output,
        ):
            cli.render_gephi_observation_started(
                "Harvard overview",
                result,
            )

        rendered = " ".join(
            str(argument)
            for call in output.call_args_list
            for argument in call.args
        )
        self.assertIn("Harvard overview", rendered)
        self.assertIn("120 nodes", rendered)
        self.assertIn("Plain visualization", rendered)
        self.assertNotIn("gephi-internal-id", rendered)
        self.assertNotIn("gephi-bridge", rendered)

    def test_pending_gephi_import_is_monitored_without_user_instruction(self) -> None:
        import cli

        result = {
            "session_id": "gephi-pending",
            "readiness": {"verified": False},
        }
        with (
            patch("cli.RICH_AVAILABLE", False),
            patch("builtins.print") as output,
        ):
            cli.render_gephi_observation_started("Harvard overview", result)

        rendered = " ".join(
            str(argument)
            for call in output.call_args_list
            for argument in call.args
        )
        self.assertIn("Waiting for graph import to complete", rendered)
        self.assertIn("Monitoring graph import automatically", rendered)
        self.assertNotIn("Capture", rendered)
        self.assertNotIn("Confirm the Import Report", rendered)

    def test_unavailable_bridge_is_not_described_as_pending_import(self) -> None:
        result = {
            "session_id": "gephi-no-bridge",
            "readiness": {
                "verified": False,
                "status": "bridge_unavailable",
                "reason": "The Gephi bridge did not load.",
            },
        }
        with (
            patch("cli.RICH_AVAILABLE", False),
            patch("cli.gephi_bridge_recovery_guidance", return_value="Run setup."),
            patch("builtins.print") as output,
        ):
            cli.render_gephi_observation_started("Harvard overview", result)

        rendered = " ".join(
            str(argument)
            for call in output.call_args_list
            for argument in call.args
        )
        self.assertIn("live bridge unavailable", rendered)
        self.assertIn("Setup repair required", rendered)
        self.assertIn("Run setup", rendered)
        self.assertNotIn("Waiting for graph import", rendered)

    def test_ready_gephi_import_notification_enables_live_actions(self) -> None:
        import cli

        state = json.loads(json.dumps(cli.DEFAULT_STATE))
        notification = {
            "type": "gephi_import_ready",
            "session_id": "gephi-harvard",
            "dataset": "University A overview",
            "node_count": 4397,
            "edge_count": 23883,
        }
        with (
            patch("cli.RICH_AVAILABLE", False),
            patch("builtins.print") as output,
        ):
            handled = cli.report_gephi_lifecycle_notifications(
                state,
                [notification],
            )

        rendered = " ".join(
            str(argument)
            for call in output.call_args_list
            for argument in call.args
        )
        self.assertTrue(handled)
        self.assertIn("Gephi Graph Ready", rendered)
        self.assertIn("4397 nodes", rendered)
        self.assertIn("Selection, layout, and appearance available", rendered)

    def test_grounded_answer_shows_basis_but_hides_detailed_diagnostics(self) -> None:
        import cli

        answer = {
            "answer": "The selected topic links strongly to two CPC groups.",
            "evidence_used": ["GO-0012 with internal metric details"],
            "limitations": ["The selection contains only visible nodes."],
            "confidence": 0.91,
        }
        with (
            patch("cli.RICH_AVAILABLE", False),
            patch("builtins.print") as output,
        ):
            cli.render_grounded_gephi_answer(
                answer,
                basis="current Stanford selection + prior Harvard context",
            )

        rendered = " ".join(
            str(argument)
            for call in output.call_args_list
            for argument in call.args
        )
        self.assertIn("Based on: current Stanford selection", rendered)
        self.assertIn("Boundary:", rendered)
        self.assertNotIn("Evidence used", rendered)
        self.assertNotIn("GO-0012", rendered)
        self.assertNotIn("91%", rendered)

    def test_finalized_session_notice_is_concise_and_actionable(self) -> None:
        import cli

        state = json.loads(json.dumps(cli.DEFAULT_STATE))
        notification = {
            "type": "gephi_session_finalized",
            "session_id": "gephi-harvard",
            "dataset": "University A overview",
            "case_role": "university_a",
            "reason": "app_closed",
            "session_path": "/tmp/internal/session.json",
            "summary": {
                "layout_episodes": 1,
                "appearance_episodes": 2,
                "selection_episodes": 4,
                "analysis_turns": 3,
            },
        }
        with (
            patch("builtins.print") as output,
            patch("cli.save_state"),
        ):
            cli.report_gephi_lifecycle_notifications(state, [notification])

        rendered = " ".join(
            str(argument)
            for call in output.call_args_list
            for argument in call.args
        )
        self.assertIn("Harvard overview exploration saved", rendered)
        self.assertIn("1 layout sequence", rendered)
        self.assertIn("4 selections", rendered)
        self.assertIn("Next: Explore Stanford", rendered)
        self.assertNotIn("/tmp/internal", rendered)
        self.assertNotIn("app_closed", rendered)

    def test_path_metadata_identifies_case_role(self) -> None:
        request = resolve_gephi_case_request("Open University B")
        metadata = gephi_case_metadata_for_path(request["target_path"])
        self.assertEqual(metadata["dataset_key"], "stanford")
        self.assertEqual(metadata["case_role"], "university_b")

    def test_readiness_requires_non_empty_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / "graph.gexf"
            target.write_text(
                "<gexf xmlns='http://gexf.net/1.3'><graph>"
                "<nodes><node id='a'/></nodes><edges/></graph></gexf>",
                encoding="utf-8",
            )
            bridge = root / "bridge.jsonl"
            bridge.write_text(
                json.dumps(
                    {
                        "time": "2026-07-31T10:00:01",
                        "type": "bridge_started",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            workspace = root / "workspace.json"
            workspace.write_text(
                json.dumps({"node_count": 1, "edge_count": 0, "nodes": [{}]}),
                encoding="utf-8",
            )
            result = wait_for_gephi_readiness(
                bridge,
                workspace,
                "2026-07-31T10:00:00",
                target,
                timeout_seconds=0,
            )
        self.assertTrue(result["verified"])
        self.assertEqual(result["status"], "ready")

    def test_readiness_rejects_loaded_stale_bridge(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / "graph.gexf"
            target.write_text(
                "<gexf xmlns='http://gexf.net/1.3'><graph>"
                "<nodes><node id='a'/></nodes><edges/></graph></gexf>",
                encoding="utf-8",
            )
            bridge = root / "bridge.jsonl"
            bridge.write_text(
                json.dumps(
                    {
                        "time": "2026-07-31T10:00:01",
                        "type": "bridge_started",
                        "bridge_version": "0.28",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            workspace = root / "workspace.json"
            workspace.write_text(
                json.dumps({"node_count": 1, "edge_count": 0, "nodes": [{}]}),
                encoding="utf-8",
            )

            result = wait_for_gephi_readiness(
                bridge,
                workspace,
                "2026-07-31T10:00:00",
                target,
                timeout_seconds=0,
            )

        self.assertFalse(result["verified"])
        self.assertEqual(result["status"], "bridge_version_mismatch")
        self.assertIn(
            f"version {GEPHI_BRIDGE_VERSION} is required",
            result["reason"],
        )

    def test_empty_workspace_is_not_reported_ready(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / "graph.gexf"
            target.write_text(
                "<gexf xmlns='http://gexf.net/1.3'><graph>"
                "<nodes><node id='a'/></nodes><edges/></graph></gexf>",
                encoding="utf-8",
            )
            bridge = root / "bridge.jsonl"
            bridge.write_text(
                json.dumps(
                    {
                        "time": "2026-07-31T10:00:01",
                        "type": "bridge_started",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            workspace = root / "workspace.json"
            workspace.write_text(
                json.dumps({"node_count": 0, "edge_count": 0}),
                encoding="utf-8",
            )
            result = wait_for_gephi_readiness(
                bridge,
                workspace,
                "2026-07-31T10:00:00",
                target,
                timeout_seconds=0,
            )
        self.assertFalse(result["verified"])
        self.assertEqual(result["status"], "awaiting_import_confirmation")

    def test_different_non_empty_graph_is_not_reported_ready(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / "graph.gexf"
            target.write_text(
                "<gexf xmlns='http://gexf.net/1.3'><graph>"
                "<nodes><node id='a'/></nodes><edges/></graph></gexf>",
                encoding="utf-8",
            )
            bridge = root / "bridge.jsonl"
            bridge.write_text(
                json.dumps(
                    {
                        "time": "2026-07-31T10:00:01",
                        "type": "bridge_started",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            workspace = root / "workspace.json"
            workspace.write_text(
                json.dumps({"node_count": 2, "edge_count": 1}),
                encoding="utf-8",
            )
            result = wait_for_gephi_readiness(
                bridge,
                workspace,
                "2026-07-31T10:00:00",
                target,
                timeout_seconds=0,
            )
        self.assertFalse(result["verified"])
        self.assertEqual(result["status"], "graph_count_mismatch")

    def test_gephi_process_detection_accepts_java_app_process(self) -> None:
        with patch("network.gephi_observer.process_running", return_value=True):
            self.assertTrue(is_gephi_running())

    def test_domain_profile_uses_fractional_edge_weight(self) -> None:
        graph = domain_graph("Computer Science", "G06F", 8.0)
        profile = science_technology_profile(graph)
        self.assertEqual(profile["status"], "ready")
        self.assertEqual(profile["science_topics"][0]["share"], 1.0)
        self.assertIn("Electric digital data processing", profile["technology_areas"][0]["label"])

    def test_domain_comparison_is_normalized_and_descriptive(self) -> None:
        reference = science_technology_profile(
            domain_graph("Medicine", "A61P", 20.0)
        )
        current = science_technology_profile(
            domain_graph("Computer Science", "G06F", 10.0)
        )
        comparison = compare_science_technology_profiles(
            reference,
            current,
            "Harvard",
            "Stanford",
        )
        self.assertEqual(comparison["status"], "ready")
        self.assertTrue(comparison["claims"])
        self.assertIn("descriptive", comparison["boundary"])


if __name__ == "__main__":
    unittest.main()
