import copy
import io
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cli
from network.gephi_observer import (
    build_gephi_action_plan, build_gephi_appearance_plan,
    build_gephi_conversation_evidence, build_gephi_grounding_selection,
    execute_live_gephi_appearance_edit, is_gephi_appearance_edit_request,
)
from tests.test_gephi_grounding import synthetic_workspace_snapshot


COLOR_REQUESTS = (
    "coloring the node based on their semantic_group",
    "colouring the nodes according to semantic_group",
    "Please recoloring the vertices using semantic_group",
    "Can you paint the nodes by semantic_group?",
    "painting nodes based on their semantic_group",
    "shading the nodes by semantic_group",
    "coloring the selected nodes using the semantic_group attribute",
    "Could you please color the clicked node using semantic_group?",
)
INFO_REQUESTS = (
    "clicked node info",
    "Give me info about the node I just clicked",
    "Tell me about the cluster I just brushed",
    "info on this cluster",
    "describing the brushed area",
    "What color is the node I clicked?",
    "What is the PageRank of the clicked node?",
    "Explain the community of the node I clicked",
)


def semantic_snapshot():
    snapshot = synthetic_workspace_snapshot()
    for node in snapshot["nodes"]:
        node["attributes"]["semantic_group"] = node["attributes"]["community"]
    return snapshot


class NaturalGephiIntentTests(unittest.TestCase):
    def test_color_variants_plan_real_attribute_partition(self):
        for request in COLOR_REQUESTS:
            with self.subTest(request=request):
                self.assertTrue(is_gephi_appearance_edit_request(request))
                actions = build_gephi_action_plan(request, semantic_snapshot(), use_llm=False)
                self.assertEqual(actions["operation_ids"], ["apply_appearance"])
                plan = build_gephi_appearance_plan(request, semantic_snapshot(), use_llm=False)
                self.assertTrue(plan["valid"], plan["errors"])
                self.assertEqual(plan["node"]["attribute"], "semantic_group")
                self.assertEqual(plan["node"]["mode"], "partition")

    def test_named_missing_attribute_does_not_fall_back_to_community(self):
        plan = build_gephi_appearance_plan(COLOR_REQUESTS[0], synthetic_workspace_snapshot(), use_llm=False)
        self.assertFalse(plan["valid"])
        self.assertIn("semantic_group", " ".join(plan["errors"]))

    def test_info_questions_do_not_plan_mutations_or_call_action_llm(self):
        with patch("network.gephi_observer.plan_gephi_actions_with_llm") as planner:
            for request in INFO_REQUESTS:
                with self.subTest(request=request):
                    self.assertFalse(is_gephi_appearance_edit_request(request))
                    plan = build_gephi_action_plan(request, {}, use_llm=True)
                    self.assertEqual(plan["target_scope"], "current_selection")
                    self.assertEqual(plan["operation_ids"], ["summarize_selection"])
            planner.assert_not_called()

    def test_explicit_tutorials_do_not_plan_live_operations(self):
        for request in (
            "How do I color nodes by semantic_group?",
            "How to color the selected nodes?",
            "Can you explain how to color the nodes by community?",
            "Show me how to run PageRank on the selected node.",
        ):
            with self.subTest(request=request):
                self.assertFalse(is_gephi_appearance_edit_request(request))
                self.assertEqual(build_gephi_action_plan(request, {}, use_llm=True)["operation_ids"], [])

    def test_cli_dispatches_variants_without_semantic_router_or_live_mutations(self):
        for request in COLOR_REQUESTS + INFO_REQUESTS:
            with (
                self.subTest(request=request),
                patch("cli.read_active_gephi_session", return_value={"session_id": "active"}),
                patch("cli.read_gephi_session", return_value={"workspace_snapshot": semantic_snapshot()}),
                patch("cli.read_review_state", return_value=None),
                patch("cli.resolve_gephi_case_request", return_value=None),
                patch("cli.semantic_external_app_decision") as semantic_route,
                patch("cli.record_semantic_route_decision"),
                patch("cli.command_gephi_appearance") as appearance,
                patch("cli.command_gephi_analyze") as analyze,
                patch("cli.command_gephi_action") as action,
                patch("cli.command_gephi_layout") as layout,
            ):
                cli.handle_natural_prompt(copy.deepcopy(cli.DEFAULT_STATE), request)
                (appearance if request in COLOR_REQUESTS else analyze).assert_called_once()
                (analyze if request in COLOR_REQUESTS else appearance).assert_not_called()
                semantic_route.assert_not_called()
                action.assert_not_called()
                layout.assert_not_called()

    def test_latest_click_then_brush_then_clear_controls_grounding(self):
        with tempfile.TemporaryDirectory() as directory:
            session = {
                "session_id": "natural-selection", "session_dir": directory,
                "dataset": {"label": "University A"},
                "workspace_snapshot": semantic_snapshot(),
                "semantic_observations": [],
            }
            for index, (ids, request, kind) in enumerate((
                (["a"], "clicked node info", "single_node"),
                (["b", "c"], "Tell me about the cluster I just brushed", "area_or_cluster"),
                ([], "info on this cluster", None),
            )):
                with self.subTest(request=request):
                    session["workspace_snapshot"]["selected_node_ids"] = ids
                    session["semantic_observations"].append({
                        "observation_id": f"GO-{index}",
                        "observation_type": "selection" if ids else "selection_clear",
                        "source_action": "selection_changed", "node_ids": ids,
                        "claim": "Current Gephi selection changed.",
                        "evidence_event_ids": [f"GE-{index}"],
                    })
                    selection = build_gephi_grounding_selection(session, request, use_llm=False)
                    self.assertEqual(selection["selected_node_ids"], ids)
                    if not ids:
                        self.assertIn("selection_state", selection["evidence_sufficiency"]["missing_requirements"])
                    if kind:
                        packet = build_gephi_conversation_evidence(session, selection)
                        latest = packet["latest_selection"]
                        self.assertEqual(latest["kind"], kind)
                        self.assertEqual({node["node_id"] for node in latest["selected_nodes"]}, set(ids))
                        self.assertEqual(latest["selected_node_count"], len(ids))

    def test_no_selection_requests_selection_instead_of_answering_whole_graph(self):
        with (
            patch("cli.reconcile_active_gephi_session", return_value={"session": {"session_id": "saved"}}),
            patch("cli.read_active_gephi_session", return_value=None),
            patch("cli.route_external_app_need", return_value={}),
            patch("cli.read_gephi_history_sessions", return_value=[]),
            patch("cli.build_cross_session_gephi_grounding_selection", return_value={
                "selected_node_ids": [], "unresolved_operations": ["select_subgraph"],
            }),
            patch("cli.persist_gephi_session_state"),
            patch("cli.answer_gephi_question_with_claude") as answer,
            redirect_stdout(io.StringIO()) as output,
        ):
            cli.command_gephi_analyze({}, ["clicked node info"])
        answer.assert_not_called()
        self.assertIn("No captured Gephi node selection", output.getvalue())

    def test_gerund_request_checks_schema_applies_colors_and_verifies_readback(self):
        request = COLOR_REQUESTS[0]
        before = semantic_snapshot()
        plan = build_gephi_appearance_plan(request, before, use_llm=False)
        after = copy.deepcopy(before)
        for node in after["nodes"]:
            node["color_rgba"] = plan["node"]["category_colors"][node["attributes"]["semantic_group"]]
        with tempfile.TemporaryDirectory() as directory:
            active = {"session_id": "color", "command_path": str(Path(directory) / "commands.jsonl")}
            session = {"session_id": "color", "session_dir": directory}
            with (
                patch("network.gephi_observer.reconcile_active_gephi_session", return_value={"active": True}),
                patch("network.gephi_observer.read_active_gephi_session", return_value=active),
                patch("network.gephi_observer.ensure_active_gephi_workspace_ready", return_value={"ok": True}),
                patch("network.gephi_observer.capture_live_gephi_checkpoint", side_effect=[
                    {"ok": True, "live": True, "session": {**session, "workspace_snapshot": before}},
                    {"ok": True, "live": True, "session": {**session, "workspace_snapshot": after}},
                ]),
                patch("network.gephi_observer._append_gephi_bridge_command") as send,
                patch("network.gephi_observer._wait_for_gephi_command", return_value={
                    "type": "command_completed", "result": {"changed_nodes": 3, "changed_edges": 0},
                }),
                patch("network.gephi_observer.persist_gephi_session_state"),
            ):
                result = execute_live_gephi_appearance_edit(request, use_llm=False)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["record"]["verification"]["status"], "verified")
        command = send.call_args.args[1]
        self.assertEqual(command["type"], "apply_colors")
        self.assertEqual(command["payload"]["node"]["attribute"], "semantic_group")


if __name__ == "__main__":
    unittest.main()
