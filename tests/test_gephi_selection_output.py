import copy
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

from rich.console import Console
import cli
from network.gephi_observer import build_gephi_grounding_selection, build_gephi_conversation_evidence, build_gephi_semantic_observations, latest_gephi_selection_observation
from network.gephi_selection_output import build_selection_output, write_selection_artifacts, render_region_svg
from tests.test_gephi_grounding import synthetic_workspace_snapshot


def graph():
    return {
        "nodes": {key: {"id": key, "label": f"Node {key}", "attributes": {"semantic_group": "A" if key == "a" else "B", "node_type": "topic", "paper_count": 3}} for key in "abcd"},
        "edges": {
            "ab": {"source": "a", "target": "b", "directed": True, "weight": 0},
            "ba": {"source": "b", "target": "a", "directed": True, "weight": 2},
            "ab2": {"source": "a", "target": "b", "directed": True, "weight": 3},
            "aa": {"source": "a", "target": "a", "directed": True, "weight": 1},
            "ac": {"source": "a", "target": "c", "directed": False, "weight": 4},
        },
    }


class SelectionOutputTests(unittest.TestCase):
    def test_custom_mode_click_origin_survives_sampling_and_produces_node_output(self):
        snapshot = synthetic_workspace_snapshot()
        events = [
            {"action": "citation_focus_locked", "payload": {"node_id": "a"}},
            {"action": "selection_changed", "payload": {"node_ids": ["a"], "selection_mode": "custom", "selection_origin": "click_focus"}},
            {"action": "selection_changed", "payload": {"node_ids": [], "selection_mode": "direct", "selection_origin": "native"}},
        ]
        observations = build_gephi_semantic_observations(events, {}, "", snapshot)
        selected = latest_gephi_selection_observation(observations)
        self.assertEqual(selected["node_ids"], ["a"])
        self.assertEqual(selected["metrics"]["selection_origin"], "click_focus")
        with tempfile.TemporaryDirectory() as directory:
            snapshot.update(selection_context={"kind": "clicked_node", "focus_node_id": "a"}, selected_node_ids=["a"])
            session = {"session_id": "custom-click", "session_dir": directory, "workspace_snapshot": snapshot, "semantic_observations": observations}
            selection = build_gephi_grounding_selection(session, "Can you tell me more information about the node I just clicked", use_llm=False)
            self.assertEqual(selection["selected_node_ids"], ["a"])
        brushed = {"observation_type": "selection", "source_action": "selection_changed", "node_ids": ["b", "c"], "metrics": {"selection_mode": "rectangle", "selection_origin": "native"}}
        self.assertEqual(latest_gephi_selection_observation(observations + [brushed])["node_ids"], ["b", "c"])

    def test_analyze_command_adds_table_or_inline_figure_and_keeps_report(self):
        for ids in (["a"], ["a", "b", "c"]):
            with self.subTest(ids=ids), tempfile.TemporaryDirectory() as directory:
                snapshot = synthetic_workspace_snapshot()
                snapshot.update(selected_node_ids=ids, selection_context={"kind": "clicked_node" if len(ids) == 1 else "native", "focus_node_id": ids[0] if len(ids) == 1 else ""})
                session = {"session_id": "test-selection", "session_dir": directory, "workspace_snapshot": snapshot, "semantic_observations": [], "dataset": {"label": "University A"}}
                stream = io.StringIO()
                with (
                    patch("cli.reconcile_active_gephi_session", return_value={"active": True}),
                    patch("cli.materialize_fresh_active_gephi_readback", return_value={"ok": True, "fresh": True, "session": session}),
                    patch("cli.route_external_app_need", return_value={"route": "internal", "need": "sufficient"}),
                    patch("cli.read_gephi_history_sessions", return_value=[]),
                    patch("cli.build_cross_session_gephi_grounding_selection", side_effect=lambda current, request, *args, **kwargs: build_gephi_grounding_selection(current, request, use_llm=False)),
                    patch("cli.answer_gephi_question_with_claude", return_value=({"answer": "Grounded selection explanation", "limitations": [], "confidence": 1}, "test")),
                    patch("cli.persist_gephi_session_state"), patch("cli.log_event"),
                    patch("cli.append_terminal_figure", return_value={"status": "sent"}) as preview,
                    patch("cli.console", Console(file=stream, width=110)), patch("sys.stdout", stream),
                ):
                    cli.command_gephi_analyze({}, ["clicked node info" if len(ids) == 1 else "Tell me about the cluster I just brushed"])
                reports = list(Path(directory).glob("*-analysis.md"))
                self.assertEqual(len(reports), 1, stream.getvalue())
                if len(ids) == 1:
                    self.assertIn("## Node data", reports[0].read_text())
                    self.assertIn("## Neighbors", reports[0].read_text())
                    preview.assert_not_called()
                    rendered = stream.getvalue()
                    self.assertLess(rendered.index("Node data"), rendered.index("Grounded selection explanation"))
                else:
                    preview.assert_called_once()
                    self.assertEqual(preview.call_args.kwargs["title"], "Selected region distributions")
                    self.assertTrue(Path(preview.call_args.args[0]).exists())
                    self.assertIn("![Selected region distributions]", reports[0].read_text())

    def test_node_counts_distinguish_unique_neighbors_parallel_edges_and_loops(self):
        output = build_selection_output(graph(), ["a"])
        self.assertEqual(output["counts"], {"incoming_edges": 2, "outgoing_edges": 3, "undirected_edges": 1, "self_loops": 1, "unique_neighbors": 2})
        self.assertEqual(output["raw"]["Id"], "a")
        self.assertEqual(output["neighbors"][0]["id"], "b")
        self.assertEqual(output["neighbors"][0]["edge_count"], 3)
        self.assertEqual(output["neighbors"][0]["weight_sum"], 5)
        self.assertEqual(len(output["incident_edges"]), 5)
        self.assertEqual(output["incident_edges"][0]["weight"], 0)

    def test_full_region_distribution_includes_isolates_and_missing_attributes(self):
        source = graph()
        source["nodes"]["d"]["attributes"].pop("semantic_group")
        output = build_selection_output(source, ["a", "b", "d"])
        self.assertEqual(output["internal_edge_count"], 4)
        self.assertEqual(output["boundary_edge_count"], 1)
        self.assertEqual(output["distributions"]["internal_degree"], {5: 1, 3: 1, 0: 1})
        self.assertEqual(output["distributions"]["semantic_group"]["(missing)"], 1)
        self.assertEqual(sum(row["internal_degree"] for row in output["nodes"]), 2 * output["internal_edge_count"])

    def test_distribution_uses_more_than_evidence_packet_node_limit(self):
        source = {"nodes": {str(i): {"id": str(i), "attributes": {"semantic_group": str(i % 16)}} for i in range(150)}, "edges": {}}
        output = build_selection_output(source, list(source["nodes"]))
        self.assertEqual(len(output["nodes"]), 150)
        self.assertEqual(output["distributions"]["internal_degree"], {0: 150})
        svg = render_region_svg(output)
        ET.fromstring(svg)
        self.assertIn("Other (remaining categories)", svg)
        self.assertIn("150 selected nodes", svg)

    def test_missing_node_does_not_generate_partial_distribution(self):
        with self.assertRaises(ValueError):
            build_selection_output(graph(), ["a", "absent"])

    def test_export_writes_raw_row_neighbors_and_embedded_chart(self):
        with tempfile.TemporaryDirectory() as directory:
            node_path = Path(directory) / "node.md"
            node_path.write_text("# Summary\n\nNode explanation.")
            output = build_selection_output(graph(), ["a"])
            artifacts = write_selection_artifacts(output, node_path, selection_id="GS-node", dataset_label="University A")
            with Path(artifacts["node_data"]).open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["semantic_group"], "A")
            text = node_path.read_text()
            self.assertLess(text.index("## Node data"), text.index("# Summary"))
            self.assertLess(text.index("# Summary"), text.index("## Neighbors"))
            with Path(artifacts["neighbors"]).open() as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 5)
            region_path = Path(directory) / "cluster.md"
            region_path.write_text("# Summary\n\nRegion explanation.")
            artifacts = write_selection_artifacts(build_selection_output(graph(), ["a", "b", "d"]), region_path, selection_id="GS-area", dataset_label="University A")
            self.assertTrue(Path(artifacts["figure"]).read_bytes().startswith(b"\x89PNG"))
            self.assertIn("cluster-distributions.png", region_path.read_text())
            with Path(artifacts["region_nodes"]).open() as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 3)

    def test_tui_renders_node_data_before_summary_and_neighbors(self):
        for rich in (True, False):
            stream = io.StringIO()
            with self.subTest(rich=rich), patch("cli.RICH_AVAILABLE", rich), patch("cli.console", Console(file=stream, width=110)), patch("sys.stdout", stream):
                cli.render_grounded_gephi_answer({"answer": "A useful explanation", "limitations": ["Captured graph only"]}, selection_output=build_selection_output(graph(), ["a"]))
            text = stream.getvalue()
            self.assertLess(text.index("Node data"), text.index("A useful explanation"))
            self.assertLess(text.index("A useful explanation"), text.index("Neighbors"))
            self.assertIn("Captured graph only", text)

    def test_checkpoint_focus_overrides_automatic_neighborhood_but_brush_supersedes_focus(self):
        with tempfile.TemporaryDirectory() as directory:
            session = {"session_id": "focus", "session_dir": directory, "workspace_snapshot": synthetic_workspace_snapshot(), "semantic_observations": [{"observation_id": "GO-old", "observation_type": "selection", "source_action": "selection_changed", "node_ids": ["a", "b", "c"], "claim": "Automatic neighbors highlighted."}]}
            session["workspace_snapshot"]["selection_context"] = {"kind": "clicked_node", "focus_node_id": "a"}
            selected = build_gephi_grounding_selection(session, "clicked node info", use_llm=False)
            self.assertEqual(selected["selected_node_ids"], ["a"])
            packet = build_gephi_conversation_evidence(session, selected)
            self.assertEqual(packet["latest_selection"]["kind"], "single_node")
            session["workspace_snapshot"].update(selection_context={"kind": "native", "focus_node_id": ""}, selected_node_ids=["b", "c"])
            selected = build_gephi_grounding_selection(session, "Tell me about the cluster I brushed", use_llm=False)
            self.assertEqual(selected["selected_node_ids"], ["b", "c"])
            session["workspace_snapshot"]["selected_node_ids"] = []
            selected = build_gephi_grounding_selection(session, "clicked node info", use_llm=False)
            self.assertEqual(selected["selected_node_ids"], [])

    def test_newer_click_event_is_not_overwritten_by_older_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshot = synthetic_workspace_snapshot()
            snapshot.update(captured_at="2026-09-06T12:00:00", selection_context={"kind": "clicked_node", "focus_node_id": "a"})
            session = {"session_id": "focus", "session_dir": directory, "workspace_snapshot": snapshot, "semantic_observations": [{"observation_id": "GO-click", "observation_type": "selection", "source_action": "citation_focus_switched", "event_timestamp": "2026-09-06T12:00:01", "node_ids": ["b"], "claim": "Clicked node b."}]}
            self.assertEqual(build_gephi_grounding_selection(session, "clicked node info", use_llm=False)["selected_node_ids"], ["b"])


if __name__ == "__main__":
    unittest.main()
