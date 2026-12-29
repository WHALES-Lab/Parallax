import copy
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import networkx as nx

import cli
from network.gephi_cases import resolve_gephi_case_request
from network.gephi_comparison import ComparisonUnavailable, captured_scope, paired_calculations
from network.gephi_observer import (
    _history_record, build_cross_session_gephi_grounding_selection,
    build_gephi_conversation_evidence, complete_gephi_comparison,
    normalize_graph_payload, write_scoped_gephi_analysis,
    resolve_reference_gephi_session,
)
from tests.test_gephi_grounding import workflow_session


def graph(edges, size=4):
    return {
        "nodes": {str(i): {"id": str(i), "label": f"Node {i}"} for i in range(size)},
        "edges": {str(i): {"id": str(i), "source": str(u), "target": str(v), "weight": 1, "directed": False}
                  for i, (u, v) in enumerate(edges)},
        "node_count": size, "edge_count": len(edges),
        "active_filter": {"filtering": False, "query": {}},
        "selected_node_ids": ["0", "1"],
    }


class ComparisonTestCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.star = graph([(0, 1), (0, 2), (0, 3)])
        self.ring = graph([(0, 1), (1, 2), (2, 3), (3, 0)])


class PairedCalculationTests(ComparisonTestCase):
    def test_known_graphs_produce_real_distinct_metrics(self):
        result = paired_calculations(self.star, self.ring, self.root)
        a, b = (result["results"][key]["metrics"] for key in ("reference", "current"))
        self.assertAlmostEqual(a["density"], 0.5)
        self.assertAlmostEqual(b["density"], 2 / 3)
        self.assertEqual(a["degree_centralization"], 1)
        self.assertEqual(b["degree_centralization"], 0)
        self.assertEqual(a["max_betweenness"], 1)
        self.assertEqual(a["top_pagerank_nodes"][0]["node_id"], "0")
        self.assertAlmostEqual(sum(row["node_share"] for row in a["degree_distribution"]), 1)
        self.assertEqual(set(a["community_membership"]), set(self.star["nodes"]))

    def test_duplicates_reciprocals_loops_do_not_inflate_density(self):
        duplicate = graph([(0, 1), (1, 0), (0, 1), (0, 0)], 2)
        duplicate["edges"]["0"]["weight"] = 100
        metrics = paired_calculations(duplicate, duplicate, self.root)["results"]["reference"]["metrics"]
        self.assertEqual(metrics["density"], 1)
        self.assertEqual(metrics["average_degree"], 1)
        self.assertEqual(metrics["self_loop_count"], 1)
        self.assertEqual(metrics["structural_edge_count"], 1)

    def test_cache_reuses_exact_input_and_invalidates_graph_edits(self):
        first = paired_calculations(self.star, self.ring, self.root)
        second = paired_calculations(self.star, self.ring, self.root)
        self.assertTrue(all(r["cache_hit"] for r in second["results"].values()))
        self.ring["nodes"]["0"]["label"] = "Changed label"
        third = paired_calculations(self.star, self.ring, self.root)
        self.assertTrue(third["results"]["reference"]["cache_hit"])
        self.assertFalse(third["results"]["current"]["cache_hit"])
        self.assertNotEqual(first["results"]["current"]["fingerprint"], third["results"]["current"]["fingerprint"])

    def test_edgeless_graph_has_no_fabricated_modularity(self):
        result = paired_calculations(graph([], 3), graph([], 2), self.root)
        self.assertNotIn("modularity", result["comparable_metrics"])
        self.assertNotIn("cross_community_edge_ratio", result["comparable_metrics"])
        self.assertEqual(result["results"]["reference"]["metrics"]["component_count"], 3)

    def test_failed_pagerank_is_retryable_and_not_compared(self):
        with patch("networkx.pagerank", side_effect=nx.PowerIterationFailedConvergence(500)):
            result = paired_calculations(self.star, self.ring, self.root)
        self.assertEqual(result["status"], "partial")
        self.assertNotIn("pagerank_max_relative_to_uniform", result["comparable_metrics"])
        self.assertTrue(all(r["failures"]["pagerank"] for r in result["results"].values()))
        retried = paired_calculations(self.star, self.ring, self.root)
        self.assertEqual(retried["status"], "ready")
        self.assertFalse(retried["results"]["reference"]["cache_hit"])

    def test_both_sides_share_sampling_policy(self):
        large = graph([(i, i + 1) for i in range(200)], 201)
        result = paired_calculations(self.star, large, self.root)
        methods = [item["method"] for item in result["results"].values()]
        self.assertEqual(methods[0], methods[1])
        self.assertEqual(methods[0]["betweenness_source_count"], 4)

    def test_visible_edge_filter_is_respected(self):
        self.star.update(visible_node_ids=list(self.star["nodes"]), visible_edge_ids=["0"])
        scoped = captured_scope(self.star, "visible_graph")
        self.assertEqual(set(scoped["edges"]), {"0"})

    def test_missing_selection_and_truncated_snapshot_are_rejected(self):
        self.star.pop("selected_node_ids")
        with self.assertRaisesRegex(ComparisonUnavailable, "selection"):
            captured_scope(self.star, "selected_subset")
        self.star["node_count"] = 100
        with self.assertRaisesRegex(ComparisonUnavailable, "node_count"):
            captured_scope(self.star, "whole_graph")


class AutomaticComparisonTests(ComparisonTestCase):
    def sessions(self):
        a = workflow_session("session-a", "GD-A", "University A", "2026-07-01T10:00:00")
        b = workflow_session("session-b", "GD-B", "University B", "2026-07-02T10:00:00")
        for session, snapshot, folder in ((a, self.star, "a"), (b, self.ring, "b")):
            session["workspace_snapshot"] = snapshot
            session["session_dir"] = str(self.root / folder)
            Path(session["session_dir"]).mkdir(exist_ok=True)
            Path(session["session_dir"], "session.json").write_text(json.dumps(session))
        return a, b, _history_record(a)

    def test_chinese_and_short_names_route_to_comparison(self):
        result = resolve_gephi_case_request("帮我比较 Uni A 和 Uni B 的共同特征")
        self.assertEqual(result["action"], "compare")
        self.assertEqual(result["reference_key"], "harvard")

    def test_relative_and_saved_comparisons_compute_both_captured_networks(self):
        for request in (
            "Can you compare this data with Harvard's data and tell me something interesting you find out.",
            "Compare the two data network we just explored.",
            "How is this network similar to Harvard's?",
        ):
            with self.subTest(request=request):
                _, b, reference = self.sessions()
                selection = build_cross_session_gephi_grounding_selection(
                    b, request, [reference], auto_compute=True, use_llm=False)
                self.assertTrue(selection["cross_session"])
                self.assertEqual(selection["transfer_plan"]["reference_session_id"], "session-a")
                self.assertEqual(selection["automatic_comparison"]["status"], "ready")
                self.assertEqual(selection["graph_metrics"]["reference"]["degree_centralization"], 1)
                self.assertEqual(selection["graph_metrics"]["current"]["degree_centralization"], 0)

    def test_auto_fills_both_sides_and_generates_complete_artifacts(self):
        _, b, reference = self.sessions()
        selection = build_cross_session_gephi_grounding_selection(
            b, "Compare University A and University B", [reference], auto_compute=True)
        self.assertEqual(selection["automatic_comparison"]["status"], "ready")
        self.assertEqual(selection["graph_metrics"]["reference"]["degree_centralization"], 1)
        self.assertEqual(selection["graph_metrics"]["current"]["degree_centralization"], 0)
        self.assertNotIn("inspect_topology", selection["evidence_sufficiency"]["missing_requirements"])
        recalculated = [o for o in selection["observations"] if o.get("source_observation_id") == "advanced-graph-metrics"]
        self.assertTrue(all("Recalculated" in o["observed_fact"] for o in recalculated))
        packet = build_gephi_conversation_evidence(b, selection)
        self.assertIn("automatic_calculation", packet["case_payload"]["cross_session_evidence"])
        artifacts = write_scoped_gephi_analysis(b, selection)["artifacts"]
        self.assertTrue(all(Path(path).is_file() for path in artifacts.values()))
        provenance = json.loads(Path(artifacts["provenance"]).read_text())
        self.assertTrue(provenance["automatic_comparison"]["results"]["reference"]["fingerprint"])
        with Path(artifacts["metrics_csv"]).open() as handle:
            metrics = {r["metric"] for r in csv.DictReader(handle)}
        self.assertIn("max_betweenness", metrics)
        self.assertIn("modularity", metrics)
        self.assertIn("Automatic paired calculations", Path(artifacts["report"]).read_text())

    def test_filter_mismatch_is_blocked_before_any_calculation(self):
        _, b, reference = self.sessions()
        b["workspace_snapshot"]["active_filter"] = {"filtering": True, "query": {"min_degree": 2}}
        with patch("network.gephi_observer.paired_calculations") as calculate:
            with self.assertRaisesRegex(ComparisonUnavailable, "different active filters"):
                complete_gephi_comparison(b, {"request": "Compare A and B"}, reference)
        calculate.assert_not_called()

    def test_filter_threshold_counts_are_not_dropped_as_metadata(self):
        a, b, reference = self.sessions()
        a["workspace_snapshot"]["active_filter"] = {"filtering": True, "query": {"min_count": 2}}
        Path(reference["session_path"]).write_text(json.dumps(a))
        b["workspace_snapshot"]["active_filter"] = {"filtering": True, "query": {"min_count": 3}}
        with self.assertRaisesRegex(ComparisonUnavailable, "different active filters"):
            complete_gephi_comparison(b, {"request": "Compare A and B"}, reference)

    def test_explicit_whole_graph_allows_different_display_filters(self):
        _, b, reference = self.sessions()
        b["workspace_snapshot"]["active_filter"] = {"filtering": True, "query": {"min_degree": 2}}
        selection = {"request": "Compare the whole graphs", "node_type_filter": {"scope": "mixed"}}
        complete_gephi_comparison(b, selection, reference)
        self.assertEqual(selection["automatic_comparison"]["scope"], "whole_graph")

    def test_missing_historical_snapshot_does_not_use_current_file(self):
        _, b, reference = self.sessions()
        Path(reference["session_path"]).unlink()
        with self.assertRaisesRegex(ComparisonUnavailable, "saved graph snapshot"):
            complete_gephi_comparison(b, {"request": "Compare A and B"}, reference)

    def test_selected_comparison_requires_both_selections_and_matches_scope(self):
        _, b, reference = self.sessions()
        selection = {"request": "Compare the selected subgraphs"}
        complete_gephi_comparison(b, selection, reference)
        self.assertEqual(selection["automatic_comparison"]["scope"], "selected_subset")
        self.assertEqual(selection["graph_metrics"]["reference"]["node_count"], 2)
        self.assertEqual(selection["graph_metrics"]["current"]["node_count"], 2)
        b["workspace_snapshot"]["selected_node_ids"] = []
        with self.assertRaisesRegex(ComparisonUnavailable, "selection"):
            complete_gephi_comparison(b, {"request": "Compare the selected subgraphs"}, reference)

    def test_directedness_mismatch_blocks_comparison(self):
        _, b, reference = self.sessions()
        for edge in b["workspace_snapshot"]["edges"].values():
            edge["directed"] = True
        with self.assertRaisesRegex(ComparisonUnavailable, "not directly comparable"):
            complete_gephi_comparison(b, {"request": "Compare A and B"}, reference)

    def test_missing_reference_does_not_fall_back_to_single_graph(self):
        _, b, _ = self.sessions()
        with self.assertRaisesRegex(ComparisonUnavailable, "reference session"):
            build_cross_session_gephi_grounding_selection(
                b, "Compare University A and University B", [], auto_compute=True)

    def test_short_name_selects_named_reference_among_multiple_datasets(self):
        _, b, reference = self.sessions()
        unrelated = copy.deepcopy(reference)
        unrelated.update(session_id="session-c", created_at="2026-09-06T10:00:00")
        unrelated["dataset"].update(dataset_id="GD-C", label="University C", path="/tmp/uni-c.gexf")
        resolved = resolve_reference_gephi_session(
            [reference, unrelated], b, "帮我比较 Uni A 和 Uni B 的共同特征",
            requested_context_types={"insight"},
        )
        self.assertEqual(resolved["session_id"], reference["session_id"])

    def test_graph_only_history_is_eligible_for_backfill(self):
        _, b, reference = self.sessions()
        reference["history_context"] = {}
        reference["dataset"]["profile"]["has_graph"] = True
        selection = build_cross_session_gephi_grounding_selection(
            b, "Compare University A and University B", [reference], auto_compute=True)
        self.assertEqual(selection["automatic_comparison"]["status"], "ready")

    def test_unrelated_active_dataset_is_not_substituted_for_named_target(self):
        _, b, reference = self.sessions()
        b["dataset"].update(label="University C", path="/tmp/uni-c.gexf")
        b["target"] = "/tmp/uni-c.gexf"
        with self.assertRaisesRegex(ComparisonUnavailable, "named universities"):
            complete_gephi_comparison(b, {"request": "Compare Uni A and Uni B"}, reference)

    def test_cli_nl_comparison_exports_without_explicit_report_request(self):
        _, b, reference = self.sessions()
        with (
            patch("cli.reconcile_active_gephi_session", return_value={"session": b}),
            patch("cli.read_active_gephi_session", return_value=None),
            patch("cli.read_gephi_history_sessions", return_value=[reference]),
            patch("cli.route_external_app_need", return_value={"route": "gephi", "need": "required"}),
            patch("cli.handle_semantic_external_app_route") as open_app,
            patch("cli.persist_gephi_session_state"),
            patch("cli.answer_gephi_question_with_claude", return_value=(None, "offline")),
            patch("cli.append_terminal_figure", return_value={"status": "sent"}) as preview,
            patch("cli.log_event"), patch("cli.render_grounded_gephi_answer"),
            patch("network.gephi_observer.analyze_gephi_followup_with_claude", return_value=(None, "offline")),
            patch("network.gephi_observer.verify_semantic_relations_with_claude", return_value=(None, "offline")),
            redirect_stdout(io.StringIO()) as output,
        ):
            cli.command_gephi_analyze({}, ["Compare the common features of Uni A and Uni B."])
        self.assertIn("Comparison artifacts", output.getvalue())
        self.assertNotIn("- Chart:", output.getvalue())
        preview.assert_called_once()
        self.assertTrue(Path(preview.call_args.args[0]).is_file())
        open_app.assert_not_called()
        self.assertTrue(list(Path(b["session_dir"]).glob("*comparison-chart.svg")))
        self.assertTrue(list(Path(b["session_dir"]).glob("*degree-distributions.csv")))


if __name__ == "__main__":
    unittest.main()
