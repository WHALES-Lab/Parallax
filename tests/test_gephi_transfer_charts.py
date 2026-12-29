import copy
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import cli
from network.gephi_cases import is_gephi_network_comparison
from network.gephi_chart_style import captured_palette, wrap_label
from network.gephi_comparison_chart import render_comparison_svg
from network.gephi_observer import resolve_reference_gephi_session, build_gephi_execution_package, classify_gephi_followup_intent
from network.gephi_selection_output import build_selection_output, render_region_svg
from tests.test_gephi_grounding import workflow_session


class TransferChartTests(unittest.TestCase):
    def test_reuse_wording_keeps_appearance_and_commonality_requests_compare(self):
        for request in (
            "Apply the same setup from University A to University B",
            "Can you do the same analyze for me to Stanford's data?",
            "Apply the same layout, filters and appearance from University A to University B",
            "Copy the same colour palette from University A to University B",
        ):
            with self.subTest(request=request):
                intent = classify_gephi_followup_intent(request, use_llm=False)
                self.assertTrue(intent["requires_reference_session"])
                self.assertIn("appearance", intent["configuration_components"])
        intent = classify_gephi_followup_intent("What do these two university networks have in common?", use_llm=False)
        self.assertIn("insight", intent["requested_context_types"])

    def test_active_gephi_comparisons_bypass_stale_literature_synthesis(self):
        prompts = [
            "Can you compare this data with Harvard's data and tell me something interesting you find out.",
            "Compare this with Harvard",
            "How does it differ from Harvard's data?",
            "How is this network similar to Harvard's?",
            "Compare them",
            "Compare the common features of Uni A and Uni B.",
            "can you compare this two university's data set and tell me something they shared in common?",
            "Compare university B with A",
            "What do these two university networks have in common?",
            "Compare Harvard and Stanford",
        ]
        for prompt in prompts:
            with (
                self.subTest(prompt=prompt),
                patch("cli.read_active_gephi_session", return_value={"session_id": "B"}),
                patch("cli.read_review_state", return_value={"topic": "stale review"}),
                patch("cli.command_gephi_analyze") as analyze,
                patch("cli.command_literature_synthesis") as synthesis,
                patch("cli.command_observe_gephi") as observe,
                patch("cli.semantic_external_app_decision") as generic,
            ):
                cli.handle_natural_prompt({}, prompt)
            analyze.assert_called_once_with({}, [prompt])
            synthesis.assert_not_called()
            observe.assert_not_called()
            generic.assert_not_called()
        self.assertFalse(is_gephi_network_comparison("Compare the literature reviews of Harvard and Stanford", active_gephi=True))
        self.assertFalse(is_gephi_network_comparison("Compare these datasets", active_gephi=False))

    def test_saved_graph_comparisons_survive_app_close_and_stale_literature(self):
        for prompt in (
            "Compare the two data network we just explored.",
            "Compare the two networks we just explored",
            "What do our saved datasets have in common?",
            "Compare this data with Harvard's data",
            "How are the two captured graphs similar?",
        ):
            with (
                self.subTest(prompt=prompt),
                patch("cli.read_active_gephi_session", return_value=None),
                patch("cli.read_gephi_session", return_value={"session_id": "saved-B"}),
                patch("cli.read_review_state", return_value={"topic": "stale review"}),
                patch("cli.command_gephi_analyze") as analyze,
                patch("cli.command_observe_gephi") as observe,
                patch("cli.command_literature_synthesis") as synthesis,
                patch("cli.semantic_external_app_decision") as generic,
            ):
                state = {}
                cli.handle_natural_prompt(state, prompt)
            analyze.assert_called_once_with(state, [prompt])
            observe.assert_not_called()
            synthesis.assert_not_called()
            generic.assert_not_called()
            self.assertNotIn("pending_gephi_transition", state)
            self.assertIn("insight", classify_gephi_followup_intent(prompt, use_llm=False)["requested_context_types"])

    def test_graph_context_does_not_override_explicit_reading_or_opening_requests(self):
        for prompt in (
            "Compare the literature reviews of Harvard and Stanford",
            "Compare these papers", "Compare this with P015", "Compare annotations from both papers",
            "Open Harvard in Gephi", "Apply the same layout from Harvard to Stanford",
        ):
            with self.subTest(prompt=prompt):
                self.assertFalse(is_gephi_network_comparison(prompt, active_gephi=True, saved_gephi=True))
        self.assertFalse(is_gephi_network_comparison("Compare them", saved_gephi=True))
        self.assertFalse(is_gephi_network_comparison("Compare the two data network we just explored"))

    def test_latest_verified_palette_beats_older_richer_history(self):
        old = workflow_session("old", "source", "University A", "2026-09-06T12:16:00")
        recent = workflow_session("recent", "source", "University A", "2026-09-06T17:30:00")
        target = workflow_session("B", "target", "University B", "2026-09-06T17:36:00")
        colors = {"C": -168636247, "Physical Sciences": -175211074}
        for record, mapping in ((old, {"C": -16776961}), (recent, colors)):
            record["history_context"]["configuration_context"]["appearance"]["verified_live_edit"] = {
                "node": {"mode": "partition", "attribute": "semantic_group", "category_colors": mapping}}
        old["history_context"]["configuration_context"]["layout"]["execution"] = {"iterations": 200}
        chosen = resolve_reference_gephi_session([old, recent], target, "Apply the same setup from University A to University B", requested_context_types={"configuration", "exploration"})
        self.assertEqual(chosen["session_id"], "recent")
        appearance = chosen["history_context"]["configuration_context"]["appearance"]
        package = build_gephi_execution_package({"reference_session_id": "recent", "actions": [{"action": "reuse_appearance_configuration", "status": "planned", "payload": appearance}]})
        command = next(item for item in package["commands"] if item["type"] == "apply_colors")
        self.assertEqual(command["payload"]["node"]["category_colors"], colors)

    def test_region_and_comparison_use_captured_colors_with_noncolor_series_cues(self):
        graph = {"nodes": {
            "science:T1": {"color_rgba": -168636247, "attributes": {"semantic_group": "C", "node_type": "topic"}},
            "science:T2": {"color_rgba": -168636247, "attributes": {"semantic_group": "C", "node_type": "topic"}},
            "science:T3": {"color_rgba": -175211074, "attributes": {"semantic_group": "Physical Sciences", "node_type": "topic"}},
        }, "edges": {}}
        palette = captured_palette(graph)
        self.assertEqual(palette["dominant"], "#F2D0A9")
        self.assertEqual(captured_palette(graph, ["science:T3"])["dominant"], "#8E7DBE")
        region = build_selection_output(graph, list(graph["nodes"]))
        svg = render_region_svg(region)
        self.assertIn('fill="#F2D0A9"', svg)
        self.assertIn('fill="#8E7DBE"', svg)
        rows = [{"scope": "science_topic", "display": "T3", "reference_value": .1, "current_value": .2, "bounded_ratio": True}]
        svg = render_comparison_svg(rows, "A", "B", {"reference": palette, "current": palette})
        root = ET.fromstring(svg)
        bars = [item for item in root.iter() if item.get("class") == "data-bar"]
        self.assertEqual(bars[0].get("fill"), "#8E7DBE")
        self.assertEqual(bars[1].get("stroke"), "#8E7DBE")
        self.assertEqual(bars[1].get("fill"), "white")

    def test_long_labels_have_reserved_space_and_no_text_is_truncated(self):
        label = "C12N15/907: Microorganisms, enzymes, and genetic engineering " * 3
        rows = [{"scope": scope, "display": label, "reference_value": .03, "current_value": .02, "bounded_ratio": True} for scope in ("technology_area", "citation_relation")]
        root = ET.fromstring(render_comparison_svg(rows, "University A " * 15, "University B " * 15))
        height = float(root.get("height"))
        for element in root.iter():
            if element.tag.endswith("text"):
                self.assertLess(float(element.get("y")), height - 10)
        labels = [item for item in root.iter() if item.tag.endswith("text") and item.get("x") == "32"]
        self.assertEqual(sum((item.text or "").count("C12N15/907") for item in labels), 6)
        self.assertGreater(len(wrap_label(label, 376, 14)), 3)
        data_bars = [item for item in root.iter() if item.get("class") == "data-bar"]
        self.assertGreater(float(data_bars[2].get("y")) - float(data_bars[0].get("y")), 100)


if __name__ == "__main__":
    unittest.main()
