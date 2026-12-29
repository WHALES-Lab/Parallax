import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cli
from network import gephi_observer as observer
from network.gephi_cases import resolve_gephi_case_request
from tests.test_gephi_grounding import workflow_session


REQUEST = "Can you help me to apply the same layout changes I have done in Harvard's data to Stanford's data?"


def manual_session():
    session = workflow_session("manual-A", "GD-A", "University A", "2026-09-06T18:14:19")
    session["workspace_snapshot"] = {
        "active_layout": "ForceAtlas 2", "layout_configuration": {"scaling": 2.0},
        "nodes": [], "edges": [],
    }
    session["history_context"]["configuration_context"]["layout"] = {
        "algorithm": "ForceAtlas 2", "properties": {"scaling": 2.0}, "execution": {},
    }
    session["bridge_events"] = {"events": [
        {"type": "layout_selected", "layout": "ForceAtlas 2"},
        {"type": "layout_run", "time": "2026-09-06T18:14:30", "layout": "ForceAtlas 2", "running": True},
        {"type": "layout_position_changed", "layout": "ForceAtlas 2", "changed_nodes": 4397},
        {"type": "layout_run", "layout": "ForceAtlas 2", "running": False},
    ]}
    return session


class GephiLayoutTransferTests(unittest.TestCase):
    def test_source_in_note_cannot_change_target_confirmation(self):
        request = resolve_gephi_case_request(REQUEST)
        self.assertEqual(request["target_key"], "stanford")
        self.assertEqual(request["reference_key"], "harvard")
        target = Path(request["target_path"])
        wrong_display = {"target_label": "University A", "variant": "paper", "target_path": "/tmp/harvard.gexf"}
        self.assertEqual(cli.gephi_dataset_display(target, wrong_display), "Stanford overview")
        with (
            patch("cli.read_active_gephi_session", return_value=None),
            patch("cli.prepare_gephi_followup_plan", return_value=None),
            patch("cli.read_gephi_history_sessions", return_value=[]),
            patch("cli.confirm_action", return_value=False) as confirm,
            patch("cli.start_gephi_observation") as start,
        ):
            cli.command_observe_gephi({}, [str(target), REQUEST])
        self.assertIn("Stanford overview", confirm.call_args.args[0])
        start.assert_not_called()

    def test_observed_ui_run_becomes_bounded_executable_transfer(self):
        session = manual_session()
        context = observer.build_gephi_history_context(session)
        layout = context["configuration_context"]["layout"]
        execution = layout["execution"]
        self.assertEqual(execution["source"], "observed_layout_run")
        self.assertEqual(execution["movement_samples"], 1)
        self.assertIn("not captured", execution["replay_policy"])
        plan = {"reference_session_id": "manual-A", "actions": [
            {"action": "reuse_layout_configuration", "status": "planned", "payload": layout},
        ]}
        commands = observer.build_gephi_execution_package(plan)["commands"]
        self.assertEqual([command["type"] for command in commands], ["apply_configuration", "run_layout"])
        self.assertFalse(commands[0]["payload"]["execute_layout"])
        self.assertEqual(commands[1]["payload"]["layout"]["properties"], {"scaling": 2.0})
        self.assertEqual(commands[1]["payload"]["iterations"], 200)
        self.assertLessEqual(commands[1]["payload"]["layout_timeout_seconds"], 120)

    def test_legacy_index_recovers_manual_run_without_rewriting_evidence(self):
        session = manual_session()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            session_path = root / "session.json"
            session_path.write_text(json.dumps(session))
            original = session_path.read_bytes()
            record = {**session, "session_path": str(session_path)}
            record.pop("bridge_events")
            history = root / "history.json"
            history.write_text(json.dumps({"sessions": [record]}))
            with patch.object(observer, "GEPHI_SESSION", root / "missing.json"):
                records = observer.read_gephi_history_sessions(history)
            self.assertEqual(records[0]["history_context"]["configuration_context"]["layout"]["execution"]["source"], "observed_layout_run")
            self.assertEqual(session_path.read_bytes(), original)
            self.assertEqual(json.loads(history.read_text())["sessions"][0]["history_context"]["configuration_context"]["layout"]["execution"], {})

    def test_selection_drag_or_different_algorithm_is_not_execution_evidence(self):
        events = manual_session()["bridge_events"]["events"]
        for scenario in (
            events[:1], events[2:], events[:2],
            [events[0], events[1], events[3], events[2]],
            [{**event, "layout": "Yifan Hu"} for event in events],
        ):
            with self.subTest(events=scenario):
                self.assertEqual(observer._observed_gephi_layout_execution({"bridge_events": {"events": scenario}}, "ForceAtlas 2"), {})

    def test_latest_manual_run_competes_with_older_cli_setup(self):
        older = workflow_session("older-A", "GD-A", "University A", "2026-09-06T17:30:00")
        older["history_context"]["configuration_context"]["layout"]["execution"] = {"iterations": 20}
        recent = observer._history_record(manual_session())
        target = workflow_session("B", "GD-B", "University B", "2026-09-06T18:19:00")
        selected = observer.resolve_reference_gephi_session([older, recent], target, REQUEST, requested_context_types={"configuration"})
        self.assertEqual(selected["session_id"], "manual-A")

    def test_settings_match_does_not_verify_missing_or_unchanged_positions(self):
        before = {"nodes": [{"id": "a", "x": 0, "y": 0}, {"id": "b", "x": 1, "y": 1}]}
        after = {**copy.deepcopy(before), "active_layout": "ForceAtlas 2", "layout_configuration": {}}
        command = {"type": "run_layout", "payload": {"layout": {"algorithm": "ForceAtlas 2"}}}
        event = {"type": "command_completed", "result": {}}
        for baseline in (before, {}):
            result = observer._gephi_transfer_command_verification(command, event, baseline, after)
            self.assertEqual(result["status"], "verification_failed")
        after["nodes"][0]["x"] = 10
        result = observer._gephi_transfer_command_verification(command, event, before, after)
        self.assertEqual(result["status"], "verified")
        self.assertIn("1/2 node positions changed", result["detail"])
        step = observer._gephi_transfer_component({"operation": "run_layout", "status": "verified", "verification": result})
        self.assertEqual(step["detail"], result["detail"])

    def test_preview_separates_target_and_layout_execution(self):
        layout = observer._history_record(manual_session())["history_context"]["configuration_context"]["layout"]
        plan = {"reference_dataset": {"label": "University A"}, "current_dataset": {"label": "University B"},
                "actions": [{"action": "reuse_layout_configuration", "status": "planned", "payload": layout}]}
        with patch("cli.render_compact_panel") as render:
            cli.render_gephi_transfer_preview(plan)
        rows = dict(render.call_args.args[1])
        self.assertEqual(rows["Target"], "Stanford")
        self.assertIn("200 iterations", rows["Layout run"])
        self.assertIn("verify node movement", rows["Layout run"])


if __name__ == "__main__":
    unittest.main()
