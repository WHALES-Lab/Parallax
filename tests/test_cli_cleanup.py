import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cli


class RemovedLocalAppStateTests(unittest.TestCase):
    def test_load_state_drops_removed_local_app_contexts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            state_file = Path(temp_dir) / "state.json"
            state_file.write_text(
                json.dumps(
                    {
                        "calendar_contexts": [{"id": 1}],
                        "note_contexts": [{"id": 1}],
                        "reminder_contexts": [{"id": 1}],
                        "intent": "keep this",
                    }
                ),
                encoding="utf-8",
            )

            with patch.object(cli, "STATE_FILE", state_file):
                state = cli.load_state()

        self.assertEqual(state["intent"], "keep this")
        self.assertNotIn("calendar_contexts", state)
        self.assertNotIn("note_contexts", state)
        self.assertNotIn("reminder_contexts", state)


class RemovedPrototypeFeatureTests(unittest.TestCase):
    def test_tui_and_openai_planning_entry_points_are_removed(self) -> None:
        self.assertFalse(hasattr(cli, "launch_tui"))
        self.assertFalse(hasattr(cli, "command_ai_plan"))

    def test_ai_plan_command_is_not_dispatched(self) -> None:
        state = json.loads(json.dumps(cli.DEFAULT_STATE))
        with patch("builtins.print") as print_mock:
            keep_running = cli.dispatch(state, cli.Command("ai-plan", []))

        self.assertTrue(keep_running)
        print_mock.assert_called_once_with("Unknown command: /ai-plan. Try /help.")

    def test_typoed_literature_command_suggests_documented_command(self) -> None:
        state = json.loads(json.dumps(cli.DEFAULT_STATE))
        with patch("builtins.print") as print_mock:
            keep_running = cli.dispatch(
                state,
                cli.Command("litearture-next", []),
            )

        self.assertTrue(keep_running)
        print_mock.assert_called_once_with(
            "Unknown command: /litearture-next. Did you mean /literature-next?"
        )


if __name__ == "__main__":
    unittest.main()
