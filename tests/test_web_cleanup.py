import contextlib
import copy
import io
import unittest
from unittest.mock import patch

import cli
from literature.web_context import summarize_web_events


class RemovedGenericWebWorkflowTests(unittest.TestCase):
    def test_removed_generic_web_commands_are_unknown(self) -> None:
        commands = (
            "/observe-web https://example.org",
            "/resume-web",
            "/web-context",
            "/analyze-prompt interaction history",
        )
        for raw_command in commands:
            state = copy.deepcopy(cli.DEFAULT_STATE)
            output = io.StringIO()
            with contextlib.redirect_stdout(output), patch("cli.save_state"):
                cli.dispatch(state, cli.parse_command(raw_command))
            self.assertIn("Unknown command:", output.getvalue())

    def test_unmatched_prompts_keep_context_recording_without_web_hint(self) -> None:
        semantic_decision = {
            "explicit": False,
            "route": "internal",
            "action": "continue",
            "task_frame": {"domain": "general", "intent": "accomplish"},
        }
        for prompt in ("follow up", "help"):
            state = copy.deepcopy(cli.DEFAULT_STATE)
            output = io.StringIO()
            with (
                contextlib.redirect_stdout(output),
                patch("cli.semantic_external_app_decision", return_value=semantic_decision),
                patch("cli.read_review_state", return_value=None),
                patch("cli.resolve_gephi_case_request", return_value=None),
                patch("cli.likely_literature_followup_task", return_value=False),
                patch("cli.likely_literature_review_task", return_value=False),
                patch("cli.likely_gephi_followup_task", return_value=False),
                patch("cli.likely_gephi_task", return_value=False),
            ):
                cli.handle_natural_prompt(state, prompt)
            self.assertEqual(
                output.getvalue().strip(),
                "Recorded your prompt as collaboration context.",
            )
            self.assertNotIn("observe-web", output.getvalue())

    def test_internal_web_readback_remains_available(self) -> None:
        events = [
            {
                "type": "opened",
                "url": "https://www.google.com/search?q=interaction+history",
                "task_analysis": {
                    "task": "literature search",
                    "task_type": "search_research",
                    "goal": "Find papers about interaction history.",
                    "suggested_url": "https://www.google.com/search?q=interaction+history",
                },
            },
            {
                "type": "click",
                "url": "https://example.org/paper",
                "text": "Interaction History in Human-AI Workflows",
            },
        ]
        summary = summarize_web_events(events)

        self.assertEqual(summary["task_type"], "search_research")
        self.assertIn("visited_sources", summary)


if __name__ == "__main__":
    unittest.main()
