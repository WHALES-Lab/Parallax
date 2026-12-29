from __future__ import annotations

import io
import json
import unittest
from unittest.mock import patch

import cli


def fresh_state() -> dict:
    return json.loads(json.dumps(cli.DEFAULT_STATE))


def review_with_papers(count: int = 3) -> dict:
    return {
        "prompt": "interaction history and workflow provenance",
        "topic": "interaction history and workflow provenance",
        "current_step": "close_reading",
        "search_sessions": [{"id": "S001"}],
        "papers": [
            {
                "id": f"P{index + 1:03d}",
                "title": f"Paper {index + 1}",
                "status": "unread",
                "reading_status": "unread",
                "notes": [],
                "annotations": [],
            }
            for index in range(count)
        ],
    }


class SmartHelpTests(unittest.TestCase):
    def test_full_help_uses_llm_writer_name(self) -> None:
        output = io.StringIO()
        with (
            patch.object(cli, "RICH_AVAILABLE", False),
            patch("sys.stdout", output),
        ):
            cli.command_help(fresh_state(), ["all"])

        rendered = output.getvalue()
        self.assertIn("--writer auto|llm|deterministic", rendered)
        self.assertNotIn("--writer auto|claude|deterministic", rendered)

    def smart_help(
        self,
        state: dict,
        review: dict | None,
        gephi: dict | None = None,
        active_gephi: dict | None = None,
    ):
        with (
            patch("cli.read_review_state", return_value=review),
            patch("cli.read_gephi_session", return_value=gephi),
            patch("cli.read_active_gephi_session", return_value=active_gephi),
        ):
            return cli.smart_help_rows(state)

    def assert_single_next(self, rows: list[cli.HelpRow], command: str) -> None:
        next_rows = [row for row in rows if row[0] == "Next"]
        self.assertEqual(len(next_rows), 1)
        self.assertEqual(next_rows[0][1], command)

    def test_literature_search_recommends_specific_query_and_alternatives(self) -> None:
        state = fresh_state()
        state["events"].append({"type": "literature-review", "message": "Review initialized"})
        review = review_with_papers(0)
        review["search_sessions"] = []

        profile, facts, rows = self.smart_help(state, review)

        self.assertEqual(profile, "Literature-review")
        self.assert_single_next(rows, "/literature-search 1")
        self.assertIn("/literature-queries", [row[1] for row in rows if row[0] == "Alternative"])
        self.assertEqual(set(dict(facts)), {"Current Task", "Why next"})
        self.assertEqual(dict(facts)["Why next"], "No search session has been captured yet.")

    def test_literature_reading_recommends_executable_zotero_command(self) -> None:
        state = fresh_state()
        state["events"].append({"type": "literature-search", "message": "Captured three candidate papers"})
        review = review_with_papers()
        state["route_decisions"].append(
            {
                "review_id": review["review_id"] if review.get("review_id") else "R-current",
                "task_frame": {
                    "domain": "literature_review",
                    "request": "write related work only about workflow provenance",
                }
            }
        )
        review["review_id"] = state["route_decisions"][0]["review_id"]

        _, facts, rows = self.smart_help(state, review)

        self.assert_single_next(rows, "/literature-observe-zotero-live")
        self.assertEqual(dict(facts)["Current Task"], "Related work on workflow provenance")
        self.assertEqual(set(dict(facts)), {"Current Task", "Why next"})
        self.assertEqual(dict(facts)["Why next"], "P001, P002, P003 still need reading evidence.")
        self.assertIn("/literature-observe-pdf", [row[1] for row in rows])

    def test_new_review_ignores_route_decisions_from_previous_review(self) -> None:
        state = fresh_state()
        state["events"].append({"type": "literature-review", "message": "Started a new review"})
        state["route_decisions"].append(
            {
                "review_id": "R-previous",
                "task_frame": {
                    "domain": "literature_review",
                    "request": (
                        "write related work about interaction history, "
                        "include P001 and P002, exclude P003"
                    ),
                },
            }
        )
        review = review_with_papers()
        review["review_id"] = "R-current"
        review["prompt"] = (
            "interaction history and workflow provenance in human-AI communication, "
            "exclude programming-only agents"
        )

        _, facts, _ = self.smart_help(state, review)

        current_task = dict(facts)["Current Task"]
        self.assertTrue(
            current_task.startswith(
                "interaction history and workflow provenance in human-AI communication"
            )
        )
        self.assertNotIn("include P001", current_task)

    def test_literature_synthesis_uses_task_conditioned_primary_command(self) -> None:
        state = fresh_state()
        state["events"].append({"type": "literature-context", "message": "Reading evidence confirmed"})
        review = review_with_papers(8)
        recommendation = {
            "step": "synthesis",
            "reason": "The collection has enough judged papers to draft a synthesis.",
        }

        with (
            patch("cli.read_review_state", return_value=review),
            patch("cli.read_gephi_session", return_value=None),
            patch("cli.recommend_next_step", return_value=recommendation),
        ):
            _, facts, rows = cli.smart_help_rows(state)

        self.assert_single_next(rows, "/literature-synthesis <request>")
        self.assertEqual(set(dict(facts)), {"Current Task", "Why next"})
        self.assertEqual(
            dict(facts)["Why next"],
            "The judged evidence is ready for final synthesis.",
        )
        self.assertIn("/literature-followup <request>", [row[1] for row in rows if row[0] == "Alternative"])

    def test_gephi_session_recommends_grounded_analysis_before_reopening(self) -> None:
        state = fresh_state()
        state["events"].append({"type": "gephi-context", "message": "Captured bridge-node selection"})
        state["route_decisions"].append(
            {
                "task_frame": {
                    "domain": "gephi",
                    "request": "compare bridge nodes between two communities",
                }
            }
        )
        session = {
            "mode": "gephi-bridge",
            "semantic_observations": [{"observation_type": "selection"}],
        }

        profile, facts, rows = self.smart_help(state, None, session)

        self.assertEqual(profile, "Gephi / Graph Work")
        self.assert_single_next(rows, "/gephi-analyze <request>")
        self.assertEqual(
            dict(facts)["Current Task"],
            "compare bridge nodes between two communities",
        )
        self.assertEqual(set(dict(facts)), {"Current Task", "Why next"})
        self.assertIn("/observe-gephi <graph-file>", [row[1] for row in rows if row[0] == "Alternative"])

    def test_active_gephi_help_prioritizes_natural_dialogue_and_hides_debug_rows(self) -> None:
        state = fresh_state()
        active = {"session_id": "gephi-live", "target": "/tmp/harvard.gexf"}
        session = {
            "dataset": {"label": "Harvard overview"},
            "semantic_observations": [{"observation_type": "selection"}],
        }

        profile, facts, rows = self.smart_help(
            state,
            None,
            session,
            active_gephi=active,
        )

        self.assertEqual(profile, "Gephi / Graph Work")
        self.assert_single_next(rows, "Ask naturally about the current graph")
        self.assertEqual(set(dict(facts)), {"Current Task", "Why next"})
        commands = [row[1] for row in rows]
        self.assertIn("/gephi-layout <request>", commands)
        self.assertIn("/gephi-appearance <request>", commands)
        self.assertNotIn("/decision <text>", commands)
        self.assertNotIn("/status", commands)
        self.assertNotIn("/export", commands)

    def test_artifact_lifecycle_recommends_only_the_unblocked_next_stage(self) -> None:
        state = fresh_state()
        state["intent"] = "construct"
        state["artifacts"] = [{"path": "/tmp/input.md", "name": "input.md"}]

        _, _, rows = self.smart_help(state, None)
        self.assert_single_next(rows, "/summarize")

        state["artifacts"][0]["summary"] = "Requirements."
        state["checkpoints"] = [{"id": 1, "title": "Plan", "status": "approved"}]
        _, _, rows = self.smart_help(state, None)
        self.assert_single_next(rows, "/generate-draft")

    def test_pending_checkpoint_is_recommended_without_a_duplicate_decision(self) -> None:
        state = fresh_state()
        state["checkpoints"] = [{"id": 1, "title": "Review proposed scope", "status": "pending"}]

        profile, _, rows = self.smart_help(state, None)

        self.assertEqual(profile, "Decision Review")
        self.assert_single_next(rows, "/review approve")


if __name__ == "__main__":
    unittest.main()
