from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from core.session_logs import (
    append_chat_turn,
    sync_gephi_session_log,
    sync_literature_session_log,
)
from cli import idle_assistant_output, record_case_chat_turn


class SessionLogTests(unittest.TestCase):
    def test_literature_log_captures_chat_artifact_readback_and_finalization(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "related-work.md"
            output.write_text("# Related Work\n", encoding="utf-8")
            review = {
                "review_id": "R-test",
                "created_at": "2026-08-13T10:00:00",
                "topic": "interaction history",
                "prompt": "review interaction history",
                "session_status": "active",
                "papers": [
                    {
                        "id": "P001",
                        "title": "Interaction History",
                        "status": "cite",
                        "reading_status": "read",
                        "annotations": [{"annotation_id": "AN-1", "text": "Evidence"}],
                    }
                ],
                "semantic_observations": [{"observation_id": "O-1"}],
                "interaction_episodes": [{"episode_id": "IE-1"}],
                "common_ground_state": {"common_ground_id": "CG-0001"},
                "common_ground_versions": [{"common_ground_id": "CG-0001"}],
                "evidence_packages": [{"package_id": "EP-0001"}],
                "grounding_selections": [
                    {"id": "G-1", "artifact_path": str(output)}
                ],
            }
            session_dir = sync_literature_session_log(
                review,
                sessions_root=root / "sessions",
            )
            self.assertTrue(
                append_chat_turn(
                    session_dir,
                    user_text="write related work",
                    assistant_text="Wrote the artifact.",
                    started_at="2026-08-13T10:01:00",
                )
            )

            readback = json.loads(
                (session_dir / "readback-context.json").read_text(encoding="utf-8")
            )
            artifacts = json.loads(
                (session_dir / "artifacts.json").read_text(encoding="utf-8")
            )
            chat = [
                json.loads(line)
                for line in (session_dir / "chat-history.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(readback["semantic_observations"][0]["observation_id"], "O-1")
            self.assertEqual(readback["common_ground_state"]["common_ground_id"], "CG-0001")
            self.assertEqual(readback["evidence_packages"][0]["package_id"], "EP-0001")
            self.assertEqual(chat[0]["user"]["content"], "write related work")
            self.assertEqual(len(artifacts["artifacts"]), 1)
            self.assertTrue(artifacts["artifacts"][0]["snapshot_path"])

            review.update(
                {
                    "session_status": "finalized",
                    "finalized_at": "2026-08-13T10:05:00",
                    "finalization_reason": "new_review_started",
                }
            )
            sync_literature_session_log(review, sessions_root=root / "sessions")
            manifest = json.loads(
                (session_dir / "session-log.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["status"], "finalized")
            self.assertFalse(
                append_chat_turn(
                    session_dir,
                    user_text="late message",
                    assistant_text="late response",
                    started_at="2026-08-13T10:06:00",
                )
            )
            self.assertTrue(
                append_chat_turn(
                    session_dir,
                    user_text="",
                    assistant_text="Session finalized.",
                    started_at="2026-08-13T10:05:00",
                    allow_finalized=True,
                )
            )

    def test_gephi_log_uses_existing_session_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            session_dir = Path(directory) / "gephi-session"
            session = {
                "session_id": "gephi-test",
                "session_dir": str(session_dir),
                "created_at": "2026-08-13T11:00:00",
                "capture_status": "live",
                "target": "/tmp/network.gexf",
                "semantic_observations": [{"observation_id": "GO-1"}],
                "interaction_episodes": [{"episode_id": "GE-1"}],
                "history_context": {"configuration_context": {"layout": "ForceAtlas2"}},
            }
            sync_gephi_session_log(session)
            readback = json.loads(
                (session_dir / "readback-context.json").read_text(encoding="utf-8")
            )
            self.assertEqual(readback["semantic_observations"][0]["observation_id"], "GO-1")

            session.update(
                {
                    "capture_status": "finalized",
                    "finalized": True,
                    "completion_reason": "app_closed",
                }
            )
            sync_gephi_session_log(session)
            manifest = json.loads(
                (session_dir / "session-log.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["status"], "finalized")
            self.assertEqual(manifest["finalization_reason"], "app_closed")

    def test_idle_output_drops_prompt_redraw_but_keeps_lifecycle_message(self) -> None:
        value = (
            "\x1b[96;1mcollab> \x1b[0m\r\x1b[2K"
            "Zotero reading episode LE-1 finalized automatically.\n"
            "\x1b[96;1mcollab> \x1b[0m"
        )
        self.assertEqual(
            idle_assistant_output(value),
            "Zotero reading episode LE-1 finalized automatically.",
        )

    def test_chat_turn_is_not_shared_between_active_cases(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            literature = root / "literature"
            gephi = root / "gephi"
            sync_literature_session_log(
                {
                    "review_id": "R-test",
                    "created_at": "2026-08-13T12:00:00",
                    "session_status": "active",
                },
                sessions_root=literature,
            )
            sync_gephi_session_log(
                {
                    "session_id": "gephi-test",
                    "session_dir": str(gephi),
                    "created_at": "2026-08-13T12:00:00",
                    "capture_status": "live",
                }
            )
            literature_dir = literature / "R-test"
            targets = {
                "literature_review:R-test": literature_dir,
                "gephi:gephi-test": gephi,
            }
            record_case_chat_turn(
                user_text="/literature-next",
                assistant_text="Open Zotero.",
                started_at="2026-08-13T12:01:00",
                before=targets,
                after=targets,
                case_hint="literature_review",
            )

            self.assertTrue(
                (literature_dir / "chat-history.jsonl")
                .read_text(encoding="utf-8")
                .strip()
            )
            self.assertFalse(
                (gephi / "chat-history.jsonl").read_text(encoding="utf-8").strip()
            )


if __name__ == "__main__":
    unittest.main()
