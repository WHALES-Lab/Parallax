import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from network.gephi_observer import canonicalize_gephi_events
from core.interaction_events import INTERACTION_SCHEMA_VERSION, canonical_interaction_event
from literature.literature_review import append_review_interaction_events
from literature.web_observer import record_event


class CanonicalInteractionEventTests(unittest.TestCase):
    def test_legacy_event_receives_shared_envelope_without_losing_payload(self) -> None:
        event = canonical_interaction_event(
            {
                "type": "selection_changed",
                "time": "2026-08-21T10:00:00",
                "node_ids": ["n1", "n2"],
                "selection_mode": "rectangle",
            },
            source="gephi-bridge",
            case_id="gephi:G1",
            session_id="G1",
            artifact_type="graph",
            artifact_id="network.gexf",
        )

        self.assertEqual(event["schema_version"], INTERACTION_SCHEMA_VERSION)
        self.assertEqual(event["record_kind"], "interaction")
        self.assertEqual(event["case_id"], "gephi:G1")
        self.assertEqual(event["app"], "gephi")
        self.assertEqual(event["actor"], "human")
        self.assertEqual(event["artifact_type"], "graph")
        self.assertEqual(event["payload"]["node_ids"], ["n1", "n2"])
        self.assertEqual(event["node_ids"], ["n1", "n2"])

    def test_state_transition_promotes_legacy_before_and_after(self) -> None:
        event = canonical_interaction_event(
            {
                "type": "paper_updated",
                "before": {"title": "Old"},
                "after": {"title": "New"},
            },
            source="zotero-monitor",
            case_id="literature:R1",
        )

        self.assertEqual(event["record_kind"], "artifact_state")
        self.assertEqual(event["actor"], "system")
        self.assertEqual(event["before_state"], {"title": "Old"})
        self.assertEqual(event["after_state"], {"title": "New"})
        self.assertEqual(event["payload"]["before"], {"title": "Old"})

    def test_explicit_payload_is_merged_with_source_specific_fields(self) -> None:
        event = canonical_interaction_event(
            {"type": "observed", "node_ids": ["n1"], "payload": {"confidence": 0.98}},
            source="gephi-bridge",
        )

        self.assertEqual(event["payload"]["node_ids"], ["n1"])
        self.assertEqual(event["payload"]["confidence"], 0.98)

    def test_command_acknowledgment_is_an_agent_action(self) -> None:
        event = canonical_interaction_event(
            {"type": "command_completed", "command_id": "GCMD-1"},
            source="gephi-bridge",
        )

        self.assertEqual(event["actor"], "agent")
        self.assertEqual(event["record_kind"], "agent_action")

    def test_invalid_legacy_schema_version_falls_back_without_dropping_event(self) -> None:
        event = canonical_interaction_event(
            {"schema_version": "legacy", "type": "paper_opened"},
            source="pdf",
        )

        self.assertEqual(event["schema_version"], INTERACTION_SCHEMA_VERSION)
        self.assertEqual(event["action"], "paper_opened")

    def test_literature_adapter_assigns_case_and_paper_artifact(self) -> None:
        review = {"review_id": "R1", "papers": [], "interaction_episodes": []}
        with tempfile.TemporaryDirectory() as temporary:
            event_path = Path(temporary) / "events.jsonl"
            with (
                patch("literature.literature_review.LIT_REVIEW_INTERACTION_EVENTS", event_path),
                patch("literature.literature_review.rebuild_interaction_episodes", return_value=[]),
            ):
                append_review_interaction_events(
                    review,
                    [{"type": "annotation_added", "paper_id": "P001", "annotation": {"text": "x"}}],
                    source="zotero_pdf",
                    session_id="LE-1",
                )
                line = event_path.read_text(encoding="utf-8").strip()

        event = json.loads(line)
        self.assertEqual(event["case_id"], "literature:R1")
        self.assertEqual(event["review_id"], "R1")
        self.assertEqual(event["app"], "zotero")
        self.assertEqual(event["artifact_type"], "paper")
        self.assertEqual(event["artifact_id"], "P001")

    def test_gephi_adapter_keeps_case_local_to_its_session(self) -> None:
        events = canonicalize_gephi_events(
            [{"type": "selection_changed", "node_ids": ["n1"]}],
            [{"type": "file_changed", "path": "/tmp/network.gexf"}],
            "G1",
            Path("/tmp/network.gexf"),
        )

        self.assertEqual({event["case_id"] for event in events}, {"gephi:G1"})
        self.assertEqual(events[0]["artifact_type"], "graph")
        self.assertEqual(events[1]["record_kind"], "artifact_state")
        self.assertEqual(events[1]["actor"], "system")

    def test_browser_snapshot_is_system_observed_artifact_state(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "browser.jsonl"
            record_event(
                output,
                {
                    "type": "snapshot",
                    "url": "https://example.org/search",
                    "visibleText": "Search results",
                },
            )
            event = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(event["app"], "browser")
        self.assertEqual(event["actor"], "system")
        self.assertEqual(event["record_kind"], "artifact_state")
        self.assertEqual(event["artifact_id"], "https://example.org/search")


if __name__ == "__main__":
    unittest.main()
