import unittest

from core.common_ground import update_common_ground
from core.semantic_observations import semantic_observation


class CommonGroundTests(unittest.TestCase):
    def task_state(self) -> dict:
        return {
            "active_version_id": "TV-0001",
            "current_frame": {"scope_facets": ["interaction history"]},
            "resolved_requirements": [],
            "unresolved_requirements": ["page_annotations"],
        }

    def test_versions_only_when_materialized_content_changes(self) -> None:
        container = {}
        observation = semantic_observation(
            "O-1",
            "descriptive",
            "The user selected 12 nodes.",
            source_basis="bridge_event",
            confidence=0.98,
            entity_refs=["N-1"],
        )
        first = update_common_ground(
            container,
            case_id="gephi",
            session_id="S-1",
            task_state=self.task_state(),
            observations=[observation],
            artifact_states=[],
        )
        second = update_common_ground(
            container,
            case_id="gephi",
            session_id="S-1",
            task_state=self.task_state(),
            observations=[observation],
            artifact_states=[],
        )
        self.assertEqual(first["common_ground_id"], "CG-0001")
        self.assertEqual(second["common_ground_id"], "CG-0001")
        self.assertEqual(len(container["common_ground_versions"]), 1)

    def test_explicit_evidence_prevents_conflicting_inference_acceptance(self) -> None:
        explicit = semantic_observation(
            "O-E",
            "explicit",
            "User marked P001 as reject.",
            source_basis="user_judgment",
            confidence=1.0,
            entity_refs=["P001"],
            semantic_role="evidence_use_judgment",
        )
        inferred = semantic_observation(
            "O-I",
            "inferred",
            "P001 should be cited.",
            source_basis="algorithmic_inference",
            confidence=0.95,
            entity_refs=["P001"],
            semantic_role="evidence_use_judgment",
            derived_from=["O-D"],
        )
        state = update_common_ground(
            {},
            case_id="literature_review",
            session_id="R-1",
            task_state=self.task_state(),
            observations=[explicit, inferred],
        )
        self.assertEqual([item["item_id"] for item in state["explicit_judgments"]], ["O-E"])
        self.assertFalse(state["accepted_interpretations"])
        self.assertTrue(
            any(item.get("observation_id") == "O-I" for item in state["unresolved_questions"])
        )

    def test_only_unambiguous_high_confidence_inference_is_accepted(self) -> None:
        inferred = semantic_observation(
            "O-I",
            "inferred",
            "The selected node is a bridge between two captured groups.",
            source_basis="algorithmic_graph_interpretation",
            confidence=0.9,
            derived_from=["O-D"],
        )
        state = update_common_ground(
            {},
            case_id="gephi",
            session_id="S-1",
            task_state={},
            observations=[inferred],
        )
        self.assertEqual(state["accepted_interpretations"][0]["item_id"], "O-I")

    def test_new_artifact_state_supersedes_old_state(self) -> None:
        container = {}
        old = {
            "state_id": "A-1",
            "state_type": "paper_review_state",
            "entity_id": "P001",
            "judgment": "maybe",
            "updated_at": "2026-01-01T00:00:00",
        }
        new = {**old, "state_id": "A-2", "judgment": "cite", "updated_at": "2026-01-02T00:00:00"}
        update_common_ground(
            container,
            case_id="literature_review",
            session_id="R-1",
            task_state={},
            observations=[],
            artifact_states=[old],
        )
        second = update_common_ground(
            container,
            case_id="literature_review",
            session_id="R-1",
            task_state={},
            observations=[],
            artifact_states=[new],
        )
        third = update_common_ground(
            container,
            case_id="literature_review",
            session_id="R-1",
            task_state={},
            observations=[],
            artifact_states=[new],
        )
        self.assertEqual(second["current_artifact_states"][0]["judgment"], "cite")
        self.assertTrue(any(item.get("judgment") == "maybe" for item in second["superseded_items"]))
        self.assertEqual(third["common_ground_id"], second["common_ground_id"])

    def test_case_or_session_mismatch_is_rejected(self) -> None:
        container = {}
        update_common_ground(
            container,
            case_id="gephi",
            session_id="S-1",
            task_state={},
            observations=[],
        )
        with self.assertRaises(ValueError):
            update_common_ground(
                container,
                case_id="literature_review",
                session_id="R-1",
                task_state={},
                observations=[],
            )


if __name__ == "__main__":
    unittest.main()
