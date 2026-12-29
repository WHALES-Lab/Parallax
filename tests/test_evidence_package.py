import unittest

from core.evidence_package import (
    EvidencePackageBudgetError,
    build_evidence_package,
    select_supporting_episodes,
)


class EvidencePackageTests(unittest.TestCase):
    def common_ground(self) -> dict:
        return {
            "schema_version": "1.0",
            "common_ground_id": "CG-0001",
            "case_id": "literature_review",
            "session_id": "R-1",
        }

    def test_common_envelope_preserves_case_payload_and_provenance(self) -> None:
        package = build_evidence_package(
            case_id="literature_review",
            session_id="R-1",
            task_state={"active_version_id": "TV-0002"},
            request="write related work",
            selected_observations=[{"observation_id": "O-1"}],
            supporting_episodes=[{"episode_id": "IE-1"}],
            artifact_refs=["P001"],
            raw_event_refs=["EV-1"],
            evidence_relations=[{"subject_id": "O-1", "relation": "direct"}],
            explicit_judgments=[{"item_id": "J-1"}],
            excluded_evidence=[{"paper_id": "P002", "reason": "rejected"}],
            sufficiency={"status": "partial"},
            provenance={"selection_id": "G-1"},
            case_payload={"papers": [{"paper_id": "P001"}]},
            common_ground=self.common_ground(),
        )
        self.assertTrue(package["package_id"].startswith("EP-"))
        self.assertEqual(package["case_id"], "literature_review")
        self.assertEqual(package["task_state_version"], "TV-0002")
        self.assertEqual(package["provenance"]["common_ground_id"], "CG-0001")
        self.assertEqual(package["case_payload"]["papers"][0]["paper_id"], "P001")
        self.assertTrue(package["budget"]["within_budget"])

    def test_supporting_episode_selection_uses_episode_and_event_links(self) -> None:
        episodes = [
            {"episode_id": "IE-1", "event_ids": ["EV-1"]},
            {"episode_id": "IE-2", "event_ids": ["EV-2"]},
        ]
        observations = [{"observation_id": "O-1", "episode_ids": ["IE-2"]}]
        selected = select_supporting_episodes(episodes, observations, ["EV-1"])
        self.assertEqual({item["episode_id"] for item in selected}, {"IE-1", "IE-2"})

    def test_cross_case_observation_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_evidence_package(
                case_id="literature_review",
                session_id="R-1",
                task_state={},
                request="test",
                selected_observations=[{"observation_id": "O-1", "case_id": "gephi"}],
                supporting_episodes=[],
                artifact_refs=[],
                raw_event_refs=[],
                evidence_relations=[],
                explicit_judgments=[],
                excluded_evidence=[],
                sufficiency={},
                provenance={},
                case_payload={},
                common_ground=self.common_ground(),
            )

    def test_budget_failure_is_explicit_not_silent(self) -> None:
        with self.assertRaises(EvidencePackageBudgetError):
            build_evidence_package(
                case_id="literature_review",
                session_id="R-1",
                task_state={},
                request="test",
                selected_observations=[{"observation_id": "O-1"}, {"observation_id": "O-2"}],
                supporting_episodes=[],
                artifact_refs=[],
                raw_event_refs=[],
                evidence_relations=[],
                explicit_judgments=[],
                excluded_evidence=[],
                sufficiency={},
                provenance={},
                case_payload={},
                common_ground=self.common_ground(),
                budget={"selected_observations": 1},
            )


if __name__ == "__main__":
    unittest.main()
