import unittest

from core.grounding_pipeline import (
    attach_evidence_package,
    record_grounding_pipeline,
    task_evidence_relation,
    validate_grounding_pipeline,
)


class GroundingPipelineTests(unittest.TestCase):
    def test_relation_contract_normalizes_legacy_contradiction_to_stance(self) -> None:
        relation = task_evidence_relation(
            evidence_id="O-legacy",
            relation="contradictory",
            confidence=0.8,
            rationale="Legacy record.",
        )

        self.assertEqual(relation["relation"], "direct")
        self.assertEqual(relation["stance"], "contradicts")

    def test_records_four_ordered_inspectable_stages(self) -> None:
        container = {}
        relation = task_evidence_relation(
            evidence_id="O-1",
            relation="direct",
            confidence=0.88,
            rationale="Direct task-facet overlap.",
            provenance_refs=["EV-1", "IE-1"],
        )
        run = record_grounding_pipeline(
            container,
            case_id="literature_review",
            session_id="R-1",
            task_state={"active_version_id": "TV-0001"},
            request="write related work about workflow provenance",
            task_frame={"confidence": 0.9, "scope_facets": ["workflow provenance"]},
            relations=[relation],
            candidate_evidence_ids=["O-1"],
            selected_evidence_ids=["O-1"],
            excluded_evidence=[],
            selection_id="G-1",
            selection_confidence=0.88,
            selection_rationale="Select direct evidence.",
            sufficiency={"status": "partial", "missing_requirements": ["comparison"]},
            relation_decision_mode="deterministic",
            relation_rationale="Classify task relation.",
            provenance={"common_ground_id": "CG-0001"},
        )

        self.assertFalse(validate_grounding_pipeline(run))
        self.assertEqual(
            [stage["stage"] for stage in run["stages"]],
            [
                "task_frame",
                "task_evidence_relations",
                "grounding_selection",
                "sufficiency_and_evidence_package",
            ],
        )
        self.assertEqual(run["status"], "awaiting_evidence_package")
        self.assertTrue(run["request_id"].startswith("REQ-"))
        self.assertIn(run["request_id"], run["stages"][0]["input_ids"])
        for stage in run["stages"]:
            self.assertIn("input_ids", stage)
            self.assertIn("output", stage)
            self.assertIn("decision", stage)
            self.assertIn("provenance", stage)

    def test_request_provenance_id_is_stable(self) -> None:
        def build_run() -> dict:
            return record_grounding_pipeline(
                {},
                case_id="literature_review",
                session_id="R-1",
                task_state={},
                request="  write related work   about provenance ",
                task_frame={},
                relations=[],
                candidate_evidence_ids=[],
                selected_evidence_ids=[],
                excluded_evidence=[],
                selection_id="G-1",
                selection_confidence=0.0,
                selection_rationale="No evidence selected.",
                sufficiency={"status": "insufficient"},
                relation_decision_mode="deterministic",
                relation_rationale="No candidate evidence.",
            )

        self.assertEqual(build_run()["request_id"], build_run()["request_id"])

    def test_evidence_package_completes_stage_four(self) -> None:
        container = {}
        run = record_grounding_pipeline(
            container,
            case_id="gephi",
            session_id="S-1",
            task_state={"active_version_id": "TV-0002"},
            request="explain selected node",
            task_frame={"confidence": 0.9},
            relations=[],
            candidate_evidence_ids=[],
            selected_evidence_ids=[],
            excluded_evidence=[],
            selection_id="GS-1",
            selection_confidence=0.7,
            selection_rationale="Use latest selection.",
            sufficiency={"status": "sufficient"},
            relation_decision_mode="deterministic",
            relation_rationale="No candidate relation was required.",
        )
        completed = attach_evidence_package(
            container,
            pipeline_id=run["pipeline_id"],
            package={
                "package_id": "EP-1",
                "case_id": "gephi",
                "budget": {"within_budget": True},
                "provenance": {"common_ground_id": "CG-2"},
            },
        )
        stage = completed["stages"][3]
        self.assertEqual(completed["status"], "completed")
        self.assertEqual(stage["output"]["evidence_package_id"], "EP-1")
        self.assertEqual(stage["status"], "completed")

    def test_cross_case_package_attachment_is_rejected(self) -> None:
        container = {}
        run = record_grounding_pipeline(
            container,
            case_id="gephi",
            session_id="S-1",
            task_state={},
            request="test",
            task_frame={},
            relations=[],
            candidate_evidence_ids=[],
            selected_evidence_ids=[],
            excluded_evidence=[],
            selection_id="GS-1",
            selection_confidence=0.0,
            selection_rationale="test",
            sufficiency={"status": "insufficient"},
            relation_decision_mode="deterministic",
            relation_rationale="test",
        )
        with self.assertRaises(ValueError):
            attach_evidence_package(
                container,
                pipeline_id=run["pipeline_id"],
                package={"package_id": "EP-X", "case_id": "literature_review"},
            )


if __name__ == "__main__":
    unittest.main()
