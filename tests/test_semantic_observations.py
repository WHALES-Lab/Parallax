from __future__ import annotations

import unittest

from core.semantic_observations import (
    apply_explicit_precedence,
    record_explicit_user_statement,
    semantic_observation,
)
from core.sufficiency import sufficiency_report


class SemanticObservationTests(unittest.TestCase):
    def test_inferred_observation_requires_provenance(self) -> None:
        with self.assertRaises(ValueError):
            semantic_observation(
                "O-I",
                "inferred",
                "Possible task meaning.",
                source_basis="algorithm",
                confidence=0.7,
            )

    def test_explicit_judgment_supersedes_inferred_judgment(self) -> None:
        inferred = semantic_observation(
            "O-I",
            "inferred",
            "The paper may be useful.",
            entity_refs=["P001"],
            source_basis="algorithm",
            confidence=0.62,
            alternatives=["The highlight may only be a reading note."],
            derived_from=["O-D"],
            semantic_role="evidence_use_judgment",
        )
        explicit = semantic_observation(
            "O-E",
            "explicit",
            "User marked P001 as reject.",
            entity_refs=["P001"],
            source_basis="user_judgment",
            confidence=1.0,
            semantic_role="evidence_use_judgment",
        )

        records = apply_explicit_precedence([inferred, explicit])

        self.assertEqual(records[0]["validity_status"], "superseded")
        self.assertEqual(records[0]["superseded_by"], "O-E")
        self.assertEqual(records[1]["supersedes"], ["O-I"])

    def test_user_statement_is_an_explicit_deduplicated_record(self) -> None:
        records = record_explicit_user_statement(
            [],
            "Compare the selected cluster across universities.",
            namespace="gephi:G-1",
            entity_refs=["selected cluster"],
        )
        records = record_explicit_user_statement(
            records,
            "Compare the selected cluster across universities.",
            namespace="gephi:G-1",
            entity_refs=["selected cluster"],
        )

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["form"], "explicit")
        self.assertEqual(records[0]["source_basis"], "user_statement")
        self.assertEqual(records[0]["semantic_role"], "task_request")

    def test_annotation_correction_supersedes_derived_inference(self) -> None:
        annotation = semantic_observation(
            "O-E-annotation",
            "explicit",
            "Saved passage.",
            entity_refs=["P001"],
            source_basis="user_annotation",
            confidence=1.0,
            semantic_role="annotation_evidence",
            evidence_refs=[{"annotation_id": "A001", "text": "Saved passage."}],
        )
        inferred = semantic_observation(
            "O-I-content",
            "inferred",
            "The passage directly supports the task.",
            entity_refs=["P001"],
            source_basis="algorithm",
            confidence=0.7,
            alternatives=["It may only be contextual."],
            derived_from=["O-E-annotation"],
            semantic_role="evidence_interpretation",
        )
        correction = semantic_observation(
            "O-E-correction",
            "explicit",
            "User classified A001 as unrelated.",
            entity_refs=["A001"],
            source_basis="user_correction",
            confidence=1.0,
            semantic_role="grounding_correction",
            target_annotation_id="A001",
        )

        records = apply_explicit_precedence([annotation, inferred, correction])

        self.assertEqual(records[1]["validity_status"], "superseded")
        self.assertEqual(records[1]["superseded_by"], "O-E-correction")

    def test_unified_sufficiency_contract_normalizes_limited(self) -> None:
        report = sufficiency_report(
            "limited",
            satisfied_requirements=["paper_range"],
            missing_requirements=["facet_coverage"],
            direct_coverage=[],
            contextual_coverage=["interaction history"],
            unresolved_facets=["workflow provenance"],
            uncertainties=["Only contextual evidence is available."],
            recommended_next_work="Annotate workflow provenance evidence.",
            supported_output_mode="evidence_limited_synthesis",
        )

        self.assertEqual(report["status"], "partial")
        self.assertEqual(report["recommended_action"], report["recommended_next_work"])
        self.assertEqual(report["output_mode"], report["supported_output_mode"])


if __name__ == "__main__":
    unittest.main()
