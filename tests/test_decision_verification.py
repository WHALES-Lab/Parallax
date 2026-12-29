from __future__ import annotations

import unittest

from core.decision_verification import reconcile_label_decision, set_agreement_score


class DecisionVerificationTests(unittest.TestCase):
    def test_agreement_strengthens_deterministic_decision(self) -> None:
        result = reconcile_label_decision(
            deterministic_label="direct",
            deterministic_confidence=0.7,
            llm_label="direct",
            llm_confidence=0.9,
            allowed_labels={"direct", "contextual"},
        )

        self.assertEqual(result["final_label"], "direct")
        self.assertEqual(result["resolution"], "verified_agreement")
        self.assertEqual(result["agreement_score"], 1.0)
        self.assertGreater(result["final_confidence"], 0.7)

    def test_high_confidence_algorithm_survives_llm_disagreement(self) -> None:
        result = reconcile_label_decision(
            deterministic_label="unrelated",
            deterministic_confidence=0.86,
            llm_label="direct",
            llm_confidence=0.95,
            allowed_labels={"direct", "unrelated"},
        )

        self.assertEqual(result["final_label"], "unrelated")
        self.assertEqual(
            result["resolution"],
            "deterministic_retained_after_disagreement",
        )
        self.assertFalse(result["needs_user_confirmation"])

    def test_high_confidence_llm_can_resolve_ambiguous_algorithm_result(self) -> None:
        result = reconcile_label_decision(
            deterministic_label="contextual",
            deterministic_confidence=0.55,
            llm_label="direct",
            llm_confidence=0.9,
            allowed_labels={"direct", "contextual"},
        )

        self.assertEqual(result["final_label"], "direct")
        self.assertEqual(result["resolution"], "llm_assisted_ambiguous_override")
        self.assertTrue(result["algorithm_primary"])

    def test_set_agreement_is_jaccard_similarity(self) -> None:
        self.assertEqual(
            set_agreement_score(
                ["configuration", "insight"],
                ["configuration", "exploration"],
            ),
            0.333,
        )


if __name__ == "__main__":
    unittest.main()
