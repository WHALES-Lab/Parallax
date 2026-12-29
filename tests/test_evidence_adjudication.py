from __future__ import annotations

import json
import threading
import unittest
from unittest.mock import patch

from literature.evidence_adjudication import (
    adjudicate_papers,
    adjudicate_selection,
    candidate_items,
    concise_paper_reason,
    normalize_decisions,
    persist_adjudication,
    relation_decision,
    set_user_override,
)
from literature.literature_review import build_grounding_selection


class EvidenceAdjudicationTests(unittest.TestCase):
    def test_facet_comparisons_and_limits_reach_the_writer_with_their_source(self) -> None:
        from literature.academic_synthesis import build_evidence_packet, claim_planner_packet, required_claim_passages

        source = ("The coated panels outlasted the bare panels under dry conditions. "
                  "The difference disappeared under prolonged immersion.")
        facet = "durability"
        review = {"topic": facet, "papers": [{
            "id": "P001", "title": "Panel materials", "status": "cite",
            "annotations": [{"annotation_id": "A01", "type": "highlight", "page": 3, "text": source}],
        }]}
        candidate = {"annotation_id": "A01", "facet": facet, "annotation_text": source}
        answer = {"annotation_id": "A01", "facet": facet, "relation": "direct", "stance": "supports",
                  "supported_claim": "The coating improved dry durability only.",
                  "comparison_quote": "coated panels outlasted the bare panels",
                  "boundary_quote": "The difference disappeared under prolonged immersion."}
        def normalized(item):
            return normalize_decisions({"decisions": [item]}, [candidate], source="offline")[0]
        invalid = normalized({**answer, "boundary_quote": "The coating was always effective."})
        self.assertNotIn("boundary_quote", invalid)
        self.assertNotIn("comparison_quote", normalized({**answer, "relation": "unrelated"}))
        request = "Write a review about durability, include papers P001"
        initial = build_grounding_selection(review, request)
        persist_adjudication(review, initial, {"decisions": [normalized(answer)]})
        packet = build_evidence_packet(review, build_grounding_selection(review, request))
        view = claim_planner_packet(packet)
        evidence, = view["evidence"]
        finding, = evidence["facet_findings"]
        for key in ("facet", "relation", "stance", "supported_claim", "comparison_quote", "boundary_quote"):
            self.assertEqual(finding[key], answer[key])
        self.assertEqual(evidence["text"], source)
        self.assertEqual(view["direct_passages_for_request"][0]["facet_findings"], [finding])
        plan = {"sections": [{"claims": [{"evidence_ids": [evidence["evidence_id"]]}]}]}
        self.assertEqual(required_claim_passages(packet, plan)[0]["passages"][0]["facet_findings"], [finding])

        self.assertIsNone(relation_decision(review, "A01", facet, annotation_text="Edited passage."))

    def test_long_paper_reason_becomes_short_complete_sentence(self) -> None:
        reason = (
            "Annotation 5C5957H6 provides quoted evidence that visual programming "
            "and direct manipulation are leveraged to develop complex prompts, "
            "offering contextual background while remaining peripheral to several "
            "parts of the requested task framing and proposed contribution."
        )

        result = concise_paper_reason(reason, "contextual")

        self.assertLessEqual(len(result.split()), 28)
        self.assertTrue(result.endswith("."))
        self.assertNotIn("...", result)

    def test_whole_paper_adjudication_preserves_weak_relevant_paper(self) -> None:
        review = {
            "prompt": "Write Related Work about AI-assisted visual exploration.",
            "literature_scope": ["AI-assisted visual exploration"],
            "research_gap_targets": [
                {"target_id": "RG-001", "statement": "Support may be limited."}
            ],
            "papers": [
                {
                    "id": "P011",
                    "title": "YAC: Bridging Natural Language and Interactive Visualization",
                    "status": "cite",
                    "annotations": [
                        {
                            "annotation_id": "A011",
                            "page": "1",
                            "text": "YAC: Bridging Natural Language and Interactive",
                            "comment": "May be used as an example.",
                        }
                    ],
                }
            ],
        }
        selection = {"citation_range_paper_ids": ["P011"]}
        response = {
            "papers": [
                {
                    "paper_id": "P011",
                    "relation": "relevant_but_insufficient_evidence",
                    "reason": "The title is relevant, but the saved fragment cannot support a substantive claim.",
                    "supporting_annotation_ids": [],
                    "counterevidence_ids": [],
                    "confidence": 0.96,
                }
            ],
            "gap_verdicts": [
                {
                    "target_id": "RG-001",
                    "status": "unresolved",
                    "supporting_annotation_ids": [],
                    "counterevidence_ids": [],
                    "reason": "The fragment does not establish the proposed gap.",
                }
            ],
        }
        with patch(
            "literature.evidence_adjudication.claude_generate",
            return_value=(json.dumps(response), "LLM (test)"),
        ) as generate:
            result = adjudicate_papers(review, selection)
            cached = adjudicate_papers(review, selection)

        self.assertEqual(result["status"], "completed")
        self.assertEqual(generate.call_count, 1)
        self.assertTrue(cached["cache_hit"])
        self.assertEqual(cached["papers"], result["papers"])
        self.assertEqual(
            result["papers"][0]["relation"],
            "relevant_but_insufficient_evidence",
        )
        self.assertEqual(result["gap_verdicts"][0]["status"], "unresolved")

    def test_large_adjudication_is_split_into_validated_batches(self) -> None:
        candidates = [
            {
                "annotation_id": f"A{index:03d}",
                "paper_id": "P001",
                "facet": "interaction history",
                "heuristic_relation": "contextual",
                "heuristic_confidence": 0.7,
                "meaningful": True,
                "quality_confidence": 0.9,
                "page_level": True,
                "eligibility": "cite_judgment",
            }
            for index in range(9)
        ]
        barrier = threading.Barrier(2)

        def generate_batch(prompt: str, **_: object) -> tuple[str, str]:
            batch = [
                item
                for item in candidates
                if f'"annotation_id": "{item["annotation_id"]}"' in prompt
            ]
            barrier.wait(timeout=2.0)
            return (
                json.dumps(
                    {
                        "decisions": [
                            {
                                "annotation_id": item["annotation_id"],
                                "facet": item["facet"],
                                "relation": "contextual",
                                "confidence": 0.8,
                                "meaningful_for_evidence": True,
                                "quality_confidence": 0.9,
                                "supported_claim": "A bounded contextual claim.",
                                "rationale": "The passage provides context.",
                            }
                            for item in batch
                        ]
                    }
                ),
                "LLM (test)",
            )

        with (
            patch(
                "literature.evidence_adjudication.candidate_items",
                return_value=candidates,
            ),
            patch(
                "literature.evidence_adjudication.claude_generate",
                side_effect=generate_batch,
            ) as generate,
        ):
            result = adjudicate_selection({}, {"scope": "interaction history"})

        self.assertEqual(generate.call_count, 2)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(result["decisions"]), 9)

    def test_persisted_hybrid_relation_is_not_sent_for_verification_again(self) -> None:
        review = {
            "papers": [
                {
                    "id": "P001",
                    "title": "Interaction History",
                    "status": "cite",
                    "annotations": [
                        {
                            "annotation_id": "A001",
                            "page": "3",
                            "text": "Prior task context is restored.",
                        }
                    ],
                }
            ]
        }
        selection = {
            "scope": "interaction history",
            "eligible_session_paper_ids": ["P001"],
            "annotation_evidence_diagnostics": [
                {
                    "annotation_id": "A001",
                    "paper_id": "P001",
                    "page": "3",
                    "meaningful": True,
                    "facet_relations": [
                        {
                            "facet": "interaction history",
                            "relation": "contextual",
                            "confidence": 0.8,
                            "adjudication_source": "hybrid_verification",
                        }
                    ],
                }
            ],
        }

        self.assertEqual(candidate_items(review, selection), [])

    def test_claude_can_verify_borderline_annotation_meaningfulness(self) -> None:
        annotation = {
            "annotation_id": "A001",
            "page": "3",
            "text": "Restores task context",
        }
        review = {
            "papers": [
                {
                    "id": "P001",
                    "title": "Interaction History",
                    "status": "cite",
                    "annotations": [annotation],
                }
            ]
        }
        selection = {
            "id": "G-quality",
            "scope": "interaction history",
            "eligible_session_paper_ids": ["P001"],
            "annotation_evidence_diagnostics": [
                {
                    "annotation_id": "A001",
                    "paper_id": "P001",
                    "page": "3",
                    "meaningful": False,
                    "deterministic_meaningful": False,
                    "needs_llm_quality_review": True,
                    "quality_confidence": 0.58,
                    "facet_relations": [
                        {
                            "facet": "interaction history",
                            "relation": "unrelated",
                            "confidence": 0.88,
                        }
                    ],
                }
            ],
        }
        response = """{
          "decisions": [{
            "annotation_id": "A001",
            "facet": "interaction history",
            "relation": "direct",
            "confidence": 0.9,
            "meaningful_for_evidence": true,
            "quality_confidence": 0.91,
            "supported_claim": "The system restores task context.",
            "rationale": "The short passage still expresses a bounded mechanism."
          }]
        }"""

        with patch(
            "literature.evidence_adjudication.claude_generate",
            return_value=(response, "Claude (test)"),
        ):
            result = adjudicate_selection(review, selection)
        persist_adjudication(review, selection, result)

        decision = result["decisions"][0]
        self.assertTrue(decision["meaningful_for_evidence"])
        self.assertEqual(decision["quality_resolution"], "llm_assisted_borderline_override")
        self.assertTrue(annotation["quality_verification"]["meaningful_for_evidence"])

    def test_high_confidence_unrelated_annotation_is_sent_for_semantic_review(self) -> None:
        review = {
            "papers": [
                {
                    "id": "P001",
                    "title": "Remembering Work Across Sessions",
                    "status": "cite",
                    "annotations": [
                        {
                            "annotation_id": "A001",
                            "page": "8",
                            "text": "The system restores prior actions so a user can resume an interrupted task.",
                        }
                    ],
                }
            ]
        }
        selection = {
            "scope": "interaction history",
            "eligible_session_paper_ids": ["P001"],
            "annotation_evidence_diagnostics": [
                {
                    "annotation_id": "A001",
                    "paper_id": "P001",
                    "page": "8",
                    "meaningful": True,
                    "usable_page_evidence": True,
                    "facet_relations": [
                        {
                            "facet": "interaction history",
                            "relation": "unrelated",
                            "confidence": 0.91,
                        }
                    ],
                }
            ],
        }

        candidates = candidate_items(review, selection)

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["annotation_id"], "A001")
        self.assertEqual(candidates[0]["eligibility"], "cite_judgment")
        self.assertTrue(candidates[0]["page_level"])

    def test_local_pdf_annotation_without_explicit_id_is_still_reviewable(self) -> None:
        annotation = {
            "page": 4,
            "type": "Highlight",
            "text": "Prior interface actions are restored when the task is resumed.",
            "bounds": [10, 20, 100, 30],
        }
        review = {
            "papers": [
                {
                    "id": "P001",
                    "title": "Task Resumption",
                    "status": "cite",
                    "annotations": [annotation],
                }
            ]
        }
        initial = build_grounding_selection(
            review,
            "write related work about interaction history",
        )

        candidates = candidate_items(review, initial)

        self.assertEqual(len(candidates), 1)
        self.assertTrue(candidates[0]["annotation_id"].startswith("A-"))
        self.assertEqual(candidates[0]["page"], 4)

    def test_high_confidence_semantic_support_can_rescue_strict_unrelated_rule(self) -> None:
        review = {
            "papers": [
                {
                    "id": "P001",
                    "title": "Remembering Work Across Sessions",
                    "status": "cite",
                    "annotations": [
                        {
                            "annotation_id": "A001",
                            "page": "8",
                            "text": "The system restores prior actions so a user can resume an interrupted task.",
                        }
                    ],
                }
            ]
        }
        selection = {
            "scope": "interaction history",
            "eligible_session_paper_ids": ["P001"],
            "annotation_evidence_diagnostics": [
                {
                    "annotation_id": "A001",
                    "paper_id": "P001",
                    "page": "8",
                    "meaningful": True,
                    "facet_relations": [
                        {
                            "facet": "interaction history",
                            "relation": "unrelated",
                            "confidence": 0.91,
                        }
                    ],
                }
            ],
        }
        response = """{
          "decisions": [{
            "annotation_id": "A001",
            "facet": "interaction history",
            "relation": "direct",
            "confidence": 0.93,
            "supported_claim": "Restoring prior actions supports resuming interrupted tasks.",
            "rationale": "The annotation describes reuse of prior interaction actions."
          }]
        }"""

        with patch(
            "literature.evidence_adjudication.claude_generate",
            return_value=(response, "Claude (test)"),
        ):
            result = adjudicate_selection(review, selection)

        decision = result["decisions"][0]
        self.assertEqual(decision["relation"], "direct")
        self.assertEqual(
            decision["resolution"],
            "llm_assisted_grounded_semantic_promotion",
        )

    def test_semantic_promotion_requires_an_entailed_claim(self) -> None:
        review = {
            "papers": [
                {
                    "id": "P001",
                    "title": "History",
                    "status": "cite",
                    "annotations": [
                        {
                            "annotation_id": "A001",
                            "page": "2",
                            "text": "Users resumed a prior task.",
                        }
                    ],
                }
            ]
        }
        selection = {
            "scope": "interaction history",
            "eligible_session_paper_ids": ["P001"],
            "annotation_evidence_diagnostics": [
                {
                    "annotation_id": "A001",
                    "paper_id": "P001",
                    "meaningful": True,
                    "facet_relations": [
                        {
                            "facet": "interaction history",
                            "relation": "unrelated",
                            "confidence": 0.91,
                        }
                    ],
                }
            ],
        }
        response = """{
          "decisions": [{
            "annotation_id": "A001",
            "facet": "interaction history",
            "relation": "direct",
            "confidence": 0.95,
            "supported_claim": "",
            "rationale": "No claim supplied."
          }]
        }"""

        with patch(
            "literature.evidence_adjudication.claude_generate",
            return_value=(response, "Claude (test)"),
        ):
            result = adjudicate_selection(review, selection)

        decision = result["decisions"][0]
        self.assertEqual(decision["relation"], "unrelated")
        self.assertEqual(
            decision["resolution"],
            "deterministic_retained_after_disagreement",
        )

    def test_persisted_semantic_promotion_changes_final_grounding_selection(self) -> None:
        review = {
            "review_id": "R-test",
            "topic": "interaction history",
            "papers": [
                {
                    "id": "P001",
                    "title": "Remembering Work Across Sessions",
                    "status": "cite",
                    "reading_status": "read",
                    "tags": [],
                    "notes": [],
                    "annotations": [
                        {
                            "annotation_id": "A001",
                            "page": 8,
                            "type": "highlight",
                            "text": "The system restores prior actions so a user can resume an interrupted task.",
                        }
                    ],
                }
            ],
        }
        request = "write related work about interaction history"
        initial = build_grounding_selection(review, request)
        self.assertEqual(initial["selected_paper_ids"], [])
        persist_adjudication(
            review,
            initial,
            {
                "source": "Claude (test)",
                "decisions": [
                    {
                        "annotation_id": "A001",
                        "facet": "interaction history",
                        "relation": "direct",
                        "confidence": 0.9,
                        "source": "hybrid_verification",
                        "supported_claim": "Restoring prior actions supports task resumption.",
                    }
                ],
            },
        )

        rebuilt = build_grounding_selection(review, request)

        self.assertEqual(rebuilt["selected_paper_ids"], ["P001"])
        self.assertEqual(rebuilt["selected_annotation_ids"], ["A001"])
        self.assertEqual(rebuilt["direct_paper_ids"], ["P001"])

    def test_ambiguous_heuristic_can_accept_high_confidence_llm_verification(self) -> None:
        review = {
            "papers": [
                {
                    "id": "P001",
                    "title": "Interaction history",
                    "annotations": [
                        {
                            "annotation_id": "A001",
                            "page": "3",
                            "text": "Interaction history restores prior task context.",
                        }
                    ],
                }
            ]
        }
        selection = {
            "scope": "interaction history",
            "included_paper_ids": ["P001"],
            "annotation_evidence_diagnostics": [
                {
                    "annotation_id": "A001",
                    "paper_id": "P001",
                    "meaningful": True,
                    "facet_relations": [
                        {
                            "facet": "interaction history",
                            "relation": "contextual",
                            "confidence": 0.55,
                        }
                    ],
                }
            ],
        }
        response = """{
          "decisions": [{
            "annotation_id": "A001",
            "facet": "interaction history",
            "relation": "direct",
            "confidence": 0.92,
            "supported_claim": "History restores context.",
            "rationale": "The annotation states the relation."
          }]
        }"""

        with patch(
            "literature.evidence_adjudication.claude_generate",
            return_value=(response, "Claude (test)"),
        ):
            result = adjudicate_selection(review, selection)

        decision = result["decisions"][0]
        self.assertEqual(decision["relation"], "direct")
        self.assertEqual(
            decision["resolution"],
            "llm_assisted_ambiguous_override",
        )
        self.assertEqual(result["agreement_rate"], 0.0)

    def test_missing_confidence_uses_relation_specific_default(self) -> None:
        candidates = [
            {
                "annotation_id": "A001",
                "facet": "interaction history",
            }
        ]
        decisions = normalize_decisions(
            {
                "decisions": [
                    {
                        "annotation_id": "A001",
                        "facet": "interaction history",
                        "relation": "direct",
                        "supported_claim": "History restores task context.",
                        "rationale": "The annotation states the relationship.",
                    }
                ]
            },
            candidates,
            source="Claude (test)",
        )

        self.assertEqual(decisions[0]["confidence"], 0.82)

    def test_user_override_has_priority_over_llm_adjudication(self) -> None:
        review: dict = {}
        persist_adjudication(
            review,
            {"id": "G-test", "scope": "interaction history"},
            {
                "source": "Claude (test)",
                "decisions": [
                    {
                        "annotation_id": "A001",
                        "facet": "interaction history",
                        "relation": "contextual",
                        "confidence": 0.9,
                    }
                ],
            },
        )
        set_user_override(
            review,
            annotation_id="A001",
            facet="interaction history",
            relation="direct",
        )

        decision = relation_decision(
            review,
            "A001",
            "interaction history",
        )

        self.assertIsNotNone(decision)
        self.assertEqual(decision["relation"], "direct")
        self.assertEqual(decision["source"], "user_override")


if __name__ == "__main__":
    unittest.main()
