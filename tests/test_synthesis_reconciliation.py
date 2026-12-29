import unittest
from unittest.mock import patch

import cli
from literature.evidence_adjudication import reconcile_paper_annotation_decisions
from literature.literature_review import build_grounding_selection


class SynthesisReconciliationTests(unittest.TestCase):
    def fixture(self):
        review = {"review_id": "R-test", "topic": "human-AI collaboration", "papers": [{
            "id": "P009", "title": "Conceptual metaphors impact perceptions of human-AI collaboration",
            "status": "cite", "reading_status": "read", "annotations": [{
                "annotation_id": "A009", "page": "4", "type": "highlight",
                "text": "Conceptual metaphors are one of the most common and powerful means that a designer has to influence user expectations. Metaphors communicate how users understand AI systems.",
            }],
        }]}
        selection = build_grounding_selection(review, "write related work about human-AI collaboration")
        decision = {"annotation_id": "A009", "facet": "human-AI collaboration", "relation": "unrelated",
                    "confidence": 0.45, "source": "hybrid_verification", "meaningful_for_evidence": True,
                    "needs_user_confirmation": True, "supported_claim": "Metaphors shape expectations of AI systems.",
                    "llm_verification": {"label": "contextual", "confidence": 0.7}}
        result = {"status": "completed", "decisions": [decision], "uncertain": [decision]}
        papers = {"status": "completed", "papers": [{"paper_id": "P009", "relation": "contextual",
                  "confidence": 0.8, "supporting_annotation_ids": ["A009"], "reason": "Supports background on user expectations."}]}
        return review, selection, result, papers

    def test_linked_agreement_restores_contextual_evidence_to_writer_selection(self):
        review, selection, result, papers = self.fixture()
        self.assertNotIn("P009", selection["selected_paper_ids"])
        with (patch("cli.adjudicate_selection", return_value=result),
              patch("cli.adjudicate_papers", return_value=papers),
              patch("cli.write_review_state")):
            rebuilt, resolved = cli.synthesis_evidence_adjudication(review, selection, provider="auto", model=None)
        self.assertEqual(resolved["corroborated_annotation_count"], 1)
        self.assertEqual(resolved["uncertain"], [])
        self.assertEqual(rebuilt["contextual_paper_ids"], ["P009"])
        self.assertEqual(rebuilt["relevant_but_insufficient_paper_ids"], [])
        self.assertIn("A009", rebuilt["selected_annotation_ids"])
        self.assertEqual(cli.synthesis_evidence_supported_paper_ids(rebuilt), ["P009"])

    def test_unlinked_or_weak_evidence_and_explicit_overrides_are_not_promoted(self):
        for failure in ("wrong_paper", "wrong_annotation", "no_quote", "no_page", "no_claim", "low_confidence", "fragment", "override", "excluded", "counterevidence"):
            with self.subTest(failure=failure):
                review, selection, result, papers = self.fixture()
                if failure == "wrong_paper": papers["papers"][0]["paper_id"] = "P008"
                if failure == "wrong_annotation": papers["papers"][0]["supporting_annotation_ids"] = ["A008"]
                if failure == "counterevidence": papers["papers"][0]["counterevidence_ids"] = ["A009"]
                if failure == "no_quote":
                    for key in ("text", "quoted_text", "highlighted_text"):
                        review["papers"][0]["annotations"][0][key] = ""
                if failure == "no_page": selection["annotation_evidence_diagnostics"][0]["page_level"] = False
                if failure == "no_claim": result["decisions"][0]["supported_claim"] = ""
                if failure == "low_confidence": papers["papers"][0]["confidence"] = 0.5
                if failure == "fragment": selection["annotation_evidence_diagnostics"][0]["meaningful"] = False
                if failure == "excluded": selection["excluded_paper_ids"] = ["P009"]
                if failure == "override": review["evidence_relation_overrides"] = [{"annotation_id": "A009", "facet": "human-AI collaboration", "source": "user_override", "relation": "unrelated"}]
                resolved = reconcile_paper_annotation_decisions(review, selection, result, papers)
                self.assertEqual(resolved["decisions"][0]["relation"], "unrelated")

    def test_small_search_review_still_asks_for_structure(self):
        review, _, _, _ = self.fixture()
        review["workflow_origin"] = "search_first"
        plan = {"sections": [{"title": "Expectations and Mental Models", "paper_ids": ["P009"]}]}
        with (patch("cli.interactive_available", return_value=True),
              patch("cli.choose_action", side_effect=["infer", "confirm"]) as choose,
              patch("cli.analyze_literature_organization_with_claude", return_value=(plan, "test")),
              patch("cli.print_related_work_structure"),
              patch("cli.apply_literature_section_plan", return_value=["P009"])):
            self.assertTrue(cli._corpus_category_prompt(review, ["P009"]))
        self.assertEqual(choose.call_count, 2)
        self.assertEqual(choose.call_args_list[0].args[0], "How should this related work be organized?")
        self.assertEqual(choose.call_args_list[1].args[0], "Is this the structure you expected?")

    def test_empty_supported_range_does_not_fall_back_to_all_cite_tags(self):
        review, _, _, _ = self.fixture()
        with (patch("cli.interactive_available", return_value=True), patch("cli.choose_action") as choose):
            self.assertTrue(cli._corpus_category_prompt(review, []))
        choose.assert_not_called()


if __name__ == "__main__":
    unittest.main()
