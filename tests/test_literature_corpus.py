from __future__ import annotations

import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cli

from cli import (
    extract_literature_folder_path,
    likely_literature_folder_request,
    write_zotero_bibtex_import,
)
from literature.literature_corpus import (
    apply_corpus_citation_decisions,
    apply_literature_section_plan,
    assess_literature_corpus,
    assign_literature_categories,
    index_literature_corpus,
    refresh_local_pdf_identity,
    synthesis_citation_range_paper_ids,
)
from literature.literature_review import (
    build_grounding_selection,
    current_review_papers,
    extract_corpus_request_framing,
    extract_research_gap_targets,
    extract_requested_synthesis_themes,
    initialize_review,
)


def review_state(topic: str = "interaction history and workflow provenance research gap") -> dict:
    return {
        "review_id": "R-corpus-test",
        "prompt": f"Summarize local papers and state the {topic}",
        "topic": topic,
        "papers": [],
        "search_sessions": [],
        "episodes": [],
        "folder_corpora": [],
        "session_status": "active",
    }


def usable_annotation(*, comment: str = "") -> dict:
    return {
        "type": "highlight",
        "page": "3",
        "quoted_text": (
            "This study preserves interaction history so collaborators can resume "
            "work and understand prior decisions across tools."
        ),
        "user_comment": comment,
    }


class LiteratureCorpusTests(unittest.TestCase):
    CONTRIBUTION_PROMPT = (
        "You have collected a set of papers on the science of science and the "
        "impact of science and science funding in the `literature_papers` folder. "
        "Based on these papers, write a Related Work section that synthesizes the "
        "existing literature and motivates a new research contribution of your "
        "current work: developing an interactive data analysis tool for analyzing "
        "the multidimensional impacts of science funding and predicting the future "
        "impact of recent research grants"
    )
    GAP_PROMPT = (
        "I have collected papers about the science of science and the impact of "
        "research funding in the literature_papers folder. Please synthesize these "
        "papers into a related work section that motivates three research gaps: "
        "(1) existing work lacks a comprehensive integration of multidimensional "
        "measures of scientific and funding impact; (2) current approaches have "
        "limited ability to predict the future impact of research funding; and "
        "(3) researchers lack intuitive visual analytics tools for examining how "
        "science funding produces impact. Use only papers from this folder as the "
        "initial corpus."
    )

    def test_citation_decisions_preserve_confirmed_order_and_range(self) -> None:
        review = review_state()
        review["papers"] = [
            {"id": "P001", "title": "One", "status": "read"},
            {"id": "P002", "title": "Two", "status": "read"},
            {"id": "P003", "title": "Three", "status": "read"},
        ]
        with (
            patch("literature.literature_corpus.mark_paper") as mark,
            patch("literature.literature_corpus.write_review_state"),
        ):
            def apply_mark(_review, paper_id, status, _reason):
                next(
                    paper for paper in review["papers"] if paper["id"] == paper_id
                )["status"] = status

            mark.side_effect = apply_mark
            apply_corpus_citation_decisions(review, ["P003", "P001"])

        self.assertEqual(
            review["synthesis_citation_range"]["paper_ids"],
            ["P003", "P001"],
        )
        self.assertEqual(
            synthesis_citation_range_paper_ids(review),
            ["P003", "P001"],
        )

    def test_corpus_first_citation_range_only_keeps_annotated_papers(self) -> None:
        review = review_state()
        review["workflow_origin"] = "corpus_first"
        review["papers"] = [
            {
                "id": "P001",
                "title": "Annotated",
                "status": "cite",
                "annotations": [usable_annotation()],
            },
            {
                "id": "P002",
                "title": "No annotations",
                "status": "cite",
                "annotations": [],
            },
        ]
        review["synthesis_citation_range"] = {
            "paper_ids": ["P001", "P002"],
            "source": "explicit_user_selection",
        }

        self.assertEqual(synthesis_citation_range_paper_ids(review), ["P001"])

    def test_corpus_citation_prompt_only_lists_annotated_papers(self) -> None:
        review = review_state()
        review["papers"] = [
            {
                "id": "P001",
                "title": "Annotated",
                "status": "read",
                "annotations": [usable_annotation()],
            },
            {
                "id": "P002",
                "title": "No annotations",
                "status": "read",
                "annotations": [],
            },
        ]
        with (
            patch("cli.choose_many_with_arrows", return_value=["P001"]) as choose,
            patch("cli.apply_corpus_citation_decisions") as apply_decisions,
        ):
            changed = cli._choose_corpus_citations(review)

        self.assertTrue(changed)
        self.assertEqual(
            [value for _label, value in choose.call_args.args[1]],
            ["P001"],
        )
        apply_decisions.assert_called_once_with(review, ["P001"])

    def test_empty_corpus_citation_selection_requires_confirmation_and_reopens(self) -> None:
        review = review_state()
        review["papers"] = [
            {
                "id": "P001",
                "title": "Annotated",
                "status": "read",
                "annotations": [usable_annotation()],
            }
        ]
        with (
            patch(
                "cli.choose_many_with_arrows",
                side_effect=[[], ["P001"]],
            ) as choose,
            patch("cli.confirm_action", return_value=False) as confirm,
            patch("cli.apply_corpus_citation_decisions") as apply_decisions,
        ):
            changed = cli._choose_corpus_citations(review)

        self.assertTrue(changed)
        self.assertEqual(choose.call_count, 2)
        confirm.assert_called_once_with(
            "No papers are selected. Keep the current citation range and return?",
            default=True,
        )
        apply_decisions.assert_called_once_with(review, ["P001"])

    def test_explicit_numbered_research_gaps_are_structured(self) -> None:
        targets = extract_research_gap_targets(self.GAP_PROMPT)
        self.assertEqual(
            [item["target_id"] for item in targets],
            ["RG-001", "RG-002", "RG-003"],
        )
        self.assertEqual(
            [item["facet"] for item in targets],
            [
                "comprehensive integration of multidimensional measures of scientific and funding impact",
                "predict the future impact of research funding",
                "intuitive visual analytics tools for examining how science funding produces impact",
            ],
        )
        self.assertTrue(
            all(item["epistemic_status"] == "proposed_gap" for item in targets)
        )

    def test_to_clarify_numbered_gap_format_is_also_structured(self) -> None:
        prompt = (
            "I have collected papers about science funding in literature_papers. "
            "To clarify: 1. there is a lack of comprehensive multidimensional impact "
            "measures; 2. current methods have limited predictive power for future "
            "funding impact; 3. researchers lack intuitive data analysis tools."
        )
        targets = extract_research_gap_targets(prompt)
        self.assertEqual(len(targets), 3)
        self.assertEqual(
            [item["facet"] for item in targets],
            [
                "comprehensive multidimensional impact measures",
                "predictive power for future funding impact",
                "intuitive data analysis tools",
            ],
        )

    def test_explicit_synthesis_themes_are_preserved_as_required_structure(self) -> None:
        prompt = (
            "Write a related work section organized around three themes: "
            "1. measuring scientific and funding impact; "
            "2. predicting downstream research outcomes; "
            "3. interactive tools for science-policy analysis. "
            "The research gap is limited integration across these areas."
        )
        themes = extract_requested_synthesis_themes(prompt)
        self.assertEqual(
            [item["name"] for item in themes],
            [
                "measuring scientific and funding impact",
                "predicting downstream research outcomes",
                "interactive tools for science-policy analysis",
            ],
        )
        self.assertTrue(
            all(item["source_basis"] == "explicit_user_prompt" for item in themes)
        )

    def test_ordinary_scope_is_not_misclassified_as_required_themes(self) -> None:
        self.assertEqual(
            extract_requested_synthesis_themes(self.CONTRIBUTION_PROMPT),
            [],
        )

    def test_gap_targets_enter_task_state_and_grounding_coverage(self) -> None:
        with (
            patch("literature.literature_review.write_review_state"),
            patch("literature.literature_review.append_review_event"),
            patch("literature.literature_review.sync_literature_session_log"),
        ):
            review = initialize_review(
                self.GAP_PROMPT,
                allow_review_replacement=True,
            )
        facets = [item["facet"] for item in review["research_gap_targets"]]
        self.assertEqual(
            review["task_state"]["current_frame"]["research_gap_targets"],
            facets,
        )
        with patch("literature.literature_review.write_review_state"):
            selection = build_grounding_selection(
                review,
                "write a structured literature review about science funding impact",
            )
        self.assertEqual(
            selection["research_gap_targets"],
            review["research_gap_targets"],
        )
        self.assertTrue(
            set(facets).issubset(set(selection["task_frame"]["scope_facets"]))
        )
        self.assertTrue(
            set(facets).issubset(set(selection["unresolved_scope_facets"]))
        )

    def test_recursive_index_preserves_subfolder_categories(self) -> None:
        review = review_state()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "continuity").mkdir()
            (root / "coordination").mkdir()
            for relative in (
                Path("continuity") / "Interaction History.pdf",
                Path("coordination") / "Workflow Provenance.pdf",
                Path("coordination") / "Task Resumption.pdf",
            ):
                (root / relative).write_bytes(b"%PDF-1.4\n%%EOF\n")
            with patch("literature.literature_corpus.write_review_state"), patch(
                "literature.literature_corpus.append_review_event"
            ):
                result = index_literature_corpus(review, root)

        self.assertEqual(result["pdf_count"], 3)
        self.assertEqual(len(result["paper_ids"]), 3)
        self.assertEqual(result["folder_categories"], {"continuity": 1, "coordination": 2})
        self.assertEqual(review["workflow_origin"], "corpus_first")
        self.assertEqual(len(review["pending_zotero_import"]["paper_ids"]), 3)
        with patch("literature.literature_corpus.write_review_state"):
            assess_literature_corpus(review)
        self.assertEqual(
            sorted(item["name"] for item in review["synthesis_categories"]),
            ["continuity", "coordination"],
        )

    def test_index_rejects_numeric_and_office_placeholder_metadata_titles(self) -> None:
        review = review_state()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            filenames = [
                "Big-names-or-big-ideas.pdf",
                "Early-career-setback-and-future-career-impact.pdf",
                "Reliable-embedded-paper-title.pdf",
            ]
            for filename in filenames:
                (root / filename).write_bytes(b"%PDF-1.4\n%%EOF\n")

            identities = {
                "Big-names-or-big-ideas.pdf": {
                    "ok": True,
                    "metadata_title": "418 434..438",
                },
                "Early-career-setback-and-future-career-impact.pdf": {
                    "ok": True,
                    "metadata_title": "Microsoft Word - Manuscript.docx",
                },
                "Reliable-embedded-paper-title.pdf": {
                    "ok": True,
                    "metadata_title": "A Reliable Embedded Paper Title",
                },
            }
            with (
                patch(
                    "literature.literature_corpus._pdf_identity",
                    side_effect=lambda path: identities[path.name],
                ),
                patch("literature.literature_corpus._import_saved_annotations", return_value=0),
                patch("literature.literature_corpus.write_review_state"),
                patch("literature.literature_corpus.append_review_event"),
            ):
                index_literature_corpus(review, root)

        titles = {paper["title"] for paper in review["papers"]}
        self.assertIn("Big names or big ideas", titles)
        self.assertIn("Early career setback and future career impact", titles)
        self.assertIn("A Reliable Embedded Paper Title", titles)
        self.assertNotIn("418 434..438", titles)
        self.assertNotIn("Microsoft Word - Manuscript.docx", titles)

    def test_numeric_arxiv_pdf_uses_first_page_title_and_rejects_placeholder_doi(self) -> None:
        review = review_state()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "2306.15774v2.pdf"
            path.write_bytes(b"%PDF-1.4\n%%EOF\n")
            identity = {
                "ok": True,
                "metadata_title": "",
                "metadata_dois": ["10.1145/nnnnnnn.nnnnnnn"],
                "first_page_text": (
                    "Next Steps for Human-Centered Generative AI\n"
                    "Xiang Anthony Chen\nUCLA HCI Research\nABSTRACT\n"
                ),
            }
            with (
                patch("literature.literature_corpus._pdf_identity", return_value=identity),
                patch("literature.literature_corpus._import_saved_annotations", return_value=0),
                patch("literature.literature_corpus.write_review_state"),
                patch("literature.literature_corpus.append_review_event"),
            ):
                index_literature_corpus(review, root)

        paper = review["papers"][0]
        self.assertEqual(paper["title"], "Next Steps for Human-Centered Generative AI")
        self.assertEqual(paper["arxiv_id"], "2306.15774")
        self.assertNotIn("doi", paper)
        self.assertEqual(paper["local_title_source"], "pdf_first_page")

    def test_automatic_zotero_import_collection_is_not_a_corpus_category(self) -> None:
        review = review_state()
        review["papers"] = [
            {
                "id": "P001",
                "title": "Paper One",
                "status": "cite",
                "annotations": [usable_annotation()],
                "literature_categories": ["zotero-import-20260829-230545-790968"],
            }
        ]
        with patch("literature.literature_corpus.write_review_state"):
            assessment = assess_literature_corpus(review)

        self.assertEqual(assessment["categories"], [])
        self.assertEqual(review.get("synthesis_categories", []), [])

    def test_local_title_repair_clears_metadata_from_placeholder_doi_match(self) -> None:
        paper = {
            "title": "Wrong Resolved Paper",
            "authors": ["Wrong Author"],
            "year": "2017",
            "venue": "Wrong Venue",
            "doi": "10.1145/nnnnnnn.nnnnnnn",
            "citation_metadata": {
                "initial_identity": {
                    "type": "doi",
                    "value": "10.1145/nnnnnnn.nnnnnnn",
                },
                "changed_fields": ["title", "authors", "year", "venue"],
            },
        }
        identity = {
            "ok": True,
            "metadata_title": "",
            "first_page_text": (
                "Next Steps for Human-Centered Generative AI\n"
                "Xiang Anthony Chen\nResearch Laboratory\n"
            ),
        }

        changed = refresh_local_pdf_identity(
            paper,
            Path("2306.15774v2.pdf"),
            identity,
        )

        self.assertTrue(changed)
        self.assertEqual(paper["title"], "Next Steps for Human-Centered Generative AI")
        self.assertEqual(paper["arxiv_id"], "2306.15774")
        self.assertNotIn("authors", paper)
        self.assertNotIn("year", paper)
        self.assertNotIn("venue", paper)
        self.assertNotIn("citation_metadata", paper)

    def test_natural_folder_request_and_explicit_path_are_detected(self) -> None:
        prompt = (
            "I collected papers in a folder and need a related work summary "
            "that states the research gap."
        )
        self.assertTrue(likely_literature_folder_request(prompt))
        self.assertFalse(
            likely_literature_folder_request(
                "Find papers about interaction history for a literature review."
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            extracted = extract_literature_folder_path(
                f"Summarize the related work in folder `{directory}`."
            )
            self.assertEqual(extracted.resolve(), Path(directory).resolve())

    def test_corpus_prompt_separates_scope_from_current_contribution(self) -> None:
        self.assertTrue(likely_literature_folder_request(self.CONTRIBUTION_PROMPT))
        framing = extract_corpus_request_framing(self.CONTRIBUTION_PROMPT)
        self.assertEqual(framing["intent"], "synthesize")
        self.assertEqual(framing["workflow_origin"], "corpus_first")
        self.assertEqual(
            framing["source"],
            {"type": "local_folder", "path": "literature_papers"},
        )
        self.assertEqual(
            framing["literature_scope"],
            ["science of science", "impact of science", "science funding"],
        )
        self.assertEqual(framing["desired_output"], "Related Work section")
        self.assertEqual(
            framing["current_contribution"],
            {
                "artifact": "interactive data analysis tool",
                "capabilities": [
                    "analyze multidimensional impacts of science funding",
                    "predict the future impact of recent research grants",
                ],
                "statement": (
                    "developing an interactive data analysis tool for analyzing the "
                    "multidimensional impacts of science funding and predicting the "
                    "future impact of recent research grants"
                ),
                "source_basis": "explicit_user_prompt",
                "epistemic_status": "proposed_contribution",
            },
        )
        self.assertEqual(
            framing["required_evidence"],
            ["paper_judgments", "page_annotations", "researcher_interpretations"],
        )

    def test_corpus_initialization_keeps_contribution_out_of_search_scope(self) -> None:
        framing = extract_corpus_request_framing(self.CONTRIBUTION_PROMPT)
        with (
            patch("literature.literature_review.write_review_state"),
            patch("literature.literature_review.append_review_event"),
            patch("literature.literature_review.sync_literature_session_log"),
        ):
            review = initialize_review(
                self.CONTRIBUTION_PROMPT,
                search_request={
                    "topic": "incorrect broad prompt",
                    "scope_facets": ["incorrect broad prompt"],
                },
                allow_review_replacement=True,
            )
        frame = review["task_state"]["current_frame"]
        self.assertEqual(frame["intent"], "synthesize")
        self.assertEqual(frame["scope_facets"], framing["literature_scope"])
        self.assertEqual(frame["literature_scope"], framing["literature_scope"])
        self.assertEqual(frame["current_contribution"], framing["current_contribution"])
        self.assertNotIn(
            "interactive data analysis tool",
            " ".join(review["search_queries"]).casefold(),
        )

    def test_folder_category_is_exported_to_zotero_bibtex(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "import.bib"
            write_zotero_bibtex_import(
                [
                    {
                        "id": "P001",
                        "title": "Interaction History",
                        "literature_categories": ["Task continuity", "Provenance"],
                    }
                ],
                output,
            )
            text = output.read_text(encoding="utf-8")
        self.assertIn("keywords = {Task continuity, Provenance}", text)

    def test_three_unannotated_papers_route_to_close_reading(self) -> None:
        review = review_state()
        review["workflow_origin"] = "corpus_first"
        review["papers"] = [
            {"id": f"P00{index}", "title": f"Paper {index}", "status": "unread", "annotations": []}
            for index in range(1, 4)
        ]
        with patch("literature.literature_corpus.write_review_state"):
            assessment = assess_literature_corpus(review)
        self.assertEqual(assessment["status"], "partial")
        self.assertEqual(assessment["next_step"], "zotero_or_pdf")
        self.assertIn("page_annotations", assessment["missing_requirements"])

    def test_search_expansion_keeps_folder_and_search_papers_in_scope(self) -> None:
        review = review_state()
        review["workflow_origin"] = "corpus_first"
        review["search_sessions"] = [{"id": "S1", "review_id": review["review_id"]}]
        review["folder_corpora"] = [{"corpus_id": "LCOR-1", "paper_ids": ["P001", "P002"]}]
        review["papers"] = [
            {
                "id": "P001",
                "title": "Folder paper one",
                "provenance": [{"kind": "local_corpus", "review_id": review["review_id"]}],
            },
            {
                "id": "P002",
                "title": "Folder paper two",
                "provenance": [{"kind": "local_corpus", "review_id": review["review_id"]}],
            },
            {
                "id": "P003",
                "title": "Scholar expansion paper",
                "provenance": [{"kind": "search", "review_id": review["review_id"]}],
            },
            {
                "id": "P999",
                "title": "Unrelated historical paper",
                "provenance": [{"kind": "search", "review_id": "R-old"}],
            },
        ]

        self.assertEqual(
            [paper["id"] for paper in current_review_papers(review)],
            ["P001", "P002", "P003"],
        )

    def test_annotated_papers_without_cite_judgments_request_decisions(self) -> None:
        review = review_state()
        review["workflow_origin"] = "corpus_first"
        review["papers"] = [
            {
                "id": f"P00{index}",
                "title": f"Paper {index}",
                "status": "read",
                "annotations": [usable_annotation()],
            }
            for index in range(1, 4)
        ]
        with patch("literature.literature_corpus.write_review_state"):
            assessment = assess_literature_corpus(review)
        self.assertEqual(assessment["next_step"], "citation_decisions")
        self.assertEqual(assessment["missing_requirements"], ["cite_judgments"])

    def test_research_gap_comments_are_optional_for_synthesis(self) -> None:
        review = review_state()
        review["workflow_origin"] = "corpus_first"
        review["papers"] = [
            {
                "id": f"P00{index}",
                "title": f"Paper {index}",
                "status": "cite" if index < 3 else "read",
                "annotations": [usable_annotation()],
            }
            for index in range(1, 4)
        ]
        with patch("literature.literature_corpus.write_review_state"):
            assessment = assess_literature_corpus(review)
        self.assertEqual(assessment["next_step"], "synthesis")
        self.assertEqual(assessment["missing_requirements"], [])
        self.assertTrue(assessment["researcher_comments_optional"])

    def test_current_contribution_comments_are_optional_for_synthesis(self) -> None:
        review = review_state("science funding")
        review["workflow_origin"] = "corpus_first"
        review["current_contribution"] = extract_corpus_request_framing(
            self.CONTRIBUTION_PROMPT
        )["current_contribution"]
        review["papers"] = [
            {
                "id": f"P00{index}",
                "title": f"Paper {index}",
                "status": "cite" if index < 3 else "read",
                "annotations": [usable_annotation()],
            }
            for index in range(1, 4)
        ]
        with patch("literature.literature_corpus.write_review_state"):
            assessment = assess_literature_corpus(review)
        self.assertEqual(assessment["next_step"], "synthesis")
        self.assertEqual(assessment["missing_requirements"], [])
        self.assertTrue(assessment["researcher_comments_optional"])

    def test_large_ready_corpus_offers_synthesis_before_structure(self) -> None:
        review = review_state()
        review["workflow_origin"] = "corpus_first"
        review["papers"] = [
            {
                "id": f"P00{index}",
                "title": f"Continuity Paper {index}",
                "status": "cite" if index < 4 else "read",
                "annotations": [
                    usable_annotation(
                        comment="This differs from our intended gap because it does not preserve cross-tool provenance."
                    )
                ],
            }
            for index in range(1, 7)
        ]
        with patch("literature.literature_corpus.write_review_state"):
            assessment = assess_literature_corpus(review)
        self.assertEqual(assessment["next_step"], "synthesis")

        with patch("literature.literature_corpus.write_review_state"), patch(
            "literature.literature_corpus.append_review_event"
        ):
            assignments = assign_literature_categories(
                review,
                ["Continuity", "Workflow provenance"],
            )
            assessment = assess_literature_corpus(review)
        self.assertEqual(set(assignments), {"Continuity", "Workflow provenance"})
        self.assertEqual(assessment["next_step"], "synthesis")
        self.assertEqual(assessment["status"], "sufficient")

    def test_confirmed_citation_range_immediately_offers_synthesis(self) -> None:
        review = review_state()
        review["workflow_origin"] = "corpus_first"
        assessment = {
            "next_step": "synthesis",
            "status": "sufficient",
        }
        recommendation = {
            "step": "synthesis",
            "reason": "The folder has enough cited, annotated evidence.",
        }
        state = {}
        with (
            patch("cli.assess_literature_corpus", return_value=assessment),
            patch("cli.show_next_step", return_value=recommendation) as show_next,
            patch("cli.interactive_available", return_value=True),
            patch("cli.confirm_action", return_value=True) as confirm,
            patch("cli.command_literature_synthesis") as synthesize,
        ):
            result = cli._continue_after_citation_range(state, review)

        self.assertEqual(result, assessment)
        show_next.assert_called_once_with(review)
        confirm.assert_called_once_with("Write synthesis now?", default=True)
        synthesize.assert_called_once_with(state, [])

    def test_large_corpus_can_delegate_organization_to_the_system(self) -> None:
        review = review_state()
        review["workflow_origin"] = "corpus_first"
        review["corpus_organization_status"] = "llm_infer_during_synthesis"
        review["papers"] = [
            {
                "id": f"P00{index}",
                "title": f"Funding Impact Paper {index}",
                "status": "cite" if index < 4 else "read",
                "annotations": [usable_annotation()],
            }
            for index in range(1, 7)
        ]

        with patch("literature.literature_corpus.write_review_state"):
            assessment = assess_literature_corpus(review)

        self.assertEqual(assessment["next_step"], "synthesis")
        self.assertEqual(assessment["status"], "sufficient")

    def test_confirmed_natural_language_organization_is_saved_before_synthesis(self) -> None:
        review = review_state()
        review["papers"] = [
            {
                "id": f"P00{index}",
                "title": f"Paper {index}",
                "status": "cite",
                "annotations": [usable_annotation()],
            }
            for index in range(1, 7)
        ]
        plan = {
            "sections": [
                {
                    "title": "Impact Measurement",
                    "focus": "Compare multidimensional impact measures.",
                    "paper_ids": ["P001", "P002"],
                },
                {
                    "title": "Future Impact Prediction",
                    "focus": "Contrast methods for predicting downstream outcomes.",
                    "paper_ids": ["P002", "P003"],
                },
            ],
            "rationale": "Move from measurement to prediction.",
            "confidence": 0.91,
            "unassigned_paper_ids": [],
        }
        instruction = (
            "Start with measurement and compare P001 with P002, then discuss "
            "prediction using P002 and P003."
        )
        with (
            patch("cli.interactive_available", return_value=True),
            patch(
                "cli.assess_literature_corpus",
                return_value={"paper_count": 6, "categories": []},
            ),
            patch("cli.choose_action", side_effect=["define", "confirm"]),
            patch("cli.prompt_text", return_value=instruction),
            patch(
                "cli.analyze_literature_organization_with_claude",
                return_value=(plan, "LLM (test)"),
            ) as analyze,
            patch("cli.print_related_work_structure") as structure_view,
            patch("literature.literature_corpus.append_review_event"),
            patch("literature.literature_corpus.write_review_state"),
        ):
            cli._corpus_category_prompt(review)

        analyze.assert_called_once()
        self.assertEqual(
            [paper["id"] for paper in analyze.call_args.args[1]],
            ["P001", "P002", "P003", "P004", "P005", "P006"],
        )
        self.assertEqual(review["corpus_organization_status"], "user_confirmed")
        self.assertEqual(
            [section["name"] for section in review["synthesis_categories"]],
            ["Impact Measurement", "Future Impact Prediction"],
        )
        self.assertEqual(
            review["corpus_organization"]["instruction"],
            instruction,
        )
        structure_view.assert_called_once_with(
            plan,
            {
                paper["id"]: paper
                for paper in review["papers"]
            },
        )

    def test_existing_categories_do_not_skip_current_structure_confirmation(
        self,
    ) -> None:
        review = review_state()
        review["papers"] = [
            {
                "id": f"P00{index}",
                "title": f"Paper {index}",
                "status": "cite",
                "annotations": [usable_annotation()],
            }
            for index in range(1, 7)
        ]
        review["synthesis_categories"] = [
            {
                "name": "Previously Confirmed Theme",
                "focus": "An earlier synthesis focus.",
                "paper_ids": ["P001", "P002"],
            },
            {
                "name": "Earlier Second Theme",
                "focus": "Another earlier focus.",
                "paper_ids": ["P003", "P004"],
            },
        ]
        plan = {
            "sections": [
                {
                    "title": "Current Evidence Theme",
                    "focus": "Reassess the papers in the current citation range.",
                    "paper_ids": ["P001", "P002", "P003"],
                },
                {
                    "title": "Current Comparative Theme",
                    "focus": "Compare the remaining current papers.",
                    "paper_ids": ["P004", "P005", "P006"],
                },
            ],
            "rationale": "This organization reflects the current synthesis.",
            "unassigned_paper_ids": [],
        }

        with (
            patch("cli.interactive_available", return_value=True),
            patch("cli.choose_action", side_effect=["infer", "confirm"]) as choose,
            patch(
                "cli.analyze_literature_organization_with_claude",
                return_value=(plan, "LLM (test)"),
            ) as analyze,
            patch("cli.print_related_work_structure") as structure_view,
            patch("literature.literature_corpus.append_review_event"),
            patch("literature.literature_corpus.write_review_state"),
        ):
            result = cli._corpus_category_prompt(
                review,
                ["P001", "P002", "P003", "P004", "P005", "P006"],
            )

        self.assertTrue(result)
        self.assertEqual(choose.call_count, 2)
        analyze.assert_called_once()
        self.assertIn(
            "previously confirmed organization",
            analyze.call_args.args[0].lower(),
        )
        structure_view.assert_called_once()
        self.assertEqual(
            [item["name"] for item in review["synthesis_categories"]],
            ["Current Evidence Theme", "Current Comparative Theme"],
        )

    def test_natural_language_organization_can_be_revised_before_confirmation(self) -> None:
        review = review_state()
        review["papers"] = [
            {
                "id": f"P00{index}",
                "title": f"Paper {index}",
                "status": "cite",
                "annotations": [usable_annotation()],
            }
            for index in range(1, 7)
        ]
        first_plan = {
            "sections": [
                {"title": "First A", "focus": "A", "paper_ids": ["P001"]},
                {"title": "First B", "focus": "B", "paper_ids": ["P002"]},
            ],
            "rationale": "First proposal.",
            "unassigned_paper_ids": ["P003", "P004", "P005", "P006"],
        }
        revised_plan = {
            "sections": [
                {
                    "title": "Evidence Foundations",
                    "focus": "Establish the evidence base.",
                    "paper_ids": ["P001", "P002", "P003"],
                },
                {
                    "title": "Cross Paper Limitations",
                    "focus": "Compare limitations across the corpus.",
                    "paper_ids": ["P004", "P005", "P006"],
                },
            ],
            "rationale": "Revised proposal.",
            "unassigned_paper_ids": [],
        }
        with (
            patch("cli.interactive_available", return_value=True),
            patch(
                "cli.assess_literature_corpus",
                return_value={"paper_count": 6, "categories": []},
            ),
            patch(
                "cli.choose_action",
                side_effect=["define", "revise", "confirm"],
            ),
            patch(
                "cli.prompt_text",
                side_effect=["Use two generic sections.", "Organize by evidence and limitations."],
            ),
            patch(
                "cli.analyze_literature_organization_with_claude",
                side_effect=[
                    (first_plan, "LLM (test)"),
                    (revised_plan, "LLM (test)"),
                ],
            ) as analyze,
            patch("cli.print_related_work_structure"),
            patch("literature.literature_corpus.append_review_event"),
            patch("literature.literature_corpus.write_review_state"),
        ):
            cli._corpus_category_prompt(review)

        self.assertEqual(analyze.call_count, 2)
        self.assertEqual(
            [section["name"] for section in review["synthesis_categories"]],
            ["Evidence Foundations", "Cross Paper Limitations"],
        )
        self.assertEqual(
            review["corpus_organization"]["instruction"],
            "Organize by evidence and limitations.",
        )

    def test_related_work_structure_view_wraps_without_omitting_content(self) -> None:
        plan = {
            "sections": [
                {
                    "title": "Interactive Prompt Refinement and Augmented Communication",
                    "focus": (
                        "Review iterative and interaction-augmented approaches without "
                        "dropping any part of the proposed analytical focus."
                    ),
                    "paper_ids": ["P005"],
                }
            ],
            "rationale": (
                "Move from existing capabilities through interaction challenges "
                "to the proposed framework without omitting the final positioning."
            ),
            "unassigned_paper_ids": ["P006"],
        }
        papers = {
            "P005": {
                "title": (
                    "A Complete and Deliberately Long Paper Title About Interactive "
                    "Prompt Refinement"
                )
            },
            "P006": {"title": "An Unassigned Paper With Its Full Title"},
        }
        output = io.StringIO()
        with (
            patch("sys.stdout", new=output),
            patch(
                "cli.shutil.get_terminal_size",
                return_value=os.terminal_size((72, 24)),
            ),
        ):
            cli.print_related_work_structure(plan, papers)

        rendered = " ".join(output.getvalue().split())
        self.assertIn(plan["sections"][0]["title"], rendered)
        self.assertIn(plan["sections"][0]["focus"], rendered)
        self.assertIn(papers["P005"]["title"], rendered)
        self.assertIn(papers["P006"]["title"], rendered)
        self.assertIn(plan["rationale"], rendered)
        self.assertNotIn("...", rendered)

    def test_apply_section_plan_keeps_order_focus_and_multiple_membership(self) -> None:
        review = review_state()
        review["papers"] = [
            {"id": "P001", "title": "One"},
            {"id": "P002", "title": "Two"},
        ]
        with (
            patch("literature.literature_corpus.append_review_event"),
            patch("literature.literature_corpus.write_review_state"),
        ):
            assignments = apply_literature_section_plan(
                review,
                [
                    {
                        "title": "Measurement",
                        "focus": "Measure impact.",
                        "paper_ids": ["P001", "P002"],
                    },
                    {
                        "title": "Prediction",
                        "focus": "Predict outcomes.",
                        "paper_ids": ["P002", "unknown"],
                    },
                    {
                        "title": "Unsupported Empty Section",
                        "focus": "This section has no available paper.",
                        "paper_ids": ["unknown"],
                    },
                ],
                instruction="Begin with measurement, then prediction.",
            )

        self.assertEqual(assignments["Prediction"], ["P002"])
        self.assertEqual(
            review["papers"][1]["literature_categories"],
            ["Measurement", "Prediction"],
        )
        self.assertEqual(review["synthesis_categories"][1]["order"], 2)
        self.assertEqual(len(review["synthesis_categories"]), 2)

    def test_confirmed_organization_continues_to_synthesis_offer(self) -> None:
        review = review_state()
        organize = {
            "next_step": "organize_corpus",
            "status": "partial",
        }
        state = {}
        with (
            patch(
                "cli.assess_literature_corpus",
                return_value=organize,
            ),
            patch("cli.show_literature_corpus_assessment"),
            patch("cli.interactive_available", return_value=True),
            patch("cli.confirm_action", return_value=True) as confirm,
            patch("cli.command_literature_synthesis") as synthesize,
        ):
            result = cli.continue_corpus_first_workflow(state, review)

        confirm.assert_called_once_with(
            "Review the synthesis plan before organizing the Related Work?",
            default=True,
        )
        synthesize.assert_called_once_with(state, [])
        self.assertEqual(result, organize)


if __name__ == "__main__":
    unittest.main()
