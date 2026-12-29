from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core.task_semantics import build_task_frame
from literature.evidence_adjudication import ALLOWED_RELATIONS

from literature.literature_review import (
    annotation_evidence_ref,
    annotation_quality_assessment,
    apply_zotero_pdf_annotation_diff,
    append_review_interaction_events,
    build_claim_coverage_matrix,
    build_contradiction_groups,
    build_grounding_selection,
    canonical_paper_url,
    classify_annotation_task_evidence,
    clean_observed_paper_title,
    create_grounding_selection,
    current_review_papers,
    enrich_review_metadata_from_web_events,
    ensure_review_schema,
    extract_review_decisions_from_web_events,
    extract_grounding_scope,
    grounding_scope_facets,
    grounded_review_view,
    initialize_review,
    import_web_observed_papers,
    infer_grounding_task_type,
    interpret_annotation,
    mark_paper,
    paper_from_zotero_bridge_item,
    read_review_state,
    rebuild_interaction_episodes,
    rebuild_semantic_observations,
    recommend_next_step,
    reconcile_unmatched_zotero_annotations,
    scope_phrase_match,
    scholar_result_metadata,
    scoped_review_markdown,
    status_counts,
    upsert_paper,
    write_review_state,
    write_structured_review_artifact,
)
from cli import (
    build_literature_readback,
    build_literature_followup_plan,
    classify_literature_project_request,
    command_literature_revise,
    command_literature_synthesis,
    classify_paper_readback_evidence,
    estimate_query_result_count,
    extract_explicit_literature_venues,
    handle_natural_prompt,
    handle_semantic_external_app_route,
    deterministic_literature_action,
    literature_discovery_kickoff_signal,
    mark_unread_papers_as_read,
    likely_literature_revision_task,
    likely_literature_synthesis_task,
    likely_next_step_request,
    order_queries_by_availability,
    precheck_followup_queries,
    prepare_zotero_judgment_followup,
    synthesis_gap_route_decision,
    synthesis_submission_profile,
    strip_synthesis_submission_directives,
    verify_synthesis_paper_inclusion,
    verified_literature_search_request,
    write_literature_synthesis_selection,
    write_zotero_bibtex_import,
    zotero_judgment_paper_ids,
    zotero_snapshot_review_paper_ids,
)


def annotation(text: str, theme: str, page: int) -> dict:
    return {
        "page": page,
        "type": "Highlight",
        "text": text,
        "bounds": [10, page * 10, 100, page * 10 + 10],
        "interpretation": {
            "themes": [theme],
            "summary": f"Evidence for {theme}: {text}",
        },
    }


def sample_review() -> dict:
    return {
        "review_id": "R-test-grounding",
        "topic": "topic 1 and topic 2",
        "prompt": "review topic 1 and topic 2",
        "current_step": "close_reading",
        "search_queries": [],
        "search_sessions": [],
        "semantic_observations": [],
        "grounding_selections": [],
        "papers": [
            {
                "id": "P001",
                "title": "Topic 1 Provenance Systems",
                "authors": ["Alex Smith"],
                "year": "2025",
                "item_type": "journalArticle",
                "doi": "10.1000/topic1",
                "status": "cite",
                "tags": ["topic-1"],
                "notes": [],
                "annotations": [
                    annotation(
                        "Topic 1 uses workflow provenance and interaction history.",
                        "workflow provenance",
                        1,
                    ),
                    annotation(
                        "Topic 2 appears as unrelated background in the same paper.",
                        "CLI/chat interface",
                        4,
                    ),
                ],
            },
            {
                "id": "P002",
                "title": "Topic 2 Conversational Interfaces",
                "authors": ["Blair Lee"],
                "year": "2024",
                "item_type": "conferencePaper",
                "doi": "10.1000/topic2",
                "status": "cite",
                "tags": ["topic-2"],
                "notes": [],
                "annotations": [
                    annotation(
                        "Topic 2 studies conversational interface behavior.",
                        "CLI/chat interface",
                        2,
                    )
                ],
            },
            {
                "id": "P003",
                "title": "Topic 1 Coding Agents",
                "authors": ["Casey Patel"],
                "year": "2023",
                "item_type": "journalArticle",
                "doi": "10.1000/topic3",
                "status": "reject",
                "tags": ["topic-1"],
                "notes": [],
                "annotations": [
                    annotation(
                        "Topic 1 in a programming-only setting.",
                        "software engineering",
                        3,
                    )
                ],
            },
        ],
    }


class GroundingSelectionTests(unittest.TestCase):
    def test_research_gap_does_not_reroute_related_work_to_search(self) -> None:
        request = (
            "Write a related work section about mixed language and GUI inputs "
            "for the following research gap: prior taxonomies are too coarse."
        )

        self.assertEqual(
            infer_grounding_task_type(request, "related_work"),
            "related_work",
        )

    def test_output_intent_precedes_search_intent(self) -> None:
        request = (
            "Discover relevant interaction papers and write a Related Work "
            "section that synthesizes them."
        )

        self.assertEqual(
            infer_grounding_task_type(request, "followup_search"),
            "related_work",
        )

    def test_explicit_search_request_remains_followup_search(self) -> None:
        self.assertEqual(
            infer_grounding_task_type(
                "Search for more papers about interaction-augmented prompting.",
                "related_work",
            ),
            "followup_search",
        )

    def test_annotation_task_relation_contract_has_three_values(self) -> None:
        self.assertEqual(
            ALLOWED_RELATIONS,
            {"direct", "contextual", "unrelated"},
        )

    def test_annotation_override_rejects_contradictory_as_relation(self) -> None:
        from literature.evidence_adjudication import set_user_override

        with self.assertRaises(ValueError):
            set_user_override(
                {"review_id": "R-test"},
                annotation_id="A001",
                facet="workflow provenance",
                relation="contradictory",
            )

    def test_synthesis_plan_hides_internal_grounding_diagnostics(self) -> None:
        import cli

        selection = {
            "scope": "interaction history",
            "selected_paper_ids": ["P001", "P002"],
            "excluded_paper_ids": [],
            "task_relevant_annotation_count": 3,
            "selected_evidence": [],
            "evidence_sufficiency": {"status": "partial"},
            "submission_profile": {
                "formats": ["markdown"],
                "style": {"label": "Pandoc citations"},
            },
            "claim_coverage_matrix": [
                {"facet": "interaction history", "status": "contextual"}
            ],
        }
        output = io.StringIO()

        with contextlib.redirect_stdout(output):
            cli.render_synthesis_plan(
                selection,
                {"status": "ready"},
                {"status": "completed", "agreement_rate": 0.5},
            )

        rendered = output.getvalue()
        self.assertIn("Related Work Plan", rendered)
        self.assertIn("3 relevant highlight(s)", rendered)
        self.assertNotIn("Claim Coverage Matrix", rendered)
        self.assertNotIn("Adjudication", rendered)

    def test_synthesis_plan_separates_citation_range_from_direct_evidence(self) -> None:
        import cli

        citation_ids = [f"P{index:03d}" for index in range(1, 9)]
        direct_ids = citation_ids[:3]
        contextual_ids = citation_ids[3:6]
        unrelated_ids = citation_ids[6:]
        selection = {
            "scope": "scientific figure quality",
            "selected_paper_ids": [*direct_ids, *contextual_ids],
            "citation_range_paper_ids": citation_ids,
            "direct_paper_ids": direct_ids,
            "contextual_paper_ids": contextual_ids,
            "excluded_paper_ids": [],
            "task_relevant_annotation_count": 13,
            "selected_evidence": [],
            "evidence_sufficiency": {"status": "partial"},
            "submission_profile": {},
            "excluded": [
                {
                    "paper_id": paper_id,
                    "reason": "annotation evidence does not match the current task scope",
                }
                for paper_id in unrelated_ids
            ],
        }
        panel_rows = []
        coverage_tables = []
        with (
            patch.object(
                cli,
                "render_compact_panel",
                side_effect=lambda _title, rows, **_kwargs: panel_rows.extend(rows),
            ),
            patch.object(
                cli,
                "print_compact_table",
                side_effect=lambda title, headers, rows, _style, **kwargs: coverage_tables.append(
                    (title, headers, rows, kwargs)
                ),
            ),
        ):
            cli.render_synthesis_plan(selection, {"status": "ready"}, {})

        values = {label: value for label, value in panel_rows}
        self.assertEqual(
            values["System-determined cited papers"],
            "6 papers · " + ", ".join([*direct_ids, *contextual_ids]),
        )
        self.assertEqual(
            values["Direct evidence papers"],
            "3 papers · " + ", ".join(direct_ids),
        )
        self.assertEqual(
            values["Contextual evidence papers"],
            "3 papers · " + ", ".join(contextual_ids),
        )
        self.assertEqual(
            values["Unrelated papers"],
            "2 papers · " + ", ".join(unrelated_ids),
        )
        self.assertEqual(coverage_tables[0][0], "Paper Evidence Review")
        self.assertTrue(coverage_tables[0][3]["wrap_last_column"])
        self.assertEqual(
            [row[0] for row in coverage_tables[0][2]],
            [*contextual_ids, *unrelated_ids],
        )
        self.assertTrue(
            all(
                "does not match" in row[2]
                for row in coverage_tables[0][2]
                if row[0] in unrelated_ids
            )
        )

    def test_paper_evidence_review_wraps_without_omitting_reason(self) -> None:
        import cli

        reason = (
            "Explicitly included paper with meaningful annotation evidence, "
            "but the evidence does not directly match the current task scope."
        )
        output = io.StringIO()
        with (
            patch.object(cli.shutil, "get_terminal_size", return_value=os.terminal_size((72, 24))),
            contextlib.redirect_stdout(output),
        ):
            cli.print_compact_table(
                "Paper Evidence Review",
                ["Paper", "Relation", "Evidence-based reason"],
                [["P011", "unrelated", reason]],
                wrap_last_column=True,
            )

        rendered = output.getvalue()
        self.assertNotIn("...", rendered)
        for word in reason.split():
            self.assertIn(word, rendered)

    def test_synthesis_plan_shows_all_evidence_and_metadata_gaps(self) -> None:
        import cli

        selection = {
            "scope": "interaction history and workflow provenance",
            "selected_paper_ids": ["P001", "P002"],
            "excluded_paper_ids": [],
            "task_relevant_annotation_count": 2,
            "selected_evidence": [],
            "unresolved_scope_facets": [
                "workflow provenance",
                "coordination",
                "human-AI collaboration",
                "task resumption",
            ],
            "evidence_sufficiency": {"status": "insufficient"},
            "submission_profile": {
                "formats": ["markdown"],
                "style": {"label": "Pandoc citations"},
            },
        }
        metadata = {
            "status": "blocked",
            "records": [
                {
                    "paper_id": "P001",
                    "status": "incomplete",
                    "issues": ["truncated authors"],
                    "required_fields": {},
                }
            ],
        }
        captured_rows = []
        with patch.object(
            cli,
            "render_compact_panel",
            side_effect=lambda _title, rows, **_kwargs: captured_rows.extend(rows),
        ):
            cli.render_synthesis_plan(selection, metadata, {})

        values = {label: value for label, value in captured_rows}
        readiness = values["Readiness"]
        self.assertIn("workflow provenance", readiness)
        self.assertIn("human-AI collaboration", readiness)
        self.assertIn("task resumption", readiness)
        self.assertIn("P001 (truncated authors)", readiness)
        self.assertNotIn("Still needed", values)

    def test_synthesis_plan_keeps_theme_and_gap_values_on_single_records(self) -> None:
        import cli

        selection = {
            "scope": "science funding",
            "selected_paper_ids": ["P001", "P002"],
            "selected_evidence": [],
            "task_relevant_annotation_count": 4,
            "requested_synthesis_themes": [
                {
                    "name": "Measuring scientific and funding impact",
                },
                {
                    "name": "Predicting downstream research outcomes",
                },
            ],
            "research_gap_targets": [
                {
                    "statement": (
                        "Existing work provides limited integration with "
                        "interactive analysis."
                    )
                }
            ],
            "evidence_sufficiency": {"status": "partial"},
            "submission_profile": {},
        }
        captured_rows = []
        with patch.object(
            cli,
            "render_compact_panel",
            side_effect=lambda _title, rows, **_kwargs: captured_rows.extend(rows),
        ):
            cli.render_synthesis_plan(selection, {"status": "ready"}, {})

        values = {label: value for label, value in captured_rows}
        self.assertNotIn("\n", values["Required themes"])
        self.assertNotIn("\n", values["Proposed gap"])

    def test_metadata_blocked_plan_offers_incomplete_metadata_generation(self) -> None:
        import cli

        selection = {
            "scope": "interaction history",
            "selected_paper_ids": ["P001"],
            "excluded_paper_ids": [],
            "selected_evidence": [],
            "evidence_sufficiency": {"status": "partial"},
            "submission_profile": {},
        }
        metadata = {"status": "blocked", "records": []}
        with (
            patch.object(cli, "interactive_available", return_value=True),
            patch.object(cli, "render_synthesis_plan"),
            patch.object(
                cli,
                "choose_action",
                return_value="generate",
            ) as choose,
        ):
            action, _request = cli.confirm_synthesis_plan(
                {}, selection, metadata, {"uncertain": []}
            )

        labels = [label for label, _value in choose.call_args.args[1]]
        self.assertEqual(action, "generate")
        self.assertIn("Retry citation details", labels)
        self.assertIn(
            "Continue with this plan "
            "(reference list may have missing citation fields)",
            labels,
        )
        self.assertNotIn("Exclude papers with incomplete citation details", labels)
        self.assertEqual(choose.call_args.kwargs["default"], "generate")

    def test_noninteractive_metadata_warning_never_blocks_related_work(self) -> None:
        import cli

        selection = {
            "scope": "interaction history",
            "request": "write related work about interaction history",
            "selected_paper_ids": ["P001", "P002"],
            "excluded_paper_ids": [],
            "selected_evidence": [],
            "negative_constraints": ["programming-only agents"],
            "evidence_sufficiency": {"status": "partial"},
            "submission_profile": {},
        }
        metadata = {
            "status": "blocked",
            "records": [
                {"paper_id": "P001", "status": "incomplete"},
                {"paper_id": "P002", "status": "verified"},
            ],
        }
        with patch.object(cli, "interactive_available", return_value=False):
            action, request = cli.confirm_synthesis_plan(
                {}, selection, metadata, {"uncertain": []}
            )

        self.assertEqual(action, "generate")
        self.assertIsNone(request)

    def test_zotero_replaces_abbreviated_citation_metadata(self) -> None:
        review = ensure_review_schema(
            {
                "review_id": "R-zotero-metadata",
                "papers": [
                    {
                        "id": "P001",
                        "title": "Interaction History",
                        "authors": ["A Smith", "T Jones…"],
                        "year": "2025",
                        "venue": "Proceedings of …",
                        "review_ids": ["R-zotero-metadata"],
                    }
                ],
            }
        )
        upsert_paper(
            review,
            {
                "title": "Interaction History",
                "authors": ["Alex Smith", "Taylor Jones"],
                "year": "2025",
                "venue": "CHI Conference Proceedings",
                "zotero_item_id": 42,
            },
            source="zotero_live_db_snapshot",
        )

        paper = review["papers"][0]
        self.assertEqual(paper["authors"], ["Alex Smith", "Taylor Jones"])
        self.assertEqual(paper["venue"], "CHI Conference Proceedings")

    def test_uncertain_evidence_shows_paper_page_quote_and_recommendation(self) -> None:
        import cli

        review = ensure_review_schema(
            {
                "review_id": "R-uncertain",
                "papers": [
                    {
                        "id": "P001",
                        "title": "Interaction History Systems",
                        "review_ids": ["R-uncertain"],
                        "annotations": [
                            {
                                "zotero_annotation_key": "ANN-1",
                                "page": "7",
                                "text": "The system restores prior task context after interruption.",
                            }
                        ],
                    }
                ],
            }
        )
        uncertain = [
            {
                "annotation_id": "ANN-1",
                "facet": "workflow provenance",
                "relation": "contextual",
                "confidence": 0.71,
                "rationale": "The passage supports continuity but not provenance directly.",
            }
        ]
        with (
            patch.object(cli, "render_compact_panel") as render,
            patch.object(cli, "choose_action", return_value="continue") as choose,
        ):
            changed = cli.review_uncertain_evidence(review, uncertain)

        rows = dict(render.call_args.args[1])
        labels = [label for label, _value in choose.call_args.args[1]]
        self.assertFalse(changed)
        self.assertIn("P001", rows["Paper"])
        self.assertEqual(rows["Page"], "7")
        self.assertIn("restores prior task context", rows["Highlight"])
        self.assertEqual(
            rows["Recommendation"],
            "Mark as contextual (system conf. -> 0.71)",
        )
        self.assertIn("Finish evidence review", labels)
        self.assertNotIn("Mark as contextual", labels)
        self.assertNotIn("Mark as contradictory", labels)
        self.assertIn("Stop evidence review", labels)

    def test_uncertain_evidence_can_stop_without_reviewing_remaining_items(self) -> None:
        import cli

        review = ensure_review_schema(
            {
                "review_id": "R-stop-review",
                "papers": [],
            }
        )
        uncertain = [
            {
                "annotation_id": "ANN-1",
                "facet": "workflow provenance",
                "relation": "unrelated",
                "confidence": 0.751,
            },
            {
                "annotation_id": "ANN-2",
                "facet": "coordination",
                "relation": "contextual",
                "confidence": 0.62,
            },
        ]
        with (
            patch.object(cli, "render_compact_panel") as render,
            patch.object(cli, "choose_action", return_value="stop") as choose,
        ):
            changed = cli.review_uncertain_evidence(review, uncertain)

        labels = [label for label, _value in choose.call_args.args[1]]
        rows = dict(render.call_args.args[1])
        self.assertFalse(changed)
        self.assertEqual(choose.call_count, 1)
        self.assertIn("1 remaining", labels[0])
        self.assertNotIn("Mark as unrelated", labels)
        self.assertEqual(
            rows["Recommendation"],
            "Mark as unrelated (system conf. -> 0.751)",
        )

    def test_annotation_observation_links_only_annotation_reading_events(self) -> None:
        review = ensure_review_schema(
            {
                "review_id": "R-provenance",
                "papers": [
                    {
                        "id": "P001",
                        "title": "Interaction History Systems",
                        "zotero_item_id": 10,
                        "status": "cite",
                        "review_ids": ["R-provenance"],
                        "annotations": [
                            {
                                "zotero_annotation_key": "ANN-1",
                                "page": "3",
                                "text": "Interaction history restores prior task context.",
                            }
                        ],
                    }
                ],
            }
        )
        events = [
            {
                "event_id": f"E-import-{index}",
                "timestamp": f"2026-08-22T10:00:{index:02d}",
                "action": "collection_changed",
                "source": "zotero",
                "payload": {"paper_id": "P001"},
            }
            for index in range(20)
        ]
        events.append(
            {
                "event_id": "E-annotation",
                "timestamp": "2026-08-22T10:01:00",
                "action": "annotation_added",
                "source": "zotero_pdf",
                "payload": {
                    "annotation": {
                        "zotero_annotation_key": "ANN-1",
                        "zotero_parent_item_id": 10,
                    }
                },
            }
        )

        with patch("literature.literature_review.read_review_interaction_events", return_value=events):
            rebuild_interaction_episodes(review)
            observations = rebuild_semantic_observations(review, persist=False)

        annotation_observation = next(
            item for item in observations if item.get("evidence_refs")
        )
        self.assertEqual(annotation_observation["event_ids"], ["E-annotation"])
        self.assertEqual(len(annotation_observation["episode_ids"]), 1)

    def test_annotation_quote_and_comment_have_separate_evidence_roles(self) -> None:
        evidence = {
            "page": "7",
            "type": "1",
            "text": "The interface restores prior actions when users resume a task.",
            "comment": "Use this to motivate our continuity argument.",
        }

        quality = annotation_quality_assessment(evidence)
        reference = annotation_evidence_ref(evidence, "P001")

        self.assertEqual(reference["quoted_text"], evidence["text"])
        self.assertEqual(reference["text"], evidence["text"])
        self.assertEqual(reference["user_comment"], evidence["comment"])
        self.assertNotIn(evidence["comment"], reference["text"])
        self.assertEqual(quality["annotation_type"], "highlight")
        self.assertTrue(quality["usable_page_evidence"])

    def test_comment_only_note_is_not_direct_paper_evidence(self) -> None:
        quality = annotation_quality_assessment(
            {
                "page": "3",
                "type": "2",
                "comment": "This is an important limitation for our study design.",
            }
        )

        self.assertFalse(quality["meaningful"])
        self.assertTrue(quality["comment_meaningful"])
        self.assertFalse(quality["usable_page_evidence"])

    def test_zotero_bridge_item_type_is_preserved(self) -> None:
        paper = paper_from_zotero_bridge_item(
            {
                "title": "A Journal Paper",
                "item_type": "journalArticle",
            }
        )

        self.assertEqual(paper["item_type"], "journalArticle")

    def test_synthesis_plan_uses_coverage_matrix_as_readiness_source(self) -> None:
        import cli

        selection = {
            "scope": "human-AI collaboration",
            "selected_paper_ids": ["P002", "P004"],
            "excluded_paper_ids": [],
            "task_relevant_annotation_count": 2,
            "selected_evidence": [],
            "unresolved_scope_facets": ["human-AI collaboration"],
            "claim_coverage_matrix": [
                {
                    "facet": "human-AI collaboration",
                    "status": "direct",
                    "direct_paper_ids": ["P002", "P004"],
                }
            ],
            "evidence_sufficiency": {"status": "sufficient"},
            "submission_profile": {
                "formats": ["markdown"],
                "style": {"label": "Pandoc citations"},
            },
        }
        output = io.StringIO()

        with contextlib.redirect_stdout(output):
            cli.render_synthesis_plan(selection, {"status": "ready"}, {})

        rendered = output.getvalue()
        self.assertIn("Evidence ready", rendered)
        self.assertNotIn("Needs evidence", rendered)

    def test_unmatched_annotation_reconciles_by_doi_with_bounded_retry(self) -> None:
        review = {
            "papers": [
                {
                    "id": "P001",
                    "title": "Interaction History",
                    "doi": "10.1000/history",
                    "annotations": [],
                }
            ],
            "unmatched_zotero_pdf_annotations": [
                {
                    "zotero_annotation_key": "ANN-1",
                    "zotero_parent_doi": "10.1000/history",
                    "page": "4",
                    "type": "1",
                    "text": "Prior activity supports task resumption across sessions.",
                }
            ],
        }

        result = reconcile_unmatched_zotero_annotations(
            review,
            max_items=5,
            time_budget_seconds=0.2,
        )

        self.assertEqual(result["matched"], 1)
        self.assertLessEqual(result["elapsed_ms"], 250)
        self.assertEqual(review["unmatched_zotero_pdf_annotations"], [])
        self.assertTrue(review["papers"][0]["annotations"][0]["reconciled_from_unmatched"])

    def test_annotation_update_retains_revision_lineage(self) -> None:
        review = {
            "papers": [
                {
                    "id": "P001",
                    "title": "Interaction History",
                    "zotero_item_id": 10,
                    "annotations": [],
                }
            ]
        }
        before = {
            "zotero_annotation_key": "ANN-1",
            "zotero_parent_item_id": 10,
            "page": "2",
            "type": "1",
            "text": "Earlier quote about continuity and task resumption.",
            "comment": "Initial note",
        }
        after = {**before, "comment": "Revised note"}
        with (
            patch("literature.literature_review.write_review_state"),
            patch("literature.literature_review.append_review_event"),
            patch("literature.literature_review.append_review_interaction_events"),
        ):
            apply_zotero_pdf_annotation_diff(review, {"added": [before]})
            apply_zotero_pdf_annotation_diff(
                review,
                {"updated": [{"before": before, "after": after}]},
            )

        stored = review["papers"][0]["annotations"][0]
        self.assertEqual(stored["revision"], 2)
        self.assertEqual(stored["user_comment"], "Revised note")
        self.assertIn("ANN-1:r1", stored["supersedes"])
        self.assertEqual(stored["revision_lineage"][0]["user_comment"], "Initial note")

    def test_scope_facets_split_compound_request_into_atomic_concepts(self) -> None:
        facets = grounding_scope_facets(
            "interaction systems and workflow provenance support continuity, "
            "coordination, and task resumption in human-AI collaboration"
        )

        self.assertEqual(
            facets,
            [
                "interaction systems",
                "workflow provenance",
                "task continuity",
                "coordination",
                "task resumption",
                "human-AI collaboration",
            ],
        )
        self.assertEqual(
            grounding_scope_facets(
                "workflow provenance, task resumption, and institutional trust"
            ),
            ["workflow provenance", "task resumption", "institutional trust"],
        )

    def test_scope_facets_preserve_cli_chat_with_human_ai_collaboration(self) -> None:
        self.assertEqual(
            grounding_scope_facets(
                "CLI/chat as a central communication layer for human-AI collaboration"
            ),
            ["CLI/chat interfaces", "human-AI collaboration"],
        )

    def test_long_synthesis_scope_does_not_create_partial_word_facets(self) -> None:
        review = sample_review()
        scope = (
            "interaction history and workflow provenance and continuity and "
            "coordination and human-AI collaboration and CLI/chat interfaces and "
            "existing app handoff and task resumption and conversational interface "
            "and non-programming workflows"
        )
        request = f"write a structured literature review about {scope}"

        extracted = extract_grounding_scope(request, review)
        facets = grounding_scope_facets(extracted)

        self.assertEqual(extracted, scope)
        self.assertIn("existing app handoff", facets)
        self.assertNotIn("existi", facets)
        self.assertNotIn("...", extracted)

    def test_annotation_themes_require_concepts_or_strong_anchors(self) -> None:
        interpretation = interpret_annotation(
            {
                "text": (
                    "The W3C PROV representation records entities, activities, and "
                    "agents to preserve workflow provenance across executions."
                )
            }
        )

        self.assertIn("workflow provenance", interpretation["themes"])
        self.assertNotIn("CLI/chat interface", interpretation["themes"])
        self.assertNotIn("existing GUI/app handoff", interpretation["themes"])
        self.assertEqual(interpretation["evidence_kind"], "mechanism_or_concept")
        self.assertIn("W3C PROV", interpretation["claim_candidate"])
        self.assertTrue(interpretation["scope_limit"])

        agentic_workflow = interpret_annotation(
            {
                "text": (
                    "Agentic workflows integrate autonomous AI agents into complex, "
                    "multi-step scientific processes. The agents interpret data and "
                    "adaptively steer workflow execution while provenance records "
                    "how each process was performed through an agent-client architecture."
                )
            }
        )
        self.assertIn("workflow provenance", agentic_workflow["themes"])
        self.assertNotIn("CLI/chat interface", agentic_workflow["themes"])
        self.assertNotIn("existing GUI/app handoff", agentic_workflow["themes"])

    def test_coverage_uses_only_selected_highlights_with_a_matching_facet(self) -> None:
        facets = ["power consumption", "durability", "maintenance"]
        observation = {
            "observation_id": "O1", "paper_id": "P1",
            "evidence_refs": [{"annotation_id": key} for key in ("A", "B", "C")],
            "annotation_task_evidence": [
                {"annotation_id": "A", "facet_relations": [
                    {"facet": facets[0], "relation": "direct", "stance": "supports"},
                    {"facet": facets[1], "relation": "unrelated"},
                ]},
                {"annotation_id": "B", "facet_relations": [
                    {"facet": facets[0], "relation": "direct", "stance": "contradicts"},
                    {"facet": facets[1], "relation": "contextual"},
                ]},
                {"annotation_id": "C", "facet_relations": [
                    {"facet": facets[1], "relation": "direct"},
                ]},
                {"annotation_id": "filtered-out", "facet_relations": [
                    {"facet": facets[2], "relation": "direct"},
                ]},
            ],
        }
        power, durability, maintenance = build_claim_coverage_matrix(facets, [observation])
        self.assertEqual((power["status"], power["annotation_ids"]), ("contested", ["A", "B"]))
        conflict, = build_contradiction_groups([power], [observation])
        self.assertEqual(conflict["support_annotation_ids"], ["A"])
        self.assertEqual(conflict["contradiction_annotation_ids"], ["B"])
        self.assertEqual(durability["annotation_ids"], ["B", "C"])
        self.assertEqual([link["relation"] for link in durability["annotation_relations"]],
                         ["contextual", "direct"])
        self.assertEqual((maintenance["status"], maintenance["observation_ids"]), ("uncovered", []))
        legacy = {**observation, "annotation_task_evidence": [], "task_relation": "direct",
                  "direct_scope_facets": [facets[0]]}
        row = build_claim_coverage_matrix(facets, [legacy])[0]
        self.assertEqual(row["direct_paper_ids"], ["P1"])
        self.assertEqual(row["annotation_ids"], [])

    def test_writing_directives_do_not_become_evidence_questions(self) -> None:
        request = ("Write a review about ceramic coatings. Explain what the evidence shows "
                   "about durability and thermal stability, and cite each source next to the claim "
                   "it supports. Use 80–110 words., include papers P001")
        selection = build_grounding_selection(sample_review(), request)
        self.assertEqual([row["facet"] for row in selection["claim_coverage_matrix"]],
                         ["durability", "thermal stability"])
        self.assertEqual(selection["request"], request)
        self.assertFalse(any("words" in item for item in selection["positive_constraints"]))

    def test_claim_coverage_keeps_support_and_contradiction_separate(self) -> None:
        matrix = build_claim_coverage_matrix(
            ["workflow provenance"],
            [
                {
                    "observation_id": "O1",
                    "paper_id": "P001",
                    "task_relation": "direct",
                    "direct_scope_facets": ["workflow provenance"],
                    "evidence_refs": [{"annotation_id": "A1"}],
                },
                {
                    "observation_id": "O2",
                    "paper_id": "P002",
                    "task_relation": "direct",
                    "task_stance": "contradicts",
                    "direct_scope_facets": ["workflow provenance"],
                    "evidence_refs": [{"annotation_id": "A2"}],
                },
            ],
        )

        self.assertEqual(matrix[0]["status"], "contested")
        self.assertEqual(matrix[0]["direct_paper_ids"], ["P001"])
        self.assertEqual(matrix[0]["contradictory_paper_ids"], ["P002"])

    def setUp(self) -> None:
        self.previous_cwd = Path.cwd()
        self.temp_dir = tempfile.TemporaryDirectory()
        os.chdir(self.temp_dir.name)
        organization = patch("cli._corpus_category_prompt", return_value=True)
        organization.start()
        self.addCleanup(organization.stop)

    def tearDown(self) -> None:
        os.chdir(self.previous_cwd)
        self.temp_dir.cleanup()

    def test_openreview_identity_query_survives_url_canonicalization(self) -> None:
        self.assertEqual(
            canonical_paper_url(
                "https://openreview.net/pdf?id=Cud70RDrq1&utm_source=scholar"
            ),
            "https://openreview.net/pdf?id=Cud70RDrq1",
        )

    def test_observed_title_removes_queue_button_text(self) -> None:
        self.assertEqual(
            clean_observed_paper_title(
                "[PDF] Collective attention in human-AI teamsImport to Zotero"
            ),
            "Collective attention in human-AI teams",
        )

    def test_upsert_repairs_ui_title_and_identity_bearing_url(self) -> None:
        review = initialize_review("human-AI teams")
        paper, _ = upsert_paper(
            review,
            {
                "title": "Collective attention in human-AI teamsImport to Zotero",
                "url": "https://openreview.net/pdf",
                "pdf_url": "https://openreview.net/pdf",
            },
            source="test",
        )

        updated, created = upsert_paper(
            review,
            {
                "title": "Collective attention in human-AI teams",
                "url": "https://openreview.net/pdf?id=Cud70RDrq1",
                "pdf_url": "https://openreview.net/pdf?id=Cud70RDrq1",
            },
            source="web_observed",
        )

        self.assertFalse(created)
        self.assertEqual(updated["id"], paper["id"])
        self.assertEqual(updated["title"], "Collective attention in human-AI teams")
        self.assertEqual(
            updated["pdf_url"],
            "https://openreview.net/pdf?id=Cud70RDrq1",
        )

    def test_focused_request_selects_only_matching_non_rejected_evidence(self) -> None:
        review = sample_review()
        selection = build_grounding_selection(
            review,
            "write related work only about topic 1",
        )

        self.assertEqual(selection["scope"], "topic 1")
        self.assertEqual(selection["selected_paper_ids"], ["P001"])
        self.assertNotIn("P002", selection["selected_paper_ids"])
        self.assertNotIn("P003", selection["selected_paper_ids"])
        pipeline = review["grounding_pipeline_runs"][-1]
        self.assertEqual(pipeline["pipeline_id"], selection["grounding_pipeline_id"])
        self.assertEqual(
            [stage["stage"] for stage in pipeline["stages"]],
            [
                "task_frame",
                "task_evidence_relations",
                "grounding_selection",
                "sufficiency_and_evidence_package",
            ],
        )
        excluded = {item["paper_id"]: item["reason"] for item in selection["excluded"]}
        self.assertIn("meaningful annotation evidence", excluded["P002"])
        self.assertEqual(excluded["P003"], "paper is marked reject")

    def test_natural_language_variants_trigger_literature_synthesis(self) -> None:
        self.assertTrue(
            likely_literature_synthesis_task(
                "帮我写一下 related work 关于 interaction history"
            )
        )
        self.assertTrue(
            likely_literature_synthesis_task("请基于我的标注生成文献综述")
        )
        self.assertTrue(
            likely_literature_synthesis_task(
                "draft a section comparing P001 and P004"
            )
        )
        self.assertFalse(
            likely_literature_synthesis_task(
                "find more papers about interaction history"
            )
        )

    def test_next_step_intent_accepts_equivalent_english_phrasings(self) -> None:
        prompts = [
            "What should I do next?",
            "what should do next",
            "What do I do now?",
            "What comes next?",
            "Where do I go from here?",
            "How should I proceed?",
            "How can we move forward from here?",
            "Suggest the next action.",
            "Please tell me what to do next.",
            "What should my next step be?",
            "Could you advise me on how to move forward from here?",
            "I am unsure how to continue from here.",
            "What would you recommend I work on now?",
            "next step",
        ]

        for prompt in prompts:
            with self.subTest(prompt=prompt):
                self.assertTrue(likely_next_step_request(prompt))
                self.assertEqual(
                    deterministic_literature_action(prompt)["action"],
                    "next",
                )

        for prompt in (
            "Open the next paper",
            "Run the next search query",
            "Revise the next section",
            "What is discussed in the next section?",
        ):
            with self.subTest(prompt=prompt):
                self.assertFalse(likely_next_step_request(prompt))

    def test_next_step_variants_dispatch_recommendation(self) -> None:
        review = sample_review()
        decision = {
            "task_frame": {
                "domain": "literature_review",
                "intent": "followup",
            },
            "route": "internal",
            "need": "not_needed",
            "confidence": 0.95,
        }
        prompts = [
            "what should do next",
            "What do I do now?",
            "Where do we go from here?",
            "How should I proceed?",
            "Recommend my next step.",
        ]
        state = {"events": [], "decisions": [], "route_decisions": []}

        with (
            patch("cli.resolve_gephi_case_request", return_value=None),
            patch("cli.read_active_gephi_session", return_value=None),
            patch("cli.read_review_state", return_value=review),
            patch("cli.semantic_external_app_decision", return_value=decision),
            patch(
                "cli.analyze_literature_action_with_claude",
                return_value=({"action": "unknown", "confidence": 0.0}, "test"),
            ),
            patch("cli.command_literature_next") as next_step,
            patch("cli.record_semantic_route_decision"),
        ):
            for prompt in prompts:
                handle_natural_prompt(state, prompt)

        self.assertEqual(next_step.call_count, len(prompts))

    def test_natural_language_variants_identify_existing_synthesis_revision(self) -> None:
        artifact = Path(self.temp_dir.name) / "related-work.md"
        artifact.write_text("# Related Work\n", encoding="utf-8")
        review = sample_review()
        review["grounding_selections"] = [
            {
                "id": "G-revision-intent",
                "artifact_path": str(artifact),
                "academic_writer": {"prose_completed": True},
            }
        ]
        prompts = [
            "Revise the Related Work so the opening is shorter.",
            "Please make the comparison between the two approaches clearer.",
            "The current draft is too repetitive; remove repetition.",
            "Rewrite the second subsection in a more concise style.",
            "I am not satisfied with the flow of the latest output. Improve it.",
            "Tighten this paragraph without changing its claims.",
            "The opening could be shorter and the tone should be more formal.",
            "The comparison needs to be stronger.",
        ]

        for prompt in prompts:
            with self.subTest(prompt=prompt):
                self.assertTrue(likely_literature_revision_task(prompt, review))
        self.assertFalse(
            likely_literature_revision_task(
                "Revise the search queries to include CSCW papers.",
                review,
            )
        )

    def test_natural_language_revision_variants_dispatch_revision_executor(self) -> None:
        artifact = Path(self.temp_dir.name) / "related-work.md"
        artifact.write_text("# Related Work\n", encoding="utf-8")
        review = sample_review()
        review["grounding_selections"] = [
            {
                "id": "G-revision-routing",
                "artifact_path": str(artifact),
                "academic_writer": {"prose_completed": True},
            }
        ]
        write_review_state(review)
        prompts = [
            "Revise the Related Work so the opening is shorter.",
            "Make the comparison clearer but keep all existing claims.",
            "The current draft is too repetitive; remove repetition.",
            "Rewrite the second subsection more concisely.",
            "I am not satisfied with the flow of the latest output. Improve it.",
            "The opening could be shorter and the tone should be more formal.",
            "The comparison needs to be stronger.",
        ]
        decision = {
            "task_frame": {
                "domain": "literature_review",
                "intent": "followup",
            },
            "route": "internal",
            "need": "not_needed",
            "confidence": 0.95,
        }
        state = {"events": [], "decisions": [], "route_decisions": []}

        with (
            patch("cli.resolve_gephi_case_request", return_value=None),
            patch("cli.read_active_gephi_session", return_value=None),
            patch("cli.read_review_state", return_value=review),
            patch("cli.semantic_external_app_decision", return_value=decision),
            patch(
                "cli.analyze_literature_action_with_claude",
                return_value=({"action": "unknown", "confidence": 0.0}, "test"),
            ),
            patch("cli.command_literature_revise") as revise,
            patch("cli.record_semantic_route_decision"),
        ):
            for prompt in prompts:
                handle_natural_prompt(state, prompt)

        self.assertEqual(revise.call_count, len(prompts))
        self.assertEqual(
            [call.args[1] for call in revise.call_args_list],
            [[prompt] for prompt in prompts],
        )

    def test_starting_review_prompt_does_not_trigger_synthesis(self) -> None:
        prompt = (
            "I am starting a literature review about how interaction history and "
            "workflow provenance support continuity and task resumption in human-AI "
            "collaboration. Focus on work since 2020 and exclude programming-only agents."
        )

        self.assertTrue(literature_discovery_kickoff_signal(prompt))
        self.assertFalse(likely_literature_synthesis_task(prompt))

    def test_submission_profile_is_inferred_from_natural_language(self) -> None:
        profile = synthesis_submission_profile(
            "write related work about interaction history in APA style "
            "as a Word document and LaTeX output"
        )

        self.assertEqual(profile["style"]["base_style"], "apa")
        self.assertEqual(profile["formats"], ["markdown", "docx", "latex"])
        self.assertEqual(
            strip_synthesis_submission_directives(profile["original_request"]),
            "write related work about interaction history",
        )

    def test_scholar_result_metadata_recovers_citation_fields(self) -> None:
        title = (
            "The User-In-Context Framework: Understanding Variation in How "
            "Users Respond to AI Chatbots"
        )
        nearby = (
            f"Import to Zotero | {title} RA Fabes, CL Martin, P Costanzo - "
            "arXiv preprint arXiv:2607.04547, 2026 - arxiv.org … Save Cite"
        )

        metadata = scholar_result_metadata(title, nearby)

        self.assertEqual(
            metadata["authors"],
            ["RA Fabes", "CL Martin", "P Costanzo"],
        )
        self.assertEqual(metadata["year"], "2026")
        self.assertEqual(metadata["venue"], "arXiv preprint arXiv:2607.04547")
        self.assertEqual(metadata["arxiv_id"], "2607.04547")
        self.assertEqual(metadata["item_type"], "preprint")

    def test_scholar_result_metadata_ignores_injected_queue_button_text(self) -> None:
        title = "Workflow Provenance for Human AI Collaboration"
        nearby = (
            f"{title} Import to Zotero R Souza, A Gueroudji - "
            "Proceedings of Example HCI, 2025 - example.org"
        )

        metadata = scholar_result_metadata(title, nearby)

        self.assertEqual(metadata["authors"], ["R Souza", "A Gueroudji"])
        self.assertNotIn("Import to Zotero", " ".join(metadata["authors"]))

    def test_browser_queue_remove_cancels_pending_zotero_import(self) -> None:
        url = "https://example.org/paper.pdf"
        add_event = {
            "type": "literature_review_decision",
            "decision": "unread",
            "paper_title": "A Queue-Tested Paper",
            "href": url,
            "timestamp": "2026-08-10T10:00:00",
        }
        remove_event = {
            "type": "literature_review_decision",
            "decision": "remove_from_queue",
            "paper_title": "A Queue-Tested Paper",
            "href": url,
            "timestamp": "2026-08-10T10:01:00",
        }

        self.assertEqual(
            extract_review_decisions_from_web_events([add_event, remove_event]),
            [],
        )
        requeued = extract_review_decisions_from_web_events(
            [add_event, remove_event, {**add_event, "timestamp": "2026-08-10T10:02:00"}]
        )
        self.assertEqual(len(requeued), 1)
        self.assertEqual(requeued[0]["title"], "A Queue-Tested Paper")

    def test_browser_captured_pdf_is_attached_to_queued_paper(self) -> None:
        url = "https://example.org/paper.pdf"
        with tempfile.TemporaryDirectory() as temporary:
            pdf_path = Path(temporary) / "paper.pdf"
            pdf_path.write_bytes(b"%PDF-1.7\n" + b"0" * 128)
            events = [
                {
                    "type": "literature_review_decision",
                    "decision": "unread",
                    "paper_title": "A Browser-Captured Paper",
                    "href": url,
                    "timestamp": "2026-08-10T10:00:00",
                },
                {
                    "type": "literature_pdf_capture",
                    "status": "captured",
                    "paper_title": "A Browser-Captured Paper",
                    "href": url,
                    "local_pdf_path": str(pdf_path),
                    "resolved_pdf_url": "https://cdn.example.org/resolved.pdf",
                    "resolution_method": "citation_pdf_url",
                    "http_status": 200,
                    "byte_count": pdf_path.stat().st_size,
                    "timestamp": "2026-08-10T10:01:00",
                },
            ]

            papers = extract_review_decisions_from_web_events(events)

            self.assertEqual(len(papers), 1)
            self.assertEqual(papers[0]["local_pdf_path"], str(pdf_path))
            self.assertEqual(papers[0]["pdf_url"], "https://cdn.example.org/resolved.pdf")
            self.assertIn("browser-pdf-captured", papers[0]["tags"])
            self.assertEqual(papers[0]["browser_pdf_capture"]["http_status"], 200)
            self.assertEqual(
                papers[0]["browser_pdf_capture"]["resolution_method"],
                "citation_pdf_url",
            )

    def test_failed_browser_pdf_capture_is_preserved_for_bounded_cli_recovery(self) -> None:
        url = "https://publisher.example.org/paper"
        events = [
            {
                "type": "literature_review_decision",
                "decision": "unread",
                "paper_title": "A Browser Capture Miss",
                "href": url,
                "timestamp": "2026-08-10T10:00:00",
            },
            {
                "type": "literature_pdf_capture",
                "status": "failed",
                "paper_title": "A Browser Capture Miss",
                "href": url,
                "reason": "Fast browser-session PDF capture reached its time budget",
                "timestamp": "2026-08-10T10:00:03",
            },
        ]

        papers = extract_review_decisions_from_web_events(events)

        self.assertEqual(len(papers), 1)
        self.assertNotIn("local_pdf_path", papers[0])
        self.assertEqual(
            papers[0]["browser_pdf_capture_attempt"]["status"],
            "failed",
        )
        self.assertIn(
            "time budget",
            papers[0]["browser_pdf_capture_attempt"]["reason"],
        )

    def test_zotero_import_bibtex_preserves_recovered_metadata(self) -> None:
        output = Path("zotero-import.bib")
        write_zotero_bibtex_import(
            [
                {
                    "id": "P001",
                    "title": "Interaction History",
                    "authors": ["A Smith", "B Lee"],
                    "year": "2025",
                    "venue": "arXiv preprint arXiv:2501.12345",
                    "url": "https://arxiv.org/pdf/2501.12345",
                    "arxiv_id": "2501.12345",
                    "item_type": "preprint",
                }
            ],
            output,
        )

        bibliography = output.read_text(encoding="utf-8")
        self.assertIn("@misc{P001_InteractionHistory,", bibliography)
        self.assertIn("author = {A Smith and B Lee}", bibliography)
        self.assertIn("year = {2025}", bibliography)
        self.assertIn("eprint = {2501.12345}", bibliography)

    def test_metadata_backfill_uses_only_current_review_papers(self) -> None:
        title = "Current Session Paper"
        review = {
            "review_id": "R-current",
            "search_sessions": [
                {"id": 1, "review_id": "R-current", "query": "history"}
            ],
            "papers": [
                {
                    "id": "P001",
                    "title": title,
                    "authors": [],
                    "year": "",
                    "review_ids": ["R-current"],
                },
                {
                    "id": "P009",
                    "title": "Historical Paper",
                    "authors": [],
                    "year": "",
                    "review_ids": ["R-old"],
                },
            ],
        }
        events = [
            {
                "nearbyText": (
                    f"{title} A Smith, B Lee - Proceedings of CHI, 2025 - ACM …"
                )
            }
        ]

        result = enrich_review_metadata_from_web_events(review, events)

        self.assertEqual(result["updated"], 1)
        self.assertEqual(review["papers"][0]["authors"], ["A Smith", "B Lee"])
        self.assertEqual(review["papers"][0]["year"], "2025")
        self.assertEqual(review["papers"][1]["authors"], [])
        self.assertEqual(
            [paper["id"] for paper in current_review_papers(review)],
            ["P001"],
        )

    def test_grounding_excludes_papers_from_a_previous_review_session(self) -> None:
        review = sample_review()
        review["search_sessions"] = [
            {"id": 1, "review_id": review["review_id"], "query": "topic 1"}
        ]
        review["papers"][0]["review_ids"] = [review["review_id"]]
        review["papers"][1]["review_ids"] = ["R-previous"]
        review["papers"][1]["title"] = "Topic 1 Historical Evidence"
        review["papers"][1]["status"] = "cite"
        review["papers"][1]["annotations"] = [
            annotation("Topic 1 historical evidence.", "topic 1", 2)
        ]
        review["papers"][2]["review_ids"] = [review["review_id"]]

        selection = build_grounding_selection(
            review,
            "write related work only about topic 1",
        )

        self.assertEqual(selection["selected_paper_ids"], ["P001"])
        self.assertEqual(selection["out_of_session_paper_ids"], ["P002"])
        excluded = {
            item["paper_id"]: item["reason"]
            for item in selection["excluded"]
        }
        self.assertEqual(
            excluded["P002"],
            "outside the current literature-review session",
        )

    def test_structured_artifact_is_named_and_scoped_by_review_session(self) -> None:
        review = sample_review()
        review["search_sessions"] = [
            {"id": 1, "review_id": review["review_id"], "query": "topic 1"}
        ]
        review["papers"][0]["review_ids"] = [review["review_id"]]
        review["papers"][1]["review_ids"] = ["R-previous"]
        review["papers"][2]["review_ids"] = [review["review_id"]]

        output = write_structured_review_artifact(review)
        markdown = output.read_text(encoding="utf-8")

        self.assertEqual(
            output.name,
            f"structured-literature-review-{review['review_id']}.md",
        )
        self.assertIn("Topic 1 Provenance Systems", markdown)
        self.assertNotIn("Topic 2 Conversational Interfaces", markdown)

    @patch("cli.command_literature_synthesis")
    @patch("cli.dispatch")
    @patch("cli.read_review_state")
    @patch("cli.semantic_external_app_decision")
    def test_help_me_synthesis_prompt_does_not_open_help(
        self,
        semantic_decision,
        read_state,
        dispatch,
        synthesize,
    ) -> None:
        semantic_decision.return_value = {
            "explicit": False,
            "route": "internal",
            "action": "continue",
        }
        read_state.return_value = sample_review()

        prompt = "help me to write a related work section focus on interaction history"
        state = {"events": [], "route_decisions": []}
        handle_natural_prompt(state, prompt)

        dispatch.assert_not_called()
        synthesize.assert_called_once_with(state, [prompt])

    def test_grounded_view_and_scoped_markdown_do_not_consume_topic_2(self) -> None:
        review = sample_review()
        selection = build_grounding_selection(
            review,
            "write related work only about topic 1",
        )
        scoped = grounded_review_view(review, selection)
        markdown = scoped_review_markdown(review, selection)

        self.assertEqual([paper["id"] for paper in scoped["papers"]], ["P001"])
        self.assertEqual(len(scoped["papers"][0]["annotations"]), 1)
        self.assertIn("Topic 1 Provenance Systems", markdown)
        self.assertNotIn("Topic 2 Conversational Interfaces", markdown)
        self.assertNotIn("Topic 1 Coding Agents", markdown)

    def test_broad_request_uses_judged_evidence_but_excludes_rejects(self) -> None:
        review = sample_review()
        selection = build_grounding_selection(
            review,
            "write a structured literature review",
        )

        self.assertEqual(set(selection["selected_paper_ids"]), {"P001", "P002"})
        self.assertNotIn("P003", selection["selected_paper_ids"])

    def test_grounding_selection_preview_does_not_persist_review_state(self) -> None:
        review = sample_review()

        with (
            patch("literature.literature_review.write_review_state") as write_state,
            patch("literature.literature_review.append_review_event") as append_event,
        ):
            selection = build_grounding_selection(
                review,
                "write related work only about topic 1",
            )

        self.assertEqual(selection["selected_paper_ids"], ["P001"])
        write_state.assert_not_called()
        append_event.assert_not_called()

    def test_created_selection_is_persisted_and_active(self) -> None:
        review = sample_review()
        selection = create_grounding_selection(
            review,
            "write related work only about topic 1",
        )
        persisted = read_review_state()

        self.assertIsNotNone(persisted)
        self.assertEqual(persisted["active_grounding_selection_id"], selection["id"])
        self.assertEqual(persisted["grounding_selections"][-1]["selected_paper_ids"], ["P001"])

    def test_followup_plan_uses_the_same_grounding_selection(self) -> None:
        review = sample_review()
        plan = build_literature_followup_plan(
            review,
            "find more papers only about topic 1",
        )

        self.assertEqual(plan["grounding_selection"]["selected_paper_ids"], ["P001"])
        self.assertEqual([paper["id"] for paper in plan["evidence_papers"]], ["P001"])
        self.assertTrue(all("topic 1" in query.lower() for query in plan["queries"]))

    def test_combined_scope_can_be_covered_by_different_papers(self) -> None:
        review = sample_review()
        review["papers"][0]["title"] = "Provenance for Collaborative Systems"
        review["papers"][0]["annotations"] = [
            annotation("The system records workflow provenance for later review.", "workflow provenance", 1)
        ]
        review["papers"][1]["title"] = "Histories in Collaborative Systems"
        review["papers"][1]["annotations"] = [
            annotation("Interaction history supports continuity across sessions.", "workflow provenance", 2)
        ]

        selection = build_grounding_selection(
            review,
            "write related work about interaction history and workflow provenance",
        )

        self.assertEqual(set(selection["selected_paper_ids"]), {"P001", "P002"})
        self.assertEqual(
            set(selection["selected_scope_facets"]),
            {"interaction history", "workflow provenance"},
        )
        self.assertEqual(selection["unresolved_scope_facets"], [])

    def test_metadata_match_recommends_reading_before_another_search(self) -> None:
        review = sample_review()
        for paper in review["papers"]:
            paper["status"] = "unread"
            paper["annotations"] = []
        review["papers"].append(
            {
                "id": "P004",
                "title": "Persistent Memory for Long-Term Human-Agent Interaction",
                "status": "unread",
                "reading_status": "unread",
                "tags": [],
                "notes": [],
                "annotations": [],
            }
        )

        selection = build_grounding_selection(
            review,
            "write related work about interaction history",
        )

        self.assertEqual(selection["selected_paper_ids"], [])
        self.assertEqual(selection["candidate_reading_paper_ids"], ["P004"])
        self.assertIn("P004", selection["evidence_sufficiency"]["recommended_action"])

    def test_meaningful_annotation_is_separate_from_task_relevance(self) -> None:
        review = sample_review()
        review["papers"] = [
            {
                "id": "P001",
                "title": "Conversational Explanation Design",
                "status": "cite",
                "reading_status": "read",
                "tags": [],
                "notes": [],
                "annotations": [
                    annotation(
                        (
                            "Conversation analysis explains how accounts, repairs, "
                            "and turn taking shape an explanation."
                        ),
                        "",
                        7,
                    )
                ],
            }
        ]

        selection = build_grounding_selection(
            review,
            "write related work about workflow provenance, include P001",
        )

        diagnostic = selection["annotation_evidence_diagnostics"][0]
        self.assertTrue(diagnostic["meaningful"])
        self.assertEqual(diagnostic["relation"], "unrelated")
        self.assertFalse(diagnostic["task_relevant"])
        self.assertEqual(selection["meaningful_annotation_count"], 1)
        self.assertEqual(selection["task_relevant_annotation_count"], 0)
        self.assertEqual(selection["meaningful_but_unrelated_paper_ids"], ["P001"])

    def test_readback_and_synthesis_share_contextual_classification(self) -> None:
        review = sample_review()
        paper = {
            "id": "P001",
            "title": "Human-AI Companion Interaction",
            "status": "cite",
            "reading_status": "read",
            "tags": [],
            "notes": [],
            "provenance": [
                {"kind": "search", "query": '"interaction history" human AI'}
            ],
            "annotations": [
                annotation(
                    (
                        "This bilateral focus is natural given how the interactions "
                        "are designed to be experienced. The user addresses a named "
                        "entity with a consistent persona, memory of past exchanges, "
                        "and a conversational style calibrated to feel personal."
                    ),
                    "",
                    4,
                )
            ],
        }
        review["papers"] = [paper]

        readback = classify_paper_readback_evidence(
            paper,
            "interaction history",
        )
        selection = build_grounding_selection(
            review,
            "write related work about interaction history, include P001",
        )
        synthesis_relation = next(
            item
            for item in selection["annotation_evidence_diagnostics"]
            if item["paper_id"] == "P001"
        )

        self.assertEqual(readback["relations"][0]["relation"], "contextual")
        self.assertEqual(synthesis_relation["relation"], "contextual")
        self.assertEqual(selection["contextual_only_scope_facets"], ["interaction history"])
        self.assertEqual(selection["unresolved_scope_facets"], [])
        self.assertEqual(selection["evidence_sufficiency"]["status"], "partial")

    def test_annotation_quality_does_not_depend_on_scope_keywords(self) -> None:
        evidence = {
            "page": 12,
            "type": "highlight",
            "text": (
                "This passage presents a substantive empirical finding without "
                "using the vocabulary of the later synthesis request."
            ),
        }

        quality = annotation_quality_assessment(evidence)
        task_evidence = classify_annotation_task_evidence(
            evidence,
            ["workflow provenance"],
        )

        self.assertEqual(quality["quality"], "meaningful")
        self.assertTrue(task_evidence["meaningful"])
        self.assertFalse(task_evidence["task_relevant"])

    def test_explicitly_included_unread_papers_route_to_reading(self) -> None:
        review = sample_review()
        selection = {
            "id": "G-explicit-reading",
            "request": (
                "write related work about interaction history and workflow provenance, "
                "include P001, P002, and P004"
            ),
            "task_frame": {
                "domain": "literature_review",
                "intent": "synthesize",
                "stage": "related_work",
                "scope_facets": ["interaction history", "workflow provenance"],
                "positive_constraints": ["interaction history", "workflow provenance"],
                "negative_constraints": [],
                "required_evidence": ["page_annotations"],
            },
            "unresolved_scope_facets": ["workflow provenance"],
            "paper_relevance_priors": {},
            "contextual_paper_ids": [],
            "candidate_reading_paper_ids": [],
            "included_paper_ids": ["P001", "P002", "P004"],
            "excluded_paper_ids": ["P003"],
            "direct_paper_ids": ["P004"],
        }

        decision = synthesis_gap_route_decision(review, selection)

        self.assertEqual(decision["route"], "zotero_or_pdf")
        self.assertIn("P001", decision["reason"])
        self.assertIn("P002", decision["reason"])

    def test_followup_scope_separates_topic_grounding_source_and_exclusion(self) -> None:
        review = sample_review()
        prompt = (
            "find more papers about interaction history based on my highlights, "
            "exclude programming-only agents"
        )
        plan = build_literature_followup_plan(review, prompt)

        self.assertEqual(extract_grounding_scope(prompt, review), "interaction history")
        self.assertEqual(plan["scope"], "interaction history")
        self.assertEqual(plan["grounding_sources"], ["saved highlights"])
        self.assertIn("P001", plan["grounding_selection"]["selected_paper_ids"])
        self.assertEqual(plan["grounding_selection"]["negative_constraints"], ["programming-only agents"])
        self.assertIn("programming-only agents", plan["avoid_terms"])
        self.assertEqual(plan["avoid_terms"], ["programming-only agents"])
        self.assertTrue(
            all("Topic 2 appears" not in snippet for paper in plan["evidence_papers"] for snippet in paper["snippets"])
        )
        self.assertTrue(all("my highlights" not in query.lower() for query in plan["queries"]))
        self.assertTrue(all('"interaction history" "interaction history"' not in query for query in plan["queries"]))
        self.assertTrue(all("-programming -coding" in query for query in plan["queries"]))

    def test_focused_on_phrase_extracts_narrow_synthesis_scope(self) -> None:
        review = sample_review()

        self.assertEqual(
            extract_grounding_scope(
                "write a related work section focused on interaction history",
                review,
            ),
            "interaction history",
        )

    def test_followup_uses_highlights_as_transparent_context_when_scope_is_new(self) -> None:
        review = sample_review()
        review["papers"][0]["annotations"] = [
            annotation(
                "A symbiotic partnership uses shared decision-making and continuous exchange of feedback.",
                "",
                7,
            )
        ]
        review["papers"][1]["status"] = "unread"
        plan = build_literature_followup_plan(
            review,
            "find more papers about interaction history based on my highlights",
        )

        self.assertEqual(plan["grounding_selection"]["selection_mode"], "contextual_grounding")
        self.assertEqual(plan["grounding_selection"]["selected_paper_ids"], ["P001"])
        self.assertIn("human-AI collaboration", plan["top_themes"])
        self.assertEqual(plan["grounding_selection"]["evidence_sufficiency"]["status"], "partial")

    def test_zotero_judgments_require_reader_annotation_or_meaningful_dwell(self) -> None:
        review = sample_review()
        for index, paper in enumerate(review["papers"], start=1):
            paper["zotero_key"] = f"Z{index}"
        live_summary = {
            "selected_items": [{"item": {"key": "Z1"}}],
            "opened_readers": [{"item": {"key": "Z2"}}],
        }
        pdf_result = {"annotations_by_paper": {"P003": 1}}

        paper_ids = zotero_judgment_paper_ids(
            review,
            live_summary,
            pdf_result,
            {"P001": 12, "P002": 45},
        )

        self.assertEqual(paper_ids, ["P002", "P003"])
        self.assertNotIn("P001", paper_ids)

    def test_observed_zotero_reading_transitions_unread_without_overwriting_judgments(self) -> None:
        review = sample_review()
        review["papers"][0]["status"] = "unread"
        review["papers"][0]["reading_status"] = "unread"
        review["papers"][0]["annotations"] = []

        marked = mark_unread_papers_as_read(
            review,
            ["P001", "P002"],
            source="Zotero workspace",
        )

        self.assertEqual(marked, ["P001"])
        self.assertEqual(review["papers"][0]["status"], "read")
        self.assertEqual(review["papers"][0]["reading_status"], "read")
        self.assertEqual(review["papers"][1]["status"], "cite")
        self.assertEqual(status_counts(review)["read"], 3)
        self.assertEqual(review["papers"][0]["notes"][-1]["kind"], "reading-status")

    def test_read_is_supported_as_explicit_nonjudgment_status(self) -> None:
        review = sample_review()

        paper = mark_paper(review, "P001", "read", "Finished reading in Zotero.")

        self.assertEqual(paper["status"], "cite")
        self.assertEqual(paper["reading_status"], "read")
        self.assertTrue(paper["read_at"])
        self.assertEqual(paper["notes"][-1]["kind"], "reading-status")

    def test_judgment_implies_read_and_unread_clears_judgment(self) -> None:
        review = sample_review()
        review["papers"][0]["status"] = "unread"
        review["papers"][0]["reading_status"] = "unread"
        review["papers"][0]["annotations"] = []

        judged = mark_paper(review, "P001", "cite", "Useful evidence.")

        self.assertEqual(judged["status"], "cite")
        self.assertEqual(judged["reading_status"], "read")

        reset = mark_paper(review, "P001", "unread", "Needs to be read again.")

        self.assertEqual(reset["status"], "unread")
        self.assertEqual(reset["reading_status"], "unread")

    def test_schema_migrates_legacy_judged_unread_state_to_read(self) -> None:
        review = sample_review()
        review["papers"][0]["status"] = "maybe"
        review["papers"][0]["reading_status"] = "unread"

        migrated = ensure_review_schema(review)

        self.assertEqual(migrated["papers"][0]["status"], "maybe")
        self.assertEqual(migrated["papers"][0]["reading_status"], "read")

    def test_followup_precheck_relaxes_sparse_exact_queries(self) -> None:
        plan = {
            "queries": ['"interaction history" "mixed-initiative coordination"'],
            "fallback_queries": ['"workflow provenance" human AI'],
        }
        review = sample_review()
        with patch(
            "cli.availability_checks_for_queries",
            side_effect=[
                [{"query": plan["queries"][0], "count": 0, "source": "Google Scholar", "ok": True}],
                [{"query": plan["fallback_queries"][0], "count": 8, "source": "Google Scholar", "ok": True}],
            ],
        ):
            checked = precheck_followup_queries(plan, review)

        self.assertEqual(checked["query_check_status"], "relaxed")
        self.assertEqual(checked["queries"], ['"workflow provenance" human AI'])

    def test_query_availability_uses_shared_semantic_scholar_client(self) -> None:
        with patch(
            "cli.semantic_scholar_request_json",
            return_value=({"total": 42, "data": [{"title": "Paper"}]}, "ok"),
        ) as request_json:
            result = estimate_query_result_count(
                "interaction history",
                {"year_range": {"start": 2020, "end": 2026}},
            )

        self.assertTrue(result["ok"])
        self.assertEqual(result["count"], 42)
        self.assertIn("year=2020-2026", request_json.call_args.args[0])

    def test_followup_precheck_does_not_recommend_three_zero_result_queries(self) -> None:
        plan = {
            "queries": ["exact-zero-1", "exact-zero-2"],
            "fallback_queries": ["fallback-zero"],
        }
        review = sample_review()
        with patch(
            "cli.availability_checks_for_queries",
            side_effect=[
                [
                    {"query": "exact-zero-1", "count": 0, "source": "Google Scholar", "ok": True},
                    {"query": "exact-zero-2", "count": 0, "source": "Google Scholar", "ok": True},
                ],
                [
                    {"query": "fallback-zero", "count": 0, "source": "Google Scholar", "ok": True}
                ],
            ],
        ):
            checked = precheck_followup_queries(plan, review)

        self.assertEqual(checked["query_check_status"], "no_viable_query")
        self.assertEqual(checked["queries"], [])

    def test_new_literature_kickoff_is_not_classified_as_review_followup(self) -> None:
        review = sample_review()

        with patch(
            "cli.analyze_literature_project_request_with_claude",
            return_value=(
                {
                    "mode": "new_project",
                    "confidence": 0.94,
                    "rationale": "The request introduces an independent research objective.",
                },
                "Claude (test)",
            ),
        ):
            new_request = classify_literature_project_request(
                "I am looking for work about interaction history in human-AI workflows.",
                review,
            )
        with patch(
            "cli.analyze_literature_project_request_with_claude"
        ) as verifier:
            followup_request = classify_literature_project_request(
                "Find more papers about interaction history based on my highlights.",
                review,
            )

        self.assertEqual(new_request["mode"], "new_project")
        self.assertEqual(
            new_request["auxiliary_verification"]["resolution"],
            "verified_agreement",
        )
        self.assertEqual(followup_request["mode"], "followup")
        verifier.assert_not_called()

    def test_claude_can_override_ambiguous_overlapping_project_boundary(self) -> None:
        review = sample_review()
        with patch(
            "cli.analyze_literature_project_request_with_claude",
            return_value=(
                {
                    "mode": "new_project",
                    "confidence": 0.95,
                    "rationale": "The wording introduces a separate research objective.",
                },
                "Claude (test)",
            ),
        ):
            result = classify_literature_project_request(
                "Conduct a paper search about topic 1 and topic 2.",
                review,
            )

        self.assertEqual(result["mode"], "new_project")
        self.assertEqual(
            result["auxiliary_verification"]["resolution"],
            "llm_assisted_ambiguous_override",
        )

    def test_latest_multi_facet_kickoff_starts_new_review_with_verified_scope(self) -> None:
        review = sample_review()
        prompt = (
            "I am looking for some latest work about human-ai interaction, "
            "and multiagent system, can you help me with this?"
        )
        with patch(
            "cli.analyze_literature_project_request_with_claude",
            return_value=(
                {
                    "mode": "new_project",
                    "confidence": 0.95,
                    "rationale": "This is an independent two-facet literature search.",
                    "scope_facets": [
                        "human-AI interaction",
                        "multi-agent systems",
                        "blockchain governance",
                    ],
                    "recency_requested": True,
                },
                "Claude (test)",
            ),
        ):
            result = classify_literature_project_request(prompt, review)

        self.assertEqual(result["mode"], "new_project")
        search_request = result["search_request"]
        self.assertEqual(
            search_request["scope_facets"],
            ["human-ai interaction", "multiagent system"],
        )
        self.assertTrue(search_request["recency_requested"])
        self.assertEqual(search_request["year_range"], {"start": 2023, "end": 2026})
        self.assertIn("blockchain governance", search_request["rejected_llm_facets"])

        initialized = initialize_review(prompt, search_request=search_request)
        self.assertEqual(
            initialized["topic"],
            "human-ai interaction and multiagent system",
        )
        self.assertEqual(initialized["year_range"], {"start": 2023, "end": 2026})
        self.assertEqual(
            initialized["search_queries"][0],
            '"human-ai interaction" "multiagent system"',
        )

    def test_verified_project_topic_preserves_workflow_qualifier(self) -> None:
        prompt = (
            "I want to conduct a literature review about interaction history "
            "in human-AI workflows, excluding programming-only agents."
        )
        frame = build_task_frame(prompt, domain_hint="literature_review")
        search_request = verified_literature_search_request(prompt, frame, None)

        initialized = initialize_review(prompt, search_request=search_request)

        self.assertEqual(
            initialized["topic"],
            "interaction history in human-AI workflows",
        )
        self.assertEqual(
            initialized["search_task_frame"]["negative_constraints"],
            ["programming-only agents"],
        )

    def test_explicit_review_topic_preserves_application_domain_in_queries(self) -> None:
        prompt = "human-AI collaboration in video games"
        frame = build_task_frame(prompt, domain_hint="literature_review")
        search_request = verified_literature_search_request(
            prompt,
            frame,
            {
                "scope_facets": ["human-AI collaboration"],
                "primary_facets": ["human-AI collaboration"],
                "confidence": 0.82,
            },
        )

        initialized = initialize_review(prompt, search_request=search_request)

        self.assertEqual(search_request["topic"], prompt)
        self.assertEqual(
            search_request["scope_facets"],
            ["human-AI collaboration", "video games"],
        )
        self.assertEqual(
            initialized["search_queries"][0],
            '"human-AI collaboration" "video games"',
        )

    def test_review_without_explicit_venue_searches_all_venues(self) -> None:
        prompt = (
            "Start a literature review about interaction history in human-AI "
            "workflows since 2020."
        )
        frame = build_task_frame(prompt, domain_hint="literature_review")
        search_request = verified_literature_search_request(prompt, frame, None)

        initialized = initialize_review(prompt, search_request=search_request)

        self.assertEqual(search_request["venues"], [])
        self.assertEqual(initialized["venues"], [])
        self.assertEqual(initialized["venue_scope"], "all")

    def test_review_uses_only_explicitly_requested_venues(self) -> None:
        prompt = (
            "Start a literature review about interaction history in human-AI "
            "workflows, focusing on CHI and CSCW papers since 2020."
        )
        frame = build_task_frame(prompt, domain_hint="literature_review")
        search_request = verified_literature_search_request(prompt, frame, None)

        initialized = initialize_review(prompt, search_request=search_request)

        self.assertEqual(search_request["venues"], ["CSCW", "CHI"])
        self.assertEqual(initialized["venues"], ["CSCW", "CHI"])
        self.assertEqual(initialized["venue_scope"], "explicit")

    def test_excluded_venue_is_not_treated_as_an_inclusion(self) -> None:
        prompt = (
            "Find papers about workflow provenance, exclude CHI and CSCW, "
            "but focus on DIS."
        )

        self.assertEqual(extract_explicit_literature_venues(prompt), ["DIS"])

    def test_scope_verification_accepts_grounded_facets_and_rejects_hallucinations(self) -> None:
        prompt = (
            "Start a literature review about interaction systems and workflow provenance "
            "in human-AI collaboration, excluding programming-only agents."
        )
        frame = build_task_frame(prompt, domain_hint="literature_review")
        verified = verified_literature_search_request(
            prompt,
            frame,
            {
                "scope_facets": [
                    "interaction systems",
                    "workflow provenance",
                    "human-AI collaboration",
                    "blockchain governance",
                ],
                "primary_facets": ["interaction systems", "workflow provenance"],
                "confidence": 0.95,
            },
        )

        self.assertTrue(verified["scope_verification"]["llm_checked"])
        self.assertIn("interaction systems", verified["accepted_llm_facets"])
        self.assertIn("blockchain governance", verified["rejected_llm_facets"])
        self.assertNotIn("blockchain governance", verified["scope_facets"])
        self.assertEqual(
            verified["primary_facets"],
            ["interaction systems", "workflow provenance"],
        )

    def test_synthesis_scope_strips_cite_range_source_phrase(self) -> None:
        review = sample_review()

        scope = extract_grounding_scope(
            "write a related work section about interaction history based on "
            "the papers that I want to cite",
            review,
        )

        self.assertEqual(scope, "interaction history")

    def test_explicit_new_project_marker_skips_claude(self) -> None:
        review = sample_review()
        with patch(
            "cli.analyze_literature_project_request_with_claude"
        ) as verifier:
            result = classify_literature_project_request(
                "Start a new literature review about topic 1.",
                review,
            )

        self.assertEqual(result["mode"], "new_project")
        self.assertEqual(result["analysis_source"], "deterministic_explicit")
        verifier.assert_not_called()

    def test_starting_review_overrides_existing_session_as_new_project(self) -> None:
        review = sample_review()
        prompt = (
            "I am starting a literature review about how interaction history and "
            "workflow provenance support continuity and task resumption in human-AI "
            "collaboration. Focus on work since 2020 and exclude programming-only agents."
        )
        with patch(
            "cli.analyze_literature_project_request_with_claude"
        ) as verifier:
            result = classify_literature_project_request(prompt, review)

        self.assertEqual(result["mode"], "new_project")
        self.assertEqual(result["analysis_source"], "deterministic_explicit")
        verifier.assert_not_called()

    def test_review_kickoff_typos_keep_topic_and_explicit_years(self) -> None:
        for phrase in (
            "I am starting a litearture review",
            "I am starting a literature review",
            "I'm beginning a literature reivew",
            "We’re starting a litrature review",
        ):
            for years, end in (("2020-2026", 2026), ("2020–2024", 2024), ("2020 through 2025", 2025)):
                prompt = (f"{phrase} about Human-AI collaboration, and I want to "
                          f"focus on papers ranging from {years}.")
                with self.subTest(prompt=prompt), patch(
                    "cli.analyze_literature_project_request_with_claude"
                ) as verifier:
                    frame = build_task_frame(prompt)
                    result = classify_literature_project_request(prompt, sample_review())
                self.assertEqual(frame["domain"], "literature_review")
                self.assertEqual(frame["intent"], "discover")
                self.assertEqual(result["mode"], "new_project")
                self.assertEqual(result["search_request"]["topic"], "Human-AI collaboration")
                self.assertEqual(result["search_request"]["scope_facets"], ["human-AI collaboration"])
                self.assertEqual(result["search_request"]["year_range"], {"start": 2020, "end": end})
                verifier.assert_not_called()
                with (
                    patch("literature.literature_review.write_review_state"),
                    patch("literature.literature_review.append_review_event"),
                ):
                    initialized = initialize_review(prompt, search_request=result["search_request"])
                self.assertEqual(initialized["papers"], [])
                self.assertEqual(initialized["year_range"], {"start": 2020, "end": end})
                self.assertTrue(initialized["search_queries"])
                for query in initialized["search_queries"]:
                    self.assertNotIn("i want to", query.lower())
                    self.assertNotIn("2020", query)
                    self.assertNotIn("ranging", query.lower())
                from literature.literature_review import scholar_url, semantic_scholar_url
                self.assertIn(f"as_yhi={end}", scholar_url(initialized["search_queries"][0], initialized["year_range"]))
                self.assertIn(f"year=2020-{end}", semantic_scholar_url(initialized["search_queries"][0], initialized["year_range"]))

    def test_typo_does_not_turn_explicit_continuation_into_new_project(self) -> None:
        with patch("cli.analyze_literature_project_request_with_claude") as verifier:
            result = classify_literature_project_request(
                "Continue my litearture review about Human-AI collaboration based on my highlights.",
                sample_review(),
            )
        self.assertEqual(result["mode"], "followup")
        verifier.assert_not_called()

    def test_reported_typo_prompt_dispatches_new_review_with_old_evidence_present(self) -> None:
        prompt = ("I am starting a litearture review about Human-AI collaboration, "
                  "and I want to focus on papers ranging from 2020-2026.")
        state = {"events": [], "decisions": [], "route_decisions": []}
        with (
            patch("cli.read_review_state", return_value=sample_review()),
            patch("cli.read_active_gephi_session", return_value=None),
            patch("cli.read_gephi_session", return_value=None),
            patch("cli.analyze_case_domain_with_claude", return_value=(None, "disabled")),
            patch("cli.analyze_literature_project_request_with_claude") as classifier,
            patch("cli.record_semantic_route_decision"),
            patch("cli.interactive_available", return_value=True),
            patch("cli.choose_action", return_value="continue"),
            patch("cli.command_literature_review") as start,
            patch("cli.command_literature_followup") as followup,
            patch("cli.literature_action_for_prompt") as old_evidence_action,
        ):
            handle_natural_prompt(state, prompt)
        start.assert_called_once()
        self.assertEqual(start.call_args.args, (state, [prompt]))
        followup.assert_not_called()
        old_evidence_action.assert_not_called()
        classifier.assert_not_called()

    def test_accepted_new_literature_route_starts_new_review(self) -> None:
        review = sample_review()
        prompt = "I am looking for work about interaction history in human-AI workflows."
        decision = {
            "task_frame": {
                "domain": "literature_review",
                "intent": "discover",
                "stage": "search",
            },
            "route": "literature_search",
            "need": "required",
            "confidence": 0.92,
            "explicit": True,
            "action": "continue",
            "literature_project_request": {
                "mode": "new_project",
                "confidence": 0.91,
                "reason": "Cached boundary decision.",
            },
        }
        state = {"events": [], "route_decisions": [], "decision_verifications": []}
        with (
            patch("cli.read_review_state", return_value=review),
            patch("cli.record_semantic_route_decision"),
            patch("cli.classify_literature_project_request") as classifier,
            patch("cli.command_literature_review") as start_review,
            patch("cli.command_literature_followup") as followup,
        ):
            handled = handle_semantic_external_app_route(state, prompt, decision)

        self.assertTrue(handled)
        start_review.assert_called_once_with(
            state,
            [prompt],
            route_confirmed=True,
        )
        followup.assert_not_called()
        classifier.assert_not_called()

    def test_new_route_passes_verified_multi_facet_search_request(self) -> None:
        review = sample_review()
        prompt = (
            "I want to do some literature reivew about human-ai communication, "
            "and interactive system. Can you help me with that?"
        )
        search_request = {
            "scope_facets": ["human-ai communication", "interactive system"],
            "recency_requested": False,
            "year_range": None,
        }
        decision = {
            "task_frame": {
                "domain": "literature_review",
                "intent": "discover",
                "stage": "search",
            },
            "route": "literature_search",
            "need": "required",
            "confidence": 0.92,
            "explicit": True,
            "action": "continue",
            "literature_project_request": {
                "mode": "new_project",
                "confidence": 0.91,
                "reason": "Verified independent review kickoff.",
                "search_request": search_request,
            },
        }
        state = {"events": [], "route_decisions": [], "decision_verifications": []}
        with (
            patch("cli.read_review_state", return_value=review),
            patch("cli.record_semantic_route_decision"),
            patch("cli.command_literature_review") as start_review,
            patch("cli.command_literature_followup") as followup,
        ):
            handled = handle_semantic_external_app_route(state, prompt, decision)

        self.assertTrue(handled)
        start_review.assert_called_once_with(
            state,
            [prompt],
            request_analysis=search_request,
            route_confirmed=True,
        )
        followup.assert_not_called()

    def test_initial_query_order_moves_zero_results_behind_viable_queries(self) -> None:
        queries = ["exact-zero", "check-failed", "viable", "sparse"]
        checks = [
            {"query": "exact-zero", "count": 0},
            {"query": "check-failed", "count": None},
            {"query": "viable", "count": 8},
            {"query": "sparse", "count": 1},
        ]

        ordered = order_queries_by_availability(queries, checks)

        self.assertEqual(ordered, ["viable", "check-failed", "sparse", "exact-zero"])

    def test_interaction_history_query_does_not_directly_match_workflow_provenance(self) -> None:
        result = scope_phrase_match(
            "workflow provenance",
            '"interaction history" survey',
        )

        self.assertFalse(result["matched"])

    def test_writing_objective_takes_precedence_over_project_description(self) -> None:
        task = (
            "My paper is about teaching. Write a paragraph explaining why we should "
            "measure recall immediately and two weeks later. Connect the studies "
            "and place a citation with each claim, include papers P001 and P002."
        )
        scope = extract_grounding_scope(task, {})
        self.assertEqual(scope, "why we should measure recall immediately and two weeks later")
        self.assertEqual(grounding_scope_facets(scope), [scope])
        self.assertEqual(scope_phrase_match("as or it", "grasping priorities")["matched_terms"], [])

    def test_observed_comparison_supports_measurement_question(self) -> None:
        scope = "why we should measure what trainees remember immediately and two weeks later"
        quotes = {
            "Immediate retention was similar, whereas delayed recall differed.": True,
            "We collected immediate retention scores as well as delayed recall scores.": False,
            "Although we expected similar immediate retention, delayed recall might differ.": False,
            "Students were more confident they would remember the material two weeks later.": False,
            "The new procedure improved immediate response time but delayed shipments.": False,
        }
        for quote, direct in quotes.items():
            with self.subTest(quote=quote):
                result = classify_annotation_task_evidence(annotation(quote, "evaluation", 1), [scope])
                self.assertEqual(result["relation"] == "direct", direct)

    def test_explicit_inclusion_uses_trajectory_evidence_without_inventing_provenance(self) -> None:
        review = {
            "topic": (
                "interaction history and workflow provenance in human-AI "
                "collaboration, excluding programming-only agents"
            ),
            "search_queries": [],
            "search_sessions": [],
            "papers": [
                {
                    "id": "P001",
                    "title": "Dynamic Human-AI Workflows",
                    "status": "maybe",
                    "tags": [],
                    "notes": [],
                    "provenance": [
                        {
                            "kind": "search",
                            "query": '"interaction history" "human AI interaction"',
                        }
                    ],
                    "annotations": [
                        annotation(
                            (
                                "We optimize trajectories of human-AI systems over "
                                "time rather than snapshot performance."
                            ),
                            "",
                            2,
                        )
                    ],
                },
                {
                    "id": "P002",
                    "title": (
                        "Constraining the interaction history of Arp 269 using "
                        "stellar population synthesis"
                    ),
                    "status": "unread",
                    "tags": [],
                    "notes": [],
                    "provenance": [
                        {
                            "kind": "search",
                            "query": '"interaction history" survey',
                        }
                    ],
                    "annotations": [],
                },
            ],
        }

        selection = build_grounding_selection(
            review,
            (
                "write related work about interaction history and workflow "
                "provenance, include P001"
            ),
        )

        self.assertEqual(selection["selected_paper_ids"], ["P001"])
        self.assertIn("interaction history", selection["contextual_only_scope_facets"])
        self.assertIn("workflow provenance", selection["unresolved_scope_facets"])
        self.assertNotIn("P002", selection["candidate_reading_paper_ids"])

    def test_zotero_collection_scope_does_not_imply_all_papers_were_read(self) -> None:
        review = sample_review()
        for index, paper in enumerate(review["papers"], start=1):
            paper["zotero_key"] = f"Z{index}"
            paper["status"] = "unread"
            paper["reading_status"] = "unread"
        snapshot = {
            "papers": [
                {
                    "zotero_key": f"Z{index}",
                    "title": paper["title"],
                    "tags": [],
                }
                for index, paper in enumerate(review["papers"], start=1)
            ]
        }

        self.assertEqual(
            zotero_snapshot_review_paper_ids(review, snapshot),
            ["P001", "P002", "P003"],
        )
        episode = {"judgment_paper_ids": ["P001"], "annotation_paper_ids": []}
        with (
            patch("cli.write_review_state"),
            patch("literature.literature_review.write_review_state"),
            patch("literature.literature_review.append_review_event"),
        ):
            prepare_zotero_judgment_followup(review, episode, snapshot)

        self.assertEqual(review["papers"][0]["reading_status"], "read")
        self.assertEqual(review["papers"][1]["reading_status"], "unread")
        self.assertEqual(review["papers"][2]["reading_status"], "unread")

    def test_next_step_prioritizes_reading_existing_candidates(self) -> None:
        review = sample_review()
        review["search_sessions"] = [{"id": "S1"}]
        for paper in review["papers"]:
            paper["status"] = "unread"
            paper["annotations"] = []
        review["papers"].extend(
            [
                {"id": "P004", "title": "Candidate Four", "status": "unread", "annotations": [], "notes": []},
                {"id": "P005", "title": "Candidate Five", "status": "unread", "annotations": [], "notes": []},
            ]
        )

        recommendation = recommend_next_step(review)

        self.assertEqual(recommendation["step"], "zotero_or_pdf")

    def test_next_step_recommends_synthesis_from_current_search_cite_evidence(self) -> None:
        review = {
            "review_id": "R-current",
            "topic": "workflow provenance",
            "search_sessions": [{"id": "S1"}],
            "episodes": [
                {
                    "id": "LE-search",
                    "kind": "search",
                    "status": "finalized",
                    "paper_ids": ["P001", "P002", "P003"],
                }
            ],
            "papers": [
                {
                    "id": "P001",
                    "title": "Current One",
                    "status": "cite",
                    "reading_status": "read",
                    "annotations": [
                        {
                            "type": "highlight",
                            "page": "3",
                            "text": "Workflow provenance records interaction history for task continuity.",
                        }
                    ],
                    "notes": [],
                },
                {
                    "id": "P002",
                    "title": "Current Two",
                    "status": "cite",
                    "reading_status": "read",
                    "annotations": [
                        {
                            "type": "highlight",
                            "page": "5",
                            "text": "Workflow provenance supports coordination and task resumption.",
                        }
                    ],
                    "notes": [],
                },
                {
                    "id": "P003",
                    "title": "Current Unread",
                    "status": "unread",
                    "reading_status": "unread",
                    "annotations": [],
                    "notes": [],
                },
                {
                    "id": "P900",
                    "title": "Old Zotero Library Paper",
                    "status": "unread",
                    "reading_status": "unread",
                    "review_ids": ["R-current"],
                    "annotations": [],
                    "notes": [],
                },
            ],
        }

        recommendation = recommend_next_step(review)

        self.assertEqual(recommendation["step"], "synthesis")
        self.assertEqual(recommendation["paper_ids"], ["P001", "P002"])
        self.assertNotIn("P900", recommendation["reason"])
        self.assertIn("Ready to plan synthesis", recommendation["reason"])

    def test_next_step_reading_reason_excludes_old_zotero_library_items(self) -> None:
        review = {
            "review_id": "R-current",
            "topic": "workflow provenance",
            "search_sessions": [{"id": "S1"}],
            "episodes": [
                {
                    "id": "LE-search",
                    "kind": "search",
                    "status": "finalized",
                    "paper_ids": ["P001", "P002", "P003"],
                }
            ],
            "papers": [
                {
                    "id": "P001",
                    "title": "Current One",
                    "status": "cite",
                    "reading_status": "read",
                    "annotations": [
                        {
                            "type": "highlight",
                            "page": "3",
                            "text": "Workflow provenance records interaction history for task continuity.",
                        }
                    ],
                    "notes": [],
                },
                {
                    "id": "P002",
                    "title": "Current Two",
                    "status": "unread",
                    "reading_status": "unread",
                    "annotations": [],
                    "notes": [],
                },
                {
                    "id": "P003",
                    "title": "Current Three",
                    "status": "unread",
                    "reading_status": "unread",
                    "annotations": [],
                    "notes": [],
                },
                {
                    "id": "P900",
                    "title": "Old Zotero Library Paper",
                    "status": "unread",
                    "reading_status": "unread",
                    "review_ids": ["R-current"],
                    "annotations": [],
                    "notes": [],
                },
            ],
        }

        recommendation = recommend_next_step(review)

        self.assertEqual(recommendation["step"], "zotero_or_pdf")
        self.assertEqual(recommendation["paper_ids"], ["P002", "P003"])
        self.assertNotIn("P900", recommendation["reason"])

    def test_synthesis_command_writes_only_selected_scope(self) -> None:
        review = sample_review()
        write_review_state(review)
        output = Path(self.temp_dir.name) / "topic-1.md"
        state = {"events": []}

        command_literature_synthesis(
            state,
            [
                "write related work only about topic 1",
                "--writer",
                "deterministic",
                "--output",
                str(output),
            ],
        )

        markdown = output.read_text(encoding="utf-8")
        persisted = read_review_state()
        self.assertIn("Topic 1 Provenance Systems", markdown)
        self.assertNotIn("Topic 2 Conversational Interfaces", markdown)
        self.assertEqual(persisted["grounding_selections"][-1]["artifact_path"], str(output))
        self.assertEqual(state["events"][-1]["type"], "literature-synthesis")

    def test_unannotated_cite_paper_is_bibliography_only_in_fallback(self) -> None:
        review = sample_review()
        review["papers"][0]["annotations"] = []
        selection = {
            "id": "G-bibliography-only",
            "request": "write related work about topic 1, include P001",
            "scope": "topic 1",
            "included_paper_ids": ["P001"],
            "excluded_paper_ids": [],
            "eligible_session_paper_ids": ["P001", "P002", "P003"],
            "selected_paper_ids": ["P001"],
            "selected_evidence": [
                {
                    "observation_id": "O001",
                    "paper_id": "P001",
                    "task_relation": "contextual",
                    "evidence_refs": [],
                }
            ],
            "evidence_sufficiency": {"status": "insufficient"},
        }
        output = Path(self.temp_dir.name) / "bibliography-only.md"
        state = {"events": []}

        write_literature_synthesis_selection(
            state,
            review,
            selection,
            output,
            writer_provider="deterministic",
        )

        markdown = output.read_text(encoding="utf-8")
        bibliography = output.with_name("bibliography-only-references.bib").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("Topic 1 Provenance Systems", markdown)
        self.assertIn("Topic 1 Provenance Systems", bibliography)
        self.assertIn("note = {not annotated}", bibliography)
        self.assertEqual(
            selection["bibliography_path"],
            str(output.with_name("bibliography-only-references.bib")),
        )

    def test_failed_reference_export_still_shows_absolute_artifact_path(self) -> None:
        review = sample_review()
        selection = {
            "id": "G-path-visible",
            "request": "write related work about topic 1",
            "scope": "topic 1",
            "selected_paper_ids": ["P001"],
            "selected_evidence": [
                {
                    "observation_id": "O001",
                    "paper_id": "P001",
                    "evidence_refs": [{"annotation_id": "A001"}],
                }
            ],
            "evidence_sufficiency": {"status": "partial"},
        }
        output = Path(self.temp_dir.name) / "visible-output.md"
        output.write_text("# Evidence artifact\n", encoding="utf-8")

        with (
            patch("cli.write_academic_synthesis", side_effect=ValueError("writer failed")),
            patch("cli.write_scoped_review_artifact", return_value=output),
            patch(
                "cli.write_synthesis_bibliography",
                side_effect=ValueError("references failed"),
            ),
            patch("cli.render_compact_panel") as render_panel,
        ):
            result = write_literature_synthesis_selection(
                {"events": []},
                review,
                selection,
                output,
                writer_provider="deterministic",
            )

        self.assertEqual(result, output)
        rows = dict(render_panel.call_args.args[1])
        self.assertEqual(rows["Related work"], str(output.resolve()))
        self.assertEqual(rows["Output folder"], str(output.parent.resolve()))
        self.assertEqual(rows["References"], "Not generated; see the warning above")

    def test_revision_command_uses_latest_completed_synthesis_and_records_version(self) -> None:
        artifact = Path(self.temp_dir.name) / "related-work.md"
        artifact.write_text("# Related Work\n", encoding="utf-8")
        review = sample_review()
        review["active_grounding_selection_id"] = "G-revise"
        review["grounding_selections"] = [
            {
                "id": "G-revise",
                "used_at": "2026-08-26T10:00:00",
                "artifact_path": str(artifact),
                "academic_writer": {"prose_completed": True, "model": "test-model"},
            }
        ]
        write_review_state(review)
        revised = artifact.with_name("related-work-revision-01.md")
        revised.write_text("# Revised Related Work\n", encoding="utf-8")
        record = revised.with_name("related-work-revision-01-revision.json")
        record.write_text("{}\n", encoding="utf-8")
        state = {"events": []}
        result = {
            "revision_id": "LR-G-revise-01",
            "revision_number": 1,
            "parent_path": str(artifact),
            "output_path": str(revised),
            "bibliography_path": "",
            "record_path": str(record),
            "change_summary": ["Shortened the opening."],
        }

        with (
            patch(
                "cli.write_academic_synthesis_revision",
                return_value=result,
            ) as revise,
            patch("cli.render_compact_panel") as panel,
        ):
            command_literature_revise(
                state,
                ["Shorten", "only", "the", "opening."],
            )

        revise.assert_called_once()
        self.assertEqual(
            revise.call_args.args[1],
            "Shorten only the opening.",
        )
        self.assertEqual(revise.call_args.kwargs["model"], "test-model")
        rows = dict(panel.call_args.args[1])
        self.assertEqual(rows["Related work"], str(revised.resolve()))
        self.assertEqual(state["events"][-1]["type"], "literature-revision")
        self.assertEqual(read_review_state()["current_step"], "synthesis_revised")

    def test_semantic_observation_separates_fact_interpretation_and_intent(self) -> None:
        review = sample_review()
        observations = rebuild_semantic_observations(review, ["P001"], source="test")
        theme_records = [
            item for item in observations if "workflow provenance" in item["themes"]
        ]
        descriptive = next(item for item in theme_records if item["form"] == "descriptive")
        annotation_record = next(
            item
            for item in theme_records
            if item["form"] == "explicit"
            and item.get("semantic_role") == "annotation_evidence"
        )
        judgment_record = next(
            item
            for item in theme_records
            if item["form"] == "explicit"
            and item.get("semantic_role") == "evidence_use_judgment"
        )
        inferred = next(item for item in theme_records if item["form"] == "inferred")

        self.assertIn("saved 1 annotation", descriptive["observed_fact"])
        self.assertTrue(annotation_record["evidence_refs"])
        self.assertEqual(judgment_record["judgment"], "cite")
        self.assertIn("workflow provenance", inferred["content"])
        self.assertIn(annotation_record["observation_id"], inferred["derived_from"])
        self.assertEqual(inferred["provenance"]["pages"], ["1"])
        for record in theme_records:
            self.assertTrue(
                {
                    "observation_id",
                    "form",
                    "content",
                    "entity_refs",
                    "artifact_refs",
                    "episode_ids",
                    "event_ids",
                    "source_basis",
                    "confidence",
                    "uncertainty",
                    "derived_from",
                    "created_at",
                    "supersedes",
                }.issubset(record)
            )

    def test_unjudged_highlight_keeps_alternative_intent_interpretations(self) -> None:
        review = sample_review()
        review["papers"][0]["status"] = "unread"
        observation = next(
            item
            for item in rebuild_semantic_observations(review, ["P001"], source="test")
            if "workflow provenance" in item["themes"]
            and item.get("form") == "inferred"
            and item.get("semantic_role") == "evidence_use_judgment"
        )

        self.assertLess(observation["confidence"], 1.0)
        self.assertTrue(observation["alternatives"])
        self.assertTrue(observation["derived_from"])
        self.assertEqual(observation["source_basis"], "algorithmic_annotation_use_inference")

    def test_negative_constraint_excludes_matching_cite_evidence(self) -> None:
        review = sample_review()
        review["papers"].append(
            {
                "id": "P004",
                "title": "Topic 1 Programming Agent Systems",
                "status": "cite",
                "tags": ["topic-1", "programming-only"],
                "notes": [],
                "annotations": [
                    annotation(
                        "Topic 1 is evaluated only with programming agents.",
                        "software engineering",
                        5,
                    )
                ],
            }
        )
        selection = build_grounding_selection(
            review,
            "write related work about topic 1, exclude programming-only agents",
        )

        self.assertEqual(selection["negative_constraints"], ["programming-only agents"])
        self.assertNotIn("P004", selection["selected_paper_ids"])
        excluded = {item["paper_id"]: item["reason"] for item in selection["excluded"]}
        self.assertIn("negative constraint", excluded["P004"])

    def test_natural_language_paper_exclusions_are_task_local(self) -> None:
        review = sample_review()
        original_statuses = {paper["id"]: paper["status"] for paper in review["papers"]}

        selection = build_grounding_selection(
            review,
            "write related work about topic 1, exclude P001 and P003",
        )

        self.assertEqual(selection["excluded_paper_ids"], ["P001", "P003"])
        self.assertEqual(selection["negative_constraints"], [])
        excluded = {item["paper_id"]: item["reason"] for item in selection["excluded"]}
        self.assertEqual(excluded["P001"], "explicitly excluded for this task")
        self.assertEqual(excluded["P003"], "explicitly excluded for this task")
        self.assertEqual(
            {paper["id"]: paper["status"] for paper in review["papers"]},
            original_statuses,
        )

    def test_synthesis_exclude_papers_flag_is_persisted_in_selection(self) -> None:
        review = sample_review()
        write_review_state(review)
        output = Path(self.temp_dir.name) / "excluded.md"
        state = {"events": []}

        command_literature_synthesis(
            state,
            [
                "write related work about topic 1",
                "--exclude-papers",
                "P001,P003",
                "--writer",
                "deterministic",
                "--force",
                "--output",
                str(output),
            ],
        )

        persisted = read_review_state()
        self.assertEqual(
            persisted["grounding_selections"][-1]["excluded_paper_ids"],
            ["P001", "P003"],
        )
        self.assertEqual(persisted["papers"][0]["status"], "cite")

    def test_search_provenance_and_cite_create_contextual_paper_prior(self) -> None:
        review = sample_review()
        paper = review["papers"][0]
        paper["title"] = "Adaptive User Profiles"
        paper["added_from"] = {
            "kind": "search",
            "query": '"interaction history" human-agent collaboration',
        }
        paper["provenance"] = [paper["added_from"]]
        paper["annotations"] = [
            annotation(
                "Customized interactions adapt to individual preferences.",
                "evaluation/method",
                8,
            ),
            annotation(
                "This unrelated passage only discusses image rendering.",
                "evaluation/method",
                9,
            ),
        ]
        review["papers"][1]["status"] = "unread"

        selection = build_grounding_selection(
            review,
            "write related work about interaction history",
        )

        self.assertEqual(selection["selected_paper_ids"], ["P001"])
        self.assertEqual(selection["direct_paper_ids"], [])
        self.assertEqual(selection["contextual_paper_ids"], ["P001"])
        self.assertEqual(len(selection["selected_annotation_ids"]), 1)
        self.assertEqual(selection["evidence_sufficiency"]["status"], "partial")
        self.assertEqual(
            selection["evidence_sufficiency"]["output_mode"],
            "evidence_limited_synthesis",
        )

    def test_explicit_include_can_select_annotated_maybe_paper(self) -> None:
        review = sample_review()
        review["papers"][0]["status"] = "maybe"

        selection = build_grounding_selection(
            review,
            "write related work about topic 1, include P001",
        )

        self.assertEqual(selection["included_paper_ids"], ["P001"])
        self.assertEqual(selection["inclusion_mode"], "explicit_papers")
        self.assertEqual(selection["selected_paper_ids"], ["P001"])
        excluded = {
            item["paper_id"]: item["reason"]
            for item in selection["excluded"]
        }
        self.assertEqual(
            excluded["P002"],
            "outside the explicit paper inclusion range",
        )

    def test_synthesis_verification_defaults_include_range_without_prompts(self) -> None:
        review = sample_review()
        with (
            patch("cli.interactive_available", return_value=True),
            patch("cli.choose_action") as choose,
        ):
            verified = verify_synthesis_paper_inclusion(
                review,
                "write related work about topic 1",
            )

        choose.assert_not_called()
        self.assertTrue(verified.endswith("include papers P001, P002"))

    def test_explicit_exclusion_adds_default_include_without_prompt(self) -> None:
        review = sample_review()
        with (
            patch("cli.interactive_available", return_value=True),
            patch("cli.choose_action") as choose,
        ):
            verified = verify_synthesis_paper_inclusion(
                review,
                "write related work about topic 1, exclude P003",
            )

        choose.assert_not_called()
        self.assertEqual(
            verified,
            (
                "write related work about topic 1, exclude P003, "
                "include papers P001, P002"
            ),
        )

    def test_no_range_defaults_without_separate_exclusion_prompt(self) -> None:
        review = sample_review()
        with (
            patch("cli.interactive_available", return_value=True),
            patch("cli.choose_action") as choose,
        ):
            verified = verify_synthesis_paper_inclusion(
                review,
                "write related work about topic 1",
            )

        choose.assert_not_called()
        self.assertEqual(
            verified,
            "write related work about topic 1, include papers P001, P002",
        )

    def test_explicit_citation_range_keeps_unmatched_papers_for_bibliography(self) -> None:
        review = sample_review()

        verified = verify_synthesis_paper_inclusion(
            review,
            "write related work about topic 1",
        )
        selection = build_grounding_selection(review, verified)

        self.assertEqual(selection["citation_range_paper_ids"], ["P001", "P002"])
        self.assertEqual(selection["selected_paper_ids"], ["P001"])
        self.assertEqual(selection["direct_paper_ids"], ["P001"])
        self.assertEqual(
            selection["contextual_or_unmatched_paper_ids"],
            ["P002"],
        )
        excluded = {
            item["paper_id"]: item["reason"]
            for item in selection["excluded"]
        }
        self.assertIn("unrelated to the task scope", excluded["P002"])

    def test_explicit_paper_inclusion_does_not_prompt_for_exclusions(self) -> None:
        review = sample_review()
        with (
            patch("cli.interactive_available", return_value=True),
            patch("cli.choose_action") as choose,
        ):
            verified = verify_synthesis_paper_inclusion(
                review,
                "write related work about topic 1, include P001",
            )

        choose.assert_not_called()
        self.assertEqual(
            verified,
            "write related work about topic 1, include P001",
        )

    def test_both_paper_directives_skip_synthesis_verification(self) -> None:
        review = sample_review()
        request = (
            "write related work about topic 1, include P001 and P002, exclude P003"
        )
        with (
            patch("cli.interactive_available", return_value=True),
            patch("cli.choose_action") as choose,
        ):
            verified = verify_synthesis_paper_inclusion(review, request)

        choose.assert_not_called()
        self.assertEqual(verified, request)

    def test_programming_only_constraint_keeps_broader_interaction_history_evidence(self) -> None:
        review = sample_review()
        review["papers"].append(
            {
                "id": "P004",
                "title": "Interaction Histories Across Human-AI Workflows",
                "status": "cite",
                "tags": ["human-ai-collaboration"],
                "notes": [],
                "annotations": [
                    annotation(
                        "The workflow provenance spans writing and programming scenarios.",
                        "workflow provenance",
                        6,
                    )
                ],
            }
        )

        selection = build_grounding_selection(
            review,
            "find more papers about interaction history, exclude programming-only agents",
            task_type="followup_search",
        )

        self.assertIn("P004", selection["selected_paper_ids"])

    def test_readback_filters_unrelated_annotations_at_annotation_level(self) -> None:
        review = sample_review()
        readback = build_literature_readback(
            review,
            ["P001"],
            request="summarize evidence about workflow provenance",
        )

        self.assertEqual(readback["relation_counts"].get("direct"), 1)
        self.assertEqual(readback["relation_counts"].get("unrelated"), 1)
        selected_refs = [
            ref
            for observation in readback["semantic_observations"]
            for ref in observation.get("evidence_refs", [])
        ]
        self.assertEqual(len(selected_refs), 1)
        self.assertIn("workflow provenance", selected_refs[0]["text"].lower())

    def test_contradictory_annotation_is_not_counted_as_support(self) -> None:
        review = sample_review()
        review["papers"][0]["annotations"] = [
            annotation(
                "The system does not preserve workflow provenance across sessions.",
                "workflow provenance",
                5,
            )
        ]
        review["papers"][1]["status"] = "unread"

        selection = build_grounding_selection(
            review,
            "write related work about workflow provenance",
        )
        scoped = grounded_review_view(review, selection)

        self.assertEqual(selection["direct_paper_ids"], [])
        self.assertEqual(selection["contradictory_paper_ids"], ["P001"])
        self.assertEqual(selection["evidence_sufficiency"]["status"], "insufficient")
        claim = scoped["claim_evidence_ledger"][0]
        self.assertEqual(claim["supporting_evidence"], [])
        self.assertTrue(claim["contradicting_evidence"])
        self.assertEqual(claim["contradiction_status"], "contradicted")

    def test_selection_contains_claims_and_evidence_sufficiency(self) -> None:
        review = sample_review()
        selection = build_grounding_selection(review, "write related work only about topic 1")
        scoped = grounded_review_view(review, selection)

        self.assertTrue(selection["selected_claim_ids"])
        self.assertEqual(selection["evidence_sufficiency"]["status"], "partial")
        self.assertEqual(
            {item["claim_id"] for item in scoped["claim_evidence_ledger"]},
            set(selection["selected_claim_ids"]),
        )
        claim = scoped["claim_evidence_ledger"][0]
        self.assertTrue(claim["supporting_evidence"])
        self.assertIn("page", claim["supporting_evidence"][0])
        self.assertEqual(claim["contradiction_status"], "not_assessed")

    def test_interaction_events_are_aggregated_into_intent_free_reading_episode(self) -> None:
        review = sample_review()
        append_review_interaction_events(
            review,
            [
                {"type": "paper_opened", "object_type": "paper", "object_id": "P001"},
                {
                    "type": "annotation_added",
                    "object_type": "annotation",
                    "paper_id": "P001",
                    "annotation": {"page": 1, "text": "workflow provenance"},
                },
            ],
            source="pdf",
            session_id="pdf-session-1",
        )

        self.assertEqual(len(review["interaction_episodes"]), 1)
        episode = review["interaction_episodes"][0]
        self.assertEqual(episode["session_id"], "pdf-session-1")
        self.assertEqual(episode["paper_ids"], ["P001"])
        self.assertEqual(episode["activity_type"], "paper_reading")
        self.assertEqual(episode["operation_sequence"], ["paper_opened", "annotation_added"])
        self.assertNotIn("inferred_intent", episode)
        self.assertNotIn("intent_confidence", episode)
        self.assertEqual(len(episode["event_ids"]), 2)

    def test_switching_papers_creates_distinct_reading_episodes(self) -> None:
        review = sample_review()
        append_review_interaction_events(
            review,
            [
                {"type": "paper_opened", "object_type": "paper", "object_id": "P001"},
                {"type": "annotation_added", "paper_id": "P001"},
                {"type": "paper_opened", "object_type": "paper", "object_id": "P002"},
                {"type": "annotation_added", "paper_id": "P002"},
            ],
            source="pdf",
            session_id="pdf-session-switch",
        )

        episodes = [
            episode
            for episode in review["interaction_episodes"]
            if episode.get("session_id") == "pdf-session-switch"
        ]
        self.assertEqual([episode["paper_ids"] for episode in episodes], [["P001"], ["P002"]])
        self.assertTrue(all(episode["activity_type"] == "paper_reading" for episode in episodes))

    def test_identity_merge_preserves_alias_and_incoming_metadata(self) -> None:
        review = {"review_id": "R-identity", "papers": []}
        first, created = upsert_paper(
            review,
            {
                "title": "Borrowed Surfaces for Human AI Collaboration",
                "authors": ["Yin Mei"],
                "year": "2026",
                "doi": "10.1234/example.1",
            },
            source="browser",
        )
        merged, created_again = upsert_paper(
            review,
            {
                "title": "Borrowed Surfaces: Human-AI Collaboration",
                "authors": ["Y. Mei"],
                "year": "2026",
                "doi": "https://doi.org/10.1234/example.1",
                "venue": "CHI",
            },
            source="zotero",
        )

        self.assertTrue(created)
        self.assertFalse(created_again)
        self.assertEqual(first["id"], merged["id"])
        self.assertIn("Borrowed Surfaces: Human-AI Collaboration", merged["identity_aliases"])
        self.assertTrue(any(item["source"] == "zotero" for item in merged["sources"]))
        self.assertTrue(any(item["field"] == "title" for item in merged["metadata_history"]))

    def test_identity_merge_uses_title_year_and_author_without_external_id(self) -> None:
        review = {"review_id": "R-fuzzy-identity", "papers": []}
        first, _ = upsert_paper(
            review,
            {
                "title": "Interaction Histories for Human AI Collaboration",
                "authors": ["Yin Mei"],
                "year": "2026",
            },
            source="browser",
        )
        merged, created = upsert_paper(
            review,
            {
                "title": "Interaction History for Human-AI Collaboration",
                "authors": ["Y. Mei"],
                "year": "2026",
            },
            source="zotero",
        )

        self.assertFalse(created)
        self.assertEqual(first["id"], merged["id"])
        self.assertEqual(len(review["papers"]), 1)

    def test_conflicting_external_ids_prevent_fuzzy_title_merge(self) -> None:
        review = {"review_id": "R-conflicting-identity", "papers": []}
        upsert_paper(
            review,
            {"title": "Shared Paper Title for Collaboration", "doi": "10.1234/first"},
            source="browser",
        )
        second, created = upsert_paper(
            review,
            {"title": "Shared Paper Title for Collaboration", "doi": "10.1234/second"},
            source="zotero",
        )

        self.assertTrue(created)
        self.assertEqual(second["id"], "P002")
        self.assertEqual(len(review["papers"]), 2)

    def test_shared_scholar_source_page_does_not_merge_distinct_papers(self) -> None:
        review = {"review_id": "R-source-page", "papers": []}
        source_page = "https://scholar.google.com/scholar?q=workflow+provenance"
        first, _ = upsert_paper(
            review,
            {
                "title": "Workflow Provenance in Scientific Systems",
                "url": "https://example.org/scientific-provenance",
                "source_page_url": source_page,
            },
            source="web_observed",
        )
        second, created = upsert_paper(
            review,
            {
                "title": "Human AI Coordination Through Interaction Histories",
                "url": "https://example.org/interaction-histories",
                "source_page_url": source_page,
            },
            source="web_observed",
        )

        self.assertTrue(created)
        self.assertEqual(first["id"], "P001")
        self.assertEqual(second["id"], "P002")
        self.assertEqual(len(review["papers"]), 2)

    def test_observed_import_returns_unique_ids_for_true_duplicates(self) -> None:
        review = {"review_id": "R-observed-duplicates", "papers": []}
        candidates = [
            {
                "title": "Provenance for Collaborative Workflows",
                "doi": "10.1234/provenance.1",
                "url": "https://example.org/version-one",
            },
            {
                "title": "Provenance for Collaborative Workflows",
                "doi": "https://doi.org/10.1234/provenance.1",
                "url": "https://example.org/version-two",
            },
        ]

        result = import_web_observed_papers(review, candidates=candidates)

        self.assertEqual(result["paper_ids"], ["P001"])
        self.assertEqual(result["created"], 1)
        self.assertEqual(result["updated"], 1)
        self.assertEqual(len(review["papers"]), 1)

    def test_insufficient_grounding_stops_synthesis_without_force(self) -> None:
        review = sample_review()
        for paper in review["papers"]:
            paper["status"] = "reject"
        write_review_state(review)
        output = Path(self.temp_dir.name) / "should-not-exist.md"
        state = {"events": []}

        with patch("cli.interactive_available", return_value=False):
            command_literature_synthesis(
                state,
                [
                    "write related work about an unsupported topic",
                    "--writer",
                    "deterministic",
                    "--output",
                    str(output),
                ],
            )

        self.assertFalse(output.exists())
        self.assertEqual(state["events"][-1]["type"], "literature-synthesis-blocked")

    def test_forced_insufficient_output_is_recorded_as_scaffold_not_synthesis(self) -> None:
        review = sample_review()
        for paper in review["papers"]:
            paper["status"] = "reject"
        write_review_state(review)
        output = Path(self.temp_dir.name) / "evidence-limited.md"
        state = {"events": []}

        command_literature_synthesis(
            state,
            [
                "write an evidence-limited scaffold about unsupported history",
                "--writer",
                "deterministic",
                "--force",
                "--output",
                str(output),
            ],
        )

        persisted = read_review_state()
        self.assertTrue(output.exists())
        self.assertEqual(persisted["current_step"], "evidence_limited_scaffold_written")
        self.assertEqual(
            persisted["grounding_selections"][-1]["artifact_kind"],
            "evidence_limited_scaffold",
        )

    def test_confirmed_plan_writes_evidence_limited_output_without_second_route_prompt(self) -> None:
        review = sample_review()
        for paper in review["papers"]:
            paper["status"] = "reject"
        write_review_state(review)
        output = Path(self.temp_dir.name) / "kept-in-cli.md"
        state = {"events": [], "route_decisions": []}

        with (
            patch("cli.interactive_available", return_value=True),
            patch("cli.choose_action", return_value="generate"),
            patch(
                "cli.verify_synthesis_paper_inclusion",
                side_effect=lambda _review, request: request,
            ),
        ):
            command_literature_synthesis(
                state,
                [
                    "write related work about unsupported workflow provenance",
                    "--writer",
                    "deterministic",
                    "--output",
                    str(output),
                ],
            )

        persisted = read_review_state()
        self.assertTrue(output.exists())
        self.assertEqual(
            persisted["grounding_selections"][-1]["artifact_kind"],
            "evidence_limited_scaffold",
        )
        self.assertEqual(state["route_decisions"], [])
        self.assertEqual(state["events"][-1]["type"], "literature-synthesis")

    def test_corpus_synthesis_organizes_after_plan_and_excludes_unrelated_papers(self) -> None:
        self._assert_synthesis_organization("corpus_first")

    def test_search_synthesis_also_requires_structure_confirmation(self) -> None:
        self._assert_synthesis_organization("search_first")

    def test_search_structure_cancellation_prevents_writing(self) -> None:
        self._assert_synthesis_organization("search_first", confirmed=False)

    def _assert_synthesis_organization(self, origin, confirmed=True) -> None:
        import cli

        review = sample_review()
        review["workflow_origin"] = origin
        initial_selection = {
            "id": "G-plan",
            "request": "write related work about topic 1",
            "scope": "topic 1",
            "citation_range_paper_ids": ["P001", "P002", "P003"],
            "included_paper_ids": ["P001", "P002", "P003"],
            "excluded_paper_ids": [],
            "selected_paper_ids": ["P001", "P002"],
            "direct_paper_ids": ["P001"],
            "contextual_paper_ids": ["P002"],
            "contradictory_paper_ids": [],
            "negative_constraints": ["programming-only agents"],
            "paper_evidence_review": [
                {
                    "paper_id": "P003",
                    "relation": "unrelated",
                    "reason": "Its annotation does not address topic 1.",
                }
            ],
            "evidence_sufficiency": {"status": "sufficient"},
        }
        final_selection = {
            "id": "G-final",
            "selected_paper_ids": ["P001", "P002"],
            "direct_paper_ids": ["P001"],
            "contextual_paper_ids": ["P002"],
            "selected_evidence": [],
            "evidence_sufficiency": {"status": "sufficient"},
        }
        state = {"events": []}
        with (
            patch("cli.load_literature_review_or_warn", return_value=review),
            patch(
                "cli.checkpoint_literature_evidence",
                return_value={"id": "CP-1", "path": "checkpoint.json"},
            ),
            patch("cli.refresh_review_citation_metadata", return_value={}),
            patch(
                "cli.verify_synthesis_paper_inclusion",
                side_effect=lambda _review, request: request,
            ),
            patch("cli.build_grounding_selection", return_value=initial_selection),
            patch(
                "cli.synthesis_evidence_adjudication",
                return_value=(initial_selection, {"status": "completed"}),
            ),
            patch("cli.synthesis_metadata_resolution", return_value={"status": "ready"}),
            patch("cli.confirm_synthesis_plan", return_value=("generate", None)),
            patch("cli.interactive_available", return_value=True),
            patch("cli._corpus_category_prompt", return_value=confirmed) as organize,
            patch("cli.create_grounding_selection", return_value=final_selection) as create,
            patch("cli.write_review_state"),
            patch("cli.write_literature_synthesis_selection") as write,
        ):
            cli.command_literature_synthesis(state, ["write related work about topic 1"])

        organize.assert_called_once_with(review, ["P001", "P002"])
        if not confirmed:
            create.assert_not_called()
            write.assert_not_called()
            return
        final_request = create.call_args.args[1]
        if origin == "corpus_first":
            self.assertIn("include papers P001, P002", final_request)
            self.assertIn("exclude papers P003", final_request)
            self.assertIn("exclude programming-only agents", final_request)
        self.assertEqual(
            final_selection["confirmed_citation_range_paper_ids"],
            ["P001", "P002", "P003"],
        )
        self.assertEqual(final_selection["confirmed_unrelated_paper_ids"], ["P003"])
        self.assertEqual(final_selection["direct_paper_ids"], ["P001"])
        self.assertEqual(final_selection["contextual_paper_ids"], ["P002"])
        self.assertEqual(
            final_selection["paper_evidence_review"],
            initial_selection["paper_evidence_review"],
        )
        self.assertEqual(
            final_selection["paper_evidence_review"][0]["relation"],
            "unrelated",
        )
        write.assert_called_once()

    def test_synthesis_evidence_supported_papers_require_selected_annotation_refs(self) -> None:
        import cli

        selection = {
            "citation_range_paper_ids": ["P001", "P002", "P003"],
            "direct_paper_ids": ["P001", "P002"],
            "contextual_paper_ids": ["P003"],
            "selected_evidence": [
                {
                    "paper_id": "P001",
                    "task_relation": "direct",
                    "evidence_refs": [{"annotation_id": "A001"}],
                },
                {
                    "paper_id": "P003",
                    "task_relation": "contextual",
                    "evidence_refs": [{"annotation_id": "A003"}],
                },
            ],
        }

        self.assertEqual(
            cli.synthesis_evidence_supported_paper_ids(selection),
            ["P001", "P003"],
        )

    def test_synthesis_continues_when_citation_metadata_is_incomplete(self) -> None:
        import cli

        review = sample_review()
        initial_selection = {
            "id": "G-plan",
            "request": "write related work about topic 1",
            "scope": "topic 1",
            "citation_range_paper_ids": ["P001"],
            "included_paper_ids": ["P001"],
            "excluded_paper_ids": [],
            "selected_paper_ids": ["P001"],
            "direct_paper_ids": ["P001"],
            "contextual_paper_ids": [],
            "contradictory_paper_ids": [],
            "paper_evidence_review": [],
            "evidence_sufficiency": {"status": "sufficient"},
        }
        final_selection = {
            "id": "G-final",
            "selected_paper_ids": ["P001"],
            "direct_paper_ids": ["P001"],
            "contextual_paper_ids": [],
            "selected_evidence": [],
            "evidence_sufficiency": {"status": "sufficient"},
        }
        metadata = {
            "status": "blocked",
            "records": [
                {
                    "paper_id": "P001",
                    "status": "incomplete",
                    "issues": ["missing venue"],
                }
            ],
        }
        with (
            patch("cli.load_literature_review_or_warn", return_value=review),
            patch(
                "cli.checkpoint_literature_evidence",
                return_value={"id": "CP-1", "path": "checkpoint.json"},
            ),
            patch("cli.refresh_review_citation_metadata", return_value={}),
            patch(
                "cli.verify_synthesis_paper_inclusion",
                side_effect=lambda _review, request: request,
            ),
            patch("cli.build_grounding_selection", return_value=initial_selection),
            patch(
                "cli.synthesis_evidence_adjudication",
                return_value=(initial_selection, {"status": "completed"}),
            ),
            patch("cli.synthesis_metadata_resolution", return_value=metadata),
            patch("cli.confirm_synthesis_plan", return_value=("generate", None)),
            patch("cli.interactive_available", return_value=False),
            patch("cli.create_grounding_selection", return_value=final_selection),
            patch("cli.write_review_state"),
            patch("cli.write_literature_synthesis_selection") as write,
        ):
            cli.command_literature_synthesis(
                {"events": []},
                ["write related work about topic 1"],
            )

        write.assert_called_once()
        self.assertTrue(final_selection["allow_incomplete_citation_metadata"])
        self.assertEqual(final_selection["citation_metadata"], metadata)

    def test_synthesis_metadata_refresh_scopes_zotero_snapshot_to_selected_papers(self) -> None:
        import cli

        review = sample_review()
        selection = {
            "direct_paper_ids": ["P001"],
            "contextual_paper_ids": [],
            "citation_range_paper_ids": ["P001"],
        }
        snapshot = {
            "ok": True,
            "papers": [
                {"paper_id": "P001", "title": "Selected"},
                {"paper_id": "P999", "title": "Unrelated library item"},
            ],
        }
        scoped = {"ok": True, "papers": [snapshot["papers"][0]]}
        with (
            patch("cli.read_zotero_snapshot", return_value=snapshot),
            patch(
                "cli.scope_zotero_snapshot_to_review_papers",
                return_value=scoped,
            ) as scope,
            patch("cli.upsert_zotero_bridge_items") as upsert,
            patch("cli.synthesis_bibliography_papers", return_value=[]),
            patch(
                "cli.resolve_review_metadata",
                return_value={"status": "ready", "records": []},
            ),
            patch("cli.write_review_state"),
        ):
            cli.synthesis_metadata_resolution(review, selection)

        scope.assert_called_once_with(review, snapshot, ["P001"])
        self.assertEqual(upsert.call_args.args[1], [snapshot["papers"][0]])

    def test_project_brief_yes_starts_literature_review_with_preserved_context(self) -> None:
        import cli

        prompt = (
            "We are designing a research system that preserves interaction history "
            "to support continuity in human-AI workflows."
        )
        analysis = {
            "is_project_brief": True,
            "literature_review_relevant": True,
            "summary": "A system for preserving interaction history across human-AI workflows.",
            "literature_scope": "interaction history and continuity in human-AI workflows",
            "scope_facets": ["interaction history", "human-AI workflows"],
            "confidence": 0.94,
        }
        state = {"events": [], "decisions": [], "route_decisions": []}
        with (
            patch("cli.resolve_gephi_case_request", return_value=None),
            patch("cli.read_active_gephi_session", return_value=None),
            patch("cli.read_review_state", return_value=None),
            patch(
                "cli.analyze_project_brief_for_literature_with_claude",
                return_value=(analysis, "Claude (test)"),
            ),
            patch("cli.interactive_available", return_value=True),
            patch("cli.choose_action", return_value="yes"),
            patch("cli.command_literature_review") as start_review,
            patch("cli.semantic_external_app_decision") as semantic_route,
        ):
            handle_natural_prompt(state, prompt)

        semantic_route.assert_not_called()
        start_review.assert_called_once()
        call = start_review.call_args
        self.assertEqual(call.args, (state, [prompt]))
        self.assertEqual(
            call.kwargs["project_brief"]["raw_input"],
            prompt,
        )
        self.assertEqual(
            call.kwargs["request_analysis"]["source"],
            "project_brief_invitation",
        )

    def test_project_brief_no_keeps_context_without_starting_review(self) -> None:
        prompt = (
            "Our research project studies interaction history and continuity "
            "across human-AI workflows."
        )
        analysis = {
            "is_project_brief": True,
            "literature_review_relevant": True,
            "summary": "A study of interaction history and continuity in human-AI workflows.",
            "literature_scope": "interaction history and continuity in human-AI workflows",
            "scope_facets": ["interaction history", "human-AI workflows"],
            "confidence": 0.91,
        }
        state = {"events": [], "decisions": [], "route_decisions": []}
        with (
            patch("cli.resolve_gephi_case_request", return_value=None),
            patch("cli.read_active_gephi_session", return_value=None),
            patch("cli.read_review_state", return_value=None),
            patch(
                "cli.analyze_project_brief_for_literature_with_claude",
                return_value=(analysis, "Claude (test)"),
            ),
            patch("cli.interactive_available", return_value=True),
            patch("cli.choose_action", return_value="no"),
            patch("cli.command_literature_review") as start_review,
            patch("cli.semantic_external_app_decision") as semantic_route,
        ):
            handle_natural_prompt(state, prompt)

        start_review.assert_not_called()
        semantic_route.assert_not_called()
        self.assertEqual(state["project_briefs"][-1]["raw_input"], prompt)

    def test_explicit_paper_search_skips_project_brief_classifier(self) -> None:
        import cli

        prompt = "Find papers about interaction history in human-AI workflows."
        decision = {
            "explicit": True,
            "route": "literature_search",
            "action": "continue",
            "task_frame": {"domain": "literature_review", "intent": "discover"},
        }
        state = {"events": [], "decisions": [], "route_decisions": []}
        with (
            patch("cli.resolve_gephi_case_request", return_value=None),
            patch("cli.read_active_gephi_session", return_value=None),
            patch("cli.read_review_state", return_value=None),
            patch("cli.analyze_project_brief_for_literature_with_claude") as brief,
            patch("cli.semantic_external_app_decision", return_value=decision),
            patch("cli.classify_literature_project_request", return_value={"mode": "new_project"}),
            patch("cli.handle_semantic_external_app_route", return_value=True),
            patch("cli.command_literature_review"),
        ):
            handle_natural_prompt(state, prompt)

        brief.assert_not_called()


if __name__ == "__main__":
    unittest.main()
