from __future__ import annotations

import json
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cli
from literature.academic_synthesis import write_academic_synthesis
from literature.literature_review import (
    apply_zotero_pdf_annotation_diff,
    build_grounding_selection,
    finalize_literature_episode,
    initialize_review,
    mark_paper,
    recommend_next_step,
    record_search_session,
    start_literature_episode,
)
from core.task_semantics import build_task_frame, route_external_app_need


class LiteratureUserStudyScaleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.previous_cwd = Path.cwd()
        self.temp_dir = tempfile.TemporaryDirectory()
        os.chdir(self.temp_dir.name)

    def tearDown(self) -> None:
        os.chdir(self.previous_cwd)
        self.temp_dir.cleanup()

    def test_ten_papers_five_annotated_support_default_synthesis(self) -> None:
        prompt = (
            "I am starting a literature review about how interaction systems and "
            "workflow provenance support continuity, coordination, and task "
            "resumption in human-AI collaboration. Focus on work since 2020 and "
            "exclude programming-only agents."
        )
        review = initialize_review(prompt)
        search_episode = start_literature_episode(review, "search")
        search_session = record_search_session(
            review,
            {
                "id": 1,
                "event_count": 12,
                "last_url": "https://scholar.google.com",
                "summary_lines": ["Observed ten selected literature results."],
            },
        )
        search_session["source"] = "google_scholar"

        events = []
        for index in range(1, 11):
            title = f"Study {index}: Continuity and Provenance in Human-AI Work"
            events.append(
                {
                    "type": "literature_review_decision",
                    "decision": "add_to_queue",
                    "href": f"https://arxiv.org/pdf/2501.{index:05d}",
                    "paper_title": title,
                    "nearbyText": (
                        f"{title} Author {index}A, Author {index}B - CHI, "
                        f"{2020 + index % 6} - arxiv.org"
                    ),
                }
            )
        # Refreshes can replay queue state; repeated decisions must not duplicate papers.
        events.extend([dict(events[1]), dict(events[6])])
        imported = cli.import_literature_search_results(
            review,
            events,
            search_session=search_session,
        )
        finalize_literature_episode(review, search_episode["id"], "browser_closed")

        self.assertEqual(imported["decision_count"], 10)
        self.assertEqual(len(review["papers"]), 10)
        self.assertEqual(
            [paper["id"] for paper in review["papers"]],
            [f"P{index:03d}" for index in range(1, 11)],
        )

        pdf_dir = Path("pdfs")
        pdf_dir.mkdir()
        for index, paper in enumerate(review["papers"], start=1):
            pdf_path = pdf_dir / f"paper-{index}.pdf"
            pdf_path.write_bytes(b"%PDF-1.7\n" + b"0" * 128)
            paper.update(
                {
                    "authors": [f"Author {index}A", f"Author {index}B"],
                    "year": str(2020 + index % 6),
                    "venue": "CHI",
                    "local_pdf_path": str(pdf_path),
                    "zotero_key": f"KEY-{index}",
                    "zotero_item_id": 100 + index,
                }
            )

        deferred = cli.command_literature_send_to_zotero(
            {"events": []},
            [paper["id"] for paper in review["papers"]],
            defer_import=True,
            source="browser_search",
            review_override=review,
        )
        self.assertEqual(deferred["status"], "deferred")
        self.assertEqual(len(review["pending_zotero_import"]["ready_paper_ids"]), 10)

        workspace = start_literature_episode(review, "zotero_reading")
        opened_papers = review["papers"][:7]
        reader_events = []
        for paper in opened_papers:
            reader_events.extend(
                [
                    {
                        "type": "reader_opened",
                        "item": {
                            "key": paper["zotero_key"],
                            "itemID": paper["zotero_item_id"],
                            "title": paper["title"],
                        },
                    },
                    {
                        "type": "reader_closed",
                        "item": {
                            "key": paper["zotero_key"],
                            "itemID": paper["zotero_item_id"],
                            "title": paper["title"],
                        },
                    },
                ]
            )
        episode_updates = cli.sync_zotero_paper_reading_episodes(
            review,
            workspace,
            reader_events,
        )
        cli.mark_unread_papers_as_read(
            review,
            [paper["id"] for paper in opened_papers],
            source="Zotero workspace",
        )
        self.assertEqual(len(episode_updates["started"]), 7)
        self.assertEqual(
            sum(paper.get("reading_status") == "read" for paper in review["papers"]),
            7,
        )

        passages = [
            "Interaction histories preserve task state and support resumption across human-AI workflow boundaries.",
            "Workflow provenance supports coordination by recording actions, artifacts, and transitions in interactive systems.",
            "Persistent interaction context helps users recover goals after interruptions and resume collaborative work.",
            "Provenance records make coordination visible by connecting human and AI contributions to shared artifacts.",
            "Continuity mechanisms preserve prior decisions while collaborators move between applications and sessions.",
        ]
        annotation_diff = {
            "session_id": "zotero-user-study-scale",
            "added": [
                {
                    "key": f"ANN-{index}",
                    "zotero_parent_item_id": 100 + index,
                    "zotero_parent_title": review["papers"][index - 1]["title"],
                    "page": str(index + 2),
                    "type": "highlight",
                    "text": passage,
                }
                for index, passage in enumerate(passages, start=1)
            ],
            "updated": [],
            "removed": [],
        }
        annotation_result = apply_zotero_pdf_annotation_diff(review, annotation_diff)
        self.assertEqual(annotation_result["added_annotations"], 5)

        # Four explicit Zotero cite tags plus one annotation-without-tag follow-up.
        citation_result = cli.sync_zotero_citation_preferences(
            review,
            {
                "papers": [
                    {
                        "key": paper["zotero_key"],
                        "itemID": paper["zotero_item_id"],
                        "title": paper["title"],
                        "tags": ["cite"] if index <= 4 else [],
                    }
                    for index, paper in enumerate(opened_papers, start=1)
                ]
            },
            [paper["id"] for paper in opened_papers],
        )
        self.assertEqual(citation_result["cited"], ["P001", "P002", "P003", "P004"])
        workspace["judgment_paper_ids"] = [paper["id"] for paper in opened_papers]
        workspace["annotation_paper_ids"] = [f"P{index:03d}" for index in range(1, 6)]
        cli.prepare_zotero_judgment_followup(
            review,
            workspace,
            {
                "papers": [
                    {
                        "key": paper["zotero_key"],
                        "itemID": paper["zotero_item_id"],
                        "title": paper["title"],
                        "tags": ["cite"] if index <= 4 else [],
                    }
                    for index, paper in enumerate(opened_papers, start=1)
                ]
            },
        )
        self.assertEqual(workspace["citation_followup_paper_ids"], ["P005"])
        mark_paper(review, "P005", "cite", "User confirmed citation in follow-up.")
        finalize_literature_episode(review, workspace["id"], "zotero_closed")

        request = (
            "write related work about how interaction systems and workflow "
            "provenance support continuity, coordination, and task resumption "
            "in human-AI collaboration"
        )
        selection = build_grounding_selection(review, request)
        self.assertEqual(
            set(selection["selected_paper_ids"]),
            {"P001", "P002", "P003", "P004", "P005"},
        )
        self.assertGreaterEqual(len(selection["direct_paper_ids"]), 2)
        self.assertEqual(selection["task_relevant_annotation_count"], 5)
        self.assertIn(
            selection["evidence_sufficiency"]["status"],
            {"partial", "sufficient"},
        )
        route = route_external_app_need(
            build_task_frame(request),
            literature_review=review,
            sufficiency=selection["evidence_sufficiency"],
        )
        self.assertEqual(route["route"], "internal")
        recommendation = recommend_next_step(review)
        self.assertEqual(recommendation["step"], "synthesis")
        self.assertEqual(len(recommendation["paper_ids"]), 5)
        next_step_output = io.StringIO()
        with (
            patch.object(cli, "RICH_AVAILABLE", False),
            patch("sys.stdout", next_step_output),
        ):
            rendered_recommendation = cli.show_next_step(review)
        self.assertEqual(rendered_recommendation["step"], "synthesis")
        self.assertIn("Write synthesis", next_step_output.getvalue())
        self.assertIn("5 cite-selected papers", next_step_output.getvalue())
        self.assertNotIn("zotero_or_pdf", next_step_output.getvalue())

        output = Path("outputs") / "related-work.md"
        synthesis = write_academic_synthesis(
            review,
            selection,
            output=output,
            provider="deterministic",
        )
        packet = json.loads(Path(synthesis["evidence_packet"]).read_text(encoding="utf-8"))
        bibliography = Path(synthesis["bibliography"]).read_text(encoding="utf-8")
        self.assertTrue(output.is_file())
        self.assertEqual(len(packet["papers"]), 5)
        self.assertEqual(len(packet["evidence"]), 5)
        self.assertTrue(packet["comparative_opportunities"])
        self.assertEqual(bibliography.count("note = {annotated}"), 5)


if __name__ == "__main__":
    unittest.main()
