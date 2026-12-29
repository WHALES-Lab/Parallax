import json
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
    recommend_next_step,
    record_search_session,
    start_literature_episode,
)
from core.task_semantics import build_task_frame, route_external_app_need


class LiteratureWorkflowWalkthroughTests(unittest.TestCase):
    def setUp(self) -> None:
        self.previous_cwd = Path.cwd()
        self.temp_dir = tempfile.TemporaryDirectory()
        os.chdir(self.temp_dir.name)

    def tearDown(self) -> None:
        os.chdir(self.previous_cwd)
        self.temp_dir.cleanup()

    def test_discovery_reading_grounding_and_synthesis_lifecycle(self) -> None:
        prompt = (
            "I am starting a literature review about how interaction history and "
            "workflow provenance support continuity in human-AI collaboration. "
            "Focus on work since 2020 and exclude programming-only agents."
        )
        review = initialize_review(prompt)
        self.assertEqual(
            review["topic"],
            "how interaction history and workflow provenance support continuity "
            "in human-AI collaboration",
        )
        self.assertIn("interaction history", review["search_queries"][0])
        self.assertIn("workflow provenance", review["search_queries"][0])
        self.assertIn("-programming", review["search_queries"][0])

        events = []
        papers = [
            (
                "Interaction Histories for Resumable Human-AI Workflows",
                "https://arxiv.org/pdf/2401.00001",
                "Alice Smith, Bob Lee",
                "2024",
            ),
            (
                "Provenance-Aware Coordination in Interactive AI Systems",
                "https://arxiv.org/pdf/2401.00002",
                "Casey Jones, Dana Wu",
                "2025",
            ),
            (
                "Persistent Context for Human-AI Task Continuity",
                "https://arxiv.org/pdf/2401.00003",
                "Erin Patel, Frank Kim",
                "2023",
            ),
            (
                "Resumable Mixed-Initiative Workflows",
                "https://arxiv.org/pdf/2401.00004",
                "Grace Lin, Henry Adams",
                "2022",
            ),
            (
                "Coordinating Human and AI Work Across Tools",
                "https://arxiv.org/pdf/2401.00005",
                "Iris Chen, Jordan Bell",
                "2024",
            ),
            (
                "Conversational Interfaces for Long-Running Research Tasks",
                "https://arxiv.org/pdf/2401.00006",
                "Kelly Moore, Luis Garcia",
                "2021",
            ),
            (
                "Activity Traces in Collaborative AI Systems",
                "https://arxiv.org/pdf/2401.00007",
                "Maya Singh, Noah Clark",
                "2020",
            ),
            (
                "Memory Support for Interactive Human-AI Systems",
                "https://arxiv.org/pdf/2401.00008",
                "Olivia Reed, Peter Hall",
                "2025",
            ),
        ]
        for title, url, authors, year in papers:
            events.append(
                {
                    "type": "literature_review_decision",
                    "decision": "add_to_queue",
                    "href": url,
                    "paper_title": title,
                    "nearbyText": (
                        f"{title} {authors} - Proceedings of CHI, {year} - arxiv.org"
                    ),
                }
            )
        events.extend(
            [
                {
                    "type": "literature_review_decision",
                    "decision": "add_to_queue",
                    "href": "https://arxiv.org/pdf/2401.00009",
                    "paper_title": "Accidentally Queued Coding Agent Paper",
                },
                {
                    "type": "literature_review_decision",
                    "decision": "remove_from_queue",
                    "href": "https://arxiv.org/pdf/2401.00009",
                    "paper_title": "Accidentally Queued Coding Agent Paper",
                },
            ]
        )
        search_episode = start_literature_episode(review, "search")
        search_session = record_search_session(
            review,
            {
                "id": 1,
                "event_count": len(events),
                "last_url": "https://scholar.google.com",
                "summary_lines": ["Observed literature search"],
            },
        )
        search_session["source"] = "google_scholar"
        imported = cli.import_literature_search_results(
            review,
            events,
            search_session=search_session,
        )
        finalize_literature_episode(review, search_episode["id"], "browser_closed")
        self.assertEqual(imported["decision_count"], 8)
        self.assertEqual(len(review["papers"]), 8)

        pdf_dir = Path("pdfs")
        pdf_dir.mkdir()
        for index, paper in enumerate(review["papers"], start=1):
            pdf_path = pdf_dir / f"paper-{index}.pdf"
            pdf_path.write_bytes(b"%PDF-1.7\n" + b"0" * 128)
            paper["local_pdf_path"] = str(pdf_path)

        deferred = cli.command_literature_send_to_zotero(
            {"events": []},
            [paper["id"] for paper in review["papers"]],
            defer_import=True,
            source="browser_search",
            review_override=review,
        )
        self.assertEqual(deferred["status"], "deferred")
        self.assertEqual(
            set(review["pending_zotero_import"]["ready_paper_ids"]),
            {f"P{index:03d}" for index in range(1, 9)},
        )

        with (
            patch.object(cli, "read_zotero_snapshot", return_value={"ok": True, "papers": []}),
            patch.object(
                cli,
                "zotero_automatic_import_bridge_status",
                return_value={"ready": True, "launch_ready": False},
            ),
            patch.object(cli, "open_local_app", return_value=True),
        ):
            import_result = cli.command_literature_send_to_zotero(
                {"events": []},
                [paper["id"] for paper in review["papers"]],
                source="close_reading",
                review_override=review,
            )
        self.assertEqual(import_result["status"], "opened")
        self.assertEqual(len(import_result["imported_paper_ids"]), 8)
        import_request_path = (
            Path(".project_cli")
            / "interactions"
            / "literature_review"
            / "zotero"
            / "zotero-import-requests.jsonl"
        )
        import_requests = [
            json.loads(line)
            for line in import_request_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(
            len([item for item in import_requests if item.get("type") == "import_pdf"]),
            8,
        )
        self.assertEqual(
            set(review["pending_zotero_import"]["inflight_paper_ids"]),
            {f"P{index:03d}" for index in range(1, 9)},
        )

        for index, paper in enumerate(review["papers"], start=1):
            paper["zotero_key"] = f"KEY-{index}"
            paper["zotero_item_id"] = 100 + index

        workspace = start_literature_episode(review, "zotero_reading")
        reader_events = []
        for paper in review["papers"]:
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
        self.assertEqual(len(episode_updates["started"]), 8)
        cli.mark_unread_papers_as_read(
            review,
            [paper["id"] for paper in review["papers"]],
            source="Zotero workspace",
        )

        annotation_texts = [
            (
                "Interaction histories preserve task state and support resumption "
                "across human-AI workflow boundaries."
            ),
            (
                "Workflow provenance supports coordination by recording actions, "
                "artifacts, and transitions in interactive AI systems."
            ),
            (
                "Interaction history provides persistent context that helps "
                "collaborators recover prior decisions and continue interrupted "
                "human-AI tasks."
            ),
            (
                "Mixed-initiative workflows benefit from explicit checkpoints "
                "that preserve task progress during resumption."
            ),
            (
                "Workflow provenance supports cross-tool coordination through "
                "shared records of human and AI actions, artifacts, and unresolved work."
            ),
        ]
        annotation_diff = {
            "session_id": "zotero-walkthrough",
            "added": [
                {
                    "key": f"ANN-{index}",
                    "zotero_parent_item_id": 100 + index,
                    "zotero_parent_title": review["papers"][index - 1]["title"],
                    "page": str(index + 2),
                    "type": "highlight",
                    "text": annotation_text,
                }
                for index, annotation_text in enumerate(annotation_texts, start=1)
            ],
            "updated": [],
            "removed": [],
        }
        annotation_result = apply_zotero_pdf_annotation_diff(review, annotation_diff)
        self.assertEqual(annotation_result["added_annotations"], 5)
        citation_result = cli.sync_zotero_citation_preferences(
            review,
            {
                "papers": [
                    {
                        "key": paper["zotero_key"],
                        "itemID": paper["zotero_item_id"],
                        "title": paper["title"],
                        "tags": ["cite"],
                    }
                    for paper in review["papers"]
                ]
            },
            [paper["id"] for paper in review["papers"]],
        )
        self.assertEqual(
            set(citation_result["cited"]),
            {f"P{index:03d}" for index in range(1, 9)},
        )
        finalize_literature_episode(review, workspace["id"], "zotero_closed")

        request = (
            "write related work about interaction history and workflow provenance"
        )
        selection = build_grounding_selection(review, request)
        self.assertEqual(
            set(selection["selected_paper_ids"]),
            {f"P{index:03d}" for index in range(1, 6)},
        )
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
        self.assertEqual(recommendation["app_route"]["route"], "internal")

        output = Path("outputs") / "related-work.md"
        synthesis = write_academic_synthesis(
            review,
            selection,
            output=output,
            provider="deterministic",
        )
        self.assertTrue(output.is_file())
        self.assertTrue(Path(synthesis["bibliography"]).is_file())
        self.assertTrue(Path(synthesis["evidence_packet"]).is_file())
        markdown = output.read_text(encoding="utf-8")
        bibliography = Path(synthesis["bibliography"]).read_text(encoding="utf-8")
        self.assertIn("# Related Work:", markdown)
        self.assertIn("## Citation-ready Evidence Outline", markdown)
        self.assertEqual(bibliography.count("note = {annotated}"), 5)
        self.assertEqual(bibliography.count("note = {not annotated}"), 3)
        for paper in review["papers"]:
            self.assertIn(paper["title"], bibliography)
        for paper in review["papers"][5:]:
            self.assertNotIn(paper["title"], markdown)
        packet = json.loads(Path(synthesis["evidence_packet"]).read_text(encoding="utf-8"))
        self.assertEqual(
            set(packet["bibliography_only_paper_ids"]),
            {"P006", "P007", "P008"},
        )
        pipeline = review["grounding_pipeline_runs"][-1]
        self.assertEqual(pipeline["status"], "completed")
        self.assertEqual(pipeline["evidence_package_id"], packet["package_id"])


if __name__ == "__main__":
    unittest.main()
