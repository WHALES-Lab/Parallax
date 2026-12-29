import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

from literature.literature_review import (
    active_literature_episodes,
    create_literature_evidence_checkpoint,
    ensure_review_schema,
    finalize_literature_episode,
    finalize_literature_review_session,
    infer_coverage,
    queue_literature_notification,
    recommend_next_step,
    consume_literature_notifications,
    start_literature_episode,
    write_review_state,
)
from literature.web_observer import dependency_error, start_observed_target_background
import cli
from literature import zotero_bridge


def review_fixture() -> dict:
    return ensure_review_schema(
        {
            "review_id": "R-live-test",
            "topic": "interaction history",
            "prompt": "review interaction history",
            "papers": [
                {
                    "id": "P001",
                    "title": "Interaction History",
                    "status": "cite",
                    "reading_status": "read",
                    "review_ids": ["R-live-test"],
                    "annotations": [],
                    "notes": [],
                    "zotero_key": "KEY-A",
                }
            ],
            "search_sessions": [],
        }
    )


class LiteratureSessionLifecycleTests(unittest.TestCase):
    def test_local_pdf_without_remote_url_is_a_reading_and_import_target(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "local-only.pdf"
            pdf_path.write_bytes(b"%PDF-1.7\n" + b"0" * 128)
            paper = {
                "id": "P001",
                "title": "Local PDF Only",
                "local_pdf_path": str(pdf_path),
            }

            self.assertTrue(cli.paper_has_reading_target(paper))

    def test_windows_pdf_batch_completes_zotero_import_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            inbox = root / "zotero-inbox"
            request_path = root / "zotero-import-requests.jsonl"
            review = review_fixture()
            review["papers"].append(
                {
                    "id": "P002",
                    "title": "Workflow Provenance",
                    "authors": ["B. Author"],
                    "year": "2025",
                    "status": "cite",
                    "reading_status": "unread",
                    "review_ids": ["R-live-test"],
                    "annotations": [],
                    "notes": [],
                }
            )
            for index, paper in enumerate(review["papers"], start=1):
                pdf_path = root / f"paper-{index}.pdf"
                pdf_path.write_bytes(b"%PDF-1.7\n" + b"0" * 128)
                paper["local_pdf_path"] = str(pdf_path)
                paper.setdefault("authors", [f"Author {index}"])
                paper.setdefault("year", "2026")
                paper.pop("zotero_key", None)
                paper.pop("zotero_item_id", None)
            review["pending_zotero_import"] = {
                "status": "pending",
                "paper_ids": ["P001", "P002"],
                "ready_paper_ids": ["P001", "P002"],
                "failed_paper_ids": [],
            }

            output = io.StringIO()
            with (
                patch("sys.stdout", new=output),
                patch.object(cli, "platform_key", return_value="windows"),
                patch.object(cli, "ZOTERO_IMPORT_INBOX", inbox),
                patch.object(
                    zotero_bridge,
                    "ZOTERO_IMPORT_REQUESTS",
                    request_path,
                ),
                patch.object(cli, "read_zotero_snapshot", return_value={"ok": True, "papers": []}),
                patch.object(
                    cli,
                    "zotero_automatic_import_bridge_status",
                    return_value={
                        "ready": False,
                        "launch_ready": True,
                        "reason": "register on launch",
                    },
                ),
                patch.object(cli, "process_running", return_value=False),
                patch.object(cli, "cleanup_zotero_import_manifests"),
                patch.object(cli, "open_local_app", return_value=True) as open_app,
                patch.object(cli, "write_review_state"),
            ):
                result = cli.command_literature_send_to_zotero(
                    copy.deepcopy(cli.DEFAULT_STATE),
                    ["P001", "P002"],
                    review_override=review,
                )

            self.assertEqual(result["status"], "opened")
            self.assertEqual(result["imported_paper_ids"], ["P001", "P002"])
            self.assertEqual(review["pending_zotero_import"]["status"], "importing")
            self.assertEqual(
                review["pending_zotero_import"]["inflight_paper_ids"],
                ["P001", "P002"],
            )
            open_app.assert_called_once_with("Zotero")
            self.assertIn("Alt+Tab", output.getvalue())
            requests = [
                json.loads(line)
                for line in request_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual([item["type"] for item in requests], ["import_pdf", "import_pdf"])
            self.assertEqual(
                {item["paper_id"] for item in requests},
                {"P001", "P002"},
            )
            self.assertEqual(
                {item["collection_name"] for item in requests},
                {result["collection"]},
            )
            self.assertTrue(all(Path(item["path"]).is_file() for item in requests))

            episode = {
                "id": "LE-windows-import",
                "status": "active",
                "phase": "importing",
                "db_path": "",
                "collection": result["collection"],
                "before_db": {"ok": True, "papers": []},
                "before_pdf": {"ok": True, "annotations": []},
                "cursor": {"path": str(root / "events.jsonl"), "offset": 0},
                "scope_paper_ids": ["P001", "P002"],
                "started_at": cli.now(),
                "last_activity_at": cli.now(),
                "paper_ids": [],
                "event_count": 0,
            }
            snapshot = {
                "ok": True,
                "papers": [
                    {
                        "zotero_item_id": 101,
                        "zotero_key": "WINKEY1",
                        "title": review["papers"][0]["title"],
                        "collections": [result["collection"]],
                        "tags": [],
                        "notes": [],
                    },
                    {
                        "zotero_item_id": 102,
                        "zotero_key": "WINKEY2",
                        "title": review["papers"][1]["title"],
                        "collections": [result["collection"]],
                        "tags": [],
                        "notes": [],
                    },
                ],
                "collections": [],
            }
            state = {"literature_review_contexts": []}
            import_events = [
                {
                    "type": "import_pdf_ok",
                    "paper_id": paper_id,
                    "collection_name": result["collection"],
                }
                for paper_id in ("P001", "P002")
            ] + [
                {
                    "type": "collection_view_ready",
                    "collection_name": result["collection"],
                }
            ]
            with (
                patch.object(cli, "read_live_events_since", return_value=import_events),
                patch.object(cli, "read_zotero_snapshot", return_value=snapshot),
                patch.object(
                    cli,
                    "read_zotero_pdf_annotations",
                    return_value={"ok": True, "annotations": []},
                ),
                patch.object(cli, "write_review_state"),
                patch("literature.literature_review.write_review_state"),
            ):
                final_message = cli.sync_literature_zotero_episode(
                    state,
                    review,
                    episode,
                )

            self.assertEqual(episode["phase"], "reading_ready")
            self.assertEqual(review["pending_zotero_import"]["status"], "completed")
            self.assertEqual(review["pending_zotero_import"]["paper_ids"], [])
            self.assertIn("Zotero collection ready", final_message)
            self.assertEqual(review["papers"][0]["zotero_key"], "WINKEY1")
            self.assertEqual(review["papers"][1]["zotero_key"], "WINKEY2")

    def test_playwright_dependency_error_uses_portable_bootstrap_command(self) -> None:
        message = dependency_error().replace("\\", "/")

        self.assertIn("scripts/bootstrap.py", message)
        self.assertIn("--case literature", message)
        self.assertNotIn("source .venv/bin/activate", message)

    def test_choose_action_uses_default_without_interactive_input(self) -> None:
        with (
            patch.object(cli, "interactive_available", return_value=False),
            patch("builtins.input") as prompt,
        ):
            selected = cli.choose_action(
                "Continue?",
                [("Generate", "generate"), ("Cancel", "cancel")],
                default="generate",
            )

        self.assertEqual(selected, "generate")
        prompt.assert_not_called()

    def test_choose_action_uses_default_when_numbered_input_reaches_eof(self) -> None:
        with (
            patch.object(cli, "QUESTIONARY_AVAILABLE", False),
            patch.object(cli, "interactive_available", return_value=True),
            patch.object(cli, "choose_action_with_arrows", return_value=None),
            patch("builtins.input", side_effect=EOFError),
        ):
            selected = cli.choose_action(
                "Continue?",
                [("Generate", "generate"), ("Cancel", "cancel")],
                default="generate",
            )

        self.assertEqual(selected, "generate")

    def test_choose_action_keyboard_interrupt_uses_explicit_cancel(self) -> None:
        with (
            patch.object(cli, "QUESTIONARY_AVAILABLE", False),
            patch.object(cli, "interactive_available", return_value=True),
            patch.object(cli, "choose_action_with_arrows", return_value=None),
            patch("builtins.input", side_effect=KeyboardInterrupt),
        ):
            selected = cli.choose_action(
                "Continue?",
                [("Generate", "generate"), ("Cancel", "cancel")],
                default="generate",
            )

        self.assertEqual(selected, "cancel")

    def test_choose_action_keyboard_interrupt_prefers_leave_unchanged(self) -> None:
        with (
            patch.object(cli, "QUESTIONARY_AVAILABLE", False),
            patch.object(cli, "interactive_available", return_value=True),
            patch.object(cli, "choose_action_with_arrows", return_value=None),
            patch("builtins.input", side_effect=KeyboardInterrupt),
        ):
            selected = cli.choose_action(
                "Paper status",
                [
                    ("Cite / useful", "cite"),
                    ("Leave status unchanged", "unchanged"),
                ],
                default="cite",
            )

        self.assertEqual(selected, "unchanged")

    def test_windows_multi_select_accepts_numbered_papers(self) -> None:
        with (
            patch.object(cli, "interactive_available", return_value=True),
            patch.object(cli, "platform_key", return_value="windows"),
            patch("builtins.input", return_value="1, 3"),
        ):
            selected = cli.choose_many_with_arrows(
                "Which papers?",
                [("Paper A", "P001"), ("Paper B", "P002"), ("Paper C", "P003")],
                default_values=[],
            )

        self.assertEqual(selected, ["P001", "P003"])

    def test_windows_multi_select_preserves_defaults_on_eof(self) -> None:
        with (
            patch.object(cli, "interactive_available", return_value=True),
            patch.object(cli, "platform_key", return_value="windows"),
            patch("builtins.input", side_effect=EOFError),
        ):
            selected = cli.choose_many_with_arrows(
                "Which papers?",
                [("Paper A", "P001"), ("Paper B", "P002")],
                default_values=["P002"],
            )

        self.assertEqual(selected, ["P002"])

    def test_arrow_menu_text_fits_narrow_terminal_without_wrapping(self) -> None:
        long_title = (
            "P003 · A Systematic Review of Information Visualization "
            "Evaluation Methods and Study Modalities"
        )
        with patch.object(
            cli.shutil,
            "get_terminal_size",
            return_value=Mock(columns=52, lines=24),
        ):
            display_width = cli.arrow_menu_display_width()
            fixed_prefix = "  > [✓]  3  "
            label = cli.fit_terminal_columns(
                long_title,
                display_width - cli.terminal_display_columns(fixed_prefix),
            )
            rendered = cli.pad_terminal_columns(
                fixed_prefix + label,
                display_width,
            )

        self.assertEqual(display_width, 51)
        self.assertEqual(cli.terminal_display_columns(rendered), 51)
        self.assertTrue(rendered.rstrip().endswith("..."))

    def test_arrow_menu_width_counts_full_width_characters(self) -> None:
        rendered = cli.fit_terminal_columns("论文标题 with a long suffix", 12)

        self.assertLessEqual(cli.terminal_display_columns(rendered), 12)
        self.assertTrue(rendered.endswith("..."))

    def test_pending_zotero_import_waits_for_snapshot_confirmation(self) -> None:
        review = review_fixture()
        review["pending_zotero_import"] = {
            "status": "pending",
            "paper_ids": ["P001", "P002"],
            "ready_paper_ids": ["P001", "P002"],
            "failed_paper_ids": [],
        }

        with patch.object(cli, "write_review_state"):
            cli.mark_pending_zotero_import_started(
                review,
                {"P001", "P002"},
                "zotero-import-test",
            )
            cli.complete_pending_zotero_import(review, {"P001"})

        pending = review["pending_zotero_import"]
        self.assertEqual(pending["status"], "importing")
        self.assertEqual(pending["paper_ids"], ["P002"])
        self.assertEqual(pending["inflight_paper_ids"], ["P002"])

        with patch.object(cli, "write_review_state"):
            cli.complete_pending_zotero_import(review, {"P002"})
        self.assertEqual(review["pending_zotero_import"]["status"], "completed")

    def test_zotero_import_wait_reports_collection_population(self) -> None:
        review = review_fixture()
        empty = {"ok": True, "papers": [], "collections": []}
        ready = {
            "ok": True,
            "papers": [{"title": review["papers"][0]["title"]}],
            "collections": [],
        }
        output = io.StringIO()
        with (
            patch("sys.stdout", new=output),
            patch.object(cli, "read_zotero_snapshot", side_effect=[empty, ready]),
            patch.object(
                cli,
                "scope_zotero_snapshot_to_review_papers",
                side_effect=lambda _review, snapshot, _ids: snapshot,
            ),
            patch.object(cli.time, "monotonic", side_effect=[0.0, 0.0]),
            patch.object(cli.time, "sleep"),
        ):
            result = cli.wait_for_zotero_import_snapshot(
                review,
                "",
                "zotero-import-test",
                ["P001"],
                timeout_seconds=1,
            )

        self.assertEqual(len(result["papers"]), 1)
        self.assertIn("Zotero import progress: 0/1", output.getvalue())
        self.assertIn("Zotero import progress: 1/1", output.getvalue())
        self.assertIn("paper(s) imported", output.getvalue())

    def test_zotero_import_wait_rewrites_one_progress_line_in_a_tty(self) -> None:
        class TtyBuffer(io.StringIO):
            def isatty(self) -> bool:
                return True

        review = review_fixture()
        empty = {"ok": True, "papers": [], "collections": []}
        ready = {
            "ok": True,
            "papers": [{"title": review["papers"][0]["title"]}],
            "collections": [],
        }
        output = TtyBuffer()
        with (
            patch("sys.stdout", new=output),
            patch.object(cli, "interactive_available", return_value=True),
            patch.object(cli, "read_zotero_snapshot", side_effect=[empty, ready]),
            patch.object(
                cli,
                "scope_zotero_snapshot_to_review_papers",
                side_effect=lambda _review, snapshot, _ids: snapshot,
            ),
            patch.object(cli.time, "monotonic", side_effect=[0.0, 0.0]),
            patch.object(cli.time, "sleep"),
        ):
            cli.wait_for_zotero_import_snapshot(
                review,
                "",
                "zotero-import-test",
                ["P001"],
                timeout_seconds=1,
            )

        rendered = output.getvalue()
        self.assertIn("\r\033[2KZotero import progress: 0/1", rendered)
        self.assertIn("\r\033[2KZotero import progress: 1/1", rendered)
        self.assertEqual(rendered.count("\n"), 1)
        self.assertTrue(rendered.endswith("\n"))

    def test_literature_plan_omits_venues_only_for_corpus_first_work(self) -> None:
        corpus_review = review_fixture()
        corpus_review.update(
            {
                "workflow_origin": "corpus_first",
                "venues": ["CHI"],
                "year_range": {"start": 2020, "end": 2026},
                "current_step": "corpus_assessment",
            }
        )
        search_review = copy.deepcopy(corpus_review)
        search_review["workflow_origin"] = "search_first"

        with (
            patch.object(cli, "RICH_AVAILABLE", False),
            patch.object(cli, "print_key_values") as render,
        ):
            cli.show_literature_plan(corpus_review)
            corpus_rows = render.call_args.args[1]
            cli.show_literature_plan(search_review)
            search_rows = render.call_args.args[1]

        self.assertNotIn("Venues", [label for label, _value in corpus_rows])
        self.assertIn("Venues", [label for label, _value in search_rows])

    def test_zotero_import_wait_uses_collection_membership_when_events_are_missing(self) -> None:
        review = review_fixture()
        parent_visible = {
            "ok": True,
            "papers": [{"title": review["papers"][0]["title"]}],
            "collections": [],
        }
        output = io.StringIO()
        with (
            patch("sys.stdout", new=output),
            patch.object(
                cli,
                "read_zotero_snapshot",
                return_value=parent_visible,
            ) as read_snapshot,
            patch.object(
                cli,
                "scope_zotero_snapshot_to_review_papers",
                side_effect=lambda _review, snapshot, _ids: snapshot,
            ),
            patch.object(
                cli,
                "read_live_events_since",
                side_effect=[[], []],
            ),
            patch.object(cli.time, "monotonic", side_effect=[0.0, 0.0]),
            patch.object(cli.time, "sleep"),
        ):
            result = cli.wait_for_zotero_import_snapshot(
                review,
                "",
                "zotero-import-test",
                ["P001"],
                event_cursor={"path": "events.jsonl", "offset": 0},
                timeout_seconds=1,
            )

        self.assertEqual(result["_completed_import_paper_ids"], ["P001"])
        self.assertEqual(result["_database_import_paper_ids"], ["P001"])
        self.assertTrue(result["_collection_membership_ready"])
        self.assertFalse(result["_collection_view_ready"])
        self.assertIn("Zotero import progress: 0/1", output.getvalue())
        self.assertIn("Zotero import progress: 1/1", output.getvalue())
        self.assertEqual(read_snapshot.call_count, 1)

    def test_zotero_import_wait_uses_success_events_when_database_is_locked(self) -> None:
        review = review_fixture()
        event = {
            "type": "import_pdf_ok",
            "paper_id": "P001",
            "collection_name": "zotero-import-test",
            "parentItem": {"itemID": 91, "key": "NEW-PARENT"},
        }
        locked = {"ok": False, "error": "database is locked"}
        with (
            patch.object(cli, "read_live_events_since", return_value=[event]),
            patch.object(cli, "read_zotero_snapshot", return_value=locked),
        ):
            result = cli.wait_for_zotero_import_snapshot(
                review,
                "",
                "zotero-import-test",
                ["P001"],
                event_cursor={"path": "events.jsonl", "offset": 0},
                timeout_seconds=0,
            )

        self.assertTrue(result["ok"])
        self.assertEqual(result["snapshot_source"], "live_import_events")
        self.assertEqual(result["_completed_import_paper_ids"], ["P001"])
        self.assertEqual(result["papers"][0]["zotero_item_id"], 91)

    def test_zotero_import_wait_recovers_full_thirteen_paper_batch_from_database(self) -> None:
        review = review_fixture()
        review["papers"] = [
            {
                **review["papers"][0],
                "id": f"P{index:03d}",
                "title": f"Imported paper {index}",
            }
            for index in range(1, 14)
        ]
        snapshot = {
            "ok": True,
            "papers": [
                {"title": f"Imported paper {index}", "zotero_key": f"KEY-{index}"}
                for index in range(1, 14)
            ],
            "collections": [],
        }
        paper_ids = [f"P{index:03d}" for index in range(1, 14)]
        output = io.StringIO()
        with (
            patch("sys.stdout", new=output),
            patch.object(cli, "read_zotero_snapshot", return_value=snapshot),
            patch.object(cli, "read_live_events_since", side_effect=[[], []]),
            patch.object(cli.time, "monotonic", side_effect=[0.0, 0.0]),
            patch.object(cli.time, "sleep"),
        ):
            result = cli.wait_for_zotero_import_snapshot(
                review,
                "",
                "zotero-import-test",
                paper_ids,
                event_cursor={"path": "events.jsonl", "offset": 0},
                timeout_seconds=1,
            )

        self.assertEqual(len(result["_completed_import_paper_ids"]), 13)
        self.assertTrue(result["_collection_membership_ready"])
        self.assertIn("Zotero import progress: 13/13", output.getvalue())

    def test_live_event_cursor_recovers_after_log_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            event_path = Path(temp_dir) / "zotero-live-events.jsonl"
            event_path.write_text(
                json.dumps({"type": "old_event", "padding": "x" * 200}) + "\n",
                encoding="utf-8",
            )
            with patch.object(zotero_bridge, "ZOTERO_LIVE_EVENTS", event_path):
                cursor = zotero_bridge.live_event_cursor()
                event_path.write_text(
                    json.dumps(
                        {
                            "type": "import_pdf_ok",
                            "paper_id": "P001",
                            "collection_name": "zotero-import-test",
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
                events = zotero_bridge.read_live_events_since(cursor)

        self.assertEqual([event["type"] for event in events], ["import_pdf_ok"])

    def test_zotero_collection_view_wait_requires_ready_event(self) -> None:
        ready = {
            "type": "collection_view_ready",
            "collection_name": "zotero-import-test",
            "visible_items": 6,
            "expected_items": 6,
        }
        with patch.object(cli, "read_live_events_since", return_value=[ready]):
            result = cli.wait_for_zotero_collection_view(
                {"path": "events.jsonl", "offset": 0},
                "zotero-import-test",
                timeout_seconds=0,
            )

        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["event"], ready)

    def test_zotero_collection_view_wait_surfaces_bridge_error(self) -> None:
        error = {
            "type": "collection_view_error",
            "collection_name": "zotero-import-test",
            "error": "item tree did not bind to the imported collection",
        }
        with patch.object(cli, "read_live_events_since", return_value=[error]):
            result = cli.wait_for_zotero_collection_view(
                {"path": "events.jsonl", "offset": 0},
                "zotero-import-test",
                timeout_seconds=0,
            )

        self.assertEqual(result["status"], "error")
        self.assertIn("item tree", result["event"]["error"])

    def test_incomplete_zotero_retry_reuses_original_collection(self) -> None:
        review = review_fixture()
        review["pending_zotero_import"] = {
            "status": "retry_needed",
            "paper_ids": ["P002"],
            "ready_paper_ids": ["P002"],
            "collection": "zotero-import-original",
        }

        self.assertEqual(
            cli.zotero_import_collection_name(review, "close_reading"),
            "zotero-import-original",
        )
        self.assertNotEqual(
            cli.zotero_import_collection_name(review, "manual"),
            "zotero-import-original",
        )

    def test_new_zotero_collection_names_do_not_collide(self) -> None:
        review = review_fixture()

        with patch.object(cli, "datetime") as mocked_datetime:
            mocked_datetime.now.return_value = datetime(2026, 8, 29, 10, 52, 15, 298962)
            first = cli.zotero_import_collection_name(review, "close_reading")
            second = cli.zotero_import_collection_name(review, "close_reading")

        self.assertRegex(first, r"^zotero-import-\d{8}-\d{6}-\d{6}$")
        self.assertNotEqual(first, second)

    def test_coverage_facets_come_from_current_review_topic(self) -> None:
        review = review_fixture()
        review["topic"] = "CLI/chat as a central communication layer for human-AI collaboration"
        review["papers"][0]["notes"] = [
            {
                "kind": "zotero-import-requested",
                "text": "/Users/researcher/Desktop/CLI/import-inbox/paper.pdf",
            }
        ]

        coverage = infer_coverage(review)

        self.assertIn("CLI/chat interfaces", coverage)
        self.assertIn("human-AI collaboration", coverage)
        self.assertNotIn("GenUI", coverage)
        self.assertNotIn("GUI agents", coverage)
        self.assertNotIn("existing apps", coverage)
        self.assertEqual(coverage["CLI/chat interfaces"], [])

    def test_unknown_topic_uses_one_faithful_coverage_facet(self) -> None:
        review = review_fixture()
        review["topic"] = "interactive systems for clinical handoffs"

        coverage = infer_coverage(review)

        self.assertEqual(
            list(coverage),
            ["interactive systems for clinical handoffs"],
        )

    def test_comment_only_annotation_does_not_trigger_synthesis_recommendation(self) -> None:
        review = review_fixture()
        review["search_sessions"] = [{"id": 1}]
        review["papers"] = []
        for index in range(1, 4):
            review["papers"].append(
                {
                    "id": f"P{index:03d}",
                    "title": f"Interaction History {index}",
                    "status": "cite",
                    "reading_status": "read",
                    "review_ids": ["R-live-test"],
                    "annotations": [
                        {
                            "type": "note",
                            "page": str(index),
                            "user_comment": "This is my interpretation of the paper's contribution.",
                        }
                    ],
                    "notes": [],
                }
            )

        recommendation = recommend_next_step(review)

        self.assertEqual(recommendation["step"], "zotero_or_pdf")
        self.assertEqual(
            recommendation["paper_ids"],
            ["P001", "P002", "P003"],
        )

    def test_next_step_prioritizes_papers_that_can_be_opened(self) -> None:
        review = review_fixture()
        review["search_sessions"] = [{"id": 1}]
        review["papers"] = [
            {
                "id": "P001",
                "title": "Manual PDF",
                "status": "unread",
                "reading_status": "unread",
                "review_ids": ["R-live-test"],
                "annotations": [],
                "notes": [],
            },
            {
                "id": "P002",
                "title": "Ready in Zotero",
                "status": "unread",
                "reading_status": "unread",
                "review_ids": ["R-live-test"],
                "annotations": [],
                "notes": [],
                "zotero_key": "KEY-2",
            },
            {
                "id": "P003",
                "title": "Also Ready in Zotero",
                "status": "unread",
                "reading_status": "unread",
                "review_ids": ["R-live-test"],
                "annotations": [],
                "notes": [],
                "zotero_key": "KEY-3",
            },
        ]

        recommendation = recommend_next_step(review)

        self.assertEqual(recommendation["paper_ids"], ["P002", "P003"])
        self.assertEqual(recommendation["manual_pdf_paper_ids"], ["P001"])
        self.assertIn("Manual PDF access is still needed for: P001", recommendation["reason"])

    def test_annotation_checkpoint_pending_wakes_idle_cli(self) -> None:
        review = {
            "episodes": [
                {
                    "kind": "zotero_reading",
                    "status": "finalized",
                    "annotation_checkpoint_status": "pending",
                    "annotation_color_semantics_status": "completed",
                    "judgment_followup_status": "completed",
                }
            ]
        }

        with (
            patch.object(cli, "literature_notifications_pending", return_value=False),
            patch.object(cli, "read_review_state", return_value=review),
            patch.object(cli, "literature_search_processing_ready", return_value=False),
            patch.object(cli, "literature_lifecycle_work_ready", return_value=False),
        ):
            self.assertTrue(cli.literature_cli_update_ready())

    def test_annotation_checkpoint_records_user_color_semantics_once(self) -> None:
        review = review_fixture()
        review["papers"][0]["annotations"] = [
            {"page": "2", "type": "1", "text": "A key finding with enough source detail.", "color": "#ffd400"},
            {"page": "4", "type": "1", "text": "A limitation with enough source detail.", "color": "#ff6666"},
        ]
        episode = {
            "id": "LE-colors",
            "kind": "zotero_reading",
            "status": "finalized",
            "final_evidence_sync_version": 1,
            "judgment_scope_version": 4,
            "annotation_paper_ids": ["P001"],
            "annotation_counts_by_paper": {"P001": 2},
            "annotation_pages_by_paper": {"P001": ["2", "4"]},
            "annotation_types_by_paper": {"P001": ["highlight"]},
            "annotation_colors_by_paper": {"P001": ["#ffd400", "#ff6666"]},
            "annotation_colors_observed": ["#ffd400", "#ff6666"],
            "annotation_checkpoint_status": "pending",
            "annotation_color_semantics_status": "pending",
            "judgment_followup_status": "completed",
        }
        review["episodes"] = [episode]

        with (
            patch.object(cli, "interactive_available", return_value=True),
            patch.object(cli, "choose_action", return_value="yes") as choose,
            patch.object(
                cli,
                "prompt_text",
                return_value="yellow = key finding; red = limitation",
            ),
            patch.object(cli, "write_review_state"),
            patch.object(
                cli,
                "analyze_annotation_color_semantics_with_claude",
                return_value=(
                    {"#ffd400": "key finding", "#ff6666": "limitation"},
                    "LLM (test)",
                ),
            ),
            patch("builtins.print") as output,
        ):
            self.assertTrue(cli.process_pending_zotero_judgment_followups({}, review))
            self.assertFalse(cli.process_pending_zotero_judgment_followups({}, review))

        semantics = review["annotation_color_semantics"]
        self.assertEqual(semantics["status"], "defined")
        self.assertEqual(semantics["meanings"]["#ffd400"], "key finding")
        self.assertEqual(semantics["meanings"]["#ff6666"], "limitation")
        choose.assert_called_once()
        output.assert_any_call(
            "Annotation color meanings were saved to the review state and applied "
            "to the corresponding annotations."
        )

    def test_external_route_prompt_explains_the_literature_task(self) -> None:
        prompt = cli.semantic_route_confirmation_prompt(
            {
                "route": "literature_search",
                "task_frame": {
                    "domain": "literature_review",
                    "intent": "discover",
                    "scope_facets": [
                        "CLI/chat as a central communication layer",
                        "human-AI collaboration",
                    ],
                },
            }
        )

        self.assertIn("It seems like you want to search for literature", prompt)
        self.assertIn("CLI/chat as a central communication layer", prompt)
        self.assertIn("human-AI collaboration", prompt)
        self.assertIn("may need evidence from an external literature-search app", prompt)

    def test_query_review_can_be_cancelled(self) -> None:
        review = review_fixture()
        review["search_queries"] = ['"interaction history"']
        with (
            patch.object(cli, "interactive_available", return_value=True),
            patch.object(cli, "availability_checks_for_queries", return_value=[]),
            patch.object(cli, "write_review_state"),
            patch.object(cli, "suggested_query_expansions", return_value=[]),
            patch.object(cli, "choose_action", return_value="cancel") as choose,
        ):
            selected = cli.review_search_query_setup(review)

        self.assertIsNone(selected)
        self.assertIn(("Cancel", "cancel"), choose.call_args.args[1])

    def test_search_source_can_be_cancelled(self) -> None:
        with (
            patch.object(cli, "interactive_available", return_value=True),
            patch.object(cli, "choose_action", return_value="cancel") as choose,
        ):
            selected = cli.choose_literature_search_source()

        self.assertIsNone(selected)
        self.assertIn(("Cancel", "cancel"), choose.call_args.args[1])

    def test_direct_literature_search_source_cancel_does_not_start_browser(self) -> None:
        review = review_fixture()
        output = io.StringIO()
        with (
            patch.object(cli, "load_literature_review_or_warn", return_value=review),
            patch.object(cli, "reconcile_literature_episodes", return_value=[]),
            patch.object(cli, "interactive_available", return_value=True),
            patch.object(cli, "choose_literature_search_source", return_value=None),
            patch.object(cli, "start_background_literature_search") as start,
            patch("sys.stdout", output),
        ):
            cli.command_literature_search({"events": []}, [])

        start.assert_not_called()
        self.assertIn("no browser was opened", output.getvalue())

    def test_query_availability_reports_single_line_progress(self) -> None:
        review = review_fixture()
        output = io.StringIO()
        with (
            patch.object(cli, "interactive_available", return_value=True),
            patch.object(
                cli,
                "cached_query_result_count",
                side_effect=[
                    {"query": "query one", "count": 4},
                    {"query": "query two", "count": 7},
                ],
            ),
            patch("sys.stdout", output),
        ):
            checks = cli.availability_checks_for_queries(
                ["query one", "query two"],
                review,
                progress_label="Checking queries",
            )

        self.assertEqual(len(checks), 2)
        rendered = output.getvalue()
        self.assertIn("\rChecking queries: 0/2", rendered)
        self.assertIn("\rChecking queries: 1/2", rendered)
        self.assertIn("\rChecking queries: 2/2", rendered)

    def test_query_availability_stops_network_checks_after_total_budget(self) -> None:
        review = review_fixture()
        with (
            patch.object(cli, "interactive_available", return_value=False),
            patch.object(cli.time, "monotonic", side_effect=[0.0, 0.0, 9.0]),
            patch.object(
                cli,
                "cached_query_result_count",
                return_value={"query": "query one", "count": 4},
            ) as check,
        ):
            checks = cli.availability_checks_for_queries(
                ["query one", "query two"],
                review,
                total_timeout_seconds=8.0,
            )

        check.assert_called_once()
        self.assertEqual(checks[0]["count"], 4)
        self.assertIsNone(checks[1]["count"])
        self.assertIn("time budget", checks[1]["error"])

    def test_followup_panel_hides_internal_selection_and_query_model(self) -> None:
        output = io.StringIO()
        plan = {
            "scope": "interaction history",
            "grounding_selection": {
                "id": "G-internal",
                "selected_paper_ids": ["P001"],
            },
            "query_strategies": ["prompt_fidelity"],
            "queries": ['"interaction history"'],
        }
        with (
            patch.object(cli, "RICH_AVAILABLE", False),
            patch("sys.stdout", output),
        ):
            cli.render_literature_followup_plan(plan)

        rendered = output.getvalue()
        self.assertIn("Selected papers: P001", rendered)
        self.assertNotIn("G-internal", rendered)
        self.assertNotIn("Query model", rendered)
        self.assertNotIn("prompt_fidelity", rendered)

    def test_followup_source_cancel_does_not_start_browser(self) -> None:
        review = review_fixture()
        state = {
            "events": [],
            "literature_review_contexts": [],
        }
        plan = {
            "scope": "interaction history",
            "queries": ['"interaction history"'],
            "query_checks": [],
            "query_check_status": "ready",
            "highlighted_sentences": [],
            "grounding_selection": {},
            "grounding_sources": [],
            "technique_terms": [],
            "query_strategies": ["prompt_fidelity"],
        }
        output = io.StringIO()
        with (
            patch.object(cli, "load_literature_review_or_warn", return_value=review),
            patch.object(cli, "checkpoint_literature_evidence"),
            patch.object(cli, "build_literature_followup_plan", return_value=plan),
            patch.object(cli, "precheck_followup_queries", return_value=plan),
            patch.object(cli, "recent_literature_context_lines", return_value=[]),
            patch.object(cli, "render_literature_followup_plan"),
            patch.object(cli, "write_review_state"),
            patch.object(cli, "log_event"),
            patch.object(cli, "interactive_available", return_value=True),
            patch.object(cli, "choose_action", return_value='"interaction history"'),
            patch.object(cli, "choose_literature_search_source", return_value=None),
            patch.object(cli, "command_literature_search_exact") as search,
            patch("sys.stdout", output),
        ):
            cli.command_literature_followup(
                state,
                ["find more work about interaction history"],
            )

        search.assert_not_called()
        self.assertIn("no browser was opened", output.getvalue())

    def test_cancelled_query_setup_does_not_choose_source_or_start_browser(self) -> None:
        review = review_fixture()
        state = {
            "events": [],
            "literature_review_contexts": [],
            "web_tasks": [],
        }
        output = io.StringIO()
        with (
            patch.object(cli, "verify_literature_search_scope", return_value={}),
            patch.object(cli, "read_review_state", return_value=None),
            patch.object(cli, "initialize_review", return_value=review),
            patch.object(cli, "show_literature_plan"),
            patch.object(cli, "review_search_query_setup", return_value=None),
            patch.object(cli, "choose_literature_search_source") as source,
            patch.object(cli, "start_background_literature_search") as start,
            patch("sys.stdout", output),
        ):
            cli.command_literature_review(state, ["interaction history"])

        source.assert_not_called()
        start.assert_not_called()
        self.assertIn("no browser was opened", output.getvalue())

    def test_confirmed_route_does_not_ask_to_open_browser_again(self) -> None:
        review = review_fixture()
        review["current_step"] = "first_round_search"
        state = {
            "events": [],
            "literature_review_contexts": [],
            "web_tasks": [],
        }
        with (
            patch.object(cli, "verify_literature_search_scope", return_value={}),
            patch.object(cli, "read_review_state", return_value=None),
            patch.object(cli, "initialize_review", return_value=review),
            patch.object(cli, "show_literature_plan"),
            patch.object(cli, "review_search_query_setup", return_value=0),
            patch.object(
                cli,
                "choose_literature_search_source",
                return_value="google_scholar",
            ),
            patch.object(
                cli,
                "review_task_analysis",
                return_value={
                    "suggested_url": "https://scholar.google.com",
                    "prefill_query": "interaction history",
                },
            ),
            patch.object(cli, "show_observed_search_proposal"),
            patch.object(cli, "confirm_action") as confirm,
            patch.object(
                cli,
                "start_background_literature_search",
                return_value={"ok": True, "episode": {"id": "LE-test"}},
            ) as start,
            patch.object(cli, "record_web_task"),
            patch.object(cli, "log_event"),
        ):
            cli.command_literature_review(
                state,
                ["interaction history"],
                route_confirmed=True,
            )

        confirm.assert_not_called()
        start.assert_called_once()

    def test_failed_query_availability_shows_full_queries_without_repeated_noise(self) -> None:
        review = review_fixture()
        review["search_queries"] = [
            '"interaction systems" "workflow provenance" coordination -programming -coding',
            '"task continuity" "human-AI collaboration" task resumption',
        ]
        failed_checks = [
            {"query": query, "count": None, "error": "unavailable"}
            for query in review["search_queries"]
        ]
        output = io.StringIO()

        with (
            patch.object(cli, "RICH_AVAILABLE", False),
            patch.object(cli, "interactive_available", return_value=False),
            patch.object(
                cli,
                "availability_checks_for_queries",
                return_value=failed_checks,
            ),
            patch.object(cli, "write_review_state"),
            patch("sys.stdout", output),
        ):
            selected = cli.review_search_query_setup(review)

        rendered = output.getvalue()
        self.assertEqual(selected, 0)
        self.assertIn(review["search_queries"][0], rendered)
        self.assertIn(review["search_queries"][1], rendered)
        self.assertNotIn("check failed", rendered)
        self.assertEqual(rendered.count("temporarily unavailable"), 1)

    def test_literature_context_counts_only_search_session_papers(self) -> None:
        review = review_fixture()
        review["search_sessions"] = [{"id": 1, "query": "interaction history"}]
        review["papers"][0]["provenance"] = [
            {
                "kind": "search",
                "review_id": "R-live-test",
                "search_session_id": 1,
            }
        ]
        review["papers"].append(
            {
                "id": "P002",
                "title": "Unrelated Historical Library Paper",
                "status": "unread",
                "reading_status": "unread",
                "review_ids": ["R-live-test"],
                "annotations": [],
                "notes": [],
            }
        )
        output = io.StringIO()

        with patch.object(cli, "RICH_AVAILABLE", False), patch("sys.stdout", output):
            cli.show_literature_context(review)

        rendered = cli.clean_terminal_text(output.getvalue())
        self.assertIn("Papers    1", rendered)
        self.assertNotIn("Papers    2", rendered)

    def test_search_close_reading_followup_can_defer_zotero_import(self) -> None:
        review = review_fixture()
        review["episodes"] = [
            {
                "id": "LE-search",
                "kind": "search",
                "status": "finalized",
                "close_reading_followup_status": "pending",
                "close_reading_paper_ids": ["P001"],
            }
        ]
        with (
            patch.object(cli, "interactive_available", return_value=True),
            patch.object(cli, "confirm_action", return_value=False),
            patch.object(cli, "write_review_state"),
            patch.object(cli, "log_event"),
            patch.object(cli, "command_literature_observe_zotero_live") as observe,
        ):
            handled = cli.process_pending_search_close_reading_followups({}, review)

        self.assertTrue(handled)
        self.assertEqual(
            review["episodes"][0]["close_reading_followup_status"],
            "deferred",
        )
        observe.assert_not_called()

    def test_search_close_reading_followup_starts_zotero_after_yes(self) -> None:
        review = review_fixture()
        review["episodes"] = [
            {
                "id": "LE-search",
                "kind": "search",
                "status": "finalized",
                "close_reading_followup_status": "pending",
                "close_reading_paper_ids": ["P001"],
            }
        ]
        with (
            patch.object(cli, "interactive_available", return_value=True),
            patch.object(cli, "confirm_action", return_value=True),
            patch.object(cli, "write_review_state"),
            patch.object(cli, "log_event"),
            patch.object(cli, "command_literature_observe_zotero_live") as observe,
        ):
            handled = cli.process_pending_search_close_reading_followups({}, review)

        self.assertTrue(handled)
        self.assertEqual(
            review["episodes"][0]["close_reading_followup_status"],
            "accepted",
        )
        observe.assert_called_once_with({}, [])

    def test_browser_pdf_preparation_persists_pending_zotero_batch(self) -> None:
        review = review_fixture()
        state = {"events": []}
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "paper.pdf"
            pdf_path.write_bytes(b"%PDF-1.7\n" + b"0" * 128)
            review["papers"][0]["local_pdf_path"] = str(pdf_path)
            review["papers"][0]["url"] = "https://example.org/paper.pdf"
            with (
                patch.object(cli, "ZOTERO_IMPORT_INBOX", Path(temp_dir)),
                patch.object(cli, "existing_pdf_for_paper", return_value=pdf_path),
                patch.object(
                    cli,
                    "recovered_pdf_is_verified_for_import",
                    return_value=(True, {"verified": True}),
                ),
                patch.object(cli, "write_review_state"),
                patch.object(cli, "log_event"),
            ):
                result = cli.command_literature_send_to_zotero(
                    state,
                    ["P001"],
                    defer_import=True,
                    source="browser_search",
                    review_override=review,
                )

        self.assertEqual(result["status"], "deferred")
        self.assertEqual(review["pending_zotero_import"]["paper_ids"], ["P001"])
        self.assertEqual(
            review["pending_zotero_import"]["ready_paper_ids"],
            ["P001"],
        )

    def test_failed_pdf_does_not_block_pending_zotero_workspace(self) -> None:
        review = review_fixture()
        review["papers"].append(
            {
                "id": "P002",
                "title": "Unavailable PDF",
                "status": "unread",
                "reading_status": "unread",
                "review_ids": ["R-live-test"],
                "annotations": [],
                "notes": [],
                "url": "https://example.org/landing",
            }
        )
        state = {"events": []}
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "paper.pdf"
            pdf_path.write_bytes(b"%PDF-1.7\n" + b"0" * 128)
            review["papers"][0]["local_pdf_path"] = str(pdf_path)
            review["papers"][0]["url"] = "https://example.org/paper.pdf"

            def existing_pdf(paper, _output):
                return pdf_path if paper.get("id") == "P001" else None

            with (
                patch.object(cli, "ZOTERO_IMPORT_INBOX", Path(temp_dir)),
                patch.object(cli, "existing_pdf_for_paper", side_effect=existing_pdf),
                patch.object(
                    cli,
                    "recovered_pdf_is_verified_for_import",
                    return_value=(True, {"verified": True}),
                ),
                patch.object(
                    cli,
                    "recover_failed_pdf_download",
                    return_value=(False, "no verified PDF", "", {}),
                ),
                patch.object(cli, "write_review_state"),
                patch.object(cli, "log_event"),
            ):
                result = cli.command_literature_send_to_zotero(
                    state,
                    ["P001", "P002"],
                    defer_import=True,
                    source="browser_search",
                    review_override=review,
                )

        self.assertEqual(result["ready_paper_ids"], ["P001"])
        self.assertEqual(result["failed_paper_ids"], ["P002"])
        self.assertEqual(review["pending_zotero_import"]["paper_ids"], ["P001"])
        self.assertEqual(
            review["pending_zotero_import"]["failed_paper_ids"],
            ["P002"],
        )

    def test_opening_zotero_consumes_pending_batch_before_observation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            state_path = Path(temp_dir) / "review-state.json"
            event_path = Path(temp_dir) / "zotero-events.jsonl"
            review = review_fixture()
            review["pending_zotero_import"] = {
                "status": "pending",
                "paper_ids": ["P001"],
                "ready_paper_ids": ["P001"],
                "failed_paper_ids": [],
            }
            from literature.literature_review import write_review_state

            write_review_state(review, state_path)
            db_snapshot = {
                "ok": True,
                "db_path": "/tmp/zotero.sqlite",
                "papers": [],
                "collections": [],
            }
            pdf_snapshot = {
                "ok": True,
                "db_path": "/tmp/zotero.sqlite",
                "annotations": [],
            }

            def import_pending(_state, _ids, **kwargs):
                target = kwargs["review_override"]
                target["pending_zotero_import"]["status"] = "completed"
                target["pending_zotero_import"]["paper_ids"] = []
                return {
                    "status": "opened",
                    "paper_ids": ["P001"],
                    "imported_paper_ids": ["P001"],
                    "collection": "zotero-import-test",
                }

            state = {"events": []}
            output = io.StringIO()
            with (
                patch("sys.stdout", new=output),
                patch.object(cli, "LIT_REVIEW_STATE", state_path),
                patch.object(cli, "load_literature_review_or_warn", return_value=review),
                patch.object(cli, "reconcile_literature_search_episodes", return_value=[]),
                patch.object(cli, "read_zotero_snapshot", return_value=db_snapshot),
                patch.object(cli, "read_zotero_pdf_annotations", return_value=pdf_snapshot),
                patch.object(cli, "interactive_available", return_value=False),
                patch.object(cli, "command_literature_send_to_zotero", side_effect=import_pending) as send,
                patch.object(cli, "live_event_cursor", return_value={"path": str(event_path), "offset": 0}),
                patch.object(cli, "live_bridge_paths", return_value={"events": str(event_path)}),
                patch.object(cli, "confirm_action") as confirm,
                patch.object(cli, "open_local_app") as open_app,
            ):
                cli.command_literature_observe_zotero_live(state, [])

            persisted = cli.read_review_state(state_path)
            active = active_literature_episodes(persisted, "zotero_reading")
            self.assertEqual(len(active), 1)
            self.assertEqual(
                active[0]["before_db"]["papers"],
                db_snapshot["papers"],
            )
            self.assertEqual(
                active[0]["before_db"]["db_path"],
                db_snapshot["db_path"],
            )
            self.assertEqual(active[0]["collection"], "zotero-import-test")
            self.assertEqual(active[0]["scope_paper_ids"], ["P001"])
            self.assertEqual(active[0]["phase"], "importing")
            rendered = output.getvalue()
            self.assertIn("Automatic Zotero import is active", rendered)
            send.assert_called_once()
            confirm.assert_not_called()
            open_app.assert_not_called()

    def test_opening_zotero_recovers_completed_pending_collection_without_reimport(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            state_path = Path(temp_dir) / "review-state.json"
            event_path = Path(temp_dir) / "zotero-live-events.jsonl"
            review = review_fixture()
            collection = "zotero-import-recovered"
            review["pending_zotero_import"] = {
                "status": "importing",
                "paper_ids": ["P001"],
                "ready_paper_ids": ["P001"],
                "inflight_paper_ids": ["P001"],
                "collection": collection,
            }
            events = [
                {
                    "type": "import_pdf_ok",
                    "paper_id": "P001",
                    "collection_name": collection,
                },
                {
                    "type": "collection_view_ready",
                    "collection_name": collection,
                    "visible_items": 1,
                    "expected_items": 1,
                },
            ]
            event_path.write_text("events are mocked\n", encoding="utf-8")
            snapshot = {
                "ok": True,
                "db_path": "",
                "collection": collection,
                "papers": [{"paper_id": "P001", "title": "Interaction History"}],
                "collections": [],
                "_completed_import_paper_ids": ["P001"],
                "_failed_import_paper_ids": [],
                "_collection_view_ready": True,
            }
            state = {"events": []}
            with (
                patch.object(cli, "LIT_REVIEW_STATE", state_path),
                patch.object(cli, "load_literature_review_or_warn", return_value=review),
                patch.object(cli, "reconcile_literature_search_episodes", return_value=[]),
                patch.object(cli, "live_bridge_paths", return_value={"events": str(event_path)}),
                patch.object(cli, "read_jsonl", return_value=events),
                patch.object(cli, "live_event_cursor", return_value={"path": str(event_path), "offset": 0}),
                patch.object(cli, "zotero_app_running", return_value=True),
                patch.object(cli, "wait_for_zotero_import_snapshot", return_value=snapshot),
                patch.object(
                    cli,
                    "wait_for_zotero_collection_view",
                    return_value={"status": "ready", "event": events[-1], "events": events},
                ),
                patch.object(cli, "command_literature_send_to_zotero") as send,
                patch.object(cli, "read_zotero_pdf_annotations") as read_annotations,
                patch.object(cli, "write_review_state"),
            ):
                cli.command_literature_observe_zotero_live(state, [])

            self.assertEqual(review["pending_zotero_import"]["status"], "completed")
            self.assertEqual(len(active_literature_episodes(review, "zotero_reading")), 1)
            send.assert_not_called()
            read_annotations.assert_not_called()

    def test_opening_zotero_does_not_reimport_when_events_succeeded_and_db_is_locked(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            state_path = Path(temp_dir) / "review-state.json"
            event_path = Path(temp_dir) / "zotero-live-events.jsonl"
            collection = "zotero-import-event-recovery"
            review = review_fixture()
            review["pending_zotero_import"] = {
                "status": "importing",
                "paper_ids": ["P001"],
                "ready_paper_ids": ["P001"],
                "inflight_paper_ids": ["P001"],
                "collection": collection,
            }
            event = {
                "type": "import_pdf_ok",
                "paper_id": "P001",
                "collection_name": collection,
                "parentItem": {"itemID": 91, "key": "NEW-PARENT"},
            }
            event_path.write_text(json.dumps(event) + "\n", encoding="utf-8")
            event_snapshot = {
                "ok": True,
                "db_path": "",
                "collection": collection,
                "papers": [
                    {
                        "paper_id": "P001",
                        "title": review["papers"][0]["title"],
                        "zotero_item_id": 91,
                        "zotero_key": "NEW-PARENT",
                    }
                ],
                "collections": [],
                "_completed_import_paper_ids": ["P001"],
                "_failed_import_paper_ids": [],
                "_collection_view_ready": False,
                "snapshot_source": "live_import_events",
            }
            state = {"events": []}
            with (
                patch.object(cli, "LIT_REVIEW_STATE", state_path),
                patch.object(cli, "load_literature_review_or_warn", return_value=review),
                patch.object(cli, "reconcile_literature_search_episodes", return_value=[]),
                patch.object(cli, "live_bridge_paths", return_value={"events": str(event_path)}),
                patch.object(cli, "read_jsonl", return_value=[event]),
                patch.object(cli, "live_event_cursor", return_value={"path": str(event_path), "offset": 0}),
                patch.object(cli, "zotero_app_running", return_value=True),
                patch.object(cli, "read_zotero_snapshot", return_value={"ok": False, "error": "database is locked"}),
                patch.object(cli, "wait_for_zotero_import_snapshot", return_value=event_snapshot),
                patch.object(
                    cli,
                    "wait_for_zotero_collection_view",
                    return_value={"status": "timeout", "event": {}, "events": [event]},
                ),
                patch.object(cli, "command_literature_send_to_zotero") as send,
                patch.object(cli, "write_review_state"),
            ):
                cli.command_literature_observe_zotero_live(state, [])

            self.assertEqual(review["pending_zotero_import"]["status"], "completed")
            self.assertEqual(len(active_literature_episodes(review, "zotero_reading")), 1)
            send.assert_not_called()

    def test_opening_zotero_recovers_pending_collection_from_database_without_events(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            state_path = Path(temp_dir) / "review-state.json"
            event_path = Path(temp_dir) / "zotero-live-events.jsonl"
            review = review_fixture()
            collection = "zotero-import-recovered-from-db"
            review["pending_zotero_import"] = {
                "status": "importing",
                "paper_ids": ["P001"],
                "ready_paper_ids": ["P001"],
                "inflight_paper_ids": ["P001"],
                "collection": collection,
            }
            snapshot = {
                "ok": True,
                "db_path": "",
                "collection": collection,
                "papers": [
                    {
                        "zotero_key": "KEY-A",
                        "title": review["papers"][0]["title"],
                    }
                ],
                "collections": [],
            }
            state = {"events": []}
            output = io.StringIO()
            with (
                patch("sys.stdout", new=output),
                patch.object(cli, "LIT_REVIEW_STATE", state_path),
                patch.object(cli, "load_literature_review_or_warn", return_value=review),
                patch.object(cli, "reconcile_literature_search_episodes", return_value=[]),
                patch.object(cli, "live_bridge_paths", return_value={"events": str(event_path)}),
                patch.object(cli, "read_zotero_snapshot", return_value=snapshot),
                patch.object(cli, "zotero_app_running", return_value=True),
                patch.object(cli, "read_live_events_since", return_value=[]),
                patch.object(cli, "command_literature_send_to_zotero") as send,
                patch.object(cli, "write_review_state"),
                patch("literature.literature_review.write_review_state"),
            ):
                cli.command_literature_observe_zotero_live(state, [])

            self.assertEqual(review["pending_zotero_import"]["status"], "completed")
            active = active_literature_episodes(review, "zotero_reading")
            self.assertEqual(len(active), 1)
            self.assertEqual(active[0]["phase"], "reading_ready")
            self.assertIn("Recovered the completed Zotero collection", output.getvalue())
            send.assert_not_called()

    def test_terminal_zotero_import_error_stops_before_close_reading(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            state_path = Path(temp_dir) / "review-state.json"
            event_path = Path(temp_dir) / "zotero-events.jsonl"
            review = review_fixture()
            review["pending_zotero_import"] = {
                "status": "pending",
                "paper_ids": ["P001"],
                "ready_paper_ids": ["P001"],
                "failed_paper_ids": [],
            }
            empty_db = {
                "ok": True,
                "db_path": "/tmp/zotero.sqlite",
                "papers": [],
                "collections": [],
            }
            pdf_snapshot = {
                "ok": True,
                "db_path": "/tmp/zotero.sqlite",
                "annotations": [],
            }
            import_result = {
                "status": "opened",
                "paper_ids": ["P001"],
                "imported_paper_ids": ["P001"],
                "collection": "zotero-import-test",
            }
            live_error = {
                "type": "collection_membership_error",
                "request_id": "membership-1",
                "paper_ids": ["P001"],
                "collection_name": "zotero-import-test",
                "error": "collections not loaded",
            }
            state = {"events": []}
            output = io.StringIO()
            with (
                patch("sys.stdout", new=output),
                patch.object(cli, "LIT_REVIEW_STATE", state_path),
                patch.object(cli, "load_literature_review_or_warn", return_value=review),
                patch.object(cli, "reconcile_literature_search_episodes", return_value=[]),
                patch.object(cli, "read_zotero_snapshot", return_value=empty_db),
                patch.object(cli, "read_zotero_pdf_annotations", return_value=pdf_snapshot),
                patch.object(cli, "command_literature_send_to_zotero", return_value=import_result),
                patch.object(cli, "live_event_cursor", return_value={"path": str(event_path), "offset": 0}),
                patch.object(cli, "live_bridge_paths", return_value={"events": str(event_path)}),
                patch.object(cli, "read_live_events_since", return_value=[live_error]),
                patch.object(cli, "write_review_state"),
            ):
                cli.command_literature_observe_zotero_live(state, [])

            self.assertEqual(review["pending_zotero_import"]["status"], "retry_needed")
            self.assertEqual(review["pending_zotero_import"]["paper_ids"], ["P001"])
            self.assertFalse(active_literature_episodes(review, "zotero_reading"))
            self.assertIn("stopped before close reading", output.getvalue())

    def test_complete_db_import_continues_when_ui_view_selection_failed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            state_path = Path(temp_dir) / "review-state.json"
            event_path = Path(temp_dir) / "zotero-events.jsonl"
            event_path.touch()
            review = review_fixture()
            review["pending_zotero_import"] = {
                "status": "pending",
                "paper_ids": ["P001"],
                "ready_paper_ids": ["P001"],
                "failed_paper_ids": [],
            }
            db_snapshot = {
                "ok": True,
                "db_path": "/tmp/zotero.sqlite",
                "papers": [
                    {
                        "zotero_key": "KEY-A",
                        "title": "Interaction History",
                    }
                ],
                "collections": [],
            }
            pdf_snapshot = {
                "ok": True,
                "db_path": "/tmp/zotero.sqlite",
                "annotations": [],
            }
            import_result = {
                "status": "opened",
                "paper_ids": ["P001"],
                "imported_paper_ids": ["P001"],
                "collection": "zotero-import-test",
            }
            view_error = {
                "status": "error",
                "event": {
                    "type": "collection_view_error",
                    "collection_name": "zotero-import-test",
                    "error": "item tree did not bind to the imported collection",
                },
                "events": [],
            }
            output = io.StringIO()
            with (
                patch("sys.stdout", new=output),
                patch.object(cli, "LIT_REVIEW_STATE", state_path),
                patch.object(cli, "load_literature_review_or_warn", return_value=review),
                patch.object(cli, "reconcile_literature_search_episodes", return_value=[]),
                patch.object(cli, "interactive_available", return_value=True),
                patch.object(cli, "read_zotero_snapshot", return_value=db_snapshot),
                patch.object(cli, "read_zotero_pdf_annotations", return_value=pdf_snapshot),
                patch.object(cli, "command_literature_send_to_zotero", return_value=import_result),
                patch.object(cli, "live_event_cursor", return_value={"path": str(event_path), "offset": 0}),
                patch.object(cli, "live_bridge_paths", return_value={"events": str(event_path)}),
                patch.object(
                    cli,
                    "wait_for_zotero_import_snapshot",
                    return_value={
                        **db_snapshot,
                        "_completed_import_paper_ids": ["P001"],
                        "_failed_import_paper_ids": [],
                        "_collection_view_ready": False,
                    },
                ),
                patch.object(cli, "wait_for_zotero_collection_view", return_value=view_error),
                patch.object(cli, "read_live_events_since", return_value=[]),
                patch.object(cli, "write_review_state"),
            ):
                cli.command_literature_observe_zotero_live({"events": []}, [])

            self.assertEqual(review["pending_zotero_import"]["status"], "completed")
            active = active_literature_episodes(review, "zotero_reading")
            self.assertEqual(len(active), 1)
            self.assertEqual(active[0]["phase"], "reading_ready")
            rendered = output.getvalue()
            self.assertIn("could not automatically select the collection", rendered)
            self.assertIn("Reading capture is active", rendered)

    def test_pending_zotero_scope_excludes_unrelated_library_items(self) -> None:
        review = review_fixture()
        snapshot = {
            "ok": True,
            "papers": [
                {
                    "zotero_key": "KEY-A",
                    "title": "Interaction History",
                },
                {
                    "zotero_key": "KEY-OTHER",
                    "title": "Unrelated Historical Library Paper",
                },
            ],
        }

        scoped = cli.scope_zotero_snapshot_to_review_papers(
            review,
            snapshot,
            ["P001"],
        )

        self.assertEqual(
            [paper["zotero_key"] for paper in scoped["papers"]],
            ["KEY-A"],
        )
        self.assertEqual(len(review["papers"]), 1)

    def test_zotero_import_phase_accepts_database_collection_membership(self) -> None:
        review = review_fixture()
        review["pending_zotero_import"] = {
            "status": "importing",
            "paper_ids": ["P001"],
            "ready_paper_ids": ["P001"],
            "inflight_paper_ids": ["P001"],
        }
        episode = {
            "id": "LE-import",
            "status": "active",
            "phase": "importing",
            "db_path": "",
            "collection": "zotero-import-test",
            "before_db": {"ok": True, "papers": []},
            "before_pdf": {"ok": True, "annotations": []},
            "cursor": {"path": "/tmp/no-zotero-events", "offset": 0},
            "scope_paper_ids": ["P001"],
            "started_at": cli.now(),
            "last_activity_at": cli.now(),
            "paper_ids": [],
            "event_count": 0,
        }
        after_db = {
            "ok": True,
            "papers": [
                {
                    "zotero_key": "KEY-A",
                    "title": review["papers"][0]["title"],
                    "tags": [],
                    "notes": [],
                    "collections": ["zotero-import-test"],
                }
            ],
            "collections": [],
        }
        state = {"literature_review_contexts": []}

        import_complete = {
            "type": "import_pdf_ok",
            "paper_id": "P001",
            "collection_name": "zotero-import-test",
        }
        with (
            patch.object(cli, "read_live_events_since", return_value=[import_complete]),
            patch.object(cli, "read_zotero_snapshot", return_value=after_db),
            patch.object(
                cli,
                "read_zotero_pdf_annotations",
                return_value={"ok": True, "annotations": []},
            ),
            patch.object(cli, "write_review_state"),
            patch("literature.literature_review.write_review_state"),
        ):
            message = cli.sync_literature_zotero_episode(state, review, episode)

        self.assertEqual(episode["phase"], "reading_ready")
        self.assertEqual(review["pending_zotero_import"]["status"], "completed")
        self.assertIn("1/1 paper(s) imported", message)
        self.assertIn("Zotero import complete", message)
        self.assertIn("Collection-view confirmation is still pending", message)

    def test_zotero_background_import_progress_continues_after_foreground_wait(self) -> None:
        review = review_fixture()
        review["papers"].append(
            {
                "id": "P002",
                "title": "Workflow Provenance",
                "status": "cite",
                "reading_status": "unread",
                "review_ids": ["R-live-test"],
                "annotations": [],
                "notes": [],
            }
        )
        review["pending_zotero_import"] = {
            "status": "importing",
            "paper_ids": ["P001", "P002"],
            "ready_paper_ids": ["P001", "P002"],
            "inflight_paper_ids": ["P001", "P002"],
        }
        episode = {
            "id": "LE-background-import",
            "status": "active",
            "phase": "importing",
            "db_path": "",
            "collection": "zotero-import-test",
            "before_db": {"ok": True, "papers": []},
            "before_pdf": {"ok": True, "annotations": []},
            "cursor": {"path": "/tmp/no-zotero-events", "offset": 0},
            "scope_paper_ids": ["P001", "P002"],
            "completed_import_paper_ids": ["P001"],
            "last_import_progress_count": 1,
            "import_confirmation_version": 2,
            "started_at": cli.now(),
            "last_activity_at": cli.now(),
            "paper_ids": [],
            "event_count": 0,
        }
        snapshot = {
            "ok": True,
            "papers": [
                {"title": "Interaction History", "zotero_key": "KEY-A"},
                {"title": "Workflow Provenance", "zotero_key": "KEY-B"},
            ],
            "collections": [],
        }
        state = {"literature_review_contexts": []}
        second_import = {
            "type": "import_pdf_ok",
            "paper_id": "P002",
            "collection_name": "zotero-import-test",
        }
        with (
            patch.object(cli, "read_live_events_since", return_value=[second_import]),
            patch.object(cli, "read_zotero_snapshot", return_value=snapshot),
            patch.object(
                cli,
                "read_zotero_pdf_annotations",
                return_value={"ok": True, "annotations": []},
            ),
            patch.object(cli, "write_review_state"),
            patch("literature.literature_review.write_review_state"),
        ):
            progress = cli.sync_literature_zotero_episode(state, review, episode)

        self.assertEqual(episode["phase"], "reading_ready")
        self.assertIn("2/2 paper(s) imported", progress)
        self.assertIn("Zotero import complete: 2 paper(s)", progress)

    def test_zotero_close_preserves_incomplete_batch_for_retry(self) -> None:
        review = review_fixture()
        review["papers"].append(
            {
                "id": "P002",
                "title": "Second Review Paper",
                "authors": [],
                "year": "2026",
                "status": "unread",
                "reading_status": "unread",
                "review_ids": ["R-live-test"],
                "annotations": [],
                "notes": [],
            }
        )
        review["pending_zotero_import"] = {
            "status": "importing",
            "paper_ids": ["P001", "P002"],
            "ready_paper_ids": ["P001", "P002"],
            "inflight_paper_ids": ["P001", "P002"],
            "collection": "zotero-import-test",
        }
        episode = {
            "id": "LE-incomplete-import",
            "status": "active",
            "phase": "importing",
            "db_path": "",
            "collection": "zotero-import-test",
            "before_db": {"ok": True, "papers": []},
            "before_pdf": {"ok": True, "annotations": []},
            "cursor": {"path": "/tmp/no-zotero-events", "offset": 0},
            "scope_paper_ids": ["P001", "P002"],
            "started_at": cli.now(),
            "last_activity_at": cli.now(),
            "paper_ids": [],
            "event_count": 0,
        }
        after_db = {
            "ok": True,
            "papers": [
                {
                    "zotero_key": "KEY-A",
                    "title": review["papers"][0]["title"],
                    "tags": [],
                    "notes": [],
                    "collections": ["zotero-import-test"],
                }
            ],
            "collections": [],
        }
        live_events = [
            {
                "type": "import_pdf_ok",
                "request_id": "request-P001",
                "paper_id": "P001",
                "collection_name": "zotero-import-test",
            },
            {
                "type": "import_pdf_error",
                "request_id": "request-P002",
                "paper_id": "P002",
                "collection_name": "zotero-import-test",
                "error": "Import failed",
            },
            {"type": "bridge_stopped"},
        ]
        state = {"literature_review_contexts": []}

        with (
            patch.object(cli, "read_live_events_since", return_value=live_events),
            patch.object(cli, "read_zotero_snapshot", return_value=after_db),
            patch.object(
                cli,
                "read_zotero_pdf_annotations",
                return_value={"ok": True, "annotations": []},
            ),
            patch.object(cli, "write_review_state"),
            patch("literature.literature_review.write_review_state"),
        ):
            message = cli.sync_literature_zotero_episode(
                state,
                review,
                episode,
            )

        pending = review["pending_zotero_import"]
        self.assertEqual(pending["status"], "retry_needed")
        self.assertEqual(pending["paper_ids"], ["P002"])
        self.assertEqual(pending["collection"], "zotero-import-test")
        self.assertEqual(pending["last_import_errors"][0]["paper_id"], "P002")
        self.assertIn("1/2 paper(s) reached the collection", message)

    def test_zotero_inactive_and_reactivated_transitions_are_silent(self) -> None:
        review = review_fixture()
        episode = {
            "id": "LE-reading",
            "status": "active",
            "phase": "reading_ready",
            "db_path": "",
            "collection": "zotero-import-test",
            "before_db": {"ok": True, "papers": []},
            "before_pdf": {"ok": True, "annotations": []},
            "cursor": {"path": "/tmp/no-zotero-events", "offset": 0},
            "scope_paper_ids": [],
            "started_at": (datetime.now() - timedelta(minutes=20)).isoformat(),
            "last_activity_at": (
                datetime.now() - timedelta(minutes=16)
            ).isoformat(),
            "paper_ids": [],
            "event_count": 0,
        }
        state = {"literature_review_contexts": []}
        empty_db = {"ok": True, "papers": [], "collections": []}

        with (
            patch.object(cli, "read_live_events_since", return_value=[]),
            patch.object(cli, "read_zotero_snapshot", return_value=empty_db),
            patch.object(
                cli,
                "read_zotero_pdf_annotations",
                return_value={"ok": True, "annotations": []},
            ),
            patch.object(cli, "write_review_state"),
            patch("literature.literature_review.write_review_state"),
        ):
            inactive_message = cli.sync_literature_zotero_episode(
                state, review, episode
            )

        self.assertEqual(episode["status"], "inactive")
        self.assertIsNone(inactive_message)

        with (
            patch.object(
                cli,
                "read_live_events_since",
                return_value=[{"type": "selection_changed", "item": {}}],
            ),
            patch.object(cli, "read_zotero_snapshot", return_value=empty_db),
            patch.object(
                cli,
                "read_zotero_pdf_annotations",
                return_value={"ok": True, "annotations": []},
            ),
            patch.object(cli, "write_review_state"),
            patch("literature.literature_review.write_review_state"),
        ):
            active_message = cli.sync_literature_zotero_episode(
                state, review, episode
            )

        self.assertEqual(episode["status"], "active")
        self.assertIsNone(active_message)

    def test_search_completion_is_reported_as_processing_ready(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            completion_path = Path(temp_dir) / "completion.json"
            completion_path.write_text('{"ok": true}', encoding="utf-8")
            review = review_fixture()
            review["episodes"] = [
                {
                    "id": "LE-search",
                    "kind": "search",
                    "status": "active",
                    "completion_path": str(completion_path),
                }
            ]

            self.assertTrue(cli.literature_search_processing_ready(review))

    def test_finish_request_is_reported_before_worker_downloads_complete(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            session_path = Path(temp_dir) / "search.jsonl"
            session_path.write_text(
                json.dumps(
                    {"type": "literature_search_finish_requested", "queued_count": 3}
                )
                + "\n",
                encoding="utf-8",
            )
            review = review_fixture()
            review["episodes"] = [
                {
                    "id": "LE-search",
                    "kind": "search",
                    "status": "active",
                    "session_path": str(session_path),
                    "completion_path": str(Path(temp_dir) / "pending.json"),
                }
            ]

            self.assertTrue(cli.literature_search_processing_ready(review))

    def test_stale_review_cannot_overwrite_an_active_review(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            state_path = Path(temp_dir) / "review-state.json"
            write_review_state(review_fixture(), state_path)
            stale = review_fixture()
            stale["review_id"] = "R-stale"

            with self.assertRaisesRegex(RuntimeError, "Refusing to overwrite"):
                write_review_state(stale, state_path)

            self.assertEqual(
                json.loads(state_path.read_text(encoding="utf-8"))["review_id"],
                "R-live-test",
            )

    def test_zotero_running_accepts_lowercase_macos_executable(self) -> None:
        with patch.object(cli, "process_running", return_value=True) as running:
            self.assertTrue(cli.zotero_app_running())
        self.assertIn("zotero", running.call_args.args[0])

    def test_zotero_running_is_false_when_neither_process_name_exists(self) -> None:
        with patch.object(cli, "process_running", return_value=False):
            self.assertFalse(cli.zotero_app_running())

    def test_zotero_running_falls_back_when_process_list_is_unavailable(self) -> None:
        with (
            patch.object(cli, "process_running", return_value=None),
            patch.object(cli, "platform_key", return_value="macos"),
            patch.object(cli, "macos_application_running", return_value=True) as fallback,
        ):
            self.assertTrue(cli.zotero_app_running())
        fallback.assert_called_once_with("Zotero")

    def test_zotero_running_treats_unavailable_detection_as_unknown(self) -> None:
        with (
            patch.object(cli, "process_running", return_value=None),
            patch.object(cli, "platform_key", return_value="linux"),
        ):
            self.assertTrue(cli.zotero_app_running())

    def test_windows_cli_input_polling_does_not_depend_on_select(self) -> None:
        with (
            patch.object(cli, "interactive_available", return_value=True),
            patch.object(cli, "platform_key", return_value="windows"),
            patch.object(
                cli, "windows_console_polling_available", return_value=False
            ),
            patch.object(cli, "read_review_state", return_value=None),
            patch.object(cli, "literature_cli_update_ready", return_value=False),
            patch.object(cli.sys.stdin, "readline", return_value="next step\r\n"),
            patch.object(cli.select, "select") as select_call,
        ):
            result = cli.read_cli_input_with_lifecycle({}, prompt="collab> ")

        self.assertEqual(result, "next step")
        select_call.assert_not_called()

    def test_windows_console_lifecycle_prompt_has_no_competing_stdin_reader(self) -> None:
        class FakeWindowsConsole:
            def __init__(self) -> None:
                self.characters = iter("next step\r")

            def kbhit(self) -> bool:
                return True

            def getwch(self) -> str:
                return next(self.characters)

        confirmations: list[bool] = []

        def report(_state: dict[str, object]) -> None:
            confirmations.append(
                cli.confirm_action(
                    "Continue to Zotero for close reading now?",
                    default=True,
                )
            )

        output = io.StringIO()
        with (
            patch.object(cli, "interactive_available", return_value=True),
            patch.object(cli, "platform_key", return_value="windows"),
            patch.object(cli, "_WINDOWS_CONSOLE", FakeWindowsConsole()),
            patch.object(cli, "read_review_state", return_value=None),
            patch.object(
                cli,
                "literature_cli_update_ready",
                side_effect=[True] + [False] * 20,
            ),
            patch.object(cli, "report_literature_episode_updates", side_effect=report),
            patch.object(cli, "gephi_lifecycle_notifications_pending", return_value=False),
            patch("builtins.input", return_value="y"),
            patch.object(cli.sys.stdin, "readline") as threaded_readline,
            patch.object(cli.sys, "stdout", output),
        ):
            result = cli.read_cli_input_with_lifecycle({}, prompt="collab> ")

        self.assertEqual(result, "next step")
        self.assertEqual(confirmations, [True])
        threaded_readline.assert_not_called()

    def test_lifecycle_notifications_are_persistent_and_consumed_once(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "notifications.json"
            queue_literature_notification({"message": "search finished"}, path=path)

            first = consume_literature_notifications(path=path)
            second = consume_literature_notifications(path=path)

            self.assertEqual(first[0]["message"], "search finished")
            self.assertEqual(second, [])

    def test_incremental_zotero_checkpoint_notifications_are_silent(self) -> None:
        state = {"events": [], "literature_review_contexts": []}
        notifications = [
            {"message": "Zotero checkpoint synchronized 6 new event/change(s)."},
            {
                "message": (
                    "Zotero evidence synchronization is temporarily unavailable."
                )
            },
            {
                "message": (
                    "Zotero reading episode LE-reading finalized automatically."
                )
            },
        ]
        stdout = io.StringIO()
        with (
            patch.object(
                cli,
                "consume_literature_notifications",
                return_value=notifications,
            ),
            patch.object(cli, "read_review_state", return_value=None),
            patch.object(cli, "save_state"),
            patch.object(cli.sys, "stdout", stdout),
        ):
            handled = cli.report_literature_episode_updates(state)

        self.assertTrue(handled)
        self.assertNotIn("checkpoint synchronized", stdout.getvalue())
        self.assertNotIn("temporarily unavailable", stdout.getvalue())
        self.assertIn(
            "Zotero reading episode LE-reading finalized automatically.",
            stdout.getvalue(),
        )

    def test_transient_zotero_sync_failure_is_silent_and_warning_is_deduplicated(self) -> None:
        review = review_fixture()
        episode = {
            "id": "LE-transient-sync",
            "kind": "zotero_reading",
            "status": "active",
            "phase": "reading_ready",
            "db_path": "/tmp/zotero.sqlite",
            "collection": "test-collection",
            "before_db": {"ok": True, "papers": []},
            "before_pdf": {"ok": True, "annotations": []},
            "cursor": {"path": "/tmp/no-zotero-events", "offset": 0},
            "started_at": cli.now(),
            "last_activity_at": cli.now(),
        }
        failure = {"ok": False, "error": "database is temporarily locked"}
        state = {"literature_review_contexts": []}

        with (
            patch.object(cli, "read_live_events_since", return_value=[]),
            patch.object(cli, "read_zotero_snapshot", return_value=failure),
            patch.object(cli, "read_zotero_pdf_annotations", return_value=failure),
            patch.object(cli, "write_review_state"),
        ):
            messages = [
                cli.sync_literature_zotero_episode(state, review, episode)
                for _ in range(cli.ZOTERO_SYNC_WARNING_THRESHOLD + 1)
            ]

        self.assertTrue(
            all(message is None for message in messages[: cli.ZOTERO_SYNC_WARNING_THRESHOLD - 1])
        )
        self.assertEqual(
            messages[cli.ZOTERO_SYNC_WARNING_THRESHOLD - 1],
            "Zotero evidence sync is retrying in the background. "
            "Your annotations remain saved in Zotero.",
        )
        self.assertIsNone(messages[-1])
        self.assertEqual(
            episode["evidence_sync_failure_count"],
            cli.ZOTERO_SYNC_WARNING_THRESHOLD + 1,
        )

    def test_metadata_failure_does_not_block_fresh_annotation_sync(self) -> None:
        review = review_fixture()
        review["papers"][0]["zotero_item_id"] = 10
        before_db = {
            "ok": True,
            "papers": [
                {
                    "zotero_item_id": 10,
                    "zotero_key": "KEY-A",
                    "title": review["papers"][0]["title"],
                    "tags": [],
                    "notes": [],
                    "collections": ["zotero-import-test"],
                }
            ],
            "collections": [],
        }
        episode = {
            "id": "LE-partial-sync",
            "kind": "zotero_reading",
            "status": "active",
            "phase": "reading_ready",
            "db_path": "/tmp/zotero.sqlite",
            "collection": "zotero-import-test",
            "before_db": before_db,
            "before_pdf": {"ok": True, "annotations": []},
            "cursor": {"path": "/tmp/no-zotero-events", "offset": 0},
            "started_at": cli.now(),
            "last_activity_at": cli.now(),
        }
        annotation_snapshot = {
            "ok": True,
            "annotations": [
                {
                    "source": "zotero_pdf_reader",
                    "zotero_annotation_item_id": 20,
                    "zotero_parent_item_id": 10,
                    "zotero_annotation_key": "ANN-A",
                    "page": "3",
                    "text": "Interaction history supports task resumption.",
                    "comment": "Useful evidence for continuity.",
                    "zotero_parent_title": review["papers"][0]["title"],
                }
            ],
        }
        state = {"literature_review_contexts": []}
        with (
            patch.object(cli, "read_live_events_since", return_value=[]),
            patch.object(
                cli,
                "read_zotero_snapshot",
                return_value={"ok": False, "error": "database is locked"},
            ),
            patch.object(
                cli,
                "read_zotero_pdf_annotations",
                return_value=annotation_snapshot,
            ),
            patch.object(cli, "write_review_state"),
            patch("literature.literature_review.write_review_state"),
            patch("literature.literature_review.append_review_interaction_events"),
            patch("literature.literature_review.append_review_event"),
        ):
            message = cli.sync_literature_zotero_episode(state, review, episode)

        self.assertIsNone(message)
        self.assertEqual(episode["annotation_counts_by_paper"], {"P001": 1})
        self.assertEqual(len(review["papers"][0]["annotations"]), 1)

    def test_live_annotation_sync_survives_locked_database_and_duplicate_parent(self) -> None:
        review = review_fixture()
        review["papers"][0]["zotero_item_id"] = 10
        before_db = {
            "ok": True,
            "papers": [
                {
                    "zotero_item_id": 10,
                    "zotero_key": "OLD-PARENT",
                    "title": review["papers"][0]["title"],
                    "tags": [],
                    "notes": [],
                    "collections": ["zotero-import-test"],
                }
            ],
            "collections": [],
        }
        episode = {
            "id": "LE-live-locked-sync",
            "kind": "zotero_reading",
            "status": "active",
            "phase": "reading_ready",
            "db_path": "/tmp/zotero.sqlite",
            "collection": "zotero-import-test",
            "scope_paper_ids": ["P001"],
            "before_db": before_db,
            "before_pdf": {"ok": True, "annotations": []},
            "cursor": {"path": "/tmp/zotero-events", "offset": 0},
            "started_at": cli.now(),
            "last_activity_at": cli.now(),
        }
        annotation = {
            "source": "zotero_live_bridge",
            "paper_id": "P001",
            "zotero_annotation_item_id": 120,
            "zotero_annotation_key": "ANN-NEW",
            "zotero_parent_item_id": 99,
            "zotero_parent_title": review["papers"][0]["title"],
            "page": "4",
            "text": "Funding impacts can be measured across multiple dimensions.",
            "comment": "Supports the multidimensional impact argument.",
            "color": "#ffd400",
        }
        event = {"type": "annotation_saved", "annotation": annotation}
        failure = {"ok": False, "error": "database is locked"}
        state = {"literature_review_contexts": []}
        with (
            patch.object(cli, "read_live_events_since", return_value=[event]),
            patch.object(cli, "read_zotero_snapshot", return_value=failure),
            patch.object(cli, "read_zotero_pdf_annotations", return_value=failure),
            patch.object(cli, "write_review_state"),
            patch("literature.literature_review.write_review_state"),
            patch("literature.literature_review.append_review_interaction_events"),
            patch("literature.literature_review.append_review_event"),
        ):
            message = cli.sync_literature_zotero_episode(state, review, episode)

        self.assertIsNone(message)
        self.assertEqual(episode["annotation_counts_by_paper"], {"P001": 1})
        stored = review["papers"][0]["annotations"]
        self.assertEqual(len(stored), 1)
        self.assertEqual(stored[0]["zotero_parent_item_id"], 99)
        self.assertEqual(stored[0]["user_comment"], annotation["comment"])

    def test_active_zotero_annotations_render_a_live_checkpoint_once(self) -> None:
        review = review_fixture()
        review["papers"][0]["annotations"] = [
            {
                "source": "zotero_pdf_reader",
                "zotero_annotation_key": "ANN-A",
                "page": "3",
                "quoted_text": "Interaction history supports task resumption.",
                "text": "Interaction history supports task resumption.",
            }
        ]
        review["episodes"] = [
            {
                "id": "LE-live-checkpoint",
                "kind": "zotero_reading",
                "status": "active",
                "annotation_paper_ids": ["P001"],
                "annotation_counts_by_paper": {"P001": 1},
                "annotation_pages_by_paper": {"P001": ["3"]},
            }
        ]
        output = io.StringIO()
        with patch.object(cli, "write_review_state"), redirect_stdout(output):
            first = cli.render_live_zotero_annotation_checkpoint(review)
            second = cli.render_live_zotero_annotation_checkpoint(review)

        self.assertTrue(first)
        self.assertFalse(second)
        self.assertIn("Latest Zotero annotations synchronized", output.getvalue())
        self.assertIn("Annotation Checkpoint", output.getvalue())

    def test_incremental_zotero_events_do_not_repaint_idle_prompt(self) -> None:
        review = review_fixture()
        review["episodes"] = [
            {
                "id": "LE-reading",
                "kind": "zotero_reading",
                "status": "active",
                "phase": "reading_ready",
            }
        ]
        with (
            patch.object(cli, "literature_notifications_pending", return_value=False),
            patch.object(cli, "read_review_state", return_value=review),
            patch.object(cli, "literature_lifecycle_work_ready", return_value=True),
        ):
            self.assertFalse(cli.literature_cli_update_ready())

    def test_silent_lifecycle_checkpoint_queues_only_real_messages(self) -> None:
        review = review_fixture()
        state = {"events": []}
        with (
            patch.object(
                cli,
                "reconcile_literature_episodes",
                return_value=["Zotero collection ready: 1 paper(s). Reading capture is now active."],
            ),
            patch.object(cli, "queue_literature_notification") as queue,
            patch.object(cli, "save_state"),
        ):
            cli.checkpoint_literature_lifecycle_silently(state, review)

        queue.assert_called_once()
        self.assertIn("collection ready", queue.call_args.args[0]["message"])

    def test_idle_cli_prompt_foregrounds_lifecycle_before_next_command(self) -> None:
        stdin = io.StringIO("next command\n")
        stdout = io.StringIO()
        with (
            patch.object(cli, "gephi_lifecycle_notifications_pending", return_value=False),
            patch.object(cli, "interactive_available", return_value=True),
            patch.object(cli, "platform_key", return_value="linux"),
            patch.object(
                cli, "windows_console_polling_available", return_value=False
            ),
            patch.object(cli, "read_review_state", return_value=None),
            patch.object(cli, "read_active_gephi_session", return_value=None),
            patch.object(cli, "literature_cli_update_ready", return_value=True),
            patch.object(cli, "report_literature_episode_updates") as report,
            patch.object(cli.select, "select", return_value=([stdin], [], [])),
            patch.object(cli.sys, "stdin", stdin),
            patch.object(cli.sys, "stdout", stdout),
        ):
            raw = cli.read_cli_input_with_lifecycle({})

        self.assertEqual(raw, "next command")
        report.assert_called_once_with({})
        self.assertGreaterEqual(stdout.getvalue().count("collab> "), 2)

    def test_cli_prompt_is_colored_only_in_interactive_terminals(self) -> None:
        with (
            patch.object(cli, "interactive_available", return_value=True),
            patch.object(cli, "read_active_gephi_session", return_value=None),
        ):
            interactive_prompt = cli.cli_prompt()
        with (
            patch.object(cli, "interactive_available", return_value=False),
            patch.object(cli, "read_active_gephi_session", return_value=None),
        ):
            plain_prompt = cli.cli_prompt()

        self.assertEqual(interactive_prompt, "\n\033[96;1mcollab> \033[0m")
        self.assertEqual(plain_prompt, "\ncollab> ")

    def test_browser_closed_event_triggers_processing_before_worker_completion(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            session_path = Path(temp_dir) / "search.jsonl"
            session_path.write_text(
                json.dumps({"type": "closed", "url": "https://scholar.google.com"})
                + "\n",
                encoding="utf-8",
            )
            review = review_fixture()
            review["episodes"] = [
                {
                    "id": "LE-search",
                    "kind": "search",
                    "status": "active",
                    "session_path": str(session_path),
                    "completion_path": str(Path(temp_dir) / "not-finished.json"),
                    "worker_pid": 12345,
                }
            ]

            self.assertTrue(cli.literature_search_processing_ready(review))
            with patch.object(cli, "write_review_state"):
                cli.mark_literature_search_processing_notice(review)
            self.assertFalse(cli.literature_search_processing_ready(review))
            self.assertTrue(review["episodes"][0].get("processing_notice_shown_at"))

    def test_zotero_opened_paper_is_marked_read_without_range_prompt(self) -> None:
        review = review_fixture()
        paper = review["papers"][0]
        paper["status"] = "unread"
        paper["reading_status"] = "unread"
        episode = {
            "id": "LE-reading",
            "kind": "zotero_reading",
            "judgment_paper_ids": ["P001"],
        }
        snapshot = {
            "papers": [
                {
                    "title": paper["title"],
                    "zotero_key": paper["zotero_key"],
                    "tags": [],
                }
            ]
        }

        with (
            patch.object(cli, "write_review_state"),
            patch("literature.literature_review.write_review_state"),
            patch("literature.literature_review.append_review_event"),
        ):
            cli.prepare_zotero_judgment_followup(review, episode, snapshot)

        self.assertEqual(paper["reading_status"], "read")
        self.assertEqual(episode["judgment_followup_status"], "completed")
        self.assertEqual(episode["citation_followup_paper_ids"], [])

    def test_zotero_cite_tag_sets_citation_preference(self) -> None:
        review = review_fixture()
        paper = review["papers"][0]
        paper["status"] = "unread"
        paper["reading_status"] = "unread"
        episode = {
            "id": "LE-cite-tag",
            "kind": "zotero_reading",
            "judgment_paper_ids": ["P001"],
        }
        snapshot = {
            "papers": [
                {
                    "title": paper["title"],
                    "zotero_key": paper["zotero_key"],
                    "tags": ["Cite"],
                }
            ]
        }

        with (
            patch.object(cli, "write_review_state"),
            patch("literature.literature_review.write_review_state"),
            patch("literature.literature_review.append_review_event"),
        ):
            cli.prepare_zotero_judgment_followup(review, episode, snapshot)

        self.assertEqual(paper["status"], "cite")
        self.assertEqual(paper["reading_status"], "read")
        self.assertEqual(episode["judgment_followup_status"], "completed")
        self.assertEqual(episode["cite_tag_paper_ids"], ["P001"])

    def test_missing_zotero_cite_tag_removes_previous_cite_preference(self) -> None:
        review = review_fixture()
        paper = review["papers"][0]
        snapshot = {
            "papers": [
                {
                    "title": paper["title"],
                    "zotero_key": paper["zotero_key"],
                    "tags": [],
                }
            ]
        }

        with patch.object(cli, "write_review_state"):
            result = cli.sync_zotero_citation_preferences(
                review,
                snapshot,
                ["P001"],
            )

        self.assertEqual(result["not_cited"], ["P001"])
        self.assertEqual(paper["status"], "read")
        self.assertEqual(paper["reading_status"], "read")

    def test_only_annotated_paper_without_cite_tag_prompts_for_citation(self) -> None:
        review = review_fixture()
        paper = review["papers"][0]
        paper["status"] = "read"
        paper["annotations"] = [
            {
                "annotation_id": "A001",
                "page": "3",
                "type": "highlight",
                "text": (
                    "Interaction history restores prior task context across "
                    "long-running collaborative sessions."
                ),
            }
        ]
        episode = {
            "id": "LE-partial-annotations",
            "kind": "zotero_reading",
            "status": "finalized",
            "judgment_paper_ids": ["P001"],
            "annotation_paper_ids": ["P001"],
            "final_evidence_sync_version": 1,
        }
        snapshot = {
            "papers": [
                {
                    "title": paper["title"],
                    "zotero_key": paper["zotero_key"],
                    "tags": [],
                }
            ]
        }
        with (
            patch.object(cli, "write_review_state"),
            patch("literature.literature_review.write_review_state"),
            patch("literature.literature_review.append_review_event"),
        ):
            cli.prepare_zotero_judgment_followup(review, episode, snapshot)
        review["episodes"] = [episode]

        with (
            patch.object(cli, "interactive_available", return_value=True),
            patch.object(
                cli,
                "choose_many_with_arrows",
                return_value=["P001"],
            ) as choose_many,
            patch.object(cli, "ask_status_after_readback") as old_prompt,
            patch.object(cli, "write_review_state"),
            patch.object(cli, "log_event"),
            patch("literature.literature_review.append_review_event"),
        ):
            handled = cli.process_pending_zotero_judgment_followups({}, review)

        self.assertTrue(handled)
        self.assertEqual(choose_many.call_args.args[0], "Which annotated papers should be cited?")
        self.assertEqual(choose_many.call_args.kwargs["default_values"], [])
        old_prompt.assert_not_called()
        self.assertEqual(paper["status"], "cite")

    def test_comment_only_paper_does_not_prompt_for_citation(self) -> None:
        review = review_fixture()
        paper = review["papers"][0]
        paper["status"] = "read"
        paper["annotations"] = [
            {
                "annotation_id": "N001",
                "page": "3",
                "type": "note",
                "comment": "A reader comment without quoted source text.",
            }
        ]
        episode = {
            "id": "LE-comment-only",
            "kind": "zotero_reading",
            "status": "finalized",
            "judgment_paper_ids": ["P001"],
            "annotation_paper_ids": ["P001"],
            "final_evidence_sync_version": 1,
        }
        snapshot = {
            "papers": [
                {
                    "title": paper["title"],
                    "zotero_key": paper["zotero_key"],
                    "tags": [],
                }
            ]
        }

        with patch.object(cli, "write_review_state"):
            cli.prepare_zotero_judgment_followup(review, episode, snapshot)

        self.assertEqual(episode["judgment_followup_status"], "completed")
        self.assertEqual(episode["annotation_checkpoint_status"], "completed")
        self.assertEqual(episode["citation_followup_paper_ids"], [])

    def test_empty_citation_followup_is_deferred_instead_of_finalized(self) -> None:
        review = review_fixture()
        paper = review["papers"][0]
        paper["status"] = "read"
        episode = {
            "id": "LE-citation-cancelled",
            "kind": "zotero_reading",
            "status": "finalized",
            "judgment_scope_version": 4,
            "final_evidence_sync_version": 1,
            "annotation_checkpoint_status": "completed",
            "annotation_color_semantics_status": "completed",
            "judgment_followup_status": "pending",
            "citation_followup_paper_ids": ["P001"],
        }
        review["episodes"] = [episode]
        output = io.StringIO()

        with (
            patch("sys.stdout", new=output),
            patch.object(cli, "interactive_available", return_value=True),
            patch.object(cli, "choose_many_with_arrows", return_value=[]),
            patch.object(cli, "confirm_action", return_value=True) as confirm,
            patch.object(cli, "write_review_state"),
            patch.object(cli, "log_event"),
        ):
            handled = cli.process_pending_zotero_judgment_followups({}, review)

        self.assertTrue(handled)
        self.assertEqual(episode["judgment_followup_status"], "deferred")
        self.assertEqual(paper["status"], "read")
        self.assertIn("/literature-citations", output.getvalue())
        confirm.assert_called_once_with(
            "No papers are selected. Keep the current citation range and return?",
            default=True,
        )

    def test_literature_citations_reopens_and_saves_the_range(self) -> None:
        review = review_fixture()
        paper = review["papers"][0]
        paper["status"] = "read"
        paper["annotations"] = [
            {
                "annotation_id": "A001",
                "type": "highlight",
                "page": "3",
                "text": "Retained interaction history supports task resumption.",
            }
        ]
        review["episodes"] = [
            {
                "id": "LE-citation-deferred",
                "kind": "zotero_reading",
                "status": "finalized",
                "judgment_followup_status": "deferred",
            }
        ]

        with (
            patch.object(cli, "load_literature_review_or_warn", return_value=review),
            patch.object(cli, "choose_many_with_arrows", return_value=["P001"]),
            patch.object(cli, "write_review_state"),
            patch.object(cli, "log_event"),
            patch("literature.literature_corpus.write_review_state"),
            patch("literature.literature_review.write_review_state"),
            patch("literature.literature_review.append_review_event"),
        ):
            cli.command_literature_citations({"events": []}, [])

        self.assertEqual(paper["status"], "cite")
        self.assertEqual(review["synthesis_citation_range"]["paper_ids"], ["P001"])
        self.assertEqual(
            review["episodes"][0]["judgment_followup_status"],
            "completed",
        )

    def test_natural_language_can_reopen_citation_range(self) -> None:
        with patch.object(cli, "read_review_state", return_value=review_fixture()):
            self.assertTrue(
                cli.likely_literature_followup_task(
                    "Let me choose the papers to cite again."
                )
            )
        self.assertTrue(
            cli.likely_citation_range_edit_request(
                "I need to edit the citation range."
            )
        )

    def test_annotation_checkpoint_uses_deduplicated_review_count(self) -> None:
        review = review_fixture()
        review["papers"][0]["annotations"] = [
            {
                "annotation_id": "A001",
                "page": "3",
                "type": "highlight",
                "text": (
                    "Interaction history restores prior task context across "
                    "long-running collaborative sessions."
                ),
            }
        ]
        episode = {
            "annotation_paper_ids": ["P001"],
            "annotation_counts_by_paper": {"P001": 2},
        }

        with patch.object(cli, "print_compact_table") as table:
            cli.render_zotero_annotation_checkpoint(review, episode)

        rows = table.call_args.args[2]
        self.assertEqual(rows[0][2], "1")

    def test_final_zotero_recovery_imports_collection_annotations(self) -> None:
        review = review_fixture()
        review["papers"][0]["annotations"] = []
        episode = {
            "id": "LE-final-recovery",
            "kind": "zotero_reading",
            "status": "finalized",
            "db_path": "/tmp/zotero.sqlite",
            "collection": "test-collection",
        }
        snapshot = {
            "ok": True,
            "papers": [
                {
                    "zotero_item_id": 10,
                    "zotero_key": "KEY-A",
                    "item_type": "document",
                    "title": "Interaction History",
                    "authors": ["A Author"],
                    "year": "2026",
                    "venue": "arXiv",
                    "url": "https://example.org/paper",
                    "doi": "",
                    "tags": [],
                    "collections": ["test-collection"],
                    "notes": [],
                    "attachments": [],
                }
            ],
        }
        annotations = {
            "ok": True,
            "annotations": [
                {
                    "source": "zotero_pdf_reader",
                    "zotero_annotation_item_id": 20,
                    "zotero_parent_item_id": 10,
                    "zotero_annotation_key": "ANN-A",
                    "page": "4",
                    "text": "Interaction history supports workflow recovery.",
                    "comment": "Relevant evidence.",
                    "zotero_parent_title": "Interaction History",
                    "zotero_parent_doi": "",
                    "zotero_parent_url": "https://example.org/paper",
                }
            ],
        }

        with (
            patch.object(cli, "read_zotero_snapshot", return_value=snapshot),
            patch.object(
                cli,
                "read_zotero_pdf_annotations",
                return_value=annotations,
            ),
            patch.object(cli, "write_review_state"),
            patch("literature.literature_review.write_review_state"),
            patch("literature.literature_review.append_review_interaction_events"),
            patch("literature.literature_review.append_review_event"),
        ):
            result = cli.recover_zotero_collection_evidence(review, episode)

        self.assertTrue(result["ok"])
        self.assertEqual(result["annotation_paper_ids"], ["P001"])
        self.assertEqual(len(review["papers"][0]["annotations"]), 1)
        self.assertEqual(episode["final_evidence_sync_version"], 1)

    def test_final_zotero_recovery_refreshes_the_last_live_snapshots(self) -> None:
        review = review_fixture()
        review["papers"][0]["zotero_item_id"] = 10
        snapshot = {
            "ok": True,
            "papers": [
                {
                    "zotero_item_id": 10,
                    "zotero_key": "KEY-A",
                    "item_type": "document",
                    "title": "Interaction History",
                    "authors": ["A Author"],
                    "year": "2026",
                    "venue": "CHI",
                    "url": "https://example.org/paper",
                    "doi": "",
                    "tags": ["cite"],
                    "collections": [],
                    "notes": [],
                    "attachments": [],
                }
            ],
        }
        annotations = {
            "ok": True,
            "annotations": [
                {
                    "source": "zotero_pdf_reader",
                    "zotero_annotation_item_id": 20,
                    "zotero_parent_item_id": 10,
                    "zotero_annotation_key": "ANN-A",
                    "page": "4",
                    "text": "Interaction history supports task resumption.",
                    "comment": "",
                    "zotero_parent_title": "Interaction History",
                    "zotero_parent_doi": "",
                    "zotero_parent_url": "https://example.org/paper",
                }
            ],
        }
        episode = {
            "id": "LE-cached-recovery",
            "kind": "zotero_reading",
            "status": "finalized",
            "before_db": snapshot,
            "before_pdf": annotations,
        }

        with (
            patch.object(cli, "read_zotero_snapshot", return_value=snapshot) as read_db,
            patch.object(
                cli,
                "read_zotero_pdf_annotations",
                return_value=annotations,
            ) as read_annotations,
            patch.object(cli, "write_review_state"),
            patch("literature.literature_review.write_review_state"),
            patch("literature.literature_review.append_review_interaction_events"),
            patch("literature.literature_review.append_review_event"),
        ):
            result = cli.recover_zotero_collection_evidence(review, episode)

        self.assertTrue(result["ok"])
        self.assertEqual(result["annotation_paper_ids"], ["P001"])
        read_db.assert_called_once()
        read_annotations.assert_called_once()

    def test_zotero_episode_selectors_limit_all_library_recovery(self) -> None:
        review = review_fixture()
        review["papers"][0]["zotero_item_id"] = 10
        episode = {"paper_ids": ["P001"]}
        live_summary = {
            "selected_items": [
                {"item": {"itemID": 11, "key": "KEY-B", "title": "Second paper"}}
            ],
            "opened_readers": [],
            "closed_readers": [],
        }

        item_ids, item_keys = cli.zotero_episode_item_selectors(
            review,
            episode,
            live_summary,
        )

        self.assertEqual(item_ids, [10, 11])
        self.assertEqual(item_keys, ["KEY-A", "KEY-B"])

    def test_collection_picker_does_not_read_every_library_item(self) -> None:
        with (
            patch.object(
                cli,
                "read_zotero_snapshot",
                return_value={"ok": True, "collections": []},
            ) as snapshot,
            patch.object(cli, "interactive_available", return_value=False),
        ):
            self.assertEqual(cli.choose_zotero_collection(), "")

        snapshot.assert_called_once_with("", include_papers=False)

    def test_background_browser_worker_is_durable_on_each_platform(self) -> None:
        for platform_name, starts_new_session in (
            ("macos", True),
            ("windows", False),
            ("linux", True),
        ):
            with self.subTest(platform=platform_name), tempfile.TemporaryDirectory() as temp_dir:
                output = Path(temp_dir) / "web-session.jsonl"
                process = Mock(pid=4321)
                with (
                    patch("literature.web_observer.platform_key", return_value=platform_name),
                    patch("literature.web_observer.subprocess.Popen", return_value=process) as popen,
                    patch(
                        "literature.web_observer.subprocess.CREATE_NEW_PROCESS_GROUP",
                        0x00000200,
                        create=True,
                    ),
                    patch(
                        "literature.web_observer.subprocess.DETACHED_PROCESS",
                        0x00000008,
                        create=True,
                    ),
                ):
                    result = start_observed_target_background(
                        "https://scholar.google.com/scholar?q=test",
                        output,
                        {"task": "literature review search"},
                        "test-router",
                        literature_review_mode=True,
                    )

                request = json.loads(
                    Path(result["request_path"]).read_text(encoding="utf-8")
                )
                self.assertTrue(result["ok"])
                self.assertEqual(result["pid"], 4321)
                self.assertEqual(request["session_id"], result["session_id"])
                self.assertTrue(request["literature_review_mode"])
                self.assertFalse(request["allow_enter_signal"])
                self.assertEqual(
                    popen.call_args.kwargs["start_new_session"],
                    starts_new_session,
                )
                if platform_name == "windows":
                    self.assertEqual(
                        popen.call_args.kwargs["creationflags"],
                        0x00000208,
                    )
                else:
                    self.assertNotIn("creationflags", popen.call_args.kwargs)

    def test_background_browser_worker_surfaces_fast_startup_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "web-session.jsonl"
            process = Mock(pid=4321)

            def finish_worker(*args, **kwargs):
                request_path = Path(args[0][3])
                request = json.loads(request_path.read_text(encoding="utf-8"))
                Path(request["completion_path"]).write_text(
                    json.dumps({"ok": False, "error": "Playwright is not installed."}),
                    encoding="utf-8",
                )
                return process

            with patch("literature.web_observer.subprocess.Popen", side_effect=finish_worker):
                result = start_observed_target_background(
                    "https://scholar.google.com/scholar?q=test",
                    output,
                    literature_review_mode=True,
                )

            self.assertFalse(result["ok"])
            self.assertEqual(result["error"], "Playwright is not installed.")

    def test_episode_finalization_does_not_end_review_session(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            state_path = Path(temp_dir) / "review-state.json"
            review = review_fixture()
            episode = start_literature_episode(
                review,
                "search",
                {"query": "interaction history"},
                path=state_path,
            )

            finalized = finalize_literature_episode(
                review,
                episode["id"],
                "browser_closed",
                path=state_path,
            )

            self.assertEqual(finalized["status"], "finalized")
            self.assertEqual(review["session_status"], "active")
            self.assertEqual(active_literature_episodes(review), [])

    def test_search_and_reading_episodes_are_independent(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            state_path = Path(temp_dir) / "review-state.json"
            review = review_fixture()
            search = start_literature_episode(review, "search", path=state_path)
            reading = start_literature_episode(
                review,
                "zotero_reading",
                path=state_path,
            )

            finalize_literature_episode(
                review,
                search["id"],
                "browser_closed",
                path=state_path,
            )

            active = active_literature_episodes(review)
            self.assertEqual([episode["id"] for episode in active], [reading["id"]])
            self.assertEqual(active[0]["kind"], "zotero_reading")

    def test_checkpoint_freezes_evidence_without_finalizing_episode(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            state_path = Path(temp_dir) / "review-state.json"
            review = review_fixture()
            episode = start_literature_episode(
                review,
                "zotero_reading",
                path=state_path,
            )

            checkpoint = create_literature_evidence_checkpoint(
                review,
                "literature_synthesis",
                path=state_path,
            )
            review["papers"][0]["title"] = "Changed after checkpoint"
            payload = json.loads(Path(checkpoint["path"]).read_text(encoding="utf-8"))

            self.assertEqual(
                payload["review"]["papers"][0]["title"],
                "Interaction History",
            )
            self.assertEqual(
                active_literature_episodes(review)[0]["id"],
                episode["id"],
            )
            self.assertIn(checkpoint["id"], episode["checkpoint_ids"])
            self.assertEqual(review["session_status"], "active")

    def test_only_project_boundary_finalizes_and_archives_review(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            state_path = Path(temp_dir) / "review-state.json"
            review = review_fixture()
            start_literature_episode(review, "search", path=state_path)

            archive_path = finalize_literature_review_session(
                review,
                path=state_path,
            )

            archived = json.loads(archive_path.read_text(encoding="utf-8"))
            self.assertEqual(review["session_status"], "finalized")
            self.assertEqual(archived["session_status"], "finalized")
            self.assertEqual(archived["episodes"][0]["status"], "finalized")
            self.assertEqual(
                archive_path,
                Path(temp_dir) / "sessions" / "R-live-test" / "review-state.json",
            )

    def test_completed_browser_worker_finalizes_only_search_episode(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            state_path = root / "review-state.json"
            session_path = root / "search.jsonl"
            completion_path = root / "completion.json"
            session_path.write_text(
                json.dumps({"type": "closed", "url": "https://scholar.google.com"})
                + "\n",
                encoding="utf-8",
            )
            completion_path.write_text(
                json.dumps(
                    {
                        "ok": True,
                        "session_id": "web-test",
                        "session_path": str(session_path),
                    }
                ),
                encoding="utf-8",
            )
            review = review_fixture()
            episode = start_literature_episode(
                review,
                "search",
                {
                    "completion_path": str(completion_path),
                    "session_path": str(session_path),
                    "query_index": 0,
                    "source": "google_scholar",
                },
                path=state_path,
            )
            state = {
                "web_contexts": [],
                "literature_review_contexts": [],
                "events": [],
                "web_tasks": [],
                "decisions": [],
                "active_branch": "main",
            }

            def add_web_context(current_state, _args):
                current_state["web_contexts"].append(
                    {
                        "id": 1,
                        "event_count": 1,
                        "last_url": "https://scholar.google.com",
                        "summary_lines": ["Closed Scholar search"],
                    }
                )

            with (
                patch.object(cli, "LIT_REVIEW_STATE", state_path),
                patch.object(cli, "command_web_context", side_effect=add_web_context),
                patch.object(cli, "append_review_interaction_events"),
                patch.object(
                    cli,
                    "import_literature_search_results",
                    return_value={
                        "candidate_count": 2,
                        "decision_count": 1,
                        "observed": {
                            "created": 1,
                            "updated": 0,
                            "paper_ids": ["P002"],
                        },
                        "mode": "synchronous",
                    },
                ),
                patch.object(
                    cli,
                    "prepare_browser_papers_for_zotero",
                    side_effect=lambda *_args: print("Local PDFs ready; Zotero import deferred"),
                ) as prepare_papers,
            ):
                messages = cli.reconcile_literature_search_episodes(state, review)

            self.assertEqual(episode["status"], "finalized")
            self.assertEqual(episode["finalization_reason"], "browser_closed")
            self.assertEqual(review["session_status"], "active")
            self.assertEqual(review["search_sessions"][0]["episode_id"], episode["id"])
            joined_messages = "\n".join(messages)
            self.assertIn("Search episode finalized", joined_messages)
            self.assertIn("Zotero import deferred", joined_messages)
            self.assertEqual(episode["close_reading_followup_status"], "pending")
            prepare_papers.assert_called_once()

    def test_completed_browser_worker_can_stream_pdf_preparation_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            state_path = root / "review-state.json"
            session_path = root / "search.jsonl"
            completion_path = root / "completion.json"
            session_path.write_text(
                json.dumps({"type": "closed", "url": "https://scholar.google.com"})
                + "\n",
                encoding="utf-8",
            )
            completion_path.write_text(
                json.dumps(
                    {
                        "ok": True,
                        "session_id": "web-stream",
                        "session_path": str(session_path),
                    }
                ),
                encoding="utf-8",
            )
            review = review_fixture()
            start_literature_episode(
                review,
                "search",
                {
                    "completion_path": str(completion_path),
                    "session_path": str(session_path),
                    "query_index": 0,
                    "source": "google_scholar",
                },
                path=state_path,
            )
            state = {
                "web_contexts": [],
                "literature_review_contexts": [],
                "events": [],
                "web_tasks": [],
                "decisions": [],
                "active_branch": "main",
            }

            def add_web_context(current_state, _args):
                current_state["web_contexts"].append(
                    {"id": 1, "event_count": 1, "summary_lines": []}
                )

            with (
                patch.object(cli, "LIT_REVIEW_STATE", state_path),
                patch.object(cli, "command_web_context", side_effect=add_web_context),
                patch.object(cli, "append_review_interaction_events"),
                patch.object(
                    cli,
                    "import_literature_search_results",
                    side_effect=lambda *_args, **_kwargs: (
                        print("Browser queue applied immediately")
                        or {
                            "candidate_count": 1,
                            "decision_count": 1,
                            "observed": {
                                "created": 1,
                                "updated": 0,
                                "paper_ids": ["P002"],
                            },
                            "mode": "synchronous",
                        }
                    ),
                ),
                patch.object(
                    cli,
                    "prepare_browser_papers_for_zotero",
                    side_effect=lambda *_args: print("PDF preparation displayed immediately"),
                ),
                patch("sys.stdout", new_callable=io.StringIO) as output,
            ):
                messages = cli.reconcile_literature_search_episodes(
                    state,
                    review,
                    stream_output=True,
                )

            rendered = output.getvalue()
            self.assertIn("Browser queue applied immediately", rendered)
            self.assertIn("PDF preparation displayed immediately", rendered)
            self.assertNotIn("PDF preparation displayed immediately", "\n".join(messages))

    def test_zotero_reader_events_create_and_finalize_paper_episodes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            state_path = Path(temp_dir) / "review-state.json"
            review = review_fixture()
            parent = start_literature_episode(
                review,
                "zotero_reading",
                path=state_path,
            )
            events = [
                {
                    "type": "reader_opened",
                    "item": {"key": "KEY-A", "title": "Interaction History"},
                },
                {
                    "type": "reader_closed",
                    "item": {"key": "KEY-A", "title": "Interaction History"},
                    "reason": "reader_switched",
                },
                {
                    "type": "reader_opened",
                    "item": {"key": "KEY-B", "title": "Another Paper"},
                },
            ]

            with patch.object(cli, "LIT_REVIEW_STATE", state_path):
                updates = cli.sync_zotero_paper_reading_episodes(
                    review,
                    parent,
                    events,
                )

            paper_episodes = [
                episode
                for episode in review["episodes"]
                if episode.get("kind") == "zotero_paper_reading"
            ]
            self.assertEqual(len(paper_episodes), 2)
            self.assertEqual(paper_episodes[0]["status"], "finalized")
            self.assertEqual(paper_episodes[0]["paper_id"], "P001")
            self.assertEqual(paper_episodes[1]["status"], "active")
            self.assertEqual(len(updates["started"]), 2)
            self.assertEqual(len(updates["finalized"]), 1)

    def test_checkpoint_diff_reports_evidence_state_changes(self) -> None:
        before = {
            "checkpoint": {"id": "LC-before", "active_episode_ids": ["LE-1"]},
            "review": review_fixture(),
        }
        after_review = review_fixture()
        after_review["papers"][0]["status"] = "maybe"
        after_review["papers"][0]["annotations"] = [{"text": "evidence"}]
        after_review["papers"].append(
            {
                "id": "P002",
                "title": "New Paper",
                "review_ids": ["R-live-test"],
            }
        )
        after = {
            "checkpoint": {"id": "LC-after", "active_episode_ids": []},
            "review": after_review,
        }

        diff = cli.literature_checkpoint_diff(before, after)

        self.assertEqual(diff["added_papers"][0]["paper_id"], "P002")
        self.assertEqual(diff["judgment_changes"][0]["to"], "maybe")
        self.assertEqual(diff["annotation_changes"][0]["to"], 1)

    def test_dead_worker_with_partial_events_is_recovered_as_interrupted(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            state_path = root / "review-state.json"
            session_path = root / "partial.jsonl"
            session_path.write_text(
                json.dumps({"type": "opened", "url": "https://scholar.google.com"})
                + "\n",
                encoding="utf-8",
            )
            review = review_fixture()
            episode = start_literature_episode(
                review,
                "search",
                {
                    "session_path": str(session_path),
                    "completion_path": str(root / "missing.json"),
                    "worker_pid": 999999,
                    "query_index": 0,
                },
                path=state_path,
            )
            episode["started_at"] = "2000-01-01T00:00:00"
            state = {
                "web_contexts": [],
                "literature_review_contexts": [],
                "events": [],
                "web_tasks": [],
                "decisions": [],
                "active_branch": "main",
            }

            def add_context(current_state, _args):
                current_state["web_contexts"].append(
                    {"id": 1, "event_count": 1, "summary_lines": []}
                )

            with (
                patch.object(cli, "LIT_REVIEW_STATE", state_path),
                patch.object(cli, "process_id_running", return_value=False),
                patch.object(cli, "command_web_context", side_effect=add_context),
                patch.object(cli, "append_review_interaction_events"),
                patch.object(
                    cli,
                    "import_literature_search_results",
                    return_value={
                        "candidate_count": 1,
                        "decision_count": 0,
                        "observed": {"created": 0, "updated": 0, "paper_ids": []},
                        "mode": "post_session_confirmation",
                    },
                ),
                patch.object(cli, "prepare_browser_papers_for_zotero"),
            ):
                messages = cli.reconcile_literature_search_episodes(state, review)

            self.assertEqual(episode["finalization_reason"], "worker_interrupted")
            self.assertEqual(episode["outcome_status"], "interrupted")
            self.assertIn("recovered", messages[0])

    def test_claude_literature_router_can_select_checkpoint_diff(self) -> None:
        review = review_fixture()
        with patch.object(
            cli,
            "analyze_literature_action_with_claude",
            return_value=(
                {"action": "checkpoint_diff", "confidence": 0.91},
                "Claude test",
            ),
        ):
            action, source = cli.literature_action_for_prompt(
                "what changed across the latest evidence states",
                review,
            )

        self.assertEqual(action["action"], "checkpoint_diff")
        self.assertEqual(source, "hybrid verifier; Claude test")
        self.assertEqual(
            action["auxiliary_verification"]["resolution"],
            "llm_assisted_ambiguous_override",
        )


if __name__ == "__main__":
    unittest.main()
