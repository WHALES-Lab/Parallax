from __future__ import annotations

import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path

from literature.zotero_bridge import (
    PAPER_ITEM_TYPES,
    ZOTERO_IMPORT_REQUESTS,
    build_zotero_live_plugin,
    install_zotero_live_plugin,
    installed_zotero_bridge_path_bindings,
    live_bridge_paths,
    queue_collection_membership_request,
    queue_pdf_import_request,
    summarize_zotero_live_events,
    zotero_automatic_import_bridge_status,
    zotero_collection_membership_bridge_ready,
    zotero_collection_membership_bridge_status,
)


class ZoteroCollectionMembershipTests(unittest.TestCase):
    def setUp(self) -> None:
        self.previous_cwd = Path.cwd()
        self.temp_dir = tempfile.TemporaryDirectory()
        os.chdir(self.temp_dir.name)

    def tearDown(self) -> None:
        os.chdir(self.previous_cwd)
        self.temp_dir.cleanup()

    def test_collection_request_preserves_reused_item_and_paper_ids(self) -> None:
        request = queue_collection_membership_request(
            "zotero-import-20260727-232958",
            [
                {
                    "zotero_item_id": 42,
                    "zotero_key": "ABC123",
                    "paper_id": "P001",
                },
                {
                    "zotero_item_id": 42,
                    "zotero_key": "ABC123",
                    "paper_id": "P001",
                },
            ],
        )

        self.assertIsNotNone(request)
        self.assertEqual(request["item_ids"], [42])
        self.assertEqual(request["item_keys"], ["ABC123"])
        self.assertEqual(request["paper_ids"], ["P001"])
        written = json.loads(ZOTERO_IMPORT_REQUESTS.read_text(encoding="utf-8").strip())
        self.assertEqual(written["type"], "add_items_to_collection")
        self.assertEqual(written["collection_name"], "zotero-import-20260727-232958")
        self.assertFalse(written["create_if_missing"])
        self.assertEqual(written["minimum_collection_items"], 0)
        self.assertEqual(written["settle_seconds"], 0.0)

    def test_pdf_import_request_contains_collection_and_metadata(self) -> None:
        pdf_path = Path("paper.pdf")
        pdf_path.write_bytes(b"%PDF-1.7\n" + b"0" * 128)

        request = queue_pdf_import_request(
            "zotero-import-test",
            {
                "id": "P001",
                "title": "Grounded Systems",
                "authors": ["Ada Author", "Ben Builder"],
                "year": "2026",
                "venue": "CHI",
                "doi": "10.1000/test",
                "local_pdf_path": str(pdf_path),
            },
        )

        self.assertIsNotNone(request)
        self.assertEqual(request["type"], "import_pdf")
        self.assertEqual(request["collection_name"], "zotero-import-test")
        self.assertEqual(request["paper_id"], "P001")
        self.assertEqual(request["authors"], ["Ada Author", "Ben Builder"])
        self.assertEqual(request["doi"], "10.1000/test")
        self.assertTrue(Path(request["path"]).is_file())

    def test_pdf_import_request_rejects_non_pdf_file(self) -> None:
        path = Path("not-a-paper.pdf")
        path.write_text("access denied", encoding="utf-8")

        request = queue_pdf_import_request(
            "zotero-import-test",
            {"id": "P001", "title": "Paper", "local_pdf_path": str(path)},
        )

        self.assertIsNone(request)
        self.assertFalse(ZOTERO_IMPORT_REQUESTS.exists())

    def test_collection_request_can_wait_for_import_to_settle(self) -> None:
        request = queue_collection_membership_request(
            "zotero-import-20260823-002827",
            [{"zotero_item_id": 42, "paper_id": "P001"}],
            minimum_collection_items=4,
            settle_seconds=8,
        )

        self.assertEqual(request["minimum_collection_items"], 4)
        self.assertEqual(request["settle_seconds"], 8.0)

    def test_bibtex_misc_document_items_are_included_as_papers(self) -> None:
        self.assertIn("document", PAPER_ITEM_TYPES)

    def test_all_reused_request_can_create_a_new_collection(self) -> None:
        request = queue_collection_membership_request(
            "reused-review-papers",
            [{"zotero_item_id": 7, "paper_id": "P002"}],
            create_if_missing=True,
        )

        self.assertTrue(request["create_if_missing"])

    def test_bridge_version_check_requires_collection_support(self) -> None:
        profile = Path("profile")
        extension = (
            profile
            / "extensions"
            / "borrowed-surface-zotero-bridge@project-cli"
        )
        extension.mkdir(parents=True)
        manifest = extension / "manifest.json"
        manifest.write_text(
            json.dumps({"version": "0.1.1"}),
            encoding="utf-8",
        )
        registry = profile / "extensions.json"
        registry.write_text(
            json.dumps(
                {
                    "addons": [
                        {
                            "id": "borrowed-surface-zotero-bridge@project-cli",
                            "version": "0.1.1",
                            "active": True,
                            "userDisabled": False,
                            "appDisabled": False,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        self.assertFalse(zotero_collection_membership_bridge_ready(profile))

        manifest.write_text(
            json.dumps({"version": "0.1.2"}),
            encoding="utf-8",
        )
        registry.write_text(
            json.dumps(
                {
                    "addons": [
                        {
                            "id": "borrowed-surface-zotero-bridge@project-cli",
                            "version": "0.1.2",
                            "active": True,
                            "userDisabled": False,
                            "appDisabled": False,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        self.assertTrue(zotero_collection_membership_bridge_ready(profile))

    def test_built_bridge_supports_zotero_8_9_and_10(self) -> None:
        with tempfile.TemporaryDirectory() as output_dir:
            result = build_zotero_live_plugin(Path(output_dir))
            self.assertTrue(result["ok"])
            with zipfile.ZipFile(result["xpi_path"]) as archive:
                manifest = json.loads(archive.read("manifest.json"))
                bootstrap = archive.read("bootstrap.js").decode("utf-8")

        zotero = manifest["applications"]["zotero"]
        self.assertEqual(manifest["version"], "0.1.18")
        self.assertEqual(zotero["strict_min_version"], "8.0")
        self.assertEqual(zotero["strict_max_version"], "10.0.*")
        self.assertEqual(
            zotero["update_url"],
            "https://example.invalid/borrowed-surface-zotero-bridge-updates.json",
        )
        self.assertIn("Zotero.DB.executeTransaction", bootstrap)
        self.assertIn("pendingCollectionRequests", bootstrap)
        self.assertIn("minimum_collection_items", bootstrap)
        self.assertIn("importRequestPolling", bootstrap)
        self.assertIn("loadProcessedImportRequests", bootstrap)
        self.assertIn("ensureCollection", bootstrap)
        self.assertIn("await this.pollImportRequests()", bootstrap)
        self.assertIn("completed = await this.importPDFRequest(request)", bootstrap)
        self.assertIn('await Zotero.Items.loadDataTypes(items, ["collections"])', bootstrap)
        self.assertIn("after the whole request batch has settled", bootstrap)
        self.assertNotIn('typeof view.reload === "function"', bootstrap)
        self.assertIn('typeof itemView.waitForLoad !== "function"', bootstrap)
        self.assertIn('typeof itemView.refreshAndMaintainSelection === "function"', bootstrap)
        self.assertIn("repair_attempts", bootstrap)
        self.assertIn("captureNotifierItems", bootstrap)
        self.assertIn('type: "annotation_saved"', bootstrap)
        self.assertIn("reviewPaperIDByParentItemID", bootstrap)
        self.assertIn("collection_view_error", bootstrap)
        self.assertIn("itemView.collectionTreeRows", bootstrap)
        self.assertIn("itemView.collectionTreeRow", bootstrap)
        self.assertIn("pane.getSelectedCollections", bootstrap)
        self.assertIn("collection_view_ready", bootstrap)
        self.assertIn('creatorType: "author"', bootstrap)
        self.assertIn(
            "await Zotero.DB.executeTransaction(async () => {\n"
            "          await collection.addItems([collectionItem.id]);",
            bootstrap,
        )
        self.assertIn('clearUserPref("extensions.startupScanScopes")', bootstrap)

    def test_automatic_import_requires_current_bridge(self) -> None:
        profile = Path("profile")
        extension = profile / "extensions" / "borrowed-surface-zotero-bridge@project-cli"
        extension.mkdir(parents=True)
        (extension / "manifest.json").write_text(
            json.dumps({"version": "0.1.7"}),
            encoding="utf-8",
        )
        paths = live_bridge_paths()
        (extension / "bootstrap.js").write_text(
            "eventsPath: "
            + json.dumps(paths["events"])
            + ",\nimportRequestsPath: "
            + json.dumps(paths["import_requests"])
            + ",\n",
            encoding="utf-8",
        )
        (profile / "extensions.json").write_text(
            json.dumps(
                {
                    "addons": [
                        {
                            "id": "borrowed-surface-zotero-bridge@project-cli",
                            "version": "0.1.7",
                            "active": True,
                            "userDisabled": False,
                            "appDisabled": False,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )

        old_status = zotero_automatic_import_bridge_status(profile)
        self.assertFalse(old_status["ready"])
        self.assertIn("0.1.18", old_status["reason"])

        registry = json.loads((profile / "extensions.json").read_text(encoding="utf-8"))
        registry["addons"][0]["version"] = "0.1.18"
        (profile / "extensions.json").write_text(json.dumps(registry), encoding="utf-8")
        (extension / "manifest.json").write_text(
            json.dumps({"version": "0.1.18"}),
            encoding="utf-8",
        )
        self.assertTrue(zotero_automatic_import_bridge_status(profile)["ready"])

    def test_current_bridge_bound_to_another_project_is_not_ready(self) -> None:
        profile = Path("profile")
        extension = profile / "extensions" / "borrowed-surface-zotero-bridge@project-cli"
        extension.mkdir(parents=True)
        (extension / "manifest.json").write_text(
            json.dumps({"version": "0.1.18"}),
            encoding="utf-8",
        )
        (extension / "bootstrap.js").write_text(
            'eventsPath: "/old/project/zotero-live-events.jsonl",\n'
            'importRequestsPath: "/old/project/zotero-import-requests.jsonl",\n',
            encoding="utf-8",
        )
        (profile / "extensions.json").write_text(
            json.dumps(
                {
                    "addons": [
                        {
                            "id": "borrowed-surface-zotero-bridge@project-cli",
                            "version": "0.1.18",
                            "active": True,
                            "userDisabled": False,
                            "appDisabled": False,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )

        status = zotero_automatic_import_bridge_status(profile)

        self.assertFalse(status["ready"])
        self.assertFalse(status["path_binding_ready"])
        self.assertIn("different project directory", status["reason"])

    def test_current_unregistered_package_can_activate_on_next_launch(self) -> None:
        profile = Path("profile")
        extensions = profile / "extensions"
        extensions.mkdir(parents=True)
        source = Path("bridge-source")
        source.mkdir()
        (source / "manifest.json").write_text(
            json.dumps({"version": "0.1.18"}),
            encoding="utf-8",
        )
        paths = live_bridge_paths()
        (source / "bootstrap.js").write_text(
            "eventsPath: "
            + json.dumps(paths["events"])
            + ",\nimportRequestsPath: "
            + json.dumps(paths["import_requests"])
            + ",\n",
            encoding="utf-8",
        )
        (extensions / "borrowed-surface-zotero-bridge@project-cli").write_text(
            str(source.resolve()),
            encoding="utf-8",
        )
        (profile / "extensions.json").write_text(
            json.dumps({"addons": []}),
            encoding="utf-8",
        )

        status = zotero_automatic_import_bridge_status(profile)

        self.assertFalse(status["ready"])
        self.assertTrue(status["launch_ready"])
        self.assertEqual(status["installed_versions"], ["0.1.18"])

    def test_installer_creates_zotero_development_proxy(self) -> None:
        profile = Path("profile")
        profile.mkdir()
        (profile / "prefs.js").write_text(
            '\n'.join(
                [
                    'user_pref("extensions.lastAppBuildId", "cached-build");',
                    'user_pref("extensions.lastAppVersion", "9.0.6");',
                    'user_pref("extensions.startupScanScopes", 0);',
                    'user_pref("extensions.zotero.dataDir", "/tmp/Zotero");',
                    "",
                ]
            ),
            encoding="utf-8",
        )
        result = install_zotero_live_plugin(profile)

        self.assertTrue(result["ok"])
        proxy = profile / "extensions" / "borrowed-surface-zotero-bridge@project-cli"
        self.assertTrue(proxy.is_file())
        unpacked = Path(proxy.read_text(encoding="utf-8"))
        self.assertTrue((unpacked / "manifest.json").is_file())
        self.assertTrue((unpacked / "bootstrap.js").is_file())
        bindings = installed_zotero_bridge_path_bindings(profile)
        self.assertEqual(len(bindings), 1)
        self.assertTrue(bindings[0]["current"])
        prefs = (profile / "prefs.js").read_text(encoding="utf-8")
        self.assertNotIn("extensions.lastAppBuildId", prefs)
        self.assertNotIn("extensions.lastAppVersion", prefs)
        self.assertIn('user_pref("extensions.startupScanScopes", 1);', prefs)
        self.assertIn("extensions.zotero.dataDir", prefs)
        self.assertEqual(result["refreshed_profiles"], [str(profile)])

    def test_bridge_package_without_zotero_registration_is_not_ready(self) -> None:
        profile = Path("profile")
        extension = (
            profile
            / "extensions"
            / "borrowed-surface-zotero-bridge@project-cli"
        )
        extension.mkdir(parents=True)
        (extension / "manifest.json").write_text(
            json.dumps({"version": "0.1.2"}),
            encoding="utf-8",
        )
        (profile / "extensions.json").write_text(
            json.dumps({"addons": []}),
            encoding="utf-8",
        )

        status = zotero_collection_membership_bridge_status(profile)

        self.assertFalse(status["ready"])
        self.assertTrue(status["launch_ready"])
        self.assertIn("activate the next time Zotero opens", status["reason"])

    def test_registered_but_disabled_bridge_is_not_ready(self) -> None:
        profile = Path("profile")
        extension = (
            profile
            / "extensions"
            / "borrowed-surface-zotero-bridge@project-cli"
        )
        extension.mkdir(parents=True)
        (extension / "manifest.json").write_text(
            json.dumps({"version": "0.1.2"}),
            encoding="utf-8",
        )
        (profile / "extensions.json").write_text(
            json.dumps(
                {
                    "addons": [
                        {
                            "id": "borrowed-surface-zotero-bridge@project-cli",
                            "version": "0.1.2",
                            "active": False,
                            "userDisabled": True,
                            "appDisabled": False,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )

        self.assertFalse(zotero_collection_membership_bridge_ready(profile))

    def test_live_summary_reports_collection_membership_results(self) -> None:
        summary = summarize_zotero_live_events(
            [
                {"type": "collection_membership_ok"},
                {
                    "type": "collection_membership_error",
                    "request_id": "membership-1",
                    "paper_ids": ["P003", "P004"],
                    "collection_name": "review-batch",
                    "error": "collections not loaded",
                },
            ]
        )

        self.assertEqual(summary["collection_membership_count"], 1)
        self.assertEqual(summary["failed_collection_membership_count"], 1)
        self.assertEqual(
            summary["failed_collection_memberships"],
            [
                {
                    "request_id": "membership-1",
                    "paper_ids": ["P003", "P004"],
                    "collection_name": "review-batch",
                    "error": "collections not loaded",
                }
            ],
        )
        self.assertIn(
            "Zotero collection updates: completed 1, failed 1.",
            summary["summary_lines"],
        )

    def test_live_summary_preserves_failed_pdf_import_identity(self) -> None:
        summary = summarize_zotero_live_events(
            [
                {
                    "type": "import_pdf_error",
                    "request_id": "request-1",
                    "paper_id": "P004",
                    "collection_name": "review-batch",
                    "error": "Not in transaction",
                }
            ]
        )

        self.assertEqual(summary["failed_import_count"], 1)
        self.assertEqual(
            summary["failed_imports"],
            [
                {
                    "request_id": "request-1",
                    "paper_id": "P004",
                    "collection_name": "review-batch",
                    "error": "Not in transaction",
                }
            ],
        )

    def test_live_summary_returns_latest_saved_annotation(self) -> None:
        first = {
            "type": "annotation_saved",
            "annotation": {
                "zotero_annotation_key": "ANN-A",
                "text": "Initial text",
                "comment": "",
            },
        }
        modified = {
            "type": "annotation_saved",
            "annotation": {
                "zotero_annotation_key": "ANN-A",
                "text": "Initial text",
                "comment": "Researcher interpretation",
            },
        }

        summary = summarize_zotero_live_events([first, modified])

        self.assertEqual(len(summary["saved_annotations"]), 1)
        self.assertEqual(
            summary["saved_annotations"][0]["comment"],
            "Researcher interpretation",
        )
if __name__ == "__main__":
    unittest.main()
