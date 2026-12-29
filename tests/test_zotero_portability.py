import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from literature.zotero_bridge import (
    candidate_zotero_db_paths,
    connect_readonly_database,
    copy_database,
    zotero_profile_roots,
)


class ZoteroPortabilityTests(unittest.TestCase):
    def test_readonly_snapshot_remains_available_during_wal_write(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            database = Path(temporary) / "zotero.sqlite"
            writer = sqlite3.connect(database)
            try:
                writer.execute("PRAGMA journal_mode=WAL")
                writer.execute("CREATE TABLE annotations (annotationID INTEGER, text TEXT)")
                writer.execute("INSERT INTO annotations VALUES (1, 'committed')")
                writer.commit()
                writer.execute("BEGIN IMMEDIATE")
                writer.execute("INSERT INTO annotations VALUES (2, 'in progress')")

                reader = connect_readonly_database(database)
                try:
                    rows = reader.execute(
                        "SELECT annotationID, text FROM annotations ORDER BY annotationID"
                    ).fetchall()
                finally:
                    reader.close()
            finally:
                writer.rollback()
                writer.close()

        self.assertEqual([tuple(row) for row in rows], [(1, "committed")])

    def test_database_snapshot_includes_uncheckpointed_wal_content(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_dir = root / "Zotero Data"
            data_dir.mkdir()
            database = data_dir / "zotero.sqlite"
            writer = sqlite3.connect(database)
            try:
                writer.execute("PRAGMA journal_mode=WAL")
                writer.execute("PRAGMA wal_autocheckpoint=0")
                writer.execute("CREATE TABLE annotations (annotationID INTEGER, text TEXT)")
                writer.commit()
                writer.execute(
                    "INSERT INTO annotations VALUES (?, ?)",
                    (1, "new Zotero 10 highlight"),
                )
                writer.commit()
                self.assertTrue(Path(str(database) + "-wal").exists())

                with patch("literature.zotero_bridge.ZOTERO_BRIDGE_DIR", root / "snapshots"):
                    snapshot = copy_database(database)

                reader = sqlite3.connect(snapshot)
                try:
                    row = reader.execute(
                        "SELECT annotationID, text FROM annotations"
                    ).fetchone()
                    integrity = reader.execute("PRAGMA integrity_check").fetchone()[0]
                finally:
                    reader.close()
            finally:
                writer.close()

        self.assertEqual(row, (1, "new Zotero 10 highlight"))
        self.assertEqual(integrity, "ok")

    def test_profile_roots_match_documented_platform_locations(self) -> None:
        home = Path("/users/researcher")
        self.assertEqual(
            zotero_profile_roots(platform_name="Darwin", environ={}, home=home)[0],
            (home / "Library" / "Application Support" / "Zotero" / "Profiles").resolve(),
        )
        self.assertEqual(
            zotero_profile_roots(
                platform_name="Windows",
                environ={"APPDATA": "C:/Users/researcher/AppData/Roaming"},
                home=home,
            )[0],
            Path("C:/Users/researcher/AppData/Roaming/Zotero/Zotero/Profiles").resolve(),
        )
        self.assertEqual(
            zotero_profile_roots(platform_name="Linux", environ={}, home=home)[0],
            (home / ".zotero" / "zotero").resolve(),
        )

    def test_custom_data_directory_has_priority(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = candidate_zotero_db_paths(
                platform_name="Linux",
                environ={"ZOTERO_DATA_DIR": str(root / "custom-data")},
                home=root / "home",
            )
            expected = (root / "custom-data" / "zotero.sqlite").resolve()
        self.assertEqual(paths[0], expected)

    def test_linux_profile_roots_include_flatpak_and_snap_locations(self) -> None:
        home = Path("/home/researcher")
        roots = zotero_profile_roots(
            platform_name="Linux",
            environ={},
            home=home,
        )

        self.assertIn(
            (home / ".var/app/org.zotero.Zotero/.zotero/zotero").resolve(),
            roots,
        )
        self.assertIn(
            (home / "snap/zotero-snap/common/.zotero/zotero").resolve(),
            roots,
        )

    def test_profile_custom_data_directory_is_discovered_on_each_platform(self) -> None:
        platform_profiles = {
            "Darwin": lambda home: home
            / "Library"
            / "Application Support"
            / "Zotero"
            / "Profiles",
            "Windows": lambda home: home
            / "AppData"
            / "Roaming"
            / "Zotero"
            / "Zotero"
            / "Profiles",
            "Linux": lambda home: home / ".zotero" / "zotero",
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for platform_name, profile_root in platform_profiles.items():
                with self.subTest(platform=platform_name):
                    home = root / platform_name / "home"
                    profile = profile_root(home) / "study.default"
                    profile.mkdir(parents=True)
                    custom = root / platform_name / "custom Zotero data"
                    custom.mkdir(parents=True)
                    (custom / "zotero.sqlite").touch()
                    encoded = json.dumps(str(custom.resolve()))
                    (profile / "prefs.js").write_text(
                        f'user_pref("extensions.zotero.dataDir", {encoded});\n',
                        encoding="utf-8",
                    )
                    environment = (
                        {"APPDATA": str(home / "AppData" / "Roaming")}
                        if platform_name == "Windows"
                        else {}
                    )

                    paths = candidate_zotero_db_paths(
                        platform_name=platform_name,
                        environ=environment,
                        home=home,
                    )

                    self.assertEqual(paths[0], (custom / "zotero.sqlite").resolve())


if __name__ == "__main__":
    unittest.main()
