import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from core import platform_runtime


class PlatformRuntimeTests(unittest.TestCase):
    def test_platform_names_are_normalized(self) -> None:
        self.assertEqual(platform_runtime.platform_key("Darwin"), "macos")
        self.assertEqual(platform_runtime.platform_key("Windows"), "windows")
        self.assertEqual(platform_runtime.platform_key("Linux"), "linux")

    def test_config_roots_follow_each_platform(self) -> None:
        home = Path("/users/researcher")
        self.assertEqual(
            platform_runtime.user_config_root(platform_name="Darwin", home=home),
            home / "Library" / "Application Support",
        )
        self.assertEqual(
            platform_runtime.user_config_root(
                platform_name="Windows",
                environ={"APPDATA": "C:/Users/researcher/AppData/Roaming"},
                home=home,
            ),
            Path("C:/Users/researcher/AppData/Roaming"),
        )
        self.assertEqual(
            platform_runtime.user_config_root(
                platform_name="Linux",
                environ={"XDG_CONFIG_HOME": "/tmp/config"},
                home=home,
            ),
            Path("/tmp/config"),
        )

    def test_windows_process_detection_reads_tasklist_csv(self) -> None:
        result = Mock(returncode=0, stdout='"zotero.exe","123","Console","1","10,000 K"\n')
        with patch("core.platform_runtime._run_status", return_value=result):
            self.assertTrue(
                platform_runtime.process_running(
                    ("zotero.exe",), platform_name="Windows"
                )
            )

    def test_windows_process_detection_matches_java_command_line(self) -> None:
        tasklist = Mock(
            returncode=0,
            stdout='"java.exe","123","Console","1","10,000 K"\n',
        )
        command_lines = Mock(
            returncode=0,
            stdout=(
                '[{"Name":"java.exe","CommandLine":'
                '"java -Dnetbeans.application.id=org.gephi"}]'
            ),
        )
        with patch(
            "core.platform_runtime._run_status",
            side_effect=[tasklist, command_lines],
        ):
            running = platform_runtime.process_running(
                ("gephi64.exe", "gephi.exe"),
                command_patterns=(r"org\.gephi",),
                platform_name="Windows",
            )

        self.assertTrue(running)

    def test_windows_command_visibility_failure_is_unknown(self) -> None:
        tasklist = Mock(
            returncode=0,
            stdout='"java.exe","123","Console","1","10,000 K"\n',
        )
        with patch(
            "core.platform_runtime._run_status",
            side_effect=[tasklist, None],
        ):
            running = platform_runtime.process_running(
                ("gephi64.exe", "gephi.exe"),
                command_patterns=(r"org\.gephi",),
                platform_name="Windows",
            )

        self.assertIsNone(running)

    def test_unavailable_process_detection_returns_unknown(self) -> None:
        with patch("core.platform_runtime._run_status", return_value=None):
            self.assertIsNone(
                platform_runtime.process_running(("zotero",), platform_name="Linux")
            )

    def test_windows_pid_detection_uses_tasklist_without_os_kill(self) -> None:
        result = Mock(returncode=0, stdout='"python.exe","4242","Console","1","10 K"\n')
        with (
            patch("core.platform_runtime._run_status", return_value=result),
            patch("core.platform_runtime.os.kill") as kill,
        ):
            self.assertTrue(platform_runtime.pid_running(4242, platform_name="Windows"))
        kill.assert_not_called()

    def test_linux_launch_uses_discovered_executable_and_arguments(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "graph.gexf"
            target.write_text("graph", encoding="utf-8")
            with patch("core.platform_runtime.subprocess.Popen") as popen:
                ok, _ = platform_runtime.launch_application(
                    "Gephi",
                    executable="/opt/gephi/bin/gephi",
                    target=target,
                    arguments=("-J-Dbridge=value",),
                    platform_name="Linux",
                )
            self.assertTrue(ok)
            self.assertEqual(
                popen.call_args.args[0],
                ["/opt/gephi/bin/gephi", "-J-Dbridge=value", str(target.resolve())],
            )

    def test_windows_zotero_discovery_and_launch_use_executable_path(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            executable = root / "Programs" / "Zotero" / "zotero.exe"
            executable.parent.mkdir(parents=True)
            executable.touch()
            resolved = platform_runtime.resolve_zotero_application(
                platform_name="Windows",
                environ={"LOCALAPPDATA": str(root)},
                home=root,
            )
            with patch("core.platform_runtime.subprocess.Popen") as popen:
                ok, _ = platform_runtime.launch_application(
                    "Zotero",
                    executable=resolved,
                    platform_name="Windows",
                )

        self.assertEqual(resolved, executable.resolve())
        self.assertTrue(ok)
        self.assertEqual(popen.call_args.args[0], [str(executable.resolve())])
        self.assertFalse(popen.call_args.kwargs["start_new_session"])

    def test_linux_zotero_discovery_supports_flatpak_export(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            executable = (
                root
                / ".local"
                / "share"
                / "flatpak"
                / "exports"
                / "bin"
                / "org.zotero.Zotero"
            )
            executable.parent.mkdir(parents=True)
            executable.touch()
            with patch("core.platform_runtime.shutil.which", return_value=None):
                resolved = platform_runtime.resolve_zotero_application(
                    platform_name="Linux",
                    environ={},
                    home=root,
                )

        self.assertEqual(resolved, executable.resolve())

    def test_linux_zotero_discovery_supports_snap_launcher(self) -> None:
        with patch(
            "core.platform_runtime.shutil.which",
            side_effect=lambda command: (
                "/snap/bin/zotero-snap" if command == "zotero-snap" else None
            ),
        ):
            candidates = platform_runtime.zotero_executable_candidates(
                platform_name="Linux",
                environ={},
                home=Path("/home/researcher"),
            )

        self.assertIn(Path("/snap/bin/zotero-snap"), candidates)

    def test_zotero_process_names_cover_linux_binary(self) -> None:
        self.assertIn("zotero-bin", platform_runtime.ZOTERO_PROCESS_NAMES)

    def test_windows_open_path_uses_cmd_start(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "paper.pdf"
            target.touch()
            with patch("core.platform_runtime.subprocess.Popen") as popen:
                ok, _ = platform_runtime.open_path(
                    target,
                    platform_name="Windows",
                )

        self.assertTrue(ok)
        self.assertEqual(
            popen.call_args.args[0],
            ["cmd", "/c", "start", "", str(target.resolve())],
        )

    def test_linux_open_path_uses_discovered_desktop_opener(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "paper.pdf"
            target.touch()
            with (
                patch("core.platform_runtime.shutil.which", return_value="/usr/bin/xdg-open"),
                patch("core.platform_runtime.subprocess.Popen") as popen,
            ):
                ok, _ = platform_runtime.open_path(
                    target,
                    platform_name="Linux",
                )

        self.assertTrue(ok)
        self.assertEqual(
            popen.call_args.args[0],
            ["/usr/bin/xdg-open", str(target.resolve())],
        )

    def test_windows_file_picker_uses_powershell_dialog(self) -> None:
        result = Mock(returncode=0, stdout="C:\\Users\\researcher\\paper.pdf\r\n")
        with (
            patch("core.platform_runtime.platform_key", return_value="windows"),
            patch("core.platform_runtime._run_status", return_value=result) as run,
        ):
            selected = platform_runtime.choose_file(
                "Choose a PDF",
                (("PDF files", "*.pdf"),),
            )

        self.assertEqual(selected, Path("C:\\Users\\researcher\\paper.pdf"))
        self.assertEqual(run.call_args.args[0][0], "powershell")

    def test_macos_file_picker_keeps_native_applescript_fallback(self) -> None:
        result = Mock(returncode=0, stdout="/tmp/paper.pdf\n")
        with (
            patch("core.platform_runtime.platform_key", return_value="macos"),
            patch("core.platform_runtime._run_status", return_value=result) as run,
        ):
            selected = platform_runtime.choose_file(
                "Choose a PDF", (("PDF files", "*.pdf"),)
            )
        self.assertEqual(selected, Path("/tmp/paper.pdf"))
        self.assertEqual(run.call_args.args[0][0], "osascript")

    def test_linux_file_picker_uses_zenity_when_available(self) -> None:
        result = Mock(returncode=0, stdout="/home/researcher/paper.pdf\n")
        with (
            patch("core.platform_runtime.platform_key", return_value="linux"),
            patch(
                "core.platform_runtime.shutil.which",
                side_effect=lambda command: "/usr/bin/zenity" if command == "zenity" else None,
            ),
            patch("core.platform_runtime._run_status", return_value=result) as run,
        ):
            selected = platform_runtime.choose_file(
                "Choose a PDF",
                (("PDF files", "*.pdf"),),
            )

        self.assertEqual(selected, Path("/home/researcher/paper.pdf"))
        self.assertEqual(run.call_args.args[0][0], "/usr/bin/zenity")


if __name__ == "__main__":
    unittest.main()
