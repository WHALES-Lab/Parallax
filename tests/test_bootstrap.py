import ast
import io
import os
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from contextlib import redirect_stdout
from unittest.mock import MagicMock, patch

from scripts.bootstrap import (
    GEPHI_DOWNLOAD_URL,
    GEPHI_BRIDGE_VERSION,
    SUPPORTED_GEPHI_VERSION,
    JDK_17_DOWNLOAD_URL,
    ZOTERO_DOWNLOAD_URL,
    BootstrapInstaller,
    bootstrap_retry_command,
    chrome_install_fix,
    concise_failure_detail,
    dotenv_copy_command,
    file_digest,
    gephi_bridge_source_digest,
    gephi_bridge_source_marker,
    gephi_bridge_paths,
    gephi_bridge_version,
    jdk_install_fix,
    java_major_version,
    python_module_command,
    read_dotenv,
    ready_run_command,
    requirements_marker_path,
    usable_setting,
    venv_python,
)
from scripts.run_test_suite import setup_tests_for_case, test_modules_for_case


class BootstrapTests(unittest.TestCase):
    def test_setup_documentation_tracks_supported_python_and_bridge_versions(self) -> None:
        readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(
            encoding="utf-8"
        )

        self.assertNotIn("py -3.11", readme)
        self.assertIn(f"bridge v{GEPHI_BRIDGE_VERSION}", readme)

    def test_install_and_verify_pipeline_succeeds_on_all_supported_platforms(self) -> None:
        for platform_name in ("macos", "windows", "linux"):
            with self.subTest(platform=platform_name), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                python = venv_python(root, platform_name)
                (root / "requirements.txt").write_text(
                    "playwright>=1.48,<2\n",
                    encoding="utf-8",
                )
                (root / ".env").write_text(
                    "ANTHROPIC_API_KEY=test-key\n",
                    encoding="utf-8",
                )
                for dataset in (
                    root
                    / "datasets"
                    / "gephi"
                    / "university_patent"
                    / "harvard"
                    / "harvard-science-technology-overview.gexf",
                    root
                    / "datasets"
                    / "gephi"
                    / "university_patent"
                    / "stanford"
                    / "stanford-science-technology-overview.gexf",
                ):
                    dataset.parent.mkdir(parents=True, exist_ok=True)
                    dataset.write_text("<gexf/>", encoding="utf-8")
                profile = root / "zotero-profile"
                profile.mkdir()
                gephi_userdir = root / "gephi-userdir"
                commands: list[list[str]] = []
                installer = BootstrapInstaller(
                    root=root,
                    case="all",
                    skip_tests=True,
                    platform_name=platform_name,
                )

                def successful_command(name, command, *, detail, how_to_fix=""):
                    commands.append([str(part) for part in command])
                    installer.record(name, "ok", detail)
                    return True

                def captured(command):
                    return (0, "javac 17.0.12") if str(command[0]) == "javac" else (0, "")

                output = io.StringIO()
                with (
                    patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-key"}, clear=False),
                    patch.object(installer, "run_command", side_effect=successful_command),
                    patch.object(installer, "capture_command", side_effect=captured),
                    patch("core.platform_runtime.resolve_zotero_application", return_value=root / "Zotero"),
                    patch("core.platform_runtime.process_running", return_value=False),
                    patch("literature.zotero_bridge.candidate_zotero_profile_dirs", return_value=[profile]),
                    patch(
                        "literature.zotero_bridge.install_zotero_live_plugin",
                        return_value={"ok": True, "installed": [str(profile)]},
                    ),
                    patch("network.gephi_paths.resolve_gephi_app", return_value=root / "Gephi"),
                    patch(
                        "scripts.bootstrap.gephi_api_compatibility",
                        return_value={"ok": True, "version": SUPPORTED_GEPHI_VERSION},
                    ),
                    patch("network.gephi_paths.resolve_gephi_userdir", return_value=gephi_userdir),
                    patch("scripts.bootstrap.shutil.which", return_value="available"),
                    redirect_stdout(output),
                ):
                    exit_code = installer.run()

                self.assertEqual(exit_code, 0)
                self.assertFalse(
                    any(result.status in {"failed", "action_required"} for result in installer.results)
                )
                self.assertIn("Ready to run:", output.getvalue())
                self.assertIn(installer.python.as_posix(), output.getvalue())
                flattened = [" ".join(command) for command in commands]
                self.assertTrue(any("pip install --upgrade pip" in command for command in flattened))
                self.assertFalse(any("playwright install chromium" in command for command in flattened))
                self.assertTrue(any("gephi_bridge_plugin" in command for command in flattened))

    def test_virtual_environment_python_is_platform_specific(self) -> None:
        root = Path("/project")
        self.assertEqual(venv_python(root, "linux"), root / ".venv" / "bin" / "python")
        self.assertEqual(
            venv_python(root, "windows"),
            root / ".venv" / "Scripts" / "python.exe",
        )

    def test_dotenv_parser_and_placeholder_detection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / ".env"
            path.write_text(
                '# comment\nANTHROPIC_API_KEY="real-key"\nEMPTY=\n',
                encoding="utf-8",
            )
            values = read_dotenv(path)

        self.assertEqual(values["ANTHROPIC_API_KEY"], "real-key")
        self.assertTrue(usable_setting(values["ANTHROPIC_API_KEY"]))
        self.assertFalse(usable_setting("your-anthropic-api-key"))
        self.assertFalse(usable_setting(""))

    def test_java_version_parser_accepts_java_and_javac_output(self) -> None:
        self.assertEqual(java_major_version("javac 17.0.12"), 17)
        self.assertEqual(java_major_version('openjdk version "21.0.2"'), 21)
        self.assertIsNone(java_major_version("unknown"))

    def test_failure_detail_skips_playwright_cleanup_noise(self) -> None:
        output = "\n".join(
            [
                "BrowserType.launch: Target page has been closed",
                "[pid=42][err] FATAL: missing shared library libgbm.so",
                "[pid=42] finished temporary directories cleanup",
                "[pid=42] <gracefully close end>",
            ]
        )

        self.assertEqual(
            concise_failure_detail(output),
            "[pid=42][err] FATAL: missing shared library libgbm.so",
        )

    def test_gephi_bridge_paths_are_both_required(self) -> None:
        userdir = Path("/profiles/gephi/0.11")
        jar_path, xml_path = gephi_bridge_paths(userdir)
        resolved_userdir = userdir.resolve()
        self.assertEqual(jar_path.parent, resolved_userdir / "modules")
        self.assertEqual(xml_path.parent, resolved_userdir / "config" / "Modules")

    def test_gephi_bridge_version_reads_module_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            jar_path = Path(temporary) / "bridge.jar"
            with zipfile.ZipFile(jar_path, "w") as archive:
                archive.writestr(
                    "META-INF/MANIFEST.MF",
                    "Manifest-Version: 1.0\n"
                    f"OpenIDE-Module-Specification-Version: {GEPHI_BRIDGE_VERSION}\n",
                )

            version = gephi_bridge_version(jar_path)

        self.assertEqual(version, GEPHI_BRIDGE_VERSION)

    def test_desktop_application_downloads_use_version_compatible_official_pages(self) -> None:
        self.assertEqual(
            GEPHI_DOWNLOAD_URL,
            "https://github.com/gephi/gephi/releases/tag/v0.11.2",
        )
        self.assertEqual(ZOTERO_DOWNLOAD_URL, "https://www.zotero.org/downloads")

    def test_gephi_setup_rejects_unsupported_api_before_jdk_check(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            application = root / "Gephi.app"
            installer = BootstrapInstaller(root=root, case="gephi")
            with (
                patch("network.gephi_paths.resolve_gephi_app", return_value=application),
                patch(
                    "scripts.bootstrap.gephi_api_compatibility",
                    return_value={
                        "ok": False,
                        "status": "unsupported_version",
                        "version": "0.10.1",
                        "reason": (
                            "Gephi 0.11.2 is required; the selected installation "
                            "provides visualization API 0.10.1."
                        ),
                    },
                ),
                patch.object(installer, "capture_command") as capture_command,
            ):
                installer.setup_gephi_bridge()

        capture_command.assert_not_called()
        result = installer.results[-1]
        self.assertEqual(result.name, "Gephi application")
        self.assertEqual(result.status, "action_required")
        self.assertIn("0.10.1", result.detail)
        self.assertIn(GEPHI_DOWNLOAD_URL, result.how_to_fix)
        self.assertNotIn("temurin", result.how_to_fix.casefold())

    def test_gephi_bridge_build_failure_does_not_recommend_reinstalling_jdk(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            application = root / "Gephi.app"
            userdir = root / "gephi-profile"
            installer = BootstrapInstaller(root=root, case="gephi")
            with (
                patch("network.gephi_paths.resolve_gephi_app", return_value=application),
                patch(
                    "scripts.bootstrap.gephi_api_compatibility",
                    return_value={"ok": True, "version": SUPPORTED_GEPHI_VERSION},
                ),
                patch("network.gephi_paths.resolve_gephi_userdir", return_value=userdir),
                patch("scripts.bootstrap.shutil.which", return_value="available"),
                patch.object(
                    installer,
                    "capture_command",
                    return_value=(0, "javac 17.0.12"),
                ),
                patch("core.platform_runtime.process_running", return_value=False),
                patch.object(installer, "run_command", return_value=False) as run_command,
            ):
                installer.setup_gephi_bridge()

        repair = run_command.call_args.kwargs["how_to_fix"]
        self.assertIn("JDK compatibility check passed", repair)
        self.assertIn(f"Gephi {SUPPORTED_GEPHI_VERSION}", repair)
        self.assertNotIn("temurin", repair.casefold())
        self.assertNotIn("openjdk", repair.casefold())

    def test_jdk_fix_uses_available_platform_package_manager(self) -> None:
        with patch(
            "scripts.bootstrap.shutil.which",
            side_effect=lambda name: "/opt/homebrew/bin/brew" if name == "brew" else None,
        ):
            self.assertIn("brew install --cask temurin@17", jdk_install_fix("darwin"))
        with patch(
            "scripts.bootstrap.shutil.which",
            side_effect=lambda name: "C:/winget.exe" if name == "winget" else None,
        ):
            self.assertIn(
                "winget install --id EclipseAdoptium.Temurin.17.JDK --exact",
                jdk_install_fix("windows"),
            )
        with patch(
            "scripts.bootstrap.shutil.which",
            side_effect=lambda name: "/usr/bin/apt-get" if name == "apt-get" else None,
        ):
            self.assertIn("openjdk-17-jdk", jdk_install_fix("linux"))

    def test_jdk_fix_falls_back_to_official_download(self) -> None:
        with patch("scripts.bootstrap.shutil.which", return_value=None):
            self.assertIn(JDK_17_DOWNLOAD_URL, jdk_install_fix("darwin"))

    def test_retry_command_is_platform_specific(self) -> None:
        root = Path("/project")
        self.assertEqual(
            bootstrap_retry_command(root, "all", "linux"),
            'python3 "/project/scripts/bootstrap.py" --case all',
        )
        self.assertEqual(
            bootstrap_retry_command(root, "gephi", "windows"),
            'py -3 "/project/scripts/bootstrap.py" --case gephi',
        )

    def test_python_commands_are_valid_for_powershell_and_posix(self) -> None:
        root = Path("/project")
        python = root / ".venv" / "Scripts" / "python.exe"
        self.assertEqual(
            python_module_command(
                python,
                "playwright",
                "install chromium",
                "windows",
            ),
            '& "/project/.venv/Scripts/python.exe" -m playwright install chromium',
        )
        self.assertEqual(
            ready_run_command(root, python, "windows"),
            '& "/project/.venv/Scripts/python.exe" "/project/cli.py"',
        )
        self.assertEqual(
            ready_run_command(root, root / ".venv" / "bin" / "python", "linux"),
            '"/project/.venv/bin/python" "/project/cli.py"',
        )

    def test_environment_copy_command_is_platform_specific(self) -> None:
        self.assertEqual(dotenv_copy_command("windows"), "Copy-Item .env.example .env")
        self.assertEqual(dotenv_copy_command("linux"), "cp .env.example .env")

    def test_windows_verify_only_missing_env_reports_powershell_fix(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            installer = BootstrapInstaller(
                root=Path(temporary),
                case="literature",
                verify_only=True,
                platform_name="windows",
            )
            installer.setup_environment()

        result = installer.results[-1]
        self.assertEqual(result.status, "action_required")
        self.assertIn("Copy-Item .env.example .env", result.how_to_fix)
        self.assertNotIn("cp .env.example .env", result.how_to_fix)

    def test_verify_accepts_current_zotero_bridge_that_activates_on_launch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            profile = root / "profile"
            profile.mkdir()
            installer = BootstrapInstaller(
                root=root,
                case="literature",
                verify_only=True,
                platform_name="windows",
            )
            with (
                patch("core.platform_runtime.resolve_zotero_application", return_value=root / "Zotero.exe"),
                patch("core.platform_runtime.process_running", return_value=False),
                patch("literature.zotero_bridge.candidate_zotero_profile_dirs", return_value=[profile]),
                patch("literature.zotero_bridge.installed_zotero_live_plugin_paths", return_value=[str(profile)]),
                patch(
                    "literature.zotero_bridge.zotero_automatic_import_bridge_status",
                    return_value={
                        "ready": False,
                        "launch_ready": True,
                        "reason": "activates on next launch",
                    },
                ),
            ):
                installer.setup_zotero_bridge()

        self.assertEqual(installer.results[-1].status, "ok")
        self.assertIn("next Zotero launch", installer.results[-1].detail)

    def test_missing_zotero_reports_supported_versions_8_9_and_10(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            installer = BootstrapInstaller(
                root=Path(temporary),
                case="literature",
                verify_only=True,
                platform_name="linux",
            )
            with (
                patch("core.platform_runtime.resolve_zotero_application", return_value=None),
                patch("literature.zotero_bridge.candidate_zotero_profile_dirs", return_value=[]),
            ):
                installer.setup_zotero_bridge()

        application_result = next(
            result for result in installer.results if result.name == "Zotero application"
        )
        self.assertEqual(application_result.status, "action_required")
        self.assertIn("Zotero 8, 9, or 10", application_result.detail)
        self.assertIn("Zotero 8, 9, or 10", application_result.how_to_fix)

    def test_case_flags_keep_workflows_independent(self) -> None:
        literature = BootstrapInstaller(root=Path.cwd(), case="literature")
        gephi = BootstrapInstaller(root=Path.cwd(), case="gephi")
        self.assertTrue(literature.wants_literature)
        self.assertFalse(literature.wants_gephi)
        self.assertFalse(gephi.wants_literature)
        self.assertTrue(gephi.wants_gephi)

    def test_case_specific_test_modules_exclude_the_other_workflow(self) -> None:
        literature = test_modules_for_case("literature")
        gephi = test_modules_for_case("gephi")

        self.assertIn("test_literature_grounding", literature)
        self.assertIn("test_zotero_portability", literature)
        self.assertNotIn("test_gephi_grounding", literature)
        self.assertIn("test_gephi_grounding", gephi)
        self.assertIn("test_university_patent_dataset", gephi)
        self.assertNotIn("test_literature_grounding", gephi)
        self.assertIn("test_cli_input_box", literature)
        self.assertIn("test_cli_input_box", gephi)
        self.assertIn("test_common_ground", literature)
        self.assertIn("test_common_ground", gephi)

    def test_setup_profile_is_small_and_case_specific(self) -> None:
        literature = setup_tests_for_case("literature")
        gephi = setup_tests_for_case("gephi")
        combined = setup_tests_for_case("all")

        self.assertLessEqual(len(literature), 48)
        self.assertLessEqual(len(gephi), 40)
        self.assertIn(
            "test_bootstrap.BootstrapTests.test_dotenv_parser_and_placeholder_detection",
            literature,
        )
        self.assertIn(
            "test_bootstrap.BootstrapTests.test_virtual_environment_python_is_platform_specific",
            gephi,
        )
        self.assertIn(
            "test_bootstrap.BootstrapTests.test_current_zotero_bridge_skips_reinstallation",
            literature,
        )
        self.assertIn(
            "test_local_llm.ClaudeClientTests.test_annotation_color_semantics_accepts_natural_language",
            literature,
        )
        self.assertIn(
            "test_literature_grounding.GroundingSelectionTests.test_natural_language_variants_identify_existing_synthesis_revision",
            literature,
        )
        self.assertIn(
            "test_bootstrap.BootstrapTests.test_java_version_parser_accepts_java_and_javac_output",
            gephi,
        )
        self.assertIn(
            "test_bootstrap.BootstrapTests.test_current_gephi_bridge_and_source_skip_rebuild",
            gephi,
        )
        self.assertIn(
            "test_gephi_grounding.GephiLiveLifecycleTests.test_native_cluster_selection_supersedes_clicked_focus",
            gephi,
        )
        self.assertIn(
            "test_browser_literature_queue.BrowserLiteratureQueueTests.test_import_button_is_a_reversible_queue_toggle",
            literature,
        )
        self.assertNotIn(
            "test_browser_literature_queue.BrowserLiteratureQueueTests.test_import_button_is_a_reversible_queue_toggle",
            gephi,
        )
        self.assertIn(
            "test_gephi_grounding.GephiLiveLifecycleTests.test_active_gephi_dispatches_every_action_family_to_its_executor",
            gephi,
        )
        self.assertNotIn(
            "test_gephi_grounding.GephiLiveLifecycleTests.test_active_gephi_dispatches_every_action_family_to_its_executor",
            literature,
        )
        self.assertEqual(
            combined,
            setup_tests_for_case("literature")
            + tuple(test for test in gephi if test not in setup_tests_for_case("literature")),
        )
        self.assertFalse(
            any("writes_only_selected_scope" in test for test in combined)
        )
        self.assertFalse(any("write_academic_synthesis" in test for test in combined))

    def test_cached_dependencies_skip_reinstallation_after_import_check(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            requirements = root / "requirements.txt"
            requirements.write_text("playwright>=1.48,<2\n", encoding="utf-8")
            installer = BootstrapInstaller(root=root, case="literature")
            installer.python.parent.mkdir(parents=True)
            installer.python.touch()
            requirements_marker_path(installer.python).write_text(
                file_digest(requirements) + "\n",
                encoding="utf-8",
            )
            with (
                patch.object(installer, "capture_command", return_value=(0, "")),
                patch.object(installer, "run_command") as run_command,
            ):
                ready = installer.setup_python()

        self.assertTrue(ready)
        run_command.assert_not_called()
        self.assertEqual(installer.results[-1].status, "skipped")
        self.assertIn("requirements unchanged", installer.results[-1].detail)

    def test_changed_requirements_reinstall_without_upgrading_pip(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            requirements = root / "requirements.txt"
            requirements.write_text("playwright>=1.49,<2\n", encoding="utf-8")
            installer = BootstrapInstaller(root=root, case="literature")
            installer.python.parent.mkdir(parents=True)
            installer.python.touch()
            requirements_marker_path(installer.python).write_text(
                "stale\n",
                encoding="utf-8",
            )

            commands: list[list[str]] = []

            def successful_command(name, command, *, detail, how_to_fix=""):
                commands.append([str(part) for part in command])
                installer.record(name, "ok", detail)
                return True

            with patch.object(
                installer,
                "run_command",
                side_effect=successful_command,
            ):
                ready = installer.setup_python()
            recorded_digest = requirements_marker_path(installer.python).read_text(
                encoding="utf-8"
            ).strip()
            expected_digest = file_digest(requirements)

        self.assertTrue(ready)
        flattened = [" ".join(command) for command in commands]
        self.assertTrue(any("pip install -r" in command for command in flattened))
        self.assertFalse(any("--upgrade pip" in command for command in flattened))
        self.assertEqual(recorded_digest, expected_digest)

    def test_current_zotero_bridge_skips_reinstallation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            profile = root / "profile"
            profile.mkdir()
            installer = BootstrapInstaller(root=root, case="literature")
            with (
                patch("core.platform_runtime.resolve_zotero_application", return_value=root / "Zotero"),
                patch("literature.zotero_bridge.candidate_zotero_profile_dirs", return_value=[profile]),
                patch("literature.zotero_bridge.installed_zotero_live_plugin_paths", return_value=[str(profile)]),
                patch(
                    "literature.zotero_bridge.zotero_automatic_import_bridge_status",
                    return_value={"ready": True, "launch_ready": False},
                ),
                patch("literature.zotero_bridge.install_zotero_live_plugin") as install_bridge,
            ):
                installer.setup_zotero_bridge()

        install_bridge.assert_not_called()
        self.assertEqual(installer.results[-1].status, "skipped")
        self.assertIn("already active", installer.results[-1].detail)

    def test_zotero_bridge_bound_to_old_project_is_reinstalled(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            profile = root / "profile"
            profile.mkdir()
            installer = BootstrapInstaller(root=root, case="literature")
            with (
                patch(
                    "core.platform_runtime.resolve_zotero_application",
                    return_value=root / "Zotero",
                ),
                patch("core.platform_runtime.process_running", return_value=False),
                patch(
                    "literature.zotero_bridge.candidate_zotero_profile_dirs",
                    return_value=[profile],
                ),
                patch(
                    "literature.zotero_bridge.installed_zotero_live_plugin_paths",
                    return_value=[str(profile)],
                ),
                patch(
                    "literature.zotero_bridge.zotero_automatic_import_bridge_status",
                    return_value={
                        "ready": False,
                        "launch_ready": False,
                        "path_binding_ready": False,
                        "reason": "bound to a different project directory",
                    },
                ),
                patch(
                    "literature.zotero_bridge.install_zotero_live_plugin",
                    return_value={"ok": True, "installed": [str(profile)]},
                ) as install_bridge,
            ):
                installer.setup_zotero_bridge()

        install_bridge.assert_called_once()
        self.assertEqual(installer.results[-1].status, "ok")
        self.assertIn("activates on the next Zotero launch", installer.results[-1].detail)

    def test_gephi_bridge_source_digest_changes_with_plugin_source(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "network" / "gephi_bridge_plugin" / "src" / "Bridge.java"
            source.parent.mkdir(parents=True)
            source.write_text("class Bridge {}\n", encoding="utf-8")
            first = gephi_bridge_source_digest(root)
            source.write_text("class Bridge { int version = 2; }\n", encoding="utf-8")
            second = gephi_bridge_source_digest(root)

        self.assertNotEqual(first, second)

    def test_current_gephi_bridge_and_source_skip_rebuild(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            userdir = root / "gephi-userdir"
            marker = gephi_bridge_source_marker(userdir)
            marker.parent.mkdir(parents=True)
            marker.write_text("current-source\n", encoding="utf-8")
            installer = BootstrapInstaller(root=root, case="gephi")
            with (
                patch("network.gephi_paths.resolve_gephi_app", return_value=root / "Gephi"),
                patch(
                    "scripts.bootstrap.gephi_api_compatibility",
                    return_value={"ok": True, "version": SUPPORTED_GEPHI_VERSION},
                ),
                patch("network.gephi_paths.resolve_gephi_userdir", return_value=userdir),
                patch("scripts.bootstrap.shutil.which", return_value="available"),
                patch.object(installer, "capture_command", return_value=(0, "javac 17.0.12")),
                patch(
                    "scripts.bootstrap.gephi_bridge_installation_status",
                    return_value={"ok": True},
                ),
                patch(
                    "scripts.bootstrap.gephi_bridge_source_digest",
                    return_value="current-source",
                ),
                patch.object(installer, "run_command") as run_command,
            ):
                installer.setup_gephi_bridge()

        run_command.assert_not_called()
        self.assertEqual(installer.results[-1].status, "skipped")
        self.assertIn("source fingerprint", installer.results[-1].detail)

    def test_playwright_verification_launches_persistent_observed_browser(self) -> None:
        installer = BootstrapInstaller(
            root=Path.cwd(),
            case="literature",
            verify_only=True,
            platform_name="windows",
        )
        with patch.object(
            installer,
            "capture_command",
            return_value=(0, ""),
        ) as capture:
            installer.setup_playwright()

        script = str(capture.call_args.args[0][-1])
        self.assertIn("launch_observed_browser_context", script)
        self.assertIn("headless=True", script)
        self.assertEqual(installer.results[-1].status, "ok")

    def test_literature_setup_requires_normal_chrome_without_testing_browser_fallback(self) -> None:
        installer = BootstrapInstaller(
            root=Path.cwd(),
            case="literature",
            verify_only=True,
            platform_name="windows",
        )
        with (
            patch.object(
                installer,
                "capture_command",
                return_value=(1, "Chrome executable does not exist"),
            ),
            patch(
                "scripts.bootstrap.shutil.which",
                side_effect=lambda command: "winget" if command == "winget" else None,
            ),
        ):
            installer.setup_playwright()

        result = installer.results[-1]
        self.assertEqual(result.status, "action_required")
        self.assertIn("winget install --id Google.Chrome --exact", result.how_to_fix)
        self.assertNotIn("playwright install chromium", result.how_to_fix)

    def test_chrome_fix_falls_back_when_platform_package_manager_is_missing(self) -> None:
        with patch("scripts.bootstrap.shutil.which", return_value=None):
            macos = chrome_install_fix("macos")
            windows = chrome_install_fix("windows")

        self.assertIn("https://www.google.com/chrome/", macos)
        self.assertNotIn("brew install", macos)
        self.assertIn("https://www.google.com/chrome/", windows)
        self.assertNotIn("winget install", windows)

    def test_chrome_fix_uses_available_platform_package_manager(self) -> None:
        with patch(
            "scripts.bootstrap.shutil.which",
            side_effect=lambda command: command,
        ):
            self.assertIn("brew install --cask google-chrome", chrome_install_fix("macos"))
            self.assertIn(
                "winget install --id Google.Chrome --exact",
                chrome_install_fix("windows"),
            )

    def test_linux_chrome_launch_failure_reports_normal_chrome_fix(self) -> None:
        installer = BootstrapInstaller(
            root=Path.cwd(),
            case="literature",
            verify_only=True,
            platform_name="linux",
        )
        with patch.object(
            installer,
            "capture_command",
            return_value=(1, "missing shared library"),
        ):
            installer.setup_playwright()

        result = installer.results[-1]
        self.assertEqual(result.status, "action_required")
        self.assertIn("https://www.google.com/chrome/", result.how_to_fix)
        self.assertNotIn("install chromium", result.how_to_fix)

    def test_gephi_bridge_install_waits_for_gephi_to_close(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            installer = BootstrapInstaller(
                root=root,
                case="gephi",
                platform_name="windows",
            )
            with (
                patch("network.gephi_paths.resolve_gephi_app", return_value=root / "Gephi"),
                patch(
                    "scripts.bootstrap.gephi_api_compatibility",
                    return_value={"ok": True, "version": SUPPORTED_GEPHI_VERSION},
                ),
                patch("network.gephi_paths.resolve_gephi_userdir", return_value=root / "profile"),
                patch("scripts.bootstrap.shutil.which", return_value="available"),
                patch.object(
                    installer,
                    "capture_command",
                    return_value=(0, "javac 17.0.12"),
                ),
                patch("core.platform_runtime.process_running", return_value=True),
            ):
                installer.setup_gephi_bridge()

        result = installer.results[-1]
        self.assertEqual(result.status, "action_required")
        self.assertIn("close Gephi", result.detail)

    def test_gephi_bridge_verify_rejects_stale_module_version(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            jar_path = root / "bridge.jar"
            config_path = root / "bridge.xml"
            jar_path.touch()
            config_path.touch()
            installer = BootstrapInstaller(
                root=root,
                case="gephi",
                verify_only=True,
                platform_name="windows",
            )
            with (
                patch("network.gephi_paths.resolve_gephi_app", return_value=root / "Gephi"),
                patch(
                    "scripts.bootstrap.gephi_api_compatibility",
                    return_value={"ok": True, "version": SUPPORTED_GEPHI_VERSION},
                ),
                patch("network.gephi_paths.resolve_gephi_userdir", return_value=root / "profile"),
                patch("scripts.bootstrap.shutil.which", return_value="available"),
                patch.object(
                    installer,
                    "capture_command",
                    return_value=(0, "javac 17.0.12"),
                ),
                patch(
                    "scripts.bootstrap.gephi_bridge_paths",
                    return_value=(jar_path, config_path),
                ),
                patch(
                    "scripts.bootstrap.gephi_bridge_installation_status",
                    return_value={
                        "ok": False,
                        "status": "stale",
                        "reason": (
                            "installed bridge 0.28; version "
                            f"{GEPHI_BRIDGE_VERSION} is required"
                        ),
                    },
                ),
            ):
                installer.setup_gephi_bridge()

        result = installer.results[-1]
        self.assertEqual(result.status, "action_required")
        self.assertIn("installed bridge 0.28", result.detail)
        self.assertIn(GEPHI_BRIDGE_VERSION, result.detail)

    def test_repository_tests_run_without_interactive_input(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            python = root / ".venv" / "bin" / "python"
            python.parent.mkdir(parents=True)
            python.touch()
            installer = BootstrapInstaller(root=root, platform_name="linux")

            process = MagicMock()
            process.stdout = iter(
                [
                    "TEST_TOTAL 548\n",
                    "TEST_PROGRESS 1 548\n",
                    "TEST_PROGRESS 548 548\n",
                    'TEST_RESULT {"status":"ok","count":548,"seconds":1.25}\n',
                ]
            )
            process.wait.return_value = 0
            with patch("scripts.bootstrap.subprocess.Popen", return_value=process) as popen:
                installer.run_tests()

        arguments = popen.call_args.kwargs
        self.assertIs(arguments["stdin"], subprocess.DEVNULL)
        self.assertIs(arguments["stdout"], subprocess.PIPE)
        self.assertEqual(arguments["env"]["CI"], "1")
        self.assertEqual(installer.results[-1].status, "ok")
        self.assertIn("548 all setup tests passed", installer.results[-1].detail)
        command = [str(part) for part in popen.call_args.args[0]]
        self.assertEqual(
            command[-4:],
            ["--case", "all", "--profile", "setup"],
        )

    def test_failed_test_suite_gives_update_and_retry_commands(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            python = root / ".venv" / "bin" / "python"
            python.parent.mkdir(parents=True)
            python.touch()
            installer = BootstrapInstaller(root=root, case="all", platform_name="linux")
            process = MagicMock()
            process.stdout = iter(
                [
                    "TEST_TOTAL 1\n",
                    "TEST_PROGRESS 1 1\n",
                    'TEST_RESULT {"status":"failed","count":1,"seconds":0.1,'
                    '"details":"AssertionError: 4 != 7"}\n',
                ]
            )
            process.wait.return_value = 1

            with patch("scripts.bootstrap.subprocess.Popen", return_value=process):
                installer.run_tests()

        fix = installer.results[-1].how_to_fix
        self.assertIn("git pull --ff-only", fix)
        self.assertIn("bootstrap.py", fix)
        self.assertNotIn("maintainer", fix.casefold())

    def test_every_literal_failure_or_manual_action_has_recovery_guidance(self) -> None:
        source_path = Path(__file__).resolve().parents[1] / "scripts" / "bootstrap.py"
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        missing: list[int] = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if not isinstance(node.func, ast.Attribute) or node.func.attr != "record":
                continue
            if len(node.args) < 2 or not isinstance(node.args[1], ast.Constant):
                continue
            if node.args[1].value not in {"failed", "action_required"}:
                continue
            if not any(keyword.arg == "how_to_fix" for keyword in node.keywords):
                missing.append(node.lineno)
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
