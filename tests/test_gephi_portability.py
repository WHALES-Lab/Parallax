import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from network.gephi_bridge_plugin.build_install import javac_command
from network.gephi_paths import (
    GEPHI_BRIDGE_VERSION,
    REQUIRED_GEPHI_VISUALIZATION_CLASSES,
    SUPPORTED_GEPHI_VERSION,
    _java_property_path,
    gephi_api_compatibility,
    gephi_bridge_installation_status,
    gephi_bridge_module_paths,
    gephi_bridge_config_path,
    gephi_executable,
    gephi_runtime_root,
    resolve_gephi_app,
    resolve_gephi_userdir,
    repair_gephi_bridge_module_config,
    write_gephi_bridge_config,
)


def fake_gephi_app(root: Path, name: str = "Gephi.app") -> Path:
    app = root / name
    (app / "Contents" / "Resources" / "gephi").mkdir(parents=True)
    return app


def write_visualization_api_fixture(
    app: Path,
    *,
    version: str = SUPPORTED_GEPHI_VERSION,
    classes: tuple[str, ...] = REQUIRED_GEPHI_VISUALIZATION_CLASSES,
) -> Path:
    api_jar = (
        app
        / "Contents"
        / "Resources"
        / "gephi"
        / "gephi"
        / "modules"
        / "org-gephi-visualization-api.jar"
    )
    api_jar.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(api_jar, "w") as archive:
        archive.writestr(
            "META-INF/MANIFEST.MF",
            "Manifest-Version: 1.0\n"
            f"OpenIDE-Module-Specification-Version: {version}\n",
        )
        for class_name in classes:
            archive.writestr(class_name, b"")
    return api_jar


class GephiPortabilityTests(unittest.TestCase):
    def test_bridge_compilation_disables_unused_annotation_processors(self) -> None:
        command = javac_command("gephi-api.jar", ["Installer.java"])

        self.assertEqual(command[:3], ["javac", "--release", "17"])
        self.assertIn("-proc:none", command)
        self.assertLess(command.index("-proc:none"), command.index("-classpath"))

    def write_bridge_fixture(
        self,
        userdir: Path,
        *,
        version: str = GEPHI_BRIDGE_VERSION,
        enabled: bool = True,
    ) -> None:
        jar_path = (
            userdir / "modules" / "org-borrowedsurface-gephi-bridge.jar"
        )
        jar_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(jar_path, "w") as archive:
            archive.writestr(
                "META-INF/MANIFEST.MF",
                "Manifest-Version: 1.0\n"
                f"OpenIDE-Module-Specification-Version: {version}\n",
            )
        config_path = (
            userdir
            / "config"
            / "Modules"
            / "org-borrowedsurface-gephi-bridge.xml"
        )
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(
            "<module>"
            f'<param name="enabled">{str(enabled).lower()}</param>'
            '<param name="jar">modules/org-borrowedsurface-gephi-bridge.jar</param>'
            f'<param name="specversion">{version}</param>'
            "</module>",
            encoding="utf-8",
        )

    def test_bridge_installation_status_requires_current_enabled_module(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            userdir = Path(temporary) / "profile"
            self.write_bridge_fixture(userdir)

            status = gephi_bridge_installation_status(userdir=userdir)

        self.assertTrue(status["ok"])
        self.assertEqual(status["status"], "ready")

    def test_bridge_installation_status_rejects_stale_or_disabled_module(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stale_userdir = root / "stale"
            disabled_userdir = root / "disabled"
            self.write_bridge_fixture(stale_userdir, version="0.28")
            self.write_bridge_fixture(disabled_userdir, enabled=False)

            stale = gephi_bridge_installation_status(userdir=stale_userdir)
            disabled = gephi_bridge_installation_status(userdir=disabled_userdir)

        self.assertFalse(stale["ok"])
        self.assertEqual(stale["status"], "stale")
        self.assertFalse(disabled["ok"])
        self.assertEqual(disabled["status"], "disabled_or_stale_config")

    def test_bridge_status_parses_reformatted_netbeans_module_xml(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            userdir = Path(temporary) / "profile"
            self.write_bridge_fixture(userdir)
            _, config_path = gephi_bridge_module_paths(userdir)
            config_path.write_text(
                """<?xml version="1.0" encoding="UTF-8"?>
<module name="org.borrowedsurface.gephi.bridge">
  <param name="jar">
    modules/org-borrowedsurface-gephi-bridge.jar
  </param>
  <param name="enabled">
    true
  </param>
</module>
""",
                encoding="utf-8",
            )

            status = gephi_bridge_installation_status(userdir=userdir)

        self.assertTrue(status["ok"])
        self.assertEqual(status["status"], "ready")

    def test_current_bridge_jar_can_repair_disabled_module_config(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            userdir = Path(temporary) / "profile"
            self.write_bridge_fixture(userdir, enabled=False)

            repaired = repair_gephi_bridge_module_config(userdir=userdir)

            self.assertTrue(repaired["ok"])
            self.assertTrue(repaired["auto_repaired"])
            self.assertEqual(repaired["configured_version"], GEPHI_BRIDGE_VERSION)

    def test_explicit_app_path_accepts_bundle_and_runtime_root(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            app = fake_gephi_app(Path(temporary))
            runtime = app / "Contents" / "Resources" / "gephi"

            self.assertEqual(
                resolve_gephi_app(app, platform_name="Darwin"),
                app.resolve(),
            )
            self.assertEqual(
                resolve_gephi_app(runtime, platform_name="Darwin"),
                app.resolve(),
            )
            self.assertEqual(
                gephi_runtime_root(app, platform_name="Darwin"),
                runtime.resolve(),
            )

    def test_gephi_api_compatibility_accepts_supported_visualization_module(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            app = fake_gephi_app(Path(temporary))
            write_visualization_api_fixture(app)

            result = gephi_api_compatibility(app, platform_name="Darwin")

        self.assertTrue(result["ok"])
        self.assertEqual(result["version"], SUPPORTED_GEPHI_VERSION)

    def test_gephi_api_compatibility_rejects_old_module_version(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            app = fake_gephi_app(Path(temporary))
            write_visualization_api_fixture(app, version="0.10.1")

            result = gephi_api_compatibility(app, platform_name="Darwin")

        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "unsupported_version")
        self.assertIn("0.10.1", str(result["reason"]))
        self.assertIn(SUPPORTED_GEPHI_VERSION, str(result["reason"]))

    def test_gephi_api_compatibility_rejects_missing_bridge_classes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            app = fake_gephi_app(Path(temporary))
            write_visualization_api_fixture(app, classes=())

            result = gephi_api_compatibility(app, platform_name="Darwin")

        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "incompatible_visualization_api")
        self.assertEqual(
            len(result["missing_classes"]),
            len(REQUIRED_GEPHI_VISUALIZATION_CLASSES),
        )

    def test_environment_app_path_overrides_auto_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            configured = fake_gephi_app(root / "custom")
            default = fake_gephi_app(root / "home" / "Applications")

            resolved = resolve_gephi_app(
                environ={"GEPHI_APP_PATH": str(configured)},
                home=root / "home",
                platform_name="Darwin",
            )

            self.assertEqual(resolved, configured.resolve())
            self.assertNotEqual(resolved, default.resolve())

    def test_user_app_directory_is_auto_discovered(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            home = Path(temporary)
            app = fake_gephi_app(home / "Applications", "Gephi 0.11.2.app")

            self.assertEqual(
                resolve_gephi_app(
                    environ={},
                    home=home,
                    system_applications=home / "empty-system-applications",
                    platform_name="Darwin",
                ),
                app.resolve(),
            )

    def test_custom_userdir_and_bridge_config_are_portable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project = root / "renamed-clone"
            config = root / "settings" / "bridge.properties"
            userdir = root / "gephi-profile"

            result = write_gephi_bridge_config(project, config_path=config)

            self.assertEqual(
                resolve_gephi_userdir(environ={"GEPHI_USERDIR": str(userdir)}),
                userdir.resolve(),
            )
            self.assertEqual(
                gephi_bridge_config_path(config),
                config.resolve(),
            )
            content = config.read_text(encoding="utf-8")
            self.assertIn(str(project.resolve()).replace("\\", "/"), content)
            self.assertNotIn("Desktop/CLI", content)
            self.assertEqual(result["config"], config.resolve())

    def test_windows_bridge_property_paths_use_forward_slashes(self) -> None:
        self.assertEqual(
            _java_property_path(r"C:\Users\researcher\bridge-events.jsonl"),
            "C:/Users/researcher/bridge-events.jsonl",
        )

    def test_windows_installation_and_profile_are_discovered(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            installation = root / "Program Files" / "Gephi-0.11.2"
            (installation / "platform").mkdir(parents=True)
            (installation / "gephi").mkdir()
            launcher = installation / "bin" / "gephi64.exe"
            launcher.parent.mkdir()
            launcher.write_text("launcher", encoding="utf-8")
            environment = {
                "GEPHI_APP_PATH": str(installation),
                "APPDATA": str(root / "AppData" / "Roaming"),
            }

            resolved = resolve_gephi_app(
                environ=environment,
                home=root,
                platform_name="Windows",
            )

            self.assertEqual(resolved, installation.resolve())
            self.assertEqual(
                gephi_executable(resolved, platform_name="Windows"),
                launcher.resolve(),
            )
            self.assertEqual(
                resolve_gephi_userdir(
                    environ=environment,
                    home=root,
                    platform_name="Windows",
                ),
                (root / "AppData" / "Roaming" / ".gephi" / "0.11").resolve(),
            )

    def test_windows_per_user_versioned_installation_is_discovered(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            installation = root / "Programs" / "Gephi-0.11.2"
            (installation / "platform").mkdir(parents=True)
            (installation / "gephi").mkdir()
            launcher = installation / "bin" / "gephi64.exe"
            launcher.parent.mkdir()
            launcher.write_text("launcher", encoding="utf-8")

            resolved = resolve_gephi_app(
                environ={"LOCALAPPDATA": str(root)},
                home=root,
                platform_name="Windows",
            )

            self.assertEqual(resolved, installation.resolve())

    def test_linux_installation_and_profile_are_discovered(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            installation = root / "gephi"
            (installation / "platform").mkdir(parents=True)
            (installation / "gephi").mkdir()
            launcher = installation / "bin" / "gephi"
            launcher.parent.mkdir()
            launcher.write_text("launcher", encoding="utf-8")

            resolved = resolve_gephi_app(
                installation,
                platform_name="Linux",
            )

            self.assertEqual(resolved, installation.resolve())
            self.assertEqual(
                gephi_executable(resolved, platform_name="Linux"),
                launcher.resolve(),
            )
            self.assertEqual(
                resolve_gephi_userdir(
                    environ={}, home=root, platform_name="Linux"
                ),
                (root / ".gephi" / "0.11").resolve(),
            )

    @unittest.skipIf(
        os.name == "nt",
        "Creating symlinks commonly requires elevated Windows privileges.",
    )
    def test_linux_path_symlink_resolves_to_installation_root(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            installation = root / "gephi-0.11.2"
            (installation / "platform").mkdir(parents=True)
            (installation / "gephi").mkdir()
            launcher = installation / "bin" / "gephi"
            launcher.parent.mkdir()
            launcher.write_text("launcher", encoding="utf-8")
            path_launcher = root / "local" / "bin" / "gephi"
            path_launcher.parent.mkdir(parents=True)
            path_launcher.symlink_to(launcher)

            resolved = resolve_gephi_app(
                path_launcher,
                platform_name="Linux",
            )

        self.assertEqual(resolved, installation.resolve())

    def test_java_bridge_has_no_repository_specific_fallback(self) -> None:
        source = (
            Path(__file__).resolve().parents[1]
            / "network"
            / "gephi_bridge_plugin"
            / "src"
            / "org"
            / "borrowedsurface"
            / "gephi"
            / "Installer.java"
        ).read_text(encoding="utf-8")

        self.assertNotIn("/Desktop/CLI/", source)
        self.assertIn("BORROWED_SURFACE_GEPHI_CONFIG", source)
        self.assertIn("gephi-bridge.properties", source)

    def test_java_bridge_preserves_native_node_click_selection(self) -> None:
        source = (
            Path(__file__).resolve().parents[1]
            / "network"
            / "gephi_bridge_plugin"
            / "src"
            / "org"
            / "borrowedsurface"
            / "gephi"
            / "Installer.java"
        ).read_text(encoding="utf-8")
        listener = source.split("private void registerCitationFocusListeners()", 1)[1]
        listener = listener.split("citationMouseReleasedListener", 1)[0]

        self.assertIn("VisualizationEvent.Type.NODE_LEFT_CLICK", listener)
        self.assertNotIn("return true;", listener)
        self.assertIn('"node_ids", List.of(String.valueOf(focus.getId()))', source)
        self.assertIn(
            f'"bridge_version", "{GEPHI_BRIDGE_VERSION}"',
            source,
        )

        sample_selection = source.split(
            "private boolean sampleSelection(Graph graph, GraphModel graphModel)",
            1,
        )[1].split("private void sampleCitationHoverSafely()", 1)[0]
        self.assertIn("citationLockedNode == null", sample_selection)
        self.assertIn("nativeGroupSelection", sample_selection)
        self.assertIn("isNativeCitationGroupSelection(model, selected)", sample_selection)
        self.assertIn("model.isRectangleSelection()", sample_selection)
        self.assertIn("model.isCustomSelection()", sample_selection)
        self.assertIn("List.of(citationLockedNode)", sample_selection)
        group_policy = source.split("private boolean isNativeCitationGroupSelection", 1)[1].split("private synchronized void lockCitationFocus", 1)[0]
        self.assertIn("!automatic.equals(actual)", group_policy)
        self.assertIn("model.isRectangleSelection()", group_policy)
        self.assertIn('snapshot.put("selection_context"', source)

        lock_selection = source.split(
            "private synchronized void lockCurrentCitationSelection()",
            1,
        )[1].split("private boolean isCitationNode", 1)[0]
        self.assertIn("nativeGroupSelection", lock_selection)
        self.assertIn(
            'releaseCitationFocusForNativeSelection("group_selection")',
            lock_selection,
        )

        unlock_selection = source.split(
            "private void releaseCitationFocusForNativeSelection(",
            1,
        )[1].split("private void releaseCitationFocus(\n", 1)[0]
        self.assertIn("preserveNativeSelection", source)
        self.assertIn("releaseCitationFocus(false, reason, true)", unlock_selection)

        locked_presentation = source.split(
            "private void refreshCitationLockedPresentation(",
            1,
        )[1].split("private synchronized void updateCitationLockedHoverLabel", 1)[0]
        self.assertNotIn("setCustomSelection", locked_presentation)
        self.assertLess(
            locked_presentation.index("setDirectMouseSelection"),
            locked_presentation.index("selectNodes"),
        )

        snapshot_selection = source.split(
            "private List<String> currentSelectedNodeIds()",
            1,
        )[1].split("private Map<String, Object> currentVisualizationConfiguration", 1)[0]
        self.assertIn("citationLockedNode != null", snapshot_selection)

    def test_java_bridge_executes_commands_for_node_only_graphs(self) -> None:
        source = (
            Path(__file__).resolve().parents[1]
            / "network"
            / "gephi_bridge_plugin"
            / "src"
            / "org"
            / "borrowedsurface"
            / "gephi"
            / "Installer.java"
        ).read_text(encoding="utf-8")
        command_guard = source.split(
            "Graph graph = graphModel == null ? null : graphModel.getGraph();",
            1,
        )[1].split("try {", 1)[0]

        self.assertIn("graph.getNodeCount() == 0", command_guard)
        self.assertNotIn("graph.getEdgeCount() == 0", command_guard)


if __name__ == "__main__":
    unittest.main()
