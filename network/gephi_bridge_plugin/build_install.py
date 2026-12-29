from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from network.gephi_paths import (  # noqa: E402
    GEPHI_APP_ENV,
    GEPHI_USERDIR_ENV,
    SUPPORTED_GEPHI_VERSION,
    gephi_api_compatibility,
    gephi_runtime_root,
    resolve_gephi_app,
    resolve_gephi_userdir,
    write_gephi_bridge_module_config,
    write_gephi_bridge_config,
)
from core.local_llm import load_project_env  # noqa: E402

load_project_env(PROJECT_ROOT / ".env")

BUILD = ROOT / "build"
CLASSES = BUILD / "classes"
DIST = BUILD / "org-borrowedsurface-gephi-bridge.jar"


def jars(app: Path) -> list[Path]:
    return [
        app / "platform/lib/org-openide-modules.jar",
        app / "platform/lib/org-openide-util.jar",
        app / "platform/lib/org-openide-util-ui.jar",
        app / "platform/lib/org-openide-util-lookup.jar",
        app / "platform/modules/org-openide-nodes.jar",
        app / "platform/modules/org-openide-awt.jar",
        app / "platform/modules/org-openide-windows.jar",
        app / "gephi/modules/org-gephi-project-api.jar",
        app / "gephi/modules/org-gephi-graph-api.jar",
        app / "gephi/modules/org-gephi-appearance-api.jar",
        app / "gephi/modules/org-gephi-layout-api.jar",
        app / "gephi/modules/org-gephi-filters-api.jar",
        app / "gephi/modules/org-gephi-visualization-api.jar",
        app / "gephi/modules/org-gephi-statistics-api.jar",
        app / "gephi/modules/org-gephi-statistics-plugin.jar",
        app / "gephi/modules/org-gephi-utils-longtask.jar",
        app / "gephi/modules/ext/org.gephi.core-library-wrapper/com-google-code-gson/gson.jar",
    ]


def run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def javac_command(classpath: str, sources: list[str]) -> list[str]:
    # The bridge uses no layer-generating annotations. Gephi's NetBeans JARs
    # advertise processors whose optional runtime is not part of this classpath.
    return [
        "javac",
        "--release",
        "17",
        "-proc:none",
        "-classpath",
        classpath,
        "-d",
        str(CLASSES),
        *sources,
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-only", action="store_true", help="Build the module without installing it into Gephi.")
    parser.add_argument(
        "--gephi-app",
        help=(
            "Path to the Gephi app bundle, installation root, or launcher; "
            f"otherwise use ${GEPHI_APP_ENV} or auto-discovery."
        ),
    )
    parser.add_argument(
        "--gephi-userdir",
        help=f"Gephi user directory; otherwise use ${GEPHI_USERDIR_ENV} or the Gephi 0.11 default.",
    )
    parser.add_argument("--bridge-config", help="Override the user-level bridge properties path.")
    parser.add_argument("--bridge-events", help="Fallback event JSONL path for manually launched Gephi.")
    parser.add_argument("--bridge-commands", help="Fallback command JSONL path for manually launched Gephi.")
    args = parser.parse_args()
    installation = resolve_gephi_app(args.gephi_app)
    if installation is None:
        parser.error(
            "Could not find a usable Gephi installation. Install Gephi, pass "
            "--gephi-app /path/to/gephi, or set GEPHI_APP_PATH."
        )
    compatibility = gephi_api_compatibility(installation)
    if not compatibility.get("ok"):
        parser.error(
            str(compatibility.get("reason") or "incompatible Gephi installation")
            + f" Install Gephi {SUPPORTED_GEPHI_VERSION} and retry."
        )
    app = gephi_runtime_root(installation)
    userdir = resolve_gephi_userdir(args.gephi_userdir)
    modules = userdir / "modules"
    dependencies = jars(app)
    missing = [path for path in dependencies if not path.is_file()]
    if missing:
        parser.error(
            "The selected Gephi installation is missing required module JARs:\n"
            + "\n".join(f"- {path}" for path in missing)
        )
    if BUILD.exists():
        shutil.rmtree(BUILD)
    CLASSES.mkdir(parents=True)
    classpath = os.pathsep.join(str(path) for path in dependencies)
    sources = [str(path) for path in (ROOT / "src").rglob("*.java")]
    run(javac_command(classpath, sources))
    run(["jar", "cfm", str(DIST), str(ROOT / "MANIFEST.MF"), "-C", str(CLASSES), "."])
    print(f"Built {DIST}")
    if args.build_only:
        return

    modules.mkdir(parents=True, exist_ok=True)
    installed = modules / DIST.name
    shutil.copy2(DIST, installed)
    config_xml = write_gephi_bridge_module_config(userdir)
    bridge_config = write_gephi_bridge_config(
        PROJECT_ROOT,
        config_path=args.bridge_config,
        events_path=args.bridge_events,
        commands_path=args.bridge_commands,
    )
    print(f"Gephi installation {installation}")
    print(f"Gephi user directory {userdir}")
    print(f"Installed {installed}")
    print(f"Enabled {config_xml}")
    print(f"Bridge fallback configuration {bridge_config['config']}")
    print(f"Fallback events {bridge_config['events']}")
    print(f"Fallback commands {bridge_config['commands']}")


if __name__ == "__main__":
    main()
