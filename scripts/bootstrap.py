#!/usr/bin/env python3
"""Cross-platform bootstrap installer for both prototype workflows."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
from zipfile import BadZipFile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from network.gephi_paths import (
    GEPHI_BRIDGE_VERSION,
    SUPPORTED_GEPHI_VERSION,
    gephi_api_compatibility,
    gephi_bridge_installation_status,
)
from scripts.prepare_datasets import prepare_datasets

MINIMUM_PYTHON = (3, 11)
ZOTERO_DOWNLOAD_URL = "https://www.zotero.org/downloads"
GEPHI_DOWNLOAD_URL = (
    "https://github.com/gephi/gephi/releases/tag/"
    f"v{SUPPORTED_GEPHI_VERSION}"
)
JDK_17_DOWNLOAD_URL = "https://adoptium.net/temurin/releases/?version=17&package=jdk"
CHROME_DOWNLOAD_URL = "https://www.google.com/chrome/"
PLACEHOLDER_MARKERS = (
    "your-",
    "example.com",
    "replace-me",
    "changeme",
)


@dataclass(frozen=True)
class StepResult:
    name: str
    status: str
    detail: str
    how_to_fix: str = ""


def platform_key(value: str | None = None) -> str:
    normalized = (value or sys.platform).casefold()
    if normalized.startswith(("win", "cygwin", "msys")):
        return "windows"
    if normalized.startswith(("darwin", "mac")):
        return "macos"
    if normalized.startswith("linux"):
        return "linux"
    return normalized


def venv_python(root: Path, platform_name: str | None = None) -> Path:
    if platform_key(platform_name) == "windows":
        return root / ".venv" / "Scripts" / "python.exe"
    return root / ".venv" / "bin" / "python"


def read_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


def usable_setting(value: str | None) -> bool:
    normalized = str(value or "").strip().casefold()
    return bool(normalized) and not any(marker in normalized for marker in PLACEHOLDER_MARKERS)


def file_digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def requirements_marker_path(python: Path) -> Path:
    return python.parent.parent / ".collab-requirements.sha256"


def gephi_bridge_source_digest(root: Path) -> str:
    plugin_root = root / "network" / "gephi_bridge_plugin"
    sources = [
        plugin_root / "MANIFEST.MF",
        plugin_root / "build_install.py",
        root / "network" / "gephi_paths.py",
        *(plugin_root / "src").rglob("*.java"),
    ]
    hasher = hashlib.sha256()
    for path in sorted((path for path in sources if path.is_file()), key=lambda item: str(item)):
        hasher.update(str(path.relative_to(root)).encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()


def gephi_bridge_source_marker(userdir: Path) -> Path:
    return userdir / "modules" / ".org-borrowedsurface-gephi-bridge.source.sha256"


def apply_dotenv(path: Path) -> dict[str, str]:
    values = read_dotenv(path)
    for key, value in values.items():
        os.environ.setdefault(key, value)
    return values


def java_major_version(output: str) -> int | None:
    match = re.search(r'(?:javac\s+|version\s+")(?P<major>\d+)', output or "")
    if not match:
        return None
    try:
        return int(match.group("major"))
    except ValueError:
        return None


def concise_failure_detail(output: str, limit: int = 240) -> str:
    """Select the actionable line from verbose launcher and subprocess logs."""
    lines = [line.strip() for line in str(output or "").splitlines() if line.strip()]
    if not lines:
        return ""
    priorities = (
        "fatal:",
        "permission denied",
        "missing shared",
        "not found",
        "modulenotfounderror",
        "importerror",
        "targetclosederror",
        "error:",
    )
    lowered = [line.casefold() for line in lines]
    for marker in priorities:
        for index in range(len(lines) - 1, -1, -1):
            if marker in lowered[index]:
                return lines[index][:limit]
    ignored = (
        "<gracefully close",
        "<process did exit",
        "starting temporary directories cleanup",
        "finished temporary directories cleanup",
        "<will force kill>",
        "<kill>",
    )
    for line in reversed(lines):
        if not any(marker in line.casefold() for marker in ignored):
            return line[:limit]
    return lines[-1][:limit]


def gephi_bridge_paths(userdir: Path) -> tuple[Path, Path]:
    from network.gephi_paths import gephi_bridge_module_paths

    return gephi_bridge_module_paths(userdir)


def gephi_bridge_version(path: Path) -> str:
    from network.gephi_paths import gephi_bridge_version as read_version

    return read_version(path)


def bootstrap_retry_command(root: Path, case: str, platform_name: str | None = None) -> str:
    script = root / "scripts" / "bootstrap.py"
    # Python and PowerShell both accept forward slashes on Windows, while
    # backslashes produced by a Windows host are invalid in Linux commands.
    script_text = script.as_posix()
    if platform_key(platform_name) == "windows":
        return f'py -3 "{script_text}" --case {case}'
    return f'python3 "{script_text}" --case {case}'


def python_module_command(
    python: Path,
    module: str,
    args: str = "",
    platform_name: str | None = None,
) -> str:
    executable = python.as_posix()
    suffix = f" {args.strip()}" if args.strip() else ""
    prefix = "& " if platform_key(platform_name) == "windows" else ""
    return f'{prefix}"{executable}" -m {module}{suffix}'


def ready_run_command(
    root: Path,
    python: Path,
    platform_name: str | None = None,
) -> str:
    executable = python.as_posix()
    cli = (root / "cli.py").as_posix()
    prefix = "& " if platform_key(platform_name) == "windows" else ""
    return f'{prefix}"{executable}" "{cli}"'


def dotenv_copy_command(platform_name: str | None = None) -> str:
    if platform_key(platform_name) == "windows":
        return "Copy-Item .env.example .env"
    return "cp .env.example .env"


def jdk_install_fix(platform_name: str | None = None) -> str:
    platform = platform_key(platform_name)
    if platform == "macos" and shutil.which("brew"):
        command = "brew install --cask temurin@17"
    elif platform == "windows" and shutil.which("winget"):
        command = "winget install --id EclipseAdoptium.Temurin.17.JDK --exact"
    elif platform == "linux" and shutil.which("apt-get"):
        command = "sudo apt-get update && sudo apt-get install -y openjdk-17-jdk"
    elif platform == "linux" and shutil.which("dnf"):
        command = "sudo dnf install -y java-17-openjdk-devel"
    elif platform == "linux" and shutil.which("yum"):
        command = "sudo yum install -y java-17-openjdk-devel"
    elif platform == "linux" and shutil.which("zypper"):
        command = "sudo zypper install -y java-17-openjdk-devel"
    elif platform == "linux" and shutil.which("pacman"):
        command = "sudo pacman -S --needed jdk17-openjdk"
    else:
        return f"Download and install JDK 17 from:\n  {JDK_17_DOWNLOAD_URL}"
    return f"Run:\n  {command}"


def gephi_install_fix(application: str | Path, retry_command: str) -> str:
    return (
        "Close Gephi completely. Download and install the supported Gephi "
        f"{SUPPORTED_GEPHI_VERSION} release from:\n  {GEPHI_DOWNLOAD_URL}\n"
        f"Replace or update the detected installation at:\n  {application}\n"
        f"Then retry:\n  {retry_command}"
    )


def chrome_install_fix(platform_name: str | None = None) -> str:
    """Return a runnable Chrome install step or an official-download fallback."""

    platform = platform_key(platform_name)
    if platform == "macos" and shutil.which("brew"):
        return "Run:\n  brew install --cask google-chrome"
    if platform == "windows" and shutil.which("winget"):
        return "Run:\n  winget install --id Google.Chrome --exact"
    if platform == "linux":
        return (
            "Install Google Chrome from the official download page using your "
            f"distribution's package manager:\n  {CHROME_DOWNLOAD_URL}"
        )
    return f"Download and install Google Chrome from:\n  {CHROME_DOWNLOAD_URL}"


def included_gephi_datasets(root: Path) -> list[Path]:
    base = root / "datasets" / "gephi" / "university_patent"
    return [
        base / "harvard" / "harvard-science-technology-overview.gexf",
        base / "stanford" / "stanford-science-technology-overview.gexf",
    ]


class BootstrapInstaller:
    def __init__(
        self,
        *,
        root: Path = PROJECT_ROOT,
        case: str = "all",
        verify_only: bool = False,
        skip_tests: bool = False,
        platform_name: str | None = None,
    ) -> None:
        self.root = root.resolve()
        self.case = case
        self.verify_only = verify_only
        self.skip_tests = skip_tests
        self.platform_name = platform_name
        self.python = venv_python(self.root, platform_name)
        self.results: list[StepResult] = []

    @property
    def wants_literature(self) -> bool:
        return self.case in {"all", "literature"}

    @property
    def wants_gephi(self) -> bool:
        return self.case in {"all", "gephi"}

    def retry_command(self) -> str:
        return bootstrap_retry_command(self.root, self.case, self.platform_name)

    def record(
        self,
        name: str,
        status: str,
        detail: str,
        *,
        how_to_fix: str = "",
    ) -> None:
        result = StepResult(
            name=name,
            status=status,
            detail=detail,
            how_to_fix=how_to_fix,
        )
        self.results.append(result)
        labels = {
            "ok": "OK",
            "skipped": "SKIP",
            "action_required": "ACTION REQUIRED",
            "failed": "FAILED",
        }
        print(f"[{labels.get(status, status.upper())}] {name}: {detail}")
        if how_to_fix:
            print("How to fix:")
            print(how_to_fix)

    def run_command(
        self,
        name: str,
        command: Sequence[str | Path],
        *,
        detail: str,
        how_to_fix: str = "",
    ) -> bool:
        print(f"\n-- {name} --")
        try:
            result = subprocess.run(
                [str(part) for part in command],
                cwd=self.root,
                check=False,
            )
        except OSError as error:
            self.record(name, "failed", str(error), how_to_fix=how_to_fix)
            return False
        if result.returncode != 0:
            self.record(
                name,
                "failed",
                f"command exited with status {result.returncode}",
                how_to_fix=how_to_fix,
            )
            return False
        self.record(name, "ok", detail)
        return True

    def capture_command(self, command: Sequence[str | Path]) -> tuple[int, str]:
        try:
            result = subprocess.run(
                [str(part) for part in command],
                cwd=self.root,
                check=False,
                capture_output=True,
                text=True,
            )
        except OSError as error:
            return 1, str(error)
        return result.returncode, "\n".join(
            part for part in (result.stdout.strip(), result.stderr.strip()) if part
        )

    def run_test_suite_with_progress(self) -> bool:
        """Run tests silently while refreshing one terminal progress line."""
        print("\n-- Test suite --")
        environment = os.environ.copy()
        environment.update(
            {
                "CI": "1",
                "NO_COLOR": "1",
                "TERM": "dumb",
            }
        )
        command = [
            self.python,
            self.root / "scripts" / "run_test_suite.py",
            "--case",
            self.case,
            "--profile",
            "setup",
        ]
        payload: dict[str, object] = {}
        progress_started = False
        live_progress = sys.stdout.isatty()
        try:
            process = subprocess.Popen(
                [str(part) for part in command],
                cwd=self.root,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=environment,
                bufsize=1,
            )
        except OSError as error:
            self.record(
                "Test suite",
                "failed",
                str(error),
                how_to_fix=(
                    "Run:\n  git pull --ff-only\nThen retry:\n  "
                    + self.retry_command()
                ),
            )
            return False
        assert process.stdout is not None
        unexpected_output: list[str] = []
        for raw_line in process.stdout:
            line = raw_line.rstrip("\r\n")
            if line.startswith("TEST_TOTAL "):
                total = line.removeprefix("TEST_TOTAL ").strip()
                if live_progress:
                    print(f"Tests completed: 0/{total}", end="", flush=True)
                    progress_started = True
            elif line.startswith("TEST_PROGRESS "):
                _, finished, total = line.split(maxsplit=2)
                if live_progress:
                    print(f"\rTests completed: {finished}/{total}", end="", flush=True)
                    progress_started = True
            elif line.startswith("TEST_RESULT "):
                try:
                    payload = json.loads(line.removeprefix("TEST_RESULT "))
                except json.JSONDecodeError:
                    unexpected_output.append(line)
            elif line:
                unexpected_output.append(line)
        return_code = process.wait()
        if progress_started:
            print()
        if return_code != 0 or payload.get("status") != "ok":
            details = str(payload.get("details") or "").strip()
            captured = str(payload.get("captured_output") or "").strip()
            diagnostic = "\n".join(
                part for part in (details, captured, "\n".join(unexpected_output)) if part
            )
            if diagnostic:
                print(diagnostic)
            self.record(
                "Test suite",
                "failed",
                f"command exited with status {return_code}",
                how_to_fix=(
                    "Run:\n  git pull --ff-only\nThen retry:\n  "
                    + self.retry_command()
                ),
            )
            return False
        count = int(payload.get("count") or 0)
        seconds = float(payload.get("seconds") or 0.0)
        self.record(
            "Test suite",
            "ok",
            f"{count} {self.case} setup tests passed in {seconds:.3f}s",
        )
        return True

    def setup_python(self) -> bool:
        if sys.version_info < MINIMUM_PYTHON:
            self.record(
                "Python",
                "failed",
                "Python 3.11 or newer is required.",
                how_to_fix="Install Python 3.11 or newer, then rerun bootstrap.",
            )
            return False
        self.record("Python", "ok", sys.version.split()[0])
        if self.verify_only:
            if not self.python.is_file():
                self.record(
                    "Virtual environment",
                    "failed",
                    f"missing {self.python}",
                    how_to_fix=f"Run:\n  {self.retry_command()}",
                )
                return False
            self.record("Virtual environment", "ok", str(self.python))
            return self.run_command(
                "Python dependencies",
                [
                    self.python,
                    "-c",
                    "import certifi, playwright, prompt_toolkit, pypdf, questionary, rich, networkx, scipy, resvg_py",
                ],
                detail="required Python packages import successfully",
                how_to_fix=f"Run:\n  {self.retry_command()}",
            )
        created_venv = not self.python.is_file()
        if created_venv:
            if not self.run_command(
                "Virtual environment",
                [sys.executable, "-m", "venv", self.root / ".venv"],
                detail=f"created {self.root / '.venv'}",
                how_to_fix=(
                    "Confirm the project directory is writable, then run:\n  "
                    + self.retry_command()
                ),
            ):
                return False
        else:
            self.record("Virtual environment", "ok", f"reusing {self.root / '.venv'}")
        if created_venv:
            if not self.run_command(
                "Upgrade pip",
                [self.python, "-m", "pip", "install", "--upgrade", "pip"],
                detail="pip is current",
                how_to_fix=(
                    "Check the network connection, then run:\n  "
                    + self.retry_command()
                ),
            ):
                return False

        requirements = self.root / "requirements.txt"
        if not requirements.is_file():
            self.record(
                "Python dependencies",
                "failed",
                "requirements.txt is missing",
                how_to_fix=(
                    "Run:\n  git pull --ff-only\nThen retry:\n  "
                    + self.retry_command()
                ),
            )
            return False
        digest = file_digest(requirements)
        marker = requirements_marker_path(self.python)
        try:
            installed_digest = marker.read_text(encoding="utf-8").strip()
        except OSError:
            installed_digest = ""
        if installed_digest == digest:
            return_code, _ = self.capture_command(
                [
                    self.python,
                    "-c",
                    "import certifi, playwright, prompt_toolkit, pypdf, questionary, rich",
                ]
            )
            if return_code == 0:
                self.record(
                    "Python dependencies",
                    "skipped",
                    "requirements unchanged and required packages import successfully",
                )
                return True

        installed = self.run_command(
            "Python dependencies",
            [self.python, "-m", "pip", "install", "-r", requirements],
            detail="requirements.txt installed",
            how_to_fix=(
                "Check the network connection, then run:\n  " + self.retry_command()
            ),
        )
        if installed:
            try:
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text(digest + "\n", encoding="utf-8")
            except OSError:
                pass
        return installed

    def setup_environment(self) -> None:
        env_path = self.root / ".env"
        example = self.root / ".env.example"
        if not env_path.exists() and not self.verify_only:
            if example.is_file():
                shutil.copy2(example, env_path)
                self.record("Environment file", "ok", "created .env from .env.example")
            else:
                self.record(
                    "Environment file",
                    "failed",
                    ".env.example is missing",
                    how_to_fix=(
                        "Run:\n  git pull --ff-only\nThen retry:\n  "
                        + self.retry_command()
                    ),
                )
                return
        elif env_path.is_file():
            self.record("Environment file", "ok", ".env exists")
        else:
            self.record(
                "Environment file",
                "action_required",
                "copy .env.example to .env",
                how_to_fix=(
                    f"Run:\n  {dotenv_copy_command(self.platform_name)}\n"
                    f"Then retry:\n  {self.retry_command()}"
                ),
            )
            return
        apply_dotenv(env_path)
        if usable_setting(os.environ.get("ANTHROPIC_API_KEY")):
            self.record("LLM API", "ok", "ANTHROPIC_API_KEY is configured")
        else:
            self.record(
                "LLM API",
                "action_required",
                "add ANTHROPIC_API_KEY to .env for the intended semantic workflow",
                how_to_fix=(
                    f"Open {self.root / '.env'}, set ANTHROPIC_API_KEY, then run:\n  "
                    + self.retry_command()
                ),
            )

    def setup_playwright(self) -> None:
        if not self.wants_literature:
            return
        verification = """
import tempfile
from pathlib import Path
from playwright.sync_api import sync_playwright
from literature.web_observer import launch_observed_browser_context

with tempfile.TemporaryDirectory() as directory:
    playwright = sync_playwright().start()
    context, runtime = launch_observed_browser_context(
        playwright,
        Path(directory),
        headless=True,
    )
    print(runtime["runtime"])
    context.close()
    playwright.stop()
"""
        return_code, output = self.capture_command([self.python, "-c", verification])
        if return_code == 0:
            self.record(
                "Playwright launch",
                "ok",
                "Google Chrome launches with an isolated persistent profile",
            )
            return
        chrome_fix = chrome_install_fix(self.platform_name)
        detail = "The installed Google Chrome could not launch"
        if output:
            detail += ": " + concise_failure_detail(output)
        self.record(
            "Playwright launch",
            "action_required",
            detail,
            how_to_fix=(
                chrome_fix + "\nThen retry:\n  "
                + self.retry_command()
            ),
        )

    def setup_zotero_bridge(self) -> None:
        if not self.wants_literature:
            return
        from core.platform_runtime import (
            ZOTERO_PROCESS_NAMES,
            process_running,
            resolve_zotero_application,
        )
        from literature.zotero_bridge import (
            candidate_zotero_profile_dirs,
            install_zotero_live_plugin,
            installed_zotero_live_plugin_paths,
            zotero_automatic_import_bridge_status,
        )

        application = resolve_zotero_application()
        if application:
            self.record("Zotero application", "ok", str(application))
        else:
            self.record(
                "Zotero application",
                "action_required",
                "install Zotero 8, 9, or 10 "
                f"({ZOTERO_DOWNLOAD_URL}), or configure ZOTERO_APP_PATH",
                how_to_fix=(
                    f"Download and install Zotero 8, 9, or 10 from:\n  {ZOTERO_DOWNLOAD_URL}\n"
                    "Open Zotero once, close it, then retry:\n  "
                    + self.retry_command()
                ),
            )
        profiles = candidate_zotero_profile_dirs()
        if not profiles:
            self.record(
                "Zotero profile",
                "action_required",
                "open Zotero once to create a profile, close it, then rerun bootstrap",
                how_to_fix=(
                    "Open Zotero once, close it completely, then run:\n  "
                    + self.retry_command()
                ),
            )
            return
        self.record("Zotero profile", "ok", f"found {len(profiles)} profile(s)")
        installed = installed_zotero_live_plugin_paths()
        status = zotero_automatic_import_bridge_status()
        launch_ready = bool(status.get("launch_ready"))
        if self.verify_only:
            zotero_running = (
                process_running(
                    ZOTERO_PROCESS_NAMES,
                    command_patterns=("Zotero.app/Contents/MacOS/zotero",),
                )
                if launch_ready
                else False
            )
            if installed and (
                status.get("ready") or (launch_ready and zotero_running is False)
            ):
                detail = (
                    f"automatic import bridge is active in {len(installed)} profile(s)"
                    if status.get("ready")
                    else "current automatic import bridge will activate on the next Zotero launch"
                )
                self.record(
                    "Zotero bridge",
                    "ok",
                    detail,
                )
            else:
                self.record(
                    "Zotero bridge",
                    "action_required",
                    str(status.get("reason") or "rerun bootstrap without --verify-only"),
                    how_to_fix=(
                        "Close Zotero completely, then run:\n  "
                        + self.retry_command()
                        + "\nOpen Zotero once so the refreshed bridge can register."
                    ),
                )
            return
        if installed and status.get("ready"):
            self.record(
                "Zotero bridge",
                "skipped",
                "current automatic import bridge is already active",
            )
            return
        if installed and launch_ready:
            zotero_running = process_running(
                ZOTERO_PROCESS_NAMES,
                command_patterns=("Zotero.app/Contents/MacOS/zotero",),
            )
            if zotero_running is True:
                self.record(
                    "Zotero bridge",
                    "action_required",
                    "the current bridge is installed but Zotero must be restarted to activate it",
                    how_to_fix=(
                        "Close Zotero completely, reopen it once, then run:\n  "
                        + self.retry_command()
                    ),
                )
            else:
                self.record(
                    "Zotero bridge",
                    "skipped",
                    "current automatic import bridge will activate on the next Zotero launch",
                )
            return
        running = process_running(
            ZOTERO_PROCESS_NAMES,
            command_patterns=("Zotero.app/Contents/MacOS/zotero",),
        )
        if running is True:
            stale_path_binding = not status.get("path_binding_ready", True)
            self.record(
                "Zotero bridge",
                "action_required",
                (
                    "the active Zotero bridge is watching a different project "
                    "directory"
                    if stale_path_binding
                    else "close Zotero and rerun bootstrap so its profile can be refreshed safely"
                ),
                how_to_fix=(
                    "Close Zotero completely, then run:\n  "
                    + self.retry_command()
                    + "\nReopen Zotero after setup completes."
                ),
            )
            return
        try:
            result = install_zotero_live_plugin()
        except OSError as error:
            self.record(
                "Zotero bridge",
                "failed",
                str(error),
                how_to_fix=(
                    "Close Zotero completely, then run:\n  " + self.retry_command()
                ),
            )
            return
        if result.get("ok"):
            self.record(
                "Zotero bridge",
                "ok",
                f"installed in {len(result.get('installed') or [])} profile(s); activates on the next Zotero launch",
            )
        else:
            self.record(
                "Zotero bridge",
                "failed",
                str(result.get("error") or "installation failed"),
                how_to_fix=(
                    "Close Zotero completely, then run:\n  " + self.retry_command()
                ),
            )

    def setup_gephi_datasets(self) -> None:
        if not self.wants_gephi:
            return
        if not self.verify_only:
            try:
                prepare_datasets(self.root / "datasets" / "gephi")
            except (OSError, BadZipFile, ValueError) as exc:
                self.record(
                    "Gephi datasets", "failed", f"Could not prepare examples: {exc}",
                    how_to_fix="Check datasets/gephi/university_patent.zip and free disk space, then run:\n  "
                    + self.retry_command(),
                )
                return
        missing = [path for path in included_gephi_datasets(self.root) if not path.is_file() or path.stat().st_size == 0]
        if missing:
            self.record(
                "Gephi datasets",
                "failed",
                "missing: " + ", ".join(str(path.relative_to(self.root)) for path in missing),
                how_to_fix=(
                    "Move aside any incomplete datasets/gephi/university_patent directory, "
                    "then run scripts/prepare_datasets.py with Python and retry:\n  "
                    + self.retry_command()
                ),
            )
        else:
            self.record("Gephi datasets", "ok", "Harvard and Stanford graphs are available")

    def setup_gephi_bridge(self) -> None:
        if not self.wants_gephi:
            return
        from network.gephi_paths import resolve_gephi_app, resolve_gephi_userdir
        from core.platform_runtime import process_running

        application = resolve_gephi_app()
        if application is None:
            self.record(
                "Gephi application",
                "action_required",
                "install Gephi 0.11.2 "
                f"({GEPHI_DOWNLOAD_URL}), or configure GEPHI_APP_PATH",
                how_to_fix=(
                    f"Download and install Gephi 0.11.2 from:\n  {GEPHI_DOWNLOAD_URL}\n"
                    "Then retry:\n  "
                    + self.retry_command()
                ),
            )
            return
        compatibility = gephi_api_compatibility(
            application,
            platform_name=self.platform_name,
        )
        if not compatibility.get("ok"):
            self.record(
                "Gephi application",
                "action_required",
                str(compatibility.get("reason") or "incompatible Gephi installation"),
                how_to_fix=gephi_install_fix(application, self.retry_command()),
            )
            return
        self.record(
            "Gephi application",
            "ok",
            f"{application} (Gephi {compatibility.get('version')})",
        )
        missing_tools = [name for name in ("java", "javac", "jar") if shutil.which(name) is None]
        if missing_tools:
            self.record(
                "JDK 17+",
                "action_required",
                "missing required tools: " + ", ".join(missing_tools),
                how_to_fix=(
                    jdk_install_fix(self.platform_name)
                    + "\nThen retry:\n  "
                    + self.retry_command()
                ),
            )
            return
        return_code, version_output = self.capture_command(["javac", "-version"])
        major = java_major_version(version_output)
        if return_code != 0 or major is None or major < 17:
            self.record(
                "JDK 17+",
                "action_required",
                f"javac 17+ required; detected {version_output or 'unknown'}",
                how_to_fix=(
                    jdk_install_fix(self.platform_name)
                    + "\nThen retry:\n  "
                    + self.retry_command()
                ),
            )
            return
        self.record("JDK 17+", "ok", version_output.splitlines()[0])
        userdir = resolve_gephi_userdir()
        bridge_status = gephi_bridge_installation_status(userdir=userdir)
        if self.verify_only:
            if not bridge_status.get("ok"):
                self.record(
                    "Gephi bridge",
                    "action_required",
                    str(bridge_status.get("reason") or "rerun bootstrap"),
                    how_to_fix=f"Run:\n  {self.retry_command()}",
                )
            else:
                self.record(
                    "Gephi bridge",
                    "ok",
                    f"version {GEPHI_BRIDGE_VERSION} installed under {userdir}",
                )
            return
        source_digest = gephi_bridge_source_digest(self.root)
        source_marker = gephi_bridge_source_marker(userdir)
        try:
            installed_source_digest = source_marker.read_text(
                encoding="utf-8"
            ).strip()
        except OSError:
            installed_source_digest = ""
        if bridge_status.get("ok") and installed_source_digest == source_digest:
            self.record(
                "Gephi bridge",
                "skipped",
                f"version {GEPHI_BRIDGE_VERSION} and source fingerprint are current",
            )
            return
        running = process_running(
            ("Gephi", "gephi", "gephi64.exe", "gephi.exe"),
            command_patterns=(r"org\.gephi",),
        )
        if running is True:
            self.record(
                "Gephi bridge",
                "action_required",
                "close Gephi before installing or replacing its bridge module",
                how_to_fix=(
                    "Close Gephi completely, then run:\n  " + self.retry_command()
                ),
            )
            return
        installed = self.run_command(
            "Gephi bridge",
            [self.python, self.root / "network" / "gephi_bridge_plugin" / "build_install.py"],
            detail=f"built and installed under {userdir}; restart Gephi",
            how_to_fix=(
                "The JDK compatibility check passed, so reinstalling Java is not "
                "the appropriate repair for this failure.\n"
                + gephi_install_fix(application, self.retry_command())
            ),
        )
        if installed:
            try:
                source_marker.parent.mkdir(parents=True, exist_ok=True)
                source_marker.write_text(source_digest + "\n", encoding="utf-8")
            except OSError:
                pass

    def run_tests(self) -> None:
        if self.skip_tests:
            self.record("Test suite", "skipped", "disabled with --skip-tests")
            return
        if not self.python.is_file():
            self.record(
                "Test suite",
                "failed",
                "virtual-environment Python is unavailable",
                how_to_fix=f"Run:\n  {self.retry_command()}",
            )
            return
        self.run_test_suite_with_progress()

    def run(self) -> int:
        print("Parallax CLI bootstrap")
        print(f"Project: {self.root}")
        print(f"Case: {self.case}")
        print(f"Mode: {'verify only' if self.verify_only else 'install and verify'}")
        if self.setup_python():
            self.setup_environment()
            self.setup_playwright()
            self.setup_zotero_bridge()
            self.setup_gephi_datasets()
            self.setup_gephi_bridge()
            self.run_tests()
        self.print_summary()
        if any(result.status == "failed" for result in self.results):
            return 1
        if any(result.status == "action_required" for result in self.results):
            return 2
        return 0

    def print_summary(self) -> None:
        print("\nSetup summary")
        for status in ("ok", "skipped", "action_required", "failed"):
            matching = [result for result in self.results if result.status == status]
            if matching:
                print(f"- {status}: {len(matching)}")
        pending = [result for result in self.results if result.status == "action_required"]
        if pending:
            print("\nComplete these manual steps:")
            for result in pending:
                print(f"- {result.name}: {result.detail}")
                if result.how_to_fix:
                    print("  How to fix:")
                    for line in result.how_to_fix.splitlines():
                        print(f"  {line}")
            print("\nThen rerun the same bootstrap command.")
        failures = [result for result in self.results if result.status == "failed"]
        if failures:
            print("\nFailed steps:")
            for result in failures:
                print(f"- {result.name}: {result.detail}")
                if result.how_to_fix:
                    print("  How to fix:")
                    for line in result.how_to_fix.splitlines():
                        print(f"  {line}")
        if not any(result.status in {"failed", "action_required"} for result in self.results):
            command = ready_run_command(
                self.root,
                self.python,
                self.platform_name,
            )
            print(f"\nReady to run:\n{command}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Install and verify the Literature-review and Gephi workflows.",
    )
    parser.add_argument(
        "--case",
        choices=("all", "literature", "gephi"),
        default="all",
        help="Install both workflows or only one workflow.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Check the current installation without changing it.",
    )
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="Do not run the repository test suite after setup.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    installer = BootstrapInstaller(
        case=args.case,
        verify_only=args.verify_only,
        skip_tests=args.skip_tests,
    )
    return installer.run()


if __name__ == "__main__":
    raise SystemExit(main())
