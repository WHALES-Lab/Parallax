"""Cross-platform desktop application and lifecycle helpers.

The workflow code depends on semantic bridge events. OS process inspection is
only a lifecycle fallback, so an unavailable process list is represented as
``None`` rather than a false app-closed signal.
"""

from __future__ import annotations

import csv
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path
from typing import Mapping, Sequence


ZOTERO_PROCESS_NAMES = ("Zotero", "zotero", "zotero.exe", "zotero-bin")


def platform_key(value: str | None = None) -> str:
    name = (value or platform.system() or sys.platform).casefold()
    if name.startswith(("darwin", "mac")):
        return "macos"
    if name.startswith(("win", "cygwin", "msys")):
        return "windows"
    if name.startswith("linux"):
        return "linux"
    return name or "unknown"


def user_config_root(
    *,
    platform_name: str | None = None,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> Path:
    environment = environ if environ is not None else os.environ
    user_home = (home or Path.home()).expanduser()
    current = platform_key(platform_name)
    if current == "macos":
        return user_home / "Library" / "Application Support"
    if current == "windows":
        configured = str(environment.get("APPDATA") or "").strip()
        return (
            Path(configured).expanduser()
            if configured
            else user_home / "AppData" / "Roaming"
        )
    configured = str(environment.get("XDG_CONFIG_HOME") or "").strip()
    return Path(configured).expanduser() if configured else user_home / ".config"


def _run_status(
    command: Sequence[str], *, timeout: float = 5
) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            list(command),
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def process_running(
    process_names: Sequence[str],
    *,
    command_patterns: Sequence[str] = (),
    platform_name: str | None = None,
) -> bool | None:
    """Return True/False when detectable, or None when inspection is blocked."""

    current = platform_key(platform_name)
    if current in {"macos", "linux"}:
        results: list[subprocess.CompletedProcess[str]] = []
        for name in process_names:
            result = _run_status(["pgrep", "-x", name])
            if result is not None:
                results.append(result)
                if result.returncode == 0:
                    return True
        for pattern in command_patterns:
            result = _run_status(["pgrep", "-f", pattern])
            if result is not None:
                results.append(result)
                if result.returncode == 0:
                    return True
        if not results or any(result.returncode not in {0, 1} for result in results):
            return None
        return False

    if current == "windows":
        result = _run_status(["tasklist", "/FO", "CSV", "/NH"])
        if result is None or result.returncode != 0:
            return None
        wanted = {Path(name).name.casefold() for name in process_names}
        try:
            rows = csv.reader(result.stdout.splitlines())
            if any(row and Path(row[0]).name.casefold() in wanted for row in rows):
                return True
        except csv.Error:
            return None
        if command_patterns:
            command_result = _run_status(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "Get-CimInstance Win32_Process | "
                    "Select-Object Name,CommandLine | ConvertTo-Json -Compress",
                ]
            )
            if command_result is None or command_result.returncode != 0:
                return None
            try:
                payload = json.loads(command_result.stdout or "[]")
            except json.JSONDecodeError:
                return None
            processes = payload if isinstance(payload, list) else [payload]
            for process in processes:
                if not isinstance(process, dict):
                    continue
                command_line = str(
                    process.get("CommandLine")
                    or process.get("commandline")
                    or ""
                )
                for pattern in command_patterns:
                    try:
                        if re.search(pattern, command_line, flags=re.IGNORECASE):
                            return True
                    except re.error:
                        if pattern.casefold() in command_line.casefold():
                            return True
        return False
    return None


def pid_running(pid: object, *, platform_name: str | None = None) -> bool:
    try:
        numeric_pid = int(pid)
    except (TypeError, ValueError):
        return False
    if numeric_pid <= 0:
        return False
    if platform_key(platform_name) == "windows":
        result = _run_status(
            ["tasklist", "/FI", f"PID eq {numeric_pid}", "/FO", "CSV", "/NH"]
        )
        if result is None or result.returncode != 0:
            return True
        try:
            return any(
                len(row) > 1 and row[1].strip() == str(numeric_pid)
                for row in csv.reader(result.stdout.splitlines())
            )
        except csv.Error:
            return True
    try:
        os.kill(numeric_pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def macos_application_running(application_name: str) -> bool | None:
    if platform_key() != "macos":
        return None
    result = _run_status(
        ["osascript", "-e", f'application "{application_name}" is running']
    )
    if result is None or result.returncode != 0:
        return None
    return result.stdout.strip().casefold() == "true"


def application_has_visible_window(application_name: str) -> bool | None:
    """Best-effort window check; process/bridge lifecycle remains authoritative."""

    if platform_key() != "macos":
        return None
    script = f'''
tell application "System Events"
    repeat with processName in {{"{application_name}", "java"}}
        repeat with appProcess in (every process whose name is processName)
            repeat with appWindow in windows of appProcess
                try
                    set windowTitle to name of appWindow as text
                    if windowTitle contains "{application_name}" then return "true"
                end try
            end repeat
        end repeat
    end repeat
end tell
return "false"
'''
    result = _run_status(["osascript", "-e", script])
    if result is None or result.returncode != 0:
        return None
    return result.stdout.strip().casefold() == "true"


def zotero_executable_candidates(
    *,
    platform_name: str | None = None,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> list[Path]:
    environment = environ if environ is not None else os.environ
    user_home = (home or Path.home()).expanduser()
    current = platform_key(platform_name)
    candidates: list[Path] = []
    configured = str(environment.get("ZOTERO_APP_PATH") or "").strip()
    if configured:
        candidates.append(Path(configured).expanduser())
    if current == "macos":
        candidates.extend(
            [
                Path("/Applications/Zotero.app"),
                user_home / "Applications" / "Zotero.app",
            ]
        )
    elif current == "windows":
        for variable in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
            root = str(environment.get(variable) or "").strip()
            if not root:
                continue
            base = Path(root)
            candidates.append(base / "Zotero" / "zotero.exe")
            if variable == "LOCALAPPDATA":
                candidates.append(base / "Programs" / "Zotero" / "zotero.exe")
    elif current == "linux":
        for command in ("zotero", "org.zotero.Zotero", "zotero-snap"):
            executable = shutil.which(command)
            if executable:
                candidates.append(Path(executable))
        candidates.extend(
            [
                Path("/usr/bin/zotero"),
                Path("/opt/zotero/zotero"),
                user_home / "Zotero" / "zotero",
                user_home
                / ".local"
                / "share"
                / "flatpak"
                / "exports"
                / "bin"
                / "org.zotero.Zotero",
                Path("/var/lib/flatpak/exports/bin/org.zotero.Zotero"),
                Path("/snap/bin/zotero"),
                Path("/snap/bin/zotero-snap"),
            ]
        )
    return list(dict.fromkeys(candidates))


def resolve_zotero_application(
    *,
    platform_name: str | None = None,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> Path | None:
    for candidate in zotero_executable_candidates(
        platform_name=platform_name,
        environ=environ,
        home=home,
    ):
        if platform_key(platform_name) == "macos":
            if (candidate / "Contents" / "MacOS" / "zotero").is_file():
                return candidate.resolve()
        elif candidate.is_file():
            return candidate.resolve()
    return None


def launch_application(
    app_name: str,
    *,
    executable: str | Path | None = None,
    target: str | Path | None = None,
    arguments: Sequence[str] = (),
    new_instance: bool = False,
    platform_name: str | None = None,
) -> tuple[bool, str]:
    current = platform_key(platform_name)
    resolved_target = str(Path(target).expanduser().resolve()) if target is not None else ""
    executable_text = str(executable or "").strip()
    if current == "macos":
        command = ["open"]
        if new_instance:
            command.append("-n")
        command.extend(["-a", executable_text or app_name])
        if arguments:
            command.append("--args")
            command.extend(arguments)
        if resolved_target:
            command.append(resolved_target)
    else:
        if not executable_text:
            return False, f"Could not find {app_name}. Set its application path in .env."
        command = [executable_text, *arguments]
        if resolved_target:
            command.append(resolved_target)
    try:
        subprocess.Popen(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=current != "windows",
        )
    except OSError as error:
        return False, f"Could not open {app_name}: {error}"
    return True, " ".join(command)


def open_path(
    path: str | Path,
    *,
    application: str | Path | None = None,
    platform_name: str | None = None,
) -> tuple[bool, str]:
    current = platform_key(platform_name)
    target = str(Path(path).expanduser().resolve())
    if application:
        return launch_application(
            Path(str(application)).stem,
            executable=application,
            target=target,
            platform_name=current,
        )
    if current == "macos":
        command = ["open", target]
    elif current == "windows":
        command = ["cmd", "/c", "start", "", target]
    elif current == "linux":
        opener = shutil.which("xdg-open") or shutil.which("gio")
        if not opener:
            return False, "Could not find xdg-open or gio."
        command = (
            [opener, target]
            if Path(opener).name != "gio"
            else [opener, "open", target]
        )
    else:
        return False, f"Unsupported desktop platform: {current}"
    try:
        subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as error:
        return False, f"Could not open {target}: {error}"
    return True, " ".join(command)


def open_url(url: str) -> tuple[bool, str]:
    try:
        opened = webbrowser.open(url, new=2)
    except (OSError, webbrowser.Error) as error:
        return False, f"Could not open URL: {error}"
    return (True, url) if opened else (False, "The system browser did not accept the URL.")


def choose_file(title: str, filetypes: Sequence[tuple[str, str]]) -> Path | None:
    """Use a native file dialog when available; return None when unavailable."""

    current = platform_key()
    escaped_title = title.replace('"', "'")
    if current == "macos":
        script = (
            f'POSIX path of (choose file with prompt "{escaped_title}" '
            'of type {"com.adobe.pdf", "pdf"})'
        )
        result = _run_status(["osascript", "-e", script], timeout=120)
        if result is not None and result.returncode == 0 and result.stdout.strip():
            return Path(result.stdout.strip()).expanduser()
    elif current == "windows":
        filters = "|".join(f"{label}|{pattern}" for label, pattern in filetypes)
        script = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$d=New-Object System.Windows.Forms.OpenFileDialog; "
            f'$d.Title="{escaped_title}"; $d.Filter="{filters}"; '
            "if($d.ShowDialog() -eq 'OK'){Write-Output $d.FileName}"
        )
        result = _run_status(
            ["powershell", "-NoProfile", "-Command", script], timeout=120
        )
        if result is not None and result.returncode == 0 and result.stdout.strip():
            return Path(result.stdout.strip()).expanduser()
    elif current == "linux":
        zenity = shutil.which("zenity")
        kdialog = shutil.which("kdialog")
        if zenity:
            patterns = " ".join(pattern for _, pattern in filetypes)
            result = _run_status(
                [
                    zenity,
                    "--file-selection",
                    f"--title={title}",
                    f"--file-filter={patterns}",
                ],
                timeout=120,
            )
        elif kdialog:
            patterns = " ".join(pattern for _, pattern in filetypes)
            result = _run_status(
                [kdialog, "--getopenfilename", str(Path.home()), patterns],
                timeout=120,
            )
        else:
            result = None
        if result is not None and result.returncode == 0 and result.stdout.strip():
            return Path(result.stdout.strip()).expanduser()

    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.update()
        selected = filedialog.askopenfilename(title=title, filetypes=list(filetypes))
        root.destroy()
    except Exception:  # Native dialog support is optional on minimal Python installs.
        return None
    return Path(selected).expanduser() if selected else None
