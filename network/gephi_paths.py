"""Cross-platform path discovery for the Gephi integration."""

from __future__ import annotations

import os
import platform
import re
import shutil
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Mapping

from core.platform_runtime import platform_key, user_config_root


GEPHI_APP_ENV = "GEPHI_APP_PATH"
GEPHI_USERDIR_ENV = "GEPHI_USERDIR"
GEPHI_BRIDGE_CONFIG_ENV = "BORROWED_SURFACE_GEPHI_CONFIG"
GEPHI_BRIDGE_VERSION = "0.37"
SUPPORTED_GEPHI_VERSION = "0.11.2"
GEPHI_VISUALIZATION_API_JAR = Path(
    "gephi/modules/org-gephi-visualization-api.jar"
)
REQUIRED_GEPHI_VISUALIZATION_CLASSES = (
    "org/gephi/visualization/api/EdgeColorMode.class",
    "org/gephi/visualization/api/LabelColorMode.class",
    "org/gephi/visualization/api/LabelSizeMode.class",
    "org/gephi/visualization/api/VisualizationEvent.class",
    "org/gephi/visualization/api/VisualizationEventListener.class",
    "org/gephi/visualization/api/VisualizationModel.class",
)


def _macos_app_bundle(path: str | Path) -> Path | None:
    candidate = Path(path).expanduser()
    if candidate.name == "gephi" and candidate.parent.name == "Resources":
        candidate = candidate.parents[2]
    if candidate.suffix.casefold() != ".app":
        return None
    runtime = candidate / "Contents" / "Resources" / "gephi"
    return candidate.resolve() if runtime.is_dir() else None


def _installation_root(path: str | Path, platform_name: str | None = None) -> Path | None:
    candidate = Path(path).expanduser()
    current = platform_key(platform_name)
    if current == "macos":
        return _macos_app_bundle(candidate)
    if candidate.is_file():
        candidate = candidate.resolve()
        candidate = candidate.parent.parent if candidate.parent.name == "bin" else candidate.parent
    if (candidate / "platform").is_dir() and (candidate / "gephi").is_dir():
        return candidate.resolve()
    if current == "windows" and any((candidate / "bin" / name).is_file() for name in ("gephi64.exe", "gephi.exe")):
        return candidate.resolve()
    if current == "linux" and (candidate / "bin" / "gephi").is_file():
        return candidate.resolve()
    return None


def gephi_app_candidates(
    *,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
    system_applications: Path = Path("/Applications"),
    platform_name: str | None = None,
) -> list[Path]:
    environment = environ if environ is not None else os.environ
    user_home = (home or Path.home()).expanduser()
    candidates: list[Path] = []
    configured = str(environment.get(GEPHI_APP_ENV) or "").strip()
    if configured:
        candidates.append(Path(configured))
    current = platform_key(platform_name)
    if current == "macos":
        for parent in (system_applications, user_home / "Applications"):
            candidates.append(parent / "Gephi.app")
            if parent.exists():
                candidates.extend(sorted(parent.glob("Gephi*.app")))
    elif current == "windows":
        for variable in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
            root = str(environment.get(variable) or "").strip()
            if root:
                parent = Path(root)
                candidates.extend([parent / "Gephi", parent / "Programs" / "Gephi"])
                if parent.exists():
                    candidates.extend(sorted(parent.glob("Gephi*")))
                    programs = parent / "Programs"
                    if programs.exists():
                        candidates.extend(sorted(programs.glob("Gephi*")))
    elif current == "linux":
        executable = shutil.which("gephi")
        if executable:
            candidates.append(Path(executable))
        candidates.extend(
            [
                Path("/opt/gephi"),
                Path("/usr/share/gephi"),
                Path("/usr/local/share/gephi"),
                user_home / "gephi",
                user_home / "Gephi",
            ]
        )
        for parent in (Path("/opt"), user_home):
            if parent.exists():
                candidates.extend(sorted(parent.glob("[Gg]ephi*")))
    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate.expanduser())
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique


def resolve_gephi_app(
    explicit: str | Path | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
    system_applications: Path = Path("/Applications"),
    platform_name: str | None = None,
) -> Path | None:
    if explicit:
        return _installation_root(explicit, platform_name or platform.system())
    for candidate in gephi_app_candidates(
        environ=environ,
        home=home,
        system_applications=system_applications,
        platform_name=platform_name,
    ):
        installation = _installation_root(candidate, platform_name or platform.system())
        if installation is not None:
            return installation
    return None


def gephi_runtime_root(app: str | Path, *, platform_name: str | None = None) -> Path:
    installation = _installation_root(app, platform_name or platform.system())
    if installation is None:
        raise ValueError(f"Not a usable Gephi installation: {app}")
    if installation.suffix.casefold() == ".app":
        return (installation / "Contents" / "Resources" / "gephi").resolve()
    return installation.resolve()


def gephi_api_compatibility(
    app: str | Path,
    *,
    platform_name: str | None = None,
) -> dict[str, object]:
    """Verify the installed Gephi modules expose the bridge's required API."""
    try:
        runtime = gephi_runtime_root(app, platform_name=platform_name)
    except ValueError as error:
        return {
            "ok": False,
            "status": "invalid_installation",
            "version": "",
            "reason": str(error),
        }
    api_jar = runtime / GEPHI_VISUALIZATION_API_JAR
    if not api_jar.is_file():
        return {
            "ok": False,
            "status": "missing_visualization_api",
            "version": "",
            "reason": (
                f"The selected Gephi installation is incomplete: {api_jar} "
                "is missing."
            ),
        }
    try:
        with zipfile.ZipFile(api_jar) as archive:
            entries = set(archive.namelist())
            manifest = archive.read("META-INF/MANIFEST.MF").decode(
                "utf-8", errors="replace"
            )
    except (OSError, KeyError, zipfile.BadZipFile) as error:
        return {
            "ok": False,
            "status": "unreadable_visualization_api",
            "version": "",
            "reason": f"The selected Gephi visualization API cannot be read: {error}",
        }
    match = re.search(
        r"^OpenIDE-Module-Specification-Version:\s*(\S+)",
        manifest,
        flags=re.MULTILINE,
    )
    version = match.group(1).strip() if match else ""
    if version != SUPPORTED_GEPHI_VERSION:
        detected = version or "unknown"
        return {
            "ok": False,
            "status": "unsupported_version",
            "version": version,
            "reason": (
                f"Gephi {SUPPORTED_GEPHI_VERSION} is required; the selected "
                f"installation provides visualization API {detected}."
            ),
        }
    missing_classes = [
        class_name
        for class_name in REQUIRED_GEPHI_VISUALIZATION_CLASSES
        if class_name not in entries
    ]
    if missing_classes:
        return {
            "ok": False,
            "status": "incompatible_visualization_api",
            "version": version,
            "missing_classes": missing_classes,
            "reason": (
                f"The selected Gephi {version} installation has an incompatible "
                f"visualization API ({len(missing_classes)} required bridge "
                "classes are missing)."
            ),
        }
    return {
        "ok": True,
        "status": "compatible",
        "version": version,
        "api_jar": api_jar,
    }


def gephi_executable(app: str | Path, *, platform_name: str | None = None) -> Path:
    current = platform_key(platform_name)
    installation = _installation_root(app, platform_name or platform.system())
    if installation is None:
        raise ValueError(f"Not a usable Gephi installation: {app}")
    if current == "macos":
        return installation
    names = ("gephi64.exe", "gephi.exe") if current == "windows" else ("gephi",)
    for name in names:
        candidate = installation / "bin" / name
        if candidate.is_file():
            return candidate.resolve()
    raise ValueError(f"Could not find the Gephi launcher under {installation / 'bin'}")


def resolve_gephi_userdir(
    explicit: str | Path | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
    platform_name: str | None = None,
) -> Path:
    environment = environ if environ is not None else os.environ
    configured = explicit or str(environment.get(GEPHI_USERDIR_ENV) or "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    user_home = (home or Path.home()).expanduser()
    current = platform_key(platform_name)
    if current == "macos":
        base = user_home / "Library" / "Application Support" / "gephi"
    elif current == "windows":
        appdata = str(environment.get("APPDATA") or "").strip()
        base = (Path(appdata) if appdata else user_home / "AppData" / "Roaming") / ".gephi"
    else:
        base = user_home / ".gephi"
    return (base / "0.11").resolve()


def gephi_bridge_module_paths(userdir: str | Path) -> tuple[Path, Path]:
    root = Path(userdir).expanduser().resolve()
    return (
        root / "modules" / "org-borrowedsurface-gephi-bridge.jar",
        root
        / "config"
        / "Modules"
        / "org-borrowedsurface-gephi-bridge.xml",
    )


def gephi_bridge_version(path: str | Path) -> str:
    jar_path = Path(path).expanduser()
    if not jar_path.is_file():
        return ""
    try:
        with zipfile.ZipFile(jar_path) as archive:
            manifest = archive.read("META-INF/MANIFEST.MF").decode(
                "utf-8", errors="replace"
            )
    except (OSError, KeyError, zipfile.BadZipFile):
        return ""
    match = re.search(
        r"^OpenIDE-Module-Specification-Version:\s*(\S+)",
        manifest,
        flags=re.MULTILINE,
    )
    return match.group(1).strip() if match else ""


def _gephi_module_parameters(config_text: str) -> dict[str, str]:
    if not config_text.strip():
        return {}
    try:
        root = ET.fromstring(config_text)
    except ET.ParseError:
        return {}
    return {
        str(element.get("name") or "").strip(): str(element.text or "").strip()
        for element in root.findall(".//param")
        if str(element.get("name") or "").strip()
    }


def write_gephi_bridge_module_config(
    userdir: str | Path,
) -> Path:
    """Write the NetBeans module state used by the active Gephi profile."""
    _, config_path = gephi_bridge_module_paths(userdir)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    content = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE module PUBLIC "-//NetBeans//DTD Module Status 1.0//EN"
                        "http://www.netbeans.org/dtds/module-status-1_0.dtd">
<module name="org.borrowedsurface.gephi.bridge">
    <param name="autoload">false</param>
    <param name="eager">false</param>
    <param name="enabled">true</param>
    <param name="jar">modules/org-borrowedsurface-gephi-bridge.jar</param>
    <param name="reloadable">false</param>
    <param name="specversion">{GEPHI_BRIDGE_VERSION}</param>
</module>
"""
    temporary = config_path.with_suffix(config_path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(config_path)
    return config_path


def gephi_bridge_installation_status(
    *,
    userdir: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
    platform_name: str | None = None,
) -> dict[str, object]:
    resolved_userdir = (
        Path(userdir).expanduser().resolve()
        if userdir is not None
        else resolve_gephi_userdir(
            environ=environ,
            home=home,
            platform_name=platform_name,
        )
    )
    jar_path, config_path = gephi_bridge_module_paths(resolved_userdir)
    missing = [str(path) for path in (jar_path, config_path) if not path.is_file()]
    installed_version = gephi_bridge_version(jar_path)
    config_text = ""
    if config_path.is_file():
        try:
            config_text = config_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            config_text = ""
    parameters = _gephi_module_parameters(config_text)
    enabled = parameters.get("enabled", "").casefold() == "true"
    configured_version = parameters.get("specversion", "")
    configured_jar = parameters.get("jar", "")
    if missing:
        status = "missing"
        reason = "The Gephi bridge is not installed in the active Gephi profile."
    elif installed_version != GEPHI_BRIDGE_VERSION:
        status = "stale"
        detected = installed_version or "unknown"
        reason = (
            f"Gephi bridge {detected} is installed; "
            f"version {GEPHI_BRIDGE_VERSION} is required."
        )
    elif (
        not enabled
        or configured_jar != "modules/org-borrowedsurface-gephi-bridge.jar"
        or (
            configured_version
            and configured_version != GEPHI_BRIDGE_VERSION
        )
    ):
        status = "disabled_or_stale_config"
        reason = "The Gephi bridge module configuration is disabled or outdated."
    else:
        status = "ready"
        reason = "The required Gephi bridge is installed and enabled."
    return {
        "ok": status == "ready",
        "status": status,
        "reason": reason,
        "required_version": GEPHI_BRIDGE_VERSION,
        "installed_version": installed_version,
        "configured_version": configured_version,
        "enabled": enabled,
        "userdir": str(resolved_userdir),
        "jar_path": str(jar_path),
        "config_path": str(config_path),
        "missing": missing,
    }


def repair_gephi_bridge_module_config(
    *,
    userdir: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
    platform_name: str | None = None,
) -> dict[str, object]:
    """Repair only module state when the installed bridge JAR is current."""
    status = gephi_bridge_installation_status(
        userdir=userdir,
        environ=environ,
        home=home,
        platform_name=platform_name,
    )
    jar_path = Path(str(status.get("jar_path") or ""))
    if (
        not jar_path.is_file()
        or status.get("installed_version") != GEPHI_BRIDGE_VERSION
    ):
        return status
    try:
        write_gephi_bridge_module_config(str(status["userdir"]))
    except OSError as error:
        return {
            **status,
            "repair_attempted": True,
            "repair_error": str(error),
        }
    repaired = gephi_bridge_installation_status(
        userdir=str(status["userdir"]),
        environ=environ,
        home=home,
        platform_name=platform_name,
    )
    return {
        **repaired,
        "repair_attempted": True,
        "auto_repaired": bool(repaired.get("ok")),
    }


def gephi_bridge_config_path(
    explicit: str | Path | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
    platform_name: str | None = None,
) -> Path:
    environment = environ if environ is not None else os.environ
    configured = explicit or str(
        environment.get(GEPHI_BRIDGE_CONFIG_ENV) or ""
    ).strip()
    if configured:
        return Path(configured).expanduser().resolve()
    return (
        user_config_root(
            platform_name=platform_name,
            environ=environment,
            home=home,
        )
        / "BorrowedSurface"
        / "gephi-bridge.properties"
    ).resolve()


def write_gephi_bridge_config(
    project_root: str | Path,
    *,
    config_path: str | Path | None = None,
    events_path: str | Path | None = None,
    commands_path: str | Path | None = None,
) -> dict[str, Path]:
    root = Path(project_root).expanduser().resolve()
    events = Path(events_path).expanduser().resolve() if events_path else (
        root
        / ".project_cli"
        / "interactions"
        / "gephi"
        / "gephi-bridge-events.jsonl"
    )
    commands = (
        Path(commands_path).expanduser().resolve()
        if commands_path
        else events.with_name("bridge-commands.jsonl")
    )
    config = gephi_bridge_config_path(config_path)
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        f"events={_java_property_path(events)}\n"
        f"commands={_java_property_path(commands)}\n",
        encoding="utf-8",
    )
    return {"config": config, "events": events, "commands": commands}


def _java_property_path(path: str | Path) -> str:
    """Use separators that Java Properties will not consume as escapes."""
    return str(path).replace("\\", "/")
