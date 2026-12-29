"""Per-session research logs for Literature-review and Gephi case studies."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4


ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
SNAPSHOT_EXTENSIONS = {
    ".bib",
    ".csl",
    ".csv",
    ".docx",
    ".gexf",
    ".graphml",
    ".html",
    ".json",
    ".md",
    ".png",
    ".svg",
    ".tex",
    ".txt",
}
MAX_SNAPSHOT_BYTES = 20 * 1024 * 1024
MAX_HASH_BYTES = 100 * 1024 * 1024


def now() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def clean_terminal_text(value: Any) -> str:
    text = ANSI_RE.sub("", str(value or ""))
    return "\n".join(line.rstrip() for line in text.splitlines()).strip()


def initialize_session_log(
    session_dir: Path,
    *,
    case: str,
    session_id: str,
    started_at: str,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    session_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = session_dir / "session-log.json"
    existing = read_json(manifest_path)
    if existing:
        return existing
    manifest = {
        "schema_version": 1,
        "case": case,
        "session_id": session_id,
        "status": "active",
        "started_at": started_at or now(),
        "ended_at": "",
        "finalization_reason": "",
        "metadata": metadata or {},
        "files": {
            "chat_history": "chat-history.jsonl",
            "artifacts": "artifacts.json",
            "readback_context": "readback-context.json",
        },
    }
    write_json(manifest_path, manifest)
    (session_dir / "chat-history.jsonl").touch(exist_ok=True)
    write_json(session_dir / "artifacts.json", {"artifacts": []})
    write_json(session_dir / "readback-context.json", {})
    return manifest


def append_chat_turn(
    session_dir: Path,
    *,
    user_text: str,
    assistant_text: str,
    started_at: str,
    ended_at: str | None = None,
    allow_finalized: bool = False,
) -> bool:
    manifest = read_json(session_dir / "session-log.json")
    if not manifest or (
        manifest.get("status") == "finalized" and not allow_finalized
    ):
        return False
    record = {
        "turn_id": f"T-{uuid4().hex[:12]}",
        "started_at": started_at,
        "ended_at": ended_at or now(),
        "user": {"role": "user", "content": clean_terminal_text(user_text)},
        "assistant": {
            "role": "assistant",
            "content": clean_terminal_text(assistant_text),
        },
    }
    path = session_dir / "chat-history.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return True


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def candidate_paths(value: Any, trail: tuple[str, ...] = ()) -> Iterable[tuple[str, Path]]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield from candidate_paths(item, (*trail, str(key)))
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            yield from candidate_paths(item, (*trail, str(index)))
        return
    if not isinstance(value, str) or not value.strip():
        return
    key = trail[-1].lower() if trail else ""
    path_marker = any(
        marker in key
        for marker in ("path", "output", "artifact", "bibliography", "audit")
    )
    if not path_marker:
        return
    path = Path(value).expanduser()
    if path.exists() and path.is_file():
        yield ".".join(trail), path.resolve()


def artifact_index(
    session_dir: Path,
    sources: Iterable[Any],
) -> dict[str, Any]:
    prior = read_json(session_dir / "artifacts.json")
    prior_by_path = {
        str(item.get("source_path") or ""): item
        for item in prior.get("artifacts", []) or []
        if isinstance(item, dict)
    }
    discovered: dict[str, dict[str, Any]] = dict(prior_by_path)
    snapshot_dir = session_dir / "artifacts"
    for source in sources:
        for role, path in candidate_paths(source):
            source_path = str(path)
            try:
                stat = path.stat()
                size = stat.st_size
            except OSError:
                continue
            previous = prior_by_path.get(source_path) or {}
            if (
                previous.get("size_bytes") == size
                and previous.get("modified_ns") == stat.st_mtime_ns
            ):
                discovered[source_path] = {**previous, "role": role}
                continue
            digest = file_sha256(path) if size <= MAX_HASH_BYTES else ""
            fingerprint = digest or hashlib.sha256(
                f"{source_path}:{size}:{stat.st_mtime_ns}".encode("utf-8")
            ).hexdigest()
            record = {
                "artifact_id": f"A-{fingerprint[:12]}",
                "role": role,
                "name": path.name,
                "source_path": source_path,
                "size_bytes": size,
                "modified_ns": stat.st_mtime_ns,
                "sha256": digest,
                "snapshot_path": "",
            }
            inside_session = session_dir == path.parent or session_dir in path.parents
            if (
                not inside_session
                and path.suffix.lower() in SNAPSHOT_EXTENSIONS
                and size <= MAX_SNAPSHOT_BYTES
            ):
                snapshot_dir.mkdir(parents=True, exist_ok=True)
                destination = snapshot_dir / f"{fingerprint[:10]}-{path.name}"
                if not destination.exists():
                    shutil.copy2(path, destination)
                record["snapshot_path"] = str(destination.relative_to(session_dir))
            discovered[source_path] = record
    payload = {
        "updated_at": now(),
        "artifacts": sorted(
            discovered.values(),
            key=lambda item: (str(item.get("role") or ""), str(item.get("name") or "")),
        ),
    }
    write_json(session_dir / "artifacts.json", payload)
    return payload


def sync_literature_session_log(
    review: dict[str, Any],
    *,
    sessions_root: Path,
) -> Path:
    session_id = str(review.get("review_id") or "")
    if not session_id:
        raise ValueError("Literature-review session has no review_id")
    session_dir = sessions_root / session_id
    manifest = initialize_session_log(
        session_dir,
        case="literature_review",
        session_id=session_id,
        started_at=str(review.get("created_at") or now()),
        metadata={"topic": review.get("topic"), "prompt": review.get("prompt")},
    )
    readback = {
        "updated_at": now(),
        "task_state": review.get("task_state") or {},
        "search_sessions": review.get("search_sessions") or [],
        "papers": [
            {
                "id": paper.get("id"),
                "title": paper.get("title"),
                "reading_status": paper.get("reading_status"),
                "judgment": paper.get("status"),
                "annotation_count": len(paper.get("annotations") or []),
                "annotations": paper.get("annotations") or [],
                "provenance": paper.get("provenance") or [],
            }
            for paper in review.get("papers", []) or []
            if isinstance(paper, dict)
        ],
        "semantic_observations": review.get("semantic_observations") or [],
        "interaction_episodes": review.get("interaction_episodes") or [],
        "grounding_selections": review.get("grounding_selections") or [],
        "evidence_checkpoints": review.get("evidence_checkpoints") or [],
        "grounding_corrections": review.get("grounding_corrections") or [],
        "common_ground_state": review.get("common_ground_state") or {},
        "common_ground_versions": review.get("common_ground_versions") or [],
        "evidence_packages": review.get("evidence_packages") or [],
        "grounding_pipeline_runs": review.get("grounding_pipeline_runs") or [],
    }
    write_json(session_dir / "readback-context.json", readback)
    artifact_index(
        session_dir,
        [
            review.get("grounding_selections") or [],
            review.get("evidence_checkpoints") or [],
            review.get("search_sessions") or [],
        ],
    )
    status = str(review.get("session_status") or "active")
    if status == "finalized":
        manifest.update(
            {
                "status": "finalized",
                "ended_at": str(review.get("finalized_at") or now()),
                "finalization_reason": str(review.get("finalization_reason") or ""),
            }
        )
    write_json(session_dir / "session-log.json", manifest)
    return session_dir


def sync_gephi_session_log(session: dict[str, Any]) -> Path:
    session_id = str(session.get("session_id") or "")
    session_dir = Path(str(session.get("session_dir") or ""))
    if not session_id or str(session_dir) in {"", "."}:
        raise ValueError("Gephi session has no session directory")
    manifest = initialize_session_log(
        session_dir,
        case="gephi",
        session_id=session_id,
        started_at=str(session.get("created_at") or now()),
        metadata={
            "target": session.get("target"),
            "note": session.get("note"),
            "dataset": session.get("dataset") or {},
        },
    )
    readback = {
        "updated_at": now(),
        "task_state": session.get("task_state") or {},
        "dataset": session.get("dataset") or {},
        "summary": session.get("summary") or {},
        "semantic_observations": session.get("semantic_observations") or [],
        "interaction_episodes": session.get("interaction_episodes") or [],
        "history_context": session.get("history_context") or {},
        "transfer_plan": session.get("transfer_plan") or {},
        "procedure_state": session.get("procedure_state") or {},
        "grounding_corrections": session.get("grounding_corrections") or [],
        "grounded_conversation": session.get("grounded_conversation") or [],
        "capture_validation": session.get("capture_validation") or {},
        "common_ground_state": session.get("common_ground_state") or {},
        "common_ground_versions": session.get("common_ground_versions") or [],
        "evidence_packages": session.get("evidence_packages") or [],
        "grounding_pipeline_runs": session.get("grounding_pipeline_runs") or [],
    }
    write_json(session_dir / "readback-context.json", readback)
    artifact_index(
        session_dir,
        [
            session.get("generated_artifact") or {},
            session.get("diff") or {},
            session.get("transfer_plan") or {},
            session,
        ],
    )
    finalized = bool(session.get("finalized")) or str(
        session.get("capture_status") or ""
    ) == "finalized"
    if finalized:
        manifest.update(
            {
                "status": "finalized",
                "ended_at": str(session.get("finalized_at") or now()),
                "finalization_reason": str(session.get("completion_reason") or ""),
            }
        )
    write_json(session_dir / "session-log.json", manifest)
    return session_dir
