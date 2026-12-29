"""Zotero bridges for literature review workflows.

The SQLite bridge reads saved Zotero state. The live bridge reads JSONL events
written by the companion Zotero plugin while the user interacts with Zotero.
"""

from __future__ import annotations

import html
import json
import os
import platform
import re
import shutil
import sqlite3
import tempfile
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

from core.platform_runtime import platform_key


ZOTERO_BRIDGE_DIR = Path(".project_cli") / "interactions" / "literature_review" / "zotero"
ZOTERO_BRIDGE_EVENTS = ZOTERO_BRIDGE_DIR / "zotero-bridge-events.jsonl"
ZOTERO_LIVE_EVENTS = ZOTERO_BRIDGE_DIR / "zotero-live-events.jsonl"
ZOTERO_IMPORT_REQUESTS = ZOTERO_BRIDGE_DIR / "zotero-import-requests.jsonl"
ZOTERO_IMPORT_INBOX = ZOTERO_BRIDGE_DIR / "import-inbox"
ZOTERO_PLUGIN_ID = "borrowed-surface-zotero-bridge@project-cli"
ZOTERO_COLLECTION_BRIDGE_VERSION = (0, 1, 2)
ZOTERO_AUTOMATIC_IMPORT_BRIDGE_VERSION = (0, 1, 18)


PAPER_ITEM_TYPES = {
    "journalArticle",
    "conferencePaper",
    "preprint",
    # Zotero's BibTeX translator imports @misc records (including many arXiv
    # entries) as document items.
    "document",
    "book",
    "bookSection",
    "thesis",
    "report",
    "manuscript",
    "webpage",
}


def now() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def append_event(event: dict[str, Any]) -> None:
    ZOTERO_BRIDGE_EVENTS.parent.mkdir(parents=True, exist_ok=True)
    with ZOTERO_BRIDGE_EVENTS.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"timestamp": now(), **event}, ensure_ascii=True) + "\n")


def append_import_request(event: dict[str, Any]) -> None:
    ZOTERO_IMPORT_REQUESTS.parent.mkdir(parents=True, exist_ok=True)
    with ZOTERO_IMPORT_REQUESTS.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"timestamp": now(), **event}, ensure_ascii=True) + "\n")


def clear_import_requests() -> None:
    ZOTERO_IMPORT_REQUESTS.parent.mkdir(parents=True, exist_ok=True)
    ZOTERO_IMPORT_REQUESTS.write_text("", encoding="utf-8")


def queue_pdf_import_request(
    collection_name: str,
    paper: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Queue one verified local PDF for metadata-aware Zotero import."""
    pdf_path = Path(str(paper.get("local_pdf_path") or "")).expanduser()
    try:
        with pdf_path.open("rb") as handle:
            has_pdf_signature = b"%PDF-" in handle.read(1024)
    except OSError:
        has_pdf_signature = False
    title = str(paper.get("title") or "").strip()
    if not collection_name.strip() or not title or not has_pdf_signature:
        return None
    authors = paper.get("authors") or []
    if isinstance(authors, str):
        authors = [value.strip() for value in authors.split(" and ") if value.strip()]
    item_type = str(paper.get("item_type") or "journalArticle")
    if item_type not in PAPER_ITEM_TYPES:
        item_type = "journalArticle"
    request = {
        "type": "import_pdf",
        "request_id": f"pdf-import-{uuid4().hex[:12]}",
        "collection_name": collection_name.strip(),
        "create_collection": True,
        "paper_id": str(paper.get("id") or ""),
        "path": str(pdf_path.resolve()),
        "item_type": item_type,
        "title": title,
        "authors": [str(author).strip() for author in authors if str(author).strip()],
        "year": str(paper.get("year") or ""),
        "venue": str(paper.get("venue") or ""),
        "url": str(paper.get("url") or paper.get("pdf_url") or ""),
        "doi": str(paper.get("doi") or ""),
        "abstract": str(paper.get("abstract") or ""),
        "arxiv_id": str(paper.get("arxiv_id") or ""),
    }
    append_import_request(request)
    return request


def queue_collection_membership_request(
    collection_name: str,
    items: list[dict[str, Any]],
    *,
    create_if_missing: bool = False,
    minimum_collection_items: int = 0,
    settle_seconds: float = 0.0,
) -> dict[str, Any] | None:
    item_ids = list(
        dict.fromkeys(
            int(item["zotero_item_id"])
            for item in items
            if str(item.get("zotero_item_id") or "").isdigit()
        )
    )
    item_keys = list(
        dict.fromkeys(
            str(item.get("zotero_key") or "")
            for item in items
            if str(item.get("zotero_key") or "")
        )
    )
    if not collection_name.strip() or not (item_ids or item_keys):
        return None
    request = {
        "type": "add_items_to_collection",
        "request_id": f"collection-membership-{uuid4().hex[:12]}",
        "collection_name": collection_name.strip(),
        "item_ids": item_ids,
        "item_keys": item_keys,
        "paper_ids": list(
            dict.fromkeys(
                str(item.get("paper_id") or "")
                for item in items
                if str(item.get("paper_id") or "")
            )
        ),
        "create_if_missing": bool(create_if_missing),
        "minimum_collection_items": max(0, int(minimum_collection_items)),
        "settle_seconds": max(0.0, float(settle_seconds)),
    }
    append_import_request(request)
    return request


def live_bridge_paths() -> dict[str, str]:
    ZOTERO_BRIDGE_DIR.mkdir(parents=True, exist_ok=True)
    ZOTERO_IMPORT_INBOX.mkdir(parents=True, exist_ok=True)
    return {
        "events": str(ZOTERO_LIVE_EVENTS.resolve()),
        "import_requests": str(ZOTERO_IMPORT_REQUESTS.resolve()),
        "import_inbox": str(ZOTERO_IMPORT_INBOX.resolve()),
    }


def zotero_profile_roots(
    *,
    platform_name: str | None = None,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> list[Path]:
    environment = environ if environ is not None else os.environ
    user_home = (home or Path.home()).expanduser()
    configured = str(environment.get("ZOTERO_PROFILE_DIR") or "").strip()
    roots = [Path(configured).expanduser()] if configured else []
    current = platform_key(platform_name or platform.system())
    if current == "macos":
        roots.append(user_home / "Library" / "Application Support" / "Zotero" / "Profiles")
    elif current == "windows":
        appdata = str(environment.get("APPDATA") or "").strip()
        roaming = Path(appdata) if appdata else user_home / "AppData" / "Roaming"
        roots.append(roaming / "Zotero" / "Zotero" / "Profiles")
    elif current == "linux":
        roots.extend(
            [
                user_home / ".zotero" / "zotero",
                user_home
                / ".var"
                / "app"
                / "org.zotero.Zotero"
                / ".zotero"
                / "zotero",
                user_home
                / ".var"
                / "app"
                / "org.zotero.Zotero"
                / "config"
                / "zotero"
                / "zotero",
                user_home
                / "snap"
                / "zotero-snap"
                / "common"
                / ".zotero"
                / "zotero",
                user_home
                / "snap"
                / "zotero"
                / "common"
                / ".zotero"
                / "zotero",
            ]
        )
    return list(dict.fromkeys(root.resolve() for root in roots))


def candidate_zotero_db_paths(
    *,
    platform_name: str | None = None,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> list[Path]:
    environment = environ if environ is not None else os.environ
    user_home = (home or Path.home()).expanduser()
    configured = str(environment.get("ZOTERO_DATA_DIR") or "").strip()
    paths = [Path(configured).expanduser() / "zotero.sqlite"] if configured else []
    for profile in candidate_zotero_profile_dirs_for(
        platform_name=platform_name,
        environ=environment,
        home=user_home,
    ):
        custom_data_dir = zotero_profile_data_directory(profile)
        if custom_data_dir is not None:
            paths.append(custom_data_dir / "zotero.sqlite")
    paths.append(user_home / "Zotero" / "zotero.sqlite")
    for profiles in zotero_profile_roots(
        platform_name=platform_name,
        environ=environment,
        home=user_home,
    ):
        if profiles.is_dir() and (profiles / "prefs.js").is_file():
            paths.append(profiles / "zotero" / "zotero.sqlite")
        elif profiles.exists():
            paths.extend(sorted(profiles.glob("*/zotero/zotero.sqlite")))
    return list(dict.fromkeys(path.resolve() for path in paths))


def candidate_zotero_profile_dirs_for(
    *,
    platform_name: str | None = None,
    environ: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> list[Path]:
    profiles: list[Path] = []
    for root in zotero_profile_roots(
        platform_name=platform_name,
        environ=environ,
        home=home,
    ):
        if root.is_dir() and (root / "prefs.js").is_file():
            profiles.append(root)
        elif root.exists():
            profiles.extend(
                path
                for path in sorted(root.iterdir())
                if path.is_dir() and (path / "prefs.js").is_file()
            )
    return list(dict.fromkeys(profile.resolve() for profile in profiles))


def zotero_profile_data_directory(profile: Path) -> Path | None:
    """Read Zotero's configured data directory without evaluating prefs.js."""

    try:
        preferences = (profile / "prefs.js").read_text(encoding="utf-8")
    except OSError:
        return None
    match = re.search(
        r'user_pref\(\s*"extensions\.zotero\.dataDir"\s*,\s*("(?:\\.|[^"\\])*")\s*\)\s*;',
        preferences,
    )
    if not match:
        return None
    try:
        value = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None
    value = str(value or "").strip()
    return Path(value).expanduser().resolve() if value else None


def find_zotero_database(explicit: str | Path | None = None) -> Path | None:
    if explicit:
        path = Path(explicit).expanduser()
        return path if path.exists() else None
    for path in candidate_zotero_db_paths():
        if path.exists():
            return path
    return None


def copy_database(db_path: Path) -> Path:
    """Create a transactionally consistent snapshot, including WAL contents."""
    ZOTERO_BRIDGE_DIR.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix="zotero-bridge-", dir=str(ZOTERO_BRIDGE_DIR)))
    copied = temp_dir / "zotero.sqlite"
    source_uri = db_path.expanduser().resolve().as_uri() + "?mode=ro"
    source: sqlite3.Connection | None = None
    destination: sqlite3.Connection | None = None
    try:
        source = sqlite3.connect(source_uri, uri=True, timeout=1)
        source.execute("PRAGMA busy_timeout=1000")
        destination = sqlite3.connect(str(copied))
        busy_started_at: float | None = None

        def stop_if_busy_too_long(
            status: int,
            _remaining: int,
            _total: int,
        ) -> None:
            nonlocal busy_started_at
            if status not in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}:
                busy_started_at = None
                return
            current = time.monotonic()
            if busy_started_at is None:
                busy_started_at = current
                return
            if current - busy_started_at >= 5.0:
                raise TimeoutError(
                    "Zotero database snapshot remained locked for more than 5 seconds"
                )

        source.backup(
            destination,
            pages=256,
            progress=stop_if_busy_too_long,
            sleep=0.05,
        )
    except Exception:
        if destination is not None:
            destination.close()
            destination = None
        if source is not None:
            source.close()
            source = None
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    finally:
        if destination is not None:
            destination.close()
        if source is not None:
            source.close()
    return copied


def connect_readonly_copy(db_path: Path) -> tuple[sqlite3.Connection, Path]:
    copied = copy_database(db_path)
    conn = sqlite3.connect(str(copied))
    conn.row_factory = sqlite3.Row
    return conn, copied.parent


def connect_readonly_database(db_path: Path) -> sqlite3.Connection:
    """Open a consistent read transaction without copying the whole library."""
    source_uri = db_path.expanduser().resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(source_uri, uri=True, timeout=1)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    conn.execute("PRAGMA busy_timeout=1000")
    conn.execute("BEGIN")
    return conn


def cleanup_zotero_temp_copies() -> dict[str, Any]:
    ZOTERO_BRIDGE_DIR.mkdir(parents=True, exist_ok=True)
    removed: list[str] = []
    errors: list[dict[str, str]] = []
    for path in sorted(ZOTERO_BRIDGE_DIR.glob("zotero-bridge-*")):
        if not path.is_dir():
            continue
        try:
            shutil.rmtree(path)
            removed.append(str(path))
        except OSError as error:
            errors.append({"path": str(path), "error": str(error)})
    append_event({"type": "temp_copies_cleaned", "removed": len(removed), "errors": len(errors)})
    return {"removed": removed, "errors": errors}


def cleanup_zotero_import_manifests(keep_latest: int = 0) -> dict[str, Any]:
    ZOTERO_IMPORT_INBOX.mkdir(parents=True, exist_ok=True)
    manifests = sorted(
        ZOTERO_IMPORT_INBOX.glob("zotero-import-*.bib"),
        key=lambda path: path.stat().st_mtime if path.exists() else 0,
        reverse=True,
    )
    keep = set(manifests[: max(0, keep_latest)])
    removed: list[str] = []
    errors: list[dict[str, str]] = []
    for path in manifests:
        if path in keep:
            continue
        try:
            path.unlink()
            removed.append(str(path))
        except OSError as error:
            errors.append({"path": str(path), "error": str(error)})
    append_event({"type": "import_manifests_cleaned", "removed": len(removed), "errors": len(errors)})
    return {"removed": removed, "errors": errors}


def table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()
    return row is not None


def clean_note_text(value: str) -> str:
    text = re.sub(r"<[^>]+>", " ", html.unescape(value or ""))
    return " ".join(text.split())


def get_collections(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    deleted_join = "LEFT JOIN deletedCollections ON collections.collectionID = deletedCollections.collectionID" if table_exists(conn, "deletedCollections") else ""
    deleted_where = "WHERE deletedCollections.collectionID IS NULL" if table_exists(conn, "deletedCollections") else ""
    rows = conn.execute(
        f"""
        SELECT collections.collectionID, collections.collectionName, collections.parentCollectionID
        FROM collections
        {deleted_join}
        {deleted_where}
        ORDER BY collections.collectionName COLLATE NOCASE
        """
    ).fetchall()
    return [dict(row) for row in rows]


def collection_ids_matching(conn: sqlite3.Connection, collection_ref: str = "") -> set[int]:
    if not collection_ref:
        return set()
    collection_ref = collection_ref.strip()
    if collection_ref.isdigit():
        if not table_exists(conn, "deletedCollections"):
            return {int(collection_ref)}
        deleted = conn.execute("SELECT collectionID FROM deletedCollections WHERE collectionID = ?", (int(collection_ref),)).fetchone()
        return set() if deleted else {int(collection_ref)}
    deleted_join = "LEFT JOIN deletedCollections ON collections.collectionID = deletedCollections.collectionID" if table_exists(conn, "deletedCollections") else ""
    deleted_where = "AND deletedCollections.collectionID IS NULL" if table_exists(conn, "deletedCollections") else ""
    rows = conn.execute(
        f"""
        SELECT collections.collectionID
        FROM collections
        {deleted_join}
        WHERE lower(collections.collectionName) LIKE ?
        {deleted_where}
        """,
        (f"%{collection_ref.lower()}%",),
    ).fetchall()
    return {int(row["collectionID"]) for row in rows}


def item_ids_for_collections(conn: sqlite3.Connection, collection_ids: set[int]) -> set[int]:
    if not collection_ids:
        return set()
    placeholders = ",".join("?" for _ in collection_ids)
    deleted_join = "LEFT JOIN deletedItems ON collectionItems.itemID = deletedItems.itemID" if table_exists(conn, "deletedItems") else ""
    deleted_where = "AND deletedItems.itemID IS NULL" if table_exists(conn, "deletedItems") else ""
    rows = conn.execute(
        f"""
        SELECT collectionItems.itemID
        FROM collectionItems
        {deleted_join}
        WHERE collectionItems.collectionID IN ({placeholders})
        {deleted_where}
        """,
        tuple(collection_ids),
    ).fetchall()
    return {int(row["itemID"]) for row in rows}


def item_fields(conn: sqlite3.Connection, item_id: int) -> dict[str, str]:
    if not all(table_exists(conn, name) for name in ("itemData", "fields", "itemDataValues")):
        return {}
    rows = conn.execute(
        """
        SELECT fields.fieldName, itemDataValues.value
        FROM itemData
        JOIN fields ON itemData.fieldID = fields.fieldID
        JOIN itemDataValues ON itemData.valueID = itemDataValues.valueID
        WHERE itemData.itemID = ?
        """,
        (item_id,),
    ).fetchall()
    return {str(row["fieldName"]): str(row["value"]) for row in rows}


def item_creators(conn: sqlite3.Connection, item_id: int) -> list[str]:
    if not all(table_exists(conn, name) for name in ("itemCreators", "creators", "creatorData")):
        return []
    rows = conn.execute(
        """
        SELECT creatorData.firstName, creatorData.lastName, creatorData.name, creatorData.fieldMode
        FROM itemCreators
        JOIN creators ON itemCreators.creatorID = creators.creatorID
        JOIN creatorData ON creators.creatorDataID = creatorData.creatorDataID
        WHERE itemCreators.itemID = ?
        ORDER BY itemCreators.orderIndex
        """,
        (item_id,),
    ).fetchall()
    creators = []
    for row in rows:
        if row["fieldMode"] == 1 and row["name"]:
            name = row["name"]
        else:
            name = " ".join(part for part in (row["firstName"], row["lastName"]) if part)
        if name:
            creators.append(str(name))
    return creators


def item_tags(conn: sqlite3.Connection, item_id: int) -> list[str]:
    if not all(table_exists(conn, name) for name in ("itemTags", "tags")):
        return []
    rows = conn.execute(
        """
        SELECT tags.name
        FROM itemTags
        JOIN tags ON itemTags.tagID = tags.tagID
        WHERE itemTags.itemID = ?
        ORDER BY tags.name COLLATE NOCASE
        """,
        (item_id,),
    ).fetchall()
    return [str(row["name"]) for row in rows if row["name"]]


def item_collections(conn: sqlite3.Connection, item_id: int) -> list[str]:
    if not all(table_exists(conn, name) for name in ("collectionItems", "collections")):
        return []
    rows = conn.execute(
        """
        SELECT collections.collectionName
        FROM collectionItems
        JOIN collections ON collectionItems.collectionID = collections.collectionID
        WHERE collectionItems.itemID = ?
        ORDER BY collections.collectionName COLLATE NOCASE
        """,
        (item_id,),
    ).fetchall()
    return [str(row["collectionName"]) for row in rows if row["collectionName"]]


def child_notes(conn: sqlite3.Connection, item_id: int) -> list[dict[str, Any]]:
    if not table_exists(conn, "itemNotes"):
        return []
    rows = conn.execute(
        """
        SELECT itemNotes.itemID, itemNotes.note
        FROM itemNotes
        WHERE itemNotes.parentItemID = ?
        """,
        (item_id,),
    ).fetchall()
    notes = []
    for row in rows:
        text = clean_note_text(str(row["note"] or ""))
        if text:
            notes.append({"zotero_item_id": int(row["itemID"]), "text": text})
    return notes


def child_attachments(conn: sqlite3.Connection, item_id: int) -> list[dict[str, Any]]:
    if not table_exists(conn, "itemAttachments"):
        return []
    rows = conn.execute(
        """
        SELECT itemAttachments.itemID, itemAttachments.path, itemAttachments.contentType
        FROM itemAttachments
        WHERE itemAttachments.parentItemID = ?
        """,
        (item_id,),
    ).fetchall()
    return [
        {
            "zotero_item_id": int(row["itemID"]),
            "path": row["path"],
            "content_type": row["contentType"],
        }
        for row in rows
    ]


def read_items(
    conn: sqlite3.Connection,
    collection_ref: str = "",
    *,
    item_ids: list[int] | None = None,
    item_keys: list[str] | None = None,
) -> list[dict[str, Any]]:
    collection_ids = collection_ids_matching(conn, collection_ref)
    collection_item_ids = item_ids_for_collections(conn, collection_ids) if collection_ids else set()
    params: list[Any] = []
    clauses = []
    if collection_item_ids:
        placeholders = ",".join("?" for _ in collection_item_ids)
        clauses.append(f"items.itemID IN ({placeholders})")
        params.extend(collection_item_ids)
    elif collection_ref:
        return []
    identity_clauses = []
    normalized_item_ids = sorted({int(value) for value in item_ids or [] if value})
    normalized_item_keys = sorted({str(value) for value in item_keys or [] if value})
    if normalized_item_ids:
        placeholders = ",".join("?" for _ in normalized_item_ids)
        identity_clauses.append(f"items.itemID IN ({placeholders})")
        params.extend(normalized_item_ids)
    if normalized_item_keys:
        placeholders = ",".join("?" for _ in normalized_item_keys)
        identity_clauses.append(f"items.key IN ({placeholders})")
        params.extend(normalized_item_keys)
    if identity_clauses:
        clauses.append(f"({' OR '.join(identity_clauses)})")
    if table_exists(conn, "deletedItems"):
        clauses.append("deletedItems.itemID IS NULL")
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    deleted_join = "LEFT JOIN deletedItems ON items.itemID = deletedItems.itemID" if table_exists(conn, "deletedItems") else ""
    rows = conn.execute(
        f"""
        SELECT items.itemID, items.key, items.dateAdded, items.dateModified, itemTypes.typeName
        FROM items
        JOIN itemTypes ON items.itemTypeID = itemTypes.itemTypeID
        {deleted_join}
        {where}
        ORDER BY items.dateModified DESC
        """,
        tuple(params),
    ).fetchall()
    papers = []
    for row in rows:
        item_type = str(row["typeName"])
        if item_type not in PAPER_ITEM_TYPES:
            continue
        item_id = int(row["itemID"])
        fields = item_fields(conn, item_id)
        title = fields.get("title") or fields.get("shortTitle") or ""
        if not title:
            continue
        paper = {
            "zotero_item_id": item_id,
            "zotero_key": row["key"],
            "item_type": item_type,
            "title": title,
            "authors": item_creators(conn, item_id),
            "year": str(fields.get("date", ""))[:4],
            "venue": fields.get("publicationTitle") or fields.get("conferenceName") or fields.get("proceedingsTitle") or "",
            "url": fields.get("url") or "",
            "doi": fields.get("DOI") or "",
            "abstract": fields.get("abstractNote") or "",
            "tags": item_tags(conn, item_id),
            "collections": item_collections(conn, item_id),
            "notes": child_notes(conn, item_id),
            "attachments": child_attachments(conn, item_id),
            "date_added": row["dateAdded"],
            "date_modified": row["dateModified"],
        }
        papers.append(paper)
    return papers


def read_zotero_snapshot(
    db_path: str | Path | None = None,
    collection: str = "",
    *,
    item_ids: list[int] | None = None,
    item_keys: list[str] | None = None,
    include_papers: bool = True,
) -> dict[str, Any]:
    resolved = find_zotero_database(db_path)
    if not resolved:
        return {
            "ok": False,
            "error": "Could not find Zotero database. Expected ~/Zotero/zotero.sqlite or a Zotero profile database.",
            "db_path": str(db_path or ""),
            "collections": [],
            "papers": [],
        }
    def read_snapshot(conn: sqlite3.Connection) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        collections = get_collections(conn)
        papers = (
            read_items(
                conn,
                collection,
                item_ids=item_ids,
                item_keys=item_keys,
            )
            if include_papers
            else []
        )
        return collections, papers

    primary_error: Exception | None = None
    try:
        conn = connect_readonly_database(resolved)
        try:
            collections, papers = read_snapshot(conn)
        finally:
            conn.close()
    except Exception as error:
        primary_error = error
        copy_root: Path | None = None
        try:
            conn, copy_root = connect_readonly_copy(resolved)
            try:
                collections, papers = read_snapshot(conn)
            finally:
                conn.close()
        except Exception as fallback_error:
            return {
                "ok": False,
                "error": f"{primary_error}; snapshot fallback failed: {fallback_error}",
                "db_path": str(resolved),
                "collections": [],
                "papers": [],
            }
        finally:
            if copy_root is not None:
                shutil.rmtree(copy_root, ignore_errors=True)
    snapshot = {
        "ok": True,
        "db_path": str(resolved),
        "collection": collection,
        "created_at": now(),
        "collections": collections,
        "papers": papers,
    }
    append_event({"type": "snapshot_read", "db_path": str(resolved), "collection": collection, "paper_count": len(papers)})
    return snapshot


def paper_key(paper: dict[str, Any]) -> str:
    return str(paper.get("zotero_key") or paper.get("doi") or paper.get("title") or "")


def collection_key(collection: dict[str, Any]) -> str:
    return str(collection.get("collectionID") or "")


def collection_name(collection: dict[str, Any] | None) -> str:
    if not collection:
        return ""
    return str(collection.get("collectionName") or collection.get("collectionID") or "")


def collection_names_by_id(collections: list[dict[str, Any]]) -> dict[str, str]:
    return {
        collection_key(collection): collection_name(collection)
        for collection in collections
        if collection_key(collection)
    }


def collection_membership_map(
    papers: list[dict[str, Any]],
    collections_by_name: dict[str, str],
) -> dict[str, dict[str, Any]]:
    memberships: dict[str, set[str]] = {}
    for paper in papers:
        title = str(paper.get("title") or paper.get("zotero_key") or paper.get("zotero_item_id") or "")
        if not title:
            continue
        for collection in paper.get("collections", []) or []:
            collection_name_value = str(collection)
            collection_id = collections_by_name.get(collection_name_value, collection_name_value)
            record = memberships.setdefault(collection_id, {"collectionID": collection_id, "collectionName": collection_name_value, "titles": set()})
            record["collectionName"] = collection_name_value
            record["titles"].add(title)
    return memberships


def diff_collection_snapshots(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    before_by_id = {
        collection_key(collection): collection
        for collection in before.get("collections", []) or []
        if collection_key(collection)
    }
    after_by_id = {
        collection_key(collection): collection
        for collection in after.get("collections", []) or []
        if collection_key(collection)
    }
    added = [after_by_id[key] for key in after_by_id if key not in before_by_id]
    removed = [before_by_id[key] for key in before_by_id if key not in after_by_id]
    renamed = []
    reparented = []
    for key, after_collection in after_by_id.items():
        before_collection = before_by_id.get(key)
        if not before_collection:
            continue
        if str(before_collection.get("collectionName") or "") != str(after_collection.get("collectionName") or ""):
            renamed.append({"before": before_collection, "after": after_collection})
        if str(before_collection.get("parentCollectionID") or "") != str(after_collection.get("parentCollectionID") or ""):
            reparented.append({"before": before_collection, "after": after_collection})
    before_name_to_id = {collection_name(collection): collection_key(collection) for collection in before.get("collections", []) or [] if collection_key(collection)}
    after_name_to_id = {collection_name(collection): collection_key(collection) for collection in after.get("collections", []) or [] if collection_key(collection)}
    before_members = collection_membership_map(before.get("papers", []) or [], before_name_to_id)
    after_members = collection_membership_map(after.get("papers", []) or [], after_name_to_id)
    membership_changed = []
    for collection_id in sorted(set(before_members) | set(after_members), key=str):
        before_record = before_members.get(collection_id, {})
        after_record = after_members.get(collection_id, {})
        before_titles = before_record.get("titles", set())
        after_titles = after_record.get("titles", set())
        added_titles = sorted(after_titles - before_titles, key=str.lower)
        removed_titles = sorted(before_titles - after_titles, key=str.lower)
        if added_titles or removed_titles:
            membership_changed.append(
                {
                    "collectionID": collection_id,
                    "collectionName": str(after_record.get("collectionName") or before_record.get("collectionName") or collection_id),
                    "added_titles": added_titles,
                    "removed_titles": removed_titles,
                    "before_count": len(before_titles),
                    "after_count": len(after_titles),
                }
            )
    return {
        "added": added,
        "removed": removed,
        "renamed": renamed,
        "reparented": reparented,
        "membership_changed": membership_changed,
        "before_count": len(before_by_id),
        "after_count": len(after_by_id),
    }


def diff_zotero_db_snapshots(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    before_by_key = {paper_key(paper): paper for paper in before.get("papers", []) if paper_key(paper)}
    after_by_key = {paper_key(paper): paper for paper in after.get("papers", []) if paper_key(paper)}
    added = [after_by_key[key] for key in after_by_key if key not in before_by_key]
    removed = [before_by_key[key] for key in before_by_key if key not in after_by_key]
    changed = []
    for key, after_paper in after_by_key.items():
        before_paper = before_by_key.get(key)
        if before_paper and json.dumps(before_paper, sort_keys=True) != json.dumps(after_paper, sort_keys=True):
            changed.append({"before": before_paper, "after": after_paper})
    return {
        "added": added,
        "removed": removed,
        "changed": changed,
        "before_count": len(before_by_key),
        "after_count": len(after_by_key),
        "collections": diff_collection_snapshots(before, after),
    }


def render_collections(snapshot: dict[str, Any]) -> str:
    if not snapshot.get("ok"):
        return f"Zotero bridge failed: {snapshot.get('error')}"
    lines = [f"Zotero database: {snapshot.get('db_path')}", "Collections:"]
    for collection in snapshot.get("collections", []):
        lines.append(f"- {collection['collectionID']}: {collection['collectionName']}")
    if len(lines) == 2:
        lines.append("- No collections found.")
    return "\n".join(lines)


def read_jsonl_events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    events = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def live_event_cursor() -> dict[str, Any]:
    ZOTERO_LIVE_EVENTS.parent.mkdir(parents=True, exist_ok=True)
    if not ZOTERO_LIVE_EVENTS.exists():
        return {"path": str(ZOTERO_LIVE_EVENTS), "offset": 0}
    stat = ZOTERO_LIVE_EVENTS.stat()
    return {
        "path": str(ZOTERO_LIVE_EVENTS),
        "offset": stat.st_size,
        "device": stat.st_dev,
        "inode": stat.st_ino,
    }


def read_live_events_since(cursor: dict[str, Any]) -> list[dict[str, Any]]:
    path = Path(cursor.get("path") or ZOTERO_LIVE_EVENTS)
    if not path.exists():
        return []
    stat = path.stat()
    offset = int(cursor.get("offset") or 0)
    cursor_device = cursor.get("device")
    cursor_inode = cursor.get("inode")
    replaced = (
        cursor_device is not None
        and cursor_inode is not None
        and (
            int(cursor_device) != int(stat.st_dev)
            or int(cursor_inode) != int(stat.st_ino)
        )
    )
    if replaced or stat.st_size < offset:
        offset = 0
    with path.open("rb") as handle:
        handle.seek(offset)
        payload = handle.read().decode("utf-8", errors="replace")
    events = []
    for line in payload.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def summarize_zotero_live_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    selected: dict[str, dict[str, Any]] = {}
    opened_readers: dict[str, dict[str, Any]] = {}
    closed_readers: list[dict[str, Any]] = []
    reader_switches: list[dict[str, Any]] = []
    dwell_seconds_by_key: dict[str, float] = {}
    added = modified = deleted = 0
    imports_ok = imports_failed = 0
    failed_imports: list[dict[str, Any]] = []
    collection_memberships_ok = collection_memberships_failed = 0
    failed_collection_memberships: list[dict[str, Any]] = []
    saved_annotations: dict[str, dict[str, Any]] = {}

    for event in events:
        event_type = str(event.get("type") or "")
        item = event.get("item") if isinstance(event.get("item"), dict) else {}
        key = str(item.get("key") or item.get("itemID") or event.get("itemKey") or event.get("itemID") or "")
        if event_type == "selection_changed" and key:
            selected[key] = {"key": key, "title": item.get("title") or event.get("title") or "", "item": item}
        elif event_type == "selection_dwell" and key:
            dwell_seconds_by_key[key] = dwell_seconds_by_key.get(key, 0.0) + float(event.get("duration_seconds") or 0)
        elif event_type in {"reader_opened", "reader_selected"} and key:
            opened_readers[key] = {"key": key, "title": item.get("title") or event.get("title") or "", "item": item}
        elif event_type == "reader_closed" and key:
            closed_readers.append(
                {
                    "key": key,
                    "title": item.get("title") or event.get("title") or "",
                    "item": item,
                    "reason": event.get("reason") or "reader_closed",
                }
            )
        elif event_type == "reader_switched":
            reader_switches.append(event)
        elif event_type == "zotero_notifier":
            action = str(event.get("action") or "")
            if action == "add":
                added += len(event.get("ids") or [])
            elif action == "modify":
                modified += len(event.get("ids") or [])
            elif action in {"delete", "trash"}:
                deleted += len(event.get("ids") or [])
        elif event_type == "annotation_saved":
            annotation = (
                event.get("annotation")
                if isinstance(event.get("annotation"), dict)
                else {}
            )
            annotation_key = str(
                annotation.get("zotero_annotation_key")
                or annotation.get("zotero_annotation_item_id")
                or len(saved_annotations)
            )
            saved_annotations[annotation_key] = annotation
        elif event_type == "import_pdf_ok":
            imports_ok += 1
        elif event_type == "import_pdf_error":
            imports_failed += 1
            failed_imports.append(
                {
                    "request_id": str(event.get("request_id") or ""),
                    "paper_id": str(event.get("paper_id") or ""),
                    "collection_name": str(event.get("collection_name") or ""),
                    "error": str(event.get("error") or "Automatic import failed"),
                }
            )
        elif event_type == "collection_membership_ok":
            collection_memberships_ok += 1
        elif event_type == "collection_membership_error":
            collection_memberships_failed += 1
            failed_collection_memberships.append(
                {
                    "request_id": str(event.get("request_id") or ""),
                    "paper_ids": [
                        str(value)
                        for value in event.get("paper_ids", []) or []
                        if value
                    ],
                    "collection_name": str(event.get("collection_name") or ""),
                    "error": str(
                        event.get("error")
                        or "Automatic collection membership update failed"
                    ),
                }
            )

    looked = len(selected)
    opened_pdf = len(opened_readers)
    dwell_over_30 = sum(1 for seconds in dwell_seconds_by_key.values() if seconds >= 30)
    dwell_over_120 = sum(1 for seconds in dwell_seconds_by_key.values() if seconds >= 120)
    lines = [
        f"You clicked or selected {looked} Zotero item(s).",
        f"You opened {opened_pdf} reader/PDF tab(s).",
        f"You spent at least 30 seconds on {dwell_over_30} item(s), including {dwell_over_120} item(s) for at least 2 minutes.",
    ]
    if added or modified or deleted:
        lines.append(f"Zotero live library events: added {added}, modified {modified}, removed/trashed {deleted}.")
    if imports_ok or imports_failed:
        lines.append(f"Zotero auto-import requests: imported {imports_ok}, failed {imports_failed}.")
    if collection_memberships_ok or collection_memberships_failed:
        lines.append(
            "Zotero collection updates: "
            f"completed {collection_memberships_ok}, failed {collection_memberships_failed}."
        )
    if closed_readers or reader_switches:
        lines.append(
            f"Reader lifecycle: closed {len(closed_readers)}, switched {len(reader_switches)}."
        )

    return {
        "event_count": len(events),
        "selected_items": list(selected.values()),
        "opened_readers": list(opened_readers.values()),
        "closed_readers": closed_readers,
        "reader_switches": reader_switches,
        "dwell_seconds_by_key": dwell_seconds_by_key,
        "added_event_count": added,
        "modified_event_count": modified,
        "deleted_event_count": deleted,
        "imported_pdf_count": imports_ok,
        "failed_import_count": imports_failed,
        "failed_imports": failed_imports,
        "collection_membership_count": collection_memberships_ok,
        "failed_collection_membership_count": collection_memberships_failed,
        "failed_collection_memberships": failed_collection_memberships,
        "saved_annotations": list(saved_annotations.values()),
        "summary_lines": lines,
    }


def candidate_zotero_profile_dirs() -> list[Path]:
    return candidate_zotero_profile_dirs_for()


def build_zotero_live_plugin(output_dir: Path | None = None) -> dict[str, Any]:
    source_dir = Path(__file__).resolve().parent / "zotero_live_bridge_plugin"
    output_dir = output_dir or ZOTERO_BRIDGE_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    if not source_dir.exists():
        return {"ok": False, "error": f"Plugin source directory not found: {source_dir}"}
    paths = live_bridge_paths()
    xpi_path = output_dir / "borrowed-surface-zotero-bridge.xpi"
    with zipfile.ZipFile(xpi_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for source in source_dir.rglob("*"):
            if source.is_file():
                text = source.read_text(encoding="utf-8")
                text = text.replace("__BRIDGE_EVENTS_PATH__", json.dumps(paths["events"]))
                text = text.replace("__BRIDGE_IMPORT_REQUESTS_PATH__", json.dumps(paths["import_requests"]))
                archive.writestr(str(source.relative_to(source_dir)), text)
    return {"ok": True, "xpi_path": str(xpi_path), **paths}


def install_zotero_live_plugin(profile_dir: str | Path | None = None) -> dict[str, Any]:
    build = build_zotero_live_plugin()
    if not build.get("ok"):
        return build
    profiles = [Path(profile_dir).expanduser()] if profile_dir else candidate_zotero_profile_dirs()
    if not profiles:
        return {
            "ok": False,
            "error": "Could not find a Zotero profile. Open Zotero once or set ZOTERO_PROFILE_DIR.",
            **build,
        }
    unpacked_source = ZOTERO_BRIDGE_DIR / "borrowed-surface-zotero-bridge-unpacked"
    if unpacked_source.exists():
        shutil.rmtree(unpacked_source)
    unpacked_source.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(Path(build["xpi_path"])) as archive:
        archive.extractall(unpacked_source)

    installed = []
    refreshed_profiles = []
    for profile in profiles:
        extensions_dir = profile / "extensions"
        extensions_dir.mkdir(parents=True, exist_ok=True)
        stale_xpi = extensions_dir / f"{ZOTERO_PLUGIN_ID}.xpi"
        if stale_xpi.exists():
            stale_xpi.unlink()
        proxy_target = extensions_dir / ZOTERO_PLUGIN_ID
        if proxy_target.exists():
            if proxy_target.is_dir():
                shutil.rmtree(proxy_target)
            else:
                proxy_target.unlink()
        proxy_target.write_text(str(unpacked_source.resolve()), encoding="utf-8")
        installed.append(str(proxy_target))

        # Zotero caches the extension registry. Its documented development-
        # proxy setup requires these preferences to be removed once so the
        # proxy is discovered on the next launch.
        prefs_path = profile / "prefs.js"
        if prefs_path.exists():
            original = prefs_path.read_text(encoding="utf-8")
            refreshed_lines = [
                line
                for line in original.splitlines()
                if 'user_pref("extensions.lastAppBuildId"' not in line
                and 'user_pref("extensions.lastAppVersion"' not in line
                and 'user_pref("extensions.startupScanScopes"' not in line
            ]
            # Zotero 9/10 default startupScanScopes to 0. Scope 1 enables only
            # extensions in this Zotero profile, which is where the documented
            # development proxy above is installed.
            refreshed_lines.append('user_pref("extensions.startupScanScopes", 1);')
            refreshed = "\n".join(refreshed_lines)
            if original.endswith("\n"):
                refreshed += "\n"
            if refreshed != original:
                prefs_path.write_text(refreshed, encoding="utf-8")
                refreshed_profiles.append(str(profile))
    return {
        "ok": True,
        "installed": installed,
        "refreshed_profiles": refreshed_profiles,
        "unpacked_path": str(unpacked_source.resolve()),
        **build,
    }


def installed_zotero_live_plugin_paths(profile_dir: str | Path | None = None) -> list[str]:
    profiles = [Path(profile_dir).expanduser()] if profile_dir else candidate_zotero_profile_dirs()
    installed = []
    for profile in profiles:
        for target in (profile / "extensions" / f"{ZOTERO_PLUGIN_ID}.xpi", profile / "extensions" / ZOTERO_PLUGIN_ID):
            if target.exists():
                installed.append(str(target))
    return installed


def installed_zotero_bridge_versions(
    profile_dir: str | Path | None = None,
) -> list[str]:
    versions: list[str] = []
    for installed_path in installed_zotero_live_plugin_paths(profile_dir):
        path = Path(installed_path)
        try:
            if path.is_dir():
                manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
            elif path.suffix.casefold() == ".xpi":
                with zipfile.ZipFile(path) as archive:
                    manifest = json.loads(archive.read("manifest.json"))
            else:
                source = Path(path.read_text(encoding="utf-8").strip())
                manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError, KeyError, zipfile.BadZipFile):
            continue
        version = str(manifest.get("version") or "").strip()
        if version:
            versions.append(version)
    return versions


def _installed_zotero_bridge_bootstrap(path: Path) -> str:
    try:
        if path.is_dir():
            return (path / "bootstrap.js").read_text(encoding="utf-8")
        if path.suffix.casefold() == ".xpi":
            with zipfile.ZipFile(path) as archive:
                return archive.read("bootstrap.js").decode("utf-8")
        source = Path(path.read_text(encoding="utf-8").strip()).expanduser()
        return (source / "bootstrap.js").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError, KeyError, zipfile.BadZipFile):
        return ""


def _javascript_string_assignment(source: str, name: str) -> str:
    match = re.search(
        rf"\b{re.escape(name)}\s*:\s*(\"(?:\\.|[^\"\\])*\")",
        source,
    )
    if not match:
        return ""
    try:
        return str(json.loads(match.group(1)))
    except (TypeError, ValueError, json.JSONDecodeError):
        return ""


def _normalized_bridge_path(value: str) -> str:
    if not value:
        return ""
    try:
        return os.path.normcase(str(Path(value).expanduser().resolve()))
    except OSError:
        return os.path.normcase(os.path.abspath(os.path.expanduser(value)))


def installed_zotero_bridge_path_bindings(
    profile_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Inspect the absolute request/event paths embedded in installed plugins."""
    expected = live_bridge_paths()
    expected_events = _normalized_bridge_path(expected["events"])
    expected_requests = _normalized_bridge_path(expected["import_requests"])
    bindings: list[dict[str, Any]] = []
    for installed_path in installed_zotero_live_plugin_paths(profile_dir):
        source = _installed_zotero_bridge_bootstrap(Path(installed_path))
        configured_events = _javascript_string_assignment(source, "eventsPath")
        configured_requests = _javascript_string_assignment(
            source,
            "importRequestsPath",
        )
        bindings.append(
            {
                "installed_path": installed_path,
                "events_path": configured_events,
                "import_requests_path": configured_requests,
                "current": bool(
                    configured_events
                    and configured_requests
                    and _normalized_bridge_path(configured_events) == expected_events
                    and _normalized_bridge_path(configured_requests)
                    == expected_requests
                ),
            }
        )
    return bindings


def zotero_collection_membership_bridge_status(
    profile_dir: str | Path | None = None,
    *,
    minimum_version: tuple[int, int, int] = ZOTERO_COLLECTION_BRIDGE_VERSION,
    capability: str = "collection-membership",
) -> dict[str, Any]:
    profiles = [Path(profile_dir).expanduser()] if profile_dir else candidate_zotero_profile_dirs()
    package_paths = installed_zotero_live_plugin_paths(profile_dir)
    installed_versions = installed_zotero_bridge_versions(profile_dir)
    registered_addons = []
    for profile in profiles:
        registry_path = profile / "extensions.json"
        try:
            registry = json.loads(registry_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for addon in registry.get("addons", []) or []:
            if not isinstance(addon, dict) or str(addon.get("id") or "") != ZOTERO_PLUGIN_ID:
                continue
            registered_addons.append(
                {
                    "profile": str(profile),
                    "version": str(addon.get("version") or ""),
                    "active": addon.get("active") is True,
                    "user_disabled": addon.get("userDisabled") is True,
                    "app_disabled": addon.get("appDisabled") is True,
                }
            )

    supported_addons = []
    for addon in registered_addons:
        version = tuple(
            int(part)
            for part in re.findall(r"\d+", str(addon.get("version") or ""))[:3]
        )
        if version >= minimum_version:
            supported_addons.append(addon)
    ready_addons = [
        addon
        for addon in supported_addons
        if addon.get("active")
        and not addon.get("user_disabled")
        and not addon.get("app_disabled")
    ]
    installed_version_tuples = [
        tuple(int(part) for part in re.findall(r"\d+", version)[:3])
        for version in installed_versions
    ]
    package_supports_capability = any(
        version >= minimum_version for version in installed_version_tuples
    )
    explicitly_disabled = any(
        addon.get("user_disabled") or addon.get("app_disabled")
        for addon in registered_addons
    )
    launch_ready = bool(
        not ready_addons
        and package_supports_capability
        and not explicitly_disabled
    )
    if ready_addons:
        reason = f"Zotero has registered and enabled the {capability} bridge."
    elif launch_ready:
        reason = (
            f"The current {capability} bridge is installed and will activate "
            "the next time Zotero opens."
        )
    elif not package_paths:
        reason = "The Zotero bridge package is not installed."
    elif not registered_addons:
        reason = (
            "The bridge package exists, but Zotero has not registered it yet. "
            "Restart Zotero after installing the bridge."
        )
    elif not supported_addons:
        required = ".".join(str(part) for part in minimum_version)
        reason = f"The registered Zotero bridge is older than version {required}."
    else:
        reason = "The Zotero bridge is registered but is not active and enabled."
    return {
        "ready": bool(ready_addons),
        "launch_ready": launch_ready,
        "reason": reason,
        "package_paths": package_paths,
        "installed_versions": installed_versions,
        "registered_addons": registered_addons,
    }


def zotero_automatic_import_bridge_status(
    profile_dir: str | Path | None = None,
) -> dict[str, Any]:
    status = zotero_collection_membership_bridge_status(
        profile_dir,
        minimum_version=ZOTERO_AUTOMATIC_IMPORT_BRIDGE_VERSION,
        capability="automatic PDF-import",
    )
    bindings = installed_zotero_bridge_path_bindings(profile_dir)
    binding_ready = bool(bindings) and all(
        binding.get("current") for binding in bindings
    )
    status["path_bindings"] = bindings
    status["path_binding_ready"] = binding_ready
    if (status.get("ready") or status.get("launch_ready")) and not binding_ready:
        status["ready"] = False
        status["launch_ready"] = False
        status["reason"] = (
            "The Zotero bridge is bound to a different project directory. "
            "Reinstall it from this project so Zotero watches the current "
            "import queue."
        )
    return status


def zotero_collection_membership_bridge_ready(
    profile_dir: str | Path | None = None,
) -> bool:
    return bool(zotero_collection_membership_bridge_status(profile_dir)["ready"])
