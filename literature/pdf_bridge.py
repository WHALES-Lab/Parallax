"""PDF read-back bridge for literature review workflows.

The bridge captures research-relevant PDF evidence rather than low-level UI
events: opened file/session timing, saved PDF annotations, and Zotero PDF
reader annotations stored in the local Zotero database.
"""

from __future__ import annotations

import logging

import json
import html
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any


logging.getLogger("pypdf").setLevel(logging.ERROR)
logging.getLogger("PyPDF2").setLevel(logging.ERROR)

from literature.zotero_bridge import (
    clean_note_text,
    connect_readonly_copy,
    connect_readonly_database,
    find_zotero_database,
    item_fields,
    table_exists,
)


PDF_BRIDGE_DIR = Path(".project_cli") / "interactions" / "literature_review" / "pdf"
PDF_BRIDGE_EVENTS = PDF_BRIDGE_DIR / "pdf-bridge-events.jsonl"
CONTROLLED_READER_DIR = PDF_BRIDGE_DIR / "controlled-reader"


def now() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def append_event(event: dict[str, Any]) -> None:
    PDF_BRIDGE_EVENTS.parent.mkdir(parents=True, exist_ok=True)
    with PDF_BRIDGE_EVENTS.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"timestamp": now(), **event}, ensure_ascii=True) + "\n")


def file_url(path: Path) -> str:
    return path.resolve().as_uri()


def write_controlled_pdf_reader(pdf_path: Path, paper_id: str = "", title: str = "") -> Path:
    CONTROLLED_READER_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(char if char.isalnum() or char in "-_" else "_" for char in (paper_id or pdf_path.stem))[:80] or "reader"
    output = CONTROLLED_READER_DIR / f"{safe_name}.html"
    html_text = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{html.escape(title or pdf_path.name)}</title>
  <style>
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #f6f7f9; color: #1f2937; }}
    .shell {{ display: grid; grid-template-columns: minmax(0, 1fr) 340px; height: 100vh; }}
    iframe {{ width: 100%; height: 100%; border: 0; background: white; }}
    aside {{ border-left: 1px solid #d7dce3; padding: 14px; background: #ffffff; display: flex; flex-direction: column; gap: 12px; }}
    h1 {{ font-size: 15px; line-height: 1.3; margin: 0; }}
    label {{ font-size: 12px; font-weight: 650; color: #4b5563; display: block; margin-bottom: 5px; }}
    input, textarea, select {{ width: 100%; box-sizing: border-box; border: 1px solid #cbd5e1; border-radius: 6px; padding: 8px; font: inherit; }}
    textarea {{ min-height: 120px; resize: vertical; }}
    .row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
    .hint {{ font-size: 12px; color: #64748b; line-height: 1.4; }}
    button {{ border: 1px solid #94a3b8; background: #eef2f7; border-radius: 6px; padding: 8px; font: inherit; cursor: pointer; }}
  </style>
</head>
<body>
  <div class="shell">
    <iframe id="pdf" src="{html.escape(file_url(pdf_path))}"></iframe>
    <aside>
      <h1>{html.escape(title or pdf_path.name)}</h1>
      <div class="hint">This controlled reader records page focus, reading time, notes, and cite/maybe/reject decisions before the PDF is saved.</div>
      <div class="row">
        <div>
          <label for="page">Current page</label>
          <input id="page" type="number" min="1" value="1">
        </div>
        <div>
          <label for="status">Judgment</label>
          <select id="status">
            <option value="maybe">maybe</option>
            <option value="cite">cite</option>
            <option value="reject">reject</option>
            <option value="unchanged">unchanged</option>
          </select>
        </div>
      </div>
      <div>
        <label for="note">Reading note / selected passage</label>
        <textarea id="note" placeholder="Write notes, copied passages, questions, or reasons this paper matters."></textarea>
      </div>
      <div>
        <label for="tags">Tags</label>
        <input id="tags" placeholder="background, method, central, reject-reason">
      </div>
      <button id="mark">Record checkpoint</button>
      <div class="hint">Use the page box when you move through the PDF. Return to the CLI and press Enter when done.</div>
    </aside>
  </div>
  <script>
    const paperId = {json.dumps(paper_id)};
    const pdfPath = {json.dumps(str(pdf_path.resolve()))};
    let currentPage = "1";
    let pageStartedAt = Date.now();
    function emit(payload) {{
      const event = Object.assign({{
        timestamp: new Date().toISOString(),
        url: location.href,
        title: document.title,
        paper_id: paperId,
        pdf_path: pdfPath
      }}, payload);
      if (typeof window.collabRecordEvent === "function") {{
        try {{ window.collabRecordEvent(event); return; }} catch (error) {{}}
      }}
      window.__collabEvents = window.__collabEvents || [];
      window.__collabEvents.push(event);
    }}
    function flushPageDwell() {{
      const seconds = Math.max(0, (Date.now() - pageStartedAt) / 1000);
      if (seconds >= 1) emit({{ type: "controlled_pdf_page_dwell", page: currentPage, duration_seconds: Math.round(seconds * 10) / 10 }});
    }}
    function pageChanged() {{
      flushPageDwell();
      currentPage = String(document.getElementById("page").value || "1");
      pageStartedAt = Date.now();
      emit({{ type: "controlled_pdf_page_change", page: currentPage }});
    }}
    function checkpoint(reason) {{
      emit({{
        type: "controlled_pdf_checkpoint",
        reason,
        page: String(document.getElementById("page").value || "1"),
        note: document.getElementById("note").value,
        tags: document.getElementById("tags").value,
        status: document.getElementById("status").value
      }});
    }}
    document.getElementById("page").addEventListener("change", pageChanged);
    document.getElementById("mark").addEventListener("click", () => checkpoint("button"));
    document.getElementById("note").addEventListener("change", () => checkpoint("note_change"));
    document.getElementById("tags").addEventListener("change", () => checkpoint("tags_change"));
    document.getElementById("status").addEventListener("change", () => checkpoint("status_change"));
    window.addEventListener("beforeunload", () => {{ checkpoint("close"); flushPageDwell(); }});
    emit({{ type: "controlled_pdf_opened", page: currentPage }});
  </script>
</body>
</html>
"""
    output.write_text(html_text, encoding="utf-8")
    append_event({"type": "controlled_pdf_reader_created", "pdf_path": str(pdf_path), "html_path": str(output), "paper_id": paper_id})
    return output


def parse_time(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def session_duration_seconds(started_at: str, ended_at: str) -> float:
    start = parse_time(started_at)
    end = parse_time(ended_at)
    if not start or not end:
        return 0.0
    return max(0.0, round((end - start).total_seconds(), 3))


def pdf_number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def annotation_bounds(annot: Any) -> tuple[float, float, float, float] | None:
    quad_points = annot.get("/QuadPoints") or []
    values = [pdf_number(value) for value in quad_points]
    numbers = [value for value in values if value is not None]
    if len(numbers) >= 8:
        xs = numbers[0::2]
        ys = numbers[1::2]
        return min(xs), min(ys), max(xs), max(ys)
    rect = annot.get("/Rect") or []
    values = [pdf_number(value) for value in rect]
    numbers = [value for value in values if value is not None]
    if len(numbers) >= 4:
        x1, y1, x2, y2 = numbers[:4]
        return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)
    return None


def page_text_fragments(page: Any) -> list[dict[str, Any]]:
    fragments: list[dict[str, Any]] = []

    def visitor(text: str, _cm: Any, tm: Any, _font_dict: Any, font_size: Any) -> None:
        cleaned = " ".join(str(text or "").split())
        if not cleaned:
            return
        try:
            x = float(tm[4])
            y = float(tm[5])
        except (TypeError, ValueError, IndexError):
            return
        fragments.append({"text": cleaned, "x": x, "y": y, "font_size": pdf_number(font_size) or 0.0})

    try:
        page.extract_text(visitor_text=visitor)
    except TypeError:
        return []
    except Exception:
        return []
    return fragments


def extract_text_in_bounds(page: Any, bounds: tuple[float, float, float, float] | None) -> str:
    if not bounds:
        return ""
    x_min, y_min, x_max, y_max = bounds
    fragments = page_text_fragments(page)
    if not fragments:
        return ""
    y_pad = 5.0
    x_pad = 12.0
    matches = [
        fragment
        for fragment in fragments
        if y_min - y_pad <= float(fragment.get("y") or 0) <= y_max + y_pad
        and x_min - x_pad <= float(fragment.get("x") or 0) <= x_max + x_pad
    ]
    if not matches:
        return ""
    matches.sort(key=lambda item: (-float(item.get("y") or 0), float(item.get("x") or 0)))
    return " ".join(str(item.get("text") or "") for item in matches).strip()


def extract_saved_pdf_annotations(path: Path) -> dict[str, Any]:
    try:
        from pypdf import PdfReader  # type: ignore
    except ImportError:
        try:
            from PyPDF2 import PdfReader  # type: ignore
        except ImportError:
            return {
                "ok": False,
                "path": str(path),
                "error": "pypdf is not installed. Install pypdf to read saved PDF annotations.",
                "annotations": [],
            }
    annotations: list[dict[str, Any]] = []
    try:
        reader = PdfReader(str(path))
        for page_index, page in enumerate(reader.pages, start=1):
            annots = page.get("/Annots") or []
            for raw_annot in annots:
                annot = raw_annot.get_object()
                subtype = str(annot.get("/Subtype", "")).strip("/")
                contents = str(annot.get("/Contents", "") or "").strip()
                bounds = annotation_bounds(annot)
                extraction_method = "annotation_contents" if contents else ""
                if not contents and subtype in {"Highlight", "Underline", "Squiggly", "StrikeOut"}:
                    contents = extract_text_in_bounds(page, bounds)
                    extraction_method = "highlight_geometry" if contents else "highlight_detected_no_text"
                if not contents and subtype not in {"Highlight", "Text", "Underline", "Squiggly", "StrikeOut"}:
                    continue
                item = {
                    "source": "saved_pdf",
                    "source_path": str(path),
                    "page": page_index,
                    "type": subtype or "annotation",
                    "text": contents,
                    "extraction_method": extraction_method or "annotation_detected",
                }
                if bounds:
                    item["bounds"] = [round(value, 3) for value in bounds]
                annotations.append(item)
    except Exception as error:
        return {"ok": False, "path": str(path), "error": str(error), "annotations": annotations}
    return {"ok": True, "path": str(path), "annotations": annotations}


def snapshot_saved_pdf_annotations(path: Path) -> dict[str, Any]:
    paths = sorted(path.glob("*.pdf")) if path.is_dir() else [path]
    files = {}
    errors = []
    for pdf_path in paths:
        result = extract_saved_pdf_annotations(pdf_path)
        if not result.get("ok"):
            errors.append(result)
            files[str(pdf_path)] = []
            continue
        files[str(pdf_path)] = result.get("annotations", [])
    snapshot = {"kind": "saved_pdf", "path": str(path), "created_at": now(), "files": files, "errors": errors}
    append_event({"type": "saved_pdf_snapshot", "path": str(path), "annotation_count": sum(len(items) for items in files.values())})
    return snapshot


def annotation_signature(annotation: dict[str, Any]) -> str:
    return json.dumps(
        {
            "source": annotation.get("source"),
            "source_path": annotation.get("source_path"),
            "zotero_annotation_key": annotation.get("zotero_annotation_key"),
            "page": annotation.get("page"),
            "type": annotation.get("type"),
            "text": " ".join(str(annotation.get("text", "")).split()),
            "comment": " ".join(str(annotation.get("comment", "")).split()),
            "color": str(annotation.get("color") or ""),
            "position": annotation.get("position") or annotation.get("bounds"),
        },
        sort_keys=True,
    )


def annotation_identity(annotation: dict[str, Any]) -> str:
    stable_key = (
        annotation.get("zotero_annotation_key")
        or annotation.get("zotero_annotation_item_id")
        or annotation.get("annotation_id")
    )
    if stable_key:
        return f"key:{stable_key}"
    bounds = annotation.get("bounds")
    if bounds:
        return json.dumps(
            {
                "source_path": annotation.get("source_path"),
                "page": annotation.get("page"),
                "type": annotation.get("type"),
                "bounds": bounds,
            },
            sort_keys=True,
        )
    return annotation_signature(annotation)


def diff_annotation_lists(before_items: list[dict[str, Any]], after_items: list[dict[str, Any]]) -> dict[str, Any]:
    before = {annotation_identity(item): item for item in before_items}
    after = {annotation_identity(item): item for item in after_items}
    shared = before.keys() & after.keys()
    return {
        "added": [after[key] for key in after.keys() - before.keys()],
        "removed": [before[key] for key in before.keys() - after.keys()],
        "updated": [
            {"before": before[key], "after": after[key]}
            for key in shared
            if annotation_signature(before[key]) != annotation_signature(after[key])
        ],
    }


def flatten_saved_snapshot(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    items = []
    for annotations in snapshot.get("files", {}).values():
        items.extend(annotations)
    return items


def diff_saved_pdf_snapshots(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    diff = diff_annotation_lists(flatten_saved_snapshot(before), flatten_saved_snapshot(after))
    diff.update(
        {
            "kind": "saved_pdf",
            "before_count": len(flatten_saved_snapshot(before)),
            "after_count": len(flatten_saved_snapshot(after)),
            "errors": after.get("errors", []),
        }
    )
    return diff


def zotero_annotation_columns(conn: sqlite3.Connection) -> set[str]:
    if not table_exists(conn, "itemAnnotations"):
        return set()
    rows = conn.execute("PRAGMA table_info(itemAnnotations)").fetchall()
    return {str(row["name"]) for row in rows}


def _read_zotero_pdf_annotations_from_connection(
    conn: sqlite3.Connection,
    parent_item_ids: list[int] | None,
) -> list[dict[str, Any]]:
    if not table_exists(conn, "itemAnnotations"):
        return []
    columns = zotero_annotation_columns(conn)
    select_columns = ["itemAnnotations.itemID"]
    for column in (
        "parentItemID",
        "type",
        "authorName",
        "text",
        "comment",
        "color",
        "pageLabel",
        "sortIndex",
        "dateModified",
        "position",
    ):
        if column in columns:
            select_columns.append(f"itemAnnotations.{column}")
    has_items = table_exists(conn, "items")
    has_attachments = table_exists(conn, "itemAttachments")
    key_expr = (
        "items.key AS annotationKey"
        if has_items
        else "itemAnnotations.itemID AS annotationKey"
    )
    attachment_parent_expr = (
        "itemAttachments.parentItemID AS paperParentItemID"
        if has_attachments
        else "NULL AS paperParentItemID"
    )
    attachment_join = (
        "LEFT JOIN itemAttachments ON itemAnnotations.parentItemID = itemAttachments.itemID"
        if has_attachments
        else ""
    )
    scope_requested = parent_item_ids is not None
    normalized_parent_ids = sorted({int(value) for value in parent_item_ids or [] if value})
    annotation_scope = ""
    annotation_params: tuple[Any, ...] = ()
    if scope_requested and not normalized_parent_ids:
        annotation_scope = "WHERE 1 = 0"
    elif normalized_parent_ids:
        placeholders = ",".join("?" for _ in normalized_parent_ids)
        if has_attachments:
            annotation_scope = (
                "WHERE (itemAttachments.parentItemID IN "
                f"({placeholders}) OR itemAnnotations.parentItemID IN ({placeholders}))"
            )
            annotation_params = tuple(normalized_parent_ids + normalized_parent_ids)
        else:
            annotation_scope = f"WHERE itemAnnotations.parentItemID IN ({placeholders})"
            annotation_params = tuple(normalized_parent_ids)
    rows = conn.execute(
        f"""
        SELECT {", ".join(select_columns)}, {key_expr}, {attachment_parent_expr}
        FROM itemAnnotations
        LEFT JOIN items ON itemAnnotations.itemID = items.itemID
        {attachment_join}
        {annotation_scope}
        """,
        annotation_params,
    ).fetchall()
    annotations = []
    for row in rows:
        data = dict(row)
        attachment_id = data.get("parentItemID")
        parent_id = data.get("paperParentItemID") or attachment_id
        text = clean_note_text(str(data.get("text") or ""))
        comment = clean_note_text(str(data.get("comment") or ""))
        position = data.get("position")
        page = data.get("pageLabel") or ""
        if not page and position:
            try:
                parsed = json.loads(position)
                page = parsed.get("pageIndex", "")
            except (TypeError, ValueError, json.JSONDecodeError):
                page = ""
        annotations.append(
            {
                "source": "zotero_pdf_reader",
                "zotero_annotation_item_id": data.get("itemID"),
                "zotero_attachment_item_id": attachment_id,
                "zotero_parent_item_id": parent_id,
                "zotero_annotation_key": data.get("annotationKey"),
                "type": data.get("type") or "annotation",
                "annotation_type": data.get("type") or "annotation",
                "page": page,
                "text": text,
                "comment": comment,
                "quoted_text": text,
                "user_comment": comment,
                "color": data.get("color") or "",
                "author_name": data.get("authorName") or "",
                "sort_index": data.get("sortIndex") or "",
                "position": position or "",
                "date_modified": data.get("dateModified") or "",
            }
        )
        if parent_id is not None:
            try:
                fields = item_fields(conn, int(parent_id))
            except (TypeError, ValueError, sqlite3.Error):
                fields = {}
            annotations[-1].update(
                {
                    "zotero_parent_title": fields.get("title", ""),
                    "zotero_parent_doi": fields.get("DOI", ""),
                    "zotero_parent_url": fields.get("url", ""),
                }
            )
    return annotations


def read_zotero_pdf_annotations(
    db_path: str | Path | None = None,
    *,
    parent_item_ids: list[int] | None = None,
) -> dict[str, Any]:
    resolved = find_zotero_database(db_path)
    if not resolved:
        return {"ok": False, "error": "Could not find Zotero database.", "db_path": str(db_path or ""), "annotations": []}
    annotations: list[dict[str, Any]] = []
    primary_error: Exception | None = None
    try:
        conn = connect_readonly_database(resolved)
        try:
            annotations = _read_zotero_pdf_annotations_from_connection(
                conn,
                parent_item_ids,
            )
        finally:
            conn.close()
    except Exception as error:
        primary_error = error
        copy_root: Path | None = None
        try:
            conn, copy_root = connect_readonly_copy(resolved)
            try:
                annotations = _read_zotero_pdf_annotations_from_connection(
                    conn,
                    parent_item_ids,
                )
            finally:
                conn.close()
        except Exception as fallback_error:
            return {
                "ok": False,
                "error": f"{primary_error}; snapshot fallback failed: {fallback_error}",
                "db_path": str(resolved),
                "annotations": [],
            }
        finally:
            if copy_root is not None:
                shutil.rmtree(copy_root, ignore_errors=True)
    snapshot = {"ok": True, "kind": "zotero_pdf_reader", "db_path": str(resolved), "created_at": now(), "annotations": annotations}
    append_event({"type": "zotero_pdf_snapshot", "db_path": str(resolved), "annotation_count": len(annotations)})
    return snapshot


def diff_zotero_pdf_annotation_snapshots(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    diff = diff_annotation_lists(before.get("annotations", []), after.get("annotations", []))
    diff.update(
        {
            "kind": "zotero_pdf_reader",
            "before_count": len(before.get("annotations", [])),
            "after_count": len(after.get("annotations", [])),
            "errors": [] if after.get("ok") else [after.get("error", "unknown Zotero PDF annotation error")],
        }
    )
    return diff


def begin_pdf_read_session(path: Path | None = None, reader: str = "") -> dict[str, Any]:
    session = {
        "started_at": now(),
        "reader": reader or "system_default",
        "path": str(path) if path else "",
    }
    append_event({"type": "pdf_read_session_started", **session})
    return session


def finish_pdf_read_session(session: dict[str, Any]) -> dict[str, Any]:
    ended_at = now()
    completed = {
        **session,
        "ended_at": ended_at,
        "duration_seconds": session_duration_seconds(session.get("started_at", ""), ended_at),
    }
    append_event({"type": "pdf_read_session_finished", **completed})
    return completed
