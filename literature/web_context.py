"""Utilities for turning browser interaction logs into context memory."""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

from core.memory_utils import clean_low_signal_summary, dedupe_preserve_order, normalized_summary_lines


INTERACTIONS_DIR = Path(".project_cli") / "interactions"
WEB_INTERACTIONS_DIR = INTERACTIONS_DIR / "web"
LATEST_WEB_SESSION = WEB_INTERACTIONS_DIR / "web-session.jsonl"
LATEST_WEB_MEMORY = WEB_INTERACTIONS_DIR / "web-memory.json"
LATEST_WEB_DEBUG = WEB_INTERACTIONS_DIR / "web-debug.json"


def parse_timestamp(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    events = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                events.append({"type": "parse_error", "raw": line})
    return events


def write_jsonl(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=True) + "\n")


def compact(value: str, limit: int = 160) -> str:
    cleaned = " ".join(value.split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3].rstrip() + "..."


def last_url(events: list[dict[str, Any]]) -> str | None:
    for event in reversed(events):
        if event.get("type") in {"closed", "opened"}:
            continue
        if event.get("url"):
            return event["url"]
    return None


def event_label(event: dict[str, Any]) -> str:
    for key in ("label", "text", "value", "nearbyText", "placeholder", "ariaLabel", "name"):
        value = event.get(key)
        if isinstance(value, str) and value.strip():
            return compact(value, 120)
    return event.get("selector") or event.get("type", "event")


def event_actor(event: dict[str, Any], previous_user_event: dict[str, Any] | None = None) -> str:
    event_type = event.get("type")
    if event_type in {"click", "input", "change", "submit", "selection"}:
        return "user"
    if event_type in {"opened", "closed", "prefill"}:
        return "system"
    if event_type == "snapshot":
        return "web"
    if event_type == "urlchange":
        if recent_user_trigger(event, previous_user_event):
            return "user"
        return "web"
    if event_type == "parse_error":
        return "system"
    return "web"


def recent_user_trigger(event: dict[str, Any], previous_user_event: dict[str, Any] | None, seconds: float = 3.0) -> bool:
    if not previous_user_event:
        return False
    event_time = parse_timestamp(str(event.get("timestamp") or ""))
    user_time = parse_timestamp(str(previous_user_event.get("timestamp") or ""))
    if not event_time or not user_time:
        return False
    if event_time.tzinfo and not user_time.tzinfo:
        event_time = event_time.replace(tzinfo=None)
    elif user_time.tzinfo and not event_time.tzinfo:
        user_time = user_time.replace(tzinfo=None)
    return 0 <= (event_time - user_time).total_seconds() <= seconds


def event_group_key(event: dict[str, Any]) -> dict[str, Any]:
    event_type = event.get("type", "event")
    if event_type == "snapshot":
        return {"type": "snapshot", "url": event.get("url", ""), "title": event.get("title", "")}
    if event_type == "urlchange":
        return {"type": "urlchange", "url": event.get("url", "")}
    if event_type == "prefill":
        return {
            "type": "prefill",
            "field": event.get("field", ""),
            "value": event.get("value", ""),
            "status": event.get("status", ""),
        }
    if event_type in {"click", "input", "change", "submit", "selection"}:
        return {
            "type": event_type,
            "label": event_label(event),
            "value": event.get("value", ""),
            "url": event.get("url", ""),
        }
    return {"type": event_type, "url": event.get("url", "")}


def readable_url_target(url: str) -> str:
    if not url:
        return "page"
    parsed = urlparse(url)
    host = parsed.netloc.replace("www.", "")
    path = parsed.path.strip("/")
    if "search" in path:
        return f"{host} search".strip()
    if path:
        label = path.split("/")[-1].replace("-", " ").replace("_", " ").strip()
        return f"{host} {compact(label, 50)}".strip() if label else host
    if host:
        return host
    return compact(url, 80)


def event_group_summary(event: dict[str, Any], count: int) -> str:
    event_type = event.get("type", "event")
    label = event_label(event)
    if event_type == "snapshot":
        base = f"Captured page snapshot at {compact(event.get('url', ''), 120)}"
    elif event_type == "urlchange":
        base = f"Page navigated to {compact(event.get('url', ''), 120)}"
    elif event_type == "prefill":
        base = f"System prefill {event.get('status', '')}: {event.get('field', '')} = {event.get('value', '')}"
    elif event_type == "opened":
        base = f"Opened {readable_url_target(str(event.get('url') or ''))}"
    elif event_type in {"closed", "page_closed"}:
        base = f"Closed {readable_url_target(str(event.get('url') or ''))}"
    elif event_type == "opened_page":
        base = f"Opened {readable_url_target(str(event.get('url') or ''))} in a new page"
    elif event_type in {"click", "input", "change", "submit", "selection"}:
        base = f"{event_type}: {label}"
    else:
        base = compact(event_text_blob(event) or label or event_type, 140)
    base = clean_low_signal_summary(base, fallback=f"Observed {event_type.replace('_', ' ')}")
    if count > 1:
        return f"{base} ({count} consecutive events)"
    return base


def event_text_blob(event: dict[str, Any]) -> str:
    return " | ".join(
        str(event.get(key, ""))
        for key in ("text", "label", "ariaLabel", "nearbyText", "visibleText", "url")
        if event.get(key)
    )


def is_price_filter_range_text(text: str) -> bool:
    return bool(re.search(r"\$\s?0\s*[–-]\s*\$?\s?[\d,]{2,6}\+?", text))


def ignored_event_reason(event: dict[str, Any]) -> str | None:
    text = event_text_blob(event).lower()
    url = str(event.get("url") or "").lower()
    if "google.com/sorry" in url or "about:blank" == url:
        return "verification_or_blank_page"
    if "semanticscholar.org" in url and "our servers are having a bit of trouble" in text and "error: 405" in text:
        return "verification_or_interstitial"
    if "__cf_chl_rt_tk" in url or "checking your browser" in text or "just a moment" in text or "@keyframes" in text:
        return "verification_or_interstitial"
    if "allow all cookies" in text or "acm is now open access" in text:
        return "cookie_or_site_banner"
    if not text:
        return None
    if re.search(r"\b(ad|sponsored|learn more|advertisement)\b", text):
        return "advertisement_or_sponsored_content"
    if event.get("type") == "click" and event.get("tag") in {"svg", "path"} and not event.get("label") and not event.get("text"):
        return "decorative_or_icon_click"
    return None


def ignored_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ignored = []
    for index, event in enumerate(events):
        reason = ignored_event_reason(event)
        if not reason:
            continue
        ignored.append(
            {
                "event_index": index,
                "reason": reason,
                "type": event.get("type", "event"),
                "actor": event_actor(event),
                "summary": compact(event_text_blob(event) or event_label(event), 240),
                "url": event.get("url"),
                "timestamp": event.get("timestamp"),
            }
        )
    return ignored


def compress_event_groups(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    previous_user_event: dict[str, Any] | None = None

    for index, event in enumerate(events):
        actor = event_actor(event, previous_user_event)
        key = event_group_key(event)
        timestamp = event.get("timestamp")
        parsed_time = parse_timestamp(timestamp)
        trigger: dict[str, Any] | None = None
        if event.get("type") == "urlchange" and previous_user_event:
            trigger = {
                "event_type": previous_user_event.get("type"),
                "label": event_label(previous_user_event),
                "timestamp": previous_user_event.get("timestamp"),
            }

        if groups and groups[-1]["key"] == key and groups[-1]["actor"] == actor:
            group = groups[-1]
            group["count"] += 1
            group["last_event_index"] = index
            group["end_time"] = timestamp
            if parsed_time and group.get("_start_dt"):
                group["duration_seconds"] = max(0.0, round((parsed_time - group["_start_dt"]).total_seconds(), 3))
            group["summary"] = event_group_summary(event, group["count"])
        else:
            group = {
                "actor": actor,
                "type": event.get("type", "event"),
                "key": key,
                "summary": event_group_summary(event, 1),
                "count": 1,
                "first_event_index": index,
                "last_event_index": index,
                "start_time": timestamp,
                "end_time": timestamp,
                "duration_seconds": 0.0,
                "url": event.get("url"),
                "_start_dt": parsed_time,
            }
            if trigger:
                group["triggered_by_user_event"] = trigger
            groups.append(group)

        if actor == "user":
            previous_user_event = event

    for group in groups:
        group.pop("_start_dt", None)
    return compact_event_groups(groups)


def compact_event_groups(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    compacted: list[dict[str, Any]] = []
    by_signature: dict[str, dict[str, Any]] = {}
    for group in groups:
        signature = json.dumps(
            {
                "actor": group.get("actor"),
                "type": group.get("type"),
                "key": group.get("key"),
                "url": group.get("url"),
                "triggered_by_user_event": group.get("triggered_by_user_event"),
            },
            sort_keys=True,
        )
        existing = by_signature.get(signature)
        if existing:
            existing["count"] = int(existing.get("count") or 1) + int(group.get("count") or 1)
            existing["last_event_index"] = group.get("last_event_index", existing.get("last_event_index"))
            existing["end_time"] = group.get("end_time", existing.get("end_time"))
            existing["duration_seconds"] = round(
                float(existing.get("duration_seconds") or 0.0) + float(group.get("duration_seconds") or 0.0),
                3,
            )
            summary = event_group_summary({"type": existing.get("type"), "url": existing.get("url"), **(existing.get("key") or {})}, int(existing["count"]))
            existing["summary"] = re.sub(r"\((\d+) consecutive events\)", r"(repeated \1 total events)", summary)
            continue
        copied = dict(group)
        by_signature[signature] = copied
        compacted.append(copied)
    return compacted


def field_label(event: dict[str, Any]) -> str:
    for key in ("label", "placeholder", "ariaLabel", "name", "selector"):
        value = event.get(key)
        if isinstance(value, str) and value.strip():
            return compact(value, 80)
    nearby = event.get("nearbyText")
    if isinstance(nearby, str) and nearby.strip():
        return compact(nearby, 80)
    return "field"


def task_analysis_from_events(events: list[dict[str, Any]]) -> dict[str, Any] | None:
    for event in events:
        analysis = event.get("task_analysis")
        if isinstance(analysis, dict):
            return analysis
    return None


def meaningful_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    kept = []
    for event in events:
        if event.get("type") in {"click", "input", "change", "submit", "urlchange", "selection"}:
            kept.append(event)
    return kept[-30:]


def infer_constraints(events: list[dict[str, Any]]) -> list[str]:
    text_blob = "\n".join(event_text_blob(event) for event in events)
    signal_text_blob = text_blob
    constraints = []

    prices = sorted(set(re.findall(r"\$\s?\d{2,4}", signal_text_blob)))
    if prices:
        constraints.append(f"Prices visible or selected: {', '.join(prices[:6])}")

    return constraints


def infer_candidate_selections(events: list[dict[str, Any]]) -> list[str]:
    candidates = []
    candidate_words = re.compile(
        r"(\$\s?\d{2,4}|rating|stars?|reviews?|address|open now|reserve)",
        re.IGNORECASE,
    )
    for event in events:
        if event.get("type") not in {"click", "change", "submit"}:
            continue
        if ignored_event_reason(event):
            continue
        text = " | ".join(
            str(event.get(key, ""))
            for key in ("text", "label", "value", "nearbyText", "url")
            if event.get(key)
        )
        if candidate_words.search(text) and text:
            candidates.append(compact(text, 220))
    return dedupe_preserve_order(candidates)[:6]


def action_label(event: dict[str, Any]) -> str:
    text = " ".join(str(event.get(key, "")) for key in ("text", "label", "ariaLabel") if event.get(key))
    for action in ("See all options", "See availability", "Select", "Reserve"):
        if re.search(rf"\b{re.escape(action)}\b", text, re.IGNORECASE):
            return action
    return event.get("type", "click")


def visited_sources(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sources = []
    seen = set()
    task_urls = {
        clean_url(str(event.get("url")))
        for event in events
        if event.get("type") == "opened" and event.get("url")
    }
    latest_title_by_url: dict[str, str] = {}
    for event in events:
        url = event.get("url")
        title = event.get("title")
        if isinstance(url, str) and isinstance(title, str) and title.strip():
            latest_title_by_url[url] = compact(title, 160)

    previous_user_event: dict[str, Any] | None = None
    previous_url = ""
    for index, event in enumerate(events):
        url = event.get("url")
        if not url or not str(url).startswith(("http://", "https://")):
            if event_actor(event) == "user":
                previous_user_event = event
            continue
        event_type = event.get("type")
        if event_type in {"opened", "closed", "snapshot"}:
            previous_url = str(url)
            continue
        if "google.com/sorry" in str(url):
            previous_url = str(url)
            continue
        cleaned_url = clean_url(str(url))
        if is_internal_hash_navigation(previous_url, str(url)):
            previous_url = str(url)
            continue
        if cleaned_url in task_urls and event_type == "urlchange":
            previous_url = str(url)
            continue
        if "errorc_searchstring_not_found" in str(url):
            previous_url = str(url)
            continue
        if any(skip in url for skip in ("google.com/search", "google.com/maps/search")) and event.get("type") != "click":
            if event_actor(event, previous_user_event) == "user":
                previous_user_event = event
            previous_url = str(url)
            continue
        title = latest_title_by_url.get(url) or event.get("title") or event_label(event)
        actor = event_actor(event, previous_user_event)
        actor_confidence = "high" if actor == "user" else "medium"
        actor_note = ""
        if actor == "web" and event.get("type") == "urlchange" and navigation_looks_user_initiated(previous_url, str(url)):
            actor = "inferred_user"
            actor_confidence = "low"
            actor_note = "Inferred from navigation away from a search results page; no low-level click event was captured."
        key = (cleaned_url, title)
        if key in seen:
            if actor == "user":
                previous_user_event = event
            previous_url = str(url)
            continue
        seen.add(key)
        sources.append(
            {
                "event_index": index,
                "url": cleaned_url,
                "title": compact(str(title), 160),
                "action": event.get("type", "observed"),
                "actor": actor,
                "actor_confidence": actor_confidence,
                "actor_note": actor_note,
            }
        )
        if actor == "user":
            previous_user_event = event
        previous_url = str(url)
    return sources[-10:]


def host_of(url: str) -> str:
    try:
        return urlparse(url).netloc.lower().removeprefix("www.")
    except ValueError:
        return ""


def is_internal_hash_navigation(previous_url: str, current_url: str) -> bool:
    if not previous_url:
        return False
    try:
        previous = urlparse(previous_url)
        current = urlparse(current_url)
    except ValueError:
        return False
    return (
        previous.scheme == current.scheme
        and previous.netloc == current.netloc
        and previous.path == current.path
        and previous.query == current.query
        and previous.fragment != current.fragment
    )


def clean_url(url: str) -> str:
    try:
        parsed = urlparse(url)
    except ValueError:
        return url
    noisy_keys = {
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_content",
        "utm_term",
        "gclid",
        "gbraid",
        "gad_source",
        "gad_campaignid",
        "sei",
        "label",
        "sid",
        "aid",
        "srpvid",
        "efdco",
        "src",
        "src_elem",
        "lang",
    }
    filtered = [(key, value) for key, value in parse_qs(parsed.query, keep_blank_values=True).items() if key not in noisy_keys]
    query = urlencode(filtered, doseq=True)
    return urlunparse((parsed.scheme, parsed.netloc, parsed.path, parsed.params, query, parsed.fragment))


def navigation_looks_user_initiated(previous_url: str, current_url: str) -> bool:
    previous_host = host_of(previous_url)
    current_host = host_of(current_url)
    if not previous_host or not current_host or previous_host == current_host:
        return False
    if previous_host in {"google.com", "bing.com", "duckduckgo.com"}:
        return True
    return False


def parse_place_candidate_text(text: str, event: dict[str, Any]) -> dict[str, Any] | None:
    if not text:
        return None
    parts = [part.strip() for part in text.split("|") if part.strip()]
    clue_parts = [
        part
        for part in parts
        if re.search(r"\b[1-5]\.\d\b|reviews?|address|open|restaurant|museum|reserve|directions", part, re.IGNORECASE)
    ]
    if clue_parts:
        text = max(clue_parts, key=len)
    lower = text.lower()
    if not any(token in lower for token in ("stars", "reviews", "address", "open", "restaurant", "museum", "reserve", "directions")):
        return None
    ratings = re.findall(r"\b[1-5]\.\d\b", text)
    review_counts = re.findall(r"\b[\d,]{2,9}\s+reviews?\b", text, re.IGNORECASE)
    candidate = {
        "source": "heuristic",
        "site": "google_maps" if "google.com/maps" in str(event.get("url", "")).lower() else "web",
        "action": action_label(event),
        "url": event.get("url", ""),
        "raw_text": compact(text, 1000),
        "confidence": "low",
    }
    if ratings:
        candidate["rating"] = ratings[0]
        candidate["confidence"] = "medium"
    if review_counts:
        candidate["reviews"] = review_counts[0]
    name = re.split(r"\s+\d\.\d\b|\s+\d{2,6}\s+reviews?\b|\s+Open\b|\s+Closed\b", text, maxsplit=1, flags=re.IGNORECASE)[0].strip(" |")
    if name:
        candidate["name"] = compact(name, 120)
    return candidate if candidate.get("name") or candidate.get("rating") else None


def structured_place_candidates(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates = []
    seen = set()
    for index, event in enumerate(events):
        if event.get("type") not in {"click", "submit", "change"} or ignored_event_reason(event):
            continue
        candidate = parse_place_candidate_text(event_text_blob(event), event)
        if not candidate:
            continue
        candidate["event_index"] = index
        signature = json.dumps({"name": candidate.get("name"), "rating": candidate.get("rating"), "url": candidate.get("url")}, sort_keys=True)
        if signature in seen:
            continue
        seen.add(signature)
        candidates.append(candidate)
    return candidates[-8:]


def candidate_summary(candidate: dict[str, Any]) -> str:
    parts = []
    if candidate.get("name"):
        parts.append(str(candidate["name"]))
    if candidate.get("price"):
        parts.append(str(candidate["price"]))
    if candidate.get("rating"):
        rating = str(candidate["rating"])
        if candidate.get("reviews"):
            rating += f" ({candidate['reviews']})"
        parts.append(f"rating: {rating}")
    if candidate.get("address"):
        parts.append(str(candidate["address"]))
    action = candidate.get("action")
    if action:
        parts.append(f"action: {action}")
    return " | ".join(parts) if parts else compact(candidate.get("raw_text", "Candidate"), 180)


def candidate_text(event: dict[str, Any]) -> str:
    return " | ".join(
        compact(str(event.get(key, "")), 220)
        for key in ("text", "label", "value", "nearbyText", "url")
        if event.get(key)
    )


def looks_like_candidate(text: str) -> bool:
    lower = text.lower()
    if is_price_filter_range_text(text):
        return False
    if any(marker in lower for marker in ("properties found", "search results updated", "sorted by", "filter by", "popular filters")):
        return False
    return bool(
        re.search(
            r"(\$\s?\d{2,4}|rating|stars?|reviews?|address|open now|reserve|select)",
            text,
            re.IGNORECASE,
        )
    )


def semantic_timeline(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    timeline: list[dict[str, Any]] = []
    latest_field_values: dict[str, str] = {}
    last_url_seen = ""

    for index, event in enumerate(events):
        event_type = event.get("type", "event")
        timestamp = event.get("timestamp")
        url = event.get("url")

        if event_type == "opened":
            analysis = event.get("task_analysis") or {}
            task = analysis.get("task") or "web task"
            timeline.append(
                {
                    "kind": "task_started",
                    "summary": f"Opened web task: {task}",
                    "timestamp": timestamp,
                    "url": url,
                    "event_index": index,
                }
            )
            known = analysis.get("known_constraints") or {}
            for key, value in known.items():
                timeline.append(
                    {
                        "kind": "prompt_constraint",
                        "summary": f"Prompt constraint: {key} = {value}",
                        "timestamp": timestamp,
                        "url": url,
                        "event_index": index,
                        "field": key,
                        "value": value,
                    }
                )
            continue

        if event_type == "urlchange" and url and url != last_url_seen:
            last_url_seen = url
            timeline.append(
                {
                    "kind": "navigation",
                    "summary": f"Navigated to {compact(url, 140)}",
                    "timestamp": timestamp,
                    "url": url,
                    "event_index": index,
                }
            )
            continue

        if event_type == "prefill":
            field = event.get("field", "field")
            value = event.get("value", "")
            status = event.get("status", "unknown")
            timeline.append(
                {
                    "kind": "system_prefill",
                    "summary": f"System prefill {status}: {field} = {value}",
                    "timestamp": timestamp,
                    "url": url,
                    "event_index": index,
                    "field": field,
                    "value": value,
                    "status": status,
                }
            )
            continue

        if event_type in {"input", "change"}:
            value = str(event.get("value", "")).strip()
            if not value:
                continue
            field = field_label(event)
            before = latest_field_values.get(field)
            if before == value:
                continue
            latest_field_values[field] = value
            action = "Set" if before is None else "Changed"
            summary = f"{action} {field} to {compact(value, 100)}"
            item: dict[str, Any] = {
                "kind": "constraint_change",
                "summary": summary,
                "timestamp": timestamp,
                "url": url,
                "event_index": index,
                "field": field,
                "value": value,
            }
            if before is not None:
                item["before"] = before
            timeline.append(item)
            continue

        if event_type in {"click", "submit"}:
            if ignored_event_reason(event):
                continue
            text = candidate_text(event)
            if not text:
                continue
            kind = "candidate_selected" if looks_like_candidate(text) else "page_action"
            summary = "Selected candidate/result area" if kind == "candidate_selected" else "Clicked page control"
            timeline.append(
                {
                    "kind": kind,
                    "summary": f"{summary}: {compact(text, 180)}",
                    "timestamp": timestamp,
                    "url": url,
                    "event_index": index,
                    "text": compact(text, 500),
                }
            )

    deduped: list[dict[str, Any]] = []
    previous_signature = ""
    for item in timeline:
        signature = json.dumps(
            {
                "kind": item.get("kind"),
                "summary": item.get("summary"),
                "field": item.get("field"),
                "value": item.get("value"),
                "url": item.get("url"),
            },
            sort_keys=True,
        )
        if signature != previous_signature:
            deduped.append(item)
        previous_signature = signature
    return deduped


def final_constraints_from_timeline(timeline: list[dict[str, Any]], inferred_constraints: list[str]) -> list[str]:
    constraints = list(inferred_constraints)
    latest_by_field: dict[str, Any] = {}
    for item in timeline:
        if item.get("kind") in {"prompt_constraint", "constraint_change"} and item.get("field"):
            latest_by_field[str(item["field"])] = item.get("value")
    for field, value in latest_by_field.items():
        line = f"{field}: {value}"
        if line not in constraints:
            constraints.append(line)
    return constraints


def provider_metadata(events: list[dict[str, Any]], task_analysis: dict[str, Any], last_observed_url: str | None) -> dict[str, Any]:
    suggested = task_analysis.get("suggested_url", "")
    used_url = last_observed_url or suggested
    if "google.com/maps" in used_url:
        used = "google_maps"
        reason = "Google Maps used for place discovery and local result observation."
    elif "google.com/search" in used_url:
        used = "google_search"
        reason = "Google Search used for general research and source observation."
    else:
        used = urlparse(used_url).netloc.replace("www.", "") or None
        reason = "Observed the user-selected web source." if used else ""
    return {
        "requested": None,
        "used": used,
        "requested_url": None,
        "suggested_url": suggested,
        "last_url": last_observed_url,
        "exact_prefill_supported": False,
        "reason": reason,
    }


def interaction_action_from_group(group: dict[str, Any]) -> str:
    group_type = group.get("type")
    if group_type in {"opened", "opened_page"}:
        return "opened_page"
    if group_type in {"closed", "page_closed"}:
        return "closed_page"
    if group_type == "prefill":
        return "system_prefill"
    if group_type == "snapshot":
        return "page_snapshot"
    if group_type == "urlchange":
        return "navigation"
    if group_type == "click":
        text = group.get("summary", "").lower()
        if "select" in text or "see all options" in text:
            return "selected_candidate"
        return "clicked_control"
    if group_type in {"input", "change"}:
        return "changed_field"
    return str(group_type or "event")


def interaction_timeline_from_groups(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    timeline = []
    for group in groups:
        item = {
            "actor": group.get("actor"),
            "action": interaction_action_from_group(group),
            "summary": group.get("summary"),
            "count": group.get("count", 1),
            "duration_seconds": group.get("duration_seconds", 0.0),
            "start_time": group.get("start_time"),
            "end_time": group.get("end_time"),
            "url": group.get("url"),
        }
        if group.get("triggered_by_user_event"):
            item["triggered_by_user_event"] = group["triggered_by_user_event"]
        timeline.append(item)
    return timeline


def compact_interaction_timeline(timeline: list[dict[str, Any]]) -> list[dict[str, Any]]:
    compacted: list[dict[str, Any]] = []
    by_signature: dict[str, dict[str, Any]] = {}
    for item in timeline:
        signature = json.dumps(
            {
                "actor": item.get("actor"),
                "action": item.get("action"),
                "summary": clean_low_signal_summary(str(item.get("summary") or ""), fallback=str(item.get("action") or "Observed interaction")),
                "url": item.get("url"),
                "triggered_by_user_event": item.get("triggered_by_user_event"),
            },
            sort_keys=True,
        )
        existing = by_signature.get(signature)
        if existing:
            existing["count"] = int(existing.get("count") or 1) + int(item.get("count") or 1)
            existing["duration_seconds"] = round(
                float(existing.get("duration_seconds") or 0.0) + float(item.get("duration_seconds") or 0.0),
                3,
            )
            if item.get("end_time"):
                existing["end_time"] = item.get("end_time")
            if existing["count"] > 1 and existing.get("summary") and "(repeated" not in str(existing["summary"]):
                existing["summary"] = f"{existing['summary']} (repeated {existing['count']} total events)"
            elif existing.get("summary"):
                existing["summary"] = re.sub(r"\(repeated \d+ total events\)", f"(repeated {existing['count']} total events)", str(existing["summary"]))
            continue
        copied = dict(item)
        by_signature[signature] = copied
        compacted.append(copied)
    return compacted


def classify_outcome(
    events: list[dict[str, Any]],
    timeline: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    constraints: list[str],
    task_type: str = "",
    sources: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    evidence = []
    statuses = []
    sources = sources or []
    text = "\n".join(event_text_blob(event) for event in events).lower()
    urls = "\n".join(str(event.get("url", "")) for event in events).lower()
    if constraints:
        statuses.append("constraints_set")
        evidence.append("Observed or parsed task constraints.")
    verification_seen = "google.com/sorry" in urls or "unusual traffic" in text
    if verification_seen:
        evidence.append("Google verification/interstitial page appeared during browsing.")
    if candidates:
        if task_type == "place_discovery":
            statuses.append("place_candidate_selected")
            evidence.append("Observed place candidate or local result action.")
        else:
            statuses.append("candidate_selected")
            evidence.append("Observed candidate/result selection action.")
    if task_type == "search_research" and sources:
        statuses.append("sources_visited")
        evidence.append("Observed source/result pages visited.")
    elif not candidates and any(item.get("action") == "selected_candidate" for item in timeline):
        statuses.append("candidate_selected")
        evidence.append("Observed candidate/result selection action, but structured details were not recoverable.")
    if verification_seen and not candidates:
        statuses.append("verification_interrupted")
    user_actions = [item for item in timeline if item.get("actor") == "user"]
    if not user_actions and not statuses:
        statuses.append("manual_browsing")
        evidence.append("No high-confidence user task action was detected.")
    status = statuses[-1] if statuses else "manual_browsing"
    confidence = "medium"
    if status in {"candidate_selected", "place_candidate_selected"} and candidates:
        confidence = "medium"
    elif status == "sources_visited" and sources:
        confidence = "medium"
    elif status == "verification_interrupted":
        confidence = "high"
    elif status == "constraints_set" and constraints:
        confidence = "low"
    return {"status": status, "confidence": confidence, "evidence": evidence}


def memory_uncertainties(
    events: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    provider: dict[str, Any],
    ignored: list[dict[str, Any]],
    base_uncertainties: list[str],
) -> list[str]:
    uncertainties = list(base_uncertainties)
    urls = "\n".join(str(event.get("url", "")) for event in events).lower()
    if provider.get("requested") and provider.get("requested") != provider.get("used"):
        uncertainties.append("Requested provider differs from the provider ultimately used.")
    if ignored:
        uncertainties.append(f"{len(ignored)} likely noisy event(s) were ignored in candidate extraction.")
    if "google.com/sorry" in urls or "unusual traffic" in "\n".join(event_text_blob(event) for event in events).lower():
        uncertainties.append("A Google verification/interstitial page appeared; some automated search pages may be incomplete.")
    return dedupe_preserve_order([item for item in uncertainties if item])


def readable_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    fields = {
        "summary": candidate_summary(candidate),
        "name": candidate.get("name"),
        "price": candidate.get("price"),
        "rating": candidate.get("rating"),
        "action": candidate.get("action"),
        "site": candidate.get("site"),
        "confidence": candidate.get("confidence"),
        "url": clean_url(str(candidate.get("url") or "")) if candidate.get("url") else None,
    }
    return {key: value for key, value in fields.items() if value not in (None, "", [])}


def dedupe_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen = set()
    for candidate in candidates:
        signature = json.dumps(
            {
                "summary": candidate_summary(candidate),
                "name": candidate.get("name"),
                "price": candidate.get("price"),
                "rating": candidate.get("rating"),
                "action": candidate.get("action"),
                "site": candidate.get("site"),
                "url": candidate.get("url"),
            },
            sort_keys=True,
        )
        if signature in seen:
            continue
        seen.add(signature)
        deduped.append(candidate)
    return deduped


def split_constraints_for_memory(constraints: list[str]) -> tuple[list[str], list[str]]:
    observed_prefixes = (
        "Prices visible or selected:",
        "Date preference:",
    )
    task_constraints = []
    observed_signals = []
    for constraint in constraints:
        if constraint.startswith(observed_prefixes):
            observed_signals.append(constraint)
        else:
            task_constraints.append(constraint)
    return task_constraints, observed_signals


def readable_trace(interaction_timeline: list[dict[str, Any]], limit: int = 12) -> list[dict[str, Any]]:
    trace = []
    for item in interaction_timeline:
        action = item.get("action")
        if action == "page_snapshot":
            continue
        trace.append(
            {
                "actor": item.get("actor"),
                "action": action,
                "summary": item.get("summary"),
                "count": item.get("count", 1),
                "duration_seconds": item.get("duration_seconds", 0.0),
                "url": clean_url(str(item.get("url") or "")) if item.get("url") else None,
                "triggered_by_user_event": item.get("triggered_by_user_event"),
            }
        )
    return trace[-limit:]


def validation_report(
    task_type: str,
    task_analysis: dict[str, Any],
    last_observed_url: str | None,
    final_constraints: list[str],
    selected: list[dict[str, Any]],
) -> dict[str, Any]:
    constraints = task_analysis.get("known_constraints") or {}
    url = last_observed_url or task_analysis.get("suggested_url") or ""
    url_text = url.lower()
    matched = []
    potential_mismatches = []
    notes = []

    def mark(label: str, ok: bool, detail: str = "") -> None:
        item = f"{label}: {detail}" if detail else label
        if ok:
            matched.append(item)
        else:
            potential_mismatches.append(item)

    if task_type == "place_discovery":
        query = str(constraints.get("query") or "").strip()
        location = str(constraints.get("location") or "").strip()
        if location:
            tokens = [token for token in re.split(r"\W+", location.lower()) if len(token) > 2]
            mark("Location", all(token in url_text for token in tokens), location)
        if query:
            notes.append("Place searches are validated primarily from observed page interactions, not URL structure.")
    elif task_type == "search_research":
        query = str(constraints.get("query") or "").strip()
        if query:
            query_terms = [term.lower() for term in re.split(r"\W+", query) if len(term) > 3][:6]
            mark("Search query", any(term in url_text for term in query_terms), query)

    return {
        "matched": matched,
        "potential_mismatches": potential_mismatches,
        "notes": notes,
    }


def readable_memory_summary(
    prompt: str,
    task_type: str,
    task_analysis: dict[str, Any],
    provider: dict[str, Any],
    outcome: dict[str, Any],
    final_constraints: list[str],
    place_candidates: list[dict[str, Any]],
    sources: list[dict[str, Any]],
    interaction_timeline: list[dict[str, Any]],
    uncertainties: list[str],
) -> dict[str, Any]:
    task_label = task_analysis.get("task") or task_type or "web task"
    task_constraints, observed_signals = split_constraints_for_memory(final_constraints)
    selected = dedupe_candidates(place_candidates)
    validation = validation_report(task_type, task_analysis, provider.get("last_url"), final_constraints, selected)
    memory = {
        "what_happened": f"Observed {task_label}: {prompt}" if prompt else f"Observed {task_label}.",
        "result": outcome,
        "provider": {
            "requested": provider.get("requested"),
            "used": provider.get("used"),
            "note": provider.get("reason"),
        },
        "constraints": task_constraints,
        "selected_candidates": [readable_candidate(candidate) for candidate in selected],
        "validation": validation,
        "trace": readable_trace(interaction_timeline),
        "uncertainties": uncertainties,
    }
    if observed_signals:
        memory["observed_signals"] = observed_signals
    if task_type == "search_research":
        memory["visited_sources"] = [
            {
                "title": source.get("title"),
                "url": clean_url(str(source.get("url") or "")),
                "actor": source.get("actor"),
                "actor_confidence": source.get("actor_confidence"),
                "actor_note": source.get("actor_note"),
            }
            for source in sources
        ]
    return memory


def write_web_memory(
    events: list[dict[str, Any]],
    summary: dict[str, Any],
    output: Path = LATEST_WEB_MEMORY,
    source_path: Path = LATEST_WEB_SESSION,
    task_prompt: str = "",
) -> dict[str, Any]:
    timeline = summary.get("semantic_timeline") or semantic_timeline(events)
    event_groups = compress_event_groups(events)
    task_analysis = task_analysis_from_events(events) or {}
    last_observed_url = summary.get("last_url")
    place_candidates = summary.get("place_candidates") or []
    sources = summary.get("visited_sources") or []
    task_type = str(task_analysis.get("task_type") or "")
    final_constraints = final_constraints_from_timeline(timeline, summary.get("constraints") or [])
    ignored = ignored_events(events)
    interaction_timeline = compact_interaction_timeline(interaction_timeline_from_groups(event_groups))
    provider = provider_metadata(events, task_analysis, last_observed_url)
    all_candidates = place_candidates
    outcome = classify_outcome(events, interaction_timeline, all_candidates, final_constraints, task_type, sources)
    uncertainties = memory_uncertainties(
        events,
        all_candidates,
        provider,
        ignored,
        (summary.get("semantic_memory") or {}).get("uncertainties", []),
    )
    prompt = task_prompt or task_analysis.get("prefill_query") or task_analysis.get("known_constraints", {}).get("query", "")
    readable_summary = readable_memory_summary(
        prompt,
        task_type,
        task_analysis,
        provider,
        outcome,
        final_constraints,
        place_candidates,
        sources,
        interaction_timeline,
        uncertainties,
    )
    debug_path = output.with_name("web-debug.json")
    debug_memory = {
        "created_at": datetime.now().replace(microsecond=0).isoformat(),
        "task_analysis": task_analysis,
        "provider": provider,
        "outcome": outcome,
        "event_group_count": len(event_groups),
        "event_groups": event_groups,
        "interaction_timeline": interaction_timeline,
        "semantic_timeline": timeline,
        "final_constraints": final_constraints,
        "candidate_selection": summary.get("candidate_selections") or [],
        "place_candidates": place_candidates,
        "visited_sources": sources,
        "ignored_events": ignored,
        "uncertainties": uncertainties,
        "raw_events_omitted": True,
        "raw_events_path": str(source_path),
    }
    memory = {
        "created_at": datetime.now().replace(microsecond=0).isoformat(),
        "summary": readable_summary,
        "task_prompt": prompt,
        "task_type": task_type or task_analysis.get("task"),
        "task_schema": task_analysis.get("task_schema") or {},
        "last_url": last_observed_url,
        "raw_event_count": len(events),
        "raw_events_path": str(source_path),
        "debug_path": str(debug_path),
        "resume": {
            "suggested_url": task_analysis.get("suggested_url"),
            "task_type": task_type or task_analysis.get("task"),
        },
        "debug": {
            "details_omitted": True,
            "details_path": str(debug_path),
            "raw_events_path": str(source_path),
            "note": "Verbose timelines and raw browser events are stored separately so this memory file stays readable.",
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    debug_path.write_text(json.dumps(debug_memory, indent=2, ensure_ascii=True), encoding="utf-8")
    output.write_text(json.dumps(memory, indent=2, ensure_ascii=True), encoding="utf-8")
    return memory


def append_validation_lines(lines: list[str], validation: dict[str, Any]) -> None:
    matched = validation.get("matched") or []
    mismatches = validation.get("potential_mismatches") or []
    notes = validation.get("notes") or []
    if not matched and not mismatches and not notes:
        return
    lines.append("")
    lines.append("Validation:")
    for item in matched:
        lines.append(f"- Matched: {item}")
    for item in mismatches:
        lines.append(f"- Check: {item}")
    for item in notes:
        lines.append(f"- Note: {item}")


def append_next_actions(lines: list[str]) -> None:
    lines.extend(
        [
            "",
            "Next actions:",
            "1. Approve observed context",
            "2. Revise with a note",
            "3. Open observed page again",
            "Press Enter to skip",
        ]
    )


def render_task_specific_context(summary: dict[str, Any]) -> str | None:
    task_type = summary.get("task_type") or ""
    if task_type not in {"place_discovery", "search_research"}:
        return None

    provider = summary.get("provider") or {}
    outcome = summary.get("outcome") or {}
    constraints = final_constraints_from_timeline(
        summary.get("semantic_timeline") or [],
        summary.get("constraints") or [],
    )
    task_constraints, observed_signals = split_constraints_for_memory(constraints)
    place_candidates = summary.get("place_candidates") or []
    semantic_timeline = summary.get("semantic_timeline") or []
    prompt_constraints = {
        item.get("field"): item.get("value")
        for item in semantic_timeline
        if item.get("kind") == "prompt_constraint"
    }
    task_analysis = {
        "task_type": task_type,
        "known_constraints": prompt_constraints,
        "task": task_type.replace("_", " "),
    }
    validation = validation_report(
        task_type,
        task_analysis,
        provider.get("last_url") or summary.get("last_url"),
        constraints,
        place_candidates,
    )

    title = "Observed Place Search" if task_type == "place_discovery" else "Observed Web Research"
    lines = [title]
    if provider.get("used"):
        lines.append(f"Source: {provider.get('used')}")
    if outcome:
        lines.append(
            f"Outcome: {outcome.get('status', 'unknown')} "
            f"({outcome.get('confidence', 'unknown')} confidence)"
        )

    if task_constraints:
        lines.extend(["", "Task constraints:"])
        lines.extend(f"- {item}" for item in task_constraints)
    if observed_signals:
        lines.extend(["", "Observed page signals:"])
        lines.extend(f"- {item}" for item in observed_signals[:6])

    if task_type == "place_discovery":
        lines.extend(["", "Selected places:"])
        if place_candidates:
            for index, candidate in enumerate(place_candidates, start=1):
                lines.append(f"{index}. {candidate_summary(candidate)}")
        else:
            lines.append("- None detected.")
    else:
        sources = summary.get("visited_sources") or []
        lines.extend(["", "Visited sources:"])
        if sources:
            for index, source in enumerate(sources[-6:], start=1):
                lines.append(
                    f"{index}. {source.get('title') or source.get('url')} | "
                    f"{source.get('url')}"
                )
        else:
            lines.append("- None detected.")

    append_validation_lines(lines, validation)
    uncertainties = (summary.get("semantic_memory") or {}).get("uncertainties") or []
    if uncertainties:
        lines.extend(["", "Uncertainties:"])
        lines.extend(f"- {item}" for item in uncertainties)
    append_next_actions(lines)
    return "\n".join(lines)


def build_semantic_memory(events: list[dict[str, Any]], llm_summary: dict[str, Any] | None = None) -> dict[str, Any]:
    if llm_summary:
        return {
            "observed_intent": llm_summary.get("observed_intent") or "unclear",
            "constraints": list(llm_summary.get("constraints") or []),
            "candidate_selections": list(llm_summary.get("candidate_selections") or []),
            "uncertainties": list(llm_summary.get("uncertainties") or []),
            "confirmation_question": llm_summary.get("confirmation_question") or "Is this observed context correct?",
            "source": "llm",
        }
    constraints = infer_constraints(events)
    task_analysis = task_analysis_from_events(events) or {}
    task_type = str(task_analysis.get("task_type") or "")
    place_candidates = structured_place_candidates(events)
    sources = visited_sources(events)
    candidates = [candidate_summary(candidate) for candidate in place_candidates] or infer_candidate_selections(events)
    return {
        "observed_intent": "User interacted with a web page to refine a task or select candidates.",
        "constraints": constraints,
        "candidate_selections": candidates,
        "place_candidates": place_candidates,
        "visited_sources": sources,
        "uncertainties": ["No local LLM summary was available; review inferred constraints carefully."],
        "confirmation_question": "Is this observed context correct?",
        "source": "heuristic",
    }


def summarize_web_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    if not events:
        return {
            "summary_lines": ["No web interaction events found."],
            "constraints": [],
            "last_url": None,
            "event_count": 0,
        }

    counts = Counter(event.get("type", "unknown") for event in events)
    summary_lines = [
        f"Observed {len(events)} browser event(s).",
        "Event types: " + ", ".join(f"{name}={count}" for name, count in sorted(counts.items())),
    ]
    url = last_url(events)
    if url:
        summary_lines.append(f"Last observed URL: {url}")

    for event in meaningful_events(events)[-12:]:
        event_type = event.get("type", "event")
        label = event_label(event)
        summary_lines.append(clean_low_signal_summary(f"{event_type}: {label}", fallback=f"Observed {event_type.replace('_', ' ')}"))
    summary_lines = normalized_summary_lines(summary_lines)

    constraints = infer_constraints(events)
    semantic_memory = build_semantic_memory(events)
    timeline = semantic_timeline(events)
    event_groups = compress_event_groups(events)
    place_candidates = structured_place_candidates(events)
    sources = visited_sources(events)
    ignored = ignored_events(events)
    task_analysis = task_analysis_from_events(events) or {}
    task_type = str(task_analysis.get("task_type") or "")
    provider = provider_metadata(events, task_analysis, url)
    interaction_timeline = compact_interaction_timeline(interaction_timeline_from_groups(event_groups))
    final_constraints = final_constraints_from_timeline(timeline, constraints)
    all_candidates = place_candidates
    outcome = classify_outcome(events, interaction_timeline, all_candidates, final_constraints, task_type, sources)
    uncertainties = memory_uncertainties(
        events,
        all_candidates,
        provider,
        ignored,
        semantic_memory.get("uncertainties", []),
    )
    semantic_memory["uncertainties"] = uncertainties
    return {
        "summary_lines": summary_lines,
        "constraints": constraints,
        "candidate_selections": semantic_memory["candidate_selections"],
        "place_candidates": place_candidates,
        "visited_sources": sources,
        "task_type": task_type,
        "task_schema": task_analysis.get("task_schema") or {},
        "semantic_memory": semantic_memory,
        "semantic_timeline": timeline,
        "event_groups": event_groups,
        "interaction_timeline": interaction_timeline,
        "ignored_events": ignored,
        "provider": provider,
        "outcome": outcome,
        "last_url": url,
        "event_count": len(events),
    }


def render_web_context(summary: dict[str, Any]) -> str:
    task_render = render_task_specific_context(summary)
    if task_render:
        return task_render

    lines = ["Observed web context:"]
    task_type = summary.get("task_type") or ""
    provider = summary.get("provider") or {}
    if provider.get("used") or provider.get("requested"):
        lines.extend(
            [
                f"Provider requested: {provider.get('requested') or 'none'}",
                f"Provider used: {provider.get('used') or 'unknown'}",
            ]
        )
        if provider.get("reason"):
            lines.append(f"Provider note: {provider['reason']}")

    outcome = summary.get("outcome") or {}
    if outcome:
        lines.extend(["", f"Outcome: {outcome.get('status', 'unknown')} ({outcome.get('confidence', 'unknown')} confidence)"])
        for item in outcome.get("evidence", []):
            lines.append(f"- {item}")

    constraints = final_constraints_from_timeline(summary.get("semantic_timeline") or [], summary.get("constraints") or [])
    task_constraints, observed_signals = split_constraints_for_memory(constraints)
    if task_constraints:
        lines.append("")
        for index, constraint in enumerate(task_constraints, start=1):
            lines.append(f"{index}. {constraint}")
    else:
        lines.append("1. No high-confidence semantic constraints inferred yet.")

    if observed_signals:
        lines.extend(["", "Observed page signals:"])
        for index, signal in enumerate(observed_signals, start=1):
            lines.append(f"{index}. {signal}")

    candidates = summary.get("candidate_selections") or []
    if candidates:
        lines.extend(["", "Candidate selections or clicked result areas:"])
        for index, candidate in enumerate(candidates, start=1):
            lines.append(f"{index}. {candidate}")

    place_candidates = summary.get("place_candidates") or []
    if place_candidates and task_type in {"place_discovery", ""}:
        lines.extend(["", "Structured place candidates:"])
        for index, candidate in enumerate(place_candidates, start=1):
            lines.append(f"{index}. {candidate_summary(candidate)}")
            details = []
            for key in ("name", "rating", "reviews", "action"):
                if candidate.get(key):
                    details.append(f"{key}: {candidate[key]}")
            if details:
                lines.append("   " + "; ".join(details))

    sources = summary.get("visited_sources") or []
    if sources and task_type == "search_research":
        lines.extend(["", "Visited sources:"])
        for index, source in enumerate(sources[-6:], start=1):
            title = source.get("title") or source.get("url")
            lines.append(f"{index}. {title} | {source.get('url')}")

    semantic = summary.get("semantic_memory") or {}
    uncertainties = semantic.get("uncertainties") or []
    if uncertainties:
        lines.extend(["", "Uncertainties:"])
        for item in uncertainties:
            lines.append(f"- {item}")

    timeline = summary.get("semantic_timeline") or []
    if timeline:
        lines.extend(["", "Semantic interaction timeline:"])
        for index, item in enumerate(timeline[-10:], start=1):
            lines.append(f"{index}. {item.get('summary', item.get('kind', 'Observed interaction'))}")

    event_groups = summary.get("event_groups") or []
    if event_groups:
        lines.extend(["", "Compressed event groups:"])
        for index, group in enumerate(event_groups[-8:], start=1):
            duration = group.get("duration_seconds", 0)
            duration_text = f", {duration}s" if duration else ""
            trigger = group.get("triggered_by_user_event")
            trigger_text = f" after user {trigger.get('event_type')}: {trigger.get('label')}" if trigger else ""
            lines.append(f"{index}. [{group.get('actor')}] {group.get('summary')}{duration_text}{trigger_text}")

    ignored = summary.get("ignored_events") or []
    if ignored:
        lines.extend(["", "Ignored noisy events:"])
        for index, item in enumerate(ignored[:5], start=1):
            lines.append(f"{index}. {item.get('reason')}: {item.get('summary')}")

    lines.extend(["", "Recent interaction trace:"])
    for line in summary.get("summary_lines", [])[-14:]:
        lines.append(f"- {line}")

    lines.extend(
        [
            "",
            "Next actions:",
            "1. Approve observed context",
            "2. Revise with a note",
            "3. Open observed page again",
            "Press Enter to skip",
        ]
    )
    return "\n".join(lines)
