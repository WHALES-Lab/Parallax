"""Shared Semantic Scholar Graph API client with process-wide rate limiting."""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from typing import Any

from core.local_llm import load_project_env


GRAPH_API = "https://api.semanticscholar.org/graph/v1"
REQUEST_INTERVAL_SECONDS = 1.2
_REQUEST_LOCK = threading.Lock()
_LAST_REQUEST_AT = 0.0


def wait_for_request_slot() -> None:
    """Keep all Graph API calls below the cumulative one-request-per-second limit."""
    global _LAST_REQUEST_AT
    with _REQUEST_LOCK:
        delay = REQUEST_INTERVAL_SECONDS - (time.monotonic() - _LAST_REQUEST_AT)
        if _LAST_REQUEST_AT and delay > 0:
            time.sleep(delay)
        _LAST_REQUEST_AT = time.monotonic()


def request_json(url: str, timeout: float = 15) -> tuple[dict[str, Any], str]:
    load_project_env()
    headers = {
        "Accept": "application/json",
        "User-Agent": "Parallax-CLI/1.0",
    }
    api_key = str(
        os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
        or os.environ.get("S2_API_KEY")
        or ""
    ).strip()
    if api_key:
        headers["x-api-key"] = api_key
    request = urllib.request.Request(url, headers=headers)
    for attempt in range(3):
        wait_for_request_slot()
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            return (payload if isinstance(payload, dict) else {}), "ok"
        except urllib.error.HTTPError as error:
            if error.code in {429, 500, 502, 503, 504} and attempt < 2:
                retry_after = error.headers.get("retry-after", "") if error.headers else ""
                try:
                    delay = min(6.0, max(1.2 * (attempt + 1), float(retry_after)))
                except ValueError:
                    delay = 1.2 * (attempt + 1)
                time.sleep(delay)
                continue
            return {}, f"HTTP {error.code}"
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as error:
            if attempt < 2:
                time.sleep(0.5)
                continue
            return {}, str(error)
    return {}, "request failed"
