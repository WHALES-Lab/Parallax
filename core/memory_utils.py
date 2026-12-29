"""Shared cleanup helpers for observed interaction memory."""

from __future__ import annotations

import json
import re
from typing import Any


def dedupe_preserve_order(items: list[Any]) -> list[Any]:
    deduped: list[Any] = []
    seen = set()
    for item in items:
        signature = json.dumps(item, sort_keys=True, default=str) if isinstance(item, (dict, list)) else str(item)
        if signature in seen:
            continue
        seen.add(signature)
        deduped.append(item)
    return deduped


def clean_low_signal_summary(summary: str, fallback: str = "Observed interaction") -> str:
    text = " ".join(str(summary or "").split())
    if not text:
        return fallback
    low_signal = {
        "opened: opened": "Opened page",
        "closed: closed": "Closed page",
        "page_closed: page_closed": "Closed page",
        "opened_page: opened_page": "Opened page",
    }
    if text.lower() in low_signal:
        return low_signal[text.lower()]
    repeated = re.fullmatch(r"([A-Za-z_ -]+):\s*\1", text, flags=re.IGNORECASE)
    if repeated:
        action = repeated.group(1).replace("_", " ").strip().capitalize()
        return action or fallback
    return text


def normalized_summary_lines(lines: list[str]) -> list[str]:
    return dedupe_preserve_order([clean_low_signal_summary(line) for line in lines])
