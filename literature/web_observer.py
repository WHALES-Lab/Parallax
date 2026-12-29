#!/usr/bin/env python3
"""Observe manual browser interactions and save them as context memory.

Usage:
  python3 literature/web_observer.py https://www.google.com/search?q=research

The script opens a Playwright browser, injects lightweight event listeners, and
writes events to .project_cli/interactions/web/web-session.jsonl. It is the
browser-capture engine used internally by the Literature-review workflow.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Iterable

from urllib.parse import parse_qs, urljoin, urlparse
from uuid import uuid4

# The CLI also starts this file directly as a background worker.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.interaction_events import canonical_interaction_event
from core.platform_runtime import platform_key
from literature.web_context import LATEST_WEB_SESSION, write_jsonl


OBSERVED_BROWSER_PROFILE_ENV = "COLLAB_OBSERVED_BROWSER_PROFILE"


def observed_browser_profile_root(output: Path = LATEST_WEB_SESSION) -> Path:
    """Return the dedicated profile root for system-observed browser windows."""

    configured = str(os.environ.get(OBSERVED_BROWSER_PROFILE_ENV) or "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    return (output.parent / "observed-browser-profile").resolve()


def _browser_profile_is_locked(error: object) -> bool:
    message = str(error or "").casefold()
    return any(
        marker in message
        for marker in (
            "processsingleton",
            "profile appears to be in use",
            "user data directory is already in use",
            "singletonlock",
            "opening in existing browser session",
        )
    )


def launch_observed_browser_context(
    playwright: Any,
    profile_root: Path,
    *,
    headless: bool = False,
    session_id: str = "",
) -> tuple[Any, dict[str, Any]]:
    """Launch an episode-isolated context in the installed Google Chrome."""

    profile_root = profile_root.expanduser().resolve()
    profile_session = re.sub(r"[^A-Za-z0-9_.-]+", "-", session_id).strip("-")
    profile_session = profile_session or f"session-{uuid4().hex[:12]}"
    chrome_profile_root = profile_root / "google-chrome-sessions"
    chrome_profile_root.mkdir(parents=True, exist_ok=True)
    launch_options = {
        "headless": headless,
        # Let the page track the real Chrome window instead of retaining
        # Playwright's default fixed 1280x720 emulated viewport.
        "no_viewport": True,
        "args": [
            "--new-window",
            "--no-first-run",
            "--disable-session-crashed-bubble",
            "--disable-blink-features=AutomationControlled",
        ],
        "ignore_default_args": ["--enable-automation"],
    }
    last_error: Exception | None = None
    for attempt in range(2):
        suffix = "" if attempt == 0 else f"-retry-{uuid4().hex[:8]}"
        chrome_profile = chrome_profile_root / f"{profile_session}{suffix}"
        chrome_profile.mkdir(parents=True, exist_ok=True)
        try:
            context = playwright.chromium.launch_persistent_context(
                str(chrome_profile),
                channel="chrome",
                **launch_options,
            )
            return context, {
                "runtime": "google_chrome",
                "channel": "chrome",
                "profile": str(chrome_profile),
                "profile_session": profile_session,
                "fallback": False,
            }
        except Exception as chrome_error:
            last_error = chrome_error
            if not _browser_profile_is_locked(chrome_error):
                break

    if last_error is not None and _browser_profile_is_locked(last_error):
        raise RuntimeError(
            "Could not acquire an isolated observed-Chrome profile after retrying. "
            "Close any observed literature-search window and retry."
        ) from last_error

    raise RuntimeError(
        "Could not launch the installed Google Chrome. This workflow no longer "
        "falls back to the Playwright testing browser. Install or repair Google "
        f"Chrome, then retry. Chrome: {str(last_error)[:300]}"
    ) from last_error


OBSERVER_SCRIPT = r"""
(() => {
  if (window.__collabObserverInstalled) return;
  window.__collabObserverInstalled = true;
  window.__collabEvents = window.__collabEvents || [];

  function textOf(node) {
    if (!node) return "";
    const text = (node.innerText || node.textContent || node.value || "").toString();
    return text.replace(/\s+/g, " ").trim().slice(0, 500);
  }

  function labelFor(el) {
    if (!el) return "";
    const aria = el.getAttribute("aria-label");
    if (aria) return aria;
    const labelledBy = el.getAttribute("aria-labelledby");
    if (labelledBy) {
      const labelNode = document.getElementById(labelledBy);
      if (labelNode) return textOf(labelNode);
    }
    if (el.id) {
      const explicit = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
      if (explicit) return textOf(explicit);
    }
    const wrapped = el.closest("label");
    if (wrapped) return textOf(wrapped);
    return "";
  }

  function selectorFor(el) {
    if (!el || !el.tagName) return "";
    const tag = el.tagName.toLowerCase();
    const id = el.id ? `#${el.id}` : "";
    const cls = (el.className && typeof el.className === "string")
      ? "." + el.className.trim().split(/\s+/).slice(0, 3).join(".")
      : "";
    return `${tag}${id}${cls}`.slice(0, 180);
  }

  function nearbyText(el) {
    const chunks = [];
    let node = el;
    for (let i = 0; i < 7 && node; i += 1) {
      chunks.push(textOf(node));
      node = node.parentElement;
    }
    return chunks.filter(Boolean).join(" | ").slice(0, 1800);
  }

  function baseEvent(type, target) {
    const el = target instanceof Element ? target : null;
    const anchor = el ? el.closest("a[href]") : null;
    return {
      type,
      timestamp: new Date().toISOString(),
      url: location.href,
      href: anchor ? anchor.href : "",
      title: document.title,
      tag: el ? el.tagName.toLowerCase() : "",
      selector: selectorFor(el),
      text: textOf(el),
      label: labelFor(el),
      placeholder: el && el.getAttribute ? (el.getAttribute("placeholder") || "") : "",
      ariaLabel: el && el.getAttribute ? (el.getAttribute("aria-label") || "") : "",
      value: el && "value" in el ? String(el.value).slice(0, 500) : "",
      nearbyText: el ? nearbyText(el) : "",
    };
  }

  function emit(event) {
    if (window.__collabObserverClosing) return;
    if (typeof window.collabRecordEvent === "function") {
      try {
        window.collabRecordEvent(event);
        return;
      } catch (error) {
        event.deliveryError = String(error).slice(0, 200);
      }
    }
    window.__collabEvents.push(event);
  }

  document.addEventListener("click", event => {
    emit(baseEvent("click", event.target));
  }, true);

  document.addEventListener("input", event => {
    emit(baseEvent("input", event.target));
  }, true);

  document.addEventListener("change", event => {
    emit(baseEvent("change", event.target));
  }, true);

  document.addEventListener("submit", event => {
    emit(baseEvent("submit", event.target));
  }, true);

  function emitSelection() {
    const selection = window.getSelection ? window.getSelection().toString() : "";
    const cleaned = (selection || "").replace(/\s+/g, " ").trim();
    if (cleaned.length < 12) return;
    emit({
      type: "selection",
      timestamp: new Date().toISOString(),
      url: location.href,
      title: document.title,
      text: cleaned.slice(0, 1200),
    });
  }

  document.addEventListener("mouseup", emitSelection, true);
  document.addEventListener("keyup", event => {
    if (event.key && event.key.startsWith("Arrow")) emitSelection();
  }, true);

  window.__collabSnapshot = () => ({
    type: "snapshot",
    timestamp: new Date().toISOString(),
    url: location.href,
    title: document.title,
    visibleText: document.body ? textOf(document.body).slice(0, 4000) : "",
  });

  window.__collabDrainEvents = () => {
    const events = window.__collabEvents || [];
    window.__collabEvents = [];
    return events;
  };
})();
"""


LITERATURE_REVIEW_SCRIPT = r"""
(() => {
  if (window.__collabLiteratureReviewInstalled || window.__collabLiteratureReviewInstallScheduled) return;

  const installLiteratureReview = () => {
  if (window.__collabLiteratureReviewInstalled) return;
  window.__collabLiteratureReviewInstallScheduled = false;
  window.__collabLiteratureReviewInstalled = true;
  window.__collabLiteratureQueue = window.__collabLiteratureQueue || {};

  function emit(event) {
    if (window.__collabObserverClosing) return;
    const payload = Object.assign({
      timestamp: new Date().toISOString(),
      url: location.href,
      title: document.title,
      type: "literature_review_decision"
    }, event);
    if (typeof window.collabRecordEvent === "function") {
      try {
        window.collabRecordEvent(payload);
        return;
      } catch (error) {
        payload.deliveryError = String(error).slice(0, 200);
      }
    }
    window.__collabEvents = window.__collabEvents || [];
    window.__collabEvents.push(payload);
  }

  function visibleTitle() {
    const candidates = [
      document.querySelector("h1"),
      document.querySelector('[data-testid="paper-detail-title"]'),
      document.querySelector(".citation__title"),
      document.querySelector(".document-title"),
      document.querySelector("title")
    ];
    for (const node of candidates) {
      const text = (node && (node.innerText || node.textContent) || "").replace(/\s+/g, " ").trim();
      if (text && text.length > 8) return text.slice(0, 300);
    }
    return (document.title || "").replace(/\s+/g, " ").trim().slice(0, 300);
  }

  function setQueueButtonState(button, queued) {
    if (!button) return;
    const noAccess = queued && button.dataset.collabLitNoAccess === "1";
    button.dataset.collabLitQueued = queued ? "1" : "0";
    button.textContent = queued
      ? (noAccess ? "Remove · Agent access unavailable" : "Remove from queue")
      : "Import to Zotero";
    button.disabled = false;
    button.style.opacity = "1";
    button.style.background = queued ? "#fff1f2" : "#eef2f7";
    button.style.borderColor = queued ? "#fda4af" : "#94a3b8";
    button.style.color = "#172033";
    button.title = noAccess
      ? "The Agent cannot access the provided paper URL automatically; manual download may be needed. Click to remove it from the queue."
      : "Import this paper into Zotero and add it to the CLI review memory and reading queue";
  }

  function setQueuedAccessWarning(href, warning, reason) {
    const target = String(href || "");
    if (!target) return;
    for (const button of document.querySelectorAll("button[data-collab-lit-href]")) {
      if (button.getAttribute("data-collab-lit-href") !== target) continue;
      button.dataset.collabLitNoAccess = warning ? "1" : "0";
      setQueueButtonState(button, button.dataset.collabLitQueued === "1");
    }
    const list = document.getElementById("collab-lit-import-items");
    if (list) {
      for (const item of Array.from(list.querySelectorAll("[data-lit-import-href]"))) {
        if (item.getAttribute("data-lit-import-href") !== target) continue;
        item.style.background = "#f1f5f9";
        item.style.borderColor = "#d7dee8";
        let marker = item.querySelector(".collab-lit-queue-access-warning");
        if (warning && !marker) {
          marker = document.createElement("span");
          marker.className = "collab-lit-queue-access-warning";
          marker.textContent = "Agent access unavailable";
          marker.style.cssText = "flex:none;color:#64748b;font-size:10px;";
          item.insertBefore(marker, item.lastElementChild);
        } else if (!warning && marker) {
          marker.remove();
        }
        item.title = warning
          ? (reason || "The Agent cannot access the provided paper URL automatically; manual download may be needed.")
          : "";
      }
    }
    const queuedItem = window.__collabLiteratureQueue[target];
    if (!queuedItem) return;
    const nextStatus = warning ? "no_access" : "";
    if (String(queuedItem.access_status || "") === nextStatus) return;
    const updated = Object.assign({}, queuedItem, {
      access_status: nextStatus,
      access_reason: warning ? String(reason || "").slice(0, 300) : ""
    });
    window.__collabLiteratureQueue[target] = updated;
    if (typeof window.collabUpdateLiteratureQueue === "function") {
      Promise.resolve(window.collabUpdateLiteratureQueue({ action: "add", item: updated }))
        .then(updateFinishSearchButton)
        .catch(() => {});
    }
  }

  function rememberQueueItem(item, queued) {
    const href = String(item && item.href || "");
    if (!href) return;
    if (queued) window.__collabLiteratureQueue[href] = item;
    else delete window.__collabLiteratureQueue[href];
    let pending = Promise.resolve({ count: Object.keys(window.__collabLiteratureQueue || {}).length });
    if (typeof window.collabUpdateLiteratureQueue === "function") {
      pending = Promise.resolve(window.collabUpdateLiteratureQueue({
        action: queued ? "add" : "remove",
        item: item
      })).then(updateFinishSearchButton).catch(() => {});
    }
    updateFinishSearchButton();
    return pending;
  }

  function updateFinishSearchButton(result) {
    const button = document.getElementById("collab-lit-finish-search");
    if (!button) return;
    const localCount = Object.keys(window.__collabLiteratureQueue || {}).length;
    const count = Number(result && result.count || localCount);
    button.textContent = `Finish search (${count} paper${count === 1 ? "" : "s"})`;
    button.disabled = false;
  }

  function renderPdfDownloadProgress(progress) {
    const payload = progress || {};
    let overlay = document.getElementById("collab-lit-pdf-progress-overlay");
    if (!overlay) {
      overlay = document.createElement("div");
      overlay.id = "collab-lit-pdf-progress-overlay";
      overlay.setAttribute("role", "dialog");
      overlay.setAttribute("aria-modal", "true");
      overlay.setAttribute("aria-labelledby", "collab-lit-pdf-progress-title");
      overlay.style.cssText = [
        "position:fixed",
        "inset:0",
        "z-index:2147483647",
        "display:flex",
        "align-items:center",
        "justify-content:center",
        "background:rgba(15,23,42,.68)",
        "backdrop-filter:grayscale(.6) blur(1px)",
        "padding:24px",
        "box-sizing:border-box"
      ].join(";");
      overlay.innerHTML = `
        <div style="width:min(460px,calc(100vw - 48px));background:#fff;color:#172033;border:1px solid #cbd5e1;border-radius:8px;box-shadow:0 24px 64px rgba(15,23,42,.34);padding:22px;font:14px -apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;box-sizing:border-box;">
          <div id="collab-lit-pdf-progress-title" style="font-size:17px;font-weight:700;">Preparing selected PDFs</div>
          <div id="collab-lit-pdf-progress-count" style="margin-top:8px;color:#475569;font-variant-numeric:tabular-nums;">Starting...</div>
          <div style="height:9px;margin-top:12px;background:#e2e8f0;border-radius:4px;overflow:hidden;">
            <div id="collab-lit-pdf-progress-bar" style="height:100%;width:0;background:#2563eb;transition:width .22s ease;"></div>
          </div>
          <div id="collab-lit-pdf-progress-paper" aria-live="polite" style="min-height:36px;margin-top:12px;line-height:1.35;color:#334155;overflow-wrap:anywhere;">Waiting for the download pass to begin...</div>
          <div style="margin-top:10px;color:#64748b;font-size:12px;">Keep this window open. Downloaded files will be validated before Zotero import.</div>
        </div>
      `;
      document.documentElement.appendChild(overlay);
    }
    const total = Math.max(0, Number(payload.total || 0));
    const completed = Math.max(0, Math.min(total, Number(payload.completed || 0)));
    const percent = total ? Math.round((completed / total) * 100) : (payload.phase === "complete" ? 100 : 0);
    const count = overlay.querySelector("#collab-lit-pdf-progress-count");
    const bar = overlay.querySelector("#collab-lit-pdf-progress-bar");
    const paper = overlay.querySelector("#collab-lit-pdf-progress-paper");
    if (count) count.textContent = total ? `${completed} of ${total} processed · ${percent}%` : "No papers queued";
    if (bar) bar.style.width = `${percent}%`;
    if (paper) {
      const title = String(payload.paper_title || "").replace(/\s+/g, " ").trim();
      if (payload.phase === "complete") {
        paper.textContent = "PDF download pass complete. Returning to the CLI...";
      } else if (payload.phase === "failed") {
        paper.textContent = `${title || "Paper"}: no browser-accessible PDF found; recovery will continue in the CLI.`;
      } else if (payload.phase === "captured") {
        paper.textContent = `${title || "Paper"}: PDF captured.`;
      } else if (title) {
        paper.textContent = `Downloading: ${title}`;
      }
    }
  }

  window.collabUpdatePdfDownloadProgress = renderPdfDownloadProgress;

  function dismissPdfDownloadProgress() {
    document.getElementById("collab-lit-pdf-progress-overlay")?.remove();
  }

  function finishLiteratureSearch() {
    const button = document.getElementById("collab-lit-finish-search");
    if (button) {
      button.disabled = true;
      button.textContent = "Finishing search...";
    }
    renderPdfDownloadProgress({
      phase: "starting",
      total: Object.keys(window.__collabLiteratureQueue || {}).length,
      completed: 0
    });
    if (typeof window.collabFinishLiteratureSearch === "function") {
      Promise.resolve(window.collabFinishLiteratureSearch()).catch(() => {
        dismissPdfDownloadProgress();
        if (button) {
          button.disabled = false;
          updateFinishSearchButton();
        }
      });
    } else {
      dismissPdfDownloadProgress();
      if (button) {
        button.disabled = false;
        updateFinishSearchButton();
      }
    }
  }

  function restoreQueueState() {
    if (typeof window.collabGetLiteratureQueue !== "function") return;
    Promise.resolve(window.collabGetLiteratureQueue()).then(items => {
      window.__collabLiteratureQueue = {};
      document.getElementById("collab-lit-import-list")?.remove();
      for (const button of document.querySelectorAll("button[data-collab-lit-href]")) {
        setQueueButtonState(button, false);
      }
      for (const item of Array.isArray(items) ? items : []) {
        const href = String(item && item.href || "");
        if (!href) continue;
        window.__collabLiteratureQueue[href] = item;
        if (isSearchResultsPage()) {
          addImportedPaperBadge(item.paper_title || "Untitled paper", href);
        }
        updateMatchingQueueButtons(href, true);
        setQueuedAccessWarning(
          href,
          item.access_status === "no_access",
          item.access_reason || ""
        );
      }
      updateFinishSearchButton({ count: Object.keys(window.__collabLiteratureQueue).length });
    }).catch(() => {});
  }

  function removeImportedPaperBadge(title) {
    const cleaned = (title || "Untitled paper").replace(/\s+/g, " ").trim().toLowerCase();
    const list = document.getElementById("collab-lit-import-items");
    if (!list) return;
    for (const item of Array.from(list.querySelectorAll("[data-lit-import-title]"))) {
      if (item.getAttribute("data-lit-import-title") === cleaned) item.remove();
    }
    if (!list.children.length) document.getElementById("collab-lit-import-list")?.remove();
  }

  function updateMatchingQueueButtons(href, queued) {
    const target = String(href || "");
    for (const button of document.querySelectorAll("button[data-collab-lit-href]")) {
      if (button.getAttribute("data-collab-lit-href") === target) {
        setQueueButtonState(button, queued);
      }
    }
  }

  function removePaperFromQueue(paperTitle, href, button) {
    rememberQueueItem({ paper_title: paperTitle, href: href }, false);
    emit({
      decision: "remove_from_queue",
      paper_title: paperTitle,
      note: "",
      href: href
    });
    removeImportedPaperBadge(paperTitle);
    updateMatchingQueueButtons(href, false);
    setQueueButtonState(button, false);
    const statusNode = document.getElementById("collab-lit-status");
    if (statusNode) statusNode.textContent = "Removed from Zotero queue";
  }

  function likelyPdfHref(anchor) {
    const href = anchor && anchor.href;
    const value = String(href || "").toLowerCase();
    const text = ((anchor && (anchor.innerText || anchor.textContent || anchor.getAttribute("aria-label"))) || "").replace(/\s+/g, " ").trim().toLowerCase();
    if (value.includes("/pdf/") || value.endsWith(".pdf") || value.includes("arxiv.org/pdf/")) return true;
    if (value.includes("scholar.google.com/scholar_url?") && (text.includes("pdf") || anchor.closest(".gs_or_ggsm"))) return true;
    if (text === "[pdf]" || text === "pdf" || text.includes("view pdf") || text.includes("download pdf")) return true;
    return false;
  }

  function normalizedBrowserUrl(value) {
    try {
      const url = new URL(String(value || ""), location.href);
      url.hash = "";
      return url.href;
    } catch (_) {
      return String(value || "").split("#", 1)[0];
    }
  }

  function resultContainer(anchor) {
    return anchor.closest(".gs_r, .gs_ri, article, li, .result, .paper-detail, .search-result") || anchor.parentElement;
  }

  function isSearchResultsPage() {
    const host = location.hostname.toLowerCase();
    const path = location.pathname.toLowerCase();
    return (
      host.includes("scholar.google") && path.includes("scholar") ||
      host.includes("semanticscholar.org") && (path.includes("/search") || path === "/")
    );
  }

  function isGoogleScholarResultsPage() {
    const host = location.hostname.toLowerCase();
    return host.includes("scholar.google") && location.pathname.toLowerCase().includes("scholar");
  }

  function installSearchIntroOverlay() {
    if (!isGoogleScholarResultsPage()) return;
    const key = "collab-lit-search-intro-seen";
    try {
      if (sessionStorage.getItem(key) === "seen") return;
    } catch (_) {}
    if (document.getElementById("collab-lit-search-intro")) return;
    const overlay = document.createElement("div");
    overlay.id = "collab-lit-search-intro";
    overlay.setAttribute("role", "dialog");
    overlay.setAttribute("aria-modal", "true");
    overlay.style.cssText = [
      "position:fixed",
      "inset:0",
      "z-index:2147483647",
      "display:flex",
      "align-items:center",
      "justify-content:center",
      "background:rgba(31,41,55,.56)",
      "backdrop-filter:grayscale(.45) blur(1px)",
      "padding:20px",
      "box-sizing:border-box"
    ].join(";");
    overlay.innerHTML = `
      <div style="width:min(520px,calc(100vw - 40px));background:#fff;color:#172033;border:1px solid #cbd5e1;border-radius:8px;box-shadow:0 24px 64px rgba(15,23,42,.30);font:14px/1.45 -apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;box-sizing:border-box;overflow:hidden;">
        <div style="padding:22px 24px 16px;">
          <div style="font-size:11px;font-weight:700;color:#64748b;text-transform:uppercase;margin-bottom:5px;">Literature search</div>
          <div style="font-size:20px;font-weight:700;line-height:1.25;margin-bottom:5px;">PDF access in this search</div>
          <div style="color:#475569;">Some results may need a quick check in Chrome.</div>
        </div>
        <div style="margin:0 24px 12px;display:grid;grid-template-columns:24px minmax(0,1fr);column-gap:10px;align-items:start;">
          <div style="width:22px;height:22px;border:1px solid #94a3b8;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:700;color:#334155;">1</div>
          <div><strong>Queue papers from Scholar.</strong><br><span style="color:#475569;">First, click the paper's [PDF] link and confirm that the PDF opens. Then return to the Scholar results and click Import to Zotero for that paper. Verifying access first increases the chance that the paper can be downloaded and imported into Zotero successfully.</span></div>
        </div>
        <div style="margin:0 24px 20px;display:grid;grid-template-columns:24px minmax(0,1fr);column-gap:10px;align-items:start;">
          <div style="width:22px;height:22px;border:1px solid #94a3b8;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:700;color:#334155;">2</div>
          <div><strong>Skip papers without accessible PDFs.</strong><br><span style="color:#475569;">If a paper has no [PDF] link, or its PDF is blocked or cannot be opened, do not add it to the queue. The system will not be able to download that paper.</span></div>
        </div>
        <div style="border-top:1px solid #e2e8f0;background:#f8fafc;padding:12px 24px;display:flex;align-items:center;justify-content:flex-end;">
          <button id="collab-lit-start-searching" type="button" style="border:1px solid #334155;border-radius:6px;background:#172033;color:#fff;padding:8px 14px;font:inherit;font-weight:700;cursor:pointer;">View search results</button>
        </div>
      </div>
    `;
    document.documentElement.appendChild(overlay);
    overlay.querySelector("#collab-lit-start-searching")?.addEventListener("click", () => {
      try { sessionStorage.setItem(key, "seen"); } catch (_) {}
      overlay.remove();
    });
  }

  function searchResultContainers() {
    const host = location.hostname.toLowerCase();
    let containers = [];
    if (host.includes("scholar.google")) {
      containers = Array.from(document.querySelectorAll(".gs_r.gs_or, .gs_r"));
    } else if (host.includes("semanticscholar.org")) {
      containers = Array.from(document.querySelectorAll('[data-testid*="result"], article, .cl-paper-row, .paper-row, .search-result'));
    }
    const seen = new Set();
    const paperIdentities = new Set();
    return containers.filter(container => {
      if (!container || seen.has(container)) return false;
      seen.add(container);
      if (!container.querySelector || !container.querySelector("a[href]")) return false;
      const primary = primaryPaperAnchor(container);
      const identity = String(primary && primary.href || "").split("#", 1)[0];
      if (identity && paperIdentities.has(identity)) return false;
      if (identity) paperIdentities.add(identity);
      return true;
    });
  }

  function resultTitleContainer(anchor) {
    const result = resultContainer(anchor);
    if (!result || !result.querySelector) return result;
    return result.querySelector(".gs_ri, h3.gs_rt, h3, h2, .result, .paper-detail, .search-result") || result;
  }

  function primaryPaperAnchor(container) {
    if (!container || !container.querySelector) return null;
    const preferred = container.querySelector(
      "h3.gs_rt a[href], h3 a[href], h2 a[href], [data-testid='title'] a[href], a[data-testid*='title'][href]"
    );
    if (preferred) return preferred;
    return Array.from(container.querySelectorAll("a[href]")).find(anchor => {
      const href = String(anchor.href || "").toLowerCase();
      const text = (anchor.innerText || anchor.textContent || "").replace(/\s+/g, " ").trim();
      if (!text || text.length < 8) return false;
      return !(
        href.includes("scholar?cites=") ||
        href.includes("scholar?cluster=") ||
        text.toLowerCase().startsWith("cited by") ||
        text.toLowerCase() === "related articles"
      );
    }) || null;
  }

  function preferredQueueAnchor(container) {
    if (!container || !container.querySelectorAll) return null;
    const directPdf = Array.from(container.querySelectorAll("a[href]")).find(anchor => likelyPdfHref(anchor));
    return directPdf || primaryPaperAnchor(container);
  }

  function titleForAnchor(anchor) {
    const result = resultContainer(anchor);
    const primary = primaryPaperAnchor(result);
    const primaryText = (primary && (primary.innerText || primary.textContent || primary.getAttribute("aria-label")) || "").replace(/\s+/g, " ").trim();
    if (primaryText && primaryText.length > 8 && !/^\[?\s*pdf\s*\]?$/i.test(primaryText)) return primaryText.slice(0, 300);
    const resultTitle = result && result.querySelector ? result.querySelector("h1, h2, h3, .gs_rt, [data-testid='title']") : null;
    const cleanTitle = resultTitle && resultTitle.cloneNode ? resultTitle.cloneNode(true) : resultTitle;
    if (cleanTitle && cleanTitle.querySelectorAll) {
      for (const injected of cleanTitle.querySelectorAll("[data-collab-lit-href], .collab-lit-no-access-badge, .collab-lit-recent-paper-tag")) injected.remove();
    }
    const resultTitleText = (cleanTitle && (cleanTitle.innerText || cleanTitle.textContent) || "").replace(/\s+/g, " ").trim();
    if (resultTitleText && resultTitleText.length > 8) return resultTitleText.slice(0, 300);
    const anchorText = (anchor.innerText || anchor.textContent || anchor.getAttribute("aria-label") || "").replace(/\s+/g, " ").trim();
    if (anchorText && anchorText.length > 8 && !/^\[?\s*pdf\s*\]?$/i.test(anchorText)) return anchorText.slice(0, 300);
    return visibleTitle();
  }

  function stableNearbyText(container) {
    if (!container) return "";
    const clean = container.cloneNode ? container.cloneNode(true) : container;
    if (clean && clean.querySelectorAll) {
      for (const injected of clean.querySelectorAll("[data-collab-lit-href], .collab-lit-no-access-badge, .collab-lit-recent-paper-tag, #collab-lit-import-list, #collab-lit-filter-badge")) injected.remove();
    }
    return (clean && (clean.innerText || clean.textContent) || "").replace(/\s+/g, " ").trim().slice(0, 1800);
  }

  function resultLinksForContainer(container) {
    if (!container || !container.querySelectorAll) return [];
    return Array.from(container.querySelectorAll("a[href]")).slice(0, 30).map(anchor => ({
      href: String(anchor.href || ""),
      text: (anchor.innerText || anchor.textContent || anchor.getAttribute("aria-label") || "").replace(/\s+/g, " ").trim().slice(0, 180),
      direct_pdf_link: likelyPdfHref(anchor)
    })).filter(item => item.href);
  }

  function queueItemForAnchor(anchor) {
    const title = titleForAnchor(anchor);
    const container = searchResultContainers().find(candidate => candidate.contains(anchor)) || resultContainer(anchor);
    const nearbyText = stableNearbyText(container);
    const noAccess = container && container.dataset.collabManualPdfMayBeNeeded === "1";
    return {
      paper_title: title,
      href: anchor.href,
      nearbyText: nearbyText,
      direct_pdf_link: likelyPdfHref(anchor),
      result_links: resultLinksForContainer(container),
      source_page_url: location.href,
      access_status: noAccess ? "no_access" : "",
      access_reason: noAccess ? String(container.dataset.collabAccessReason || "") : ""
    };
  }

  let latestViewedPaper = null;
  let latestViewGeneration = 0;
  let latestViewRefresh = 0;

  function renderLatestViewedPaper() {
    if (!isSearchResultsPage()) return;
    if (!document.getElementById("collab-lit-recent-paper-styles")) {
      const style = document.createElement("style");
      style.id = "collab-lit-recent-paper-styles";
      style.textContent = `
        .collab-lit-recent-paper {
          background: #eff6ff !important;
          box-shadow: inset 3px 0 0 #3b82f6 !important;
        }
        .collab-lit-recent-paper-tag {
          display: inline-block;
          margin: 4px 8px 8px;
          padding: 3px 8px;
          border-radius: 4px;
          background: #dbeafe;
          color: #1e40af;
          font: 600 11px/1.4 -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif;
        }
      `;
      document.documentElement.appendChild(style);
    }
    const targets = new Set([
      latestViewedPaper && latestViewedPaper.href,
      latestViewedPaper && latestViewedPaper.paper_url
    ].filter(Boolean).map(normalizedBrowserUrl));
    const match = searchResultContainers().find(container =>
      Array.from(container.querySelectorAll("a[href]")).some(anchor => targets.has(normalizedBrowserUrl(anchor.href)))
    );
    for (const old of document.querySelectorAll(".collab-lit-recent-paper")) {
      if (old !== match) old.classList.remove("collab-lit-recent-paper");
    }
    for (const tag of document.querySelectorAll(".collab-lit-recent-paper-tag")) {
      if (tag.parentElement !== match) tag.remove();
    }
    if (match) {
      match.classList.add("collab-lit-recent-paper");
      if (!match.querySelector(".collab-lit-recent-paper-tag")) {
        const tag = document.createElement("div");
        tag.className = "collab-lit-recent-paper-tag";
        tag.textContent = "You just viewed this paper";
        match.insertBefore(tag, match.firstChild);
      }
    }
  }

  function refreshLatestViewedPaper() {
    renderLatestViewedPaper();
    if (typeof window.collabGetLatestLiteraturePdfVisit !== "function") return;
    const generation = latestViewGeneration;
    const refresh = ++latestViewRefresh;
    Promise.resolve(window.collabGetLatestLiteraturePdfVisit()).then(item => {
      // An older async read must not replace a newer local click or refresh.
      if (generation !== latestViewGeneration || refresh !== latestViewRefresh) return;
      latestViewedPaper = item && item.href ? item : null;
      renderLatestViewedPaper();
    }).catch(() => {});
  }

  function registerPdfVisit(anchor, opened = false) {
    if (!anchor || !likelyPdfHref(anchor)) return;
    const item = queueItemForAnchor(anchor);
    const container = searchResultContainers().find(candidate => candidate.contains(anchor));
    item.paper_url = String(primaryPaperAnchor(container)?.href || "");
    item.opened = opened;
    if (opened) {
      latestViewGeneration += 1;
      latestViewedPaper = item;
      renderLatestViewedPaper();
    }
    if (typeof window.collabRegisterLiteraturePdfVisit === "function") {
      Promise.resolve(window.collabRegisterLiteraturePdfVisit(item)).catch(() => {});
    }
  }

  function registerPdfVisitFromEvent(event) {
    if (event.button !== undefined && event.button !== 0 && event.button !== 1) return;
    const target = event.target instanceof Element ? event.target : null;
    const anchor = target && target.closest ? target.closest("a[href]") : null;
    if (anchor && isSearchResultsPage() && likelyPdfHref(anchor)) {
      registerPdfVisit(anchor, event.type === "click" || event.type === "auxclick");
    }
  }

  document.addEventListener("pointerdown", registerPdfVisitFromEvent, true);
  document.addEventListener("click", registerPdfVisitFromEvent, true);
  document.addEventListener("auxclick", registerPdfVisitFromEvent, true);

  function addAnchorToQueue(anchor, button) {
    const item = queueItemForAnchor(anchor);
    const title = item.paper_title;
    const container = searchResultContainers().find(candidate => candidate.contains(anchor)) || resultContainer(anchor);
    if (button.dataset.collabLitQueued === "1") {
      removePaperFromQueue(title, anchor.href, button);
      return;
    }
    emit({
      decision: "unread",
      paper_title: title,
      note: "",
      href: anchor.href,
      nearbyText: item.nearbyText,
      direct_pdf_link: item.direct_pdf_link,
      result_links: item.result_links,
      source_page_url: location.href
    });
    const noAccess = item.access_status === "no_access";
    rememberQueueItem(item, true);
    addImportedPaperBadge(title, anchor.href);
    setQueueButtonState(button, true);
    if (noAccess) {
      setQueuedAccessWarning(anchor.href, true, container.dataset.collabAccessReason || "");
    }
  }

  function importListPanel() {
    let panel = document.getElementById("collab-lit-import-list");
    if (panel) return panel;
    panel = document.createElement("div");
    panel.id = "collab-lit-import-list";
    panel.style.cssText = [
      "position: fixed",
      "right: 14px",
      "bottom: 14px",
      "width: min(320px, calc(100vw - 28px))",
      "z-index: 2147483646",
      "background: #ffffff",
      "color: #172033",
      "border: 1px solid #b7c0cc",
      "box-shadow: 0 10px 28px rgba(15,23,42,.18)",
      "border-radius: 8px",
      "font: 12px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
      "padding: 10px",
      "max-height: 260px",
      "overflow: auto"
    ].join(";");
    panel.innerHTML = `
      <div style="font-weight:700;margin-bottom:6px;">Queued for Zotero</div>
      <div id="collab-lit-import-items" style="display:flex;flex-direction:column;gap:6px;"></div>
      <button id="collab-lit-finish-search" type="button" style="width:100%;margin-top:9px;border:1px solid #475569;border-radius:6px;background:#172033;color:#fff;padding:7px 9px;font:inherit;font-weight:600;cursor:pointer;">Finish search (0 papers)</button>
    `;
    document.documentElement.appendChild(panel);
    panel.querySelector("#collab-lit-finish-search")?.addEventListener("click", event => {
      event.preventDefault();
      event.stopPropagation();
      finishLiteratureSearch();
    });
    return panel;
  }

  function addImportedPaperBadge(title, href) {
    const panel = importListPanel();
    const list = panel.querySelector("#collab-lit-import-items");
    if (!list) return;
    const cleaned = (title || "Untitled paper").replace(/\s+/g, " ").trim();
    const key = cleaned.toLowerCase();
    if (Array.from(list.querySelectorAll("[data-lit-import-title]")).some(item => item.getAttribute("data-lit-import-title") === key)) return;
    const item = document.createElement("div");
    item.setAttribute("data-lit-import-title", key);
    item.setAttribute("data-lit-import-href", String(href || ""));
    item.style.cssText = [
      "display: flex",
      "align-items: center",
      "gap: 6px",
      "border: 1px solid #d7dee8",
      "border-radius: 6px",
      "background: #f1f5f9",
      "padding: 5px 8px",
      "line-height: 1.25"
    ].join(";");
    const label = document.createElement("span");
    label.textContent = cleaned.length > 92 ? cleaned.slice(0, 89).trim() + "..." : cleaned;
    label.style.cssText = "flex:1;min-width:0;";
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "×";
    remove.title = "Remove this paper from the Zotero queue";
    remove.setAttribute("aria-label", `Remove ${cleaned} from queue`);
    remove.style.cssText = "border:0;background:transparent;color:#9f1239;font:16px/1 sans-serif;cursor:pointer;padding:1px 3px;";
    remove.addEventListener("click", event => {
      event.preventDefault();
      event.stopPropagation();
      removePaperFromQueue(cleaned, String(href || ""), null);
    });
    item.appendChild(label);
    item.appendChild(remove);
    list.appendChild(item);
    updateFinishSearchButton();
  }

  function installSearchResultButtons() {
    const containers = isSearchResultsPage() ? searchResultContainers() : [];
    const anchors = containers.length
      ? containers.map(container => preferredQueueAnchor(container)).filter(Boolean)
      : Array.from(document.querySelectorAll("a[href]")).filter(anchor => likelyPdfHref(anchor));
    const installedHrefs = new Set(
      Array.from(document.querySelectorAll("button[data-collab-lit-href]")).map(button => button.getAttribute("data-collab-lit-href"))
    );
    for (const anchor of anchors) {
      if (anchor.dataset.collabLitButtonInstalled === "1") continue;
      const hrefKey = anchor.href;
      if (installedHrefs.has(hrefKey)) continue;
      const text = (anchor.innerText || anchor.textContent || "").replace(/\s+/g, " ").trim();
      if (!text && !anchor.href.toLowerCase().includes("/pdf/")) continue;
      anchor.dataset.collabLitButtonInstalled = "1";
      installedHrefs.add(hrefKey);
      const button = document.createElement("button");
      button.type = "button";
      button.setAttribute("data-collab-lit-href", hrefKey);
      button.title = "Import this paper into Zotero and add it to the CLI review memory and reading queue";
      button.style.cssText = [
        "margin-left: 8px",
        "padding: 3px 7px",
        "border: 1px solid #94a3b8",
        "border-radius: 6px",
        "background: #eef2f7",
        "color: #172033",
        "font: 12px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
        "cursor: pointer",
        "vertical-align: middle"
      ].join(";");
      button.addEventListener("click", event => {
        event.preventDefault();
        event.stopPropagation();
        addAnchorToQueue(anchor, button);
      });
      setQueueButtonState(button, Boolean(window.__collabLiteratureQueue[hrefKey]));
      const target = resultTitleContainer(anchor);
      if (target && target !== anchor && target.insertAdjacentElement) {
        target.insertAdjacentElement("beforeend", button);
      } else {
        anchor.insertAdjacentElement("afterend", button);
      }
    }
    filterUnsupportedSearchResults();
  }

  function scheduleAccessPreflight(container, anchor, forceRefresh = false) {
    if (!container || !anchor) return;
    if (container.dataset.collabAccessPending === "1") return;
    const current = container.dataset.collabAccessStatus || "";
    if (!forceRefresh && ["resolvable", "confirmed_unavailable", "unknown"].includes(current)) return;
    if (typeof window.collabCheckPaperAccess !== "function") return;
    container.dataset.collabAccessPending = "1";
    if (!current) container.dataset.collabAccessStatus = "checking";
    const title = titleForAnchor(anchor);
    const nearbyText = stableNearbyText(container);
    Promise.resolve(window.collabCheckPaperAccess({
      paper_title: title,
      href: anchor.href,
      nearbyText,
      direct_pdf_link: likelyPdfHref(anchor),
      result_links: resultLinksForContainer(container),
      source_page_url: location.href
    })).then(result => {
      const status = String(result && result.status || "unknown");
      const preserveVisibleState = forceRefresh && status === "checking" && current && current !== "checking";
      if (!preserveVisibleState) {
        container.dataset.collabAccessStatus = status;
        container.dataset.collabAccessReason = String(result && result.reason || "").slice(0, 300);
      }
      container.dataset.collabAccessPending = "0";
      if (status === "checking") {
        if (forceRefresh) {
          const attempts = Number(container.dataset.collabAccessRefreshAttempts || "0") + 1;
          container.dataset.collabAccessRefreshAttempts = String(attempts);
          if (attempts < 3) {
            setTimeout(() => scheduleAccessPreflight(container, anchor, true), 900);
          }
          filterUnsupportedSearchResults();
          return;
        }
        setTimeout(() => {
          container.dataset.collabAccessStatus = "";
          filterUnsupportedSearchResults();
        }, 1800);
      } else {
        delete container.dataset.collabAccessRefreshAttempts;
        filterUnsupportedSearchResults();
      }
    }).catch(error => {
      container.dataset.collabAccessStatus = "unknown";
      container.dataset.collabAccessReason = String(error).slice(0, 300);
      container.dataset.collabAccessPending = "0";
      filterUnsupportedSearchResults();
    });
  }

  function markNoAccessResult(container, noAccess) {
    // Retain access metadata for download recovery without decorating results.
    document.getElementById("collab-lit-access-status-styles")?.remove();
    container.classList.remove("collab-lit-no-access-result");
    container.dataset.collabManualPdfMayBeNeeded = noAccess ? "1" : "0";
    for (const child of Array.from(container.children || [])) {
      if (child.classList && child.classList.contains("collab-lit-no-access-badge")) {
        child.remove();
      }
    }
  }

  window.collabMarkPdfAccessVerified = payload => {
    const candidateUrls = new Set(
      (Array.isArray(payload && payload.candidate_urls) ? payload.candidate_urls : [])
        .map(normalizedBrowserUrl)
        .filter(Boolean)
    );
    if (payload && payload.href) candidateUrls.add(normalizedBrowserUrl(payload.href));
    if (payload && payload.resolved_pdf_url) candidateUrls.add(normalizedBrowserUrl(payload.resolved_pdf_url));
    for (const container of searchResultContainers()) {
      const anchors = Array.from(container.querySelectorAll("a[href]"));
      const matches = anchors.some(anchor => candidateUrls.has(normalizedBrowserUrl(anchor.href)));
      if (!matches) continue;
      container.dataset.collabAccessStatus = "resolvable";
      container.dataset.collabAccessReason = "Verified by the observed Chrome PDF response.";
      markNoAccessResult(container, false);
      for (const anchor of anchors) setQueuedAccessWarning(anchor.href, false, "");
    }
    filterUnsupportedSearchResults();
  };

  function isActuallyVisible(element) {
    if (!element || !element.isConnected) return false;
    const style = window.getComputedStyle ? window.getComputedStyle(element) : null;
    if (style && (style.display === "none" || style.visibility === "hidden" || style.visibility === "collapse")) {
      return false;
    }
    if (typeof element.getClientRects === "function" && element.getClientRects().length === 0) {
      return false;
    }
    return true;
  }

  function filterUnsupportedSearchResults() {
    if (!isSearchResultsPage()) return;
    const containers = searchResultContainers();
    if (!containers.length) return;
    let queueable = 0;
    let directPdf = 0;
    let resolvable = 0;
    let checking = 0;
    let noAccess = 0;
    let unavailable = 0;
    let hidden = 0;
    for (const container of containers) {
      markNoAccessResult(container, false);
      const anchor = preferredQueueAnchor(container);
      if (anchor) {
        const direct = likelyPdfHref(anchor);
        scheduleAccessPreflight(container, anchor);
        const accessStatus = container.dataset.collabAccessStatus || "checking";
        if (accessStatus === "confirmed_unavailable") {
          unavailable += 1;
          hidden += 1;
          setQueuedAccessWarning(
            anchor.href,
            true,
            container.dataset.collabAccessReason || "The Agent cannot access the provided paper URL."
          );
          container.dataset.collabQueueable = "0";
          container.style.display = "none";
        } else {
          queueable += 1;
          if (direct) directPdf += 1;
          if (accessStatus === "resolvable" && !direct) resolvable += 1;
          else if (accessStatus === "checking") checking += 1;
          else if (accessStatus !== "resolvable") {
            markNoAccessResult(container, true);
            setQueuedAccessWarning(
              anchor.href,
              true,
              container.dataset.collabAccessReason || "The Agent cannot access the provided paper URL automatically; manual download may be needed."
            );
          }
          if (accessStatus === "resolvable") {
            setQueuedAccessWarning(anchor.href, false, "");
          }
          container.dataset.collabQueueable = "1";
          container.style.display = "";
          container.style.opacity = "";
        }
      } else {
        hidden += 1;
        container.dataset.collabQueueable = "0";
        container.style.display = "none";
      }
    }
    noAccess = containers.filter(container => (
      container.dataset.collabQueueable === "1" &&
      container.dataset.collabManualPdfMayBeNeeded === "1" &&
      isActuallyVisible(container)
    )).length;
    renderLatestViewedPaper();
    const statsKey = `${location.href}|${queueable}|${containers.length}|${hidden}|${directPdf}|${resolvable}|${checking}|${noAccess}|${unavailable}`;
    if (window.__collabLastLitFilterStats !== statsKey) {
      window.__collabLastLitFilterStats = statsKey;
      emit({
        type: "literature_review_filter_stats",
        decision: "filter_stats",
        href: location.href,
        queueable_count: queueable,
        total_count: containers.length,
        hidden_count: hidden,
        direct_pdf_count: directPdf,
        resolvable_count: resolvable,
        checking_count: checking,
        unresolved_count: noAccess,
        no_access_count: noAccess,
        confirmed_unavailable_count: unavailable,
        note: "Hides only identity-matched results jointly confirmed unavailable by Unpaywall and Semantic Scholar; results whose provided paper URL the Agent cannot access remain visible without highlighting."
      });
    }
  }

  function refreshUncertainSearchAccess() {
    if (!isSearchResultsPage()) return;
    for (const container of searchResultContainers()) {
      if (container.dataset.collabAccessStatus === "resolvable") continue;
      const anchor = preferredQueueAnchor(container);
      if (!anchor) continue;
      container.dataset.collabAccessRefreshAttempts = "0";
      scheduleAccessPreflight(container, anchor, true);
    }
    filterUnsupportedSearchResults();
  }

  document.getElementById("collab-lit-filter-badge")?.remove();

  installSearchResultButtons();
  restoreQueueState();
  refreshLatestViewedPaper();
  installSearchIntroOverlay();
  window.addEventListener("pageshow", () => {
    restoreQueueState();
    refreshLatestViewedPaper();
    refreshUncertainSearchAccess();
    installSearchIntroOverlay();
  });
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") {
      restoreQueueState();
      refreshLatestViewedPaper();
      refreshUncertainSearchAccess();
    }
  });
  window.addEventListener("focus", refreshLatestViewedPaper);
  setInterval(refreshLatestViewedPaper, 2500);
  setTimeout(installSearchResultButtons, 1000);
  setTimeout(filterUnsupportedSearchResults, 1200);
  setInterval(installSearchResultButtons, 2500);
  setInterval(filterUnsupportedSearchResults, 3000);
  };

  if (document.readyState === "loading") {
    window.__collabLiteratureReviewInstallScheduled = true;
    document.addEventListener("DOMContentLoaded", installLiteratureReview, { once: true });
  } else {
    installLiteratureReview();
  }
})();
"""


CLEANUP_SCRIPT = r"""
(() => {
  window.__collabObserverClosing = true;
  window.__collabObserverInstalled = false;
  window.__collabSnapshot = undefined;
  window.__collabDrainEvents = undefined;
  window.__collabEvents = [];
})();
"""


def now() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Observe manual browser interactions.")
    parser.add_argument("target", nargs="?", help="Explicit HTTP(S) or local file URL to observe")
    parser.add_argument(
        "--worker-request",
        help="Run one detached observation request and write its completion record.",
    )
    parser.add_argument(
        "--output",
        default=str(LATEST_WEB_SESSION),
        help="JSONL output path",
    )
    parser.add_argument(
        "--headed",
        action="store_true",
        default=True,
        help="Run with a visible browser window",
    )
    return parser.parse_args()


def resolve_target(args: argparse.Namespace) -> tuple[str, dict[str, Any] | None, str | None]:
    target = str(args.target or "").strip()
    if target.startswith(("http://", "https://", "file://")):
        return target, None, None
    return "", None, None


def dependency_error() -> str:
    python = str(Path(sys.executable).resolve())
    bootstrap = str((Path(__file__).resolve().parents[1] / "scripts" / "bootstrap.py"))
    return "\n".join(
        [
            "Playwright is not installed.",
            "Run the Literature-review setup with the current Python:",
            f'  "{python}" "{bootstrap}" --case literature',
            "Then run from the CLI:",
            "  /literature-search",
        ]
    )


def record_event(output: Path, event: dict[str, Any]) -> None:
    object_type = ""
    object_id = ""
    event_type = str(event.get("type") or "")
    if event.get("type") == "literature_review_decision":
        object_type = "paper"
        object_id = str(event.get("paper_id") or event.get("paper_title") or "")
    is_snapshot = event_type == "snapshot"
    wrapped = canonical_interaction_event(
        event,
        source="web",
        case_id=str(event.get("case_id") or ""),
        session_id=str(event.get("session_id") or output.stem),
        app="browser",
        actor="system" if is_snapshot else "human",
        record_kind="artifact_state" if is_snapshot else "interaction",
        object_type=object_type,
        object_id=object_id,
        artifact_type="paper" if object_type == "paper" else "web_page",
        artifact_id=object_id or str(event.get("url") or ""),
    )
    write_jsonl(output, wrapped)


def capture_snapshot(page: Any, output: Path) -> None:
    try:
        snapshot = page.evaluate("window.__collabSnapshot ? window.__collabSnapshot() : null")
    except Exception:
        return
    if isinstance(snapshot, dict):
        record_event(output, snapshot)


def drain_browser_events(page: Any, output: Path) -> None:
    try:
        events = page.evaluate("window.__collabDrainEvents ? window.__collabDrainEvents() : []")
    except Exception:
        return
    if isinstance(events, list):
        for event in events:
            if isinstance(event, dict):
                record_event(output, event)


def read_recorded_events(output: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    try:
        lines = output.read_text(encoding="utf-8").splitlines()
    except OSError:
        return events
    for line in lines:
        try:
            event = json.loads(line)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def final_queued_literature_events(output: Path) -> list[dict[str, Any]]:
    """Return final queue decisions enriched with browser-resolved PDF URLs."""
    queued: dict[str, dict[str, Any]] = {}
    resolved_by_href: dict[str, dict[str, Any]] = {}
    add_actions = {"unread", "add", "add_to_queue", "add-to-queue"}
    remove_actions = {"remove", "remove_from_queue", "remove-from-queue", "unqueue"}
    for event in read_recorded_events(output):
        if event.get("type") == "literature_pdf_access_verified":
            href_key = normalized_capture_url(str(event.get("href") or ""))
            resolved_url = normalized_capture_url(
                str(event.get("resolved_pdf_url") or "")
            )
            if href_key and resolved_url:
                resolved_by_href[href_key] = event
            continue
        if event.get("type") != "literature_review_decision":
            continue
        action = str(event.get("decision") or "").strip().lower()
        href = str(event.get("href") or "").strip()
        if not href.startswith(("http://", "https://")):
            continue
        if action in remove_actions:
            queued.pop(href, None)
        elif action in add_actions:
            queued[href] = event
    enriched: list[dict[str, Any]] = []
    for href, item in queued.items():
        resolved = resolved_by_href.get(normalized_capture_url(href))
        if resolved is None:
            enriched.append(item)
            continue
        candidate_urls = list(
            dict.fromkeys(
                [
                    *list(item.get("candidate_urls", []) or []),
                    *list(resolved.get("candidate_urls", []) or []),
                    str(resolved.get("resolved_pdf_url") or ""),
                ]
            )
        )
        enriched.append(
            {
                **item,
                "resolved_pdf_url": str(resolved.get("resolved_pdf_url") or ""),
                "candidate_urls": [url for url in candidate_urls if url],
                "pdf_resolution_method": str(
                    resolved.get("resolution_method") or "live_browser_visible_pdf"
                ),
            }
        )
    return enriched


def looks_like_pdf_resource(url: str, text: str = "", content_type: str = "") -> bool:
    value = str(url or "").lower()
    label = " ".join(str(text or "").lower().split())
    media_type = str(content_type or "").lower()
    return bool(
        "application/pdf" in media_type
        or value.endswith(".pdf")
        or "/pdf/" in value
        or "download=pdf" in value
        or "download=1" in value
        or "download=true" in value
        or "type=pdf" in value
        or "/bitstream/" in value
        or "/bitstreams/" in value
        or "/download/" in value
        or value.endswith("/download")
        or "/fulltext/" in value
        or label in {"pdf", "view pdf", "download pdf", "full text pdf"}
        or label.startswith("[pdf]")
        or "download pdf" in label
        or "full text" in label and "pdf" in label
    )


def normalized_capture_url(url: str) -> str:
    parsed = urlparse(str(url or "").strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return ""
    return parsed._replace(fragment="").geturl()


def paper_access_payload_urls(payload: dict[str, Any]) -> set[str]:
    urls = {
        normalized_capture_url(str(payload.get("href") or "")),
        normalized_capture_url(str(payload.get("resolved_pdf_url") or "")),
    }
    for result_link in payload.get("result_links", []) or []:
        if isinstance(result_link, dict):
            urls.add(normalized_capture_url(str(result_link.get("href") or "")))
    for candidate_url in payload.get("candidate_urls", []) or []:
        urls.add(normalized_capture_url(str(candidate_url or "")))
    urls.discard("")
    return urls


def queued_item_for_live_pdf(
    response_url: str,
    page_url: str,
    literature_queue: dict[str, dict[str, Any]],
    related_urls: Iterable[str] = (),
) -> dict[str, Any] | None:
    """Match a loaded PDF only through captured queue URL provenance."""
    response_key = normalized_capture_url(response_url)
    page_key = normalized_capture_url(page_url)
    related_keys = {
        normalized_capture_url(url)
        for url in related_urls
        if normalized_capture_url(url)
    }
    for href, item in literature_queue.items():
        known_urls = paper_access_payload_urls(item)
        known_urls.add(normalized_capture_url(href))
        known_urls.discard("")
        if (
            response_key in known_urls
            or page_key in known_urls
            or bool(related_keys & known_urls)
        ):
            matched = dict(item)
            matched.setdefault("href", href)
            return matched
    return None


def matched_item_for_live_pdf_response(
    response: Any,
    *,
    page_url: str,
    literature_queue: dict[str, dict[str, Any]],
    literature_candidates: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any] | None, bool, list[str]]:
    """Prefer URL/redirect provenance over transient page-click state."""
    response_url = str(getattr(response, "url", "") or "")
    request_urls: list[str] = []
    request = getattr(response, "request", None)
    while request is not None:
        request_url = str(getattr(request, "url", "") or "")
        if request_url:
            request_urls.append(request_url)
        request = getattr(request, "redirected_from", None)
    queued_item = queued_item_for_live_pdf(
        response_url,
        page_url,
        literature_queue,
        request_urls,
    )
    if queued_item is not None:
        return queued_item, True, request_urls
    if literature_candidates:
        candidate_item = queued_item_for_live_pdf(
            response_url,
            page_url,
            literature_candidates,
            request_urls,
        )
        if candidate_item is not None:
            return candidate_item, False, request_urls
    return None, False, request_urls


def candidate_urls_for_live_pdf_item(item: dict[str, Any]) -> list[str]:
    return sorted(paper_access_payload_urls(item))


def save_live_browser_pdf_bytes(
    data: bytes,
    *,
    response_url: str,
    matched_item: dict[str, Any],
    matched_queue: bool,
    output: Path,
    session_id: str,
    http_status: int = 0,
    content_type: str = "application/pdf",
    resolution_method: str = "live_browser_response",
    source_page_url: str = "",
    max_bytes: int = 100 * 1024 * 1024,
) -> dict[str, Any] | None:
    """Persist validated PDF bytes already delivered to the visible browser."""
    if len(data) > max_bytes or b"%PDF-" not in data[:1024]:
        return None
    queued_href = str(matched_item.get("href") or response_url)
    cache_dir = output.parent.parent / "pdf-cache" / session_id
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(
        f"{queued_href}|{response_url}".encode("utf-8")
    ).hexdigest()[:20]
    local_path = cache_dir / f"live-{digest}.pdf"
    local_path.write_bytes(data)
    event = {
        "type": "literature_pdf_capture",
        "timestamp": now(),
        "href": queued_href,
        "paper_title": str(matched_item.get("paper_title") or ""),
        "status": "captured",
        "queued": matched_queue,
        "http_status": int(http_status or 0),
        "content_type": content_type,
        "byte_count": len(data),
        "local_pdf_path": str(local_path),
        "resolved_pdf_url": response_url,
        "resolution_method": resolution_method,
        "source_page_url": source_page_url,
        "candidate_urls": candidate_urls_for_live_pdf_item(matched_item),
    }
    record_event(output, event)
    return event


def decoded_cdp_response_body(payload: dict[str, Any]) -> bytes:
    body = str(payload.get("body") or "")
    if not body:
        return b""
    if payload.get("base64Encoded"):
        try:
            return base64.b64decode(body, validate=False)
        except (ValueError, TypeError):
            return b""
    return body.encode("latin-1", errors="replace")


def capture_live_browser_pdf_response(
    response: Any,
    *,
    page_url: str,
    literature_queue: dict[str, dict[str, Any]],
    literature_candidates: dict[str, dict[str, Any]] | None = None,
    output: Path,
    session_id: str,
    max_bytes: int = 100 * 1024 * 1024,
) -> dict[str, Any] | None:
    """Save an identity-bound PDF that Chrome loaded with its active session."""
    response_url = str(getattr(response, "url", "") or "")
    headers = dict(getattr(response, "headers", {}) or {})
    content_type = str(
        headers.get("content-type") or headers.get("Content-Type") or ""
    )
    if not looks_like_pdf_resource(response_url, content_type=content_type):
        return None
    matched_item, matched_queue, _request_urls = matched_item_for_live_pdf_response(
        response,
        page_url=page_url,
        literature_queue=literature_queue,
        literature_candidates=literature_candidates,
    )
    if matched_item is None:
        return None
    try:
        declared_length = int(
            headers.get("content-length") or headers.get("Content-Length") or 0
        )
    except (TypeError, ValueError):
        declared_length = 0
    if declared_length > max_bytes:
        return None
    try:
        data = bytes(response.body() or b"")
    except Exception:
        return None
    return save_live_browser_pdf_bytes(
        data,
        response_url=response_url,
        matched_item=matched_item,
        matched_queue=matched_queue,
        output=output,
        session_id=session_id,
        http_status=int(getattr(response, "status", 0) or 0),
        content_type=content_type,
        resolution_method="live_browser_response",
        source_page_url=page_url,
        max_bytes=max_bytes,
    )


class ScholarlyPdfLinkParser(HTMLParser):
    """Extract explicitly declared PDF resources from a scholarly landing page."""

    META_NAMES = {
        "citation_pdf_url",
        "bepress_citation_pdf_url",
        "dc.identifier.pdf",
        "dc.relation.isformatof",
        "eprints.document_url",
        "fulltext_pdf",
        "pdf_url",
        "og:pdf",
        "wkhealth_pdf_url",
    }

    def __init__(self, base_url: str):
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.candidates: list[tuple[int, str, str]] = []
        self.anchor_href = ""
        self.anchor_text: list[str] = []

    def add(self, priority: int, value: str, source: str) -> None:
        url = urljoin(self.base_url, str(value or "").strip())
        if url.startswith(("http://", "https://")):
            self.candidates.append((priority, url, source))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = {str(key).lower(): str(value or "") for key, value in attrs}
        if tag.lower() == "meta":
            name = str(attributes.get("name") or attributes.get("property") or "").lower()
            content = attributes.get("content", "")
            if name in self.META_NAMES and content:
                self.add(0, content, name)
        elif tag.lower() == "link":
            href = attributes.get("href", "")
            if href and looks_like_pdf_resource(
                href,
                attributes.get("title", ""),
                attributes.get("type", ""),
            ):
                self.add(1, href, "html_link")
        elif tag.lower() in {"embed", "iframe", "object"}:
            href = attributes.get("src", "") or attributes.get("data", "")
            if href and looks_like_pdf_resource(
                href,
                attributes.get("title", ""),
                attributes.get("type", ""),
            ):
                self.add(1, href, f"html_{tag.lower()}")
        elif tag.lower() == "a":
            self.anchor_href = attributes.get("href", "")
            self.anchor_text = []

    def handle_data(self, data: str) -> None:
        if self.anchor_href:
            self.anchor_text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() != "a" or not self.anchor_href:
            return
        text = " ".join("".join(self.anchor_text).split())
        if looks_like_pdf_resource(self.anchor_href, text):
            self.add(2, self.anchor_href, "pdf_anchor")
        self.anchor_href = ""
        self.anchor_text = []


def scholarly_pdf_links_from_html(
    data: bytes,
    base_url: str,
    *,
    max_links: int = 8,
) -> list[dict[str, str]]:
    try:
        html = data[:5_000_000].decode("utf-8", errors="replace")
    except (AttributeError, UnicodeDecodeError):
        return []
    parser = ScholarlyPdfLinkParser(base_url)
    try:
        parser.feed(html)
        parser.close()
    except Exception:
        return []
    ordered: list[dict[str, str]] = []
    seen: set[str] = set()
    for _priority, url, source in sorted(parser.candidates, key=lambda item: item[0]):
        if url in seen:
            continue
        seen.add(url)
        ordered.append({"url": url, "source": source})
        if len(ordered) >= max_links:
            break
    return ordered


def browser_context_fetch(
    context: Any,
    url: str,
    *,
    referer: str,
    timeout_ms: int,
) -> dict[str, Any]:
    response = None
    try:
        response = context.request.get(
            url,
            headers={
                "Accept": "application/pdf,text/html;q=0.9,application/octet-stream;q=0.8,*/*;q=0.7",
                "Referer": referer,
            },
            timeout=timeout_ms,
            fail_on_status_code=False,
        )
        headers = dict(getattr(response, "headers", {}) or {})
        return {
            "ok": True,
            "url": str(getattr(response, "url", "") or url),
            "status": int(getattr(response, "status", 0) or 0),
            "content_type": str(headers.get("content-type") or headers.get("Content-Type") or ""),
            "data": response.body(),
        }
    except Exception as error:
        return {"ok": False, "url": url, "error": str(error)[:500], "data": b""}
    finally:
        if response is not None:
            try:
                response.dispose()
            except Exception:
                pass


def browser_page_fetch(
    context: Any,
    url: str,
    *,
    referer: str,
    timeout_ms: int,
) -> dict[str, Any]:
    """Retry through Chrome's page network stack for browser-sensitive hosts."""
    if not callable(getattr(context, "new_page", None)):
        return {"ok": False, "url": url, "data": b""}
    page = None
    try:
        page = context.new_page()
        page.set_extra_http_headers(
            {
                "Accept": "application/pdf,text/html;q=0.9,application/octet-stream;q=0.8,*/*;q=0.7",
                "Referer": referer,
            }
        )
        response = page.goto(url, wait_until="commit", timeout=timeout_ms)
        if response is None:
            return {"ok": False, "url": url, "data": b""}
        headers = dict(getattr(response, "headers", {}) or {})
        finished = getattr(response, "finished", None)
        if callable(finished):
            finished()
        data = response.body()
        return {
            "ok": True,
            "url": str(getattr(response, "url", "") or page.url or url),
            "status": int(getattr(response, "status", 0) or 0),
            "content_type": str(headers.get("content-type") or headers.get("Content-Type") or ""),
            "data": data,
        }
    except Exception as error:
        return {"ok": False, "url": url, "error": str(error)[:500], "data": b""}
    finally:
        if page is not None:
            try:
                page.close()
            except Exception:
                pass


def browser_navigation_retry_needed(url: str, result: dict[str, Any]) -> bool:
    status = int(result.get("status") or 0)
    content_type = str(result.get("content_type") or "")
    return bool(
        status in {401, 403, 429}
        or (
            200 <= status < 400
            and looks_like_pdf_resource(url, content_type=content_type)
        )
    )


def browser_context_resolve_pdf(
    context: Any,
    url: str,
    *,
    referer: str,
    timeout_ms: int,
) -> dict[str, Any]:
    """Resolve a direct PDF or declared repository attachment with browser cookies."""
    first = browser_context_fetch(
        context,
        url,
        referer=referer,
        timeout_ms=timeout_ms,
    )
    data = bytes(first.get("data") or b"")
    resolved_url = str(first.get("url") or url)
    if b"%PDF-" not in data[:1024] and browser_navigation_retry_needed(url, first):
        navigated = browser_page_fetch(
            context,
            url,
            referer=referer,
            timeout_ms=timeout_ms,
        )
        navigated_data = bytes(navigated.get("data") or b"")
        if b"%PDF-" in navigated_data[:1024]:
            return {
                **navigated,
                "data": navigated_data,
                "resolved_url": str(navigated.get("url") or url),
                "resolution_method": "browser_navigation",
                "landing_pdf_candidates": 0,
            }
        if navigated.get("ok") and int(navigated.get("status") or 0) < 400:
            first = navigated
            data = navigated_data
            resolved_url = str(navigated.get("url") or url)
    if b"%PDF-" in data[:1024]:
        return {
            **first,
            "data": data,
            "resolved_url": resolved_url,
            "resolution_method": "direct_url",
            "landing_pdf_candidates": 0,
        }
    landing_links = (
        scholarly_pdf_links_from_html(data, resolved_url, max_links=3)
        if first.get("ok")
        else []
    )
    for link in landing_links:
        candidate = browser_context_fetch(
            context,
            link["url"],
            referer=resolved_url,
            timeout_ms=timeout_ms,
        )
        candidate_data = bytes(candidate.get("data") or b"")
        if b"%PDF-" not in candidate_data[:1024]:
            continue
        return {
            **candidate,
            "data": candidate_data,
            "resolved_url": str(candidate.get("url") or link["url"]),
            "resolution_method": str(link.get("source") or "landing_page"),
            "landing_pdf_candidates": len(landing_links),
        }
    return {
        **first,
        "data": b"",
        "resolved_url": resolved_url,
        "resolution_method": "unresolved",
        "landing_pdf_candidates": len(landing_links),
    }


def browser_fallback_paper(event: dict[str, Any]) -> dict[str, Any]:
    """Build the strongest paper identity available before the browser closes."""
    from literature.literature_review import (
        arxiv_id_from_text,
        clean_observed_paper_title,
        doi_from_text,
        scholar_result_metadata,
        title_from_pdf_url,
    )

    href = str(event.get("href") or "").strip()
    title = clean_observed_paper_title(
        str(event.get("paper_title") or event.get("title") or ""),
        href,
    )
    if not title:
        title = title_from_pdf_url(href)
    nearby_text = str(event.get("nearbyText") or "")
    paper: dict[str, Any] = {
        "title": title,
        "url": href,
        "pdf_url": href,
    }
    result_links = [
        dict(item)
        for item in event.get("result_links", []) or []
        if isinstance(item, dict) and str(item.get("href") or "").startswith(("http://", "https://"))
    ]
    if result_links:
        paper["result_links"] = result_links
    paper.update(scholar_result_metadata(title, nearby_text))
    doi = doi_from_text(f"{href} {nearby_text}")
    arxiv_id = arxiv_id_from_text(f"{href} {nearby_text}")
    if doi:
        paper["doi"] = doi
    if arxiv_id:
        paper["arxiv_id"] = arxiv_id
    return paper


def scholar_version_page_urls(event: dict[str, Any]) -> list[str]:
    """Return captured Google Scholar 'All versions' links for one result."""
    urls: list[str] = []
    for item in event.get("result_links", []) or []:
        if not isinstance(item, dict):
            continue
        href = str(item.get("href") or "").strip()
        text = " ".join(str(item.get("text") or "").lower().split())
        if not href.startswith(("http://", "https://")):
            continue
        parsed = urlparse(href)
        if "scholar.google" not in parsed.netloc.lower():
            continue
        query = parse_qs(parsed.query)
        if "cluster" in query or ("version" in text and "all" in text):
            urls.append(href)
    return list(dict.fromkeys(urls))[:2]


def browser_context_scholar_version_recovery(
    context: Any,
    event: dict[str, Any],
    *,
    timeout_ms: int,
) -> dict[str, Any]:
    """Find repository PDF links from the selected result's Scholar versions page."""
    candidates: list[dict[str, str]] = []
    for versions_url in scholar_version_page_urls(event):
        response = browser_context_fetch(
            context,
            versions_url,
            referer=str(event.get("source_page_url") or event.get("url") or "https://scholar.google.com/"),
            timeout_ms=timeout_ms,
        )
        if int(response.get("status") or 0) != 200:
            continue
        for link in scholarly_pdf_links_from_html(
            bytes(response.get("data") or b""),
            str(response.get("url") or versions_url),
            max_links=10,
        ):
            if any(item["url"] == link["url"] for item in candidates):
                continue
            candidates.append(
                {
                    "url": link["url"],
                    "source": f"Google Scholar All versions ({link['source']})",
                }
            )
    return {
        "urls": [item["url"] for item in candidates[:10]],
        "sources": {item["url"]: item["source"] for item in candidates[:10]},
    }


class PaperAccessPreflightService:
    """Run identity-safe OA checks off the Playwright event loop and cache results."""

    def __init__(self, max_workers: int = 4, max_wait_seconds: float = 3.5):
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.lock = threading.Lock()
        self.futures: dict[str, Future[dict[str, Any]]] = {}
        self.started_at: dict[str, float] = {}
        self.max_wait_seconds = max(0.01, float(max_wait_seconds))

    def check(self, payload: Any) -> dict[str, Any]:
        if not isinstance(payload, dict):
            return {"status": "unknown", "reason": "Invalid preflight payload."}
        paper = browser_fallback_paper(payload)
        title = " ".join(str(paper.get("title") or "").lower().split())
        doi = str(paper.get("doi") or "").lower()
        if not doi and not title:
            return {
                "status": "unknown",
                "reason": "No paper identity is available for an OA preflight.",
            }
        key = doi or "|".join(
            [
                title,
                str(paper.get("year") or ""),
                ",".join(str(author).lower() for author in paper.get("authors", []) or []),
            ]
        )
        with self.lock:
            future = self.futures.get(key)
            if future is None:
                from literature.paper_pdf_recovery import preflight_pdf_access

                future = self.executor.submit(preflight_pdf_access, paper)
                self.futures[key] = future
                self.started_at[key] = time.monotonic()
        if not future.done():
            if time.monotonic() - self.started_at.get(key, 0.0) >= self.max_wait_seconds:
                return {
                    "status": "unknown",
                    "reason": "OA index verification exceeded the interactive time limit.",
                }
            return {"status": "checking", "reason": "Checking OA indexes."}
        try:
            return dict(future.result())
        except Exception as error:
            return {
                "status": "unknown",
                "reason": f"OA preflight failed: {error}",
            }

    def close(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)


def paper_has_browser_fallback_identity(paper: dict[str, Any]) -> bool:
    return bool(
        paper.get("doi")
        or paper.get("arxiv_id")
        or (paper.get("authors") and paper.get("year"))
    )


def browser_context_try_recovery_candidates(
    context: Any,
    recovery: dict[str, Any],
    *,
    referer: str,
    timeout_ms: int,
    attempted_urls: set[str],
) -> dict[str, Any] | None:
    for candidate_url in list(recovery.get("urls", []) or [])[:4]:
        candidate_url = str(candidate_url)
        if not candidate_url or candidate_url in attempted_urls:
            continue
        attempted_urls.add(candidate_url)
        candidate = browser_context_resolve_pdf(
            context,
            candidate_url,
            referer=referer,
            timeout_ms=timeout_ms,
        )
        candidate_data = bytes(candidate.get("data") or b"")
        if b"%PDF-" not in candidate_data[:1024]:
            continue
        source = str(
            (recovery.get("sources") or {}).get(candidate_url)
            or "alternate source"
        )
        method = str(candidate.get("resolution_method") or "direct_url")
        return {
            **candidate,
            "data": candidate_data,
            "candidate_url": candidate_url,
            "resolution_method": f"browser_assisted:{source}:{method}",
        }
    return None


def browser_capture_attempt_urls(event: dict[str, Any]) -> list[str]:
    """Prefer URLs observed loading in Chrome, then fall back to queue metadata."""
    href = str(event.get("href") or "").strip()
    ordered: list[str] = []

    def add(url: Any, *, require_pdf_shape: bool = False) -> None:
        value = normalized_capture_url(str(url or ""))
        if not value or value in ordered:
            return
        if require_pdf_shape and not looks_like_pdf_resource(value):
            return
        ordered.append(value)

    add(event.get("resolved_pdf_url"))
    for candidate_url in event.get("candidate_urls", []) or []:
        add(candidate_url, require_pdf_shape=True)
    add(href)
    for result_link in event.get("result_links", []) or []:
        if not isinstance(result_link, dict):
            continue
        add(
            result_link.get("href"),
            require_pdf_shape=not bool(result_link.get("direct_pdf_link")),
        )
    return ordered[:6]


def capture_queued_literature_pdfs(
    context: Any,
    output: Path,
    session_id: str,
    *,
    timeout_ms: int = 10_000,
    max_papers: int = 12,
    include_alternate_recovery: bool = True,
    include_scholar_version_recovery: bool = True,
    max_total_seconds: float | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, int]:
    """Fetch queued PDFs while the observed browser's cookies are still active."""
    queued = final_queued_literature_events(output)[:max_papers]
    captured = 0
    failed = 0
    cache_dir = output.parent.parent / "pdf-cache" / session_id
    existing_captures = {
        normalized_capture_url(str(event.get("href") or "")): event
        for event in read_recorded_events(output)
        if event.get("type") == "literature_pdf_capture"
        and event.get("status") == "captured"
        and str(event.get("local_pdf_path") or "").strip()
        and Path(str(event.get("local_pdf_path"))).is_file()
    }
    deadline = (
        time.monotonic() + max(1.0, float(max_total_seconds))
        if max_total_seconds is not None
        else None
    )

    def report_progress(payload: dict[str, Any]) -> None:
        if progress_callback is None:
            return
        try:
            progress_callback(payload)
        except Exception:
            pass

    report_progress({"phase": "starting", "total": len(queued), "completed": 0})
    for index, event in enumerate(queued, start=1):
        href = str(event.get("href") or "").strip()
        paper_title = str(event.get("paper_title") or event.get("title") or "")
        report_progress(
            {
                "phase": "downloading",
                "total": len(queued),
                "completed": index - 1,
                "paper_title": paper_title,
            }
        )
        if normalized_capture_url(href) in existing_captures:
            captured += 1
            report_progress(
                {
                    "phase": "captured",
                    "total": len(queued),
                    "completed": index,
                    "paper_title": paper_title,
                }
            )
            continue
        capture_event: dict[str, Any] = {
            "type": "literature_pdf_capture",
            "timestamp": now(),
            "href": href,
            "paper_title": str(event.get("paper_title") or event.get("title") or ""),
            "status": "failed",
        }
        remaining_ms = (
            int(max(0.0, deadline - time.monotonic()) * 1000)
            if deadline is not None
            else timeout_ms
        )
        if deadline is not None and remaining_ms <= 0:
            capture_event["reason"] = (
                "Fast browser-session PDF capture reached its time budget; "
                "the CLI recovery pass will handle this paper."
            )
            failed += 1
            record_event(output, capture_event)
            report_progress(
                {
                    "phase": "failed",
                    "total": len(queued),
                    "completed": index,
                    "paper_title": paper_title,
                }
            )
            continue
        effective_timeout_ms = max(250, min(timeout_ms, remaining_ms))
        try:
            resolved: dict[str, Any] = {}
            data = b""
            attempted_primary_urls: list[str] = []
            for attempt_url in browser_capture_attempt_urls(event) or [href]:
                attempted_primary_urls.append(attempt_url)
                resolved = browser_context_resolve_pdf(
                    context,
                    attempt_url,
                    referer=str(
                        event.get("source_page_url")
                        or event.get("url")
                        or "https://scholar.google.com/"
                    ),
                    timeout_ms=effective_timeout_ms,
                )
                data = bytes(resolved.get("data") or b"")
                if b"%PDF-" in data[:1024]:
                    break
            capture_event.update(
                {
                    "http_status": int(resolved.get("status") or 0),
                    "content_type": str(resolved.get("content_type") or ""),
                    "landing_pdf_candidates": int(
                        resolved.get("landing_pdf_candidates") or 0
                    ),
                    "primary_urls_attempted": attempted_primary_urls,
                }
            )
            resolved_url = str(resolved.get("resolved_url") or href)
            resolution_method = str(
                resolved.get("resolution_method") or "queued_direct_url"
            )
            if b"%PDF-" not in data[:1024]:
                paper = browser_fallback_paper(event)
                attempted_urls: set[str] = set()
                scholar_recovery = (
                    browser_context_scholar_version_recovery(
                        context,
                        event,
                        timeout_ms=effective_timeout_ms,
                    )
                    if include_scholar_version_recovery
                    else {"urls": [], "sources": {}}
                )
                candidate = browser_context_try_recovery_candidates(
                    context,
                    scholar_recovery,
                    referer=str(event.get("source_page_url") or event.get("url") or href),
                    timeout_ms=effective_timeout_ms,
                    attempted_urls=attempted_urls,
                )
                if (
                    candidate is None
                    and include_alternate_recovery
                    and paper_has_browser_fallback_identity(paper)
                ):
                    from literature.paper_pdf_recovery import alternate_pdf_candidates

                    recovery = alternate_pdf_candidates(
                        paper,
                        failed_url=href,
                        failure_detail=str(
                            resolved.get("error")
                            or f"HTTP {resolved.get('status') or 0}"
                        ),
                        include_llm=False,
                    )
                    candidate = browser_context_try_recovery_candidates(
                        context,
                        recovery,
                        referer=href,
                        timeout_ms=effective_timeout_ms,
                        attempted_urls=attempted_urls,
                    )
                    if candidate is None:
                        recovery = alternate_pdf_candidates(
                            paper,
                            failed_url=href,
                            failure_detail=str(
                                resolved.get("error")
                                or f"HTTP {resolved.get('status') or 0}"
                            ),
                            include_llm=True,
                            trusted_recovery=recovery,
                        )
                        candidate = browser_context_try_recovery_candidates(
                            context,
                            recovery,
                            referer=href,
                            timeout_ms=effective_timeout_ms,
                            attempted_urls=attempted_urls,
                        )
                capture_event["browser_fallback_candidates"] = len(attempted_urls)
                if candidate is not None:
                    data = bytes(candidate.get("data") or b"")
                    resolved_url = str(
                        candidate.get("resolved_url")
                        or candidate.get("candidate_url")
                        or href
                    )
                    resolution_method = str(
                        candidate.get("resolution_method")
                        or "browser_assisted:alternate source"
                    )
                    capture_event.update(
                        {
                            "http_status": int(candidate.get("status") or 0),
                            "content_type": str(candidate.get("content_type") or ""),
                        }
                    )
            if b"%PDF-" not in data[:1024]:
                capture_event["reason"] = str(
                    resolved.get("error")
                    or "browser session found no downloadable PDF at the queued URL or its declared attachments"
                )
                failed += 1
            else:
                cache_dir.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256(href.encode("utf-8")).hexdigest()[:20]
                pdf_path = cache_dir / f"{digest}.pdf"
                pdf_path.write_bytes(data)
                capture_event.update(
                    {
                        "status": "captured",
                        "local_pdf_path": str(pdf_path),
                        "byte_count": len(data),
                        "resolved_pdf_url": resolved_url,
                        "resolution_method": resolution_method,
                    }
                )
                captured += 1
        except Exception as error:
            capture_event["reason"] = str(error)[:500]
            failed += 1
        record_event(output, capture_event)
        report_progress(
            {
                "phase": "captured" if capture_event.get("status") == "captured" else "failed",
                "total": len(queued),
                "completed": index,
                "paper_title": paper_title,
            }
        )
    report_progress(
        {
            "phase": "complete",
            "total": len(queued),
            "completed": len(queued),
            "captured": captured,
            "failed": failed,
        }
    )
    return {"queued": len(queued), "captured": captured, "failed": failed}


def start_enter_listener(done: threading.Event) -> threading.Thread:
    def wait_for_enter() -> None:
        try:
            input()
        except EOFError:
            pass
        done.set()

    thread = threading.Thread(target=wait_for_enter, daemon=True)
    thread.start()
    return thread


def observe_target(
    target: str,
    output: Path = LATEST_WEB_SESSION,
    task_analysis_override: dict[str, Any] | None = None,
    task_source_override: str | None = None,
    extra_urls: list[str] | None = None,
    literature_review_mode: bool = False,
    quiet: bool = False,
    session_id_override: str | None = None,
    allow_enter_signal: bool = True,
) -> dict[str, Any]:
    if task_analysis_override:
        task_analysis = task_analysis_override
        task_source = task_source_override
        url = task_analysis.get("suggested_url") or target
    else:
        args = argparse.Namespace(target=target)
        url, task_analysis, task_source = resolve_target(args)
    if not url:
        return {
            "ok": False,
            "error": "Observed browser capture requires an explicit HTTP(S) or file URL.",
            "url": "",
            "task_analysis": task_analysis,
            "task_source": task_source,
            "output": str(output),
        }
    latest_output = output
    latest_output.parent.mkdir(parents=True, exist_ok=True)
    session_id = session_id_override or f"web-{datetime.now().strftime('%Y%m%dT%H%M%S')}-{uuid4().hex[:8]}"
    output = latest_output.parent / "sessions" / f"{session_id}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.touch(exist_ok=False)

    try:
        from playwright.sync_api import Error as PlaywrightError
        from playwright.sync_api import sync_playwright
    except ImportError:
        return {
            "ok": False,
            "error": dependency_error(),
            "url": url,
            "task_analysis": task_analysis,
            "task_source": task_source,
            "output": str(latest_output),
            "session_id": session_id,
            "session_path": str(output),
        }

    extra_urls = extra_urls or []
    if quiet:
        completion_hint = (
            "close the browser or return to the foreground observer and press Enter"
            if allow_enter_signal
            else "close the observed browser window"
        )
        print(
            "Opening observed browser. Use the in-browser Import to Zotero "
            f"buttons, then {completion_hint}."
        )
    else:
        print(f"Opening {url}")
    for extra_url in extra_urls:
        if not quiet:
            print(f"Opening additional tab: {extra_url}")
    if task_analysis and not quiet:
        print(f"Task analysis source: {task_source}")
        print(f"Task: {task_analysis.get('task', 'unknown')}")
        known_constraints = task_analysis.get("known_constraints") or {}
        if known_constraints:
            print("Parsed from prompt:")
            for key, value in known_constraints.items():
                print(f"- {key}: {value}")
        print("Observation goals:")
        for goal in task_analysis.get("observation_goals", []):
            print(f"- {goal}")
    if not quiet:
        print(f"Recording interactions to {output}")
        print("Interact with the page manually.")
        print("Done signal: close the browser window, or return here and press Enter.")

    with sync_playwright() as playwright:
        context, browser_runtime = launch_observed_browser_context(
            playwright,
            observed_browser_profile_root(latest_output),
            headless=False,
            session_id=session_id,
        )
        initial_pages = list(context.pages)
        page = context.new_page()
        for initial_page in initial_pages:
            try:
                initial_page.close()
            except PlaywrightError:
                pass
        done = threading.Event()
        finish_requested = threading.Event()
        observed_pages: list[Any] = []
        attached_page_ids: set[int] = set()
        captured_response_urls: set[str] = set()
        literature_queue: dict[str, dict[str, Any]] = {}
        literature_candidates: dict[str, dict[str, Any]] = {}
        paper_access_results: dict[str, dict[str, Any]] = {}
        browser_verified_access_urls: set[str] = set()
        pending_pdf_visits: dict[int, dict[str, Any]] = {}
        latest_literature_pdf_visit: dict[str, Any] = {}
        access_preflight = (
            PaperAccessPreflightService() if literature_review_mode else None
        )

        def bound_page(source: Any) -> Any | None:
            if isinstance(source, dict):
                return source.get("page")
            return None

        def pending_pdf_item(source_or_page: Any) -> dict[str, Any] | None:
            page_value = (
                bound_page(source_or_page)
                if isinstance(source_or_page, dict)
                else source_or_page
            )
            if page_value is None:
                return None
            pending = pending_pdf_visits.get(id(page_value))
            if not pending:
                return None
            if time.monotonic() - float(pending.get("registered_at") or 0.0) > 120:
                pending_pdf_visits.pop(id(page_value), None)
                return None
            item = pending.get("item")
            return dict(item) if isinstance(item, dict) else None

        def record_bound_event(source: Any, event: Any) -> None:
            if isinstance(event, dict):
                record_event(output, event)

        def check_paper_access(_: Any, payload: Any) -> dict[str, Any]:
            if isinstance(payload, dict):
                href = str(payload.get("href") or "").strip()
                if href:
                    literature_candidates[href] = dict(payload)
                payload_urls = paper_access_payload_urls(payload)
                if payload_urls & browser_verified_access_urls:
                    return {
                        "status": "resolvable",
                        "reason": "PDF access was verified in the observed Chrome session.",
                        "source": "live_browser_response",
                    }
                cached = next(
                    (
                        paper_access_results[url]
                        for url in payload_urls
                        if url in paper_access_results
                    ),
                    None,
                )
                if cached is not None:
                    return dict(cached)
            if access_preflight is None:
                return {"status": "unknown", "reason": "Preflight is unavailable."}
            result = access_preflight.check(payload)
            if isinstance(payload, dict) and result.get("status") != "checking":
                for url in paper_access_payload_urls(payload):
                    paper_access_results[url] = dict(result)
            return result

        def update_literature_queue(_: Any, payload: Any) -> dict[str, Any]:
            if not isinstance(payload, dict):
                return {"ok": False, "count": len(literature_queue)}
            item = payload.get("item") or {}
            if not isinstance(item, dict):
                return {"ok": False, "count": len(literature_queue)}
            href = str(item.get("href") or "")
            if not href:
                return {"ok": False, "count": len(literature_queue)}
            if str(payload.get("action") or "") == "remove":
                literature_queue.pop(href, None)
            else:
                literature_queue[href] = dict(item)
                literature_candidates[href] = dict(item)
            return {"ok": True, "count": len(literature_queue)}

        def get_literature_queue(_: Any) -> list[dict[str, Any]]:
            return list(literature_queue.values())

        def get_latest_literature_pdf_visit(_: Any) -> dict[str, Any]:
            return dict(latest_literature_pdf_visit)

        def register_literature_pdf_visit(source: Any, payload: Any) -> dict[str, Any]:
            if not isinstance(payload, dict):
                return {}
            href = str(payload.get("href") or "").strip()
            if not href:
                return {}
            item = dict(payload)
            if item.get("opened"):
                latest_literature_pdf_visit.clear()
                latest_literature_pdf_visit.update(item)
            literature_candidates[href] = item
            source_page = bound_page(source)
            if source_page is not None:
                pending_pdf_visits[id(source_page)] = {
                    "item": item,
                    "registered_at": time.monotonic(),
                }
            record_event(
                output,
                {
                    "type": "literature_pdf_visit_registered",
                    "timestamp": now(),
                    "href": href,
                    "paper_title": str(item.get("paper_title") or ""),
                    "source_page_url": str(item.get("source_page_url") or ""),
                },
            )
            return item

        def finish_literature_search(_: Any) -> dict[str, Any]:
            if not finish_requested.is_set():
                record_event(
                    output,
                    {
                        "type": "literature_search_finish_requested",
                        "timestamp": now(),
                        "queued_count": len(literature_queue),
                    },
                )
            finish_requested.set()
            done.set()
            return {"ok": True, "count": len(literature_queue)}

        def show_pdf_download_progress(progress: dict[str, Any]) -> None:
            for observed_page in observed_pages:
                try:
                    if observed_page.is_closed():
                        continue
                    observed_page.evaluate(
                        "payload => { if (typeof window.collabUpdatePdfDownloadProgress === 'function') window.collabUpdatePdfDownloadProgress(payload); }",
                        progress,
                    )
                except PlaywrightError:
                    continue

        def publish_verified_pdf_access(captured: dict[str, Any]) -> None:
            href = str(captured.get("href") or "")
            verified_urls = paper_access_payload_urls(captured)
            browser_verified_access_urls.update(verified_urls)
            verified_result = {
                "status": "resolvable",
                "reason": "PDF access was verified in the observed Chrome session.",
                "source": "live_browser_response",
            }
            for url in verified_urls:
                paper_access_results[url] = dict(verified_result)
            updates: dict[str, Any] = {
                "access_status": "",
                "access_reason": "",
                "resolved_pdf_url": str(captured.get("resolved_pdf_url") or ""),
            }
            if str(captured.get("local_pdf_path") or ""):
                updates["local_pdf_path"] = str(captured["local_pdf_path"])
            if href in literature_candidates:
                literature_candidates[href] = {
                    **literature_candidates[href],
                    **updates,
                }
            if href in literature_queue:
                literature_queue[href] = {**literature_queue[href], **updates}
            for current_page in observed_pages:
                try:
                    if current_page.is_closed():
                        continue
                    current_page.evaluate(
                        "payload => { if (typeof window.collabMarkPdfAccessVerified === 'function') window.collabMarkPdfAccessVerified(payload); }",
                        captured,
                    )
                except PlaywrightError:
                    continue

        def attach_page(observed_page: Any, source: str = "page") -> None:
            page_id = id(observed_page)
            if page_id in attached_page_ids:
                return
            attached_page_ids.add(page_id)
            observed_pages.append(observed_page)

            def record_navigation(frame: Any) -> None:
                if not observed_page.is_closed() and frame == observed_page.main_frame:
                    record_event(
                        output,
                        {
                            "type": "urlchange",
                            "timestamp": now(),
                            "url": observed_page.url,
                            "page_source": source,
                        },
                    )
                    if literature_review_mode:
                        try:
                            observed_page.evaluate(LITERATURE_REVIEW_SCRIPT)
                        except PlaywrightError:
                            pass

            def record_close(_: Any) -> None:
                record_event(
                    output,
                    {
                        "type": "page_closed",
                        "timestamp": now(),
                        "url": getattr(observed_page, "url", ""),
                        "page_source": source,
                    },
                )
                if observed_pages and all(item.is_closed() for item in observed_pages):
                    done.set()

            def record_pdf_response(response: Any) -> None:
                if not literature_review_mode:
                    return
                response_url = normalized_capture_url(
                    str(getattr(response, "url", "") or "")
                )
                if not response_url or response_url in captured_response_urls:
                    return
                headers = dict(getattr(response, "headers", {}) or {})
                content_type = str(
                    headers.get("content-type") or headers.get("Content-Type") or ""
                ).lower()
                status = int(getattr(response, "status", 0) or 0)
                matched, _matched_queue, request_urls = matched_item_for_live_pdf_response(
                    response,
                    page_url=str(getattr(observed_page, "url", "") or ""),
                    literature_queue=literature_queue,
                    literature_candidates=literature_candidates,
                )
                if matched is None:
                    matched = pending_pdf_item(observed_page)
                if matched is not None and 200 <= status < 400 and "pdf" in content_type:
                    verified = {
                        **matched,
                        "href": str(matched.get("href") or response_url),
                        "resolved_pdf_url": response_url,
                        "candidate_urls": sorted(
                            paper_access_payload_urls(matched)
                            | {
                                normalized_capture_url(url)
                                for url in request_urls
                                if normalized_capture_url(url)
                            }
                            | {response_url}
                        ),
                        "resolution_method": "live_browser_visible_pdf",
                    }
                    publish_verified_pdf_access(verified)
                    record_event(
                        output,
                        {
                            "type": "literature_pdf_access_verified",
                            "timestamp": now(),
                            "href": verified["href"],
                            "paper_title": str(verified.get("paper_title") or ""),
                            "resolved_pdf_url": response_url,
                            "resolution_method": "live_browser_visible_pdf",
                            "candidate_urls": list(verified.get("candidate_urls") or []),
                        },
                    )
                    pending_pdf_visits.pop(id(observed_page), None)

            def capture_finished_pdf_request(request: Any) -> None:
                if not literature_review_mode:
                    return
                try:
                    response = request.response()
                except Exception:
                    return
                if response is None:
                    return
                response_url = normalized_capture_url(
                    str(getattr(response, "url", "") or "")
                )
                if not response_url or response_url in captured_response_urls:
                    return
                captured = capture_live_browser_pdf_response(
                    response,
                    page_url=str(getattr(observed_page, "url", "") or ""),
                    literature_queue=literature_queue,
                    literature_candidates=literature_candidates,
                    output=output,
                    session_id=session_id,
                )
                if captured is not None:
                    captured_response_urls.add(response_url)
                    publish_verified_pdf_access(captured)
                    pending_pdf_visits.pop(id(observed_page), None)
                    return

            def install_cdp_pdf_capture() -> None:
                """Capture publisher bytes before Chrome's PDF viewer consumes them."""
                new_cdp_session = getattr(context, "new_cdp_session", None)
                if not callable(new_cdp_session):
                    return
                try:
                    cdp_session = new_cdp_session(observed_page)
                except Exception:
                    return

                def capture_paused_response(event: dict[str, Any]) -> None:
                    request_id = str(event.get("requestId") or "")
                    if not request_id:
                        return
                    try:
                        request_payload = event.get("request") or {}
                        response_url = normalized_capture_url(
                            str(request_payload.get("url") or "")
                        )
                        response_headers = {
                            str(header.get("name") or "").lower(): str(
                                header.get("value") or ""
                            )
                            for header in event.get("responseHeaders", []) or []
                            if isinstance(header, dict)
                        }
                        content_type = str(response_headers.get("content-type") or "")
                        status = int(event.get("responseStatusCode") or 0)
                        if (
                            not response_url
                            or response_url in captured_response_urls
                            or not (200 <= status < 400)
                            or not looks_like_pdf_resource(
                                response_url,
                                content_type=content_type,
                            )
                        ):
                            return
                        matched = queued_item_for_live_pdf(
                            response_url,
                            str(getattr(observed_page, "url", "") or ""),
                            literature_queue,
                        )
                        matched_queue = matched is not None
                        if matched is None:
                            matched = queued_item_for_live_pdf(
                                response_url,
                                str(getattr(observed_page, "url", "") or ""),
                                literature_candidates,
                            )
                        if matched is None:
                            matched = pending_pdf_item(observed_page)
                        if matched is None:
                            return
                        body_payload = cdp_session.send(
                            "Fetch.getResponseBody",
                            {"requestId": request_id},
                        )
                        captured = save_live_browser_pdf_bytes(
                            decoded_cdp_response_body(dict(body_payload or {})),
                            response_url=response_url,
                            matched_item=matched,
                            matched_queue=matched_queue,
                            output=output,
                            session_id=session_id,
                            http_status=status,
                            content_type=content_type,
                            resolution_method="live_browser_cdp_response",
                            source_page_url=str(
                                getattr(observed_page, "url", "") or ""
                            ),
                        )
                        if captured is not None:
                            captured_response_urls.add(response_url)
                            publish_verified_pdf_access(captured)
                            pending_pdf_visits.pop(id(observed_page), None)
                    except Exception:
                        pass
                    finally:
                        try:
                            cdp_session.send(
                                "Fetch.continueRequest",
                                {"requestId": request_id},
                            )
                        except Exception:
                            pass

                try:
                    cdp_session.on("Fetch.requestPaused", capture_paused_response)
                    cdp_session.send(
                        "Fetch.enable",
                        {
                            "patterns": [
                                {"urlPattern": "*://*/*.pdf*", "requestStage": "Response"},
                                {"urlPattern": "*://*/pdf/*", "requestStage": "Response"},
                                {"urlPattern": "*://*/pdfdirect/*", "requestStage": "Response"},
                                {"urlPattern": "*://*/bitstream*", "requestStage": "Response"},
                                {"urlPattern": "*://*/download*", "requestStage": "Response"},
                                {"urlPattern": "*://*/fulltext*", "requestStage": "Response"},
                            ]
                        },
                    )
                except Exception:
                    try:
                        cdp_session.detach()
                    except Exception:
                        pass

            observed_page.on("close", record_close)
            observed_page.on("framenavigated", record_navigation)
            if literature_review_mode:
                observed_page.on("response", record_pdf_response)
                observed_page.on("requestfinished", capture_finished_pdf_request)
                install_cdp_pdf_capture()
            try:
                observed_page.expose_binding("collabRecordEvent", record_bound_event)
            except PlaywrightError:
                pass
            if literature_review_mode:
                try:
                    observed_page.expose_binding(
                        "collabCheckPaperAccess",
                        check_paper_access,
                    )
                except PlaywrightError:
                    pass
                try:
                    observed_page.expose_binding(
                        "collabUpdateLiteratureQueue",
                        update_literature_queue,
                    )
                    observed_page.expose_binding(
                        "collabGetLiteratureQueue",
                        get_literature_queue,
                    )
                    observed_page.expose_binding(
                        "collabGetLatestLiteraturePdfVisit",
                        get_latest_literature_pdf_visit,
                    )
                    observed_page.expose_binding(
                        "collabRegisterLiteraturePdfVisit",
                        register_literature_pdf_visit,
                    )
                    observed_page.expose_binding(
                        "collabFinishLiteratureSearch",
                        finish_literature_search,
                    )
                except PlaywrightError:
                    pass
            observed_page.add_init_script(OBSERVER_SCRIPT)
            if literature_review_mode:
                observed_page.add_init_script(LITERATURE_REVIEW_SCRIPT)
            try:
                observed_page.evaluate(OBSERVER_SCRIPT)
                if literature_review_mode:
                    observed_page.evaluate(LITERATURE_REVIEW_SCRIPT)
            except PlaywrightError:
                pass

        def record_new_page(new_page: Any) -> None:
            try:
                opener = new_page.opener()
            except PlaywrightError:
                opener = None
            if opener is not None and id(opener) in pending_pdf_visits:
                pending_pdf_visits[id(new_page)] = dict(
                    pending_pdf_visits.pop(id(opener))
                )
            attach_page(new_page, "popup")
            record_event(
                output,
                {
                    "type": "opened_page",
                    "timestamp": now(),
                    "url": getattr(new_page, "url", ""),
                    "page_source": "popup",
                },
            )

        context.on("close", lambda _: done.set())
        context.on("page", record_new_page)
        attach_page(page, "main")
        page.goto(url, wait_until="domcontentloaded")
        page.evaluate(OBSERVER_SCRIPT)
        if literature_review_mode:
            page.evaluate(LITERATURE_REVIEW_SCRIPT)
        opened_event = {
            "type": "opened",
            "timestamp": now(),
            "url": url,
            "browser_runtime": browser_runtime["runtime"],
            "browser_profile": browser_runtime["profile"],
            "browser_fallback": browser_runtime["fallback"],
        }
        if task_analysis:
            opened_event["task_analysis"] = task_analysis
            opened_event["task_source"] = task_source
        record_event(output, opened_event)
        for index, extra_url in enumerate(extra_urls, start=1):
            extra_page = context.new_page()
            attach_page(extra_page, f"reading_tab_{index}")
            try:
                extra_page.goto(extra_url, wait_until="domcontentloaded")
                extra_page.evaluate(OBSERVER_SCRIPT)
                if literature_review_mode:
                    extra_page.evaluate(LITERATURE_REVIEW_SCRIPT)
                record_event(
                    output,
                    {
                        "type": "opened_page",
                        "timestamp": now(),
                        "url": extra_url,
                        "page_source": f"reading_tab_{index}",
                    },
                )
                capture_snapshot(extra_page, output)
            except PlaywrightError as error:
                record_event(
                    output,
                    {
                        "type": "open_error",
                        "timestamp": now(),
                        "url": extra_url,
                        "page_source": f"reading_tab_{index}",
                        "error": str(error)[:500],
                    },
                )
        drain_browser_events(page, output)
        capture_snapshot(page, output)

        if allow_enter_signal:
            start_enter_listener(done)
        last_snapshot_time = time.monotonic()
        while not done.is_set():
            open_pages = [item for item in observed_pages if not item.is_closed()]
            if not open_pages:
                done.set()
                break
            for observed_page in open_pages:
                drain_browser_events(observed_page, output)
            current_time = time.monotonic()
            if current_time - last_snapshot_time >= 5:
                for observed_page in open_pages:
                    capture_snapshot(observed_page, output)
                last_snapshot_time = current_time
            time.sleep(0.5)

        try:
            pass
        finally:
            closed_url = url
            closed_title = ""
            for observed_page in observed_pages:
                try:
                    if not observed_page.is_closed():
                        drain_browser_events(observed_page, output)
                        capture_snapshot(observed_page, output)
                        observed_page.evaluate(CLEANUP_SCRIPT)
                except PlaywrightError:
                    pass
                try:
                    if not observed_page.is_closed():
                        closed_url = observed_page.url
                except PlaywrightError:
                    pass
                try:
                    if not observed_page.is_closed():
                        closed_title = observed_page.title()
                except PlaywrightError:
                    pass
            record_event(
                output,
                {
                    "type": "closed",
                    "timestamp": now(),
                    "url": closed_url,
                    "title": closed_title,
                },
            )
            if literature_review_mode and finish_requested.is_set():
                # The explicit finish action keeps the authenticated browser
                # context alive while direct, landing-page, and verified
                # alternate-source PDF candidates are captured with live UI.
                capture_queued_literature_pdfs(
                    context,
                    output,
                    session_id,
                    timeout_ms=2_500,
                    include_alternate_recovery=False,
                    include_scholar_version_recovery=False,
                    max_total_seconds=20.0,
                    progress_callback=show_pdf_download_progress,
                )
                time.sleep(0.7)
            if access_preflight is not None:
                access_preflight.close()
            try:
                context.close()
            except PlaywrightError:
                pass

    latest_output.write_text(output.read_text(encoding="utf-8"), encoding="utf-8")
    latest_index = latest_output.parent / "latest-session.json"
    latest_index.write_text(
        json.dumps(
            {
                "session_id": session_id,
                "session_path": str(output),
                "latest_compatibility_path": str(latest_output),
                "created_at": now(),
                "task": target,
                "url": url,
            },
            indent=2,
            ensure_ascii=True,
        )
        + "\n",
        encoding="utf-8",
    )
    if not quiet:
        print(f"Saved web interaction memory to {output}")
    return {
        "ok": True,
        "url": url,
        "task_analysis": task_analysis,
        "task_source": task_source,
        "output": str(latest_output),
        "session_id": session_id,
        "session_path": str(output),
        "browser_runtime": browser_runtime["runtime"],
        "browser_profile": browser_runtime["profile"],
        "browser_fallback": browser_runtime["fallback"],
    }


def start_observed_target_background(
    target: str,
    output: Path = LATEST_WEB_SESSION,
    task_analysis_override: dict[str, Any] | None = None,
    task_source_override: str | None = None,
    extra_urls: list[str] | None = None,
    literature_review_mode: bool = False,
    quiet: bool = True,
) -> dict[str, Any]:
    """Launch a durable observer worker while returning control to the CLI."""
    session_id = f"web-{datetime.now().strftime('%Y%m%dT%H%M%S')}-{uuid4().hex[:8]}"
    session_path = output.parent / "sessions" / f"{session_id}.jsonl"
    worker_dir = output.parent / "workers"
    worker_dir.mkdir(parents=True, exist_ok=True)
    request_path = worker_dir / f"{session_id}-request.json"
    completion_path = worker_dir / f"{session_id}-completion.json"
    log_path = worker_dir / f"{session_id}.log"
    request = {
        "target": target,
        "output": str(output),
        "task_analysis_override": task_analysis_override,
        "task_source_override": task_source_override,
        "extra_urls": list(extra_urls or []),
        "literature_review_mode": bool(literature_review_mode),
        "quiet": bool(quiet),
        "allow_enter_signal": False,
        "session_id": session_id,
        "completion_path": str(completion_path),
    }
    request_path.write_text(
        json.dumps(request, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    worker_platform = platform_key()
    popen_lifecycle: dict[str, Any] = {
        "start_new_session": worker_platform != "windows",
    }
    if worker_platform == "windows":
        # A Windows child attached to the CLI console can receive the console's
        # close event when the user exits the terminal. Detach the observer so
        # an in-progress literature search can still write its completion file.
        popen_lifecycle["creationflags"] = (
            int(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
            | int(getattr(subprocess, "DETACHED_PROCESS", 0))
        )
    try:
        with log_path.open("ab") as log_handle:
            process = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker-request",
                    str(request_path.resolve()),
                ],
                cwd=str(Path.cwd()),
                stdin=subprocess.DEVNULL,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                **popen_lifecycle,
            )
    except OSError as error:
        return {
            "ok": False,
            "error": f"Could not start observed browser worker: {error}",
            "request_path": str(request_path),
            "log_path": str(log_path),
        }
    # Surface fast worker failures (missing Playwright/browser runtime, invalid
    # launch configuration) before the CLI reports an active search episode.
    startup_deadline = time.monotonic() + 0.75
    while time.monotonic() < startup_deadline:
        if completion_path.exists():
            try:
                completion = json.loads(completion_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                completion = {}
            if completion and not completion.get("ok"):
                return {
                    **completion,
                    "request_path": str(request_path),
                    "completion_path": str(completion_path),
                    "log_path": str(log_path),
                    "pid": process.pid,
                }
            break
        time.sleep(0.05)
    return {
        "ok": True,
        "status": "active",
        "session_id": session_id,
        "session_path": str(session_path),
        "request_path": str(request_path),
        "completion_path": str(completion_path),
        "log_path": str(log_path),
        "pid": process.pid,
    }


def run_worker_request(request_path: Path) -> int:
    completion_path: Path | None = None
    result: dict[str, Any]
    try:
        request = json.loads(request_path.read_text(encoding="utf-8"))
        completion_path = Path(str(request["completion_path"]))
        result = observe_target(
            str(request.get("target") or ""),
            Path(str(request.get("output") or LATEST_WEB_SESSION)),
            request.get("task_analysis_override"),
            request.get("task_source_override"),
            list(request.get("extra_urls") or []),
            bool(request.get("literature_review_mode")),
            bool(request.get("quiet", True)),
            str(request.get("session_id") or "") or None,
            bool(request.get("allow_enter_signal", False)),
        )
    except Exception as error:
        result = {"ok": False, "error": str(error), "request_path": str(request_path)}
        if completion_path is None:
            completion_path = request_path.with_name(
                request_path.name.replace("-request.json", "-completion.json")
            )
    completion_path.parent.mkdir(parents=True, exist_ok=True)
    temp = completion_path.with_name(f".{completion_path.name}.{uuid4().hex}.tmp")
    temp.write_text(
        json.dumps({"completed_at": now(), **result}, indent=2, ensure_ascii=True)
        + "\n",
        encoding="utf-8",
    )
    temp.replace(completion_path)
    return 0 if result.get("ok") else 1


def main() -> None:
    args = parse_args()
    if args.worker_request:
        raise SystemExit(run_worker_request(Path(args.worker_request)))
    target = args.target or ""
    result = observe_target(target, Path(args.output))
    if not result["ok"]:
        print(result["error"])


if __name__ == "__main__":
    main()
