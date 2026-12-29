"""Parallax CLI prototype.

This is a research-demo CLI, not an autonomous coding agent. It makes
collaboration state explicit: intent, initiative, grounded artifacts,
checkpoints, decisions, branches, and exportable traces.
"""

from __future__ import annotations

import asyncio
import contextlib
import difflib
import io
import inspect
import json
import shlex
import csv
import os
import re
import select
import shutil
import subprocess
import sys
import threading
import textwrap
import time
import unicodedata
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable
from urllib.parse import unquote, urlencode, urlparse

try:
    import msvcrt as _WINDOWS_CONSOLE
except ImportError:
    _WINDOWS_CONSOLE = None

from core.decision_verification import reconcile_label_decision
from core.terminal_figures import append_terminal_figure
from network.gephi_selection_output import write_selection_artifacts, node_data_markdown, neighbor_markdown
from network.gephi_comparison import ComparisonUnavailable
from core.evidence_package import EvidencePackageBudgetError
from network.gephi_observer import (
    GEPHI_SESSION,
    assess_gephi_transfer_materiality,
    assess_gephi_grounding_sufficiency,
    build_cross_session_gephi_grounding_selection,
    build_gephi_action_plan,
    build_gephi_conversation_evidence,
    build_gephi_selection_output,
    build_gephi_grounding_selection,
    capture_live_gephi_checkpoint,
    classify_node_edge_tables,
    consume_gephi_lifecycle_notifications,
    execute_live_gephi_appearance_edit,
    execute_live_gephi_highest_degree_selection,
    execute_live_gephi_layout_edit,
    execute_live_gephi_node_size_edit,
    execute_live_gephi_statistics,
    execute_live_gephi_visualization_edit,
    execute_live_gephi_visualization_seed,
    gephi_lifecycle_notifications_pending,
    gephi_bridge_recovery_guidance,
    is_selected_cpc_ranking_request,
    generate_gexf_from_tables,
    generate_gephi_alternative_transfer_plan,
    gephi_transfer_requires_choice,
    compatible_only_gephi_transfer_plan,
    materialize_fresh_active_gephi_readback,
    prepare_gephi_followup_plan,
    persist_gephi_session_state,
    is_gephi_appearance_edit_request,
    is_gephi_guidance_request,
    is_gephi_selection_inspection_request,
    is_highest_degree_node_request,
    is_gephi_layout_edit_request,
    is_gephi_visualization_seed_request,
    read_active_gephi_session,
    read_gephi_history_sessions,
    read_gephi_session,
    reconcile_active_gephi_session,
    record_gephi_grounding_correction,
    render_gephi_context,
    start_gephi_lifecycle_watcher,
    start_gephi_observation,
    write_grounded_gephi_answer_artifact,
    write_scoped_gephi_analysis,
)
from network.gephi_cases import (
    is_gephi_network_comparison,
    gephi_display_text,
    gephi_case_metadata_for_path,
    requested_gephi_visualization_seed,
    resolve_gephi_case_request,
)
from literature.literature_review import (
    active_literature_episodes,
    LIT_REVIEW_SESSIONS,
    LIT_REVIEW_STATE,
    LIT_REVIEW_NOTIFICATIONS,
    add_paper_note,
    adaptive_search_recommendations,
    classify_annotation_task_evidence,
    annotation_quality_assessment,
    annotation_evidence_id,
    append_review_interaction_events,
    apply_pdf_annotation_diff,
    apply_zotero_pdf_annotation_diff,
    apply_zotero_diff,
    build_grounding_selection,
    diff_pdf_annotation_snapshots,
    diff_zotero_snapshots,
    extract_corpus_request_framing,
    extract_candidate_papers_from_web_events,
    extract_excluded_paper_ids,
    extract_included_paper_ids,
    extract_review_decisions_from_web_events,
    find_paper_for_pdf_path,
    create_grounding_selection,
    create_literature_evidence_checkpoint,
    consume_literature_notifications,
    current_review_papers,
    enrich_review_metadata_from_web_events,
    infer_coverage,
    grounding_scope_facets,
    import_web_observed_papers,
    import_pdf_annotations,
    import_zotero_export,
    initialize_review,
    is_pdf_url,
    search_url,
    find_paper,
    mark_paper,
    normalize_title,
    read_review_state,
    rebuild_semantic_observations,
    record_search_session,
    recommend_next_step,
    render_next_step,
    render_paper_table,
    render_review_context,
    render_review_plan,
    review_task_analysis,
    snapshot_pdf_annotations,
    status_counts,
    start_literature_episode,
    snapshot_zotero_export,
    suggested_query_expansions,
    strip_grounding_source_phrases,
    update_review_queries,
    update_adaptive_search_queries,
    upsert_paper,
    upsert_zotero_bridge_items,
    write_review_state,
    finalize_literature_episode,
    finalize_literature_review_session,
    queue_literature_notification,
    write_structured_review_artifact,
    write_scoped_review_artifact,
    paper_annotation_pages,
    paper_annotation_theme_counts,
    set_annotation_color_semantics,
    paper_scope_relevance_prior,
    paper_reading_completion,
)
from core.local_llm import (
    analyze_annotation_color_semantics_with_claude,
    analyze_corpus_task_framing_with_claude,
    answer_gephi_question_with_claude,
    analyze_case_domain_with_claude,
    analyze_project_brief_for_literature_with_claude,
    analyze_literature_project_request_with_claude,
    analyze_literature_search_scope_with_claude,
    analyze_literature_action_with_claude,
    analyze_literature_organization_with_claude,
    summarize_web_events_with_claude,
    summarize_literature_checkpoint_diff_with_claude,
)
from literature.paper_pdf_recovery import alternate_pdf_candidates, verify_downloaded_pdf_identity
from literature.literature_corpus import (
    DEFAULT_LITERATURE_CORPUS_DIR,
    active_corpus_record,
    apply_corpus_citation_decisions,
    apply_literature_section_plan,
    assess_literature_corpus,
    index_literature_corpus,
    refresh_local_pdf_identity,
    synthesis_citation_range_paper_ids,
)
from core.platform_runtime import (
    ZOTERO_PROCESS_NAMES,
    choose_file,
    launch_application,
    macos_application_running,
    open_path,
    open_url as open_system_url,
    pid_running,
    platform_key,
    process_running,
    resolve_zotero_application,
)
from literature.semantic_scholar_client import request_json as semantic_scholar_request_json
from literature.academic_synthesis import (
    paper_has_annotations,
    synthesis_bibliography_papers,
    write_academic_synthesis,
    write_academic_synthesis_revision,
    write_synthesis_bibliography,
)
from literature.citation_outputs import LATEX_COMMANDS, normalize_style
from literature.citation_metadata import resolve_review_metadata
from core.session_logs import (
    append_chat_turn,
    clean_terminal_text,
    sync_gephi_session_log,
    sync_literature_session_log,
)
from literature.evidence_adjudication import (
    adjudicate_papers,
    adjudicate_selection,
    concise_paper_reason,
    persist_adjudication,
    reconcile_paper_annotation_decisions,
    set_user_override,
)
from core.task_semantics import (
    build_task_frame,
    classify_semantic_relation,
    evolve_task_state,
    extract_concepts,
    is_literature_discovery_kickoff,
    normalize_literature_request,
    query_portfolio_summary,
    rank_query_portfolio,
    route_external_app_need,
    semantic_similarity,
)
from literature.literature_request import clean_literature_scope, normalize_research_spelling, publication_year_range
from literature.web_context import (
    LATEST_WEB_MEMORY,
    LATEST_WEB_SESSION,
    build_semantic_memory,
    read_jsonl,
    render_web_context,
    summarize_web_events,
    write_web_memory,
)
from literature.web_observer import (
    observe_target,
    scholarly_pdf_links_from_html,
    start_observed_target_background,
)
from literature.pdf_bridge import PDF_BRIDGE_DIR, annotation_identity, begin_pdf_read_session, finish_pdf_read_session, read_zotero_pdf_annotations, diff_zotero_pdf_annotation_snapshots, write_controlled_pdf_reader
from literature.zotero_bridge import (
    ZOTERO_IMPORT_INBOX,
    cleanup_zotero_import_manifests,
    clear_import_requests,
    cleanup_zotero_temp_copies,
    diff_zotero_db_snapshots,
    installed_zotero_live_plugin_paths,
    install_zotero_live_plugin,
    live_bridge_paths,
    live_event_cursor,
    queue_pdf_import_request,
    read_live_events_since,
    read_zotero_snapshot,
    render_collections,
    summarize_zotero_live_events,
    zotero_automatic_import_bridge_status,
)

try:
    import questionary

    QUESTIONARY_AVAILABLE = os.environ.get("COLLAB_USE_QUESTIONARY") == "1"
except ImportError:
    questionary = None
    QUESTIONARY_AVAILABLE = False

try:
    from prompt_toolkit.application import get_app, run_in_terminal
    from prompt_toolkit.formatted_text import FormattedText
    from prompt_toolkit.history import DummyHistory
    from prompt_toolkit.input.ansi_escape_sequences import ANSI_SEQUENCES
    from prompt_toolkit.input.vt100_parser import _IS_PREFIX_OF_LONGER_MATCH_CACHE
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.keys import Keys
    from prompt_toolkit.output import create_output
    from prompt_toolkit.shortcuts import PromptSession
    from prompt_toolkit.styles import Style

    PROMPT_TOOLKIT_AVAILABLE = True
except ImportError:
    get_app = None
    run_in_terminal = None
    FormattedText = None
    DummyHistory = None
    create_output = None
    ANSI_SEQUENCES = None
    _IS_PREFIX_OF_LONGER_MATCH_CACHE = None
    KeyBindings = None
    Keys = None
    PromptSession = None
    Style = None
    PROMPT_TOOLKIT_AVAILABLE = False

try:
    from rich.console import Console, Group
    from rich.markdown import Markdown
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    console = Console()
    RICH_AVAILABLE = True
except ImportError:
    console = None
    Panel = None
    Table = None
    Text = None
    RICH_AVAILABLE = False


APP_NAME = "Parallax CLI"
STATE_DIR = Path(".project_cli")
STATE_FILE = STATE_DIR / "state.json"
_MODIFIED_KEY_REPORTING_LOCK = threading.RLock()
_MODIFIED_KEY_REPORTING_DEPTH = 0
_ZOTERO_COLLECTION_NAME_LOCK = threading.Lock()
_LAST_ZOTERO_COLLECTION_TIMESTAMP = 0


INTENTS = {
    "1": ("explore", "explore possibilities"),
    "2": ("specify", "specify requirements"),
    "3": ("modify", "modify an artifact"),
    "4": ("construct", "construct a new artifact"),
    "5": ("accomplish", "accomplish a broader task"),
}

INITIATIVES = {
    "1": ("human-led", "Human leads; AI responds to explicit requests"),
    "2": ("co-active", "Human and AI share initiative at decision points"),
    "3": ("ai-led", "AI proposes next steps for user review"),
}

AI_CONTRIBUTIONS = {
    "1": ("plan", "Generate an implementation or research plan"),
    "2": ("transform", "Transform grounded artifacts"),
    "3": ("critique", "Review or critique artifacts and decisions"),
    "4": ("plan/transform", "Plan first, then transform after approval"),
}

GROUNDING_SCOPES = {
    "1": ("none", "No artifact grounding"),
    "2": ("single_artifact", "One local artifact"),
    "3": ("artifact_set", "Multiple local artifacts"),
    "4": ("project", "Folder or project scope"),
}

CONTROL_POINTS = {
    "1": ("continuous", "User reviews each small step"),
    "2": ("checkpoint", "User reviews meaningful decision points"),
    "3": ("final_review", "User reviews only final output"),
}

GEPHI_INPUT_EXTENSIONS = {".gexf", ".graphml", ".gephi", ".csv", ".tsv"}


_LITERATURE_RUNTIME_LOCK = threading.RLock()
_LITERATURE_WATCHER_STARTED = False
ZOTERO_SYNC_WARNING_THRESHOLD = 6

REVIEW_LENSES = {
    "1": ("intent_level", "Review whether the direction matches intent"),
    "2": ("artifact_level", "Review artifact choices and changes"),
    "3": ("decision_level", "Review individual decisions"),
    "4": ("execution_level", "Review concrete commands or edits"),
}


DEFAULT_STATE: dict[str, Any] = {
    "intent": None,
    "initiative": "co-active",
    "ai_contribution": "plan",
    "grounding_scope": "none",
    "control_point": "checkpoint",
    "review_lens": "artifact_level",
    "artifacts": [],
    "decisions": [],
    "checkpoints": [],
    "branches": [],
    "drafts": [],
    "web_contexts": [],
    "web_tasks": [],
    "gephi_contexts": [],
    "pending_gephi_transition": None,
    "literature_review_contexts": [],
    "route_decisions": [],
    "decision_verifications": [],
    "settings": {},
    "active_branch": "main",
    "events": [],
}


@dataclass
class Command:
    name: str
    args: list[str]


def now() -> str:
    return datetime.now().replace(microsecond=0).isoformat()


def load_state() -> dict[str, Any]:
    if not STATE_FILE.exists():
        return json.loads(json.dumps(DEFAULT_STATE))
    with STATE_FILE.open("r", encoding="utf-8") as handle:
        loaded = json.load(handle)
    state = json.loads(json.dumps(DEFAULT_STATE))
    state.update(loaded)
    for obsolete_key in ("calendar_contexts", "note_contexts", "reminder_contexts"):
        state.pop(obsolete_key, None)
    return state


def save_state(state: dict[str, Any]) -> None:
    STATE_DIR.mkdir(exist_ok=True)
    with STATE_FILE.open("w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2)


def log_event(state: dict[str, Any], event_type: str, message: str) -> None:
    state["events"].append({"time": now(), "type": event_type, "message": message})


class TurnOutputTee:
    """Mirror CLI output to the terminal and a per-turn transcript buffer."""

    def __init__(self, terminal: Any, capture: io.StringIO) -> None:
        self.terminal = terminal
        self.capture = capture
        self.encoding = getattr(terminal, "encoding", "utf-8")

    def write(self, value: str) -> int:
        self.capture.write(value)
        return self.terminal.write(value)

    def flush(self) -> None:
        self.capture.flush()
        self.terminal.flush()

    def isatty(self) -> bool:
        return bool(getattr(self.terminal, "isatty", lambda: False)())

    def fileno(self) -> int:
        return self.terminal.fileno()


def active_case_session_logs() -> dict[str, Path]:
    """Return active case-session log directories and refresh their context."""
    targets: dict[str, Path] = {}
    review = read_review_state()
    if review and str(review.get("session_status") or "active") == "active":
        try:
            path = sync_literature_session_log(
                review,
                sessions_root=LIT_REVIEW_SESSIONS,
            )
            targets[f"literature_review:{review.get('review_id')}"] = path
        except (OSError, ValueError):
            pass
    gephi = read_active_gephi_session()
    if gephi:
        try:
            path = sync_gephi_session_log(gephi)
            targets[f"gephi:{gephi.get('session_id')}"] = path
        except (OSError, ValueError):
            pass
    return targets


def record_case_chat_turn(
    *,
    user_text: str,
    assistant_text: str,
    started_at: str,
    before: dict[str, Path],
    after: dict[str, Path],
    allow_finalized: bool = False,
    case_hint: str = "",
) -> None:
    """Attach one CLI turn to the session it operated on or created."""
    new_sessions = set(after) - set(before)
    selected = (
        {key: after[key] for key in new_sessions}
        if new_sessions
        else after or before
    )
    if case_hint:
        matching = {
            key: path
            for key, path in selected.items()
            if key.startswith(case_hint + ":")
        }
        if matching:
            selected = matching
    for session_dir in selected.values():
        append_chat_turn(
            session_dir,
            user_text=user_text,
            assistant_text=assistant_text,
            started_at=started_at,
            ended_at=now(),
            allow_finalized=allow_finalized,
        )


def idle_assistant_output(value: str) -> str:
    """Remove redraw-only CLI prompts from lifecycle output before logging it."""
    cleaned = clean_terminal_text(value)
    cleaned = re.sub(r"(?:^|\n|\r)\s*collab>\s*", "\n", cleaned)
    return cleaned.strip()


def case_hint_for_cli_text(state: dict[str, Any], value: str) -> str:
    """Resolve log ownership without sharing content across case studies."""
    text = " ".join(str(value or "").split())
    lower = text.lower()
    if lower.startswith("/literature"):
        return "literature_review"
    if lower.startswith(("/gephi", "/observe-gephi")):
        return "gephi"
    for decision in reversed(state.get("route_decisions", []) or []):
        frame = decision.get("task_frame") or {}
        if " ".join(str(frame.get("request") or "").split()) != text:
            continue
        domain = str(frame.get("domain") or "")
        if domain in {"literature_review", "gephi"}:
            return domain
        break
    literature_markers = {
        "literature",
        "paper",
        "papers",
        "zotero",
        "citation",
        "annotation",
        "browser queue",
        "search episode",
        "reading episode",
    }
    gephi_markers = {
        "gephi",
        "graph",
        "node",
        "edge",
        "network",
        "forceatlas",
    }
    literature_match = any(marker in lower for marker in literature_markers)
    gephi_match = any(marker in lower for marker in gephi_markers)
    if literature_match and not gephi_match:
        return "literature_review"
    if gephi_match and not literature_match:
        return "gephi"
    return ""


def ui_print(message: Any = "") -> None:
    if RICH_AVAILABLE:
        console.print(message)
    else:
        print(message)


def ui_success(message: str) -> None:
    if RICH_AVAILABLE:
        console.print(f"[green]{message}[/green]")
    else:
        print(message)


def ui_warning(message: str) -> None:
    if RICH_AVAILABLE:
        console.print(f"[yellow]{message}[/yellow]")
    else:
        print(message)


def ui_error(message: str) -> None:
    if RICH_AVAILABLE:
        console.print(f"[red]{message}[/red]")
    else:
        print(message)


@contextlib.contextmanager
def ui_working(message: str):
    """Render one user-facing progress indicator without exposing internal IDs."""
    if RICH_AVAILABLE and interactive_available():
        with console.status(message, spinner="dots") as status:
            yield status
        return
    print(message)
    yield None


def interactive_available() -> bool:
    return sys.stdin.isatty()


def windows_console_polling_available() -> bool:
    """Return whether Windows console input can be polled without a reader thread."""
    return (
        platform_key() == "windows"
        and _WINDOWS_CONSOLE is not None
        and interactive_available()
    )


def cancellation_choice_value(
    choices: list[tuple[str, str]],
) -> str | None:
    """Return the safest explicit non-action choice for an interrupted menu."""
    preferred_values = {
        "cancel",
        "__cancel__",
        "skip",
        "stop",
        "unchanged",
        "no",
        "",
    }
    for label, value in choices:
        if str(value).casefold() in preferred_values:
            return value
        normalized = str(label).casefold()
        if any(
            phrase in normalized
            for phrase in (
                "cancel",
                "skip for now",
                "do not open",
                "stop ",
                "leave status unchanged",
            )
        ):
            return value
    return None


def terminal_display_columns(value: Any) -> int:
    """Return the number of terminal columns used by plain menu text."""
    columns = 0
    for character in str(value or ""):
        if unicodedata.combining(character):
            continue
        columns += (
            2 if unicodedata.east_asian_width(character) in {"W", "F"} else 1
        )
    return columns


def fit_terminal_columns(value: Any, maximum: int) -> str:
    """Truncate plain text without allowing it to wrap past maximum columns."""
    maximum = max(1, int(maximum))
    text = " ".join(str(value or "").split())
    if terminal_display_columns(text) <= maximum:
        return text
    ellipsis = "..."
    if maximum <= len(ellipsis):
        return ellipsis[:maximum]
    content_limit = max(1, maximum - len(ellipsis))
    rendered: list[str] = []
    used = 0
    for character in text:
        width = 0 if unicodedata.combining(character) else (
            2 if unicodedata.east_asian_width(character) in {"W", "F"} else 1
        )
        if used + width > content_limit:
            break
        rendered.append(character)
        used += width
    return "".join(rendered).rstrip() + ellipsis


def pad_terminal_columns(value: Any, width: int) -> str:
    text = fit_terminal_columns(value, width)
    return text + (" " * max(0, width - terminal_display_columns(text)))


def arrow_menu_display_width() -> int:
    """Leave one terminal column unused to avoid automatic line wrapping."""
    columns = shutil.get_terminal_size(fallback=(96, 24)).columns
    return min(96, max(1, columns - 1))


def choose_action_with_arrows(message: str, choices: list[tuple[str, str]], default: str | None = None) -> str | None:
    if not interactive_available() or not choices:
        return None
    try:
        import termios
        import tty
    except ImportError:
        return None
    default_index = 0
    if default is not None:
        for index, (_, value) in enumerate(choices):
            if value == default:
                default_index = index
                break
    selected = default_index
    fd = sys.stdin.fileno()
    try:
        old_settings = termios.tcgetattr(fd)
    except termios.error:
        return None

    display_width = arrow_menu_display_width()

    def status_code_for_label(label: str) -> str:
        if label.startswith("CITE::"):
            return "92"
        if label.startswith("MAYBE::"):
            return "93"
        if label.startswith("REJECT::"):
            return "2"
        if label.startswith("READ::"):
            return "96;2"
        return ""

    def display_choice_label(label: str) -> str:
        return (
            label.removeprefix("CITE::")
            .removeprefix("MAYBE::")
            .removeprefix("REJECT::")
            .removeprefix("READ::")
            .removeprefix("UNREAD::")
        )

    def draw(final: bool = False) -> None:
        for index, (label, _) in enumerate(choices):
            prefix = f"{index + 1:>2}"
            fixed_prefix = f"    {prefix}  "
            clean_label = fit_terminal_columns(
                display_choice_label(label),
                max(1, display_width - terminal_display_columns(fixed_prefix)),
            )
            if index == selected:
                marker = "✓" if final else ">"
                text = f"  {marker} {prefix}  {clean_label}"
                style = "32;1" if final else "30;46"
                print(
                    f"\x1b[2K\r\033[{style}m"
                    f"{pad_terminal_columns(text, display_width)}\033[0m"
                )
            else:
                status_code = status_code_for_label(label)
                text = fit_terminal_columns(
                    f"    {prefix}  {clean_label}", display_width
                )
                if status_code:
                    print(f"\x1b[2K\r\033[{status_code}m{text}\033[0m")
                else:
                    print(f"\x1b[2K\r{text}")

    try:
        tty.setcbreak(fd)
        print()
        print(f"\033[36;1m{message}\033[0m")
        print("\033[2mUse ↑/↓ to move, Enter to select. j/k also work.\033[0m")
        print("\x1b[?25l", end="")
        draw()
        while True:
            char = sys.stdin.read(1)
            if char in {"\r", "\n"}:
                label, value = choices[selected]
                print(f"\x1b[{len(choices)}A", end="")
                draw(final=True)
                print("\x1b[?25h", end="")
                return value
            if char == "\x03":
                print("\x1b[?25h", end="")
                return cancellation_choice_value(choices)
            if char == "\x1b":
                sequence = sys.stdin.read(2)
                if sequence in {"[A", "OA"}:
                    selected = (selected - 1) % len(choices)
                elif sequence in {"[B", "OB"}:
                    selected = (selected + 1) % len(choices)
                else:
                    continue
            elif char.lower() in {"j", "s"}:
                selected = (selected + 1) % len(choices)
            elif char.lower() in {"k", "w"}:
                selected = (selected - 1) % len(choices)
            else:
                continue
            print(f"\x1b[{len(choices)}A", end="")
            draw()
    except KeyboardInterrupt:
        return cancellation_choice_value(choices)
    except (EOFError, OSError):
        return default
    finally:
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        except termios.error:
            pass
        print("\x1b[?25h", end="")


def choose_action(message: str, choices: list[tuple[str, str]], default: str | None = None) -> str | None:
    if not choices or not interactive_available():
        return default
    if QUESTIONARY_AVAILABLE and interactive_available():
        try:
            labels = [label for label, _ in choices]
            selected = questionary.select(message, choices=labels).ask()
            if selected is None:
                return cancellation_choice_value(choices)
            for label, value in choices:
                if label == selected:
                    return value
            return default
        except KeyboardInterrupt:
            return cancellation_choice_value(choices)
        except EOFError:
            return default
        except Exception as error:
            print(f"Interactive menu unavailable ({error}); using numbered input.")
    arrow_choice = choose_action_with_arrows(message, choices, default)
    if arrow_choice is not None:
        return arrow_choice
    print(message)
    for index, (label, _) in enumerate(choices, start=1):
        print(f"{index}. {label}")
    prompt = "Choose"
    if default is not None:
        prompt += f" [{default}]"
    prompt += ": "
    try:
        answer = input(prompt).strip().lower()
    except KeyboardInterrupt:
        return cancellation_choice_value(choices)
    except EOFError:
        return default
    if not answer:
        return default
    if answer.isdigit():
        index = int(answer) - 1
        if 0 <= index < len(choices):
            return choices[index][1]
    for label, value in choices:
        accepted = {value.lower(), label.lower()}
        accepted.update(part.lower() for part in label.replace("/", " ").split())
        if answer in accepted:
            return value
    return answer


def choose_many_with_arrows(
    message: str,
    choices: list[tuple[str, str]],
    default_values: list[str] | None = None,
) -> list[str]:
    if not interactive_available() or not choices:
        return default_values or []
    if platform_key() == "windows":
        return choose_many_with_numbered_input(
            message,
            choices,
            default_values=default_values,
        )
    try:
        import termios
        import tty
    except ImportError:
        return choose_many_with_numbered_input(
            message,
            choices,
            default_values=default_values,
        )
    selected_index = 0
    selected_values = set(default_values or [])
    fd = sys.stdin.fileno()
    try:
        old_settings = termios.tcgetattr(fd)
    except termios.error:
        return choose_many_with_numbered_input(
            message,
            choices,
            default_values=default_values,
        )
    display_width = arrow_menu_display_width()

    def status_code_for_label(label: str) -> str:
        if label.startswith("CITE::"):
            return "92"
        if label.startswith("MAYBE::"):
            return "93"
        if label.startswith("REJECT::"):
            return "2"
        if label.startswith("READ::"):
            return "96;2"
        return ""

    def display_choice_label(label: str) -> str:
        return (
            label.removeprefix("CITE::")
            .removeprefix("MAYBE::")
            .removeprefix("REJECT::")
            .removeprefix("READ::")
            .removeprefix("UNREAD::")
        )

    def draw(final: bool = False) -> None:
        for index, (label, value) in enumerate(choices):
            cursor = ">" if index == selected_index and not final else " "
            checked = "✓" if value in selected_values else " "
            prefix = f"{index + 1:>2}"
            fixed_prefix = f"  {cursor} [{checked}] {prefix}  "
            clean_label = fit_terminal_columns(
                display_choice_label(label),
                max(1, display_width - terminal_display_columns(fixed_prefix)),
            )
            text = fit_terminal_columns(
                f"{fixed_prefix}{clean_label}", display_width
            )
            if index == selected_index and not final:
                print(
                    f"\x1b[2K\r\033[30;46m"
                    f"{pad_terminal_columns(text, display_width)}\033[0m"
                )
            elif value in selected_values:
                print(f"\x1b[2K\r\033[32;1m{text}\033[0m")
            elif status_code_for_label(label):
                print(
                    f"\x1b[2K\r\033[{status_code_for_label(label)}m{text}\033[0m"
                )
            else:
                print(f"\x1b[2K\r{text}")

    try:
        tty.setcbreak(fd)
        print()
        print(f"\033[36;1m{message}\033[0m")
        print("\033[2mUse ↑/↓ to move, Space to select, a to select/clear all, Enter to confirm selected. Enter with nothing selected cancels. j/k also work.\033[0m")
        print("\x1b[?25l", end="")
        draw()
        while True:
            char = sys.stdin.read(1)
            if char in {"\r", "\n"}:
                print(f"\x1b[{len(choices)}A", end="")
                draw(final=True)
                print("\x1b[?25h", end="")
                return [value for _, value in choices if value in selected_values]
            if char == " ":
                value = choices[selected_index][1]
                if value in selected_values:
                    selected_values.remove(value)
                else:
                    selected_values.add(value)
            elif char.lower() == "a":
                all_values = {value for _, value in choices}
                selected_values = (
                    set() if all_values.issubset(selected_values) else all_values
                )
            elif char == "\x03":
                return default_values or []
            elif char == "\x1b":
                sequence = sys.stdin.read(2)
                if sequence in {"[A", "OA"}:
                    selected_index = (selected_index - 1) % len(choices)
                elif sequence in {"[B", "OB"}:
                    selected_index = (selected_index + 1) % len(choices)
                else:
                    continue
            elif char.lower() in {"j", "s"}:
                selected_index = (selected_index + 1) % len(choices)
            elif char.lower() in {"k", "w"}:
                selected_index = (selected_index - 1) % len(choices)
            else:
                continue
            print(f"\x1b[{len(choices)}A", end="")
            draw()
    except (EOFError, KeyboardInterrupt, OSError):
        return default_values or []
    finally:
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        except termios.error:
            pass
        print("\x1b[?25h", end="")


def choose_many_with_numbered_input(
    message: str,
    choices: list[tuple[str, str]],
    default_values: list[str] | None = None,
) -> list[str]:
    defaults = list(default_values or [])
    print(message)
    for index, (label, value) in enumerate(choices, start=1):
        checked = "x" if value in defaults else " "
        clean_label = (
            label.removeprefix("CITE::")
            .removeprefix("MAYBE::")
            .removeprefix("REJECT::")
            .removeprefix("READ::")
            .removeprefix("UNREAD::")
        )
        print(f"  [{checked}] {index}  {clean_label}")
    try:
        answer = input(
            "Select numbers separated by commas "
            "(Enter keeps the current selection; type cancel to select none): "
        ).strip()
    except (EOFError, KeyboardInterrupt):
        return defaults
    if not answer:
        return defaults
    if answer.casefold() in {"cancel", "none", "n"}:
        return []
    selected: list[str] = []
    for token in re.split(r"[\s,]+", answer):
        if not token.isdigit():
            continue
        index = int(token) - 1
        if 0 <= index < len(choices):
            value = choices[index][1]
            if value not in selected:
                selected.append(value)
    return selected or defaults


def confirm_action(message: str, default: bool = False) -> bool:
    if not interactive_available():
        return default
    if QUESTIONARY_AVAILABLE and interactive_available():
        try:
            result = questionary.confirm(message, default=default).ask()
            return bool(result)
        except (EOFError, KeyboardInterrupt):
            return default
        except Exception as error:
            print(f"Interactive confirmation unavailable ({error}); using text input.")
    suffix = "[Y/n]" if default else "[y/N]"
    try:
        answer = input(f"{message} {suffix}: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return default
    if not answer:
        return default
    return answer in {"y", "yes"}


def input_box_available() -> bool:
    """Return whether the framed prompt can safely own the current terminal."""
    return bool(
        PROMPT_TOOLKIT_AVAILABLE
        and interactive_available()
        and getattr(sys.stdin, "isatty", lambda: False)()
        and getattr(sys.stdout, "isatty", lambda: False)()
    )


def _install_shift_enter_sequences() -> None:
    """Map modified Enter sequences emitted by modern VT terminals."""
    if not PROMPT_TOOLKIT_AVAILABLE:
        return
    shifted_enter = (Keys.Escape, Keys.ControlM)
    # Kitty/CSI-u, xterm modifyOtherKeys, and common VT variants.
    for sequence in (
        "\x1b[13;2u",
        "\x1b[27;2;13~",
        "\x1b[13;2~",
        "\x1b[27;2;13u",
    ):
        ANSI_SEQUENCES[sequence] = shifted_enter
    # The VT parser memoizes whether prefixes can start a known sequence.
    # Clear that cache after extending ANSI_SEQUENCES so an already-running
    # CLI does not split a newly registered modified Enter sequence.
    _IS_PREFIX_OF_LONGER_MATCH_CACHE.clear()


def _begin_modified_key_reporting(terminal: Any) -> None:
    global _MODIFIED_KEY_REPORTING_DEPTH
    with _MODIFIED_KEY_REPORTING_LOCK:
        if _MODIFIED_KEY_REPORTING_DEPTH == 0:
            # Kitty keyboard protocol: disambiguate modified keys.
            terminal.write("\x1b[>1u")
            # xterm modifyOtherKeys level 2.
            terminal.write("\x1b[>4;2m")
            terminal.flush()
        _MODIFIED_KEY_REPORTING_DEPTH += 1


def _end_modified_key_reporting(terminal: Any) -> None:
    global _MODIFIED_KEY_REPORTING_DEPTH
    with _MODIFIED_KEY_REPORTING_LOCK:
        _MODIFIED_KEY_REPORTING_DEPTH = max(
            0,
            _MODIFIED_KEY_REPORTING_DEPTH - 1,
        )
        if _MODIFIED_KEY_REPORTING_DEPTH == 0:
            terminal.write("\x1b[>4m")
            terminal.write("\x1b[<u")
            terminal.flush()


def _input_box_key_bindings() -> Any:
    bindings = KeyBindings()

    def submit(event: Any) -> None:
        event.current_buffer.validate_and_handle()

    def insert_newline(event: Any) -> None:
        event.current_buffer.insert_text("\n")

    bindings.add(Keys.ControlM)(submit)
    # Integrated terminals commonly encode Shift+Enter as LF (Control-J),
    # while regular Enter remains CR (Control-M).
    bindings.add(Keys.ControlJ)(insert_newline)
    bindings.add(Keys.Escape, Keys.ControlM)(insert_newline)
    bindings.add(Keys.Escape, Keys.ControlJ)(insert_newline)
    return bindings


def _windows_shift_enter_input() -> Any | None:
    """Preserve Shift+Enter on the native Windows console input API."""
    if platform_key() != "windows" or not PROMPT_TOOLKIT_AVAILABLE:
        return None
    try:
        from prompt_toolkit.input.win32 import Win32Input
        from prompt_toolkit.key_binding.key_processor import KeyPress
    except (ImportError, AttributeError):
        return None

    class CollaborationWin32Input(Win32Input):
        def _event_to_key_presses(self, event: Any) -> list[Any]:
            if (
                int(getattr(event, "VirtualKeyCode", 0)) == 13
                and int(getattr(event, "ControlKeyState", 0)) & self.SHIFT_PRESSED
            ):
                return [
                    KeyPress(Keys.Escape, ""),
                    KeyPress(Keys.ControlM, "\r"),
                ]
            return super()._event_to_key_presses(event)

    try:
        return CollaborationWin32Input()
    except (OSError, RuntimeError):
        return None


def _input_box_label(state: dict[str, Any] | None, message: str | None) -> str:
    if message:
        return compact_text(message.strip().rstrip(":"), 72)
    active_gephi = read_active_gephi_session()
    if active_gephi:
        return f"gephi:{gephi_target_label(active_gephi.get('target'))}"
    return "collab"


def _input_box_message(
    state: dict[str, Any] | None,
    message: str | None,
) -> Any:
    return FormattedText(
        [
            ("class:input-label", f" {_input_box_label(state, message)} "),
            ("class:input-marker", "> "),
        ]
    )


def _prompt_session_supports(option: str) -> bool:
    """Check optional PromptSession APIs before using them across 3.x versions."""
    try:
        return option in inspect.signature(PromptSession.__init__).parameters
    except (TypeError, ValueError):
        return False


def _run_input_box(
    *,
    state: dict[str, Any] | None = None,
    message: str | None = None,
    default: str = "",
    lifecycle: bool = False,
    input_stream: Any | None = None,
    output_stream: Any | None = None,
) -> str:
    """Render one history-free multiline composer and return submitted text."""
    _install_shift_enter_sequences()
    using_default_output = output_stream is None
    terminal_stdout = getattr(sys.stdout, "terminal", sys.stdout)
    if output_stream is None:
        output_stream = create_output(stdout=terminal_stdout)
    owned_input = None
    if input_stream is None:
        owned_input = _windows_shift_enter_input()
        input_stream = owned_input
    session_options: dict[str, Any] = {
        "multiline": True,
        "wrap_lines": True,
        "history": DummyHistory(),
        "key_bindings": _input_box_key_bindings(),
        "style": Style.from_dict(
            {
                "frame.border": "#6b7280",
                "input-label": "bold #22d3ee",
                "input-marker": "bold #9ca3af",
                "bottom-toolbar": "#9ca3af",
            }
        ),
        "bottom_toolbar": [
            (
                "class:bottom-toolbar",
                " Enter submit  ·  Shift+Enter new line ",
            )
        ],
        "erase_when_done": False,
        "input": input_stream,
        "output": output_stream,
    }
    if _prompt_session_supports("show_frame"):
        session_options["show_frame"] = True
    session = PromptSession(**session_options)

    def pre_run() -> None:
        if not lifecycle or state is None:
            return
        app = get_app()

        async def watch_lifecycle() -> None:
            while not app.is_done:
                await asyncio.sleep(0.25)
                if not await asyncio.to_thread(
                    prepare_cli_lifecycle_updates,
                    state,
                ):
                    continue
                await run_in_terminal(
                    lambda: process_cli_lifecycle_updates(state),
                    in_executor=True,
                )
                app.invalidate()

        app.create_background_task(watch_lifecycle())

    modifier_reporting = bool(
        input_stream is None
        and using_default_output
        and platform_key() != "windows"
    )
    if modifier_reporting:
        # Ask xterm-compatible terminals to report modified Enter distinctly.
        _begin_modified_key_reporting(terminal_stdout)
    try:
        result = session.prompt(
            lambda: _input_box_message(state, message),
            default=default,
            pre_run=pre_run,
        )
        return str(result).strip()
    finally:
        if modifier_reporting:
            _end_modified_key_reporting(terminal_stdout)
        if owned_input is not None:
            owned_input.close()


def prompt_text(message: str, default: str = "") -> str:
    if not interactive_available():
        return default
    if input_box_available():
        try:
            return _run_input_box(message=message, default=default) or default
        except (EOFError, KeyboardInterrupt):
            return default
        except Exception as error:
            print(f"Interactive input box unavailable ({error}); using text input.")
    if QUESTIONARY_AVAILABLE and interactive_available():
        try:
            result = questionary.text(message, default=default).ask()
            return (result or "").strip()
        except (EOFError, KeyboardInterrupt):
            return default
        except Exception as error:
            print(f"Interactive prompt unavailable ({error}); using text input.")
    suffix = f" [{default}]" if default else ""
    try:
        answer = input(f"{message}{suffix}: ").strip()
    except (EOFError, KeyboardInterrupt):
        return default
    return answer or default


def rich_or_print(rendered: str) -> None:
    print(rendered)


def color_text(value: str, code: str) -> str:
    if not interactive_available():
        return value
    return f"\033[{code}m{value}\033[0m"


def gephi_target_label(target: str | Path | None) -> str:
    if not target:
        return "Gephi"
    metadata = gephi_case_metadata_for_path(str(target))
    label = str(metadata.get("dataset_label") or "").strip()
    if label:
        return gephi_display_text(label)
    stem = Path(str(target)).expanduser().stem
    return compact_text(stem.replace("_", " ").replace("-", " "), 28) or "Gephi"


def cli_prompt(state: dict[str, Any] | None = None) -> str:
    """Show when natural dialogue is grounded in a live external workspace."""
    active_gephi = read_active_gephi_session()
    if active_gephi:
        label = gephi_target_label(active_gephi.get("target"))
        return "\n" + color_text(f"gephi:{label}> ", "35;1")
    return "\n" + color_text("collab> ", "96;1")


def section_title(title: str, code: str = "36;1") -> str:
    return color_text(title, code)


def print_key_values(title: str, rows: list[tuple[str, str]], code: str = "36;1") -> None:
    print(section_title(title, code))
    if not rows:
        print("  none")
        return
    width = min(18, max(len(label) for label, _ in rows))
    for label, value in rows:
        print(f"  {color_text(label.ljust(width), '2') }  {value}")


def render_compact_panel(
    title: str,
    rows: list[tuple[str, str]],
    *,
    border_style: str = "cyan",
) -> None:
    if not RICH_AVAILABLE:
        print_key_values(title, rows)
        return
    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold cyan", no_wrap=True)
    table.add_column(overflow="fold")
    for label, value in rows:
        table.add_row(label, value)
    console.print(Panel(table, title=title, border_style=border_style))


def print_compact_table(
    title: str,
    headers: list[str],
    rows: list[list[str]],
    code: str = "36;1",
    *,
    wrap_last_column: bool = False,
) -> None:
    print(section_title(title, code))
    if not rows:
        print("  none")
        return
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = min(max(widths[index], len(cell)), 44)
    if wrap_last_column and len(widths) > 1:
        terminal_width = shutil.get_terminal_size(fallback=(120, 24)).columns
        fixed_width = sum(widths[:-1]) + 2 * (len(widths) - 1) + 2
        widths[-1] = max(len(headers[-1]), max(24, terminal_width - fixed_width))
    header_line = "  " + "  ".join(color_text(headers[index].ljust(widths[index]), "1") for index in range(len(headers)))
    print(header_line)
    print("  " + "  ".join(color_text("-" * widths[index], "2") for index in range(len(headers))))
    for row in rows:
        if wrap_last_column and len(row) > 1:
            wrapped = textwrap.wrap(
                str(row[-1]),
                width=widths[-1],
                break_long_words=True,
                break_on_hyphens=False,
            ) or [""]
            for line_index, line in enumerate(wrapped):
                leading_cells = [
                    compact_text(cell, widths[index]).ljust(widths[index])
                    if line_index == 0
                    else " " * widths[index]
                    for index, cell in enumerate(row[:-1])
                ]
                print("  " + "  ".join([*leading_cells, line]))
            continue
        cells = []
        for index, cell in enumerate(row):
            cells.append(compact_text(cell, widths[index]).ljust(widths[index]))
        print("  " + "  ".join(cells))


def print_related_work_structure(
    plan: dict[str, Any],
    papers_by_id: dict[str, dict[str, Any]],
) -> None:
    """Render an organization proposal without truncating scholarly content."""
    print(section_title("Proposed Related Work Structure", "36;1"))
    terminal_width = max(72, shutil.get_terminal_size(fallback=(120, 24)).columns)

    def wrapped_lines(value: Any, *, prefix_width: int) -> list[str]:
        text = " ".join(str(value or "").split()).strip() or "none"
        return textwrap.wrap(
            text,
            width=max(28, terminal_width - prefix_width),
            break_long_words=False,
            break_on_hyphens=False,
        ) or [""]

    def print_field(label: str, value: Any, *, indent: int = 5) -> None:
        prefix = " " * indent + f"{label}: "
        lines = wrapped_lines(value, prefix_width=len(prefix))
        print(prefix + lines[0])
        continuation = " " * len(prefix)
        for line in lines[1:]:
            print(continuation + line)

    sections = [
        section
        for section in plan.get("sections", []) or []
        if isinstance(section, dict)
    ]
    if not sections:
        print("  none")
    for index, section in enumerate(sections, start=1):
        title = " ".join(str(section.get("title") or "Untitled section").split())
        print(f"  {color_text(str(index) + '.', '1')} {color_text(title, '1')}")
        print_field("Focus", section.get("focus"))
        paper_ids = [
            str(value)
            for value in section.get("paper_ids", []) or []
            if str(value)
        ]
        print("     Papers:")
        if not paper_ids:
            print("       none")
        for paper_id in paper_ids:
            paper = papers_by_id.get(paper_id) or {}
            paper_title = " ".join(str(paper.get("title") or "").split()).strip()
            if not paper_title:
                print("       " + paper_id)
                continue
            prefix = "       " + paper_id + ("  " if paper_title else "")
            lines = wrapped_lines(paper_title, prefix_width=len(prefix))
            print(prefix + lines[0])
            continuation = " " * len(prefix)
            for line in lines[1:]:
                print(continuation + line)
        if index < len(sections):
            print()

    unassigned = [
        str(value)
        for value in plan.get("unassigned_paper_ids", []) or []
        if str(value)
    ]
    if unassigned:
        print()
        print("  " + color_text("Not assigned", "1"))
        for paper_id in unassigned:
            paper = papers_by_id.get(paper_id) or {}
            paper_title = " ".join(str(paper.get("title") or "").split()).strip()
            if not paper_title:
                print("     " + paper_id)
                continue
            prefix = "     " + paper_id + ("  " if paper_title else "")
            lines = wrapped_lines(paper_title, prefix_width=len(prefix))
            print(prefix + lines[0])
            continuation = " " * len(prefix)
            for line in lines[1:]:
                print(continuation + line)
    rationale = str(plan.get("rationale") or "").strip()
    if rationale:
        print()
        print_field("Proposed progression", rationale, indent=2)


def literature_step_label(step: str) -> str:
    return {
        "first_round_search": "First search",
        "search": "Search for papers",
        "review_search_results": "Review search results",
        "zotero_or_pdf": "Read and annotate",
        "close_reading": "Read and annotate",
        "corpus_assessment": "Assess local papers",
        "citation_decisions": "Choose papers to cite",
        "organize_corpus": "Organize related work",
        "citation_expansion": "Search evidence gaps",
        "synthesis": "Write synthesis",
    }.get(str(step or ""), str(step or "").replace("_", " ").strip().title())


def show_literature_plan(review: dict[str, Any]) -> None:
    venue_label = ", ".join(review.get("venues", [])) or "All venues"
    corpus_first = str(review.get("workflow_origin") or "") == "corpus_first"
    if not RICH_AVAILABLE:
        year_range = review.get("year_range", {})
        rows = [("Topic", str(review.get("topic", "")))]
        if not corpus_first:
            rows.append(("Venues", venue_label))
        rows.extend(
            [
                ("Years", f"{year_range.get('start')} - {year_range.get('end')}"),
                ("Step", literature_step_label(str(review.get("current_step", "")))),
            ]
        )
        print_key_values("Literature Review", rows)
        return
    year_range = review.get("year_range", {})
    meta = Table.grid(padding=(0, 2))
    meta.add_column(style="bold cyan", no_wrap=True)
    meta.add_column()
    meta.add_row("Topic", str(review.get("topic", "")))
    if not corpus_first:
        meta.add_row("Venues", venue_label)
    meta.add_row("Years", f"{year_range.get('start')} - {year_range.get('end')}")
    meta.add_row(
        "Step",
        literature_step_label(str(review.get("current_step", ""))),
    )
    console.print(Panel(meta, title="Literature Review", border_style="cyan"))


def show_literature_corpus_assessment(
    review: dict[str, Any],
    assessment: dict[str, Any],
) -> None:
    corpus = active_corpus_record(review)
    categories = assessment.get("categories") or []
    rows = [
        ("Folder", display_path(corpus.get("root"))),
        ("Papers", str(assessment.get("paper_count", 0))),
        (
            "Evidence",
            f"{len(assessment.get('annotated_paper_ids') or [])} annotated · "
            f"{len(assessment.get('cited_annotated_paper_ids') or [])} cited and annotated",
        ),
        ("Categories", ", ".join(categories) if categories else "not defined"),
        ("Readiness", str(assessment.get("status") or "unknown")),
        ("Current gap", str(assessment.get("reason") or "")),
        ("Next", literature_step_label(str(assessment.get("next_step") or ""))),
    ]
    render_compact_panel("Local Literature Corpus", rows, border_style="cyan")


def show_literature_context(review: dict[str, Any]) -> None:
    papers = current_review_papers(review)
    if not RICH_AVAILABLE:
        counts = status_counts(review)
        sessions = review.get("search_sessions", [])
        print_key_values(
            "Review State",
            [
                ("Topic", str(review.get("topic", ""))),
                ("Step", literature_step_label(str(review.get("current_step", "")))),
                ("Papers", str(len(papers))),
                ("Searches", str(len(sessions))),
                ("Judgment", f"cite {counts.get('cite', 0)} · maybe {counts.get('maybe', 0)} · reject {counts.get('reject', 0)} · unjudged {counts.get('unjudged', 0)}"),
                ("Reading", f"read {counts.get('read', 0)} · unread {counts.get('unread', 0)}"),
            ],
        )
        print_compact_table(
            "Recent Searches",
            ["#", "Query", "Events", "Last signal"],
            [
                [
                    str(session.get("id", "")),
                    str(session.get("query", "")),
                    str(session.get("event_count", 0)),
                    str((session.get("summary_lines") or [""])[0]),
                ]
                for session in sessions[-4:]
            ],
            "35;1",
        )
        return
    counts = status_counts(review)
    sessions = review.get("search_sessions", [])
    overview = Table.grid(padding=(0, 2))
    overview.add_column(style="bold cyan", no_wrap=True)
    overview.add_column()
    overview.add_row("Topic", str(review.get("topic", "")))
    overview.add_row(
        "Step",
        literature_step_label(str(review.get("current_step", ""))),
    )
    overview.add_row("Papers", str(len(papers)))
    overview.add_row("Search sessions", str(len(sessions)))
    overview.add_row("Judgment", f"cite {counts.get('cite', 0)} · maybe {counts.get('maybe', 0)} · reject {counts.get('reject', 0)} · unjudged {counts.get('unjudged', 0)}")
    overview.add_row("Reading", f"read {counts.get('read', 0)} · unread {counts.get('unread', 0)}")
    console.print(Panel(overview, title="Review State", border_style="cyan"))

    if sessions:
        table = Table(show_header=True, header_style="bold magenta", box=None, pad_edge=False)
        table.add_column("#", justify="right", width=3)
        table.add_column("Query", overflow="fold")
        table.add_column("Events", justify="right", width=7)
        table.add_column("Last signal", overflow="fold")
        for session in sessions[-4:]:
            summaries = session.get("summary_lines") or []
            table.add_row(
                str(session.get("id", "")),
                str(session.get("query", "")),
                str(session.get("event_count", 0)),
                compact_text(summaries[0] if summaries else "", 90),
            )
        console.print(table)


def show_next_step(review: dict[str, Any]) -> dict[str, Any]:
    if not RICH_AVAILABLE:
        recommendation = recommend_next_step(review)
        rows = [
            ("Next", literature_step_label(str(recommendation.get("step", "")))),
            ("Reason", str(recommendation.get("reason", ""))),
        ]
        if recommendation.get("step") == "search":
            query_index = int(recommendation.get("query_index") or 0)
            analysis = review_task_analysis(review, query_index)
            rows.append(("Open", compact_text(analysis["suggested_url"], 120)))
        elif recommendation.get("step") == "zotero_or_pdf":
            rows.append(("Options", "Reading queue · Zotero workspace · local PDF reader"))
        elif recommendation.get("step") == "citation_decisions":
            rows.append(("Action", "Choose annotated papers for the synthesis citation range"))
        elif recommendation.get("step") == "organize_corpus":
            rows.append(("Action", "Define thematic sections for the related-work narrative"))
        elif recommendation.get("step") == "citation_expansion":
            rows.append(("Options", "ResearchRabbit · Connected Papers · Semantic Scholar seed expansion"))
            for query in recommendation.get("adaptive_queries", [])[:3]:
                rows.append(("Adaptive query", query))
        else:
            rows.append(("Command", "/literature-synthesis <request>"))
        print_key_values("Recommended Next Step", rows, "33;1")
        return recommendation
    recommendation = recommend_next_step(review)
    step = str(recommendation.get("step", ""))
    reason = str(recommendation.get("reason", ""))
    body = Table.grid(padding=(0, 2))
    body.add_column(style="bold cyan", no_wrap=True)
    body.add_column()
    body.add_row("Next", literature_step_label(step))
    body.add_row("Reason", reason)
    if step == "search":
        query_index = int(recommendation.get("query_index") or 0)
        analysis = review_task_analysis(review, query_index)
        body.add_row("Open", compact_text(analysis["suggested_url"], 120))
    elif step == "zotero_or_pdf":
        body.add_row("Options", "Reading queue · Zotero workspace · local PDF reader")
    elif step == "citation_decisions":
        body.add_row("Action", "Choose annotated papers for the synthesis citation range")
    elif step == "organize_corpus":
        body.add_row("Action", "Define thematic sections for the related-work narrative")
    elif step == "citation_expansion":
        body.add_row("Options", "ResearchRabbit · Connected Papers · Semantic Scholar seed expansion")
        for query in recommendation.get("adaptive_queries", [])[:3]:
            body.add_row("Adaptive query", query)
    else:
        body.add_row("Command", "/literature-synthesis <request>")
    console.print(Panel(body, title="Recommended Next Step", border_style="yellow"))
    return recommendation


def show_observed_search_proposal(
    source: str,
    url: str,
    query: str = "",
    purpose: str = "literature search with interaction read-back",
) -> None:
    rows = [
        ("Source", source.replace("_", " ")),
        ("Query", query),
        ("Purpose", purpose),
    ]
    rows = [(label, value) for label, value in rows if value]
    if not RICH_AVAILABLE:
        print_key_values("Suggested App: Observed Web Search", rows, "33;1")
        return
    body = Table.grid(padding=(0, 2))
    body.add_column(style="bold cyan", no_wrap=True)
    body.add_column()
    for label, value in rows:
        body.add_row(label, value)
    console.print(Panel(body, title="Suggested App: Observed Web Search", border_style="yellow"))


def show_web_context(summary: dict[str, Any]) -> None:
    if not RICH_AVAILABLE:
        outcome = summary.get("outcome") or {}
        print_key_values(
            "Observed Web Context",
            [
                ("Outcome", f"{outcome.get('status', 'unknown')} · {outcome.get('confidence', 'unknown')} confidence"),
                ("Events", str(summary.get("event_count", 0))),
                ("Last URL", compact_text(str(summary.get("last_url") or ""), 120)),
                ("Evidence", compact_text("; ".join(outcome.get("evidence") or []), 120)),
            ],
        )
        constraints = summary.get("constraints") or []
        if constraints:
            print_compact_table(
                "Recovered Context",
                ["#", "Signal"],
                [[str(index), str(item)] for index, item in enumerate(constraints[:8], start=1)],
                "35;1",
            )
        candidates = summary.get("candidate_selections") or []
        if candidates:
            print_compact_table(
                "Clicked Result Signals",
                ["#", "Signal"],
                [[str(index), str(item)] for index, item in enumerate(candidates[:8], start=1)],
                "32;1",
            )
        timeline = summary.get("semantic_timeline") or []
        if timeline:
            print_compact_table(
                "Recent Timeline",
                ["#", "Interaction"],
                [
                    [str(index), str(item.get("summary", item.get("kind", "")))]
                    for index, item in enumerate(timeline[-8:], start=1)
                ],
                "34;1",
            )
        ignored = summary.get("ignored_events") or []
        if ignored:
            reasons: dict[str, int] = {}
            for item in ignored:
                reason = str(item.get("reason") or "noise")
                reasons[reason] = reasons.get(reason, 0) + 1
            print_key_values(
                f"Ignored Noise ({len(ignored)})",
                sorted((reason, str(count)) for reason, count in reasons.items()),
                "2",
            )
        recent = summary.get("summary_lines", [])[-5:]
        if recent:
            print_compact_table("Recent Trace", ["#", "Line"], [[str(index), line] for index, line in enumerate(recent, start=1)], "2")
        return
    outcome = summary.get("outcome") or {}
    title = f"Observed Web Context · {outcome.get('status', 'unknown')}"
    overview = Table.grid(padding=(0, 2))
    overview.add_column(style="bold cyan", no_wrap=True)
    overview.add_column()
    overview.add_row("Events", str(summary.get("event_count", 0)))
    overview.add_row("Confidence", str(outcome.get("confidence", "unknown")))
    if summary.get("last_url"):
        overview.add_row("Last URL", compact_text(str(summary.get("last_url")), 120))
    evidence = outcome.get("evidence") or []
    if evidence:
        overview.add_row("Evidence", compact_text("; ".join(evidence), 120))
    console.print(Panel(overview, title=title, border_style="cyan"))

    constraints = summary.get("constraints") or []
    if constraints:
        table = Table(show_header=True, header_style="bold magenta", box=None, pad_edge=False)
        table.add_column("#", justify="right", width=3)
        table.add_column("Recovered task/context", overflow="fold")
        for index, constraint in enumerate(constraints[:8], start=1):
            table.add_row(str(index), str(constraint))
        console.print(table)

    candidates = summary.get("candidate_selections") or []
    if candidates:
        table = Table(show_header=True, header_style="bold green", box=None, pad_edge=False)
        table.add_column("#", justify="right", width=3)
        table.add_column("Clicked/read-back signal", overflow="fold")
        for index, candidate in enumerate(candidates[:8], start=1):
            table.add_row(str(index), compact_text(str(candidate), 130))
        console.print(table)

    timeline = summary.get("semantic_timeline") or []
    if timeline:
        table = Table(show_header=True, header_style="bold blue", box=None, pad_edge=False)
        table.add_column("#", justify="right", width=3)
        table.add_column("Recent interaction", overflow="fold")
        for index, item in enumerate(timeline[-8:], start=1):
            table.add_row(str(index), compact_text(str(item.get("summary", item.get("kind", ""))), 130))
        console.print(table)

    ignored = summary.get("ignored_events") or []
    if ignored:
        reasons: dict[str, int] = {}
        for item in ignored:
            reason = str(item.get("reason") or "noise")
            reasons[reason] = reasons.get(reason, 0) + 1
        noise = " · ".join(f"{reason}: {count}" for reason, count in sorted(reasons.items()))
        console.print(Panel(compact_text(noise, 180), title=f"Ignored noisy events ({len(ignored)})", border_style="dim"))

    recent = summary.get("summary_lines", [])[-5:]
    if recent:
        trace = "\n".join(f"- {line}" for line in recent)
        console.print(Panel(trace, title="Recent Trace", border_style="dim"))


def print_header() -> None:
    if RICH_AVAILABLE:
        console.print(Panel.fit(APP_NAME, style="bold cyan"))
    else:
        print(f"\n{APP_NAME}")
        print("=" * len(APP_NAME))


def render_artifact_table(title: str, artifacts: list[dict[str, Any]]) -> None:
    if not RICH_AVAILABLE:
        print(title)
        for artifact in artifacts:
            exists = "" if artifact["exists"] else " (missing)"
            print(f"- {artifact['name']} -> {artifact['role']}{exists}")
            if artifact.get("summary"):
                print(f"  summary: {artifact['summary']}")
        return
    table = Table(title=title, show_lines=False)
    table.add_column("Name", style="bold")
    table.add_column("Role")
    table.add_column("Status")
    table.add_column("Summary", overflow="fold")
    for artifact in artifacts:
        status = "[green]exists[/green]" if artifact.get("exists") else "[red]missing[/red]"
        table.add_row(
            artifact["name"],
            artifact["role"],
            status,
            artifact.get("summary") or "",
        )
    console.print(table)


def render_checkpoint(checkpoint: dict[str, Any], intro: str) -> None:
    if not RICH_AVAILABLE:
        print(f"Checkpoint {checkpoint['id']}: {checkpoint['title']}")
        print(f"\n{intro}")
        for index, decision in enumerate(checkpoint["decisions"], start=1):
            print(f"{index}. {decision}")
        print("\nNext: /review approve, /review revise <note>, or /branch <name>")
        return
    source = checkpoint.get("source", "manual")
    body = Text()
    body.append(f"{intro}\n\n", style="bold")
    for index, decision in enumerate(checkpoint["decisions"], start=1):
        body.append(f"{index}. ", style="cyan")
        body.append(f"{decision}\n")
    body.append("\nNext: ", style="bold")
    body.append("/review approve", style="green")
    body.append(", ")
    body.append("/review revise <note>", style="yellow")
    body.append(", or ")
    body.append("/branch <name>", style="cyan")
    console.print(
        Panel(
            body,
            title=f"Checkpoint {checkpoint['id']}: {checkpoint['title']}",
            subtitle=f"source: {source}",
            border_style="cyan",
        )
    )


def render_status(state: dict[str, Any]) -> None:
    if not RICH_AVAILABLE:
        print_header()
        print(f"Grammar: {grammar_tuple(state)}")
        print(f"Active branch: {state['active_branch']}")
        print(f"Artifacts: {len(state['artifacts'])}")
        for artifact in state["artifacts"]:
            exists = "" if artifact["exists"] else " (missing)"
            print(f"- {artifact['name']} -> {artifact['role']}{exists}")
            if artifact.get("summary"):
                print(f"  summary: {artifact['summary']}")
        print(f"Checkpoints: {len(state['checkpoints'])}")
        for checkpoint in state["checkpoints"]:
            source = f", {checkpoint['source']}" if checkpoint.get("source") else ""
            print(f"- {checkpoint['id']}: {checkpoint['title']} [{checkpoint['status']}{source}]")
        print(f"Decisions: {len(state['decisions'])}")
        print(f"Branches: {', '.join(['main'] + [branch['name'] for branch in state['branches']])}")
        print(f"Web tasks: {len(state['web_tasks'])}")
        for task in state["web_tasks"]:
            analysis = task.get("analysis", {})
            print(f"- {task['id']}: {analysis.get('task', 'unknown')} -> {analysis.get('suggested_url', '')} [{task['source']}]")
        print(f"Web contexts: {len(state['web_contexts'])}")
        for context in state["web_contexts"]:
            print(f"- {context['id']}: {context['event_count']} event(s) from {context['path']} [{context['status']}]")
        print(f"Gephi contexts: {len(state['gephi_contexts'])}")
        for context in state["gephi_contexts"]:
            print(f"- {context['id']}: {context['event_count']} change(s) from {context['path']} [{context['status']}]")
        print(f"Literature review contexts: {len(state['literature_review_contexts'])}")
        for context in state["literature_review_contexts"]:
            print(f"- {context['id']}: {context.get('topic', '')} [{context['status']}]")
        print(f"Semantic route decisions: {len(state.get('route_decisions', []))}")
        for decision in state.get("route_decisions", [])[-5:]:
            print(
                f"- {decision.get('route')}: {decision.get('need')} "
                f"(confidence {decision.get('confidence')}) [{decision.get('outcome', '')}]"
            )
        print(f"Drafts: {len(state['drafts'])}")
        for draft in state["drafts"]:
            print(f"- {draft['id']}: {draft['path']} [{draft['status']}]")
        return

    summary = Table.grid(padding=(0, 2))
    summary.add_column(style="bold cyan")
    summary.add_column()
    summary.add_row("Grammar", grammar_tuple(state))
    summary.add_row("Active branch", state["active_branch"])
    summary.add_row("Checkpoints", str(len(state["checkpoints"])))
    summary.add_row("Decisions", str(len(state["decisions"])))
    summary.add_row("Drafts", str(len(state["drafts"])))
    summary.add_row("Web tasks", str(len(state["web_tasks"])))
    summary.add_row("Web contexts", str(len(state["web_contexts"])))
    summary.add_row("Gephi contexts", str(len(state["gephi_contexts"])))
    summary.add_row("Literature reviews", str(len(state["literature_review_contexts"])))
    summary.add_row("Semantic routes", str(len(state.get("route_decisions", []))))
    console.print(Panel(summary, title="Collaboration State", border_style="cyan"))

    if state["artifacts"]:
        render_artifact_table("Grounded Artifacts", state["artifacts"])
    else:
        ui_warning("No grounded artifacts.")

    checkpoint_table = Table(title="Checkpoints")
    checkpoint_table.add_column("ID", justify="right")
    checkpoint_table.add_column("Title")
    checkpoint_table.add_column("Status")
    checkpoint_table.add_column("Source")
    for checkpoint in state["checkpoints"]:
        checkpoint_table.add_row(
            str(checkpoint["id"]),
            checkpoint["title"],
            checkpoint["status"],
            checkpoint.get("source", ""),
        )
    console.print(checkpoint_table)

    branch_table = Table(title="Branches")
    branch_table.add_column("Name")
    branch_table.add_column("Summary")
    branch_table.add_row("main", "Primary collaboration path")
    for branch in state["branches"]:
        branch_table.add_row(branch["name"], branch["summary"])
    console.print(branch_table)

    if state["drafts"]:
        draft_table = Table(title="Drafts")
        draft_table.add_column("ID", justify="right")
        draft_table.add_column("Path")
        draft_table.add_column("Status")
        draft_table.add_column("Checkpoint")
        for draft in state["drafts"]:
            draft_table.add_row(
                str(draft["id"]),
                draft["path"],
                draft["status"],
                str(draft["checkpoint_id"]),
            )
        console.print(draft_table)

    if state["web_contexts"]:
        web_table = Table(title="Web Contexts")
        web_table.add_column("ID", justify="right")
        web_table.add_column("Events")
        web_table.add_column("Status")
        web_table.add_column("Last URL", overflow="fold")
        for context in state["web_contexts"]:
            web_table.add_row(
                str(context["id"]),
                str(context["event_count"]),
                context["status"],
                context.get("last_url") or "",
            )
        console.print(web_table)

    if state["web_tasks"]:
        task_table = Table(title="Web Tasks")
        task_table.add_column("ID", justify="right")
        task_table.add_column("Task")
        task_table.add_column("Source")
        task_table.add_column("Suggested URL", overflow="fold")
        for task in state["web_tasks"]:
            analysis = task.get("analysis", {})
            task_table.add_row(
                str(task["id"]),
                analysis.get("task", "unknown"),
                task.get("source", ""),
                analysis.get("suggested_url", ""),
            )
        console.print(task_table)

    if state["gephi_contexts"]:
        gephi_table = Table(title="Gephi Contexts")
        gephi_table.add_column("ID", justify="right")
        gephi_table.add_column("Changes")
        gephi_table.add_column("Status")
        gephi_table.add_column("Target", overflow="fold")
        gephi_table.add_column("Path")
        for context in state["gephi_contexts"]:
            gephi_table.add_row(
                str(context["id"]),
                str(context["event_count"]),
                context["status"],
                context.get("target", ""),
                context["path"],
            )
        console.print(gephi_table)

    if state["literature_review_contexts"]:
        review_table = Table(title="Literature Review Contexts")
        review_table.add_column("ID", justify="right")
        review_table.add_column("Topic", overflow="fold")
        review_table.add_column("Step")
        review_table.add_column("Status")
        for context in state["literature_review_contexts"]:
            review_table.add_row(
                str(context["id"]),
                context.get("topic", ""),
                context.get("current_step", ""),
                context.get("status", ""),
            )
        console.print(review_table)

    if state.get("route_decisions"):
        route_table = Table(title="Recent Semantic Routes")
        route_table.add_column("Route")
        route_table.add_column("Need")
        route_table.add_column("Confidence", justify="right")
        route_table.add_column("Outcome")
        route_table.add_column("Reason", overflow="fold")
        for decision in state.get("route_decisions", [])[-10:]:
            route_table.add_row(
                str(decision.get("route") or ""),
                str(decision.get("need") or ""),
                str(decision.get("confidence") or ""),
                str(decision.get("outcome") or ""),
                compact_text(str(decision.get("reason") or ""), 100),
            )
        console.print(route_table)


def prompt_choice(title: str, choices: dict[str, tuple[str, str]], default: str | None = None) -> str:
    print(f"\n{title}")
    for key, (value, label) in choices.items():
        suffix = " [current]" if value == default else ""
        print(f"[{key}] {label}{suffix}")
    while True:
        selected = input("> ").strip()
        if not selected and default:
            return default
        if selected in choices:
            return choices[selected][0]
        values = {value for value, _ in choices.values()}
        if selected in values:
            return selected
        print("Choose a listed number or value.")


def parse_command(raw: str) -> Command:
    try:
        parts = shlex.split(raw)
    except ValueError as error:
        print(f"Could not parse command: {error}")
        return Command("", [])
    if not parts:
        return Command("", [])
    name = parts[0][1:] if parts[0].startswith("/") else parts[0]
    return Command(name.lower(), parts[1:])


def role_for_artifact(path: Path) -> str:
    lower_name = path.name.lower()
    suffix = path.suffix.lower()
    if "token" in lower_name or suffix == ".json":
        return "constraint source"
    if "figma" in lower_name or "design" in lower_name or "wireframe" in lower_name:
        return "design reference"
    if suffix in {".tsx", ".jsx", ".ts", ".js", ".py", ".css"}:
        return "implementation target"
    if suffix in {".csv", ".tsv", ".xlsx", ".xls"}:
        return "dataset"
    if suffix in {".md", ".txt", ".rst"}:
        return "text reference"
    if path.is_dir():
        return "project scope"
    return "artifact"


def compact_text(value: str, limit: int = 180) -> str:
    cleaned = " ".join(value.split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3].rstrip() + "..."


def display_path(value: str | Path | None) -> str:
    """Prefer a short workspace-relative path in user-facing output."""
    if not value:
        return ""
    path = Path(str(value)).expanduser()
    try:
        return "./" + str(path.resolve().relative_to(Path.cwd().resolve()))
    except (OSError, ValueError):
        return str(path)


def absolute_output_path(value: str | Path | None) -> str:
    """Show an unambiguous absolute path for generated artifacts."""
    if not value:
        return ""
    try:
        return str(Path(str(value)).expanduser().resolve())
    except OSError:
        return str(Path(str(value)).expanduser())


def literature_readiness_label(status: str) -> str:
    return {
        "sufficient": "Ready",
        "partial": "Partial; generated text will preserve evidence limits",
        "insufficient": "More evidence needed",
    }.get(str(status or "").lower(), "Not yet assessed")


def summarize_text_file(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return "Empty text artifact."
    headings = [line.lstrip("#").strip() for line in lines if line.startswith("#")]
    if headings:
        return f"Text artifact with headings: {compact_text('; '.join(headings[:4]))}"
    return compact_text(lines[0])


def summarize_json_file(path: Path) -> str:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict):
        keys = list(data.keys())
        preview = ", ".join(keys[:6]) if keys else "no top-level keys"
        return f"JSON constraint source with top-level keys: {preview}."
    if isinstance(data, list):
        return f"JSON list with {len(data)} item(s)."
    return f"JSON value of type {type(data).__name__}."


def summarize_csv_file(path: Path) -> str:
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        row_count = sum(1 for _ in reader)
    columns = ", ".join(header[:6]) if header else "no detected columns"
    return f"Dataset with {row_count} data row(s) and columns: {columns}."


def summarize_code_file(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    definitions = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(("def ", "class ", "function ", "const ", "export function", "export default")):
            definitions.append(stripped)
        if len(definitions) >= 4:
            break
    if definitions:
        return f"Implementation artifact defining: {compact_text('; '.join(definitions))}"
    return f"Implementation artifact with {len(lines)} line(s)."


def summarize_directory(path: Path) -> str:
    children = sorted(item for item in path.iterdir() if not item.name.startswith("."))
    files = [item.name + ("/" if item.is_dir() else "") for item in children[:8]]
    preview = ", ".join(files) if files else "no visible files"
    return f"Project scope with {len(children)} visible item(s): {preview}."


def summarize_artifact(artifact: dict[str, Any]) -> str:
    path = Path(artifact["path"])
    if not path.exists():
        return "Artifact is missing on disk; summary unavailable."
    if path.is_dir():
        return summarize_directory(path)
    suffix = path.suffix.lower()
    try:
        if suffix == ".json":
            return summarize_json_file(path)
        if suffix in {".csv", ".tsv"}:
            return summarize_csv_file(path)
        if suffix in {".py", ".ts", ".tsx", ".js", ".jsx", ".css"}:
            return summarize_code_file(path)
        if suffix in {".md", ".txt", ".rst"}:
            return summarize_text_file(path)
    except (OSError, UnicodeError, json.JSONDecodeError, csv.Error) as error:
        return f"Could not summarize artifact: {error}"
    return f"{artifact['role'].title()} file with extension {suffix or 'none'}."


def refresh_grounding_scope(state: dict[str, Any]) -> None:
    artifacts = state["artifacts"]
    if not artifacts:
        state["grounding_scope"] = "none"
    elif any(item.get("is_dir") for item in artifacts):
        state["grounding_scope"] = "project"
    elif len(artifacts) == 1:
        state["grounding_scope"] = "single_artifact"
    else:
        state["grounding_scope"] = "artifact_set"


def grammar_tuple(state: dict[str, Any]) -> str:
    return (
        f"<{state['intent'] or 'unset'}, {state['initiative']}, "
        f"{state['ai_contribution']}, {state['grounding_scope']}, "
        f"{state['control_point']}, {state['review_lens']}>"
    )


def recommend_mode(state: dict[str, Any]) -> None:
    intent = state["intent"]
    artifact_count = len(state["artifacts"])
    if intent in {"construct", "modify", "accomplish"} and artifact_count > 1:
        state["initiative"] = "co-active"
        state["ai_contribution"] = "plan/transform"
        state["control_point"] = "checkpoint"
        state["review_lens"] = "artifact_level"
    elif intent == "explore":
        state["initiative"] = "co-active"
        state["ai_contribution"] = "critique"
        state["control_point"] = "checkpoint"
        state["review_lens"] = "intent_level"
    elif intent == "specify":
        state["initiative"] = "human-led"
        state["ai_contribution"] = "plan"
        state["control_point"] = "checkpoint"
        state["review_lens"] = "decision_level"


def command_start(state: dict[str, Any]) -> None:
    print_header()
    workspace = "empty" if not state["artifacts"] and not state["intent"] else "in progress"
    print(f"\nCurrent workspace: {workspace}")
    state["intent"] = prompt_choice("What are you trying to do?", INTENTS, state.get("intent"))
    log_event(state, "intent", f"Intent set to {state['intent']}")
    print(f"\nIntent set to: {state['intent']}")

    grounding = prompt_choice(
        "What artifact should ground this task?",
        {
            "1": ("local file", "local file"),
            "2": ("folder", "folder / project"),
            "3": ("design spec", "design spec"),
            "4": ("dataset", "dataset"),
            "5": ("none", "none"),
        },
    )
    if grounding != "none":
        print("Add it with /ground <path>. You can add several artifacts.")

    refresh_grounding_scope(state)
    recommend_mode(state)
    print(f"\nSuggested collaboration mode:\n{grammar_tuple(state)}")
    print("\nI can proceed in two ways:")
    print("A. Generate an implementation plan first")
    print("B. Generate a first draft immediately")
    print("Recommended: A, because this task benefits from explicit review points.")
    log_event(state, "mode", f"Suggested grammar {grammar_tuple(state)}")


def command_intent(state: dict[str, Any], args: list[str]) -> None:
    if args:
        value = " ".join(args).strip().lower().replace(" ", "_")
        valid = {intent for intent, _ in INTENTS.values()}
        state["intent"] = value if value in valid else " ".join(args)
    else:
        state["intent"] = prompt_choice("Choose intent", INTENTS, state.get("intent"))
    recommend_mode(state)
    log_event(state, "intent", f"Intent set to {state['intent']}")
    print(f"Intent set to: {state['intent']}")
    print(f"Current grammar: {grammar_tuple(state)}")


def command_ground(state: dict[str, Any], args: list[str]) -> None:
    if not args:
        print("Usage: /ground <file-or-folder> [more paths]")
        return
    added = []
    refreshed = []
    for arg in args:
        path = Path(arg).expanduser()
        resolved = path.resolve()
        role = role_for_artifact(resolved)
        artifact = {
            "path": str(resolved),
            "name": resolved.name,
            "role": role,
            "exists": resolved.exists(),
            "is_dir": resolved.is_dir(),
            "added_at": now(),
        }
        existing = next((item for item in state["artifacts"] if item["path"] == artifact["path"]), None)
        if existing:
            before = (existing.get("role"), existing.get("exists"), existing.get("is_dir"))
            existing.update(
                {
                    "name": artifact["name"],
                    "role": artifact["role"],
                    "exists": artifact["exists"],
                    "is_dir": artifact["is_dir"],
                    "refreshed_at": now(),
                }
            )
            after = (existing.get("role"), existing.get("exists"), existing.get("is_dir"))
            if before != after:
                refreshed.append(existing)
        else:
            state["artifacts"].append(artifact)
            added.append(artifact)
    refresh_grounding_scope(state)
    recommend_mode(state)
    if added:
        render_artifact_table("Detected Artifacts", added)
        log_event(state, "ground", f"Added {len(added)} artifact(s)")
    if refreshed:
        render_artifact_table("Refreshed Artifacts", refreshed)
        log_event(state, "ground", f"Refreshed {len(refreshed)} artifact(s)")
    if not added and not refreshed:
        ui_warning("No artifact changes.")
    ui_print(f"Grounding scope: {state['grounding_scope']}")


def command_mode(state: dict[str, Any], args: list[str]) -> None:
    if args and args[0] == "auto":
        recommend_mode(state)
    else:
        state["initiative"] = prompt_choice("Initiative", INITIATIVES, state["initiative"])
        state["ai_contribution"] = prompt_choice("AI contribution", AI_CONTRIBUTIONS, state["ai_contribution"])
        state["grounding_scope"] = prompt_choice("Grounding scope", GROUNDING_SCOPES, state["grounding_scope"])
        state["control_point"] = prompt_choice("Control point", CONTROL_POINTS, state["control_point"])
        state["review_lens"] = prompt_choice("Review lens", REVIEW_LENSES, state["review_lens"])
    log_event(state, "mode", f"Grammar set to {grammar_tuple(state)}")
    print(f"Collaboration grammar:\n{grammar_tuple(state)}")


def suggested_decisions(state: dict[str, Any]) -> list[str]:
    roles = {artifact["role"] for artifact in state["artifacts"]}
    summaries = {
        artifact["role"]: artifact.get("summary")
        for artifact in state["artifacts"]
        if artifact.get("summary")
    }
    decisions = []
    if "design reference" in roles:
        detail = f": {summaries['design reference']}" if summaries.get("design reference") else ""
        decisions.append(f"Interpret the design reference into implementation requirements{detail}")
    if "constraint source" in roles:
        detail = f": {summaries['constraint source']}" if summaries.get("constraint source") else ""
        decisions.append(f"Use grounded constraints before introducing custom values{detail}")
    if "implementation target" in roles:
        detail = f": {summaries['implementation target']}" if summaries.get("implementation target") else ""
        decisions.append(f"Map changes onto existing implementation targets{detail}")
    if "text reference" in roles and summaries.get("text reference"):
        decisions.append(f"Extract requirements from text reference: {summaries['text reference']}")
    if state["intent"] in {"construct", "modify"}:
        decisions.append("Generate a plan before producing artifact changes")
    if not decisions:
        decisions.append("Clarify success criteria before generating output")
    decisions.append("Choose review lens before approving execution")
    return decisions


def create_decision_checkpoint(
    state: dict[str, Any],
    title: str,
    decisions: list[str],
    source: str,
    model: str | None = None,
) -> dict[str, Any]:
    checkpoint = {
        "id": len(state["checkpoints"]) + 1,
        "title": title,
        "status": "pending",
        "created_at": now(),
        "decisions": decisions,
        "source": source,
    }
    if model:
        checkpoint["model"] = model
    state["checkpoints"].append(checkpoint)
    for item in decisions:
        state["decisions"].append(
            {
                "id": len(state["decisions"]) + 1,
                "text": item,
                "status": "pending",
                "branch": state["active_branch"],
                "created_at": now(),
                "source": source,
            }
        )
    return checkpoint


def print_checkpoint_proposal(checkpoint: dict[str, Any], intro: str) -> None:
    render_checkpoint(checkpoint, intro)


def command_plan(state: dict[str, Any]) -> None:
    decisions = suggested_decisions(state)
    checkpoint = create_decision_checkpoint(state, "Collaboration plan", decisions, "local")
    log_event(state, "plan", f"Created checkpoint {checkpoint['id']}")
    print_checkpoint_proposal(checkpoint, "I found these key implementation decisions:")


def artifact_context(state: dict[str, Any]) -> str:
    if not state["artifacts"]:
        return "No grounded artifacts."
    lines = []
    for artifact in state["artifacts"]:
        status = "exists" if artifact.get("exists") else "missing"
        summary = artifact.get("summary") or "No summary yet."
        lines.append(f"- {artifact['name']} [{artifact['role']}, {status}]: {summary}")
    return "\n".join(lines)


def latest_approved_checkpoint(state: dict[str, Any]) -> dict[str, Any] | None:
    for checkpoint in reversed(state["checkpoints"]):
        if checkpoint.get("status") == "approved":
            return checkpoint
    return None


def next_draft_path(state: dict[str, Any]) -> Path:
    draft_number = len(state["drafts"]) + 1
    return STATE_DIR / "drafts" / f"draft-{draft_number:03d}.md"


def changed_file_candidates(state: dict[str, Any]) -> list[str]:
    candidates = []
    for artifact in state["artifacts"]:
        if artifact["role"] in {"implementation target", "project scope", "text reference"}:
            candidates.append(artifact["path"])
    if not candidates:
        candidates = [artifact["path"] for artifact in state["artifacts"] if artifact.get("exists")]
    return candidates


def draft_markdown(state: dict[str, Any], checkpoint: dict[str, Any], note: str, draft_path: Path) -> str:
    lines = [
        "# Draft Artifact Proposal",
        "",
        f"Generated: {now()}",
        f"Draft: `{draft_path}`",
        f"Active branch: `{state['active_branch']}`",
        f"Approved checkpoint: {checkpoint['id']} - {checkpoint['title']}",
        f"Grammar: `{grammar_tuple(state)}`",
        "",
        "## Boundary",
        "",
        "This is a draft proposal. It does not modify grounded artifacts.",
        "",
        "## Approved Decisions",
        "",
    ]
    if checkpoint.get("decisions"):
        for decision in checkpoint["decisions"]:
            lines.append(f"- {decision}")
    else:
        lines.append("- No decisions were attached to the approved checkpoint.")
    lines.extend(["", "## Grounded Artifact Summaries", ""])
    if state["artifacts"]:
        for artifact in state["artifacts"]:
            summary = artifact.get("summary") or "No summary available."
            lines.append(f"- `{artifact['name']}` ({artifact['role']}): {summary}")
    else:
        lines.append("- No grounded artifacts.")
    lines.extend(["", "## Proposed Implementation Outline", ""])
    outline = [
        "Confirm the approved checkpoint decisions still match the current artifact summaries.",
        "Map design or requirement references to concrete artifact-level acceptance criteria.",
        "Apply grounded constraints before introducing new patterns, values, or files.",
        "Prepare a minimal implementation path that can be reviewed before any artifact is changed.",
    ]
    if note:
        outline.append(f"Account for draft instruction: {compact_text(note, 220)}")
    for item in outline:
        lines.append(f"- {item}")
    lines.extend(["", "## Candidate Files Or Scopes", ""])
    candidates = changed_file_candidates(state)
    if candidates:
        for path in candidates:
            lines.append(f"- `{path}`")
    else:
        lines.append("- No concrete candidates yet; add implementation artifacts with `/ground`.")
    lines.extend(["", "## Review Questions", ""])
    questions = [
        "Does this draft preserve the approved collaboration intent?",
        "Are the grounded artifacts sufficient for the next implementation step?",
        "Which candidate files or scopes should be included or excluded?",
        "What checkpoint should be required before any file modification?",
    ]
    for question in questions:
        lines.append(f"- {question}")
    return "\n".join(lines) + "\n"


def command_generate_draft(state: dict[str, Any], args: list[str]) -> None:
    checkpoint = latest_approved_checkpoint(state)
    if not checkpoint:
        ui_error("No approved checkpoint found. Run /plan, then /review approve before /generate-draft.")
        return
    note = " ".join(args).strip()
    draft_path = next_draft_path(state)
    draft_path.parent.mkdir(parents=True, exist_ok=True)
    draft_path.write_text(draft_markdown(state, checkpoint, note, draft_path), encoding="utf-8")
    draft = {
        "id": len(state["drafts"]) + 1,
        "path": str(draft_path),
        "created_at": now(),
        "active_branch": state["active_branch"],
        "checkpoint_id": checkpoint["id"],
        "status": "drafted",
        "note": note,
    }
    state["drafts"].append(draft)
    log_event(state, "generate-draft", f"Generated draft {draft['id']} from checkpoint {checkpoint['id']}")
    ui_success(f"Generated draft {draft['id']}: {draft_path}")
    ui_print("Next: review the draft, then use /checkpoint, /review revise <note>, or /export <file.md>.")


def command_web_context(state: dict[str, Any], args: list[str]) -> None:
    use_llm = "--llm" in args
    silent = "--silent" in args
    clean_args = [arg for arg in args if arg not in {"--llm", "--silent"}]
    path = Path(clean_args[0]) if clean_args else LATEST_WEB_SESSION
    events = read_jsonl(path)
    summary = summarize_web_events(events)
    llm_summary = None
    llm_source = None
    if use_llm:
        llm_summary, llm_source = summarize_web_events_with_claude(events)
        if llm_summary:
            semantic_memory = build_semantic_memory(events, llm_summary)
            summary["semantic_memory"] = semantic_memory
            summary["constraints"] = semantic_memory["constraints"]
            summary["candidate_selections"] = semantic_memory["candidate_selections"]
            uncertainties = llm_summary.get("uncertainties") or []
            summary["summary_lines"].append(f"LLM observed intent: {llm_summary.get('observed_intent', 'unclear')}")
            for uncertainty in uncertainties:
                summary["summary_lines"].append(f"Uncertainty: {uncertainty}")
        else:
            summary["summary_lines"].append(f"LLM summary unavailable: {llm_source}")
    memory = write_web_memory(events, summary, LATEST_WEB_MEMORY, path)
    memory_summary = memory.get("summary") or {}
    final_constraints = memory_summary.get("constraints") or summary.get("constraints", [])
    context = {
        "id": len(state["web_contexts"]) + 1,
        "path": str(path),
        "memory_path": str(LATEST_WEB_MEMORY),
        "created_at": now(),
        "event_count": summary["event_count"],
        "last_url": summary.get("last_url"),
        "constraints": final_constraints,
        "summary_lines": summary.get("summary_lines", []),
        "semantic_timeline": summary.get("semantic_timeline", []),
        "semantic_memory": summary.get("semantic_memory"),
        "candidate_selections": summary.get("candidate_selections", []),
        "place_candidates": summary.get("place_candidates", []),
        "llm_source": llm_source,
        "llm_summary": llm_summary,
        "status": "pending_confirmation",
    }
    state["web_contexts"].append(context)
    log_event(state, "web-context", f"Summarized {summary['event_count']} web event(s) from {path}; memory saved to {LATEST_WEB_MEMORY}")
    if silent:
        return
    show_web_context(summary)
    print()
    print(f"Saved semantic web memory to {LATEST_WEB_MEMORY}")
    if llm_summary and llm_summary.get("confirmation_question"):
        print()
        print(f"LLM confirmation question: {llm_summary['confirmation_question']}")
    if final_constraints:
        decision_text = "Confirm observed web constraints: " + "; ".join(final_constraints)
        state["decisions"].append(
            {
                "id": len(state["decisions"]) + 1,
                "text": decision_text,
                "status": "pending",
                "branch": state["active_branch"],
                "created_at": now(),
                "source": "web-context",
            }
        )
    handle_web_context_action(state, context)


def handle_web_context_action(state: dict[str, Any], context: dict[str, Any]) -> None:
    if not interactive_available():
        return
    print()
    choice = choose_action(
        "Observed context is ready. What do you want to do?",
        [
            ("Approve observed context", "approve"),
            ("Revise with a note", "revise"),
            ("Skip for now", "skip"),
        ],
        default="skip",
    )
    if choice in {None, "", "skip", "s"}:
        return
    if choice in {"1", "approve", "a"}:
        context["status"] = "confirmed"
        for decision in state["decisions"]:
            if decision.get("source") == "web-context" and decision.get("status") == "pending":
                decision["status"] = "approved"
        log_event(state, "web-context", f"Approved web context {context['id']}")
        print(f"Approved web context {context['id']}.")
        return
    if choice in {"2", "revise", "r"}:
        note = prompt_text("Revision note")
        if not note:
            print("Revision cancelled.")
            return
        context["status"] = "revision_requested"
        context.setdefault("review_notes", []).append({"time": now(), "note": note})
        log_event(state, "web-context", f"Revision requested for web context {context['id']}: {note}")
        print(f"Revision requested for web context {context['id']}.")
        return
    print("Unknown choice; leaving web context pending.")


def split_gephi_files_and_note(args: list[str]) -> tuple[list[Path], list[str]]:
    files: list[Path] = []
    note_tokens: list[str] = []
    for token in args:
        candidate = token.strip("()[]{}\"'").rstrip(".,;:")
        path = Path(candidate).expanduser()
        if path.suffix.lower() in GEPHI_INPUT_EXTENSIONS:
            files.append(path)
        else:
            note_tokens.append(token)
    return files, note_tokens


def gephi_files_from_prompt(prompt: str) -> list[str]:
    try:
        tokens = shlex.split(prompt)
    except ValueError:
        tokens = prompt.split()
    files, _ = split_gephi_files_and_note(tokens)
    return [str(path) for path in files]


def visible_gephi_output_path(node_file: Path | None, edge_file: Path) -> Path:
    stem = edge_file.stem
    for suffix in ("_edges", "-edges", "edges"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)] or edge_file.stem
            break
    if node_file and stem == edge_file.stem:
        stem = node_file.stem
        for suffix in ("_nodes", "-nodes", "nodes"):
            if stem.lower().endswith(suffix):
                stem = stem[: -len(suffix)] or node_file.stem
                break
    safe_stem = "".join(char if char.isalnum() or char in {"_", "-"} else "_" for char in stem).strip("_")
    return Path(f"{safe_stem or 'network'}_network_visible.gexf")


def gephi_dataset_display(
    target_path: Path,
    case_request: dict[str, Any] | None = None,
) -> str:
    # The opened artifact is authoritative; the note may also name the source
    # university, and reparsing path + note can reverse their textual order.
    metadata = gephi_case_metadata_for_path(target_path)
    if metadata:
        return gephi_display_text(" ".join(
            str(metadata.get(key) or "").replace("_", " ")
            for key in ("dataset_label", "variant")
        ).strip())
    case_request = case_request or {}
    if case_request.get("target_path") and Path(str(case_request["target_path"])).expanduser().resolve() != target_path.resolve():
        case_request = {}
    label = str(case_request.get("target_label") or gephi_target_label(target_path))
    variant = str(case_request.get("variant") or "").replace("_", " ").strip()
    return gephi_display_text(" ".join(value for value in (label, variant) if value).strip())


def render_gephi_transfer_preview(plan: dict[str, Any]) -> None:
    reference = plan.get("reference_dataset") or {}
    target = plan.get("current_dataset") or {}
    compatibility = plan.get("compatibility") or {}
    action_labels = {
        "reuse_layout_configuration": "layout",
        "reuse_visualization_configuration": "visualization",
        "reuse_appearance_configuration": "appearance",
        "reuse_filter_configuration": "filters",
        "reuse_exploration_procedure": "exploration procedure",
    }
    selected = list(
        dict.fromkeys(
            action_labels.get(str(action.get("action") or ""), "")
            for action in plan.get("actions") or []
            if action.get("status") == "planned"
            and action_labels.get(str(action.get("action") or ""), "")
        )
    )
    layout = next((action.get("payload") or {} for action in plan.get("actions") or []
                   if action.get("action") == "reuse_layout_configuration" and action.get("status") == "planned"), {})
    execution = layout.get("execution") or {}
    render_compact_panel(
        "Historical Transfer Preview",
        [
            (
                "Reference",
                gephi_display_text(reference.get("label") or reference.get("dataset_id") or "Not found"),
            ),
            ("Target", gephi_display_text(target.get("label") or target.get("dataset_id") or "Current dataset")),
            ("Reuse", ", ".join(selected) or "No compatible settings"),
            *([("Layout run", f"{layout.get('algorithm')} · up to {execution['iterations']} iterations; verify node movement")]
              if execution.get("iterations") else []),
            ("Compatibility", str(compatibility.get("status") or "not applicable")),
            ("Excluded", "node identities, coordinates, and selections"),
        ],
        border_style=(
            "yellow" if gephi_transfer_requires_choice(plan) else "cyan"
        ),
    )


def render_gephi_alternative_plan(plan: dict[str, Any]) -> None:
    alternative = plan.get("alternative_plan") or {}
    alternative = {**alternative, **{
        key: gephi_display_text(alternative.get(key) or "")
        for key in ("goal_summary", "expected_effect")
    }}
    validation = alternative.get("validation") or {}
    steps = [
        {**step, "expected_effect": gephi_display_text(step.get("expected_effect") or "")}
        for step in alternative.get("preview_steps") or []
    ]
    if RICH_AVAILABLE:
        table = Table(show_header=True, header_style="bold magenta", box=None)
        table.add_column("Step", width=4)
        table.add_column("Component", style="bold cyan", width=13)
        table.add_column("Plan", overflow="fold")
        table.add_column("Expected effect", overflow="fold")
        table.add_column("Check", width=10)
        for index, step in enumerate(steps, start=1):
            mode = str(step.get("adaptation") or "").replace("_", " ")
            plan_label = (
                "Adapt for " + gephi_display_text((plan.get("current_dataset") or {}).get("label") or "the target dataset")
                if mode == "validated adaptation"
                else "Reuse compatible behavior"
            )
            table.add_row(
                str(index),
                str(step.get("component") or "analysis"),
                plan_label,
                str(step.get("expected_effect") or ""),
                str(step.get("validation") or ""),
            )
        summary = Table.grid(padding=(0, 2))
        summary.add_column(style="bold cyan", no_wrap=True)
        summary.add_column(overflow="fold")
        summary.add_row("Goal", str(alternative.get("goal_summary") or ""))
        summary.add_row("Result", str(alternative.get("expected_effect") or ""))
        summary.add_row(
            "Coverage",
            f"{float(validation.get('operation_coverage') or 0.0):.0%} of requested operation families",
        )
        group = Table.grid(expand=True)
        group.add_row(summary)
        group.add_row("")
        group.add_row(table)
        console.print(
            Panel(
                group,
                title="Validated Alternative Analysis Plan",
                border_style="green",
            )
        )
        return
    print_key_values(
        "Validated Alternative Analysis Plan",
        [
            ("Goal", str(alternative.get("goal_summary") or "")),
            ("Result", str(alternative.get("expected_effect") or "")),
            (
                "Coverage",
                f"{float(validation.get('operation_coverage') or 0.0):.0%}",
            ),
        ],
    )
    for index, step in enumerate(steps, start=1):
        print(
            f"  {index}. {step.get('component', 'analysis')}: "
            f"{step.get('expected_effect', '')} [{step.get('validation', '')}]"
        )


def choose_gephi_transfer_plan(
    plan: dict[str, Any],
    target_path: Path,
) -> tuple[str, dict[str, Any] | None]:
    if not interactive_available():
        return "compatible_only", compatible_only_gephi_transfer_plan(plan)
    initial = choose_action(
        "Some reference actions cannot transfer directly. How should the target analysis continue?",
        [
            ("Reuse compatible settings only", "compatible_only"),
            ("Generate a validated alternative analysis plan", "alternative"),
            ("Cancel", "cancel"),
        ],
        default="compatible_only",
    )
    if initial == "compatible_only":
        return "compatible_only", compatible_only_gephi_transfer_plan(plan)
    if initial != "alternative":
        return "cancel", None

    clarification = ""
    while True:
        with ui_working("Generating and validating an alternative analysis plan..."):
            generated = generate_gephi_alternative_transfer_plan(
                plan,
                target_path,
                clarification=clarification,
                use_llm=True,
            )
        if generated.get("ok"):
            alternative = generated["plan"]
            render_gephi_alternative_plan(alternative)
            if confirm_action(
                "Apply this validated alternative plan?",
                default=False,
            ):
                return "alternative", alternative
        else:
            ui_warning(
                "A fully executable alternative was not available: "
                + str(generated.get("error") or "validation failed")
            )
        next_choice = choose_action(
            "Would you like to clarify the alternative or choose another way to continue?",
            [
                ("Clarify and regenerate the alternative plan", "clarify"),
                ("Reuse compatible settings only", "compatible_only"),
                ("Open the target as a plain graph", "plain"),
                ("Cancel", "cancel"),
            ],
            default="compatible_only",
        )
        if next_choice == "clarify":
            clarification = prompt_text(
                "What should the alternative plan preserve or change?"
            )
            if clarification:
                continue
        if next_choice == "plain":
            return "plain", None
        if next_choice == "compatible_only":
            return "compatible_only", compatible_only_gephi_transfer_plan(plan)
        return "cancel", None


def render_gephi_observation_started(
    dataset: str,
    result: dict[str, Any],
    *,
    transfer_pending: bool = False,
    visualization_seed: int | None = None,
) -> None:
    readiness = result.get("readiness") or {}
    readiness_status = str(readiness.get("status") or "")
    if readiness.get("verified"):
        graph = (
            f"{readiness.get('workspace_node_count', 0)} nodes · "
            f"{readiness.get('workspace_edge_count', 0)} edges"
        )
    elif readiness_status in {"bridge_unavailable", "bridge_version_mismatch"}:
        graph = "Opened · live bridge unavailable"
    else:
        graph = "Waiting for graph import to complete"
    state = (
        "Historical setup is being applied"
        if transfer_pending
        else f"Visualization seed {visualization_seed} requested"
        if visualization_seed is not None
        else "Plain visualization"
    )
    status = (
        "Ready"
        if readiness.get("verified")
        else "Setup repair required"
        if readiness_status in {"bridge_unavailable", "bridge_version_mismatch"}
        else "Monitoring graph import automatically"
    )
    render_compact_panel(
        "Gephi Observation",
        [
            ("Dataset", gephi_display_text(dataset)),
            ("Graph", graph),
            ("State", state),
            ("Status", status),
            *(
                [("Actions", "Selection, layout, and appearance available")]
                if readiness.get("verified")
                else []
            ),
        ],
        border_style="green" if readiness.get("verified") else "yellow",
    )
    if readiness_status in {"bridge_unavailable", "bridge_version_mismatch"}:
        print(str(readiness.get("reason") or "The Gephi bridge did not load."))
        print(gephi_bridge_recovery_guidance())


def command_observe_gephi(
    state: dict[str, Any],
    args: list[str],
    *,
    skip_confirmation: bool = False,
) -> None:
    if not args:
        print("Usage: /observe-gephi <graph-file> [note]")
        print("   or: /observe-gephi <node-file.csv> <edge-file.csv> [note]")
        print("Supported artifact reads: .gexf, .graphml, .csv, .tsv, .gephi plus exported .png/.svg/.pdf files.")
        return
    files, note_tokens = split_gephi_files_and_note(args)
    note = " ".join(note_tokens).strip()
    case_request = resolve_gephi_case_request(note if files else " ".join(args))
    if not files and case_request:
        files = [Path(str(case_request["target_path"]))]
        note = " ".join(args).strip()
    generated_artifact = None
    target_path: Path
    if len(files) >= 2 and all(path.suffix.lower() in {".csv", ".tsv"} for path in files[:2]):
        node_file, edge_file, diagnostics = classify_node_edge_tables(files[:2])
        for diagnostic in diagnostics:
            print(diagnostic)
        if not edge_file:
            print("Could not generate a Gephi graph because no edge table was detected.")
            print("Expected edge columns like source/target, from/to, or node1/node2.")
            return
        output_path = visible_gephi_output_path(node_file, edge_file)
        generated = generate_gexf_from_tables(node_file, edge_file, output=output_path, label=note or "network")
        if not generated.get("ok"):
            print(f"Could not generate Gephi graph: {generated.get('error')}")
            return
        generated_artifact = generated
        target_path = Path(str(generated["output"]))
        print(f"Generated Gephi graph: {target_path}")
        print(f"Graph summary: {generated.get('node_count', 0)} nodes, {generated.get('edge_count', 0)} edges")
        if not note:
            note = "Generated network visualization from node/edge tables."
    else:
        target_path = (files[0] if files else Path(args[0])).expanduser()
    active_gephi = read_active_gephi_session()
    if active_gephi:
        active_target = Path(str(active_gephi.get("target") or "")).expanduser()
        try:
            same_target = active_target.resolve() == target_path.resolve()
        except OSError:
            same_target = str(active_target) == str(target_path)
        active_label = gephi_target_label(active_target)
        target_label = gephi_target_label(target_path)
        if same_target:
            print(
                f"{active_label} is already open and its Gephi read-back is active."
            )
            return
        state["pending_gephi_transition"] = {
            "queued_at": now(),
            "from_session_id": str(active_gephi.get("session_id") or ""),
            "from_label": active_label,
            "target_label": target_label,
            "args": list(args),
        }
        print(
            f"{active_label} is still open. Close it to finalize the current "
            f"session; {target_label} will open automatically afterward."
        )
        return
    prepared_transfer_plan = prepare_gephi_followup_plan(
        target_path,
        note,
        read_gephi_history_sessions(),
    )
    transfer_strategy_confirmed = False
    if prepared_transfer_plan:
        render_gephi_transfer_preview(prepared_transfer_plan)
        transfer_materiality = assess_gephi_transfer_materiality(
            prepared_transfer_plan
        )
        if transfer_materiality.get("material"):
            transfer_mode, selected_plan = choose_gephi_transfer_plan(
                prepared_transfer_plan,
                target_path,
            )
            log_event(
                state,
                "gephi-transfer-choice",
                f"Selected {transfer_mode} for {gephi_target_label(target_path)}",
            )
            if transfer_mode == "cancel":
                print("Gephi observation cancelled.")
                return
            prepared_transfer_plan = selected_plan
            transfer_strategy_confirmed = True
            if transfer_mode == "plain":
                print("Opening the target as a plain graph without transferred settings.")
            elif transfer_mode == "compatible_only":
                print("Only validated compatible settings will be reused.")
        elif transfer_materiality.get("nonblocking_gaps"):
            prepared_transfer_plan = compatible_only_gephi_transfer_plan(
                prepared_transfer_plan
            )
            prepared_transfer_plan["selection_mode"] = (
                "automatic_compatible_only"
            )
            skipped = ", ".join(transfer_materiality["nonblocking_gaps"])
            print(
                "Compatible settings will be reused automatically; "
                f"non-blocking differences in {skipped} will be skipped."
            )
    if not target_path.exists():
        print(f"Gephi input is not available yet: {target_path}")
    dataset_display = gephi_dataset_display(target_path, case_request)
    if not skip_confirmation and not transfer_strategy_confirmed and not confirm_action(
        f"Open {dataset_display} in Gephi with live read-back?",
        default=False,
    ):
        print("Gephi observation cancelled.")
        return
    requested_visualization_seed = (
        (case_request or {}).get("visualization_seed")
        or requested_gephi_visualization_seed(note)
    )
    with ui_working(f"Opening {dataset_display} in Gephi..."):
        result = start_gephi_observation(
            target_path,
            note,
            GEPHI_SESSION,
            generated_artifact=generated_artifact,
            prepared_transfer_plan=prepared_transfer_plan,
            visualization_seed=requested_visualization_seed,
        )
    if not result["ok"]:
        print(f"Gephi observation failed: {result['error']}")
        if result.get("active_session"):
            existing = result["active_session"]
            print(
                f"Close {gephi_target_label(existing.get('target'))} before "
                "opening another Gephi dataset."
            )
        else:
            if not result.get("setup_required") and not result.get(
                "app_already_running"
            ):
                print(
                    "Check the configured Gephi application path and bridge installation."
                )
        return
    log_event(
        state,
        "observe-gephi",
        f"Started live Gephi observation {result['session_id']} for {target_path}",
    )
    requested_seed = result.get("visualization_seed")
    seed_result = result.get("visualization_seed_result")
    render_gephi_observation_started(
        dataset_display,
        result,
        transfer_pending=bool(prepared_transfer_plan),
        visualization_seed=requested_seed,
    )
    if requested_seed is not None and seed_result:
        if seed_result.get("ok"):
            verification = (seed_result.get("record") or {}).get("verification") or {}
            print(
                f"Visualization seed {requested_seed} reproduced and "
                f"{verification.get('status', 'verified')}."
            )
        else:
            print(
                f"Visualization seed {requested_seed} could not be applied: "
                f"{seed_result.get('error', 'unknown error')}"
            )
    elif requested_seed is not None:
        print(
            f"Visualization seed {requested_seed} will be applied after the "
            "Gephi import is ready."
        )


def command_gephi_context(state: dict[str, Any], args: list[str]) -> None:
    json_mode = bool(args and args[0].casefold() == "json")
    clean_args = args[1:] if json_mode else args
    live_checkpoint = None
    if not clean_args and read_active_gephi_session():
        print("Synchronizing the latest live Gephi workspace state...")
        checkpoint_result = capture_live_gephi_checkpoint()
        if not checkpoint_result.get("ok"):
            print(f"Live Gephi synchronization failed: {checkpoint_result.get('error', '')}")
            return
        live_checkpoint = checkpoint_result if checkpoint_result.get("live") else None
        session = checkpoint_result.get("session")
        path = Path(str(checkpoint_result.get("checkpoint_path") or GEPHI_SESSION))
    else:
        path = Path(clean_args[0]) if clean_args else GEPHI_SESSION
        session = read_gephi_session(path)
    if not session:
        print(f"No Gephi session found at {path}. Run /observe-gephi <graph-file> first.")
        return
    if json_mode:
        print(json.dumps(session, indent=2, ensure_ascii=False))
        return
    summary = session.get("summary", {})
    context = {
        "id": len(state["gephi_contexts"]) + 1,
        "path": str(path),
        "created_at": now(),
        "event_count": summary.get("event_count", 0),
        "summary_lines": summary.get("summary_lines", []),
        "diff": session.get("diff", {}),
        "generated_artifact": session.get("generated_artifact"),
        "target": session.get("target", ""),
        "session_id": session.get("session_id", ""),
        "dataset": session.get("dataset", {}),
        "mode": session.get("mode", "artifact-only"),
        "capabilities": session.get("capabilities", []),
        "semantic_observations": session.get("semantic_observations", []),
        "interaction_episodes": session.get("interaction_episodes", []),
        "workspace_snapshot_path": session.get("workspace_snapshot_path", ""),
        "capture_model": session.get("capture_model", {}),
        "readiness": session.get("readiness", {}),
        "history_context": session.get("history_context", {}),
        "transfer_plan": session.get("transfer_plan"),
        "status": "live_checkpoint" if live_checkpoint else "pending_confirmation",
    }
    state["gephi_contexts"].append(context)
    log_event(state, "gephi-context", f"Summarized Gephi context from {path}")
    print(gephi_display_text(render_gephi_context(session)))
    if live_checkpoint:
        print(f"Live checkpoint: {live_checkpoint.get('checkpoint_id', '')}")
        print(f"Checkpoint evidence: {live_checkpoint.get('checkpoint_path', '')}")
        return
    if context["summary_lines"]:
        state["decisions"].append(
            {
                "id": len(state["decisions"]) + 1,
                "text": "Confirm observed Gephi changes: " + "; ".join(context["summary_lines"]),
                "status": "pending",
                "branch": state["active_branch"],
                "created_at": now(),
                "source": "gephi-context",
            }
        )
    if interactive_available():
        choice = choose_action(
            "Confirm these Gephi changes?",
            [("Approve observed changes", "approve"), ("Revise with a note", "revise"), ("Skip for now", "skip")],
            default="skip",
        )
        if choice == "approve":
            context["status"] = "confirmed"
            for decision in state["decisions"]:
                if decision.get("source") == "gephi-context" and decision.get("status") == "pending":
                    decision["status"] = "approved"
            print(f"Approved Gephi context {context['id']}.")
        elif choice == "revise":
            review_note = prompt_text("Revision note")
            if review_note:
                context["status"] = "revision_requested"
                context.setdefault("review_notes", []).append({"time": now(), "note": review_note})


def command_gephi_history(state: dict[str, Any], args: list[str]) -> None:
    records = read_gephi_history_sessions()
    if any(arg.lower() in {"json", "--json"} for arg in args):
        print(json.dumps({"sessions": records}, indent=2))
        return
    if not records:
        print("No Gephi context history is available.")
        return
    print("Gephi context history")
    print("  Session                 Dataset                       Config  Steps  Insights")
    print("  ----------------------  ----------------------------  ------  -----  --------")
    for record in records[-20:]:
        context = record.get("history_context") or {}
        configuration = context.get("configuration_context") or {}
        exploration = context.get("exploration_context") or {}
        insights = context.get("insight_context") or {}
        captured_components = sum(
            bool(configuration.get(component))
            for component in ("layout", "filter", "visualization", "appearance")
        )
        dataset = record.get("dataset") or {}
        label = gephi_display_text(dataset.get("label") or dataset.get("dataset_id") or "unknown")
        print(
            f"  {str(record.get('session_id') or '')[:22]:22}  "
            f"{label[:28]:28}  "
            f"{captured_components:6}  "
            f"{len(exploration.get('procedure_steps') or []):5}  "
            f"{len(insights.get('claims') or []):8}"
        )
    current = read_gephi_session() or {}
    transfer_plan = current.get("transfer_plan") or {}
    if transfer_plan:
        intent = transfer_plan.get("followup_intent") or {}
        reference = transfer_plan.get("reference_dataset") or {}
        print()
        print("Latest transfer plan")
        print(f"- Intent: {intent.get('intent', '')}")
        print(
            "- Reference: "
            + gephi_display_text(reference.get('label') or reference.get('dataset_id') or 'none')
        )
        print(
            "- Selected context: "
            f"{', '.join(intent.get('requested_context_types', [])) or 'current'}"
        )
        print(
            "- Compatibility: "
            f"{(transfer_plan.get('compatibility') or {}).get('status', '')}"
        )
    log_event(state, "gephi-history", f"Inspected {len(records)} Gephi history session(s)")


def gephi_artifact_requested(request: str, output: Path | None) -> bool:
    if output is not None:
        return True
    return bool(
        re.search(
            r"(?i)\b(?:generate|create|export|save|write|produce)\b.*"
            r"\b(?:chart|plot|figure|report|markdown|md|csv|artifact|file)\b|"
            r"\b(?:bar chart|comparison chart|output file)\b",
            request,
        )
    )


def gephi_answer_grounding_basis(
    session: dict[str, Any],
    selection: dict[str, Any],
) -> str:
    dataset = session.get("dataset") or {}
    current_label = str(dataset.get("label") or gephi_target_label(session.get("target")))
    current_basis = (
        f"current {current_label} selection"
        if selection.get("selected_node_ids")
        else f"captured {current_label} graph state"
    )
    if selection.get("cross_session"):
        transfer = selection.get("transfer_plan") or {}
        reference = transfer.get("reference_dataset") or {}
        reference_label = str(
            reference.get("label") or reference.get("dataset_id") or "prior dataset"
        )
        return gephi_display_text(f"{current_basis} + prior {reference_label} context")
    return gephi_display_text(current_basis)


def render_grounded_gephi_answer(
    answer: dict[str, Any],
    *,
    basis: str = "",
    artifact_path: str = "",
    method_summary: str = "",
    selection_output: dict[str, Any] | None = None,
) -> None:
    answer = {**answer, "answer": gephi_display_text(answer.get("answer") or ""),
              "limitations": [gephi_display_text(item) for item in answer.get("limitations") or []]}
    basis = gephi_display_text(basis)
    method_summary = gephi_display_text(method_summary)
    if selection_output and selection_output.get("kind") == "single_node":
        output = selection_output
        if not RICH_AVAILABLE:
            print(node_data_markdown(output))
            print("\nSummary\n\n" + str(answer.get("answer") or ""))
            print("\n" + neighbor_markdown(output))
            print(f"Based on: {basis}\nAnalysis record: {artifact_path}")
            if answer.get("limitations"):
                print("Boundary: " + compact_text(str(answer["limitations"][0]), 180))
            return
        table = Table(box=None, padding=(0, 1), expand=True, show_edge=False)
        for name, _ in output["columns"]:
            table.add_column(name, overflow="fold")
        table.add_row(*(Text(value) for _, value in output["columns"]))
        neighbors = Table(box=None, padding=(0, 1), expand=True, show_edge=False)
        neighbors.add_column("ID", no_wrap=True)
        neighbors.add_column("Name", ratio=1, max_width=48, overflow="ellipsis", no_wrap=True)
        neighbors.add_column("Direction", no_wrap=True)
        neighbors.add_column("Relation", max_width=20, overflow="fold")
        neighbors.add_column("Edges", justify="right", no_wrap=True)
        for row in output["neighbors"][:5]:
            directions = set(row["directions"])
            direction = "↔" if {"incoming", "outgoing"} <= directions else "←" if "incoming" in directions else "→" if "outgoing" in directions else "—"
            if "undirected" in directions and len(directions) > 1:
                direction += " / —"
            neighbors.add_row(*(Text(str(value)) for value in (
                row["id"].split(":", 1)[-1], row["name"], direction, ", ".join(row["relations"]), row["edge_count"],
            )))
        counts = output["counts"]
        footer = f"Based on: {basis}\nAnalysis record: {artifact_path}\nMethod: {method_summary}"
        if answer.get("limitations"):
            footer += "\nBoundary: " + compact_text(str(answer["limitations"][0]), 180)
        console.print(Panel(Group(
            Text("Node data", style="bold"), table,
            Text("\nSummary", style="bold"), Markdown(str(answer.get("answer") or "")),
            Text("\nNeighbors", style="bold"),
            Text(f"Unique neighbors: {counts['unique_neighbors']}  |  Incoming: {counts['incoming_edges']}  |  Outgoing: {counts['outgoing_edges']}\n"
                 f"Undirected edges: {counts['undirected_edges']}  |  Self-loops: {counts['self_loops']}\n"),
            neighbors if output["neighbors"] else Text("This node has no neighboring nodes."),
            Text(f"\n← Incoming  → Outgoing  ↔ Both  — Undirected (relative to the clicked node)\nShowing {min(5, counts['unique_neighbors'])} of {counts['unique_neighbors']} neighbors; full names and IDs are in neighbors.csv.\n{output['neighbor_order']}\n{output['scope']}", style="dim"),
            Text("\n" + footer, style="dim"),
        ), title="Selected node", border_style="green"))
        return
    lines = [str(answer.get("answer") or "").strip()]
    limitations = answer.get("limitations") or []
    if basis:
        lines.extend(["", f"Based on: {basis}"])
    if limitations:
        lines.extend(["", "Boundary: " + compact_text(str(limitations[0]), 180)])
    if artifact_path:
        lines.extend(
            [
                "",
                f"Analysis record: {artifact_path}",
                f"Method: {method_summary or 'Grounded read-back analysis'}",
            ]
        )
    body = "\n".join(lines)
    if RICH_AVAILABLE:
        console.print(
            Panel(
                body,
                title="Grounded Gephi Answer",
                border_style="green",
            )
        )
    else:
        print("Grounded Gephi Answer")
        print(body)


def render_selected_cpc_group_ranking(ranking: dict[str, Any]) -> None:
    """Render a deterministic ranked CPC list alongside the grounded answer."""
    items = ranking.get("items") or []
    if not items:
        print("No CPC-group nodes were present in the selected cluster.")
        return
    rows = [
        [
            str(index),
            str(item.get("cpc_group") or ""),
            compact_text(str(item.get("name") or "Unknown CPC title"), 58),
            str(item.get("patent_count") or 0),
            str(item.get("raw_citation_pairs") or 0),
        ]
        for index, item in enumerate(items, start=1)
    ]
    title = (
        f"Top {len(rows)} selected CPC groups by "
        f"{ranking.get('ranking_label') or 'raw citation pairs'}"
    )
    print_compact_table(
        title,
        ["Rank", "CPC group", "Name", "Patents", "Citation pairs"],
        rows,
        "32;1",
    )
    available = int(ranking.get("available_group_count") or 0)
    if available < int(ranking.get("requested_limit") or len(rows)):
        print(f"Only {available} CPC group(s) were present in the selected cluster.")


def render_gephi_appearance_result(result: dict[str, Any]) -> None:
    record = result.get("record") or {}
    plan = record.get("plan") or result.get("plan") or {}
    verification = record.get("verification") or {}
    command_result = record.get("command_result") or {}
    if plan.get("action") == "undo":
        body = "\n".join(
            [
                f"Restored nodes: {command_result.get('restored_nodes', 0)}",
                f"Restored edges: {command_result.get('restored_edges', 0)}",
                f"Verification: {verification.get('status', 'failed')}",
            ]
        )
        title = "Gephi Appearance Restored"
    else:
        node = plan.get("node") or {}
        edge = plan.get("edge") or {}
        lines = []
        if node:
            lines.append(
                f"Nodes: {node.get('attribute', '')} ({node.get('mode', '')}) · "
                f"{command_result.get('changed_nodes', 0)} updated"
            )
        if edge:
            lines.append(
                f"Edges: {edge.get('attribute', '')} ({edge.get('mode', '')}) · "
                f"{command_result.get('changed_edges', 0)} updated"
            )
        lines.append(f"Verification: {verification.get('status', 'failed')}")
        lines.append("Undo: ask to restore the previous coloring while this Gephi session is open.")
        body = "\n".join(lines)
        title = "Gephi Appearance Applied"
    if RICH_AVAILABLE:
        console.print(Panel(body, title=title, border_style="green" if result.get("ok") else "red"))
    else:
        print(title)
        print(body)


def render_gephi_layout_result(result: dict[str, Any]) -> None:
    record = result.get("record") or {}
    plan = record.get("plan") or result.get("plan") or {}
    verification = record.get("verification") or {}
    properties = plan.get("properties") or {}
    property_labels = {
        str(descriptor.get("key")): str(descriptor.get("property_name") or descriptor.get("key"))
        for layout in (plan.get("schema") or {}).get("available_layouts") or []
        if str(layout.get("algorithm") or "") == str(plan.get("algorithm") or "")
        for descriptor in layout.get("properties") or []
    }
    lines = [
        f"Algorithm: {plan.get('algorithm', '')}",
        f"Iterations: {plan.get('iterations', 0)}",
        "Parameters: " + (
            ", ".join(
                f"{property_labels.get(str(key), key)}={value}"
                for key, value in properties.items()
            )
            if properties
            else "defaults"
        ),
        f"Moved nodes: {verification.get('moved_nodes', 0)} / {verification.get('checked_nodes', 0)}",
        f"Duration: {float(record.get('execution_seconds') or 0.0):.1f}s",
        f"Verification: {verification.get('status', 'failed')}",
    ]
    body = "\n".join(lines)
    if RICH_AVAILABLE:
        console.print(
            Panel(
                body,
                title="Gephi Layout Applied",
                border_style="green" if result.get("ok") else "red",
            )
        )
    else:
        print("Gephi Layout Applied")
        print(body)


GEPHI_LAYOUT_CANCEL_GRACE_SECONDS = 5.0


def wait_for_gephi_layout_cancellation(
    worker: threading.Thread,
    timeout_seconds: float = GEPHI_LAYOUT_CANCEL_GRACE_SECONDS,
) -> bool:
    """Wait briefly for bridge cancellation without trapping the CLI."""
    deadline = time.monotonic() + max(0.0, timeout_seconds)
    while worker.is_alive():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        worker.join(min(0.1, remaining))
    return True


def execute_gephi_layout_with_status(request: str) -> dict[str, Any]:
    cancel_event = threading.Event()
    result_box: dict[str, Any] = {}
    error_box: list[BaseException] = []
    normalized = re.sub(r"[^a-z0-9]+", "", request.casefold())
    operation = "ForceAtlas2" if "forceatlas" in normalized else "Gephi layout"

    def run_layout() -> None:
        try:
            result_box.update(
                execute_live_gephi_layout_edit(
                    request,
                    use_llm=True,
                    cancel_event=cancel_event,
                )
            )
        except BaseException as error:
            error_box.append(error)

    worker = threading.Thread(target=run_layout, daemon=True)
    worker.start()
    started = time.monotonic()
    status = (
        console.status("", spinner="dots")
        if RICH_AVAILABLE and interactive_available()
        else None
    )
    if status is not None:
        status.start()
    elif interactive_available():
        print("", end="", flush=True)
    else:
        print(f"Running {operation}... Press Ctrl+C to cancel.")
    cancelled_by_user = False
    cancellation_pending = False
    last_elapsed = -1
    try:
        while worker.is_alive():
            elapsed = int(time.monotonic() - started)
            message = f"Running {operation}... {elapsed}s · Ctrl+C to cancel"
            if status is not None:
                status.update(message)
            elif interactive_available() and elapsed != last_elapsed:
                print(f"\r\033[2K{message}", end="", flush=True)
            last_elapsed = elapsed
            worker.join(0.1)
    except KeyboardInterrupt:
        cancelled_by_user = True
        cancel_event.set()
        message = f"Cancelling {operation}..."
        if status is not None:
            status.update(message)
        elif interactive_available():
            print(f"\r\033[2K{message}", end="", flush=True)
        cancellation_pending = not wait_for_gephi_layout_cancellation(worker)
        if cancellation_pending:
            message = f"Cancellation requested for {operation}; Gephi is finishing in the background."
            if status is not None:
                status.update(message)
            elif interactive_available():
                print(f"\r\033[2K{message}", end="", flush=True)
    finally:
        if status is not None:
            status.stop()
        elif interactive_available():
            print("\r\033[2K", end="", flush=True)
    if error_box:
        raise error_box[0]
    if cancelled_by_user and cancellation_pending:
        return {
            "ok": False,
            "cancelled": True,
            "cancellation_pending": True,
            "error": "",
        }
    if cancelled_by_user and not result_box:
        return {"ok": False, "cancelled": True, "error": ""}
    return result_box


def command_gephi_layout(state: dict[str, Any], args: list[str]) -> None:
    request = " ".join(args).strip()
    if not request:
        print("Usage: /gephi-layout <layout request>")
        return
    result = execute_gephi_layout_with_status(request)
    if result.get("cancelled"):
        if result.get("cancellation_pending"):
            print(
                "ForceAtlas2 cancellation requested · Gephi is finishing in the "
                "background and the latest stable graph state remains available."
            )
        else:
            print("ForceAtlas2 cancelled · the latest stable graph state was retained.")
        record = result.get("record") or {}
        log_event(
            state,
            "gephi-layout-cancelled",
            f"Cancelled live Gephi layout edit {record.get('edit_id', '')}",
        )
        return
    if not result.get("ok"):
        print(f"Gephi layout edit failed: {result.get('error', 'unknown error')}")
        plan = result.get("plan") or {}
        for error in plan.get("errors") or []:
            print(f"- {error}")
        return
    render_gephi_layout_result(result)
    record = result.get("record") or {}
    log_event(
        state,
        "gephi-layout",
        f"Applied live Gephi layout edit {record.get('edit_id', '')}",
    )


def command_gephi_visualization_seed(
    state: dict[str, Any],
    args: list[str],
) -> None:
    request = " ".join(args).strip()
    seed = requested_gephi_visualization_seed(request)
    if seed is None and request.isdigit():
        seed = int(request)
    if seed is None:
        print("Usage: /gephi-visualization-seed <seed number>")
        return
    print(f"Loading and verifying Gephi visualization seed {seed}...")
    result = execute_live_gephi_visualization_seed(seed)
    if not result.get("ok"):
        print(
            f"Gephi visualization seed {seed} failed: "
            f"{result.get('error', 'unknown error')}"
        )
        return
    record = result.get("record") or {}
    verification = record.get("verification") or {}
    lines = [
        f"Seed: {seed}",
        f"Dataset: {record.get('dataset_key', '')} {record.get('variant', '')}",
        f"Nodes: {verification.get('node_count', 0)}",
        f"Edges: {verification.get('edge_count', 0)}",
        f"Layout: {verification.get('layout_actual', '')}",
        f"Verification: {verification.get('status', 'failed')}",
    ]
    body = "\n".join(lines)
    if RICH_AVAILABLE:
        console.print(
            Panel(
                body,
                title="Gephi Visualization Reproduced",
                border_style="green",
            )
        )
    else:
        print("Gephi Visualization Reproduced")
        print(body)
    log_event(
        state,
        "gephi-visualization-seed",
        f"Reproduced live Gephi visualization seed {seed}",
    )


def command_gephi_appearance(state: dict[str, Any], args: list[str]) -> None:
    request = " ".join(args).strip()
    if not request:
        print("Usage: /gephi-appearance <coloring request|undo coloring>")
        return
    print("Inspecting the live graph schema and applying a verified coloring plan...")
    result = execute_live_gephi_appearance_edit(request, use_llm=True)
    if not result.get("ok"):
        print(f"Gephi appearance edit failed: {result.get('error', 'unknown error')}")
        plan = result.get("plan") or {}
        if plan.get("errors"):
            for error in plan["errors"]:
                print(f"- {error}")
        return
    render_gephi_appearance_result(result)
    record = result.get("record") or {}
    log_event(
        state,
        "gephi-appearance",
        f"Applied live Gephi appearance edit {record.get('edit_id', '')}",
    )


def render_gephi_statistics_result(result: dict[str, Any]) -> None:
    record = result.get("record") or {}
    verification = record.get("verification") or {}
    command_result = record.get("command_result") or {}
    metric_values = command_result.get("metrics") or {}
    generated = {
        key: value
        for key, value in (record.get("generated_attributes") or {}).items()
        if value
    }
    lines = [
        "Metrics: " + ", ".join(record.get("metrics_requested") or []),
        "Result: "
        + (
            ", ".join(f"{key}={value}" for key, value in metric_values.items())
            if metric_values
            else "completed"
        ),
        "Generated attributes: "
        + (
            ", ".join(f"{key} -> {value}" for key, value in generated.items())
            if generated
            else "none"
        ),
        f"Verification: {verification.get('status', 'unknown')}",
    ]
    body = "\n".join(lines)
    if RICH_AVAILABLE:
        console.print(Panel(body, title="Gephi Statistics Ready", border_style="green"))
    else:
        print("Gephi Statistics Ready")
        print(body)


def render_gephi_node_size_result(result: dict[str, Any]) -> None:
    record = result.get("record") or {}
    verification = record.get("verification") or {}
    body = "\n".join(
        [
            f"Node size: {record.get('attribute', '')}",
            f"Range: {record.get('minimum_size', 0):g} - {record.get('maximum_size', 0):g}",
            f"Transform: {record.get('transform', '')}",
            f"Verified nodes: {verification.get('matched_nodes', 0)} / {verification.get('checked_nodes', 0)}",
            f"Verification: {verification.get('status', 'failed')}",
        ]
    )
    if RICH_AVAILABLE:
        console.print(Panel(body, title="Gephi Node Sizes Applied", border_style="green"))
    else:
        print("Gephi Node Sizes Applied")
        print(body)


def render_gephi_visualization_result(result: dict[str, Any]) -> None:
    record = result.get("record") or {}
    descriptor = record.get("descriptor") or {}
    verification = record.get("verification") or {}
    lines = [f"{key}: {value}" for key, value in descriptor.items()]
    lines.append(f"Verification: {verification.get('status', 'failed')}")
    body = "\n".join(lines)
    if RICH_AVAILABLE:
        console.print(Panel(body, title="Gephi Display Updated", border_style="green"))
    else:
        print("Gephi Display Updated")
        print(body)


def render_gephi_highest_degree_result(result: dict[str, Any]) -> None:
    record = result.get("record") or {}
    node = record.get("node") or {}
    attributes = node.get("attributes") or {}
    attribute_lines = [
        f"{key}: {compact_text(str(value), 90)}"
        for key, value in list(attributes.items())[:6]
        if value not in (None, "")
    ]
    lines = [
        f"Node: {node.get('label') or node.get('node_id', '')}",
        f"ID: {node.get('node_id', '')}",
        f"Total degree: {int(node.get('total_degree') or 0)}",
        "Selection: highlighted in Gephi",
        "Method: maximum total degree in the captured whole graph",
    ]
    if attribute_lines:
        lines.extend(["", "Captured attributes", *attribute_lines])
    body = "\n".join(lines)
    if RICH_AVAILABLE:
        console.print(
            Panel(body, title="Highest-Degree Node Selected", border_style="green")
        )
    else:
        print("Highest-Degree Node Selected")
        print(body)


def command_gephi_action(state: dict[str, Any], args: list[str]) -> None:
    request = " ".join(args).strip()
    if not request:
        print("Usage: /gephi-action <request>")
        return
    reconciliation = reconcile_active_gephi_session()
    session = reconciliation.get("session") or read_gephi_session() or {}
    snapshot = session.get("workspace_snapshot") or {}
    plan = build_gephi_action_plan(request, snapshot, use_llm=True)
    if not plan.get("valid"):
        print("The Gephi action plan could not be validated.")
        for error in plan.get("errors") or []:
            print(f"- {error}")
        return
    operation_ids = list(plan.get("operation_ids") or [])
    statistic_for_operation = {
        "run_modularity": "modularity",
        "run_pagerank": "pagerank",
        "run_clustering": "clustering",
        "run_graph_distance": "graph_distance",
    }
    metrics = [
        statistic_for_operation[operation]
        for operation in operation_ids
        if operation in statistic_for_operation
    ]
    statistics_result: dict[str, Any] | None = None
    if metrics:
        label = ", ".join(metrics)
        with ui_working(f"Running and verifying Gephi statistics: {label}..."):
            statistics_result = execute_live_gephi_statistics(
                metrics,
                request=request,
            )
        if not statistics_result.get("ok"):
            print(
                "Gephi statistics failed: "
                f"{statistics_result.get('error', 'unknown error')}"
            )
            return
        render_gephi_statistics_result(statistics_result)

    if "run_layout" in operation_ids:
        command_gephi_layout(state, [request])
    if {
        "apply_node_partition_color",
        "apply_appearance",
    } & set(operation_ids):
        appearance_request = (
            f"Color nodes by modularity class. User preferences: {request}"
            if "apply_node_partition_color" in operation_ids
            else request
        )
        command_gephi_appearance(state, [appearance_request])
    if "apply_node_size" in operation_ids:
        node_size_result = execute_live_gephi_node_size_edit(request)
        if not node_size_result.get("ok"):
            print(f"Gephi node-size edit failed: {node_size_result.get('error', 'unknown error')}")
            return
        render_gephi_node_size_result(node_size_result)
        record = node_size_result.get("record") or {}
        log_event(state, "gephi-node-size", f"Applied live Gephi node-size edit {record.get('edit_id', '')}")
    if "apply_visualization" in operation_ids:
        visualization_result = execute_live_gephi_visualization_edit(request)
        if not visualization_result.get("ok"):
            print(f"Gephi display edit failed: {visualization_result.get('error', 'unknown error')}")
            return
        render_gephi_visualization_result(visualization_result)
        record = visualization_result.get("record") or {}
        log_event(state, "gephi-visualization", f"Applied live Gephi display edit {record.get('edit_id', '')}")
    if "select_highest_degree_node" in operation_ids:
        highest_degree_result = execute_live_gephi_highest_degree_selection(request)
        if not highest_degree_result.get("ok"):
            print(
                "Gephi node selection failed: "
                f"{highest_degree_result.get('error', 'unknown error')}"
            )
            return
        render_gephi_highest_degree_result(highest_degree_result)
        record = highest_degree_result.get("record") or {}
        node = record.get("node") or {}
        log_event(
            state,
            "gephi-node-selection",
            f"Selected highest-degree node {node.get('node_id', '')} "
            f"with degree {node.get('total_degree', 0)}",
        )
    if {
        "summarize_graph",
        "summarize_selection",
        "compare_datasets",
    } & set(operation_ids):
        command_gephi_analyze(state, [request])
    elif metrics and not (
        {
            "run_layout",
            "apply_node_partition_color",
            "apply_appearance",
            "apply_node_size",
            "apply_visualization",
        }
        & set(operation_ids)
    ):
        log_event(
            state,
            "gephi-statistics",
            "Ran and verified Gephi statistics: " + ", ".join(metrics),
        )


def deterministic_gephi_answer_fallback(
    evidence_packet: dict[str, Any],
    unavailable_source: str,
) -> dict[str, Any] | None:
    """Answer factual Gephi follow-ups when the explanatory LLM is unavailable."""
    case_payload = evidence_packet.get("case_payload") or {}
    cross = case_payload.get("cross_session_evidence") or evidence_packet.get("cross_session_evidence") or {}
    comparison = cross.get("scientific_comparison") or {}
    if cross.get("enabled") and comparison.get("claims"):
        return {
            "answer": "\n".join(str(claim.get("claim") or "") for claim in comparison["claims"]),
            "evidence_used": ["paired captured-graph calculations"],
            "limitations": [comparison.get("boundary", ""), "The explanatory LLM was unavailable; this is the calculated comparison."],
            "confidence": 1.0,
        }
    latest_selection = (
        case_payload.get("latest_selection")
        or evidence_packet.get("latest_selection")
        or {}
    )
    selected_nodes = (
        latest_selection.get("selected_nodes")
        or case_payload.get("selected_nodes")
        or []
    )
    if selected_nodes:
        descriptions = []
        for node in selected_nodes[:5]:
            if not isinstance(node, dict):
                continue
            label = str(node.get("label") or node.get("node_id") or "Unknown node")
            node_id = str(node.get("node_id") or "")
            degree = int(node.get("degree_in_captured_graph") or 0)
            attributes = node.get("attributes") or {}
            attribute_text = ", ".join(
                f"{key}={compact_text(str(value), 55)}"
                for key, value in list(attributes.items())[:6]
                if value not in (None, "")
            )
            details = f"{label} ({node_id}) has total degree {degree}"
            if attribute_text:
                details += f"; captured attributes: {attribute_text}"
            descriptions.append(details + ".")
        if descriptions:
            return {
                "answer": " ".join(descriptions),
                "evidence_used": [
                    "current Gephi selection",
                    "captured node attributes",
                    "captured incident edges",
                ],
                "limitations": [
                    "The explanatory LLM was unavailable; this response contains "
                    "only deterministic facts from the captured Gephi state "
                    f"({compact_text(unavailable_source, 120)})."
                ],
                "confidence": 1.0,
            }
    dataset = case_payload.get("dataset") or evidence_packet.get("dataset") or {}
    node_count = dataset.get("node_count")
    edge_count = dataset.get("edge_count")
    if node_count is not None or edge_count is not None:
        return {
            "answer": (
                f"The captured graph contains {int(node_count or 0)} nodes and "
                f"{int(edge_count or 0)} edges. No selected-node attributes were "
                "available for a more specific deterministic answer."
            ),
            "evidence_used": ["captured Gephi graph summary"],
            "limitations": [
                "The explanatory LLM was unavailable, so no semantic inference "
                "was added."
            ],
            "confidence": 1.0,
        }
    return None


def command_gephi_analyze(state: dict[str, Any], args: list[str]) -> None:
    request_tokens: list[str] = []
    output: Path | None = None
    index = 0
    while index < len(args):
        if args[index] == "--output" and index + 1 < len(args):
            output = Path(args[index + 1]).expanduser()
            index += 2
            continue
        request_tokens.append(args[index])
        index += 1
    request = " ".join(request_tokens).strip()
    if not request:
        print("Usage: /gephi-analyze <request> [--output analysis.md]")
        return
    with ui_working("Reading the current Gephi state..."):
        reconciliation = reconcile_active_gephi_session()
        live_checkpoint = None
        live_readback = None
        if reconciliation.get("active") or read_active_gephi_session():
            live_readback = materialize_fresh_active_gephi_readback()
            if live_readback.get("ok") and live_readback.get("fresh"):
                session = live_readback.get("session")
            else:
                live_checkpoint = capture_live_gephi_checkpoint()
                if not live_checkpoint.get("ok"):
                    print(
                        "Could not read the current Gephi state: "
                        f"{live_checkpoint.get('error', '')}"
                    )
                    return
                session = live_checkpoint.get("session")
        else:
            session = reconciliation.get("session") or read_gephi_session()
    if not session:
        frame = build_task_frame(request, domain_hint="gephi")
        frame["explicit_apps"] = []
        decision = route_external_app_need(frame, gephi_session={})
        print("No Gephi session contains the evidence required for this analysis.")
        handle_semantic_external_app_route(state, request, decision)
        return
    frame = build_task_frame(request, domain_hint="gephi")
    frame["explicit_apps"] = []
    decision = route_external_app_need(frame, gephi_session=session)
    try:
        with ui_working("Checking graph evidence and computing comparable metrics..."):
            selection = build_cross_session_gephi_grounding_selection(
                session, request, read_gephi_history_sessions(),
                use_llm=True, auto_compute=True,
            )
    except ComparisonUnavailable as error:
        print(f"Comparison needs additional evidence: {error}")
        return
    persist_gephi_session_state(session)
    sufficiency = selection.get("evidence_sufficiency") or assess_gephi_grounding_sufficiency(
        selection
    )
    if sufficiency.get("status") == "insufficient":
        missing = sufficiency.get("missing_requirements") or []
        if "selection_state" in missing:
            print("No captured Gephi node selection is available for this request.")
        else:
            print("The captured Gephi evidence is insufficient for this request.")
        if missing:
            print("Missing evidence: " + ", ".join(str(item) for item in missing))
        print(
            sufficiency.get("recommended_next_work")
            or "Capture the missing Gephi evidence, then run the analysis again."
        )
        return
    transfer_plan = selection.get("transfer_plan") or {}
    historical_grounding_ready = bool(
        selection.get("cross_session")
        and (
            (selection.get("automatic_comparison") or {}).get("status") in {"ready", "partial"}
            or transfer_plan.get("ready")
            and not transfer_plan.get("requires_user_confirmation")
        )
    )
    if (
        decision.get("route") == "gephi"
        and decision.get("need") == "required"
        and not historical_grounding_ready
    ):
        handle_semantic_external_app_route(state, request, decision)
        return
    session_dir = Path(str(session.get("session_dir") or GEPHI_SESSION.parent))
    selection_path = session_dir / f"{selection['selection_id']}.json"
    selection_path.parent.mkdir(parents=True, exist_ok=True)
    selection_path.write_text(json.dumps(selection, indent=2), encoding="utf-8")
    try:
        evidence_packet = build_gephi_conversation_evidence(session, selection)
    except EvidencePackageBudgetError as error:
        print(
            "The current Gephi evidence is too large to prepare safely for "
            "this answer. The selection and full audit history were preserved."
        )
        print(f"Evidence packaging detail: {error}")
        print("Narrow the selected area or retry the question.")
        return
    cpc_ranking = (
        ((evidence_packet.get("case_payload") or {}).get("latest_selection") or {}).get(
            "selected_cpc_group_ranking"
        )
        or (evidence_packet.get("latest_selection") or {}).get(
            "selected_cpc_group_ranking"
        )
        or {}
    )
    evidence_packet_path = session_dir / (
        f"{selection['selection_id']}-conversation-evidence.json"
    )
    evidence_packet_path.write_text(
        json.dumps(evidence_packet, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with ui_working("Analyzing the grounded graph evidence..."):
        answer, answer_source = answer_gephi_question_with_claude(
            request,
            evidence_packet,
        )
    if not answer:
        if cpc_ranking.get("items"):
            answer = {
                "answer": (
                    "The selected cluster's CPC groups were filtered and ranked "
                    f"by {cpc_ranking.get('ranking_label', 'raw citation pairs')}."
                ),
                "evidence_used": ["latest selected CPC-group ranking"],
                "limitations": [
                    "The explanatory LLM response was unavailable; the table is "
                    "the deterministic result computed from captured node attributes."
                ],
                "confidence": 1.0,
            }
            answer_source = f"deterministic ranking fallback ({answer_source})"
        else:
            answer = deterministic_gephi_answer_fallback(
                evidence_packet,
                answer_source,
            )
            if not answer:
                print(f"Grounded Gephi answer unavailable: {answer_source}")
                return
            answer_source = f"deterministic captured-evidence fallback ({answer_source})"
    answer_id = str(selection["selection_id"]).replace("GS-", "GA-", 1)
    answer_record = {
        "answer_id": answer_id,
        "created_at": now(),
        "question": request,
        "answer": answer.get("answer"),
        "evidence_used": answer.get("evidence_used") or [],
        "limitations": answer.get("limitations") or [],
        "confidence": answer.get("confidence"),
        "selection_id": selection.get("selection_id"),
        "selected_observation_ids": selection.get("selected_observation_ids") or [],
        "raw_selected_node_ids": selection.get("raw_selected_node_ids") or [],
        "selected_node_ids": selection.get("selected_node_ids") or [],
        "node_type_filter": selection.get("node_type_filter") or {},
        "selected_cpc_group_ranking": cpc_ranking,
        "live_checkpoint_id": (
            live_checkpoint.get("checkpoint_id") if live_checkpoint else ""
        ),
        "live_readback_source": (
            live_readback.get("source") if live_readback else "finalized_session"
        ),
        "model_source": answer_source,
        "evidence_packet_path": str(evidence_packet_path),
    }
    answer_path = session_dir / f"{answer_id}.json"
    answer_record["answer_path"] = str(answer_path)
    answer_path.write_text(
        json.dumps(answer_record, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    answer_artifact = write_grounded_gephi_answer_artifact(
        session,
        selection,
        {**answer, "answer_id": answer_id},
        answer_id=answer_id,
        evidence_packet_path=evidence_packet_path,
        output=output,
    )
    answer_record["analysis_artifact_path"] = answer_artifact["output"]
    answer_record["reproduction_code_embedded"] = bool(
        answer_artifact.get("code_embedded")
    )
    answer_record["analysis_method"] = answer_artifact["method_summary"]
    selection_output = {}
    selection_artifacts = {}
    try:
        selection_output = build_gephi_selection_output(session, selection)
        if selection_output:
            selection_artifacts = write_selection_artifacts(
                selection_output, answer_artifact["output"],
                selection_id=selection["selection_id"],
                dataset_label=str((session.get("dataset") or {}).get("label") or "Current Gephi dataset"),
            )
            answer_record["selection_artifacts"] = selection_artifacts
    except (OSError, ValueError) as error:
        print(f"Selection table/figure export unavailable: {error}")
    answer_path.write_text(
        json.dumps(answer_record, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    session.setdefault("grounded_conversation", []).append(answer_record)
    session["grounded_conversation"] = session["grounded_conversation"][-30:]
    persist_gephi_session_state(session)
    log_event(
        state,
        "gephi-analyze",
        f"Selected {len(selection['selected_observation_ids'])} Gephi observations for: {request}",
    )
    render_grounded_gephi_answer(
        answer,
        basis=gephi_answer_grounding_basis(session, selection),
        artifact_path=answer_artifact["output"],
        method_summary=answer_artifact["method_summary"],
        selection_output=selection_output,
    )
    if selection_artifacts:
        if selection_artifacts.get("figure"):
            preview = append_terminal_figure(selection_artifacts["figure"], title="Selected region distributions")
            if preview["status"] != "sent":
                print(f"Selected region figure: {selection_artifacts['figure']}")
            if preview["status"] == "failed" or selection_artifacts.get("preview_error"):
                print("Inline preview unavailable: " + str(preview.get("reason") or selection_artifacts["preview_error"]))
        for key, label in (("node_data", "Node data"), ("neighbors", "Neighbor connections"), ("region_nodes", "Selected node data"), ("distributions", "Distribution counts")):
            if selection_artifacts.get(key):
                print(f"{label}: {selection_artifacts[key]}")
    if cpc_ranking:
        render_selected_cpc_group_ranking(cpc_ranking)
    if selection.get("automatic_comparison") or gephi_artifact_requested(request, output):
        supporting_output = None
        if output is not None:
            requested_path = Path(output)
            suffix = requested_path.suffix or ".md"
            supporting_output = requested_path.with_name(
                f"{requested_path.stem}-metrics{suffix}"
            )
        result = write_scoped_gephi_analysis(session, selection, supporting_output)
        print(f"Supporting metrics artifact: {result['output']}")
        artifacts = result.get("artifacts") or {}
        if artifacts:
            print("Comparison artifacts")
            print(f"- Metrics: {artifacts.get('metrics_csv', '')}")
            print(f"- Provenance: {artifacts.get('provenance', '')}")
            if artifacts.get("degree_distributions"):
                print(f"- Degree distributions: {artifacts['degree_distributions']}")
            chart_path = artifacts.get("comparison_chart")
            if chart_path:
                preview = append_terminal_figure(chart_path)
                if preview["status"] != "sent":
                    print(f"- Chart: {chart_path}")
                    if preview["status"] == "failed":
                        print(f"Inline preview unavailable: {preview['reason']}")


def command_gephi_grounding(state: dict[str, Any], args: list[str]) -> None:
    session = read_gephi_session()
    if not session:
        print("No Gephi session is available.")
        return
    if not args or args[0] in {"list", "inspect"}:
        task_state = session.get("task_state") or {}
        if task_state:
            print(
                "Task version: "
                f"{task_state.get('active_version_id', '')} · "
                f"facets={', '.join(task_state.get('active_facets') or []) or 'none'}"
            )
        rows = []
        for observation in session.get("semantic_observations") or []:
            rows.append(
                [
                    str(observation.get("observation_id") or ""),
                    str(observation.get("observation_type") or ""),
                    compact_text(
                        str(observation.get("observed_fact") or observation.get("claim") or ""),
                        72,
                    ),
                ]
            )
        print_compact_table(
            "Gephi Grounding Inspector",
            ["ID", "Type", "Observation"],
            rows,
        )
        corrections = session.get("grounding_corrections") or []
        if corrections:
            print("Corrections")
            for item in corrections:
                print(
                    f"- {item.get('correction_id')}: {item.get('target_type')} "
                    f"{item.get('target_id')} -> {item.get('action')}"
                )
        return
    if args[0] != "set" or len(args) < 4:
        print(
            "Usage: /gephi-grounding set "
            "<observation|context_component|insight> <target-id> "
            "<include|exclude|direct|contextual|unrelated|not_insight|confirmed_insight> [reason]"
        )
        return
    try:
        correction = record_gephi_grounding_correction(
            session,
            target_type=args[1],
            target_id=args[2],
            action=args[3],
            reason=" ".join(args[4:]),
        )
    except ValueError as error:
        print(error)
        return
    persist_gephi_session_state(session)
    log_event(
        state,
        "gephi-grounding-correction",
        f"{correction['target_type']} {correction['target_id']} -> {correction['action']}",
    )
    print(
        f"Recorded {correction['correction_id']}: "
        f"{correction['target_id']} -> {correction['action']}"
    )


def command_literature_review(
    state: dict[str, Any],
    args: list[str],
    *,
    request_analysis: dict[str, Any] | None = None,
    project_brief: dict[str, Any] | None = None,
    route_confirmed: bool = False,
) -> None:
    prompt = " ".join(args).strip()
    if not prompt:
        print("Usage: /literature-review <research topic or goal>")
        return
    if not (
        isinstance(request_analysis, dict)
        and request_analysis.get("source") == "project_brief_invitation"
    ):
        request_analysis = verify_literature_search_scope(prompt, request_analysis)
    previous_review = read_review_state()
    if previous_review and previous_review.get("session_status") == "active":
        finalize_literature_review_session(
            previous_review,
            "new_review_started",
            path=LIT_REVIEW_STATE,
        )
    review = initialize_review(
        prompt,
        search_request=request_analysis,
        allow_review_replacement=True,
        project_brief=project_brief,
    )
    show_literature_plan(review)
    print()
    query_index = review_search_query_setup(review)
    if query_index is None:
        print("Literature search setup cancelled; no browser was opened.")
        return
    source = choose_literature_search_source()
    if source is None:
        print("Literature search setup cancelled; no browser was opened.")
        return
    analysis = review_task_analysis(review, query_index, source)
    show_observed_search_proposal(source, analysis.get("suggested_url", ""), analysis.get("prefill_query", ""))
    if not route_confirmed and not confirm_action(
        "Open observed browser for this search?",
        default=True,
    ):
        context = {
            "id": len(state["literature_review_contexts"]) + 1,
            "path": str(LIT_REVIEW_STATE),
            "created_at": now(),
            "topic": review.get("topic", ""),
            "current_step": review.get("current_step", ""),
            "status": "initialized",
            "event_count": 0,
            "summary_lines": ["Literature review workflow initialized; first search not opened yet."],
        }
        state["literature_review_contexts"].append(context)
        log_event(state, "literature-review", f"Initialized literature review: {review.get('topic', '')}")
        print(f"Saved literature review state to {LIT_REVIEW_STATE}")
        return

    result = start_background_literature_search(
        review,
        analysis,
        source,
        query_index,
    )
    if not result["ok"]:
        print(result["error"])
        print(f"Saved literature review state to {LIT_REVIEW_STATE}")
        log_event(state, "literature-review", f"Initialized literature review but observation failed: {review.get('topic', '')}")
        return
    record_web_task(state, prompt, analysis, "literature-review-router", "observing")
    log_event(
        state,
        "literature-review",
        f"Started background literature search episode {result['episode']['id']}",
    )
    print("Observed browser is active.")
    print("- Click Finish search in the browser, or close it when this round is complete.")
    print("- You may continue using the CLI while the search remains open.")


def likely_literature_folder_request(prompt: str) -> bool:
    lower = " ".join(str(prompt or "").lower().split())
    corpus_signal = any(
        marker in lower
        for marker in {
            "papers in a folder",
            "papers in the folder",
            "pdfs in a folder",
            "pdfs in the folder",
            "related work in a folder",
            "literature in a folder",
            "local paper folder",
            "local pdf folder",
            "collected papers",
            "collected some papers",
            "collected a set of papers",
            "existing paper folder",
            "folder of papers",
            "folder of pdfs",
        }
    ) or bool(re.search(r"(?:^|\s)(?:[A-Za-z]:\\|~/|\./|\.\./|/)[^\n]*", str(prompt or "")))
    corpus_signal = corpus_signal or bool(
        re.search(
            r"(?i)\b(?:papers?|literature|related\s+work)\b.{0,180}"
            r"\b(?:`[^`]+`\s+)?(?:folder|directory)\b",
            str(prompt or ""),
        )
    )
    literature_signal = any(
        marker in lower
        for marker in {
            "literature review",
            "related work",
            "research gap",
            "review summary",
            "synthesis",
            "papers",
        }
    )
    return corpus_signal and literature_signal


def extract_literature_folder_path(prompt: str) -> Path:
    text = str(prompt or "")
    candidates: list[str] = []
    candidates.extend(re.findall(r"`([^`]+)`", text))
    candidates.extend(re.findall(r"[\"']([^\"']+)[\"']", text))
    path_match = re.search(
        r"(?i)(?:folder|directory)\s*(?:at|in|from|:|=)?\s*"
        r"((?:[A-Za-z]:\\|~/|\./|\.\./|/)[^,;\n]+)",
        text,
    )
    if path_match:
        candidates.append(path_match.group(1))
    for candidate in candidates:
        cleaned = candidate.strip().strip(".,;:()[]{}")
        path = Path(cleaned).expanduser()
        if path.exists() or any(separator in cleaned for separator in ("/", "\\")):
            return path
    return DEFAULT_LITERATURE_CORPUS_DIR


def _corpus_category_prompt(
    review: dict[str, Any],
    paper_ids: list[str] | None = None,
) -> bool:
    if not interactive_available():
        return True
    all_papers = current_review_papers(review)
    requested_ids = {str(value) for value in paper_ids or [] if value}
    organization_papers = [
        paper
        for paper in all_papers
        if (
            str(paper.get("id") or "") in requested_ids
            if paper_ids is not None
            else str(paper.get("status") or "") == "cite"
        )
    ]
    if not organization_papers:
        return True
    identity_repaired = False
    for paper in organization_papers:
        local_path = Path(str(paper.get("local_pdf_path") or "")).expanduser()
        if local_path.is_file():
            identity_repaired = (
                refresh_local_pdf_identity(paper, local_path)
                or identity_repaired
            )
    if identity_repaired:
        write_review_state(review)
    papers_by_id = {
        str(paper.get("id") or ""): paper
        for paper in organization_papers
        if str(paper.get("id") or "")
    }
    requested_themes = [
        str(item.get("name") or "").strip()
        for item in review.get("requested_synthesis_themes", []) or []
        if isinstance(item, dict) and str(item.get("name") or "").strip()
    ]
    gap_targets = [
        str(item.get("statement") or item.get("facet") or "").strip()
        for item in review.get("research_gap_targets", []) or []
        if isinstance(item, dict)
        and str(item.get("statement") or item.get("facet") or "").strip()
    ]
    contribution = dict(review.get("current_contribution") or {})
    contribution_parts = [
        str(contribution.get("artifact") or "").strip(),
        *[
            str(value).strip()
            for value in contribution.get("capabilities", []) or []
            if str(value).strip()
        ],
    ]
    automatic_instruction = (
        "Organize the supported papers into a coherent Related Work structure. "
        "Prefer the user's requested themes and gap framing when supplied; otherwise "
        "infer the organizing argument from the user's annotations and relationships "
        "among the papers, without requiring an explicit argument goal. Aim for no "
        "more than 4 subsections whenever possible; use fewer when appropriate. "
        "Keep all substantive themes grounded in the annotations."
    )
    existing_sections = [
        {
            "name": str(item.get("name") or "").strip(),
            "focus": str(item.get("focus") or "").strip(),
            "paper_ids": [
                str(paper_id)
                for paper_id in item.get("paper_ids", []) or []
                if str(paper_id) in papers_by_id
            ],
        }
        for item in review.get("synthesis_categories", []) or []
        if isinstance(item, dict) and str(item.get("name") or "").strip()
    ]
    if existing_sections:
        automatic_instruction += (
            " A previously confirmed organization is available as draft context. "
            "Reassess it for the current citation range rather than assuming it is "
            "still confirmed: "
            + json.dumps(existing_sections, ensure_ascii=False)
            + "."
        )
    if requested_themes:
        automatic_instruction += (
            " Requested themes: " + "; ".join(requested_themes) + "."
        )
    if gap_targets:
        automatic_instruction += (
            " Proposed research gaps to assess: " + "; ".join(gap_targets) + "."
        )
    if any(contribution_parts):
        automatic_instruction += " Current contribution: " + "; ".join(
            value for value in contribution_parts if value
        ) + "."
    choice = choose_action(
        "How should this related work be organized?",
        [
            ("Define related-work sections now", "define"),
            ("Let the system organize these papers", "infer"),
        ],
        default="infer",
    )
    if choice == "define":
        instruction = prompt_text(
            "Describe the section themes, order, comparisons, and any paper grouping in natural language"
        )
        if not instruction:
            print(
                "No organization instructions were provided; "
                "the review was not changed."
            )
            return False
        organization_source = "user_natural_language_confirmed"
    else:
        instruction = automatic_instruction
        organization_source = "llm_inferred_confirmed"

    while instruction:
        with ui_working("Interpreting the requested Related Work structure..."):
            plan, source = analyze_literature_organization_with_claude(
                instruction,
                organization_papers,
            )
        if not plan:
            print(f"The section instructions could not be interpreted: {source}")
            failure_choice = choose_action(
                "How should the organization step continue?",
                [
                    ("Revise my organization instructions", "revise"),
                    ("Retry system organization", "infer"),
                    ("Cancel without generating", "cancel"),
                ],
                default="revise",
            )
            if failure_choice == "revise":
                instruction = prompt_text(
                    "Describe the revised Related Work organization in natural language",
                    default="",
                )
                organization_source = "user_natural_language_confirmed"
                continue
            if failure_choice == "infer":
                instruction = automatic_instruction
                organization_source = "llm_inferred_confirmed"
                continue
            print("Related Work generation was cancelled before organization.")
            return False
        print_related_work_structure(plan, papers_by_id)
        rationale = str(plan.get("rationale") or "").strip()
        confirmation = choose_action(
            "Is this the structure you expected?",
            [
                ("Confirm and generate", "confirm"),
                ("Revise my organization instructions", "revise"),
                ("Let the system organize these papers", "infer"),
                ("Cancel without generating", "cancel"),
            ],
            default="confirm",
        )
        if confirmation == "confirm":
            assignments = apply_literature_section_plan(
                review,
                list(plan.get("sections") or []),
                instruction=instruction,
                rationale=rationale,
                source=organization_source,
            )
            if not assignments:
                print("The proposed structure was invalid and was not saved.")
                return False
            print("Related Work structure confirmed; generating now.")
            return True
        if confirmation == "revise":
            instruction = prompt_text(
                "Describe the revised Related Work organization in natural language",
                default=(
                    ""
                    if organization_source == "llm_inferred_confirmed"
                    else instruction
                ),
            )
            organization_source = "user_natural_language_confirmed"
            continue
        if confirmation == "infer":
            instruction = automatic_instruction
            organization_source = "llm_inferred_confirmed"
            continue
        print("Related Work generation was cancelled before organization.")
        return False
    return False


def _choose_corpus_citations(review: dict[str, Any]) -> bool:
    candidates = [
        paper
        for paper in current_review_papers(review)
        if any(
            annotation_quality_assessment(annotation).get("usable_page_evidence")
            for annotation in paper.get("annotations", []) or []
            if isinstance(annotation, dict)
        )
    ]
    if not candidates:
        return False
    choices = [
        (
            f"{paper.get('id')} · "
            f"{compact_text(str(paper.get('title') or ''), 72)}",
            str(paper.get("id") or ""),
        )
        for paper in candidates
    ]
    defaults = [
        str(paper.get("id") or "")
        for paper in candidates
        if str(paper.get("status") or "") == "cite"
    ]
    while True:
        selected = choose_many_with_arrows(
            "Which annotated papers should the synthesis cite?",
            choices,
            default_values=defaults,
        )
        if selected:
            break
        if confirm_action(
            "No papers are selected. Keep the current citation range and return?",
            default=True,
        ):
            retained = synthesis_citation_range_paper_ids(review)
            if retained:
                print("Citation range unchanged: " + ", ".join(retained) + ".")
            else:
                print(
                    "Citation selection cancelled; no paper statuses were changed. "
                    "Run /literature-citations to choose again."
                )
            return False
        print("Reopening the citation selector.")
    apply_corpus_citation_decisions(review, selected)
    print(f"Synthesis citation range saved: {', '.join(selected)}.")
    return True


def command_literature_citations(
    state: dict[str, Any],
    args: list[str],
) -> None:
    """Reopen the annotated-paper citation-range selector."""
    review = load_literature_review_or_warn()
    if not review:
        return
    if not _choose_corpus_citations(review):
        return
    selected = synthesis_citation_range_paper_ids(review)
    for episode in reversed(review.get("episodes", []) or []):
        if str(episode.get("judgment_followup_status") or "") != "deferred":
            continue
        episode["judgment_followup_status"] = "completed"
        episode["judgment_followup_completed_at"] = now()
        episode["judgment_followup_cited_paper_ids"] = selected
        episode["updated_at"] = now()
        break
    write_review_state(review)
    log_event(
        state,
        "literature-citation-range-updated",
        "Updated synthesis citation range: " + ", ".join(selected),
    )
    if str(review.get("workflow_origin") or "") == "corpus_first":
        _continue_after_citation_range(state, review)


def _continue_after_citation_range(
    state: dict[str, Any],
    review: dict[str, Any],
) -> dict[str, Any]:
    """Assess the confirmed range and immediately offer its next workflow step."""
    with ui_working(
        "Determining whether the selected evidence is sufficient for final synthesis..."
    ):
        assessment = assess_literature_corpus(review)
    recommendation = show_next_step(review)
    if (
        interactive_available()
        and str(recommendation.get("step") or "") == "synthesis"
        and confirm_action("Write synthesis now?", default=True)
    ):
        command_literature_synthesis(state, [])
    return assessment


def continue_corpus_first_workflow(
    state: dict[str, Any],
    review: dict[str, Any],
) -> dict[str, Any]:
    assessment = assess_literature_corpus(review)
    show_literature_corpus_assessment(review, assessment)
    if not interactive_available():
        return assessment
    step = str(assessment.get("next_step") or "")
    if step == "search":
        if confirm_action("Search for additional papers to strengthen this folder corpus?", default=True):
            command_literature_search(state, [])
    elif step == "zotero_or_pdf":
        if confirm_action("Continue to Zotero for close reading and evidence comments?", default=True):
            command_literature_observe_zotero_live(state, [])
    elif step == "citation_decisions":
        if _choose_corpus_citations(review):
            assessment = _continue_after_citation_range(state, review)
    elif step == "organize_corpus":
        if confirm_action(
            "Review the synthesis plan before organizing the Related Work?",
            default=True,
        ):
            command_literature_synthesis(state, [])
    elif step == "synthesis" and confirm_action("Write synthesis now?", default=True):
        command_literature_synthesis(state, [])
    return assessment


def command_literature_folder(
    state: dict[str, Any],
    args: list[str],
    *,
    prompt_override: str = "",
) -> None:
    prompt = " ".join(args).strip() or str(prompt_override or "").strip()
    explicit_folder = Path(args[0]).expanduser() if args else None
    folder = (
        explicit_folder
        if explicit_folder is not None
        and (explicit_folder.exists() or any(separator in args[0] for separator in ("/", "\\")))
        else extract_literature_folder_path(prompt)
    )
    folder.mkdir(parents=True, exist_ok=True)
    previous_review = read_review_state()
    if previous_review and previous_review.get("session_status") == "active":
        finalize_literature_review_session(previous_review, "new_review_started", path=LIT_REVIEW_STATE)
    request_analysis = verify_literature_search_scope(prompt)
    deterministic_framing = extract_corpus_request_framing(
        prompt,
        folder_path=str(folder),
    )
    with ui_working("Interpreting the Related Work task and proposed contribution..."):
        llm_framing, _framing_source = analyze_corpus_task_framing_with_claude(
            prompt,
            folder_path=str(folder),
        )
    corpus_framing = dict(deterministic_framing)
    if llm_framing and float(llm_framing.get("confidence") or 0.0) >= 0.55:
        corpus_framing.update(llm_framing)
    if corpus_framing.get("literature_scope"):
        request_analysis["topic"] = " and ".join(corpus_framing["literature_scope"])
        request_analysis["scope_facets"] = list(corpus_framing["literature_scope"])
    review = initialize_review(
        prompt,
        search_request=request_analysis,
        allow_review_replacement=True,
    )
    review["workflow_origin"] = "corpus_first"
    proposed_gaps = [
        " ".join(str(value or "").split()).strip(" ,.;:")
        for value in corpus_framing.get("proposed_gaps", []) or []
        if str(value or "").strip()
    ]
    if proposed_gaps:
        review["research_gap_targets"] = [
            {
                "target_id": f"RG-{index:03d}",
                "statement": statement,
                "facet": statement,
                "source_basis": "explicit_user_prompt",
                "epistemic_status": "proposed_gap",
            }
            for index, statement in enumerate(proposed_gaps, start=1)
        ]
    requested_themes = [
        " ".join(str(value or "").split()).strip(" ,.;:")
        for value in corpus_framing.get("requested_themes", []) or []
        if str(value or "").strip()
    ]
    if requested_themes:
        review["requested_synthesis_themes"] = [
            {
                "theme_id": f"UT-{index:03d}",
                "name": name,
                "source_basis": "explicit_user_prompt",
                "priority": "required",
            }
            for index, name in enumerate(requested_themes, start=1)
        ]
    corpus_task_frame = build_task_frame(prompt, domain_hint="literature_review")
    research_gap_facets = [
        str(item.get("facet") or "")
        for item in review.get("research_gap_targets", []) or []
        if isinstance(item, dict) and str(item.get("facet") or "")
    ]
    corpus_task_frame.update(
        {
            "intent": str(corpus_framing.get("intent") or "synthesize"),
            "stage": "corpus_assessment",
            "desired_output": str(
                corpus_framing.get("desired_output") or "Related Work section"
            ),
            "workflow_origin": "corpus_first",
            "source": dict(
                corpus_framing.get("source")
                or {"type": "local_folder", "path": str(folder)}
            ),
            "literature_scope": list(
                corpus_framing.get("literature_scope")
                or review.get("literature_scope")
                or []
            ),
            "current_contribution": dict(
                corpus_framing.get("current_contribution")
                or review.get("current_contribution")
                or {}
            ),
            "required_operations": [
                "inspect_local_corpus",
                "assess_evidence_gaps",
                "synthesize_sources",
            ],
            "required_evidence": list(
                corpus_framing.get("required_evidence")
                or [
                    "paper_judgments",
                    "page_annotations",
                    "researcher_interpretations",
                ]
            ),
            "research_gap_targets": research_gap_facets,
        }
    )
    corpus_scope = list(corpus_task_frame.get("literature_scope") or [])
    corpus_task_frame["scope_facets"] = list(
        dict.fromkeys(
            [
                *(corpus_scope or corpus_task_frame.get("scope_facets", [])),
                *research_gap_facets,
            ]
        )
    )[:8]
    corpus_task_frame["positive_constraints"] = list(
        dict.fromkeys([*corpus_scope, *research_gap_facets])
    )[:8]
    review["task_state"] = evolve_task_state(
        review.get("task_state"),
        corpus_task_frame,
        case_id=f"literature:{review.get('review_id', '')}",
    )
    review["search_task_frame"] = corpus_task_frame
    review["workflow_origin"] = "corpus_first"
    review["source"] = dict(corpus_task_frame["source"])
    review["literature_scope"] = list(corpus_task_frame["literature_scope"])
    review["current_contribution"] = dict(corpus_task_frame["current_contribution"])
    corpus = index_literature_corpus(review, folder)
    show_literature_plan(review)
    if not corpus.get("pdf_count"):
        ui_warning(
            f"No PDF files were found in {display_path(folder)}. Add papers there, "
            "or continue with literature search."
        )
    else:
        print(
            f"Indexed {len(corpus.get('paper_ids') or [])} unique paper(s) from "
            f"{corpus.get('pdf_count', 0)} PDF file(s)."
        )
        if corpus.get("saved_annotations_imported"):
            print(
                f"Read back {corpus.get('saved_annotations_imported')} saved PDF annotation(s)."
            )
    assessment = continue_corpus_first_workflow(state, review)
    log_event(
        state,
        "literature-folder",
        f"Indexed {corpus.get('pdf_count', 0)} PDFs; next={assessment.get('next_step')}",
    )


def choose_literature_search_source() -> str | None:
    if not interactive_available():
        return "google_scholar"
    selected = choose_action(
        "Search source",
        [
            ("Google Scholar (default)", "google_scholar"),
            ("Semantic Scholar", "semantic_scholar"),
            ("Cancel", "cancel"),
        ],
        default="google_scholar",
    )
    if selected == "cancel":
        return None
    return selected or "google_scholar"


def review_search_query_setup(review: dict[str, Any]) -> int | None:
    while True:
        queries = list(review.get("search_queries", []))
        query_checks = []
        if queries:
            query_checks = availability_checks_for_queries(
                queries,
                review,
                timeout=4.0,
                source="google_scholar",
                progress_label="Checking queries",
                total_timeout_seconds=8.0,
            )
            ordered_queries = order_queries_by_availability(queries, query_checks)
            if ordered_queries != queries:
                queries = ordered_queries
                update_review_queries(review, queries)
                reasoning_by_query = {
                    str(item.get("query") or ""): item
                    for item in review.get("search_query_reasoning", []) or []
                    if isinstance(item, dict)
                }
                review["search_query_reasoning"] = [
                    reasoning_by_query[query]
                    for query in queries
                    if query in reasoning_by_query
                ]
            write_review_state(review)
        show_availability = any(
            isinstance(check.get("count"), int)
            for check in query_checks
            if isinstance(check, dict)
        )
        if query_checks and not show_availability:
            ui_warning(
                "Query availability is temporarily unavailable; review the full "
                "query wording before choosing."
            )
        if RICH_AVAILABLE:
            table = Table(show_header=True, header_style="bold magenta", box=None, pad_edge=False)
            table.add_column("#", justify="right", width=3)
            table.add_column("Search query", overflow="fold")
            if show_availability:
                table.add_column("Available", justify="right", width=24, no_wrap=True)
            for index, query in enumerate(queries, start=1):
                row = [str(index), str(query)]
                if show_availability:
                    row.append(query_count_label(str(query), query_checks))
                table.add_row(*row)
            console.print(Panel(table, title="Search Query Review", border_style="magenta"))
        else:
            print(section_title("Search Query Review", "35;1"))
            for index, query in enumerate(queries, start=1):
                print(f"  {color_text(str(index).rjust(2), '1')}  {query}")
                if show_availability:
                    print(
                        "      "
                        + color_text(
                            query_count_label(str(query), query_checks),
                            "2",
                        )
                    )
        expansions = suggested_query_expansions(review.get("topic", ""))
        if expansions:
            if RICH_AVAILABLE:
                expansion_table = Table(show_header=True, header_style="bold green", box=None, pad_edge=False)
                expansion_table.add_column("#", justify="right", width=3)
                expansion_table.add_column("Optional related term", overflow="fold")
                for index, term in enumerate(expansions, start=1):
                    expansion_table.add_row(str(index), str(term))
                console.print(expansion_table)
            else:
                print_compact_table(
                    "Optional Terms",
                    ["#", "Term"],
                    [[str(index), str(term)] for index, term in enumerate(expansions, start=1)],
                    "32;1",
                )
        if not interactive_available():
            return 0
        choice = choose_action(
            "Choose how to proceed before opening Scholar",
            [
                (f"Open query 1" + (query_count_suffix(queries[0], query_checks) if queries else ""), "open-1"),
                ("Choose another query", "choose"),
                ("Edit one query", "edit"),
                ("Replace all queries", "replace"),
                ("Add optional related terms", "expand"),
                ("Cancel", "cancel"),
            ],
            default="open-1",
        )
        if choice in {None, "cancel"}:
            return None
        if choice in {"open-1", "1", "open"}:
            return 0
        if choice == "choose":
            query_choices = [
                (f"{index}. {query}{query_count_suffix(str(query), query_checks)}", str(index))
                for index, query in enumerate(queries, start=1)
            ]
            query_choices.append(("Cancel", "cancel"))
            selected_choice = choose_action("Which query should I open?", query_choices, default="1")
            if selected_choice and selected_choice.isdigit() and 1 <= int(selected_choice) <= len(queries):
                return int(selected_choice) - 1
            continue
        if choice == "edit":
            selected = prompt_text("Query number to edit", default="1")
            if not selected.isdigit() or not (1 <= int(selected) <= len(review.get("search_queries", []))):
                print("Invalid query number.")
                continue
            index = int(selected) - 1
            current = review["search_queries"][index]
            revised = prompt_text("Revised query", default=current)
            if revised:
                queries = list(review.get("search_queries", []))
                queries[index] = revised
                update_review_queries(review, queries)
                write_review_state(review)
            continue
        if choice == "replace":
            print("Enter one query per line. Submit an empty line when done.")
            queries = []
            while True:
                line = input(f"query {len(queries) + 1}> ").strip()
                if not line:
                    break
                queries.append(line)
            if queries:
                update_review_queries(review, queries)
                write_review_state(review)
            continue
        if choice == "expand":
            if not expansions:
                print("No optional expansion terms available.")
                continue
            selected = prompt_text("Expansion numbers or terms, comma-separated")
            terms = []
            for item in selected.split(","):
                item = item.strip()
                if item.isdigit() and 1 <= int(item) <= len(expansions):
                    terms.append(expansions[int(item) - 1])
                elif item:
                    terms.append(item)
            if terms:
                from literature.literature_review import add_query_expansions

                add_query_expansions(review, terms)
                write_review_state(review)
            continue
        print("Unknown choice.")


def confirm_observed_paper_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not candidates:
        print("No clean candidate paper pages were extracted from this browser session.")
        return []
    render_candidate_papers(candidates)
    if not interactive_available():
        return candidates
    choice = choose_action(
        "Add these candidate papers to review memory?",
        [
            ("Add all", "all"),
            ("Choose some", "choose"),
            ("Reject all", "reject"),
        ],
        default="choose",
    )
    if choice == "all":
        return candidates
    if choice == "reject":
        return []
    selected = prompt_text("Candidate numbers to add, comma-separated", default="")
    indexes = set()
    for item in selected.split(","):
        item = item.strip()
        if item.isdigit() and 1 <= int(item) <= len(candidates):
            indexes.add(int(item) - 1)
    return [candidate for index, candidate in enumerate(candidates) if index in indexes]


def candidate_source_label(candidate: dict[str, Any]) -> str:
    url = str(candidate.get("url") or "")
    host = urlparse(url).netloc.replace("www.", "") if url else ""
    if candidate.get("view_type") == "pdf" or "pdf-viewed" in candidate.get("tags", []):
        return f"PDF · {host}" if host else "PDF"
    return host or "web"


def compact_candidate_url(url: str, limit: int = 72) -> str:
    if not url:
        return ""
    parsed = urlparse(url)
    host = parsed.netloc.replace("www.", "")
    path = parsed.path.rstrip("/")
    if parsed.query:
        path = f"{path}?{parsed.query}"
    label = f"{host}{path}"
    return compact_text(label, limit)


def render_candidate_papers(candidates: list[dict[str, Any]]) -> None:
    print("Candidate papers extracted from the observed browser session:")
    if RICH_AVAILABLE:
        table = Table(show_header=True, header_style="bold cyan", box=None, pad_edge=False)
        table.add_column("#", justify="right", width=3)
        table.add_column("Source", width=22, no_wrap=True)
        table.add_column("Title", overflow="fold")
        table.add_column("URL", style="dim", overflow="fold")
        for index, candidate in enumerate(candidates, start=1):
            table.add_row(
                str(index),
                candidate_source_label(candidate),
                str(candidate.get("title") or ""),
                compact_candidate_url(str(candidate.get("url") or ""), 90),
            )
        console.print(table)
        return
    for index, candidate in enumerate(candidates, start=1):
        source = candidate_source_label(candidate)
        title = compact_text(str(candidate.get("title") or ""), 110)
        url = compact_candidate_url(str(candidate.get("url") or ""), 92)
        print(f"{index:>2}. [{source}] {title}")
        if url:
            print(f"    {url}")


def literature_filter_stats_from_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    latest_by_url: dict[str, dict[str, Any]] = {}
    for event in events:
        if event.get("type") != "literature_review_filter_stats":
            continue
        url = str(event.get("href") or event.get("url") or "")
        if url:
            latest_by_url[url] = event
    total = 0
    queueable = 0
    hidden = 0
    direct_pdf = 0
    resolvable = 0
    checking = 0
    unresolved = 0
    confirmed_unavailable = 0
    pages = 0
    for event in latest_by_url.values():
        event_total = event.get("total_count")
        event_queueable = event.get("queueable_count")
        event_hidden = event.get("hidden_count")
        if not isinstance(event_total, int) or not isinstance(event_queueable, int):
            continue
        total += event_total
        queueable += event_queueable
        hidden += int(event_hidden) if isinstance(event_hidden, int) else max(0, event_total - event_queueable)
        direct_pdf += int(event.get("direct_pdf_count") or 0)
        resolvable += int(event.get("resolvable_count") or 0)
        checking += int(event.get("checking_count") or 0)
        unresolved += int(event.get("unresolved_count") or 0)
        confirmed_unavailable += int(
            event.get("confirmed_unavailable_count") or 0
        )
        pages += 1
    return {
        "pages": pages,
        "total": total,
        "queueable": queueable,
        "hidden": hidden,
        "direct_pdf": direct_pdf,
        "resolvable": resolvable,
        "checking": checking,
        "unresolved": unresolved,
        "confirmed_unavailable": confirmed_unavailable,
    }


def import_literature_search_results(
    review: dict[str, Any],
    web_events: list[dict[str, Any]],
    search_session: dict[str, Any] | None = None,
    allow_post_session_confirmation: bool = True,
) -> dict[str, Any]:
    synchronous_decisions = extract_review_decisions_from_web_events(web_events)
    candidate_papers = extract_candidate_papers_from_web_events(web_events)
    filter_stats = literature_filter_stats_from_events(web_events)
    pdf_capture_events = [
        event
        for event in web_events
        if event.get("type") == "literature_pdf_capture"
    ]
    pdf_capture_stats = {
        "attempted": len(pdf_capture_events),
        "captured": sum(
            1 for event in pdf_capture_events if event.get("status") == "captured"
        ),
    }
    if synchronous_decisions:
        observed_papers = import_web_observed_papers(review, events=web_events, candidates=synchronous_decisions, search_session=search_session)
        unique_count = len(observed_papers.get("paper_ids", []) or [])
        print(
            "Browser queue applied: "
            f"{len(synchronous_decisions)} selected entries -> {unique_count} unique paper(s) "
            f"({observed_papers.get('created', 0)} new, "
            f"{observed_papers.get('updated', 0)} matched existing/duplicate)."
        )
        if pdf_capture_stats["attempted"]:
            selected_urls = {
                str(item.get("url") or item.get("href") or "").split("#", 1)[0]
                for item in synchronous_decisions
            }
            freshly_captured_urls = {
                str(event.get("href") or "").split("#", 1)[0]
                for event in pdf_capture_events
                if event.get("status") == "captured"
                and str(event.get("local_pdf_path") or "").strip()
                and Path(str(event.get("local_pdf_path"))).is_file()
            }
            ready_count = len(selected_urls & freshly_captured_urls)
            print(
                "Browser PDF capture: "
                f"{ready_count}/{unique_count} unique paper(s) freshly saved this search; "
                "historical local files are excluded from this count."
            )
        return {
            "candidate_count": len(candidate_papers),
            "decision_count": len(synchronous_decisions),
            "observed": observed_papers,
            "mode": "synchronous",
            "filter_stats": filter_stats,
            "pdf_capture_stats": pdf_capture_stats,
        }
    selected_papers = (
        confirm_observed_paper_candidates(candidate_papers)
        if allow_post_session_confirmation
        else []
    )
    observed_papers = import_web_observed_papers(review, events=web_events, candidates=selected_papers, search_session=search_session)
    return {
        "candidate_count": len(candidate_papers),
        "decision_count": 0,
        "observed": observed_papers,
        "mode": "post_session_confirmation",
        "filter_stats": filter_stats,
        "pdf_capture_stats": pdf_capture_stats,
    }


def prepare_browser_papers_for_zotero(
    state: dict[str, Any],
    review: dict[str, Any],
    import_result: dict[str, Any],
) -> dict[str, Any] | None:
    if import_result.get("mode") != "synchronous":
        return
    paper_ids = list(
        dict.fromkeys(
            str(paper_id)
            for paper_id in (import_result.get("observed") or {}).get("paper_ids", [])
            if paper_id
        )
    )
    if not paper_ids:
        return None
    print()
    print("Preparing local PDFs for papers selected in the browser...")
    return command_literature_send_to_zotero(
        state,
        paper_ids,
        defer_import=True,
        source="browser_search",
        review_override=review,
    )


def start_background_literature_search(
    review: dict[str, Any],
    analysis: dict[str, Any],
    source: str,
    query_index: int,
) -> dict[str, Any]:
    result = start_observed_target_background(
        str(analysis.get("suggested_url") or analysis.get("prefill_query") or ""),
        LATEST_WEB_SESSION,
        analysis,
        "literature-review-router",
        literature_review_mode=True,
        quiet=True,
    )
    if not result.get("ok"):
        return result
    episode = start_literature_episode(
        review,
        "search",
        {
            "source": source,
            "query_index": int(query_index),
            "query": str(analysis.get("prefill_query") or ""),
            "task_analysis": analysis,
            "web_session_id": result.get("session_id"),
            "session_path": result.get("session_path"),
            "completion_path": result.get("completion_path"),
            "worker_log_path": result.get("log_path"),
            "worker_pid": result.get("pid"),
            "processed": False,
        },
        path=LIT_REVIEW_STATE,
    )
    return {**result, "episode": episode}


def process_id_running(pid: Any) -> bool:
    return pid_running(pid)


def reconcile_literature_search_episodes(
    state: dict[str, Any],
    review: dict[str, Any],
    *,
    stream_output: bool = False,
) -> list[str]:
    messages: list[str] = []
    for episode in list(active_literature_episodes(review, "search")):
        completion_path = Path(str(episode.get("completion_path") or ""))
        completion: dict[str, Any] | None = None
        if completion_path.exists():
            try:
                completion = json.loads(completion_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
        if completion is None:
            try:
                started_at = datetime.fromisoformat(str(episode.get("started_at") or ""))
            except ValueError:
                started_at = datetime.now()
            if (
                datetime.now() - started_at <= timedelta(seconds=8)
                or process_id_running(episode.get("worker_pid"))
            ):
                continue
            session_path = Path(str(episode.get("session_path") or ""))
            if not session_path.exists() or session_path.stat().st_size == 0:
                finalize_literature_episode(
                    review,
                    str(episode.get("id") or ""),
                    "worker_orphaned",
                    {"outcome_status": "orphaned", "processed": True},
                    path=LIT_REVIEW_STATE,
                )
                messages.append(
                    f"Search episode {episode.get('id')} became orphaned; no browser events were recoverable."
                )
                continue
            completion = {
                "ok": True,
                "session_id": episode.get("web_session_id"),
                "session_path": str(session_path),
                "interrupted": True,
            }
        if not completion.get("ok"):
            observer_error = compact_text(
                str(completion.get("error") or "Unknown browser observer error"),
                240,
            )
            finalize_literature_episode(
                review,
                str(episode.get("id") or ""),
                "observer_failed",
                {"error": observer_error},
                path=LIT_REVIEW_STATE,
            )
            messages.append(
                f"Browser observation failed: {observer_error}"
            )
            continue
        session_path = Path(
            str(completion.get("session_path") or episode.get("session_path") or "")
        )
        web_events = read_jsonl(session_path)
        before_count = len(state.get("web_contexts", []))
        command_web_context(state, [str(session_path), "--silent"])
        web_context = (
            state["web_contexts"][-1]
            if len(state.get("web_contexts", [])) > before_count
            else {
                "event_count": len(web_events),
                "last_url": completion.get("url"),
                "summary_lines": [],
            }
        )
        search_session = record_search_session(
            review,
            web_context,
            query_index=int(episode.get("query_index") or 0),
            path=LIT_REVIEW_STATE,
        )
        search_session["source"] = episode.get("source")
        if episode.get("round_number"):
            round_number = int(episode["round_number"])
            search_session["round"] = round_number
            search_session["round_label"] = (
                "second-round follow-up"
                if round_number == 2
                else f"round {round_number} follow-up"
            )
            search_session["query"] = str(episode.get("query") or search_session.get("query") or "")
            review["current_search_round"] = round_number
            review["current_step"] = "review_followup_search_results"
        search_session["session_id"] = completion.get("session_id")
        search_session["session_path"] = str(session_path)
        search_session["episode_id"] = episode.get("id")
        append_review_interaction_events(
            review,
            web_events,
            source="web",
            session_id=str(completion.get("session_id") or ""),
        )
        completion_output = io.StringIO()
        output_context = (
            contextlib.nullcontext()
            if stream_output
            else contextlib.redirect_stdout(completion_output)
        )
        with output_context:
            import_result = import_literature_search_results(
                review,
                web_events,
                search_session=search_session,
                allow_post_session_confirmation=False,
            )
        observed = import_result.get("observed") or {}
        search_session["candidate_count"] = int(import_result.get("candidate_count") or 0)
        search_session["decision_count"] = int(import_result.get("decision_count") or 0)
        interrupted = bool(completion.get("interrupted"))
        search_session["status"] = (
            "interrupted_recovered"
            if interrupted
            else "captured"
            if search_session["decision_count"]
            else "completed_without_browser_selections"
        )
        selected_paper_ids = list(observed.get("paper_ids", []) or [])
        search_session["paper_ids"] = selected_paper_ids
        episode["close_reading_followup_status"] = (
            "pending" if selected_paper_ids else "not_needed"
        )
        episode["close_reading_paper_ids"] = selected_paper_ids
        finalize_literature_episode(
            review,
            str(episode.get("id") or ""),
            "worker_interrupted" if interrupted else "browser_closed",
            {
                "processed": True,
                "outcome_status": "interrupted" if interrupted else "completed",
                "search_session_id": search_session.get("id"),
                "event_count": len(web_events),
                "candidate_count": search_session["candidate_count"],
                "paper_ids": selected_paper_ids,
            },
            path=LIT_REVIEW_STATE,
        )
        output_context = (
            contextlib.nullcontext()
            if stream_output
            else contextlib.redirect_stdout(completion_output)
        )
        with output_context:
            preparation = prepare_browser_papers_for_zotero(
                state,
                review,
                import_result,
            )
        if isinstance(preparation, dict):
            ready_paper_ids = list(preparation.get("ready_paper_ids", []) or [])
            episode["close_reading_followup_status"] = (
                "pending" if ready_paper_ids else "not_needed"
            )
            episode["close_reading_paper_ids"] = ready_paper_ids
            write_review_state(review)
        output_text = completion_output.getvalue().strip()
        if output_text:
            messages.append(output_text)
        message_prefix = (
            "Interrupted search episode recovered: "
            if interrupted
            else "Search episode finalized: "
        )
        entry_label = "entry" if search_session["decision_count"] == 1 else "entries"
        messages.append(
            f"{message_prefix}{search_session['decision_count']} selected queue {entry_label}, "
            f"{len(selected_paper_ids)} unique paper record(s) ready."
        )
    return messages


def zotero_app_running() -> bool:
    running = process_running(
        ZOTERO_PROCESS_NAMES,
        command_patterns=("Zotero.app/Contents/MacOS/zotero",),
    )
    if running is not None:
        return running
    if platform_key() == "macos":
        fallback = macos_application_running("Zotero")
        if fallback is not None:
            return fallback
    # Unknown is safer than a false "closed" signal: bridge events can still
    # finalize the reading episode without losing its current boundary.
    return True


def zotero_reader_item_key(item: dict[str, Any]) -> str:
    return str(item.get("key") or item.get("itemID") or "")


def zotero_episode_item_selectors(
    review: dict[str, Any],
    episode: dict[str, Any],
    live_summary: dict[str, Any] | None = None,
) -> tuple[list[int], list[str]]:
    """Return the Zotero identities that belong to this reading episode."""
    item_ids: set[int] = set()
    item_keys: set[str] = set()
    paper_ids = list(
        dict.fromkeys(
            [
                str(value)
                for key in (
                    "scope_paper_ids",
                    "paper_ids",
                    "judgment_paper_ids",
                    "annotation_paper_ids",
                )
                for value in episode.get(key, []) or []
                if value
            ]
        )
    )
    if not paper_ids:
        paper_ids = [str(paper.get("id") or "") for paper in current_review_papers(review)]
    for paper_id in paper_ids:
        paper = find_paper(review, paper_id)
        if not paper:
            continue
        if paper.get("zotero_item_id"):
            try:
                item_ids.add(int(paper["zotero_item_id"]))
            except (TypeError, ValueError):
                pass
        if paper.get("zotero_key"):
            item_keys.add(str(paper["zotero_key"]))
    summary = live_summary or {}
    for item_record in list(summary.get("selected_items", []) or []) + list(
        summary.get("opened_readers", []) or []
    ) + list(summary.get("closed_readers", []) or []):
        item = item_record.get("item", item_record) if isinstance(item_record, dict) else {}
        if not isinstance(item, dict):
            continue
        if item.get("itemID"):
            try:
                item_ids.add(int(item["itemID"]))
            except (TypeError, ValueError):
                pass
        if item.get("key"):
            item_keys.add(str(item["key"]))
    return sorted(item_ids), sorted(item_keys)


def read_zotero_episode_snapshot(
    review: dict[str, Any],
    episode: dict[str, Any],
    live_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Keep reading scope attached to identities, not a mutable collection name."""
    collection = str(episode.get("collection") or "")
    cached = episode.get("before_db") or {}
    collection_id = episode.get("collection_id")
    if not collection_id:
        matches = [
            item for item in cached.get("collections", []) or []
            if str(item.get("collectionName") or "").casefold() == collection.casefold()
        ]
        if len(matches) == 1:
            collection_id = matches[0].get("collectionID")
            episode["collection_id"] = collection_id
    item_ids, item_keys = zotero_episode_item_selectors(review, episode)
    # During import the collection can discover items not associated with the
    # review yet. Once reading starts, the paper identities define the scope.
    kwargs: dict[str, Any] = {}
    collection_ref = str(collection_id or collection)
    if (item_ids or item_keys) and str(episode.get("phase") or "") != "importing":
        collection_ref = ""
        kwargs = {"item_ids": item_ids, "item_keys": item_keys}
    elif not collection_ref:
        item_ids, item_keys = zotero_episode_item_selectors(review, episode, live_summary)
        kwargs = ({"item_ids": item_ids, "item_keys": item_keys}
                  if item_ids or item_keys else {"include_papers": False})
    snapshot = read_zotero_snapshot(str(episode.get("db_path") or ""), collection_ref, **kwargs)
    if not snapshot.get("ok"):
        return snapshot
    collections = snapshot.get("collections", []) or []
    matched = next((item for item in collections if collection_id is not None
                    and str(item.get("collectionID")) == str(collection_id)), None)
    if matched is None and snapshot.get("papers"):
        memberships = [set(item.get("collections", []) or []) for item in snapshot["papers"]]
        shared = set.intersection(*memberships)
        candidates = [item for item in collections if item.get("collectionName") in shared]
        if len(candidates) == 1:
            matched = candidates[0]
    if matched:
        episode["collection_id"] = matched.get("collectionID")
        episode["collection"] = str(matched.get("collectionName") or collection)
    elif collection_ref and not snapshot.get("papers") and not any(
        str(item.get("collectionID")) == collection_ref
        or str(item.get("collectionName") or "").casefold() == collection.casefold()
        for item in collections
    ):
        # An unresolved scope is not an authoritative empty annotation snapshot.
        return {**snapshot, "ok": False, "scope_unresolved": True,
                "error": "The reading collection could not be resolved by identity; retrying without removing captured annotations."}
    return {**snapshot, "collection": str(episode.get("collection") or collection)}


def merge_zotero_live_annotations(
    snapshot: dict[str, Any],
    live_annotations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Overlay bridge-captured annotations on the latest readable snapshot."""
    merged = {
        annotation_identity(annotation): annotation
        for annotation in snapshot.get("annotations", []) or []
        if isinstance(annotation, dict)
    }
    for annotation in live_annotations:
        if isinstance(annotation, dict):
            merged[annotation_identity(annotation)] = annotation
    return {
        **snapshot,
        "ok": True,
        "kind": "zotero_pdf_reader",
        "annotations": list(merged.values()),
        "snapshot_source": "database_and_live_bridge",
    }


def zotero_snapshot_parent_item_ids(snapshot: dict[str, Any]) -> list[int]:
    item_ids: set[int] = set()
    for paper in snapshot.get("papers", []) or []:
        try:
            item_ids.add(int(paper.get("zotero_item_id")))
        except (TypeError, ValueError):
            continue
    return sorted(item_ids)


def finalize_zotero_paper_episode(
    review: dict[str, Any],
    episode: dict[str, Any],
    reason: str,
) -> None:
    try:
        started_at = datetime.fromisoformat(str(episode.get("started_at") or ""))
        duration_seconds = max(0.0, (datetime.now() - started_at).total_seconds())
    except ValueError:
        duration_seconds = 0.0
    finalize_literature_episode(
        review,
        str(episode.get("id") or ""),
        reason,
        {"duration_seconds": round(duration_seconds, 1)},
        path=LIT_REVIEW_STATE,
    )


def sync_zotero_paper_reading_episodes(
    review: dict[str, Any],
    workspace_episode: dict[str, Any],
    live_events: list[dict[str, Any]],
) -> dict[str, list[str]]:
    started: list[str] = []
    finalized: list[str] = []

    def active_children() -> list[dict[str, Any]]:
        return [
            episode
            for episode in active_literature_episodes(review, "zotero_paper_reading")
            if str(episode.get("parent_episode_id") or "")
            == str(workspace_episode.get("id") or "")
        ]

    for event in live_events:
        event_type = str(event.get("type") or "")
        item = event.get("item") if isinstance(event.get("item"), dict) else {}
        key = zotero_reader_item_key(item)
        if event_type == "reader_closed" and key:
            for episode in active_children():
                if str(episode.get("zotero_item_key") or "") == key:
                    finalize_zotero_paper_episode(
                        review,
                        episode,
                        str(event.get("reason") or "reader_closed"),
                    )
                    finalized.append(str(episode.get("id") or ""))
            continue
        if event_type not in {"reader_opened", "reader_selected"} or not key:
            continue
        children = active_children()
        if any(str(episode.get("zotero_item_key") or "") == key for episode in children):
            continue
        for episode in children:
            finalize_zotero_paper_episode(review, episode, "reader_switched")
            finalized.append(str(episode.get("id") or ""))
        paper = paper_for_live_item(review, item)
        episode = start_literature_episode(
            review,
            "zotero_paper_reading",
            {
                "parent_episode_id": workspace_episode.get("id"),
                "zotero_item_key": key,
                "zotero_item_id": item.get("itemID"),
                "paper_id": str((paper or {}).get("id") or ""),
                "paper_title": str(
                    (paper or {}).get("title") or item.get("title") or ""
                ),
                "collection": workspace_episode.get("collection"),
            },
            path=LIT_REVIEW_STATE,
        )
        started.append(str(episode.get("id") or ""))
    if any(str(event.get("type") or "") == "bridge_stopped" for event in live_events):
        for episode in active_children():
            finalize_zotero_paper_episode(review, episode, "zotero_closed")
            finalized.append(str(episode.get("id") or ""))
    return {"started": started, "finalized": list(dict.fromkeys(finalized))}


def sync_literature_zotero_episode(
    state: dict[str, Any],
    review: dict[str, Any],
    episode: dict[str, Any],
) -> str | None:
    previous_status = str(episode.get("status") or "active")
    previous_phase = str(episode.get("phase") or "reading_ready")
    db_path = str(episode.get("db_path") or "")
    collection = str(episode.get("collection") or "")
    before_db = episode.get("before_db") or {}
    before_pdf = episode.get("before_pdf") or {}
    cursor = episode.get("cursor") or live_event_cursor()
    live_events = read_live_events_since(cursor)
    live_summary = summarize_zotero_live_events(live_events)
    live_annotations = [
        annotation
        for annotation in live_summary.get("saved_annotations", []) or []
        if isinstance(annotation, dict)
    ]
    item_ids, item_keys = zotero_episode_item_selectors(
        review,
        episode,
        live_summary,
    )
    snapshot_kwargs: dict[str, Any] = {}
    if not collection and (item_ids or item_keys):
        snapshot_kwargs = {"item_ids": item_ids, "item_keys": item_keys}
    if live_annotations and before_db.get("ok"):
        fresh_after_db = {
            **before_db,
            "snapshot_source": "cached_during_live_annotation_capture",
        }
    elif not collection and not snapshot_kwargs:
        cached_collections = list(before_db.get("collections", []) or [])
        fresh_after_db = {
            "ok": True,
            "db_path": db_path,
            "collection": "",
            "created_at": now(),
            "collections": cached_collections,
            "papers": [],
        }
    else:
        fresh_after_db = read_zotero_episode_snapshot(review, episode, live_summary)
        collection = str(episode.get("collection") or collection)
    after_db = (
        fresh_after_db
        if fresh_after_db.get("ok")
        else before_db if before_db.get("ok") else fresh_after_db
    )
    parent_item_ids = zotero_snapshot_parent_item_ids(after_db)
    fresh_after_pdf = (
        {"ok": False, "error": "Annotation read deferred until the reading scope is resolved."}
        if fresh_after_db.get("scope_unresolved")
        else
        {"ok": False, "error": "database read deferred to live annotation bridge"}
        if live_annotations
        else read_zotero_pdf_annotations(
            db_path,
            parent_item_ids=parent_item_ids,
        )
    )
    if live_annotations:
        annotation_base = (
            fresh_after_pdf
            if fresh_after_pdf.get("ok")
            else before_pdf
            if before_pdf.get("ok")
            else {"ok": True, "annotations": []}
        )
        after_pdf = merge_zotero_live_annotations(
            annotation_base,
            live_annotations,
        )
    else:
        after_pdf = (
            fresh_after_pdf
            if fresh_after_pdf.get("ok")
            else before_pdf if before_pdf.get("ok") else fresh_after_pdf
        )
    fresh_failures = [
        result
        for result in (
            fresh_after_db,
            fresh_after_pdf if not live_annotations else {"ok": True},
        )
        if not result.get("ok")
    ]
    sync_warning_message = ""
    if fresh_failures:
        failure_count = int(episode.get("evidence_sync_failure_count") or 0) + 1
        errors = [
            str(result.get("error") or "snapshot read failed")
            for result in fresh_failures
        ]
        episode["evidence_sync_failure_count"] = failure_count
        episode["last_evidence_sync_failure_at"] = now()
        episode["last_evidence_sync_error"] = "; ".join(dict.fromkeys(errors))
        message = None
        if (
            failure_count >= ZOTERO_SYNC_WARNING_THRESHOLD
            and not episode.get("evidence_sync_warning_shown_at")
            and not fresh_after_pdf.get("ok")
        ):
            episode["evidence_sync_warning_shown_at"] = now()
            sync_warning_message = (
                "Zotero evidence sync is retrying in the background. "
                "Your annotations remain saved in Zotero."
            )
        if len(fresh_failures) == 2 or not after_db.get("ok") or not after_pdf.get("ok"):
            write_review_state(review, LIT_REVIEW_STATE)
            return sync_warning_message or None
    else:
        episode["evidence_sync_failure_count"] = 0
        episode.pop("last_evidence_sync_error", None)
        episode.pop("last_evidence_sync_failure_at", None)
        episode.pop("evidence_sync_warning_shown_at", None)
    if fresh_after_pdf.get("ok"):
        episode["latest_evidence_sync_at"] = now()
    scope_paper_ids = [
        str(paper_id)
        for paper_id in episode.get("scope_paper_ids", []) or []
        if paper_id
    ]
    confirmed_import_ids: set[str] = set()
    previous_import_progress = int(episode.get("last_import_progress_count") or 0)
    if scope_paper_ids:
        after_db = scope_zotero_snapshot_to_review_papers(
            review,
            after_db,
            scope_paper_ids,
        )
        event_completed_ids, event_failed_ids = zotero_terminal_import_paper_ids(
            live_events,
            collection,
        )
        visible_import_ids = set(
            zotero_snapshot_review_paper_ids(review, after_db)
        ) & set(scope_paper_ids)
        confirmed_import_ids = (
            set(episode.get("completed_import_paper_ids", []) or [])
            | event_completed_ids
            | visible_import_ids
        ) & set(scope_paper_ids)
        failed_import_ids = (
            set(episode.get("failed_import_paper_ids", []) or [])
            | event_failed_ids
        ) & set(scope_paper_ids)
        failed_import_ids -= visible_import_ids
        confirmed_import_ids -= failed_import_ids
        episode["completed_import_paper_ids"] = sorted(confirmed_import_ids)
        episode["failed_import_paper_ids"] = sorted(failed_import_ids)
        episode["last_import_progress_count"] = len(confirmed_import_ids)
        episode["visible_import_paper_ids"] = sorted(visible_import_ids)
        if zotero_collection_view_ready_in_events(live_events, collection):
            episode["collection_view_ready"] = True
        scope_complete = (
            set(scope_paper_ids).issubset(confirmed_import_ids)
            and set(scope_paper_ids).issubset(visible_import_ids)
        )
        if str(episode.get("phase") or "") == "importing":
            if scope_complete:
                complete_pending_zotero_import(review, confirmed_import_ids)
                episode["phase"] = "reading_ready"
                episode.setdefault("collection_ready_at", now())
        elif confirmed_import_ids:
            complete_pending_zotero_import(review, confirmed_import_ids)
    db_diff = diff_zotero_db_snapshots(before_db, after_db)
    synced_db_result = upsert_zotero_bridge_items(
        review,
        after_db.get("papers", []),
        source="zotero_live_db_snapshot",
    )
    changed_items = [item.get("after", {}) for item in db_diff.get("changed", [])]
    db_result = upsert_zotero_bridge_items(
        review,
        db_diff.get("added", []) + changed_items,
        source="zotero_live_db_monitor",
    )
    pdf_diff = diff_zotero_pdf_annotation_snapshots(before_pdf, after_pdf)
    pdf_result = apply_zotero_pdf_annotation_diff(review, pdf_diff)
    reader_episode_updates = sync_zotero_paper_reading_episodes(
        review,
        episode,
        live_events,
    )
    live_paper_ids: list[str] = []
    for item_record in list(live_summary.get("selected_items", []) or []) + list(
        live_summary.get("opened_readers", []) or []
    ):
        item = item_record.get("item", item_record) if isinstance(item_record, dict) else {}
        paper = paper_for_live_item(review, item if isinstance(item, dict) else {})
        if paper and paper.get("id"):
            live_paper_ids.append(str(paper["id"]))
    dwell_by_paper = zotero_live_dwell_by_paper(review, live_summary)
    judgment_paper_ids = zotero_judgment_paper_ids(
        review,
        live_summary,
        pdf_result,
        dwell_by_paper,
    )
    tag_changed_paper_ids = zotero_snapshot_review_paper_ids(
        review,
        {"papers": changed_items},
    )
    citation_scope_paper_ids = list(
        dict.fromkeys(judgment_paper_ids + tag_changed_paper_ids)
    )
    marked_read_ids = mark_unread_papers_as_read(
        review,
        judgment_paper_ids,
        source="Zotero workspace",
    )
    citation_preferences = sync_zotero_citation_preferences(
        review,
        after_db,
        citation_scope_paper_ids,
    )
    judgment_paper_ids = list(
        dict.fromkeys(judgment_paper_ids + citation_preferences["cited"])
    )
    readback_paper_ids = list(
        dict.fromkeys(
            list(pdf_result.get("paper_ids", []) or [])
            + live_paper_ids
            + judgment_paper_ids
        )
    )
    readback = build_literature_readback(
        review,
        readback_paper_ids,
        annotations_by_paper=pdf_result.get("annotations_by_paper", {}),
        dwell_by_paper=dwell_by_paper,
        source="zotero",
    )
    changed_count = (
        int(live_summary.get("event_count") or 0)
        + len(db_diff.get("added", []))
        + len(db_diff.get("changed", []))
        + int(pdf_result.get("added_annotations") or 0)
    )
    if changed_count:
        context = {
            "id": len(state["literature_review_contexts"]) + 1,
            "path": str(LIT_REVIEW_STATE),
            "created_at": now(),
            "topic": review.get("topic", ""),
            "current_step": review.get("current_step", ""),
            "status": "zotero_live_checkpointed",
            "episode_id": episode.get("id"),
            "event_count": changed_count,
            "summary_lines": zotero_readback_lines(
                db_diff, db_result, pdf_result, live_summary
            )
            + zotero_duplicate_warnings(after_db)
            + (
                [f"Marked as read from observed Zotero reading: {', '.join(marked_read_ids)}."]
                if marked_read_ids
                else []
            )
            + (
                [f"Applied Zotero cite tag: {', '.join(citation_preferences['cited'])}."]
                if citation_preferences["cited"]
                else []
            )
            + literature_readback_lines(readback),
            "snapshot_paper_ids": synced_db_result.get("paper_ids", []),
            "reader_episode_updates": reader_episode_updates,
            "semantic_observations": readback.get("semantic_observations", []),
        }
        state["literature_review_contexts"].append(context)
    event_path = Path(str(cursor.get("path") or live_bridge_paths()["events"]))
    episode["cursor"] = {
        "path": str(event_path),
        "offset": event_path.stat().st_size if event_path.exists() else int(cursor.get("offset") or 0),
    }
    episode["before_db"] = after_db
    episode["before_pdf"] = after_pdf
    episode["updated_at"] = now()
    if live_events:
        episode["last_activity_at"] = now()
    episode["event_count"] = int(episode.get("event_count") or 0) + int(
        live_summary.get("event_count") or 0
    )
    episode["paper_ids"] = list(
        dict.fromkeys(list(episode.get("paper_ids", []) or []) + readback_paper_ids)
    )
    episode["judgment_paper_ids"] = list(
        dict.fromkeys(
            list(episode.get("judgment_paper_ids", []) or [])
            + judgment_paper_ids
        )
    )
    episode["annotation_paper_ids"] = list(
        dict.fromkeys(
            list(episode.get("annotation_paper_ids", []) or [])
            + [
                str(paper_id)
                for paper_id, count in (pdf_result.get("annotations_by_paper", {}) or {}).items()
                if int(count or 0) > 0
            ]
        )
    )
    for target_key, source_key in (
        ("annotation_counts_by_paper", "annotations_by_paper"),
        ("annotation_comment_counts_by_paper", "annotation_comment_counts_by_paper"),
    ):
        target = episode.setdefault(target_key, {})
        for paper_id, count in (pdf_result.get(source_key, {}) or {}).items():
            target[str(paper_id)] = int(target.get(str(paper_id)) or 0) + int(count or 0)
    for target_key, source_key in (
        ("annotation_pages_by_paper", "annotation_pages_by_paper"),
        ("annotation_colors_by_paper", "annotation_colors_by_paper"),
        ("annotation_types_by_paper", "annotation_types_by_paper"),
    ):
        target = episode.setdefault(target_key, {})
        for paper_id, values in (pdf_result.get(source_key, {}) or {}).items():
            target[str(paper_id)] = list(
                dict.fromkeys(
                    list(target.get(str(paper_id), []) or [])
                    + [str(value) for value in values or [] if value not in (None, "")]
                )
            )
    episode["cite_tag_paper_ids"] = list(
        dict.fromkeys(
            list(episode.get("cite_tag_paper_ids", []) or [])
            + citation_preferences["cited"]
        )
    )
    episode["paper_reading_episode_ids"] = list(
        dict.fromkeys(
            list(episode.get("paper_reading_episode_ids", []) or [])
            + reader_episode_updates["started"]
            + reader_episode_updates["finalized"]
        )
    )
    stopped = any(str(event.get("type") or "") == "bridge_stopped" for event in live_events)
    if stopped:
        if fresh_failures:
            episode["final_evidence_sync_pending"] = True
            write_review_state(review, LIT_REVIEW_STATE)
            return sync_warning_message or (
                "Zotero closed; final annotation synchronization is retrying."
            )
        missing_scope_ids = sorted(set(scope_paper_ids) - confirmed_import_ids)
        if missing_scope_ids and str(episode.get("phase") or "") == "importing":
            if confirmed_import_ids:
                complete_pending_zotero_import(review, confirmed_import_ids)
            pending = review.get("pending_zotero_import") or {}
            pending["status"] = "retry_needed"
            pending["paper_ids"] = missing_scope_ids
            pending["ready_paper_ids"] = missing_scope_ids
            pending["inflight_paper_ids"] = []
            pending["collection"] = collection
            pending["last_import_errors"] = list(
                live_summary.get("failed_imports", []) or []
            )
            pending["updated_at"] = now()
            review["pending_zotero_import"] = pending
        episode["final_evidence_sync_version"] = 1
        episode["final_evidence_synced_at"] = now()
        episode.pop("final_evidence_sync_pending", None)
        prepare_zotero_judgment_followup(review, episode, after_db)
        finalize_literature_episode(
            review,
            str(episode.get("id") or ""),
            "zotero_closed",
            path=LIT_REVIEW_STATE,
        )
        if missing_scope_ids:
            return (
                f"Zotero reading episode {episode.get('id')} finalized automatically. "
                f"Automatic import is incomplete: {len(confirmed_import_ids)}/"
                f"{len(scope_paper_ids)} paper(s) reached the collection; "
                f"{len(missing_scope_ids)} remain queued for retry."
            )
        return f"Zotero reading episode {episode.get('id')} finalized automatically."
    if live_events:
        episode["status"] = "active"
    else:
        try:
            last_activity = datetime.fromisoformat(
                str(episode.get("last_activity_at") or episode.get("started_at") or "")
            )
        except ValueError:
            last_activity = datetime.now()
        if datetime.now() - last_activity >= timedelta(minutes=15):
            episode["status"] = "inactive"
    write_review_state(review, LIT_REVIEW_STATE)
    progress_message = ""
    current_import_progress = len(confirmed_import_ids)
    if (
        scope_paper_ids
        and current_import_progress != previous_import_progress
        and previous_phase == "importing"
    ):
        progress_message = (
            f"Zotero import progress: {current_import_progress}/"
            f"{len(scope_paper_ids)} paper(s) imported."
        )
    if previous_phase != "reading_ready" and episode.get("phase") == "reading_ready":
        if episode.get("collection_view_ready"):
            ready_message = (
                f"Zotero collection ready: {len(scope_paper_ids)} paper(s). "
                "Reading capture is now active."
            )
        else:
            ready_message = (
                f"Zotero import complete: {len(scope_paper_ids)} paper(s). "
                "Collection-view confirmation is still pending; reading capture "
                "remains active."
            )
        return f"{progress_message}\n{ready_message}" if progress_message else ready_message
    if progress_message:
        return progress_message
    if sync_warning_message:
        return sync_warning_message
    # Incremental Zotero changes are already persisted in review state and the
    # interaction log. Keep live checkpointing silent; the user-facing
    # lifecycle boundary is the single episode-finalized message below.
    return None


def reconcile_literature_episodes(
    state: dict[str, Any],
    review: dict[str, Any],
    *,
    stream_output: bool = False,
) -> list[str]:
    messages = reconcile_literature_search_episodes(
        state,
        review,
        stream_output=stream_output,
    )
    for episode in list(active_literature_episodes(review, "zotero_reading")):
        message = sync_literature_zotero_episode(state, review, episode)
        if message:
            messages.append(message)
        if episode.get("status") == "finalized":
            continue
        try:
            started_at = datetime.fromisoformat(str(episode.get("started_at") or ""))
        except ValueError:
            started_at = datetime.now()
        if datetime.now() - started_at > timedelta(seconds=8) and not zotero_app_running():
            for child in list(active_literature_episodes(review, "zotero_paper_reading")):
                if str(child.get("parent_episode_id") or "") == str(
                    episode.get("id") or ""
                ):
                    finalize_zotero_paper_episode(
                        review,
                        child,
                        "zotero_process_closed",
                    )
            recovery = recover_zotero_collection_evidence(review, episode)
            if not recovery.get("ok"):
                episode["final_evidence_sync_pending"] = True
                write_review_state(review, LIT_REVIEW_STATE)
                continue
            episode.pop("final_evidence_sync_pending", None)
            prepare_zotero_judgment_followup(
                review,
                episode,
                recovery.get("snapshot") or episode.get("before_db") or {},
            )
            finalize_literature_episode(
                review,
                str(episode.get("id") or ""),
                "zotero_process_closed",
                path=LIT_REVIEW_STATE,
            )
            messages.append(
                f"Zotero reading episode {episode.get('id')} finalized automatically."
            )
    return messages


def checkpoint_literature_evidence(
    state: dict[str, Any],
    review: dict[str, Any],
    reason: str,
) -> dict[str, Any]:
    messages = reconcile_literature_episodes(state, review)
    for message in messages:
        print(message)
    checkpoint = create_literature_evidence_checkpoint(
        review,
        reason,
        path=LIT_REVIEW_STATE,
    )
    return checkpoint


def read_literature_checkpoint_payload(checkpoint: dict[str, Any]) -> dict[str, Any] | None:
    path = Path(str(checkpoint.get("path") or ""))
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def literature_checkpoint_diff(
    before: dict[str, Any],
    after: dict[str, Any],
) -> dict[str, Any]:
    before_review = before.get("review") or {}
    after_review = after.get("review") or {}
    before_papers = {
        str(paper.get("id") or ""): paper
        for paper in before_review.get("papers", []) or []
        if isinstance(paper, dict) and paper.get("id")
    }
    after_papers = {
        str(paper.get("id") or ""): paper
        for paper in after_review.get("papers", []) or []
        if isinstance(paper, dict) and paper.get("id")
    }
    added = sorted(set(after_papers) - set(before_papers))
    removed = sorted(set(before_papers) - set(after_papers))
    judgment_changes = []
    reading_changes = []
    annotation_changes = []
    for paper_id in sorted(set(before_papers) & set(after_papers)):
        old = before_papers[paper_id]
        new = after_papers[paper_id]
        if old.get("status") != new.get("status"):
            judgment_changes.append(
                {"paper_id": paper_id, "from": old.get("status"), "to": new.get("status")}
            )
        if old.get("reading_status") != new.get("reading_status"):
            reading_changes.append(
                {
                    "paper_id": paper_id,
                    "from": old.get("reading_status"),
                    "to": new.get("reading_status"),
                }
            )
        old_count = len(old.get("annotations", []) or [])
        new_count = len(new.get("annotations", []) or [])
        if old_count != new_count:
            annotation_changes.append(
                {"paper_id": paper_id, "from": old_count, "to": new_count}
            )
    before_checkpoint = before.get("checkpoint") or {}
    after_checkpoint = after.get("checkpoint") or {}
    return {
        "from_checkpoint": before_checkpoint.get("id"),
        "to_checkpoint": after_checkpoint.get("id"),
        "added_papers": [
            {"paper_id": paper_id, "title": after_papers[paper_id].get("title", "")}
            for paper_id in added
        ],
        "removed_papers": [
            {"paper_id": paper_id, "title": before_papers[paper_id].get("title", "")}
            for paper_id in removed
        ],
        "judgment_changes": judgment_changes,
        "reading_changes": reading_changes,
        "annotation_changes": annotation_changes,
        "semantic_observation_change": (
            len(after_review.get("semantic_observations", []) or [])
            - len(before_review.get("semantic_observations", []) or [])
        ),
        "active_episode_ids_before": list(before_checkpoint.get("active_episode_ids", []) or []),
        "active_episode_ids_after": list(after_checkpoint.get("active_episode_ids", []) or []),
    }


def command_literature_checkpoint_diff_nl(
    state: dict[str, Any],
    prompt: str,
) -> None:
    review = load_literature_review_or_warn()
    if not review:
        return
    checkpoint_literature_evidence(state, review, "checkpoint_diff_request")
    checkpoints = list(review.get("evidence_checkpoints", []) or [])
    requested_ids = list(dict.fromkeys(re.findall(r"\bLC-[A-Za-z0-9]+\b", prompt)))
    selected = [
        checkpoint
        for checkpoint in checkpoints
        if str(checkpoint.get("id") or "") in requested_ids
    ]
    if len(selected) < 2:
        selected = checkpoints[-2:]
    if len(selected) < 2:
        print("At least two Literature-review checkpoints are needed for a diff.")
        return
    before = read_literature_checkpoint_payload(selected[-2])
    after = read_literature_checkpoint_payload(selected[-1])
    if not before or not after:
        print("One of the selected checkpoint files is unavailable.")
        return
    diff = literature_checkpoint_diff(before, after)
    print(
        f"Literature checkpoint diff: {diff['from_checkpoint']} -> {diff['to_checkpoint']}"
    )
    print(f"- Added papers: {len(diff['added_papers'])}")
    for item in diff["added_papers"][:8]:
        print(f"  {item['paper_id']}: {item['title']}")
    print(f"- Removed papers: {len(diff['removed_papers'])}")
    print(f"- Judgment changes: {len(diff['judgment_changes'])}")
    for item in diff["judgment_changes"][:8]:
        print(f"  {item['paper_id']}: {item['from']} -> {item['to']}")
    print(f"- Reading changes: {len(diff['reading_changes'])}")
    for item in diff["reading_changes"][:8]:
        print(f"  {item['paper_id']}: {item['from']} -> {item['to']}")
    print(f"- Annotation count changes: {len(diff['annotation_changes'])}")
    for item in diff["annotation_changes"][:8]:
        print(f"  {item['paper_id']}: {item['from']} -> {item['to']}")
    print(
        "- Semantic observations: "
        f"{diff['semantic_observation_change']:+d}"
    )
    summary, source = summarize_literature_checkpoint_diff_with_claude(diff, prompt)
    if summary:
        print(f"- LLM summary: {summary}")
    else:
        print(f"- Semantic summary fallback: structured diff shown above ({source}).")
    log_event(
        state,
        "literature-checkpoint-diff",
        f"Compared {diff['from_checkpoint']} with {diff['to_checkpoint']}",
    )


def candidate_matches_paper(candidate: dict[str, Any], paper: dict[str, Any]) -> bool:
    candidate_url = str(candidate.get("url") or "").split("#", 1)[0].rstrip("/")
    paper_urls = {
        str(paper.get(key) or "").split("#", 1)[0].rstrip("/")
        for key in ("url", "pdf_url")
        if paper.get(key)
    }
    if candidate_url and candidate_url in paper_urls:
        return True
    return normalize_title(str(candidate.get("title") or "")) == normalize_title(
        str(paper.get("title") or "")
    )


def command_literature_search_results_nl(
    state: dict[str, Any],
    prompt: str,
) -> None:
    review = load_literature_review_or_warn()
    if not review:
        return
    for message in reconcile_literature_search_episodes(state, review):
        print(message)
    sessions = [
        session
        for session in review.get("search_sessions", []) or []
        if isinstance(session, dict) and session.get("session_path")
    ]
    if not sessions:
        print("No completed observed literature search is available yet.")
        return
    session = sessions[-1]
    events = read_jsonl(Path(str(session.get("session_path"))))
    candidates = extract_candidate_papers_from_web_events(events)
    decisions = extract_review_decisions_from_web_events(events)
    viewed_records = [
        event
        for event in events
        if event.get("type") == "literature_review_decision"
        and str(event.get("decision") or "").lower() == "viewed"
    ]
    decision_titles = {normalize_title(str(item.get("title") or "")) for item in decisions}
    decision_urls = {str(item.get("url") or "").split("#", 1)[0].rstrip("/") for item in decisions}
    viewed_titles = {
        normalize_title(str(item.get("paper_title") or item.get("title") or ""))
        for item in viewed_records
    }
    viewed_urls = {
        str(item.get("href") or item.get("url") or "").split("#", 1)[0].rstrip("/")
        for item in viewed_records
    }
    rows = []
    candidate_number = 0
    papers = current_review_papers(review)
    for candidate in candidates:
        title_key = normalize_title(str(candidate.get("title") or ""))
        url_key = str(candidate.get("url") or "").split("#", 1)[0].rstrip("/")
        imported = title_key in decision_titles or url_key in decision_urls
        paper = next(
            (paper for paper in papers if candidate_matches_paper(candidate, paper)),
            None,
        )
        if imported:
            status = "imported"
            identifier = str((paper or {}).get("id") or "imported")
        else:
            candidate_number += 1
            identifier = f"C{candidate_number:03d}"
            status = (
                "viewed, undecided"
                if title_key in viewed_titles or url_key in viewed_urls
                else "visible, not opened"
            )
        rows.append(
            [identifier, compact_text(str(candidate.get("title") or ""), 70), status]
        )
    lower = prompt.lower()
    if any(marker in lower for marker in {"didn't import", "did not import", "undecided", "没导入", "未导入"}):
        rows = [row for row in rows if row[2] != "imported"]
    print_compact_table(
        f"Observed Search Results · session {session.get('id')}",
        ["ID", "Paper", "Status"],
        rows or [["-", "No matching candidates", "-"]],
        "36;1",
    )
    log_event(
        state,
        "literature-search-results",
        f"Inspected {len(rows)} browser candidate result(s) from search session {session.get('id')}",
    )


def command_literature_context(state: dict[str, Any], args: list[str]) -> None:
    review = read_review_state(Path(args[0]) if args else LIT_REVIEW_STATE)
    if not review:
        print(f"No literature review state found at {Path(args[0]) if args else LIT_REVIEW_STATE}.")
        print("Start one with /literature-review <topic>.")
        return
    checkpoint = None
    if not args:
        checkpoint = checkpoint_literature_evidence(
            state,
            review,
            "literature_context",
        )
    show_literature_context(review)
    context = {
        "id": len(state["literature_review_contexts"]) + 1,
        "path": str(Path(args[0]) if args else LIT_REVIEW_STATE),
        "created_at": now(),
        "topic": review.get("topic", ""),
        "current_step": review.get("current_step", ""),
        "status": "read",
        "event_count": sum(int(session.get("event_count") or 0) for session in review.get("search_sessions", [])),
        "summary_lines": [
            f"Review topic: {review.get('topic', '')}",
            f"Search sessions: {len(review.get('search_sessions', []))}",
            f"Current step: {review.get('current_step', '')}",
        ],
    }
    state["literature_review_contexts"].append(context)
    log_event(state, "literature-context", f"Read literature review context from {context['path']}")


def command_literature_readback_summary(state: dict[str, Any], args: list[str] | None = None) -> None:
    review = load_literature_review_or_warn()
    if not review:
        return
    checkpoint = checkpoint_literature_evidence(
        state,
        review,
        "literature_readback",
    )
    show_literature_context(review)
    request = " ".join(args or []).strip()
    paper_ids = [
        str(paper.get("id") or "")
        for paper in review.get("papers", []) or []
        if paper.get("id")
    ]
    readback = build_literature_readback(
        review,
        paper_ids,
        source="readback_summary",
        request=request,
    )
    observations = list(readback.get("semantic_observations", []) or [])
    relation_counts = readback.get("relation_counts", {})
    if relation_counts:
        print(
            "- Task-evidence filter: "
            + ", ".join(
                f"{label}={count}"
                for label, count in sorted(relation_counts.items())
            )
        )
    if observations:
        ranked_observations = sorted(
            observations,
            key=lambda item: (
                str(item.get("status") or "") in {"cite", "maybe"},
                str(item.get("updated_at") or ""),
            ),
            reverse=True,
        )
        print()
        print(section_title("Semantic Grounding", "35;1"))
        for observation in ranked_observations[:4]:
            print(f"- Observed: {compact_text(str(observation.get('observed_fact') or ''), 180)}")
            print(
                "  Interpreted: "
                + compact_text(
                    str(observation.get("content_interpretation") or observation.get("claim") or ""),
                    200,
                )
            )
            intent = observation.get("intent_inference") if isinstance(observation.get("intent_inference"), dict) else {}
            if intent:
                print(
                    f"  Intent: {intent.get('label', '')} "
                    f"(confidence {intent.get('confidence', '?')}, based on {intent.get('basis', 'available evidence')})"
                )
    episodes = [
        episode
        for episode in review.get("interaction_episodes", []) or []
        if isinstance(episode, dict)
    ]
    if episodes:
        episode = episodes[-1]
        print(
            "- Latest work episode: "
            f"{episode.get('activity_description', 'Observed review activity.')}; "
            f"papers {', '.join(episode.get('paper_ids', [])) or 'none'}; "
            f"status: {episode.get('status', 'finalized')}."
        )
    claims = [
        claim
        for claim in review.get("claim_evidence_ledger", []) or []
        if isinstance(claim, dict)
    ]
    if claims:
        supported = sum(1 for claim in claims if claim.get("supporting_evidence"))
        print(f"- Claim-evidence ledger: {supported}/{len(claims)} claims have linked annotation evidence.")
    lines = recent_literature_context_lines(state, limit=8)
    if lines:
        print()
        print(section_title("Recent Read-Back", "36;1"))
        for line in lines:
            print(f"- {line}")
    else:
        print()
        if not observations:
            print("No semantic or app-operation read-back has been recorded yet.")
    print()
    show_next_step(review)
    log_event(state, "literature-readback-summary", "Summarized literature review read-back and recommended next step")


def load_literature_review_or_warn() -> dict[str, Any] | None:
    review = read_review_state()
    if not review:
        print(f"No literature review state found at {LIT_REVIEW_STATE}.")
        print("Start one with /literature-review <topic>.")
        return None
    return review


def command_literature_search(state: dict[str, Any], args: list[str]) -> None:
    review = load_literature_review_or_warn()
    if not review:
        return
    for message in reconcile_literature_episodes(state, review):
        print(message)
    query_index = 0
    if args and args[0].isdigit():
        query_index = max(0, int(args[0]) - 1)
    elif review.get("search_sessions"):
        query_index = min(len(review["search_sessions"]), max(0, len(review.get("search_queries", [])) - 1))
    source = "google_scholar"
    if any(arg in {"--google", "--scholar", "--google-scholar"} for arg in args):
        source = "google_scholar"
    elif any(arg in {"--semantic", "--semantic-scholar"} for arg in args):
        source = "semantic_scholar"
    elif interactive_available():
        source_choice = choose_literature_search_source()
        if source_choice is None:
            print("Literature search cancelled; no browser was opened.")
            return
        source = source_choice
    analysis = review_task_analysis(review, query_index, source)
    show_observed_search_proposal(source, analysis.get("suggested_url", ""), analysis.get("prefill_query", ""))
    if not confirm_action("Proceed?", default=True):
        print("Search observation cancelled.")
        return
    result = start_background_literature_search(
        review,
        analysis,
        source,
        query_index,
    )
    if not result["ok"]:
        print(result["error"])
        return
    record_web_task(
        state,
        analysis.get("prefill_query", ""),
        analysis,
        "literature-review-router",
        "observing",
    )
    log_event(
        state,
        "literature-search",
        f"Started background search episode {result['episode']['id']}",
    )
    print("Observed browser started in the background.")
    print(f"- Search episode: {result['episode']['id']}")
    print("- Click Finish search in the browser when this search round is complete.")
    print("- Closing the browser window also finalizes the search as a fallback.")
    print("- Closing it will not end the Literature-review session.")


def command_literature_search_exact(
    state: dict[str, Any],
    review: dict[str, Any],
    query: str,
    source: str = "google_scholar",
    purpose: str = "follow-up literature search grounded in read-back evidence",
) -> None:
    query = " ".join(str(query or "").split()).strip()
    if not query:
        print("No search query selected.")
        return
    analysis = {
        "task": "literature review follow-up search",
        "task_type": "research_search",
        "suggested_url": search_url(query, review.get("year_range"), source),
        "prefill_query": query,
        "known_constraints": {
            "topic": review.get("topic", ""),
            "venues": review.get("venues", []),
            "venue_scope": review.get(
                "venue_scope",
                "explicit" if review.get("venues") else "all",
            ),
            "year_range": review.get("year_range", {}),
            "query": query,
            "source": source,
            "round": "follow_up",
        },
        "observation_goals": [
            f"record follow-up search query and filters on {source.replace('_', ' ')}",
            "record opened result pages and paper pages",
            "record papers the user imports to Zotero and adds to the review memory/reading queue",
            "compare new results against highlighted/read-back evidence",
        ],
    }
    show_observed_search_proposal(source, analysis["suggested_url"], query, purpose=purpose)
    if not confirm_action("Proceed?", default=True):
        print("Follow-up search observation cancelled.")
        return
    result = start_background_literature_search(
        review,
        analysis,
        source,
        max(0, len(review.get("search_queries", [])) - 1),
    )
    if not result["ok"]:
        print(result["error"])
        return
    previous_rounds = [
        int(session.get("round"))
        for session in review.get("search_sessions", [])
        if isinstance(session.get("round"), int)
    ]
    round_number = max(previous_rounds, default=1) + 1
    result["episode"]["query"] = query
    result["episode"]["round_number"] = round_number
    result["episode"]["router"] = "literature-review-followup-router"
    write_review_state(review)
    record_web_task(
        state,
        query,
        analysis,
        "literature-review-followup-router",
        "observing",
    )
    log_event(
        state,
        "literature-followup-search",
        f"Started background follow-up search episode {result['episode']['id']}: {query}",
    )
    print("Observed follow-up search started in the background.")
    print(f"- Search episode: {result['episode']['id']}")
    print("- Click Finish search in the browser when this search round is complete.")
    print("- Closing the browser window also finalizes the search as a fallback.")


def command_literature_queries(state: dict[str, Any], args: list[str]) -> None:
    review = load_literature_review_or_warn()
    if not review:
        return
    if args and args[0] in {"set", "replace"}:
        queries = " ".join(args[1:]).split(";;")
        update_review_queries(review, queries)
        write_review_state(review)
        print("Updated literature-review search queries.")
    elif args and args[0] == "add":
        queries = list(review.get("search_queries", []))
        queries.append(" ".join(args[1:]).strip())
        update_review_queries(review, queries)
        write_review_state(review)
        print("Added literature-review search query.")
    elif args and args[0].isdigit():
        index = int(args[0]) - 1
        if 0 <= index < len(review.get("search_queries", [])):
            revised = " ".join(args[1:]).strip()
            if revised:
                queries = list(review.get("search_queries", []))
                queries[index] = revised
                update_review_queries(review, queries)
                write_review_state(review)
                print(f"Updated query {index + 1}.")
    print("Current literature-review search queries:")
    for index, query in enumerate(review.get("search_queries", []), start=1):
        print(f"{index}. {query}")


def command_literature_import_zotero(state: dict[str, Any], args: list[str]) -> None:
    review = load_literature_review_or_warn()
    if not review:
        return
    if not args:
        print("Usage: /literature-import-zotero <zotero-export.bib|csv|json>")
        return
    path = Path(args[0]).expanduser()
    if not path.exists():
        print(f"File not found: {path}")
        return
    try:
        result = import_zotero_export(review, path)
    except ValueError as error:
        print(f"Zotero import failed: {error}")
        return
    context = {
        "id": len(state["literature_review_contexts"]) + 1,
        "path": str(LIT_REVIEW_STATE),
        "created_at": now(),
        "topic": review.get("topic", ""),
        "current_step": review.get("current_step", ""),
        "status": "zotero_imported",
        "event_count": result["read"],
        "summary_lines": [
            f"Imported Zotero export: {path}",
            f"Read {result['read']} item(s), created {result['created']}, updated {result['updated']}.",
        ],
    }
    state["literature_review_contexts"].append(context)
    log_event(state, "literature-import-zotero", f"Imported {result['read']} Zotero item(s) from {path}")
    print(context["summary_lines"][1])
    print(render_paper_table(review))
    show_next_step(review)


def open_local_app(app_name: str, target: Path | None = None) -> bool:
    executable = resolve_zotero_application() if app_name.casefold() == "zotero" else None
    ok, detail = launch_application(
        app_name,
        executable=executable,
        target=target,
    )
    if not ok:
        print(detail)
    return ok


def recent_pdf_candidates(limit: int = 12) -> list[Path]:
    home = Path.home()
    roots = [
        home / "Downloads" / "CLI Literature PDFs",
        ZOTERO_IMPORT_INBOX,
        home / "Downloads",
        home / "Desktop",
        home / "Documents",
        home / "Zotero" / "storage",
    ]
    seen: set[Path] = set()
    candidates: list[tuple[float, Path]] = []
    for root in roots:
        if not root.exists():
            continue
        try:
            iterator = root.rglob("*.pdf") if root.name == "storage" else root.glob("*.pdf")
            for path in iterator:
                try:
                    resolved = path.resolve()
                    if resolved in seen or not resolved.is_file():
                        continue
                    seen.add(resolved)
                    candidates.append((resolved.stat().st_mtime, resolved))
                except OSError:
                    continue
        except OSError:
            continue
    candidates.sort(key=lambda item: item[0], reverse=True)
    return [path for _, path in candidates[:limit]]


def paper_local_pdf_path(paper: dict[str, Any]) -> Path | None:
    value = str(paper.get("local_pdf_path") or "").strip()
    if not value:
        return None
    path = Path(value).expanduser()
    return path if path.exists() and path.suffix.lower() == ".pdf" else None


def papers_with_local_pdfs(review: dict[str, Any]) -> list[dict[str, Any]]:
    return [paper for paper in review.get("papers", []) if paper_local_pdf_path(paper)]


def direct_pdf_queue_papers(review: dict[str, Any]) -> list[dict[str, Any]]:
    papers = []
    for paper in reading_queue_papers(review):
        url = paper_reading_url(paper)
        if url and (is_pdf_url(url) or paper.get("view_type") == "pdf" or "pdf-viewed" in paper.get("tags", [])):
            papers.append(paper)
    return papers


def choose_pdf_file() -> Path | None:
    return choose_file("Choose a PDF to observe", (("PDF files", "*.pdf"),))


def macos_choose_pdf_file() -> Path | None:
    """Backward-compatible alias for older callers and tests."""
    return choose_pdf_file()


def choose_pdf_target() -> Path | None:
    candidates = recent_pdf_candidates()
    if not interactive_available():
        return candidates[0] if candidates else None
    options = [
        ("Open system file picker", "__picker__"),
        ("Choose Downloads folder", str(Path.home() / "Downloads")),
        ("Choose Zotero storage folder", str(Path.home() / "Zotero" / "storage")),
        ("Enter path manually", "__manual__"),
    ]
    for path in candidates:
        try:
            modified = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        except OSError:
            modified = "unknown time"
        label = f"{path.name} ({modified})"
        options.append((label, str(path)))
    options.append(("Cancel", "__cancel__"))
    choice = choose_action("Choose what PDF/folder to observe", options, default="__picker__")
    if not choice or choice == "__cancel__":
        return None
    if choice == "__manual__":
        manual = prompt_text("PDF file or folder to watch")
        return Path(manual).expanduser() if manual else None
    if choice == "__picker__":
        return choose_pdf_file()
    return Path(choice).expanduser()


def choose_pdf_observation_target(review: dict[str, Any]) -> tuple[Path | None, str]:
    if not interactive_available():
        papers = papers_with_local_pdfs(review)
        if papers:
            path = paper_local_pdf_path(papers[0])
            return (path, str(papers[0].get("id") or "")) if path else (None, "")
        candidates = recent_pdf_candidates()
        return (candidates[0], "") if candidates else (None, "")

    options: list[tuple[str, str]] = []
    option_values: set[str] = set()
    option_paths: set[Path] = set()
    option_paper_ids: set[str] = set()
    option_titles: set[str] = set()

    def add_option(label: str, value: str, path: Path | None = None, paper: dict[str, Any] | None = None) -> None:
        if value in option_values:
            return
        if paper:
            paper_id = str(paper.get("id") or "")
            title_key = normalize_title(str(paper.get("title") or ""))
            if paper_id and paper_id in option_paper_ids:
                return
            if title_key and title_key in option_titles:
                return
        if path is not None:
            try:
                resolved = path.resolve()
            except OSError:
                resolved = path
            if resolved in option_paths:
                return
            option_paths.add(resolved)
        option_values.add(value)
        if paper:
            paper_id = str(paper.get("id") or "")
            title_key = normalize_title(str(paper.get("title") or ""))
            if paper_id:
                option_paper_ids.add(paper_id)
            if title_key:
                option_titles.add(title_key)
        options.append((label, value))

    local_papers = papers_with_local_pdfs(review)
    for paper in local_papers:
        path = paper_local_pdf_path(paper)
        if path:
            add_option(
                f"{paper.get('id')} · local PDF · {compact_text(str(paper.get('title', '')), 58)}",
                f"paper::{paper.get('id')}",
                path,
                paper,
            )
    if direct_pdf_queue_papers(review):
        add_option("Download a paper from reading queue, then observe it", "__download_queue__")
    add_option("Open system file picker", "__picker__")
    add_option("Choose Zotero storage folder", str(Path.home() / "Zotero" / "storage"), Path.home() / "Zotero" / "storage")
    add_option("Enter path manually", "__manual__")
    for path in recent_pdf_candidates():
        matched = find_paper_for_pdf_path(review, path)
        if not matched:
            continue
        prefix = f"{matched.get('id')} · " if matched else ""
        try:
            modified = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        except OSError:
            modified = "unknown time"
        add_option(f"{prefix}{path.name} ({modified})", str(path), path, matched)
    add_option("Cancel", "__cancel__")
    choice = choose_action("Choose PDF/folder to read and observe", options, default=options[0][1] if options else "__cancel__")
    if not choice or choice == "__cancel__":
        return None, ""
    if choice.startswith("paper::"):
        paper_ref = choice.removeprefix("paper::")
        paper = find_paper(review, paper_ref)
        path = paper_local_pdf_path(paper or {})
        return path, paper_ref
    if choice == "__download_queue__":
        paper = choose_paper_from_queue(review, "Download and observe which paper?")
        if not paper:
            return None, ""
        url = paper_reading_url(paper)
        if not (is_pdf_url(url) or paper.get("view_type") == "pdf" or "pdf-viewed" in paper.get("tags", [])):
            print(f"{paper.get('id')} does not have a direct PDF URL.")
            return None, ""
        output_dir = Path.home() / "Downloads" / "CLI Literature PDFs"
        output_path = output_dir / safe_pdf_filename(paper, url)
        existing_pdf = existing_pdf_for_paper(paper, output_path)
        if existing_pdf:
            output_path = existing_pdf
            detail = "reused existing local PDF"
        else:
            print(f"Downloading {paper.get('id')} for local PDF reading.")
            ok, detail = download_pdf(url, output_path)
            if not ok:
                print(f"Download failed: {detail}")
                return None, ""
        paper["local_pdf_path"] = str(output_path)
        paper.setdefault("notes", []).append({"time": now(), "kind": "pdf-downloaded", "text": str(output_path)})
        paper["updated_at"] = now()
        write_review_state(review)
        print(f"Local PDF ready: {output_path} ({detail})")
        return output_path, str(paper.get("id") or "")
    if choice == "__manual__":
        manual = prompt_text("PDF file or folder to watch")
        return (Path(manual).expanduser(), "") if manual else (None, "")
    if choice == "__picker__":
        path = choose_pdf_file()
        return path, str((find_paper_for_pdf_path(review, path) or {}).get("id") or "") if path else ""
    path = Path(choice).expanduser()
    matched = find_paper_for_pdf_path(review, path)
    return path, str((matched or {}).get("id") or "")


def choose_pdf_reader() -> str:
    if not interactive_available():
        return "default"
    if platform_key() == "macos":
        choices = [
            ("Adobe Acrobat / Reader", "acrobat"),
            ("System default PDF reader", "default"),
            ("Preview", "preview"),
            ("Zotero PDF reader instead", "zotero"),
        ]
        default = "acrobat"
    else:
        choices = [
            ("System default PDF reader", "default"),
            ("Zotero PDF reader instead", "zotero"),
        ]
        default = "default"
    return choose_action(
        "PDF reader observation mode",
        choices,
        default=default,
    ) or "default"


def pdf_reader_label(reader: str) -> str:
    return {
        "default": "system default PDF reader",
        "controlled": "controlled browser PDF reader",
        "preview": "Preview",
        "acrobat": "Adobe Acrobat / Reader",
        "zotero": "Zotero PDF reader",
    }.get(reader, reader or "system default PDF reader")


def print_pdf_reader_instructions(reader: str, path: Path, paper_ref: str = "") -> None:
    paper_text = f" for {paper_ref}" if paper_ref else ""
    print(f"- Reading target: {path}{paper_text}")
    if reader == "preview":
        print("Preview instructions: add highlights/comments, then close the PDF window or use File > Save before returning.")
    elif reader == "acrobat":
        shortcut = "Cmd+S" if platform_key() == "macos" else "Ctrl+S"
        print(f"Acrobat instructions: add highlights/comments, then use {shortcut} / File > Save before returning.")
    elif reader == "zotero":
        print("Zotero instruction: use the Zotero PDF bridge instead, because Zotero stores annotations in its local database.")
    else:
        print("Reader instructions: add highlights/comments, save the PDF file, then return here.")
    print("Tracking boundary: this bridge reads saved annotations from the PDF file. Unsaved reader UI actions are not visible without a reader-specific plugin or accessibility bridge.")


def open_pdf_target(path: Path, reader: str) -> bool:
    application: str | Path | None = None
    if platform_key() == "macos" and reader == "preview":
        application = "Preview"
    elif platform_key() == "macos" and reader == "acrobat":
        application = "Adobe Acrobat"
    ok, detail = open_path(path, application=application)
    if not ok:
        print(detail)
    return ok


def apply_controlled_pdf_events(review: dict[str, Any], path: Path, paper_ref: str, events: list[dict[str, Any]]) -> dict[str, Any]:
    paper = find_paper_for_pdf_path(review, path, paper_ref)
    if not paper:
        paper, _ = upsert_paper(review, {"title": path.stem, "source_path": str(path), "local_pdf_path": str(path)}, source="controlled_pdf_reader")
    if not paper.get("local_pdf_path"):
        paper["local_pdf_path"] = str(path)
    checkpoints = []
    page_dwell: dict[str, float] = {}
    status = ""
    tags: list[str] = []
    for event in events:
        event_type = str(event.get("type") or "")
        if event_type == "controlled_pdf_page_dwell":
            page = str(event.get("page") or "")
            if page:
                page_dwell[page] = page_dwell.get(page, 0.0) + float(event.get("duration_seconds") or 0)
        elif event_type == "controlled_pdf_checkpoint":
            note = " ".join(str(event.get("note") or "").split())
            event_status = str(event.get("status") or "")
            if event_status in {"cite", "maybe", "reject", "read"}:
                status = event_status
            tag_text = str(event.get("tags") or "")
            for tag in re.split(r"[,;]", tag_text):
                cleaned = tag.strip()
                if cleaned and cleaned not in tags:
                    tags.append(cleaned)
            if note:
                checkpoints.append(
                    {
                        "time": now(),
                        "source": "controlled_pdf_reader",
                        "source_path": str(path),
                        "page": str(event.get("page") or ""),
                        "type": "reader-note",
                        "text": note,
                    }
                )
    existing_signatures = {
        json.dumps({"page": item.get("page"), "text": item.get("text"), "source": item.get("source")}, sort_keys=True)
        for item in paper.get("annotations", [])
        if isinstance(item, dict)
    }
    added = 0
    for annotation in checkpoints:
        signature = json.dumps({"page": annotation.get("page"), "text": annotation.get("text"), "source": annotation.get("source")}, sort_keys=True)
        if signature not in existing_signatures:
            paper.setdefault("annotations", []).append(annotation)
            existing_signatures.add(signature)
            added += 1
    if tags:
        existing_tags = list(paper.get("tags", []) or [])
        for tag in tags:
            if tag not in existing_tags:
                existing_tags.append(tag)
        paper["tags"] = existing_tags
    if status:
        paper["status"] = status
        paper.setdefault("notes", []).append({"time": now(), "kind": "controlled-pdf-judgment", "text": f"Marked {status} during controlled PDF reading."})
    if page_dwell:
        paper.setdefault("notes", []).append(
            {
                "time": now(),
                "kind": "controlled-pdf-dwell",
                "text": "; ".join(f"page {page}: {round(seconds, 1)}s" for page, seconds in sorted(page_dwell.items())),
            }
        )
    paper["updated_at"] = now()
    review["current_step"] = "close_reading"
    write_review_state(review)
    return {
        "paper_id": paper.get("id"),
        "added_notes": added,
        "page_count": len(page_dwell),
        "total_dwell_seconds": round(sum(page_dwell.values()), 1),
        "status": status,
        "tags": tags,
    }


def command_literature_observe_zotero(state: dict[str, Any], args: list[str]) -> None:
    review = load_literature_review_or_warn()
    if not review:
        return
    if not args:
        print("Usage: /literature-observe-zotero <zotero-export.bib|csv|json>")
        print("Use a Zotero export file, preferably one you overwrite after saving/tagging papers.")
        return
    export_path = Path(args[0]).expanduser()
    if export_path.suffix.lower() not in {".bib", ".bibtex", ".csv", ".json"}:
        print("Supported Zotero monitor files: .bib, .bibtex, .csv, .json")
        return
    before = snapshot_zotero_export(export_path)
    print("Zotero observation mode.")
    print(f"- Watching export file: {export_path}")
    print(f"- Before: {len(before.get('papers', []))} paper(s)")
    print("I will open Zotero. Add/save/tag papers, then export/overwrite this file.")
    print("When you are done, return here and press Enter.")
    if not confirm_action("Open Zotero?", default=True):
        print("Zotero observation cancelled.")
        return
    open_local_app("Zotero")
    input("Press Enter after you export/overwrite the Zotero file...")
    after = snapshot_zotero_export(export_path)
    diff = diff_zotero_snapshots(before, after)
    result = apply_zotero_diff(review, export_path, diff)
    context = {
        "id": len(state["literature_review_contexts"]) + 1,
        "path": str(LIT_REVIEW_STATE),
        "created_at": now(),
        "topic": review.get("topic", ""),
        "current_step": review.get("current_step", ""),
        "status": "zotero_observed",
        "event_count": len(diff.get("added", [])) + len(diff.get("changed", [])),
        "summary_lines": [
            f"Zotero export before/after: {diff['before_count']} -> {diff['after_count']} papers.",
            f"Added {len(diff['added'])}, changed {len(diff['changed'])}, removed {len(diff['removed'])}.",
            f"Applied to review state: created {result['created']}, updated {result['updated']}.",
        ],
    }
    state["literature_review_contexts"].append(context)
    log_event(state, "literature-observe-zotero", "; ".join(context["summary_lines"]))
    for line in context["summary_lines"]:
        print(line)
    show_next_step(review)


def split_zotero_bridge_args(args: list[str]) -> tuple[str, str]:
    db_path = ""
    collection = ""
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "--db" and index + 1 < len(args):
            db_path = args[index + 1]
            index += 2
            continue
        if arg == "--collection" and index + 1 < len(args):
            collection = args[index + 1]
            index += 2
            continue
        if not collection:
            collection = arg
        index += 1
    return db_path, collection


def zotero_item_change_summary(diff: dict[str, Any]) -> dict[str, Any]:
    tagged = noted = metadata_changed = 0
    collections_changed = 0
    changed_titles = []
    for change in diff.get("changed", []):
        before = change.get("before", {}) or {}
        after = change.get("after", {}) or {}
        title = str(after.get("title") or before.get("title") or "")
        if set(before.get("tags", []) or []) != set(after.get("tags", []) or []):
            tagged += 1
        if json.dumps(before.get("notes", []), sort_keys=True) != json.dumps(after.get("notes", []), sort_keys=True):
            noted += 1
        if set(before.get("collections", []) or []) != set(after.get("collections", []) or []):
            collections_changed += 1
        metadata_keys = {"title", "authors", "year", "venue", "url", "doi", "abstract"}
        if any(before.get(key) != after.get(key) for key in metadata_keys):
            metadata_changed += 1
        if title:
            changed_titles.append(title)
    return {
        "tagged": tagged,
        "noted": noted,
        "collections_changed": collections_changed,
        "metadata_changed": metadata_changed,
        "changed_titles": changed_titles,
    }


def zotero_collection_readback_lines(db_diff: dict[str, Any]) -> list[str]:
    collection_diff = db_diff.get("collections") or {}
    lines: list[str] = []
    added = collection_diff.get("added", []) or []
    removed = collection_diff.get("removed", []) or []
    renamed = collection_diff.get("renamed", []) or []
    reparented = collection_diff.get("reparented", []) or []
    membership_changed = collection_diff.get("membership_changed", []) or []
    if added:
        names = [str(item.get("collectionName") or item.get("collectionID")) for item in added[:4]]
        lines.append(f"You created {len(added)} Zotero collection(s): {', '.join(names)}.")
    if removed:
        names = [str(item.get("collectionName") or item.get("collectionID")) for item in removed[:4]]
        lines.append(f"You removed {len(removed)} Zotero collection(s): {', '.join(names)}.")
    for change in renamed[:4]:
        before = change.get("before", {}) or {}
        after = change.get("after", {}) or {}
        lines.append(
            f"You renamed Zotero collection '{before.get('collectionName')}' to '{after.get('collectionName')}'."
        )
    if len(renamed) > 4:
        lines.append(f"You renamed {len(renamed) - 4} additional Zotero collection(s).")
    if reparented:
        names = [str((change.get("after") or {}).get("collectionName") or (change.get("after") or {}).get("collectionID")) for change in reparented[:4]]
        lines.append(f"You reorganized collection hierarchy for {len(reparented)} collection(s): {', '.join(names)}.")
    for change in membership_changed[:5]:
        name = str(change.get("collectionName") or "Untitled collection")
        added_titles = change.get("added_titles", []) or []
        removed_titles = change.get("removed_titles", []) or []
        parts = []
        if added_titles:
            parts.append(f"added {len(added_titles)} paper(s)")
        if removed_titles:
            parts.append(f"removed {len(removed_titles)} paper(s)")
        if parts:
            preview_titles = added_titles[:2] or removed_titles[:2]
            preview = "; ".join(compact_text(str(title), 55) for title in preview_titles)
            lines.append(f"In Zotero collection '{name}', you {' and '.join(parts)}" + (f": {preview}." if preview else "."))
    if len(membership_changed) > 5:
        lines.append(f"You changed paper membership in {len(membership_changed) - 5} additional Zotero collection(s).")
    return lines


def zotero_readback_lines(
    db_diff: dict[str, Any],
    db_result: dict[str, Any],
    pdf_result: dict[str, Any] | None = None,
    live_summary: dict[str, Any] | None = None,
) -> list[str]:
    item_summary = zotero_item_change_summary(db_diff)
    pdf_result = pdf_result or {}
    live_summary = live_summary or {}
    paper_ids = db_result.get("paper_ids", []) or []
    attached_count = int(pdf_result.get("added_annotations") or 0)
    unmatched_count = int(pdf_result.get("stored_unmatched_annotations") or 0)
    lines = []
    if db_diff.get("added"):
        lines.append(f"You added {len(db_diff.get('added', []))} paper(s).")
    if db_diff.get("changed"):
        lines.append(f"You changed {len(db_diff.get('changed', []))} existing Zotero item(s).")
    if item_summary["tagged"]:
        lines.append(f"You tagged {item_summary['tagged']} paper(s).")
    if item_summary["noted"]:
        lines.append(f"You wrote or changed notes on {item_summary['noted']} paper(s).")
    if item_summary["collections_changed"]:
        lines.append(f"You changed collections for {item_summary['collections_changed']} paper(s).")
    lines.extend(zotero_collection_readback_lines(db_diff))
    if attached_count:
        lines.append(f"You highlighted/commented {attached_count} passage(s) that were attached to review papers.")
    if unmatched_count:
        lines.append(f"{unmatched_count} Zotero annotation(s) were saved as unmatched evidence because no review paper matched their Zotero parent item yet.")
    if paper_ids:
        lines.append(f"These Zotero changes were attached to review IDs: {', '.join(paper_ids[:8])}.")
    if live_summary.get("event_count"):
        lines.extend(live_summary.get("summary_lines", []))
    if not lines:
        lines.append("No saved Zotero changes were detected in this observation.")
    return lines


def zotero_duplicate_warnings(snapshot: dict[str, Any]) -> list[str]:
    by_key: dict[str, list[dict[str, Any]]] = {}
    for paper in snapshot.get("papers", []) or []:
        doi = str(paper.get("doi") or "").strip().lower()
        title = normalize_title(str(paper.get("title") or ""))
        key = f"doi:{doi}" if doi else f"title:{title}" if title else ""
        if not key:
            continue
        by_key.setdefault(key, []).append(paper)
    warnings = []
    for items in by_key.values():
        if len(items) < 2:
            continue
        title = str(items[0].get("title") or "Untitled")
        ids = ", ".join(str(item.get("zotero_item_id") or "?") for item in items)
        collections = sorted({collection for item in items for collection in (item.get("collections") or [])})
        detail = f"Duplicate Zotero records detected for '{compact_text(title, 70)}' (items {ids})"
        if collections:
            detail += f" across collections: {', '.join(collections[:4])}"
        warnings.append(detail + ".")
    return warnings


def scope_zotero_snapshot_to_review_papers(
    review: dict[str, Any],
    snapshot: dict[str, Any],
    paper_ids: list[str],
) -> dict[str, Any]:
    """Restrict a Zotero snapshot to an explicit review-session paper batch."""
    if not paper_ids:
        return snapshot
    scoped_items: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for paper_id in paper_ids:
        paper = find_paper(review, str(paper_id))
        if not paper:
            continue
        paper_key = str(paper.get("zotero_key") or "")
        paper_doi = str(paper.get("doi") or "").strip().lower()
        paper_title = normalize_title(str(paper.get("title") or ""))
        item = next(
            (
                candidate
                for candidate in snapshot.get("papers", []) or []
                if (
                    paper_key
                    and paper_key == str(candidate.get("zotero_key") or "")
                )
                or (
                    paper_doi
                    and paper_doi
                    == str(candidate.get("doi") or "").strip().lower()
                )
                or (
                    paper_title
                    and paper_title
                    == normalize_title(str(candidate.get("title") or ""))
                )
            ),
            None,
        )
        if not item:
            continue
        key = str(
            item.get("zotero_key")
            or item.get("zotero_item_id")
            or normalize_title(str(item.get("title") or ""))
        )
        if key and key in seen_keys:
            continue
        if key:
            seen_keys.add(key)
        scoped_items.append(item)
    return {**snapshot, "papers": scoped_items}


def annotation_text(annotation: dict[str, Any]) -> str:
    return " ".join(
        str(annotation.get(key) or "").strip()
        for key in ("text", "comment")
        if annotation.get(key)
    ).strip()


def recent_annotation_texts(paper: dict[str, Any], limit: int = 3) -> list[str]:
    texts = []
    for annotation in reversed(paper.get("annotations", []) or []):
        if not isinstance(annotation, dict):
            continue
        interpretation = annotation.get("interpretation") if isinstance(annotation.get("interpretation"), dict) else {}
        text = compact_text(str(interpretation.get("summary") or annotation_text(annotation)), 140)
        if text and text not in texts:
            texts.append(text)
        if len(texts) >= limit:
            break
    return list(reversed(texts))


def paper_theme_tags(paper: dict[str, Any]) -> list[str]:
    blob = " ".join(
        [
            str(paper.get("title") or ""),
            str(paper.get("abstract") or ""),
            " ".join(str(tag) for tag in paper.get("tags", []) or []),
            " ".join(annotation_text(annotation) for annotation in paper.get("annotations", []) or [] if isinstance(annotation, dict)),
            " ".join(str(note.get("text") or "") for note in paper.get("notes", []) or [] if isinstance(note, dict)),
        ]
    )
    theme_names = {
        "software engineering agents": "software engineering",
        "human-AI collaboration": "human-AI collaboration",
        "workflow provenance": "workflow provenance",
        "interaction history": "workflow provenance",
        "existing app handoff": "existing tools/apps",
        "literature review": "sensemaking",
        "paper discovery": "sensemaking",
    }
    themes = [
        theme_names[concept]
        for concept in extract_concepts(blob)
        if concept in theme_names
    ]
    lower = blob.lower()
    if any(marker in lower for marker in ("cli", "command-line", "command line", "chat", "conversational")):
        themes.append("CLI/chat interface")
    return list(dict.fromkeys(themes))


def classify_paper_readback_evidence(
    paper: dict[str, Any],
    task_target: str,
) -> dict[str, Any]:
    scope_facets = grounding_scope_facets(task_target)
    paper_prior = paper_scope_relevance_prior(paper, scope_facets)
    relations = []
    selected_annotation_ids = []
    for annotation in paper.get("annotations", []) or []:
        if not isinstance(annotation, dict):
            continue
        assessment = classify_annotation_task_evidence(
            annotation,
            scope_facets,
            paper_prior=paper_prior,
        )
        annotation_id = annotation_evidence_id(annotation)
        record = {
            "paper_id": str(paper.get("id") or ""),
            "annotation_id": annotation_id,
            "page": annotation.get("page"),
            "text": compact_text(annotation_text(annotation), 220),
            **assessment,
        }
        relations.append(record)
        if assessment["task_relevant"] and assessment["usable_page_evidence"]:
            selected_annotation_ids.append(annotation_id)
    counts: dict[str, int] = {}
    for relation in relations:
        label = str(relation.get("relation") or "unrelated")
        counts[label] = counts.get(label, 0) + 1
    return {
        "paper_id": str(paper.get("id") or ""),
        "paper_prior": paper_prior.get("max_semantic_score", 0.0),
        "paper_relevance_prior": paper_prior,
        "relations": relations,
        "relation_counts": counts,
        "selected_annotation_ids": selected_annotation_ids,
        "meaningful_annotation_count": sum(
            1 for relation in relations if relation.get("meaningful")
        ),
        "task_relevant_annotation_count": sum(
            1
            for relation in relations
            if relation.get("meaningful") and relation.get("task_relevant")
        ),
    }


def infer_paper_reading_intent(paper: dict[str, Any], annotation_count: int = 0, dwell_seconds: float = 0.0) -> str:
    status = str(paper.get("status") or "unread")
    note_kinds = {note.get("kind") for note in paper.get("notes", []) if isinstance(note, dict)}
    if status == "reject":
        return "likely rejected as out of scope"
    if status == "cite":
        return "likely important enough to cite"
    if status == "maybe":
        return "retained as candidate evidence"
    if status == "read":
        return "read / awaiting judgment"
    if annotation_count >= 3 or dwell_seconds >= 120:
        return "close reading / likely central"
    if annotation_count > 0 or dwell_seconds >= 30:
        return "active review / possibly useful"
    if "read-opened" in note_kinds:
        return "opened for inspection"
    return "available for review"


def paper_by_id(review: dict[str, Any], paper_id: str) -> dict[str, Any] | None:
    for paper in review.get("papers", []) or []:
        if str(paper.get("id") or "") == str(paper_id):
            return paper
    return None


def paper_for_live_item(review: dict[str, Any], item: dict[str, Any]) -> dict[str, Any] | None:
    key = str(item.get("key") or "")
    item_id = str(item.get("itemID") or "")
    title = str(item.get("title") or "")
    doi = str(item.get("DOI") or "")
    url = str(item.get("url") or "")
    for paper in review.get("papers", []) or []:
        if key and key == str(paper.get("zotero_key") or ""):
            return paper
        if item_id and item_id == str(paper.get("zotero_item_id") or ""):
            return paper
    for ref in (doi, title, url):
        paper = find_paper(review, ref)
        if paper:
            return paper
    return None


def zotero_live_dwell_by_paper(review: dict[str, Any], live_summary: dict[str, Any]) -> dict[str, float]:
    dwell_by_key = live_summary.get("dwell_seconds_by_key", {}) or {}
    items = list(live_summary.get("selected_items", []) or []) + list(live_summary.get("opened_readers", []) or [])
    item_by_key = {str(item.get("key") or item.get("itemID") or ""): item.get("item", item) for item in items if isinstance(item, dict)}
    dwell_by_paper: dict[str, float] = {}
    for key, seconds in dwell_by_key.items():
        item = item_by_key.get(str(key), {"key": key})
        paper = paper_for_live_item(review, item if isinstance(item, dict) else {})
        if paper:
            paper_id = str(paper.get("id") or "")
            dwell_by_paper[paper_id] = dwell_by_paper.get(paper_id, 0.0) + float(seconds or 0)
    return dwell_by_paper


def zotero_judgment_paper_ids(
    review: dict[str, Any],
    live_summary: dict[str, Any],
    pdf_result: dict[str, Any],
    dwell_by_paper: dict[str, float],
) -> list[str]:
    paper_ids = []
    for item_record in live_summary.get("opened_readers", []) or []:
        item = item_record.get("item", item_record) if isinstance(item_record, dict) else {}
        paper = paper_for_live_item(review, item if isinstance(item, dict) else {})
        if paper and paper.get("id"):
            paper_ids.append(str(paper["id"]))
    paper_ids.extend(
        str(paper_id)
        for paper_id, count in (pdf_result.get("annotations_by_paper", {}) or {}).items()
        if int(count or 0) > 0
    )
    paper_ids.extend(
        str(paper_id)
        for paper_id, seconds in dwell_by_paper.items()
        if float(seconds or 0) >= 30
    )
    return list(dict.fromkeys(paper_ids))


def zotero_snapshot_review_paper_ids(
    review: dict[str, Any],
    snapshot: dict[str, Any],
) -> list[str]:
    paper_ids = []
    for item in snapshot.get("papers", []) or []:
        if not isinstance(item, dict):
            continue
        live_item = {
            "key": item.get("zotero_key") or item.get("key"),
            "itemID": item.get("zotero_item_id") or item.get("itemID"),
            "title": item.get("title"),
            "DOI": item.get("doi") or item.get("DOI"),
            "url": item.get("url"),
        }
        paper = paper_for_live_item(review, live_item)
        if paper and paper.get("id"):
            paper_ids.append(str(paper["id"]))
    return list(dict.fromkeys(paper_ids))


def zotero_snapshot_tag_map(
    review: dict[str, Any],
    snapshot: dict[str, Any],
) -> dict[str, set[str]]:
    """Return exact, case-insensitive Zotero tags keyed by review paper ID."""
    tags_by_paper: dict[str, set[str]] = {}
    for item in snapshot.get("papers", []) or []:
        if not isinstance(item, dict):
            continue
        paper = paper_for_live_item(
            review,
            {
                "key": item.get("zotero_key") or item.get("key"),
                "itemID": item.get("zotero_item_id") or item.get("itemID"),
                "title": item.get("title"),
                "DOI": item.get("doi") or item.get("DOI"),
                "url": item.get("url"),
            },
        )
        if not paper or not paper.get("id"):
            continue
        tags_by_paper[str(paper["id"])] = {
            str(tag).strip().casefold()
            for tag in item.get("tags", []) or []
            if str(tag).strip()
        }
    return tags_by_paper


def sync_zotero_citation_preferences(
    review: dict[str, Any],
    snapshot: dict[str, Any],
    paper_ids: list[str],
) -> dict[str, list[str]]:
    """Apply Zotero's exact `cite` tag as the citation preference for read papers."""
    tags_by_paper = zotero_snapshot_tag_map(review, snapshot)
    cited: list[str] = []
    not_cited: list[str] = []
    for paper_id in dict.fromkeys(str(value) for value in paper_ids if value):
        paper = paper_by_id(review, paper_id)
        if not paper or paper_id not in tags_by_paper:
            continue
        zotero_tags = sorted(tags_by_paper[paper_id])
        paper["zotero_tags"] = zotero_tags
        if "cite" in tags_by_paper[paper_id]:
            if str(paper.get("status") or "") != "cite":
                mark_paper(
                    review,
                    paper_id,
                    "cite",
                    "Citation preference synchronized from the Zotero cite tag.",
                )
            cited.append(paper_id)
            continue
        # In an observed Zotero reading episode, absence of the cite tag means
        # the paper remains read but is outside the default synthesis range.
        if str(paper.get("status") or "") == "cite":
            paper["status"] = "read"
            paper["reading_status"] = "read"
            paper["updated_at"] = now()
            paper.setdefault("notes", []).append(
                {
                    "time": now(),
                    "kind": "citation-preference",
                    "text": "Zotero cite tag was absent; kept as read and excluded from the default cite range.",
                }
            )
        not_cited.append(paper_id)
    if cited or not_cited:
        write_review_state(review)
    return {"cited": cited, "not_cited": not_cited}


ZOTERO_COLOR_NAMES = {
    "#ffd400": "yellow",
    "#ff6666": "red",
    "#5fb236": "green",
    "#2ea8e5": "blue",
    "#a28ae5": "purple",
    "#e56eee": "magenta",
    "#f19837": "orange",
    "#aaaaaa": "gray",
}


def zotero_color_label(color: str) -> str:
    normalized = str(color or "").strip().lower()
    name = ZOTERO_COLOR_NAMES.get(normalized)
    return f"{name} ({normalized})" if name else normalized


def zotero_episode_annotation_colors(episode: dict[str, Any]) -> list[str]:
    return list(
        dict.fromkeys(
            str(color).strip().lower()
            for colors in (episode.get("annotation_colors_by_paper", {}) or {}).values()
            for color in colors or []
            if str(color).strip()
        )
    )


def render_zotero_annotation_checkpoint(
    review: dict[str, Any],
    episode: dict[str, Any],
) -> None:
    counts = episode.get("annotation_counts_by_paper", {}) or {}
    paper_ids = list(
        dict.fromkeys(
            list(counts)
            + [str(value) for value in episode.get("annotation_paper_ids", []) or []]
        )
    )
    rows: list[list[str]] = []
    for paper_id in paper_ids:
        paper = paper_by_id(review, paper_id)
        if not paper:
            continue
        annotations = [
            item for item in paper.get("annotations", []) or [] if isinstance(item, dict)
        ]
        usable_annotations = [
            annotation
            for annotation in annotations
            if annotation_quality_assessment(annotation).get("usable_page_evidence")
        ]
        # Review state is identity-deduplicated and authoritative. Episode
        # counters can observe one save in both a live diff and final DB sync.
        count = len(
            {
                annotation_evidence_id(annotation)
                for annotation in usable_annotations
            }
        )
        pages = list((episode.get("annotation_pages_by_paper", {}) or {}).get(paper_id, []) or [])
        if not pages:
            pages = paper_annotation_pages(paper)
        types = list((episode.get("annotation_types_by_paper", {}) or {}).get(paper_id, []) or [])
        colors = list((episode.get("annotation_colors_by_paper", {}) or {}).get(paper_id, []) or [])
        detail = ", ".join(types[:3]) or "annotation"
        if colors:
            detail += " · " + ", ".join(zotero_color_label(color) for color in colors[:3])
        rows.append(
            [
                paper_id,
                compact_text(str(paper.get("title") or "Untitled"), 38),
                str(count),
                ", ".join(str(page) for page in pages[:6]) or "-",
                detail,
                str(paper.get("status") or "read"),
            ]
        )
    print()
    print_compact_table(
        "Annotation Checkpoint",
        ["ID", "Paper", "Annotations", "Pages", "Type / color", "Use"],
        rows,
    )


def render_live_zotero_annotation_checkpoint(
    review: dict[str, Any],
) -> bool:
    active = active_literature_episodes(review, "zotero_reading")
    if not active:
        return False
    episode = active[-1]
    counts = episode.get("annotation_counts_by_paper", {}) or {}
    signature = "|".join(
        f"{paper_id}:{int(count or 0)}"
        for paper_id, count in sorted(counts.items())
        if int(count or 0) > 0
    )
    if not signature or signature == str(
        episode.get("live_annotation_checkpoint_signature") or ""
    ):
        return False
    print("Latest Zotero annotations synchronized from the active reading round.")
    render_zotero_annotation_checkpoint(review, episode)
    episode["live_annotation_checkpoint_signature"] = signature
    episode["live_annotation_checkpoint_shown_at"] = now()
    write_review_state(review, LIT_REVIEW_STATE)
    return True


def parse_annotation_color_meanings(
    statement: str,
    colors: list[str],
) -> dict[str, str]:
    meanings: dict[str, str] = {}
    all_aliases = list(
        dict.fromkeys(
            alias
            for color in colors
            for alias in (color.lower(), ZOTERO_COLOR_NAMES.get(color.lower(), ""))
            if alias
        )
    )
    next_color = "|".join(re.escape(alias) for alias in all_aliases)
    for color in colors:
        normalized = color.lower()
        aliases = [normalized, ZOTERO_COLOR_NAMES.get(normalized, "")]
        alias_pattern = "|".join(re.escape(alias) for alias in aliases if alias)
        match = re.search(
            rf"(?:{alias_pattern})\s*(?:=|:|means?|indicates?)\s*(.+?)"
            rf"(?=(?:;|\n|,\s*(?:{next_color})\s*(?:=|:|means?|indicates?))|$)",
            statement,
            flags=re.IGNORECASE,
        )
        if match:
            meanings[color] = match.group(1).strip(" ,.;")
    return meanings


def prepare_zotero_judgment_followup(
    review: dict[str, Any],
    episode: dict[str, Any],
    snapshot: dict[str, Any],
) -> None:
    """Queue only the citation ambiguity that Zotero state cannot resolve."""
    read_ids = list(
        dict.fromkeys(
            str(value)
            for value in episode.get("judgment_paper_ids", []) or []
            if value and paper_by_id(review, str(value))
        )
    )
    episode["judgment_paper_ids"] = read_ids
    mark_unread_papers_as_read(review, read_ids, source="Zotero workspace")
    citation_preferences = sync_zotero_citation_preferences(
        review,
        snapshot,
        read_ids,
    )
    cited_ids = set(citation_preferences["cited"])
    observed_annotation_ids = {
        str(value)
        for value in episode.get("annotation_paper_ids", []) or []
        if value and paper_by_id(review, str(value))
    }
    annotation_ids = {
        paper_id
        for paper_id in observed_annotation_ids
        if any(
            annotation_quality_assessment(annotation).get("usable_page_evidence")
            for annotation in (
                (paper_by_id(review, paper_id) or {}).get("annotations", []) or []
            )
            if isinstance(annotation, dict)
        )
    }
    followup_ids = [
        paper_id
        for paper_id in read_ids
        if paper_id in annotation_ids and paper_id not in cited_ids
    ]
    episode["cite_tag_paper_ids"] = list(citation_preferences["cited"])
    episode["citation_followup_paper_ids"] = followup_ids
    episode["judgment_scope_paper_ids"] = read_ids
    episode["judgment_followup_status"] = "pending" if followup_ids else "completed"
    episode["judgment_followup_requires_selection"] = False
    has_annotations = bool(annotation_ids)
    episode["annotation_checkpoint_status"] = (
        "pending" if has_annotations else "completed"
    )
    colors = zotero_episode_annotation_colors(episode)
    policy = review.get("annotation_color_semantics", {}) or {}
    known_colors = set(policy.get("observed_colors", []) or [])
    needs_color_clarification = len(colors) > 1 and (
        str(policy.get("status") or "unasked") == "unasked"
        or (
            str(policy.get("status") or "") == "defined"
            and bool(set(colors) - known_colors)
        )
    )
    episode["annotation_color_semantics_status"] = (
        "pending" if needs_color_clarification else "completed"
    )
    episode["annotation_colors_observed"] = colors
    episode["judgment_scope_version"] = 4


def recover_zotero_collection_evidence(
    review: dict[str, Any],
    episode: dict[str, Any],
) -> dict[str, Any]:
    cached_snapshot = episode.get("before_db") or {}
    recovery_paper_ids = list(
        dict.fromkeys(
            [
                str(value)
                for key in (
                    "scope_paper_ids",
                    "paper_ids",
                    "judgment_paper_ids",
                    "annotation_paper_ids",
                )
                for value in episode.get(key, []) or []
                if value
            ]
            or [
                str(paper.get("id") or "")
                for paper in current_review_papers(review)
                if paper.get("id")
            ]
        )
    )
    fresh_snapshot = read_zotero_episode_snapshot(review, episode)
    snapshot = fresh_snapshot
    if not fresh_snapshot.get("ok") and cached_snapshot.get("ok"):
        snapshot = scope_zotero_snapshot_to_review_papers(
            review,
            cached_snapshot,
            recovery_paper_ids,
        )
        if not recovery_paper_ids and not episode.get("collection"):
            snapshot = {**snapshot, "papers": []}
    if not snapshot.get("ok"):
        return {"ok": False, "paper_ids": [], "annotation_paper_ids": []}
    synced = upsert_zotero_bridge_items(
        review,
        snapshot.get("papers", []),
        source="zotero_final_collection_recovery",
    )
    cached_pdf_snapshot = episode.get("before_pdf") or {}
    parent_item_ids = zotero_snapshot_parent_item_ids(snapshot)
    fresh_pdf_snapshot = read_zotero_pdf_annotations(
        str(episode.get("db_path") or ""),
        parent_item_ids=parent_item_ids,
    )
    if fresh_pdf_snapshot.get("ok"):
        pdf_snapshot = fresh_pdf_snapshot
    elif cached_pdf_snapshot.get("ok"):
        allowed_parent_ids = {str(value) for value in parent_item_ids}
        pdf_snapshot = {
            **cached_pdf_snapshot,
            "annotations": [
                annotation
                for annotation in cached_pdf_snapshot.get("annotations", []) or []
                if str(annotation.get("zotero_parent_item_id") or "")
                in allowed_parent_ids
            ],
        }
    else:
        pdf_snapshot = fresh_pdf_snapshot
    annotation_result: dict[str, Any] = {
        "paper_ids": [],
        "added_annotations": 0,
        "annotations_by_paper": {},
    }
    if pdf_snapshot.get("ok"):
        parent_ids = {
            str(item.get("zotero_item_id"))
            for item in snapshot.get("papers", []) or []
            if item.get("zotero_item_id") is not None
        }
        scoped_annotations = [
            annotation
            for annotation in pdf_snapshot.get("annotations", []) or []
            if str(annotation.get("zotero_parent_item_id") or "") in parent_ids
        ]
        annotation_result = apply_zotero_pdf_annotation_diff(
            review,
            {
                "kind": "zotero_pdf_reader",
                "session_id": str(episode.get("id") or "zotero-final-recovery"),
                "added": scoped_annotations,
                "updated": [],
                "removed": [],
                "errors": [],
            },
        )
        episode["before_pdf"] = pdf_snapshot
    episode["before_db"] = snapshot
    episode["paper_ids"] = list(
        dict.fromkeys(
            list(episode.get("paper_ids", []) or [])
            + list(synced.get("paper_ids", []) or [])
            + list(annotation_result.get("paper_ids", []) or [])
        )
    )
    episode["annotation_paper_ids"] = list(
        dict.fromkeys(
            list(episode.get("annotation_paper_ids", []) or [])
            + list(annotation_result.get("paper_ids", []) or [])
        )
    )
    for target_key, source_key in (
        ("annotation_counts_by_paper", "annotations_by_paper"),
        ("annotation_comment_counts_by_paper", "annotation_comment_counts_by_paper"),
    ):
        target = episode.setdefault(target_key, {})
        for paper_id, count in (annotation_result.get(source_key, {}) or {}).items():
            target[str(paper_id)] = int(target.get(str(paper_id)) or 0) + int(count or 0)
    for target_key, source_key in (
        ("annotation_pages_by_paper", "annotation_pages_by_paper"),
        ("annotation_colors_by_paper", "annotation_colors_by_paper"),
        ("annotation_types_by_paper", "annotation_types_by_paper"),
    ):
        target = episode.setdefault(target_key, {})
        for paper_id, values in (annotation_result.get(source_key, {}) or {}).items():
            target[str(paper_id)] = list(
                dict.fromkeys(
                    list(target.get(str(paper_id), []) or [])
                    + [str(value) for value in values or [] if value not in (None, "")]
                )
            )
    read_ids = list(
        dict.fromkeys(
            list(episode.get("judgment_paper_ids", []) or [])
            + list(episode.get("paper_ids", []) or [])
        )
    )
    sync_zotero_citation_preferences(review, snapshot, read_ids)
    final_sync_ok = bool(fresh_snapshot.get("ok") and fresh_pdf_snapshot.get("ok"))
    if final_sync_ok:
        episode["final_evidence_sync_version"] = 1
        episode["final_evidence_synced_at"] = now()
    write_review_state(review)
    return {
        "ok": final_sync_ok,
        "paper_ids": list(synced.get("paper_ids", []) or []),
        "annotation_paper_ids": list(annotation_result.get("paper_ids", []) or []),
        "added_annotations": int(annotation_result.get("added_annotations") or 0),
        "snapshot": snapshot,
        "db_error": str(fresh_snapshot.get("error") or ""),
        "annotation_error": str(fresh_pdf_snapshot.get("error") or ""),
    }


def process_pending_zotero_judgment_followups(
    state: dict[str, Any],
    review: dict[str, Any],
) -> bool:
    if not interactive_available():
        return False
    finalized = [
        episode
        for episode in review.get("episodes", []) or []
        if isinstance(episode, dict)
        and str(episode.get("kind") or "") == "zotero_reading"
        and str(episode.get("status") or "") == "finalized"
    ]
    if finalized:
        latest = finalized[-1]
        recovery: dict[str, Any] = {}
        if int(latest.get("final_evidence_sync_version") or 0) < 1:
            recovery = recover_zotero_collection_evidence(review, latest)
        if int(latest.get("judgment_scope_version") or 0) < 4:
            snapshot = recovery.get("snapshot") or read_zotero_snapshot(
                str(latest.get("db_path") or ""),
                str(latest.get("collection") or ""),
            )
            prepare_zotero_judgment_followup(review, latest, snapshot)
            write_review_state(review)
    pending = [
        episode
        for episode in review.get("episodes", []) or []
        if isinstance(episode, dict)
        and str(episode.get("kind") or "") == "zotero_reading"
        and str(episode.get("status") or "") == "finalized"
        and any(
            str(episode.get(key) or "") == "pending"
            for key in (
                "annotation_checkpoint_status",
                "annotation_color_semantics_status",
                "judgment_followup_status",
            )
        )
    ]
    if not pending:
        legacy = [
            episode
            for episode in review.get("episodes", []) or []
            if isinstance(episode, dict)
            and str(episode.get("kind") or "") == "zotero_reading"
            and str(episode.get("status") or "") == "finalized"
            and not any(
                episode.get(key)
                for key in (
                    "annotation_checkpoint_status",
                    "annotation_color_semantics_status",
                    "judgment_followup_status",
                )
            )
            and str(episode.get("finalization_reason") or "")
            in {"zotero_closed", "zotero_process_closed"}
        ]
        if legacy:
            episode = legacy[-1]
            prepare_zotero_judgment_followup(
                review,
                episode,
                episode.get("before_db") or {},
            )
    handled = False
    citation_range_confirmed = False
    for episode in review.get("episodes", []) or []:
        if (
            not isinstance(episode, dict)
            or str(episode.get("kind") or "") != "zotero_reading"
            or str(episode.get("status") or "") != "finalized"
            or not any(
                str(episode.get(key) or "") == "pending"
                for key in (
                    "annotation_checkpoint_status",
                    "annotation_color_semantics_status",
                    "judgment_followup_status",
                )
            )
        ):
            continue
        if str(episode.get("annotation_checkpoint_status") or "") == "pending":
            render_zotero_annotation_checkpoint(review, episode)
            episode["annotation_checkpoint_status"] = "completed"
            episode["annotation_checkpoint_completed_at"] = now()
            handled = True

        if str(episode.get("annotation_color_semantics_status") or "") == "pending":
            colors = list(episode.get("annotation_colors_observed", []) or [])
            print()
            response = choose_action(
                "System noticed that you used different highlight colors for paper "
                "annotations. Is there any special meaning for each color?",
                [("Yes, define the color meanings", "yes"), ("No, treat them equally", "no")],
                default="no",
            )
            if response == "yes":
                color_list = ", ".join(zotero_color_label(color) for color in colors)
                statement = prompt_text(
                    "Describe each color's meaning (for example: yellow = key finding; "
                    f"red = limitation). Detected: {color_list}"
                )
                deterministic_meanings = parse_annotation_color_meanings(
                    statement,
                    colors,
                )
                with ui_working("Interpreting annotation color meanings..."):
                    llm_meanings, llm_source = (
                        analyze_annotation_color_semantics_with_claude(
                            statement,
                            {
                                color: zotero_color_label(color)
                                for color in colors
                            },
                        )
                    )
                meanings = dict(deterministic_meanings)
                meanings.update(llm_meanings or {})
                set_annotation_color_semantics(
                    review,
                    colors,
                    meanings=meanings,
                    statement=statement,
                )
                print_compact_table(
                    "Annotation Color Meanings",
                    ["Color", "Meaning"],
                    [
                        [zotero_color_label(color), meanings.get(color, "unspecified")]
                        for color in colors
                    ],
                )
                if not llm_meanings and llm_source:
                    ui_warning(
                        "The LLM interpretation was unavailable; the system used "
                        "the meanings it could parse directly from your statement."
                    )
                print(
                    "Annotation color meanings were saved to the review state and "
                    "applied to the corresponding annotations."
                )
            else:
                set_annotation_color_semantics(
                    review,
                    colors,
                    equal_importance=True,
                )
                print(
                    "Annotation colors will be treated as equally important with no "
                    "special meaning."
                )
            episode["annotation_color_semantics_status"] = "completed"
            episode["annotation_color_semantics_completed_at"] = now()
            handled = True

        paper_ids = list(
            dict.fromkeys(
                str(value)
                for value in episode.get("citation_followup_paper_ids", []) or []
                if value and paper_by_id(review, str(value))
            )
        )
        cited_ids: list[str] = []
        judgment_pending = str(episode.get("judgment_followup_status") or "") == "pending"
        if judgment_pending and paper_ids:
            choices = [
                (selection_label_for_paper(paper), paper_id)
                for paper_id in paper_ids
                if (paper := paper_by_id(review, paper_id))
            ]
            print()
            ui_warning(
                "These papers received new annotations but do not have a Zotero "
                "cite tag. Select only the papers you want to cite."
            )
            while True:
                cited_ids = choose_many_with_arrows(
                    "Which annotated papers should be cited?",
                    choices,
                    default_values=[],
                )
                if cited_ids:
                    break
                if confirm_action(
                    "No papers are selected. Keep the current citation range and return?",
                    default=True,
                ):
                    break
                print("Reopening the citation selector.")
            if cited_ids:
                for paper_id in cited_ids:
                    mark_paper(
                        review,
                        paper_id,
                        "cite",
                        "User confirmed citation after Zotero annotation read-back.",
                    )
                not_cited = [
                    paper_id for paper_id in paper_ids if paper_id not in cited_ids
                ]
                confirmed_ids = synthesis_citation_range_paper_ids(review)
                review["synthesis_citation_range"] = {
                    "paper_ids": confirmed_ids,
                    "source": "explicit_user_selection",
                    "confirmed_at": now(),
                }
                print(
                    "Synthesis citation range saved: "
                    + ", ".join(confirmed_ids)
                    + "."
                )
                citation_range_confirmed = True
                if not_cited:
                    print(f"Kept as read, not cited: {', '.join(not_cited)}.")
            else:
                print(
                    "Citation range unchanged; these papers remain read and can be "
                    "selected again with /literature-citations."
                )
        if judgment_pending:
            episode["judgment_followup_status"] = (
                "completed" if cited_ids else "deferred"
            )
            if cited_ids:
                episode["judgment_followup_completed_at"] = now()
            episode["judgment_followup_paper_ids"] = paper_ids
            episode["judgment_followup_cited_paper_ids"] = cited_ids
            handled = True
        episode["updated_at"] = now()
        write_review_state(review)
        if judgment_pending:
            log_event(
                state,
                "literature-zotero-judgment-followup",
                (
                    f"Completed Zotero citation follow-up for {episode.get('id')}: "
                    + ", ".join(cited_ids)
                    if cited_ids
                    else f"Deferred Zotero citation follow-up for {episode.get('id')}"
                ),
            )
    if (
        citation_range_confirmed
        and str(review.get("workflow_origin") or "") == "corpus_first"
    ):
        _continue_after_citation_range(state, review)
    return handled


def process_pending_search_close_reading_followups(
    state: dict[str, Any],
    review: dict[str, Any],
) -> bool:
    """Offer Zotero close reading after a completed observed search."""
    if not interactive_available():
        return False
    pending = [
        episode
        for episode in review.get("episodes", []) or []
        if isinstance(episode, dict)
        and str(episode.get("kind") or "") == "search"
        and str(episode.get("status") or "") == "finalized"
        and str(episode.get("close_reading_followup_status") or "") == "pending"
    ]
    if not pending:
        return False
    episode = pending[-1]
    paper_ids = [
        str(paper_id)
        for paper_id in episode.get("close_reading_paper_ids", []) or []
        if paper_id
    ]
    print()
    continue_reading = confirm_action(
        "Continue to Zotero for close reading now?",
        default=True,
    )
    episode["close_reading_followup_status"] = (
        "accepted" if continue_reading else "deferred"
    )
    episode["close_reading_followup_completed_at"] = now()
    write_review_state(review)
    log_event(
        state,
        "literature-search-close-reading-followup",
        f"{'Accepted' if continue_reading else 'Deferred'} Zotero close reading "
        f"after {episode.get('id')} for {len(paper_ids)} paper(s)",
    )
    if continue_reading:
        command_literature_observe_zotero_live(state, [])
    else:
        print(
            "Zotero import deferred. The downloaded papers will be imported "
            "when you next open the Zotero workspace."
        )
    return True


def mark_unread_papers_as_read(
    review: dict[str, Any],
    paper_ids: list[str],
    *,
    source: str,
) -> list[str]:
    marked = []
    for paper_id in dict.fromkeys(str(value) for value in paper_ids if value):
        paper = paper_by_id(review, paper_id)
        if not paper or paper_reading_completion(paper) == "read":
            continue
        mark_paper(
            review,
            paper_id,
            "read",
            f"Read during observed {source} session; relevance judgment is still pending.",
        )
        marked.append(paper_id)
    if marked:
        write_review_state(review)
    return marked


def build_literature_readback(
    review: dict[str, Any],
    paper_ids: list[str],
    annotations_by_paper: dict[str, int] | None = None,
    dwell_by_paper: dict[str, float] | None = None,
    source: str = "reading",
    request: str = "",
) -> dict[str, Any]:
    annotations_by_paper = annotations_by_paper or {}
    dwell_by_paper = dwell_by_paper or {}
    rows = []
    recommendations = []
    aggregate_theme_counts: dict[str, int] = {}
    task_frame = build_task_frame(
        request or f"summarize literature evidence about {review.get('topic', '')}",
        domain_hint="literature_review",
    )
    task_target = " ".join(
        task_frame.get("scope_facets", [])
        or task_frame.get("positive_constraints", [])
        or [str(review.get("topic") or "")]
    )
    evidence_relations = []
    selected_annotation_ids: set[str] = set()
    unique_ids = []
    for paper_id in paper_ids:
        if paper_id and paper_id not in unique_ids:
            unique_ids.append(paper_id)
    for paper_id in unique_ids:
        paper = paper_by_id(review, paper_id)
        if not paper:
            continue
        annotation_count = int(annotations_by_paper.get(paper_id) or 0)
        dwell_seconds = float(dwell_by_paper.get(paper_id) or 0)
        themes = paper_theme_tags(paper)
        for theme in themes:
            aggregate_theme_counts[theme] = aggregate_theme_counts.get(theme, 0) + 1
        intent = infer_paper_reading_intent(paper, annotation_count, dwell_seconds)
        evidence = []
        if annotation_count:
            evidence.append(f"{annotation_count} annotation(s)")
        if dwell_seconds:
            evidence.append(f"{round(dwell_seconds)}s dwell")
        if paper.get("tags"):
            evidence.append("tags: " + ", ".join(str(tag) for tag in paper.get("tags", [])[:3]))
        pages = paper_annotation_pages(paper)
        if pages:
            evidence.append("pages: " + ", ".join(pages[:5]) + ("..." if len(pages) > 5 else ""))
        annotation_theme_counts = paper_annotation_theme_counts(paper)
        if annotation_theme_counts:
            for theme, count in annotation_theme_counts.items():
                aggregate_theme_counts[theme] = aggregate_theme_counts.get(theme, 0) + count
            top_themes = sorted(annotation_theme_counts.items(), key=lambda item: item[1], reverse=True)
            evidence.append("annotation themes: " + ", ".join(theme for theme, _count in top_themes[:2]))
        semantic_evidence = classify_paper_readback_evidence(paper, task_target)
        evidence_relations.append(semantic_evidence)
        selected_annotation_ids.update(semantic_evidence["selected_annotation_ids"])
        relation_counts = semantic_evidence.get("relation_counts", {})
        if relation_counts:
            evidence.append(
                "task evidence: "
                + ", ".join(
                    f"{label}={count}"
                    for label, count in sorted(relation_counts.items())
                )
            )
        if not evidence:
            evidence.append("opened/matched")
        rows.append(
            [
                paper_id,
                compact_text(str(paper.get("title") or ""), 42),
                intent,
                "; ".join(evidence),
            ]
        )
        selected_ids_for_paper = set(semantic_evidence["selected_annotation_ids"])
        snippets = []
        for annotation in paper.get("annotations", []) or []:
            if (
                not isinstance(annotation, dict)
                or annotation_evidence_id(annotation) not in selected_ids_for_paper
            ):
                continue
            interpretation = (
                annotation.get("interpretation")
                if isinstance(annotation.get("interpretation"), dict)
                else {}
            )
            snippet = compact_text(
                str(interpretation.get("summary") or annotation_text(annotation)),
                140,
            )
            if snippet and snippet not in snippets:
                snippets.append(snippet)
        if snippets:
            recommendations.append(f"{paper_id}: annotation focus - " + " / ".join(snippets[:2]))
    dominant = sorted(aggregate_theme_counts.items(), key=lambda item: item[1], reverse=True)
    if dominant:
        top_theme, top_count = dominant[0]
        if top_theme == "software engineering" and top_count >= max(2, len(unique_ids) // 2):
            recommendations.append("Many useful signals are software-engineering focused; narrow or broaden the next search depending on whether coding agents are central to the paper.")
        elif top_theme == "CLI/chat interface":
            recommendations.append("CLI/chat interface evidence is emerging; search next for grounding, provenance, and external-tool handoff around these interfaces.")
        elif top_theme == "workflow provenance":
            recommendations.append("Workflow provenance appears relevant; search next for interaction history, trace capture, and read-back systems.")
    central = [
        paper_id
        for paper_id in unique_ids
        if int(annotations_by_paper.get(paper_id) or 0) >= 3 or float(dwell_by_paper.get(paper_id) or 0) >= 120
    ]
    if central:
        recommendations.append(f"{', '.join(central[:3])} seem central from reading effort; consider checking their references/cited-by papers next.")
    if not recommendations:
        recommendations.append("No strong direction emerged yet; continue close reading or mark papers cite/maybe/reject to sharpen the review state.")
    semantic_observations = rebuild_semantic_observations(
        review,
        unique_ids,
        source=source,
    )
    filtered_observations = []
    for observation in semantic_observations:
        refs = [
            ref
            for ref in observation.get("evidence_refs", []) or []
            if isinstance(ref, dict)
            and str(ref.get("annotation_id") or "") in selected_annotation_ids
        ]
        if observation.get("evidence_refs") and not refs:
            continue
        scoped = dict(observation)
        if refs:
            scoped["evidence_refs"] = refs
            scoped["readback_filter"] = "task_relevant_annotation_subset"
        else:
            scoped["readback_filter"] = "explicit_paper_judgment"
        filtered_observations.append(scoped)
    relation_totals: dict[str, int] = {}
    meaningful_total = 0
    task_relevant_total = 0
    meaningful_outside_scope = 0
    for paper_result in evidence_relations:
        for label, count in paper_result.get("relation_counts", {}).items():
            relation_totals[label] = relation_totals.get(label, 0) + int(count)
        meaningful_total += int(paper_result.get("meaningful_annotation_count") or 0)
        task_relevant_total += int(paper_result.get("task_relevant_annotation_count") or 0)
        meaningful_outside_scope += sum(
            1
            for relation in paper_result.get("relations", []) or []
            if relation.get("meaningful") and not relation.get("task_relevant")
        )
    filtered_noise = relation_totals.get("unrelated", 0) + relation_totals.get("method_background", 0)
    if filtered_noise:
        recommendations.append(
            f"Filtered {filtered_noise} annotation(s) that were method/background-only or unrelated to the current task."
        )
    if meaningful_outside_scope:
        recommendations.append(
            f"Retained {meaningful_outside_scope} meaningful annotation(s) in review memory even though they do not support this task scope."
        )
    return {
        "source": source,
        "task_frame": task_frame,
        "task_target": task_target,
        "rows": rows,
        "theme_counts": aggregate_theme_counts,
        "recommendations": recommendations,
        "evidence_relations": evidence_relations,
        "relation_counts": relation_totals,
        "annotation_quality": {
            "meaningful": meaningful_total,
            "task_relevant": task_relevant_total,
            "meaningful_outside_scope": meaningful_outside_scope,
        },
        "semantic_observations": filtered_observations,
    }


def literature_readback_lines(readback: dict[str, Any]) -> list[str]:
    lines = []
    for row in readback.get("rows", []):
        lines.append(f"{row[0]}: {row[2]} ({row[3]})")
    themes = readback.get("theme_counts", {})
    if themes:
        theme_line = "Theme signals: " + ", ".join(f"{theme}={count}" for theme, count in sorted(themes.items(), key=lambda item: item[1], reverse=True))
        lines.append(theme_line)
    relation_counts = readback.get("relation_counts", {})
    annotation_quality = readback.get("annotation_quality", {})
    if annotation_quality:
        lines.append(
            "Annotation quality: "
            f"meaningful={annotation_quality.get('meaningful', 0)}, "
            f"task-relevant={annotation_quality.get('task_relevant', 0)}, "
            f"meaningful-outside-scope={annotation_quality.get('meaningful_outside_scope', 0)}"
        )
    if relation_counts:
        lines.append(
            "Task-evidence filter: "
            + ", ".join(
                f"{label}={count}"
                for label, count in sorted(relation_counts.items())
            )
        )
    for recommendation in readback.get("recommendations", [])[:5]:
        lines.append(f"Next: {recommendation}")
    for observation in readback.get("semantic_observations", [])[:4]:
        observed = str(observation.get("observed_fact") or "")
        interpreted = str(observation.get("content_interpretation") or observation.get("claim") or "")
        intent = observation.get("intent_inference") if isinstance(observation.get("intent_inference"), dict) else {}
        if observed:
            lines.append(f"Observed: {observed}")
        if interpreted:
            lines.append(f"Interpreted: {compact_text(interpreted, 180)}")
        if intent:
            lines.append(
                f"Inferred intent ({intent.get('confidence', '?')}): {intent.get('label', '')}"
            )
    return lines


def annotation_page_readback_lines(prefix: str, result: dict[str, Any]) -> list[str]:
    pages = result.get("pages_touched") or []
    page_counts = result.get("page_annotation_counts") or {}
    lines = []
    if pages:
        lines.append(f"{prefix} annotated page(s): {', '.join(str(page) for page in pages[:10])}.")
        if page_counts:
            top_page, top_count = sorted(page_counts.items(), key=lambda item: int(item[1]), reverse=True)[0]
            lines.append(f"{prefix} most annotated page: {top_page} ({top_count} annotation(s)).")
    return lines


def print_literature_readback(readback: dict[str, Any]) -> list[str]:
    rows = readback.get("rows", [])
    if rows:
        print_compact_table("Paper-Level Read-Back", ["ID", "Paper", "Inferred intent", "Evidence"], rows, "35;1")
    lines = literature_readback_lines(readback)
    for line in lines:
        print(line)
    return lines


def ask_status_after_readback(review: dict[str, Any], paper_ids: list[str]) -> None:
    if not interactive_available():
        return
    for paper_id in paper_ids:
        paper = paper_by_id(review, paper_id)
        if not paper:
            continue
        current_status = str(paper.get("status") or "unread")
        choice = choose_action(
            f"How should I mark {paper_id} after this reading?",
            [
                ("Read, not judged yet", "read"),
                ("Maybe keep for now", "maybe"),
                ("Cite / useful", "cite"),
                ("Reject / not useful", "reject"),
                ("Leave status unchanged", "unchanged"),
            ],
            default="read" if current_status in {"unread", "read"} else "unchanged",
        )
        if choice in {"cite", "maybe", "reject", "read"} and choice != current_status:
            try:
                reason = (
                    "Read during Zotero/PDF observation; relevance judgment is still pending."
                    if choice == "read"
                    else "Judged after Zotero/PDF read-back."
                )
                mark_paper(review, paper_id, choice, reason)
            except ValueError as error:
                print(error)
    write_review_state(review)


def command_literature_install_zotero_bridge(state: dict[str, Any], args: list[str]) -> None:
    profile = args[0] if args else None
    result = install_zotero_live_plugin(profile)
    if not result.get("ok"):
        print(f"Zotero live bridge install failed: {result.get('error')}")
        if result.get("xpi_path"):
            print(f"Built plugin package: {result['xpi_path']}")
        return
    print("Prepared Zotero live bridge plugin package.")
    for path in result.get("installed", []):
        print(f"- {path}")
    print("Restart Zotero once so it registers the plugin.")
    print("If Zotero lists it as disabled, open Tools -> Plugins and enable Parallax Zotero Bridge once.")
    paths = live_bridge_paths()
    print(f"Live events will be written to: {paths['events']}")
    log_event(state, "literature-install-zotero-bridge", f"Installed Zotero bridge into {len(result.get('installed', []))} profile(s)")


def command_literature_zotero_collections(state: dict[str, Any], args: list[str]) -> None:
    db_path, _ = split_zotero_bridge_args(args)
    snapshot = read_zotero_snapshot(db_path)
    print(render_collections(snapshot))
    if snapshot.get("ok"):
        log_event(state, "literature-zotero-collections", f"Read {len(snapshot.get('collections', []))} Zotero collection(s)")


def command_literature_clean_zotero_temp(state: dict[str, Any], args: list[str]) -> None:
    result = cleanup_zotero_temp_copies()
    manifest_result = cleanup_zotero_import_manifests()
    removed = result.get("removed", [])
    manifest_removed = manifest_result.get("removed", [])
    errors = list(result.get("errors", [])) + list(manifest_result.get("errors", []))
    print(f"Removed {len(removed)} Zotero temporary database cop{'y' if len(removed) == 1 else 'ies'}.")
    print(f"Removed {len(manifest_removed)} stale Zotero import manifest file{'s' if len(manifest_removed) != 1 else ''}.")
    if errors:
        print(f"{len(errors)} folder(s) could not be removed:")
        for item in errors:
            print(f"- {item.get('path')}: {item.get('error')}")
    log_event(state, "literature-clean-zotero-temp", f"Removed {len(removed)} Zotero temporary database copies and {len(manifest_removed)} import manifests")


def choose_zotero_collection(db_path: str = "") -> str:
    snapshot = read_zotero_snapshot(db_path, include_papers=False)
    if not snapshot.get("ok"):
        print(f"Could not read Zotero collections: {snapshot.get('error')}")
        return prompt_text("Zotero collection name or ID (blank for all library items)", default="")
    collections = snapshot.get("collections", []) or []
    if not interactive_available() or not collections:
        if not collections:
            print("No Zotero collections found; using all library items.")
        return ""
    choices = [("All library items", "")]
    for collection in collections:
        collection_id = str(collection.get("collectionID") or "")
        name = str(collection.get("collectionName") or collection_id)
        choices.append((f"{name} ({collection_id})", collection_id))
    choices.append(("Enter collection manually", "__manual__"))
    selected = choose_action("Which Zotero collection should I observe?", choices, default="")
    if selected == "__manual__":
        return prompt_text("Zotero collection name or ID (blank for all library items)", default="")
    return selected or ""


def zotero_collection_label(snapshot: dict[str, Any], collection: str = "") -> str:
    if not collection:
        return "all library items"
    for item in snapshot.get("collections", []) or []:
        collection_id = str(item.get("collectionID") or "")
        if collection_id == str(collection):
            name = str(item.get("collectionName") or collection_id)
            return f"{name} ({collection_id})"
    return str(collection)


def command_literature_import_zotero_db(state: dict[str, Any], args: list[str]) -> None:
    review = load_literature_review_or_warn()
    if not review:
        return
    db_path, collection = split_zotero_bridge_args(args)
    snapshot = read_zotero_snapshot(db_path, collection)
    if not snapshot.get("ok"):
        print(f"Zotero bridge failed: {snapshot.get('error')}")
        return
    result = upsert_zotero_bridge_items(review, snapshot.get("papers", []), source="zotero_local_db")
    context = {
        "id": len(state["literature_review_contexts"]) + 1,
        "path": str(LIT_REVIEW_STATE),
        "created_at": now(),
        "topic": review.get("topic", ""),
        "current_step": review.get("current_step", ""),
        "status": "zotero_db_imported",
        "event_count": result["read"],
        "summary_lines": [
            f"Imported Zotero local database collection: {collection or 'all library items'}.",
            f"Read {result['read']} item(s), created {result['created']}, updated {result['updated']}.",
        ],
    }
    state["literature_review_contexts"].append(context)
    log_event(state, "literature-import-zotero-db", "; ".join(context["summary_lines"]))
    for line in context["summary_lines"]:
        print(line)
    show_next_step(review)


def command_literature_observe_zotero_db(state: dict[str, Any], args: list[str]) -> None:
    review = load_literature_review_or_warn()
    if not review:
        return
    db_path, collection = split_zotero_bridge_args(args)
    if not args and interactive_available():
        collection = choose_zotero_collection(db_path)
    before = read_zotero_snapshot(db_path, collection)
    if not before.get("ok"):
        print(f"Zotero bridge failed: {before.get('error')}")
        return
    print("Zotero local database bridge monitor.")
    print(f"- Database: {before.get('db_path')}")
    print(f"- Collection: {zotero_collection_label(before, collection)}")
    print(f"- Before: {len(before.get('papers', []))} paper item(s)")
    print("I will open Zotero. Save/tag/note papers, then return here and press Enter.")
    if not confirm_action("Open Zotero?", default=True):
        print("Zotero database observation cancelled.")
        return
    open_local_app("Zotero")
    input("Press Enter after you finish Zotero changes...")
    after = read_zotero_snapshot(db_path, collection)
    if not after.get("ok"):
        print(f"Zotero bridge failed after observation: {after.get('error')}")
        return
    diff = diff_zotero_db_snapshots(before, after)
    changed_items = [item.get("after", {}) for item in diff.get("changed", [])]
    result = upsert_zotero_bridge_items(review, diff.get("added", []) + changed_items, source="zotero_db_monitor")
    context = {
        "id": len(state["literature_review_contexts"]) + 1,
        "path": str(LIT_REVIEW_STATE),
        "created_at": now(),
        "topic": review.get("topic", ""),
        "current_step": review.get("current_step", ""),
        "status": "zotero_db_observed",
        "event_count": len(diff.get("added", [])) + len(diff.get("changed", [])),
        "summary_lines": [
            f"Zotero DB before/after: {diff['before_count']} -> {diff['after_count']} papers.",
            f"Added {len(diff['added'])}, changed {len(diff['changed'])}, removed {len(diff['removed'])}.",
            f"Applied to review state: created {result['created']}, updated {result['updated']}.",
        ]
        + zotero_collection_readback_lines(diff)
        + zotero_duplicate_warnings(after),
    }
    state["literature_review_contexts"].append(context)
    log_event(state, "literature-observe-zotero-db", "; ".join(context["summary_lines"]))
    for line in context["summary_lines"]:
        print(line)
    show_next_step(review)


def wait_for_zotero_import_snapshot(
    review: dict[str, Any],
    db_path: str,
    collection: str,
    paper_ids: list[str],
    *,
    event_cursor: dict[str, Any] | None = None,
    timeout_seconds: float = 20.0,
    poll_interval: float = 0.5,
) -> dict[str, Any]:
    """Wait for imports confirmed by bridge events or collection membership."""
    expected = len(set(str(value) for value in paper_ids if value))
    expected_ids = {str(value) for value in paper_ids if value}
    deadline = time.monotonic() + max(0.0, timeout_seconds)
    latest: dict[str, Any] = {
        "ok": True,
        "db_path": db_path,
        "papers": [],
        "collections": [],
    }
    last_count = -1
    inline_progress = interactive_available() and bool(
        getattr(sys.stdout, "isatty", lambda: False)()
    )
    progress_drawn = False

    def render_progress(count: int) -> None:
        nonlocal progress_drawn
        message = f"Zotero import progress: {count}/{expected} paper(s) imported."
        if inline_progress:
            sys.stdout.write("\r\033[2K" + message)
            sys.stdout.flush()
            progress_drawn = True
        else:
            print(message)

    def finish_progress_line() -> None:
        nonlocal progress_drawn
        if inline_progress and progress_drawn:
            sys.stdout.write("\n")
            sys.stdout.flush()
            progress_drawn = False

    def snapshot_with_events(events: list[dict[str, Any]]) -> dict[str, Any]:
        completed_ids, failed_ids = zotero_terminal_import_paper_ids(
            events,
            collection,
        )
        completed_ids &= expected_ids
        failed_ids &= expected_ids
        view_ready = zotero_collection_view_ready_in_events(events, collection)
        terminal_count = len(completed_ids | failed_ids)
        visible_ids: set[str] = set()
        if terminal_count >= expected:
            latest_by_paper: dict[str, dict[str, Any]] = {}
            for event in events:
                paper_id = str(event.get("paper_id") or "")
                if paper_id in completed_ids:
                    latest_by_paper[paper_id] = event
            event_papers: list[dict[str, Any]] = []
            for paper_id in sorted(completed_ids):
                paper = find_paper(review, paper_id) or {}
                event = latest_by_paper.get(paper_id, {})
                parent_item = (
                    event.get("parentItem")
                    if isinstance(event.get("parentItem"), dict)
                    else {}
                )
                event_papers.append(
                    {
                        "paper_id": paper_id,
                        "title": str(paper.get("title") or event.get("title") or ""),
                        "zotero_item_id": parent_item.get("itemID"),
                        "zotero_key": str(parent_item.get("key") or ""),
                        "collections": [collection],
                        "tags": [],
                        "notes": [],
                    }
                )
            result = {
                "ok": True,
                "db_path": db_path,
                "collection": collection,
                "papers": event_papers,
                "collections": [],
                "snapshot_source": "live_import_events",
            }
        else:
            snapshot = read_zotero_snapshot(db_path, collection)
            result = snapshot
        if result.get("ok") and result.get("snapshot_source") != "live_import_events":
            result = scope_zotero_snapshot_to_review_papers(
                review,
                result,
                paper_ids,
            )
            visible_ids = set(
                zotero_snapshot_review_paper_ids(review, result)
            ) & expected_ids
            completed_ids.update(visible_ids)
            failed_ids.difference_update(visible_ids)
        result["_completed_import_paper_ids"] = sorted(completed_ids)
        result["_failed_import_paper_ids"] = sorted(failed_ids)
        result["_collection_view_ready"] = view_ready
        result["_database_import_paper_ids"] = sorted(visible_ids)
        result["_collection_membership_ready"] = bool(
            expected_ids and expected_ids.issubset(visible_ids)
        )
        return result

    if event_cursor is not None:
        # Events provide immediate progress when available. Some Zotero/plugin
        # combinations complete the import without emitting terminal events, so
        # periodically confirm membership in the newly created collection too.
        render_progress(0)
        last_count = 0
        latest_events: list[dict[str, Any]] = []
        polls_since_snapshot = 0
        snapshot_every = max(1, int(round(1.0 / max(0.05, poll_interval))))
        while True:
            latest_events = read_live_events_since(event_cursor)
            completed_ids, failed_ids = zotero_terminal_import_paper_ids(
                latest_events,
                collection,
            )
            completed_ids &= expected_ids
            failed_ids &= expected_ids
            count = len(completed_ids)
            if count != last_count:
                render_progress(count)
                last_count = count
            terminal_count = len(completed_ids | failed_ids)
            view_ready = zotero_collection_view_ready_in_events(
                latest_events,
                collection,
            )
            if terminal_count >= expected:
                latest = snapshot_with_events(latest_events)
                confirmed_count = len(
                    latest.get("_completed_import_paper_ids", []) or []
                )
                if confirmed_count != last_count:
                    render_progress(confirmed_count)
                finish_progress_line()
                return latest
            polls_since_snapshot += 1
            if polls_since_snapshot >= snapshot_every:
                polls_since_snapshot = 0
                latest = snapshot_with_events(latest_events)
                confirmed_count = len(
                    latest.get("_completed_import_paper_ids", []) or []
                )
                if confirmed_count != last_count:
                    render_progress(confirmed_count)
                    last_count = confirmed_count
                if latest.get("_collection_membership_ready"):
                    finish_progress_line()
                    return latest
            if time.monotonic() >= deadline:
                latest = snapshot_with_events(latest_events)
                confirmed_count = len(
                    latest.get("_completed_import_paper_ids", []) or []
                )
                if confirmed_count != last_count:
                    render_progress(confirmed_count)
                finish_progress_line()
                return latest
            time.sleep(max(0.05, poll_interval))

    while True:
        snapshot = read_zotero_snapshot(db_path, collection)
        if snapshot.get("ok"):
            latest = scope_zotero_snapshot_to_review_papers(
                review,
                snapshot,
                paper_ids,
            )
            events: list[dict[str, Any]] = []
            completed_ids, failed_ids = zotero_terminal_import_paper_ids(
                events,
                collection,
            )
            completed_ids &= expected_ids
            failed_ids &= expected_ids
            visible_ids = set(
                zotero_snapshot_review_paper_ids(review, latest)
            ) & expected_ids
            completed_ids.update(visible_ids)
            failed_ids.difference_update(visible_ids)
            count = len(completed_ids)
            latest["_completed_import_paper_ids"] = sorted(completed_ids)
            latest["_failed_import_paper_ids"] = sorted(failed_ids)
            latest["_collection_view_ready"] = zotero_collection_view_ready_in_events(
                events,
                collection,
            )
            latest["_database_import_paper_ids"] = sorted(visible_ids)
            latest["_collection_membership_ready"] = bool(
                expected_ids and expected_ids.issubset(visible_ids)
            )
            if count != last_count:
                render_progress(count)
                last_count = count
            if latest["_collection_membership_ready"]:
                finish_progress_line()
                return latest
        if time.monotonic() >= deadline:
            finish_progress_line()
            return latest
        time.sleep(max(0.05, poll_interval))


def zotero_terminal_import_paper_ids(
    events: list[dict[str, Any]],
    collection: str,
) -> tuple[set[str], set[str]]:
    """Return papers with terminal bridge outcomes for one import collection."""
    normalized_collection = str(collection or "").strip().casefold()
    completed: set[str] = set()
    failed: set[str] = set()
    for event in events:
        event_collection = str(event.get("collection_name") or "").strip().casefold()
        if normalized_collection and event_collection != normalized_collection:
            continue
        event_type = str(event.get("type") or "")
        paper_ids = {
            str(value)
            for value in event.get("paper_ids", []) or []
            if value
        }
        paper_id = str(event.get("paper_id") or "")
        if paper_id:
            paper_ids.add(paper_id)
        if event_type in {"import_pdf_ok", "collection_membership_ok"}:
            completed.update(paper_ids)
            failed.difference_update(paper_ids)
        elif event_type in {"import_pdf_error", "collection_membership_error"}:
            failed.update(paper_ids)
            completed.difference_update(paper_ids)
    return completed, failed


def zotero_collection_view_ready_in_events(
    events: list[dict[str, Any]],
    collection: str,
) -> bool:
    normalized_collection = str(collection or "").strip().casefold()
    return any(
        str(event.get("type") or "") == "collection_view_ready"
        and str(event.get("collection_name") or "").strip().casefold()
        == normalized_collection
        for event in events
    )


def wait_for_zotero_collection_view(
    cursor: dict[str, Any],
    collection: str,
    *,
    timeout_seconds: float = 8.0,
    poll_interval: float = 0.2,
) -> dict[str, Any]:
    """Require an explicit bridge event before declaring close reading ready."""
    deadline = time.monotonic() + max(0.0, timeout_seconds)
    latest_events: list[dict[str, Any]] = []
    normalized_collection = str(collection or "").strip().casefold()
    while True:
        latest_events = read_live_events_since(cursor)
        relevant = [
            event
            for event in latest_events
            if str(event.get("collection_name") or "").strip().casefold()
            == normalized_collection
            and str(event.get("type") or "")
            in {"collection_view_ready", "collection_view_error"}
        ]
        if relevant:
            event = relevant[-1]
            return {
                "status": (
                    "ready"
                    if event.get("type") == "collection_view_ready"
                    else "error"
                ),
                "event": event,
                "events": latest_events,
            }
        if time.monotonic() >= deadline:
            return {
                "status": "timeout",
                "event": {},
                "events": latest_events,
            }
        time.sleep(max(0.05, poll_interval))


def command_literature_observe_zotero_live(state: dict[str, Any], args: list[str]) -> None:
    review = load_literature_review_or_warn()
    if not review:
        return
    for message in reconcile_literature_search_episodes(state, review):
        print(message)
    existing = active_literature_episodes(review, "zotero_reading")
    if existing:
        message = sync_literature_zotero_episode(state, review, existing[-1])
        print(message or f"Zotero reading episode {existing[-1].get('id')} is already active.")
        print("Run /literature-context or /literature-synthesis to checkpoint its latest evidence.")
        return
    db_path, collection = split_zotero_bridge_args(args)
    pending_import = review.get("pending_zotero_import") or {}
    pending_ids = [
        str(paper_id)
        for paper_id in pending_import.get("paper_ids", []) or []
        if paper_id
    ]
    already_open = False
    before_db = None
    before_pdf = None
    cursor = live_event_cursor()
    paths = live_bridge_paths()
    if pending_ids:
        pending_collection = str(pending_import.get("collection") or "").strip()
        event_path = Path(str(paths.get("events") or ""))
        historical_events = read_jsonl(event_path) if event_path.exists() else []
        historical_completed, historical_failed = zotero_terminal_import_paper_ids(
            historical_events,
            pending_collection,
        )
        historical_import_recovered = bool(
            pending_collection
            and set(pending_ids).issubset(historical_completed)
            and not (set(pending_ids) & historical_failed)
        )
        recovered_db: dict[str, Any] | None = None
        recovered_database_ids: set[str] = set()
        if pending_collection and not historical_import_recovered:
            candidate_snapshot = read_zotero_snapshot("", pending_collection)
            if candidate_snapshot.get("ok"):
                recovered_db = scope_zotero_snapshot_to_review_papers(
                    review,
                    candidate_snapshot,
                    pending_ids,
                )
                recovered_database_ids = set(
                    zotero_snapshot_review_paper_ids(review, recovered_db)
                ) & set(pending_ids)
        recovered_import = bool(
            pending_collection
            and (
                historical_import_recovered
                or set(pending_ids).issubset(recovered_database_ids)
            )
        )
        # Capture annotation state before opening the import dialog. The database
        # snapshot is taken from the generated collection after import starts so
        # an unscoped library snapshot cannot expand this review session.
        db_path = ""
        existing_item_ids, _ = zotero_episode_item_selectors(
            review,
            {"scope_paper_ids": pending_ids},
        )
        before_pdf = (
            {
                "ok": True,
                "db_path": db_path,
                "annotations": [],
                "snapshot_source": "deferred_while_zotero_is_open",
            }
            if zotero_app_running()
            else read_zotero_pdf_annotations(
                db_path,
                parent_item_ids=existing_item_ids,
            )
        )
        if not before_pdf.get("ok"):
            print(f"Zotero PDF bridge failed: {before_pdf.get('error')}")
            return
        if recovered_import:
            print(
                f"Recovered the completed Zotero collection for "
                f"{len(pending_ids)} paper(s)."
            )
            collection = pending_collection
            cursor = {"path": str(event_path), "offset": 0}
            already_open = zotero_app_running()
            if set(pending_ids).issubset(recovered_database_ids) and recovered_db:
                before_db = {
                    **recovered_db,
                    "_completed_import_paper_ids": sorted(recovered_database_ids),
                    "_failed_import_paper_ids": [],
                    "_database_import_paper_ids": sorted(recovered_database_ids),
                    "_collection_membership_ready": True,
                    "_collection_view_ready": zotero_collection_view_ready_in_events(
                        historical_events,
                        collection,
                    ),
                }
            else:
                before_db = wait_for_zotero_import_snapshot(
                    review,
                    db_path,
                    collection,
                    pending_ids,
                    event_cursor=cursor,
                    timeout_seconds=0,
                )
            complete_pending_zotero_import(review, set(pending_ids))
        else:
            print(f"Preparing a Zotero collection for {len(pending_ids)} paper(s)...")
            import_result = command_literature_send_to_zotero(
                state,
                pending_ids,
                source="close_reading",
                review_override=review,
            )
            if import_result.get("status") in {"blocked", "failed", "no_papers"}:
                print("Zotero reading did not start because the pending import is not ready.")
                return
            already_open = import_result.get("status") == "opened"
            collection = str(import_result.get("collection") or "")
            before_db = (
                wait_for_zotero_import_snapshot(
                    review,
                    db_path,
                    collection,
                    pending_ids,
                    event_cursor=cursor,
                    timeout_seconds=max(20.0, min(90.0, 4.0 * len(pending_ids))),
                )
                if already_open and interactive_available()
                else read_zotero_snapshot(db_path, collection)
            )
        if not before_db.get("ok"):
            print(f"Zotero bridge failed: {before_db.get('error')}")
            return
        before_db = scope_zotero_snapshot_to_review_papers(
            review,
            before_db,
            pending_ids,
        )
        database_import_ids = set(
            zotero_snapshot_review_paper_ids(review, before_db)
        ) & set(pending_ids)
        confirmed_import_ids = (
            set(before_db.get("_completed_import_paper_ids", []) or [])
            & set(pending_ids)
        ) | database_import_ids
        failed_import_ids = set(
            before_db.get("_failed_import_paper_ids", []) or []
        ) & set(pending_ids)
        failed_import_ids -= database_import_ids
        confirmed_import_ids -= failed_import_ids
        before_db["_completed_import_paper_ids"] = sorted(confirmed_import_ids)
        before_db["_failed_import_paper_ids"] = sorted(failed_import_ids)
        before_db["_database_import_paper_ids"] = sorted(database_import_ids)
        before_db["_collection_membership_ready"] = bool(
            pending_ids and set(pending_ids).issubset(database_import_ids)
        )
        missing_import_ids = [
            paper_id
            for paper_id in pending_ids
            if paper_id not in confirmed_import_ids
        ]
        collection_view = {"status": "not_required", "event": {}, "events": []}
        if already_open and not missing_import_ids and event_path.exists():
            with ui_working("Confirming the Zotero collection view..."):
                collection_view = wait_for_zotero_collection_view(
                    cursor,
                    collection,
                    timeout_seconds=20.0,
                )
        import_events = (
            list(collection_view.get("events", []) or [])
            if collection_view.get("events")
            else read_live_events_since(cursor)
            if already_open
            else []
        )
        if collection_view.get("status") == "ready":
            before_db["_collection_view_ready"] = True
        if confirmed_import_ids == set(pending_ids):
            complete_pending_zotero_import(review, confirmed_import_ids)
        terminal_import_errors = [
            {
                "request_id": str(event.get("request_id") or ""),
                "paper_id": str(event.get("paper_id") or ""),
                "collection_name": str(event.get("collection_name") or collection),
                "error": str(event.get("error") or "Automatic Zotero import failed"),
                "type": str(event.get("type") or ""),
            }
            for event in import_events
            if str(event.get("type") or "")
            in {"import_pdf_error", "collection_membership_error"}
        ]
        if missing_import_ids and terminal_import_errors:
            if confirmed_import_ids:
                complete_pending_zotero_import(review, confirmed_import_ids)
            pending = review.get("pending_zotero_import") or {}
            pending["status"] = "retry_needed"
            pending["paper_ids"] = missing_import_ids
            pending["ready_paper_ids"] = missing_import_ids
            pending["inflight_paper_ids"] = []
            pending["collection"] = collection
            pending["last_import_errors"] = terminal_import_errors
            pending["updated_at"] = now()
            review["pending_zotero_import"] = pending
            write_review_state(review)
            print(
                "Zotero import stopped before close reading: "
                f"{len(confirmed_import_ids)}/{len(pending_ids)} paper(s) reached "
                "the collection."
            )
            for error in terminal_import_errors[:3]:
                print(f"- {error['type']}: {error['error']}")
            print(
                "The missing paper(s) remain queued for retry; close reading was "
                "not started with an incomplete collection."
            )
            return
        if not missing_import_ids and collection_view.get("status") == "error":
            view_event = collection_view.get("event") or {}
            before_db["_collection_view_error"] = str(
                view_event.get("error")
                or "Zotero did not confirm that the imported collection view loaded"
            )
            print(
                "Zotero imported all papers, but could not automatically select "
                "the collection view."
            )
            print(f"- Collection: {collection}")
            print(f"- UI error: {before_db['_collection_view_error']}")
            print(
                "Switch to another Zotero collection and back once. If Loading "
                "items persists, restart Zotero; the imported papers are already "
                "saved and evidence capture will resume."
            )
        elif not missing_import_ids and collection_view.get("status") == "timeout":
            print(
                "Zotero imported all papers, but the collection view has not yet "
                "reported that its item rows are visible."
            )
            print(f"- Collection: {collection}")
            print(
                "Reading capture remains active while Zotero finishes loading the view."
            )
    elif not args and interactive_available():
        collection = choose_zotero_collection(db_path)
    if before_db is None:
        item_ids, item_keys = zotero_episode_item_selectors(review, {})
        snapshot_kwargs: dict[str, Any] = {}
        if not collection and (item_ids or item_keys):
            snapshot_kwargs = {"item_ids": item_ids, "item_keys": item_keys}
        elif not collection:
            snapshot_kwargs = {"include_papers": False}
        before_db = read_zotero_snapshot(db_path, collection, **snapshot_kwargs)
    if not before_db.get("ok"):
        print(f"Zotero bridge failed: {before_db.get('error')}")
        return
    before_pdf = before_pdf or read_zotero_pdf_annotations(
        db_path,
        parent_item_ids=zotero_snapshot_parent_item_ids(before_db),
    )
    if not before_pdf.get("ok"):
        print(f"Zotero PDF bridge failed: {before_pdf.get('error')}")
        return
    print("Zotero close reading")
    print(f"- Collection: {zotero_collection_label(before_db, collection)}")
    paper_count = len(before_db.get("papers", []))
    completed_import_ids = set(
        before_db.get("_completed_import_paper_ids", []) or []
    ) & set(pending_ids)
    database_import_ids = set(
        before_db.get("_database_import_paper_ids", []) or []
    ) & set(pending_ids)
    if pending_ids and not database_import_ids:
        database_import_ids = set(
            zotero_snapshot_review_paper_ids(review, before_db)
        ) & set(pending_ids)
    completed_import_ids.update(database_import_ids)
    collection_view_ready = bool(before_db.get("_collection_view_ready"))
    live_import_ready = bool(
        pending_ids
        and set(pending_ids).issubset(completed_import_ids)
        and not set(before_db.get("_failed_import_paper_ids", []) or [])
    )
    snapshot_import_ready = bool(
        pending_ids and set(pending_ids).issubset(database_import_ids)
    )
    import_in_progress = bool(
        pending_ids and not (live_import_ready or snapshot_import_ready)
    )
    if import_in_progress:
        print(
            f"- Papers in reading scope: {len(pending_ids)} "
            "(import in progress)"
        )
    else:
        print(f"- Papers available: {paper_count}")
    print("- In Zotero: open papers, create highlights with quoted source text, and add the cite tag to papers you want to use")
    print("- Comments and standalone notes are captured, but they do not count as annotated evidence")
    if not Path(paths["events"]).exists():
        print(
            "- Bridge events are not available yet; paper and annotation state will "
            "be recovered when Zotero closes."
        )
    if not already_open:
        if not confirm_action("Open Zotero?", default=True):
            print("Zotero live observation cancelled.")
            return
        open_local_app("Zotero")
    episode_cursor = live_event_cursor() if live_import_ready else cursor
    episode = start_literature_episode(
        review,
        "zotero_reading",
        {
            "db_path": db_path,
            "collection": collection,
            "before_db": before_db,
            "before_pdf": before_pdf,
            "cursor": episode_cursor,
            "event_count": 0,
            "paper_ids": [],
            "scope_paper_ids": pending_ids,
            "completed_import_paper_ids": sorted(completed_import_ids),
            "failed_import_paper_ids": list(
                before_db.get("_failed_import_paper_ids", []) or []
            ),
            "last_import_progress_count": len(completed_import_ids),
            "collection_view_ready": collection_view_ready,
            "visible_import_paper_ids": sorted(database_import_ids),
            "import_confirmation_version": 2,
            "phase": "importing" if import_in_progress else "reading_ready",
            "last_activity_at": now(),
            "bridge_event_path": paths["events"],
        },
        path=LIT_REVIEW_STATE,
    )
    log_event(
        state,
        "literature-observe-zotero-live",
        f"Started background Zotero reading episode {episode['id']}",
    )
    if import_in_progress:
        print("Automatic Zotero import is active; reading capture starts as papers appear.")
    elif pending_ids and not collection_view_ready:
        print(
            "Zotero import is complete; the collection view is still loading or "
            "awaiting confirmation. Reading capture is active."
        )
    else:
        print("Zotero collection is ready and reading capture is active.")
    print("- Close Zotero to finish this reading round.")
    print(
        "- Or return to the CLI and ask what to do next to synchronize and preview "
        "the current annotations."
    )
    print("- The Literature-review session will remain active in the CLI.")


def parse_paper_fields(args: list[str]) -> dict[str, Any]:
    text = " ".join(args).strip()
    fields: dict[str, Any] = {}
    for key in ("title", "year", "venue", "url", "doi", "authors", "tags"):
        match = re.search(rf"--{key}\s+(.+?)(?=\s+--\w+|$)", text)
        if match:
            fields[key] = match.group(1).strip().strip('"')
    if "title" not in fields and text:
        fields["title"] = text
    return fields


def command_literature_add_paper(state: dict[str, Any], args: list[str]) -> None:
    review = load_literature_review_or_warn()
    if not review:
        return
    fields = parse_paper_fields(args)
    if not fields.get("title"):
        print('Usage: /literature-add-paper --title "Paper title" [--authors "..."] [--year 2024] [--venue CHI]')
        return
    try:
        paper, created = upsert_paper(review, fields, source="manual")
    except ValueError as error:
        print(f"Could not add paper: {error}")
        return
    write_review_state(review)
    action = "Added" if created else "Updated"
    log_event(state, "literature-add-paper", f"{action} paper {paper['id']}: {paper['title']}")
    print(f"{action} {paper['id']}: {paper['title']}")


def command_literature_mark(state: dict[str, Any], args: list[str]) -> None:
    review = load_literature_review_or_warn()
    if not review:
        return
    if len(args) < 2:
        print("Usage: /literature-mark <paper-id-or-title> <cite|maybe|reject|read|unread> [reason]")
        return
    paper_ref = args[0]
    status = args[1]
    reason = " ".join(args[2:]).strip()
    try:
        paper = mark_paper(review, paper_ref, status, reason)
    except ValueError as error:
        print(error)
        return
    write_review_state(review)
    print(f"Marked {paper['id']} as {paper['status']}: {paper['title']}")


def command_literature_grounding(state: dict[str, Any], args: list[str]) -> None:
    review = load_literature_review_or_warn()
    if not review:
        return
    if not args or args[0] in {"list", "inspect"}:
        task_state = review.get("task_state") or {}
        if task_state:
            print(
                "Task version: "
                f"{task_state.get('active_version_id', '')} · "
                f"facets={', '.join(task_state.get('active_facets') or []) or 'none'}"
            )
        rows = []
        for paper in current_review_papers(review):
            for annotation in paper.get("annotations") or []:
                rows.append(
                    [
                        annotation_evidence_id(annotation),
                        str(paper.get("id") or ""),
                        str(annotation.get("page") or ""),
                        compact_text(
                            str(
                                annotation.get("text")
                                or annotation.get("comment")
                                or annotation.get("note")
                                or ""
                            ),
                            68,
                        ),
                    ]
                )
        print_compact_table(
            "Literature-review Grounding Inspector",
            ["Annotation", "Paper", "Page", "Evidence"],
            rows,
        )
        corrections = review.get("grounding_corrections") or []
        if corrections:
            print("Corrections")
            for item in corrections:
                print(
                    f"- {item.get('correction_id')}: {item.get('target_id')} / "
                    f"{item.get('facet')} -> {item.get('corrected_interpretation')}"
                )
        return
    if args[0] != "set" or len(args) < 4:
        print(
            "Usage: /literature-grounding set <annotation-id> <facet> "
            "<direct|contextual|unrelated> [reason]"
        )
        return
    annotation_ids = {
        annotation_evidence_id(annotation)
        for paper in current_review_papers(review)
        for annotation in paper.get("annotations") or []
    }
    if args[1] not in annotation_ids:
        print(f"Unknown annotation ID: {args[1]}")
        return
    try:
        correction = set_user_override(
            review,
            annotation_id=args[1],
            facet=args[2],
            relation=args[3],
            reason=" ".join(args[4:]),
        )
    except ValueError as error:
        print(error)
        return
    write_review_state(review)
    log_event(
        state,
        "literature-grounding-correction",
        f"{correction['annotation_id']} / {correction['facet']} -> {correction['relation']}",
    )
    print(
        f"Recorded user override: {correction['annotation_id']} / "
        f"{correction['facet']} -> {correction['relation']}"
    )


def command_literature_note(state: dict[str, Any], args: list[str]) -> None:
    review = load_literature_review_or_warn()
    if not review:
        return
    if len(args) < 2:
        print("Usage: /literature-note <paper-id-or-title> <note>")
        return
    try:
        paper = add_paper_note(review, args[0], " ".join(args[1:]))
    except ValueError as error:
        print(error)
        return
    write_review_state(review)
    print(f"Added note to {paper['id']}: {paper['title']}")


def paper_reading_url(paper: dict[str, Any]) -> str:
    return str(paper.get("pdf_url") or paper.get("url") or "").strip()


def paper_has_reading_target(paper: dict[str, Any]) -> bool:
    return bool(paper_reading_url(paper) or paper_local_pdf_path(paper))


def reading_queue_papers(review: dict[str, Any]) -> list[dict[str, Any]]:
    papers = [paper for paper in review.get("papers", []) if paper_has_reading_target(paper)]
    status_order = {"unread": 0, "cite": 1, "maybe": 2, "read": 3, "reject": 4}
    return sorted(
        papers,
        key=lambda paper: (
            status_order.get(paper_reading_state(paper), 9),
            0 if paper.get("pdf_url") or "pdf-viewed" in paper.get("tags", []) else 1,
            str(paper.get("id", "")),
        ),
    )


def paper_reading_state(paper: dict[str, Any]) -> str:
    status = str(paper.get("status", "unread") or "unread")
    if status in {"cite", "maybe", "reject"}:
        return status
    if paper_reading_completion(paper) == "read":
        return "read"
    return "unread"


def colored_reading_state(paper: dict[str, Any]) -> str:
    state = paper_reading_state(paper)
    if state == "read":
        return color_text(state, "96;2")
    if state == "unread":
        return color_text(state, "91")
    if state == "cite":
        return color_text(state, "92")
    if state == "maybe":
        return color_text(state, "93")
    if state == "reject":
        return color_text(state, "2")
    return state


def selection_label_for_paper(paper: dict[str, Any], limit: int = 68) -> str:
    state = paper_reading_state(paper)
    prefix = {
        "cite": "CITE::",
        "maybe": "MAYBE::",
        "reject": "REJECT::",
        "read": "READ::",
    }.get(state, "UNREAD::")
    return f"{prefix}{paper.get('id')} · {compact_text(str(paper.get('title', '')), limit)}"


def paper_round_label(paper: dict[str, Any]) -> str:
    rounds = []
    for provenance in paper.get("provenance", []) or []:
        if not isinstance(provenance, dict) or provenance.get("kind") != "search":
            continue
        round_number = provenance.get("round")
        if isinstance(round_number, int) and round_number not in rounds:
            rounds.append(round_number)
    if not rounds and isinstance((paper.get("added_from") or {}).get("round"), int):
        rounds.append(int(paper["added_from"]["round"]))
    if not rounds:
        return ""
    labels = [f"R{round_number}" for round_number in sorted(rounds)]
    return ",".join(labels[:2]) + ("+" if len(labels) > 2 else "")


def render_reading_queue(review: dict[str, Any]) -> None:
    papers = reading_queue_papers(review)
    if not papers:
        print("No papers with readable URLs are in the review state yet.")
        return
    print(section_title("Reading Queue", "36;1"))
    id_width = 4
    round_width = 7
    status_width = 6
    source_width = 6
    title_width = 44
    print(
        "  "
        + color_text("ID".ljust(id_width), "1")
        + "  "
        + color_text("Round".ljust(round_width), "1")
        + "  "
        + color_text("Status".ljust(status_width), "1")
        + "  "
        + color_text("Source".ljust(source_width), "1")
        + "  "
        + color_text("Title".ljust(title_width), "1")
    )
    print(
        "  "
        + color_text("-" * id_width, "2")
        + "  "
        + color_text("-" * round_width, "2")
        + "  "
        + color_text("-" * status_width, "2")
        + "  "
        + color_text("-" * source_width, "2")
        + "  "
        + color_text("-" * title_width, "2")
    )
    for paper in papers:
        source = "PDF" if paper.get("pdf_url") or is_pdf_url(paper_reading_url(paper)) else "web"
        status = paper_reading_state(paper)
        status_display = colored_reading_state(paper) + " " * max(0, status_width - len(status))
        print(
            "  "
            + str(paper.get("id", "")).ljust(id_width)
            + "  "
            + paper_round_label(paper).ljust(round_width)
            + "  "
            + status_display
            + "  "
            + source.ljust(source_width)
            + "  "
            + compact_text(str(paper.get("title", "")), title_width).ljust(title_width)
        )
    print("Use /literature-open P001 P002 to open one or more papers, or /literature-download P003 to save a direct PDF locally.")


def command_literature_reading_queue(state: dict[str, Any], args: list[str]) -> None:
    review = load_literature_review_or_warn()
    if not review:
        return
    render_reading_queue(review)


def choose_paper_from_queue(review: dict[str, Any], message: str) -> dict[str, Any] | None:
    papers = reading_queue_papers(review)
    if not papers:
        print("No readable papers are available.")
        return None
    if not interactive_available():
        return papers[0]
    choices = [
        (selection_label_for_paper(paper), str(paper.get("id")))
        for paper in papers
    ]
    choices.append(("Cancel", "__cancel__"))
    selected = choose_action(message, choices, default=str(papers[0].get("id")))
    if not selected or selected == "__cancel__":
        return None
    return find_paper(review, selected)


def papers_from_refs_or_prompt(review: dict[str, Any], args: list[str], message: str) -> list[dict[str, Any]]:
    if args:
        papers = []
        for ref in args:
            paper = find_paper(review, ref)
            if paper and paper_has_reading_target(paper):
                papers.append(paper)
            elif ref:
                print(f"Skipping unreadable or unknown paper: {ref}")
        return list(
            {
                str(paper.get("id") or index): paper
                for index, paper in enumerate(papers)
            }.values()
        )
    papers = reading_queue_papers(review)
    if not papers:
        print("No readable papers are available.")
        return []
    if not interactive_available():
        return papers[:3]
    render_reading_queue(review)
    choices = [
        (selection_label_for_paper(paper), str(paper.get("id")))
        for paper in papers
    ]
    refs = choose_many_with_arrows(message, choices, default_values=[])
    return [paper for ref in refs if (paper := find_paper(review, ref)) and paper_has_reading_target(paper)]


def open_url(url: str) -> bool:
    if not url:
        return False
    ok, detail = open_system_url(url)
    if not ok:
        print(detail)
    return ok


def review_opened_papers_after_reading(review: dict[str, Any], papers: list[dict[str, Any]]) -> None:
    if not papers or not interactive_available():
        return
    input("Press Enter after you finish checking the opened paper(s)...")
    mark_unread_papers_as_read(
        review,
        [str(paper.get("id") or "") for paper in papers],
        source="reading queue",
    )
    for paper in papers:
        current_status = str(paper.get("status") or "unread")
        choice = choose_action(
            f"How should I mark {paper.get('id')} after reading?",
            [
                ("Read, not judged yet", "read"),
                ("Maybe keep for now", "maybe"),
                ("Cite / useful", "cite"),
                ("Reject / not useful", "reject"),
                ("Leave status unchanged", "unchanged"),
            ],
            default="read" if current_status in {"unread", "read"} else "unchanged",
        )
        if choice in {"cite", "maybe", "reject", "read"} and choice != current_status:
            try:
                reason = (
                    "Read after reopening from the reading queue; relevance judgment is still pending."
                    if choice == "read"
                    else "Judged after reopening from reading queue."
                )
                mark_paper(review, str(paper.get("id")), choice, reason)
            except ValueError as error:
                print(error)
    write_review_state(review)


def command_literature_open_paper(state: dict[str, Any], args: list[str]) -> None:
    review = load_literature_review_or_warn()
    if not review:
        return
    papers = papers_from_refs_or_prompt(review, args, "Select paper(s) to open")
    if not papers:
        print("No papers selected.")
        return
    opened_papers = []
    for paper in papers:
        url = paper_reading_url(paper)
        if not url:
            print(f"{paper.get('id')} has no URL/PDF URL recorded.")
            continue
        paper.setdefault("notes", []).append({"time": now(), "kind": "read-opened", "text": f"Opened for reading/review: {url}"})
        paper["updated_at"] = now()
        print(f"Opening {paper.get('id')}: {paper.get('title')}")
        print(f"- {url}")
        if open_url(url):
            opened_papers.append(paper)
    write_review_state(review)
    review_opened_papers_after_reading(review, opened_papers)


def safe_pdf_filename(paper: dict[str, Any], url: str) -> str:
    parsed = urlparse(url)
    name = unquote(parsed.path.rsplit("/", 1)[-1]).strip()
    if not name or not name.lower().endswith(".pdf"):
        title = re.sub(r"[^A-Za-z0-9._-]+", "_", str(paper.get("title") or paper.get("id") or "paper")).strip("_")
        name = f"{compact_text(title, 90).rstrip('._-') or 'paper'}.pdf"
    stem = name[:-4]
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", stem)
    stem = re.sub(r"\s+", " ", stem).strip(" .")
    reserved = {"con", "prn", "aux", "nul"}
    reserved.update(f"com{index}" for index in range(1, 10))
    reserved.update(f"lpt{index}" for index in range(1, 10))
    if stem.casefold() in reserved:
        stem = f"paper_{stem}"
    stem = compact_text(stem, 120).rstrip(" ._-") or "paper"
    return f"{stem}.pdf"


def download_pdf(
    url: str,
    output_path: Path,
    *,
    resolve_landing_page: bool = True,
    referer: str = "",
    timeout_seconds: float = 20.0,
) -> tuple[bool, str]:
    parsed = urlparse(url)
    origin = f"{parsed.scheme}://{parsed.netloc}" if parsed.scheme and parsed.netloc else ""
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/126 Safari/537.36",
            "Accept": "application/pdf,application/octet-stream;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": referer or origin or "https://scholar.google.com/",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=max(1.0, timeout_seconds)) as response:
            data = response.read()
            content_type = str(response.headers.get("Content-Type") or "").lower()
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        return False, str(error)
    if b"%PDF-" not in data[:1024]:
        if resolve_landing_page:
            for candidate in scholarly_pdf_links_from_html(data, url):
                candidate_url = str(candidate.get("url") or "")
                if not candidate_url or candidate_url == url:
                    continue
                ok, detail = download_pdf(
                    candidate_url,
                    output_path,
                    resolve_landing_page=False,
                    referer=url,
                    timeout_seconds=timeout_seconds,
                )
                if ok:
                    return True, (
                        f"resolved landing page via {candidate.get('source')}; {detail}"
                    )
        detail = f"response was not a PDF (content-type {content_type or 'unknown'})"
        return False, detail
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(data)
    return True, f"saved {len(data)} bytes"


def recover_failed_pdf_download(
    paper: dict[str, Any],
    output_path: Path,
    *,
    failed_url: str,
    failure_detail: str,
    include_llm: bool = True,
    candidate_limit: int | None = None,
    download_timeout_seconds: float = 20.0,
) -> tuple[bool, str, str, dict[str, Any]]:
    recovery = alternate_pdf_candidates(
        paper,
        failed_url=failed_url,
        failure_detail=failure_detail,
        include_llm=False,
    )
    attempts: list[dict[str, Any]] = []
    attempted_urls: set[str] = set()

    def attempt_candidates(
        candidate_recovery: dict[str, Any],
    ) -> tuple[bool, str, str, dict[str, Any]] | None:
        candidate_urls = [
            str(url)
            for url in candidate_recovery.get("urls", []) or []
            if str(url) not in attempted_urls
        ]
        if candidate_limit is not None:
            candidate_urls = candidate_urls[: max(0, int(candidate_limit))]
        for url in candidate_urls:
            attempted_urls.add(url)
            index = len(attempts) + 1
            candidate_path = output_path.with_name(
                f".{output_path.name}.recovery-{index}.tmp"
            )
            candidate_path.unlink(missing_ok=True)
            try:
                if download_timeout_seconds == 20.0:
                    ok, detail = download_pdf(url, candidate_path)
                else:
                    ok, detail = download_pdf(
                        url,
                        candidate_path,
                        timeout_seconds=download_timeout_seconds,
                    )
                candidate_source = str(
                    (candidate_recovery.get("sources") or {}).get(url) or ""
                )
                attempt = {
                    "url": url,
                    "source": candidate_source,
                    "ok": ok,
                    "detail": detail,
                }
                if ok:
                    try:
                        identity = verify_downloaded_pdf_identity(paper, candidate_path)
                    except Exception as error:
                        identity = {
                            "verified": False,
                            "status": "insufficient",
                            "confidence": 0.0,
                            "reason": f"PDF identity verification failed: {error}",
                        }
                    attempt["identity_verification"] = identity
                    if identity.get("verified"):
                        output_path.parent.mkdir(parents=True, exist_ok=True)
                        candidate_path.replace(output_path)
                        attempts.append(attempt)
                        return True, detail, url, {
                            **candidate_recovery,
                            "attempts": attempts,
                            "verified_identity": identity,
                            "resolved_by": candidate_source,
                        }
                    attempt["ok"] = False
                    attempt["detail"] = f"identity rejected: {identity.get('reason')}"
                attempts.append(attempt)
            finally:
                try:
                    candidate_path.unlink(missing_ok=True)
                except OSError:
                    pass
        return None

    trusted_result = attempt_candidates(recovery)
    if trusted_result is not None:
        return trusted_result

    if not include_llm:
        return False, "no verified alternate PDF could be downloaded", "", {
            **recovery,
            "attempts": attempts,
        }

    recovery = alternate_pdf_candidates(
        paper,
        failed_url=failed_url,
        failure_detail=failure_detail,
        include_llm=True,
        trusted_recovery=recovery,
    )
    llm_result = attempt_candidates(recovery)
    if llm_result is not None:
        return llm_result
    return False, "no verified alternate PDF could be downloaded", "", {
        **recovery,
        "attempts": attempts,
    }


def local_file_has_pdf_signature(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return b"%PDF-" in handle.read(1024)
    except OSError:
        return False


def existing_pdf_for_paper(paper: dict[str, Any], fallback_path: Path | None = None) -> Path | None:
    candidates = []
    local_path = str(paper.get("local_pdf_path") or "").strip()
    if local_path:
        candidates.append(Path(local_path).expanduser())
    if fallback_path is not None:
        candidates.append(fallback_path)
    for path in candidates:
        try:
            if (
                path.exists()
                and path.is_file()
                and path.suffix.lower() == ".pdf"
                and path.stat().st_size > 0
                and local_file_has_pdf_signature(path)
            ):
                return path
        except OSError:
            continue
    return None


def recovered_pdf_is_verified_for_import(
    paper: dict[str, Any],
    path: Path,
) -> tuple[bool, dict[str, Any] | None]:
    tags = {str(tag) for tag in paper.get("tags", []) or []}
    was_automatically_recovered = bool(
        {"pdf-recovered", "browser-pdf-captured"} & tags
    ) or bool(paper.get("pdf_identity_verification"))
    if not was_automatically_recovered:
        return True, None
    identity = verify_downloaded_pdf_identity(paper, path)
    return bool(identity.get("verified")), identity


def bibtex_escape(value: Any) -> str:
    text = " ".join(str(value or "").split())
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def bibtex_key_for_paper(paper: dict[str, Any]) -> str:
    title = re.sub(r"[^A-Za-z0-9]+", "", str(paper.get("title") or paper.get("id") or "paper"))[:32]
    return f"{paper.get('id', 'PAPER')}_{title or 'paper'}"


def write_zotero_bibtex_import(papers: list[dict[str, Any]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    entries = []
    for paper in papers:
        pdf_path = Path(str(paper.get("local_pdf_path") or "")).expanduser()
        is_preprint = bool(paper.get("arxiv_id")) or str(
            paper.get("item_type") or ""
        ).lower() in {"preprint", "manuscript"}
        entry_type = "misc" if is_preprint else "article"
        fields = {
            "title": paper.get("title") or paper.get("id"),
            "year": paper.get("year") or "",
            "url": paper.get("url") or paper.get("pdf_url") or "",
            "doi": paper.get("doi") or "",
            "abstract": paper.get("abstract") or "",
            "file": (
                f":{pdf_path.resolve()}:PDF"
                if pdf_path.is_file()
                else ""
            ),
        }
        venue = str(paper.get("venue") or "")
        if venue:
            fields["howpublished" if is_preprint else "journal"] = venue
        if paper.get("arxiv_id"):
            fields["eprint"] = paper.get("arxiv_id")
            fields["archivePrefix"] = "arXiv"
        authors = paper.get("authors") or []
        if isinstance(authors, list) and authors:
            fields["author"] = " and ".join(str(author) for author in authors)
        categories = [
            " ".join(str(category).split()).strip()
            for category in paper.get("literature_categories", []) or []
            if str(category).strip()
        ]
        if categories:
            fields["keywords"] = ", ".join(dict.fromkeys(categories))
        entry_lines = [f"@{entry_type}{{{bibtex_key_for_paper(paper)},"]
        for key, value in fields.items():
            if value:
                entry_lines.append(f"  {key} = {{{bibtex_escape(value)}}},")
        entry_lines.append("}")
        entries.append("\n".join(entry_lines))
    output_path.write_text("\n\n".join(entries) + "\n", encoding="utf-8")
    return output_path


def command_literature_download_paper(state: dict[str, Any], args: list[str]) -> None:
    review = load_literature_review_or_warn()
    if not review:
        return
    paper_ref = args[0] if args else ""
    output_dir = Path(args[1]).expanduser() if len(args) > 1 else Path.home() / "Downloads" / "CLI Literature PDFs"
    paper = find_paper(review, paper_ref) if paper_ref else choose_paper_from_queue(review, "Download which paper PDF?")
    if not paper:
        print("Paper not found or no paper selected.")
        return
    url = str(paper.get("pdf_url") or paper.get("url") or "")
    if not url:
        print(f"{paper.get('id')} has no URL/PDF URL recorded.")
        return
    if not (is_pdf_url(url) or paper.get("view_type") == "pdf" or "pdf-viewed" in paper.get("tags", [])):
        print(f"{paper.get('id')} does not have a direct PDF URL. Opening the paper page instead.")
        open_url(url)
        return
    output_path = output_dir / safe_pdf_filename(paper, url)
    existing_pdf = existing_pdf_for_paper(paper, output_path)
    if existing_pdf:
        output_path = existing_pdf
        detail = "reused existing local PDF"
    else:
        print(f"Downloading {paper.get('id')}: {paper.get('title')}")
        print(f"- From: {url}")
        print(f"- To: {output_path}")
        ok, detail = download_pdf(url, output_path)
        if not ok:
            print(f"Download failed: {detail}")
            print("Opening the URL so you can download it manually.")
            open_url(url)
            return
    paper["local_pdf_path"] = str(output_path)
    paper.setdefault("notes", []).append({"time": now(), "kind": "pdf-downloaded", "text": str(output_path)})
    paper["updated_at"] = now()
    write_review_state(review)
    print(f"Local PDF ready: {output_path} ({detail})")


def complete_pending_zotero_import(
    review: dict[str, Any],
    processed_ids: set[str],
) -> None:
    pending = review.get("pending_zotero_import") or {}
    for field in (
        "paper_ids",
        "ready_paper_ids",
        "failed_paper_ids",
        "inflight_paper_ids",
    ):
        pending[field] = [
            paper_id
            for paper_id in pending.get(field, []) or []
            if str(paper_id) not in processed_ids
        ]
    pending["status"] = (
        "importing"
        if pending.get("inflight_paper_ids")
        else "pending"
        if pending["paper_ids"]
        else "completed"
    )
    pending["updated_at"] = now()
    review["pending_zotero_import"] = pending
    if pending["status"] == "completed":
        clear_import_requests()
    write_review_state(review)


def mark_pending_zotero_import_started(
    review: dict[str, Any],
    processed_ids: set[str],
    collection: str,
) -> None:
    """Keep an import recoverable until Zotero confirms fresh item imports."""
    pending = review.get("pending_zotero_import") or {}
    pending_ids = {
        str(paper_id)
        for paper_id in pending.get("paper_ids", []) or []
        if paper_id
    }
    inflight_ids = sorted(pending_ids & {str(value) for value in processed_ids if value})
    if not inflight_ids:
        return
    pending["status"] = "importing"
    pending["inflight_paper_ids"] = inflight_ids
    pending["collection"] = collection
    pending["import_started_at"] = now()
    pending["updated_at"] = now()
    review["pending_zotero_import"] = pending
    write_review_state(review)


def zotero_import_collection_name(review: dict[str, Any], source: str) -> str:
    """Resume an incomplete close-reading batch in its original collection."""
    global _LAST_ZOTERO_COLLECTION_TIMESTAMP
    pending = review.get("pending_zotero_import") or {}
    retry_collection = (
        str(pending.get("collection") or "").strip()
        if source == "close_reading"
        and str(pending.get("status") or "") in {"importing", "retry_needed"}
        else ""
    )
    if retry_collection:
        return retry_collection
    # Windows can return the same datetime value for consecutive calls. Keep
    # the timestamp monotonic within this process so collection batches never
    # silently share a name, including when two imports start concurrently.
    with _ZOTERO_COLLECTION_NAME_LOCK:
        clock_value = int(datetime.now().strftime("%Y%m%d%H%M%S%f"))
        timestamp_value = max(
            clock_value,
            _LAST_ZOTERO_COLLECTION_TIMESTAMP + 1,
        )
        _LAST_ZOTERO_COLLECTION_TIMESTAMP = timestamp_value
    timestamp_digits = f"{timestamp_value:020d}"
    timestamp = (
        f"{timestamp_digits[:8]}-"
        f"{timestamp_digits[8:14]}-"
        f"{timestamp_digits[14:]}"
    )
    return f"zotero-import-{timestamp}"


def recover_browser_pdf_failures_parallel(
    papers: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Recover browser misses concurrently without repeating their failed URL fetch."""

    jobs: dict[Any, tuple[str, Path]] = {}
    results: dict[str, dict[str, Any]] = {}
    candidates = []
    for paper in papers:
        attempt = paper.get("browser_pdf_capture_attempt")
        if not isinstance(attempt, dict) or attempt.get("status") != "failed":
            continue
        paper_id = str(paper.get("id") or "")
        if not paper_id:
            continue
        url = str(paper.get("pdf_url") or paper.get("url") or "")
        output_path = ZOTERO_IMPORT_INBOX / safe_pdf_filename(paper, url)
        if existing_pdf_for_paper(paper, output_path):
            continue
        staging_path = output_path.with_name(
            f".{output_path.name}.{paper_id}.parallel-recovery"
        )
        staging_path.unlink(missing_ok=True)
        candidates.append((paper, paper_id, url, staging_path, attempt))
    if not candidates:
        return results

    with ui_working(
        f"Recovering {len(candidates)} missing PDF(s) from verified OA sources..."
    ):
        with ThreadPoolExecutor(max_workers=min(4, len(candidates))) as executor:
            for paper, paper_id, url, staging_path, attempt in candidates:
                future = executor.submit(
                    recover_failed_pdf_download,
                    paper,
                    staging_path,
                    failed_url=url,
                    failure_detail=str(attempt.get("reason") or "browser capture failed"),
                    include_llm=True,
                    candidate_limit=2,
                    download_timeout_seconds=8.0,
                )
                jobs[future] = (paper_id, staging_path)
            for future in as_completed(jobs):
                paper_id, staging_path = jobs[future]
                try:
                    recovered, detail, recovered_url, recovery = future.result()
                except Exception as error:
                    recovered, detail, recovered_url, recovery = (
                        False,
                        f"parallel recovery failed: {error}",
                        "",
                        {"attempts": []},
                    )
                results[paper_id] = {
                    "recovered": recovered,
                    "detail": detail,
                    "recovered_url": recovered_url,
                    "recovery": recovery,
                    "staging_path": str(staging_path),
                }
    return results


def command_literature_send_to_zotero(
    state: dict[str, Any],
    args: list[str],
    *,
    defer_import: bool = False,
    source: str = "manual",
    review_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    review = review_override or load_literature_review_or_warn()
    if not review:
        return {"status": "no_review", "paper_ids": []}
    papers = papers_from_refs_or_prompt(review, args, "Select paper(s) to download and import into Zotero")
    if not papers:
        print("No papers selected.")
        return {"status": "no_papers", "paper_ids": []}
    ZOTERO_IMPORT_INBOX.mkdir(parents=True, exist_ok=True)
    queued = 0
    failed = 0
    importable_papers = []
    import_rows = []
    blocked_rows = []
    parallel_recoveries = (
        recover_browser_pdf_failures_parallel(papers)
        if source == "browser_search"
        else {}
    )
    for paper in papers:
        pdf_outcome = "local PDF ready"
        url = str(paper.get("pdf_url") or paper.get("url") or "")
        output_path = ZOTERO_IMPORT_INBOX / safe_pdf_filename(paper, url)
        existing_pdf = existing_pdf_for_paper(paper, output_path)
        if existing_pdf:
            verified, cached_identity = recovered_pdf_is_verified_for_import(
                paper,
                existing_pdf,
            )
            if not verified:
                paper.setdefault("notes", []).append(
                    {
                        "time": now(),
                        "kind": "zotero-import-cached-pdf-rejected",
                        "text": (
                            "A previously recovered PDF was not reused because its identity "
                            f"could not be verified: {(cached_identity or {}).get('reason', 'unknown reason')}"
                        ),
                    }
                )
                if "browser-pdf-captured" in {
                    str(tag) for tag in paper.get("tags", []) or []
                }:
                    try:
                        existing_pdf.unlink(missing_ok=True)
                    except OSError:
                        pass
                    if str(paper.get("local_pdf_path") or "") == str(existing_pdf):
                        paper.pop("local_pdf_path", None)
                existing_pdf = None
            elif cached_identity:
                paper["pdf_identity_verification"] = cached_identity
        if existing_pdf:
            output_path = existing_pdf
            detail = "reused existing local PDF"
            pdf_outcome = (
                "browser captured"
                if "browser-pdf-captured" in {
                    str(tag) for tag in paper.get("tags", []) or []
                }
                else "local PDF ready"
            )
        else:
            browser_attempt = paper.get("browser_pdf_capture_attempt")
            browser_attempt_failed = bool(
                isinstance(browser_attempt, dict)
                and browser_attempt.get("status") == "failed"
            )
            direct_pdf = bool(
                url
                and (
                    is_pdf_url(url)
                    or paper.get("view_type") == "pdf"
                    or "pdf-viewed" in paper.get("tags", [])
                )
            )
            if browser_attempt_failed:
                ok = False
                detail = str(
                    browser_attempt.get("reason")
                    or "the fast browser-session PDF capture did not retrieve a PDF"
                )
            elif direct_pdf:
                ok, detail = download_pdf(url, output_path)
                pdf_outcome = "direct download"
            else:
                ok = False
                detail = "no direct PDF URL was captured"
                pdf_outcome = "download unavailable"
            if not ok:
                precomputed = parallel_recoveries.get(str(paper.get("id") or ""))
                if precomputed is not None:
                    recovered = bool(precomputed.get("recovered"))
                    recovery_detail = str(precomputed.get("detail") or "")
                    recovered_url = str(precomputed.get("recovered_url") or "")
                    recovery = dict(precomputed.get("recovery") or {})
                    staging_path = Path(str(precomputed.get("staging_path") or ""))
                    if recovered and staging_path.is_file():
                        output_path.parent.mkdir(parents=True, exist_ok=True)
                        staging_path.replace(output_path)
                else:
                    with ui_working(
                        f"Finding a verified PDF for {paper.get('id')}..."
                    ):
                        recovered, recovery_detail, recovered_url, recovery = recover_failed_pdf_download(
                            paper,
                            output_path,
                            failed_url=url,
                            failure_detail=detail,
                        )
                identity = recovery.get("verified_identity") or {}
                if recovered and identity.get("verified"):
                    ok = True
                    detail = f"recovered and {recovery_detail}"
                    pdf_outcome = "recovered download"
                    paper["pdf_url"] = recovered_url
                    paper["view_type"] = "pdf"
                    paper["pdf_identity_verification"] = identity
                    if "pdf-recovered" not in paper.setdefault("tags", []):
                        paper["tags"].append("pdf-recovered")
                    paper.setdefault("notes", []).append(
                        {
                            "time": now(),
                            "kind": "zotero-import-pdf-recovered",
                            "text": (
                                f"Recovered alternate open-access PDF: {recovered_url}. "
                                f"Identity verified from the downloaded PDF: {identity.get('reason')} "
                                f"Resolver: {recovery.get('resolved_by') or recovery.get('llm_source') or 'deterministic fallback'}."
                            ),
                        }
                    )
                    print(f"Recovered PDF for {paper.get('id')}.")
                else:
                    recovery_source = str(recovery.get("llm_source") or "")
                    recovery_note = (
                        f" Alternate lookup: {recovery_source}."
                        if recovery_source
                        else ""
                    )
                    detail = f"{detail}; {recovery_detail}.{recovery_note}".strip()
            if not ok:
                paper.setdefault("notes", []).append(
                    {
                        "time": now(),
                        "kind": "zotero-import-download-blocked",
                        "text": f"Automatic PDF download failed: {detail}. Open the paper URL and download/import manually if needed.",
                    }
                )
                blocked_rows.append([str(paper.get("id")), compact_text(str(paper.get("title")), 48), "manual download needed"])
                failed += 1
                continue
        paper["local_pdf_path"] = str(output_path)
        paper.setdefault("notes", []).append({"time": now(), "kind": "zotero-import-requested", "text": str(output_path)})
        paper["updated_at"] = now()
        queued += 1
        importable_papers.append(paper)
        import_rows.append(
            [
                str(paper.get("id")),
                compact_text(str(paper.get("title")), 48),
                pdf_outcome,
            ]
        )
    write_review_state(review)
    if import_rows and source != "close_reading":
        print_compact_table(
            "Downloaded Literature Papers" if defer_import else "Zotero Import Package",
            ["ID", "Paper", "PDF"],
            import_rows,
            "36;1",
        )
    if blocked_rows:
        print_compact_table("Needs Manual PDF Download", ["ID", "Paper", "Next"], blocked_rows, "33;1")
    selected_ids = [str(paper.get("id") or "") for paper in papers if paper.get("id")]
    ready_ids = [
        str(paper.get("id") or "")
        for paper in importable_papers
        if paper.get("id")
    ]
    failed_ids = [
        str(row[0])
        for row in blocked_rows
        if row and str(row[0])
    ]
    if defer_import:
        pending = review.setdefault("pending_zotero_import", {})
        pending_ids = list(
            dict.fromkeys(
                list(pending.get("paper_ids", []) or []) + ready_ids
            )
        )
        pending_ready = list(
            dict.fromkeys(
                list(pending.get("ready_paper_ids", []) or []) + ready_ids
            )
        )
        pending_failed = [
            paper_id
            for paper_id in dict.fromkeys(
                list(pending.get("failed_paper_ids", []) or []) + failed_ids
            )
            if paper_id not in pending_ready
        ]
        review["pending_zotero_import"] = {
            "status": "pending" if pending_ids else "manual_pdf_needed",
            "paper_ids": pending_ids,
            "ready_paper_ids": pending_ready,
            "failed_paper_ids": pending_failed,
            "source": source,
            "updated_at": now(),
        }
        write_review_state(review)
        print(
            f"Local paper files ready: {len(ready_ids)}; "
            f"manual PDF needed: {len(failed_ids)}."
        )
        print("Zotero import is deferred until close reading starts.")
        log_event(
            state,
            "literature-zotero-import-deferred",
            f"Deferred Zotero import for {len(selected_ids)} paper(s); "
            f"{len(ready_ids)} local PDF(s) ready",
        )
        return {
            "status": "deferred",
            "paper_ids": selected_ids,
            "ready_paper_ids": ready_ids,
            "failed_paper_ids": failed_ids,
        }
    if importable_papers:
        # Each close-reading round owns a fresh Zotero collection and fresh
        # parent items. Reusing prior library items can make the collection
        # appear complete before its membership request has actually run, and
        # can bind new annotations to an earlier review round.
        papers_to_import = list(importable_papers)
        for paper in papers_to_import:
            if paper.get("zotero_item_id") or paper.get("zotero_key"):
                paper.setdefault("notes", []).append(
                    {
                        "time": now(),
                        "kind": "zotero-fresh-collection-import",
                        "text": (
                            "Prepared a fresh Zotero item for this close-reading "
                            "collection instead of reusing a prior library item."
                        ),
                    }
                )
            paper.pop("zotero_item_id", None)
            paper.pop("zotero_key", None)
        write_review_state(review)
        collection_name = zotero_import_collection_name(review, source)
        bridge_status = zotero_automatic_import_bridge_status()
        bridge_ready = bool(bridge_status.get("ready"))
        if bridge_status.get("launch_ready"):
            zotero_running = process_running(
                ZOTERO_PROCESS_NAMES,
                command_patterns=("Zotero.app/Contents/MacOS/zotero",),
            )
            bridge_ready = zotero_running is False
        bridge_installer_path = ""
        if not bridge_ready:
            bridge_installer_path = next(
                (
                    str(path)
                    for path in bridge_status.get("package_paths", []) or []
                    if str(path).endswith(".xpi")
                ),
                "",
            )
        collection_plan_rows = [
            [
                str(paper.get("id") or ""),
                compact_text(str(paper.get("title") or ""), 48),
                "automatic bridge import",
            ]
            for paper in papers_to_import
        ]
        if collection_plan_rows and source != "close_reading":
            print_compact_table(
                "Zotero Collection Plan",
                ["ID", "Paper", "Action"],
                collection_plan_rows,
                "36;1",
            )
        if importable_papers and not bridge_ready:
            fallback_import_path = ""
            if papers_to_import:
                fallback = ZOTERO_IMPORT_INBOX / f"{collection_name}.bib"
                write_zotero_bibtex_import(papers_to_import, fallback)
                fallback_import_path = str(fallback)
            print(
                "Automatic Zotero import paused because the required bridge is unavailable."
            )
            print(f"Reason: {bridge_status.get('reason')}")
            print("The pending paper batch was preserved for retry.")
            if bridge_installer_path:
                print(
                    "Confirm the Zotero add-on installation, restart Zotero, and "
                    "then retry this import. No partial collection was created."
                )
                open_local_app("Zotero", Path(bridge_installer_path).resolve())
            elif not bridge_status.get("path_binding_ready", True):
                print(
                    "Close Zotero, run /literature-install-zotero-bridge from "
                    "this project, restart Zotero, and retry. The existing "
                    "bridge is watching another project directory."
                )
            elif "older than version" in str(bridge_status.get("reason") or ""):
                print(
                    "Run /literature-install-zotero-bridge, restart Zotero, and "
                    "retry. No partial collection was created."
                )
            elif bridge_status.get("launch_ready"):
                print(
                    "Close Zotero completely, then retry; the current bridge will "
                    "activate on the next launch. No partial collection was created."
                )
            elif bridge_status.get("registered_addons"):
                print(
                    "Open Zotero Tools -> Plugins, enable Parallax Zotero "
                    "Bridge, then retry. No partial collection was created."
                )
            else:
                print(
                    "Run /literature-install-zotero-bridge, restart Zotero, and then "
                    "retry this import. No partial collection was created."
                )
            log_event(
                state,
                "literature-send-to-zotero-blocked",
                "Blocked automatic import until the current Zotero bridge is active",
            )
            return {
                "status": "blocked",
                "paper_ids": selected_ids,
                "ready_paper_ids": ready_ids,
                "failed_paper_ids": failed_ids,
                "collection": collection_name,
                "import_path": fallback_import_path,
            }
        clear_import_requests()
        cleanup_zotero_import_manifests()
        import_path = ZOTERO_IMPORT_INBOX / f"{collection_name}.bib"
        write_zotero_bibtex_import(papers_to_import, import_path)
        pdf_import_requests = [
            request
            for paper in papers_to_import
            if (request := queue_pdf_import_request(collection_name, paper))
        ]
        if len(pdf_import_requests) != len(papers_to_import):
            clear_import_requests()
            print(
                "Automatic Zotero import could not be queued because one or more "
                "local files failed PDF validation. The pending batch was preserved."
            )
            return {
                "status": "blocked",
                "paper_ids": selected_ids,
                "ready_paper_ids": ready_ids,
                "failed_paper_ids": failed_ids,
                "collection": collection_name,
                "import_path": str(import_path),
            }
        print_key_values(
            "Import Into Zotero",
            [
                (
                    "Prepared",
                    f"{len(papers_to_import)} new Zotero item(s), "
                    f"{failed} PDF failed",
                ),
                ("Backup BibTeX", str(import_path)),
                ("Collection", collection_name),
                ("PDF folder", str(ZOTERO_IMPORT_INBOX.resolve())),
                ("Zotero action", "Automatic import through the local bridge"),
            ],
            "36;1",
        )
        if not open_local_app("Zotero"):
            print(
                "The Zotero import package and pending paper batch were preserved. "
                "Open Zotero, then run /literature-next to retry the import."
            )
            log_event(
                state,
                "literature-send-to-zotero-launch-failed",
                f"Could not launch Zotero for automatic import {import_path}",
            )
            return {
                "status": "blocked",
                "paper_ids": selected_ids,
                "ready_paper_ids": ready_ids,
                "failed_paper_ids": failed_ids,
                "collection": collection_name,
                "import_path": str(import_path),
            }
        switch_shortcut = "Cmd+Tab" if platform_key() == "macos" else "Alt+Tab"
        print(
            "Zotero will remain open while the bridge imports the papers and creates "
            f"the collection. Reading capture starts automatically; use {switch_shortcut} "
            "to return to the CLI when needed."
        )
        log_event(
            state,
            "literature-send-to-zotero",
            f"Queued bridge import for {len(papers_to_import)} fresh PDF item(s) "
            f"in collection {collection_name}; failed {failed}",
        )
        processed_ids = {
            str(paper.get("id") or "")
            for paper in importable_papers
            if paper.get("id")
        }
        mark_pending_zotero_import_started(
            review,
            processed_ids,
            collection_name,
        )
        return {
            "status": "opened",
            "paper_ids": selected_ids,
            "imported_paper_ids": sorted(processed_ids),
            "failed_paper_ids": failed_ids,
            "collection": collection_name,
            "import_path": str(import_path),
        }
    elif failed:
        print(f"No Zotero import package was created; {failed} paper(s) failed.")
        log_event(state, "literature-send-to-zotero", f"No Zotero import package created; failed {failed}")
    return {
        "status": "failed" if failed else "no_papers",
        "paper_ids": selected_ids,
        "ready_paper_ids": ready_ids,
        "failed_paper_ids": failed_ids,
    }


def command_literature_import_pdf_annotations(state: dict[str, Any], args: list[str]) -> None:
    review = load_literature_review_or_warn()
    if not review:
        return
    if not args:
        print("Usage: /literature-import-pdf-annotations <pdf-or-folder> [paper-id-or-title]")
        return
    path = Path(args[0]).expanduser()
    if not path.exists():
        print(f"Path not found: {path}")
        return
    paper_ref = " ".join(args[1:]).strip()
    result = import_pdf_annotations(review, path, paper_ref)
    imported = result.get("imported", [])
    errors = result.get("errors", [])
    total = sum(int(item.get("annotations") or 0) for item in imported)
    context = {
        "id": len(state["literature_review_contexts"]) + 1,
        "path": str(LIT_REVIEW_STATE),
        "created_at": now(),
        "topic": review.get("topic", ""),
        "current_step": review.get("current_step", ""),
        "status": "pdf_annotations_imported",
        "event_count": total,
        "summary_lines": [
            f"Imported {total} PDF annotation(s) from {path}.",
            f"Files processed: {len(imported)}; errors: {len(errors)}.",
        ],
    }
    state["literature_review_contexts"].append(context)
    log_event(state, "literature-import-pdf-annotations", context["summary_lines"][0])
    for line in context["summary_lines"]:
        print(line)
    for error in errors[:3]:
        print(f"- {error.get('path')}: {error.get('error')}")
    show_next_step(review)


def command_literature_observe_pdf(state: dict[str, Any], args: list[str]) -> None:
    review = load_literature_review_or_warn()
    if not review:
        return
    reader = "default"
    filtered_args = []
    index = 0
    while index < len(args):
        if args[index] == "--reader" and index + 1 < len(args):
            reader = args[index + 1].lower()
            index += 2
            continue
        filtered_args.append(args[index])
        index += 1
    if not filtered_args:
        chosen, paper_ref = choose_pdf_observation_target(review)
        if not chosen:
            print("PDF observation cancelled.")
            return
        path = chosen
        reader = choose_pdf_reader()
    else:
        first = filtered_args[0]
        paper = find_paper(review, first)
        if paper and paper_local_pdf_path(paper):
            path = paper_local_pdf_path(paper) or Path("")
            paper_ref = str(paper.get("id") or first)
        elif paper and not paper_local_pdf_path(paper):
            url = paper_reading_url(paper)
            if url and (is_pdf_url(url) or paper.get("view_type") == "pdf" or "pdf-viewed" in paper.get("tags", [])):
                output_dir = Path.home() / "Downloads" / "CLI Literature PDFs"
                path = output_dir / safe_pdf_filename(paper, url)
                existing_pdf = existing_pdf_for_paper(paper, path)
                if existing_pdf:
                    path = existing_pdf
                    detail = "reused existing local PDF"
                else:
                    print(f"Downloading {paper.get('id')} for local PDF reading.")
                    ok, detail = download_pdf(url, path)
                    if not ok:
                        print(f"Download failed: {detail}")
                        return
                paper["local_pdf_path"] = str(path)
                paper.setdefault("notes", []).append({"time": now(), "kind": "pdf-downloaded", "text": str(path)})
                paper["updated_at"] = now()
                write_review_state(review)
                print(f"Local PDF ready: {path} ({detail})")
                paper_ref = str(paper.get("id") or first)
            else:
                print(f"{paper.get('id')} has no direct PDF/local file to observe.")
                return
        else:
            path = Path(first).expanduser()
            explicit_ref = " ".join(filtered_args[1:]).strip()
            matched = find_paper_for_pdf_path(review, path, explicit_ref)
            paper_ref = str((matched or {}).get("id") or explicit_ref)
        if reader == "default" and interactive_available():
            reader = choose_pdf_reader()
    if reader == "zotero":
        command_literature_observe_zotero_pdf(state, [])
        return
    if not path.exists():
        print(f"Path not found: {path}")
        return
    if reader == "controlled":
        paper = find_paper(review, paper_ref) if paper_ref else find_paper_for_pdf_path(review, path)
        title = str((paper or {}).get("title") or path.name)
        reader_path = write_controlled_pdf_reader(path, paper_ref, title)
        output = PDF_BRIDGE_DIR / "controlled-reader-session.jsonl"
        print("Controlled PDF reader observation mode.")
        print(f"- PDF: {path}")
        if paper_ref:
            print(f"- Matched paper: {paper_ref}")
        print("- Tracks before-save notes, page changes, judgment, tags, and page dwell time.")
        print("- Return here and press Enter when done reading.")
        result = observe_target(reader_path.resolve().as_uri(), output=output)
        if not result.get("ok"):
            print(result.get("error") or "Controlled PDF reader failed.")
            return
        events = read_jsonl(output)
        applied = apply_controlled_pdf_events(review, path, paper_ref, events)
        readback = build_literature_readback(
            review,
            [str(applied.get("paper_id") or paper_ref)] if applied.get("paper_id") or paper_ref else [],
            annotations_by_paper={str(applied.get("paper_id")): int(applied.get("added_notes") or 0)} if applied.get("paper_id") else {},
            dwell_by_paper={str(applied.get("paper_id")): float(applied.get("total_dwell_seconds") or 0)} if applied.get("paper_id") else {},
            source="controlled_pdf",
        )
        readback_lines = literature_readback_lines(readback)
        context = {
            "id": len(state["literature_review_contexts"]) + 1,
            "path": str(LIT_REVIEW_STATE),
            "created_at": now(),
            "topic": review.get("topic", ""),
            "current_step": review.get("current_step", ""),
            "status": "controlled_pdf_observed",
            "event_count": len(events),
            "summary_lines": [
                f"Controlled PDF reader captured {len(events)} event(s).",
                f"Attached {applied['added_notes']} unsaved reader note(s) to {applied.get('paper_id') or paper_ref or 'the matched paper'}.",
                f"Tracked page dwell on {applied['page_count']} page(s), total {applied['total_dwell_seconds']} seconds.",
            ]
            + ([f"Marked paper as {applied['status']}."] if applied.get("status") else [])
            + ([f"Added tags: {', '.join(applied['tags'])}."] if applied.get("tags") else [])
            + readback_lines,
            "semantic_observations": readback.get("semantic_observations", []),
        }
        state["literature_review_contexts"].append(context)
        log_event(state, "literature-observe-pdf", "; ".join(context["summary_lines"]))
        for line in context["summary_lines"]:
            print(line)
        show_next_step(review)
        return
    before = snapshot_pdf_annotations(path)
    read_session = begin_pdf_read_session(path, reader=pdf_reader_label(reader))
    print("PDF reader observation mode.")
    print(f"- Watching: {path}")
    if paper_ref:
        print(f"- Matched paper: {paper_ref}")
    print(f"- Before: {sum(len(items) for items in before.get('files', {}).values())} annotation(s)")
    print_pdf_reader_instructions(reader, path, paper_ref)
    if not confirm_action("Open PDF reader?", default=True):
        print("PDF observation cancelled.")
        return
    open_pdf_target(path, reader)
    input("Press Enter after you save PDF annotations...")
    completed_session = finish_pdf_read_session(read_session)
    after = snapshot_pdf_annotations(path)
    diff = diff_pdf_annotation_snapshots(before, after)
    result = apply_pdf_annotation_diff(review, diff, paper_ref)
    annotations_by_paper = result.get("annotations_by_paper", {})
    attached_lines = [
        f"Imported {count} annotation(s) into {paper_id}."
        for paper_id, count in sorted(annotations_by_paper.items())
    ]
    readback_paper_ids = list(result.get("paper_ids", []) or [])
    if paper_ref and paper_ref not in readback_paper_ids:
        readback_paper_ids.append(paper_ref)
    ask_status_after_readback(review, readback_paper_ids)
    readback = build_literature_readback(
        review,
        readback_paper_ids,
        annotations_by_paper=annotations_by_paper,
        source="local_pdf",
    )
    readback_lines = literature_readback_lines(readback)
    page_readback_lines = annotation_page_readback_lines("PDF", result)
    context = {
        "id": len(state["literature_review_contexts"]) + 1,
        "path": str(LIT_REVIEW_STATE),
        "created_at": now(),
        "topic": review.get("topic", ""),
        "current_step": review.get("current_step", ""),
        "status": "pdf_observed",
        "event_count": result["added_annotations"],
        "summary_lines": [
            f"Read {paper_ref or 'local PDF/folder'} from local file with {pdf_reader_label(reader)}.",
            f"PDF read session duration: {completed_session['duration_seconds']} seconds.",
            f"PDF annotations before/after: {diff['before_count']} -> {diff['after_count']}.",
            f"Added {result['added_annotations']} annotation(s); removed {result['removed_annotations']}.",
            f"Annotation extraction errors: {result['errors']}.",
        ]
        + attached_lines
        + page_readback_lines
        + readback_lines,
        "semantic_observations": readback.get("semantic_observations", []),
    }
    if result["added_annotations"] == 0 and diff["before_count"] == diff["after_count"]:
        context["summary_lines"].append(
            "No saved PDF annotation changes were detected. If comments were added but not saved by the reader, they are not present in the PDF file yet."
        )
    state["literature_review_contexts"].append(context)
    log_event(state, "literature-observe-pdf", "; ".join(context["summary_lines"]))
    for line in context["summary_lines"]:
        print(line)
    show_next_step(review)


def command_literature_observe_zotero_pdf(state: dict[str, Any], args: list[str]) -> None:
    review = load_literature_review_or_warn()
    if not review:
        return
    db_path = ""
    collection = ""
    if args:
        db_path, collection = split_zotero_bridge_args(args)
    elif interactive_available():
        collection = choose_zotero_collection(db_path)
    before = read_zotero_pdf_annotations(db_path)
    if not before.get("ok"):
        print(f"Zotero PDF bridge failed: {before.get('error')}")
        return
    before_db = read_zotero_snapshot(db_path, collection)
    if not before_db.get("ok"):
        print(f"Zotero DB bridge failed: {before_db.get('error')}")
        return
    read_session = begin_pdf_read_session(None, reader="Zotero PDF Reader")
    print("Zotero PDF reader bridge monitor.")
    print(f"- Database: {before.get('db_path')}")
    print(f"- Collection scope: {zotero_collection_label(before_db, collection)}")
    print(f"- Before: {len(before.get('annotations', []))} Zotero PDF annotation(s)")
    print(f"- Before: {len(before_db.get('papers', []))} Zotero paper item(s)")
    print("I will open Zotero. Read/highlight/comment PDFs, add notes, tag/sort papers, then return here and press Enter.")
    print("Tracked after save: Zotero PDF annotations, child notes, tags, collections, added papers, and metadata changes.")
    print("Not tracked by Zotero's local database: simple clicking/opening a paper with no saved change.")
    if not confirm_action("Open Zotero?", default=True):
        print("Zotero PDF observation cancelled.")
        return
    open_local_app("Zotero")
    input("Press Enter after you finish Zotero PDF reading/annotations...")
    completed_session = finish_pdf_read_session(read_session)
    after = read_zotero_pdf_annotations(db_path)
    if not after.get("ok"):
        print(f"Zotero PDF bridge failed after observation: {after.get('error')}")
        return
    after_db = read_zotero_snapshot(db_path, collection)
    if not after_db.get("ok"):
        print(f"Zotero DB bridge failed after observation: {after_db.get('error')}")
        return
    synced_db_result = upsert_zotero_bridge_items(review, after_db.get("papers", []), source="zotero_pdf_db_snapshot")
    diff = diff_zotero_pdf_annotation_snapshots(before, after)
    result = apply_zotero_pdf_annotation_diff(review, diff)
    db_diff = diff_zotero_db_snapshots(before_db, after_db)
    changed_items = [item.get("after", {}) for item in db_diff.get("changed", [])]
    db_result = upsert_zotero_bridge_items(review, db_diff.get("added", []) + changed_items, source="zotero_pdf_db_monitor")
    collection_lines = zotero_collection_readback_lines(db_diff)
    saved_change_count = (
        result["added_annotations"]
        + result["stored_unmatched_annotations"]
        + len(db_diff.get("added", []))
        + len(db_diff.get("changed", []))
        + len(collection_lines)
    )
    saved_change_note = (
        "No saved Zotero library-item changes were detected. Reading/clicking without annotations, notes, tags, or collection changes is not exposed by the Zotero local database."
        if saved_change_count == 0
        else "Saved Zotero changes were detected and merged into the review state."
    )
    unmatched_preview = []
    for annotation in diff.get("added", [])[:3]:
        if annotation.get("zotero_parent_item_id") and result["unmatched_annotations"]:
            text = annotation.get("comment") or annotation.get("text") or annotation.get("type") or "annotation"
            unmatched_preview.append(compact_text(str(text), 90))
    readback_paper_ids = list(
        dict.fromkeys(
            list(result.get("paper_ids", []) or [])
            + list(db_result.get("paper_ids", []) or [])
            + list(synced_db_result.get("paper_ids", []) or [])
        )
    )
    readback = build_literature_readback(
        review,
        readback_paper_ids,
        annotations_by_paper=result.get("annotations_by_paper", {}),
        source="zotero_pdf",
    )
    context = {
        "id": len(state["literature_review_contexts"]) + 1,
        "path": str(LIT_REVIEW_STATE),
        "created_at": now(),
        "topic": review.get("topic", ""),
        "current_step": review.get("current_step", ""),
        "status": "zotero_pdf_observed",
        "event_count": saved_change_count,
        "summary_lines": [
            f"Zotero PDF read session duration: {completed_session['duration_seconds']} seconds.",
            f"Zotero PDF annotations before/after: {diff['before_count']} -> {diff['after_count']}.",
            f"Attached {result['added_annotations']} annotation(s) to review papers; stored {result['stored_unmatched_annotations']} unmatched annotation(s) as unlinked Zotero evidence.",
            f"Zotero library before/after: {db_diff['before_count']} -> {db_diff['after_count']} papers.",
            f"Zotero saved changes: added {len(db_diff['added'])}, changed {len(db_diff['changed'])}, removed {len(db_diff['removed'])}.",
            f"Synced Zotero library snapshot to review state: created {synced_db_result['created']}, updated {synced_db_result['updated']}.",
            f"Applied Zotero DB changes to review state: created {db_result['created']}, updated {db_result['updated']}.",
            saved_change_note,
        ]
        + annotation_page_readback_lines("Zotero PDF", result)
        + collection_lines
        + zotero_duplicate_warnings(after_db)
        + literature_readback_lines(readback),
        "semantic_observations": readback.get("semantic_observations", []),
    }
    for preview in unmatched_preview:
        context["summary_lines"].append(f"Unmatched Zotero annotation preview: {preview}")
    state["literature_review_contexts"].append(context)
    log_event(state, "literature-observe-zotero-pdf", "; ".join(context["summary_lines"]))
    for line in context["summary_lines"]:
        print(line)
    show_next_step(review)


def command_literature_next(state: dict[str, Any], args: list[str]) -> None:
    review = load_literature_review_or_warn()
    if not review:
        return
    checkpoint = checkpoint_literature_evidence(
        state,
        review,
        "literature_next",
    )
    render_live_zotero_annotation_checkpoint(review)
    recommendation = show_next_step(review)
    log_event(state, "literature-next", f"Recommended next step: {recommendation.get('step', '')}")
    if not interactive_available():
        return
    step = recommendation.get("step")
    if str(review.get("workflow_origin") or "") == "corpus_first" and step in {
        "citation_decisions",
        "organize_corpus",
    }:
        continue_corpus_first_workflow(state, review)
        return
    if step == "search":
        if confirm_action("Open the recommended observed search now?", default=True):
            query_index = int(recommendation.get("query_index") or 0) + 1
            command_literature_search(state, [str(query_index)])
        else:
            warning = recommendation.get("warning") or "Proceeding without more search may make the review less complete."
            print(f"Warning: {warning}")
            choice = choose_action(
                "Proceed anyway?",
                [
                    ("Open selected paper(s) from reading queue", "queue"),
                    ("Open Zotero workspace", "zotero-workspace"),
                    ("Choose/download local PDF to read", "pdf"),
                    ("Skip", "skip"),
                ],
                default="skip",
            )
            if choice == "zotero-workspace":
                command_literature_observe_zotero_live(state, [])
            elif choice == "queue":
                command_literature_open_paper(state, [])
            elif choice == "pdf":
                command_literature_observe_pdf(state, [])
        return
    if step == "zotero_or_pdf":
        choice = choose_action(
            "Which app should I open/observe?",
            [
                ("Open selected paper(s) from reading queue", "queue"),
                ("Open Zotero workspace", "zotero-workspace"),
                ("Choose/download local PDF to read", "pdf"),
                ("Skip", "skip"),
            ],
            default="skip",
        )
        if choice == "zotero-workspace":
            command_literature_observe_zotero_live(state, [])
        elif choice == "queue":
            command_literature_open_paper(state, [])
        elif choice == "pdf":
            command_literature_observe_pdf(state, [])
        return
    if step == "citation_expansion":
        choice = choose_action(
            "Coverage gaps remain. What should I do?",
            [
                ("Add adaptive search queries", "adapt"),
                ("Open next adaptive search", "search"),
                ("Write structured review artifact anyway", "artifact"),
                ("Skip", "skip"),
            ],
            default="adapt",
        )
        if choice == "adapt":
            command_literature_adapt_search(state, [])
        elif choice == "search":
            recommendations = update_adaptive_search_queries(review)
            query = (recommendations.get("queries") or [""])[0]
            if query:
                queries = review.get("search_queries", [])
                query_index = queries.index(query) + 1 if query in queries else len(queries)
                command_literature_search(state, [str(query_index)])
        elif choice == "artifact":
            command_literature_artifact(state, [])
        return
    if step == "synthesis" and confirm_action("Write synthesis now?", default=True):
        command_literature_synthesis(state, [])


def refresh_review_citation_metadata(
    review: dict[str, Any],
) -> dict[str, Any]:
    events: list[dict[str, Any]] = []
    seen_paths = set()
    for session in review.get("search_sessions", []) or []:
        if not isinstance(session, dict):
            continue
        path_value = str(session.get("session_path") or "").strip()
        if not path_value or path_value in seen_paths:
            continue
        seen_paths.add(path_value)
        path = Path(path_value).expanduser()
        if path.exists():
            events.extend(read_jsonl(path))
    result = enrich_review_metadata_from_web_events(review, events)
    if result.get("updated"):
        write_review_state(review)
    return result


def verify_synthesis_paper_inclusion(
    review: dict[str, Any],
    request: str,
) -> str | None:
    included_ids = extract_included_paper_ids(request, review)
    if included_ids:
        return request
    citation_range_ids = synthesis_citation_range_paper_ids(review)
    return (
        request + ", include papers " + ", ".join(citation_range_ids)
        if citation_range_ids
        else request
    )


def synthesis_supported_paper_ids(selection: dict[str, Any]) -> list[str]:
    """Return cited papers with direct or contextual task evidence."""
    citation_ids = [
        str(value)
        for value in (
            selection.get("citation_range_paper_ids")
            or selection.get("included_paper_ids")
            or []
        )
    ]
    supported_ids = {
        str(value)
        for field in (
            "direct_paper_ids",
            "contextual_paper_ids",
            "contradictory_paper_ids",
        )
        for value in selection.get(field, []) or []
    }
    return [paper_id for paper_id in citation_ids if paper_id in supported_ids]


def synthesis_evidence_supported_paper_ids(
    selection: dict[str, Any],
) -> list[str]:
    """Return supported papers that also have usable selected claim evidence."""
    supported_ids = synthesis_supported_paper_ids(selection)
    if "selected_evidence" not in selection:
        return supported_ids
    evidence_paper_ids = {
        str(observation.get("paper_id") or "")
        for observation in selection.get("selected_evidence", []) or []
        if isinstance(observation, dict)
        and str(observation.get("task_relation") or "direct")
        in {"direct", "contextual"}
        and any(
            isinstance(ref, dict)
            and str(ref.get("annotation_id") or ref.get("evidence_id") or "")
            for ref in observation.get("evidence_refs", []) or []
        )
    }
    return [paper_id for paper_id in supported_ids if paper_id in evidence_paper_ids]


def synthesis_submission_profile(
    request: str,
    *,
    style: str | None = None,
    formats: list[str] | None = None,
    output: Path | None = None,
    existing_bibliography: Path | None = None,
    citation_command: str = "cite",
) -> dict[str, Any]:
    inferred_style = None
    style_match = re.search(
        r"(?i)\b(APA|ACM|CHI|IEEE)(?:\s+(?:citation\s+)?style)\b",
        request,
    )
    if style_match:
        inferred_style = style_match.group(1).lower()
    inferred_formats = []
    if re.search(r"(?i)\b(?:DOCX|Word document|Word manuscript)\b", request):
        inferred_formats.append("docx")
    if re.search(r"(?i)\b(?:LaTeX|TeX)(?:\s+(?:output|file|manuscript))?\b", request):
        inferred_formats.append("latex")
    selected_formats = list(
        dict.fromkeys(
            value.lower()
            for value in (formats or inferred_formats or ["markdown"])
        )
    )
    if output and output.suffix.lower() in {".docx", ".tex"}:
        inferred = "docx" if output.suffix.lower() == ".docx" else "latex"
        if inferred not in selected_formats:
            selected_formats.append(inferred)
    if "all" in selected_formats:
        selected_formats = ["markdown", "latex", "docx"]
    if "markdown" not in selected_formats:
        selected_formats.insert(0, "markdown")
    unknown = set(selected_formats) - {"markdown", "latex", "docx"}
    if unknown:
        raise ValueError(
            "Unknown synthesis output format: " + ", ".join(sorted(unknown))
        )
    if citation_command not in LATEX_COMMANDS:
        raise ValueError(
            "Unknown LaTeX citation command. Use cite, citep, citet, or autocite."
        )
    style_profile = normalize_style(style or inferred_style or "pandoc")
    return {
        "style": style_profile,
        "style_request": style or inferred_style or "pandoc",
        "formats": selected_formats,
        "existing_bibliography": str(existing_bibliography or ""),
        "citation_command": citation_command,
        "original_request": request,
    }


def strip_synthesis_submission_directives(request: str) -> str:
    cleaned = request
    patterns = [
        r"(?i)\b(?:in|using|with)?\s*(?:APA|ACM|CHI|IEEE)"
        r"\s+(?:citation\s+)?style\b",
        r"(?i)\b(?:as|to|in)?\s*(?:a\s+)?"
        r"(?:DOCX|Word document|Word manuscript)"
        r"(?:\s+(?:file|output|format))?\b",
        r"(?i)\b(?:as|to|in)?\s*(?:a\s+)?(?:LaTeX|TeX)"
        r"(?:\s+(?:file|output|format|manuscript))?\b",
    ]
    for pattern in patterns:
        cleaned = re.sub(pattern, " ", cleaned)
    cleaned = re.sub(r"(?i)\s+\band\b\s*$", "", cleaned)
    cleaned = re.sub(r"\s+([,.;:])", r"\1", cleaned)
    cleaned = re.sub(r"[,;]\s*[,;]+", ", ", cleaned)
    return " ".join(cleaned.split()).strip(" ,;")


def synthesis_metadata_resolution(
    review: dict[str, Any],
    selection: dict[str, Any],
) -> dict[str, Any]:
    supported_ids = synthesis_supported_paper_ids(selection)
    # Retry against the current Zotero database before consulting external
    # metadata services. This makes the retry action refresh fields Zotero
    # already knows, including item_type.
    try:
        snapshot = read_zotero_snapshot()
        if snapshot.get("ok"):
            snapshot = scope_zotero_snapshot_to_review_papers(
                review,
                snapshot,
                supported_ids,
            )
            upsert_zotero_bridge_items(
                review,
                snapshot.get("papers", []),
                source="zotero_citation_metadata_refresh",
            )
    except Exception:
        # External resolution below remains available if Zotero is unavailable.
        pass
    citation_ids = {
        str(value)
        for value in (
            selection.get("citation_range_paper_ids")
            or selection.get("included_paper_ids")
            or []
        )
    }
    metadata_selection = {
        **selection,
        "included_paper_ids": supported_ids,
        "excluded_paper_ids": list(
            dict.fromkeys(
                [
                    *[
                        str(value)
                        for value in selection.get("excluded_paper_ids", []) or []
                    ],
                    *sorted(citation_ids - set(supported_ids)),
                ]
            )
        ),
    }
    papers = synthesis_bibliography_papers(review, metadata_selection)
    for paper in papers:
        local_path = Path(str(paper.get("local_pdf_path") or "")).expanduser()
        if local_path.is_file():
            refresh_local_pdf_identity(paper, local_path)
    result = resolve_review_metadata(
        review,
        papers,
        allow_network=True,
        timeout=5.0,
    )
    selection["citation_metadata"] = result
    write_review_state(review)
    return result


def synthesis_evidence_adjudication(
    review: dict[str, Any],
    selection: dict[str, Any],
    *,
    provider: str,
    model: str | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    annotation_papers = {
        str(item.get("annotation_id") or ""): str(item.get("paper_id") or "")
        for item in selection.get("annotation_evidence_diagnostics", []) or []
        if isinstance(item, dict) and item.get("annotation_id")
    }
    with ThreadPoolExecutor(max_workers=2) as executor:
        annotation_future = executor.submit(
            adjudicate_selection,
            review,
            selection,
            provider=provider,
            model=model,
        )
        paper_future = executor.submit(
            adjudicate_papers,
            review,
            selection,
            provider=provider,
            model=model,
        )
        result = annotation_future.result()
        paper_result = paper_future.result()
    result = reconcile_paper_annotation_decisions(review, selection, result, paper_result)
    if result.get("decisions"):
        persist_adjudication(review, selection, result)
        write_review_state(review)
        selection = build_grounding_selection(
            review,
            str(selection.get("request") or ""),
            task_type="related_work",
        )
    citation_ids = list(
        selection.get("citation_range_paper_ids")
        or selection.get("included_paper_ids")
        or []
    )
    evidence_demoted_ids: set[str] = set()
    if paper_result.get("status") == "completed":
        paper_decisions = {
            str(item.get("paper_id") or ""): item
            for item in paper_result.get("papers", []) or []
            if isinstance(item, dict) and item.get("paper_id")
        }
        direct_list = [
            paper_id
            for paper_id in citation_ids
            if (paper_decisions.get(str(paper_id)) or {}).get("relation") == "direct"
        ]
        contextual_list = [
            paper_id
            for paper_id in citation_ids
            if (paper_decisions.get(str(paper_id)) or {}).get("relation") == "contextual"
        ]
        insufficient_list = [
            paper_id
            for paper_id in citation_ids
            if (paper_decisions.get(str(paper_id)) or {}).get("relation")
            == "relevant_but_insufficient_evidence"
        ]
        unrelated_list = [
            paper_id
            for paper_id in citation_ids
            if (paper_decisions.get(str(paper_id)) or {}).get("relation") == "unrelated"
        ]
        evidence_supported_ids = set(
            synthesis_evidence_supported_paper_ids(
                {
                    **selection,
                    "direct_paper_ids": direct_list,
                    "contextual_paper_ids": contextual_list,
                }
            )
        )
        evidence_demoted_ids = {
            str(paper_id)
            for paper_id in [*direct_list, *contextual_list]
            if str(paper_id) not in evidence_supported_ids
        }
        direct_list = [
            paper_id
            for paper_id in direct_list
            if str(paper_id) not in evidence_demoted_ids
        ]
        contextual_list = [
            paper_id
            for paper_id in contextual_list
            if str(paper_id) not in evidence_demoted_ids
        ]
        insufficient_list = list(
            dict.fromkeys([*insufficient_list, *sorted(evidence_demoted_ids)])
        )
        selection["citation_range_paper_ids"] = list(citation_ids)
        selection["direct_paper_ids"] = direct_list
        selection["contextual_paper_ids"] = contextual_list
        selection["relevant_but_insufficient_paper_ids"] = insufficient_list
        selection["proposed_unrelated_paper_ids"] = unrelated_list
        selection["selected_paper_ids"] = list(
            dict.fromkeys([*direct_list, *contextual_list])
        )
        selection["gap_adjudications"] = list(
            paper_result.get("gap_verdicts", []) or []
        )
    direct_ids = {
        str(value)
        for field in ("direct_paper_ids", "contradictory_paper_ids")
        for value in selection.get(field, []) or []
    }
    supported_ids = set(synthesis_supported_paper_ids(selection))
    decision_reasons: dict[str, list[dict[str, Any]]] = {}
    for decision in result.get("decisions", []) or []:
        if not isinstance(decision, dict):
            continue
        paper_id = annotation_papers.get(str(decision.get("annotation_id") or ""), "")
        if paper_id:
            decision_reasons.setdefault(paper_id, []).append(decision)
    excluded_by_id = {
        str(item.get("paper_id") or ""): item
        for item in selection.get("excluded", []) or []
        if isinstance(item, dict) and item.get("paper_id")
    }
    paper_map = {
        str(paper.get("id") or ""): paper
        for paper in current_review_papers(review)
        if isinstance(paper, dict) and paper.get("id")
    }
    paper_review = []
    for paper_id in citation_ids:
        paper_decision = next(
            (
                item
                for item in paper_result.get("papers", []) or []
                if str(item.get("paper_id") or "") == str(paper_id)
            ),
            {},
        )
        relation = (
            "relevant_but_insufficient_evidence"
            if str(paper_id) in evidence_demoted_ids
            else str(paper_decision.get("relation") or "")
        ) or (
            "direct" if paper_id in direct_ids else
            "contextual" if paper_id in supported_ids else
            "unrelated"
        )
        decisions = decision_reasons.get(str(paper_id), [])
        best_decision = max(
            decisions,
            key=lambda item: float(item.get("confidence") or 0.0),
            default={},
        )
        reason = (
            "The paper is relevant to the task, but its selected annotations do not "
            "provide enough page-level evidence for a substantive claim."
            if str(paper_id) in evidence_demoted_ids
            else str(
                paper_decision.get("reason")
                or best_decision.get("rationale")
                or ""
            ).strip()
        )
        if not reason:
            reason = str(
                (excluded_by_id.get(str(paper_id)) or {}).get("reason") or ""
            ).strip()
        if not reason:
            reason = (
                "Its page-level evidence directly supports the current task."
                if relation == "direct"
                else "Its page-level evidence is useful for qualified background or comparison."
                if relation == "contextual"
                else "The paper is relevant, but its saved annotations are not sufficient for a substantive claim."
                if relation == "relevant_but_insufficient_evidence"
                else "Its current annotations do not support a requested theme or research gap."
            )
        paper_review.append(
            {
                "paper_id": str(paper_id),
                "title": str((paper_map.get(str(paper_id)) or {}).get("title") or ""),
                "relation": relation,
                "reason": concise_paper_reason(reason, relation),
                "source": "llm" if paper_decision or best_decision else "local_checks",
            }
        )
    selection["paper_evidence_review"] = paper_review
    selection["evidence_adjudication"] = {
        key: value
        for key, value in result.items()
        if key != "decisions"
    }
    selection["paper_evidence_adjudication"] = paper_result
    if provider != "deterministic" and result.get("status") == "unavailable":
        detail = str(result.get("error") or "").strip()
        if "timed out" in detail.lower():
            message = "LLM evidence verification timed out"
        elif "non-json" in detail.lower() or "no valid" in detail.lower():
            message = "LLM evidence verification returned an invalid structured response"
        elif detail:
            message = "LLM evidence verification could not be completed: " + compact_text(
                detail,
                180,
            )
        else:
            message = "LLM evidence verification could not be completed"
        ui_warning(message + "; using the local evidence checks.")
    return selection, result


def render_synthesis_plan(
    selection: dict[str, Any],
    metadata: dict[str, Any],
    adjudication: dict[str, Any],
) -> None:
    sufficiency = selection.get("evidence_sufficiency") or {}
    profile = selection.get("submission_profile") or {}
    style = profile.get("style") or {}
    output_summary = (
        f"{', '.join(profile.get('formats', []) or ['markdown'])} · "
        f"{style.get('label', 'Pandoc citations')}"
    )
    if profile.get("existing_bibliography"):
        output_summary += " · merge existing BibTeX"
    included_ids = list(selection.get("selected_paper_ids", []) or [])
    excluded_ids = list(selection.get("excluded_paper_ids", []) or [])
    citation_range_ids = [
        str(value)
        for value in (
            selection.get("citation_range_paper_ids")
            or selection.get("included_paper_ids")
            or included_ids
        )
    ]
    direct_ids = list(
        dict.fromkeys(
            str(paper_id)
            for field in ("direct_paper_ids", "contradictory_paper_ids")
            for paper_id in selection.get(field, []) or []
            if str(paper_id) in set(citation_range_ids)
        )
    )
    supported_ids = synthesis_supported_paper_ids(selection)
    contextual_ids = [
        paper_id for paper_id in supported_ids if paper_id not in set(direct_ids)
    ]
    insufficient_ids = [
        str(paper_id)
        for paper_id in selection.get("relevant_but_insufficient_paper_ids", []) or []
        if str(paper_id) in set(citation_range_ids)
    ]
    unrelated_ids = [
        paper_id
        for paper_id in citation_range_ids
        if paper_id not in set(supported_ids) | set(insufficient_ids)
    ]
    selected_id_set = {str(paper_id) for paper_id in included_ids}
    relevant_annotation_ids = {
        str(ref.get("annotation_id") or "")
        for observation in selection.get("selected_evidence", []) or []
        if isinstance(observation, dict)
        and str(observation.get("paper_id") or "") in selected_id_set
        for ref in observation.get("evidence_refs", []) or []
        if isinstance(ref, dict) and ref.get("annotation_id")
    }
    relevant_evidence_count = (
        len(relevant_annotation_ids)
        if relevant_annotation_ids
        else int(selection.get("task_relevant_annotation_count") or 0)
        if included_ids
        else 0
    )

    def paper_range(ids: list[str]) -> str:
        if not ids:
            return "none"
        return f"{len(ids)} paper{'s' if len(ids) != 1 else ''} · " + ", ".join(ids)

    coverage_matrix = list(selection.get("claim_coverage_matrix", []) or [])
    unresolved = (
        [
            str(row.get("facet") or "")
            for row in coverage_matrix
            if row.get("facet")
            and str(row.get("status") or "")
            in {"uncovered", "contradictory_only"}
        ]
        if coverage_matrix
        else list(selection.get("unresolved_scope_facets", []) or [])
    )
    evidence_status = str(sufficiency.get("status") or "")
    readiness_parts = []
    if unresolved:
        readiness_parts.append("Needs evidence for: " + "; ".join(unresolved))
    elif evidence_status == "partial":
        readiness_parts.append(
            "Partial evidence; generated claims will preserve the evidence limits"
        )
    elif evidence_status == "sufficient":
        readiness_parts.append("Evidence ready")
    else:
        readiness_parts.append(literature_readiness_label(evidence_status))

    incomplete_metadata = [
        record
        for record in metadata.get("records", []) or []
        if record.get("status") == "incomplete"
    ]
    if incomplete_metadata:
        metadata_gaps = []
        for record in incomplete_metadata:
            missing_fields = [
                str(name).replace("_", " ")
                for name, available in (record.get("required_fields") or {}).items()
                if not available
            ]
            issues = list(record.get("issues") or []) or missing_fields
            detail = str(record.get("paper_id") or "unknown paper")
            if issues:
                detail += " (" + ", ".join(str(issue) for issue in issues) + ")"
            metadata_gaps.append(detail)
        readiness_parts.append(
            "Citation details incomplete for: " + "; ".join(metadata_gaps)
        )
    elif metadata.get("status") == "ready":
        readiness_parts.append("Citation details ready")

    rows = [
        ("Topic", str(selection.get("scope") or "")),
        ("System-determined cited papers", paper_range(supported_ids)),
        ("Direct evidence papers", paper_range(direct_ids)),
        ("Contextual evidence papers", paper_range(contextual_ids)),
        ("Relevant but insufficient", paper_range(insufficient_ids)),
        ("Unrelated papers", paper_range(unrelated_ids)),
        ("Evidence", f"{relevant_evidence_count} relevant highlight(s)"),
        ("Readiness", ". ".join(readiness_parts) + "."),
        ("Format", output_summary),
    ]
    requested_themes = [
        " ".join(str(item.get("name") or "").split())
        for item in selection.get("requested_synthesis_themes", []) or []
        if isinstance(item, dict) and str(item.get("name") or "").strip()
    ]
    if requested_themes:
        rows.insert(
            3,
            ("Required themes", "; ".join(requested_themes)),
        )
    proposed_gaps = [
        " ".join(str(item.get("statement") or item.get("facet") or "").split())
        for item in selection.get("research_gap_targets", []) or []
        if isinstance(item, dict)
        and str(item.get("statement") or item.get("facet") or "").strip()
    ]
    if proposed_gaps:
        rows.insert(
            4 if requested_themes else 3,
            ("Proposed gap", "; ".join(proposed_gaps)),
        )
    if excluded_ids:
        rows.insert(2, ("Excluded", paper_range(excluded_ids)))
    render_compact_panel("Related Work Plan", rows, border_style="cyan")
    review_ids = [*contextual_ids, *insufficient_ids, *unrelated_ids]
    if review_ids:
        excluded_by_id = {
            str(item.get("paper_id") or ""): item
            for item in selection.get("excluded", []) or []
            if isinstance(item, dict) and item.get("paper_id")
        }
        reasoning_by_paper: dict[str, list[dict[str, Any]]] = {}
        for item in (selection.get("selection_reasoning") or {}).values():
            if not isinstance(item, dict):
                continue
            paper_id = str(item.get("paper_id") or "")
            if paper_id:
                reasoning_by_paper.setdefault(paper_id, []).append(item)
        evidence_review_by_id = {
            str(item.get("paper_id") or ""): item
            for item in selection.get("paper_evidence_review", []) or []
            if isinstance(item, dict) and item.get("paper_id")
        }
        coverage_rows = []
        for paper_id in review_ids:
            review_item = evidence_review_by_id.get(paper_id) or {}
            relation = str(
                review_item.get("relation")
                or (
                    "contextual" if paper_id in contextual_ids else
                    "relevant_but_insufficient_evidence"
                    if paper_id in insufficient_ids else
                    "unrelated"
                )
            )
            candidates = reasoning_by_paper.get(paper_id, [])
            best = max(
                candidates,
                key=lambda item: (
                    bool(item.get("selected")),
                    bool(item.get("has_page_evidence")),
                    int(item.get("task_relevant_annotation_count") or 0),
                    float(item.get("score") or 0),
                ),
                default={},
            )
            reason = str(
                review_item.get("reason")
                or best.get("reason")
                or (excluded_by_id.get(paper_id) or {}).get("reason")
                or "No task-relevant annotation evidence matched the current request."
            )
            relation_label = {
                "relevant_but_insufficient_evidence": "relevant; limited evidence",
            }.get(relation, relation)
            coverage_rows.append(
                [
                    paper_id,
                    relation_label,
                    concise_paper_reason(reason, relation),
                ]
            )
        print(
            "Contextual papers are used only for qualified background, comparison, "
            "limitations, or gap framing. Unrelated papers will not be used in the "
            "final synthesis."
        )
        print_compact_table(
            "Paper Evidence Review",
            ["Paper", "Relation", "Evidence-based reason"],
            coverage_rows,
            "33;1",
            wrap_last_column=True,
        )


def review_uncertain_evidence(
    review: dict[str, Any],
    uncertain: list[dict[str, Any]],
) -> bool:
    changed = False
    annotation_context: dict[str, dict[str, Any]] = {}
    for paper in current_review_papers(review):
        for annotation in paper.get("annotations", []) or []:
            if not isinstance(annotation, dict):
                continue
            annotation_context[annotation_evidence_id(annotation)] = {
                "paper_id": str(paper.get("id") or ""),
                "paper_title": str(paper.get("title") or ""),
                "page": annotation.get("page"),
                "quote": str(
                    annotation.get("quoted_text")
                    or annotation.get("text")
                    or ""
                ),
                "comment": str(
                    annotation.get("user_comment")
                    or annotation.get("comment")
                    or ""
                ),
            }
    total = len(uncertain)
    for index, item in enumerate(uncertain):
        annotation_id = str(item.get("annotation_id") or "")
        facet = str(item.get("facet") or "")
        context = annotation_context.get(annotation_id, {})
        recommendation = str(item.get("relation") or "unrelated")
        confidence = item.get("confidence")
        remaining = total - index - 1
        rows = [
            (
                "Paper",
                f"{context.get('paper_id') or 'unknown'} · "
                f"{context.get('paper_title') or 'Unknown paper'}",
            ),
            ("Page", str(context.get("page") or "unknown")),
            (
                "Highlight",
                compact_text(str(context.get("quote") or "Unavailable"), 320),
            ),
            ("Task facet", facet),
            (
                "Recommendation",
                f"Mark as {recommendation} (system conf. -> {confidence})",
            ),
        ]
        if context.get("comment"):
            rows.insert(
                3,
                ("Your comment", compact_text(str(context["comment"]), 220)),
            )
        if item.get("rationale"):
            rows.append(("Why", str(item.get("rationale"))))
        render_compact_panel(
            f"Uncertain Evidence {index + 1}/{total}",
            rows,
            border_style="yellow",
        )
        choices = [
            (
                f"Continue to next evidence check · {remaining} remaining"
                if remaining
                else "Finish evidence review",
                "continue",
            )
        ]
        choices.extend(
            (f"Mark as {relation}", relation)
            for relation in ("direct", "contextual", "unrelated")
            if relation != recommendation
        )
        choices.append(("Stop evidence review", "stop"))
        choice = choose_action(
            "Evidence relation",
            choices,
            default="continue",
        )
        if choice == "stop" or not choice:
            break
        if choice != "continue":
            set_user_override(
                review,
                annotation_id=annotation_id,
                facet=facet,
                relation=choice,
            )
            changed = True
    if changed:
        write_review_state(review)
    return changed


def edit_synthesis_paper_range(
    review: dict[str, Any],
    selection: dict[str, Any],
) -> str | None:
    known_ids = {
        str(paper.get("id") or "").upper()
        for paper in current_review_papers(review)
    }

    def entered_ids(message: str, default_ids: list[str]) -> list[str]:
        entered = prompt_text(
            message,
            default=", ".join(default_ids),
        )
        return list(
            dict.fromkeys(
                paper_id.upper()
                for paper_id in re.findall(r"(?i)\bP\d+\b", entered)
                if paper_id.upper() in known_ids
            )
        )

    included = entered_ids(
        "Paper IDs to include",
        list(selection.get("selected_paper_ids", []) or []),
    )
    if not included:
        print("No valid include range was provided.")
        return None
    excluded = entered_ids(
        "Paper IDs to exclude (leave blank for none)",
        list(selection.get("excluded_paper_ids", []) or []),
    )
    request = f"write related work about {selection.get('scope')}"
    request += ", include papers " + ", ".join(included)
    if excluded:
        request += ", exclude papers " + ", ".join(excluded)
    for constraint in selection.get("negative_constraints", []) or []:
        request += ", exclude " + str(constraint)
    return request


def confirm_synthesis_plan(
    review: dict[str, Any],
    selection: dict[str, Any],
    metadata: dict[str, Any],
    adjudication: dict[str, Any],
) -> tuple[str, str | None]:
    render_synthesis_plan(selection, metadata, adjudication)
    if not interactive_available():
        return "generate", None
    metadata_blocked = metadata.get("status") == "blocked"
    choices = []
    if metadata_blocked:
        choices.append(
            (
                "Continue with this plan "
                "(reference list may have missing citation fields)",
                "generate",
            )
        )
        choices.append(("Retry citation details", "retry_metadata"))
        choices.append(("Fix citation details in Zotero", "edit_metadata"))
    else:
        choices.append(("Continue with this plan", "generate"))
    choices.append(("Edit paper range", "edit"))
    if adjudication.get("uncertain"):
        choices.append(("Review uncertain evidence", "review_evidence"))
    if (selection.get("evidence_sufficiency") or {}).get("status") != "sufficient":
        choices.append(("Collect stronger evidence", "collect"))
    choices.append(("Cancel", "cancel"))
    choice = choose_action(
        "Continue with this synthesis plan?",
        choices,
        default="generate",
    )
    if choice == "edit":
        return "edit", edit_synthesis_paper_range(review, selection)
    if choice == "review_evidence":
        review_uncertain_evidence(
            review,
            list(adjudication.get("uncertain", []) or []),
        )
        return "review_evidence", None
    return str(choice or "cancel"), None


def synthesis_gap_route_decision(
    review: dict[str, Any],
    selection: dict[str, Any],
) -> dict[str, Any]:
    task_frame = dict(
        selection.get("task_frame")
        or build_task_frame(
            str(selection.get("request") or ""),
            domain_hint="literature_review",
        )
    )
    task_frame["explicit_apps"] = []
    routing_review = dict(review)
    routing_review["papers"] = current_review_papers(review)
    decision = route_external_app_need(
        task_frame,
        literature_review=routing_review,
        sufficiency=selection.get("evidence_sufficiency") or {},
    )
    unresolved_facets = set(selection.get("unresolved_scope_facets", []) or [])
    priors = selection.get("paper_relevance_priors") or {}

    def matches_unresolved_facets(paper_id: str) -> bool:
        if not unresolved_facets:
            return True
        matched = set((priors.get(paper_id) or {}).get("matched_facets", []) or [])
        return bool(unresolved_facets & matched)

    reading_candidates = list(
        dict.fromkeys(
            [
                paper_id
                for paper_id in selection.get("contextual_paper_ids", []) or []
                if matches_unresolved_facets(paper_id)
            ]
            + list(selection.get("candidate_reading_paper_ids", []) or [])
            + [
                paper_id
                for paper_id in selection.get("included_paper_ids", []) or []
                if paper_id not in selection.get("direct_paper_ids", [])
                and paper_id not in selection.get("excluded_paper_ids", [])
            ]
        )
    )
    if unresolved_facets and not reading_candidates:
        decision.update(
            {
                "route": "literature_search",
                "need": "required",
                "confidence": 0.92,
                "reason": (
                    "No current paper has a paper-level relevance prior for the "
                    "unresolved task facets: "
                    + ", ".join(sorted(unresolved_facets))
                    + "."
                ),
                "missing_evidence": ["paper_candidates", "search_provenance"],
                "expected_readback": [
                    "paper_candidates",
                    "search_provenance",
                    "coverage_candidates",
                ],
                "explicit": False,
                "action": "confirm",
            }
        )
    elif reading_candidates:
        decision.update(
            {
                "route": "zotero_or_pdf",
                "need": "required",
                "confidence": 0.9,
                "reason": (
                    "Task-relevant papers are available, but direct page-level "
                    "evidence is missing for: "
                    + ", ".join(reading_candidates[:6])
                    + "."
                ),
                "missing_evidence": ["page_annotations", "paper_judgments"],
                "expected_readback": [
                    "page_annotations",
                    "reading_status",
                    "paper_judgments",
                ],
                "explicit": False,
                "action": "confirm",
            }
        )
    elif not selection.get("direct_paper_ids"):
        decision.update(
            {
                "route": "literature_search",
                "need": "required",
                "confidence": 0.9,
                "reason": (
                    "No current paper provides direct evidence for the unresolved "
                    "task facets."
                ),
                "missing_evidence": ["paper_candidates", "search_provenance"],
                "expected_readback": [
                    "paper_candidates",
                    "search_provenance",
                    "coverage_candidates",
                ],
                "explicit": False,
                "action": "confirm",
            }
        )
    decision["grounding_selection_id"] = selection.get("id")
    return decision


def write_literature_synthesis_selection(
    state: dict[str, Any],
    review: dict[str, Any],
    selection: dict[str, Any],
    output: Path | None,
    *,
    writer_provider: str = "auto",
    writer_model: str | None = None,
    submission_profile: dict[str, Any] | None = None,
) -> Path:
    academic_result = None
    submission_profile = submission_profile or synthesis_submission_profile("")
    paper_map = {
        str(paper.get("id") or ""): paper
        for paper in current_review_papers(review)
        if isinstance(paper, dict)
    }
    prose_paper_ids = {
        paper_id
        for paper_id in selection.get("selected_paper_ids", []) or []
        if (paper := paper_map.get(str(paper_id)))
        and str(paper.get("status") or "") == "cite"
        and paper_has_annotations(paper)
    }
    output_evidence = [
        observation
        for observation in selection.get("selected_evidence", []) or []
        if isinstance(observation, dict)
        and str(observation.get("paper_id") or "") in prose_paper_ids
    ]
    output_selection = {
        **selection,
        "selected_paper_ids": [
            paper_id
            for paper_id in selection.get("selected_paper_ids", []) or []
            if str(paper_id) in prose_paper_ids
        ],
        "selected_evidence": output_evidence,
        "selected_observation_ids": [
            str(observation.get("observation_id") or "")
            for observation in output_evidence
            if observation.get("observation_id")
        ],
        "selected_annotation_ids": list(
            dict.fromkeys(
                str(ref.get("annotation_id") or "")
                for observation in output_evidence
                for ref in observation.get("evidence_refs", []) or []
                if isinstance(ref, dict) and ref.get("annotation_id")
            )
        ),
        "direct_paper_ids": [
            paper_id
            for paper_id in selection.get("direct_paper_ids", []) or []
            if str(paper_id) in prose_paper_ids
        ],
        "contextual_paper_ids": [
            paper_id
            for paper_id in selection.get("contextual_paper_ids", []) or []
            if str(paper_id) in prose_paper_ids
        ],
        "contradictory_paper_ids": [
            paper_id
            for paper_id in selection.get("contradictory_paper_ids", []) or []
            if str(paper_id) in prose_paper_ids
        ],
    }
    if output_selection.get("selected_evidence"):
        try:
            with ui_working("Planning the Related Work argument...") as status:
                def update_synthesis_progress(message: str) -> None:
                    if status is not None:
                        status.update(message)

                academic_result = write_academic_synthesis(
                    review,
                    output_selection,
                    output,
                    provider=writer_provider,
                    model=writer_model,
                    citation_style=submission_profile.get(
                        "style_request",
                        "pandoc",
                    ),
                    output_formats=list(
                        submission_profile.get("formats", ["markdown"])
                    ),
                    existing_bibliography=(
                        Path(submission_profile["existing_bibliography"])
                        if submission_profile.get("existing_bibliography")
                        else None
                    ),
                    citation_command=str(
                        submission_profile.get("citation_command") or "cite"
                    ),
                    progress=update_synthesis_progress,
                )
        except Exception as error:
            error_detail = str(error)
            if "claim plan" in error_detail.casefold():
                failure_stage = "Related Work claim planning could not be completed"
            elif "prose" in error_detail.casefold():
                failure_stage = "Related Work prose writing could not be completed"
            else:
                failure_stage = "Academic Related Work generation could not be completed"
            ui_warning(f"{failure_stage}: {error_detail}")
            print(
                "Retrying with the evidence-bounded citation-ready writer so the "
                "primary output remains a Related Work section."
            )
            try:
                academic_result = write_academic_synthesis(
                    review,
                    output_selection,
                    output,
                    provider="deterministic",
                    model=writer_model,
                    citation_style=submission_profile.get(
                        "style_request",
                        "pandoc",
                    ),
                    output_formats=list(
                        submission_profile.get("formats", ["markdown"])
                    ),
                    existing_bibliography=(
                        Path(submission_profile["existing_bibliography"])
                        if submission_profile.get("existing_bibliography")
                        else None
                    ),
                    citation_command=str(
                        submission_profile.get("citation_command") or "cite"
                    ),
                )
            except Exception as fallback_error:
                ui_warning(
                    "Citation-ready writer also failed: " + str(fallback_error)
                )
                print("A structured evidence artifact will be generated for diagnosis.")
    path = (
        Path(str(academic_result["output"]))
        if academic_result
        else write_scoped_review_artifact(review, output_selection, output)
    )
    fallback_bibliography = None
    if not academic_result:
        try:
            fallback_bibliography = write_synthesis_bibliography(
                review,
                output_selection,
                path,
                existing_bibliography=(
                    Path(submission_profile["existing_bibliography"])
                    if submission_profile.get("existing_bibliography")
                    else None
                ),
            )
        except Exception as error:
            ui_warning(f"References could not be exported: {error}")
            print(
                "The evidence artifact was preserved. Fix the reported citation "
                "or provenance issue and retry the references export."
            )
    selection["used_at"] = now()
    selection["artifact_path"] = str(path)
    if academic_result:
        selection["academic_writer"] = {
            "source": academic_result.get("writer_source"),
            "output_kind": academic_result.get("output_kind"),
            "prose_completed": bool(academic_result.get("prose_completed")),
            "model": writer_model or "",
            "claim_count": academic_result.get("claim_count", 0),
            "evidence_count": academic_result.get("evidence_count", 0),
            "audit_status": academic_result.get("audit_status"),
            "claim_plan_path": str(academic_result.get("claim_plan") or ""),
            "evidence_packet_path": str(academic_result.get("evidence_packet") or ""),
            "citation_audit_path": str(academic_result.get("citation_audit") or ""),
            "bibliography_path": str(academic_result.get("bibliography") or ""),
            "annotation_evidence_map_path": str(
                academic_result.get("annotation_evidence_map") or ""
            ),
            "citation_style": academic_result.get("citation_style") or {},
            "output_formats": academic_result.get("output_formats") or [],
            "submission_outputs": academic_result.get("submission_outputs") or {},
            "bibliography_merge_report": str(
                academic_result.get("bibliography_merge_report") or ""
            ),
            "csl_json_path": str(academic_result.get("csl_json") or ""),
            "latex_path": str(academic_result.get("latex") or ""),
            "docx_path": str(academic_result.get("docx") or ""),
            "errors": list(academic_result.get("writer_errors", []) or []),
        }
    elif fallback_bibliography:
        selection["bibliography_path"] = str(fallback_bibliography["path"])
    evidence_status = str(
        (selection.get("evidence_sufficiency") or {}).get("status") or "unknown"
    )
    evidence_limited_scaffold = evidence_status == "insufficient"
    evidence_limited_synthesis = evidence_status == "partial"
    outline_only = bool(
        academic_result
        and academic_result.get("output_kind") == "citation_ready_outline"
    )
    selection["artifact_kind"] = (
        "citation_ready_outline"
        if outline_only
        else "evidence_limited_scaffold"
        if evidence_limited_scaffold
        else "evidence_limited_synthesis"
        if evidence_limited_synthesis
        else "grounded_synthesis"
    )
    review["current_step"] = (
        "citation_ready_outline_written"
        if outline_only
        else "evidence_limited_scaffold_written"
        if evidence_limited_scaffold
        else "evidence_limited_synthesis_written"
        if evidence_limited_synthesis
        else "scoped_synthesis_written"
    )
    write_review_state(review)
    log_event(
        state,
        "literature-synthesis",
        f"Wrote task-conditioned synthesis to {path} using {selection['id']} and papers {', '.join(selection['selected_paper_ids']) or 'none'}",
    )
    status_label = literature_readiness_label(evidence_status)
    if academic_result:
        rows = [
            ("Papers used", ", ".join(output_selection["selected_paper_ids"]) or "none"),
            ("Evidence", f"{academic_result.get('evidence_count', 0)} highlight(s)"),
            ("Coverage", status_label),
            ("Related work", absolute_output_path(path)),
            ("References", absolute_output_path(academic_result.get("bibliography"))),
            (
                "Annotation map",
                absolute_output_path(academic_result.get("annotation_evidence_map")),
            ),
        ]
        theme_titles = [
            " ".join(str(item.get("title") or "").split())
            + " ["
            + str(item.get("coverage_status") or "unresolved")
            + "]"
            for item in academic_result.get("theme_plan", []) or []
            if isinstance(item, dict) and str(item.get("title") or "").strip()
        ]
        if theme_titles:
            rows.insert(2, ("Themes", "; ".join(theme_titles)))
        gap_statements = [
            " ".join(str(item.get("statement") or "").split())
            + " ["
            + str(item.get("coverage_status") or "unresolved")
            + "]"
            for item in academic_result.get("gap_plan", []) or []
            if isinstance(item, dict) and str(item.get("statement") or "").strip()
        ]
        if gap_statements:
            rows.insert(3 if theme_titles else 2, ("Potential gap", "; ".join(gap_statements)))
        requested_outputs = []
        if academic_result.get("latex"):
            requested_outputs.append(
                f"LaTeX {absolute_output_path(academic_result.get('latex'))}"
            )
        if academic_result.get("docx"):
            requested_outputs.append(
                f"DOCX {absolute_output_path(academic_result.get('docx'))}"
            )
        if requested_outputs:
            rows.append(("Other formats", " · ".join(requested_outputs)))
        rows.append(
            (
                "Output folder",
                absolute_output_path(path.parent),
            )
        )
        render_compact_panel(
            "Evidence Outline Generated" if outline_only else "Related Work Generated",
            rows,
            border_style="yellow" if outline_only else "green",
        )
        if academic_result.get("prose_completed"):
            print(
                "Revise with a natural-language prompt, or use /literature-revise <feedback>."
            )
    else:
        title = "Evidence Outline Generated" if outline_only else "Related Work Exported"
        references_path = (
            absolute_output_path(fallback_bibliography.get("path"))
            if fallback_bibliography
            else "Not generated; see the warning above"
        )
        render_compact_panel(
            title,
            [
                ("Papers used", ", ".join(output_selection["selected_paper_ids"]) or "none"),
                ("Evidence", f"{len(output_evidence)} highlight(s)"),
                ("Coverage", status_label),
                ("Related work", absolute_output_path(path)),
                ("References", references_path),
                ("Output folder", absolute_output_path(path.parent)),
            ],
            border_style="yellow" if evidence_status != "sufficient" else "green",
        )
    return path


def latest_revisable_synthesis(
    review: dict[str, Any],
) -> dict[str, Any] | None:
    active_id = str(review.get("active_grounding_selection_id") or "")
    selections = [
        selection
        for selection in review.get("grounding_selections", []) or []
        if isinstance(selection, dict)
    ]
    ordered = sorted(
        selections,
        key=lambda selection: str(selection.get("used_at") or ""),
        reverse=True,
    )
    if active_id:
        ordered.sort(
            key=lambda selection: str(selection.get("id") or "") != active_id
        )
    for selection in ordered:
        writer = selection.get("academic_writer") or {}
        artifact = Path(
            str(
                selection.get("latest_artifact_path")
                or selection.get("artifact_path")
                or ""
            )
        ).expanduser()
        if (
            writer.get("prose_completed")
            and str(artifact) not in {"", "."}
            and artifact.exists()
        ):
            return selection
    return None


def command_literature_revise(state: dict[str, Any], args: list[str]) -> None:
    review = load_literature_review_or_warn()
    if not review:
        return
    selection = latest_revisable_synthesis(review)
    if not selection:
        print(
            "No completed Related Work is available to revise. Generate one with "
            "/literature-synthesis first."
        )
        return
    feedback = " ".join(str(value) for value in args).strip()
    if not feedback:
        feedback = prompt_text(
            "What should be revised? Describe only the changes you want"
        ).strip()
    if not feedback:
        print("Literature revision cancelled; no feedback was provided.")
        return
    writer_model = str(
        (selection.get("academic_writer") or {}).get("model") or ""
    ) or None
    try:
        with ui_working("Revising the grounded Related Work..."):
            revision = write_academic_synthesis_revision(
                selection,
                feedback,
                model=writer_model,
            )
    except Exception as error:
        ui_error(f"Related Work revision could not be completed: {error}")
        print(
            "The previous artifact was not changed. Refine the feedback or retry "
            "when the LLM is available."
        )
        return
    review["current_step"] = "synthesis_revised"
    write_review_state(review)
    log_event(
        state,
        "literature-revision",
        f"Revised {revision['parent_path']} to {revision['output_path']} "
        f"using {revision['revision_id']}",
    )
    changes = revision.get("change_summary") or ["Applied the requested revision."]
    render_compact_panel(
        "Related Work Revised",
        [
            ("Version", str(revision.get("revision_number") or "")),
            ("Changes", "; ".join(changes)),
            ("Related work", absolute_output_path(revision.get("output_path"))),
            (
                "References",
                absolute_output_path(revision.get("bibliography_path"))
                if revision.get("bibliography_path")
                else "Unchanged from the parent artifact",
            ),
            ("Revision record", absolute_output_path(revision.get("record_path"))),
        ],
        border_style="green",
    )
    print(
        "Revise again with a natural-language prompt, or use /literature-revise <feedback>."
    )


def command_literature_synthesis(state: dict[str, Any], args: list[str]) -> None:
    review = load_literature_review_or_warn()
    if not review:
        return
    evidence_checkpoint = checkpoint_literature_evidence(
        state,
        review,
        "literature_synthesis",
    )
    metadata_refresh = refresh_review_citation_metadata(review)
    if metadata_refresh.get("updated"):
        paper_ids = [
            str(item.get("paper_id") or "")
            for item in metadata_refresh.get("papers", []) or []
        ]
        print(
            "Recovered citation metadata from this review session for: "
            + ", ".join(paper_ids)
        )
    output = None
    force = False
    writer_provider = "auto"
    writer_model = None
    citation_style = None
    output_formats = []
    existing_bibliography = None
    citation_command = "cite"
    included_paper_refs = []
    excluded_paper_refs = []
    request_parts = []
    index = 0
    while index < len(args):
        value = str(args[index])
        if value == "--output" and index + 1 < len(args):
            output = Path(args[index + 1]).expanduser()
            index += 2
            continue
        if value == "--force":
            force = True
            index += 1
            continue
        if value == "--writer" and index + 1 < len(args):
            writer_provider = str(args[index + 1]).lower()
            index += 2
            continue
        if value == "--writer-model" and index + 1 < len(args):
            writer_model = str(args[index + 1])
            index += 2
            continue
        if value == "--style" and index + 1 < len(args):
            citation_style = str(args[index + 1])
            index += 2
            continue
        if value in {"--format", "--formats"} and index + 1 < len(args):
            output_formats.extend(
                part.strip().lower()
                for part in str(args[index + 1]).split(",")
                if part.strip()
            )
            index += 2
            continue
        if value == "--bibliography" and index + 1 < len(args):
            existing_bibliography = Path(args[index + 1]).expanduser()
            index += 2
            continue
        if value == "--citation-command" and index + 1 < len(args):
            citation_command = str(args[index + 1]).lower()
            index += 2
            continue
        if value == "--exclude-papers" and index + 1 < len(args):
            excluded_paper_refs.extend(
                ref.upper()
                for ref in re.findall(r"(?i)\bP\d+\b", str(args[index + 1]))
            )
            index += 2
            continue
        if value == "--include-papers" and index + 1 < len(args):
            included_paper_refs.extend(
                ref.upper()
                for ref in re.findall(r"(?i)\bP\d+\b", str(args[index + 1]))
            )
            index += 2
            continue
        if not any(character.isspace() for character in value) and Path(value).suffix.lower() == ".md" and output is None:
            output = Path(value).expanduser()
        else:
            request_parts.append(value)
        index += 1
    request = " ".join(request_parts).strip()
    normalized_writer_provider = {
        "llm": "claude",
        "claude": "claude",
        "auto": "auto",
        "deterministic": "deterministic",
    }.get(writer_provider)
    if normalized_writer_provider is None:
        print("Unknown academic writer. Use auto, llm, or deterministic.")
        return
    writer_provider = normalized_writer_provider
    if not request:
        request = f"write a structured literature review about {review.get('topic', '')}"
    try:
        submission_profile = synthesis_submission_profile(
            request,
            style=citation_style,
            formats=output_formats or None,
            output=output,
            existing_bibliography=existing_bibliography,
            citation_command=citation_command,
        )
    except ValueError as error:
        print(f"Cannot prepare synthesis output: {error}")
        return
    request = strip_synthesis_submission_directives(request)
    if included_paper_refs:
        request += ", include papers " + ", ".join(dict.fromkeys(included_paper_refs))
    if excluded_paper_refs:
        request += ", exclude papers " + ", ".join(dict.fromkeys(excluded_paper_refs))
    verified_request = verify_synthesis_paper_inclusion(review, request)
    if verified_request is None:
        return
    request = verified_request
    selection = build_grounding_selection(
        review,
        request,
        task_type="related_work",
    )
    selection["submission_profile"] = submission_profile
    with ui_working("Checking annotation-to-task evidence..."):
        selection, adjudication = synthesis_evidence_adjudication(
            review,
            selection,
            provider=writer_provider,
            model=writer_model,
        )
    selection["submission_profile"] = submission_profile
    with ui_working("Verifying citation details..."):
        metadata_resolution = synthesis_metadata_resolution(review, selection)
    plan_confirmed = False
    allow_incomplete_metadata = False
    while True:
        plan_action, revised_request = confirm_synthesis_plan(
            review,
            selection,
            metadata_resolution,
            adjudication,
        )
        if plan_action == "cancel":
            print("Literature synthesis cancelled.")
            return
        if plan_action == "collect":
            decision = synthesis_gap_route_decision(review, selection)
            handle_semantic_external_app_route(state, request, decision)
            return
        if plan_action == "retry_metadata":
            with ui_working("Retrying citation details..."):
                metadata_resolution = synthesis_metadata_resolution(review, selection)
            continue
        if plan_action == "edit_metadata":
            print(
                "Complete the authors, venue, year, DOI, or arXiv ID in Zotero. "
                "Close Zotero when the citation details are ready, then run synthesis again."
            )
            command_literature_observe_zotero_live(state, [])
            return
        if plan_action == "edit":
            if not revised_request:
                return
            request = revised_request
            selection = build_grounding_selection(
                review,
                request,
                task_type="related_work",
            )
            selection["submission_profile"] = submission_profile
            with ui_working("Checking the revised evidence range..."):
                selection, adjudication = synthesis_evidence_adjudication(
                    review,
                    selection,
                    provider=writer_provider,
                    model=writer_model,
                )
            selection["submission_profile"] = submission_profile
            with ui_working("Verifying citation details..."):
                metadata_resolution = synthesis_metadata_resolution(review, selection)
            continue
        if plan_action == "review_evidence":
            selection = build_grounding_selection(
                review,
                request,
                task_type="related_work",
            )
            selection["submission_profile"] = submission_profile
            with ui_working("Checking the revised evidence range..."):
                selection, adjudication = synthesis_evidence_adjudication(
                    review,
                    selection,
                    provider=writer_provider,
                    model=writer_model,
                )
            selection["submission_profile"] = submission_profile
            with ui_working("Verifying citation details..."):
                metadata_resolution = synthesis_metadata_resolution(review, selection)
            continue
        if plan_action in {"generate", "generate_incomplete_metadata"} and (
            metadata_resolution.get("status") == "blocked"
        ):
            allow_incomplete_metadata = True
            ui_warning(
                "Continuing with incomplete citation metadata. The related-work "
                "section will still use the grounded evidence; the reference list "
                "may contain missing fields."
            )
        plan_confirmed = interactive_available()
        break
    confirmed_citation_range_ids = [
        str(value)
        for value in (
            selection.get("citation_range_paper_ids")
            or selection.get("included_paper_ids")
            or []
        )
    ]
    supported_paper_ids = synthesis_supported_paper_ids(selection)
    unrelated_paper_ids = [
        paper_id
        for paper_id in confirmed_citation_range_ids
        if paper_id not in set(supported_paper_ids)
    ]
    evidence_review = list(selection.get("paper_evidence_review") or [])
    adjudicated_selection = selection
    if not _corpus_category_prompt(review, supported_paper_ids):
        return
    if str(review.get("workflow_origin") or "") == "corpus_first":
        request = (
            "write related work about "
            + str(selection.get("scope") or review.get("topic", ""))
        )
        if supported_paper_ids:
            request += ", include papers " + ", ".join(supported_paper_ids)
        if unrelated_paper_ids:
            request += ", exclude papers " + ", ".join(unrelated_paper_ids)
        for constraint in selection.get("negative_constraints", []) or []:
            request += ", exclude " + str(constraint)
    selection = create_grounding_selection(
        review,
        request,
        task_type="related_work",
    )
    for key in (
        "selected_paper_ids",
        "selected_evidence",
        "selected_observation_ids",
        "selected_annotation_ids",
        "direct_paper_ids",
        "contextual_paper_ids",
        "contradictory_paper_ids",
        "relevant_but_insufficient_paper_ids",
        "candidate_reading_paper_ids",
        "unresolved_scope_facets",
        "evidence_sufficiency",
        "gap_adjudications",
        "comparative_opportunities",
        "contradiction_groups",
        "claim_coverage_matrix",
    ):
        if key in adjudicated_selection:
            selection[key] = adjudicated_selection[key]
    selection["confirmed_citation_range_paper_ids"] = confirmed_citation_range_ids
    selection["system_determined_paper_ids"] = supported_paper_ids
    selection["confirmed_unrelated_paper_ids"] = unrelated_paper_ids
    selection["paper_evidence_review"] = evidence_review
    selection["evidence_checkpoint_id"] = evidence_checkpoint["id"]
    selection["evidence_checkpoint_path"] = evidence_checkpoint["path"]
    selection["submission_profile"] = submission_profile
    selection["citation_metadata"] = metadata_resolution
    selection["allow_incomplete_citation_metadata"] = allow_incomplete_metadata
    selection["evidence_adjudication"] = {
        key: value
        for key, value in adjudication.items()
        if key != "decisions"
    }
    write_review_state(review)
    sufficiency = selection.get("evidence_sufficiency") or {}
    if (
        sufficiency.get("status") == "insufficient"
        and not force
        and not plan_confirmed
    ):
        print(
            "Related work is not ready: "
            + str(sufficiency.get("recommended_action") or "collect more evidence")
        )
        print("You can collect the missing evidence or generate a limited outline.")
        gap_decision = synthesis_gap_route_decision(review, selection)
        scaffold_written = False

        def write_current_evidence_scaffold() -> None:
            nonlocal scaffold_written
            print("Continuing in the CLI with the currently available evidence.")
            print(
                "The output will preserve unresolved facets and will not present "
                "unsupported papers as direct evidence."
            )
            write_literature_synthesis_selection(
                state,
                review,
                selection,
                output,
                writer_provider=writer_provider,
                writer_model=writer_model,
                submission_profile=submission_profile,
            )
            scaffold_written = True

        handle_semantic_external_app_route(
            state,
            request,
            gap_decision,
            on_keep_internal=write_current_evidence_scaffold,
        )
        if not scaffold_written:
            log_event(
                state,
                "literature-synthesis-blocked",
                f"Grounding {selection['id']} was insufficient for: {request}",
            )
        return
    if (
        sufficiency.get("status") == "insufficient"
        and (force or plan_confirmed)
    ):
        print(
            "Evidence coverage is partial; the Related Work will preserve these "
            "limits while using the available grounded evidence."
        )
    write_literature_synthesis_selection(
        state,
        review,
        selection,
        output,
        writer_provider=writer_provider,
        writer_model=writer_model,
        submission_profile=submission_profile,
    )


def command_literature_adapt_search(state: dict[str, Any], args: list[str]) -> None:
    review = load_literature_review_or_warn()
    if not review:
        return
    recommendations = update_adaptive_search_queries(review)
    print("Adaptive search update")
    for reason in recommendations.get("reasons", [])[:5]:
        print(f"- Reason: {reason}")
    if recommendations.get("strategies"):
        print("- Query strategies: " + ", ".join(recommendations.get("strategies", [])))
    print("Suggested queries added/available:")
    reasoning_by_query = {
        str(item.get("query") or ""): item
        for item in recommendations.get("query_reasoning", []) or []
    }
    for query in recommendations.get("queries", [])[:6]:
        reasoning = reasoning_by_query.get(str(query), {})
        detail = (
            f" [{reasoning.get('strategy')}; score={reasoning.get('score')}]"
            if reasoning
            else ""
        )
        print(f"- {query}{detail}")
    log_event(state, "literature-adapt-search", f"Updated adaptive search queries: {len(recommendations.get('queries', []))}")


def command_literature_artifact(state: dict[str, Any], args: list[str]) -> None:
    command_literature_synthesis(state, args)


def quoted_phrases(text: str) -> list[str]:
    phrases = []
    for match in re.finditer(r'"([^"]+)"|“([^”]+)”|\'([^\']+)\'', text):
        for group in match.groups():
            if group and group.strip():
                phrases.append(group.strip())
    return phrases


def followup_requested_scope(prompt: str, review: dict[str, Any]) -> str:
    phrases = quoted_phrases(prompt)
    if phrases:
        return phrases[0]
    lower = prompt.lower()
    generic_followup_phrases = {
        "based on my searching and annotations",
        "based on my search and annotations",
        "based on my searching",
        "based on my annotations",
        "based on the annotations",
        "based on highlighted sentences",
        "based on my highlighted sentences",
        "based on my highlights",
        "based on the highlights",
    }
    for marker in ["narrow down", "scope to", "focus on", "about", "toward"]:
        if marker in lower:
            index = lower.find(marker) + len(marker)
            candidate = prompt[index:].strip(" :.-")
            candidate = re.split(
                r"(?i)\b(?:exclude|avoid|without|do not include|don't include)\b|[,;，；]",
                candidate,
                maxsplit=1,
            )[0]
            candidate = strip_grounding_source_phrases(candidate)
            normalized_candidate = " ".join(candidate.lower().split())
            if candidate and normalized_candidate not in generic_followup_phrases:
                return compact_text(candidate, 90)
    return str(review.get("topic") or "")


def annotation_theme_terms(theme: str) -> list[str]:
    mapping = {
        "CLI/chat interface": ["conversational interface", "command interface", "agent interface"],
        "human-AI collaboration": ["human-agent collaboration", "mixed-initiative collaboration", "human-AI systems"],
        "existing GUI/app handoff": ["external tools", "shared workspace", "app handoff"],
        "workflow provenance": ["interaction history", "workflow provenance", "shared task state"],
        "evaluation/method": ["user study", "workflow evaluation", "benchmark"],
        "software engineering": ["AI-assisted programming", "coding agents", "developer tools"],
        "motivation/problem": ["coordination breakdown", "sensemaking", "task grounding"],
    }
    return mapping.get(theme, [])


def build_literature_followup_plan(
    review: dict[str, Any],
    prompt: str,
    request_analysis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    grounding_selection = create_grounding_selection(
        review,
        prompt,
        task_type="followup_search",
    )
    request_analysis = request_analysis or {}
    verified_facets = [
        " ".join(str(value or "").split()).strip(" ,.;:")
        for value in request_analysis.get("scope_facets", []) or []
        if str(value or "").strip()
    ]
    scope = (
        " and ".join(verified_facets)
        if verified_facets
        else str(grounding_selection.get("scope") or followup_requested_scope(prompt, review))
    )
    selected_paper_ids = set(grounding_selection.get("selected_paper_ids", []))
    selected_annotation_ids = set(grounding_selection.get("selected_annotation_ids", []))
    evidence_papers = []
    theme_counts: dict[str, int] = {}
    highlighted_sentences = []
    avoid_terms = list(grounding_selection.get("negative_constraints", []) or [])
    for paper in review.get("papers", []) or []:
        if paper.get("status") == "reject":
            title = str(paper.get("title") or "").lower()
            programming_avoid_exists = any(
                any(marker in term.lower() for marker in ("programming", "coding", "developer", "software"))
                for term in avoid_terms
            )
            if (
                any(term in title for term in ["programming", "coding", "developer", "software"])
                and not programming_avoid_exists
            ):
                avoid_terms.append("programming-only/coding-agent papers")
        if str(paper.get("id") or "") not in selected_paper_ids:
            continue
        annotations = [
            annotation
            for annotation in paper.get("annotations", []) or []
            if isinstance(annotation, dict)
            and (
                not selected_annotation_ids
                or annotation_evidence_id(annotation) in selected_annotation_ids
            )
        ]
        if not annotations and paper.get("status") not in {"cite", "maybe", "reject"}:
            continue
        paper_themes = paper_annotation_theme_counts({**paper, "annotations": annotations})
        for theme, count in paper_themes.items():
            theme_counts[theme] = theme_counts.get(theme, 0) + count
        snippets = []
        for annotation in annotations:
            text = annotation_text(annotation)
            if text and len(highlighted_sentences) < 8:
                highlighted_sentences.append({"paper_id": paper.get("id"), "text": compact_text(text, 220)})
            if text and len(snippets) < 2:
                snippets.append(compact_text(text, 140))
        if snippets or paper.get("status") in {"cite", "maybe"}:
            evidence_papers.append(
                {
                    "id": paper.get("id"),
                    "title": paper.get("title"),
                    "status": paper.get("status", "unread"),
                    "themes": list(paper_themes)[:3] or paper_theme_tags(paper)[:3],
                    "snippets": snippets,
                }
            )
    top_themes = [theme for theme, _count in sorted(theme_counts.items(), key=lambda item: item[1], reverse=True)[:5]]
    if not avoid_terms and any("software engineering" in item for item in top_themes):
        avoid_terms.append("generic software-engineering papers unless they discuss collaboration systems")
    technique_terms = []
    for theme in top_themes:
        for term in annotation_theme_terms(theme):
            if term not in technique_terms:
                technique_terms.append(term)
    if not technique_terms:
        technique_terms = ["shared task state", "mixed-initiative coordination", "interaction history"]
    if any("programming-only" in term or "software-engineering" in term for term in avoid_terms):
        narrow_programming_terms = {"AI-assisted programming", "coding agents", "developer tools"}
        technique_terms = [term for term in technique_terms if term not in narrow_programming_terms]
        broader_terms = [
            "human-agent collaboration",
            "mixed-initiative collaboration",
            "shared workspace",
            "interaction history",
            "workflow provenance",
            "trust-aware assistance",
        ]
        for term in broader_terms:
            if term not in technique_terms:
                technique_terms.append(term)
    base_scope = scope or str(review.get("topic") or "")
    query_task_frame = build_task_frame(
        prompt,
        domain_hint="literature_review",
    )
    query_task_frame.update(
        {
            "intent": "discover",
            "stage": "search",
            "desired_output": "paper candidates",
            "required_operations": ["discover_sources", "coverage_search"],
            "required_evidence": ["paper_candidates", "search_provenance"],
        }
    )
    if verified_facets:
        query_task_frame["scope_facets"] = list(dict.fromkeys(verified_facets))[:8]
        query_task_frame["positive_constraints"] = list(dict.fromkeys(verified_facets))[:8]
    query_task_frame["negative_constraints"] = list(dict.fromkeys(avoid_terms))
    positive_texts = [
        str(item.get("text") or "")
        for item in highlighted_sentences
        if item.get("text")
    ]
    positive_texts.extend(
        " ".join(
            [
                str(item.get("title") or ""),
                " ".join(item.get("themes", []) or []),
                " ".join(item.get("snippets", []) or []),
            ]
        )
        for item in evidence_papers
    )
    negative_texts = [
        " ".join(
            [
                str(paper.get("title") or ""),
                str(paper.get("abstract") or ""),
                " ".join(str(tag) for tag in paper.get("tags", []) or []),
            ]
        )
        for paper in review.get("papers", []) or []
        if paper.get("status") == "reject"
    ]
    unresolved_facets = list(
        grounding_selection.get("unresolved_scope_facets", []) or []
    )
    portfolio = rank_query_portfolio(
        query_task_frame,
        positive_texts=positive_texts,
        negative_texts=negative_texts,
        unresolved_facets=unresolved_facets,
        previous_queries=list(review.get("search_queries", []) or []),
        max_queries=6,
    )
    query_summary = query_portfolio_summary(portfolio)
    queries = list(query_summary["queries"])
    fallback_frame = dict(query_task_frame)
    fallback_frame["scope_facets"] = [base_scope]
    fallback_portfolio = rank_query_portfolio(
        fallback_frame,
        positive_texts=positive_texts,
        negative_texts=[],
        previous_queries=list(review.get("search_queries", []) or []) + queries,
        max_queries=5,
    )
    fallback_queries = [
        str(item.get("query") or "")
        for item in fallback_portfolio
        if item.get("query")
    ]
    existing_queries = set(str(query) for query in review.get("search_queries", []) or [])
    prompt_priority_queries = {
        str(item.get("query") or "")
        for item in portfolio
        if int(item.get("prompt_priority") or 0) > 0
    }
    queries = list(
        dict.fromkeys(
            query
            for query in queries
            if query in prompt_priority_queries or query not in existing_queries
        )
    )
    relaxed_from_primary = [
        str(item.get("query") or "")
        for item in portfolio
        if item.get("strategy") in {"prompt_broadening", "broad_recall", "domain_bridge", "survey"}
        and item.get("query")
    ]
    fallback_queries = relaxed_from_primary + fallback_queries
    fallback_queries = list(
        dict.fromkeys(query for query in fallback_queries if query not in queries)
    )
    return {
        "scope": base_scope,
        "evidence_papers": evidence_papers[:8],
        "highlighted_sentences": highlighted_sentences[:8],
        "top_themes": top_themes,
        "technique_terms": technique_terms[:8],
        "avoid_terms": sorted(set(avoid_terms)),
        "included_paper_ids": grounding_selection.get("included_paper_ids", []),
        "excluded_paper_ids": grounding_selection.get("excluded_paper_ids", []),
        "queries": queries[:6],
        "fallback_queries": fallback_queries[:5],
        "query_task_frame": query_task_frame,
        "query_reasoning": portfolio,
        "query_strategies": query_summary["strategies"],
        "grounding_sources": grounding_selection.get("grounding_sources", []),
        "grounding_selection": grounding_selection,
    }


def estimate_query_result_count(query: str, review: dict[str, Any], timeout: float = 5.0) -> dict[str, Any]:
    year_range = review.get("year_range") or {}
    params = {"query": query, "limit": "1", "fields": "title"}
    if year_range.get("start"):
        params["year"] = f"{year_range.get('start')}-{year_range.get('end') or ''}".rstrip("-")
    url = "https://api.semanticscholar.org/graph/v1/paper/search?" + urlencode(params)
    payload, status = semantic_scholar_request_json(url, timeout=timeout)
    if status != "ok":
        return {"query": query, "count": None, "source": "Semantic Scholar", "ok": False, "error": status}
    total = payload.get("total")
    if isinstance(total, int):
        return {"query": query, "count": total, "source": "Semantic Scholar", "ok": True}
    data = payload.get("data") or []
    return {"query": query, "count": len(data), "source": "Semantic Scholar", "ok": True}


def estimate_query_result_count_crossref(query: str, review: dict[str, Any], timeout: float = 5.0) -> dict[str, Any]:
    year_range = review.get("year_range") or {}
    params = {
        "query.bibliographic": query,
        "rows": "0",
    }
    filters = []
    if year_range.get("start"):
        filters.append(f"from-pub-date:{year_range.get('start')}")
    if year_range.get("end"):
        filters.append(f"until-pub-date:{year_range.get('end')}")
    if filters:
        params["filter"] = ",".join(filters)
    url = "https://api.crossref.org/works?" + urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": "CLI-literature-review-prototype/0.1 (mailto:research@example.com)"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as error:
        return {"query": query, "count": None, "source": "Crossref", "ok": False, "error": str(error)}
    total = ((payload.get("message") or {}).get("total-results"))
    if isinstance(total, int):
        return {"query": query, "count": total, "source": "Crossref", "ok": True}
    return {"query": query, "count": None, "source": "Crossref", "ok": False, "error": "missing total-results"}


def estimate_google_scholar_result_count(query: str, review: dict[str, Any], timeout: float = 5.0) -> dict[str, Any]:
    url = search_url(query, review.get("year_range"), "google_scholar")
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/126 Safari/537.36"
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            html = response.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        return {"query": query, "count": None, "source": "Google Scholar", "ok": False, "error": str(error)}
    lower = html.lower()
    if "our systems have detected unusual traffic" in lower or "/sorry/" in lower or "recaptcha" in lower:
        return {"query": query, "count": None, "source": "Google Scholar", "ok": False, "error": "Google Scholar verification page"}
    no_result_markers = [
        "did not match any articles",
        "did not match any results",
        "try different keywords",
        "your search",
    ]
    if (
        "did not match" in lower
        and any(marker in lower for marker in no_result_markers)
    ) or "scholar_no_results" in lower:
        return {"query": query, "count": 0, "source": "Google Scholar", "ok": True}
    result_count = len(re.findall(r'<h3[^>]*class=["\'][^"\']*\bgs_rt\b', html, flags=re.IGNORECASE))
    if not result_count:
        result_count = len(re.findall(r'class=["\'][^"\']*\bgs_r\b', html))
    if result_count:
        has_more = bool(re.search(r'aria-label=["\']Next["\']|>\s*Next\s*</a>|start=\d+', html, flags=re.IGNORECASE))
        return {
            "query": query,
            "count": min(result_count, 10) if has_more or result_count >= 10 else result_count,
            "source": "Google Scholar",
            "ok": True,
            "note": "google_scholar_first_page",
            "has_more": has_more or result_count >= 10,
        }
    return {"query": query, "count": None, "source": "Google Scholar", "ok": False, "error": "no parseable Google Scholar results"}


def estimate_query_availability(query: str, review: dict[str, Any], timeout: float = 5.0, source: str = "google_scholar") -> dict[str, Any]:
    if source in {"google", "google_scholar", "scholar"}:
        scholar = estimate_google_scholar_result_count(query, review, timeout=timeout)
        return scholar
    primary = estimate_query_result_count(query, review, timeout=timeout)
    if isinstance(primary.get("count"), int):
        primary["note"] = "API estimate"
        return primary
    fallback = estimate_query_result_count_crossref(query, review, timeout=timeout)
    if isinstance(fallback.get("count"), int):
        fallback["note"] = "API fallback estimate"
        return fallback
    return {
        "query": query,
        "count": None,
        "source": "Google Scholar/Semantic Scholar/Crossref" if source in {"google", "google_scholar", "scholar"} else "Semantic Scholar/Crossref",
        "ok": False,
        "error": f"{primary.get('error', '')}; {fallback.get('error', '')}".strip("; "),
    }


def query_availability_cache_key(query: str, review: dict[str, Any], source: str = "google_scholar") -> str:
    year_range = review.get("year_range") or {}
    return f"{source}:{year_range.get('start', '')}-{year_range.get('end', '')}:{query}"


def cached_query_result_count(query: str, review: dict[str, Any], timeout: float = 4.0, source: str = "google_scholar") -> dict[str, Any]:
    key = query_availability_cache_key(query, review, source=source)
    cache = review.setdefault("query_availability", {})
    cached = cache.get(key)
    if isinstance(cached, dict) and isinstance(cached.get("count"), int):
        return {"query": query, **cached}
    result = estimate_query_availability(query, review, timeout=timeout, source=source)
    if isinstance(result.get("count"), int):
        cache[key] = {item_key: item_value for item_key, item_value in result.items() if item_key != "query"}
        review["updated_at"] = now()
    elif key in cache:
        cache.pop(key, None)
    return result


def availability_checks_for_queries(
    queries: list[str],
    review: dict[str, Any],
    timeout: float = 4.0,
    source: str = "google_scholar",
    *,
    progress_label: str = "",
    total_timeout_seconds: float | None = None,
) -> list[dict[str, Any]]:
    checks = []
    show_progress = bool(progress_label and interactive_available() and queries)
    deadline = (
        time.monotonic() + max(0.0, total_timeout_seconds)
        if total_timeout_seconds is not None
        else None
    )
    if show_progress:
        print(f"\r{progress_label}: 0/{len(queries)}", end="", flush=True)
    for index, query in enumerate(queries, start=1):
        remaining = deadline - time.monotonic() if deadline is not None else None
        if remaining is not None and remaining <= 0:
            checks.append(
                {
                    "query": query,
                    "count": None,
                    "source": source,
                    "ok": False,
                    "error": "availability check time budget reached",
                }
            )
        else:
            effective_timeout = (
                min(timeout, max(0.25, remaining))
                if remaining is not None
                else timeout
            )
            checks.append(
                cached_query_result_count(
                    query,
                    review,
                    timeout=effective_timeout,
                    source=source,
                )
            )
        if show_progress:
            print(
                f"\r{progress_label}: {index}/{len(queries)}",
                end="",
                flush=True,
            )
    if show_progress:
        print()
    return checks


def order_queries_by_availability(
    queries: list[str],
    checks: list[dict[str, Any]],
) -> list[str]:
    checks_by_query = {
        str(check.get("query") or ""): check
        for check in checks
        if isinstance(check, dict)
    }

    def availability_bucket(query: str) -> int:
        count = checks_by_query.get(query, {}).get("count")
        if isinstance(count, int):
            if count >= 3:
                return 0
            if count == 0:
                return 3
            return 2
        return 1

    indexed = list(enumerate(queries))
    indexed.sort(key=lambda item: (availability_bucket(item[1]), item[0]))
    return [query for _index, query in indexed]


def precheck_followup_queries(
    plan: dict[str, Any],
    review: dict[str, Any],
    minimum: int = 3,
    *,
    show_progress: bool = False,
) -> dict[str, Any]:
    checks = availability_checks_for_queries(
        list(plan.get("queries", [])),
        review,
        source="google_scholar",
        progress_label="Checking follow-up queries" if show_progress else "",
        total_timeout_seconds=6.0 if show_progress else None,
    )
    passing = [check["query"] for check in checks if isinstance(check.get("count"), int) and int(check["count"]) >= minimum]
    unknown = [check["query"] for check in checks if check.get("count") is None]
    if passing:
        plan["queries"] = passing
        status = "filtered"
    elif unknown:
        plan["queries"] = unknown[:3]
        status = "check_failed"
    elif plan.get("fallback_queries"):
        fallback_checks = availability_checks_for_queries(
            list(plan.get("fallback_queries", [])),
            review,
            source="google_scholar",
            progress_label="Checking broader queries" if show_progress else "",
            total_timeout_seconds=4.0 if show_progress else None,
        )
        checks.extend(fallback_checks)
        fallback_passing = [
            check["query"]
            for check in fallback_checks
            if isinstance(check.get("count"), int) and int(check["count"]) >= minimum
        ]
        fallback_unknown = [check["query"] for check in fallback_checks if check.get("count") is None]
        if fallback_passing:
            plan["queries"] = fallback_passing[:3]
            status = "relaxed"
        elif fallback_unknown:
            plan["queries"] = fallback_unknown[:3]
            status = "check_failed"
        else:
            ranked = sorted(checks, key=lambda item: int(item.get("count") or 0), reverse=True)
            sparse = [item["query"] for item in ranked if int(item.get("count") or 0) > 0]
            plan["queries"] = sparse[:3]
            status = "low_result_fallback" if sparse else "no_viable_query"
    else:
        ranked = sorted(checks, key=lambda item: int(item.get("count") or 0), reverse=True)
        sparse = [item["query"] for item in ranked if int(item.get("count") or 0) > 0]
        plan["queries"] = sparse[:3]
        status = "low_result_fallback" if sparse else "no_viable_query"
    plan["query_checks"] = checks
    plan["query_check_status"] = status
    plan["query_check_minimum"] = minimum
    return plan


def query_count_label(query: str, checks: list[dict[str, Any]]) -> str:
    for check in checks:
        if check.get("query") == query:
            count = check.get("count")
            if isinstance(count, int):
                if check.get("source") == "Google Scholar" and check.get("note") in {"google_scholar_first_page", "visible first-page count"}:
                    if count == 0:
                        return "0 papers available · low"
                    if check.get("has_more") or count >= 10:
                        return "10+ papers available"
                    return f"{count} paper{'s' if count != 1 else ''} available"
                if count > 99:
                    return "99+ papers available"
                if count < 3:
                    return f"{count} paper{'s' if count != 1 else ''} available · low"
                return f"{count} paper{'s' if count != 1 else ''} available"
            return "check failed"
    return ""


def query_count_suffix(query: str, checks: list[dict[str, Any]]) -> str:
    label = query_count_label(query, checks)
    if not label:
        return ""
    return f" [{label}]"


def useful_literature_context_summary(summary: str) -> bool:
    text = " ".join(str(summary or "").split())
    lower = text.lower()
    if not text:
        return False
    noisy_prefixes = ("event types:", "observed ")
    if any(lower.startswith(prefix) for prefix in noisy_prefixes) and "browser event" in lower:
        return False
    useful_markers = {
        "accessible-result filter",
        "extracted ",
        "created ",
        "paper records",
        "imported ",
        "highlighted",
        "annotation",
        "tagged",
        "wrote",
        "read p",
        "zotero",
        "pdf read session",
    }
    return any(marker in lower for marker in useful_markers)


def recent_literature_context_lines(state: dict[str, Any], limit: int = 5) -> list[str]:
    lines = []
    for context in reversed(state.get("literature_review_contexts", []) or []):
        status = str(context.get("status") or "context")
        if status == "followup_planned":
            continue
        for summary in context.get("summary_lines", []) or []:
            if useful_literature_context_summary(str(summary)) and len(lines) < limit:
                lines.append(f"{status}: {compact_text(str(summary), 160)}")
        if len(lines) >= limit:
            break
    return list(reversed(lines))


def render_literature_followup_plan(plan: dict[str, Any]) -> None:
    if RICH_AVAILABLE:
        table = Table(show_header=False, box=None, pad_edge=False)
        table.add_column("Field", style="bold cyan", width=14)
        table.add_column("Value", overflow="fold")
        table.add_row("Scope", str(plan.get("scope") or ""))
        grounding_selection = plan.get("grounding_selection") or {}
        if grounding_selection:
            table.add_row(
                "Papers",
                ", ".join(grounding_selection.get("selected_paper_ids", [])) or "No matching grounding papers",
            )
        if plan.get("grounding_sources"):
            table.add_row("Grounded from", ", ".join(plan.get("grounding_sources", [])))
        if plan.get("included_paper_ids"):
            table.add_row("Include papers", ", ".join(plan.get("included_paper_ids", [])))
        if grounding_selection.get("selection_mode") == "contextual_grounding":
            table.add_row("Match", "Contextual highlights; no direct scope statement")
        table.add_row("Techniques", ", ".join(plan.get("technique_terms", [])[:6]) or "No highlight-derived terms yet")
        if plan.get("avoid_terms"):
            table.add_row("Avoid", ", ".join(plan.get("avoid_terms", [])))
        if plan.get("excluded_paper_ids"):
            table.add_row("Exclude papers", ", ".join(plan.get("excluded_paper_ids", [])))
        grounded = []
        for paper in plan.get("evidence_papers", [])[:4]:
            evidence_text = compact_text("; ".join(paper.get("snippets", []) or paper.get("themes", [])), 90)
            if evidence_text:
                grounded.append(f"{paper.get('id')} {paper.get('status')}: {evidence_text}")
        if grounded:
            table.add_row("Grounding", " / ".join(grounded))
        console.print(Panel(table, title="Read-Back Conditioned Follow-Up", border_style="cyan"))
        queries = Table(show_header=True, header_style="bold green", box=None, pad_edge=False)
        queries.add_column("#", justify="right", width=3)
        queries.add_column("Next query", overflow="fold")
        show_availability = bool(plan.get("query_checks", []))
        if show_availability:
            queries.add_column("Available", justify="right", width=24, no_wrap=True)
        for index, query in enumerate(plan.get("queries", []), start=1):
            row = [str(index), str(query)]
            if show_availability:
                row.append(query_count_label(str(query), plan.get("query_checks", [])))
            queries.add_row(*row)
        console.print(queries)
        if plan.get("query_check_status") == "low_result_fallback":
            ui_warning("No generated query reached the availability threshold; showing the best low-result options.")
        elif plan.get("query_check_status") == "relaxed":
            ui_warning("Exact combinations were sparse; queries were broadened while preserving scope and avoid constraints.")
        elif plan.get("query_check_status") == "check_failed":
            ui_warning("Query availability check failed; showing retryable fallback options.")
        elif plan.get("query_check_status") == "no_viable_query":
            ui_warning(
                "No generated query produced a detectable result. No zero-result query will be recommended."
            )
        return
    print("Read-back conditioned follow-up")
    print(f"- Scope: {plan.get('scope')}")
    grounding_selection = plan.get("grounding_selection") or {}
    if grounding_selection:
        print(f"- Selected papers: {', '.join(grounding_selection.get('selected_paper_ids', [])) or 'none'}")
    if plan.get("grounding_sources"):
        print(f"- Grounded from: {', '.join(plan.get('grounding_sources', []))}")
    if plan.get("included_paper_ids"):
        print(f"- Include papers: {', '.join(plan.get('included_paper_ids', []))}")
    if grounding_selection.get("selection_mode") == "contextual_grounding":
        print("- Match: contextual highlights; no direct scope statement")
    print(f"- Technique terms from highlights: {', '.join(plan.get('technique_terms', []))}")
    if plan.get("avoid_terms"):
        print(f"- Avoid: {', '.join(plan.get('avoid_terms', []))}")
    if plan.get("excluded_paper_ids"):
        print(f"- Exclude papers: {', '.join(plan.get('excluded_paper_ids', []))}")
    for paper in plan.get("evidence_papers", [])[:6]:
        evidence_text = compact_text("; ".join(paper.get("snippets", []) or paper.get("themes", [])), 140)
        if evidence_text:
            print(f"- Grounding {paper.get('id')} [{paper.get('status')}]: {evidence_text}")
    print("Next queries:")
    for index, query in enumerate(plan.get("queries", []), start=1):
        count_label = query_count_label(str(query), plan.get("query_checks", []))
        print(f"{index}. {query}" + (f" ({count_label})" if count_label else ""))


def command_literature_followup(
    state: dict[str, Any],
    args: list[str],
    *,
    request_analysis: dict[str, Any] | None = None,
) -> None:
    review = load_literature_review_or_warn()
    if not review:
        return
    checkpoint = checkpoint_literature_evidence(
        state,
        review,
        "literature_followup",
    )
    prompt = " ".join(args).strip()
    if not prompt:
        prompt = prompt_text("Follow-up request", default="narrow down the literature search based on my highlighted sentences")
    plan = build_literature_followup_plan(
        review,
        prompt,
        request_analysis=request_analysis,
    )
    plan["recent_cli_context"] = recent_literature_context_lines(state)
    if plan.get("queries"):
        plan = precheck_followup_queries(
            plan,
            review,
            minimum=3,
            show_progress=True,
        )
        write_review_state(review)
    render_literature_followup_plan(plan)
    context = {
        "id": len(state["literature_review_contexts"]) + 1,
        "path": str(LIT_REVIEW_STATE),
        "created_at": now(),
        "topic": review.get("topic", ""),
        "current_step": "readback_conditioned_followup",
        "status": "followup_planned",
        "event_count": len(plan.get("highlighted_sentences", [])),
        "summary_lines": [
            f"Follow-up scope: {plan.get('scope')}",
            f"Grounding selection: {(plan.get('grounding_selection') or {}).get('id', '')}",
            "Grounding sources: " + (", ".join(plan.get("grounding_sources", [])) or "review state"),
            "Avoid constraints: " + (", ".join(plan.get("avoid_terms", [])) or "none"),
            "Task-local paper exclusions: " + (", ".join(plan.get("excluded_paper_ids", [])) or "none"),
            "Selected grounding papers: "
            + (", ".join((plan.get("grounding_selection") or {}).get("selected_paper_ids", [])) or "none"),
            "Technique terms from read-back: " + (", ".join(plan.get("technique_terms", [])[:6]) or "none"),
            "Semantic query strategies: " + (", ".join(plan.get("query_strategies", [])) or "none"),
            "Recent CLI/app context used: " + (" / ".join(plan.get("recent_cli_context", [])[-3:]) or "none"),
            f"Generated {len(plan.get('queries', []))} read-back-conditioned next-search querie(s).",
        ],
        "grounding_selection": plan.get("grounding_selection", {}),
        "query_task_frame": plan.get("query_task_frame", {}),
        "query_reasoning": plan.get("query_reasoning", []),
    }
    state["literature_review_contexts"].append(context)
    added_queries = []
    if plan.get("queries"):
        existing = list(review.get("search_queries", []) or [])
        added_queries = [query for query in plan["queries"] if query not in existing]
        review.setdefault("followup_query_plans", []).append(
            {
                "created_at": now(),
                "prompt": prompt,
                "task_frame": plan.get("query_task_frame", {}),
                "query_reasoning": plan.get("query_reasoning", []),
                "selected_queries": list(plan.get("queries", [])),
                "query_check_status": plan.get("query_check_status", ""),
            }
        )
        review["followup_query_plans"] = review["followup_query_plans"][-30:]
        review.setdefault("followup_queries", []).extend(query for query in added_queries if query not in review.setdefault("followup_queries", []))
        if added_queries:
            update_review_queries(review, existing + added_queries)
            review["current_step"] = "readback_conditioned_followup"
            write_review_state(review)
            print("Saved these follow-up queries for this read-back-conditioned search step.")
    log_event(state, "literature-followup", "; ".join(context["summary_lines"]))
    if plan.get("queries") and interactive_available():
        choices = [
            (f"{query}{query_count_suffix(str(query), plan.get('query_checks', []))}", query)
            for query in plan.get("queries", [])
        ]
        choices.append(("Do not open a follow-up search yet", ""))
        selected_query = choose_action("Which follow-up query should I open?", choices, default=plan["queries"][0])
        if selected_query:
            source = choose_literature_search_source()
            if source is None:
                print("Follow-up search cancelled; no browser was opened.")
                return
            command_literature_search_exact(
                state,
                review,
                selected_query,
                source=source,
                purpose="second-round follow-up search grounded in highlighted/Zotero/PDF read-back",
            )


def likely_gephi_task(prompt: str) -> bool:
    lower = prompt.lower()
    graph_file_mentioned = any(extension in lower for extension in GEPHI_INPUT_EXTENSIONS)
    gephi_or_graph = any(
        marker in lower
        for marker in {
            "gephi",
            "network graph",
            "network visualization",
            "graph visualization",
            "generate visualization",
            "visualize network",
            "node file",
            "edge file",
            "nodes file",
            "edges file",
        }
    )
    chinese_markers = {"网络可视化", "关系网络", "节点文件", "边文件", "生成可视化", "gephi"}
    return (
        gephi_or_graph
        or resolve_gephi_case_request(prompt) is not None
        or any(marker in prompt for marker in chinese_markers)
        or (
            graph_file_mentioned
            and any(marker in lower for marker in {"visual", "network", "graph"})
        )
    )


def active_gephi_action_prompt(prompt: str) -> bool:
    """Recognize Gephi actions locally before cross-workflow semantic routing."""
    if is_gephi_selection_inspection_request(prompt):
        return True
    if is_gephi_guidance_request(prompt):
        return False
    if is_selected_cpc_ranking_request(prompt) or is_highest_degree_node_request(prompt):
        return True
    if (
        is_gephi_layout_edit_request(prompt)
        or is_gephi_appearance_edit_request(prompt)
        or is_gephi_visualization_seed_request(prompt)
    ):
        return True
    plan = build_gephi_action_plan(prompt, {}, use_llm=False)
    operation_ids = set(plan.get("operation_ids") or [])
    direct_actions = {
        "run_modularity",
        "run_pagerank",
        "run_clustering",
        "run_graph_distance",
        "apply_node_partition_color",
        "apply_appearance",
        "apply_node_size",
        "apply_visualization",
        "run_layout",
        "select_highest_degree_node",
        "apply_new_filter",
        "export_graph",
        "compare_datasets",
    }
    if operation_ids & direct_actions:
        return True
    normalized = " ".join(str(prompt or "").casefold().split())
    gephi_subject = bool(
        re.search(
            r"\b(?:gephi|graph|network|node|nodes|vertex|vertices|edge|edges|"
            r"cluster|community|selection|subgraph|neighborhood)\b",
            normalized,
        )
    )
    return bool(
        gephi_subject
        and operation_ids & {"summarize_graph", "summarize_selection"}
    )


def likely_gephi_followup_task(prompt: str, state: dict[str, Any]) -> bool:
    active_session = read_active_gephi_session()
    if (
        not active_session
        and not state.get("gephi_contexts")
        and not GEPHI_SESSION.exists()
    ):
        return False
    lower = prompt.lower()
    analysis_markers = {
        "explain",
        "analyze",
        "analyse",
        "interpret",
        "summarize",
        "describe",
        "focused",
        "selected",
        "selection",
        "community",
        "cluster",
        "filter",
        "subgraph",
        "same layout",
        "same settings",
        "same method",
        "same approach",
        "same way",
        "compare",
        "comparison",
        "contrast",
        "more info",
        "more detail",
        "tell me about",
        "what is",
        "what does",
        "why is",
        "how is",
        "clicked",
        "neighborhood",
        "neighbourhood",
        "connector",
        "connection",
    }
    chinese_markers = {
        "解释",
        "分析",
        "总结",
        "选中",
        "选择",
        "社区",
        "群组",
        "筛选",
        "子图",
        "刚才",
        "相同布局",
        "同样布局",
        "相同设置",
        "同样方法",
        "像之前一样",
        "比较",
        "对比",
        "更多信息",
        "详细信息",
        "告诉我",
        "是什么",
        "为什么",
        "点击",
        "邻居",
        "连接",
        "区域",
        "框选",
    }
    gephi_context = any(
        marker in lower
        for marker in {
            "gephi",
            "graph",
            "network",
            "node",
            "edge",
            "cluster",
            "area",
            "neighborhood",
            "neighbourhood",
        }
    )
    interaction_context = any(
        marker in lower
        for marker in {
            "focused",
            "selected",
            "selection",
            "clicked",
            "community",
            "filter",
            "subgraph",
            "that node",
            "this node",
            "that cluster",
            "this cluster",
        }
    )
    chinese_interaction = any(
        marker in prompt
        for marker in {
            "这个节点",
            "那个节点",
            "刚点",
            "刚刚点",
            "刚选择",
            "选中的",
            "这个区域",
            "这个cluster",
        }
    )
    if active_session and (gephi_context or interaction_context or chinese_interaction):
        return True
    return (
        any(marker in lower for marker in analysis_markers)
        and (gephi_context or interaction_context)
    ) or any(
        marker in prompt
        for marker in chinese_markers
    )


def likely_literature_review_task(prompt: str) -> bool:
    lower = normalize_literature_request(prompt)
    markers = {
        "literature review",
        "lit review",
        "related work",
        "related papers",
        "find papers",
        "search papers",
        "paper search",
        "review papers",
        "survey papers",
        "academic papers",
    }
    chinese_markers = {"文献综述", "相关工作", "找论文", "搜索论文", "论文检索", "读论文"}
    return any(marker in lower for marker in markers) or any(marker in prompt for marker in chinese_markers)


def likely_literature_synthesis_task(prompt: str) -> bool:
    frame = build_task_frame(prompt, domain_hint="literature_review")
    if frame.get("intent") == "synthesize" or frame.get("stage") == "synthesis":
        return True
    lower = prompt.lower()
    english_output = any(
        marker in lower
        for marker in {
            "related work",
            "literature synthesis",
            "literature review section",
            "synthesis section",
        }
    )
    english_action = any(
        marker in lower
        for marker in {
            "write",
            "draft",
            "generate",
            "synthesize",
            "compose",
            "compare",
        }
    )
    chinese_output = any(marker in prompt for marker in {"综述", "相关工作"})
    chinese_action = any(
        marker in prompt
        for marker in {"写", "生成", "起草", "综合", "比较", "对比"}
    )
    paper_comparison = bool(
        re.search(r"\bP\d{3}\b", prompt, flags=re.IGNORECASE)
    ) and any(marker in lower for marker in {"compare", "comparison", "versus", "draft a section"})
    return (
        ((english_output or chinese_output) and (english_action or chinese_action))
        or paper_comparison
    )


def likely_citation_range_edit_request(prompt: str) -> bool:
    """Recognize requests to reopen the paper citation-range selector."""
    normalized = " ".join(prompt.lower().replace("-", " ").split())
    phrases = {
        "citation range",
        "citation selection",
        "cite selection",
        "choose cited papers",
        "choose papers to cite",
        "choose the papers to cite",
        "select papers to cite",
        "select the papers to cite",
        "change papers to cite",
        "edit cited papers",
        "edit papers to cite",
        "mark papers as cite",
        "choose the papers again",
        "select the papers again",
    }
    return any(phrase in normalized for phrase in phrases)


def likely_literature_revision_task(
    prompt: str,
    review: dict[str, Any] | None = None,
) -> bool:
    """Detect feedback intended to revise the latest generated Related Work."""
    review = review if isinstance(review, dict) else read_review_state()
    if not review or not latest_revisable_synthesis(review):
        return False
    lower = " ".join(prompt.lower().split())
    if any(
        marker in lower
        for marker in {
            "search query",
            "search queries",
            "query list",
            "annotation relation",
            "citation metadata",
            "zotero metadata",
        }
    ):
        return False
    revision_actions = {
        "revise",
        "rewrite",
        "edit",
        "rework",
        "update",
        "modify",
        "polish",
        "improve",
        "tighten",
        "shorten",
        "condense",
        "expand",
        "clarify",
        "strengthen",
        "simplify",
        "reorganize",
        "restructure",
        "remove repetition",
        "make it",
        "make this",
        "make the",
    }
    revision_targets = {
        "related work",
        "synthesis",
        "draft",
        "output",
        "result",
        "section",
        "subsection",
        "paragraph",
        "opening",
        "prose",
        "writing",
        "comparison",
        "argument",
        "flow",
        "wording",
        "structure",
        "organization",
        "tone",
        "citation",
        "claim",
    }
    evaluative_feedback = {
        "too long",
        "too wordy",
        "too repetitive",
        "not concise",
        "not clear",
        "isn't clear",
        "doesn't flow",
        "does not flow",
        "not satisfied",
        "needs revision",
        "needs more",
        "needs less",
    }
    has_action = any(marker in lower for marker in revision_actions)
    has_target = any(marker in lower for marker in revision_targets)
    has_feedback = any(marker in lower for marker in evaluative_feedback)
    modal_feedback = bool(
        re.search(
            r"\b(?:should|could|needs?\s+to|would\s+be|i\s+would\s+like)\b"
            r".{0,70}\b(?:shorter|clearer|stronger|better|more|less|formal|"
            r"concise|explicit|focused|coherent)\b",
            lower,
        )
    )
    refers_to_current_output = bool(
        re.search(r"\b(?:it|this|that|current|latest|previous)\b", lower)
    )
    return bool(
        (has_action and (has_target or refers_to_current_output))
        or ((has_feedback or modal_feedback) and (has_target or refers_to_current_output))
    )


def likely_next_step_request(prompt: str) -> bool:
    """Recognize English requests asking what the user should do next."""
    normalized = re.sub(
        r"[^a-z0-9']+",
        " ",
        prompt.lower().replace("’", "'"),
    ).strip()
    normalized = re.sub(r"\s+", " ", normalized)
    normalized = normalized.replace("what's", "what is")
    direct_phrases = {
        "next",
        "next step",
        "next steps",
        "what next",
        "what now",
        "now what",
        "what is next",
        "what comes next",
        "what happens next",
        "where next",
        "where do i go from here",
        "where do we go from here",
        "how do i continue",
        "how do we continue",
        "how should i continue",
        "how should we continue",
        "how do i proceed",
        "how do we proceed",
        "how should i proceed",
        "how should we proceed",
    }
    if normalized in direct_phrases:
        return True
    patterns = (
        r"^(?:so )?what (?:should |do |can |could |would )?"
        r"(?:(?:i|we) )?(?:do |work on |focus on )?(?:next|now)$",
        r"^(?:so )?what (?:is|would be) (?:my |our |the )?next "
        r"(?:step|action|task|thing to do)$",
        r"^(?:so )?where (?:do|should|can|could) (?:i|we) "
        r"(?:go|start) (?:next|from here)$",
        r"^(?:so )?how (?:do|should|can|could) (?:i|we) "
        r"(?:continue|proceed|move forward)(?: from here| with this| with the review)?$",
        r"^(?:please )?(?:recommend|suggest) (?:my |our |the )?next "
        r"(?:step|steps|action|task)$",
        r"^(?:please )?(?:tell|show|give) me (?:what to do next|the next "
        r"(?:step|action|task))$",
    )
    if any(re.fullmatch(pattern, normalized) for pattern in patterns):
        return True
    if re.search(
        r"\bnext\s+(?:paper|article|section|page|query|search|node|cluster|dataset)\b",
        normalized,
    ):
        return False
    guidance_signals = {
        "what",
        "which",
        "how",
        "where",
        "recommend",
        "suggest",
        "advise",
        "guide",
    }
    progress_signals = (
        " next",
        "next ",
        " now",
        "from here",
        "continue",
        "proceed",
        "move forward",
        "go forward",
    )
    words = set(normalized.split())
    return bool(
        words & guidance_signals
        and any(signal in f" {normalized} " for signal in progress_signals)
    )


def likely_literature_followup_task(prompt: str) -> bool:
    if not read_review_state():
        return False
    lower = prompt.lower()
    markers = {
        "continue literature",
        "continue the literature",
        "continue lit",
        "next literature",
        "next lit",
        "next search",
        "open next search",
        "zotero",
        "pdf annotation",
        "pdf annotations",
        "paper note",
        "mark paper",
        "citation range",
        "citation selection",
        "cite selection",
        "choose cited papers",
        "choose papers to cite",
        "choose the papers to cite",
        "select papers to cite",
        "select the papers to cite",
        "change papers to cite",
        "edit cited papers",
        "edit papers to cite",
        "mark papers as cite",
        "reading queue",
        "read queue",
        "papers to read",
        "open paper",
        "read paper",
        "read together",
        "open together",
        "open multiple",
        "download paper",
        "adapt search",
        "adaptive search",
        "improve search",
        "better search",
        "refine search",
        "update search queries",
        "search quality",
        "structured artifact",
        "review artifact",
        "paper matrix",
        "theme clusters",
        "gap analysis",
        "write synthesis",
        "write related work",
        "related work outline",
        "synthesize papers",
        "based on my highlight",
        "based on the highlight",
        "based on highlighted",
        "highlighted sentences",
        "sentences i highlighted",
        "narrow down literature",
        "narrow down the literature",
        "narrow down search",
        "narrow the search",
        "narrow scope",
        "scope in zotero",
        "in the zotero folder",
        "core techniques",
        "read-back",
        "readback",
        "summarize my progress",
        "summarize the review",
        "what changed",
        "what did i do",
        "what should i do next",
        "recommend next step",
        "recommended next step",
        "checkpoint diff",
        "compare checkpoints",
        "what changed between",
        "viewed but",
        "didn't import",
        "did not import",
        "browser candidates",
        "search results",
    }
    chinese_markers = {
        "继续文献",
        "下一步文献",
        "打开下一个搜索",
        "导入zotero",
        "pdf标注",
        "生成综述",
        "写相关工作",
        "基于高亮",
        "缩小范围",
        "核心技术",
        "总结",
        "下一步",
        "比较checkpoint",
        "没导入",
        "未导入",
        "搜索结果",
    }
    paper_reading_pattern = bool(re.search(r"\bP\d{3}\b", prompt, flags=re.IGNORECASE)) and any(
        marker in lower for marker in {"read", "open", "view", "download"}
    )
    return (
        likely_next_step_request(prompt)
        or any(marker in lower for marker in markers)
        or any(marker in prompt for marker in chinese_markers)
        or paper_reading_pattern
    )


def deterministic_literature_action(prompt: str) -> dict[str, Any]:
    lower = prompt.lower()
    if likely_next_step_request(prompt):
        return {"action": "next", "confidence": 0.98}
    if (
        "checkpoint" in lower
        and any(marker in lower for marker in {"diff", "compare", "change", "between"})
    ) or any(marker in prompt for marker in {"比较checkpoint", "checkpoint变化"}):
        return {"action": "checkpoint_diff", "confidence": 0.95}
    if any(
        marker in lower
        for marker in {
            "viewed but",
            "didn't import",
            "did not import",
            "browser candidates",
            "search results",
            "papers i viewed",
        }
    ) or any(marker in prompt for marker in {"没导入", "未导入", "看过的论文", "搜索结果"}):
        return {"action": "search_results", "confidence": 0.92}
    if likely_literature_revision_task(prompt):
        return {"action": "revision", "confidence": 0.97}
    if likely_literature_synthesis_task(prompt):
        return {"action": "synthesis", "confidence": 0.95}
    if any(marker in lower for marker in {"summarize", "readback", "read-back", "what changed"}):
        return {"action": "readback", "confidence": 0.65}
    if "zotero" in lower and any(marker in lower for marker in {"open", "observe", "monitor"}):
        return {"action": "zotero_observe", "confidence": 0.9}
    if any(marker in lower for marker in {"next search", "search more"}):
        return {"action": "search", "confidence": 0.85}
    if any(marker in lower for marker in {"reading queue", "papers to read"}):
        return {"action": "reading_queue", "confidence": 0.9}
    if any(marker in lower for marker in {"context", "current review state"}):
        return {"action": "context", "confidence": 0.75}
    return {"action": "unknown", "confidence": 0.0}


def literature_action_for_prompt(
    prompt: str,
    review: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    fallback = deterministic_literature_action(prompt)
    analysis, source = analyze_literature_action_with_claude(
        prompt,
        {
            "review_id": review.get("review_id"),
            "topic": review.get("topic"),
            "current_step": review.get("current_step"),
            "paper_count": len(current_review_papers(review)),
            "checkpoint_ids": [
                checkpoint.get("id")
                for checkpoint in (review.get("evidence_checkpoints", []) or [])[-5:]
            ],
            "active_episode_kinds": [
                episode.get("kind") for episode in active_literature_episodes(review)
            ],
        },
    )
    allowed_actions = {
        "checkpoint_diff",
        "search_results",
        "synthesis",
        "revision",
        "readback",
        "next",
        "search",
        "zotero_observe",
        "reading_queue",
        "followup",
        "context",
        "unknown",
    }
    verification = reconcile_label_decision(
        deterministic_label=str(fallback.get("action") or "unknown"),
        deterministic_confidence=float(fallback.get("confidence") or 0.0),
        llm_label=str((analysis or {}).get("action") or ""),
        llm_confidence=float((analysis or {}).get("confidence") or 0.0),
        allowed_labels=allowed_actions,
    )
    final_action = str(verification["final_label"])
    base = (
        dict(analysis or {})
        if analysis and final_action == str(analysis.get("action") or "")
        else dict(fallback)
    )
    base.update(
        {
            "action": final_action,
            "confidence": verification["final_confidence"],
            "auxiliary_verification": verification,
        }
    )
    return base, f"hybrid verifier; {source}"


def dispatch_literature_natural_action(
    state: dict[str, Any],
    prompt: str,
    action: dict[str, Any],
    source: str,
) -> bool:
    action_name = str(action.get("action") or "unknown")
    if action_name == "unknown":
        return False
    log_event(
        state,
        "literature-nl-route",
        f"{action_name} via {source} (confidence={action.get('confidence')})",
    )
    if action.get("auxiliary_verification"):
        state.setdefault("decision_verifications", []).append(
            {
                "time": now(),
                "case": "literature_review",
                "decision_type": "natural_language_action",
                "request": prompt,
                "final_action": action_name,
                "verification": action["auxiliary_verification"],
            }
        )
        state["decision_verifications"] = state["decision_verifications"][-100:]
    if action_name == "checkpoint_diff":
        command_literature_checkpoint_diff_nl(state, prompt)
    elif action_name == "search_results":
        command_literature_search_results_nl(state, prompt)
    elif action_name == "synthesis":
        command_literature_synthesis(state, [prompt])
    elif action_name == "revision":
        command_literature_revise(state, [prompt])
    elif action_name == "readback":
        command_literature_readback_summary(state, [prompt])
    elif action_name == "next":
        command_literature_next(state, [])
    elif action_name == "search":
        command_literature_search(state, [])
    elif action_name == "zotero_observe":
        command_literature_observe_zotero_live(state, [])
    elif action_name == "reading_queue":
        command_literature_reading_queue(state, [])
    elif action_name == "context":
        command_literature_context(state, [])
    elif action_name == "followup":
        command_literature_followup(state, [prompt])
    else:
        return False
    return True


def active_semantic_domain(state: dict[str, Any]) -> str:
    for event in reversed(state.get("events", []) or []):
        event_type = str(event.get("type") or "")
        if event_type.startswith("literature"):
            return "literature_review"
        if event_type.startswith("gephi") or event_type == "observe-gephi":
            return "gephi"
    if read_review_state() and not read_gephi_session():
        return "literature_review"
    if read_gephi_session() and not read_review_state():
        return "gephi"
    return ""


def is_elliptical_case_followup(prompt: str) -> bool:
    """Return true only when the request clearly depends on prior case context."""
    lower = " ".join(prompt.lower().split())
    english_markers = {
        "continue",
        "continue this",
        "continue with this",
        "what next",
        "next step",
        "do the same",
        "same as before",
        "use the same settings",
        "analyze this",
        "analyse this",
        "summarize this",
        "what about this",
    }
    chinese_markers = {
        "继续",
        "下一步",
        "跟之前一样",
        "用相同设置",
        "分析这个",
        "总结这个",
        "那这个呢",
    }
    return any(marker in lower for marker in english_markers) or any(
        marker in prompt for marker in chinese_markers
    )


def literature_discovery_kickoff_signal(prompt: str) -> bool:
    """Detect natural source-discovery wording missed by command-like parsers."""
    lower = " ".join(prompt.lower().split())
    english = bool(
        is_literature_discovery_kickoff(prompt)
        or re.search(
            r"\b(?:i|we)\s+(?:am|are|'m|'re)\s+(?:now\s+|currently\s+)?"
            r"(?:looking|searching)\s+for\b",
            lower,
        )
        or re.search(
            r"\b(?:find|search(?:ing)?(?:\s+for)?|look(?:ing)?\s+for)\b.*"
            r"\b(?:paper|papers|literature|work|research|study|studies)\b",
            lower,
        )
    )
    chinese = any(
        marker in prompt
        for marker in ("我在找", "我想找", "帮我找", "找一些论文", "找最新研究", "搜索文献")
    )
    return english or chinese


def project_brief_invitation_candidate(
    prompt: str,
    *,
    active_review: dict[str, Any] | None,
    active_gephi: dict[str, Any] | None,
) -> bool:
    """Gate the LLM brief classifier without replacing normal task routing."""
    if active_review or active_gephi:
        return False
    if len(re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fff]", prompt)) < 8:
        return False
    if (
        likely_literature_review_task(prompt)
        or likely_literature_synthesis_task(prompt)
        or literature_discovery_kickoff_signal(prompt)
        or likely_gephi_task(prompt)
    ):
        return False
    lower = " ".join(prompt.lower().split())
    english_markers = {
        "project",
        "research",
        "study",
        "studying",
        "investigate",
        "investigating",
        "explore",
        "exploring",
        "system",
        "prototype",
        "design",
        "designing",
        "research question",
        "problem",
        "goal",
        "aim",
        "interested in",
    }
    chinese_markers = {
        "项目",
        "研究",
        "系统",
        "原型",
        "设计",
        "探索",
        "关注",
        "目标",
        "研究问题",
    }
    return any(marker in lower for marker in english_markers) or any(
        marker in prompt for marker in chinese_markers
    )


def show_project_brief_invitation(analysis: dict[str, Any]) -> None:
    summary = str(analysis.get("summary") or "").strip()
    scope = str(analysis.get("literature_scope") or "").strip()
    if not RICH_AVAILABLE:
        print_key_values(
            "Project Brief",
            [
                ("Project", summary),
                ("Literature scope", scope),
            ],
            code="35;1",
        )
        return
    body = Table.grid(padding=(0, 2))
    body.add_column(style="bold magenta", no_wrap=True)
    body.add_column()
    body.add_row("Project", summary)
    body.add_row("Literature scope", scope)
    console.print(Panel(body, title="Project Brief", border_style="magenta"))


def handle_project_brief_literature_invitation(
    state: dict[str, Any],
    prompt: str,
    *,
    active_review: dict[str, Any] | None,
    active_gephi: dict[str, Any] | None,
) -> bool:
    """Offer Literature-review when a natural prompt is a research brief."""
    if not project_brief_invitation_candidate(
        prompt,
        active_review=active_review,
        active_gephi=active_gephi,
    ):
        return False
    analysis, source = analyze_project_brief_for_literature_with_claude(prompt)
    if not analysis:
        return False
    grounded_facets = [
        facet
        for facet in analysis.get("scope_facets", []) or []
        if _prompt_supports_literature_facet(prompt, str(facet))
    ]
    if not (
        analysis.get("is_project_brief")
        and analysis.get("literature_review_relevant")
        and float(analysis.get("confidence") or 0.0) >= 0.72
        and str(analysis.get("summary") or "").strip()
        and grounded_facets
    ):
        return False
    analysis = dict(analysis)
    analysis["scope_facets"] = grounded_facets
    analysis["llm_source"] = source
    show_project_brief_invitation(analysis)
    if not interactive_available():
        return False
    choice = choose_action(
        "Start a Literature-review based on this project brief?",
        [
            ("Yes", "yes"),
            ("No", "no"),
        ],
        default="yes",
    )
    brief_record = {
        "captured_at": now(),
        "raw_input": prompt,
        "summary": str(analysis.get("summary") or ""),
        "literature_scope": str(analysis.get("literature_scope") or ""),
        "scope_facets": grounded_facets,
        "confidence": float(analysis.get("confidence") or 0.0),
        "analysis_source": source,
    }
    state.setdefault("project_briefs", []).append(brief_record)
    state["project_briefs"] = state["project_briefs"][-50:]
    if choice != "yes":
        log_event(state, "project-brief", "Literature-review invitation declined.")
        print("Kept the project brief as collaboration context.")
        return True
    frame = build_task_frame(prompt, domain_hint="literature_review")
    search_request = verified_literature_search_request(prompt, frame, analysis)
    if not search_request.get("topic"):
        search_request["topic"] = " and ".join(grounded_facets)
    search_request["source"] = "project_brief_invitation"
    log_event(state, "project-brief", "Literature-review invitation accepted.")
    command_literature_review(
        state,
        [prompt],
        request_analysis=search_request,
        project_brief=brief_record,
    )
    return True


def _prompt_supports_literature_facet(prompt: str, facet: str) -> bool:
    """Ground LLM facets in substantive scope, excluding search instructions."""
    prompt = clean_literature_scope(prompt)
    facet = normalize_research_spelling(facet)
    prompt_key = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", prompt.lower())
    facet_key = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", facet.lower())
    if not facet_key:
        return False
    variants = {facet_key, facet_key.removesuffix("s")}
    prompt_variants = {prompt_key, prompt_key.replace("systems", "system")}
    if any(value and value in candidate for value in variants for candidate in prompt_variants):
        return True
    prompt_tokens = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]{2,}", prompt.lower()))
    facet_tokens = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]{2,}", facet.lower()))

    def same_word_family(left: str, right: str) -> bool:
        left = left.removesuffix("s")
        right = right.removesuffix("s")
        if left == right:
            return True
        return min(len(left), len(right)) >= 7 and left[:7] == right[:7]

    matched = sum(
        any(same_word_family(facet_token, prompt_token) for prompt_token in prompt_tokens)
        for facet_token in facet_tokens
    )
    return bool(facet_tokens) and matched / len(facet_tokens) >= 0.8


_LITERATURE_VENUE_ALIASES = {
    "ACM Conference on Human Factors in Computing Systems": "CHI",
    "Computer Supported Cooperative Work": "CSCW",
    "Human-Robot Interaction": "HRI",
    "CHI PLAY": "CHI PLAY",
    "NeurIPS": "NeurIPS",
    "ICML": "ICML",
    "AAAI": "AAAI",
    "IJCAI": "IJCAI",
    "EMNLP": "EMNLP",
    "NAACL": "NAACL",
    "UIST": "UIST",
    "CSCW": "CSCW",
    "FAccT": "FAccT",
    "CHI": "CHI",
    "IUI": "IUI",
    "DIS": "DIS",
    "HRI": "HRI",
    "ACL": "ACL",
    "KDD": "KDD",
}


def extract_explicit_literature_venues(prompt: str) -> list[str]:
    """Return venue inclusions explicitly recoverable from the user request."""
    text = " ".join(str(prompt or "").split())
    selected: list[str] = []
    claimed_spans: list[tuple[int, int]] = []
    exclusion_spans = [
        match.span(1)
        for match in re.finditer(
            r"(?i)\b(?:exclude|excluding|without|avoid|except)\b"
            r"(.*?)(?=\b(?:but|instead|while)\b|[.;!?]|$)",
            text,
        )
    ]
    for alias, canonical in sorted(
        _LITERATURE_VENUE_ALIASES.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        for match in re.finditer(rf"(?i)(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", text):
            if any(match.start() < end and match.end() > start for start, end in claimed_spans):
                continue
            if any(
                match.start() < end and match.end() > start
                for start, end in exclusion_spans
            ):
                continue
            claimed_spans.append(match.span())
            if canonical not in selected:
                selected.append(canonical)

    # Preserve an explicitly named venue outside the common catalog when the
    # request labels the phrase as a venue/conference constraint.
    clause = re.search(
        r"(?i)\b(?:venues?|conferences?)\s*(?:include|including|such as|are|:|=)?\s*([^.;!?]+)",
        text,
    )
    if clause:
        value = re.split(
            r"(?i)\b(?:since|after|before|exclude|excluding|without|avoid|except)\b",
            clause.group(1),
            maxsplit=1,
        )[0]
        for item in re.split(r"\s*(?:,|\band\b|\bor\b)\s*", value, flags=re.IGNORECASE):
            venue = re.sub(r"(?i)^(?:only|the|at|in|from)\s+", "", item).strip(" ,")
            venue = re.sub(
                r"(?i)\s+(?:papers?|publications?|venues?|conferences?)$",
                "",
                venue,
            ).strip()
            if not venue or venue.lower() in {"all", "all venues", "any", "any venue"}:
                continue
            canonical = next(
                (
                    known
                    for alias, known in _LITERATURE_VENUE_ALIASES.items()
                    if venue.casefold() == alias.casefold()
                ),
                venue,
            )
            if 1 < len(canonical) <= 80 and canonical not in selected:
                selected.append(canonical)
    return selected[:12]


def verified_literature_search_request(
    prompt: str,
    deterministic_frame: dict[str, Any],
    llm_result: dict[str, Any] | None,
) -> dict[str, Any]:
    """Merge prompt-grounded LLM facets without letting the model erase user scope."""
    def facet_identity(value: str) -> str:
        key = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", value.lower())
        return key.removesuffix("s")

    facets = []
    facet_identities = set()
    for value in deterministic_frame.get("scope_facets", []) or []:
        facet = clean_literature_scope(" ".join(str(value or "").split())).strip(" ,.;:")
        identity = facet_identity(facet)
        if facet and identity not in facet_identities:
            facets.append(facet)
            facet_identities.add(identity)
    accepted_llm_facets = []
    rejected_llm_facets = []
    for value in (llm_result or {}).get("scope_facets", []) or []:
        facet = clean_literature_scope(" ".join(str(value or "").split())).strip(" ,.;:")
        if not facet:
            continue
        if _prompt_supports_literature_facet(prompt, facet):
            accepted_llm_facets.append(facet)
            identity = facet_identity(facet)
            if identity not in facet_identities:
                facets.append(facet)
                facet_identities.add(identity)
        else:
            rejected_llm_facets.append(facet)
    llm_primary_facets = []
    for value in (llm_result or {}).get("primary_facets", []) or []:
        primary = " ".join(str(value or "").split()).strip(" ,.;:")
        if not primary or not _prompt_supports_literature_facet(prompt, primary):
            continue
        primary_identity = facet_identity(primary)
        matched = next(
            (
                facet
                for facet in facets
                if facet_identity(facet) == primary_identity
                or semantic_similarity(facet, primary) >= 0.72
            ),
            "",
        )
        if matched and matched not in llm_primary_facets:
            llm_primary_facets.append(matched)
    # Deterministic prompt order remains authoritative. The LLM independently
    # verifies coverage, but a generic context facet must not displace the
    # mechanism concepts that the user stated first.
    primary_facets = facets[:2]
    lower = " ".join(prompt.lower().split())
    recency_requested = bool(
        re.search(r"\b(?:latest|recent|newest|current|up-to-date|state of the art)\b", lower)
        or any(marker in prompt for marker in ("最新", "近期", "近几年", "当前研究"))
    )
    current_year = datetime.now().year
    year_range = publication_year_range(prompt, current_year)
    if not year_range and recency_requested:
        year_range = {"start": current_year - 3, "end": current_year}
    positive_scope = [
        clean_literature_scope(" ".join(str(value or "").split())).strip(" ,.;:")
        for value in deterministic_frame.get("positive_constraints", []) or []
        if str(value or "").strip()
    ]
    concise_positive_scope = bool(
        len(positive_scope) == 1
        and len(positive_scope[0]) <= 180
        and not re.search(
            r"(?i)[.!?]|\b(?:the system|this system|i am interested|we are interested|"
            r"published since|can you|could you)\b",
            positive_scope[0],
        )
    )
    topic_facets = [
        facet
        for facet in facets
        if not re.search(
            r"(?i)^(?:work|papers?|research)\s+published\s+(?:since|after|from)\b",
            facet,
        )
    ]
    # Preserve a concise relational scope such as "interaction history in
    # human-AI workflows", but do not use a full multi-sentence project brief
    # as the topic shown to the user or sent to query generation.
    topic = (
        positive_scope[0]
        if concise_positive_scope
        else " and ".join(topic_facets or facets)
    )
    bare_prompt_topic = clean_literature_scope(" ".join(str(prompt or "").split())).strip(" ,.;:")
    if (
        len(bare_prompt_topic) <= 180
        and re.search(r"(?i)\b(?:in|within|among|across)\b", bare_prompt_topic)
        and not re.search(
            r"(?i)\b(?:literature review|paper search|find|search|help me|please|"
            r"exclude|excluding|focus|published|since|after|before)\b",
            bare_prompt_topic,
        )
    ):
        # Explicit /literature-review arguments are already a topic. Preserve
        # their relation wording in the TUI instead of replacing "in" with
        # a generic conjunction between the extracted facets.
        topic = bare_prompt_topic
    topic = re.sub(r"\s*,\s*and\s+", " and ", topic, flags=re.IGNORECASE)
    deterministic_identities = {
        facet_identity(str(value))
        for value in deterministic_frame.get("scope_facets", []) or []
        if str(value).strip()
    }
    accepted_identities = {facet_identity(value) for value in accepted_llm_facets}
    try:
        llm_confidence = max(0.0, min(1.0, float((llm_result or {}).get("confidence") or 0.0)))
    except (TypeError, ValueError):
        llm_confidence = 0.0
    return {
        "topic": topic,
        "scope_facets": facets[:8],
        "venues": extract_explicit_literature_venues(prompt),
        "recency_requested": recency_requested,
        "year_range": year_range,
        "accepted_llm_facets": accepted_llm_facets[:8],
        "rejected_llm_facets": rejected_llm_facets[:8],
        "primary_facets": primary_facets[:2],
        "scope_verification": {
            "llm_checked": bool(llm_result),
            "llm_confidence": round(llm_confidence, 3),
            "matched_facet_count": len(deterministic_identities & accepted_identities),
            "deterministic_facet_count": len(deterministic_identities),
            "llm_primary_facets": llm_primary_facets[:2],
            "primary_agreement": set(primary_facets) == set(llm_primary_facets[:2]),
            "prompt_grounding_enforced": True,
        },
        "policy": "deterministic_prompt_scope_primary_llm_additions_require_prompt_support",
    }


def verify_literature_search_scope(
    prompt: str,
    existing_analysis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a second, prompt-grounded scope check before creating search queries."""
    frame = build_task_frame(prompt, domain_hint="literature_review")
    llm_result, llm_source = analyze_literature_search_scope_with_claude(
        prompt,
        {
            "scope_facets": frame.get("scope_facets", []),
            "positive_constraints": frame.get("positive_constraints", []),
            "negative_constraints": frame.get("negative_constraints", []),
        },
    )
    verified = verified_literature_search_request(prompt, frame, llm_result)
    existing_analysis = existing_analysis if isinstance(existing_analysis, dict) else {}
    if not verified.get("year_range") and existing_analysis.get("year_range"):
        verified["year_range"] = existing_analysis["year_range"]
    verified["llm_source"] = llm_source
    return verified


def classify_literature_project_request(
    prompt: str,
    active_review: dict[str, Any] | None,
) -> dict[str, Any]:
    """Separate a new literature project from an evidence-dependent follow-up."""
    frame = build_task_frame(prompt, domain_hint="literature_review")
    if not active_review:
        return {
            "mode": "new_project",
            "confidence": 1.0,
            "reason": "No active Literature-review exists.",
            "analysis_source": "deterministic_no_active_review",
            "search_request": verified_literature_search_request(prompt, frame, None),
        }
    lower = normalize_literature_request(prompt)
    explicit_continuation_markers = {
        "continue",
        "follow up",
        "follow-up",
        "find more",
        "search more",
        "next search",
        "based on my",
        "based on the highlight",
        "my highlights",
        "my annotations",
        "current review",
        "current project",
        "current collection",
        "existing papers",
        "these papers",
        "in zotero",
        "same topic",
    }
    chinese_continuation_markers = {
        "继续",
        "再找一些",
        "找更多",
        "基于高亮",
        "基于标注",
        "当前文献",
        "现有论文",
        "这些论文",
        "这个项目",
    }
    if (
        any(marker in lower for marker in explicit_continuation_markers)
        or any(marker in prompt for marker in chinese_continuation_markers)
        or bool(re.search(r"\bP\d{3}\b", prompt, flags=re.IGNORECASE))
    ):
        return {
            "mode": "followup",
            "confidence": 0.98,
            "reason": "The request explicitly depends on the active review.",
            "analysis_source": "deterministic_explicit",
            "search_request": verified_literature_search_request(prompt, frame, None),
        }

    explicit_new_project_markers = {
        "new project",
        "brand new project",
        "start a new",
        "starting a new",
        "begin a new",
        "new literature review",
        "start a literature review",
        "starting a literature review",
        "begin a literature review",
        "beginning a literature review",
    }
    explicit_chinese_new_markers = {
        "新项目",
        "新的项目",
        "开始一个新的",
    }
    if is_literature_discovery_kickoff(prompt) or any(marker in lower for marker in explicit_new_project_markers) or any(
        marker in prompt for marker in explicit_chinese_new_markers
    ):
        return {
            "mode": "new_project",
            "confidence": 0.98,
            "reason": "The user explicitly requested a new Literature-review project.",
            "analysis_source": "deterministic_explicit",
            "search_request": verified_literature_search_request(prompt, frame, None),
        }

    soft_new_project_markers = {
        "i am looking for work about",
        "i'm looking for work about",
        "i am looking for papers about",
        "i'm looking for papers about",
        "i want to study",
        "i want to research",
        "i am planning to study",
        "i am planning to research",
    }
    soft_chinese_new_markers = {
        "我想研究",
        "我准备研究",
        "我在找关于",
    }
    soft_new_signal = (
        any(marker in lower for marker in soft_new_project_markers)
        or any(marker in prompt for marker in soft_chinese_new_markers)
        or literature_discovery_kickoff_signal(prompt)
    )
    if frame.get("intent") != "discover" and not soft_new_signal:
        return {
            "mode": "followup",
            "confidence": 0.9,
            "reason": "The request operates on evidence in the active review.",
            "analysis_source": "deterministic_task_operation",
            "search_request": verified_literature_search_request(prompt, frame, None),
        }
    requested_scope = " ".join(
        frame.get("scope_facets", []) or frame.get("positive_constraints", [])
    )
    active_scope = str(active_review.get("topic") or active_review.get("prompt") or "")
    scope_similarity = semantic_similarity(requested_scope or prompt, active_scope)
    if soft_new_signal or scope_similarity < 0.28:
        deterministic_mode = "new_project"
        deterministic_confidence = 0.64 if soft_new_signal else 0.66
        deterministic_reason = (
            "The wording resembles an independent research kickoff."
            if soft_new_signal
            else "The requested discovery scope differs from the active review."
        )
    else:
        deterministic_mode = "followup"
        deterministic_confidence = round(min(0.76, 0.58 + 0.24 * scope_similarity), 3)
        deterministic_reason = (
            "The discovery scope overlaps the active review, but no explicit session reference was found."
        )
    llm_result, llm_source = analyze_literature_project_request_with_claude(
        prompt,
        {
            "review_id": str(active_review.get("review_id") or ""),
            "topic": active_scope[:500],
            "current_step": str(active_review.get("current_step") or ""),
            "paper_count": len(current_review_papers(active_review)),
            "search_session_count": len(active_review.get("search_sessions", []) or []),
            "active_episode_kinds": [
                str(episode.get("kind") or "")
                for episode in active_literature_episodes(active_review)
            ],
        },
    )
    verification = reconcile_label_decision(
        deterministic_label=deterministic_mode,
        deterministic_confidence=deterministic_confidence,
        llm_label=str((llm_result or {}).get("mode") or ""),
        llm_confidence=float((llm_result or {}).get("confidence") or 0.0),
        allowed_labels={"new_project", "followup"},
        ambiguity_threshold=0.76,
        llm_override_threshold=0.84,
    )
    final_mode = str(verification.get("final_label") or deterministic_mode)
    final_reason = deterministic_reason
    if llm_result and final_mode == str(llm_result.get("mode") or ""):
        final_reason = str(llm_result.get("rationale") or deterministic_reason)
    search_request = verified_literature_search_request(prompt, frame, llm_result)
    return {
        "mode": final_mode,
        "confidence": verification.get("final_confidence"),
        "reason": final_reason,
        "scope_similarity": scope_similarity,
        "analysis_source": "hybrid_deterministic_claude",
        "llm_source": llm_source,
        "auxiliary_verification": verification,
        "search_request": search_request,
    }


def semantic_external_app_decision(
    state: dict[str, Any],
    prompt: str,
) -> dict[str, Any]:
    initial_frame = build_task_frame(prompt)
    inherited_domain = ""
    if (
        initial_frame.get("domain") == "general"
        and is_elliptical_case_followup(prompt)
    ):
        inherited_domain = active_semantic_domain(state)
        if inherited_domain:
            initial_frame = build_task_frame(prompt, domain_hint=inherited_domain)
    review = read_review_state() or {}
    gephi_session = read_gephi_session() or {}
    deterministic_domain = str(initial_frame.get("domain") or "general")
    deterministic_confidence = (
        min(0.58, float(initial_frame.get("confidence") or 0.0))
        if deterministic_domain == "general"
        else float(initial_frame.get("confidence") or 0.0)
    )
    llm_analysis = None
    llm_source = "not_needed"
    if deterministic_domain == "general" or deterministic_confidence <= 0.68:
        llm_analysis, llm_source = analyze_case_domain_with_claude(
            prompt,
            active_domain=inherited_domain,
            state_summary={
                "literature_review_active": bool(review),
                "literature_topic": str(review.get("topic") or "")[:300],
                "gephi_session_available": bool(gephi_session),
                "gephi_dataset": str(
                    (gephi_session.get("dataset") or {}).get("label")
                    or gephi_session.get("target")
                    or ""
                )[:300],
            },
        )
    verification = reconcile_label_decision(
        deterministic_label=deterministic_domain,
        deterministic_confidence=deterministic_confidence,
        llm_label=str((llm_analysis or {}).get("domain") or ""),
        llm_confidence=float((llm_analysis or {}).get("confidence") or 0.0),
        allowed_labels={"literature_review", "gephi", "general"},
    )
    final_domain = str(verification.get("final_label") or deterministic_domain)
    if final_domain != deterministic_domain:
        initial_frame = build_task_frame(prompt, domain_hint=final_domain)
    llm_intent = str((llm_analysis or {}).get("intent") or "unknown")
    if final_domain == "literature_review" and llm_intent == "discover":
        initial_frame.update(
            {
                "intent": "discover",
                "stage": "search",
                "desired_output": "paper candidates",
                "required_operations": ["discover_sources", "coverage_search"],
                "required_evidence": ["paper_candidates", "search_provenance"],
            }
        )
    elif final_domain == "literature_review" and llm_intent == "read":
        initial_frame.update(
            {
                "intent": "read",
                "stage": "close_reading",
                "desired_output": "page-level evidence",
                "required_operations": [
                    "close_reading",
                    "annotate_evidence",
                    "judge_papers",
                ],
                "required_evidence": [
                    "page_annotations",
                    "reading_status",
                    "paper_judgments",
                ],
            }
        )
    elif final_domain == "literature_review" and llm_intent == "synthesize":
        initial_frame.update(
            {
                "intent": "synthesize",
                "stage": "synthesis",
                "desired_output": "grounded literature synthesis",
                "required_operations": [
                    "synthesize_evidence",
                    "compare_grounded_evidence",
                ],
                "required_evidence": ["page_annotations", "paper_judgments"],
            }
        )
    initial_frame["analysis_source"] = (
        "hybrid_deterministic_claude"
        if (llm_analysis or {}).get("domain")
        else "deterministic_semantic"
    )
    initial_frame["case_domain_verification"] = verification
    if llm_analysis:
        initial_frame["case_domain_verification"]["llm"].update(
            {
                "intent": llm_intent,
                "rationale": str(llm_analysis.get("rationale") or ""),
                "source": llm_source,
            }
        )
    routing_review = dict(review)
    routing_review["papers"] = current_review_papers(review)
    active_gephi = read_active_gephi_session() or {}
    lifecycle = (
        {
            "app": "gephi",
            "status": str(active_gephi.get("status") or "live"),
            "session_id": str(active_gephi.get("session_id") or ""),
            "dataset_id": str((gephi_session.get("dataset") or {}).get("dataset_id") or ""),
        }
        if initial_frame.get("domain") == "gephi" and active_gephi
        else None
    )
    decision = route_external_app_need(
        initial_frame,
        literature_review=routing_review,
        gephi_session=gephi_session,
        app_lifecycle=lifecycle,
        route_history=state.get("route_decisions") or [],
    )
    decision["case_domain_verification"] = verification
    decision["case_domain_verification_source"] = llm_source
    return decision


def record_semantic_route_decision(
    state: dict[str, Any],
    decision: dict[str, Any],
    outcome: str,
) -> None:
    record = {**decision, "outcome": outcome, "recorded_at": now()}
    frame = decision.get("task_frame") or {}
    if frame.get("domain") == "literature_review":
        review = read_review_state() or {}
        if review.get("review_id"):
            record["review_id"] = review["review_id"]
    state.setdefault("route_decisions", []).append(record)
    verification = decision.get("case_domain_verification") or {}
    if verification:
        state.setdefault("decision_verifications", []).append(
            {
                "time": now(),
                "case": str(frame.get("domain") or "general"),
                "decision_type": "case_domain_routing",
                "request": str(frame.get("request") or ""),
                "final_domain": str(verification.get("final_label") or ""),
                "source": str(decision.get("case_domain_verification_source") or ""),
                "verification": verification,
            }
        )
    project_request = decision.get("literature_project_request") or {}
    project_verification = project_request.get("auxiliary_verification") or {}
    if project_verification:
        state.setdefault("decision_verifications", []).append(
            {
                "time": now(),
                "case": "literature_review",
                "decision_type": "literature_project_boundary",
                "request": str(frame.get("request") or ""),
                "final_mode": str(project_request.get("mode") or ""),
                "source": str(project_request.get("llm_source") or ""),
                "verification": project_verification,
            }
        )
    if state.get("decision_verifications"):
        state["decision_verifications"] = state["decision_verifications"][-100:]
    state["route_decisions"] = state["route_decisions"][-100:]
    log_event(
        state,
        "semantic-route",
        (
            f"{decision.get('route')} ({decision.get('need')}, "
            f"confidence={decision.get('confidence')}): {outcome}"
        ),
    )


def render_semantic_route_decision(decision: dict[str, Any]) -> None:
    frame = decision.get("task_frame") or {}
    print("Capability-based task routing")
    print(
        f"- Task: {frame.get('domain', 'general')} / "
        f"{frame.get('intent', 'accomplish')} / {frame.get('stage', 'unspecified')}"
    )
    print(
        f"- Route: {decision.get('route')} "
        f"({decision.get('need')}, confidence {decision.get('confidence')})"
    )
    print(f"- Reason: {decision.get('reason')}")
    verification = decision.get("case_domain_verification") or {}
    llm = verification.get("llm") or {}
    if llm.get("available"):
        print(
            "- Case inference: "
            f"{verification.get('final_label')}"
        )
    if decision.get("missing_evidence"):
        print("- Missing evidence: " + ", ".join(decision.get("missing_evidence", [])))
    if frame.get("scope_facets"):
        print("- Task facets: " + "; ".join(frame.get("scope_facets", [])[:6]))


def semantic_route_confirmation_prompt(decision: dict[str, Any]) -> str:
    frame = decision.get("task_frame") or {}
    route = str(decision.get("route") or "external_app")
    domain = str(frame.get("domain") or "general")
    intent = str(frame.get("intent") or "accomplish")
    facets = [
        compact_text(str(facet).strip(), 90)
        for facet in frame.get("scope_facets", []) or []
        if str(facet).strip()
    ]
    subject = " and ".join(facets[:2])

    if route == "literature_search":
        activity = "search for literature"
        evidence_source = "an external literature-search app"
    elif route == "zotero_or_pdf":
        activity = (
            "prepare a grounded literature synthesis"
            if intent == "synthesize"
            else "continue close reading"
        )
        evidence_source = "Zotero or a PDF reader"
    elif route == "gephi":
        activity = "analyze the graph"
        evidence_source = "Gephi"
    elif domain == "literature_review":
        activity = "continue the literature review"
        evidence_source = "an external research app"
    else:
        activity = "continue this task"
        evidence_source = route.replace("_", " ")

    about = f" about {subject}" if subject else ""
    return (
        f"It seems like you want to {activity}{about}. "
        f"This task may need evidence from {evidence_source}. Continue with this route?"
    )


def handle_semantic_external_app_route(
    state: dict[str, Any],
    prompt: str,
    decision: dict[str, Any] | None = None,
    *,
    on_keep_internal: Callable[[], None] | None = None,
) -> bool:
    decision = decision or semantic_external_app_decision(state, prompt)
    frame = decision.get("task_frame") or {}
    domain = str(frame.get("domain") or "general")
    route = str(decision.get("route") or "internal")
    if domain == "general" and route == "internal":
        return False

    if os.environ.get("COLLAB_SHOW_ROUTING") == "1":
        render_semantic_route_decision(decision)
    if route == "internal":
        record_semantic_route_decision(state, decision, "continued_internally")
        if domain == "gephi" and read_active_gephi_session():
            command_gephi_analyze(state, [prompt])
            return True
        if domain == "literature_review" and read_review_state():
            if frame.get("intent") == "synthesize":
                command_literature_synthesis(state, [prompt])
            else:
                command_literature_readback_summary(state, [prompt])
            return True
        return False

    lifecycle = (decision.get("routing_context") or {}).get("app_lifecycle") or {}
    if (
        route == "gephi"
        and str(lifecycle.get("status") or "").lower()
        in {"live", "active", "starting", "ready"}
        and not decision.get("explicit")
    ):
        record_semantic_route_decision(
            state,
            decision,
            "targeted_work_in_active_app",
        )
        missing = decision.get("missing_evidence") or []
        print("Gephi is already open; capture the missing evidence in the active workspace.")
        if missing:
            print("Needed next: " + ", ".join(str(item) for item in missing))
        return True

    route_choice = "continue" if decision.get("explicit") else ""
    if not route_choice and interactive_available():
        internal_label = (
            "Keep the task in the CLI and write a limited output"
            if on_keep_internal
            else "Keep the task in the CLI"
        )
        route_choice = (
            choose_action(
                semantic_route_confirmation_prompt(decision),
                [
                    (f"Continue with {route.replace('_', ' ')}", "continue"),
                    (internal_label, "internal"),
                    ("Cancel", "cancel"),
                ],
                default="continue",
            )
            or "cancel"
        )
    elif not route_choice:
        print("External-app route inferred; interactive confirmation is unavailable.")
        record_semantic_route_decision(state, decision, "recommended_not_opened")
        return True
    if route_choice == "internal":
        record_semantic_route_decision(state, decision, "continued_internally")
        if on_keep_internal:
            on_keep_internal()
        elif domain == "gephi" and read_active_gephi_session():
            command_gephi_analyze(state, [prompt])
        elif domain == "literature_review" and read_review_state():
            if frame.get("intent") == "synthesize":
                command_literature_synthesis(state, [prompt, "--force"])
            else:
                command_literature_readback_summary(state, [prompt])
        else:
            print("No grounded CLI-only output is available for this task.")
        return True
    if route_choice == "cancel":
        record_semantic_route_decision(state, decision, "cancelled")
        print("Task cancelled; no external app was opened and no output was generated.")
        return True

    literature_project_request = None
    if route == "literature_search":
        literature_project_request = decision.get("literature_project_request")
        if not isinstance(literature_project_request, dict):
            literature_project_request = classify_literature_project_request(
                prompt,
                read_review_state(),
            )
        decision["literature_project_request"] = literature_project_request
    record_semantic_route_decision(state, decision, "accepted")
    if route == "literature_search":
        active_review = read_review_state()
        search_request = (literature_project_request or {}).get("search_request") or None
        if (
            active_review
            and (literature_project_request or {}).get("mode") == "followup"
        ):
            if search_request:
                command_literature_followup(
                    state,
                    [prompt],
                    request_analysis=search_request,
                )
            else:
                command_literature_followup(state, [prompt])
        else:
            if search_request:
                command_literature_review(
                    state,
                    [prompt],
                    request_analysis=search_request,
                    route_confirmed=True,
                )
            else:
                command_literature_review(
                    state,
                    [prompt],
                    route_confirmed=True,
                )
        return True
    if route == "zotero_or_pdf":
        choice = "zotero"
        if interactive_available():
            choice = choose_action(
                "Where should close reading continue?",
                [
                    ("Observe Zotero workspace", "zotero"),
                    ("Open the reading queue / PDF", "pdf"),
                    ("Cancel", "cancel"),
                ],
                default="zotero",
            )
        if choice == "zotero":
            command_literature_observe_zotero_live(state, [])
        elif choice == "pdf":
            command_literature_open_paper(state, [])
        return True
    if route == "gephi":
        gephi_files = gephi_files_from_prompt(prompt)
        session = read_gephi_session() or {}
        previous_target = str(session.get("target") or "")
        if not gephi_files and previous_target:
            gephi_files = [previous_target]
        if not gephi_files and interactive_available():
            target = prompt_text("Graph file, or node and edge files")
            gephi_files = shlex.split(target) if target else []
        if gephi_files:
            command_observe_gephi(state, gephi_files + [prompt])
        else:
            print("Gephi evidence is needed, but no graph input is available.")
            print("Use /observe-gephi <graph-file> [note].")
        return True
    return False


def path_tokens_with_suffix(prompt: str, suffixes: set[str]) -> list[str]:
    try:
        tokens = shlex.split(prompt)
    except ValueError:
        tokens = prompt.split()
    paths = []
    for token in tokens:
        candidate = token.strip("()[]{}\"'").rstrip(".,;:")
        if Path(candidate).suffix.lower() in suffixes:
            paths.append(candidate)
    return paths


def handle_literature_followup(state: dict[str, Any], prompt: str) -> None:
    lower = prompt.lower()
    zotero_paths = path_tokens_with_suffix(prompt, {".bib", ".bibtex", ".csv", ".json"})
    pdf_paths = path_tokens_with_suffix(prompt, {".pdf"})
    if likely_next_step_request(prompt):
        command_literature_next(state, [])
        return
    if likely_citation_range_edit_request(prompt):
        command_literature_citations(state, [])
        return
    if any(
        marker in lower
        for marker in {
            "read-back",
            "readback",
            "summarize my progress",
            "summarize the review",
            "summarize what happened",
            "what changed",
            "what did i do",
            "what should i do next",
            "recommend next step",
            "recommended next step",
            "next step recommendation",
        }
    ) or any(marker in prompt for marker in {"总结", "下一步"}):
        command_literature_readback_summary(state, [])
        return
    if "zotero" in lower and zotero_paths and any(marker in lower for marker in {"observe", "monitor", "open", "track"}):
        command_literature_observe_zotero(state, [zotero_paths[0]])
        return
    if "zotero" in lower and zotero_paths:
        command_literature_import_zotero(state, [zotero_paths[0]])
        return
    if "zotero" in lower and any(marker in lower for marker in {"collections", "collection list", "list collections"}):
        command_literature_zotero_collections(state, [])
        return
    if "zotero" in lower and any(marker in lower for marker in {"install bridge", "install plugin", "setup bridge", "set up bridge"}):
        command_literature_install_zotero_bridge(state, [])
        return
    if "zotero" in lower and any(marker in lower for marker in {"send", "download", "add to zotero", "import pdf"}):
        command_literature_send_to_zotero(state, [])
        return
    if "zotero" in lower and any(marker in lower for marker in {"observe", "monitor", "open", "track"}):
        if "pdf" in lower or "annotation" in lower:
            command_literature_observe_zotero_pdf(state, [])
            return
        command_literature_observe_zotero_live(state, [])
        return
    if "zotero" in lower and any(marker in lower for marker in {"import", "read", "sync"}):
        command_literature_import_zotero_db(state, [])
        return
    if any(marker in lower for marker in {"reading queue", "papers to read", "read queue"}):
        command_literature_reading_queue(state, [])
        return
    paper_ids = [match.upper() for match in re.findall(r"\bP\d{3}\b", prompt, flags=re.IGNORECASE)]
    paper_id_match = re.search(r"\bP\d{3}\b", prompt, flags=re.IGNORECASE)
    if paper_ids and (len(paper_ids) > 1 or any(marker in lower for marker in {"read together", "open multiple", "open together"})):
        command_literature_open_paper(state, paper_ids)
        return
    if paper_id_match and any(marker in lower for marker in {"open", "read", "reopen", "view"}):
        command_literature_open_paper(state, [paper_id_match.group(0).upper()])
        return
    if paper_id_match and any(marker in lower for marker in {"download", "save pdf", "get pdf"}):
        command_literature_download_paper(state, [paper_id_match.group(0).upper()])
        return
    if ("pdf" in lower or "annotation" in lower) and pdf_paths and any(marker in lower for marker in {"observe", "monitor", "open", "track"}):
        command_literature_observe_pdf(state, [pdf_paths[0]])
        return
    if ("pdf" in lower or "annotation" in lower) and pdf_paths:
        command_literature_import_pdf_annotations(state, [pdf_paths[0]])
        return
    if any(
        marker in lower
        for marker in {
            "adapt search",
            "adaptive search",
            "improve search",
            "better search",
            "refine search",
            "update search queries",
            "search quality",
            "find better queries",
        }
    ):
        command_literature_adapt_search(state, [])
        return
    if any(marker in lower for marker in {"structured artifact", "review artifact", "paper matrix", "theme clusters", "gap analysis"}):
        command_literature_artifact(state, [prompt])
        return
    if likely_literature_synthesis_task(prompt):
        command_literature_synthesis(state, [prompt])
        return
    if any(
        marker in lower
        for marker in {
            "based on my highlight",
            "based on the highlight",
            "based on highlighted",
            "highlighted sentences",
            "sentences i highlighted",
            "narrow down literature",
            "narrow down the literature",
            "narrow down search",
            "narrow the search",
            "narrow scope",
            "scope in zotero",
            "in the zotero folder",
            "core techniques",
        }
    ) or any(marker in prompt for marker in {"基于高亮", "缩小范围", "核心技术"}):
        command_literature_followup(state, [prompt])
        return
    if any(marker in lower for marker in {"open next search", "next search", "search more"}):
        command_literature_search(state, [])
        return
    command_literature_next(state, [])


def extract_gephi_target(prompt: str) -> str:
    files = gephi_files_from_prompt(prompt)
    return files[0] if files else ""


def record_web_task(
    state: dict[str, Any],
    user_prompt: str,
    analysis: dict[str, Any],
    source: str | None,
    status: str,
) -> None:
    record = {
        "id": len(state.setdefault("web_tasks", [])) + 1,
        "created_at": now(),
        "prompt": user_prompt,
        "analysis": analysis,
        "source": source,
        "status": status,
    }
    state["web_tasks"].append(record)


def handle_natural_prompt(state: dict[str, Any], prompt: str) -> None:
    if not prompt.strip():
        return
    first_token = prompt.strip().split()[0].lower()
    command_aliases = {
        "literature-folder",
        "lit-folder",
        "literature-next",
        "lit-next",
        "literature-citations",
        "lit-citations",
        "literature-context",
        "literature-reading-queue",
        "literature-followup",
        "literature-search",
        "literature-synthesis",
        "literature-revise",
        "lit-revise",
        "literature-artifact",
        "literature-send-to-zotero",
        "literature-observe-pdf",
        "gephi-context",
        "gephi-history",
        "gephi-analyze",
        "gephi-appearance",
        "gephi-layout",
        "gephi-visualization-seed",
        "status",
    }
    if first_token in command_aliases:
        dispatch(state, parse_command("/" + prompt.strip()))
        return
    registered_gephi_case = resolve_gephi_case_request(prompt)
    active_registered_session = read_active_gephi_session()
    network_comparison = is_gephi_network_comparison(
        prompt, active_gephi=bool(active_registered_session),
    )
    if not network_comparison and is_gephi_network_comparison(prompt, saved_gephi=True):
        # Closing the app does not end the research context. Only read the
        # saved snapshot for a graph comparison candidate, not every prompt.
        network_comparison = bool(read_gephi_session())
    if network_comparison:
        command_gephi_analyze(state, [prompt])
        return
    active_gephi_action = bool(
        active_registered_session and active_gephi_action_prompt(prompt)
    )
    active_registered_target = str(
        (active_registered_session or {}).get("target") or ""
    )
    requested_registered_target = str(
        (registered_gephi_case or {}).get("target_path") or ""
    )
    targets_active_session = bool(
        active_registered_session
        and active_registered_target
        and requested_registered_target
        and Path(active_registered_target).expanduser().resolve()
        == Path(requested_registered_target).expanduser().resolve()
        and registered_gephi_case.get("action") != "compare"
    )
    if registered_gephi_case and not targets_active_session:
        frame = build_task_frame(prompt, domain_hint="gephi")
        decision = route_external_app_need(
            frame,
            gephi_session=read_gephi_session() or {},
        )
        record_semantic_route_decision(
            state,
            decision,
            "registered_gephi_case_dispatched",
        )
        if registered_gephi_case["action"] == "compare":
            command_gephi_analyze(state, [prompt])
        else:
            command_observe_gephi(
                state,
                [str(registered_gephi_case["target_path"]), prompt],
            )
        return
    active_review = read_review_state()
    if active_review and likely_citation_range_edit_request(prompt):
        command_literature_citations(state, [])
        return
    if likely_literature_folder_request(prompt):
        command_literature_folder(state, [], prompt_override=prompt)
        return
    if not active_gephi_action and handle_project_brief_literature_invitation(
        state,
        prompt,
        active_review=active_review,
        active_gephi=active_registered_session,
    ):
        return
    semantic_decision = (
        {
            "explicit": True,
            "route": "gephi",
            "action": "continue",
            "task_frame": build_task_frame(prompt, domain_hint="gephi"),
        }
        if active_gephi_action
        else semantic_external_app_decision(state, prompt)
    )
    semantic_frame = semantic_decision.get("task_frame") or {}
    if (
        semantic_frame.get("domain") == "literature_review"
        and (
            semantic_frame.get("intent") == "discover"
            or literature_discovery_kickoff_signal(prompt)
        )
    ):
        project_request = classify_literature_project_request(prompt, active_review)
        semantic_decision["literature_project_request"] = project_request
    else:
        project_request = {"mode": "not_applicable"}
    literature_routing_markers = {
        "paper",
        "papers",
        "literature",
        "review",
        "zotero",
        "checkpoint",
        "citation",
        "annotation",
        "browser candidate",
    }
    should_route_literature = bool(
        active_review
        and not active_gephi_action
        and project_request.get("mode") != "new_project"
        and (
            likely_literature_revision_task(prompt, active_review)
            or likely_literature_followup_task(prompt)
            or likely_literature_synthesis_task(prompt)
            or any(marker in prompt.lower() for marker in literature_routing_markers)
            or any(marker in prompt for marker in {"论文", "文献", "引用", "标注", "搜索结果"})
        )
    )
    if active_review and should_route_literature:
        literature_action, literature_source = literature_action_for_prompt(
            prompt,
            active_review,
        )
        if dispatch_literature_natural_action(
            state,
            prompt,
            literature_action,
            literature_source,
        ):
            record_semantic_route_decision(
                state,
                semantic_decision,
                f"hybrid_literature_action_{literature_action.get('action')}",
            )
            return
    if active_review and likely_literature_synthesis_task(prompt):
        record_semantic_route_decision(
            state,
            semantic_decision,
            "natural_language_synthesis_dispatched",
        )
        command_literature_synthesis(state, [prompt])
        return
    active_gephi = read_active_gephi_session()
    gephi_case_request = resolve_gephi_case_request(prompt)
    active_target = ""
    requested_target = ""
    active_target_value = str((active_gephi or {}).get("target") or "")
    requested_target_value = str(
        (gephi_case_request or {}).get("target_path") or ""
    )
    if active_target_value:
        active_target = str(
            Path(active_target_value).expanduser().resolve()
        )
    if requested_target_value:
        requested_target = str(
            Path(requested_target_value).expanduser().resolve()
        )
    case_targets_active_session = bool(
        active_gephi
        and active_target
        and requested_target
        and active_target == requested_target
        and gephi_case_request.get("action") != "compare"
    )
    if gephi_case_request and not case_targets_active_session:
        record_semantic_route_decision(
            state,
            semantic_decision,
            "registered_gephi_case_dispatched",
        )
        if gephi_case_request["action"] == "compare":
            command_gephi_analyze(state, [prompt])
        else:
            command_observe_gephi(
                state,
                [str(gephi_case_request["target_path"]), prompt],
            )
        return
    semantic_domain = str(semantic_frame.get("domain") or "")
    explicit_literature_request = bool(
        not active_gephi_action
        and (
            semantic_domain == "literature_review"
            or semantic_domain != "gephi"
            and (
                likely_literature_review_task(prompt)
                or likely_literature_synthesis_task(prompt)
                or likely_literature_followup_task(prompt)
            )
        )
    )
    active_gephi_followup = bool(
        active_gephi_action
        or semantic_domain == "gephi"
        or likely_gephi_followup_task(prompt, state)
    )
    if (
        active_gephi
        and active_gephi_followup
        and not explicit_literature_request
    ):
        if is_gephi_guidance_request(prompt) or is_gephi_selection_inspection_request(prompt):
            record_semantic_route_decision(
                state, semantic_decision, "active_gephi_grounded_conversation",
            )
            command_gephi_analyze(state, [prompt])
            return
        if is_selected_cpc_ranking_request(prompt):
            record_semantic_route_decision(
                state,
                semantic_decision,
                "active_gephi_selected_cpc_ranking",
            )
            command_gephi_analyze(state, [prompt])
            return
        visualization_seed = is_gephi_visualization_seed_request(prompt)
        routed_session = read_gephi_session() or {}
        action_plan = build_gephi_action_plan(
            prompt,
            routed_session.get("workspace_snapshot") or {},
            use_llm=True,
        )
        planned_operations = set(action_plan.get("operation_ids") or [])
        layout_edit = bool(
            is_gephi_layout_edit_request(prompt)
            or "run_layout" in planned_operations
        )
        appearance_edit = bool(
            is_gephi_appearance_edit_request(prompt)
            or planned_operations
            & {"apply_node_partition_color", "apply_appearance"}
        )
        orchestrated_action = bool(
            planned_operations
            & {
                "run_modularity",
                "run_pagerank",
                "run_clustering",
                "run_graph_distance",
                "select_highest_degree_node",
                "apply_node_size",
                "apply_visualization",
                "apply_new_filter",
                "export_graph",
            }
        )
        record_semantic_route_decision(
            state,
            semantic_decision,
            "active_gephi_visualization_seed"
            if visualization_seed
            else "active_gephi_action_plan"
            if orchestrated_action
            else "active_gephi_layout_edit"
            if layout_edit
            else "active_gephi_appearance_edit"
            if appearance_edit
            else "active_gephi_grounded_conversation",
        )
        if visualization_seed:
            command_gephi_visualization_seed(state, [prompt])
        elif orchestrated_action:
            command_gephi_action(state, [prompt])
        elif layout_edit:
            command_gephi_layout(state, [prompt])
        elif appearance_edit:
            command_gephi_appearance(state, [prompt])
        else:
            command_gephi_analyze(state, [prompt])
        return
    if (
        not semantic_decision.get("explicit")
        and semantic_decision.get("route") != "internal"
        and semantic_decision.get("action") == "confirm"
    ):
        if handle_semantic_external_app_route(state, prompt, semantic_decision):
            return
    if likely_literature_followup_task(prompt):
        record_semantic_route_decision(
            state,
            semantic_decision,
            "explicit_literature_path_dispatched",
        )
        handle_literature_followup(state, prompt)
        return
    if likely_literature_review_task(prompt):
        record_semantic_route_decision(
            state,
            semantic_decision,
            "explicit_literature_path_dispatched",
        )
        command_literature_review(state, [prompt])
        return
    if likely_gephi_task(prompt):
        record_semantic_route_decision(
            state,
            semantic_decision,
            "explicit_gephi_path_dispatched",
        )
        gephi_files = gephi_files_from_prompt(prompt)
        if not gephi_files and interactive_available():
            target = prompt_text("Graph file, or node and edge files")
            gephi_files = shlex.split(target) if target else []
        if gephi_files:
            command_observe_gephi(state, gephi_files + [prompt])
        else:
            decision = {
                "id": len(state["decisions"]) + 1,
                "text": f"Gephi-related user prompt: {prompt}",
                "status": "pending",
                "branch": state["active_branch"],
                "created_at": now(),
                "source": "user-prompt",
            }
            state["decisions"].append(decision)
            print("This looks like a Gephi task, but I need a graph file path.")
            print("Use /observe-gephi <graph-file> [note].")
        return
    if handle_semantic_external_app_route(state, prompt, semantic_decision):
        return
    state["intent"] = state.get("intent") or "accomplish"
    decision = {
        "id": len(state["decisions"]) + 1,
        "text": f"User prompt: {prompt}",
        "status": "pending",
        "branch": state["active_branch"],
        "created_at": now(),
        "source": "user-prompt",
    }
    state["decisions"].append(decision)
    log_event(state, "prompt", f"Recorded natural prompt: {prompt}")
    print("Recorded your prompt as collaboration context.")


def command_summarize(state: dict[str, Any], args: list[str]) -> None:
    if not state["artifacts"]:
        ui_warning("No grounded artifacts. Use /ground <path> first.")
        return
    requested = {str(Path(arg).expanduser().resolve()) for arg in args}
    summarized = []
    skipped = []
    for artifact in state["artifacts"]:
        if requested and artifact["path"] not in requested and artifact["name"] not in args:
            continue
        artifact["exists"] = Path(artifact["path"]).exists()
        artifact["is_dir"] = Path(artifact["path"]).is_dir()
        artifact["summary"] = summarize_artifact(artifact)
        artifact["summary_generated_at"] = now()
        summarized.append(artifact)
    if requested and not summarized:
        skipped = args
    if summarized:
        render_artifact_table("Artifact Summaries", summarized)
        log_event(state, "summarize", f"Summarized {len(summarized)} artifact(s)")
    if skipped:
        ui_warning(f"No grounded artifact matched: {', '.join(skipped)}")


def command_decision(state: dict[str, Any], args: list[str]) -> None:
    text = " ".join(args).strip()
    if not text:
        print("Usage: /decision <decision text>")
        return
    decision = {
        "id": len(state["decisions"]) + 1,
        "text": text,
        "status": "pending",
        "branch": state["active_branch"],
        "created_at": now(),
        "source": "manual",
    }
    state["decisions"].append(decision)
    log_event(state, "decision", f"Recorded decision {decision['id']}")
    print(f"Recorded decision {decision['id']}: {text}")


def command_checkpoint(state: dict[str, Any], args: list[str]) -> None:
    title = " ".join(args).strip() or f"Checkpoint {len(state['checkpoints']) + 1}"
    checkpoint = {
        "id": len(state["checkpoints"]) + 1,
        "title": title,
        "status": "pending",
        "created_at": now(),
        "decisions": [],
    }
    state["checkpoints"].append(checkpoint)
    log_event(state, "checkpoint", f"Created checkpoint {checkpoint['id']}: {title}")
    print(f"Created checkpoint {checkpoint['id']}: {title}")


def command_review(state: dict[str, Any], args: list[str]) -> None:
    if not state["checkpoints"]:
        print("No checkpoints yet. Run /plan or /checkpoint first.")
        return
    action = args[0].lower() if args else ""
    latest = state["checkpoints"][-1]
    if action in {"approve", "approved"}:
        latest["status"] = "approved"
        for decision in state["decisions"]:
            if decision["status"] == "pending":
                decision["status"] = "approved"
        log_event(state, "review", f"Approved checkpoint {latest['id']}")
        print(f"Approved checkpoint {latest['id']}.")
    elif action in {"revise", "revision"}:
        note = " ".join(args[1:]).strip() or input("Revision note: ").strip()
        latest["status"] = "revision_requested"
        latest.setdefault("review_notes", []).append({"time": now(), "note": note})
        log_event(state, "review", f"Revision requested for checkpoint {latest['id']}: {note}")
        print(f"Revision requested for checkpoint {latest['id']}.")
    elif action == "branch":
        name = args[1] if len(args) > 1 else input("Branch name: ").strip()
        create_branch(state, name, f"Alternative from checkpoint {latest['id']}")
    else:
        print("Usage: /review approve | /review revise <note> | /review branch <name>")


def create_branch(state: dict[str, Any], name: str, summary: str = "") -> None:
    clean_name = name.strip().replace(" ", "-")
    if not clean_name:
        print("Branch name cannot be empty.")
        return
    if any(branch["name"] == clean_name for branch in state["branches"]):
        print(f"Branch already exists: {clean_name}")
        state["active_branch"] = clean_name
        return
    branch = {
        "name": clean_name,
        "summary": summary or f"Alternative branch: {clean_name}",
        "created_at": now(),
        "base_checkpoint": state["checkpoints"][-1]["id"] if state["checkpoints"] else None,
    }
    state["branches"].append(branch)
    state["active_branch"] = clean_name
    branch_dir = STATE_DIR / "branches"
    branch_dir.mkdir(parents=True, exist_ok=True)
    with (branch_dir / f"{clean_name}.json").open("w", encoding="utf-8") as handle:
        json.dump(branch, handle, indent=2)
    log_event(state, "branch", f"Created branch {clean_name}")
    print(f"Created branch: {clean_name}")


def command_branch(state: dict[str, Any], args: list[str]) -> None:
    if not args:
        print("Branches:")
        print("- main")
        for branch in state["branches"]:
            active = " [active]" if branch["name"] == state["active_branch"] else ""
            print(f"- {branch['name']}{active}: {branch['summary']}")
        return
    create_branch(state, args[0], " ".join(args[1:]))


def command_compare(state: dict[str, Any], args: list[str]) -> None:
    if len(args) != 2:
        print("Usage: /compare <branch-a> <branch-b>")
        return
    branches = {"main": {"name": "main", "summary": "Primary collaboration path"}}
    branches.update({branch["name"]: branch for branch in state["branches"]})
    left, right = args
    if left not in branches or right not in branches:
        print("Both branches must exist. Use /branch to list branches.")
        return
    print(f"Comparison: {left} vs {right}")
    print(f"- {left}: {branches[left].get('summary') or 'No summary'}")
    print(f"- {right}: {branches[right].get('summary') or 'No summary'}")
    print("Decision trace is shared in this v1 prototype; branch-specific artifact diffs can be added later.")


def command_status(state: dict[str, Any]) -> None:
    render_status(state)


def command_export(state: dict[str, Any], args: list[str]) -> None:
    target = Path(args[0] if args else "collaboration_trace.md")
    log_event(state, "export", f"Exported trace to {target}")
    lines = [
        "# Collaboration Trace",
        "",
        f"Generated: {now()}",
        "",
        "## Selected Grammar",
        "",
        f"`{grammar_tuple(state)}`",
        "",
        "## Artifacts",
        "",
    ]
    if state["artifacts"]:
        for artifact in state["artifacts"]:
            exists = "exists" if artifact["exists"] else "missing"
            lines.append(f"- `{artifact['path']}` - {artifact['role']} ({exists})")
            if artifact.get("summary"):
                lines.append(f"  - Summary: {artifact['summary']}")
    else:
        lines.append("- None")
    lines.extend(["", "## Decisions", ""])
    if state["decisions"]:
        for decision in state["decisions"]:
            source = f", {decision['source']}" if decision.get("source") else ""
            lines.append(f"- [{decision['status']}{source}] {decision['text']} ({decision['branch']})")
    else:
        lines.append("- None")
    lines.extend(["", "## Checkpoints", ""])
    if state["checkpoints"]:
        for checkpoint in state["checkpoints"]:
            lines.append(f"### Checkpoint {checkpoint['id']}: {checkpoint['title']}")
            lines.append("")
            lines.append(f"Status: {checkpoint['status']}")
            if checkpoint.get("source"):
                lines.append(f"Source: {checkpoint['source']}")
            if checkpoint.get("model"):
                lines.append(f"Model: {checkpoint['model']}")
            if checkpoint.get("source_detail") and checkpoint.get("source") != "ai":
                lines.append(f"Source detail: {checkpoint['source_detail']}")
            if checkpoint.get("decisions"):
                lines.append("")
                for decision in checkpoint["decisions"]:
                    lines.append(f"- {decision}")
            if checkpoint.get("review_notes"):
                lines.append("")
                lines.append("Review notes:")
                for note in checkpoint["review_notes"]:
                    lines.append(f"- {note['time']}: {note['note']}")
            lines.append("")
    else:
        lines.append("- None")
    lines.extend(["## Branches", ""])
    lines.append("- main - Primary collaboration path")
    for branch in state["branches"]:
        lines.append(f"- {branch['name']} - {branch['summary']}")
    lines.extend(["", "## Drafts", ""])
    if state["drafts"]:
        for draft in state["drafts"]:
            lines.append(
                f"- Draft {draft['id']} - `{draft['path']}` "
                f"from checkpoint {draft['checkpoint_id']} [{draft['status']}]"
            )
            if draft.get("note"):
                lines.append(f"  - Note: {draft['note']}")
    else:
        lines.append("- None")
    lines.extend(["", "## Web Contexts", ""])
    if state["web_contexts"]:
        for context in state["web_contexts"]:
            lines.append(
                f"- Context {context['id']} - {context['event_count']} event(s) "
                f"from `{context['path']}` [{context['status']}]"
            )
            if context.get("last_url"):
                lines.append(f"  - Last URL: {context['last_url']}")
            for constraint in context.get("constraints", []):
                lines.append(f"  - {constraint}")
            for candidate in context.get("place_candidates", []):
                label = candidate.get("name") or candidate.get("action") or "place"
                lines.append(f"  - Candidate: {label} ({candidate.get('action', 'observed')})")
    else:
        lines.append("- None")
    lines.extend(["", "## Web Tasks", ""])
    if state["web_tasks"]:
        for task in state["web_tasks"]:
            analysis = task.get("analysis", {})
            lines.append(f"- Task {task['id']} - {analysis.get('task', 'unknown')} [{task.get('source', '')}]")
            lines.append(f"  - Prompt: {task.get('prompt', '')}")
            lines.append(f"  - Suggested URL: {analysis.get('suggested_url', '')}")
            for goal in analysis.get("observation_goals", []):
                lines.append(f"  - Observe: {goal}")
    else:
        lines.append("- None")
    lines.extend(["", "## Gephi Contexts", ""])
    if state["gephi_contexts"]:
        for context in state["gephi_contexts"]:
            lines.append(f"- Context {context['id']} - {context['event_count']} change(s) from `{context['path']}` [{context['status']}]")
            if context.get("target"):
                lines.append(f"  - Target: `{context['target']}`")
            for line in context.get("summary_lines", []):
                lines.append(f"  - {line}")
    else:
        lines.append("- None")
    lines.extend(["", "## Literature Review Contexts", ""])
    if state["literature_review_contexts"]:
        for context in state["literature_review_contexts"]:
            lines.append(
                f"- Context {context['id']} - `{context.get('topic', '')}` "
                f"[{context.get('status', '')}]"
            )
            lines.append(f"  - State: `{context.get('path', '')}`")
            if context.get("current_step"):
                lines.append(f"  - Step: {context['current_step']}")
            if context.get("web_context_id"):
                lines.append(f"  - Web context: {context['web_context_id']}")
            for line in context.get("summary_lines", []):
                lines.append(f"  - {line}")
    else:
        lines.append("- None")
    lines.extend(["", "## Semantic Route Decisions", ""])
    if state.get("route_decisions"):
        for decision in state.get("route_decisions", []):
            frame = decision.get("task_frame") or {}
            lines.append(
                f"- `{decision.get('route', '')}` [{decision.get('need', '')}; "
                f"confidence={decision.get('confidence', '')}; outcome={decision.get('outcome', '')}]"
            )
            lines.append(
                f"  - Task: {frame.get('domain', 'general')} / "
                f"{frame.get('intent', 'accomplish')} / {frame.get('stage', 'unspecified')}"
            )
            lines.append(f"  - Reason: {decision.get('reason', '')}")
            if decision.get("missing_evidence"):
                lines.append(
                    "  - Missing evidence: "
                    + ", ".join(decision.get("missing_evidence", []))
                )
    else:
        lines.append("- None")
    lines.extend(["", "## Event Log", ""])
    for event in state["events"]:
        lines.append(f"- {event['time']} [{event['type']}] {event['message']}")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Exported collaboration trace to {target}")


def command_reset(state: dict[str, Any], args: list[str]) -> None:
    confirmed = args and args[0].lower() in {"yes", "confirm", "--yes", "-y"}
    if not confirmed:
        answer = input("Reset collaboration state? Type yes to continue: ").strip().lower()
        confirmed = answer == "yes"
    if not confirmed:
        print("Reset cancelled.")
        return
    state.clear()
    state.update(json.loads(json.dumps(DEFAULT_STATE)))
    log_event(state, "reset", "Reset collaboration state")
    print("Collaboration state reset.")


HelpRow = tuple[str, str, str, str]


def concise_help_task(value: str, limit: int = 120) -> str:
    text = " ".join(value.split()).strip()
    substitutions = (
        (r"^write\s+(?:a\s+)?related\s+work\s+(?:only\s+)?about\s+", "Related work on "),
        (r"^find\s+(?:more\s+)?papers\s+about\s+", "Search papers on "),
        (r",?\s+include\s+papers?\s+", "; include "),
        (r",?\s+exclude\s+papers?\s+", "; exclude "),
    )
    for pattern, replacement in substitutions:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return compact_text(text, limit)


def concise_help_why(value: str, limit: int = 88) -> str:
    first_sentence = str(value or "").strip().split(". ", 1)[0].rstrip(".")
    return compact_text(first_sentence + "." if first_sentence else "", limit)


def concise_literature_next_reason(review: dict[str, Any], recommendation: dict[str, Any]) -> str:
    step = str(recommendation.get("step") or "")
    if step == "search" and not review.get("search_sessions"):
        return "No search session has been captured yet."
    if step == "search":
        paper_count = len(current_review_papers(review))
        if paper_count < 3:
            return f"Only {paper_count} candidate paper(s) are available."
        return "A targeted search can improve the current coverage."
    if step == "zotero_or_pdf":
        papers = current_review_papers(review)
        papers_without_evidence = [
            str(paper.get("id") or "")
            for paper in papers
            if not paper.get("annotations")
            and not any(
                str(note.get("text") or "").strip()
                and str(note.get("kind") or "").lower() != "decision"
                and not str(note.get("kind") or "").lower().startswith("zotero-import")
                for note in paper.get("notes", [])
                if isinstance(note, dict)
            )
        ]
        if papers_without_evidence:
            shown = ", ".join(papers_without_evidence[:4])
            suffix = f" and {len(papers_without_evidence) - 4} more" if len(papers_without_evidence) > 4 else ""
            return f"{shown}{suffix} still need reading evidence."
        return "The current papers still need reading confirmation."
    if step == "citation_expansion":
        weak = recommendation.get("weak_categories", []) or []
        return f"Evidence gaps remain in {', '.join(weak[:2])}." if weak else "Key evidence gaps remain."
    if step == "synthesis":
        ready_ids = recommendation.get("paper_ids", []) or []
        if ready_ids:
            return f"{', '.join(ready_ids)} are cited, annotated, and ready for final synthesis."
        return "The judged evidence is ready for final synthesis."
    return "The current evidence state determines this next step."


def literature_help_rows(review: dict[str, Any] | None) -> tuple[list[HelpRow], list[tuple[str, str]]]:
    if not review:
        return (
            [
                ("Next", "/literature-review <topic>", "Start", "Start a Literature-review from the user's research question."),
                ("Alternative", "/ground <paths...>", "CLI", "Start from an existing bibliography, notes, or other local research artifacts."),
                ("Reference", "/help all", "Reference", "Show the full command list."),
            ],
            [("Current state", "No active Literature-review yet.")],
        )

    recommendation = recommend_next_step(review)
    step = str(recommendation.get("step") or "")
    active_episodes = active_literature_episodes(review)
    facts = [
        ("Current Task", concise_help_task(str(review.get("prompt") or review.get("topic") or ""))),
        ("Why next", concise_literature_next_reason(review, recommendation)),
    ]
    if active_episodes:
        facts.append(
            (
                "Live work",
                ", ".join(
                    f"{episode.get('kind')} {episode.get('id')}"
                    for episode in active_episodes
                ),
            )
        )
    rows: list[HelpRow] = []
    if any(episode.get("kind") == "search" for episode in active_episodes):
        rows.extend(
            [
                ("Next", "/literature-context", "CLI", "Checkpoint the latest completed search and current review evidence."),
                ("Alternative", "/literature-observe-zotero-live", "Zotero", "Read existing candidates while the search stays open."),
            ]
        )
    elif any(episode.get("kind") == "zotero_reading" for episode in active_episodes):
        rows.extend(
            [
                ("Next", "/literature-context", "CLI", "Checkpoint new Zotero reading evidence."),
                ("Alternative", "/literature-synthesis <request>", "CLI", "Synchronize evidence and attempt synthesis without closing Zotero."),
            ]
        )
    elif step == "search":
        query_number = int(recommendation.get("query_index") or 0) + 1
        rows.extend(
            [
                ("Next", f"/literature-search {query_number}", "Search", "Capture the next observed literature search."),
                ("Alternative", "/literature-queries", "CLI", "Review the query portfolio first."),
                ("Alternative", "/literature-reading-queue", "CLI", "Choose a captured paper to read."),
            ]
        )
    elif step == "zotero_or_pdf":
        rows.extend(
            [
                ("Next", "/literature-observe-zotero-live", "Zotero", "Capture Zotero reading, judgments, notes, and highlights."),
                ("Alternative", "/literature-observe-pdf", "PDF", "Capture annotations from a local PDF."),
                ("Alternative", "/literature-reading-queue", "CLI", "Choose a captured paper to read."),
                ("Alternative", "/literature-search", "Search", "Collect more papers before reading."),
            ]
        )
    elif step == "citation_expansion":
        rows.extend(
            [
                ("Next", "/literature-adapt-search", "CLI", "Generate searches for current evidence gaps."),
                ("Alternative", "/literature-search", "Search", "Open an existing literature query."),
                ("Alternative", "/literature-synthesis <request>", "CLI", "Attempt synthesis with the current evidence."),
            ]
        )
    elif step == "synthesis":
        rows.extend(
            [
                ("Next", "/literature-synthesis <request>", "CLI", "Write from task-relevant papers and annotations."),
                ("Alternative", "/literature-followup <request>", "CLI", "Ask a narrower question before drafting."),
                ("Alternative", "/literature-adapt-search", "CLI", "Search for more evidence before drafting."),
            ]
        )
    rows.extend(
        [
            ("Inspect", "/literature-next", "CLI", "Explain the next-step recommendation."),
            ("Inspect", "/literature-context", "CLI", "Show current review memory."),
            ("Reference", "/help all", "Reference", "Show every available command."),
        ]
    )
    return rows, facts


def latest_event_type(state: dict[str, Any] | None) -> str:
    if not state:
        return ""
    events = state.get("events", []) or []
    if not events:
        return ""
    return str(events[-1].get("type") or "")


def latest_workflow_hint(state: dict[str, Any], latest_type: str) -> str:
    if latest_type.startswith("literature"):
        return "literature"
    if latest_type.startswith("gephi"):
        return "gephi"
    if latest_type.startswith("semantic-route") or not latest_type:
        for decision in reversed(state.get("route_decisions", []) or []):
            domain = str((decision.get("task_frame") or {}).get("domain") or "")
            if domain == "literature_review":
                return "literature"
            if domain == "gephi":
                return "gephi"
    return ""


def latest_task_need(state: dict[str, Any], workflow: str, review: dict[str, Any] | None = None) -> str:
    domain_by_workflow = {
        "literature": "literature_review",
        "gephi": "gephi",
    }
    domain = domain_by_workflow.get(workflow)
    current_review_id = str((review or {}).get("review_id") or "")
    if domain:
        for decision in reversed(state.get("route_decisions", []) or []):
            frame = decision.get("task_frame") or {}
            if frame.get("domain") != domain:
                continue
            if domain == "literature_review" and current_review_id:
                if str(decision.get("review_id") or "") != current_review_id:
                    continue
            request = str(frame.get("request") or "").strip()
            if request:
                return compact_text(request, 120)
    if workflow == "literature" and review:
        return compact_text(str(review.get("prompt") or review.get("topic") or ""), 120)
    return str(state.get("intent") or "Continue the active collaboration workflow.")


def latest_activity_fact(state: dict[str, Any], workflow: str = "") -> str:
    prefixes = {
        "literature": ("literature",),
        "gephi": ("gephi", "observe-gephi"),
    }.get(workflow, ())
    for event in reversed(state.get("events", []) or []):
        event_type = str(event.get("type") or "")
        if prefixes and not event_type.startswith(prefixes):
            continue
        return compact_text(str(event.get("message") or event_type), 150)
    return "No completed workflow task has been recorded yet."


def smart_help_rows(state: dict[str, Any] | None) -> tuple[str, list[tuple[str, str]], list[HelpRow]]:
    state = state or {}
    review = read_review_state()
    gephi_session = read_gephi_session()
    active_gephi = read_active_gephi_session()
    if active_gephi and active_gephi.get("latest_checkpoint_path"):
        checkpoint_session = read_gephi_session(
            Path(str(active_gephi["latest_checkpoint_path"]))
        )
        if checkpoint_session:
            gephi_session = checkpoint_session
    latest_type = latest_event_type(state)
    workflow = latest_workflow_hint(state, latest_type)
    pending = [decision for decision in state.get("decisions", []) or [] if decision.get("status") == "pending"]
    facts: list[tuple[str, str]] = []
    rows: list[HelpRow] = []
    profile = "Collaboration"

    if workflow == "literature" or (review and not workflow and not pending):
        lit_rows, lit_facts = literature_help_rows(review)
        profile = "Literature-review"
        facts.append(("Current Task", concise_help_task(latest_task_need(state, "literature", review))))
        facts.extend(fact for fact in lit_facts if fact[0] != "Current Task")
        rows.extend(lit_rows)
    elif workflow == "gephi" or active_gephi or (not workflow and state.get("gephi_contexts") and not pending):
        profile = "Gephi / Graph Work"
        latest_need = latest_task_need(state, "gephi")
        if gephi_session or active_gephi:
            dataset = (gephi_session or {}).get("dataset") or {}
            dataset_label = str(
                dataset.get("label")
                or gephi_target_label((active_gephi or {}).get("target"))
            )
            default_task = f"Explore {dataset_label} in Gephi"
            current_task = (
                default_task
                if latest_need in {"", "Continue the active collaboration workflow.", "accomplish"}
                else concise_help_task(latest_need)
            )
            if active_gephi:
                facts.extend(
                    [
                        ("Current Task", current_task),
                        ("Why next", "Live Gephi read-back is available for questions and edits."),
                    ]
                )
                rows.extend(
                    [
                        (
                            "Next",
                            "Ask naturally about the current graph",
                            "Gephi",
                            "Use the current graph or selection as grounded evidence.",
                        ),
                        (
                            "Alternative",
                            "/gephi-layout <request>",
                            "Gephi",
                            "Apply and verify a layout in the live workspace.",
                        ),
                        (
                            "Alternative",
                            "/gephi-appearance <request>",
                            "Gephi",
                            "Apply and verify node or edge encodings.",
                        ),
                        (
                            "Inspect",
                            "/gephi-context",
                            "Gephi",
                            "Inspect the current captured graph context.",
                        ),
                    ]
                )
            else:
                facts.extend(
                    [
                        ("Current Task", current_task),
                        ("Why next", "Saved graph evidence is available for analysis or comparison."),
                    ]
                )
                rows.extend(
                    [
                        (
                            "Next",
                            "/gephi-analyze <request>",
                            "Gephi",
                            "Analyze the saved task-relevant graph evidence.",
                        ),
                        (
                            "Alternative",
                            "/observe-gephi <graph-file>",
                            "Gephi",
                            "Open the next graph with live read-back.",
                        ),
                        (
                            "Inspect",
                            "/gephi-history",
                            "Gephi",
                            "Inspect reusable context across Gephi sessions.",
                        ),
                    ]
                )
        else:
            facts.extend(
                [
                    ("Current Task", concise_help_task(latest_need)),
                    ("Why next", "No graph evidence has been captured yet."),
                ]
            )
            rows.extend(
                [
                    ("Next", "/observe-gephi <graph-file>", "Gephi", "Open a graph and begin live read-back."),
                    ("Reference", "/help all", "Reference", "Show every available command."),
                ]
            )
    elif state.get("checkpoints") and state["checkpoints"][-1].get("status") == "pending":
        profile = "Decision Review"
        latest_checkpoint = state["checkpoints"][-1]
        facts.extend(
            [
                ("Current need", latest_task_need(state, "")),
                ("Pending checkpoint", str(latest_checkpoint.get("title") or latest_checkpoint.get("id") or "")),
                ("Next goal", "approve, revise, or branch the pending proposal"),
            ]
        )
        rows.extend(
            [
                ("Next", "/review approve", "CLI", "Approve the latest pending checkpoint so downstream generation can proceed."),
                ("Alternative", "/review revise <note>", "CLI", "Request specific changes while staying at the checkpoint."),
                ("Alternative", "/review branch <name>", "CLI", "Preserve the proposal while exploring a named alternative."),
                ("Inspect", "/status", "CLI", "Inspect the full collaboration state before deciding."),
            ]
        )
    elif state.get("artifacts"):
        profile = "Grounded Artifact Work"
        unsummarized = [artifact for artifact in state["artifacts"] if not artifact.get("summary")]
        latest_checkpoint = state.get("checkpoints", [])[-1] if state.get("checkpoints") else None
        approved_checkpoint = latest_approved_checkpoint(state)
        facts.extend(
            [
                ("Current need", latest_task_need(state, "")),
                ("Grounded", f"{len(state['artifacts'])} artifact(s) · {len(unsummarized)} awaiting summary"),
                ("Latest activity", latest_activity_fact(state)),
            ]
        )
        if unsummarized:
            rows.append(("Next", "/summarize", "CLI", "Read newly grounded artifacts before planning or generation."))
        elif latest_checkpoint and latest_checkpoint.get("status") == "pending":
            rows.append(("Next", "/review approve", "CLI", "Resolve the pending checkpoint before generating a draft."))
        elif approved_checkpoint and not any(
            draft.get("checkpoint_id") == approved_checkpoint.get("id")
            for draft in state.get("drafts", []) or []
        ):
            rows.append(("Next", "/generate-draft", "CLI", "Generate from the latest approved checkpoint and artifact summaries."))
        else:
            rows.append(("Next", "/plan", "CLI", "Create the next review checkpoint from grounded artifact state."))
        rows.extend(
            [
                ("Alternative", "/ground <paths...>", "CLI", "Add more files or folders when current evidence is incomplete."),
                ("Alternative", "/decision <text>", "CLI", "Record a constraint or choice before planning."),
                ("Inspect", "/status", "CLI", "Inspect artifacts, checkpoints, and decisions."),
            ]
        )
    else:
        profile = "Getting Started"
        facts.extend(
            [
                ("Current need", latest_task_need(state, "")),
                ("Next goal", "choose a workflow or bind the first grounding source"),
            ]
        )
        rows.extend(
            [
                ("Next", "/start", "CLI", "Set the collaboration intent and operating mode."),
                ("Alternative", "/literature-review <topic>", "Literature", "Start directly with a Literature-review research question."),
                ("Alternative", "/observe-gephi <graph-file>", "Gephi", "Start directly with a graph-analysis workflow."),
                ("Alternative", "/ground <paths...>", "CLI", "Start directly from local artifacts."),
            ]
        )

    common: list[HelpRow] = (
        [
            ("Reference", "/help all", "Reference", "Show every available command."),
            ("Exit", "/quit", "Exit", "Save and exit."),
        ]
        if profile == "Gephi / Graph Work"
        else [
            ("Inspect", "/status", "CLI", "Show current collaboration state."),
            ("Inspect", "/export", "CLI", "Export the collaboration trace."),
            ("Reference", "/help all", "Reference", "Show every available command."),
            ("Exit", "/quit", "Exit", "Save and exit."),
        ]
    )
    seen = {row[1] for row in rows}
    rows.extend(row for row in common if row[1] not in seen)
    return profile, facts, rows


def prioritized_help_rows(rows: list[tuple[str, ...]]) -> list[HelpRow]:
    if rows and all(len(row) == 4 for row in rows):
        return [(row[0], row[1], row[2], concise_help_why(row[3])) for row in rows]
    recommended_commands = {
        "/literature-next",
        "/literature-followup <request>",
        "/gephi-context",
        "/gephi-history",
        "/review approve",
    }
    prioritized: list[HelpRow] = []
    for index, (command, use, why) in enumerate(rows):
        priority = "Next" if index == 0 else "Alternative" if index < 3 or command in recommended_commands else "Inspect"
        if command in {"/help all", "/quit"}:
            priority = "Reference" if command == "/help all" else "Exit"
        prioritized.append((priority, command, use, concise_help_why(why)))
    return prioritized


def command_help(state: dict[str, Any] | None = None, args: list[str] | None = None) -> None:
    args = args or []
    if not any(arg in {"all", "--all", "full", "--full"} for arg in args):
        profile, facts, rows = smart_help_rows(state)
        if RICH_AVAILABLE:
            command_table = Table(show_header=True, header_style="bold magenta", box=None, pad_edge=False)
            command_table.add_column("Priority", width=13)
            command_table.add_column("Command", style="bold", overflow="fold")
            command_table.add_column("Why", overflow="fold")
            for priority, command, _use, why in prioritized_help_rows(rows):
                style = "bold green" if priority == "Next" else "cyan" if priority == "Alternative" else "dim" if priority in {"Reference", "Exit"} else ""
                command_table.add_row(priority, command, why, style=style)
            if facts:
                fact_table = Table(show_header=False, box=None, pad_edge=False)
                fact_table.add_column("Field", style="bold cyan", width=12)
                fact_table.add_column("Value", overflow="fold")
                for key, value in facts:
                    fact_table.add_row(key, value)
                group = Table.grid(expand=True)
                group.add_row(fact_table)
                group.add_row("")
                group.add_row(command_table)
                console.print(Panel(group, title=f"Recommended Next Commands · {profile}", border_style="cyan"))
            else:
                console.print(Panel(command_table, title=f"Recommended Next Commands · {profile}", border_style="cyan"))
        else:
            print(f"Recommended next commands - {profile}")
            for key, value in facts:
                print(f"- {key}: {value}")
            print("Commands:")
            for priority, command, _use, why in prioritized_help_rows(rows):
                print(f"- {priority}: {command} {why}")
        return

    help_text = """
Commands:
  /start                      Start the guided setup
  /intent [value]             Choose or set intent
  /ground <paths...>          Bind files or folders as grounding artifacts
  /summarize [paths...]       Summarize grounded artifact contents
  /mode [auto]                Edit collaboration grammar or auto-recommend it
  /plan                       Generate a decision-centric checkpoint
  /generate-draft [note]      Generate a draft after checkpoint approval
  /observe-gephi <graph-file> [note] Open Gephi with background live capture
  /gephi-context [json]       Checkpoint and summarize current Gephi state
  /gephi-history [json]       Show dataset-scoped Gephi context history
  /gephi-analyze <request> [--output md] Checkpoint and analyze live/final Gephi grounding
  /gephi-layout <request>     Apply and verify a live Gephi layout and its parameters
  /gephi-visualization-seed <n> Reproduce a registered visualization preset
  /gephi-appearance <request> Apply or undo verified node/edge coloring in live Gephi
  /gephi-grounding [list|set ...] Inspect or correct Gephi grounding
  /literature-review <topic>  Start a literature review workflow from chat
  /literature-folder [folder] [topic] Start from an existing folder of PDFs
  /literature-queries         Show or edit generated search queries
  /literature-search [n]      Start a background observed Scholar search episode
  /literature-reading-queue   List papers ready to reopen/read
  /literature-open [papers...] Reopen one or more captured paper/PDF URLs
  /literature-download [paper] [folder] Download a captured direct-PDF URL
  /literature-send-to-zotero [papers...] Import PDFs into Zotero
  /literature-install-zotero-bridge [profile] Install the live Zotero bridge plugin
  /literature-clean-zotero-temp Remove old Zotero SQLite temp-copy folders
  /literature-zotero-collections [--db path] List Zotero local DB collections
  /literature-import-zotero-db [collection] Import Zotero local DB papers
  /literature-observe-zotero-live [collection] Start background Zotero reading observation
  /literature-observe-zotero <file> Open Zotero and monitor export before/after
  /literature-observe-pdf [paper|pdf|folder] Choose/download local PDF and monitor saved annotations
  /literature-import-zotero <file> Import Zotero BibTeX/CSV/JSON export
  /literature-import-pdf-annotations <pdf|folder> [paper] Import saved PDF annotations
  /literature-add-paper <title|fields> Add/update a paper manually
  /literature-mark <paper> <status> [reason] Mark cite/maybe/reject/read/unread
  /literature-citations       Reopen the annotated-paper citation-range selector
  /literature-grounding [list|set ...] Inspect or correct annotation grounding
  /literature-note <paper> <note> Add a paper note
  /literature-next            Recommend the next app/workflow step
  /literature-followup <request> Use app read-back/highlights to refine the next search/conversation
  /literature-adapt-search    Add adaptive next-search queries from cite/reject patterns
  /literature-synthesis [request] [--include-papers P001,P002] [--exclude-papers P003] [--writer auto|llm|deterministic] [--writer-model name] [--style pandoc|apa|ieee|acm|chi|file.csl] [--format markdown,latex,docx|all] [--bibliography existing.bib] [--citation-command cite|citep|citet|autocite] [--output file] [--force]
                                             Write audited academic synthesis from selected grounding
  /literature-revise <comments and requirements>
                                             Revise the latest grounded Related Work as a new version
  /literature-artifact [request] [--output md]  Alias for /literature-synthesis
  /literature-context [json]  Checkpoint live episodes and summarize review state
  /decision <text>            Record a manual decision
  /checkpoint [title]         Create a manual checkpoint
  /review approve             Approve the latest checkpoint
  /review revise <note>       Request a revision at the latest checkpoint
  /review branch <name>       Branch from the latest checkpoint
  /branch [name] [summary]    List or create alternatives
  /compare <a> <b>            Compare branch summaries
  /status                     Show current collaboration state
  /export [file.md]           Export markdown trace
  /reset [yes]                Reset collaboration state
  /help                       Show this help
  /quit                       Save and exit
"""
    if RICH_AVAILABLE:
        console.print(Panel(help_text.strip(), title="Commands", border_style="cyan"))
    else:
        print(help_text)


def suggest_cli_command(name: str, candidates: list[str]) -> str:
    """Return one conservative typo suggestion, preferring documented names."""
    documented = sorted(
        candidate
        for candidate in candidates
        if "-" in candidate
        or candidate
        in {
            "start",
            "status",
            "export",
            "reset",
            "help",
            "quit",
            "checkpoint",
            "decision",
        }
    )
    matches = difflib.get_close_matches(name, documented, n=1, cutoff=0.78)
    return matches[0] if matches else ""


def dispatch(state: dict[str, Any], command: Command) -> bool:
    if not command.name:
        return True
    if command.name in {"quit", "exit", "q"}:
        return False
    handlers = {
        "start": lambda: command_start(state),
        "intent": lambda: command_intent(state, command.args),
        "ground": lambda: command_ground(state, command.args),
        "summarize": lambda: command_summarize(state, command.args),
        "mode": lambda: command_mode(state, command.args),
        "plan": lambda: command_plan(state),
        "generate-draft": lambda: command_generate_draft(state, command.args),
        "draft": lambda: command_generate_draft(state, command.args),
        "observe-gephi": lambda: command_observe_gephi(state, command.args),
        "observegephi": lambda: command_observe_gephi(state, command.args),
        "gephi-context": lambda: command_gephi_context(state, command.args),
        "gephicontext": lambda: command_gephi_context(state, command.args),
        "gephi-history": lambda: command_gephi_history(state, command.args),
        "gephihistory": lambda: command_gephi_history(state, command.args),
        "gephi-analyze": lambda: command_gephi_analyze(state, command.args),
        "gephianalyze": lambda: command_gephi_analyze(state, command.args),
        "gephi-layout": lambda: command_gephi_layout(state, command.args),
        "gephilayout": lambda: command_gephi_layout(state, command.args),
        "gephi-visualization-seed": lambda: command_gephi_visualization_seed(state, command.args),
        "gephivisualizationseed": lambda: command_gephi_visualization_seed(state, command.args),
        "gephi-appearance": lambda: command_gephi_appearance(state, command.args),
        "gephiappearance": lambda: command_gephi_appearance(state, command.args),
        "gephi-grounding": lambda: command_gephi_grounding(state, command.args),
        "gephigrounding": lambda: command_gephi_grounding(state, command.args),
        "literature-review": lambda: command_literature_review(state, command.args),
        "literaturereview": lambda: command_literature_review(state, command.args),
        "lit-review": lambda: command_literature_review(state, command.args),
        "litreview": lambda: command_literature_review(state, command.args),
        "literature-folder": lambda: command_literature_folder(state, command.args),
        "literaturefolder": lambda: command_literature_folder(state, command.args),
        "lit-folder": lambda: command_literature_folder(state, command.args),
        "litfolder": lambda: command_literature_folder(state, command.args),
        "literature-grounding": lambda: command_literature_grounding(state, command.args),
        "literaturegrounding": lambda: command_literature_grounding(state, command.args),
        "lit-grounding": lambda: command_literature_grounding(state, command.args),
        "literature-search": lambda: command_literature_search(state, command.args),
        "literaturesearch": lambda: command_literature_search(state, command.args),
        "lit-search": lambda: command_literature_search(state, command.args),
        "litsearch": lambda: command_literature_search(state, command.args),
        "literature-queries": lambda: command_literature_queries(state, command.args),
        "literaturequeries": lambda: command_literature_queries(state, command.args),
        "lit-queries": lambda: command_literature_queries(state, command.args),
        "litqueries": lambda: command_literature_queries(state, command.args),
        "literature-reading-queue": lambda: command_literature_reading_queue(state, command.args),
        "literaturereadingqueue": lambda: command_literature_reading_queue(state, command.args),
        "lit-reading-queue": lambda: command_literature_reading_queue(state, command.args),
        "litqueue": lambda: command_literature_reading_queue(state, command.args),
        "literature-open": lambda: command_literature_open_paper(state, command.args),
        "literatureopen": lambda: command_literature_open_paper(state, command.args),
        "lit-open": lambda: command_literature_open_paper(state, command.args),
        "litopen": lambda: command_literature_open_paper(state, command.args),
        "literature-download": lambda: command_literature_download_paper(state, command.args),
        "literaturedownload": lambda: command_literature_download_paper(state, command.args),
        "lit-download": lambda: command_literature_download_paper(state, command.args),
        "litdownload": lambda: command_literature_download_paper(state, command.args),
        "literature-send-to-zotero": lambda: command_literature_send_to_zotero(state, command.args),
        "literaturesendtozotero": lambda: command_literature_send_to_zotero(state, command.args),
        "lit-send-to-zotero": lambda: command_literature_send_to_zotero(state, command.args),
        "litsendtozotero": lambda: command_literature_send_to_zotero(state, command.args),
        "literature-install-zotero-bridge": lambda: command_literature_install_zotero_bridge(state, command.args),
        "literatureinstallzoterobridge": lambda: command_literature_install_zotero_bridge(state, command.args),
        "lit-install-zotero-bridge": lambda: command_literature_install_zotero_bridge(state, command.args),
        "litinstallzoterobridge": lambda: command_literature_install_zotero_bridge(state, command.args),
        "literature-clean-zotero-temp": lambda: command_literature_clean_zotero_temp(state, command.args),
        "literaturecleanzoterotemp": lambda: command_literature_clean_zotero_temp(state, command.args),
        "lit-clean-zotero-temp": lambda: command_literature_clean_zotero_temp(state, command.args),
        "litcleanzoterotemp": lambda: command_literature_clean_zotero_temp(state, command.args),
        "literature-zotero-collections": lambda: command_literature_zotero_collections(state, command.args),
        "literaturezoterocollections": lambda: command_literature_zotero_collections(state, command.args),
        "lit-zotero-collections": lambda: command_literature_zotero_collections(state, command.args),
        "litzoterocollections": lambda: command_literature_zotero_collections(state, command.args),
        "literature-import-zotero-db": lambda: command_literature_import_zotero_db(state, command.args),
        "literatureimportzoterodb": lambda: command_literature_import_zotero_db(state, command.args),
        "lit-import-zotero-db": lambda: command_literature_import_zotero_db(state, command.args),
        "litimportzoterodb": lambda: command_literature_import_zotero_db(state, command.args),
        "literature-observe-zotero-live": lambda: command_literature_observe_zotero_live(state, command.args),
        "literatureobservezoterolive": lambda: command_literature_observe_zotero_live(state, command.args),
        "lit-observe-zotero-live": lambda: command_literature_observe_zotero_live(state, command.args),
        "litobservezoterolive": lambda: command_literature_observe_zotero_live(state, command.args),
        "literature-observe-zotero": lambda: command_literature_observe_zotero(state, command.args),
        "literatureobservezotero": lambda: command_literature_observe_zotero(state, command.args),
        "lit-observe-zotero": lambda: command_literature_observe_zotero(state, command.args),
        "litobservezotero": lambda: command_literature_observe_zotero(state, command.args),
        "literature-observe-pdf": lambda: command_literature_observe_pdf(state, command.args),
        "literatureobservepdf": lambda: command_literature_observe_pdf(state, command.args),
        "lit-observe-pdf": lambda: command_literature_observe_pdf(state, command.args),
        "litobservepdf": lambda: command_literature_observe_pdf(state, command.args),
        "literature-import-zotero": lambda: command_literature_import_zotero(state, command.args),
        "literatureimportzotero": lambda: command_literature_import_zotero(state, command.args),
        "lit-import-zotero": lambda: command_literature_import_zotero(state, command.args),
        "litimportzotero": lambda: command_literature_import_zotero(state, command.args),
        "literature-import-pdf-annotations": lambda: command_literature_import_pdf_annotations(state, command.args),
        "literatureimportpdfannotations": lambda: command_literature_import_pdf_annotations(state, command.args),
        "lit-import-pdf": lambda: command_literature_import_pdf_annotations(state, command.args),
        "litimportpdf": lambda: command_literature_import_pdf_annotations(state, command.args),
        "literature-add-paper": lambda: command_literature_add_paper(state, command.args),
        "literatureaddpaper": lambda: command_literature_add_paper(state, command.args),
        "lit-add": lambda: command_literature_add_paper(state, command.args),
        "litadd": lambda: command_literature_add_paper(state, command.args),
        "literature-mark": lambda: command_literature_mark(state, command.args),
        "literaturemark": lambda: command_literature_mark(state, command.args),
        "lit-mark": lambda: command_literature_mark(state, command.args),
        "litmark": lambda: command_literature_mark(state, command.args),
        "literature-citations": lambda: command_literature_citations(state, command.args),
        "literaturecitations": lambda: command_literature_citations(state, command.args),
        "lit-citations": lambda: command_literature_citations(state, command.args),
        "litcitations": lambda: command_literature_citations(state, command.args),
        "literature-note": lambda: command_literature_note(state, command.args),
        "literaturenote": lambda: command_literature_note(state, command.args),
        "lit-note": lambda: command_literature_note(state, command.args),
        "litnote": lambda: command_literature_note(state, command.args),
        "literature-next": lambda: command_literature_next(state, command.args),
        "literaturenext": lambda: command_literature_next(state, command.args),
        "lit-next": lambda: command_literature_next(state, command.args),
        "litnext": lambda: command_literature_next(state, command.args),
        "literature-synthesis": lambda: command_literature_synthesis(state, command.args),
        "literaturesynthesis": lambda: command_literature_synthesis(state, command.args),
        "lit-synthesis": lambda: command_literature_synthesis(state, command.args),
        "litsynthesis": lambda: command_literature_synthesis(state, command.args),
        "literature-revise": lambda: command_literature_revise(state, command.args),
        "literaturerevise": lambda: command_literature_revise(state, command.args),
        "lit-revise": lambda: command_literature_revise(state, command.args),
        "litrevise": lambda: command_literature_revise(state, command.args),
        "literature-adapt-search": lambda: command_literature_adapt_search(state, command.args),
        "literatureadaptsearch": lambda: command_literature_adapt_search(state, command.args),
        "lit-adapt-search": lambda: command_literature_adapt_search(state, command.args),
        "litadaptsearch": lambda: command_literature_adapt_search(state, command.args),
        "literature-followup": lambda: command_literature_followup(state, command.args),
        "literaturefollowup": lambda: command_literature_followup(state, command.args),
        "lit-followup": lambda: command_literature_followup(state, command.args),
        "litfollowup": lambda: command_literature_followup(state, command.args),
        "literature-artifact": lambda: command_literature_artifact(state, command.args),
        "literatureartifact": lambda: command_literature_artifact(state, command.args),
        "lit-artifact": lambda: command_literature_artifact(state, command.args),
        "litartifact": lambda: command_literature_artifact(state, command.args),
        "literature-context": lambda: command_literature_context(state, command.args),
        "literaturecontext": lambda: command_literature_context(state, command.args),
        "lit-context": lambda: command_literature_context(state, command.args),
        "litcontext": lambda: command_literature_context(state, command.args),
        "decision": lambda: command_decision(state, command.args),
        "checkpoint": lambda: command_checkpoint(state, command.args),
        "review": lambda: command_review(state, command.args),
        "branch": lambda: command_branch(state, command.args),
        "compare": lambda: command_compare(state, command.args),
        "status": lambda: command_status(state),
        "export": lambda: command_export(state, command.args),
        "reset": lambda: command_reset(state, command.args),
        "help": lambda: command_help(state, command.args),
    }
    handler = handlers.get(command.name)
    if not handler:
        suggestion = suggest_cli_command(command.name, list(handlers))
        if suggestion:
            print(
                f"Unknown command: /{command.name}. "
                f"Did you mean /{suggestion}?"
            )
        else:
            print(f"Unknown command: /{command.name}. Try /help.")
        return True
    handler()
    save_state(state)
    return True


def report_gephi_lifecycle_notifications(
    state: dict[str, Any],
    notifications: list[dict[str, Any]] | None = None,
) -> bool:
    handled = False
    finalized_session_ids: set[str] = set()
    pending = state.get("pending_gephi_transition") or {}
    for notification in (
        consume_gephi_lifecycle_notifications()
        if notifications is None
        else notifications
    ):
        notification_type = str(notification.get("type") or "")
        if notification_type == "gephi_import_ready":
            handled = True
            dataset = gephi_display_text(notification.get("dataset") or "Gephi graph")
            nodes = int(notification.get("node_count") or 0)
            edges = int(notification.get("edge_count") or 0)
            lines = [
                f"Dataset: {dataset}",
                f"Graph: {nodes} nodes · {edges} edges",
                "Status: Ready",
                "Actions: Selection, layout, and appearance available",
            ]
            body = "\n".join(lines)
            if RICH_AVAILABLE:
                console.print(
                    Panel(
                        body,
                        title="Gephi Graph Ready",
                        border_style="green",
                    )
                )
            else:
                print("Gephi Graph Ready")
                print(body)
            log_event(
                state,
                "gephi-import-ready",
                f"Gephi graph ready for {dataset}: {nodes} nodes, {edges} edges",
            )
            continue
        if notification_type == "gephi_transfer_completed":
            handled = True
            status = str(notification.get("status") or "completed")
            reference = gephi_display_text(notification.get("reference_dataset") or "prior session")
            dataset = gephi_display_text(notification.get("dataset") or "current dataset")
            components = notification.get("components") or []
            lines = [f"Reference: {reference}", f"Target: {dataset}"]
            for component in components:
                label = str(component.get("label") or component.get("operation") or "Step")
                component_status = str(component.get("status") or "unknown")
                lines.append(f"{label}: {component_status}")
                if component.get("detail"):
                    lines.append(f"  {component['detail']}")
            body = "\n".join(lines)
            if RICH_AVAILABLE:
                console.print(
                    Panel(
                        body,
                        title="Historical Gephi Transfer",
                        border_style="green" if status == "verified" else "yellow",
                    )
                )
            else:
                print("Historical Gephi Transfer")
                print(body)
            log_event(
                state,
                "gephi-transfer-completed",
                f"{reference} to {dataset}: {status}",
            )
            continue
        if notification_type != "gephi_session_finalized":
            continue
        handled = True
        dataset = gephi_display_text(notification.get("dataset") or notification.get("session_id") or "Gephi")
        reason = notification.get("reason") or "app_closed"
        session_id = str(notification.get("session_id") or "")
        finalized_session_ids.add(session_id)
        summary = notification.get("summary") or {}
        summary_parts = []
        for key, singular in (
            ("layout_episodes", "layout sequence"),
            ("appearance_episodes", "appearance sequence"),
            ("selection_episodes", "selection"),
            ("analysis_turns", "analysis turn"),
        ):
            count = int(summary.get(key) or 0)
            if count:
                summary_parts.append(
                    f"{count} {singular}{'' if count == 1 else 's'}"
                )
        detail = " · ".join(summary_parts) or "session evidence captured"
        print(f"{dataset} exploration saved · {detail}.")
        transition_waiting = str(pending.get("from_session_id") or "") == session_id
        if not transition_waiting:
            case_role = str(notification.get("case_role") or "")
            if case_role == "university_a":
                print(
                    "Next: Explore Stanford using this setup, or analyze the saved Harvard evidence."
                )
            elif case_role == "university_b":
                print(
                    "Next: Compare Harvard and Stanford, or analyze the saved Stanford evidence."
                )
            else:
                print("Next: Analyze the saved graph evidence, or open another dataset.")
        log_event(
            state,
            "gephi-session-finalized",
            f"Automatically finalized {notification.get('session_id', '')}: {reason}",
        )
    if pending and str(pending.get("from_session_id") or "") in finalized_session_ids:
        state["pending_gephi_transition"] = None
        save_state(state)
        target_label = gephi_display_text(pending.get("target_label") or "the next dataset")
        print(f"Opening {target_label} with the finalized history...")
        command_observe_gephi(
            state,
            [str(value) for value in pending.get("args") or []],
            skip_confirmation=True,
        )
        handled = True
    if handled:
        save_state(state)
    return handled


def report_literature_episode_updates(state: dict[str, Any]) -> bool:
    with _LITERATURE_RUNTIME_LOCK:
        handled = False
        for notification in consume_literature_notifications():
            message = str(notification.get("message") or "")
            if not message:
                continue
            if message.startswith("Zotero checkpoint synchronized ") or message == (
                "Zotero evidence synchronization is temporarily unavailable."
            ):
                # Consume checkpoint messages queued by older versions without
                # replaying them when the user returns to the CLI.
                continue
            handled = True
            print(message)
            log_event(state, "literature-episode-update", message)
        review = read_review_state()
        if review:
            for message in reconcile_literature_episodes(
                state,
                review,
                stream_output=True,
            ):
                handled = True
                print(message)
                log_event(state, "literature-episode-update", message)
            if process_pending_search_close_reading_followups(state, review):
                handled = True
            if process_pending_zotero_judgment_followups(state, review):
                handled = True
        if handled:
            save_state(state)
        return handled


def literature_notifications_pending() -> bool:
    if not LIT_REVIEW_NOTIFICATIONS.exists():
        return False
    try:
        payload = json.loads(LIT_REVIEW_NOTIFICATIONS.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return bool(payload) if isinstance(payload, list) else False


def literature_cli_update_ready() -> bool:
    if literature_notifications_pending():
        return True
    review = read_review_state()
    if not review:
        return False
    if literature_search_processing_ready(review):
        return True
    return any(
        isinstance(episode, dict)
        and str(episode.get("kind") or "") == "zotero_reading"
        and str(episode.get("status") or "") == "finalized"
        and any(
            str(episode.get(key) or "") == "pending"
            for key in (
                "annotation_checkpoint_status",
                "annotation_color_semantics_status",
                "judgment_followup_status",
            )
        )
        for episode in review.get("episodes", []) or []
    ) or any(
        isinstance(episode, dict)
        and str(episode.get("kind") or "") == "search"
        and str(episode.get("status") or "") == "finalized"
        and str(episode.get("close_reading_followup_status") or "") == "pending"
        for episode in review.get("episodes", []) or []
    )


def checkpoint_literature_lifecycle_silently(
    state: dict[str, Any],
    review: dict[str, Any],
) -> None:
    """Persist live read-back without repeatedly repainting the idle prompt."""
    with _LITERATURE_RUNTIME_LOCK:
        messages = reconcile_literature_episodes(state, review)
        for message in messages:
            queue_literature_notification(
                {
                    "type": "literature_episode_update",
                    "review_id": review.get("review_id"),
                    "message": message,
                    "displayed_realtime": False,
                }
            )
        if messages:
            save_state(state)


def literature_search_processing_ready(review: dict[str, Any]) -> bool:
    """Return true once per episode as soon as the observed browser closes."""
    for episode in active_literature_episodes(review, "search"):
        if episode.get("processing_notice_shown_at"):
            continue
        session_path = Path(str(episode.get("session_path") or ""))
        completion_path = Path(str(episode.get("completion_path") or ""))
        if completion_path.exists():
            return True
        if session_path.exists() and any(
            str(event.get("type") or "")
            in {"literature_search_finish_requested", "closed"}
            for event in read_jsonl(session_path)
        ):
            return True
    return False


def mark_literature_search_processing_notice(review: dict[str, Any]) -> None:
    for episode in active_literature_episodes(review, "search"):
        if episode.get("processing_notice_shown_at"):
            continue
        session_path = Path(str(episode.get("session_path") or ""))
        completion_path = Path(str(episode.get("completion_path") or ""))
        browser_closed = completion_path.exists() or (
            session_path.exists()
            and any(
                str(event.get("type") or "")
                in {"literature_search_finish_requested", "closed"}
                for event in read_jsonl(session_path)
            )
        )
        if browser_closed:
            episode["processing_notice_shown_at"] = now()
    write_review_state(review)


def prepare_cli_lifecycle_updates(state: dict[str, Any]) -> bool:
    """Checkpoint quiet app activity and report whether the composer must pause."""
    review = read_review_state()
    if review and literature_search_processing_ready(review):
        return True
    if review and literature_lifecycle_work_ready(review):
        checkpoint_literature_lifecycle_silently(state, review)
    return bool(
        literature_cli_update_ready()
        or gephi_lifecycle_notifications_pending()
    )


def process_cli_lifecycle_updates(state: dict[str, Any]) -> bool:
    """Render completed external-app work while the input composer is suspended."""
    handled = False
    review = read_review_state()
    if review and literature_search_processing_ready(review):
        print(
            "Finishing literature search: processing selected papers "
            "and preparing local PDFs..."
        )
        mark_literature_search_processing_notice(review)
        while True:
            current_review = read_review_state()
            if not current_review or literature_lifecycle_work_ready(current_review):
                break
            time.sleep(0.25)
        handled = report_literature_episode_updates(state) or handled
        review = read_review_state()
    if review and literature_lifecycle_work_ready(review):
        checkpoint_literature_lifecycle_silently(state, review)
    if literature_cli_update_ready():
        handled = report_literature_episode_updates(state) or handled
    if gephi_lifecycle_notifications_pending():
        handled = report_gephi_lifecycle_notifications(state) or handled
    return handled


def read_cli_input_with_lifecycle(
    state: dict[str, Any],
    prompt: str | None = None,
) -> str:
    """Wait for a command while foregrounding completed app episodes immediately."""
    if input_box_available():
        message = str(prompt).strip() if prompt is not None else None
        try:
            return _run_input_box(
                state=state,
                message=message,
                lifecycle=True,
            )
        except (EOFError, KeyboardInterrupt):
            raise
        except Exception as error:
            print(
                "Interactive input box unavailable "
                f"({error}); using standard terminal input."
            )
    dynamic_prompt = prompt is None
    current_prompt = cli_prompt(state) if dynamic_prompt else str(prompt)
    if not interactive_available():
        return input(current_prompt)
    sys.stdout.write(current_prompt)
    sys.stdout.flush()
    windows_console_input = windows_console_polling_available()
    windows_line_buffer: list[str] = []
    windows_input: dict[str, Any] | None = None
    windows_input_ready: threading.Event | None = None
    if platform_key() == "windows" and not windows_console_input:
        windows_input = {}
        windows_input_ready = threading.Event()

        def read_windows_line() -> None:
            try:
                windows_input["line"] = sys.stdin.readline()
            except (EOFError, OSError) as error:
                windows_input["error"] = error
            finally:
                windows_input_ready.set()

        threading.Thread(target=read_windows_line, daemon=True).start()
    while True:
        review = read_review_state()
        windows_command_in_progress = bool(
            windows_console_input and windows_line_buffer
        )
        if (
            review
            and not windows_command_in_progress
            and literature_search_processing_ready(review)
        ):
            sys.stdout.write("\r\033[2K")
            sys.stdout.flush()
            print(
                "Finishing literature search: processing selected papers "
                "and preparing local PDFs..."
            )
            mark_literature_search_processing_notice(review)
            while True:
                current_review = read_review_state()
                if not current_review or literature_lifecycle_work_ready(current_review):
                    break
                time.sleep(0.25)
            report_literature_episode_updates(state)
            current_prompt = cli_prompt(state) if dynamic_prompt else current_prompt
            sys.stdout.write(current_prompt)
            sys.stdout.flush()
            continue
        if review and literature_lifecycle_work_ready(review):
            # Zotero emits many incremental events while the user reads. Keep
            # those checkpoints continuous and silent; only lifecycle messages
            # queued by reconciliation should clear and redraw the prompt.
            checkpoint_literature_lifecycle_silently(state, review)
        if literature_cli_update_ready() and not windows_command_in_progress:
            # The terminal is in canonical input mode, so no foreground read is
            # active here. Clear the idle prompt before rendering progress or a
            # Zotero citation follow-up, then redraw it afterwards.
            sys.stdout.write("\r\033[2K")
            sys.stdout.flush()
            report_literature_episode_updates(state)
            current_prompt = cli_prompt(state) if dynamic_prompt else current_prompt
            sys.stdout.write(current_prompt)
            sys.stdout.flush()
        if gephi_lifecycle_notifications_pending():
            sys.stdout.write("\r\033[2K")
            sys.stdout.flush()
            report_gephi_lifecycle_notifications(state)
            current_prompt = cli_prompt(state) if dynamic_prompt else current_prompt
            sys.stdout.write(current_prompt)
            sys.stdout.flush()
        if windows_console_input:
            if not _WINDOWS_CONSOLE.kbhit():
                time.sleep(0.05)
                continue
            char = _WINDOWS_CONSOLE.getwch()
            if char in {"\x00", "\xe0"}:
                # Consume the second byte of an extended key. Top-level command
                # history is intentionally left to the terminal host.
                _WINDOWS_CONSOLE.getwch()
                continue
            if char in {"\r", "\n"}:
                sys.stdout.write("\n")
                sys.stdout.flush()
                return "".join(windows_line_buffer)
            if char == "\x03":
                raise KeyboardInterrupt
            if char == "\x1a" and not windows_line_buffer:
                raise EOFError
            if char in {"\b", "\x7f"}:
                if windows_line_buffer:
                    windows_line_buffer.pop()
                    sys.stdout.write("\b \b")
                    sys.stdout.flush()
                continue
            if char.isprintable() or char == "\t":
                windows_line_buffer.append(char)
                sys.stdout.write(char)
                sys.stdout.flush()
            continue
        if windows_input_ready is not None:
            if not windows_input_ready.wait(0.25):
                continue
            if windows_input and windows_input.get("error"):
                raise EOFError
            line = str((windows_input or {}).get("line") or "")
            if line == "":
                raise EOFError
            return line.rstrip("\r\n")
        try:
            readable, _, _ = select.select([sys.stdin], [], [], 0.25)
        except (OSError, ValueError):
            return sys.stdin.readline()
        if not readable:
            continue
        line = sys.stdin.readline()
        if line == "":
            raise EOFError
        return line.rstrip("\r\n")


def literature_lifecycle_work_ready(review: dict[str, Any]) -> bool:
    for episode in active_literature_episodes(review, "search"):
        completion_path = Path(str(episode.get("completion_path") or ""))
        if completion_path.exists():
            return True
        try:
            started_at = datetime.fromisoformat(str(episode.get("started_at") or ""))
        except ValueError:
            started_at = datetime.now()
        if (
            datetime.now() - started_at > timedelta(seconds=8)
            and not process_id_running(episode.get("worker_pid"))
        ):
            return True
    for episode in active_literature_episodes(review, "zotero_reading"):
        cursor = episode.get("cursor") or {}
        event_path = Path(str(cursor.get("path") or live_bridge_paths()["events"]))
        offset = int(cursor.get("offset") or 0)
        if event_path.exists() and event_path.stat().st_size > offset:
            return True
        try:
            started_at = datetime.fromisoformat(str(episode.get("started_at") or ""))
            last_activity = datetime.fromisoformat(
                str(episode.get("last_activity_at") or episode.get("started_at") or "")
            )
        except ValueError:
            started_at = last_activity = datetime.now()
        if datetime.now() - started_at > timedelta(seconds=8) and not zotero_app_running():
            return True
        if (
            episode.get("status") == "active"
            and datetime.now() - last_activity >= timedelta(minutes=15)
        ):
            return True
    return False


def start_literature_lifecycle_watcher(state: dict[str, Any]) -> None:
    global _LITERATURE_WATCHER_STARTED
    with _LITERATURE_RUNTIME_LOCK:
        if _LITERATURE_WATCHER_STARTED:
            return
        _LITERATURE_WATCHER_STARTED = True

    def watch() -> None:
        while True:
            time.sleep(0.75)
            try:
                review = read_review_state()
                if not review or not literature_lifecycle_work_ready(review):
                    continue
                with _LITERATURE_RUNTIME_LOCK:
                    current_review = read_review_state()
                    if not current_review:
                        continue
                    messages = reconcile_literature_episodes(state, current_review)
                    for message in messages:
                        queue_literature_notification(
                            {
                                "type": "literature_episode_update",
                                "review_id": current_review.get("review_id"),
                                "message": message,
                                "displayed_realtime": False,
                            }
                        )
                    if messages:
                        save_state(state)
            except Exception as error:
                queue_literature_notification(
                    {
                        "type": "literature_watcher_error",
                        "message": f"Literature lifecycle watcher recovered from: {error}",
                        "displayed_realtime": False,
                    }
                )

    threading.Thread(
        target=watch,
        name="literature-lifecycle-watcher",
        daemon=True,
    ).start()


def main() -> None:
    state = load_state()
    reconcile_active_gephi_session()
    start_gephi_lifecycle_watcher()
    # Interactive terminals poll lifecycle state while waiting at the prompt,
    # which lets browser/Zotero completion render immediately. Keep the
    # persistent watcher for redirected/non-interactive runs.
    if not interactive_available():
        start_literature_lifecycle_watcher(state)
    print_header()
    print("Type a request naturally, or use /help for commands.")
    print(f"State file: {STATE_FILE}")
    while True:
        idle_started_at = now()
        idle_before_logs = active_case_session_logs()
        idle_output = io.StringIO()
        terminal = sys.stdout
        try:
            with contextlib.redirect_stdout(TurnOutputTee(terminal, idle_output)):
                report_gephi_lifecycle_notifications(state)
                report_literature_episode_updates(state)
                raw = read_cli_input_with_lifecycle(state)
        except (EOFError, KeyboardInterrupt):
            print()
            break
        finally:
            idle_after_logs = active_case_session_logs()
            lifecycle_message = idle_assistant_output(idle_output.getvalue())
            if lifecycle_message:
                record_case_chat_turn(
                    user_text="",
                    assistant_text=lifecycle_message,
                    started_at=idle_started_at,
                    before=idle_before_logs,
                    after=idle_after_logs,
                    allow_finalized=True,
                    case_hint=case_hint_for_cli_text(state, lifecycle_message),
                )
        raw = raw.strip()
        if not raw:
            continue
        if raw.lower() in {"exit", "quit", "q"}:
            break
        turn_started_at = now()
        before_logs = active_case_session_logs()
        captured_output = io.StringIO()
        continue_running = True
        terminal = sys.stdout
        try:
            with contextlib.redirect_stdout(TurnOutputTee(terminal, captured_output)):
                if raw.startswith("/"):
                    with _LITERATURE_RUNTIME_LOCK:
                        continue_running = dispatch(state, parse_command(raw))
                else:
                    with _LITERATURE_RUNTIME_LOCK:
                        handle_natural_prompt(state, raw)
                        save_state(state)
        finally:
            after_logs = active_case_session_logs()
            record_case_chat_turn(
                user_text=raw,
                assistant_text=captured_output.getvalue(),
                started_at=turn_started_at,
                before=before_logs,
                after=after_logs,
                case_hint=case_hint_for_cli_text(state, raw),
            )
        if not continue_running:
            break
    save_state(state)
    print("State saved.")


if __name__ == "__main__":
    main()
