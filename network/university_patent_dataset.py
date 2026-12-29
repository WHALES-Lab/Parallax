"""Prepare university paper-to-patent networks for the Gephi case study.

Large source data stays under .project_cli. Retrieval, sampling, joins, and
graph generation remain separate so a bounded pilot cannot be mistaken for a
full dataset.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.local_llm import load_project_env


OPENALEX_API = "https://api.openalex.org"
PATENTSVIEW_API = (
    "https://search.patentsview.org/api/v1/patent/us_patent_citation/"
)
RELIANCE_URL = (
    "https://zenodo.org/records/21493744/files/"
    "pcs_oa_uspto.csv?download=1"
)
CPC_SNAPSHOT_URL = (
    "https://zenodo.org/api/records/14170964/files/"
    "g_cpc_current.zip/content"
)
CPC_SNAPSHOT_MD5 = "032577df5e1faccdf3da0ff61b6370dc"
CPC_SNAPSHOT_DOI = "10.5281/zenodo.14170964"
PATENT_CITATION_SNAPSHOT_URL = (
    "https://zenodo.org/records/15783125/files/"
    "g_us_patent_citation.tsv.zip?download=1"
)
PATENT_CITATION_SNAPSHOT_MD5 = "8adcdfebadad98169faea57c29c9a51f"
PATENT_CITATION_SNAPSHOT_DOI = "10.5281/zenodo.15783125"
DEFAULT_ROOT = Path(".project_cli/datasets/university_patent")
USER_AGENT = "collab-gephi-university-patent/0.1"

SCHOOLS = {
    "harvard": {
        "name": "Harvard University",
        "openalex_id": "I136199984",
        "ror": "https://ror.org/03vek6s52",
    },
    "mit": {
        "name": "Massachusetts Institute of Technology",
        "openalex_id": "I63966007",
        "ror": "https://ror.org/042nb2s44",
    },
    "stanford": {
        "name": "Stanford University",
        "openalex_id": "I97018004",
        "ror": "https://ror.org/00f54p054",
    },
    "cmu": {
        "name": "Carnegie Mellon University",
        "openalex_id": "I74973139",
        "ror": "https://ror.org/05x2bcf33",
    },
}

WORK_SELECT = ",".join(
    [
        "id",
        "doi",
        "display_name",
        "publication_year",
        "publication_date",
        "type",
        "cited_by_count",
        "citation_normalized_percentile",
        "cited_by_percentile_year",
        "primary_topic",
        "authorships",
    ]
)

PAPER_COLUMNS = [
    "school",
    "school_name",
    "openalex_id",
    "doi",
    "title",
    "publication_year",
    "publication_date",
    "work_type",
    "cited_by_count",
    "citation_normalized_percentile",
    "is_top_10_percent",
    "is_top_1_percent",
    "year_percentile_min",
    "year_percentile_max",
    "topic_id",
    "topic",
    "subfield",
    "field",
    "domain",
    "first_author_match",
    "last_author_match",
    "both_match",
    "matched_institution_ids",
    "matched_authors",
]

SAMPLE_PAPER_COLUMNS = [*PAPER_COLUMNS, "referenced_works"]

MULTIPLEX_EDGE_COLUMNS = [
    "source",
    "target",
    "source_type",
    "target_type",
    "edge_type",
    "weight",
    "citation_category",
    "citation_date",
    "reference_type",
    "confidence",
    "where_found",
    "source_dataset",
]

CITATION_ONLY_PATENT_COLUMNS = [
    "patent_id",
    "patent_number",
    "cpc",
    "primary_cpc_group",
    "cpc_section",
    "target_paper_count",
]

OVERVIEW_NODE_COLUMNS = [
    "id",
    "label",
    "node_type",
    "hover_label",
    "school",
    "classification",
    "topic_id",
    "cpc_group",
    "semantic_group",
    "domain",
    "cpc_section",
    "label_priority",
    "fractional_weight",
    "raw_link_count",
    "paper_count",
    "patent_count",
]

OPENALEX_DOMAIN_COLORS = {
    # Science topics use darker, saturated colors. CPC groups use a brighter
    # palette below, so the two semantic vocabularies remain distinguishable
    # even when similarly hued categories appear near one another.
    "Health Sciences": "#B2182B",
    "Life Sciences": "#007A3D",
    "Physical Sciences": "#0057A6",
    "Social Sciences": "#7A3E9D",
    "Unknown": "#9CA3AF",
}

CPC_SECTION_COLORS = {
    "A": "#E6A700",
    "B": "#00A6D2",
    "C": "#D64F8B",
    "D": "#9A6324",
    "E": "#6B7280",
    "F": "#8AAE22",
    "G": "#2D6CDF",
    "H": "#F05A28",
    "Y": "#6C5CE7",
    "Unknown": "#9CA3AF",
}

CPC_SECTION_LABELS = {
    "A": "Human necessities",
    "B": "Operations; transport",
    "C": "Chemistry; metallurgy",
    "D": "Textiles; paper",
    "E": "Fixed constructions",
    "F": "Mechanical engineering",
    "G": "Physics",
    "H": "Electricity",
    "Y": "Emerging technologies",
}

EDGE_RELATION_COLORS = {
    "paper_paper": "#1D6FA5",
    "patent_paper": "#4B5563",
    "patent_patent": "#C65D16",
}

EDGE_RELATION_OPACITY = {
    "paper_paper": 0.56,
    "patent_paper": 0.72,
    "patent_patent": 0.52,
}

OVERVIEW_EDGE_COLUMNS = [
    "source",
    "target",
    "edge_type",
    "fractional_weight",
    "relation_normalized_weight",
    "raw_link_count",
    "paper_count",
    "patent_count",
]

BOUNDED_COLUMN_LAYOUT = {
    "strategy": "bounded_column_regions",
    "left_partition": "paper_or_science",
    "right_partition": "patent_or_technology",
    "cross_relation_influence": False,
    "overview_intra_partition_layout": "deterministic_force_directed",
    "overview_semantic_bands": True,
    "overview_collision_aware": True,
    "overview_collision_clearance": 6.0,
    "raw_intra_partition_layout": "deterministic_force_or_grouped_grid",
}

OPENALEX_DOMAIN_ORDER = [
    "Health Sciences",
    "Life Sciences",
    "Physical Sciences",
    "Social Sciences",
    "Unknown",
]

CPC_SECTION_ORDER = ["A", "B", "C", "D", "E", "F", "G", "H", "Y", "Unknown"]

SEMANTIC_BAND_COLLISION_CLEARANCE = 6.0
SEMANTIC_BAND_PACKING_DENSITY = 0.52
OVERVIEW_NODE_SIZE_MIN = 50.0
OVERVIEW_NODE_SIZE_MAX = 120.0


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def count_label(count: int, singular: str) -> str:
    return f"{count:,} {singular if count == 1 else singular + 's'}"


def normalized_raw_citation_count(raw_count: float, maximum: float) -> float:
    return math.log1p(max(0.0, raw_count)) / max(
        math.log1p(max(0.0, maximum)), 1e-9
    )


def stable_fraction(value: str, salt: str) -> float:
    digest = hashlib.sha256(f"{salt}:{value}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64 - 1)


def semantic_color(group: str, palette: dict[str, str]) -> dict[str, str]:
    value = palette.get(group, palette.get("Unknown", "#6B7280")).lstrip("#")
    return {
        "r": str(int(value[0:2], 16)),
        "g": str(int(value[2:4], 16)),
        "b": str(int(value[4:6], 16)),
        "a": "0.94",
    }


def display_label(value: Any, maximum: int = 64) -> str:
    label = " ".join(str(value or "").split())
    if len(label) <= maximum:
        return label
    return label[: maximum - 3].rstrip() + "..."


def dominant_value(values: Iterable[Any]) -> str:
    counts = Counter(str(value).strip() for value in values if str(value).strip())
    if not counts:
        return "Unknown"
    return min(counts, key=lambda value: (-counts[value], value))


def bounded_force_positions(
    node_ids: Iterable[str],
    edges: Iterable[dict[str, Any]],
    bounds: tuple[float, float, float, float],
) -> dict[str, tuple[float, float]]:
    """Lay out one induced subgraph inside fixed rectangular bounds."""
    identifiers = sorted({str(value) for value in node_ids})
    if not identifiers:
        return {}
    x_min, x_max, y_min, y_max = bounds
    if len(identifiers) == 1:
        return {
            identifiers[0]: ((x_min + x_max) / 2.0, (y_min + y_max) / 2.0)
        }

    index = {identifier: offset for offset, identifier in enumerate(identifiers)}
    positions = [
        [
            -0.88 + 1.76 * stable_fraction(identifier, "x"),
            -0.88 + 1.76 * stable_fraction(identifier, "y"),
        ]
        for identifier in identifiers
    ]
    pair_weights: defaultdict[tuple[int, int], float] = defaultdict(float)
    for edge in edges:
        source = index.get(str(edge.get("source") or ""))
        target = index.get(str(edge.get("target") or ""))
        if source is None or target is None or source == target:
            continue
        pair = (source, target) if source < target else (target, source)
        try:
            weight = float(
                edge.get("fractional_weight")
                or edge.get("weight")
                or edge.get("raw_link_count")
                or 1.0
            )
        except (TypeError, ValueError):
            weight = 1.0
        pair_weights[pair] += max(weight, 1e-9)

    weighted_pairs = list(pair_weights.items())
    maximum_log_weight = max(
        (math.log1p(weight) for _, weight in weighted_pairs), default=1.0
    )
    ideal_distance = math.sqrt(4.0 / len(identifiers))
    temperature = 0.16
    iterations = 110 if len(identifiers) <= 120 else 85
    for _ in range(iterations):
        displacement = [[0.0, 0.0] for _ in identifiers]
        for left in range(len(identifiers)):
            for right in range(left + 1, len(identifiers)):
                dx = positions[left][0] - positions[right][0]
                dy = positions[left][1] - positions[right][1]
                distance = max(math.hypot(dx, dy), 1e-4)
                force = 0.55 * ideal_distance * ideal_distance / distance
                move_x = dx / distance * force
                move_y = dy / distance * force
                displacement[left][0] += move_x
                displacement[left][1] += move_y
                displacement[right][0] -= move_x
                displacement[right][1] -= move_y
        for (source, target), weight in weighted_pairs:
            dx = positions[source][0] - positions[target][0]
            dy = positions[source][1] - positions[target][1]
            distance = max(math.hypot(dx, dy), 1e-4)
            normalized = math.log1p(weight) / max(maximum_log_weight, 1e-9)
            force = distance * distance / ideal_distance * (0.35 + normalized)
            move_x = dx / distance * force
            move_y = dy / distance * force
            displacement[source][0] -= move_x
            displacement[source][1] -= move_y
            displacement[target][0] += move_x
            displacement[target][1] += move_y
        for offset, (dx, dy) in enumerate(displacement):
            dx -= positions[offset][0] * 0.08
            dy -= positions[offset][1] * 0.08
            distance = max(math.hypot(dx, dy), 1e-9)
            scale = min(distance, temperature) / distance
            positions[offset][0] += dx * scale
            positions[offset][1] += dy * scale
        center_x = sum(position[0] for position in positions) / len(positions)
        center_y = sum(position[1] for position in positions) / len(positions)
        for position in positions:
            position[0] -= center_x
            position[1] -= center_y
        maximum_extent = max(
            max(abs(position[0]), abs(position[1])) for position in positions
        )
        if maximum_extent > 1e-9:
            normalization = 0.90 / maximum_extent
            for position in positions:
                position[0] *= normalization
                position[1] *= normalization
        temperature *= 0.955

    x_padding = (x_max - x_min) * 0.04
    y_padding = (y_max - y_min) * 0.04
    usable_x = x_max - x_min - 2.0 * x_padding
    usable_y = y_max - y_min - 2.0 * y_padding
    return {
        identifier: (
            x_min + x_padding + (position[0] + 1.0) * usable_x / 2.0,
            y_min + y_padding + (position[1] + 1.0) * usable_y / 2.0,
        )
        for identifier, position in zip(identifiers, positions)
    }


def bounded_region_positions(
    node_ids: Iterable[str],
    edges: Iterable[dict[str, Any]],
    bounds: tuple[float, float, float, float],
    *,
    group_keys: dict[str, str] | None = None,
    force_limit: int = 400,
) -> dict[str, tuple[float, float]]:
    identifiers = sorted({str(value) for value in node_ids})
    edge_rows = list(edges)
    if len(identifiers) <= force_limit:
        return bounded_force_positions(identifiers, edge_rows, bounds)
    node_set = set(identifiers)
    degree: Counter[str] = Counter()
    for edge in edge_rows:
        source = str(edge.get("source") or "")
        target = str(edge.get("target") or "")
        if source in node_set and target in node_set:
            degree[source] += 1
            degree[target] += 1
    groups = group_keys or {}
    ordered = sorted(
        identifiers,
        key=lambda identifier: (
            str(groups.get(identifier) or "Unknown"),
            -degree[identifier],
            identifier,
        ),
    )
    x_min, x_max, y_min, y_max = bounds
    width = x_max - x_min
    columns = max(2, min(len(ordered), int(max(width, 1.0) / 10.0)))
    rows = math.ceil(len(ordered) / columns)
    x_padding = width * 0.035
    y_padding = (y_max - y_min) * 0.025
    positions: dict[str, tuple[float, float]] = {}
    for offset, identifier in enumerate(ordered):
        row = offset // columns
        column = offset % columns
        if row % 2:
            column = columns - column - 1
        x = x_min + x_padding + column * (width - 2.0 * x_padding) / max(columns - 1, 1)
        y = y_min + y_padding + row * (y_max - y_min - 2.0 * y_padding) / max(rows - 1, 1)
        positions[identifier] = (x, y)
    return positions


def circle_shelf_layout(
    node_ids: Iterable[str],
    node_radii: dict[str, float],
    width: float,
    *,
    clearance: float = SEMANTIC_BAND_COLLISION_CLEARANCE,
) -> tuple[dict[str, tuple[float, float]], float]:
    """Pack circles into deterministic rows using local top-left coordinates."""
    usable_width = max(width - 2.0 * clearance, 1.0)
    ordered = sorted(
        {str(value) for value in node_ids},
        key=lambda identifier: (-node_radii[identifier], identifier),
    )
    rows: list[list[str]] = []
    current: list[str] = []
    used_width = 0.0
    for identifier in ordered:
        diameter = 2.0 * node_radii[identifier]
        added_width = diameter + (clearance if current else 0.0)
        if current and used_width + added_width > usable_width:
            rows.append(current)
            current = []
            used_width = 0.0
            added_width = diameter
        current.append(identifier)
        used_width += added_width
    if current:
        rows.append(current)

    positions: dict[str, tuple[float, float]] = {}
    y_cursor = clearance
    for row in rows:
        row_radius = max(node_radii[identifier] for identifier in row)
        x_cursor = clearance
        for identifier in row:
            radius = node_radii[identifier]
            positions[identifier] = (x_cursor + radius, y_cursor + row_radius)
            x_cursor += 2.0 * radius + clearance
        y_cursor += 2.0 * row_radius + clearance
    return positions, y_cursor


def semantic_band_positions(
    node_ids: Iterable[str],
    edges: Iterable[dict[str, Any]],
    bounds: tuple[float, float, float, float],
    group_keys: dict[str, str],
    group_order: Iterable[str],
    *,
    node_radii: dict[str, float] | None = None,
    collision_clearance: float = SEMANTIC_BAND_COLLISION_CLEARANCE,
) -> dict[str, tuple[float, float]]:
    identifiers = sorted({str(value) for value in node_ids})
    if not identifiers:
        return {}
    edge_rows = list(edges)
    ordered_groups = [
        group
        for group in group_order
        if any(group_keys.get(identifier, "Unknown") == group for identifier in identifiers)
    ]
    remaining = sorted(
        {
            group_keys.get(identifier, "Unknown")
            for identifier in identifiers
        }
        - set(ordered_groups)
    )
    ordered_groups.extend(remaining)
    grouped = {
        group: [
            identifier
            for identifier in identifiers
            if group_keys.get(identifier, "Unknown") == group
        ]
        for group in ordered_groups
    }
    x_min, x_max, y_min, y_max = bounds
    gap = min(26.0, (y_max - y_min) * 0.012)
    radii = {
        identifier: max(
            1.0,
            float((node_radii or {}).get(identifier, 4.0)),
        )
        for identifier in identifiers
    }
    available_height = max(
        y_max - y_min - gap * max(len(ordered_groups) - 1, 0),
        float(len(ordered_groups)),
    )
    minimum_heights = {
        group: max(
            2.0 * max((radii[identifier] for identifier in grouped[group]), default=1.0)
            + 2.0 * collision_clearance,
            circle_shelf_layout(
                grouped[group],
                radii,
                x_max - x_min,
                clearance=collision_clearance,
            )[1],
        )
        for group in ordered_groups
    }
    required_height = sum(minimum_heights.values())
    extra_height = max(0.0, available_height - required_height)
    area_units = {
        group: max(
            1.0,
            sum(math.pi * radii[identifier] ** 2 for identifier in grouped[group]),
        )
        for group in ordered_groups
    }
    total_area_units = sum(area_units.values()) or 1.0
    if required_height > available_height:
        scale = available_height / max(required_height, 1e-9)
        heights = {
            group: minimum_heights[group] * scale for group in ordered_groups
        }
    else:
        heights = {
            group: minimum_heights[group]
            + extra_height * area_units[group] / total_area_units
            for group in ordered_groups
        }
    positions: dict[str, tuple[float, float]] = {}
    cursor = y_max
    for group in ordered_groups:
        height = heights[group]
        band_min = cursor - height
        if len(grouped[group]) > 180:
            local_positions, _ = circle_shelf_layout(
                grouped[group],
                radii,
                x_max - x_min,
                clearance=collision_clearance,
            )
            positions.update(
                {
                    identifier: (x_min + x, cursor - y)
                    for identifier, (x, y) in local_positions.items()
                }
            )
        else:
            band_positions = bounded_force_positions(
                grouped[group],
                edge_rows,
                (x_min, x_max, band_min, cursor),
            )
            positions.update(
                resolve_circle_collisions(
                    band_positions,
                    radii,
                    (x_min, x_max, band_min, cursor),
                    clearance=collision_clearance,
                )
            )
        cursor = band_min - gap
    return positions


def resolve_circle_collisions(
    positions: dict[str, tuple[float, float]],
    node_radii: dict[str, float],
    bounds: tuple[float, float, float, float],
    *,
    clearance: float = SEMANTIC_BAND_COLLISION_CLEARANCE,
    iterations: int = 240,
) -> dict[str, tuple[float, float]]:
    """Deterministically separate rendered node circles inside one band."""
    identifiers = sorted(positions)
    if not identifiers:
        return {}
    x_min, x_max, y_min, y_max = bounds
    mutable = {
        identifier: [float(positions[identifier][0]), float(positions[identifier][1])]
        for identifier in identifiers
    }
    radii = {
        identifier: max(1.0, float(node_radii.get(identifier, 1.0)))
        for identifier in identifiers
    }

    def clamp(identifier: str) -> None:
        radius = radii[identifier]
        mutable[identifier][0] = min(
            max(mutable[identifier][0], x_min + radius),
            x_max - radius,
        )
        mutable[identifier][1] = min(
            max(mutable[identifier][1], y_min + radius),
            y_max - radius,
        )

    for identifier in identifiers:
        clamp(identifier)
    for _ in range(iterations):
        maximum_overlap = 0.0
        for left_index, left in enumerate(identifiers):
            for right in identifiers[left_index + 1 :]:
                dx = mutable[right][0] - mutable[left][0]
                dy = mutable[right][1] - mutable[left][1]
                distance = math.hypot(dx, dy)
                minimum_distance = radii[left] + radii[right] + clearance
                overlap = minimum_distance - distance
                if overlap <= 0.0:
                    continue
                maximum_overlap = max(maximum_overlap, overlap)
                if distance <= 1e-9:
                    angle = 2.0 * math.pi * stable_fraction(
                        f"{left}:{right}", "collision"
                    )
                    unit_x, unit_y = math.cos(angle), math.sin(angle)
                else:
                    unit_x, unit_y = dx / distance, dy / distance
                move = overlap / 2.0 + 0.01
                mutable[left][0] -= unit_x * move
                mutable[left][1] -= unit_y * move
                mutable[right][0] += unit_x * move
                mutable[right][1] += unit_y * move
                clamp(left)
                clamp(right)
        if maximum_overlap < 0.05:
            break
    return {
        identifier: (mutable[identifier][0], mutable[identifier][1])
        for identifier in identifiers
    }


def collision_aware_semantic_height(
    rows: Iterable[dict[str, Any]],
    node_radii: dict[str, float],
    width: float,
    *,
    clearance: float = SEMANTIC_BAND_COLLISION_CLEARANCE,
) -> float:
    grouped: defaultdict[str, list[str]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("semantic_group") or "Unknown")].append(
            str(row["id"])
        )
    required = 0.0
    for identifiers in grouped.values():
        required += max(
            2.0 * max((node_radii[identifier] for identifier in identifiers), default=1.0)
            + 2.0 * clearance,
            circle_shelf_layout(
                identifiers,
                node_radii,
                width,
                clearance=clearance,
            )[1],
        )
    required += 26.0 * max(len(grouped) - 1, 0)
    return required * 1.08


def compact_openalex_id(value: Any, prefix: str = "") -> str:
    text = str(value or "").strip().rstrip("/")
    if not text:
        return ""
    text = text.rsplit("/", 1)[-1]
    return f"{prefix}{text}" if prefix and text.isdigit() else text


def normalize_patent_id(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value or "").strip().lower())


def patent_number_key(value: Any) -> str:
    raw = str(value or "").strip().lower()
    parts = [re.sub(r"[^a-z0-9]", "", item) for item in raw.split("-") if item]
    if len(parts) >= 2 and parts[0] == "us":
        return parts[1]
    compact = normalize_patent_id(raw)
    if compact.startswith("us"):
        compact = compact[2:]
    return re.sub(r"(?:a\d?|b\d?|e\d?|h\d?|p\d?|s\d?)$", "", compact)


def nested_name(value: Any) -> str:
    return str(value.get("display_name") or "") if isinstance(value, dict) else ""


def school_filter(school: dict[str, str], start_year: int, end_year: int) -> str:
    return ",".join(
        [
            f"institutions.id:{school['openalex_id']}",
            f"from_publication_date:{start_year}-01-01",
            f"to_publication_date:{end_year}-12-31",
        ]
    )


class OpenAlexError(RuntimeError):
    pass


class OpenAlexClient:
    def __init__(self, api_key: str = "", timeout: int = 45) -> None:
        self.api_key = api_key.strip()
        self.timeout = timeout
        self.cost_usd = 0.0
        self.calls = 0

    def get(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
        query = dict(params)
        if self.api_key:
            query["api_key"] = self.api_key
        url = f"{OPENALEX_API}/{endpoint.lstrip('/')}?{urllib.parse.urlencode(query)}"
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                self.calls += 1
                self.cost_usd += float(payload.get("meta", {}).get("cost_usd") or 0)
                return payload
            except urllib.error.HTTPError as error:
                if error.code in {429, 500, 502, 503, 504} and attempt < 3:
                    delay = float(error.headers.get("Retry-After") or 2**attempt)
                    time.sleep(min(30.0, max(0.5, delay)))
                    continue
                detail = error.read().decode("utf-8", "replace")[:500]
                raise OpenAlexError(f"OpenAlex HTTP {error.code}: {detail}") from error
            except urllib.error.URLError as error:
                if attempt < 3:
                    time.sleep(2**attempt)
                    continue
                raise OpenAlexError(f"OpenAlex unavailable: {error.reason}") from error
        raise OpenAlexError("OpenAlex request failed")

    def count(self, filters: str) -> int:
        data = self.get("works", {"filter": filters, "per_page": 1, "select": "id"})
        return int(data.get("meta", {}).get("count") or 0)

    def sample(self, filters: str, size: int, seed: int) -> list[dict[str, Any]]:
        size = max(1, min(10_000, size))
        results: list[dict[str, Any]] = []
        for page in range(1, math.ceil(size / 100) + 1):
            data = self.get(
                "works",
                {
                    "filter": filters,
                    "sample": size,
                    "seed": seed,
                    "per_page": 100,
                    "page": page,
                    "select": WORK_SELECT,
                },
            )
            results.extend(data.get("results") or [])
            if len(results) >= size or not data.get("results"):
                break
        return results[:size]

    def iter_works(
        self,
        filters: str,
        *,
        sort: str = "",
        max_records: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        cursor = "*"
        emitted = 0
        while cursor:
            params: dict[str, Any] = {
                "filter": filters,
                "per_page": 100,
                "cursor": cursor,
                "select": WORK_SELECT,
            }
            if sort:
                params["sort"] = sort
            data = self.get("works", params)
            rows = data.get("results") or []
            if not rows:
                break
            for row in rows:
                yield row
                emitted += 1
                if max_records is not None and emitted >= max_records:
                    return
            cursor = str(data.get("meta", {}).get("next_cursor") or "")

    def works_page(
        self,
        filters: str,
        cursor: str,
        *,
        sort: str = "",
    ) -> tuple[list[dict[str, Any]], str]:
        params: dict[str, Any] = {
            "filter": filters,
            "per_page": 100,
            "cursor": cursor,
            "select": WORK_SELECT,
        }
        if sort:
            params["sort"] = sort
        data = self.get("works", params)
        return (
            list(data.get("results") or []),
            str(data.get("meta", {}).get("next_cursor") or ""),
        )

    def references_for(self, work_ids: Iterable[str]) -> dict[str, list[str]]:
        references: dict[str, list[str]] = {}
        normalized_ids = sorted(
            {
                compact_openalex_id(value, "W")
                for value in work_ids
                if compact_openalex_id(value, "W")
            }
        )
        for start in range(0, len(normalized_ids), 100):
            batch = normalized_ids[start : start + 100]
            data = self.get(
                "works",
                {
                    "filter": "openalex:" + "|".join(batch),
                    "per_page": 100,
                    "select": "id,referenced_works",
                },
            )
            for work in data.get("results") or []:
                work_id = compact_openalex_id(work.get("id"), "W")
                references[work_id] = [
                    compact_openalex_id(value, "W")
                    for value in work.get("referenced_works") or []
                    if compact_openalex_id(value, "W")
                ]
        return references


class PatentsViewError(RuntimeError):
    pass


class PatentsViewClient:
    def __init__(
        self,
        api_key: str,
        *,
        endpoint: str = PATENTSVIEW_API,
        timeout: int = 60,
    ) -> None:
        self.api_key = api_key.strip()
        self.endpoint = endpoint
        self.timeout = timeout
        self.calls = 0

    def get(self, params: dict[str, Any]) -> dict[str, Any]:
        if not self.api_key:
            raise PatentsViewError(
                "PATENTSVIEW_API_KEY is required for live patent citations."
            )
        query = urllib.parse.urlencode(
            {
                key: json.dumps(value, separators=(",", ":"))
                for key, value in params.items()
            }
        )
        request = urllib.request.Request(
            f"{self.endpoint}?{query}",
            headers={
                "User-Agent": USER_AGENT,
                "X-Api-Key": self.api_key,
            },
        )
        for attempt in range(4):
            try:
                with urllib.request.urlopen(
                    request, timeout=self.timeout
                ) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                self.calls += 1
                return payload
            except urllib.error.HTTPError as error:
                if error.code in {429, 500, 502, 503, 504} and attempt < 3:
                    delay = float(error.headers.get("Retry-After") or 2**attempt)
                    time.sleep(min(30.0, max(1.5, delay)))
                    continue
                detail = error.read().decode("utf-8", "replace")[:500]
                raise PatentsViewError(
                    f"PatentsView HTTP {error.code}: {detail}"
                ) from error
            except urllib.error.URLError as error:
                if attempt < 3:
                    time.sleep(2**attempt)
                    continue
                raise PatentsViewError(
                    f"PatentsView unavailable: {error.reason}"
                ) from error
        raise PatentsViewError("PatentsView request failed")

    def induced_citations(
        self,
        patent_number_to_node: dict[str, str],
        *,
        batch_size: int = 40,
    ) -> list[dict[str, Any]]:
        numbers = sorted(patent_number_to_node)
        edges: list[dict[str, Any]] = []
        for start in range(0, len(numbers), batch_size):
            batch = numbers[start : start + batch_size]
            after: list[Any] | None = None
            retrieved = 0
            while True:
                options: dict[str, Any] = {"size": 1000}
                if after is not None:
                    options["after"] = after
                payload = self.get(
                    {
                        "q": {"patent_id": batch},
                        "f": [
                            "patent_id",
                            "citation_patent_id",
                            "citation_category",
                            "citation_date",
                            "citation_sequence",
                        ],
                        "s": [
                            {"patent_id": "asc"},
                            {"citation_sequence": "asc"},
                        ],
                        "o": options,
                    }
                )
                rows = payload.get("us_patent_citations") or []
                for row in rows:
                    source_number = patent_number_key(row.get("patent_id"))
                    target_number = patent_number_key(
                        row.get("citation_patent_id")
                    )
                    if (
                        source_number not in patent_number_to_node
                        or target_number not in patent_number_to_node
                    ):
                        continue
                    edges.append(
                        patent_citation_edge(
                            patent_number_to_node[source_number],
                            patent_number_to_node[target_number],
                            category=str(row.get("citation_category") or ""),
                            citation_date=str(row.get("citation_date") or ""),
                            source_dataset="PatentsView PatentSearch API",
                        )
                    )
                total_hits = int(payload.get("total_hits") or len(rows))
                retrieved += len(rows)
                if not rows or retrieved >= total_hits or len(rows) < 1000:
                    break
                last = rows[-1]
                next_after = [
                    str(last.get("patent_id") or ""),
                    int(last.get("citation_sequence") or 0),
                ]
                if next_after == after or not next_after[0]:
                    raise PatentsViewError(
                        "PatentsView pagination did not advance."
                    )
                after = next_after
                time.sleep(1.4)
        return deduplicate_edges(edges)


def institution_matches(
    institution: dict[str, Any], target_id: str, scope: str
) -> bool:
    if compact_openalex_id(institution.get("id")) == target_id:
        return True
    lineage = {
        compact_openalex_id(item) for item in institution.get("lineage") or []
    }
    return scope == "lineage" and target_id in lineage


def authorship_flags(
    work: dict[str, Any],
    target_id: str,
    *,
    scope: str = "exact",
) -> dict[str, Any]:
    positions: set[str] = set()
    institutions: set[str] = set()
    authors: set[str] = set()
    for authorship in work.get("authorships") or []:
        position = str(authorship.get("author_position") or "").lower()
        if position not in {"first", "last"}:
            continue
        matching = [
            item
            for item in authorship.get("institutions") or []
            if institution_matches(item, target_id, scope)
        ]
        if not matching:
            continue
        positions.add(position)
        institutions.update(compact_openalex_id(item.get("id")) for item in matching)
        author = authorship.get("author") or {}
        if author.get("display_name"):
            authors.add(str(author["display_name"]))
    return {
        "eligible": bool(positions),
        "first_author_match": "first" in positions,
        "last_author_match": "last" in positions,
        "both_match": positions == {"first", "last"},
        "matched_institution_ids": sorted(item for item in institutions if item),
        "matched_authors": sorted(authors),
    }


def paper_record(
    work: dict[str, Any], school_key: str, *, scope: str = "exact"
) -> dict[str, Any] | None:
    school = SCHOOLS[school_key]
    flags = authorship_flags(work, school["openalex_id"], scope=scope)
    if not flags["eligible"]:
        return None
    topic = work.get("primary_topic") or {}
    percentile = work.get("citation_normalized_percentile") or {}
    year_percentile = work.get("cited_by_percentile_year") or {}
    return {
        "school": school_key,
        "school_name": school["name"],
        "openalex_id": compact_openalex_id(work.get("id"), "W"),
        "doi": str(work.get("doi") or ""),
        "title": str(work.get("display_name") or ""),
        "publication_year": work.get("publication_year") or "",
        "publication_date": str(work.get("publication_date") or ""),
        "work_type": str(work.get("type") or ""),
        "cited_by_count": int(work.get("cited_by_count") or 0),
        "citation_normalized_percentile": percentile.get("value"),
        "is_top_10_percent": bool(percentile.get("is_in_top_10_percent")),
        "is_top_1_percent": bool(percentile.get("is_in_top_1_percent")),
        "year_percentile_min": year_percentile.get("min"),
        "year_percentile_max": year_percentile.get("max"),
        "topic_id": compact_openalex_id(topic.get("id")),
        "topic": nested_name(topic),
        "subfield": nested_name(topic.get("subfield")),
        "field": nested_name(topic.get("field")),
        "domain": nested_name(topic.get("domain")),
        **flags,
    }


def impact_sort_key(paper: dict[str, Any]) -> tuple[float, int, str]:
    try:
        normalized = float(paper.get("citation_normalized_percentile"))
    except (TypeError, ValueError):
        normalized = -1.0
    return (
        normalized,
        int(paper.get("cited_by_count") or 0),
        str(paper.get("openalex_id") or ""),
    )


def select_top_fraction(
    papers: list[dict[str, Any]], percent: float
) -> list[dict[str, Any]]:
    if not papers:
        return []
    count = max(1, math.ceil(len(papers) * percent / 100.0))
    return sorted(papers, key=impact_sort_key, reverse=True)[:count]


def scan_reliance(
    path: Path,
    paper_ids: set[str],
    *,
    min_confidence: int = 4,
    applicant_only: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    edges: list[dict[str, Any]] = []
    scanned = 0
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        expected = {"reftype", "confscore", "oaid", "patent", "wherefound"}
        if not expected.issubset(reader.fieldnames or []):
            raise ValueError(
                f"Unexpected Reliance columns: {reader.fieldnames}; "
                f"expected {sorted(expected)}"
            )
        for row in reader:
            scanned += 1
            paper_id = compact_openalex_id(row.get("oaid"), "W")
            if paper_id not in paper_ids:
                continue
            try:
                confidence = int(float(row.get("confscore") or 0))
            except ValueError:
                confidence = 0
            reference_type = str(row.get("reftype") or "").lower()
            if confidence < min_confidence:
                continue
            if applicant_only and reference_type != "app":
                continue
            edges.append(
                {
                    "source": normalize_patent_id(row.get("patent")),
                    "patent_number": patent_number_key(row.get("patent")),
                    "target": paper_id,
                    "patent_id_raw": str(row.get("patent") or ""),
                    "reference_type": reference_type,
                    "confidence": confidence,
                    "where_found": str(row.get("wherefound") or ""),
                }
            )
    return edges, {"rows_scanned": scanned, "rows_matched": len(edges)}


def patent_paper_edge(edge: dict[str, Any]) -> dict[str, Any]:
    return {
        "source": str(edge.get("source") or ""),
        "target": str(edge.get("target") or ""),
        "source_type": "patent",
        "target_type": "paper",
        "edge_type": "patent_paper",
        "weight": 1.0,
        "reference_type": str(edge.get("reference_type") or ""),
        "confidence": edge.get("confidence") or "",
        "where_found": str(edge.get("where_found") or ""),
        "source_dataset": "Reliance on Science",
    }


def paper_citation_edge(source: str, target: str) -> dict[str, Any]:
    return {
        "source": source,
        "target": target,
        "source_type": "paper",
        "target_type": "paper",
        "edge_type": "paper_paper",
        "weight": 1.0,
        "source_dataset": "OpenAlex referenced_works",
    }


def patent_citation_edge(
    source: str,
    target: str,
    *,
    category: str = "",
    citation_date: str = "",
    source_dataset: str = "PatentsView bulk data",
) -> dict[str, Any]:
    return {
        "source": source,
        "target": target,
        "source_type": "patent",
        "target_type": "patent",
        "edge_type": "patent_patent",
        "weight": 1.0,
        "citation_category": category,
        "citation_date": citation_date,
        "source_dataset": source_dataset,
    }


def deduplicate_edges(edges: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: dict[tuple[str, str, str], dict[str, Any]] = {}
    for edge in edges:
        key = (
            str(edge.get("edge_type") or ""),
            str(edge.get("source") or ""),
            str(edge.get("target") or ""),
        )
        if all(key):
            unique.setdefault(key, edge)
    return [unique[key] for key in sorted(unique)]


def build_paper_citation_edges(
    papers: list[dict[str, Any]],
    references: dict[str, list[str]] | None = None,
) -> list[dict[str, Any]]:
    paper_ids = {str(paper.get("openalex_id") or "") for paper in papers}
    edges: list[dict[str, Any]] = []
    for paper in papers:
        source = str(paper.get("openalex_id") or "")
        values = (
            (references or {}).get(source)
            if references is not None
            else json_list(paper.get("referenced_works"))
        ) or []
        for value in values:
            target = compact_openalex_id(value, "W")
            if source in paper_ids and target in paper_ids and source != target:
                edges.append(paper_citation_edge(source, target))
    return deduplicate_edges(edges)


def scan_patent_citations(
    path: Path,
    patent_number_to_node: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    edges: list[dict[str, Any]] = []
    scanned = 0
    with contextlib.ExitStack() as stack:
        if path.suffix.lower() == ".zip":
            package = stack.enter_context(zipfile.ZipFile(path))
            candidates = [
                name
                for name in package.namelist()
                if name.lower().endswith((".tsv", ".csv", ".txt"))
            ]
            if len(candidates) != 1:
                raise ValueError(
                    f"Expected one citation table in {path}, found {candidates}"
                )
            member_name = candidates[0]
            binary_handle = stack.enter_context(package.open(member_name))
            handle = stack.enter_context(
                io.TextIOWrapper(
                    binary_handle,
                    encoding="utf-8",
                    errors="replace",
                    newline="",
                )
            )
            delimiter = (
                "\t"
                if Path(member_name).suffix.lower() in {".tsv", ".txt"}
                else ","
            )
        else:
            handle = stack.enter_context(
                path.open(
                    "r",
                    encoding="utf-8",
                    errors="replace",
                    newline="",
                )
            )
            delimiter = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
        reader = csv.DictReader(handle, delimiter=delimiter)
        fields = set(reader.fieldnames or [])
        source_field = next(
            (
                value
                for value in ["patent_id", "citing_patent_id", "source"]
                if value in fields
            ),
            "",
        )
        target_field = next(
            (
                value
                for value in [
                    "citation_patent_id",
                    "cited_patent_id",
                    "citation_id",
                    "target",
                ]
                if value in fields
            ),
            "",
        )
        if not source_field or not target_field:
            raise ValueError(
                f"Unexpected patent citation columns in {path}: {sorted(fields)}"
            )
        for row in reader:
            scanned += 1
            source_number = patent_number_key(row.get(source_field))
            target_number = patent_number_key(row.get(target_field))
            if (
                source_number not in patent_number_to_node
                or target_number not in patent_number_to_node
            ):
                continue
            edges.append(
                patent_citation_edge(
                    patent_number_to_node[source_number],
                    patent_number_to_node[target_number],
                    category=str(row.get("citation_category") or ""),
                    citation_date=str(row.get("citation_date") or ""),
                )
            )
    result = deduplicate_edges(edges)
    return result, {"rows_scanned": scanned, "rows_matched": len(result)}


def read_cpc_table(path: Path, patent_ids: set[str]) -> dict[str, list[str]]:
    """Return exact CPC groups ordered by their patent-level sequence."""
    mapping: dict[str, dict[str, int]] = defaultdict(dict)
    delimiter = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        fields = set(reader.fieldnames or [])
        patent_field = "patent_id" if "patent_id" in fields else "patent"
        cpc_field = next(
            (
                field
                for field in ["cpc_group", "cpc_subclass", "cpc_class", "cpc_section"]
                if field in fields
            ),
            "",
        )
        if not cpc_field:
            raise ValueError(f"No CPC field found in {path}: {sorted(fields)}")
        for row in reader:
            patent_id = patent_number_key(row.get(patent_field))
            code = normalize_cpc_group(row.get(cpc_field))
            if patent_id not in patent_ids or not code:
                continue
            try:
                sequence = int(row.get("cpc_sequence") or 10**9)
            except (TypeError, ValueError):
                sequence = 10**9
            current = mapping[patent_id].get(code, 10**9)
            mapping[patent_id][code] = min(current, sequence)
    return {
        key: [
            code
            for code, _ in sorted(values.items(), key=lambda item: (item[1], item[0]))
        ]
        for key, values in mapping.items()
    }


def csv_value(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=True, sort_keys=True)
    return value


def write_csv(path: Path, rows: Iterable[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_value(row.get(key, "")) for key in columns})


def read_papers(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in {
            "cited_by_count",
            "citation_normalized_percentile",
            "publication_year",
        }:
            value = row.get(key)
            if value not in {None, ""}:
                try:
                    row[key] = float(value) if "." in str(value) else int(value)
                except ValueError:
                    pass
    return rows


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def json_list(value: Any) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    try:
        parsed = json.loads(str(value or "[]"))
    except json.JSONDecodeError:
        return []
    return [str(item) for item in parsed] if isinstance(parsed, list) else []


def normalize_cpc_group(value: Any) -> str:
    """Normalize a finest-level CPC main group or subgroup symbol."""
    normalized = re.sub(r"\s+", "", str(value or "").strip().upper())
    match = re.match(r"^([A-HY][0-9]{2}[A-Z][0-9]+/[0-9]+)$", normalized)
    return match.group(1) if match else ""


def cpc_subclass(value: Any) -> str:
    """Return the legacy four-character CPC subclass for compatibility."""
    match = re.match(r"^([A-HY][0-9]{2}[A-Z])", str(value or "").upper())
    return match.group(1) if match else ""


def primary_topic(paper: dict[str, Any]) -> tuple[str, str]:
    topic = str(paper.get("topic") or "").strip()
    topic_id = compact_openalex_id(paper.get("topic_id"), "T")
    if topic:
        return topic_id, topic
    return "", "Unknown topic"


def primary_cpc_group(patent: dict[str, Any]) -> str:
    explicit = normalize_cpc_group(patent.get("primary_cpc_group"))
    if explicit:
        return explicit
    return next(
        (
            code
            for value in json_list(patent.get("cpc"))
            if (code := normalize_cpc_group(value))
        ),
        "",
    )


def overview_rows(
    papers: list[dict[str, Any]],
    patents: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    *,
    school: str,
    min_edge_count: int = 1,
    paper_citations: list[dict[str, Any]] | None = None,
    patent_citations: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    paper_by_id = {str(row["openalex_id"]): row for row in papers}
    patent_cpc = {
        str(row["patent_id"]): primary_cpc_group(row) for row in patents
    }
    topic_by_paper = {
        identifier: primary_topic(paper)
        for identifier, paper in paper_by_id.items()
    }
    topic_metadata: dict[str, dict[str, str]] = {}

    def science_node(paper_id: str) -> str:
        topic_id, topic = topic_by_paper.get(paper_id, ("", "Unknown topic"))
        key = topic_id or topic
        node_id = f"science:{key}"
        paper = paper_by_id.get(paper_id, {})
        topic_metadata[node_id] = {
            "topic_id": topic_id,
            "topic": topic,
            "domain": str(paper.get("domain") or "Unknown"),
        }
        return node_id

    science_documents: defaultdict[str, set[str]] = defaultdict(set)
    for paper_id in paper_by_id:
        science_documents[science_node(paper_id)].add(paper_id)
    technology_documents: defaultdict[str, set[str]] = defaultdict(set)
    for patent_id, group in patent_cpc.items():
        if group:
            technology_documents[f"technology:{group}"].add(patent_id)

    aggregates: dict[tuple[str, str, str], dict[str, Any]] = {}
    classified_by_type: Counter[str] = Counter()

    def add_aggregate(
        source: str,
        target: str,
        edge_type: str,
        *,
        fraction: float,
        paper_ids: Iterable[str] = (),
        patent_ids: Iterable[str] = (),
    ) -> None:
        item = aggregates.setdefault(
            (source, target, edge_type),
            {
                "fractional_weight": 0.0,
                "raw_link_count": 0,
                "papers": set(),
                "patents": set(),
            },
        )
        item["fractional_weight"] += fraction
        item["raw_link_count"] += 1
        item["papers"].update(str(value) for value in paper_ids if value)
        item["patents"].update(str(value) for value in patent_ids if value)

    for edge in edges:
        paper = paper_by_id.get(str(edge.get("target") or ""))
        patent_id = str(edge.get("source") or "")
        group = patent_cpc.get(patent_id, "")
        paper_id = str(edge.get("target") or "")
        if not paper or not group:
            continue
        classified_by_type["patent_paper"] += 1
        add_aggregate(
            science_node(paper_id),
            f"technology:{group}",
            "patent_paper",
            fraction=1.0,
            paper_ids=[paper_id],
            patent_ids=[patent_id],
        )

    for edge in paper_citations or []:
        source_paper = paper_by_id.get(str(edge.get("source") or ""))
        target_paper = paper_by_id.get(str(edge.get("target") or ""))
        if not source_paper or not target_paper:
            continue
        classified_by_type["paper_paper"] += 1
        add_aggregate(
            science_node(str(edge["source"])),
            science_node(str(edge["target"])),
            "paper_paper",
            fraction=1.0,
            paper_ids=[str(edge["source"]), str(edge["target"])],
        )

    for edge in patent_citations or []:
        source_id = str(edge.get("source") or "")
        target_id = str(edge.get("target") or "")
        source_group = patent_cpc.get(source_id, "")
        target_group = patent_cpc.get(target_id, "")
        if not source_group or not target_group:
            continue
        classified_by_type["patent_patent"] += 1
        add_aggregate(
            f"technology:{source_group}",
            f"technology:{target_group}",
            "patent_patent",
            fraction=1.0,
            patent_ids=[source_id, target_id],
        )

    overview_edges: list[dict[str, Any]] = []
    retained_by_type: Counter[str] = Counter()
    for (source, target, edge_type), item in sorted(aggregates.items()):
        if item["raw_link_count"] < min_edge_count:
            continue
        retained_by_type[edge_type] += 1
        overview_edges.append(
            {
                "source": source,
                "target": target,
                "edge_type": edge_type,
                "fractional_weight": round(item["fractional_weight"], 6),
                "raw_link_count": item["raw_link_count"],
                "paper_count": len(item["papers"]),
                "patent_count": len(item["patents"]),
            }
        )

    maximum_by_type = {
        edge_type: max(
            float(row["raw_link_count"])
            for row in overview_edges
            if row["edge_type"] == edge_type
        )
        for edge_type in {row["edge_type"] for row in overview_edges}
    }
    for row in overview_edges:
        row["relation_normalized_weight"] = round(
            normalized_raw_citation_count(
                float(row["raw_link_count"]),
                maximum_by_type[row["edge_type"]],
            ),
            6,
        )

    node_stats: dict[str, dict[str, Any]] = {}
    for edge in overview_edges:
        for node_id in [edge["source"], edge["target"]]:
            item = node_stats.setdefault(
                node_id,
                {
                    "fractional_weight": 0.0,
                    "raw_link_count": 0,
                    "papers": set(),
                    "patents": set(),
                },
            )
            item["fractional_weight"] += float(edge["fractional_weight"])
            item["raw_link_count"] += int(edge["raw_link_count"])
        aggregate = aggregates[
            (edge["source"], edge["target"], edge["edge_type"])
        ]
        for node_id in [edge["source"], edge["target"]]:
            node_stats[node_id]["papers"].update(aggregate["papers"])
            node_stats[node_id]["patents"].update(aggregate["patents"])

    nodes: list[dict[str, Any]] = []
    for node_id, item in sorted(node_stats.items()):
        prefix, classification = node_id.split(":", 1)
        metadata = topic_metadata.get(node_id, {})
        label = metadata.get("topic") or classification
        domain = (
            metadata.get("domain")
            or dominant_value(
                paper_by_id[paper_id].get("domain")
                for paper_id in item["papers"]
                if paper_id in paper_by_id
            )
            if prefix == "science"
            else ""
        )
        cpc_section = classification[:1] if prefix == "technology" else ""
        semantic_group = domain if prefix == "science" else cpc_section
        nodes.append(
            {
                "id": node_id,
                "label": label,
                "node_type": (
                    "science_topic" if prefix == "science" else "cpc_group"
                ),
                "hover_label": (
                    f"{label} | OpenAlex topic "
                    f"{metadata.get('topic_id') or classification} | "
                    f"{domain or 'Unknown domain'} | "
                    f"{count_label(len(science_documents[node_id]), 'paper')} | "
                    f"{int(item['raw_link_count']):,} raw citation pairs"
                    if prefix == "science"
                    else (
                        f"CPC {classification} | {cpc_section} - "
                        f"{CPC_SECTION_LABELS.get(cpc_section, 'Unclassified')} | "
                        f"{count_label(len(technology_documents[node_id]), 'patent')} | "
                        f"{int(item['raw_link_count']):,} raw citation pairs"
                    )
                ),
                "school": school,
                "classification": classification,
                "topic_id": metadata.get("topic_id", ""),
                "cpc_group": classification if prefix == "technology" else "",
                "semantic_group": semantic_group or "Unknown",
                "domain": domain,
                "cpc_section": cpc_section,
                "label_priority": 0,
                "fractional_weight": round(item["fractional_weight"], 6),
                "raw_link_count": item["raw_link_count"],
                "paper_count": (
                    len(science_documents[node_id])
                    if prefix == "science"
                    else 0
                ),
                "patent_count": (
                    len(technology_documents[node_id])
                    if prefix == "technology"
                    else 0
                ),
            }
        )
    label_limits = {"science_topic": 8, "cpc_group": 14}
    for node_type, limit in label_limits.items():
        ranked = sorted(
            (row for row in nodes if row["node_type"] == node_type),
            key=lambda row: (
                -float(row["fractional_weight"]),
                str(row["label"]),
            ),
        )
        for row in ranked[:limit]:
            row["label_priority"] = 1
    stats = {
        "raw_edges": (
            len(edges) + len(paper_citations or []) + len(patent_citations or [])
        ),
        "raw_edges_by_type": {
            "patent_paper": len(edges),
            "paper_paper": len(paper_citations or []),
            "patent_patent": len(patent_citations or []),
        },
        "classified_raw_edges": sum(classified_by_type.values()),
        "classified_raw_edges_by_type": dict(classified_by_type),
        "retained_aggregate_edges": len(overview_edges),
        "retained_aggregate_edges_by_type": dict(retained_by_type),
        "science_topic_nodes": sum(
            row["node_type"] == "science_topic" for row in nodes
        ),
        "cpc_group_nodes": sum(
            row["node_type"] == "cpc_group" for row in nodes
        ),
        "minimum_raw_links_per_aggregate_edge": min_edge_count,
        "weighting": (
            "Each paper uses its OpenAlex primary topic and each patent uses "
            "its primary exact CPC group (minimum CPC sequence). Each raw "
            "citation contributes total weight 1."
        ),
        "node_size": (
            "Within-type log-normalized source document count: papers per "
            "OpenAlex topic and patents per exact CPC group."
        ),
        "node_size_range": [OVERVIEW_NODE_SIZE_MIN, OVERVIEW_NODE_SIZE_MAX],
    }
    return nodes, overview_edges, stats


def overview_node_sizes(
    nodes_data: list[dict[str, Any]],
) -> dict[str, float]:
    document_counts = {
        str(row["id"]): max(
            0.0,
            float(
                row.get("paper_count", 0)
                if row.get("node_type") == "science_topic"
                else row.get("patent_count", 0)
            ),
        )
        for row in nodes_data
    }
    maximum_by_type = {
        node_type: max(
            (
                document_counts[str(row["id"])]
                for row in nodes_data
                if row.get("node_type") == node_type
            ),
            default=1.0,
        )
        for node_type in {str(row.get("node_type") or "") for row in nodes_data}
    }
    minimum_by_type = {
        node_type: min(
            (
                document_counts[str(row["id"])]
                for row in nodes_data
                if row.get("node_type") == node_type
                and document_counts[str(row["id"])] > 0
            ),
            default=0.0,
        )
        for node_type in maximum_by_type
    }
    sizes: dict[str, float] = {}
    for row in nodes_data:
        node_id = str(row["id"])
        node_type = str(row.get("node_type") or "")
        count = document_counts[node_id]
        minimum = minimum_by_type[node_type]
        maximum = maximum_by_type[node_type]
        denominator = math.log1p(maximum) - math.log1p(minimum)
        if count <= 0:
            normalized = 0.0
        elif denominator <= 1e-9:
            normalized = 1.0
        else:
            normalized = (math.log1p(count) - math.log1p(minimum)) / denominator
        sizes[node_id] = OVERVIEW_NODE_SIZE_MIN + (
            OVERVIEW_NODE_SIZE_MAX - OVERVIEW_NODE_SIZE_MIN
        ) * min(1.0, max(0.0, normalized))
    return sizes


def write_overview_gexf(
    path: Path,
    nodes_data: list[dict[str, Any]],
    edges_data: list[dict[str, Any]],
) -> None:
    gexf_namespace = "http://gexf.net/1.3"
    viz_namespace = "http://gexf.net/1.3/viz"
    ET.register_namespace("", gexf_namespace)
    ET.register_namespace("viz", viz_namespace)
    root = ET.Element(
        "gexf", {"xmlns": gexf_namespace, "version": "1.3"}
    )
    graph = ET.SubElement(
        root, "graph", {"mode": "static", "defaultedgetype": "directed"}
    )
    node_attrs = ET.SubElement(graph, "attributes", {"class": "node"})
    for args in [
        ("node_type", "node_type", "string"),
        ("hover_label", "hover_label", "string"),
        ("full_title", "full_title", "string"),
        ("authors", "authors", "string"),
        ("label_priority", "label_priority", "integer"),
        ("school", "school", "string"),
        ("classification", "classification", "string"),
        ("topic_id", "openalex_topic_id", "string"),
        ("cpc_group", "cpc_group", "string"),
        ("semantic_group", "semantic_group", "string"),
        ("domain", "openalex_domain", "string"),
        ("cpc_section", "cpc_section", "string"),
        ("fractional_weight", "fractional_weight", "double"),
        ("raw_link_count", "raw_link_count", "integer"),
        ("paper_count", "paper_count", "integer"),
        ("patent_count", "patent_count", "integer"),
    ]:
        add_attribute(node_attrs, *args)
    edge_attrs = ET.SubElement(graph, "attributes", {"class": "edge"})
    for args in [
        ("edge_type", "citation_relation", "string"),
        ("fractional_weight", "fractional_weight", "double"),
        (
            "relation_normalized_weight",
            "relation_normalized_weight",
            "double",
        ),
        ("raw_link_count", "raw_link_count", "integer"),
        ("paper_count", "paper_count", "integer"),
        ("patent_count", "patent_count", "integer"),
    ]:
        add_attribute(edge_attrs, *args)

    nodes_by_type = {
        node_type: sorted(
            (row for row in nodes_data if row["node_type"] == node_type),
            key=lambda row: str(row["label"]),
        )
        for node_type in ["science_topic", "cpc_group"]
    }
    node_sizes = overview_node_sizes(nodes_data)
    column_width = 800.0
    canvas_height = max(
        1600.0,
        10.0 * max((len(rows) for rows in nodes_by_type.values()), default=1),
        *(
            collision_aware_semantic_height(rows, node_sizes, column_width)
            for rows in nodes_by_type.values()
        ),
    )
    positions: dict[str, tuple[float, float]] = {}
    region_bounds = {
        "science_topic": (-1100.0, -300.0, -canvas_height / 2, canvas_height / 2),
        "cpc_group": (300.0, 1100.0, -canvas_height / 2, canvas_height / 2),
    }
    for node_type, rows in nodes_by_type.items():
        group_keys = {
            str(row["id"]): str(row.get("semantic_group") or "Unknown")
            for row in rows
        }
        positions.update(
            semantic_band_positions(
                (str(row["id"]) for row in rows),
                edges_data,
                region_bounds[node_type],
                group_keys,
                OPENALEX_DOMAIN_ORDER
                if node_type == "science_topic"
                else CPC_SECTION_ORDER,
                node_radii=node_sizes,
            )
        )

    nodes = ET.SubElement(graph, "nodes")
    for row in nodes_data:
        node = ET.SubElement(
            nodes,
            "node",
            {"id": str(row["id"]), "label": display_label(row["label"])},
        )
        values = ET.SubElement(node, "attvalues")
        for key in OVERVIEW_NODE_COLUMNS[2:]:
            ET.SubElement(
                values, "attvalue", {"for": key, "value": str(row.get(key, ""))}
            )
        x, y = positions[str(row["id"])]
        ET.SubElement(
            node,
            f"{{{viz_namespace}}}position",
            {"x": str(round(x, 3)), "y": str(round(y, 3)), "z": "0.0"},
        )
        ET.SubElement(
            node,
            f"{{{viz_namespace}}}size",
            {"value": str(round(node_sizes[str(row["id"])], 3))},
        )
        color = semantic_color(
            str(row.get("semantic_group") or "Unknown"),
            OPENALEX_DOMAIN_COLORS
            if row["node_type"] == "science_topic"
            else CPC_SECTION_COLORS,
        )
        ET.SubElement(node, f"{{{viz_namespace}}}color", color)

    relation_max = {
        edge_type: max(
            (
                float(row.get("raw_link_count") or 0.0)
                for row in edges_data
                if str(row.get("edge_type") or "patent_paper") == edge_type
            ),
            default=1.0,
        )
        for edge_type in {str(row.get("edge_type") or "patent_paper") for row in edges_data}
    }
    edge_colors = {
        edge_type: {
            **semantic_color(edge_type, EDGE_RELATION_COLORS),
            "a": str(EDGE_RELATION_OPACITY[edge_type]),
        }
        for edge_type in EDGE_RELATION_COLORS
    }
    edge_thickness = {
        "paper_paper": (0.45, 2.10),
        "patent_paper": (1.00, 5.00),
        "patent_patent": (0.32, 1.45),
    }
    edges = ET.SubElement(graph, "edges")
    for index, row in enumerate(edges_data, start=1):
        edge_type = str(row.get("edge_type") or "patent_paper")
        row["edge_type"] = edge_type
        normalized_weight = float(
            row.get("relation_normalized_weight")
            or normalized_raw_citation_count(
                float(row.get("raw_link_count") or 0.0),
                relation_max.get(edge_type, 1.0),
            )
        )
        row["relation_normalized_weight"] = round(normalized_weight, 6)
        edge = ET.SubElement(
            edges,
            "edge",
            {
                "id": str(index),
                "source": str(row["source"]),
                "target": str(row["target"]),
                "weight": str(round(normalized_weight, 6)),
            },
        )
        values = ET.SubElement(edge, "attvalues")
        for key in OVERVIEW_EDGE_COLUMNS[2:]:
            ET.SubElement(
                values, "attvalue", {"for": key, "value": str(row[key])}
            )
        ET.SubElement(
            edge,
            f"{{{viz_namespace}}}color",
            edge_colors.get(edge_type, edge_colors["patent_paper"]),
        )
        base_thickness, thickness_range = edge_thickness.get(
            edge_type, edge_thickness["patent_paper"]
        )
        ET.SubElement(
            edge,
            f"{{{viz_namespace}}}thickness",
            {
                "value": str(
                    round(
                        base_thickness
                        + thickness_range * math.sqrt(normalized_weight),
                        3,
                    )
                )
            },
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def write_semantic_legend(
    path: Path,
    domains: Iterable[str],
    cpc_sections: Iterable[str],
) -> None:
    domain_items = sorted({value or "Unknown" for value in domains})
    section_items = sorted({value or "Unknown" for value in cpc_sections})
    row_count = max(len(domain_items), len(section_items), 1)
    width = 920
    height = 220 + 28 * row_count
    svg_namespace = "http://www.w3.org/2000/svg"
    ET.register_namespace("", svg_namespace)
    root = ET.Element(
        "svg",
        {
            "xmlns": svg_namespace,
            "width": str(width),
            "height": str(height),
            "viewBox": f"0 0 {width} {height}",
            "role": "img",
            "aria-label": "Science and technology network legend",
        },
    )
    ET.SubElement(
        root,
        "rect",
        {"width": str(width), "height": str(height), "fill": "#FFFFFF"},
    )

    def label(x: int, y: int, value: str, *, size: int = 14, weight: str = "400") -> None:
        element = ET.SubElement(
            root,
            "text",
            {
                "x": str(x),
                "y": str(y),
                "font-family": "Arial, sans-serif",
                "font-size": str(size),
                "font-weight": weight,
                "fill": "#202124",
            },
        )
        element.text = value

    label(28, 34, "Semantic visual encoding", size=20, weight="700")
    label(28, 66, "SCIENCE FIELDS (LEFT) - OpenAlex domain", weight="700")
    label(482, 66, "TECHNOLOGY (RIGHT) - CPC section", weight="700")
    for index, domain in enumerate(domain_items):
        y = 96 + index * 28
        ET.SubElement(
            root,
            "circle",
            {"cx": "38", "cy": str(y - 5), "r": "8", "fill": OPENALEX_DOMAIN_COLORS.get(domain, OPENALEX_DOMAIN_COLORS["Unknown"])},
        )
        label(56, y, domain)
    for index, section in enumerate(section_items):
        y = 96 + index * 28
        ET.SubElement(
            root,
            "circle",
            {"cx": "492", "cy": str(y - 5), "r": "8", "fill": CPC_SECTION_COLORS.get(section, CPC_SECTION_COLORS["Unknown"])},
        )
        description = CPC_SECTION_LABELS.get(section, "Unclassified")
        label(510, y, f"{section} - {description}")
    size_y = 124 + row_count * 28
    ET.SubElement(root, "circle", {"cx": "38", "cy": str(size_y), "r": "5", "fill": "#5F6368"})
    ET.SubElement(root, "circle", {"cx": "58", "cy": str(size_y), "r": "11", "fill": "#5F6368"})
    label(78, size_y + 5, "Node size: papers per topic / patents per CPC group")
    edge_y = size_y + 42
    edge_items = [
        (28, "paper_paper", "Science citation"),
        (324, "patent_paper", "Paper-patent citation"),
        (640, "patent_patent", "Patent citation"),
    ]
    for x, edge_type, description in edge_items:
        ET.SubElement(
            root,
            "line",
            {
                "x1": str(x),
                "y1": str(edge_y),
                "x2": str(x + 42),
                "y2": str(edge_y),
                "stroke": EDGE_RELATION_COLORS[edge_type],
                "stroke-opacity": str(EDGE_RELATION_OPACITY[edge_type]),
                "stroke-width": "4",
            },
        )
        opacity = int(round(100 * EDGE_RELATION_OPACITY[edge_type]))
        label(x + 52, edge_y + 5, f"{description} ({opacity}%)")
    label(
        28,
        edge_y + 30,
        "Edge thickness: raw citation-pair count (log-scaled within relation type)",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def build_overview_for_school(
    school_root: Path,
    *,
    min_edge_count: int = 1,
    cpc_by_patent_number: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    school = school_root.name
    papers = read_csv_rows(school_root / "sample-papers.csv")
    patents = read_csv_rows(school_root / "sample-patents.csv")
    if cpc_by_patent_number:
        for patent in patents:
            codes = cpc_by_patent_number.get(
                patent_number_key(patent.get("patent_number")), []
            )
            if codes:
                patent["cpc"] = json.dumps(codes)
                patent["primary_cpc_group"] = codes[0]
                patent["cpc_section"] = codes[0][:1]
        write_csv(
            school_root / "sample-patents.csv",
            patents,
            CITATION_ONLY_PATENT_COLUMNS,
        )
    edges = read_csv_rows(school_root / "sample-edges.csv")
    multiplex_path = school_root / "sample-all-edges.csv"
    multiplex_edges = (
        read_csv_rows(multiplex_path)
        if multiplex_path.exists()
        else [patent_paper_edge(edge) for edge in edges]
    )
    paper_citation_path = school_root / "sample-paper-citations.csv"
    patent_citation_path = school_root / "sample-patent-citations.csv"
    paper_citations = (
        read_csv_rows(paper_citation_path) if paper_citation_path.exists() else []
    )
    patent_citations = (
        read_csv_rows(patent_citation_path) if patent_citation_path.exists() else []
    )
    raw_gexf_path = school_root / f"{school}-paper-patent-sample.gexf"
    write_gexf(
        raw_gexf_path,
        papers,
        edges,
        {
            str(row["patent_id"]): json_list(row.get("cpc"))
            for row in patents
        },
        paper_citations=paper_citations,
        patent_citations=patent_citations,
    )
    nodes, overview_edges, stats = overview_rows(
        papers,
        patents,
        edges,
        school=school,
        min_edge_count=min_edge_count,
        paper_citations=paper_citations,
        patent_citations=patent_citations,
    )
    node_path = school_root / "overview-nodes.csv"
    edge_path = school_root / "overview-edges.csv"
    gexf_path = school_root / f"{school}-science-technology-overview.gexf"
    legend_path = school_root / f"{school}-semantic-legend.svg"
    write_csv(node_path, nodes, OVERVIEW_NODE_COLUMNS)
    write_csv(edge_path, overview_edges, OVERVIEW_EDGE_COLUMNS)
    write_overview_gexf(gexf_path, nodes, overview_edges)
    write_semantic_legend(
        legend_path,
        (str(row.get("domain") or "Unknown") for row in nodes if row["node_type"] == "science_topic"),
        (str(row.get("cpc_section") or "Unknown") for row in nodes if row["node_type"] == "cpc_group"),
    )
    manifest = {
        "kind": "university-science-technology-overview",
        "generated_at": utc_now(),
        "school": school,
        "source_papers": str(school_root / "sample-papers.csv"),
        "source_patents": str(school_root / "sample-patents.csv"),
        "source_edges": str(school_root / "sample-edges.csv"),
        "source_paper_citations": (
            str(paper_citation_path) if paper_citation_path.exists() else None
        ),
        "source_patent_citations": (
            str(patent_citation_path) if patent_citation_path.exists() else None
        ),
        "raw_gexf": str(raw_gexf_path),
        "nodes_csv": str(node_path),
        "edges_csv": str(edge_path),
        "gexf": str(gexf_path),
        "legend": str(legend_path),
        "semantic_encoding": {
            "science_color": "OpenAlex domain",
            "technology_color": "CPC section",
            "position": "science left; technology right",
            "semantic_bands": "domain bands left; CPC section bands right",
            "node_size": (
                "within-type log-normalized source document count: papers "
                "per OpenAlex topic; patents per exact CPC group"
            ),
            "node_size_range": [OVERVIEW_NODE_SIZE_MIN, OVERVIEW_NODE_SIZE_MAX],
            "science_classification": "OpenAlex primary topic",
            "technology_classification": "primary exact CPC group",
            "priority_labels": {"science_topic": 8, "cpc_group": 14},
            "edge_color": "citation relation type",
            "edge_thickness": (
                "within-relation log-normalized raw citation-pair count; "
                "topic-CPC edges count paper-patent citation pairs"
            ),
            "edge_opacity": EDGE_RELATION_OPACITY,
        },
        "layout": {
            **BOUNDED_COLUMN_LAYOUT,
            "left_node_type": "science_topic",
            "right_node_type": "cpc_group",
        },
        **stats,
        "role": (
            "Three-relation overview for cross-university comparison. Use the "
            "raw multiplex graph for paper- and patent-level drill-down."
        ),
    }
    (school_root / "overview-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def bounded_layout_summary(
    node_elements: Iterable[ET.Element],
    *,
    left_prefix: str,
    right_prefix: str,
) -> dict[str, Any]:
    partitions: dict[str, list[float]] = {"left": [], "right": []}
    missing_positions = 0
    for node in node_elements:
        identifier = str(node.get("id") or "")
        side = (
            "left"
            if identifier.startswith(left_prefix)
            else "right"
            if identifier.startswith(right_prefix)
            else ""
        )
        if not side:
            continue
        position = next(
            (
                child
                for child in node
                if child.tag.rsplit("}", 1)[-1] == "position"
            ),
            None,
        )
        if position is None:
            missing_positions += 1
            continue
        partitions[side].append(float(position.get("x") or 0.0))
    left = partitions["left"]
    right = partitions["right"]
    separated = bool(left and right and max(left) < min(right))
    left_spread = len(left) <= 1 or len({round(value, 3) for value in left}) > 1
    right_spread = len(right) <= 1 or len({round(value, 3) for value in right}) > 1
    valid = not missing_positions and separated and left_spread and right_spread
    return {
        "status": "valid" if valid else "invalid",
        "strategy": "bounded_column_regions",
        "missing_positions": missing_positions,
        "partitions_separated": separated,
        "left_x_range": [round(min(left), 3), round(max(left), 3)] if left else [],
        "right_x_range": [round(min(right), 3), round(max(right), 3)] if right else [],
        "inter_partition_gap": round(min(right) - max(left), 3)
        if left and right
        else None,
        "left_unique_x": len({round(value, 3) for value in left}),
        "right_unique_x": len({round(value, 3) for value in right}),
    }


def output_validation(school_root: Path) -> dict[str, Any]:
    papers = read_csv_rows(school_root / "sample-papers.csv")
    patents = read_csv_rows(school_root / "sample-patents.csv")
    edges = read_csv_rows(school_root / "sample-edges.csv")
    all_edges_path = school_root / "sample-all-edges.csv"
    if all_edges_path.exists():
        multiplex_edges = read_csv_rows(all_edges_path)
    else:
        paper_citation_path = school_root / "sample-paper-citations.csv"
        patent_citation_path = school_root / "sample-patent-citations.csv"
        multiplex_edges = deduplicate_edges(
            [
                *(patent_paper_edge(edge) for edge in edges),
                *(
                    read_csv_rows(paper_citation_path)
                    if paper_citation_path.exists()
                    else []
                ),
                *(
                    read_csv_rows(patent_citation_path)
                    if patent_citation_path.exists()
                    else []
                ),
            ]
        )
    school = school_root.name
    gexf_path = school_root / f"{school}-paper-patent-sample.gexf"

    node_ids = {
        *(f"paper:{row['openalex_id']}" for row in papers),
        *(f"patent:{row['patent_id']}" for row in patents),
    }
    parent = {node_id: node_id for node_id in node_ids}

    def find(node_id: str) -> str:
        while parent[node_id] != node_id:
            parent[node_id] = parent[parent[node_id]]
            node_id = parent[node_id]
        return node_id

    def union(left: str, right: str) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    missing_endpoints: list[str] = []
    for edge in multiplex_edges:
        source = f"{edge.get('source_type')}:{edge['source']}"
        target = f"{edge.get('target_type')}:{edge['target']}"
        if source not in parent or target not in parent:
            missing_endpoints.append(f"{source}->{target}")
            continue
        union(source, target)
    components = Counter(find(node_id) for node_id in node_ids)
    largest = max(components.values(), default=0)

    cpc_sections: Counter[str] = Counter()
    patents_with_cpc = 0
    for patent in patents:
        values = json_list(patent.get("cpc"))
        if values:
            patents_with_cpc += 1
        cpc_sections.update({value[0].upper() for value in values if value})
    paper_topics = Counter(row.get("topic") or "Unknown topic" for row in papers)
    reference_types = Counter(row.get("reference_type") or "unknown" for row in edges)
    locations = Counter(row.get("where_found") or "unknown" for row in edges)

    root = ET.parse(gexf_path).getroot()
    gexf_nodes = [
        element
        for element in root.iter()
        if element.tag.rsplit("}", 1)[-1] == "node"
    ]
    gexf_edges = [
        element
        for element in root.iter()
        if element.tag.rsplit("}", 1)[-1] == "edge"
    ]
    raw_layout = bounded_layout_summary(
        gexf_nodes,
        left_prefix="paper:",
        right_prefix="patent:",
    )
    valid = (
        not missing_endpoints
        and len(gexf_nodes) == len(node_ids)
        and len(gexf_edges) == len(multiplex_edges)
        and raw_layout["status"] == "valid"
    )
    overview: dict[str, Any] | None = None
    overview_node_path = school_root / "overview-nodes.csv"
    overview_edge_path = school_root / "overview-edges.csv"
    overview_gexf_path = school_root / f"{school}-science-technology-overview.gexf"
    if (
        overview_node_path.exists()
        and overview_edge_path.exists()
        and overview_gexf_path.exists()
    ):
        overview_nodes = read_csv_rows(overview_node_path)
        overview_edges = read_csv_rows(overview_edge_path)
        overview_ids = {row["id"] for row in overview_nodes}
        overview_missing = [
            f"{row['source']}->{row['target']}"
            for row in overview_edges
            if row["source"] not in overview_ids or row["target"] not in overview_ids
        ]
        overview_root = ET.parse(overview_gexf_path).getroot()
        overview_gexf_nodes = [
            element
            for element in overview_root.iter()
            if element.tag.rsplit("}", 1)[-1] == "node"
        ]
        overview_gexf_edges = [
            element
            for element in overview_root.iter()
            if element.tag.rsplit("}", 1)[-1] == "edge"
        ]
        overview_layout = bounded_layout_summary(
            overview_gexf_nodes,
            left_prefix="science:",
            right_prefix="technology:",
        )
        science_nodes = [
            row for row in overview_nodes if row["node_type"] == "science_topic"
        ]
        technology_nodes = [
            row for row in overview_nodes if row["node_type"] == "cpc_group"
        ]
        semantic_colors = {
            tuple(child.get(channel) for channel in ("r", "g", "b"))
            for node in overview_gexf_nodes
            for child in node
            if child.tag.rsplit("}", 1)[-1] == "color"
        }
        size_by_id = {
            str(node.get("id") or ""): float(size.get("value") or 0.0)
            for node in overview_gexf_nodes
            if (
                size := next(
                    (
                        child
                        for child in node
                        if child.tag.rsplit("}", 1)[-1] == "size"
                    ),
                    None,
                )
            )
            is not None
        }
        semantic_sizes = list(size_by_id.values())
        position_by_id = {
            str(node.get("id") or ""): (
                float(position.get("x") or 0.0),
                float(position.get("y") or 0.0),
            )
            for node in overview_gexf_nodes
            if (
                position := next(
                    (
                        child
                        for child in node
                        if child.tag.rsplit("}", 1)[-1] == "position"
                    ),
                    None,
                )
            )
            is not None
        }

        def band_ranges(rows: list[dict[str, str]]) -> dict[str, list[float]]:
            grouped_y: defaultdict[str, list[float]] = defaultdict(list)
            for row in rows:
                position = position_by_id.get(row["id"])
                if position is not None:
                    grouped_y[row.get("semantic_group") or "Unknown"].append(
                        position[1]
                    )
            return {
                group: [round(min(values), 3), round(max(values), 3)]
                for group, values in grouped_y.items()
            }

        def separated_bands(ranges: dict[str, list[float]]) -> bool:
            ordered = sorted(ranges.values(), key=lambda value: value[0])
            return all(
                ordered[index][1] < ordered[index + 1][0]
                for index in range(len(ordered) - 1)
            )

        def collision_violations(rows: list[dict[str, str]]) -> list[str]:
            grouped: defaultdict[str, list[str]] = defaultdict(list)
            for row in rows:
                grouped[row.get("semantic_group") or "Unknown"].append(row["id"])
            violations: list[str] = []
            for identifiers in grouped.values():
                for left_index, left in enumerate(identifiers):
                    for right in identifiers[left_index + 1 :]:
                        if left not in position_by_id or right not in position_by_id:
                            continue
                        distance = math.dist(position_by_id[left], position_by_id[right])
                        required = (
                            size_by_id.get(left, 0.0)
                            + size_by_id.get(right, 0.0)
                            + SEMANTIC_BAND_COLLISION_CLEARANCE
                        )
                        if distance + 0.15 < required:
                            violations.append(f"{left}<->{right}")
            return violations

        science_bands = band_ranges(science_nodes)
        technology_bands = band_ranges(technology_nodes)
        science_collisions = collision_violations(science_nodes)
        technology_collisions = collision_violations(technology_nodes)
        edge_opacity: dict[str, set[float]] = defaultdict(set)
        for edge in overview_gexf_edges:
            values = {
                value.get("for"): value.get("value")
                for value in edge.iter()
                if value.tag.rsplit("}", 1)[-1] == "attvalue"
            }
            color = next(
                (
                    child
                    for child in edge
                    if child.tag.rsplit("}", 1)[-1] == "color"
                ),
                None,
            )
            if color is not None:
                edge_opacity[str(values.get("edge_type") or "unknown")].add(
                    float(color.get("a") or 1.0)
                )
        legend_path = school_root / f"{school}-semantic-legend.svg"
        priority_counts = Counter(
            row["node_type"]
            for row in overview_nodes
            if int(row.get("label_priority") or 0) > 0
        )
        semantic_valid = (
            all(
                row.get("domain")
                and row.get("semantic_group") == row.get("domain")
                for row in science_nodes
            )
            and all(
                row.get("cpc_section")
                and row.get("semantic_group") == row.get("cpc_section")
                for row in technology_nodes
            )
            and len(semantic_colors) >= 2
            and len(semantic_sizes) == len(overview_gexf_nodes)
            and min(semantic_sizes, default=0.0) >= OVERVIEW_NODE_SIZE_MIN
            and separated_bands(science_bands)
            and separated_bands(technology_bands)
            and not science_collisions
            and not technology_collisions
            and 0 < priority_counts["science_topic"] <= 8
            and 0 < priority_counts["cpc_group"] <= 14
            and all(
                edge_opacity.get(edge_type) == {opacity}
                for edge_type, opacity in EDGE_RELATION_OPACITY.items()
            )
            and legend_path.exists()
        )
        overview_valid = (
            not overview_missing
            and len(overview_nodes) == len(overview_gexf_nodes)
            and len(overview_edges) == len(overview_gexf_edges)
            and overview_layout["status"] == "valid"
            and semantic_valid
        )
        valid = valid and overview_valid
        overview = {
            "status": "valid" if overview_valid else "invalid",
            "nodes": len(overview_nodes),
            "science_topic_nodes": sum(
                row["node_type"] == "science_topic" for row in overview_nodes
            ),
            "cpc_group_nodes": sum(
                row["node_type"] == "cpc_group" for row in overview_nodes
            ),
            "edges": len(overview_edges),
            "missing_edge_endpoints": overview_missing[:20],
            "gexf_node_count": len(overview_gexf_nodes),
            "gexf_edge_count": len(overview_gexf_edges),
            "layout": overview_layout,
            "semantic_encoding": {
                "status": "valid" if semantic_valid else "invalid",
                "science_domains": sorted(
                    {row.get("domain") or "Unknown" for row in science_nodes}
                ),
                "cpc_sections": sorted(
                    {
                        row.get("cpc_section") or "Unknown"
                        for row in technology_nodes
                    }
                ),
                "distinct_node_colors": len(semantic_colors),
                "science_bands": science_bands,
                "technology_bands": technology_bands,
                "collision_clearance": SEMANTIC_BAND_COLLISION_CLEARANCE,
                "science_collision_violations": science_collisions,
                "technology_collision_violations": technology_collisions,
                "priority_label_counts": dict(priority_counts),
                "edge_opacity": {
                    key: sorted(values) for key, values in edge_opacity.items()
                },
                "legend": str(legend_path),
                "legend_exists": legend_path.exists(),
                "node_size": (
                    "within-type log-normalized source document count: papers "
                    "per OpenAlex topic; patents per exact CPC group"
                ),
                "node_size_range": [
                    OVERVIEW_NODE_SIZE_MIN,
                    OVERVIEW_NODE_SIZE_MAX,
                ],
            },
        }
    return {
        "school": school,
        "status": "valid" if valid else "invalid",
        "nodes": len(node_ids),
        "paper_nodes": len(papers),
        "patent_nodes": len(patents),
        "edges": len(multiplex_edges),
        "edges_by_type": dict(
            Counter(
                str(edge.get("edge_type") or "unknown")
                for edge in multiplex_edges
            )
        ),
        "component_count": len(components),
        "largest_component_nodes": largest,
        "largest_component_ratio": round(largest / len(node_ids), 4)
        if node_ids
        else 0.0,
        "patents_with_cpc": patents_with_cpc,
        "cpc_coverage": round(patents_with_cpc / len(patents), 4)
        if patents
        else 0.0,
        "top_paper_topics": paper_topics.most_common(8),
        "top_cpc_sections": cpc_sections.most_common(9),
        "reference_types": dict(reference_types),
        "citation_locations": dict(locations),
        "gexf_node_count": len(gexf_nodes),
        "gexf_edge_count": len(gexf_edges),
        "missing_edge_endpoints": missing_endpoints[:20],
        "layout": raw_layout,
        "overview": overview,
    }


def add_attribute(
    parent: ET.Element, attribute_id: str, title: str, value_type: str = "string"
) -> None:
    ET.SubElement(
        parent,
        "attribute",
        {"id": attribute_id, "title": title, "type": value_type},
    )


def write_gexf(
    path: Path,
    papers: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    cpc: dict[str, list[str]] | None = None,
    *,
    paper_citations: list[dict[str, Any]] | None = None,
    patent_citations: list[dict[str, Any]] | None = None,
) -> None:
    cpc = cpc or {}
    multiplex_edges = deduplicate_edges(
        [
            *(patent_paper_edge(edge) for edge in edges),
            *(paper_citations or []),
            *(patent_citations or []),
        ]
    )
    linked_papers = {
        str(edge[endpoint])
        for edge in multiplex_edges
        for endpoint, type_key in (
            ("source", "source_type"),
            ("target", "target_type"),
        )
        if edge.get(type_key) == "paper"
    }
    linked_patents = {
        str(edge[endpoint])
        for edge in multiplex_edges
        for endpoint, type_key in (
            ("source", "source_type"),
            ("target", "target_type"),
        )
        if edge.get(type_key) == "patent"
    }
    paper_by_id = {
        str(paper["openalex_id"]): paper
        for paper in papers
        if paper.get("openalex_id") in linked_papers
    }
    gexf_namespace = "http://gexf.net/1.3"
    viz_namespace = "http://gexf.net/1.3/viz"
    ET.register_namespace("", gexf_namespace)
    ET.register_namespace("viz", viz_namespace)
    root = ET.Element(
        "gexf", {"xmlns": gexf_namespace, "version": "1.3"}
    )
    graph = ET.SubElement(
        root, "graph", {"mode": "static", "defaultedgetype": "directed"}
    )
    node_attrs = ET.SubElement(graph, "attributes", {"class": "node"})
    for args in [
        ("node_type", "node_type", "string"),
        ("school", "school", "string"),
        ("year", "publication_or_grant_year", "integer"),
        ("field", "science_field", "string"),
        ("subfield", "science_subfield", "string"),
        ("topic_id", "openalex_topic_id", "string"),
        ("topic", "science_topic", "string"),
        ("domain", "openalex_domain", "string"),
        ("cpc", "patent_cpc", "string"),
        ("cpc_group", "primary_cpc_group", "string"),
        ("cpc_section", "cpc_section", "string"),
        ("citations", "academic_citations", "integer"),
        ("patent_citations", "patent_citations_in_graph", "integer"),
        ("doi", "doi", "string"),
    ]:
        add_attribute(node_attrs, *args)
    edge_attrs = ET.SubElement(graph, "attributes", {"class": "edge"})
    for args in [
        ("edge_type", "citation_relation", "string"),
        ("source_dataset", "source_dataset", "string"),
        ("citation_category", "citation_category", "string"),
        ("citation_date", "citation_date", "string"),
        ("reference_type", "reference_type", "string"),
        ("confidence", "confidence", "integer"),
        ("where_found", "where_found", "string"),
    ]:
        add_attribute(edge_attrs, *args)

    nodes = ET.SubElement(graph, "nodes")
    incoming = Counter(
        (str(edge["target_type"]), str(edge["target"]))
        for edge in multiplex_edges
    )
    outgoing = Counter(
        (str(edge["source_type"]), str(edge["source"]))
        for edge in multiplex_edges
    )
    priority_ids = {
        node_type: {
            identifier
            for identifier in sorted(
                identifiers,
                key=lambda value: (
                    -(
                        incoming[(node_type, value)]
                        + outgoing[(node_type, value)]
                    ),
                    value,
                ),
            )[:limit]
            if incoming[(node_type, identifier)]
            + outgoing[(node_type, identifier)]
            > 0
        }
        for node_type, identifiers, limit in (
            ("paper", linked_papers, 24),
            ("patent", linked_patents, 30),
        )
    }
    raw_canvas_height = max(
        2200.0,
        100.0 * max(len(linked_papers), len(linked_patents), 1) / 800.0,
    )
    raw_bounds = {
        "paper": (-1100.0, -300.0, -raw_canvas_height / 2, raw_canvas_height / 2),
        "patent": (300.0, 1100.0, -raw_canvas_height / 2, raw_canvas_height / 2),
    }
    paper_groups = {
        identifier: primary_topic(paper_by_id.get(identifier, {}))[1]
        for identifier in linked_papers
    }
    patent_groups = {
        identifier: next(
            (code for value in cpc.get(identifier, []) if (code := normalize_cpc_group(value))),
            "Unknown",
        )
        for identifier in linked_patents
    }
    positions: dict[tuple[str, str], tuple[float, float]] = {}
    for node_type, identifiers, group_keys in (
        ("paper", sorted(linked_papers), paper_groups),
        ("patent", sorted(linked_patents), patent_groups),
    ):
        intra_edges = [
            edge
            for edge in multiplex_edges
            if edge.get("source_type") == node_type
            and edge.get("target_type") == node_type
        ]
        positions.update(
            {
                (node_type, identifier): position
                for identifier, position in bounded_region_positions(
                    identifiers,
                    intra_edges,
                    raw_bounds[node_type],
                    group_keys=group_keys,
                ).items()
            }
        )

    def add_viz(
        node: ET.Element,
        node_type: str,
        identifier: str,
        semantic_group: str,
    ) -> None:
        x, y = positions[(node_type, identifier)]
        ET.SubElement(
            node,
            f"{{{viz_namespace}}}position",
            {"x": str(round(x, 3)), "y": str(round(y, 3)), "z": "0.0"},
        )
        degree = incoming[(node_type, identifier)] + outgoing[(node_type, identifier)]
        ET.SubElement(
            node,
            f"{{{viz_namespace}}}size",
            {"value": str(round(9.0 + 3.8 * math.log1p(degree), 3))},
        )
        color = semantic_color(
            semantic_group or "Unknown",
            OPENALEX_DOMAIN_COLORS if node_type == "paper" else CPC_SECTION_COLORS,
        )
        ET.SubElement(node, f"{{{viz_namespace}}}color", color)

    for paper_id in sorted(paper_by_id):
        paper = paper_by_id[paper_id]
        node = ET.SubElement(
            nodes,
            "node",
            {
                "id": f"paper:{paper_id}",
                "label": display_label(paper.get("title") or paper_id),
            },
        )
        values = ET.SubElement(node, "attvalues")
        attrs = {
            "node_type": "paper",
            "full_title": paper.get("title"),
            "label_priority": int(paper_id in priority_ids["paper"]),
            "school": paper.get("school_name") or paper.get("school"),
            "year": paper.get("publication_year"),
            "field": paper.get("field"),
            "subfield": paper.get("subfield"),
            "topic_id": paper.get("topic_id"),
            "topic": paper.get("topic"),
            "domain": paper.get("domain"),
            "citations": paper.get("cited_by_count"),
            "patent_citations": incoming[("paper", paper_id)],
            "doi": paper.get("doi"),
        }
        for key, value in attrs.items():
            if value not in {None, ""}:
                ET.SubElement(values, "attvalue", {"for": key, "value": str(value)})
        add_viz(node, "paper", paper_id, str(paper.get("domain") or "Unknown"))
    for patent_id in sorted(linked_patents):
        node = ET.SubElement(
            nodes,
            "node",
            {"id": f"patent:{patent_id}", "label": patent_id.upper()},
        )
        values = ET.SubElement(node, "attvalues")
        for key, value in {
            "node_type": "patent",
            "label_priority": int(patent_id in priority_ids["patent"]),
            "cpc": "|".join(cpc.get(patent_id, [])),
            "cpc_group": patent_groups.get(patent_id, ""),
            "cpc_section": patent_groups.get(patent_id, "Unknown")[:1],
            "patent_citations": (
                incoming[("patent", patent_id)] + outgoing[("patent", patent_id)]
            ),
        }.items():
            if value not in {None, ""}:
                ET.SubElement(values, "attvalue", {"for": key, "value": str(value)})
        add_viz(
            node,
            "patent",
            patent_id,
            patent_groups.get(patent_id, "Unknown")[:1],
        )

    edge_elements = ET.SubElement(graph, "edges")
    edge_colors = {
        edge_type: {
            **semantic_color(edge_type, EDGE_RELATION_COLORS),
            "a": str(EDGE_RELATION_OPACITY[edge_type]),
        }
        for edge_type in EDGE_RELATION_COLORS
    }
    for index, edge in enumerate(multiplex_edges, start=1):
        source_prefix = str(edge["source_type"])
        target_prefix = str(edge["target_type"])
        edge_type = str(edge["edge_type"])
        edge_element = ET.SubElement(
            edge_elements,
            "edge",
            {
                "id": str(index),
                "source": f"{source_prefix}:{edge['source']}",
                "target": f"{target_prefix}:{edge['target']}",
                "weight": str(edge.get("weight") or 1.0),
            },
        )
        values = ET.SubElement(edge_element, "attvalues")
        for key in [
            "edge_type",
            "citation_category",
            "citation_date",
            "reference_type",
            "confidence",
            "where_found",
            "source_dataset",
        ]:
            if edge.get(key) not in {None, ""}:
                ET.SubElement(
                    values, "attvalue", {"for": key, "value": str(edge[key])}
                )
        ET.SubElement(
            edge_element,
            f"{{{viz_namespace}}}color",
            edge_colors.get(edge_type, edge_colors["patent_paper"]),
        )
        ET.SubElement(
            edge_element,
            f"{{{viz_namespace}}}thickness",
            {
                "value": {
                    "paper_paper": "0.85",
                    "patent_paper": "1.20",
                    "patent_patent": "0.55",
                }.get(edge_type, "0.85")
            },
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def topology_clustered_positions(
    node_ids: Iterable[str],
    edges: Iterable[dict[str, Any]],
    node_radii: dict[str, float],
) -> tuple[
    dict[str, tuple[float, float]],
    dict[str, str],
    dict[str, str],
    dict[str, Any],
]:
    """Create a scalable topology-led seed layout for citation networks."""
    identifiers = sorted({str(value) for value in node_ids})
    node_set = set(identifiers)
    edge_rows = [
        edge
        for edge in edges
        if str(edge.get("source") or "") in node_set
        and str(edge.get("target") or "") in node_set
        and str(edge.get("source") or "") != str(edge.get("target") or "")
    ]
    adjacency: dict[str, set[str]] = defaultdict(set)
    for edge in edge_rows:
        source = str(edge["source"])
        target = str(edge["target"])
        adjacency[source].add(target)
        adjacency[target].add(source)
    connected = set(adjacency)
    labels = {identifier: identifier for identifier in connected}
    order = sorted(connected, key=lambda identifier: (-len(adjacency[identifier]), identifier))
    propagation_rounds = 0
    for propagation_rounds in range(1, 13):
        changed = 0
        for identifier in order:
            neighbor_labels = Counter(labels[neighbor] for neighbor in adjacency[identifier])
            if not neighbor_labels:
                continue
            selected = min(
                neighbor_labels,
                key=lambda label: (-neighbor_labels[label], label),
            )
            if labels[identifier] != selected:
                labels[identifier] = selected
                changed += 1
        if not changed:
            break

    grouped: dict[str, list[str]] = defaultdict(list)
    for identifier in connected:
        grouped[labels[identifier]].append(identifier)
    ordered_groups = sorted(
        grouped.values(),
        key=lambda members: (-len(members), min(members)),
    )
    cluster_membership: dict[str, str] = {}
    cluster_members: dict[str, list[str]] = {}
    for index, members in enumerate(ordered_groups, start=1):
        cluster_id = f"C{index:04d}"
        ordered_members = sorted(
            members,
            key=lambda identifier: (-len(adjacency[identifier]), identifier),
        )
        cluster_members[cluster_id] = ordered_members
        for identifier in ordered_members:
            cluster_membership[identifier] = cluster_id
    for identifier in node_set - connected:
        cluster_membership[identifier] = "isolate"

    connected_count = len(connected)
    core_threshold = max(4, math.ceil(math.sqrt(max(connected_count, 1)) / 10.0))
    core_clusters = [
        cluster_id
        for cluster_id, members in cluster_members.items()
        if len(members) >= core_threshold
    ]
    micro_clusters = [
        cluster_id
        for cluster_id, members in cluster_members.items()
        if len(members) < core_threshold
    ]
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    core_radii = {
        cluster_id: 28.0 + 9.0 * math.sqrt(len(cluster_members[cluster_id]))
        for cluster_id in core_clusters
    }
    median_core_radius = (
        sorted(core_radii.values())[len(core_radii) // 2]
        if core_radii
        else 70.0
    )
    core_spacing = max(145.0, 2.8 * median_core_radius)
    centers: dict[str, tuple[float, float]] = {}
    all_clusters = core_clusters + micro_clusters
    field_aspect_ratio = 1.65
    field_columns = max(
        1,
        math.ceil(math.sqrt(max(len(all_clusters), 1) * field_aspect_ratio)),
    )
    field_rows = max(1, math.ceil(max(len(all_clusters), 1) / field_columns))
    field_slots: list[tuple[float, float, str]] = []
    for row in range(field_rows):
        for column in range(field_columns):
            slot_id = f"{row}:{column}"
            jitter_x = stable_fraction(slot_id, "citation-field-x") - 0.5
            jitter_y = stable_fraction(slot_id, "citation-field-y") - 0.5
            x = (
                column - (field_columns - 1) / 2.0 + 0.72 * jitter_x
            ) * core_spacing
            y = (
                row - (field_rows - 1) / 2.0 + 0.72 * jitter_y
            ) * core_spacing
            field_slots.append((x, y, slot_id))
    field_slots.sort(
        key=lambda slot: stable_fraction(slot[2], "citation-field-order")
    )
    for cluster_id, (x, y, _) in zip(all_clusters, field_slots):
        centers[cluster_id] = (x, y)

    field_width = max(core_spacing, field_columns * core_spacing)
    field_height = max(core_spacing, field_rows * core_spacing)

    positions: dict[str, tuple[float, float]] = {}
    layout_roles: dict[str, str] = {}
    for cluster_id, members in cluster_members.items():
        center_x, center_y = centers[cluster_id]
        is_core = cluster_id in core_radii
        cluster_radius = (
            core_radii[cluster_id]
            if is_core
            else 12.0 + 7.0 * math.sqrt(len(members))
        )
        layout_role = "core_cluster" if is_core else "micro_cluster"
        for rank, identifier in enumerate(members):
            layout_roles[identifier] = layout_role
            if rank == 0:
                positions[identifier] = (center_x, center_y)
                continue
            angle = rank * golden_angle + 2.0 * math.pi * stable_fraction(
                cluster_id, "citation-cluster-angle"
            )
            radial_distance = cluster_radius * math.sqrt(rank / max(len(members) - 1, 1))
            positions[identifier] = (
                center_x + radial_distance * math.cos(angle),
                center_y + radial_distance * math.sin(angle),
            )

    isolate_ids = sorted(node_set - connected)
    isolate_width = field_width * 1.12
    isolate_height = field_height * 1.12
    for identifier in isolate_ids:
        positions[identifier] = (
            (stable_fraction(identifier, "citation-isolate-x") - 0.5)
            * isolate_width,
            (stable_fraction(identifier, "citation-isolate-y") - 0.5)
            * isolate_height,
        )
        layout_roles[identifier] = "isolate_background"

    # Pull directly connected nodes closer inside each visual cluster. This is
    # intentionally attraction-only: the pure citation views should show dense
    # topology rather than reproduce the collision-free overview layout.
    for _ in range(8):
        displacement: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
        for edge in edge_rows:
            source = str(edge["source"])
            target = str(edge["target"])
            cluster_id = cluster_membership[source]
            if cluster_id == "isolate" or cluster_id != cluster_membership[target]:
                continue
            source_x, source_y = positions[source]
            target_x, target_y = positions[target]
            dx = target_x - source_x
            dy = target_y - source_y
            distance = max(math.hypot(dx, dy), 1e-9)
            ideal = node_radii[source] + node_radii[target] + 8.0
            pull = min(8.0, max(distance - ideal, 0.0) * 0.025)
            move_x = dx / distance * pull
            move_y = dy / distance * pull
            displacement[source][0] += move_x
            displacement[source][1] += move_y
            displacement[target][0] -= move_x
            displacement[target][1] -= move_y
        for identifier, (move_x, move_y) in displacement.items():
            magnitude = max(math.hypot(move_x, move_y), 1e-9)
            scale = min(magnitude, 10.0) / magnitude
            x, y = positions[identifier]
            positions[identifier] = (x + move_x * scale, y + move_y * scale)

    # Preserve dense overlap while preventing exact coordinate aliases that
    # make one node impossible to target in Gephi.
    occupied: set[tuple[float, float]] = set()
    for identifier in identifiers:
        x, y = positions[identifier]
        attempt = 0
        while (round(x, 3), round(y, 3)) in occupied:
            attempt += 1
            angle = 2.0 * math.pi * stable_fraction(
                identifier, f"citation-exact-overlap-jitter-{attempt}"
            )
            epsilon = 0.02 * attempt
            x += epsilon * math.cos(angle)
            y += epsilon * math.sin(angle)
        positions[identifier] = (x, y)
        occupied.add((round(x, 3), round(y, 3)))

    return positions, cluster_membership, layout_roles, {
        "strategy": "irregular_topology_cluster_field",
        "visual_grouping": "deterministic_label_propagation",
        "visualization_only": True,
        "scientific_community_claim": False,
        "propagation_rounds": propagation_rounds,
        "clusters": len(cluster_members),
        "core_cluster_threshold": core_threshold,
        "core_clusters": len(core_clusters),
        "micro_clusters": len(micro_clusters),
        "isolates": len(isolate_ids),
        "isolate_placement": "diffuse_irregular_background",
        "field_aspect_ratio": field_aspect_ratio,
        "forceatlas_anchor_strategy": "isolates_only",
        "node_collision_prevention": False,
    }


def citation_component_sizes(
    node_ids: Iterable[str],
    edges: Iterable[dict[str, Any]],
) -> dict[str, int]:
    """Return weakly connected component sizes for a citation graph."""
    identifiers = {str(value) for value in node_ids}
    adjacency: dict[str, set[str]] = defaultdict(set)
    for edge in edges:
        source = str(edge.get("source") or "")
        target = str(edge.get("target") or "")
        if source in identifiers and target in identifiers and source != target:
            adjacency[source].add(target)
            adjacency[target].add(source)
    sizes: dict[str, int] = {}
    remaining = set(identifiers)
    while remaining:
        start = min(remaining)
        component = {start}
        frontier = [start]
        remaining.remove(start)
        while frontier:
            current = frontier.pop()
            for neighbor in adjacency[current]:
                if neighbor not in remaining:
                    continue
                remaining.remove(neighbor)
                component.add(neighbor)
                frontier.append(neighbor)
        component_size = len(component)
        for identifier in component:
            sizes[identifier] = component_size
    return sizes


PAPER_AGGREGATION_LEVELS = ("domain", "field", "subfield")
PAPER_AGGREGATE_NODE_COLUMNS = [
    "id",
    "label",
    "node_type",
    "school",
    "classification_level",
    "domain",
    "field",
    "subfield",
    "paper_count",
    "global_citations",
    "network_citation_links",
]
PAPER_AGGREGATE_EDGE_COLUMNS = [
    "source",
    "target",
    "edge_type",
    "raw_citation_count",
    "weight",
    "source_dataset",
]


def paper_category_graph_rows(
    records: list[dict[str, Any]],
    citation_edges: list[dict[str, Any]],
    level: str,
    *,
    school: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Aggregate paper citations at one OpenAlex classification level."""
    if level not in PAPER_AGGREGATION_LEVELS:
        raise ValueError(f"Unsupported paper aggregation level: {level}")
    record_by_id = {
        str(record.get("openalex_id") or ""): record
        for record in records
        if str(record.get("openalex_id") or "")
    }
    categories = {
        identifier: str(record.get(level) or "Unknown")
        for identifier, record in record_by_id.items()
    }
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for identifier, category in categories.items():
        grouped[category].append(record_by_id[identifier])

    def category_id(category: str) -> str:
        digest = hashlib.sha1(category.encode("utf-8")).hexdigest()[:12]
        return f"paper_{level}:{digest}"

    edge_counts: Counter[tuple[str, str]] = Counter()
    for edge in citation_edges:
        source = str(edge.get("source") or "")
        target = str(edge.get("target") or "")
        if source in categories and target in categories:
            edge_counts[(categories[source], categories[target])] += 1
    incident_counts: Counter[str] = Counter()
    for (source, target), count in edge_counts.items():
        incident_counts[source] += count
        if source != target:
            incident_counts[target] += count

    nodes: list[dict[str, Any]] = []
    for category, papers in sorted(grouped.items()):
        parent_values = {
            key: Counter(str(paper.get(key) or "Unknown") for paper in papers)
            for key in PAPER_AGGREGATION_LEVELS
        }
        parents = {
            key: values.most_common(1)[0][0]
            for key, values in parent_values.items()
        }
        global_citations = 0
        for paper in papers:
            try:
                global_citations += max(
                    0, int(float(paper.get("cited_by_count") or 0))
                )
            except (TypeError, ValueError):
                continue
        nodes.append(
            {
                "id": category_id(category),
                "label": category,
                "node_type": f"paper_{level}",
                "school": school,
                "classification_level": level,
                "domain": parents["domain"],
                "field": parents["field"],
                "subfield": parents["subfield"],
                "paper_count": len(papers),
                "global_citations": global_citations,
                "network_citation_links": incident_counts[category],
            }
        )
    edges = [
        {
            "source": category_id(source),
            "target": category_id(target),
            "edge_type": "paper_paper",
            "raw_citation_count": count,
            "weight": count,
            "source_dataset": "OpenAlex referenced_works",
        }
        for (source, target), count in sorted(edge_counts.items())
    ]
    return nodes, edges


def write_paper_category_gexf(
    path: Path,
    nodes_data: list[dict[str, Any]],
    edges_data: list[dict[str, Any]],
    level: str,
) -> dict[str, Any]:
    """Write one citation-count-sized OpenAlex category network."""
    if level not in PAPER_AGGREGATION_LEVELS:
        raise ValueError(f"Unsupported paper aggregation level: {level}")
    gexf_namespace = "http://gexf.net/1.3"
    viz_namespace = "http://gexf.net/1.3/viz"
    ET.register_namespace("", gexf_namespace)
    ET.register_namespace("viz", viz_namespace)
    root = ET.Element("gexf", {"xmlns": gexf_namespace, "version": "1.3"})
    graph = ET.SubElement(
        root, "graph", {"mode": "static", "defaultedgetype": "directed"}
    )
    node_attrs = ET.SubElement(graph, "attributes", {"class": "node"})
    for args in [
        ("node_type", "node_type", "string"),
        ("hover_label", "hover_label", "string"),
        ("label_priority", "label_priority", "integer"),
        ("school", "school", "string"),
        ("classification_level", "classification_level", "string"),
        ("classification", "classification", "string"),
        ("semantic_group", "semantic_group", "string"),
        ("domain", "openalex_domain", "string"),
        ("field", "science_field", "string"),
        ("subfield", "science_subfield", "string"),
        ("paper_count", "paper_count", "integer"),
        ("global_citations", "global_citations", "integer"),
        ("network_citation_links", "network_citation_links", "integer"),
        ("layout_anchor", "forceatlas_seed_anchor", "boolean"),
    ]:
        add_attribute(node_attrs, *args)
    edge_attrs = ET.SubElement(graph, "attributes", {"class": "edge"})
    for args in [
        ("edge_type", "citation_relation", "string"),
        ("raw_citation_count", "raw_citation_count", "integer"),
        ("source_dataset", "source_dataset", "string"),
    ]:
        add_attribute(edge_attrs, *args)

    citation_counts = {
        str(row["id"]): max(0, int(row.get("global_citations") or 0))
        for row in nodes_data
    }
    maximum_citations = max(citation_counts.values(), default=0)
    log_range = math.log1p(maximum_citations)
    radii = {
        identifier: 18.0
        + (36.0 * math.log1p(count) / log_range if log_range > 0.0 else 0.0)
        for identifier, count in citation_counts.items()
    }
    layout_edges = [
        {"source": row["source"], "target": row["target"]}
        for row in edges_data
        if row["source"] != row["target"]
    ]
    positions, _, _, layout = topology_clustered_positions(
        (str(row["id"]) for row in nodes_data),
        layout_edges,
        radii,
    )
    priority_limit = {"domain": 8, "field": 18, "subfield": 30}[level]
    priority_ids = {
        str(row["id"])
        for row in sorted(
            nodes_data,
            key=lambda row: (-int(row.get("global_citations") or 0), str(row["id"])),
        )[:priority_limit]
    }

    nodes = ET.SubElement(graph, "nodes")
    for row in nodes_data:
        identifier = str(row["id"])
        label = str(row["label"])
        node = ET.SubElement(
            nodes, "node", {"id": identifier, "label": display_label(label)}
        )
        values = ET.SubElement(node, "attvalues")
        attributes = {
            "node_type": row["node_type"],
            "hover_label": (
                f"{label} | {int(row['paper_count']):,} papers | "
                f"{int(row['global_citations']):,} citations | "
                f"{int(row['network_citation_links']):,} network links"
            ),
            "label_priority": int(identifier in priority_ids),
            "school": row["school"],
            "classification_level": level,
            "classification": label,
            "semantic_group": row.get("domain") or "Unknown",
            "domain": row.get("domain") or "Unknown",
            "field": row.get("field") or "Unknown",
            "subfield": row.get("subfield") or "Unknown",
            "paper_count": row["paper_count"],
            "global_citations": row["global_citations"],
            "network_citation_links": row["network_citation_links"],
            "layout_anchor": "false",
        }
        for key, value in attributes.items():
            ET.SubElement(values, "attvalue", {"for": key, "value": str(value)})
        x, y = positions[identifier]
        ET.SubElement(
            node,
            f"{{{viz_namespace}}}position",
            {"x": str(round(x, 3)), "y": str(round(y, 3)), "z": "0.0"},
        )
        ET.SubElement(
            node,
            f"{{{viz_namespace}}}size",
            {"value": str(round(radii[identifier], 3))},
        )
        ET.SubElement(
            node,
            f"{{{viz_namespace}}}color",
            semantic_color(str(row.get("domain") or "Unknown"), OPENALEX_DOMAIN_COLORS),
        )

    edge_elements = ET.SubElement(graph, "edges")
    maximum_edge_count = max(
        (int(row.get("raw_citation_count") or 0) for row in edges_data),
        default=1,
    )
    edge_log_range = max(math.log1p(maximum_edge_count), 1e-9)
    for index, row in enumerate(edges_data, start=1):
        raw_count = int(row.get("raw_citation_count") or 0)
        display_weight = math.log1p(raw_count) / edge_log_range
        edge = ET.SubElement(
            edge_elements,
            "edge",
            {
                "id": str(index),
                "source": str(row["source"]),
                "target": str(row["target"]),
                "weight": str(round(display_weight, 6)),
            },
        )
        values = ET.SubElement(edge, "attvalues")
        for key in ("edge_type", "raw_citation_count", "source_dataset"):
            ET.SubElement(values, "attvalue", {"for": key, "value": str(row[key])})
        ET.SubElement(
            edge,
            f"{{{viz_namespace}}}color",
            {"r": "0", "g": "104", "b": "128", "a": "0.62"},
        )
        thickness = 0.55 + 1.65 * display_weight
        ET.SubElement(
            edge,
            f"{{{viz_namespace}}}thickness",
            {"value": str(round(thickness, 3))},
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return {
        "classification_level": level,
        "nodes": len(nodes_data),
        "edges": len(edges_data),
        "papers": sum(int(row["paper_count"]) for row in nodes_data),
        "global_citations": sum(
            int(row["global_citations"]) for row in nodes_data
        ),
        "raw_citation_links": sum(
            int(row["raw_citation_count"]) for row in edges_data
        ),
        "node_size": "status-independent log-normalized global citation count",
        "node_size_range": [18.0, 54.0],
        "layout": layout,
    }


def write_citation_only_gexf(
    path: Path,
    node_type: str,
    records: list[dict[str, Any]],
    citation_edges: list[dict[str, Any]],
) -> dict[str, Any]:
    """Write one induced citation network without cross-type nodes or edges."""
    if node_type not in {"paper", "patent"}:
        raise ValueError(f"Unsupported citation-only node type: {node_type}")
    identifier_key = "openalex_id" if node_type == "paper" else "patent_id"
    edge_type = "paper_paper" if node_type == "paper" else "patent_patent"
    record_by_id = {
        str(record.get(identifier_key) or ""): record
        for record in records
        if str(record.get(identifier_key) or "")
    }
    node_ids = set(record_by_id)
    edges = deduplicate_edges(
        edge
        for edge in citation_edges
        if edge.get("edge_type") == edge_type
        and str(edge.get("source") or "") in node_ids
        and str(edge.get("target") or "") in node_ids
    )
    incoming = Counter(str(edge["target"]) for edge in edges)
    outgoing = Counter(str(edge["source"]) for edge in edges)
    degree = {
        identifier: incoming[identifier] + outgoing[identifier]
        for identifier in node_ids
    }
    component_sizes = citation_component_sizes(node_ids, edges)
    size_counts: dict[str, int] = {}
    for identifier in node_ids:
        record = record_by_id[identifier]
        raw_count = record.get("cited_by_count")
        if node_type == "patent":
            try:
                target_paper_count = int(
                    float(record.get("target_paper_count") or 0)
                )
            except (TypeError, ValueError):
                target_paper_count = 0
            raw_count = max(degree[identifier], target_paper_count)
        try:
            size_counts[identifier] = max(0, int(float(raw_count or 0)))
        except (TypeError, ValueError):
            size_counts[identifier] = degree[identifier]
    maximum_size_count = max(size_counts.values(), default=0)
    size_log_range = math.log1p(maximum_size_count)
    radii = {
        identifier: 10.0
        + (
            16.0
            * math.log1p(size_counts[identifier])
            / size_log_range
            if size_log_range > 0.0
            else 0.0
        )
        for identifier in node_ids
    }
    priority_limit = 24 if node_type == "paper" else 30
    priority_ids = {
        identifier
        for identifier in sorted(
            node_ids,
            key=lambda value: (-degree[value], value),
        )[:priority_limit]
        if degree[identifier] > 0
    }
    if node_type == "paper":
        group_keys = {
            identifier: str(record_by_id[identifier].get("domain") or "Unknown")
            for identifier in node_ids
        }
        palette = OPENALEX_DOMAIN_COLORS
    else:
        group_keys = {}
        for identifier in node_ids:
            group = primary_cpc_group(record_by_id[identifier])
            group_keys[identifier] = group[:1] if group else "Unknown"
        palette = CPC_SECTION_COLORS
    positions, layout_clusters, layout_roles, layout = topology_clustered_positions(
        node_ids,
        edges,
        radii,
    )

    gexf_namespace = "http://gexf.net/1.3"
    viz_namespace = "http://gexf.net/1.3/viz"
    ET.register_namespace("", gexf_namespace)
    ET.register_namespace("viz", viz_namespace)
    root = ET.Element("gexf", {"xmlns": gexf_namespace, "version": "1.3"})
    graph = ET.SubElement(
        root, "graph", {"mode": "static", "defaultedgetype": "directed"}
    )
    node_attrs = ET.SubElement(graph, "attributes", {"class": "node"})
    for args in [
        ("node_type", "node_type", "string"),
        ("full_title", "full_title", "string"),
        ("hover_label", "hover_label", "string"),
        ("authors", "authors", "string"),
        ("label_priority", "label_priority", "integer"),
        ("school", "school", "string"),
        ("semantic_group", "semantic_group", "string"),
        ("layout_cluster", "visual_layout_cluster", "string"),
        ("layout_role", "visual_layout_role", "string"),
        ("layout_anchor", "forceatlas_seed_anchor", "boolean"),
        ("component_size", "citation_component_size", "integer"),
        ("component_role", "citation_component_role", "string"),
        ("year", "publication_or_grant_year", "integer"),
        ("field", "science_field", "string"),
        ("subfield", "science_subfield", "string"),
        ("topic_id", "openalex_topic_id", "string"),
        ("topic", "science_topic", "string"),
        ("domain", "openalex_domain", "string"),
        ("cpc", "patent_cpc", "string"),
        ("cpc_group", "primary_cpc_group", "string"),
        ("cpc_section", "cpc_section", "string"),
        ("global_citations", "global_citations", "integer"),
        ("within_network_degree", "within_network_degree", "integer"),
        ("target_paper_count", "linked_selected_paper_count", "integer"),
        ("is_isolate", "is_isolate", "boolean"),
        ("doi", "doi", "string"),
    ]:
        add_attribute(node_attrs, *args)
    edge_attrs = ET.SubElement(graph, "attributes", {"class": "edge"})
    for args in [
        ("edge_type", "citation_relation", "string"),
        ("source_dataset", "source_dataset", "string"),
        ("citation_category", "citation_category", "string"),
        ("citation_date", "citation_date", "string"),
    ]:
        add_attribute(edge_attrs, *args)

    nodes = ET.SubElement(graph, "nodes")
    for identifier in sorted(node_ids):
        record = record_by_id[identifier]
        label = (
            display_label(record.get("title") or identifier)
            if node_type == "paper"
            else str(record.get("patent_id") or identifier).upper()
        )
        node = ET.SubElement(
            nodes,
            "node",
            {"id": f"{node_type}:{identifier}", "label": label},
        )
        values = ET.SubElement(node, "attvalues")
        attributes = {
            "node_type": node_type,
            "full_title": record.get("title") if node_type == "paper" else "",
            "hover_label": citation_hover_label(
                record,
                node_type,
                degree[identifier],
            ),
            "authors": ", ".join(json_list(record.get("matched_authors")))
            if node_type == "paper"
            else "",
            "label_priority": int(identifier in priority_ids),
            "school": record.get("school_name") or record.get("school"),
            "semantic_group": group_keys[identifier],
            "layout_cluster": layout_clusters[identifier],
            "layout_role": layout_roles[identifier],
            "layout_anchor": str(degree[identifier] == 0).lower(),
            "component_size": component_sizes[identifier],
            "component_role": (
                "isolate"
                if component_sizes[identifier] == 1
                else "small_component"
                if component_sizes[identifier] <= 3
                else "substantive_component"
            ),
            "year": record.get("publication_year"),
            "field": record.get("field"),
            "subfield": record.get("subfield"),
            "topic_id": record.get("topic_id"),
            "topic": record.get("topic"),
            "domain": record.get("domain"),
            "cpc": "|".join(json_list(record.get("cpc"))),
            "cpc_group": primary_cpc_group(record),
            "cpc_section": group_keys[identifier] if node_type == "patent" else "",
            "global_citations": record.get("cited_by_count"),
            "within_network_degree": degree[identifier],
            "target_paper_count": record.get("target_paper_count"),
            "is_isolate": str(degree[identifier] == 0).lower(),
            "doi": record.get("doi"),
        }
        for key, value in attributes.items():
            if value not in {None, ""}:
                ET.SubElement(values, "attvalue", {"for": key, "value": str(value)})
        x, y = positions[identifier]
        ET.SubElement(
            node,
            f"{{{viz_namespace}}}position",
            {"x": str(round(x, 3)), "y": str(round(y, 3)), "z": "0.0"},
        )
        ET.SubElement(
            node,
            f"{{{viz_namespace}}}size",
            {"value": str(round(radii[identifier], 3))},
        )
        color = semantic_color(group_keys[identifier], palette)
        if component_sizes[identifier] == 1:
            color["a"] = "0.58"
        elif component_sizes[identifier] <= 3:
            color["a"] = "0.72"
        ET.SubElement(node, f"{{{viz_namespace}}}color", color)

    edge_elements = ET.SubElement(graph, "edges")
    color_hex = EDGE_RELATION_COLORS[edge_type].lstrip("#")
    edge_alpha = str(EDGE_RELATION_OPACITY[edge_type])
    for index, edge in enumerate(edges, start=1):
        element = ET.SubElement(
            edge_elements,
            "edge",
            {
                "id": str(index),
                "source": f"{node_type}:{edge['source']}",
                "target": f"{node_type}:{edge['target']}",
                "weight": str(edge.get("weight") or 1.0),
            },
        )
        values = ET.SubElement(element, "attvalues")
        for key in ["edge_type", "source_dataset", "citation_category", "citation_date"]:
            if edge.get(key) not in {None, ""}:
                ET.SubElement(
                    values, "attvalue", {"for": key, "value": str(edge[key])}
                )
        ET.SubElement(
            element,
            f"{{{viz_namespace}}}color",
            {
                "r": str(int(color_hex[0:2], 16)),
                "g": str(int(color_hex[2:4], 16)),
                "b": str(int(color_hex[4:6], 16)),
                "a": edge_alpha,
            },
        )
        ET.SubElement(
            element,
            f"{{{viz_namespace}}}thickness",
            {"value": "0.85" if node_type == "paper" else "0.55"},
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return {
        "node_type": node_type,
        "nodes": len(node_ids),
        "edges": len(edges),
        "isolates": sum(value == 0 for value in degree.values()),
        "connected_nodes": sum(value > 0 for value in degree.values()),
        "node_size": (
            "log-scaled OpenAlex global citation count with visible minimum"
            if node_type == "paper"
            else "log-scaled patent citation/link count with visible minimum"
        ),
        "node_size_range": [10.0, 26.0],
        "priority_labels": len(priority_ids),
        "layout": layout,
    }


def citation_hover_label(
    record: dict[str, Any],
    node_type: str,
    within_network_degree: int,
) -> str:
    """Build the fixed-screen label used only during citation-node hover."""
    if node_type == "paper":
        title = display_label(
            record.get("title") or record.get("openalex_id") or "Paper",
            maximum=64,
        )
        year = str(record.get("publication_year") or "year unavailable")
        try:
            citations = int(float(record.get("cited_by_count") or 0))
        except (TypeError, ValueError):
            citations = 0
        return f"{year} | {citations:,} citations | {title}"
    patent = str(record.get("patent_id") or "Patent").upper()
    cpc = primary_cpc_group(record) or "CPC unavailable"
    return f"{patent} | CPC {cpc} | {within_network_degree:,} citation links"


@dataclass
class PilotSchool:
    school: str
    institution_name: str
    institution_id: str
    candidate_count: int
    random_sample_size: int
    eligible_first_or_last: int
    eligible_rate: float
    estimated_eligible_count: int
    sampled_top_10_count: int


def run_pilot(args: argparse.Namespace) -> int:
    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)
    client = OpenAlexClient(os.environ.get("OPENALEX_API_KEY", ""))
    reports: list[PilotSchool] = []
    for index, key in enumerate(args.schools):
        school = SCHOOLS[key]
        filters = school_filter(school, args.start_year, args.end_year)
        candidate_count = client.count(filters)
        works = client.sample(filters, args.sample_size, args.seed + index)
        records = [
            record
            for work in works
            if (record := paper_record(work, key, scope=args.institution_scope))
        ]
        rate = len(records) / len(works) if works else 0.0
        reports.append(
            PilotSchool(
                school=key,
                institution_name=school["name"],
                institution_id=school["openalex_id"],
                candidate_count=candidate_count,
                random_sample_size=len(works),
                eligible_first_or_last=len(records),
                eligible_rate=round(rate, 4),
                estimated_eligible_count=round(candidate_count * rate),
                sampled_top_10_count=sum(
                    bool(record.get("is_top_10_percent")) for record in records
                ),
            )
        )
        write_csv(root / key / "pilot-papers.csv", records, PAPER_COLUMNS)
    manifest = {
        "kind": "university-paper-patent-pilot",
        "generated_at": utc_now(),
        "time_window": [args.start_year, args.end_year],
        "institution_scope": args.institution_scope,
        "sample_seed": args.seed,
        "openalex_api_key_configured": bool(client.api_key),
        "openalex_calls": client.calls,
        "openalex_cost_usd": round(client.cost_usd, 6),
        "schools": [asdict(item) for item in reports],
        "limitations": [
            "Eligible counts are estimates from a reproducible random sample.",
            "Patent linkage and CPC metadata are not included in this pilot.",
            "The 2021-2026 interval is right-censored for patent impact.",
        ],
    }
    path = root / "pilot-report.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"Wrote {path}")
    return 0


def run_fetch(args: argparse.Namespace) -> int:
    root = Path(args.output_root)
    client = OpenAlexClient(os.environ.get("OPENALEX_API_KEY", ""))
    if args.max_candidates is None and not client.api_key:
        raise SystemExit(
            "Full OpenAlex retrieval requires OPENALEX_API_KEY in .env. "
            "Use --max-candidates for a bounded pilot."
        )
    if args.max_candidates is None:
        return run_fetch_sharded(args)
    for key in args.schools:
        school = SCHOOLS[key]
        filters = school_filter(school, args.start_year, args.end_year)
        output = root / key / (
            "papers-full.csv" if args.max_candidates is None else "papers-bounded.csv"
        )
        state_path = output.with_suffix(".fetch-state.json")
        output.parent.mkdir(parents=True, exist_ok=True)
        cursor = "*"
        candidates_seen = 0
        eligible_written = 0
        existing_ids: set[str] = set()
        mode = "w"
        if state_path.exists() and output.exists() and not args.restart:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state.get("completed"):
                print(f"{key}: retrieval already complete at {output}")
                continue
            cursor = str(state.get("next_cursor") or "*")
            candidates_seen = int(state.get("candidates_seen") or 0)
            eligible_written = int(state.get("eligible_written") or 0)
            existing_ids = {
                str(row.get("openalex_id") or "")
                for row in read_csv_rows(output)
                if row.get("openalex_id")
            }
            mode = "a"
        with output.open(mode, encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=PAPER_COLUMNS)
            if mode == "w":
                writer.writeheader()
            while cursor:
                rows, next_cursor = client.works_page(
                    filters,
                    cursor,
                    sort=(
                        "citation_normalized_percentile.value:desc,"
                        "cited_by_count:desc"
                    ),
                )
                if not rows:
                    cursor = ""
                    break
                remaining = (
                    None
                    if args.max_candidates is None
                    else max(0, args.max_candidates - candidates_seen)
                )
                page_rows = rows if remaining is None else rows[:remaining]
                for work in page_rows:
                    candidates_seen += 1
                    record = paper_record(
                        work, key, scope=args.institution_scope
                    )
                    if not record or record["openalex_id"] in existing_ids:
                        continue
                    writer.writerow(
                        {
                            column: csv_value(record.get(column, ""))
                            for column in PAPER_COLUMNS
                        }
                    )
                    existing_ids.add(str(record["openalex_id"]))
                    eligible_written += 1
                handle.flush()
                cursor = next_cursor
                state_path.write_text(
                    json.dumps(
                        {
                            "school": key,
                            "next_cursor": cursor,
                            "candidates_seen": candidates_seen,
                            "eligible_written": eligible_written,
                            "updated_at": utc_now(),
                        },
                        indent=2,
                        sort_keys=True,
                    ),
                    encoding="utf-8",
                )
                if (
                    args.max_candidates is not None
                    and candidates_seen >= args.max_candidates
                ):
                    cursor = ""
                    break
        state_path.write_text(
            json.dumps(
                {
                    "school": key,
                    "next_cursor": "",
                    "candidates_seen": candidates_seen,
                    "eligible_written": eligible_written,
                    "completed": True,
                    "updated_at": utc_now(),
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        output.with_suffix(".manifest.json").write_text(
            json.dumps(
                {
                    "kind": "full" if args.max_candidates is None else "bounded",
                    "generated_at": utc_now(),
                    "school": key,
                    "institution": school,
                    "time_window": [args.start_year, args.end_year],
                    "institution_scope": args.institution_scope,
                    "candidate_limit": args.max_candidates,
                    "candidates_seen": candidates_seen,
                    "eligible_papers_written": eligible_written,
                    "retrieval_status": "complete",
                    "resumable_checkpoint": str(state_path),
                    "openalex_calls_total": client.calls,
                    "openalex_cost_usd_total": round(client.cost_usd, 6),
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        print(f"{key}: wrote {eligible_written} eligible papers to {output}")
    return 0


def run_build(args: argparse.Namespace) -> int:
    root = Path(args.output_root)
    reliance = Path(args.reliance_csv)
    if not reliance.exists():
        raise SystemExit(f"Reliance file not found: {reliance}")
    cpc_path = Path(args.cpc_table) if args.cpc_table else None
    if args.papers and len(args.schools) != 1:
        raise SystemExit("--papers can only be used with one school")

    prepared: dict[str, dict[str, Any]] = {}
    cached_paper_references: dict[str, list[str]] = {}
    cached_reference_ids: set[str] = set()
    cached_cpc: dict[str, list[str]] = {}
    cached_patent_ids: set[str] = set()
    cached_patent_citations: list[dict[str, Any]] = []
    reusable_prior_samples = True
    requested_patent_citations = (
        Path(args.patent_citations) if args.patent_citations else None
    )
    for key in args.schools:
        school_root = root / key
        papers_path = (
            Path(args.papers) if args.papers else school_root / "papers-full.csv"
        )
        if not papers_path.exists():
            bounded = school_root / "papers-bounded.csv"
            papers_path = bounded if bounded.exists() else papers_path
        if not papers_path.exists():
            raise SystemExit(f"Paper file not found for {key}: {papers_path}")
        papers = read_papers(papers_path)
        selected = select_top_fraction(papers, args.top_percent)
        prepared[key] = {
            "root": school_root,
            "papers_path": papers_path,
            "papers": papers,
            "selected": selected,
            "selected_ids": {
                str(paper["openalex_id"]) for paper in selected
            },
        }
        previous_sample_path = school_root / "sample-papers.csv"
        previous_manifest_path = school_root / "sample-manifest.json"
        if previous_sample_path.exists() and previous_manifest_path.exists():
            try:
                previous_manifest = json.loads(
                    previous_manifest_path.read_text(encoding="utf-8")
                )
            except (json.JSONDecodeError, OSError):
                previous_manifest = {}
            previous_patent_source = (
                previous_manifest.get("patent_citation_enrichment") or {}
            ).get("source")
            prior_is_compatible = (
                float(previous_manifest.get("top_percent") or 0.0)
                >= float(args.top_percent)
                and int(previous_manifest.get("minimum_reliance_confidence") or 0)
                == int(args.min_confidence)
                and bool(previous_manifest.get("applicant_only"))
                == bool(args.applicant_only)
                and Path(str(previous_manifest.get("source_reliance") or "")).resolve()
                == reliance.resolve()
                and (
                    not cpc_path
                    or Path(str(previous_manifest.get("source_cpc") or "")).resolve()
                    == cpc_path.resolve()
                )
                and (
                    not requested_patent_citations
                    or Path(str(previous_patent_source or "")).resolve()
                    == requested_patent_citations.resolve()
                )
            )
            reusable_prior_samples = reusable_prior_samples and prior_is_compatible
            enrichment = previous_manifest.get("openalex_citation_enrichment") or {}
            if enrichment.get("status") == "retrieved":
                for paper in read_papers(previous_sample_path):
                    paper_id = compact_openalex_id(paper.get("openalex_id"), "W")
                    if not paper_id:
                        continue
                    cached_reference_ids.add(paper_id)
                    cached_paper_references[paper_id] = json_list(
                        paper.get("referenced_works")
                    )
            if prior_is_compatible:
                previous_patents_path = school_root / "sample-patents.csv"
                previous_patent_edges_path = (
                    school_root / "sample-patent-citations.csv"
                )
                if previous_patents_path.exists() and previous_patent_edges_path.exists():
                    for patent in read_csv_rows(previous_patents_path):
                        patent_id = str(patent.get("patent_id") or "")
                        patent_number = str(patent.get("patent_number") or "")
                        if patent_id:
                            cached_patent_ids.add(patent_id)
                        if patent_number:
                            cached_cpc[patent_number] = json_list(patent.get("cpc"))
                    cached_patent_citations.extend(
                        read_csv_rows(previous_patent_edges_path)
                    )
                else:
                    reusable_prior_samples = False
        else:
            reusable_prior_samples = False

    union_ids = set().union(
        *(item["selected_ids"] for item in prepared.values())
    )
    all_edges, scan = scan_reliance(
        reliance,
        union_ids,
        min_confidence=args.min_confidence,
        applicant_only=args.applicant_only,
    )
    all_patent_numbers = {edge["patent_number"] for edge in all_edges}
    can_reuse_patent_subset = reusable_prior_samples and {
        edge["source"] for edge in all_edges
    }.issubset(cached_patent_ids)
    all_cpc = (
        {
            patent_number: cached_cpc.get(patent_number, [])
            for patent_number in all_patent_numbers
        }
        if can_reuse_patent_subset
        else (read_cpc_table(cpc_path, all_patent_numbers) if cpc_path else {})
    )

    for item in prepared.values():
        selected = item["selected"]
        selected_ids = item["selected_ids"]
        item_edges = [
            edge for edge in all_edges if edge["target"] in selected_ids
        ]
        linked_ids = {edge["target"] for edge in item_edges}
        linked_papers = [
            paper
            for paper in selected
            if paper.get("openalex_id") in linked_ids
        ]
        patent_ids = {edge["source"] for edge in item_edges}
        patent_numbers = {
            edge["source"]: edge["patent_number"] for edge in item_edges
        }
        item.update(
            {
                "edges": item_edges,
                "linked_papers": linked_papers,
                "patent_ids": patent_ids,
                "patent_numbers": patent_numbers,
            }
        )

    linked_paper_ids = {
        str(paper["openalex_id"])
        for item in prepared.values()
        for paper in item["linked_papers"]
    }
    paper_references: dict[str, list[str]] = {
        paper_id: cached_paper_references[paper_id]
        for paper_id in linked_paper_ids
        if paper_id in cached_reference_ids
    }
    openalex_citation_client = OpenAlexClient(
        os.environ.get("OPENALEX_API_KEY", "")
    )
    paper_citation_status = "skipped_by_flag"
    if not args.skip_paper_citations:
        missing_reference_ids = linked_paper_ids - cached_reference_ids
        if not missing_reference_ids:
            paper_citation_status = "retrieved"
        elif not openalex_citation_client.api_key:
            paper_citation_status = "missing_api_key"
            print(
                "Some paper-paper citations skipped: OPENALEX_API_KEY is not "
                "configured and the local reference cache is incomplete."
            )
        else:
            paper_references.update(
                openalex_citation_client.references_for(missing_reference_ids)
            )
            paper_citation_status = "retrieved"

    patent_number_to_node = {
        number: patent_id
        for item in prepared.values()
        for patent_id, number in item["patent_numbers"].items()
        if number
    }
    all_patent_citations: list[dict[str, Any]] = []
    patent_citation_scan: dict[str, Any] = {
        "status": (
            "skipped_by_flag"
            if args.skip_patent_citations
            else "missing_input"
        ),
        "source": "not_configured",
        "rows_scanned": 0,
        "rows_matched": 0,
    }
    patent_citation_path = requested_patent_citations
    if patent_citation_path:
        if not patent_citation_path.exists():
            raise SystemExit(
                f"Patent citation file not found: {patent_citation_path}"
            )
        if can_reuse_patent_subset:
            current_patent_ids = set(patent_number_to_node.values())
            all_patent_citations = deduplicate_edges(
                edge
                for edge in cached_patent_citations
                if edge.get("source") in current_patent_ids
                and edge.get("target") in current_patent_ids
            )
            patent_citation_scan = {
                "status": "retrieved",
                "source": str(patent_citation_path),
                "rows_scanned": 0,
                "rows_matched": len(all_patent_citations),
                "reuse": "filtered_from_compatible_prior_sample",
            }
        else:
            all_patent_citations, patent_citation_scan = scan_patent_citations(
                patent_citation_path,
                patent_number_to_node,
            )
        patent_citation_scan["status"] = "retrieved"
        patent_citation_scan["source"] = str(patent_citation_path)
    elif not args.skip_patent_citations:
        patentsview_key = os.environ.get("PATENTSVIEW_API_KEY", "").strip()
        if patentsview_key:
            patentsview_client = PatentsViewClient(
                patentsview_key,
                endpoint=os.environ.get(
                    "PATENTSVIEW_API_URL", PATENTSVIEW_API
                ),
            )
            all_patent_citations = patentsview_client.induced_citations(
                patent_number_to_node
            )
            patent_citation_scan = {
                "status": "retrieved",
                "source": patentsview_client.endpoint,
                "api_calls": patentsview_client.calls,
                "rows_matched": len(all_patent_citations),
            }
        else:
            print(
                "Patent-patent citations skipped: provide --patent-citations "
                "or configure PATENTSVIEW_API_KEY."
            )

    for key, item in prepared.items():
        school_root = item["root"]
        papers_path = item["papers_path"]
        papers = item["papers"]
        selected = item["selected"]
        selected_ids = item["selected_ids"]
        edges = item["edges"]
        linked_papers = item["linked_papers"]
        patent_ids = item["patent_ids"]
        patent_numbers = item["patent_numbers"]
        for paper in linked_papers:
            paper["referenced_works"] = paper_references.get(
                str(paper.get("openalex_id") or ""),
                json_list(paper.get("referenced_works")),
            )
        paper_citations = build_paper_citation_edges(
            linked_papers,
            paper_references if paper_references else None,
        )
        patent_citations = [
            edge
            for edge in all_patent_citations
            if edge["source"] in patent_ids and edge["target"] in patent_ids
        ]
        patent_edge_counts = Counter(edge["source"] for edge in edges)
        cpc = {
            patent_id: all_cpc[patent_number]
            for patent_id, patent_number in patent_numbers.items()
            if patent_number in all_cpc
        }
        write_csv(
            school_root / "sample-papers.csv",
            linked_papers,
            SAMPLE_PAPER_COLUMNS,
        )
        write_csv(
            school_root / "sample-edges.csv",
            edges,
            [
                "source",
                "patent_number",
                "target",
                "patent_id_raw",
                "reference_type",
                "confidence",
                "where_found",
            ],
        )
        patent_rows = [
            {
                "patent_id": patent_id,
                "patent_number": patent_numbers.get(patent_id, ""),
                "cpc": cpc.get(patent_id, []),
                "primary_cpc_group": (
                    cpc.get(patent_id, [""])[0] if cpc.get(patent_id) else ""
                ),
                "cpc_section": (
                    cpc.get(patent_id, [""])[0][:1] if cpc.get(patent_id) else ""
                ),
                "target_paper_count": patent_edge_counts[patent_id],
            }
            for patent_id in sorted(patent_ids)
        ]
        write_csv(
            school_root / "sample-patents.csv",
            patent_rows,
            CITATION_ONLY_PATENT_COLUMNS,
        )
        write_csv(
            school_root / "sample-paper-citations.csv",
            paper_citations,
            MULTIPLEX_EDGE_COLUMNS,
        )
        write_csv(
            school_root / "sample-patent-citations.csv",
            patent_citations,
            MULTIPLEX_EDGE_COLUMNS,
        )
        multiplex_edges = deduplicate_edges(
            [
                *(patent_paper_edge(edge) for edge in edges),
                *paper_citations,
                *patent_citations,
            ]
        )
        write_csv(
            school_root / "sample-all-edges.csv",
            multiplex_edges,
            MULTIPLEX_EDGE_COLUMNS,
        )
        gexf_path = school_root / f"{key}-paper-patent-sample.gexf"
        write_gexf(
            gexf_path,
            linked_papers,
            edges,
            cpc,
            paper_citations=paper_citations,
            patent_citations=patent_citations,
        )
        overview = build_overview_for_school(
            school_root, min_edge_count=args.min_overview_edge_count
        )
        manifest = {
            "kind": "university-paper-patent-gephi-sample",
            "relation_model": "multiplex_citations",
            "generated_at": utc_now(),
            "school": key,
            "source_papers": str(papers_path),
            "source_reliance": str(reliance),
            "source_cpc": str(cpc_path) if cpc_path else None,
            "top_percent": args.top_percent,
            "impact_ranking": (
                "OpenAlex citation_normalized_percentile.value, then cited_by_count"
            ),
            "minimum_reliance_confidence": args.min_confidence,
            "applicant_only": args.applicant_only,
            "papers_before_sampling": len(papers),
            "papers_selected_by_impact": len(selected),
            "linked_papers": len(linked_papers),
            "patents": len(patent_ids),
            "edges": len(edges),
            "edges_by_type": {
                "paper_paper": len(paper_citations),
                "patent_paper": len(edges),
                "patent_patent": len(patent_citations),
            },
            "multiplex_edges": len(multiplex_edges),
            "patents_with_cpc": sum(bool(cpc.get(item)) for item in patent_ids),
            "reliance_scan": {
                **scan,
                "selected_papers_across_all_schools": len(union_ids),
            },
            "openalex_citation_enrichment": {
                "status": paper_citation_status,
                "source": "OpenAlex referenced_works",
                "enabled": not args.skip_paper_citations,
                "api_calls": openalex_citation_client.calls,
                "cost_usd": round(openalex_citation_client.cost_usd, 6),
                "papers_reused_from_local_cache": len(
                    {
                        str(paper.get("openalex_id") or "")
                        for paper in linked_papers
                    }
                    & cached_reference_ids
                ),
                "papers_with_reference_lists": sum(
                    bool(paper.get("referenced_works"))
                    for paper in linked_papers
                ),
            },
            "patent_citation_enrichment": patent_citation_scan,
            "gexf": str(gexf_path),
            "layout": {
                **BOUNDED_COLUMN_LAYOUT,
                "left_node_type": "paper",
                "right_node_type": "patent",
            },
            "overview": overview,
            "limitations": [
                "Recent papers are right-censored for patent impact.",
                (
                    "Patent CPC metadata was not supplied."
                    if not cpc_path
                    else "CPC coverage depends on the supplied PatentsView table."
                ),
                *(
                    ["Paper-paper citations were not available for this build."]
                    if paper_citation_status != "retrieved"
                    else []
                ),
                *(
                    ["Patent-patent citations were not available for this build."]
                    if patent_citation_scan.get("status") != "retrieved"
                    else []
                ),
                *(
                    [
                        "Patent-patent citation coverage ends at the "
                        "2024-12-31 PatentsView snapshot."
                    ]
                    if patent_citation_path
                    and patent_citation_path.suffix.lower() == ".zip"
                    else []
                ),
            ],
        }
        (school_root / "sample-manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        print(json.dumps(manifest, indent=2))
    return 0


def cached_openalex_references(
    client: OpenAlexClient,
    work_ids: Iterable[str],
    cache_path: Path,
) -> dict[str, list[str]]:
    selected_ids = sorted(
        {
            compact_openalex_id(value, "W")
            for value in work_ids
            if compact_openalex_id(value, "W")
        }
    )
    references: dict[str, list[str]] = {}
    if cache_path.exists():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        references = {
            compact_openalex_id(key, "W"): [
                compact_openalex_id(value, "W")
                for value in values
                if compact_openalex_id(value, "W")
            ]
            for key, values in (payload.get("references") or {}).items()
            if compact_openalex_id(key, "W") and isinstance(values, list)
        }
    missing = [identifier for identifier in selected_ids if identifier not in references]
    if missing and not client.api_key:
        raise SystemExit(
            "Pure paper citation retrieval requires OPENALEX_API_KEY in .env "
            "until the local reference cache is complete."
        )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    selection_hash = hashlib.sha256("\n".join(selected_ids).encode("utf-8")).hexdigest()
    for start in range(0, len(missing), 100):
        batch = missing[start : start + 100]
        retrieved = client.references_for(batch)
        for identifier in batch:
            references[identifier] = retrieved.get(identifier, [])
        temporary = cache_path.with_suffix(cache_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(
                {
                    "kind": "openalex-reference-cache",
                    "updated_at": utc_now(),
                    "selection_hash": selection_hash,
                    "selected_papers": len(selected_ids),
                    "cached_papers": sum(
                        identifier in references for identifier in selected_ids
                    ),
                    "references": references,
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        temporary.replace(cache_path)
        print(
            f"OpenAlex references: cached {min(start + len(batch), len(missing))}/"
            f"{len(missing)} missing paper(s).",
            flush=True,
        )
    return {identifier: references.get(identifier, []) for identifier in selected_ids}


def run_build_citation_only(args: argparse.Namespace) -> int:
    root = Path(args.output_root)
    percentage_label = f"{args.top_percent:g}"
    percentage_slug = percentage_label.replace(".", "-")
    client = OpenAlexClient(os.environ.get("OPENALEX_API_KEY", ""))
    for school in args.schools:
        school_root = root / school
        papers_path = school_root / "papers-full.csv"
        if not papers_path.exists():
            raise SystemExit(f"Full paper file not found for {school}: {papers_path}")
        all_papers = read_papers(papers_path)
        selected_papers = select_top_fraction(all_papers, args.top_percent)
        selected_ids = {
            str(paper.get("openalex_id") or "") for paper in selected_papers
        }
        output_root = school_root / "citation-only" / f"top-{percentage_slug}-percent"
        reference_cache = output_root / "openalex-paper-references.json"
        if not reference_cache.exists():
            reusable_references: dict[str, list[str]] = {}
            for candidate in sorted(
                (school_root / "citation-only").glob(
                    "top-*-percent/openalex-paper-references.json"
                )
            ):
                try:
                    payload = json.loads(candidate.read_text(encoding="utf-8"))
                except (json.JSONDecodeError, OSError):
                    continue
                for identifier, values in (payload.get("references") or {}).items():
                    normalized = compact_openalex_id(identifier, "W")
                    if normalized in selected_ids and isinstance(values, list):
                        reusable_references[normalized] = [
                            compact_openalex_id(value, "W")
                            for value in values
                            if compact_openalex_id(value, "W")
                        ]
            if selected_ids.issubset(reusable_references):
                reference_cache.parent.mkdir(parents=True, exist_ok=True)
                reference_cache.write_text(
                    json.dumps(
                        {
                            "kind": "openalex-reference-cache",
                            "updated_at": utc_now(),
                            "selection_hash": hashlib.sha256(
                                "\n".join(sorted(selected_ids)).encode("utf-8")
                            ).hexdigest(),
                            "selected_papers": len(selected_ids),
                            "cached_papers": len(selected_ids),
                            "references": reusable_references,
                            "reuse": "filtered_from_compatible_larger_sample",
                        },
                        indent=2,
                        sort_keys=True,
                    ),
                    encoding="utf-8",
                )
        calls_before = client.calls
        cost_before = client.cost_usd
        references = cached_openalex_references(
            client,
            selected_ids,
            reference_cache,
        )
        paper_edges = build_paper_citation_edges(selected_papers, references)
        paper_nodes_path = output_root / "paper-nodes.csv"
        paper_edges_path = output_root / "paper-citations.csv"
        paper_gexf_path = output_root / f"{school}-paper-citations.gexf"
        write_csv(paper_nodes_path, selected_papers, PAPER_COLUMNS)
        write_csv(paper_edges_path, paper_edges, MULTIPLEX_EDGE_COLUMNS)
        paper_stats = write_citation_only_gexf(
            paper_gexf_path,
            "paper",
            selected_papers,
            paper_edges,
        )
        paper_aggregation_graphs: dict[str, dict[str, Any]] = {}
        for level in PAPER_AGGREGATION_LEVELS:
            aggregate_nodes, aggregate_edges = paper_category_graph_rows(
                selected_papers,
                paper_edges,
                level,
                school=school,
            )
            aggregate_nodes_path = output_root / f"paper-{level}-nodes.csv"
            aggregate_edges_path = output_root / f"paper-{level}-citations.csv"
            aggregate_gexf_path = (
                output_root / f"{school}-paper-{level}-citations.gexf"
            )
            write_csv(
                aggregate_nodes_path,
                aggregate_nodes,
                PAPER_AGGREGATE_NODE_COLUMNS,
            )
            write_csv(
                aggregate_edges_path,
                aggregate_edges,
                PAPER_AGGREGATE_EDGE_COLUMNS,
            )
            aggregate_stats = write_paper_category_gexf(
                aggregate_gexf_path,
                aggregate_nodes,
                aggregate_edges,
                level,
            )
            paper_aggregation_graphs[level] = {
                **aggregate_stats,
                "nodes_csv": str(aggregate_nodes_path),
                "edges_csv": str(aggregate_edges_path),
                "gexf": str(aggregate_gexf_path),
                "source": (
                    f"top-{percentage_label}% pure-paper graph / "
                    "OpenAlex referenced_works"
                ),
            }

        sample_manifest_path = school_root / "sample-manifest.json"
        patent_nodes_path = school_root / "sample-patents.csv"
        patent_edges_path = school_root / "sample-patent-citations.csv"
        if not sample_manifest_path.exists() or not patent_nodes_path.exists() or not patent_edges_path.exists():
            raise SystemExit(
                f"Patent sample inputs are incomplete for {school}; run build-gephi first."
            )
        sample_manifest = json.loads(sample_manifest_path.read_text(encoding="utf-8"))
        sample_percent = float(sample_manifest.get("top_percent") or 0.0)
        if not math.isclose(sample_percent, args.top_percent, rel_tol=0.0, abs_tol=1e-9):
            raise SystemExit(
                f"{school} patent sample uses top {sample_percent:g}%, but the requested "
                f"citation-only build uses top {args.top_percent:g}%. Rebuild the sample first."
            )
        patent_records = read_csv_rows(patent_nodes_path)
        for record in patent_records:
            record.setdefault("school", school)
            record.setdefault("school_name", SCHOOLS[school]["name"])
        patent_edges = read_csv_rows(patent_edges_path)
        pure_patent_nodes_path = output_root / "patent-nodes.csv"
        pure_patent_edges_path = output_root / "patent-citations.csv"
        patent_gexf_path = output_root / f"{school}-patent-citations.gexf"
        write_csv(
            pure_patent_nodes_path,
            patent_records,
            CITATION_ONLY_PATENT_COLUMNS,
        )
        write_csv(
            pure_patent_edges_path,
            patent_edges,
            MULTIPLEX_EDGE_COLUMNS,
        )
        patent_stats = write_citation_only_gexf(
            patent_gexf_path,
            "patent",
            patent_records,
            patent_edges,
        )
        manifest = {
            "kind": "university-citation-only-pair",
            "generated_at": utc_now(),
            "school": school,
            "time_window": [args.start_year, args.end_year],
            "top_percent": args.top_percent,
            "paper_selection": {
                "definition": (
                    "Top fraction of the complete institution paper corpus, ranked by "
                    "OpenAlex citation_normalized_percentile.value and then cited_by_count."
                ),
                "papers_before_sampling": len(all_papers),
                "papers_selected": len(selected_papers),
                "includes_isolates": True,
            },
            "paper_graph": {
                **paper_stats,
                "nodes_csv": str(paper_nodes_path),
                "edges_csv": str(paper_edges_path),
                "gexf": str(paper_gexf_path),
                "source": "OpenAlex referenced_works",
                "api_calls_this_run": client.calls - calls_before,
                "api_cost_usd_this_run": round(client.cost_usd - cost_before, 6),
                "reference_cache": str(reference_cache),
            },
            "paper_aggregation_graphs": paper_aggregation_graphs,
            "patent_graph": {
                **patent_stats,
                "nodes_csv": str(pure_patent_nodes_path),
                "edges_csv": str(pure_patent_edges_path),
                "gexf": str(patent_gexf_path),
                "source": sample_manifest.get("patent_citation_enrichment", {}).get(
                    "source"
                ),
                "selection_boundary": (
                    "Patents citing the selected top-paper sample, with induced "
                    "patent-to-patent citation edges."
                ),
                "includes_isolates": True,
            },
            "excluded_relations": ["patent_paper"],
        }
        manifest_path = output_root / "citation-only-manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        print(
            f"{school}: paper-only {paper_stats['nodes']} nodes / "
            f"{paper_stats['edges']} edges; patent-only {patent_stats['nodes']} nodes / "
            f"{patent_stats['edges']} edges."
        )
        print(f"Wrote {manifest_path}")
    return 0


def run_build_overview(args: argparse.Namespace) -> int:
    root = Path(args.output_root)
    school_roots = [root / key for key in args.schools]
    patent_numbers: set[str] = set()
    for school_root in school_roots:
        path = school_root / "sample-patents.csv"
        if path.exists():
            patent_numbers.update(
                patent_number_key(row.get("patent_number"))
                for row in read_csv_rows(path)
                if patent_number_key(row.get("patent_number"))
            )
    cpc_path = Path(args.cpc_table) if args.cpc_table else None
    cpc_by_patent_number = (
        read_cpc_table(cpc_path, patent_numbers) if cpc_path else None
    )
    for key in args.schools:
        school_root = root / key
        required = [
            school_root / "sample-papers.csv",
            school_root / "sample-patents.csv",
            school_root / "sample-edges.csv",
        ]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise SystemExit(
                f"Cannot build {key} overview; missing: {', '.join(missing)}"
            )
        manifest = build_overview_for_school(
            school_root,
            min_edge_count=args.min_edge_count,
            cpc_by_patent_number=cpc_by_patent_number,
        )
        print(json.dumps(manifest, indent=2))
    return 0


def fetch_year_shard(
    *,
    root: Path,
    school_key: str,
    year: int,
    institution_scope: str,
    api_key: str,
    restart: bool,
    stop_event: threading.Event,
) -> dict[str, Any]:
    school = SCHOOLS[school_key]
    shard_root = root / school_key / "papers-full-shards"
    output = shard_root / f"{year}.csv"
    state_path = shard_root / f"{year}.fetch-state.json"
    shard_root.mkdir(parents=True, exist_ok=True)
    if restart:
        output.unlink(missing_ok=True)
        state_path.unlink(missing_ok=True)

    cursor = "*"
    candidates_seen = 0
    eligible_written = 0
    prior_calls = 0
    prior_cost = 0.0
    existing_ids: set[str] = set()
    mode = "w"
    if state_path.exists() and output.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("completed"):
            return state
        cursor = str(state.get("next_cursor") or "*")
        candidates_seen = int(state.get("candidates_seen") or 0)
        eligible_written = int(state.get("eligible_written") or 0)
        prior_calls = int(state.get("openalex_calls") or 0)
        prior_cost = float(state.get("openalex_cost_usd") or 0)
        existing_ids = {
            str(row.get("openalex_id") or "")
            for row in read_csv_rows(output)
            if row.get("openalex_id")
        }
        mode = "a"

    client = OpenAlexClient(api_key)
    filters = school_filter(school, year, year)
    with output.open(mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PAPER_COLUMNS)
        if mode == "w":
            writer.writeheader()
        while cursor:
            if stop_event.is_set():
                raise OpenAlexError("Retrieval paused after another shard failed.")
            try:
                rows, next_cursor = client.works_page(
                    filters,
                    cursor,
                    sort=(
                        "citation_normalized_percentile.value:desc,"
                        "cited_by_count:desc"
                    ),
                )
            except OpenAlexError:
                stop_event.set()
                raise
            if not rows:
                cursor = ""
                break
            for work in rows:
                candidates_seen += 1
                record = paper_record(
                    work, school_key, scope=institution_scope
                )
                if not record or record["openalex_id"] in existing_ids:
                    continue
                writer.writerow(
                    {
                        column: csv_value(record.get(column, ""))
                        for column in PAPER_COLUMNS
                    }
                )
                existing_ids.add(str(record["openalex_id"]))
                eligible_written += 1
            handle.flush()
            cursor = next_cursor
            state_path.write_text(
                json.dumps(
                    {
                        "school": school_key,
                        "year": year,
                        "next_cursor": cursor,
                        "candidates_seen": candidates_seen,
                        "eligible_written": eligible_written,
                        "openalex_calls": prior_calls + client.calls,
                        "openalex_cost_usd": round(
                            prior_cost + client.cost_usd, 6
                        ),
                        "updated_at": utc_now(),
                    },
                    indent=2,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )

    state = {
        "school": school_key,
        "year": year,
        "next_cursor": "",
        "candidates_seen": candidates_seen,
        "eligible_written": eligible_written,
        "openalex_calls": prior_calls + client.calls,
        "openalex_cost_usd": round(prior_cost + client.cost_usd, 6),
        "completed": True,
        "updated_at": utc_now(),
    }
    state_path.write_text(
        json.dumps(state, indent=2, sort_keys=True), encoding="utf-8"
    )
    return state


def merge_year_shards(
    root: Path,
    school_key: str,
    years: range,
    states: list[dict[str, Any]],
    *,
    institution_scope: str,
) -> Path:
    school_root = root / school_key
    output = school_root / "papers-full.csv"
    temporary = output.with_suffix(".csv.tmp")
    eligible_written = 0
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PAPER_COLUMNS)
        writer.writeheader()
        for year in years:
            shard = school_root / "papers-full-shards" / f"{year}.csv"
            for row in read_csv_rows(shard):
                writer.writerow({column: row.get(column, "") for column in PAPER_COLUMNS})
                eligible_written += 1
    temporary.replace(output)
    manifest = {
        "kind": "full",
        "generated_at": utc_now(),
        "school": school_key,
        "institution": SCHOOLS[school_key],
        "time_window": [years.start, years.stop - 1],
        "institution_scope": institution_scope,
        "candidates_seen": sum(int(state["candidates_seen"]) for state in states),
        "eligible_papers_written": eligible_written,
        "retrieval_status": "complete",
        "year_shards": len(states),
        "openalex_calls_total": sum(
            int(state.get("openalex_calls") or 0) for state in states
        ),
        "openalex_cost_usd_total": round(
            sum(float(state.get("openalex_cost_usd") or 0) for state in states),
            6,
        ),
    }
    output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return output


def run_fetch_sharded(args: argparse.Namespace) -> int:
    root = Path(args.output_root)
    api_key = os.environ.get("OPENALEX_API_KEY", "").strip()
    years = range(args.start_year, args.end_year + 1)
    for key in args.schools:
        stop_event = threading.Event()
        states: list[dict[str, Any]] = []
        errors: list[tuple[int, Exception]] = []
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=args.workers
        ) as executor:
            futures = {
                executor.submit(
                    fetch_year_shard,
                    root=root,
                    school_key=key,
                    year=year,
                    institution_scope=args.institution_scope,
                    api_key=api_key,
                    restart=args.restart,
                    stop_event=stop_event,
                ): year
                for year in years
            }
            for future in concurrent.futures.as_completed(futures):
                year = futures[future]
                try:
                    state = future.result()
                except Exception as error:
                    errors.append((year, error))
                    stop_event.set()
                    continue
                states.append(state)
                print(
                    f"{key} {year}: {state['eligible_written']} eligible / "
                    f"{state['candidates_seen']} candidates",
                    flush=True,
                )
        if errors:
            first_year, first_error = errors[0]
            raise SystemExit(
                f"{key}: full retrieval paused at year {first_year}: {first_error}. "
                "Completed year shards and cursors were preserved; rerun the "
                "same command to continue."
            )
        states.sort(key=lambda state: int(state["year"]))
        output = merge_year_shards(
            root,
            key,
            years,
            states,
            institution_scope=args.institution_scope,
        )
        print(
            f"{key}: merged {sum(int(s['eligible_written']) for s in states)} "
            f"eligible papers into {output}",
            flush=True,
        )
    return 0


def download_resumable(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    headers = {"User-Agent": USER_AGENT}
    existing = temporary.stat().st_size if temporary.exists() else 0
    if existing:
        headers["Range"] = f"bytes={existing}-"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=120) as response:
        partial = existing > 0 and getattr(response, "status", 200) == 206
        if existing and not partial:
            existing = 0
        mode = "ab" if partial else "wb"
        content_length = int(response.headers.get("Content-Length") or 0)
        total = existing + content_length if content_length else 0
        downloaded = existing
        next_report = downloaded + 256 * 1024 * 1024
        with temporary.open(mode) as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                downloaded += len(chunk)
                if downloaded >= next_report:
                    suffix = f" / {total / 1024**3:.2f} GiB" if total else ""
                    print(
                        f"Downloaded {downloaded / 1024**3:.2f} GiB{suffix}",
                        flush=True,
                    )
                    next_report += 256 * 1024 * 1024
    temporary.replace(target)


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def run_download_reliance(args: argparse.Namespace) -> int:
    target = Path(args.output)
    download_resumable(RELIANCE_URL, target)
    print(f"Downloaded Reliance on Science citations to {target}")
    return 0


def run_download_cpc(args: argparse.Namespace) -> int:
    target = Path(args.output)
    archive = target.with_suffix(".zip")
    download_resumable(CPC_SNAPSHOT_URL, archive)
    actual_md5 = file_md5(archive)
    if actual_md5 != CPC_SNAPSHOT_MD5:
        raise SystemExit(
            f"CPC archive checksum mismatch: expected {CPC_SNAPSHOT_MD5}, "
            f"received {actual_md5}"
        )
    with zipfile.ZipFile(archive) as package:
        candidates = [
            name
            for name in package.namelist()
            if name.lower().endswith((".tsv", ".csv", ".txt"))
        ]
        if len(candidates) != 1:
            raise SystemExit(
                f"Expected one CPC table in {archive}, found {candidates}"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        with package.open(candidates[0]) as source, target.open("wb") as output:
            while chunk := source.read(1024 * 1024):
                output.write(chunk)
    provenance = {
        "source_url": CPC_SNAPSHOT_URL,
        "doi": CPC_SNAPSHOT_DOI,
        "downloaded_at": utc_now(),
        "archive": str(archive),
        "archive_md5": actual_md5,
        "extracted_member": candidates[0],
        "output": str(target),
        "license": "CC BY 4.0",
        "limitation": (
            "This is a November 2024 PatentsView snapshot and may not cover "
            "patents added or reclassified afterward."
        ),
    }
    target.with_suffix(".provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"Downloaded and extracted CPC snapshot to {target}")
    return 0


def run_download_patent_citations(args: argparse.Namespace) -> int:
    target = Path(args.output)
    download_resumable(PATENT_CITATION_SNAPSHOT_URL, target)
    actual_md5 = file_md5(target)
    if actual_md5 != PATENT_CITATION_SNAPSHOT_MD5:
        raise SystemExit(
            "Patent citation archive checksum mismatch: expected "
            f"{PATENT_CITATION_SNAPSHOT_MD5}, received {actual_md5}"
        )
    with zipfile.ZipFile(target) as package:
        candidates = [
            name
            for name in package.namelist()
            if name.lower().endswith((".tsv", ".csv", ".txt"))
        ]
        if len(candidates) != 1:
            raise SystemExit(
                f"Expected one patent citation table in {target}, found {candidates}"
            )
    provenance = {
        "source_url": PATENT_CITATION_SNAPSHOT_URL,
        "doi": PATENT_CITATION_SNAPSHOT_DOI,
        "downloaded_at": utc_now(),
        "archive": str(target),
        "archive_md5": actual_md5,
        "archive_bytes": target.stat().st_size,
        "member": candidates[0],
        "license": "CC BY 4.0",
        "snapshot_date": "2024-12-31",
        "publisher": "United States Patent and Trademark Office",
    }
    provenance_path = target.with_suffix(target.suffix + ".provenance.json")
    provenance_path.write_text(
        json.dumps(provenance, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(f"Downloaded PatentsView patent citations to {target}")
    print(f"Wrote provenance to {provenance_path}")
    return 0


def run_validate(args: argparse.Namespace) -> int:
    root = Path(args.output_root)
    schools = [output_validation(root / key) for key in args.schools]
    cpc_provenance_path = root / "sources" / "g_cpc_current.provenance.json"
    patent_citation_provenance_path = (
        root
        / "sources"
        / "g_us_patent_citation.tsv.zip.provenance.json"
    )
    report = {
        "kind": "university-paper-patent-validation",
        "generated_at": utc_now(),
        "status": (
            "valid"
            if all(item["status"] == "valid" for item in schools)
            else "invalid"
        ),
        "schools": schools,
        "cpc_provenance": (
            json.loads(cpc_provenance_path.read_text(encoding="utf-8"))
            if cpc_provenance_path.exists()
            else None
        ),
        "patent_citation_provenance": (
            json.loads(
                patent_citation_provenance_path.read_text(encoding="utf-8")
            )
            if patent_citation_provenance_path.exists()
            else None
        ),
        "interpretation_boundary": (
            "Graph statistics and topic distributions are descriptive. "
            "Recent papers are right-censored and CPC coverage is incomplete."
        ),
    }
    path = root / "validation-report.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {path}")
    return 0 if report["status"] == "valid" else 1


def parse_school_list(value: str) -> list[str]:
    keys = [item.strip().lower() for item in value.split(",") if item.strip()]
    unknown = sorted(set(keys) - set(SCHOOLS))
    if unknown:
        raise argparse.ArgumentTypeError(
            f"Unknown schools: {', '.join(unknown)}; choose from {', '.join(SCHOOLS)}"
        )
    return keys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare university paper-patent datasets for Gephi."
    )
    parser.add_argument("--output-root", default=str(DEFAULT_ROOT))
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--schools",
        type=parse_school_list,
        default=parse_school_list("harvard,mit,stanford"),
    )
    common.add_argument("--start-year", type=int, default=2000)
    common.add_argument("--end-year", type=int, default=2026)
    common.add_argument(
        "--institution-scope", choices=["exact", "lineage"], default="exact"
    )

    pilot = commands.add_parser("pilot", parents=[common])
    pilot.add_argument("--sample-size", type=int, default=500)
    pilot.add_argument("--seed", type=int, default=20260730)
    pilot.set_defaults(handler=run_pilot)

    fetch = commands.add_parser("fetch-papers", parents=[common])
    fetch.add_argument(
        "--max-candidates",
        type=int,
        help="Bound retrieval for a pilot; omit only for a full keyed retrieval.",
    )
    fetch.add_argument(
        "--restart",
        action="store_true",
        help="Discard an existing checkpoint and start this retrieval again.",
    )
    fetch.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Parallel year shards for full retrieval (default: 8).",
    )
    fetch.set_defaults(handler=run_fetch)

    download = commands.add_parser("download-reliance")
    download.add_argument(
        "--output",
        default=str(DEFAULT_ROOT / "sources" / "pcs_oa_uspto.csv"),
    )
    download.set_defaults(handler=run_download_reliance)

    download_cpc = commands.add_parser("download-cpc")
    download_cpc.add_argument(
        "--output",
        default=str(DEFAULT_ROOT / "sources" / "g_cpc_current.tsv"),
    )
    download_cpc.set_defaults(handler=run_download_cpc)

    download_patent_citations = commands.add_parser(
        "download-patent-citations"
    )
    download_patent_citations.add_argument(
        "--output",
        default=str(
            DEFAULT_ROOT / "sources" / "g_us_patent_citation.tsv.zip"
        ),
    )
    download_patent_citations.set_defaults(
        handler=run_download_patent_citations
    )

    validate = commands.add_parser("validate")
    validate.add_argument(
        "--schools",
        type=parse_school_list,
        default=parse_school_list("harvard,mit,stanford"),
    )
    validate.set_defaults(handler=run_validate)

    build = commands.add_parser("build-gephi")
    build.add_argument(
        "--schools",
        type=parse_school_list,
        default=parse_school_list("harvard,mit,stanford"),
    )
    build.add_argument("--papers", help="Use one explicit paper CSV.")
    build.add_argument(
        "--reliance-csv",
        default=str(DEFAULT_ROOT / "sources" / "pcs_oa_uspto.csv"),
    )
    build.add_argument("--cpc-table")
    build.add_argument("--top-percent", type=float, default=10.0)
    build.add_argument("--min-confidence", type=int, default=4)
    build.add_argument("--applicant-only", action="store_true")
    build.add_argument(
        "--patent-citations",
        help=(
            "PatentsView us_patent_citation CSV/TSV. When omitted, the live "
            "API is used if PATENTSVIEW_API_KEY is configured."
        ),
    )
    build.add_argument(
        "--skip-paper-citations",
        action="store_true",
        help="Do not enrich sampled papers with OpenAlex referenced_works.",
    )
    build.add_argument(
        "--skip-patent-citations",
        action="store_true",
        help="Do not retrieve patent-patent citations.",
    )
    build.add_argument(
        "--min-overview-edge-count",
        type=int,
        default=1,
        help="Minimum raw citations retained for a category-to-category overview edge.",
    )
    build.set_defaults(handler=run_build)

    overview = commands.add_parser("build-overview")
    overview.add_argument(
        "--schools",
        type=parse_school_list,
        default=parse_school_list("harvard,mit,stanford"),
    )
    overview.add_argument(
        "--min-edge-count",
        type=int,
        default=1,
        help="Minimum raw citations retained for a category-to-category overview edge.",
    )
    overview.add_argument(
        "--cpc-table",
        help=(
            "Optional PatentsView CPC table used to refresh exact CPC groups "
            "and primary sequence for existing samples."
        ),
    )
    overview.set_defaults(handler=run_build_overview)

    citation_only = commands.add_parser("build-citation-only", parents=[common])
    citation_only.add_argument(
        "--top-percent",
        type=float,
        default=1.0,
        help=(
            "Top fraction of each complete university paper corpus used for both "
            "single-relation graphs (default: 1)."
        ),
    )
    citation_only.set_defaults(handler=run_build_citation_only)
    return parser


def main(argv: list[str] | None = None) -> int:
    load_project_env()
    parser = build_parser()
    args = parser.parse_args(argv)
    if hasattr(args, "top_percent") and not (0 < args.top_percent <= 100):
        parser.error("--top-percent must be in (0, 100]")
    for name in ["min_overview_edge_count", "min_edge_count"]:
        if hasattr(args, name) and getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    if hasattr(args, "workers") and not (1 <= args.workers <= 16):
        parser.error("--workers must be between 1 and 16")
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
