"""Use captured node colors in exported charts, preserving their source scope."""
from collections import Counter, defaultdict
import re


def color_hex(value):
    if isinstance(value, int):
        return f"#{value & 0xFFFFFF:06X}"
    if isinstance(value, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        return value.upper()
    return None


def captured_palette(graph, selected_ids=None):
    nodes = graph.get("nodes") or {}
    if isinstance(nodes, list):
        nodes = {str(node["id"]): node for node in nodes}
    ids = set(map(str, selected_ids)) if selected_ids is not None else set(nodes)
    counts = Counter()
    groups = {key: defaultdict(Counter) for key in ("node_type", "semantic_group")}
    node_colors = {}
    for node_id in sorted(ids):
        node = nodes.get(node_id) or {}
        color = color_hex(node.get("color_rgba"))
        if not color:
            continue
        counts[color] += 1
        node_colors[node_id] = color
        attrs = node.get("attributes") or {}
        for key in groups:
            group = str(attrs.get(key) or node.get(key) or "(missing)")
            groups[key][group][color] += 1
    def dominant(counter):
        return min(counter, key=lambda color: (-counter[color], color)) if counter else "#2563A6"
    return {
        "dominant": dominant(counts), "color_counts": dict(counts), "node_colors": node_colors,
        "groups": {key: {group: dominant(counter) for group, counter in values.items()} for key, values in groups.items()},
        "source": "captured_node_colors" if counts else "fallback_no_captured_colors",
        "scope": "selected_nodes" if selected_ids is not None else "whole_graph",
        "policy": "Most frequent captured RGB color; ties use lexicographic RGB order. No color is inferred from topic meaning.",
    }


def wrap_label(text, width, font_size=13):
    """Conservative glyph budget, including long unbroken IDs, for static SVG."""
    lines, line, used = [], "", 0.0
    def measure(char):
        return font_size * (1.1 if char in "MW@%" or ord(char) > 255 else .72)
    for word in str(text).split():
        word_width = sum(map(measure, word))
        if line and used + measure(" ") + word_width > width:
            lines.append(line.rstrip())
            line, used = "", 0.0
        for char in (" " if line else "") + word:
            size = measure(char)
            if used + size > width and line:
                lines.append(line.rstrip())
                line, used = "", 0.0
            line += char
            used += size
    if line.strip():
        lines.append(line.strip())
    return lines or [""]
