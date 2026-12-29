"""Deterministic tables and static figures from complete captured selections.

Chart contract: describe a brushed region's composition and connectivity, never
infer a formal community. Two horizontal category-count plots and one integer
degree histogram, using all selected nodes (including isolates and missing
attributes). Captured category colors and region-dominant histogram color,
direct counts, zero baselines. SVG -> PNG for
terminal and Markdown delivery. CSV retains every category and per-node degree.
"""

from __future__ import annotations

from collections import Counter
import csv
from html import escape
import json
import math
from pathlib import Path
import textwrap

from core.terminal_figures import figure_png
from network.gephi_chart_style import captured_palette, wrap_label


def display(value):
    if value is None or value == "":
        return "(missing)"
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def edge_weight(edge):
    try:
        value = float(edge.get("weight", 1))
        return value if math.isfinite(value) else None
    except (ValueError, TypeError):
        return None


def build_selection_output(graph, selected_ids):
    nodes, edges = graph.get("nodes") or {}, graph.get("edges") or {}
    ids = list(dict.fromkeys(map(str, selected_ids)))
    if not ids:
        return {}
    if any(node_id not in nodes for node_id in ids):
        raise ValueError("Some selected nodes are absent from the captured graph; refresh Gephi before generating selection output.")
    if len(ids) == 1:
        focus = ids[0]
        node = nodes[focus]
        attributes = dict(node.get("attributes") or {})
        raw = {"Id": focus, "Label": node.get("label") or focus, **attributes}
        # Identity comes from the graph element, even if a user column is also named Id.
        raw["Id"], raw["Label"] = focus, node.get("label") or focus
        fields = [("Id", "ID"), ("Label", "Name"), ("semantic_group", "Group")
                  if "semantic_group" in attributes else ("node_type", "Type")]
        fields += [(key, title) for key, title in (("paper_count", "Papers"), ("patent_count", "Patents"))
                   if attributes.get(key) not in (None, 0, "0", "")]
        columns = [(title, display(raw.get(key))) for key, title in fields if key in raw]
        counts = Counter(incoming_edges=0, outgoing_edges=0, undirected_edges=0, self_loops=0)
        relations, neighbors = [], {}
        for edge_id, edge in edges.items():
            source, target = str(edge.get("source")), str(edge.get("target"))
            if focus not in (source, target):
                continue
            directed = bool(edge.get("directed", graph.get("directed", False)))
            if source == target:
                counts["self_loops"] += 1
            if directed:
                counts["incoming_edges"] += target == focus
                counts["outgoing_edges"] += source == focus
            else:
                counts["undirected_edges"] += 1
            other = target if source == focus else source
            attrs = edge.get("attributes") or {}
            row = {
                "edge_id": edge.get("id", edge_id), "neighbor_id": other,
                "neighbor_name": (nodes.get(other) or {}).get("label") or other,
                "direction": "self-loop" if source == target else "outgoing" if directed and source == focus else "incoming" if directed else "undirected",
                "relation": attrs.get("citation_relation") or attrs.get("edge_type") or "(unspecified)",
                "weight": edge_weight(edge),
            }
            relations.append(row)
            if other == focus:
                continue
            item = neighbors.setdefault(other, {
                "id": other, "name": row["neighbor_name"], "edge_count": 0,
                "weight_sum": 0.0, "missing_weight_count": 0, "directions": set(), "relations": set(),
            })
            item["edge_count"] += 1
            if row["weight"] is None:
                item["missing_weight_count"] += 1
            else:
                item["weight_sum"] += row["weight"]
            item["directions"].add(row["direction"])
            item["relations"].add(display(row["relation"]))
        ranked = sorted(neighbors.values(), key=lambda row: (-row["edge_count"], row["id"]))
        for row in ranked:
            row["directions"] = sorted(row["directions"])
            row["relations"] = sorted(row["relations"])
            row["weight_sum"] = round(row["weight_sum"], 6)
        return {
            "kind": "single_node", "node_id": focus, "columns": columns, "raw": raw,
            "counts": {**counts, "unique_neighbors": len(ranked)},
            "neighbors": ranked, "incident_edges": relations,
            "scope": "Direct connections of this node in the captured graph; unique neighbors exclude self-loops.",
            "neighbor_order": "Connecting edge count (descending), then node ID; parallel edges are counted separately.",
        }
    selected = set(ids)
    degree = Counter({node_id: 0 for node_id in ids})
    internal_edges = boundary_edges = loops = 0
    for edge in edges.values():
        source, target = str(edge.get("source")), str(edge.get("target"))
        if source in selected and target in selected:
            internal_edges += 1
            loops += source == target
            degree[source] += 1
            degree[target] += 1
        elif source in selected or target in selected:
            boundary_edges += 1
    rows = []
    for node_id in ids:
        attrs = nodes[node_id].get("attributes") or {}
        rows.append({
            "node_id": node_id, "name": nodes[node_id].get("label") or node_id,
            "node_type": display(attrs.get("node_type") or nodes[node_id].get("node_type")),
            "semantic_group": display(attrs.get("semantic_group")), "internal_degree": degree[node_id],
        })
    distributions = {key: dict(Counter(row[key] for row in rows)) for key in ("node_type", "semantic_group", "internal_degree")}
    return {
        "kind": "area_or_cluster", "node_count": len(ids), "internal_edge_count": internal_edges,
        "boundary_edge_count": boundary_edges, "self_loop_count": loops,
        "nodes": rows, "distributions": distributions,
        "palette": captured_palette(graph, ids),
        "scope": "All nodes in the brush selection; this region is not an algorithmic community.",
        "degree_definition": "Internal degree counts incident edges inside the selection. Parallel edges count separately; self-loops count twice. Direction is ignored for total degree.",
    }


def markdown_table(headers, rows):
    def cell(value):
        return display(value).replace("\n", " ").replace("\r", " ").replace("|", "\\|")
    return "\n".join([
        "| " + " | ".join(map(cell, headers)) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(map(cell, row)) + " |" for row in rows),
    ])


def node_data_markdown(output):
    return "## Node data\n\n" + markdown_table(
        [column[0] for column in output["columns"]], [[column[1] for column in output["columns"]]],
    )


def neighbor_markdown(output):
    counts = output["counts"]
    text = (f"## Neighbors\n\nUnique neighbors: {counts['unique_neighbors']}; incoming edges: {counts['incoming_edges']}; "
            f"outgoing edges: {counts['outgoing_edges']}; undirected edges: {counts['undirected_edges']}; self-loops: {counts['self_loops']}.\n\n")
    text += markdown_table(["ID", "Name", "Direction", "Relation", "Edges"], [
        [row["id"], row["name"], ", ".join(row["directions"]), ", ".join(row["relations"]), row["edge_count"]]
        for row in output["neighbors"][:5]
    ]) if output["neighbors"] else "This node has no neighboring nodes."
    return text + f"\n\nShowing {min(5, counts['unique_neighbors'])} of {counts['unique_neighbors']} neighbors. {output['neighbor_order']}\n\n{output['scope']}\n"


def render_region_svg(output):
    """Fixed-width, vertically stacked plots with explicit missing/Other buckets."""
    width = 1080
    palette = output.get("palette") or {}
    blue, ink, gray = palette.get("dominant", "#2563A6"), "#18212B", "#66717E"
    parts = []
    def text(x, y, value, size=16, color=ink, **extra):
        attributes = " ".join(f'{key.replace("_", "-")}="{value}"' for key, value in extra.items())
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" {attributes}>{escape(str(value))}</text>')
    text(36, 43, "Selected region distributions", 26, font_weight="700")
    text(36, 73, f"{output['node_count']:,} selected nodes  |  {output['internal_edge_count']:,} internal edges  |  {output['boundary_edge_count']:,} boundary edges", 17, gray)
    text(36, 100, "Full captured selection, including missing values and isolated nodes. Counts are unweighted.", 16, gray)
    y = 140
    for key, title in (("node_type", "Node type distribution"), ("semantic_group", "Semantic group distribution")):
        values = sorted(output["distributions"][key].items(), key=lambda item: (-item[1], str(item[0])))
        if len(values) > 10:
            values = values[:9] + [("Other (remaining categories)", sum(value for _, value in values[9:]))]
        text(36, y, title, 21, font_weight="600")
        text(36, y + 26, f"Node count; denominator = all {output['node_count']:,} selected nodes", 15, gray)
        y += 52
        maximum = max(value for _, value in values)
        for label, value in values:
            lines = wrap_label(label, 310, 15) or ["(missing)"]
            row_height = max(38, 19 * len(lines) + 12)
            for index, line in enumerate(lines):
                text(36, y + 19 + index * 19, line, 15)
            bar_width = value / maximum * 550
            color = (palette.get("groups", {}).get(key) or {}).get(str(label), blue)
            parts.append(f'<rect x="370" y="{y + 3}" width="{bar_width:.2f}" height="23" fill="{color}"/>')
            text(382 + bar_width, y + 21, f"{value:,} ({value / output['node_count']:.1%})", 15)
            y += row_height
        parts.append(f'<line x1="370" y1="{y}" x2="920" y2="{y}" stroke="#BAC2CB"/>')
        text(370, y + 22, "0", 14, gray)
        text(920, y + 22, str(maximum), 14, gray, text_anchor="end")
        y += 67
    text(36, y, "Internal degree distribution", 21, font_weight="600")
    text(36, y + 26, "Incident edges inside the selection; parallel edges count separately, self-loops count twice.", 15, gray)
    histogram = output["distributions"]["internal_degree"]
    maximum_degree = max(map(int, histogram))
    bin_width = max(1, math.ceil((maximum_degree + 1) / 10))
    bins = [(lower, min(lower + bin_width - 1, maximum_degree)) for lower in range(0, maximum_degree + 1, bin_width)]
    counts = [sum(count for degree, count in histogram.items() if lower <= int(degree) <= upper) for lower, upper in bins]
    max_count = max(counts)
    baseline = y + 252
    plot_x, plot_width, plot_height = 86, 940, 160
    text(36, y + 58, "Nodes", 14, gray)
    for tick in (0, math.ceil(max_count / 2), max_count):
        tick_y = baseline - tick / max_count * plot_height
        parts.append(f'<line x1="{plot_x}" y1="{tick_y}" x2="1026" y2="{tick_y}" stroke="#E3E7EB"/>')
        text(plot_x - 12, tick_y + 5, str(tick), 14, gray, text_anchor="end")
    step = plot_width / len(bins)
    for index, ((lower, upper), count) in enumerate(zip(bins, counts)):
        x = plot_x + index * step
        height = count / max_count * plot_height
        parts.append(f'<rect x="{x + 1}" y="{baseline - height}" width="{step - 2}" height="{height}" fill="{blue}"/>')
        text(x + step / 2, baseline - height - 9, str(count), 15, text_anchor="middle")
        text(x + step / 2, baseline + 24, str(lower) if lower == upper else f"{lower}-{upper}", 14, gray, text_anchor="middle")
    text(540, baseline + 54, "Internal degree", 16, text_anchor="middle")
    text(36, baseline + 93, "Category bars use their most frequent captured node color; degree bars use the region's dominant color.", 14, gray)
    text(36, baseline + 115, "The region is a user selection. Full counts, palette provenance, and per-node data are exported.", 14, gray)
    height = baseline + 140
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
            '<rect width="100%" height="100%" fill="white"/><g font-family="Arial, sans-serif">' + "\n".join(parts) + '</g></svg>')


def write_selection_artifacts(output, report_path, *, selection_id, dataset_label):
    report_path = Path(report_path)
    def path(suffix):
        return report_path.with_name(report_path.stem + suffix)
    def csv_file(suffix, rows, fields):
        destination = path(suffix)
        with destination.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: json.dumps(row.get(key), ensure_ascii=False) if isinstance(row.get(key), (dict, list)) else row.get(key) for key in fields})
        return str(destination)
    provenance = {"selection_id": selection_id, "dataset": dataset_label, **output}
    path("-selection-data.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    artifacts = {"selection_data": str(path("-selection-data.json"))}
    if output["kind"] == "single_node":
        artifacts["node_data"] = csv_file("-node-data.csv", [output["raw"]], list(output["raw"]))
        artifacts["neighbors"] = csv_file("-neighbors.csv", output["incident_edges"], ["edge_id", "neighbor_id", "neighbor_name", "direction", "relation", "weight"])
        report = report_path.read_text(encoding="utf-8")
        report_path.write_text(node_data_markdown(output) + "\n\n" + report + "\n\n" + neighbor_markdown(output)
                               + f"\nFull data: [{Path(artifacts['node_data']).name}]({Path(artifacts['node_data']).name}), [{Path(artifacts['neighbors']).name}]({Path(artifacts['neighbors']).name}).\n", encoding="utf-8")
    else:
        artifacts["region_nodes"] = csv_file("-region-nodes.csv", output["nodes"], ["node_id", "name", "node_type", "semantic_group", "internal_degree"])
        chart_rows = [{"metric": metric, "category": category, "count": count, "selected_node_count": output["node_count"], "share": count / output["node_count"]}
                      for metric, values in output["distributions"].items() for category, count in sorted(values.items(), key=lambda item: str(item[0]))]
        artifacts["distributions"] = csv_file("-distributions.csv", chart_rows, ["metric", "category", "count", "selected_node_count", "share"])
        svg = path("-distributions.svg")
        svg.write_text(render_region_svg(output), encoding="utf-8")
        artifacts["figure"] = str(svg)
        try:
            png, _ = figure_png(svg)
            artifacts["figure"] = str(png)
        except (ImportError, ValueError, OSError) as error:
            artifacts["preview_error"] = str(error)
        with report_path.open("a", encoding="utf-8") as handle:
            handle.write(f"\n\n## Selected region distributions\n\n![Selected region distributions]({Path(artifacts['figure']).name})\n\n{output['scope']}\n\n{output['degree_definition']}\n\n"
                         f"[Distribution counts]({Path(artifacts['distributions']).name}) · [Selected node data]({Path(artifacts['region_nodes']).name})\n")
    return artifacts
