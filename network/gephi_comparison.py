"""Reproducible, paired calculations on captured Gephi graphs.

Community algorithms: https://networkx.org/documentation/stable/reference/algorithms/community.html
Both graphs use the same unweighted structural projection. Gephi's visual
attributes and pre-existing statistics are deliberately not calculation inputs.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from typing import Any


METHOD = {
    "version": 1,
    "projection": "simple undirected; remove self-loops; collapse parallel and reciprocal edges",
    "weights": "unweighted topology; edge weights are not used",
    "community": "Louvain", "resolution": 1.0, "seed": 42,
    "pagerank_alpha": 0.85, "pagerank_tolerance": 1e-10,
    "pagerank_max_iterations": 500,
    "betweenness_exact_nodes": 200, "betweenness_samples": 64,
    "max_nodes": 5000, "max_edges": 100000,
}


class ComparisonUnavailable(ValueError):
    """Captured evidence cannot support the requested comparison."""


def captured_scope(snapshot: dict[str, Any], scope: str) -> dict[str, Any]:
    """Select an induced or visible graph without silently losing filtered edges."""
    nodes, edges = snapshot.get("nodes", {}), snapshot.get("edges", {})
    if not isinstance(nodes, dict) or not isinstance(edges, dict):
        raise ComparisonUnavailable("Comparison requires a normalized graph snapshot.")
    if snapshot.get("truncated") or snapshot.get("nodes_truncated") or snapshot.get("edges_truncated"):
        raise ComparisonUnavailable("The captured graph is truncated; capture the complete workspace.")
    for key, actual in (("node_count", len(nodes)), ("edge_count", len(edges))):
        if key in snapshot and int(snapshot[key]) != actual:
            raise ComparisonUnavailable(f"The snapshot's {key} does not match its captured records.")
    for edge in edges.values():
        if str(edge.get("source")) not in nodes or str(edge.get("target")) not in nodes:
            raise ComparisonUnavailable("The snapshot contains edges with missing endpoints.")
    if scope == "selected_subset":
        if not snapshot.get("selected_node_ids"):
            raise ComparisonUnavailable("Both snapshots need a captured selection for subset comparison.")
        ids = {str(value) for value in snapshot["selected_node_ids"]}
    elif scope == "visible_graph":
        if "visible_node_ids" not in snapshot or "visible_edge_ids" not in snapshot:
            raise ComparisonUnavailable("Visible-graph comparison needs captured visible node and edge IDs on both sides.")
        ids = {str(value) for value in snapshot["visible_node_ids"]}
    else:
        ids = set(nodes)
    if ids - set(nodes):
        raise ComparisonUnavailable("Captured selection or visibility refers to missing nodes.")
    use_visible_edges = scope == "visible_graph" or (
        scope == "selected_subset" and (snapshot.get("active_filter") or {}).get("filtering")
    )
    if use_visible_edges and "visible_edge_ids" not in snapshot:
        raise ComparisonUnavailable("Filtered comparison requires captured visible edge IDs.")
    visible_edges = {str(value) for value in snapshot.get("visible_edge_ids", [])}
    if use_visible_edges and visible_edges - set(edges):
        raise ComparisonUnavailable("Captured visibility refers to missing edges.")
    scoped_edges = {
        key: edge for key, edge in edges.items()
        if str(edge["source"]) in ids and str(edge["target"]) in ids
        and (not use_visible_edges or key in visible_edges)
    }
    return {
        "nodes": {key: nodes[key] for key in sorted(ids)}, "edges": scoped_edges,
        "node_count": len(ids), "edge_count": len(scoped_edges),
    }


def filter_signature(value: Any) -> Any:
    """Canonicalize the query only; preserve every predicate parameter."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def calculate_metrics(graph: dict[str, Any], cache_dir: Path, *, samples: int | None = None) -> dict[str, Any]:
    try:
        import networkx as nx
        import scipy
    except ImportError as error:
        raise ComparisonUnavailable("Install project requirements to enable automatic graph calculations.") from error
    nodes, edges = graph["nodes"], graph["edges"]
    if not nodes:
        raise ComparisonUnavailable("The requested graph scope is empty.")
    if len(nodes) > METHOD["max_nodes"] or len(edges) > METHOD["max_edges"]:
        raise ComparisonUnavailable(
            f"Automatic comparison supports up to {METHOD['max_nodes']} nodes and "
            f"{METHOD['max_edges']} edges per graph; select or filter a smaller scope."
        )
    method = {**METHOD, "betweenness_source_count": samples, "networkx_version": nx.__version__, "scipy_version": scipy.__version__}
    # Include labels and original edges as well as method settings, so edits and
    # weight changes cannot reuse stale provenance or node descriptions.
    canonical = json.dumps({"graph": graph, "method": method}, sort_keys=True, allow_nan=False)
    digest = hashlib.sha256(canonical.encode()).hexdigest()
    cache_path = cache_dir / f"{digest}.json"
    try:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("fingerprint") == digest and cached.get("method") == method and cached.get("metrics"):
            return {**cached, "cache_hit": True, "artifact": str(cache_path)}
    except (OSError, ValueError):
        pass
    network = nx.Graph()
    network.add_nodes_from(sorted(nodes))
    pairs = sorted({
        tuple(sorted((str(edge["source"]), str(edge["target"]))))
        for edge in edges.values() if str(edge["source"]) != str(edge["target"])
    })
    network.add_edges_from(pairs)
    n, m = len(network), network.number_of_edges()
    degrees = dict(network.degree())
    components = list(nx.connected_components(network))
    maximum = max(degrees.values())
    metrics: dict[str, Any] = {
        "node_count": n, "edge_count": len(edges), "structural_edge_count": m,
        "self_loop_count": sum(str(e["source"]) == str(e["target"]) for e in edges.values()),
        "density": nx.density(network), "average_degree": 2 * m / n,
        "average_clustering": nx.average_clustering(network),
        "degree_centralization": sum(maximum - d for d in degrees.values()) / ((n - 1) * (n - 2)) if n > 2 else 0.0,
        "component_count": len(components), "largest_component_ratio": max(map(len, components)) / n,
        "degree_distribution": [
            {"degree": degree, "count": count, "node_share": count / n,
             "normalized_degree": degree / (n - 1) if n > 1 else 0.0}
            for degree, count in sorted(Counter(degrees.values()).items())
        ],
        "method": method["projection"] + "; " + method["weights"],
    }
    failures: dict[str, str] = {}
    try:
        partitions = nx.community.louvain_communities(network, weight=None, resolution=METHOD["resolution"], seed=METHOD["seed"]) if m else [{node} for node in network]
        partitions.sort(key=lambda members: (-len(members), sorted(members)))
        membership = {node: str(index) for index, members in enumerate(partitions) for node in members}
        profiles = []
        for index, members in enumerate(partitions):
            internal = network.subgraph(members).number_of_edges()
            boundary = sum(degrees[node] for node in members) - 2 * internal
            size = len(members)
            profiles.append({
                "community": str(index), "node_count": size, "node_ratio": size / n,
                "internal_edge_count": internal, "boundary_edge_count": boundary,
                "density": 2 * internal / (size * (size - 1)) if size > 1 else 0.0,
                "conductance": boundary / (2 * internal + boundary) if internal or boundary else 0.0,
            })
        metrics.update({
            "community_count": len(partitions), "community_profiles": profiles,
            "community_membership": membership, "community_detection_status": "computed_louvain",
            "modularity": nx.community.modularity(network, partitions, weight=None, resolution=METHOD["resolution"]) if m else None,
            "cross_community_edge_ratio": sum(membership[u] != membership[v] for u, v in network.edges()) / m if m else None,
        })
    except nx.NetworkXException as error:
        failures["community"] = str(error)
    try:
        pagerank = nx.pagerank(network, alpha=METHOD["pagerank_alpha"], weight=None,
                               tol=METHOD["pagerank_tolerance"], max_iter=METHOD["pagerank_max_iterations"])
        metrics["pagerank_max_relative_to_uniform"] = max(pagerank.values()) * n
    except nx.NetworkXException as error:
        pagerank = {}
        failures["pagerank"] = str(error)
    sample = samples
    betweenness = nx.betweenness_centrality(network, k=sample, normalized=True, weight=None, seed=METHOD["seed"])
    metrics["betweenness_method"] = f"sampled ({sample} sources, seed={METHOD['seed']})" if sample else "exact"
    metrics["max_betweenness"] = max(betweenness.values())

    def ranking(values: dict[str, float], metric: str) -> list[dict[str, Any]]:
        return [{"node_id": node, "label": str(nodes[node].get("label") or node), metric: value}
                for node, value in sorted(values.items(), key=lambda item: (-item[1], item[0]))[:10]]

    metrics["top_degree_nodes"] = ranking(degrees, "degree")
    metrics["top_pagerank_nodes"] = ranking(pagerank, "pagerank")
    metrics["top_betweenness_nodes"] = ranking(betweenness, "betweenness")
    result = {"fingerprint": digest, "method": method, "metrics": metrics, "failures": failures}
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Keep failures retryable, including non-converged PageRank.
    if not failures:
        temporary = cache_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        temporary.replace(cache_path)
    return {**result, "cache_hit": False, "artifact": str(cache_path) if not failures else ""}


def paired_calculations(reference: dict[str, Any], current: dict[str, Any], cache_dir: Path) -> dict[str, Any]:
    sizes = [len(graph["nodes"]) for graph in (reference, current)]
    samples = min(METHOD["betweenness_samples"], min(sizes)) if max(sizes) > METHOD["betweenness_exact_nodes"] else None
    results = {role: calculate_metrics(graph, cache_dir, samples=samples) for role, graph in (("reference", reference), ("current", current))}
    if results["reference"]["method"] != results["current"]["method"]:
        raise ComparisonUnavailable("The two calculation methods do not match.")
    left, right = (results[role]["metrics"] for role in ("reference", "current"))
    comparable = [key for key in left.keys() & right.keys()
                  if isinstance(left[key], (int, float)) and isinstance(right[key], (int, float))
                  and math.isfinite(left[key]) and math.isfinite(right[key])]
    return {
        "status": "partial" if any(result["failures"] for result in results.values()) else "ready",
        "method": results["reference"]["method"], "results": results,
        "comparable_metrics": sorted(comparable),
        "scale_ratio": max(left["node_count"], right["node_count"]) / min(left["node_count"], right["node_count"]),
        "boundary": "Unweighted structural comparison of captured scopes. Normalized values do not fully remove network-size effects. Similarities are descriptive, not significance tests or causal findings. Community IDs are local to each graph.",
    }
