# Gephi Bridge Event Contract

The Parallax Gephi bridge writes one session-scoped event stream and one replace-in-place workspace snapshot:

```text
.project_cli/interactions/gephi/sessions/<session-id>/bridge-events.jsonl
.project_cli/interactions/gephi/sessions/<session-id>/workspace-snapshot.json
```

The CLI can remain interactive while this stream is active. Before a live
analysis it sends `capture_snapshot`; the bridge writes the current workspace
snapshot and acknowledges the command with the same command ID. Closing a
workspace records `workspace_closed`; exiting the observed Gephi instance emits
`bridge_stopped`, which automatically finalizes the session. A
session-local `bridge-heartbeat.json` supports crash/restart recovery without
using a user-facing stop command.

Each event declares how it was captured:

```json
{
  "time": "2026-07-26T18:10:00",
  "type": "selection_changed",
  "capture_level": "state_sample"
}
```

Capture levels:

- `app_event`: direct Gephi lifecycle or property-change event.
- `state_sample`: application state observed by periodic sampling.
- `app_state_diff`: difference between sampled Gephi graph states.
- `artifact_snapshot`: saved graph/export state observed outside Gephi.

`custom` selection mode is preserved as `custom`. The bridge may provide `gesture_inference: "possible brush or plugin-defined selection"`, but it does not claim to capture a brush trajectory.

```json
{
  "time": "2026-07-26T18:10:00",
  "type": "selection_changed",
  "capture_level": "state_sample",
  "workspace": "Workspace 1",
  "selection_mode": "custom",
  "gesture_inference": "possible brush or plugin-defined selection",
  "node_ids": ["A", "B"],
  "subgraph": {
    "nodes": [],
    "internal_edges": [],
    "boundary_edges": [],
    "neighbor_ids": []
  },
  "focus_context": {
    "active": true,
    "focus_node_metrics": [
      {"id": "science:Medicine", "paper_count": 12, "patent_count": 18, "citation_weight": 31.5}
    ],
    "related_science_fields": [],
    "related_cpc_subclasses": [{"id": "technology:A61P", "label": "A61P"}],
    "highlighted_node_ids": ["science:Medicine", "technology:A61P"],
    "highlighted_edge_ids": ["edge:medicine-a61p"],
    "highlighted_edge_count": 1,
    "unrelated_elements": "faded_not_hidden"
  },
  "active_layout": "ForceAtlas2",
  "active_filter": {}
}
```

For direct mouse selection, focus is transient. The bridge does not replace the
hovered node with a custom selection: `highlighted_*` fields describe the
task-relevant neighborhood while Gephi owns the visual hover lifecycle. When
the pointer leaves the node, the next empty selection sample clears temporary
labels and restores the overview.

A left click on a node promotes the transient focus to a persistent custom
selection. The bridge emits `citation_focus_locked`, temporarily pauses the
active layout, preserves the original node positions, explicitly selects the
focus plus its one-hop neighbors and incident connectors, and emits
`citation_focus_framed`. A node click while locked emits
`citation_focus_switched`. A blank-canvas click emits `citation_focus_unlocked`,
restores direct hover mode, frames the full graph, and resumes a layout that was
running before the lock.
While locked, `citation_locked_hover_label` records label-only inspection of a
different node with `selection_changed: false`; the locked focus and connector
selection remain unchanged. Selected-node labels are collision-filtered by the
bridge: the locked focus and strongest readable neighbor labels are retained,
and a label-only hover temporarily takes priority over colliding labels.

Filter events include the full query tree, parameter values, visible graph IDs/counts, and filtered-out counts:

```json
{
  "type": "filter_changed",
  "capture_level": "state_sample",
  "query": "Degree Range",
  "properties": {"range": "[5, 20]"},
  "visible_node_count": 14,
  "visible_edge_count": 31,
  "filtered_out_node_count": 42,
  "visible_node_ids": [],
  "visible_edge_ids": []
}
```

`workspace-snapshot.json` captures unsaved graph state:

```json
{
  "capture_level": "app_state_snapshot",
  "workspace": "Workspace 1",
  "active_layout": "ForceAtlas2",
  "layout_configuration": {
    "scalingRatio": 2.0,
    "gravity": 1.0
  },
  "visualization_configuration": {
    "node_scale": 1.0,
    "show_edges": true,
    "show_node_labels": true
  },
  "appearance_configuration": {
    "node_functions": [
      {
        "attribute_id": "modularity_class",
        "function_type": "partition",
        "transformer_class": "NodeColorTransformer"
      }
    ],
    "edge_functions": []
  },
  "active_filter": {},
  "selected_node_ids": ["A", "B"],
  "nodes": [],
  "edges": [],
  "visible_node_ids": [],
  "visible_edge_ids": []
}
```

Layout lifecycle events also include the selected algorithm's serializable
property values. Rendering configuration includes global visualization state.
Appearance configuration identifies attribute functions, ranking/partition
mode, and transformer class. Transformer-internal values such as a complete
color gradient remain partial capture; node and edge appearance changes are
also retained as state diffs.

## Cross-session history

After capture, the CLI assigns a stable path-based `dataset_id`, stores the
artifact revision separately, and decomposes the session into:

- `configuration_context`: layout, filter, and visualization configuration.
- `exploration_context`: ordered interaction episodes and reusable procedure steps.
- `insight_context`: graph observations, metrics, and artifact references.
- `dataset_bound_context`: node IDs, coordinates, and selections that must not transfer.

For a follow-up dataset, a task-conditioned `TransferPlan` selects only the
requested context type. Compatibility checks compare directedness, weighting,
shared attributes, and graph scale. A transfer plan never copies node IDs,
coordinates, or selections across datasets.

## Read-back boundary

The bridge captures Gephi events and sampled application state. It does not capture pointer trajectories, transient intermediate selections between samples, or the reason for an action. Semantic read-back therefore separates observed facts, structural interpretation, and intent inference with alternatives and confidence.

If the `bridge_started` capability handshake is absent, the observer enters `artifact-only` mode and does not claim that unsaved GUI state was captured.

## Checking a live session

After [setting up the Gephi bridge](README.md#installation), open a graph from Parallax.
Check for `bridge_started`, click a node, and compare the next snapshot with the selected
node in Gephi. Repeat with a multi-node selection. The [headless checks](README.md#development)
exercise the selection logic but do not replace this live application check.
