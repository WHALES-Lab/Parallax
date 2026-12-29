# Parallax Gephi Bridge

Version 0.37 bounds interaction label fonts to 12–16pt regular weight, correctly
applies an explicit bold=false setting, includes visible text bounds when framing
a clicked neighborhood, and rechecks label collisions after the camera changes.
The existing node/edge colors, #424242 text, and full hover attributes are retained.

Version 0.36 preserves the existing node/edge palette during click and brush
selection. Click focus no longer forces dark selection edges or increases their
width. Case defaults use independent #424242 node-label text, including hover
attributes, and override legacy dark-selection settings during setup transfer.
The bridge applies and captures `node_label_rgba` for read-back verification.

Version 0.35 preserves clicked-node identity when Gephi's programmatic
`selectNodes`/`selectEdges` calls switch the visualization to custom selection.
The bridge compares unique selected IDs with its highlighted neighborhood;
custom mode alone is not treated as a brush gesture. Rectangle selections and
different custom node sets release the click lock. Self-loops do not duplicate
the focus in the highlight list or count the focus as its own neighbor.

Bridge v0.28 captures Gephi workspace state and executes screened cross-session
transfer commands produced by the CLI.

Version 0.28 also supports cancellable bounded layout execution. During a long
layout run, the CLI can request cancellation without closing Gephi; the bridge
stops the active layout and retains the latest graph positions. It also supports
verified visualization-preset replay. The CLI sends
identity-checked node positions, sizes, colors, edge colors, layout parameters,
and rendering settings only after matching the registered graph hash.

For registered university overview graphs, the bridge supports focus-and-context
selection. Gephi's native mouse focus transiently highlights the hovered node,
its neighbors, and connecting edges without moving or reframing the graph. A
node click locks that focus as a persistent custom selection, pauses the active
layout, preserves the existing node positions, and frames the focus plus its
one-hop neighborhood at a readable zoom. The neighborhood nodes and the focus
node's incident connectors remain visible. Clicking another node switches the
lock; clicking blank graph space restores direct hover and the full-graph view.
While a focus is locked, hovering another node reveals only that node's rich
label; it does not replace the locked selection or highlight another connector
set. Locked neighborhoods apply explicit label collision filtering because
Gephi's native overlap avoidance excludes selected nodes: the focus label is
kept first, then the strongest non-overlapping neighbor labels are shown.
Hovering a different node gives its label temporary priority and suppresses any
colliding labels until the pointer leaves.
Unrelated nodes and edges are faded,
while selected-node counts and citation weight appear in Gephi's status bar and
the same metrics are recorded in `selection_changed` events.
Focused citation edges use an opaque, near-black high-contrast stroke and a stronger base
stroke, while low-opacity context edges retain their relation colors.
Semantic overview graphs also open a docked in-app legend and show only
priority labels until a focus selection temporarily reveals related labels.

## Command channel

The CLI passes two JVM properties when opening Gephi:

- `borrowedSurface.bridge.path`: JSONL event output
- `borrowedSurface.bridge.command.path`: JSONL command input

Supported commands:

- `apply_configuration`: layout, visualization, applied appearance functions,
  filters, and optional layout execution
- `apply_colors`: apply a validated categorical or numeric node/edge color plan
- `undo_colors`: restore node and edge colors from before the latest live edit
- `run_layout`: select/configure and execute a layout
- `run_statistics`: modularity, clustering, PageRank, and graph distance
- `capture_snapshot`: force an acknowledged workspace/selection checkpoint for
  a live CLI analysis

The bridge writes a session-local heartbeat, records `workspace_closed` when a
graph workspace closes, and emits `bridge_stopped` when the observed Gephi
instance exits. The instance-level stop signal lets the CLI finalize background
capture without a separate stop command.

The bridge waits until a non-empty graph is loaded before running queued
commands. For network visualization commands, both nodes and edges must be
present so configuration cannot interrupt a partially imported GEXF. It emits
`command_completed` or `command_failed` with the original
command and procedure-step identifiers.

Appearance replay is conservative. Transformer parameters and partition colors
are captured, but a function is marked replayable only when the current node or
edge state matches that mapping with sufficient confidence.

## Build

```bash
python3 network/gephi_bridge_plugin/build_install.py --build-only
```

Remove `--build-only` to install the module into the current Gephi 0.11 user
directory. Restart Gephi after installation.

Bridge compilation disables Java annotation processing because these sources
do not use NetBeans layer-generating annotations. This avoids loading optional
NetBeans processors advertised by Gephi's runtime JARs, which otherwise causes
`LayerGeneratingProcessor` service errors on JDK 17.

The installer discovers Gephi in common macOS, Windows, and Linux locations.
Use `GEPHI_APP_PATH` or `--gephi-app` with an app bundle, installation root, or
launcher for another location, and `GEPHI_USERDIR` or `--gephi-userdir` for a
non-default Gephi profile. On
installation it writes a user-level `gephi-bridge.properties` file containing
the current clone's fallback event and command paths. Explicit JVM properties
from an active CLI session always take precedence over that fallback.
