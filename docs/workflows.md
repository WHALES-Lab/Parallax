# Working with Parallax

[Installation](../README.md#installation) · [Literature review](#literature-review) · [Network analysis](#gephi-network-analysis) · [Troubleshooting](troubleshooting.md)

Enter the prompts and slash commands below **inside Parallax**, not in your shell.
Use `/help` for context-specific commands, `/help all` for the complete list, and
`/quit` to save and exit.

## Literature Review

The workflow can begin with a research question or a folder of existing PDFs.
It routes to Scholar, Zotero, or synthesis according to the evidence already
available.

### Start from a research question

```text
I am starting a literature review about interactive systems and human-AI collaboration since 2020.
```

Explicit equivalent:

```text
/literature-review interactive systems and human-AI collaboration since 2020
```

The CLI extracts the requested topic, dates, exclusions, and other constraints.
It proposes prompt-faithful Scholar queries and asks for confirmation before
opening the browser. Venues default to all venues unless the user specifies
otherwise.

Publication constraints stay separate from search keywords. For example,
`I am starting a literature review about Human-AI collaboration, I want to only
focus on papers that are within 2020.` searches for Human-AI collaboration with
both year bounds set to 2020. `published in 2020`, `during 2020`, and `2020 papers
only` also select a single year; `between 2020 and 2024` selects an inclusive
range, and `since 2020` runs through the current year. The same bounds are sent
to query availability checks and Scholar links. Common spelling mistakes such
as `litearture`, `reivew`, and `collabortoin` are normalized for search while the
original request is retained. Application contexts such as `in video games`
remain part of the topic. An explicit review kickoff starts a new review even
when another review exists; explicit continuation still uses the active review.

### Start from local papers

Place PDFs in `literature_papers/`, or provide another folder path, and describe
the desired output and contribution:

```text
You have collected a set of papers on the science of science and the impact of science and science funding in the literature_papers folder. Based on these papers, write a Related Work section that synthesizes the existing literature and motivates a new research contribution of your current work: developing an interactive data analysis tool for analyzing the multidimensional impacts of science funding and predicting the future impact of recent research grants.
```

The CLI recursively indexes the PDFs and checks paper coverage, annotations,
citation decisions, research goals, and organization. It recommends:

- Scholar when more papers are needed;
- Zotero when close-reading evidence or citation judgments are missing;
- synthesis when the current evidence is sufficient.

The user's requested themes and research gap take priority. When they are not
provided, the writer infers themes and potential gaps from paper metadata,
annotations, and comments. A proposed contribution is used for positioning but
is not treated as a proven gap unless the evidence supports it.

First-level subfolders are available as optional section categories. The
explicit folder entry point is:

```text
/literature-folder literature_papers <research goal>
```

### Search in Scholar

Scholar opens in a separate normal Chrome window with a dedicated profile under
`.project_cli/`. It does not observe or control the user's other Chrome windows.
The dedicated profile preserves its own cookies and sign-ins between searches.

For each paper you want to import:

1. Open its **[PDF]** link and confirm that the PDF loads.
2. Return to the Scholar results page.
3. Click **Import to Zotero** for that paper.

Opening the PDF first lets the browser session preserve successful access and
increases the chance of importing the file successfully. Skip a paper when it
has no PDF link or the PDF remains blocked or inaccessible.

The import queue persists while navigating and refreshing Scholar. Click
**Finish search** when selection is complete; closing the observed Chrome window
is a fallback. The CLI then deduplicates the queue, verifies paper identity,
prepares accessible PDFs, reports unresolved downloads, and asks whether to
continue to Zotero.

### Read in Zotero

The CLI creates a new Zotero collection for each reading round and places the
selected papers into it, including papers already present elsewhere in the
library.

During close reading:

- open papers and create highlights containing quoted source text;
- add comments to highlights when they help explain relevance or disagreement;
- add the `cite` tag to papers intended for synthesis;
- use `maybe` or `reject` for uncertain or excluded papers.

Quoted-text highlights count as direct annotation evidence. Highlight comments,
standalone notes, and color meanings are captured as supporting interpretation,
but they are optional. If no comment is supplied, the LLM determines how a
relevant highlight can be used without inventing evidence.

When multiple highlight colors are used, the CLI can interpret a natural-language
description of their meanings and presents the resulting color mapping for
confirmation. Closing Zotero finalizes the current reading round without ending
the Literature Review project. While Zotero remains open, returning to the CLI
and asking what to do next synchronizes current highlights and previews the live
annotation checkpoint; closing Zotero still triggers the final checkpoint and
citation decisions.

Useful commands:

```text
/literature-next
/literature-reading-queue
/literature-context
/literature-mark P001 cite
/literature-citations
/literature-zotero-collections
```

### Organize and synthesize

Before writing, the plan distinguishes:

- direct evidence papers, whose annotations directly support the task;
- contextual papers, which frame or compare the direct evidence;
- proposed unrelated exclusions, which are shown for confirmation.

Only annotated papers enter the citation-range confirmation. The system does
not silently remove a user-selected paper: papers lacking direct matches are
briefly explained and can remain contextual when appropriate.
An empty citation selection is never applied immediately. The CLI asks whether
to keep the current range; choosing not to return reopens the selector so an
accidental Enter cannot clear or finalize the citation decision.

If enough papers are available and no organization was supplied, the CLI asks
whether the user wants to define sections in natural language or let the system
organize the cited papers. User-defined organization is converted into a
`Section / Focus / Papers` table for confirmation before generation.

Natural-language synthesis request:

```text
Write a Related Work section using the papers I marked cite.
```

Explicit command:

```text
/literature-synthesis write a Related Work section --style chi --format markdown,latex,docx --output ./related-work.md
```

The primary output is a readable Related Work Markdown file. Depending on the
request, the output package may also contain LaTeX or DOCX, BibTeX and CSL-JSON
references, and provenance or citation-audit files. It also creates an
`*-annotation-evidence-map.md` companion file that shows each selected
highlight's paper and page, the researcher comment and system interpretation,
and the subsection and sentence it supports in the final Related Work. The CLI
prints paths for both the Related Work and this annotation map. Incomplete
citation metadata never blocks the Related Work body. It is reported as a
reference-list limitation, while retrying or fixing citation details remains an
optional action.

Revise the latest synthesis without changing unrelated content or introducing
unsupported claims:

```text
/literature-revise Shorten the opening and make the comparison between the approaches clearer.
```

Revision feedback can also be entered as a natural-language prompt. Each
revision is saved separately and remains tied to the previous output and frozen
evidence package.

## Gephi Network Analysis

Gephi setup extracts the processed top-0.5% University A and University B graphs
under `datasets/gephi/university_patent/`. Each dataset includes a
science-topic/CPC-group overview, paper-patent graph, citation graphs, CSV
sidecars, and provenance manifests. See
[`datasets/gephi/README.md`](../datasets/gephi/README.md) for details.

### Open and inspect a graph

Start with a research goal in natural English:

```text
I want to explore Harvard's data about paper patent citation today and visualize this complex relationship.
```

The CLI opens Harvard's science–technology overview in Gephi. Use Stanford for
University B. Exploring paper–patent relationships defaults to the same overview
as the explicit command below; requests for paper-only, patent-only, or raw /
record-level data select those specific network variants.

```text
Open University A in Gephi
```

The overview opens as a plain graph with no pre-applied research layout,
coloring, or filters. Opening the packaged overview GEXF directly in Gephi has
the same plain initial appearance; opening through the CLI additionally enables
live read-back, provenance capture, and grounded actions.

Keep Gephi open while moving between the graph and CLI.

To inspect a node, click it in Gephi and ask:

```text
What does the node I just selected represent?
Find the node with the highest degree, highlight it, and report its total degree.
```

To inspect a cluster, brush, rectangle-select, or lasso multiple nodes, then ask:

```text
What does the cluster I just selected represent?
Summarize the topology and science-to-technology composition of this cluster.
Return the top 10 patent CPC groups and their names in the selected cluster.
```

The latest one-node selection is treated as a node request; a multi-node
selection is treated as a cluster. Clicking empty graph space clears the locked
selection.

### Modify the live graph

Natural-language actions include layouts, coloring, filtering, graph edits,
statistics, and exports:

```text
Color science and technology nodes by their semantic categories.
Apply ForceAtlas2 with scaling ratio 12, gravity 1.0, prevent overlap, and run 500 iterations.
```

Long layout runs use one updating status line. Press `Ctrl+C` to stop the layout
without closing Gephi; stable positions are retained.

Explicit equivalents:

```text
/gephi-layout Apply ForceAtlas2 with scaling ratio 12 and gravity 1.0
/gephi-appearance Color nodes by semantic category
/gephi-analyze Explain the currently selected neighborhood
/gephi-context
```

While a Gephi session is active, natural English requests can edit appearance
or inspect the current selection:

```text
coloring the node based on their semantic_group
colouring the nodes according to semantic_group
Give me info about the node I just clicked.
Tell me about the cluster I just brushed.
```

Coloring requests inspect the live attribute schema, apply the mapping, and
verify the resulting colors. An explicitly named column that is missing is
reported instead of silently substituting another attribute. Selection questions
read the latest captured node or area, including its attributes and connections;
they request a selection when none is captured. Explicit instructions questions
such as `How do I color nodes by semantic_group?` receive an explanation.

With bridge v0.37, clicking locks a single node as the analysis target while
highlighting its neighbors. Locked labels show node IDs; hovering expands only
the hovered node's original detailed label, and moving away restores the compact
labels. Original graph labels and attributes are preserved. A rectangle or brush
selection replaces the clicked focus.

Single-node analysis prints **Node data → Summary → Neighbors**, with a one-record
attribute table and a preview of five neighbors ranked by connecting edge count.
Incoming, outgoing, undirected, and self-loop counts are explicit. Full original
attributes and incident connections are saved as `*-node-data.csv` and
`*-neighbors.csv` beside the Markdown analysis; `*-selection-data.json` records
the deterministic data and source context.

An area selection automatically appends a three-panel distribution figure:
node types, semantic groups, and internal degree. Statistics use every selected
node, including isolates and missing attributes. Parallel edges count separately
and self-loops contribute twice to total internal degree. The report embeds the
PNG; SVG, distribution CSV, and per-node CSV are also saved alongside it. VS Code
and iTerm2 display the figure inline. A brushed region is not treated as a formal
detected community. Restart the CLI and relaunch Gephi after updating the bridge.

### Compare University A and B

Closing Gephi finalizes the active session. To apply compatible history to the
second dataset, ask:

```text
Analyze University B in the same way as University A.
```

The CLI can reuse compatible layout parameters, coloring logic, filters, and
analysis procedures. Dataset-specific node IDs, coordinates, and selections are
never transferred. Unsupported actions are reported instead of being presented
as successful.

Cross-dataset analysis is also available:

```text
/gephi-analyze Compare University A and University B using the selected science-to-technology neighborhoods --output ./university-comparison.md
```

With A's saved graph snapshot and B's captured session, a plain request such as
`Compare Uni A and Uni B and identify their shared structural features` now
automatically computes both sides and writes a report, metrics CSV, comparison
chart, degree-distribution CSV, and calculation provenance. Chinese requests
such as `帮我比较 Uni A 和 Uni B 的共同特征` use the same comparison route.

While Gephi is active, requests such as `Compare university B with A` or
`What do these two university networks have in common?` take precedence over an
older literature review. Reusing a setup selects the latest executed source
session rather than the session with the longest operation history. Verified
category-to-color mappings are copied by attribute value, preserving custom
hex colors across universities.

The TUI displays Harvard and Stanford in prompts, dataset labels, transfer
previews, answers, and comparison-chart legends. University A/B remain accepted
input aliases; older session labels are translated for display without changing
their saved identities or evidence.

Clicking a node or brushing a cluster preserves the existing node and edge
colors. Unselected elements fade to emphasize the selection; click focus does
not add thick dark edges. Node-label and hover-attribute text uses #424242
independently of node fill colors (bridge 0.36 or newer).

Comparison requests resolve `this data` against the active Gephi dataset:
`Can you compare this data with Harvard's data?` analyzes the current snapshot
and saved Harvard evidence without queuing a dataset switch. After Gephi closes,
`Compare the two data network we just explored` uses the saved Gephi context
and the matching reference session, taking precedence over an older literature
review. Explicit requests to compare papers, annotations, or literature reviews
retain their literature route.

Layout reuse also recognizes Run operations performed directly in Gephi when
the bridge recorded both the run and resulting node movement. For manual runs
whose iteration counts were not captured, the target executes a bounded replay
of up to 200 iterations or 90 seconds using the captured algorithm and settings.
Legacy session histories are enriched from their saved events without rewriting
the original evidence. Transfer previews name the actual target file's dataset;
completion reports distinguish configuration settings from layout execution and
show how many node positions changed. Matching settings alone does not verify
layout execution.

Comparison charts wrap long labels and reserve space for each section. They
inherit captured node colors: category rows use their node color; aggregate
rows use the most frequent color in the compared scope. Filled and outlined
bars distinguish the two datasets even when they share a palette. Region
distribution charts use each category's dominant node color and the selected
region's dominant color for degree bars. Palette provenance is saved with the
chart data; a fallback is used only when captured colors are unavailable.

The paired calculation uses NetworkX on captured snapshots, including density,
degree distribution, clustering, components, degree centralization, PageRank,
betweenness, and seeded Louvain communities. Both sides use the same simple,
undirected, unweighted projection (self-loops removed; parallel and reciprocal
edges collapsed). These are new analytical partitions, separate from the
community colors in Gephi. Cached results are reused only when the graph,
method, and library versions match. Existing statistics without matching
provenance are recalculated on both sides.

By default active filters determine the visible comparison scope. Explicit
`selected` requests require selections on both snapshots; explicit `whole graph`
requests use complete snapshots. Different active filter predicates, incomplete
snapshots, or incompatible network types are reported as missing prerequisites.
Unknown sampling or semantic definitions remain identified as unverified.
The automatic calculation supports up to 5,000 nodes and 100,000 captured edges
per side. Larger graphs require a smaller selection or filter. Above 200 nodes
on either side, both use the same bounded, seeded betweenness sampling policy.
Normalized measures and descriptive similarity thresholds are not significance
tests or a complete adjustment for network size.

In VS Code's integrated terminal and iTerm2, the comparison figure is appended
directly after the analysis and export summary. iTerm2 is detected automatically
and needs no additional plugin or image-viewer command.
Open this repository as the VS Code
folder: its workspace settings enable terminal images and GPU acceleration.
Create a new terminal after changing these settings if images do not appear.
The CLI converts its SVG figure to PNG and sends it using the inline image
protocol; no image-viewer command or VS Code extension is needed.
Image data is excluded from conversation transcripts. Other terminals,
redirected output, and tmux/screen sessions keep the chart-file output.
VS Code does not restore inline images when a terminal session is revived;
the exported SVG and PNG remain available.

Additional inspection and correction commands:

```text
/gephi-history
/gephi-grounding
/gephi-grounding set observation GO-0012 exclude "This was an accidental selection"
```
