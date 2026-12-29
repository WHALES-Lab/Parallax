<div align="center">

<a href="https://whales-lab.github.io/parallax-homepage/"><img src="docs/assets/parallax.svg" width="340" alt="Parallax"></a>

**Bring what you highlight in Zotero and select in Gephi into the conversation.**

[![Paper](https://img.shields.io/badge/arXiv-2612.33706-B31B1B.svg)](https://arxiv.org/abs/2612.33706)
[![Python](https://img.shields.io/badge/Python-3.11%2B-346B99.svg)](https://www.python.org/downloads/)
[![CHI 2027](https://img.shields.io/badge/CHI-2027-275E58.svg)](#citation)

[Installation](#installation) · [First session](#first-session) · [Workflow guide](docs/workflows.md) · [Code guide](#repository-structure) · [Tests](#development) · [Project page](https://whales-lab.github.io/parallax-homepage/) · [Paper](https://arxiv.org/abs/2612.33706)

</div>

Click a node in Gephi and ask *“What does the node I just selected represent?”*
Parallax uses the active selection, so you don't need to copy a node ID into chat.
In Zotero, the same idea connects a highlighted passage and your comment to a
sentence in a related-work draft.

Parallax is a research prototype from [WHALES Lab](https://github.com/WHALES-Lab).
It runs in a terminal alongside the desktop applications you use for analysis.

![Parallax routes a request to an application, reads back activity and artifact state, then uses that evidence in a response or action. The two examples follow literature synthesis in Zotero and network analysis in Gephi.](docs/assets/workflow.png)

| Workflow | What you do | What Parallax can produce |
| :--- | :--- | :--- |
| [Literature synthesis](docs/workflows.md#literature-review) | Start from a question or local PDFs. Highlight passages, add notes, and choose papers in Zotero. | A related-work draft, bibliography, and a map from annotations to draft passages. |
| [Network analysis](docs/workflows.md#gephi-network-analysis) | Explore a graph, click a node, brush a cluster, or compare two networks in Gephi. | Selection-specific answers, graph edits, charts, and comparison reports. |

## Installation

### 1. Choose a workflow

**Supported platforms:** macOS, Windows 10/11, and Linux x64. Install
[Git](https://git-scm.com/downloads) and [Python 3.11 or newer](https://www.python.org/downloads/)
with `venv` and `pip`. You only need the desktop applications for the workflow you choose.

| Setup option | Install first | Before setup |
| :--- | :--- | :--- |
| `--case literature` | [Google Chrome](https://www.google.com/chrome/) and [Zotero](https://www.zotero.org/download/) (bridge manifest: 8.0 through 10.0.x) | Launch Zotero once to create a profile, then quit it. |
| `--case gephi` | [Gephi 0.11.2](https://github.com/gephi/gephi/releases/tag/v0.11.2) and a [JDK 17+](https://adoptium.net/temurin/releases/) with `java`, `javac`, and `jar` on your PATH | Quit Gephi. Allow 350 MB for the bundled network examples. |
| `--case all` | Both sets of applications | Complete both steps above. |

For model-assisted interpretation and writing, have an Anthropic API key ready.
Some operations have deterministic fallbacks, but they do not replace the full model-assisted workflow.

### 2. Clone and configure

```sh
git clone https://github.com/WHALES-Lab/Parallax.git
cd Parallax
```

Create `.env` from [`.env.example`](.env.example) in the repository root.
On macOS/Linux use `cp .env.example .env`; in PowerShell use
`Copy-Item .env.example .env`. Skip the copy if you already have a local `.env`.
Set `ANTHROPIC_API_KEY` in that file. The other settings are optional.

<details>
<summary>Model settings, optional services, and custom application paths</summary>

| Setting | Purpose |
| :--- | :--- |
| `ANTHROPIC_MODEL`, `ANTHROPIC_BASE_URL` | Default: `claude-sonnet-4-6` at `https://api.anthropic.com`. Only use a trusted endpoint. |
| `SEMANTIC_SCHOLAR_API_KEY`, `UNPAYWALL_EMAIL` | Metadata lookup and accessible PDF recovery. |
| `ZOTERO_APP_PATH`, `ZOTERO_PROFILE_DIR`, `ZOTERO_DATA_DIR` | Override Zotero application, profile, or library discovery. |
| `GEPHI_APP_PATH`, `GEPHI_USERDIR` | Override the Gephi installation or user directory. |
| `OPENALEX_API_KEY`, `PATENTSVIEW_API_KEY` | For rebuilding network datasets from external services. Not needed to explore the bundled graphs. |

</details>

### 3. Install the bridges and launch

Run these commands **from the repository root**. Replace `all` with
`literature` or `gephi` for a single workflow.

**macOS / Linux**

```bash
python3 scripts/bootstrap.py --case all
.venv/bin/python cli.py
```

**Windows PowerShell**

```powershell
py -3 scripts\bootstrap.py --case all
.\.venv\Scripts\python.exe cli.py
```

Bootstrap creates `.venv`, installs the Python dependencies, creates `.env` if
missing, checks the selected applications, installs their bridges, and runs
a short test suite. Gephi setup also unpacks the [example graphs](datasets/gephi/README.md).
It does not install the desktop applications or the JDK.

> [!IMPORTANT]
> Setup writes to the selected applications' local profiles. The Zotero bridge
> points to this checkout. If you move the project or switch copies, close the
> applications and rerun setup from the copy you intend to use.

Follow any **How to fix** instructions before starting the CLI. Rerun bootstrap
with `--verify-only` to check an installation without reinstalling, or use
`--skip-tests` to omit the smoke suite. See [troubleshooting](docs/troubleshooting.md)
for application discovery, credentials, and bridge repair.

## First session

Enter these examples **in Parallax**, not in your shell. Use `/help` for the
current workflow, `/help all` for all commands, and `/quit` to save and exit.

### Literature synthesis

Put PDFs you have permission to use in [`literature_papers/`](literature_papers/README.md).
Start with a specific question:

```text
/literature-folder literature_papers How do interactive tools help readers compare conflicting evidence?
```

Follow the prompts to review papers in Zotero. Highlight a passage, add your
interpretation as a note, and mark the papers to cite. Back in the terminal, ask:

```text
Write a Related Work section using the papers I marked cite.
```

Review the proposed outline before generating. Open the annotation evidence map
alongside the draft to check how each passage was used.
[Start from a Scholar search instead →](docs/workflows.md#start-from-a-research-question)

### Network analysis

No download or dataset API key is needed for this example.

```text
Open University A in Gephi
```

Leave Gephi open. Click one node and ask:

```text
What does the node I just selected represent?
```

Now brush a cluster and ask:

```text
Return the top 10 patent CPC groups and their names in the selected cluster.
```

[Explore graph edits and cross-network comparisons →](docs/workflows.md#compare-university-a-and-b)

## Data and privacy

Parallax keeps local session history, interaction events, checkpoints, generated
files, and a dedicated Chrome profile under `.project_cli/`. The literature and
network workflows keep separate evidence stores. Explicit export paths and
desktop applications may also store files outside this directory.

**Local storage does not mean offline processing.** Requests to the configured
model can include prompts and relevant evidence such as excerpts, notes, or graph
attributes. Search and metadata tools also contact external services. Check your
data-sharing requirements before using confidential or restricted material.
Keep `.env`, browser profiles, source PDFs, session logs, and private exports out
of commits and issue reports. Verify generated claims and citations before reuse.

## Repository structure

Start with [`cli.py`](cli.py) for the interactive session, command dispatch and
workflow coordination. The three Python packages follow Section 5 of the
[paper](https://arxiv.org/abs/2612.33706).

| Paper section | Code | What to look for |
| :--- | :--- | :--- |
| §5.1 General Technical Pipeline | [`core/`](core/) | Shared task representations, interaction history, grounding and runtime utilities. |
| §5.2 Literature Synthesis | [`literature/`](literature/) | The [Zotero bridge](literature/zotero_live_bridge_plugin/), [review decisions](literature/literature_review.py) and [draft generation](literature/academic_synthesis.py). |
| §5.3 Network Analysis | [`network/`](network/) | The [Gephi bridge](network/gephi_bridge_plugin/), [event contract](network/gephi_bridge_event_contract.md), [selection handling](network/gephi_observer.py) and [cross-network comparisons](network/gephi_comparison.py). |

To trace a request through the shared pipeline:

1. **Task Resolver and Router (§5.1.1).** [`task_semantics.py`](core/task_semantics.py) interprets the request and determines whether it requires work in an application.
2. **Read-Back Processor (§5.1.2).** The application adapters supply [interaction events](core/interaction_events.py) and artifact state. The processor groups events into [episodes](core/episode_segmentation.py) and links them to [semantic observations](core/semantic_observations.py).
3. **Grounding Composer (§5.1.3).** [`grounding_pipeline.py`](core/grounding_pipeline.py) records how evidence relates to the task, which items were selected, and whether they are [sufficient](core/sufficiency.py) for the [evidence package](core/evidence_package.py).

[`config/`](config/) holds the [Gephi visualization presets](config/gephi_visualization_presets/).
Keep your local `.env` at the repository root alongside [`.env.example`](.env.example).
See [`datasets/`](datasets/) and [`examples/`](examples/) for network data,
[`scripts/`](scripts/) for setup and checks, and [`tests/`](tests/) for regression tests.

## Development

To run the Python regression suite **without installing desktop bridges**, use
a fresh Python 3.11+ virtual environment. No model key is needed for these tests.

```bash
python -m pip install -r requirements.txt
python -m playwright install chromium --only-shell
python scripts/prepare_datasets.py
python -m unittest discover -q
```

The headless browser is for offline test fixtures only. Live literature sessions
use your installed Google Chrome with a dedicated profile.

For machine-readable results, run `python scripts/run_test_suite.py --case all --profile full`.
Select `literature` or `gephi` to narrow the suite, or `--profile setup` for smoke tests.

With Gephi 0.11.2 and a JDK installed, build the **Gephi bridge v0.37** and run
its headless interaction checks without installing the plugin:

```bash
python network/gephi_bridge_plugin/build_install.py --build-only
python scripts/test_gephi_focus.py
```

## Citation

[**Parallax: Addressing Grounding Asymmetry in Human-Agent Collaboration Across Conversation and Applications**](https://arxiv.org/abs/2612.33706)<br>
Haoze Guo, Haotian Li, Chengran Xu, and Yifang Wang · CHI 2027

```bibtex
@misc{guo2026parallax,
  title         = {Parallax: Addressing Grounding Asymmetry in Human-Agent Collaboration Across Conversation and Applications},
  author        = {Guo, Haoze and Li, Haotian and Xu, Chengran and Wang, Yifang},
  year          = {2026},
  eprint        = {2612.33706},
  archivePrefix = {arXiv},
  primaryClass  = {cs.HC},
  url           = {https://arxiv.org/abs/2612.33706}
}
```
