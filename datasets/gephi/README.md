# Included Gephi Datasets

The University A and University B comparison uses the processed data in
`university_patent.zip`. Gephi setup extracts it into `university_patent/`
automatically. To unpack it without installing any desktop software, run
`python scripts/prepare_datasets.py` from the repository root. Allow 350 MB
of free space. Existing directories are never replaced; move an incomplete
or outdated directory aside before re-running the command.
The internal directory names preserve the provenance of each institution.

## Sample

- Institution papers published from 2000 through 2026.
- Top 0.5% of papers by OpenAlex impact ranking.
- Paper-patent links retain Reliance on Science confidence >= 4.
- Science nodes use OpenAlex topics; technology nodes use exact CPC groups.

## Included Graphs

Each university directory contains:

- the science-technology overview graph;
- the paper-patent multiplex graph;
- pure paper and pure patent citation graphs;
- domain-, field-, and subfield-level paper graphs;
- the CSV sidecars and manifests needed to inspect the processed graph data.

The large raw OpenAlex yearly shards, bulk patent tables, top-1% variants, and
generation caches are intentionally excluded. They are not required for the
user-study workflow. Runtime sessions and regenerated data remain under
`.project_cli/`, which is ignored by Git.
