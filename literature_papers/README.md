# Local Literature Papers

Use this directory for papers that you have already collected and want to use in a literature-review session. Add PDF files directly here or organize them into subfolders before starting the CLI.

## Privacy and Git

PDF files in this directory are local research materials. They are ignored by Git and are not uploaded to the repository. This `README.md` is the only file in this directory intended to be versioned.

Do not change `.gitignore` to commit the PDFs. Some papers may be copyrighted or licensed only for personal research use.

## Start a Folder-First Review

1. Put your PDFs in `literature_papers/`.
2. Run the CLI from the repository root:

   ```bash
   python3 cli.py
   ```

3. Describe the corpus, requested output, and intended research contribution in natural language. For example:

   ```text
   You have collected a set of papers on the science of science and the impact of science and science funding in the literature_papers folder. Based on these papers, write a Related Work section that synthesizes the existing literature and motivates a new research contribution of your current work: developing an interactive data analysis tool for analyzing the multidimensional impacts of science funding and predicting the future impact of recent research grants.
   ```

The explicit command form is also available:

```text
/literature-folder literature_papers <topic and synthesis request>
```

## How the Folder Is Used

The system recursively discovers PDFs, resolves paper identities and citation metadata when possible, and assesses whether the corpus contains enough relevant papers, citation decisions, and page-level evidence for synthesis.

- If paper coverage is insufficient, the system recommends an additional literature search.
- If close-reading evidence is insufficient, the system prepares the papers for a Zotero reading session.
- If the evidence is ready, the system proposes a Related Work organization and synthesis plan.
- Subfolder names can be used as optional organizational categories, but the system may propose a different evidence-supported structure.

Only papers marked for citation and supported by usable annotations contribute paper claims to the generated Related Work section. Researcher comments are retained as interpretations that help explain how highlighted evidence relates to the intended contribution.

## Recommended Organization

You may keep all PDFs at the top level or group them by a meaningful research category:

```text
literature_papers/
  measurement/
  prediction/
  interactive_tools/
```

Folder names are optional organizational hints, not evidence that a paper supports a particular claim.
