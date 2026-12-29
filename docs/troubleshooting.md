# Troubleshooting

Run the commands from your Parallax checkout. On Windows use `py -3` instead of `python3`.
The installer reports `FAILED` (exit code 1) for a failed check and `ACTION REQUIRED`
(exit code 2) for outstanding manual steps. Address the first reported issue and
repeat the same setup command before changing anything else.

## Setup or tests fail

Update the repository and rerun the same case:

```bash
git pull --ff-only
python3 scripts/bootstrap.py --case literature
```

Use `--case gephi` or `--case all` as appropriate. Follow the exact `How to fix`
command printed for the failed step.

## Chrome does not open

Install or repair Google Chrome, close any previous observed Literature Chrome
window, and rerun:

```bash
python3 scripts/bootstrap.py --case literature
```

The workflow requires installed normal Chrome and does not silently switch to a
testing browser.

## The LLM is unavailable

Check `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL`, and `ANTHROPIC_BASE_URL` in the
repository-root `.env`. Corporate or custom certificate environments may also
need a valid `SSL_CERT_FILE`; the default runtime uses the `certifi` CA bundle.

## Zotero is not detected or import events are missing

Open Zotero once so it creates a profile, then close it. Rerun Literature setup,
or repair the bridge from the CLI:

```text
/literature-install-zotero-bridge
```

Restart Zotero after bridge installation. If Zotero is installed in a custom
location, set `ZOTERO_APP_PATH`, `ZOTERO_PROFILE_DIR`, or `ZOTERO_DATA_DIR` in
`.env`.

The bridge watches the import queue inside the current project directory. If
the repository was moved, renamed, or downloaded again, close Zotero and rerun
Literature setup so the bridge is rebound to this copy:

```bash
python3 scripts/bootstrap.py --case literature
```

## Gephi is not detected or read-back is unavailable

Close Gephi, confirm Gephi 0.11.2 and JDK 17+ are installed, then rerun setup
to install or verify Gephi bridge v0.37:

```bash
python3 scripts/bootstrap.py --case gephi
```

For a custom installation, set `GEPHI_APP_PATH` and `GEPHI_USERDIR` in `.env`.
An incompatible Gephi visualization API requires replacing the Gephi
installation; reinstalling only the JDK does not repair it.

## The repository was moved or renamed

Bridge paths are clone-specific. Rerun the relevant bootstrap case and restart
Zotero or Gephi.

## A paper still needs manual download

No identity-verified accessible PDF was captured for that paper. Do not
substitute a similarly titled file. Add the correct local PDF through the
reading queue or `/literature-observe-pdf`.

## Gephi datasets are missing

The archive is versioned; extracted files are local. If the extracted directory
is incomplete, move it aside first to preserve your changes. Then run:

```bash
python3 scripts/prepare_datasets.py
python3 scripts/bootstrap.py --case gephi --verify-only
```

See [included datasets](../datasets/gephi/README.md) for the expected layout.
