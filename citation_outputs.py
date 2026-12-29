"""Deterministic citation, bibliography, LaTeX, and DOCX rendering."""

from __future__ import annotations

import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape, quoteattr


BUILTIN_STYLES = {
    "pandoc": {
        "id": "pandoc",
        "base_style": "pandoc",
        "family": "pandoc",
        "label": "Pandoc citations",
    },
    "apa": {
        "id": "apa",
        "base_style": "apa",
        "family": "author-year",
        "label": "APA",
    },
    "ieee": {
        "id": "ieee",
        "base_style": "ieee",
        "family": "numeric",
        "label": "IEEE",
    },
    "acm": {
        "id": "acm",
        "base_style": "acm",
        "family": "numeric",
        "label": "ACM",
    },
    "chi": {
        "id": "chi",
        "base_style": "chi",
        "family": "numeric",
        "label": "ACM CHI",
    },
}
LATEX_COMMANDS = {"cite", "citep", "citet", "autocite"}


def compact(value: Any) -> str:
    return " ".join(str(value or "").split())


def paragraph_sentences(paragraph: dict[str, Any]) -> list[dict[str, Any]]:
    values = paragraph.get("sentences", []) or []
    if values:
        return [value for value in values if isinstance(value, dict)]
    # Read legacy artifacts without producing new paragraph-level citations.
    if paragraph.get("text"):
        return [
            {
                "text": paragraph.get("text"),
                "claim_ids": paragraph.get("claim_ids", []) or [],
            }
        ]
    return []


def sentence_parts(value: Any) -> tuple[str, str]:
    text = compact(value)
    match = re.search(r"([.!?])([\"'’”)]*)$", text)
    if not match:
        return text, "."
    return text[: match.start()].rstrip(), match.group(1) + match.group(2)


def normalized(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", compact(value).lower()).strip()


def author_parts(author: Any) -> tuple[str, str]:
    text = compact(author)
    if not text:
        return "", ""
    if "," in text:
        family, given = text.split(",", 1)
        return compact(family), compact(given)
    parts = text.split()
    if len(parts) == 1:
        return parts[0], ""
    return parts[-1], " ".join(parts[:-1])


def initials(given: str) -> str:
    values = re.findall(r"[A-Za-z0-9]+", given)
    return " ".join(f"{value[0].upper()}." for value in values if value)


def normalize_style(style: str | Path | None) -> dict[str, str]:
    requested = compact(style or "pandoc")
    alias = requested.lower().replace("_", "-")
    aliases = {
        "apa7": "apa",
        "apa-7": "apa",
        "apa-7th": "apa",
        "ieee-with-url": "ieee",
        "association-for-computing-machinery": "acm",
        "acm-sigchi-proceedings": "chi",
        "acm-chi": "chi",
    }
    alias = aliases.get(alias, alias)
    if alias in BUILTIN_STYLES:
        return dict(BUILTIN_STYLES[alias])
    path = Path(requested).expanduser()
    if path.suffix.lower() != ".csl" or not path.exists():
        raise ValueError(
            "Unknown citation style. Use pandoc, apa, ieee, acm, chi, "
            "or a supported CSL file."
        )
    try:
        root = ET.fromstring(path.read_text(encoding="utf-8"))
    except (OSError, ET.ParseError) as error:
        raise ValueError(f"Cannot read CSL style {path}: {error}") from error
    title = ""
    identifier = ""
    for element in root.iter():
        local = element.tag.rsplit("}", 1)[-1]
        if local == "title" and not title:
            title = compact(element.text)
        elif local == "id" and not identifier:
            identifier = compact(element.text)
    marker = f"{path.stem} {title} {identifier}".lower()
    family = next(
        (
            known
            for known in ("apa", "ieee", "chi", "acm")
            if known in marker
        ),
        "",
    )
    if not family:
        raise ValueError(
            "This CSL file is valid, but its formatting family is not supported "
            "by the built-in renderer. Supported CSL families: APA, IEEE, ACM, CHI."
        )
    profile = dict(BUILTIN_STYLES[family])
    profile.update(
        {
            "id": identifier or path.stem,
            "label": title or profile["label"],
            "csl_path": str(path.resolve()),
        }
    )
    return profile


def paper_to_csl(paper: dict[str, Any]) -> dict[str, Any]:
    item_type = compact(paper.get("item_type")).lower()
    csl_type = (
        "paper-conference"
        if item_type in {"conferencepaper", "conference_paper", "inproceedings"}
        else "chapter"
        if item_type in {"booksection", "book-section", "incollection"}
        else "book"
        if item_type == "book"
        else "report"
        if item_type in {"report", "techreport", "preprint", "manuscript"}
        else "article-journal"
    )
    authors = []
    for author in paper.get("authors", []) or []:
        family, given = author_parts(author)
        record = {"family": family}
        if given:
            record["given"] = given
        authors.append(record)
    year = compact(paper.get("year"))
    record: dict[str, Any] = {
        "id": compact(paper.get("citation_key")),
        "type": csl_type,
        "title": compact(paper.get("title")),
        "author": authors,
    }
    if year.isdigit():
        record["issued"] = {"date-parts": [[int(year)]]}
    if paper.get("venue"):
        record["container-title"] = compact(paper.get("venue"))
    if paper.get("doi"):
        record["DOI"] = compact(paper.get("doi"))
    if paper.get("url"):
        record["URL"] = compact(paper.get("url"))
    return record


def csl_records(packet: dict[str, Any]) -> list[dict[str, Any]]:
    return [paper_to_csl(paper) for paper in packet.get("papers", []) or []]


def parse_bibtex(text: str) -> list[dict[str, Any]]:
    """Parse common BibTeX entries with balanced braced and quoted values."""
    entries = []
    index = 0
    length = len(text)
    while index < length:
        at = text.find("@", index)
        if at < 0:
            break
        type_match = re.match(r"@([A-Za-z]+)\s*([\{\(])", text[at:])
        if not type_match:
            index = at + 1
            continue
        entry_type = type_match.group(1).lower()
        opener = type_match.group(2)
        closer = "}" if opener == "{" else ")"
        cursor = at + type_match.end()
        key_end = text.find(",", cursor)
        if key_end < 0:
            break
        key = compact(text[cursor:key_end])
        cursor = key_end + 1
        fields: dict[str, str] = {}
        while cursor < length:
            while cursor < length and (text[cursor].isspace() or text[cursor] == ","):
                cursor += 1
            if cursor >= length or text[cursor] == closer:
                cursor += 1
                break
            name_match = re.match(r"([A-Za-z][A-Za-z0-9_-]*)\s*=", text[cursor:])
            if not name_match:
                cursor += 1
                continue
            name = name_match.group(1).lower()
            cursor += name_match.end()
            while cursor < length and text[cursor].isspace():
                cursor += 1
            if cursor >= length:
                break
            if text[cursor] == "{":
                start = cursor + 1
                depth = 1
                cursor += 1
                while cursor < length and depth:
                    if text[cursor] == "{" and text[cursor - 1] != "\\":
                        depth += 1
                    elif text[cursor] == "}" and text[cursor - 1] != "\\":
                        depth -= 1
                    cursor += 1
                value = text[start : cursor - 1]
            elif text[cursor] == '"':
                cursor += 1
                value_parts = []
                while cursor < length:
                    if text[cursor] == '"' and text[cursor - 1] != "\\":
                        cursor += 1
                        break
                    value_parts.append(text[cursor])
                    cursor += 1
                value = "".join(value_parts)
            else:
                start = cursor
                while cursor < length and text[cursor] not in {",", closer}:
                    cursor += 1
                value = text[start:cursor]
            fields[name] = compact(value)
        if key:
            entries.append({"entry_type": entry_type, "key": key, "fields": fields})
        index = max(cursor, at + 1)
    return entries


def bibtex_entry_for_paper(paper: dict[str, Any]) -> dict[str, Any]:
    item_type = compact(paper.get("item_type")).lower()
    entry_type = (
        "inproceedings"
        if item_type in {"conferencepaper", "conference_paper", "inproceedings"}
        else "book"
        if item_type in {"book", "booksection", "incollection"}
        else "phdthesis"
        if item_type in {"thesis", "phdthesis", "mastersthesis"}
        else "techreport"
        if item_type in {"report", "techreport"}
        else "misc"
        if item_type in {"preprint", "manuscript"}
        else "article"
    )
    venue_field = (
        "booktitle"
        if entry_type == "inproceedings"
        else "journal"
        if entry_type == "article"
        else "howpublished"
        if entry_type == "misc"
        else "institution"
        if entry_type == "techreport"
        else ""
    )
    fields = {
        "title": compact(paper.get("title")),
        "author": " and ".join(paper.get("authors", []) or []),
        "year": compact(paper.get("year")),
        "doi": compact(paper.get("doi")),
        "url": compact(paper.get("url")),
        "note": compact(
            paper.get("annotation_status")
            or ("annotated" if paper.get("has_annotations") else "not annotated")
        ),
    }
    if venue_field:
        fields[venue_field] = compact(paper.get("venue"))
    if paper.get("arxiv_id"):
        fields["eprint"] = compact(paper.get("arxiv_id"))
        fields["archiveprefix"] = "arXiv"
    return {
        "entry_type": entry_type,
        "key": compact(paper.get("citation_key")),
        "fields": {key: value for key, value in fields.items() if value},
    }


def entry_identities(entry: dict[str, Any]) -> set[str]:
    fields = entry.get("fields") or {}
    identities = set()
    doi = normalized(fields.get("doi")).replace(" ", "")
    if doi:
        identities.add(f"doi:{doi}")
    arxiv = compact(fields.get("eprint"))
    if not arxiv:
        match = re.search(
            r"(?i)(\d{4}\.\d{4,5})",
            compact(fields.get("url")),
        )
        arxiv = match.group(1) if match else ""
    if arxiv:
        identities.add(f"arxiv:{arxiv.lower()}")
    title = normalized(fields.get("title"))
    year = normalized(fields.get("year"))
    author = normalized(fields.get("author"))
    if title:
        identities.add(f"title:{title}|{year}|{author}")
        identities.add(f"title-year:{title}|{year}")
    return identities


def unique_key(base: str, used: set[str]) -> str:
    if base not in used:
        return base
    suffix = "a"
    while f"{base}{suffix}" in used:
        suffix = chr(ord(suffix) + 1)
    return f"{base}{suffix}"


def merge_bibliography(
    packet: dict[str, Any],
    existing_path: Path | None = None,
) -> dict[str, Any]:
    existing_entries = []
    if existing_path:
        path = Path(existing_path).expanduser()
        if not path.exists():
            raise ValueError(f"Existing bibliography does not exist: {path}")
        existing_entries = parse_bibtex(path.read_text(encoding="utf-8"))
    entries = [
        {
            "entry_type": entry["entry_type"],
            "key": entry["key"],
            "fields": dict(entry.get("fields") or {}),
        }
        for entry in existing_entries
    ]
    used = {entry["key"] for entry in entries}
    key_map: dict[str, str] = {}
    matched = []
    added = []
    renamed = []
    conflicts = []
    bibliography_papers = (
        packet.get("bibliography_papers")
        if "bibliography_papers" in packet
        else packet.get("papers", [])
    )
    for paper in bibliography_papers or []:
        generated = bibtex_entry_for_paper(paper)
        generated_identities = entry_identities(generated)
        match = next(
            (
                entry
                for entry in entries
                if generated_identities & entry_identities(entry)
            ),
            None,
        )
        old_key = generated["key"]
        if match:
            key = match["key"]
            for field in ("title", "author", "year", "doi", "url"):
                old_value = compact(match["fields"].get(field))
                new_value = compact(generated["fields"].get(field))
                if old_value and new_value and normalized(old_value) != normalized(new_value):
                    conflicts.append(
                        {
                            "key": key,
                            "field": field,
                            "existing": old_value,
                            "authoritative": new_value,
                            "resolution": "authoritative_applied",
                        }
                    )
            match["entry_type"] = generated["entry_type"]
            match["fields"].update(generated["fields"])
            matched.append({"paper_id": paper.get("paper_id"), "key": key})
        else:
            key = unique_key(old_key, used)
            if key != old_key:
                renamed.append(
                    {
                        "paper_id": paper.get("paper_id"),
                        "requested_key": old_key,
                        "assigned_key": key,
                        "reason": "key_collision",
                    }
                )
            generated["key"] = key
            entries.append(generated)
            used.add(key)
            added.append({"paper_id": paper.get("paper_id"), "key": key})
        key_map[old_key] = key
        paper["citation_key"] = key
    for evidence in packet.get("evidence", []) or []:
        old_key = compact(evidence.get("citation_key"))
        evidence["citation_key"] = key_map.get(old_key, old_key)
    return {
        "entries": entries,
        "key_map": key_map,
        "report": {
            "existing_bibliography": str(existing_path or ""),
            "existing_entry_count": len(existing_entries),
            "output_entry_count": len(entries),
            "matched": matched,
            "added": added,
            "renamed": renamed,
            "metadata_conflicts": conflicts,
        },
    }


def bibtex_escape(value: Any) -> str:
    return (
        compact(value)
        .replace("\\", "\\\\")
        .replace("{", "\\{")
        .replace("}", "\\}")
    )


def render_bibtex(entries: list[dict[str, Any]]) -> str:
    blocks = []
    preferred = [
        "title",
        "author",
        "year",
        "booktitle",
        "journal",
        "howpublished",
        "institution",
        "doi",
        "url",
        "eprint",
        "archiveprefix",
        "note",
    ]
    for entry in entries:
        fields = entry.get("fields") or {}
        ordered = preferred + sorted(set(fields) - set(preferred))
        lines = [f"@{entry.get('entry_type', 'article')}{{{entry.get('key')},"]
        for field in ordered:
            value = compact(fields.get(field))
            if value:
                rendered_name = "archivePrefix" if field == "archiveprefix" else field
                lines.append(f"  {rendered_name} = {{{bibtex_escape(value)}}},")
        lines.append("}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks).rstrip() + ("\n" if blocks else "")


def citation_items(
    claim_ids: list[str],
    plan: dict[str, Any],
    packet: dict[str, Any],
) -> list[dict[str, str]]:
    claims = {
        compact(claim.get("claim_id")): claim
        for section in plan.get("sections", []) or []
        for claim in section.get("claims", []) or []
    }
    evidence = {
        compact(item.get("evidence_id")): item
        for item in packet.get("evidence", []) or []
    }
    items = []
    seen = set()
    for claim_id in claim_ids:
        for evidence_id in (claims.get(compact(claim_id)) or {}).get(
            "evidence_ids", []
        ) or []:
            item = evidence.get(compact(evidence_id))
            if not item:
                continue
            identity = (
                compact(item.get("citation_key")),
                compact(item.get("page")),
            )
            if not identity[0] or identity in seen:
                continue
            seen.add(identity)
            items.append({"key": identity[0], "page": identity[1]})
    return items


def citation_number_map(plan: dict[str, Any], packet: dict[str, Any]) -> dict[str, int]:
    ordered = []
    for section in plan.get("sections", []) or []:
        for claim in section.get("claims", []) or []:
            for item in citation_items(
                [compact(claim.get("claim_id"))],
                plan,
                packet,
            ):
                if item["key"] not in ordered:
                    ordered.append(item["key"])
    for paper in packet.get("papers", []) or []:
        key = compact(paper.get("citation_key"))
        if key and key not in ordered:
            ordered.append(key)
    return {key: index for index, key in enumerate(ordered, start=1)}


def in_text_author(paper: dict[str, Any]) -> str:
    families = [author_parts(value)[0] for value in paper.get("authors", []) or []]
    families = [value for value in families if value]
    if not families:
        return "Anonymous"
    if len(families) == 1:
        return families[0]
    if len(families) == 2:
        return f"{families[0]} & {families[1]}"
    return f"{families[0]} et al."


def format_citation(
    claim_ids: list[str],
    plan: dict[str, Any],
    packet: dict[str, Any],
    style: dict[str, str],
) -> str:
    items = citation_items(claim_ids, plan, packet)
    if not items:
        return ""
    if style["family"] == "pandoc":
        values = [
            f"@{item['key']}, p. {item['page']}"
            if item["page"]
            else f"@{item['key']}"
            for item in items
        ]
        return "[" + "; ".join(values) + "]"
    if style["family"] == "numeric":
        numbers = citation_number_map(plan, packet)
        values = [
            f"{numbers[item['key']]}, p. {item['page']}"
            if item["page"]
            else str(numbers[item["key"]])
            for item in items
        ]
        return "[" + "; ".join(values) + "]"
    papers = {
        compact(paper.get("citation_key")): paper
        for paper in packet.get("papers", []) or []
    }
    values = []
    for item in items:
        paper = papers.get(item["key"], {})
        text = f"{in_text_author(paper)}, {compact(paper.get('year')) or 'n.d.'}"
        if item["page"]:
            text += f", p. {item['page']}"
        values.append(text)
    return "(" + "; ".join(values) + ")"


def format_author_list(paper: dict[str, Any], style: dict[str, str]) -> str:
    authors = list(paper.get("authors", []) or [])
    if not authors:
        return "Anonymous"
    if style.get("base_style") == "apa":
        values = []
        for author in authors:
            family, given = author_parts(author)
            values.append(f"{family}, {initials(given)}".rstrip(", "))
        if len(values) == 1:
            return values[0]
        return ", ".join(values[:-1]) + ", & " + values[-1]
    if style.get("base_style") == "ieee":
        values = []
        for author in authors:
            family, given = author_parts(author)
            values.append(f"{initials(given)} {family}".strip())
        return ", ".join(values)
    return ", ".join(compact(author) for author in authors)


def format_reference(
    paper: dict[str, Any],
    style: dict[str, str],
    number: int | None = None,
) -> str:
    authors = format_author_list(paper, style)
    year = compact(paper.get("year")) or "n.d."
    title = compact(paper.get("title"))
    venue = compact(paper.get("venue"))
    locator = compact(paper.get("doi") or paper.get("url"))
    if style.get("base_style") == "apa":
        text = f"{authors} ({year}). {title}."
        if venue:
            text += f" {venue}."
    elif style.get("base_style") == "ieee":
        text = f'{authors}, "{title},"'
        if venue:
            text += f" {venue},"
        text += f" {year}."
    else:
        text = f"{authors}. {year}. {title}."
        if venue:
            text += f" {venue}."
    if locator:
        text += f" {locator}"
    return (f"[{number}] " if number is not None else "") + text


def latex_escape(value: Any) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(character, character) for character in str(value))


def latex_citation(
    claim_ids: list[str],
    plan: dict[str, Any],
    packet: dict[str, Any],
    command: str,
) -> str:
    if command not in LATEX_COMMANDS:
        raise ValueError(
            "Unknown LaTeX citation command. Use cite, citep, citet, or autocite."
        )
    values = []
    for item in citation_items(claim_ids, plan, packet):
        locator = f"[p.~{latex_escape(item['page'])}]" if item["page"] else ""
        values.append(f"\\{command}{locator}{{{item['key']}}}")
    return "".join(values)


def render_latex_document(
    plan: dict[str, Any],
    prose: dict[str, Any],
    packet: dict[str, Any],
    style: dict[str, str],
    *,
    citation_command: str = "cite",
) -> str:
    lines = [
        r"\documentclass[11pt]{article}",
        r"\usepackage[margin=1in]{geometry}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{hyperref}",
        r"\begin{document}",
        f"\\section*{{{latex_escape(plan.get('title') or 'Related Work')}}}",
        "",
    ]
    for section in prose.get("sections", []) or []:
        lines.append(f"\\subsection*{{{latex_escape(section.get('title'))}}}")
        lines.append("")
        for paragraph in section.get("paragraphs", []) or []:
            rendered_sentences = []
            for sentence in paragraph_sentences(paragraph):
                citation = latex_citation(
                    sentence.get("claim_ids", []) or [],
                    plan,
                    packet,
                    citation_command,
                )
                stem, punctuation = sentence_parts(sentence.get("text"))
                rendered_sentences.append(
                    f"{latex_escape(stem)} {citation}{latex_escape(punctuation)}".strip()
                )
            if rendered_sentences:
                lines.extend([" ".join(rendered_sentences), ""])
    lines.extend([r"\begin{thebibliography}{99}", ""])
    numbers = citation_number_map(plan, packet)
    for paper in sorted(
        packet.get("papers", []) or [],
        key=lambda item: numbers.get(compact(item.get("citation_key")), 9999),
    ):
        reference = format_reference(paper, style)
        lines.append(
            f"\\bibitem{{{paper.get('citation_key')}}} {latex_escape(reference)}"
        )
    lines.extend(["", r"\end{thebibliography}", r"\end{document}", ""])
    return "\n".join(lines)


def word_paragraph(text: str, style: str = "") -> str:
    paragraph_properties = (
        f"<w:pPr><w:pStyle w:val={quoteattr(style)}/></w:pPr>" if style else ""
    )
    return (
        "<w:p>"
        + paragraph_properties
        + "<w:r><w:t xml:space=\"preserve\">"
        + escape(text)
        + "</w:t></w:r></w:p>"
    )


def word_citation_field(keys: list[str], rendered: str) -> str:
    if not keys:
        return ""
    instruction = f" CITATION {keys[0]} "
    for key in keys[1:]:
        instruction += f"\\m {key} "
    instruction += "\\l 1033 "
    return (
        "<w:fldSimple w:instr="
        + quoteattr(instruction)
        + "><w:r><w:t xml:space=\"preserve\">"
        + escape(rendered)
        + "</w:t></w:r></w:fldSimple>"
    )


def word_prose_paragraph(
    paragraph: dict[str, Any],
    plan: dict[str, Any],
    packet: dict[str, Any],
    style: dict[str, str],
) -> str:
    runs = []
    for index, sentence in enumerate(paragraph_sentences(paragraph)):
        claim_ids = sentence.get("claim_ids", []) or []
        items = citation_items(claim_ids, plan, packet)
        citation = format_citation(claim_ids, plan, packet, style)
        stem, punctuation = sentence_parts(sentence.get("text"))
        prefix = " " if index else ""
        runs.append(
            "<w:r><w:t xml:space=\"preserve\">"
            + escape(prefix + stem + (" " if citation else ""))
            + "</w:t></w:r>"
        )
        runs.append(word_citation_field([item["key"] for item in items], citation))
        runs.append(
            "<w:r><w:t xml:space=\"preserve\">"
            + escape(punctuation)
            + "</w:t></w:r>"
        )
    return "<w:p>" + "".join(runs) + "</w:p>"


def word_bibliography_sources(packet: dict[str, Any]) -> str:
    sources = []
    for paper in packet.get("papers", []) or []:
        people = []
        for author in paper.get("authors", []) or []:
            family, given = author_parts(author)
            people.append(
                "<b:Person>"
                f"<b:Last>{escape(family)}</b:Last>"
                f"<b:First>{escape(given)}</b:First>"
                "</b:Person>"
            )
        sources.append(
            "<b:Source>"
            f"<b:Tag>{escape(compact(paper.get('citation_key')))}</b:Tag>"
            "<b:SourceType>JournalArticle</b:SourceType>"
            "<b:Author><b:Author><b:NameList>"
            + "".join(people)
            + "</b:NameList></b:Author></b:Author>"
            f"<b:Title>{escape(compact(paper.get('title')))}</b:Title>"
            f"<b:Year>{escape(compact(paper.get('year')))}</b:Year>"
            f"<b:JournalName>{escape(compact(paper.get('venue')))}</b:JournalName>"
            f"<b:URL>{escape(compact(paper.get('url')))}</b:URL>"
            "</b:Source>"
        )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="no"?>'
        '<b:Sources xmlns:b="http://schemas.openxmlformats.org/'
        'officeDocument/2006/bibliography" Version="6">'
        + "".join(sources)
        + "</b:Sources>"
    )


def write_docx(
    path: Path,
    plan: dict[str, Any],
    prose: dict[str, Any],
    packet: dict[str, Any],
    style: dict[str, str],
) -> None:
    numbers = citation_number_map(plan, packet)
    body = [word_paragraph(compact(plan.get("title") or "Related Work"), "Title")]
    for section in prose.get("sections", []) or []:
        body.append(word_paragraph(compact(section.get("title")), "Heading1"))
        for paragraph in section.get("paragraphs", []) or []:
            body.append(word_prose_paragraph(paragraph, plan, packet, style))
    body.append(word_paragraph("References", "Heading1"))
    for paper in sorted(
        packet.get("papers", []) or [],
        key=lambda item: numbers.get(compact(item.get("citation_key")), 9999),
    ):
        body.append(
            word_paragraph(
                format_reference(
                    paper,
                    style,
                    numbers.get(compact(paper.get("citation_key")))
                    if style["family"] == "numeric"
                    else None,
                )
            )
        )
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/'
        'wordprocessingml/2006/main"><w:body>'
        + "".join(body)
        + '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/>'
        '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" '
        'w:left="1440"/></w:sectPr></w:body></w:document>'
    )
    styles = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:styles xmlns:w="http://schemas.openxmlformats.org/'
        'wordprocessingml/2006/main">'
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal">'
        '<w:name w:val="Normal"/><w:rPr><w:rFonts w:ascii="Times New Roman" '
        'w:hAnsi="Times New Roman"/><w:sz w:val="22"/></w:rPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/>'
        '<w:basedOn w:val="Normal"/><w:rPr><w:b/><w:sz w:val="32"/></w:rPr>'
        '</w:style><w:style w:type="paragraph" w:styleId="Heading1">'
        '<w:name w:val="heading 1"/><w:basedOn w:val="Normal"/>'
        '<w:rPr><w:b/><w:sz w:val="26"/></w:rPr></w:style></w:styles>'
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-'
        'package.relationships+xml"/><Default Extension="xml" '
        'ContentType="application/xml"/><Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.'
        'wordprocessingml.document.main+xml"/><Override '
        'PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-'
        'officedocument.wordprocessingml.styles+xml"/><Override '
        'PartName="/customXml/itemProps1.xml" ContentType="application/vnd.'
        'openxmlformats-officedocument.customXmlProperties+xml"/></Types>'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/'
        'relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.'
        'org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/></Relationships>'
    )
    document_rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/'
        'relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.'
        'org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/'
        'officeDocument/2006/relationships/customXml" '
        'Target="../customXml/item1.xml"/>'
        '</Relationships>'
    )
    custom_xml_rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/'
        'relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.'
        'org/officeDocument/2006/relationships/customXmlProps" '
        'Target="itemProps1.xml"/></Relationships>'
    )
    custom_xml_properties = (
        '<?xml version="1.0" encoding="UTF-8" standalone="no"?>'
        '<ds:datastoreItem ds:itemID="{83C2E047-EC18-4E44-A9C8-70A2CB7C5A41}" '
        'xmlns:ds="http://schemas.openxmlformats.org/officeDocument/2006/customXml">'
        '<ds:schemaRefs><ds:schemaRef ds:uri="http://schemas.openxmlformats.org/'
        'officeDocument/2006/bibliography"/></ds:schemaRefs></ds:datastoreItem>'
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", rels)
        archive.writestr("word/document.xml", document)
        archive.writestr("word/styles.xml", styles)
        archive.writestr("word/_rels/document.xml.rels", document_rels)
        archive.writestr("customXml/item1.xml", word_bibliography_sources(packet))
        archive.writestr("customXml/_rels/item1.xml.rels", custom_xml_rels)
        archive.writestr("customXml/itemProps1.xml", custom_xml_properties)


def companion_path(output: Path, suffix: str) -> Path:
    return output.with_name(f"{output.stem}-{suffix}")


def write_submission_outputs(
    output: Path,
    packet: dict[str, Any],
    plan: dict[str, Any],
    prose: dict[str, Any],
    style: dict[str, str],
    formats: list[str],
    *,
    citation_command: str = "cite",
    merge_report: dict[str, Any] | None = None,
) -> dict[str, str]:
    paths: dict[str, str] = {}
    csl_path = companion_path(output, "references.csl.json")
    csl_path.write_text(
        json.dumps(csl_records(packet), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    paths["csl_json"] = str(csl_path)
    report_path = companion_path(output, "bibliography-merge-report.json")
    report = dict(merge_report or {})
    report.update(
        {
            "style": style,
            "formats": formats,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    paths["bibliography_merge_report"] = str(report_path)
    if "latex" in formats:
        latex_path = output.with_suffix(".tex")
        latex_path.write_text(
            render_latex_document(
                plan,
                prose,
                packet,
                style,
                citation_command=citation_command,
            ),
            encoding="utf-8",
        )
        paths["latex"] = str(latex_path)
    if "docx" in formats:
        docx_path = output.with_suffix(".docx")
        write_docx(docx_path, plan, prose, packet, style)
        paths["docx"] = str(docx_path)
    return paths
