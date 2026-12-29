from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from literature.citation_outputs import (
    format_citation,
    merge_bibliography,
    normalize_style,
    parse_bibtex,
    render_bibtex,
    render_latex_document,
    write_docx,
)


def sample_packet() -> dict:
    return {
        "papers": [
            {
                "paper_id": "P001",
                "citation_key": "smith2025interaction",
                "title": "Interaction History for Human-AI Work",
                "authors": ["Alex Smith"],
                "year": "2025",
                "venue": "CHI",
                "doi": "10.1000/example",
                "url": "https://doi.org/10.1000/example",
                "item_type": "conferencePaper",
            }
        ],
        "evidence": [
            {
                "evidence_id": "E001",
                "paper_id": "P001",
                "citation_key": "smith2025interaction",
                "page": "7",
            }
        ],
    }


def sample_plan_and_prose() -> tuple[dict, dict]:
    plan = {
        "title": "Related Work: Interaction History",
        "sections": [
            {
                "title": "Interaction History",
                "claims": [
                    {
                        "claim_id": "C001",
                        "evidence_ids": ["E001"],
                    }
                ],
            }
        ],
    }
    prose = {
        "sections": [
            {
                "title": "Interaction History",
                "paragraphs": [
                    {
                        "sentences": [
                            {
                                "claim_ids": ["C001"],
                                "text": "Interaction history can restore prior task context.",
                            }
                        ],
                    }
                ],
            }
        ]
    }
    return plan, prose


class CitationOutputTests(unittest.TestCase):
    def test_builtin_and_known_family_csl_styles_are_supported(self) -> None:
        self.assertEqual(normalize_style("APA")["family"], "author-year")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "apa-custom.csl"
            path.write_text(
                """<style xmlns="http://purl.org/net/xbiblio/csl" version="1.0">
                <info><title>APA custom</title>
                <id>https://example.test/apa-custom</id></info></style>""",
                encoding="utf-8",
            )
            profile = normalize_style(path)

        self.assertEqual(profile["base_style"], "apa")
        self.assertEqual(profile["label"], "APA custom")

    def test_bibtex_merge_preserves_existing_key_and_applies_authoritative_fields(
        self,
    ) -> None:
        packet = sample_packet()
        with tempfile.TemporaryDirectory() as directory:
            existing = Path(directory) / "existing.bib"
            existing.write_text(
                """@article{userPreferredKey,
  title = {Old captured title},
  author = {A. Smith},
  year = {2024},
  doi = {10.1000/example},
  note = {Keep this user field},
}
""",
                encoding="utf-8",
            )
            result = merge_bibliography(packet, existing)

        self.assertEqual(packet["papers"][0]["citation_key"], "userPreferredKey")
        self.assertEqual(packet["evidence"][0]["citation_key"], "userPreferredKey")
        self.assertEqual(result["report"]["matched"][0]["key"], "userPreferredKey")
        self.assertTrue(result["report"]["metadata_conflicts"])
        rendered = render_bibtex(result["entries"])
        reparsed = parse_bibtex(rendered)
        self.assertEqual(reparsed[0]["fields"]["year"], "2025")
        self.assertEqual(
            reparsed[0]["fields"]["note"],
            "not annotated",
        )

    def test_apa_and_ieee_in_text_citations_use_verified_pages(self) -> None:
        packet = sample_packet()
        plan, _ = sample_plan_and_prose()

        apa = format_citation(["C001"], plan, packet, normalize_style("apa"))
        ieee = format_citation(["C001"], plan, packet, normalize_style("ieee"))

        self.assertEqual(apa, "(Smith, 2025, p. 7)")
        self.assertEqual(ieee, "[1, p. 7]")

    def test_latex_and_docx_outputs_contain_structured_citations(self) -> None:
        packet = sample_packet()
        plan, prose = sample_plan_and_prose()
        style = normalize_style("apa")
        latex = render_latex_document(
            plan,
            prose,
            packet,
            style,
            citation_command="cite",
        )
        self.assertIn(
            r"Interaction history can restore prior task context \cite[p.~7]{smith2025interaction}.",
            latex,
        )
        self.assertIn(r"\bibitem{smith2025interaction}", latex)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "related-work.docx"
            write_docx(path, plan, prose, packet, style)
            with zipfile.ZipFile(path) as archive:
                document = archive.read("word/document.xml")
                sources = archive.read("customXml/item1.xml")

        ET.fromstring(document)
        ET.fromstring(sources)
        document_text = document.decode("utf-8")
        self.assertIn("CITATION smith2025interaction", document_text)
        self.assertIn("(Smith, 2025, p. 7)", document_text)


if __name__ == "__main__":
    unittest.main()
