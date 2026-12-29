from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from literature.citation_metadata import (
    resolve_review_metadata,
    semantic_scholar_metadata,
    semantic_scholar_title_candidates,
    stable_identity,
)


class CitationMetadataTests(unittest.TestCase):
    def test_placeholder_doi_falls_back_to_arxiv_id_in_local_pdf_path(self) -> None:
        identity = stable_identity(
            {
                "doi": "10.1145/nnnnnnn.nnnnnnn",
                "local_pdf_path": "/papers/2306.15774v2.pdf",
                "title": "Next Steps for Human-Centered Generative AI",
            }
        )

        self.assertEqual(identity, ("arxiv", "2306.15774"))

    def test_common_acm_example_doi_does_not_override_local_arxiv_identity(self) -> None:
        identity = stable_identity(
            {
                "doi": "10.1145/1122445.1122456",
                "local_pdf_path": "/papers/2410.10644v1.pdf",
                "title": "Functional Flexibility in Generative AI Interfaces",
            }
        )

        self.assertEqual(identity, ("arxiv", "2410.10644"))

    def test_semantic_scholar_title_search_uses_shared_client(self) -> None:
        from unittest.mock import patch

        payload = {
            "data": [
                {
                    "paperId": "S2-1",
                    "title": "Interaction History",
                    "authors": [{"name": "Alex Smith"}],
                    "year": 2026,
                    "externalIds": {"DOI": "10.1000/example"},
                    "publicationTypes": ["Conference"],
                }
            ]
        }
        with patch(
            "literature.citation_metadata.semantic_scholar_request_json",
            return_value=(payload, "ok"),
        ) as request_json:
            candidates = semantic_scholar_title_candidates("Interaction History")

        self.assertEqual(candidates[0]["semantic_scholar_id"], "S2-1")
        self.assertIn("paper/search?", request_json.call_args.args[0])
        self.assertIn("query=Interaction+History", request_json.call_args.args[0])

    def test_semantic_scholar_metadata_uses_shared_client(self) -> None:
        payload = {
            "title": "Interaction History",
            "authors": [{"name": "Alex Smith"}],
            "year": 2026,
            "venue": "CHI",
            "externalIds": {"DOI": "10.1000/example"},
            "url": "https://www.semanticscholar.org/paper/example",
            "publicationTypes": ["Conference"],
        }
        from unittest.mock import patch

        with patch(
            "literature.citation_metadata.semantic_scholar_request_json",
            return_value=(payload, "ok"),
        ) as request_json:
            metadata = semantic_scholar_metadata("DOI:10.1000/example")

        self.assertEqual(metadata["title"], "Interaction History")
        self.assertEqual(metadata["source"], "semantic_scholar")
        self.assertIn("DOI:10.1000%2Fexample", request_json.call_args.args[0])

    def test_authoritative_metadata_is_applied_and_initials_are_not_conflicts(self) -> None:
        paper = {
            "id": "P001",
            "title": "Captured title",
            "authors": ["RA Fabes", "CL Martin"],
            "year": "2025",
            "doi": "10.1000/example",
            "url": "https://example.test/captured",
            "item_type": "article",
        }

        def crossref(_identifier: str, **_kwargs: object) -> dict:
            return {
                "title": "Authoritative Title",
                "authors": ["Richard A. Fabes", "Carol Lynn Martin"],
                "year": "2026",
                "doi": "10.1000/example",
                "url": "https://doi.org/10.1000/example",
                "venue": "Proceedings of Example",
                "item_type": "conferencePaper",
                "source": "crossref",
            }

        with tempfile.TemporaryDirectory() as directory:
            result = resolve_review_metadata(
                {"review_id": "R-test"},
                [paper],
                cache_path=Path(directory) / "cache.json",
                fetchers={"doi": crossref},
            )

        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["verified"], 1)
        self.assertEqual(paper["title"], "Authoritative Title")
        self.assertEqual(paper["authors"][0], "Richard A. Fabes")
        self.assertEqual(paper["year"], "2026")
        self.assertEqual(paper["venue"], "Proceedings of Example")
        self.assertFalse(
            any(
                conflict["field"] == "authors"
                for conflict in result["records"][0]["conflicts"]
            )
        )
        self.assertTrue(
            all(
                conflict["resolution"] == "authoritative_applied"
                for conflict in result["records"][0]["conflicts"]
            )
        )

    def test_missing_stable_identity_blocks_citation_generation(self) -> None:
        paper = {
            "id": "P001",
            "title": "A title-only record",
            "authors": ["Alex Smith"],
            "year": "2025",
            "item_type": "article",
        }
        with tempfile.TemporaryDirectory() as directory:
            result = resolve_review_metadata(
                {"review_id": "R-test"},
                [paper],
                cache_path=Path(directory) / "cache.json",
                allow_network=False,
            )

        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["incomplete"], 1)
        self.assertFalse(
            result["records"][0]["required_fields"]["stable_identity"]
        )

    def test_title_search_recovers_stable_identity_with_strict_match(self) -> None:
        paper = {
            "id": "P001",
            "title": "Interaction History for Human-AI Collaboration",
            "authors": ["Q Xu", "Y Li", "M Yang…"],
            "year": "2025",
            "venue": "Proceedings of …",
        }

        def title_search(_title: str, **_kwargs: object) -> list[dict]:
            return [
                {
                    "title": "Interaction History for Human-AI Collaboration",
                    "authors": ["Qian Xu", "Yan Li", "Ming Yang"],
                    "year": "2025",
                    "venue": "CHI Conference on Human Factors in Computing Systems",
                    "doi": "10.1145/123.456",
                    "semantic_scholar_id": "S2-verified",
                    "item_type": "conference",
                    "source": "semantic_scholar",
                }
            ]

        def crossref(identifier: str, **_kwargs: object) -> dict:
            self.assertEqual(identifier, "10.1145/123.456")
            return {
                "title": "Interaction History for Human-AI Collaboration",
                "authors": ["Qian Xu", "Yan Li", "Ming Yang"],
                "year": "2025",
                "venue": "CHI Conference on Human Factors in Computing Systems",
                "doi": identifier,
                "item_type": "conferencePaper",
                "source": "crossref",
            }

        with tempfile.TemporaryDirectory() as directory:
            result = resolve_review_metadata(
                {"review_id": "R-test"},
                [paper],
                cache_path=Path(directory) / "cache.json",
                fetchers={"title_search": title_search, "doi": crossref},
            )

        self.assertEqual(result["status"], "ready")
        self.assertEqual(paper["doi"], "10.1145/123.456")
        self.assertEqual(paper["authors"][-1], "Ming Yang")
        self.assertEqual(
            result["records"][0]["identity_recovery"]["status"],
            "verified_match",
        )

    def test_title_search_rejects_wrong_first_author(self) -> None:
        paper = {
            "id": "P001",
            "title": "Shared Paper Title",
            "authors": ["Alex Smith", "Taylor Jones…"],
            "year": "2025",
        }

        def title_search(_title: str, **_kwargs: object) -> list[dict]:
            return [
                {
                    "title": "Shared Paper Title",
                    "authors": ["Morgan Lee", "Taylor Jones"],
                    "year": "2025",
                    "doi": "10.1000/wrong",
                    "item_type": "journalArticle",
                    "source": "semantic_scholar",
                }
            ]

        with tempfile.TemporaryDirectory() as directory:
            result = resolve_review_metadata(
                {"review_id": "R-test"},
                [paper],
                cache_path=Path(directory) / "cache.json",
                fetchers={"title_search": title_search},
            )

        self.assertEqual(result["status"], "blocked")
        self.assertFalse(paper.get("doi"))
        self.assertEqual(
            result["records"][0]["identity_recovery"]["status"],
            "not_found",
        )

    def test_arxiv_identity_completes_deterministic_preprint_fields(self) -> None:
        paper = {
            "id": "P002",
            "title": "A Verified Preprint",
            "authors": ["Alex Smith", "Taylor Jones"],
            "year": "2026",
            "venue": "arXiv preprint …",
            "arxiv_id": "2608.00808",
        }

        def unavailable(_identifier: str, **_kwargs: object) -> dict:
            raise OSError("temporarily unavailable")

        with tempfile.TemporaryDirectory() as directory:
            result = resolve_review_metadata(
                {"review_id": "R-test"},
                [paper],
                cache_path=Path(directory) / "cache.json",
                fetchers={"arxiv": unavailable, "semantic_scholar": unavailable},
            )

        self.assertEqual(result["status"], "ready")
        self.assertEqual(paper["venue"], "arXiv preprint arXiv:2608.00808")
        self.assertEqual(paper["item_type"], "preprint")

    def test_truncated_author_list_is_not_complete_fallback(self) -> None:
        paper = {
            "id": "P001",
            "title": "Workflow Provenance",
            "authors": ["R Souza", "A Gueroudji", "S DeWitt…"],
            "year": "2025",
            "arxiv_id": "2508.02866",
            "item_type": "preprint",
        }
        with tempfile.TemporaryDirectory() as directory:
            result = resolve_review_metadata(
                {"review_id": "R-test"},
                [paper],
                cache_path=Path(directory) / "cache.json",
                allow_network=False,
            )

        self.assertEqual(result["status"], "blocked")
        self.assertFalse(result["records"][0]["required_fields"]["authors"])
        self.assertIn("truncated authors", result["records"][0]["issues"])

    def test_semantic_scholar_fills_truncated_arxiv_attribution(self) -> None:
        paper = {
            "id": "P001",
            "title": "Workflow Provenance",
            "authors": ["R Souza", "A Gueroudji", "S DeWitt…"],
            "year": "2025",
            "arxiv_id": "2508.02866",
            "item_type": "preprint",
        }

        def unavailable_arxiv(_identifier: str, **_kwargs: object) -> dict:
            raise OSError("arXiv unavailable")

        def semantic_scholar(identifier: str, **_kwargs: object) -> dict:
            self.assertEqual(identifier, "ARXIV:2508.02866")
            return {
                "title": "PROV-AGENT",
                "authors": ["Renan Souza", "Amine Gueroudji", "Sean DeWitt"],
                "year": "2025",
                "venue": "arXiv",
                "arxiv_id": "2508.02866",
                "item_type": "preprint",
                "source": "semantic_scholar",
            }

        with tempfile.TemporaryDirectory() as directory:
            result = resolve_review_metadata(
                {"review_id": "R-test"},
                [paper],
                cache_path=Path(directory) / "cache.json",
                fetchers={
                    "arxiv": unavailable_arxiv,
                    "semantic_scholar": semantic_scholar,
                },
            )

        self.assertEqual(result["status"], "ready")
        self.assertEqual(paper["authors"], [
            "Renan Souza",
            "Amine Gueroudji",
            "Sean DeWitt",
        ])
        self.assertNotIn("…", " ".join(paper["authors"]))

    def test_arxiv_identity_uses_doi_link_for_published_metadata(self) -> None:
        paper = {
            "id": "P007",
            "title": "Workflow provenance",
            "authors": ["R Souza", "V Lourenço…"],
            "year": "2022",
            "venue": "Concurrency and …",
            "arxiv_id": "2010.00330",
            "item_type": "preprint",
        }

        def arxiv(_identifier: str, **_kwargs: object) -> dict:
            return {
                "title": "Workflow provenance",
                "authors": ["Renan Souza", "Vítor Lourenço"],
                "year": "2020",
                "venue": "arXiv preprint arXiv:2010.00330",
                "arxiv_id": "2010.00330",
                "item_type": "preprint",
                "source": "arxiv",
            }

        def semantic_scholar(_identifier: str, **_kwargs: object) -> dict:
            return {
                "title": "Workflow provenance",
                "authors": ["Renan Souza", "Vítor Lourenço"],
                "year": "2020",
                "venue": "Concurrency and Computation",
                "doi": "10.1002/cpe.6544",
                "arxiv_id": "2010.00330",
                "item_type": "journalarticle",
                "source": "semantic_scholar",
            }

        def crossref(identifier: str, **_kwargs: object) -> dict:
            self.assertEqual(identifier, "10.1002/cpe.6544")
            return {
                "title": "Workflow provenance",
                "authors": ["Renan Souza", "Vítor Lourenço", "Marta Mattoso"],
                "year": "2022",
                "venue": "Concurrency and Computation: Practice and Experience",
                "doi": identifier,
                "item_type": "journalArticle",
                "source": "crossref",
            }

        with tempfile.TemporaryDirectory() as directory:
            result = resolve_review_metadata(
                {"review_id": "R-test"},
                [paper],
                cache_path=Path(directory) / "cache.json",
                fetchers={
                    "arxiv": arxiv,
                    "semantic_scholar": semantic_scholar,
                    "doi": crossref,
                },
            )

        self.assertEqual(result["status"], "ready")
        self.assertEqual(paper["year"], "2022")
        self.assertEqual(paper["doi"], "10.1002/cpe.6544")
        self.assertEqual(
            paper["venue"],
            "Concurrency and Computation: Practice and Experience",
        )
        self.assertEqual(paper["authors"][-1], "Marta Mattoso")


if __name__ == "__main__":
    unittest.main()
