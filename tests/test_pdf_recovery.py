from __future__ import annotations

import json
import io
import os
import tempfile
import threading
import unittest
import copy
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import cli
from literature.paper_pdf_recovery import (
    alternate_pdf_candidates,
    arxiv_pdf_candidates,
    captured_pdf_candidates,
    crossref_doi_candidates,
    crossref_record_matches,
    extract_pdf_identity,
    preflight_pdf_access,
    recovery_paper_identity,
    safe_candidate_url,
    semantic_scholar_pdf_candidates,
    unpaywall_pdf_candidates,
    wait_for_semantic_scholar_request_slot,
    verify_downloaded_pdf_identity,
    verify_pdf_identity_observation,
)


class PdfRecoveryTests(unittest.TestCase):
    class FakePdfResponse:
        def __init__(self, data: bytes, content_type: str):
            self.data = data
            self.headers = {"Content-Type": content_type}

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def read(self) -> bytes:
            return self.data

    def test_pdf_filename_removes_windows_illegal_characters(self) -> None:
        filename = cli.safe_pdf_filename(
            {"id": "P001", "title": "Expected Paper"},
            "https://repository.example.edu/files/history%3Awork%3Fflow%2A.pdf",
        )

        self.assertEqual(filename, "history_work_flow.pdf")
        self.assertFalse(any(character in filename for character in '<>:"/\\|?*'))

    def test_pdf_filename_avoids_windows_reserved_device_names(self) -> None:
        filename = cli.safe_pdf_filename(
            {"id": "P001", "title": "Expected Paper"},
            "https://repository.example.edu/CON.pdf",
        )

        self.assertEqual(filename, "paper_CON.pdf")

    def test_recovery_uses_full_pdf_url_slug_for_truncated_pdf_label(self) -> None:
        paper = recovery_paper_identity(
            {
                "title": "[PDF] TACIT FRAGMENTS",
                "pdf_url": (
                    "https://www.researchgate.net/profile/example/publication/123/links/"
                    "Tacit-Fragments-Operationalising-Tacit-Knowledge-as-a-Governed-"
                    "Memory-Layer-for-Agentic-AI.pdf"
                ),
            }
        )

        self.assertEqual(
            paper["title"],
            "Tacit Fragments Operationalising Tacit Knowledge as a Governed Memory Layer for Agentic AI",
        )
        self.assertEqual(paper["recovery_title_source"], "captured_pdf_url")

    def test_candidate_url_rejects_unsupported_and_unlawful_sources(self) -> None:
        self.assertEqual(safe_candidate_url("file:///tmp/paper.pdf"), "")
        self.assertEqual(safe_candidate_url("https://sci-hub.example/paper.pdf"), "")
        self.assertEqual(
            safe_candidate_url("https://repository.example.edu/paper.pdf"),
            "https://repository.example.edu/paper.pdf",
        )

    def test_crossref_recovers_doi_only_with_secondary_identity_signal(self) -> None:
        record = {
            "DOI": "10.1234/history",
            "title": ["Interaction History in Human-AI Workflows"],
            "author": [{"family": "Wang"}],
            "published": {"date-parts": [[2026]]},
        }
        matched, score, reason = crossref_record_matches(
            {
                "title": "Interaction History in Human-AI Workflows",
                "authors": ["Yifang Wang"],
                "year": "2026",
            },
            record,
        )

        self.assertTrue(matched)
        self.assertGreaterEqual(score, 0.93)
        self.assertIn("year/author", reason)

        ambiguous, _, ambiguous_reason = crossref_record_matches(
            {"title": "Interaction History in Human-AI Workflows"},
            record,
        )
        self.assertFalse(ambiguous)
        self.assertIn("lacks matching", ambiguous_reason)

    def test_crossref_bibliographic_lookup_returns_strict_doi_match(self) -> None:
        payload = {
            "message": {
                "items": [
                    {
                        "DOI": "10.1234/history",
                        "title": ["Interaction History in Human-AI Workflows"],
                        "author": [{"family": "Wang"}],
                        "published": {"date-parts": [[2026]]},
                    }
                ]
            }
        }
        response = self.FakePdfResponse(
            json.dumps(payload).encode("utf-8"),
            "application/json",
        )
        with (
            patch("literature.paper_pdf_recovery.urllib.request.urlopen", return_value=response),
            patch("literature.paper_pdf_recovery._CROSSREF_LAST_REQUEST_AT", 0.0),
        ):
            result = crossref_doi_candidates(
                {
                    "title": "Interaction History in Human-AI Workflows",
                    "authors": ["Yifang Wang"],
                    "year": "2026",
                }
            )

        self.assertEqual(result["matched_records"][0]["doi"], "10.1234/history")
        self.assertEqual(result["status"], "ok")

    def test_claude_web_candidates_require_local_identity_match(self) -> None:
        candidates = [
            {
                "url": "https://one.example/paper.pdf",
                "source": "captured attachment",
                "title": "Paper",
                "year": "2025",
                "doi": "10.1234/paper",
                "match_score": 1.0,
            },
            {
                "url": "https://two.example/paper.pdf",
                "source": "captured pdf_url",
                "title": "Paper",
                "year": "2025",
                "doi": "10.1234/paper",
                "match_score": 1.0,
            },
        ]
        with (
            patch(
                "literature.paper_pdf_recovery.captured_pdf_candidates",
                return_value=candidates,
            ),
            patch(
                "literature.paper_pdf_recovery.rank_pdf_candidates_with_claude",
                return_value=(
                    {
                        "ordered_urls": ["https://two.example/paper.pdf"],
                        "search_queries": ["Paper exact title 2025"],
                        "web_candidates": [
                            {
                                "url": "https://repository.example.edu/paper.pdf",
                                "source": "University repository",
                                "title": "Paper",
                                "year": "2025",
                                "doi": "10.1234/paper",
                            },
                            {
                                "url": "https://wrong.example/other.pdf",
                                "source": "Other repository",
                                "title": "A completely different article",
                                "year": "2025",
                                "doi": "10.9999/other",
                            },
                        ],
                    },
                    "Claude (test)",
                ),
            ),
            patch(
                "literature.paper_pdf_recovery.semantic_scholar_pdf_candidates",
                return_value={"candidates": [], "status": "test", "lookup": "doi"},
            ),
            patch(
                "literature.paper_pdf_recovery.arxiv_pdf_candidates",
                return_value={"candidates": [], "status": "test", "lookup": "title"},
            ),
            patch(
                "literature.paper_pdf_recovery.crossref_doi_candidates",
                return_value={"matched_records": [], "status": "test"},
            ),
        ):
            result = alternate_pdf_candidates(
                {
                    "id": "P001",
                    "title": "Paper",
                    "year": "2025",
                    "doi": "10.1234/paper",
                },
                failed_url="https://failed.example/paper.pdf",
            )

        self.assertEqual(
            result["urls"],
            [
                "https://two.example/paper.pdf",
                "https://one.example/paper.pdf",
                "https://repository.example.edu/paper.pdf",
            ],
        )
        self.assertNotIn("https://wrong.example/other.pdf", result["urls"])

    def test_trusted_pdf_resolvers_start_concurrently(self) -> None:
        barrier = threading.Barrier(4)

        def resolved(name):
            barrier.wait(timeout=1)
            return {"candidates": [], "status": "ok", "lookup": name}

        with (
            patch(
                "literature.paper_pdf_recovery.arxiv_pdf_candidates",
                side_effect=lambda _paper: resolved("arxiv"),
            ),
            patch(
                "literature.paper_pdf_recovery.semantic_scholar_pdf_candidates",
                side_effect=lambda _paper: resolved("semantic_scholar"),
            ),
            patch(
                "literature.paper_pdf_recovery.unpaywall_pdf_candidates",
                side_effect=lambda _paper: resolved("unpaywall"),
            ),
            patch(
                "literature.paper_pdf_recovery.crossref_doi_candidates",
                side_effect=lambda _paper: resolved("crossref"),
            ),
            patch("literature.paper_pdf_recovery.rank_pdf_candidates_with_claude") as claude,
        ):
            result = alternate_pdf_candidates(
                {"title": "Concurrent Resolver Paper"},
                include_llm=False,
            )

        self.assertEqual(result["urls"], [])
        claude.assert_not_called()

    def test_strict_semantic_match_supplies_doi_to_unpaywall(self) -> None:
        with (
            patch(
                "literature.paper_pdf_recovery.captured_pdf_candidates",
                return_value=[],
            ),
            patch(
                "literature.paper_pdf_recovery.arxiv_pdf_candidates",
                return_value={"candidates": [], "status": "ok", "lookup": "title"},
            ),
            patch(
                "literature.paper_pdf_recovery.semantic_scholar_pdf_candidates",
                return_value={
                    "candidates": [],
                    "status": "title: ok",
                    "lookup": "title",
                    "matched_records": [
                        {"doi": "10.1234/matched", "match_score": 0.98}
                    ],
                },
            ),
            patch(
                "literature.paper_pdf_recovery.crossref_doi_candidates",
                return_value={"matched_records": [], "status": "ok"},
            ),
            patch(
                "literature.paper_pdf_recovery.unpaywall_pdf_candidates",
                side_effect=[
                    {"candidates": [], "status": "missing DOI", "lookup": "none"},
                    {
                        "candidates": [
                            {
                                "url": "https://repository.example.edu/matched.pdf",
                                "source": "Unpaywall repository",
                                "title": "Matched Paper",
                                "year": "2025",
                                "doi": "10.1234/matched",
                                "match_score": 1.0,
                            }
                        ],
                        "status": "ok",
                        "lookup": "doi",
                    },
                ],
            ) as unpaywall,
        ):
            result = alternate_pdf_candidates(
                {"title": "Matched Paper", "year": "2025"},
                include_llm=False,
            )

        self.assertEqual(
            result["urls"],
            ["https://repository.example.edu/matched.pdf"],
        )
        self.assertEqual(unpaywall.call_count, 2)
        self.assertEqual(
            unpaywall.call_args_list[-1].args[0]["doi"],
            "10.1234/matched",
        )
        self.assertEqual(
            result["unpaywall"]["doi_source"],
            "strict_metadata_identity_match",
        )

    def test_strict_crossref_match_supplies_doi_to_unpaywall(self) -> None:
        with (
            patch("literature.paper_pdf_recovery.captured_pdf_candidates", return_value=[]),
            patch(
                "literature.paper_pdf_recovery.arxiv_pdf_candidates",
                return_value={"candidates": [], "status": "ok", "lookup": "title"},
            ),
            patch(
                "literature.paper_pdf_recovery.semantic_scholar_pdf_candidates",
                return_value={
                    "candidates": [],
                    "matched_records": [],
                    "status": "title: ok",
                    "lookup": "title",
                },
            ),
            patch(
                "literature.paper_pdf_recovery.crossref_doi_candidates",
                return_value={
                    "matched_records": [
                        {"doi": "10.1234/crossref", "match_score": 0.99}
                    ],
                    "status": "ok",
                },
            ),
            patch(
                "literature.paper_pdf_recovery.unpaywall_pdf_candidates",
                side_effect=[
                    {"candidates": [], "status": "missing DOI", "lookup": "none"},
                    {
                        "candidates": [
                            {
                                "url": "https://repository.example.edu/crossref.pdf",
                                "source": "Unpaywall repository",
                                "title": "Matched Paper",
                                "year": "2025",
                                "doi": "10.1234/crossref",
                                "match_score": 1.0,
                            }
                        ],
                        "status": "ok",
                        "lookup": "doi",
                    },
                ],
            ) as unpaywall,
        ):
            result = alternate_pdf_candidates(
                {"title": "Matched Paper", "year": "2025"},
                include_llm=False,
            )

        self.assertEqual(
            result["urls"],
            ["https://repository.example.edu/crossref.pdf"],
        )
        self.assertEqual(
            unpaywall.call_args_list[-1].args[0]["doi"],
            "10.1234/crossref",
        )

    def test_arxiv_identifier_resolves_without_api_search(self) -> None:
        with patch("literature.paper_pdf_recovery.arxiv_request_atom") as request:
            result = arxiv_pdf_candidates(
                {
                    "title": "Interaction History",
                    "arxiv_id": "2608.01234",
                    "year": "2026",
                }
            )

        request.assert_not_called()
        self.assertEqual(result["lookup"], "arxiv_id")
        self.assertEqual(
            result["candidates"][0]["url"],
            "https://arxiv.org/pdf/2608.01234.pdf",
        )

    def test_acm_doi_is_not_misread_as_arxiv_identifier(self) -> None:
        with patch(
            "literature.paper_pdf_recovery.arxiv_request_atom",
            return_value=(b"", "no matching arXiv record"),
        ) as request_atom:
            result = arxiv_pdf_candidates(
                {
                    "title": "Towards Co-Constructed Explanations",
                    "url": "https://dl.acm.org/doi/pdf/10.1145/3765766.3765768",
                }
            )

        self.assertEqual(result["lookup"], "title")
        self.assertEqual(result["candidates"], [])
        request_atom.assert_called_once()

    def test_openreview_id_produces_official_attachment_candidate(self) -> None:
        candidates = captured_pdf_candidates(
            {
                "title": "Collective attention in human-AI teams",
                "year": "2024",
                "url": "https://openreview.net/pdf?id=Cud70RDrq1",
            }
        )

        self.assertIn(
            "https://openreview.net/attachment?id=Cud70RDrq1&name=pdf",
            [candidate["url"] for candidate in candidates],
        )

    def test_structured_arxiv_id_is_used_for_pdf_identity_verification(self) -> None:
        result = verify_pdf_identity_observation(
            {
                "title": "A shortened discovery title",
                "authors": ["Alex Smith"],
                "year": "2024",
                "arxiv_id": "2407.17489",
            },
            {
                "ok": True,
                "metadata_title": "A substantially longer authoritative paper title",
                "metadata_author": "Alex Smith",
                "metadata_dois": ["10.48550/arxiv.2407.17489"],
                "first_page_dois": [],
                "metadata_arxiv": "2407.17489",
                "first_page_arxiv": "2407.17489",
                "first_page_text": "A substantially longer authoritative paper title",
                "leading_text": "Alex Smith 2024",
            },
        )

        self.assertTrue(result["verified"])
        self.assertIn("exact arXiv ID match", result["signals"])

    def test_downloader_resolves_pdf_declared_by_landing_page(self) -> None:
        landing = self.FakePdfResponse(
            b'<meta name="citation_pdf_url" content="/files/paper.pdf">',
            "text/html",
        )
        pdf = self.FakePdfResponse(b"%PDF-1.7\n" + b"0" * 128, "application/pdf")
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "paper.pdf"
            with patch("cli.urllib.request.urlopen", side_effect=[landing, pdf]):
                ok, detail = cli.download_pdf(
                    "https://repository.example.edu/item/123",
                    output,
                )

            self.assertTrue(ok)
            self.assertTrue(output.read_bytes().startswith(b"%PDF-"))
            self.assertIn("resolved landing page", detail)

    def test_arxiv_title_lookup_accepts_strict_metadata_match(self) -> None:
        atom = b"""<?xml version="1.0" encoding="UTF-8"?>
        <feed xmlns="http://www.w3.org/2005/Atom"
              xmlns:arxiv="http://arxiv.org/schemas/atom">
          <entry>
            <id>http://arxiv.org/abs/2608.01234v1</id>
            <published>2025-12-10T00:00:00Z</published>
            <title>Interaction History in Human-AI Workflows</title>
            <author><name>Yifang Wang</name></author>
            <author><name>Tony Guo</name></author>
            <arxiv:doi>10.1234/history.2026</arxiv:doi>
            <link title="pdf" href="http://arxiv.org/pdf/2608.01234v1" type="application/pdf"/>
          </entry>
        </feed>"""
        seen_urls = []

        def fake_request(url):
            seen_urls.append(url)
            return atom, "ok"

        with patch(
            "literature.paper_pdf_recovery.arxiv_request_atom",
            side_effect=fake_request,
        ):
            result = arxiv_pdf_candidates(
                {
                    "title": "Interaction History in Human AI Workflows",
                    "authors": ["Yifang Wang"],
                    "year": "2026",
                    "doi": "10.1234/history.2026",
                }
            )

        self.assertEqual(result["lookup"], "title")
        self.assertEqual(len(result["candidates"]), 1)
        self.assertEqual(
            result["candidates"][0]["url"],
            "https://arxiv.org/pdf/2608.01234v1",
        )
        self.assertIn("search_query=ti%3A%22Interaction+History", seen_urls[0])

    def test_semantic_scholar_doi_lookup_returns_only_open_access_match(self) -> None:
        seen_urls = []

        def fake_request(url):
            seen_urls.append(url)
            return (
                {
                    "paperId": "S2-123",
                    "title": "Interaction History in Human AI Workflows",
                    "year": 2026,
                    "authors": [{"name": "Yifang Wang"}],
                    "externalIds": {"DOI": "10.1234/history.2026"},
                    "openAccessPdf": {
                        "url": "https://pdfs.semanticscholar.org/ab/paper.pdf"
                    },
                },
                "ok",
            )

        with patch(
            "literature.paper_pdf_recovery.semantic_scholar_request_json",
            side_effect=fake_request,
        ):
            result = semantic_scholar_pdf_candidates(
                {
                    "title": "Interaction History in Human-AI Workflows",
                    "year": "2026",
                    "authors": ["Yifang Wang"],
                    "doi": "10.1234/history.2026",
                }
            )

        self.assertEqual(result["lookup"], "doi")
        self.assertEqual(len(result["candidates"]), 1)
        self.assertEqual(
            result["candidates"][0]["url"],
            "https://pdfs.semanticscholar.org/ab/paper.pdf",
        )
        self.assertIn("DOI:10.1234%2Fhistory.2026", seen_urls[0])

    def test_semantic_scholar_doi_without_pdf_falls_back_to_title(self) -> None:
        doi_record = {
            "paperId": "S2-doi",
            "title": "Interaction History in Human AI Workflows",
            "year": 2026,
            "authors": [{"name": "Yifang Wang"}],
            "externalIds": {"DOI": "10.1234/history.2026"},
            "openAccessPdf": None,
        }
        title_record = {
            "data": [
                {
                    "paperId": "S2-title",
                    "title": "Interaction History in Human AI Workflows",
                    "year": 2026,
                    "authors": [{"name": "Yifang Wang"}],
                    "externalIds": {"DOI": "10.1234/history.2026"},
                    "openAccessPdf": {
                        "url": "https://repository.example.edu/history.pdf"
                    },
                }
            ]
        }
        with patch(
            "literature.paper_pdf_recovery.semantic_scholar_request_json",
            side_effect=[(doi_record, "ok"), (title_record, "ok")],
        ) as request:
            result = semantic_scholar_pdf_candidates(
                {
                    "title": "Interaction History in Human-AI Workflows",
                    "year": "2026",
                    "authors": ["Yifang Wang"],
                    "doi": "10.1234/history.2026",
                }
            )

        self.assertEqual(request.call_count, 2)
        self.assertEqual(result["lookup"], "doi_then_title")
        self.assertEqual(
            result["candidates"][0]["url"],
            "https://repository.example.edu/history.pdf",
        )

    def test_unpaywall_returns_doi_matched_repository_locations(self) -> None:
        payload = {
            "doi": "10.1234/history.2026",
            "title": "Interaction History in Human-AI Workflows",
            "is_oa": True,
            "oa_status": "green",
            "best_oa_location": {
                "host_type": "repository",
                "version": "acceptedVersion",
                "url_for_pdf": "https://repository.example.edu/history.pdf",
                "landing_page_url": "https://repository.example.edu/item/123",
            },
            "oa_locations": [],
        }
        response = self.FakePdfResponse(
            json.dumps(payload).encode("utf-8"),
            "application/json",
        )
        with (
            patch.dict(os.environ, {"UNPAYWALL_EMAIL": "researcher@example.edu"}),
            patch(
                "literature.paper_pdf_recovery.urllib.request.urlopen",
                return_value=response,
            ) as urlopen,
        ):
            result = unpaywall_pdf_candidates(
                {
                    "title": "Interaction History in Human-AI Workflows",
                    "doi": "10.1234/history.2026",
                    "year": "2026",
                }
            )

        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["is_oa"])
        self.assertEqual(len(result["candidates"]), 2)
        self.assertIn(
            "https://repository.example.edu/history.pdf",
            [candidate["url"] for candidate in result["candidates"]],
        )
        self.assertIn("email=researcher%40example.edu", urlopen.call_args.args[0].full_url)

    def test_unpaywall_rejects_conflicting_response_doi(self) -> None:
        response = self.FakePdfResponse(
            json.dumps(
                {
                    "doi": "10.9999/wrong",
                    "is_oa": True,
                    "best_oa_location": {
                        "url_for_pdf": "https://wrong.example/paper.pdf"
                    },
                }
            ).encode("utf-8"),
            "application/json",
        )
        with (
            patch.dict(os.environ, {"UNPAYWALL_EMAIL": "researcher@example.edu"}),
            patch(
                "literature.paper_pdf_recovery.urllib.request.urlopen",
                return_value=response,
            ),
        ):
            result = unpaywall_pdf_candidates(
                {"title": "Expected Paper", "doi": "10.1234/expected"}
            )

        self.assertEqual(result["candidates"], [])
        self.assertIn("conflicting DOI", result["status"])

    def test_pdf_access_preflight_requires_joint_negative_evidence(self) -> None:
        with (
            patch(
                "literature.paper_pdf_recovery.semantic_scholar_pdf_candidates",
                return_value={
                    "candidates": [],
                    "status": "doi: ok; title: ok",
                    "lookup": "doi_then_title",
                },
            ),
            patch(
                "literature.paper_pdf_recovery.unpaywall_pdf_candidates",
                return_value={
                    "candidates": [],
                    "status": "ok",
                    "is_oa": False,
                    "lookup": "doi",
                },
            ),
        ):
            result = preflight_pdf_access(
                {"title": "Closed Paper", "doi": "10.1234/closed"}
            )

        self.assertEqual(result["status"], "confirmed_unavailable")
        self.assertEqual(result["sources"], ["unpaywall", "semantic_scholar"])

    def test_pdf_access_preflight_keeps_unknown_and_resolvable_results(self) -> None:
        with (
            patch(
                "literature.paper_pdf_recovery.semantic_scholar_pdf_candidates",
                return_value={
                    "candidates": [],
                    "matched_records": [],
                    "status": "title: ok",
                },
            ) as semantic,
            patch(
                "literature.paper_pdf_recovery.crossref_doi_candidates",
                return_value={"matched_records": [], "status": "ok"},
            ),
            patch("literature.paper_pdf_recovery.unpaywall_pdf_candidates") as unpaywall,
        ):
            unknown = preflight_pdf_access({"title": "Paper Without DOI"})
        self.assertEqual(unknown["status"], "unknown")
        semantic.assert_called_once()
        unpaywall.assert_not_called()

        with (
            patch(
                "literature.paper_pdf_recovery.semantic_scholar_pdf_candidates",
                return_value={
                    "candidates": [
                        {"url": "https://repository.example.edu/paper.pdf"}
                    ],
                    "status": "doi: ok",
                },
            ),
            patch(
                "literature.paper_pdf_recovery.crossref_doi_candidates",
                return_value={"matched_records": [], "status": "ok"},
            ),
            patch(
                "literature.paper_pdf_recovery.unpaywall_pdf_candidates",
                return_value={
                    "candidates": [],
                    "status": "ok",
                    "is_oa": False,
                },
            ),
        ):
            resolvable = preflight_pdf_access(
                {"title": "Open Paper", "doi": "10.1234/open"}
            )
        self.assertEqual(resolvable["status"], "resolvable")
        self.assertEqual(resolvable["sources"], ["semantic_scholar"])

    def test_pdf_access_preflight_recovers_doi_before_confirming_no_pdf(self) -> None:
        with (
            patch(
                "literature.paper_pdf_recovery.semantic_scholar_pdf_candidates",
                return_value={
                    "candidates": [],
                    "matched_records": [
                        {
                            "title": "Closed Paper",
                            "year": 2026,
                            "doi": "10.1234/closed",
                            "has_open_access_pdf": False,
                        }
                    ],
                    "status": "title: ok",
                    "lookup": "title",
                },
            ),
            patch(
                "literature.paper_pdf_recovery.crossref_doi_candidates",
                return_value={"matched_records": [], "status": "ok"},
            ),
            patch(
                "literature.paper_pdf_recovery.unpaywall_pdf_candidates",
                return_value={
                    "candidates": [],
                    "status": "ok",
                    "is_oa": False,
                    "lookup": "doi",
                },
            ) as unpaywall,
        ):
            result = preflight_pdf_access(
                {
                    "title": "Closed Paper",
                    "year": "2026",
                    "authors": ["Yifang Wang"],
                }
            )

        self.assertEqual(result["status"], "confirmed_unavailable")
        self.assertEqual(result["resolved_doi"], "10.1234/closed")
        self.assertEqual(result["sources"], ["semantic_scholar", "unpaywall"])
        self.assertEqual(unpaywall.call_args.args[0]["doi"], "10.1234/closed")

    def test_semantic_scholar_matched_arxiv_id_is_a_resolvable_pdf(self) -> None:
        payload = {
            "data": [
                {
                    "paperId": "S2-arxiv",
                    "title": "Interaction History in Human AI Workflows",
                    "year": 2026,
                    "authors": [{"name": "Yifang Wang"}],
                    "externalIds": {"ArXiv": "2608.01234"},
                    "openAccessPdf": None,
                }
            ]
        }
        with patch(
            "literature.paper_pdf_recovery.semantic_scholar_request_json",
            return_value=(payload, "ok"),
        ):
            result = semantic_scholar_pdf_candidates(
                {
                    "title": "Interaction History in Human-AI Workflows",
                    "year": "2026",
                    "authors": ["Yifang Wang"],
                }
            )

        self.assertEqual(
            result["candidates"][0]["url"],
            "https://arxiv.org/pdf/2608.01234.pdf",
        )
        self.assertEqual(result["matched_records"][0]["arxiv_id"], "2608.01234")

    def test_semantic_scholar_requests_share_one_second_rate_limit(self) -> None:
        with (
            patch(
                "literature.semantic_scholar_client._LAST_REQUEST_AT",
                100.0,
            ),
            patch(
                "literature.semantic_scholar_client.time.monotonic",
                side_effect=[100.25, 101.05],
            ),
            patch("literature.semantic_scholar_client.time.sleep") as sleep,
        ):
            wait_for_semantic_scholar_request_slot()

        sleep.assert_called_once_with(0.95)

    def test_semantic_scholar_title_lookup_rejects_wrong_year(self) -> None:
        payload = {
            "data": [
                {
                    "paperId": "S2-wrong",
                    "title": "Interaction History in Human AI Workflows",
                    "year": 2021,
                    "authors": [{"name": "Yifang Wang"}],
                    "externalIds": {},
                    "openAccessPdf": {
                        "url": "https://pdfs.semanticscholar.org/wrong.pdf"
                    },
                }
            ]
        }
        with patch(
            "literature.paper_pdf_recovery.semantic_scholar_request_json",
            return_value=(payload, "ok"),
        ):
            result = semantic_scholar_pdf_candidates(
                {
                    "title": "Interaction History in Human-AI Workflows",
                    "year": "2026",
                    "authors": ["Yifang Wang"],
                }
            )

        self.assertEqual(result["candidates"], [])
        self.assertEqual(result["rejected"][0]["reason"], "publication year mismatch")

    def test_semantic_scholar_pdf_enters_alternate_download_candidates(self) -> None:
        semantic_url = "https://pdfs.semanticscholar.org/ab/matched.pdf"
        with (
            patch(
                "literature.paper_pdf_recovery.captured_pdf_candidates",
                return_value=[
                    {
                        "url": "https://failed.example/paper.pdf",
                        "source": "captured pdf_url",
                        "title": "Paper",
                        "year": "2026",
                        "doi": "10.1234/paper",
                        "match_score": 1.0,
                    }
                ],
            ),
            patch(
                "literature.paper_pdf_recovery.semantic_scholar_pdf_candidates",
                return_value={
                    "status": "ok",
                    "lookup": "doi",
                    "candidates": [
                        {
                            "url": semantic_url,
                            "source": "Semantic Scholar openAccessPdf",
                            "title": "Paper",
                            "year": "2026",
                            "doi": "10.1234/paper",
                            "match_score": 1.0,
                        }
                    ],
                },
            ),
            patch(
                "literature.paper_pdf_recovery.rank_pdf_candidates_with_claude",
                return_value=(None, "Claude unavailable (test)"),
            ),
            patch(
                "literature.paper_pdf_recovery.arxiv_pdf_candidates",
                return_value={"candidates": [], "status": "test", "lookup": "title"},
            ),
            patch(
                "literature.paper_pdf_recovery.crossref_doi_candidates",
                return_value={"matched_records": [], "status": "test"},
            ),
        ):
            result = alternate_pdf_candidates(
                {
                    "title": "Paper",
                    "year": "2026",
                    "doi": "10.1234/paper",
                },
                failed_url="https://failed.example/paper.pdf",
            )

        self.assertEqual(result["urls"], [semantic_url])
        self.assertEqual(
            result["sources"][semantic_url],
            "Semantic Scholar openAccessPdf",
        )

    def test_recovery_downloads_next_verified_candidate(self) -> None:
        recovery = {
            "urls": ["https://bad.example/paper.pdf", "https://good.example/paper.pdf"],
            "llm_source": "Claude (test)",
        }
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "paper.pdf"

            def fake_download(url, destination):
                if "bad.example" in url:
                    return False, "HTTP 404"
                destination.write_bytes(b"%PDF-1.7\n" + b"0" * 128)
                return True, "saved 137 bytes"

            with (
                patch("cli.alternate_pdf_candidates", return_value=recovery),
                patch("cli.download_pdf", side_effect=fake_download),
                patch(
                    "cli.verify_downloaded_pdf_identity",
                    return_value={
                        "verified": True,
                        "status": "verified",
                        "reason": "test identity match",
                    },
                ),
            ):
                ok, detail, url, result = cli.recover_failed_pdf_download(
                    {"id": "P001", "title": "Paper"},
                    output,
                    failed_url="https://original.example/paper.pdf",
                    failure_detail="HTTP 403",
                )

        self.assertTrue(ok)
        self.assertEqual(url, "https://good.example/paper.pdf")
        self.assertEqual(len(result["attempts"]), 2)
        self.assertIn("saved", detail)

    def test_pdf_identity_accepts_exact_doi_and_title_from_actual_pdf(self) -> None:
        result = verify_pdf_identity_observation(
            {
                "title": "Interaction History in Human AI Workflows",
                "doi": "10.1234/example.2026",
                "authors": ["Yifang Wang", "Tony Guo"],
                "year": "2026",
            },
            {
                "ok": True,
                "metadata_title": "Interaction History in Human-AI Workflows",
                "metadata_author": "Yifang Wang; Tony Guo",
                "metadata_dois": ["10.1234/example.2026"],
                "first_page_dois": [],
                "metadata_arxiv": "",
                "first_page_arxiv": "",
                "first_page_text": "Interaction History in Human-AI Workflows\nYifang Wang and Tony Guo\n2026",
                "leading_text": "Interaction History in Human-AI Workflows\nYifang Wang and Tony Guo\n2026",
            },
        )

        self.assertTrue(result["verified"])
        self.assertEqual(result["status"], "verified")

    def test_actual_pdf_metadata_is_parsed_before_identity_verification(self) -> None:
        try:
            from pypdf import PdfWriter
        except ImportError:
            self.skipTest("pypdf is installed through requirements.txt")
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "paper.pdf"
            writer = PdfWriter()
            writer.add_blank_page(width=612, height=792)
            writer.add_metadata(
                {
                    "/Title": "Interaction History in Human-AI Workflows",
                    "/Author": "Yifang Wang and Tony Guo",
                    "/Subject": "doi:10.1234/example.2026",
                }
            )
            with output.open("wb") as handle:
                writer.write(handle)

            observation = extract_pdf_identity(output)
            result = verify_downloaded_pdf_identity(
                {
                    "title": "Interaction History in Human AI Workflows",
                    "doi": "10.1234/example.2026",
                    "authors": ["Yifang Wang", "Tony Guo"],
                    "year": "2026",
                },
                output,
            )

        self.assertTrue(observation["ok"])
        self.assertEqual(observation["metadata_title"], "Interaction History in Human-AI Workflows")
        self.assertEqual(observation["metadata_dois"], ["10.1234/example.2026"])
        self.assertTrue(result["verified"])

    def test_pdf_identity_rejects_conflicting_metadata_doi(self) -> None:
        result = verify_pdf_identity_observation(
            {
                "title": "Interaction History in Human AI Workflows",
                "doi": "10.1234/expected",
                "year": "2026",
            },
            {
                "ok": True,
                "metadata_title": "A Completely Different Paper",
                "metadata_author": "Other Author",
                "metadata_dois": ["10.9999/wrong"],
                "first_page_dois": [],
                "metadata_arxiv": "",
                "first_page_arxiv": "",
                "first_page_text": "A Completely Different Paper\nOther Author\n2026",
                "leading_text": "A Completely Different Paper\nOther Author\n2026",
            },
        )

        self.assertFalse(result["verified"])
        self.assertEqual(result["status"], "mismatch")

    def test_pdf_identity_accepts_title_plus_independent_author_year(self) -> None:
        result = verify_pdf_identity_observation(
            {
                "title": "Interaction History in Human AI Workflows",
                "authors": ["Yifang Wang"],
                "year": "2026",
            },
            {
                "ok": True,
                "metadata_title": "",
                "metadata_author": "",
                "metadata_dois": [],
                "first_page_dois": [],
                "metadata_arxiv": "",
                "first_page_arxiv": "",
                "first_page_text": "Interaction History in Human-AI Workflows\nYifang Wang\n2026",
                "leading_text": "Interaction History in Human-AI Workflows\nYifang Wang\n2026",
            },
        )

        self.assertTrue(result["verified"])
        self.assertIn("author/year", result["reason"])

    def test_pdf_identity_rejects_title_only_as_insufficient(self) -> None:
        result = verify_pdf_identity_observation(
            {"title": "Interaction History in Human AI Workflows"},
            {
                "ok": True,
                "metadata_title": "Interaction History in Human-AI Workflows",
                "metadata_author": "",
                "metadata_dois": [],
                "first_page_dois": [],
                "metadata_arxiv": "",
                "first_page_arxiv": "",
                "first_page_text": "Interaction History in Human-AI Workflows",
                "leading_text": "Interaction History in Human-AI Workflows",
            },
        )

        self.assertFalse(result["verified"])
        self.assertEqual(result["status"], "insufficient")

    def test_pdf_identity_does_not_use_year_to_override_missing_expected_author(self) -> None:
        result = verify_pdf_identity_observation(
            {
                "title": "Interaction History in Human AI Workflows",
                "authors": ["Yifang Wang"],
                "year": "2026",
            },
            {
                "ok": True,
                "metadata_title": "Interaction History in Human-AI Workflows",
                "metadata_author": "Unrelated Researcher",
                "metadata_dois": [],
                "first_page_dois": [],
                "metadata_arxiv": "",
                "first_page_arxiv": "",
                "first_page_text": "Interaction History in Human-AI Workflows\nUnrelated Researcher\n2026",
                "leading_text": "Interaction History in Human-AI Workflows\nUnrelated Researcher\n2026",
            },
        )

        self.assertFalse(result["verified"])
        self.assertEqual(result["status"], "insufficient")
        self.assertIn("author match", result["reason"])

    def test_recovery_deletes_identity_mismatch_and_tries_next_candidate(self) -> None:
        recovery = {
            "urls": ["https://wrong.example/paper.pdf", "https://right.example/paper.pdf"],
            "llm_source": "Claude (test)",
        }
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "paper.pdf"

            def fake_download(_url, destination):
                destination.write_bytes(b"%PDF-1.7\n" + b"0" * 128)
                return True, "saved 137 bytes"

            with (
                patch("cli.alternate_pdf_candidates", return_value=recovery),
                patch("cli.download_pdf", side_effect=fake_download),
                patch(
                    "cli.verify_downloaded_pdf_identity",
                    side_effect=[
                        {
                            "verified": False,
                            "status": "mismatch",
                            "reason": "conflicting DOI",
                        },
                        {
                            "verified": True,
                            "status": "verified",
                            "reason": "exact DOI and title match",
                        },
                    ],
                ),
            ):
                ok, _detail, url, result = cli.recover_failed_pdf_download(
                    {"id": "P001", "title": "Paper"},
                    output,
                    failed_url="https://original.example/paper.pdf",
                    failure_detail="HTTP 403",
                )

            self.assertTrue(ok)
            self.assertEqual(url, "https://right.example/paper.pdf")
            self.assertEqual(result["attempts"][0]["ok"], False)
            self.assertEqual(
                result["attempts"][0]["identity_verification"]["status"],
                "mismatch",
            )
            self.assertTrue(output.exists())

    def test_recovery_defers_claude_when_trusted_candidate_verifies(self) -> None:
        trusted_url = "https://repository.example/trusted.pdf"
        trusted = {
            "urls": [trusted_url],
            "sources": {trusted_url: "Unpaywall repository"},
            "candidates": [],
            "arxiv": {},
            "semantic_scholar": {},
            "unpaywall": {},
        }
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "paper.pdf"

            def fake_download(_url, destination):
                destination.write_bytes(b"%PDF-1.7\n" + b"0" * 128)
                return True, "saved"

            with (
                patch("cli.alternate_pdf_candidates", return_value=trusted) as alternate,
                patch("cli.download_pdf", side_effect=fake_download),
                patch(
                    "cli.verify_downloaded_pdf_identity",
                    return_value={"verified": True, "status": "verified"},
                ),
            ):
                ok, _detail, _url, _result = cli.recover_failed_pdf_download(
                    {"id": "P001", "title": "Paper"},
                    output,
                    failed_url="https://publisher.example/paper.pdf",
                    failure_detail="HTTP 403",
                )

        self.assertTrue(ok)
        alternate.assert_called_once()
        self.assertFalse(alternate.call_args.kwargs["include_llm"])

    def test_recovery_fails_closed_and_removes_last_mismatched_download(self) -> None:
        recovery = {
            "urls": ["https://wrong.example/paper.pdf"],
            "llm_source": "Claude (test)",
        }
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "paper.pdf"

            def fake_download(_url, destination):
                destination.write_bytes(b"%PDF-1.7\n" + b"0" * 128)
                return True, "saved 137 bytes"

            with (
                patch("cli.alternate_pdf_candidates", return_value=recovery),
                patch("cli.download_pdf", side_effect=fake_download),
                patch(
                    "cli.verify_downloaded_pdf_identity",
                    return_value={
                        "verified": False,
                        "status": "mismatch",
                        "reason": "conflicting DOI",
                    },
                ),
            ):
                ok, _detail, url, result = cli.recover_failed_pdf_download(
                    {"id": "P001", "title": "Paper"},
                    output,
                    failed_url="https://original.example/paper.pdf",
                    failure_detail="HTTP 403",
                )

            self.assertFalse(ok)
            self.assertEqual(url, "")
            self.assertFalse(output.exists())
            self.assertEqual(list(Path(temporary).glob("*.tmp")), [])
            self.assertNotIn("verified_identity", result)

    def test_recovery_cleans_candidate_when_identity_verifier_raises(self) -> None:
        recovery = {
            "urls": ["https://wrong.example/paper.pdf"],
            "llm_source": "Claude (test)",
        }
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "paper.pdf"

            def fake_download(_url, destination):
                destination.write_bytes(b"%PDF-1.7\n" + b"0" * 128)
                return True, "saved 137 bytes"

            with (
                patch("cli.alternate_pdf_candidates", return_value=recovery),
                patch("cli.download_pdf", side_effect=fake_download),
                patch(
                    "cli.verify_downloaded_pdf_identity",
                    side_effect=RuntimeError("parser crashed"),
                ),
            ):
                ok, _detail, _url, result = cli.recover_failed_pdf_download(
                    {"id": "P001", "title": "Paper"},
                    output,
                    failed_url="https://original.example/paper.pdf",
                    failure_detail="HTTP 403",
                )

            self.assertFalse(ok)
            self.assertFalse(output.exists())
            self.assertEqual(list(Path(temporary).glob("*.tmp")), [])
            identity = result["attempts"][0]["identity_verification"]
            self.assertEqual(identity["status"], "insufficient")
            self.assertIn("parser crashed", identity["reason"])

    def test_cached_recovered_pdf_must_be_reverified_before_import(self) -> None:
        paper = {
            "id": "P001",
            "title": "Paper",
            "tags": ["pdf-recovered"],
            "pdf_identity_verification": {"verified": True},
        }
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "paper.pdf"
            output.write_bytes(b"%PDF-1.7\n" + b"0" * 128)
            with patch(
                "cli.verify_downloaded_pdf_identity",
                return_value={
                    "verified": False,
                    "status": "mismatch",
                    "reason": "conflicting DOI",
                },
            ):
                verified, identity = cli.recovered_pdf_is_verified_for_import(
                    paper,
                    output,
                )

        self.assertFalse(verified)
        self.assertEqual(identity["status"], "mismatch")

    def test_browser_captured_pdf_must_be_reverified_before_import(self) -> None:
        paper = {
            "id": "P001",
            "title": "Paper",
            "tags": ["browser-pdf-captured"],
        }
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "paper.pdf"
            output.write_bytes(b"%PDF-1.7\n" + b"0" * 128)
            with patch(
                "cli.verify_downloaded_pdf_identity",
                return_value={
                    "verified": False,
                    "status": "mismatch",
                    "reason": "title mismatch",
                },
            ):
                verified, identity = cli.recovered_pdf_is_verified_for_import(
                    paper,
                    output,
                )

        self.assertFalse(verified)
        self.assertEqual(identity["status"], "mismatch")

    def test_mismatched_browser_capture_is_deleted_before_zotero_fallback(self) -> None:
        state = copy.deepcopy(cli.DEFAULT_STATE)
        with tempfile.TemporaryDirectory() as temporary:
            captured = Path(temporary) / "captured.pdf"
            captured.write_bytes(b"%PDF-1.7\n" + b"0" * 128)
            paper = {
                "id": "P001",
                "title": "Expected Paper",
                "url": "https://example.org/paper.pdf",
                "pdf_url": "https://example.org/paper.pdf",
                "view_type": "pdf",
                "local_pdf_path": str(captured),
                "tags": ["browser-pdf-captured", "pdf-viewed"],
                "notes": [],
            }
            review = {"papers": [paper]}
            with (
                patch("cli.load_literature_review_or_warn", return_value=review),
                patch("cli.papers_from_refs_or_prompt", return_value=[paper]),
                patch("cli.ZOTERO_IMPORT_INBOX", Path(temporary) / "inbox"),
                patch(
                    "cli.verify_downloaded_pdf_identity",
                    return_value={
                        "verified": False,
                        "status": "mismatch",
                        "reason": "title mismatch",
                    },
                ),
                patch("cli.download_pdf", return_value=(False, "HTTP 403")),
                patch(
                    "cli.recover_failed_pdf_download",
                    return_value=(
                        False,
                        "no verified alternate PDF could be downloaded",
                        "",
                        {"llm_source": "Claude (test)"},
                    ),
                ),
                patch("cli.write_review_state"),
            ):
                cli.command_literature_send_to_zotero(state, ["P001"])

            self.assertFalse(captured.exists())
            self.assertNotIn("local_pdf_path", paper)
            rejected = [
                note for note in paper["notes"]
                if note.get("kind") == "zotero-import-cached-pdf-rejected"
            ]
            self.assertEqual(len(rejected), 1)

    def test_downloader_rejects_html_saved_at_pdf_url(self) -> None:
        response = self.FakePdfResponse(b"<html>404 Not Found</html>", "text/html")
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "paper.pdf"
            with patch("urllib.request.urlopen", return_value=response):
                ok, detail = cli.download_pdf("https://example.org/paper.pdf", output)

            self.assertFalse(ok)
            self.assertIn("not a PDF", detail)
            self.assertFalse(output.exists())

    def test_downloader_accepts_pdf_signature(self) -> None:
        response = self.FakePdfResponse(
            b"%PDF-1.7\n" + b"0" * 2048,
            "application/pdf",
        )
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "paper.pdf"
            with patch("urllib.request.urlopen", return_value=response):
                ok, detail = cli.download_pdf("https://example.org/paper.pdf", output)

            self.assertTrue(ok)
            self.assertIn("saved", detail)
            self.assertTrue(output.exists())

    def test_existing_pdf_rejects_previous_html_download(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            bad_pdf = Path(temporary) / "paper.pdf"
            bad_pdf.write_bytes(b"<html>Access denied</html>")
            paper = {"local_pdf_path": str(bad_pdf)}

            self.assertIsNone(cli.existing_pdf_for_paper(paper))

    def test_zotero_package_includes_pdf_recovered_in_same_import(self) -> None:
        paper = {
            "id": "P001",
            "title": "Recovered Paper",
            "url": "https://publisher.example/paper-page",
            "pdf_url": "",
            "authors": ["A. Author"],
            "year": "2025",
            "tags": [],
            "notes": [],
        }
        review = {"papers": [paper]}
        state = copy.deepcopy(cli.DEFAULT_STATE)

        def recover(_paper, output_path, **_kwargs):
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(b"%PDF-1.7\n" + b"0" * 2048)
            return (
                True,
                "saved 2057 bytes",
                "https://repository.example/recovered.pdf",
                {
                    "llm_source": "Claude (test)",
                    "verified_identity": {
                        "verified": True,
                        "status": "verified",
                        "confidence": 1.0,
                        "reason": "exact DOI and title match",
                    },
                },
            )

        with tempfile.TemporaryDirectory() as temporary:
            inbox = Path(temporary) / "inbox"
            with (
                patch("cli.load_literature_review_or_warn", return_value=review),
                patch("cli.papers_from_refs_or_prompt", return_value=[paper]),
                patch("cli.ZOTERO_IMPORT_INBOX", inbox),
                patch("cli.recover_failed_pdf_download", side_effect=recover),
                patch("cli.write_review_state"),
                patch("cli.read_zotero_snapshot", return_value={"ok": False}),
                patch("cli.clear_import_requests"),
                patch("cli.cleanup_zotero_import_manifests"),
                patch(
                    "cli.zotero_automatic_import_bridge_status",
                    return_value={"ready": True, "reason": "ready"},
                ),
                patch(
                    "cli.queue_pdf_import_request",
                    return_value={"request_id": "pdf-request"},
                ),
                patch("cli.open_local_app"),
            ):
                cli.command_literature_send_to_zotero(state, ["P001"])

            manifests = list(inbox.glob("zotero-import-*.bib"))
            self.assertEqual(len(manifests), 1)
            bibtex = manifests[0].read_text(encoding="utf-8")
            self.assertIn("recovered.pdf", paper["pdf_url"])
            self.assertIn("pdf-recovered", paper["tags"])
            self.assertTrue(paper["pdf_identity_verification"]["verified"])
            self.assertIn("file = {:", bibtex)

    def test_browser_capture_misses_are_recovered_without_retrying_direct_urls(self) -> None:
        papers = [
            {
                "id": "P001",
                "title": "First Missing Paper",
                "pdf_url": "https://publisher.example/first.pdf",
                "browser_pdf_capture_attempt": {
                    "status": "failed",
                    "reason": "HTTP 403",
                },
            },
            {
                "id": "P002",
                "title": "Second Missing Paper",
                "pdf_url": "https://publisher.example/second.pdf",
                "browser_pdf_capture_attempt": {
                    "status": "failed",
                    "reason": "HTTP 403",
                },
            },
        ]
        calls = []

        def recover(paper, output_path, **kwargs):
            calls.append((paper["id"], kwargs))
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(b"%PDF-1.7\n" + b"0" * 128)
            return (
                True,
                "verified",
                f"https://repository.example/{paper['id']}.pdf",
                {
                    "verified_identity": {
                        "verified": True,
                        "status": "verified",
                        "reason": "identity matched",
                    }
                },
            )

        with tempfile.TemporaryDirectory() as temporary:
            with (
                patch("cli.ZOTERO_IMPORT_INBOX", Path(temporary) / "inbox"),
                patch("cli.existing_pdf_for_paper", return_value=None),
                patch("cli.recover_failed_pdf_download", side_effect=recover),
            ):
                results = cli.recover_browser_pdf_failures_parallel(papers)

        self.assertEqual(set(results), {"P001", "P002"})
        self.assertTrue(all(result["recovered"] for result in results.values()))
        self.assertEqual(len(calls), 2)
        for _paper_id, kwargs in calls:
            self.assertEqual(kwargs["candidate_limit"], 2)
            self.assertEqual(kwargs["download_timeout_seconds"], 8.0)
            self.assertTrue(kwargs["include_llm"])

    def test_existing_items_are_freshly_imported_into_each_new_collection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            pdf = Path(temporary) / "existing.pdf"
            pdf.write_bytes(b"%PDF-1.7\n" + b"0" * 128)
            paper = {
                "id": "P001",
                "title": "Existing Paper",
                "local_pdf_path": str(pdf),
                "zotero_item_id": 42,
                "zotero_key": "ITEM42",
                "tags": [],
                "notes": [],
            }
            review = {"papers": [paper]}
            snapshot = {
                "ok": True,
                "papers": [
                    {
                        "zotero_item_id": 42,
                        "zotero_key": "ITEM42",
                        "title": "Existing Paper",
                    }
                ],
            }
            with (
                patch("cli.load_literature_review_or_warn", return_value=review),
                patch("cli.papers_from_refs_or_prompt", return_value=[paper]),
                patch("cli.ZOTERO_IMPORT_INBOX", Path(temporary) / "inbox"),
                patch("cli.write_review_state"),
                patch("cli.read_zotero_snapshot", return_value=snapshot),
                patch(
                    "cli.zotero_automatic_import_bridge_status",
                    return_value={"ready": True, "reason": "ready"},
                ),
                patch("cli.clear_import_requests"),
                patch("cli.cleanup_zotero_import_manifests"),
                patch(
                    "cli.queue_pdf_import_request",
                    return_value={"request_id": "pdf-request"},
                ) as queue_pdf,
                patch("cli.open_local_app") as open_app,
            ):
                result = cli.command_literature_send_to_zotero(
                    copy.deepcopy(cli.DEFAULT_STATE),
                    ["P001"],
                )

            self.assertEqual(result["status"], "opened")
            queue_pdf.assert_called_once()
            open_app.assert_called_once_with("Zotero")
            self.assertNotIn("zotero_item_id", paper)
            self.assertNotIn("zotero_key", paper)
            self.assertTrue(
                any(
                    note.get("kind") == "zotero-fresh-collection-import"
                    for note in paper["notes"]
                )
            )

    def test_sixteen_existing_papers_queue_sixteen_fresh_imports(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            papers = []
            for index in range(16):
                pdf = root / f"paper-{index + 1}.pdf"
                pdf.write_bytes(b"%PDF-1.7\n" + b"0" * 128)
                papers.append(
                    {
                        "id": f"P{index + 1:03d}",
                        "title": f"Existing Paper {index + 1}",
                        "local_pdf_path": str(pdf),
                        "zotero_item_id": 100 + index,
                        "zotero_key": f"ITEM{100 + index}",
                        "tags": [],
                        "notes": [],
                    }
                )
            review = {"papers": papers}
            output = io.StringIO()
            with (
                patch("cli.load_literature_review_or_warn", return_value=review),
                patch("cli.papers_from_refs_or_prompt", return_value=papers),
                patch("cli.ZOTERO_IMPORT_INBOX", root / "inbox"),
                patch("cli.write_review_state"),
                patch(
                    "cli.zotero_automatic_import_bridge_status",
                    return_value={"ready": True, "reason": "ready"},
                ),
                patch("cli.clear_import_requests"),
                patch("cli.cleanup_zotero_import_manifests"),
                patch(
                    "cli.queue_pdf_import_request",
                    side_effect=lambda collection, paper: {
                        "request_id": f"request-{paper['id']}",
                        "collection_name": collection,
                    },
                ) as queue_pdf,
                patch("cli.open_local_app", return_value=True),
                redirect_stdout(output),
            ):
                result = cli.command_literature_send_to_zotero(
                    copy.deepcopy(cli.DEFAULT_STATE),
                    [paper["id"] for paper in papers],
                )

            self.assertEqual(result["status"], "opened")
            self.assertEqual(queue_pdf.call_count, 16)
            self.assertTrue(all("zotero_item_id" not in paper for paper in papers))
            self.assertTrue(all("zotero_key" not in paper for paper in papers))
            rendered = output.getvalue()
            self.assertIn("16 new Zotero item(s)", rendered)
            self.assertNotIn("Reused", rendered)

    def test_new_papers_use_bridge_import_on_each_platform(self) -> None:
        for platform_name, shortcut in (
            ("macos", "Cmd+Tab"),
            ("windows", "Alt+Tab"),
            ("linux", "Alt+Tab"),
        ):
            with self.subTest(platform=platform_name), tempfile.TemporaryDirectory() as temporary:
                pdf = Path(temporary) / "paper.pdf"
                pdf.write_bytes(b"%PDF-1.7\n" + b"0" * 128)
                paper = {
                    "id": "P001",
                    "title": "Paper Ready For Automatic Import",
                    "authors": ["A. Author"],
                    "year": "2026",
                    "local_pdf_path": str(pdf),
                    "tags": [],
                    "notes": [],
                }
                review = {
                    "papers": [paper],
                    "pending_zotero_import": {
                        "status": "pending",
                        "paper_ids": ["P001"],
                        "ready_paper_ids": ["P001"],
                        "failed_paper_ids": [],
                    },
                }
                output = io.StringIO()
                with (
                    patch("cli.load_literature_review_or_warn", return_value=review),
                    patch("cli.papers_from_refs_or_prompt", return_value=[paper]),
                    patch("cli.ZOTERO_IMPORT_INBOX", Path(temporary) / "inbox"),
                    patch("cli.write_review_state"),
                    patch("cli.read_zotero_snapshot", return_value={"ok": True, "papers": []}),
                    patch(
                        "cli.zotero_automatic_import_bridge_status",
                        return_value={"ready": False, "launch_ready": True, "reason": "register on launch"},
                    ),
                    patch("cli.process_running", return_value=False),
                    patch("cli.clear_import_requests"),
                    patch("cli.cleanup_zotero_import_manifests"),
                    patch("cli.queue_pdf_import_request", return_value={"request_id": "pdf-request"}) as queue_pdf,
                    patch("cli.open_local_app", return_value=True) as open_app,
                    patch("cli.platform_key", return_value=platform_name),
                    redirect_stdout(output),
                ):
                    result = cli.command_literature_send_to_zotero(
                        copy.deepcopy(cli.DEFAULT_STATE),
                        ["P001"],
                        review_override=review,
                    )

                self.assertEqual(result["status"], "opened")
                queue_pdf.assert_called_once()
                self.assertEqual(queue_pdf.call_args.args[1], paper)
                open_app.assert_called_once_with("Zotero")
                self.assertIn(f"use {shortcut}", output.getvalue())
                self.assertNotIn("File -> Import", output.getvalue())
                self.assertEqual(review["pending_zotero_import"]["status"], "importing")

    def test_failed_zotero_launch_preserves_generated_import_for_retry(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            pdf = Path(temporary) / "paper.pdf"
            pdf.write_bytes(b"%PDF-1.7\n" + b"0" * 128)
            paper = {
                "id": "P001",
                "title": "Paper Ready For Zotero",
                "local_pdf_path": str(pdf),
                "tags": [],
                "notes": [],
            }
            review = {
                "papers": [paper],
                "pending_zotero_import": {
                    "status": "pending",
                    "paper_ids": ["P001"],
                    "ready_paper_ids": ["P001"],
                    "failed_paper_ids": [],
                },
            }
            output = io.StringIO()
            with (
                patch("cli.load_literature_review_or_warn", return_value=review),
                patch("cli.papers_from_refs_or_prompt", return_value=[paper]),
                patch("cli.ZOTERO_IMPORT_INBOX", Path(temporary) / "inbox"),
                patch("cli.write_review_state"),
                patch("cli.read_zotero_snapshot", return_value={"ok": False}),
                patch(
                    "cli.zotero_automatic_import_bridge_status",
                    return_value={"ready": True, "reason": "ready"},
                ),
                patch("cli.clear_import_requests"),
                patch("cli.cleanup_zotero_import_manifests"),
                patch(
                    "cli.queue_pdf_import_request",
                    return_value={"request_id": "pdf-request"},
                ),
                patch("cli.open_local_app", return_value=False),
                redirect_stdout(output),
            ):
                result = cli.command_literature_send_to_zotero(
                    copy.deepcopy(cli.DEFAULT_STATE),
                    ["P001"],
                    review_override=review,
                )

            self.assertEqual(result["status"], "blocked")
            self.assertTrue(Path(result["import_path"]).is_file())
            self.assertEqual(review["pending_zotero_import"]["status"], "pending")
            rendered = output.getvalue().casefold()
            self.assertIn("pending paper batch", rendered)
            self.assertIn("preserved", rendered)

    def test_fresh_import_is_blocked_when_automatic_bridge_is_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            pdf = Path(temporary) / "existing.pdf"
            pdf.write_bytes(b"%PDF-1.7\n" + b"0" * 128)
            paper = {
                "id": "P001",
                "title": "Existing Paper",
                "local_pdf_path": str(pdf),
                "tags": [],
                "notes": [],
            }
            review = {"papers": [paper]}
            snapshot = {
                "ok": True,
                "papers": [
                    {
                        "zotero_item_id": 42,
                        "zotero_key": "ITEM42",
                        "title": "Existing Paper",
                    }
                ],
            }
            output = io.StringIO()
            with (
                patch("cli.load_literature_review_or_warn", return_value=review),
                patch("cli.papers_from_refs_or_prompt", return_value=[paper]),
                patch("cli.ZOTERO_IMPORT_INBOX", Path(temporary) / "inbox"),
                patch("cli.write_review_state"),
                patch("cli.read_zotero_snapshot", return_value=snapshot),
                patch(
                    "cli.zotero_automatic_import_bridge_status",
                    return_value={
                        "ready": False,
                        "reason": "not registered",
                        "package_paths": [str(Path(temporary) / "bridge.xpi")],
                    },
                ),
                patch("cli.install_zotero_live_plugin") as install_bridge,
                patch("cli.open_local_app") as open_app,
                redirect_stdout(output),
            ):
                cli.command_literature_send_to_zotero(copy.deepcopy(cli.DEFAULT_STATE), ["P001"])

            self.assertIn("No partial collection was created", output.getvalue())
            install_bridge.assert_not_called()
            open_app.assert_called_once()


if __name__ == "__main__":
    unittest.main()
