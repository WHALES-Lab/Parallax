from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from literature.academic_synthesis import (
    apply_semantic_plan_patch,
    attach_argument_plan,
    build_evidence_packet,
    canonicalize_claim_ids,
    citation_audit,
    claim_plan_prompt,
    claim_planner_packet,
    compact_excluded_evidence_for_package,
    degrade_semantic_claim_plan,
    deterministic_claim_plan,
    deterministic_prose,
    iter_claims,
    prose_prompt,
    required_claim_passages,
    repair_claim_plan,
    semantic_evidence_audit,
    semantic_evidence_audit_prompt,
    semantic_plan_patch_prompt,
    sentence_quality_issues,
    strip_source_local_numeric_citations,
    validate_claim_plan,
    validate_prose,
    write_academic_synthesis,
    write_academic_synthesis_revision,
)


def sample_review_and_selection() -> tuple[dict, dict]:
    review = {
        "topic": "interaction history",
        "papers": [
            {
                "id": "P001",
                "title": "Interaction History for Human-AI Work",
                "authors": ["Alex Smith"],
                "year": "2025",
                "venue": "CHI",
                "doi": "10.1000/example",
                "status": "cite",
                "annotations": [
                    {
                        "annotation_id": "A001",
                        "page": "7",
                        "text": "Interaction history restores task context.",
                        "user_comment": (
                            "This passage motivates continuity across interrupted work."
                        ),
                    }
                ],
            },
            {
                "id": "P002",
                "title": "Programming Agents",
                "authors": ["Pat Lee"],
                "year": "2024",
                "status": "reject",
            },
        ],
    }
    selection = {
        "id": "G-test",
        "request": "write related work about interaction history",
        "scope": "interaction history",
        "positive_constraints": ["interaction history"],
        "negative_constraints": ["programming-only agents"],
        "selected_paper_ids": ["P001"],
        "selected_annotation_ids": ["A001"],
        "selected_evidence": [
            {
                "observation_id": "O001",
                "paper_id": "P001",
                "paper_title": "Interaction History for Human-AI Work",
                "content_interpretation": (
                    "Interaction history helps users restore prior task context."
                ),
                "themes": ["interaction history"],
                "task_relation": "direct",
                "evidence_refs": [
                    {
                        "annotation_id": "A001",
                        "paper_id": "P001",
                        "page": "7",
                        "text": (
                            "The retained interaction history restored the context "
                            "needed to resume the task."
                        ),
                    }
                ],
            }
        ],
        "unresolved_scope_facets": [],
        "evidence_sufficiency": {
            "status": "partial",
            "output_mode": "evidence_limited_synthesis",
        },
    }
    return review, selection


def add_second_direct_paper(review: dict, selection: dict) -> None:
    review["papers"].append(
        {
            "id": "P003",
            "title": "Persistent Context in Collaborative Systems",
            "authors": ["Jamie Chen"],
            "year": "2024",
            "venue": "CSCW",
            "status": "cite",
            "annotations": [
                {
                    "annotation_id": "A003",
                    "page": "4",
                    "text": "Persistent context supports interrupted collaboration.",
                }
            ],
        }
    )
    selection["selected_paper_ids"].append("P003")
    selection["selected_annotation_ids"].append("A003")
    selection["selected_evidence"].append(
        {
            "observation_id": "O003",
            "paper_id": "P003",
            "paper_title": "Persistent Context in Collaborative Systems",
            "content_interpretation": (
                "Persistent context supports resumption of interrupted collaboration."
            ),
            "themes": ["interaction history"],
            "task_relation": "direct",
            "evidence_refs": [
                {
                    "annotation_id": "A003",
                    "paper_id": "P003",
                    "page": "4",
                    "text": "Persistent context supports interrupted collaboration.",
                }
            ],
        }
    )


class AcademicSynthesisTests(unittest.TestCase):
    def test_claim_ids_are_global_and_equivalent_cross_section_claims_are_deduplicated(self) -> None:
        plan = {
            "sections": [
                {
                    "title": "First Theme",
                    "claims": [
                        {
                            "claim_id": "C001",
                            "text": "Interaction history supports task resumption.",
                            "evidence_ids": ["E001"],
                            "readback_ids": ["RB001"],
                            "claim_type": "synthesis",
                        }
                    ],
                },
                {
                    "title": "Second Theme",
                    "claims": [
                        {
                            "claim_id": "C001",
                            "text": "Interaction history supports task resumption.",
                            "evidence_ids": ["E001"],
                            "readback_ids": ["RB001"],
                            "claim_type": "synthesis",
                        },
                        {
                            "claim_id": "C001",
                            "text": "Persistent context supports interrupted collaboration.",
                            "evidence_ids": ["E002"],
                            "readback_ids": ["RB002"],
                            "claim_type": "background",
                        },
                    ],
                },
            ]
        }

        normalized = canonicalize_claim_ids(plan)
        claims = [
            claim
            for section in normalized["sections"]
            for claim in section["claims"]
        ]

        self.assertEqual([claim["claim_id"] for claim in claims], ["C001", "C002"])
        self.assertEqual(len(claims), 2)

    def test_deterministic_plan_does_not_fake_claims_for_overlapping_sections(self) -> None:
        review, selection = sample_review_and_selection()
        review["synthesis_categories"] = [
            {
                "name": "Continuity Foundations",
                "order": 1,
                "focus": "Establish continuity support.",
                "paper_ids": ["P001"],
            },
            {
                "name": "Remaining Design Limits",
                "order": 2,
                "focus": "Describe remaining limits.",
                "paper_ids": ["P001"],
            },
        ]
        packet = build_evidence_packet(review, selection)

        plan = deterministic_claim_plan(packet)
        validation = validate_claim_plan(plan, packet)
        claim_ids = [claim["claim_id"] for claim in iter_claims(plan)]

        self.assertFalse(validation["valid"])
        self.assertTrue(
            any(
                "Confirmed Related Work structure was not preserved" in error
                for error in validation["errors"]
            )
        )
        self.assertEqual(len(claim_ids), len(set(claim_ids)))

    def test_deterministic_plan_splits_distinct_annotations_across_shared_paper_sections(self) -> None:
        review, selection = sample_review_and_selection()
        review["papers"][0]["annotations"].append(
            {
                "annotation_id": "A002",
                "page": "9",
                "text": "Explicit handoff controls let users revise the resumed workflow.",
                "user_comment": "This passage identifies a user-guided resumption technique.",
            }
        )
        selection["selected_annotation_ids"].append("A002")
        selection["selected_evidence"].append(
            {
                "observation_id": "O002",
                "paper_id": "P001",
                "paper_title": "Interaction History for Human-AI Work",
                "content_interpretation": (
                    "Explicit handoff controls support user-guided workflow revision."
                ),
                "themes": ["user-guided controls"],
                "task_relation": "direct",
                "evidence_refs": [
                    {
                        "annotation_id": "A002",
                        "paper_id": "P001",
                        "page": "9",
                        "text": (
                            "Explicit handoff controls let users revise the resumed workflow."
                        ),
                    }
                ],
            }
        )
        review["synthesis_categories"] = [
            {
                "name": "Continuity Foundations",
                "order": 1,
                "focus": "Explain how interaction history restores task context.",
                "paper_ids": ["P001"],
            },
            {
                "name": "User-Guided Resumption Techniques",
                "order": 2,
                "focus": "Describe user-guided controls for revising resumed workflows.",
                "paper_ids": ["P001"],
            },
        ]
        packet = build_evidence_packet(review, selection)

        plan = deterministic_claim_plan(packet)
        validation = validate_claim_plan(plan, packet)

        self.assertTrue(validation["valid"], validation["errors"])
        self.assertEqual(
            [section["title"] for section in plan["sections"]],
            [
                "Continuity Foundations",
                "User-Guided Resumption Techniques",
            ],
        )
        self.assertTrue(all(section["claims"] for section in plan["sections"]))

    def test_claim_repair_restores_omitted_confirmed_section(self) -> None:
        review, selection = sample_review_and_selection()
        review["papers"][0]["annotations"].append(
            {
                "annotation_id": "A002",
                "page": "9",
                "text": "Explicit handoff controls let users revise the resumed workflow.",
                "user_comment": "This passage identifies a user-guided resumption technique.",
            }
        )
        selection["selected_annotation_ids"].append("A002")
        selection["selected_evidence"].append(
            {
                "observation_id": "O002",
                "paper_id": "P001",
                "paper_title": "Interaction History for Human-AI Work",
                "content_interpretation": (
                    "Explicit handoff controls support user-guided workflow revision."
                ),
                "themes": ["user-guided controls"],
                "task_relation": "direct",
                "evidence_refs": [
                    {
                        "annotation_id": "A002",
                        "paper_id": "P001",
                        "page": "9",
                        "text": (
                            "Explicit handoff controls let users revise the resumed workflow."
                        ),
                    }
                ],
            }
        )
        review["synthesis_categories"] = [
            {
                "name": "Continuity Foundations",
                "focus": "Explain how interaction history restores task context.",
                "paper_ids": ["P001"],
            },
            {
                "name": "User-Guided Resumption Techniques",
                "focus": "Describe controls for revising resumed workflows.",
                "paper_ids": ["P001"],
            },
        ]
        packet = build_evidence_packet(review, selection)
        complete = deterministic_claim_plan(packet)
        self.assertTrue(validate_claim_plan(complete, packet)["valid"])

        partial = json.loads(json.dumps(complete))
        partial["sections"] = partial["sections"][:1]
        partial_validation = validate_claim_plan(partial, packet)
        self.assertFalse(partial_validation["valid"])

        repaired = canonicalize_claim_ids(
            repair_claim_plan(partial_validation["plan"], packet)
        )
        repaired_validation = validate_claim_plan(repaired, packet)
        self.assertTrue(repaired_validation["valid"], repaired_validation["errors"])
        self.assertEqual(
            [section["title"] for section in repaired_validation["plan"]["sections"]],
            ["Continuity Foundations", "User-Guided Resumption Techniques"],
        )

    def test_deterministic_gap_plan_preserves_partial_verdict_and_counterevidence(self) -> None:
        review, selection = sample_review_and_selection()
        add_second_direct_paper(review, selection)
        packet = build_evidence_packet(review, selection)
        packet["research_gap_targets"] = [
            {
                "target_id": "RG-001",
                "statement": "Existing systems provide limited continuity support.",
                "coverage_status": "partial",
            }
        ]
        packet["gap_adjudications"] = [
            {
                "target_id": "RG-001",
                "status": "partial",
                "supporting_evidence_ids": ["E001"],
                "counterevidence_ids": ["E002"],
                "reason": (
                    "One source supports the boundary while another narrows it."
                ),
            }
        ]

        plan = deterministic_claim_plan(packet)
        validation = validate_claim_plan(plan, packet)

        self.assertTrue(validation["valid"], validation["errors"])
        self.assertEqual(plan["gap_plan"][0]["coverage_status"], "partial")
        self.assertEqual(plan["gap_plan"][0]["evidence_ids"], ["E001"])
        self.assertEqual(plan["gap_plan"][0]["counterevidence_ids"], ["E002"])
        gap_claim = next(
            claim
            for claim in iter_claims(plan)
            if "RG-001" in claim.get("gap_ids", [])
        )
        self.assertEqual(set(gap_claim["evidence_ids"]), {"E001", "E002"})
        self.assertEqual(gap_claim["certainty"], "qualified")
        self.assertFalse(
            any(
                str(claim.get("text") or "").startswith(
                    "Prior work provides qualified support for the proposed gap"
                )
                for claim in iter_claims(plan)
            )
        )

    def test_contextual_positioning_accepts_formal_bounded_transition(self) -> None:
        review, selection = sample_review_and_selection()
        packet = build_evidence_packet(review, selection)
        packet["evidence"][0]["relation"] = "contextual"
        plan = deterministic_claim_plan(packet)
        claim = plan["sections"][0]["claims"][0]
        claim.update(
            {
                "text": (
                    "Building on this documented approach, the present work "
                    "examines task continuity."
                ),
                "claim_type": "positioning",
                "certainty": "qualified",
            }
        )

        result = validate_claim_plan(plan, packet)

        self.assertTrue(result["valid"], result["errors"])

    def test_deterministic_fallback_splits_long_sections_into_paragraphs(self) -> None:
        claims = [
            {
                "claim_id": f"C{index:03d}",
                "text": f"Evidence-grounded sentence {index}.",
                "claim_type": "background",
            }
            for index in range(1, 9)
        ]
        claims.append(
            {
                "claim_id": "C009",
                "text": "Building on these findings, the present work extends the approach.",
                "claim_type": "positioning",
            }
        )

        prose = deterministic_prose(
            {"sections": [{"title": "Interaction Techniques", "claims": claims}]}
        )
        paragraphs = prose["sections"][0]["paragraphs"]

        self.assertEqual([len(item["sentences"]) for item in paragraphs], [4, 4, 1])

    def test_deterministic_fallback_removes_source_local_example_opening(self) -> None:
        review, selection = sample_review_and_selection()
        source_text = (
            "As another example, consider novice users interacting with "
            "generative AI for visual design tasks."
        )
        review["papers"][0]["annotations"][0]["text"] = source_text
        selection["selected_evidence"][0]["content_interpretation"] = source_text
        selection["selected_evidence"][0]["evidence_refs"][0]["text"] = source_text

        result = write_academic_synthesis(
            review,
            selection,
            Path("normalized-fallback.md"),
            provider="deterministic",
        )
        markdown = Path(result["output"]).read_text(encoding="utf-8")

        self.assertNotIn("As another example", markdown)
        self.assertIn("The cited work examines novice users", markdown)
        self.assertIn(
            "paragraph uses a generic opening",
            sentence_quality_issues(source_text, opening=True),
        )

    def test_source_local_numeric_citations_are_removed_without_touching_pandoc(self) -> None:
        text = (
            "Argumentative writing [80], brainstorming [27, 63], and methods "
            "surveyed elsewhere [113–173] [@gao2024taxonomy, p. 1]."
        )

        cleaned = strip_source_local_numeric_citations(text)

        self.assertEqual(
            cleaned,
            (
                "Argumentative writing, brainstorming, and methods surveyed "
                "elsewhere [@gao2024taxonomy, p. 1]."
            ),
        )

    def test_formal_prose_rejects_source_local_numeric_citations(self) -> None:
        issues = sentence_quality_issues(
            "Complex prompts support argumentative writing [80] and brainstorming [27, 63]."
        )

        self.assertIn(
            "claim retains a source-local numeric citation marker",
            issues,
        )

    def test_source_local_citations_do_not_leak_from_highlights_into_output(self) -> None:
        review, selection = sample_review_and_selection()
        source_text = (
            "Interaction history supports resumption [80] and continuity "
            "across interruptions [27, 63]."
        )
        review["papers"][0]["annotations"][0]["text"] = source_text
        selection["selected_evidence"][0]["content_interpretation"] = source_text
        selection["selected_evidence"][0]["evidence_refs"][0]["text"] = source_text

        packet = build_evidence_packet(review, selection)
        planner_packet = claim_planner_packet(packet)
        result = write_academic_synthesis(
            review,
            selection,
            Path("numeric-citations.md"),
            provider="deterministic",
        )

        markdown = Path(result["output"]).read_text(encoding="utf-8")
        annotation_map = Path(result["annotation_evidence_map"]).read_text(
            encoding="utf-8"
        )
        self.assertIn("[80]", packet["evidence"][0]["text"])
        self.assertIn("[80]", annotation_map)
        self.assertNotIn("[80]", planner_packet["evidence"][0]["text"])
        self.assertNotIn("[27, 63]", planner_packet["evidence"][0]["text"])
        self.assertNotIn("[80]", markdown)
        self.assertNotIn("[27, 63]", markdown)
        self.assertIn("[@smith2025interaction, p. 7]", markdown)

    def test_formal_prose_rejects_internal_audit_language_and_ids(self) -> None:
        issues = sentence_quality_issues(
            "The selected evidence does not establish the broader claim in P007."
        )
        self.assertIn("sentence exposes internal evidence-audit language", issues)
        self.assertIn("sentence exposes an internal workflow ID", issues)

    def test_positioning_section_must_open_with_cited_prior_work(self) -> None:
        review, selection = sample_review_and_selection()
        packet = build_evidence_packet(review, selection)
        packet["current_contribution"] = {
            "artifact": "visual exploration tool",
            "capabilities": ["support evolving questions"],
        }
        plan = {
            "sections": [
                {
                    "title": "Positioning the Contribution",
                    "claims": [
                        {
                            "claim_id": "C001",
                            "claim_type": "background",
                            "priority": "mandatory",
                            "evidence_ids": ["E001"],
                            "readback_ids": ["RB001"],
                        },
                        {
                            "claim_id": "C002",
                            "claim_type": "positioning",
                            "priority": "mandatory",
                            "evidence_ids": ["E001"],
                            "readback_ids": ["RB001"],
                        },
                    ],
                }
            ]
        }
        prose = {
            "sections": [
                {
                    "title": "Positioning the Contribution",
                    "paragraphs": [
                        {
                            "sentences": [
                                {
                                    "claim_ids": ["C002"],
                                    "text": "Our work develops a visual exploration tool for evolving questions.",
                                },
                                {
                                    "claim_ids": ["C001"],
                                    "text": "Prior work supports continuity across interrupted tasks.",
                                },
                            ]
                        }
                    ],
                }
            ]
        }

        result = validate_prose(prose, plan, packet, require_synthesis=True)

        self.assertFalse(result["valid"])
        self.assertTrue(
            any("must open its contribution positioning" in error for error in result["errors"])
        )

    def test_moderate_multi_paper_theme_accepts_one_coherent_paragraph(self) -> None:
        review, selection = sample_review_and_selection()
        packet = build_evidence_packet(review, selection)
        packet["evidence_profile"]["density"] = "moderate"
        packet["evidence"].extend(
            [
                {"evidence_id": "E002", "paper_id": "P003"},
                {"evidence_id": "E003", "paper_id": "P004"},
            ]
        )
        plan = {
            "theme_plan": [
                {
                    "theme_id": "TH-001",
                    "paper_ids": ["P001", "P003", "P004"],
                }
            ],
            "sections": [
                {
                    "title": "Analytical Continuity",
                    "theme_id": "TH-001",
                    "claims": [
                        {
                            "claim_id": "C001",
                            "claim_type": "synthesis",
                            "priority": "mandatory",
                            "evidence_ids": ["E001", "E002"],
                        },
                        {
                            "claim_id": "C002",
                            "claim_type": "comparison",
                            "priority": "mandatory",
                            "evidence_ids": ["E002", "E003"],
                        },
                        {
                            "claim_id": "C003",
                            "claim_type": "background",
                            "priority": "mandatory",
                            "evidence_ids": ["E001"],
                        },
                        {
                            "claim_id": "C004",
                            "claim_type": "limitation",
                            "priority": "mandatory",
                            "evidence_ids": ["E003"],
                        },
                    ],
                }
            ],
        }
        prose = {
            "sections": [
                {
                    "title": "Analytical Continuity",
                    "paragraphs": [
                        {
                            "sentences": [
                                {
                                    "claim_ids": ["C001"],
                                    "text": "Two systems preserve context across related analytical steps.",
                                },
                                {
                                    "claim_ids": ["C002"],
                                    "text": "Their interaction mechanisms allocate control differently.",
                                },
                                {
                                    "claim_ids": ["C003"],
                                    "text": "Persistent history supports resumption after interruption.",
                                },
                                {
                                    "claim_ids": ["C004"],
                                    "text": "The third system bounds continuity to a narrower workflow stage.",
                                },
                            ]
                        }
                    ],
                }
            ]
        }

        result = validate_prose(prose, plan, packet, require_synthesis=True)

        self.assertTrue(result["valid"], result["errors"])

    def test_confirmed_organization_guidance_reaches_the_claim_planner(self) -> None:
        review, selection = sample_review_and_selection()
        review["synthesis_categories"] = [
            {
                "name": "Continuity Foundations",
                "order": 1,
                "focus": "Establish how retained history supports resumption.",
                "paper_ids": ["P001"],
            },
            {
                "name": "Remaining Design Limits",
                "order": 2,
                "focus": "Identify the boundaries of current continuity support.",
                "paper_ids": ["P001"],
            },
        ]
        review["corpus_organization"] = {
            "instruction": "Begin with continuity, then compare remaining limits.",
            "rationale": "The argument moves from capability to limitation.",
            "source": "user_natural_language_confirmed",
        }

        packet = build_evidence_packet(review, selection)
        planner_packet = claim_planner_packet(packet)

        self.assertEqual(
            planner_packet["requested_section_structure"][0]["focus"],
            "Establish how retained history supports resumption.",
        )
        self.assertEqual(
            planner_packet["requested_section_structure"][1]["order"],
            2,
        )
        self.assertEqual(
            planner_packet["organization_guidance"]["instruction"],
            "Begin with continuity, then compare remaining limits.",
        )
        prompt = claim_plan_prompt(packet)
        self.assertIn(
            "Preserve every subsection name and its order exactly",
            " ".join(prompt.split()),
        )
        self.assertIn("Begin with continuity, then compare remaining limits", prompt)

    def test_confirmed_section_structure_is_a_plan_and_prose_contract(self) -> None:
        review, selection = sample_review_and_selection()
        add_second_direct_paper(review, selection)
        review["synthesis_categories"] = [
            {
                "name": "Continuity Foundations",
                "order": 1,
                "focus": "Establish retained interaction history.",
                "paper_ids": ["P001"],
            },
            {
                "name": "Collaborative Resumption",
                "order": 2,
                "focus": "Explain resumption in collaborative systems.",
                "paper_ids": ["P003"],
            },
        ]
        packet = build_evidence_packet(review, selection)
        plan = deterministic_claim_plan(packet)

        self.assertTrue(validate_claim_plan(plan, packet)["valid"])
        reordered_plan = json.loads(json.dumps(plan))
        reordered_plan["sections"].reverse()
        plan_validation = validate_claim_plan(reordered_plan, packet)
        self.assertFalse(plan_validation["valid"])
        self.assertTrue(
            any(
                "Confirmed Related Work structure was not preserved" in error
                for error in plan_validation["errors"]
            )
        )

        prose = deterministic_prose(plan)
        prose["sections"].reverse()
        prose_validation = validate_prose(prose, plan, packet)
        self.assertFalse(prose_validation["valid"])
        self.assertTrue(
            any(
                "did not preserve the approved section structure" in error
                for error in prose_validation["errors"]
            )
        )

    def test_evidence_packet_drops_stale_sections_without_claim_evidence(self) -> None:
        review, selection = sample_review_and_selection()
        review["synthesis_categories"] = [
            {
                "name": "Continuity Foundations",
                "focus": "Synthesize supported continuity evidence.",
                "paper_ids": ["P001"],
            },
            {
                "name": "Stale Unsupported Section",
                "focus": "A prior organization based on an unsupported paper.",
                "paper_ids": ["P002"],
            },
        ]

        packet = build_evidence_packet(review, selection)

        self.assertEqual(
            [item["name"] for item in packet["requested_section_structure"]],
            ["Continuity Foundations"],
        )
        self.assertEqual(
            packet["requested_section_structure"][0]["paper_ids"],
            ["P001"],
        )

    def setUp(self) -> None:
        self.previous_cwd = Path.cwd()
        self.temp_dir = tempfile.TemporaryDirectory()
        os.chdir(self.temp_dir.name)

    def tearDown(self) -> None:
        os.chdir(self.previous_cwd)
        self.temp_dir.cleanup()

    def revision_fixture(self) -> tuple[dict, Path, Path]:
        output = Path("related-work.md")
        output.write_text(
            "# Related Work\n\n"
            "Generated: 2026-08-26\n\n"
            "## Related Work\n\n"
            "### Task Continuity\n\n"
            "Interaction history supports task resumption [@smith2025history].\n\n"
            "## Evidence Boundaries\n\n"
            "- Evidence status: partial.\n\n"
            "## References\n\n"
            "- Smith (2025). Interaction History.\n",
            encoding="utf-8",
        )
        packet_path = Path("related-work-evidence-packet.json")
        packet_path.write_text(
            json.dumps(
                {
                    "request": "write related work about interaction history",
                    "papers": [
                        {
                            "paper_id": "P001",
                            "citation_key": "smith2025history",
                            "title": "Interaction History",
                            "authors": ["Alex Smith"],
                            "year": "2025",
                        }
                    ],
                    "evidence": [
                        {
                            "evidence_id": "E001",
                            "paper_id": "P001",
                            "relation": "direct",
                            "text": "Interaction history supports task resumption.",
                        }
                    ],
                    "unresolved_facets": [],
                }
            ),
            encoding="utf-8",
        )
        bibliography = Path("related-work-references.bib")
        bibliography.write_text("@article{smith2025history}\n", encoding="utf-8")
        selection = {
            "id": "G-revision",
            "artifact_path": str(output),
            "academic_writer": {
                "prose_completed": True,
                "evidence_packet_path": str(packet_path),
                "bibliography_path": str(bibliography),
            },
        }
        return selection, output, bibliography

    def test_revision_writes_new_version_and_preserves_protected_sections(self) -> None:
        selection, original, _bibliography = self.revision_fixture()
        response = {
            "related_work_markdown": (
                "### Task Continuity\n\n"
                "Interaction histories help people resume interrupted tasks "
                "[@smith2025history]."
            ),
            "change_summary": ["Clarified the requested sentence."],
            "used_evidence_ids": ["E001"],
        }
        with patch(
            "literature.academic_synthesis.claude_generate_messages",
            return_value=(json.dumps(response), "LLM (test)"),
        ):
            revision = write_academic_synthesis_revision(
                selection,
                "Clarify only the first sentence.",
            )

        revised = Path(revision["output_path"])
        self.assertEqual(revised.name, "related-work-revision-01.md")
        self.assertIn("help people resume", revised.read_text(encoding="utf-8"))
        self.assertIn(
            "## Evidence Boundaries",
            revised.read_text(encoding="utf-8"),
        )
        self.assertIn(
            "supports task resumption",
            original.read_text(encoding="utf-8"),
        )
        self.assertTrue(Path(revision["bibliography_path"]).exists())
        self.assertTrue(Path(revision["record_path"]).exists())
        self.assertEqual(selection["latest_artifact_path"], str(revised))

    def test_revision_rejects_citations_outside_frozen_evidence(self) -> None:
        selection, _original, _bibliography = self.revision_fixture()
        response = {
            "related_work_markdown": (
                "### Task Continuity\n\nUnsupported claim [@invented2026]."
            ),
            "change_summary": ["Added a new claim."],
            "used_evidence_ids": ["E001"],
        }
        with patch(
            "literature.academic_synthesis.claude_generate_messages",
            return_value=(json.dumps(response), "LLM (test)"),
        ):
            with self.assertRaisesRegex(ValueError, "outside the evidence package"):
                write_academic_synthesis_revision(
                    selection,
                    "Make the requested change.",
                )

        self.assertFalse(Path("related-work-revision-01.md").exists())

    def test_evidence_packet_carries_user_proposed_gap_targets_with_coverage(self) -> None:
        review, selection = sample_review_and_selection()
        target = {
            "target_id": "RG-001",
            "statement": "existing work lacks persistent interaction history",
            "facet": "persistent interaction history",
            "source_basis": "explicit_user_prompt",
            "epistemic_status": "proposed_gap",
        }
        review["research_gap_targets"] = [target]
        selection["research_gap_targets"] = [target]
        selection["claim_coverage_matrix"] = [
            {
                "facet": "persistent interaction history",
                "status": "direct",
                "direct_paper_ids": ["P001"],
                "contextual_paper_ids": [],
            }
        ]
        packet = build_evidence_packet(review, selection)
        self.assertEqual(
            packet["research_gap_targets"][0]["coverage_status"],
            "direct",
        )
        self.assertEqual(
            packet["research_gap_targets"][0]["direct_paper_ids"],
            ["P001"],
        )
        prompt = claim_plan_prompt(packet)
        self.assertIn("research_gap_targets", prompt)
        self.assertIn("researcher-proposed claims", prompt)

    def test_evidence_packet_keeps_current_contribution_separate_from_findings(self) -> None:
        review, selection = sample_review_and_selection()
        contribution = {
            "artifact": "interactive data analysis tool",
            "capabilities": [
                "analyze multidimensional impacts of science funding",
                "predict the future impact of recent research grants",
            ],
            "source_basis": "explicit_user_prompt",
            "epistemic_status": "proposed_contribution",
        }
        review.update(
            {
                "workflow_origin": "corpus_first",
                "source": {"type": "local_folder", "path": "literature_papers"},
                "literature_scope": ["science of science", "science funding"],
                "current_contribution": contribution,
            }
        )
        selection["literature_scope"] = list(review["literature_scope"])
        selection["current_contribution"] = contribution
        packet = build_evidence_packet(review, selection)
        self.assertEqual(packet["workflow_origin"], "corpus_first")
        self.assertEqual(packet["source"]["path"], "literature_papers")
        self.assertEqual(packet["current_contribution"], contribution)
        self.assertIn(
            "Never turn an unsupported capability target into a literature-wide gap",
            claim_plan_prompt(packet),
        )

    def test_deterministic_plan_positions_contribution_for_supported_gap(self) -> None:
        review, selection = sample_review_and_selection()
        add_second_direct_paper(review, selection)
        contribution = {
            "artifact": "interactive data analysis tool",
            "capabilities": ["analyze multidimensional funding impact"],
            "source_basis": "explicit_user_prompt",
        }
        review["current_contribution"] = contribution
        selection["current_contribution"] = contribution
        packet = build_evidence_packet(review, selection)
        plan = deterministic_claim_plan(packet)
        evidence_ids = [item["evidence_id"] for item in packet["evidence"]]
        readback_ids = [
            item["readback_id"] for item in packet["semantic_readback"]
        ]
        plan["gap_plan"] = [
            {
                "gap_id": "IG-001",
                "statement": "Impact evidence remains distributed across measures.",
                "source_basis": "llm_evidence_synthesis",
                "coverage_status": "supported",
                "paper_ids": ["P001", "P003"],
                "evidence_ids": evidence_ids,
                "reasoning": "The papers expose complementary measurement boundaries.",
            }
        ]
        plan["sections"][0]["claims"][0]["gap_ids"] = ["IG-001"]
        plan["sections"][0]["claims"][0]["claim_type"] = "comparison"

        positioning_claims = [
            claim
            for section in plan["sections"]
            for claim in section["claims"]
            if claim.get("claim_type") == "positioning"
        ]
        self.assertEqual(len(positioning_claims), 1)
        positioning_claims[0]["gap_ids"] = ["IG-001"]

        positioned = validate_claim_plan(plan, packet)

        self.assertTrue(positioned["valid"], positioned["errors"])

    def test_packet_prefers_complete_per_annotation_interpretation(self) -> None:
        review, selection = sample_review_and_selection()
        annotation = review["papers"][0]["annotations"][0]
        complete_claim = (
            "The study reports that retained interaction history restores task "
            "context after an interruption."
        )
        annotation["interpretation"] = {
            "summary": complete_claim,
            "claim_candidate": complete_claim,
            "scope_limit": "The finding concerns the evaluated workflow.",
        }
        selection["selected_evidence"][0]["content_interpretation"] = (
            "An aggregated observation that was truncated before completion..."
        )

        packet = build_evidence_packet(review, selection)
        evidence = packet["evidence"][0]

        self.assertEqual(evidence["interpretation"], complete_claim)
        self.assertEqual(evidence["claim_candidate"], complete_claim)
        self.assertFalse(evidence["interpretation"].endswith("..."))

    def test_argument_plan_preserves_user_theme_and_bounds_inferred_gap(self) -> None:
        review, selection = sample_review_and_selection()
        add_second_direct_paper(review, selection)
        requested_theme = {
            "theme_id": "UT-001",
            "name": "Continuity across interrupted work",
            "source_basis": "explicit_user_prompt",
            "priority": "required",
        }
        review["requested_synthesis_themes"] = [requested_theme]
        selection["requested_synthesis_themes"] = [requested_theme]
        packet = build_evidence_packet(review, selection)
        plan = deterministic_claim_plan(packet)
        evidence_ids = [item["evidence_id"] for item in packet["evidence"]]
        plan["gap_plan"] = [
            {
                "gap_id": "IG-001",
                "statement": (
                    "Existing approaches provide limited integration between "
                    "retained context and collaborative task resumption."
                ),
                "source_basis": "llm_evidence_synthesis",
                "coverage_status": "supported",
                "paper_ids": ["P001", "P003"],
                "evidence_ids": evidence_ids,
                "reasoning": "Both papers expose complementary continuity boundaries.",
            }
        ]
        plan["sections"][0]["claims"][0]["gap_ids"] = ["IG-001"]
        plan["sections"][0]["claims"][0]["claim_type"] = "comparison"

        result = validate_claim_plan(plan, packet)

        self.assertTrue(result["valid"], result["errors"])
        self.assertEqual(result["plan"]["theme_plan"][0]["theme_id"], "UT-001")
        self.assertEqual(
            result["plan"]["theme_plan"][0]["source_basis"],
            "explicit_user_prompt",
        )
        self.assertNotIn("\n", result["plan"]["gap_plan"][0]["statement"])

    def test_argument_plan_rejects_dropped_user_theme(self) -> None:
        review, selection = sample_review_and_selection()
        add_second_direct_paper(review, selection)
        requested_theme = {
            "theme_id": "UT-001",
            "name": "Continuity across interrupted work",
            "source_basis": "explicit_user_prompt",
            "priority": "required",
        }
        review["requested_synthesis_themes"] = [requested_theme]
        selection["requested_synthesis_themes"] = [requested_theme]
        packet = build_evidence_packet(review, selection)
        plan = deterministic_claim_plan(packet)
        plan["theme_plan"] = []

        result = validate_claim_plan(plan, packet)

        self.assertFalse(result["valid"])
        self.assertTrue(
            any("requested synthesis themes" in error for error in result["errors"])
        )

    def test_deterministic_plan_preserves_all_requested_themes_with_one_section(self) -> None:
        review, selection = sample_review_and_selection()
        add_second_direct_paper(review, selection)
        requested_themes = [
            {
                "theme_id": "UT-001",
                "name": "Interaction History",
                "source_basis": "explicit_user_prompt",
                "priority": "required",
            },
            {
                "theme_id": "UT-002",
                "name": "Study Modalities and Methodologies",
                "source_basis": "explicit_user_prompt",
                "priority": "required",
            },
        ]
        review["requested_synthesis_themes"] = requested_themes
        selection["requested_synthesis_themes"] = requested_themes
        packet = build_evidence_packet(review, selection)

        plan = deterministic_claim_plan(packet)
        result = validate_claim_plan(plan, packet)

        self.assertTrue(result["valid"], result["errors"])
        self.assertEqual(
            [theme["requested_theme_id"] for theme in result["plan"]["theme_plan"]],
            ["UT-001", "UT-002"],
        )
        second_theme = result["plan"]["theme_plan"][1]
        self.assertEqual(second_theme["coverage_status"], "unresolved")
        self.assertEqual(second_theme["evidence_ids"], [])

    def test_deterministic_plan_creates_sections_for_distinct_grounded_themes(self) -> None:
        review, selection = sample_review_and_selection()
        add_second_direct_paper(review, selection)
        requested_themes = [
            {
                "theme_id": "UT-001",
                "name": "Interaction History",
                "source_basis": "explicit_user_prompt",
                "priority": "required",
            },
            {
                "theme_id": "UT-002",
                "name": "Persistent Context",
                "source_basis": "explicit_user_prompt",
                "priority": "required",
            },
        ]
        review["requested_synthesis_themes"] = requested_themes
        selection["requested_synthesis_themes"] = requested_themes
        packet = build_evidence_packet(review, selection)

        result = validate_claim_plan(deterministic_claim_plan(packet), packet)

        self.assertTrue(result["valid"], result["errors"])
        self.assertEqual(
            [section["theme_id"] for section in result["plan"]["sections"]],
            ["UT-001", "UT-002"],
        )
        claim_ids = [claim["claim_id"] for claim in iter_claims(result["plan"])]
        self.assertEqual(len(claim_ids), len(set(claim_ids)))

    def test_repair_restores_grounded_requested_theme_as_real_section(self) -> None:
        review, selection = sample_review_and_selection()
        add_second_direct_paper(review, selection)
        requested_themes = [
            {"theme_id": "UT-001", "name": "Interaction History"},
            {"theme_id": "UT-002", "name": "Persistent Context"},
        ]
        review["requested_synthesis_themes"] = requested_themes
        selection["requested_synthesis_themes"] = requested_themes
        packet = build_evidence_packet(review, selection)
        complete = deterministic_claim_plan(packet)
        incomplete = json.loads(json.dumps(complete))
        incomplete["sections"] = [incomplete["sections"][0]]

        initial = validate_claim_plan(incomplete, packet)
        repaired = canonicalize_claim_ids(
            repair_claim_plan(initial["plan"], packet)
        )
        result = validate_claim_plan(repaired, packet)

        self.assertFalse(initial["valid"])
        self.assertTrue(
            any("has no prose section" in error for error in initial["errors"])
        )
        self.assertTrue(result["valid"], result["errors"])
        self.assertEqual(
            [section["theme_id"] for section in result["plan"]["sections"]],
            ["UT-001", "UT-002"],
        )

    def test_moderate_deterministic_fallback_uses_multiple_evidence_themes(self) -> None:
        review, selection = sample_review_and_selection()
        add_second_direct_paper(review, selection)
        packet = build_evidence_packet(review, selection)
        packet["evidence_profile"]["density"] = "moderate"
        packet["comparative_opportunities"] = [
            {
                "facet": "Interaction History Mechanisms",
                "paper_ids": ["P001", "P003"],
                "evidence_ids": ["E001", "E002"],
            },
            {
                "facet": "Persistent Context Methods",
                "paper_ids": ["P001", "P003"],
                "evidence_ids": ["E001", "E002"],
            },
        ]

        result = validate_claim_plan(deterministic_claim_plan(packet), packet)

        self.assertTrue(result["valid"], result["errors"])
        self.assertEqual(len(result["plan"]["sections"]), 2)
        self.assertEqual(
            [section["title"] for section in result["plan"]["sections"]],
            ["Interaction History Mechanisms", "Persistent Context Methods"],
        )

    def test_planner_prompt_requests_cross_paper_theme_and_gap_plans(self) -> None:
        review, selection = sample_review_and_selection()
        add_second_direct_paper(review, selection)
        packet = build_evidence_packet(review, selection)
        prompt = claim_plan_prompt(packet)
        self.assertIn('"theme_plan"', prompt)
        self.assertIn('"gap_plan"', prompt)
        self.assertIn("Every inferred theme needs evidence from at", prompt)
        self.assertIn("least one paper", prompt)
        self.assertIn("For sparse", prompt)
        self.assertIn("evidence, prefer one or two broader", prompt)
        self.assertIn("inferred gap, require evidence from at least two papers", prompt)
        self.assertIn("CLAIM-STRENGTH PREFLIGHT", prompt)
        self.assertIn("Do not use hedging to disguise an unsupported proposition", prompt)
        self.assertIn("For a partial gap verdict", prompt)

    def test_semantic_patch_changes_language_without_changing_provenance(self) -> None:
        review, selection = sample_review_and_selection()
        packet = build_evidence_packet(review, selection)
        plan = deterministic_claim_plan(packet)
        claim = plan["sections"][0]["claims"][0]
        original_evidence_ids = list(claim["evidence_ids"])
        original_readback_ids = list(claim["readback_ids"])
        repair = {
            "claim_updates": [
                {
                    "claim_id": claim["claim_id"],
                    "action": "rewrite",
                    "text": "Interaction history restores task context.",
                    "claim_type": "background",
                    "certainty": "supported",
                    "evidence_ids": ["E999"],
                    "readback_ids": ["RB999"],
                }
            ],
            "gap_updates": [],
        }

        updated = apply_semantic_plan_patch(plan, repair)
        updated_claim = updated["sections"][0]["claims"][0]

        self.assertEqual(updated_claim["text"], "Interaction history restores task context.")
        self.assertEqual(updated_claim["evidence_ids"], original_evidence_ids)
        self.assertEqual(updated_claim["readback_ids"], original_readback_ids)
        self.assertIn("Return a compact JSON patch", semantic_plan_patch_prompt(
            packet,
            plan,
            [f'{claim["claim_id"]} [claim_not_entailed]: narrow the claim'],
        ))

    def test_semantic_degradation_removes_only_rejected_claims(self) -> None:
        review, selection = sample_review_and_selection()
        add_second_direct_paper(review, selection)
        packet = build_evidence_packet(review, selection)
        plan = deterministic_claim_plan(packet)

        degraded = degrade_semantic_claim_plan(
            plan,
            ["C003 [claim_not_entailed]: the claim exceeds its evidence."],
            packet,
        )

        self.assertIsNotNone(degraded)
        claim_ids = {
            claim["claim_id"]
            for claim in iter_claims(degraded or {})
        }
        self.assertIn("C001", claim_ids)
        self.assertIn("C002", claim_ids)
        self.assertNotIn("C003", claim_ids)

    def test_plan_semantic_audit_does_not_request_or_flag_empty_prose(self) -> None:
        review, selection = sample_review_and_selection()
        packet = build_evidence_packet(review, selection)
        plan = deterministic_claim_plan(packet)
        prompt = semantic_evidence_audit_prompt(packet, plan)

        self.assertIn("No final prose exists at this stage", prompt)
        self.assertNotIn("Prose to audit:", prompt)
        with patch(
            "literature.academic_synthesis.run_claude_json",
            return_value=(
                {
                    "valid": False,
                    "issues": [
                        {
                            "location": "prose to audit",
                            "category": "internal_audit_language",
                            "message": "The prose field is empty.",
                        },
                        {
                            "location": "C001",
                            "category": "claim_not_entailed",
                            "message": "Narrow the claim.",
                        },
                    ],
                },
                "LLM (audit)",
            ),
        ):
            issues, _ = semantic_evidence_audit(packet, plan)

        self.assertEqual(
            issues,
            ["C001 [claim_not_entailed]: Narrow the claim."],
        )

    def test_claim_planner_uses_compact_evidence_view(self) -> None:
        review, selection = sample_review_and_selection()
        packet = build_evidence_packet(review, selection)
        packet["raw_event_refs"] = ["RAW-SHOULD-NOT-BE-PROMPTED"]
        packet["supporting_episodes"] = [{"episode_id": "EP-OMITTED"}]

        planner_packet = claim_planner_packet(packet)
        prompt = claim_plan_prompt(packet)

        self.assertNotIn("raw_event_refs", planner_packet)
        self.assertNotIn("supporting_episodes", planner_packet)
        self.assertNotIn("RAW-SHOULD-NOT-BE-PROMPTED", prompt)
        self.assertIn("researcher_comment", planner_packet["evidence"][0])

    def test_sparse_evidence_profile_guides_a_concise_synthesis(self) -> None:
        review, selection = sample_review_and_selection()

        packet = build_evidence_packet(review, selection)

        self.assertEqual(packet["evidence_profile"]["density"], "sparse")
        self.assertEqual(packet["evidence_profile"]["paper_count"], 1)
        self.assertEqual(packet["evidence_profile"]["evidence_unit_count"], 1)
        self.assertEqual(
            packet["evidence_profile"]["writing_strategy"],
            "concise_evidence_bounded_synthesis",
        )
        self.assertIn("Evidence profile:", prose_prompt(packet, deterministic_claim_plan(packet)))

    def test_direct_passage_index_keeps_attribution_and_counterevidence(self) -> None:
        review, selection = sample_review_and_selection()
        packet = build_evidence_packet(review, selection)
        passage = packet["evidence"][0]
        passage.update(relation="direct", stance="contradicts", text="The ranking reversed [7].")
        packet["evidence"].append({**passage, "relation": "contextual", "evidence_id": "E002"})
        index = claim_planner_packet(packet)["direct_passages_for_request"]
        self.assertEqual(index, [{
            "paper_id": passage["paper_id"], "evidence_id": passage["evidence_id"],
            "page": passage["page"], "stance": "contradicts", "text": "The ranking reversed.",
        }])
        plan = {"sections": [{"claims": [{
            "claim_id": "C001", "claim_type": "comparison", "priority": "mandatory",
            "evidence_ids": [passage["evidence_id"]], "counterevidence_ids": ["E002"],
        }]}]}
        linked = required_claim_passages(packet, plan)
        self.assertEqual(linked[0]["passages"], index)
        self.assertEqual(linked[0]["counterevidence"][0]["evidence_id"], "E002")
        self.assertIn(json.dumps(linked, ensure_ascii=False, indent=2), prose_prompt(packet, plan))

    def test_fallback_comparison_prefers_direct_passages_from_distinct_papers(self) -> None:
        review, selection = sample_review_and_selection()
        add_second_direct_paper(review, selection)
        packet = build_evidence_packet(review, selection)
        first, second = packet["evidence"]
        first.update(relation="direct")
        second.update(relation="direct")
        packet["evidence"].insert(0, {**first, "relation": "contextual", "evidence_id": "E003"})
        ids = [first["evidence_id"], second["evidence_id"]]
        packet["comparative_opportunities"][0]["evidence_ids"] = ["E003", *ids]
        comparison = next(c for c in iter_claims(deterministic_claim_plan(packet)) if c["claim_type"] == "comparison")
        self.assertEqual(comparison["evidence_ids"], ids)

    def test_audit_checks_mandatory_comparison_content_in_final_prose(self) -> None:
        plan = {"sections": [{"claims": [
            {"claim_id": "C001", "claim_type": "comparison", "priority": "mandatory"},
            {"claim_id": "C002", "claim_type": "comparison", "priority": "optional"},
        ]}]}
        result = {"issues": [
            {"location": claim_id, "category": "required_comparison_omitted", "message": "Only one outcome is stated."}
            for claim_id in ["C001", "C002"]
        ]}
        with patch("literature.academic_synthesis.run_claude_json", return_value=(result, "test")):
            self.assertEqual(semantic_evidence_audit({}, plan)[0], [])
            issues, _ = semantic_evidence_audit({}, plan, prose={"sections": []})
        self.assertEqual(issues, ["C001 [required_comparison_omitted]: Only one outcome is stated."])

    def test_inferred_theme_may_be_grounded_in_one_paper(self) -> None:
        review, selection = sample_review_and_selection()
        packet = build_evidence_packet(review, selection)
        plan = deterministic_claim_plan(packet)

        result = validate_claim_plan(plan, packet)

        self.assertTrue(result["valid"], result["errors"])
        self.assertEqual(result["plan"]["theme_plan"][0]["coverage_status"], "partial")
        self.assertEqual(result["plan"]["theme_plan"][0]["paper_ids"], ["P001"])

    def test_inferred_theme_without_paper_evidence_is_rejected(self) -> None:
        review, selection = sample_review_and_selection()
        packet = build_evidence_packet(review, selection)
        plan = deterministic_claim_plan(packet)
        plan["theme_plan"][0]["paper_ids"] = []
        plan["theme_plan"][0]["evidence_ids"] = []

        result = validate_claim_plan(plan, packet)

        self.assertFalse(result["valid"])
        self.assertTrue(
            any("not grounded in any selected paper" in error for error in result["errors"])
        )

    def test_single_paper_theme_can_pass_completed_prose_validation(self) -> None:
        review, selection = sample_review_and_selection()
        packet = build_evidence_packet(review, selection)
        plan = deterministic_claim_plan(packet)
        section = plan["sections"][0]
        claim = section["claims"][0]
        prose = {
            "sections": [
                {
                    "title": section["title"],
                    "paragraphs": [
                        {
                            "sentences": [
                                {
                                    "claim_ids": [claim["claim_id"]],
                                    "text": (
                                        "Interaction history can restore task context, "
                                        "although the available evidence is limited to "
                                        "one documented account."
                                    ),
                                }
                            ]
                        }
                    ],
                }
            ]
        }

        result = validate_prose(
            prose,
            plan,
            packet,
            require_synthesis=True,
        )

        self.assertTrue(result["valid"], result["errors"])

    def test_shared_facet_suggests_but_does_not_require_comparison(self) -> None:
        review, selection = sample_review_and_selection()
        review["papers"].append(
            {
                "id": "P003",
                "title": "Persistent Context in Collaborative Systems",
                "authors": ["Jamie Chen"],
                "year": "2024",
                "venue": "CSCW",
                "status": "cite",
                "annotations": [
                    {
                        "annotation_id": "A003",
                        "page": "4",
                        "text": "Persistent context helps collaborators resume interrupted work.",
                    }
                ],
            }
        )
        selection["selected_paper_ids"].append("P003")
        selection["selected_annotation_ids"].append("A003")
        selection["selected_evidence"].append(
            {
                "observation_id": "O003",
                "paper_id": "P003",
                "paper_title": "Persistent Context in Collaborative Systems",
                "content_interpretation": (
                    "Persistent context helps collaborators resume interrupted work."
                ),
                "claim_candidates": [
                    "Persistent context helps collaborators resume interrupted work."
                ],
                "evidence_kinds": ["system_or_approach"],
                "scope_limits": ["The passage concerns interrupted collaborative work."],
                "themes": ["interaction history"],
                "task_relation": "contextual",
                "evidence_refs": [
                    {
                        "annotation_id": "A003",
                        "paper_id": "P003",
                        "page": "4",
                        "text": (
                            "Persistent context helps collaborators resume interrupted work."
                        ),
                        "claim_candidate": (
                            "Persistent context helps collaborators resume interrupted work."
                        ),
                        "evidence_kind": "system_or_approach",
                        "scope_limit": (
                            "The passage concerns interrupted collaborative work."
                        ),
                    }
                ],
            }
        )

        packet = build_evidence_packet(review, selection)
        self.assertEqual(
            packet["comparative_opportunities"][0]["facet"],
            "interaction history",
        )
        no_comparison = {
            "title": "Related Work",
            "sections": [
                {
                    "title": "Persistent Interaction Context",
                    "claims": [
                        {
                            "claim_id": "C001",
                            "text": "Interaction history restores prior task context.",
                            "readback_ids": ["RB001"],
                            "evidence_ids": ["E001"],
                            "claim_type": "synthesis",
                            "certainty": "supported",
                        }
                    ],
                }
            ],
        }
        comparison_plan = deterministic_claim_plan(packet)

        self.assertTrue(validate_claim_plan(no_comparison, packet)["valid"])
        self.assertTrue(validate_claim_plan(comparison_plan, packet)["valid"])
        comparison = comparison_plan["sections"][0]["claims"][0]
        self.assertEqual(comparison["claim_type"], "comparison")
        self.assertEqual(len(comparison["evidence_ids"]), 2)
        self.assertIn("comparative_opportunities", claim_plan_prompt(packet))
        self.assertEqual(
            [
                claim["claim_id"]
                for claim in comparison_plan["sections"][0]["claims"]
            ],
            ["C001", "C002", "C003"],
        )

    def test_contradictory_evidence_requires_limitation_or_comparison_claim(self) -> None:
        review, selection = sample_review_and_selection()
        selection["selected_annotation_ids"].append("A002")
        selection["selected_evidence"][0]["evidence_refs"].append(
            {
                "annotation_id": "A002",
                "paper_id": "P001",
                "page": "8",
                "text": "The retained history did not improve task resumption.",
            }
        )
        selection["selected_evidence"][0]["annotation_task_evidence"] = [
            {
                "annotation_id": "A001",
                "relation": "direct",
                "facet_relations": [
                    {"facet": "interaction history", "relation": "direct"}
                ],
            },
            {
                "annotation_id": "A002",
                "relation": "direct",
                "stance": "contradicts",
                "facet_relations": [
                    {
                        "facet": "interaction history",
                        "relation": "direct",
                        "stance": "contradicts",
                    }
                ],
            },
        ]
        selection["contradiction_groups"] = [
            {
                "facet": "interaction history",
                "support_annotation_ids": ["A001"],
                "contradiction_annotation_ids": ["A002"],
            }
        ]
        packet = build_evidence_packet(review, selection)
        self.assertEqual(packet["case_id"], "literature_review")
        self.assertEqual(packet["schema_version"], "1.0")
        self.assertEqual(packet["case_payload"]["evidence"], packet["evidence"])
        self.assertTrue(packet["provenance"]["common_ground_id"].startswith("CG-"))
        self.assertEqual(packet["evidence"][1]["relation"], "direct")
        self.assertEqual(packet["evidence"][1]["stance"], "contradicts")
        invalid = {
            "title": "Continuity Through Retained Context",
            "sections": [
                {
                    "title": "Task Continuity and Evidence Boundaries",
                    "claims": [
                        {
                            "claim_id": "C001",
                            "text": "Interaction history supports task resumption.",
                            "readback_ids": ["RB001"],
                            "evidence_ids": ["E001", "E002"],
                            "claim_type": "synthesis",
                            "certainty": "supported",
                        }
                    ],
                }
            ],
        }

        invalid_result = validate_claim_plan(invalid, packet)
        invalid["sections"][0]["claims"][0]["claim_type"] = "limitation"
        invalid["sections"][0]["claims"][0]["certainty"] = "qualified"
        valid_result = validate_claim_plan(invalid, packet)

        self.assertFalse(invalid_result["valid"])
        self.assertTrue(
            any("Unaddressed contradictory evidence" in error for error in invalid_result["errors"])
        )
        self.assertTrue(valid_result["valid"])

    def test_writer_prompts_infer_argument_with_flexible_structure(self) -> None:
        review, selection = sample_review_and_selection()
        packet = build_evidence_packet(review, selection)
        plan = {
            "title": "Related Work",
            "sections": [{"title": "Interaction Histories", "claims": []}],
        }

        planner = claim_plan_prompt(packet)
        writer = prose_prompt(packet, plan)

        self.assertIn("do not assume CHI", planner)
        self.assertIn("do not assume CHI", writer)
        self.assertIn("no more than four", " ".join(planner.split()))
        self.assertIn("infer the organizing argument", planner)
        self.assertIn("no sentence must cite multiple papers", " ".join(writer.split()))
        self.assertIn("Let the argument determine paragraph", writer)
        self.assertIn('"sentences"', writer)
        self.assertIn("Attach claim_ids to individual sentences", writer)
        self.assertIn("paper-by-paper", writer)
        self.assertIn("unit of analysis", planner)
        self.assertIn("explanatory objective", writer)
        self.assertIn("communication process", writer)
        self.assertIn("confirmed section structure as a publication contract", writer)
        self.assertIn("silently revise", writer)

    def test_claim_plan_allows_topically_precise_titles(self) -> None:
        review, selection = sample_review_and_selection()
        packet = build_evidence_packet(review, selection)
        plan = deterministic_claim_plan(packet)
        plan["title"] = "Related Work: Interaction History"
        plan["sections"][0]["title"] = "Interaction History"

        result = validate_claim_plan(plan, packet)

        self.assertTrue(result["valid"], result["errors"])

    def test_prose_quality_gate_rejects_generic_fragments_repetition_and_listing(self) -> None:
        review, selection = sample_review_and_selection()
        add_second_direct_paper(review, selection)
        packet = build_evidence_packet(review, selection)
        plan = {
            "title": "Continuity Through Persistent Context",
            "sections": [
                {
                    "title": "Context Across Interrupted Work",
                    "claims": [
                        {
                            "claim_id": "C001",
                            "text": "Retained interaction history restores prior task context.",
                            "readback_ids": ["RB001"],
                            "evidence_ids": ["E001"],
                            "claim_type": "synthesis",
                            "certainty": "supported",
                        },
                        {
                            "claim_id": "C002",
                            "text": "Persistent context supports interrupted collaborative work.",
                            "readback_ids": ["RB002"],
                            "evidence_ids": ["E002"],
                            "claim_type": "synthesis",
                            "certainty": "supported",
                        },
                    ],
                }
            ],
        }
        prose = {
            "sections": [
                {
                    "title": "Context Across Interrupted Work",
                    "paragraphs": [
                        {
                            "sentences": [
                                {
                                    "claim_ids": ["C001"],
                                    "text": "In recent years, retained histories have supported task resumption.",
                                },
                                {
                                    "claim_ids": ["C002"],
                                    "text": "Context supports.",
                                },
                                {
                                    "claim_ids": ["C001"],
                                    "text": "In recent years, retained histories have supported task resumption.",
                                },
                            ]
                        }
                    ],
                }
            ]
        }

        result = validate_prose(
            prose,
            plan,
            packet,
            require_synthesis=True,
        )

        self.assertFalse(result["valid"])
        joined = "\n".join(result["errors"])
        self.assertIn("generic opening", joined)
        self.assertIn("too short", joined)
        self.assertIn("repeat substantially equivalent wording", joined)
        self.assertNotIn("lacks a cross-paper synthesis", joined)

    def test_claim_plan_accepts_descriptive_title_over_eight_words(self) -> None:
        review, selection = sample_review_and_selection()
        packet = build_evidence_packet(review, selection)
        plan = {
            "title": "Related Work",
            "sections": [
                {
                    "title": "Interaction Histories Across Complex Human AI Collaborative Workflows Today",
                    "claims": [
                        {
                            "claim_id": "C001",
                            "text": "Interaction history supports task resumption.",
                            "readback_ids": ["RB001"],
                            "evidence_ids": ["E001"],
                            "claim_type": "synthesis",
                            "certainty": "supported",
                        }
                    ],
                }
            ],
        }

        result = validate_claim_plan(plan, packet)

        self.assertTrue(result["valid"], result["errors"])

    def test_claim_plan_does_not_truncate_long_artifact_title(self) -> None:
        review, selection = sample_review_and_selection()
        long_scope = (
            "interaction history and workflow provenance for continuity, "
            "coordination, and task resumption across human-AI collaboration"
        )
        selection["scope"] = long_scope
        packet = build_evidence_packet(review, selection)
        plan = deterministic_claim_plan(packet)

        result = validate_claim_plan(plan, packet)

        self.assertTrue(result["valid"])
        self.assertEqual(
            result["plan"]["title"],
            "Related Work: Interaction Histories for Task Continuity",
        )
        self.assertNotIn("...", result["plan"]["title"])

    def test_claim_plan_rejects_incomplete_that_clause(self) -> None:
        review, selection = sample_review_and_selection()
        packet = build_evidence_packet(review, selection)
        plan = deterministic_claim_plan(packet)
        plan["sections"][0]["claims"][0]["text"] = (
            "The selected evidence suggests that the combined system. "
            "Nevertheless, the result is limited."
        )

        result = validate_claim_plan(plan, packet)

        self.assertFalse(result["valid"])
        self.assertTrue(
            any("incomplete 'that' clause" in error for error in result["errors"])
        )

    def test_claim_plan_accepts_inflected_verbs_in_that_clause(self) -> None:
        review, selection = sample_review_and_selection()
        packet = build_evidence_packet(review, selection)
        plan = deterministic_claim_plan(packet)
        plan["sections"][0]["claims"][0]["text"] = (
            "The study finds that near misses systematically outperformed near wins "
            "over the following decade."
        )

        result = validate_claim_plan(plan, packet)

        self.assertTrue(result["valid"])

    def test_citation_audit_fails_for_incomplete_claim(self) -> None:
        review, selection = sample_review_and_selection()
        packet = build_evidence_packet(review, selection)
        plan = deterministic_claim_plan(packet)
        plan["sections"][0]["claims"][0]["text"] = (
            "The selected evidence suggests that the combined system."
        )
        prose = {
            "sections": [
                {
                    "title": plan["sections"][0]["title"],
                    "paragraphs": [
                        {
                            "sentences": [
                                {
                                    "claim_ids": ["C001"],
                                    "text": "A combined system is discussed.",
                                }
                            ]
                        }
                    ],
                }
            ]
        }

        audit = citation_audit(prose, plan, packet)

        self.assertEqual(audit["status"], "failed")
        self.assertTrue(any("invalid claim text" in error for error in audit["errors"]))

    def test_temporal_scope_gets_professional_human_ai_heading(self) -> None:
        review, selection = sample_review_and_selection()
        selection["scope"] = (
            "interactive systems and human-AI collaboration since 2020"
        )
        packet = build_evidence_packet(review, selection)

        plan = deterministic_claim_plan(packet)

        self.assertEqual(
            plan["sections"][0]["title"],
            "Roles, Agency, and Evaluation in Collaborative AI",
        )
        self.assertNotIn("Human-Ai", plan["title"])
        self.assertNotIn("Since 2020", plan["title"])

    def test_evidence_packet_contains_only_selected_papers_and_annotations(self) -> None:
        review, selection = sample_review_and_selection()

        packet = build_evidence_packet(review, selection)
        serialized = json.dumps(packet)

        self.assertEqual(
            [paper["paper_id"] for paper in packet["papers"]],
            ["P001"],
        )
        self.assertEqual(
            [evidence["annotation_id"] for evidence in packet["evidence"]],
            ["A001"],
        )
        self.assertEqual(
            packet["semantic_readback"][0]["evidence_ids"],
            ["E001"],
        )
        self.assertEqual(
            packet["evidence"][0]["readback_ids"],
            ["RB001"],
        )
        self.assertEqual(
            packet["evidence"][0]["researcher_comment"],
            "This passage motivates continuity across interrupted work.",
        )
        self.assertNotIn("P002", serialized)
        self.assertNotIn("Programming Agents", serialized)

    def test_bibliography_keeps_cited_unannotated_papers_out_of_prose(self) -> None:
        review, selection = sample_review_and_selection()
        review["papers"].append(
            {
                "id": "P003",
                "title": "Continuity Without Saved Highlights",
                "authors": ["Jamie Chen"],
                "year": "2024",
                "venue": "CSCW",
                "status": "cite",
                "annotations": [],
            }
        )
        selection["eligible_session_paper_ids"] = ["P001", "P002", "P003"]

        result = write_academic_synthesis(
            review,
            selection,
            Path("annotation-boundary.md"),
            provider="deterministic",
        )

        markdown = Path(result["output"]).read_text(encoding="utf-8")
        bibliography = Path(result["bibliography"]).read_text(encoding="utf-8")
        packet = json.loads(Path(result["evidence_packet"]).read_text(encoding="utf-8"))
        self.assertNotIn("Continuity Without Saved Highlights", markdown)
        self.assertIn("Continuity Without Saved Highlights", bibliography)
        self.assertIn("note = {annotated}", bibliography)
        self.assertIn("note = {not annotated}", bibliography)
        self.assertEqual([paper["paper_id"] for paper in packet["papers"]], ["P001"])
        self.assertEqual(
            [paper["paper_id"] for paper in packet["bibliography_papers"]],
            ["P001", "P003"],
        )
        self.assertEqual(packet["bibliography_only_paper_ids"], ["P003"])

    def test_bibliography_keeps_cited_annotated_paper_without_task_match(self) -> None:
        review, selection = sample_review_and_selection()
        review["papers"].append(
            {
                "id": "P003",
                "title": "Annotated Evidence for Another Task",
                "authors": ["Jamie Chen"],
                "year": "2024",
                "venue": "CSCW",
                "status": "cite",
                "annotations": [
                    {
                        "annotation_id": "A003",
                        "page": "4",
                        "text": "This annotation concerns an unrelated task scope.",
                    }
                ],
            }
        )
        selection["included_paper_ids"] = ["P001", "P003"]
        selection["eligible_session_paper_ids"] = ["P001", "P002", "P003"]

        packet = build_evidence_packet(review, selection)

        self.assertEqual([paper["paper_id"] for paper in packet["papers"]], ["P001"])
        self.assertEqual(
            [paper["paper_id"] for paper in packet["bibliography_papers"]],
            ["P001", "P003"],
        )
        self.assertEqual(packet["bibliography_only_paper_ids"], ["P003"])

    def test_non_cite_paper_is_excluded_even_with_selected_evidence(self) -> None:
        review, selection = sample_review_and_selection()
        review["papers"][0]["status"] = "read"

        packet = build_evidence_packet(review, selection)

        self.assertEqual(packet["papers"], [])
        self.assertEqual(packet["bibliography_papers"], [])
        self.assertEqual(packet["evidence"], [])

    def test_claim_validator_rejects_unknown_and_contextual_positive_support(self) -> None:
        review, selection = sample_review_and_selection()
        packet = build_evidence_packet(review, selection)
        packet["evidence"][0]["relation"] = "contextual"
        plan = {
            "title": "Related Work",
            "sections": [
                {
                    "title": "History",
                    "claims": [
                        {
                            "claim_id": "C001",
                            "text": "History directly improves task completion.",
                            "readback_ids": ["RB001"],
                            "evidence_ids": ["E001"],
                            "claim_type": "synthesis",
                        },
                        {
                            "claim_id": "C002",
                            "text": "An unsupported claim.",
                            "readback_ids": ["RB001"],
                            "evidence_ids": ["E999"],
                            "claim_type": "background",
                        },
                    ],
                }
            ],
        }

        result = validate_claim_plan(plan, packet)

        self.assertFalse(result["valid"])
        self.assertTrue(
            any("contextual-only" in error for error in result["errors"])
        )
        self.assertTrue(any("unknown evidence" in error for error in result["errors"]))

    def test_claim_validator_leaves_semantic_entailment_to_llm_audit(self) -> None:
        review, selection = sample_review_and_selection()
        packet = build_evidence_packet(review, selection)
        packet["evidence"][0]["relation"] = "contextual"
        plan = deterministic_claim_plan(packet)
        claim = plan["sections"][0]["claims"][0]
        claim["text"] = (
            "The reported interface may support continuity without requiring "
            "a centralized history store."
        )
        claim["claim_type"] = "background"
        claim["certainty"] = "qualified"

        result = validate_claim_plan(plan, packet)

        self.assertTrue(result["valid"], result["errors"])

    def test_claim_validator_repairs_contextual_wording_and_allows_topical_titles(self) -> None:
        review, selection = sample_review_and_selection()
        add_second_direct_paper(review, selection)
        requested_themes = [
            {
                "theme_id": "UI-001",
                "name": "Visualization User Studies",
                "source_basis": "explicit_user_prompt",
                "priority": "required",
            },
            {
                "theme_id": "UI-002",
                "name": "Study Modalities and Methodologies",
                "source_basis": "explicit_user_prompt",
                "priority": "required",
            },
        ]
        review["requested_synthesis_themes"] = requested_themes
        selection["requested_synthesis_themes"] = requested_themes
        packet = build_evidence_packet(review, selection)
        packet["comparative_opportunities"] = []
        packet["evidence"][0]["relation"] = "contextual"
        plan = {
            "title": "Related Work: Interaction History",
            "theme_plan": [
                {
                    "theme_id": "UI-001",
                    "requested_theme_id": "UI-001",
                    "title": "Visualization User Studies",
                    "relationship": "synthesis",
                    "coverage_status": "partial",
                    "paper_ids": ["P001"],
                    "evidence_ids": ["E001"],
                },
                {
                    "theme_id": "UI-002",
                    "requested_theme_id": "UI-002",
                    "title": "Study Modalities and Methodologies",
                    "relationship": "synthesis",
                    "coverage_status": "partial",
                    "paper_ids": ["P003"],
                    "evidence_ids": ["E002"],
                },
            ],
            "sections": [
                {
                    "theme_id": "UI-001",
                    "title": "Visualization User Studies",
                    "claims": [
                        {
                            "claim_id": "C001",
                            "text": "Interaction history restores task context.",
                            "readback_ids": ["RB001"],
                            "evidence_ids": ["E001"],
                            "claim_type": "background",
                            "certainty": "supported",
                        }
                    ],
                },
                {
                    "theme_id": "UI-002",
                    "title": "Study Modalities and Methodologies",
                    "claims": [
                        {
                            "claim_id": "C002",
                            "text": "Persistent context supports interrupted collaboration.",
                            "readback_ids": ["RB002"],
                            "evidence_ids": ["E002"],
                            "claim_type": "synthesis",
                            "certainty": "supported",
                        }
                    ],
                },
            ],
        }

        result = validate_claim_plan(plan, packet)

        self.assertTrue(result["valid"], result["errors"])
        contextual_claim = result["plan"]["sections"][0]["claims"][0]
        self.assertEqual(contextual_claim["certainty"], "qualified")
        self.assertTrue(
            contextual_claim["text"].startswith("Within the reported setting,")
        )
        self.assertEqual(
            [theme["requested_theme_id"] for theme in result["plan"]["theme_plan"]],
            ["UI-001", "UI-002"],
        )

    def test_claim_plan_repair_can_add_optional_cross_paper_comparison(self) -> None:
        review, selection = sample_review_and_selection()
        add_second_direct_paper(review, selection)
        packet = build_evidence_packet(review, selection)
        plan = deterministic_claim_plan(packet)
        for section in plan["sections"]:
            section["claims"] = [
                claim
                for claim in section.get("claims", [])
                if claim.get("claim_type") != "comparison"
            ]
        plan = attach_argument_plan(plan, packet)

        initial = validate_claim_plan(plan, packet)
        repaired = canonicalize_claim_ids(
            repair_claim_plan(initial["plan"], packet)
        )
        result = validate_claim_plan(repaired, packet)

        self.assertTrue(initial["valid"], initial["errors"])
        self.assertTrue(result["valid"], result["errors"])
        self.assertTrue(
            any(
                claim.get("claim_type") == "comparison"
                for claim in iter_claims(result["plan"])
            )
        )

    def test_claim_plan_repair_recovers_combined_editorial_failures(self) -> None:
        review, selection = sample_review_and_selection()
        add_second_direct_paper(review, selection)
        requested_themes = [
            {"theme_id": "UI-001", "name": "Visualization User Studies"},
            {"theme_id": "UI-002", "name": "Study Modalities and Methodologies"},
        ]
        review["requested_synthesis_themes"] = requested_themes
        selection["requested_synthesis_themes"] = requested_themes
        packet = build_evidence_packet(review, selection)
        packet["evidence"][0]["relation"] = "contextual"
        plan = {
            "title": "Related Work: Interaction History",
            "theme_plan": [
                {
                    "theme_id": "UI-001",
                    "requested_theme_id": "UI-001",
                    "title": "Visualization User Studies",
                    "relationship": "synthesis",
                    "coverage_status": "partial",
                    "paper_ids": ["P001"],
                    "evidence_ids": ["E001"],
                }
            ],
            "sections": [
                {
                    "theme_id": "UI-001",
                    "title": "Visualization User Studies",
                    "claims": [
                        {
                            "claim_id": "C001",
                            "text": "Interaction history restores task context.",
                            "readback_ids": ["RB001"],
                            "evidence_ids": ["E001"],
                            "claim_type": "background",
                            "certainty": "supported",
                        }
                    ],
                },
                {
                    "theme_id": "UI-002",
                    "title": "Study Modalities and Methodologies",
                    "claims": [
                        {
                            "claim_id": "C002",
                            "text": "Persistent context supports interrupted collaboration.",
                            "readback_ids": ["RB002"],
                            "evidence_ids": ["E002"],
                            "claim_type": "synthesis",
                            "certainty": "supported",
                        }
                    ],
                },
            ],
        }

        initial = validate_claim_plan(plan, packet)
        repaired = canonicalize_claim_ids(
            repair_claim_plan(initial["plan"], packet)
        )
        result = validate_claim_plan(repaired, packet)

        self.assertFalse(initial["valid"])
        self.assertTrue(result["valid"], result["errors"])
        self.assertEqual(
            [theme["requested_theme_id"] for theme in result["plan"]["theme_plan"]],
            ["UI-001", "UI-002"],
        )
        self.assertTrue(
            any(
                claim.get("claim_type") == "comparison"
                for claim in iter_claims(result["plan"])
            )
        )

    def test_semantic_audit_only_accepts_three_material_categories(self) -> None:
        review, selection = sample_review_and_selection()
        packet = build_evidence_packet(review, selection)
        plan = deterministic_claim_plan(packet)
        prompt = semantic_evidence_audit_prompt(packet, plan)

        self.assertIn("counterevidence_ignored|claim_not_entailed|internal_audit_language", prompt)
        self.assertNotIn("absence_inference|field_generalization", prompt)
        self.assertIn("Allow legitimate cross-paper synthesis", prompt)
        with patch(
            "literature.academic_synthesis.run_claude_json",
            return_value=(
                {
                    "valid": False,
                    "issues": [
                        {
                            "location": "C001",
                            "category": "field_generalization",
                            "message": "Broader than one paper.",
                        },
                        {
                            "location": "C002",
                            "category": "claim_not_entailed",
                            "message": "The cited passage does not support the claim.",
                        },
                    ],
                },
                "LLM (audit)",
            ),
        ):
            issues, _ = semantic_evidence_audit(packet, plan)

        self.assertEqual(
            issues,
            [
                "C002 [claim_not_entailed]: "
                "The cited passage does not support the claim."
            ],
        )

    def test_prose_validator_rejects_invented_citation_markers(self) -> None:
        plan = {
            "title": "Related Work",
            "sections": [
                {
                    "title": "History",
                    "claims": [
                        {
                            "claim_id": "C001",
                            "text": "History restores context.",
                            "evidence_ids": ["E001"],
                            "claim_type": "synthesis",
                            "certainty": "supported",
                        }
                    ],
                }
            ],
        }
        prose = {
            "sections": [
                {
                    "title": "History",
                    "paragraphs": [
                        {
                            "sentences": [
                                {
                                    "claim_ids": ["C001"],
                                    "text": "History restores context [@invented2025].",
                                }
                            ],
                        }
                    ],
                }
            ]
        }

        result = validate_prose(prose, plan)

        self.assertFalse(result["valid"])
        self.assertTrue(
            any("invented citation markers" in error for error in result["errors"])
        )

    def test_deterministic_writer_emits_audited_claim_citations_and_bibliography(self) -> None:
        review, selection = sample_review_and_selection()
        output = Path("related-work.md")

        result = write_academic_synthesis(
            review,
            selection,
            output,
            provider="deterministic",
        )

        markdown = output.read_text(encoding="utf-8")
        bibliography = Path(result["bibliography"]).read_text(encoding="utf-8")
        annotation_map = Path(result["annotation_evidence_map"]).read_text(
            encoding="utf-8"
        )
        audit = json.loads(Path(result["citation_audit"]).read_text(encoding="utf-8"))
        packet = json.loads(Path(result["evidence_packet"]).read_text(encoding="utf-8"))
        self.assertIn("[@smith2025interaction, p. 7]", markdown)
        self.assertNotIn("## Related Work", markdown.splitlines())
        self.assertIn("## Citation-ready Evidence Outline", markdown)
        self.assertIn("10.1000/example", bibliography)
        self.assertNotIn("Programming Agents", markdown)
        self.assertEqual(audit["status"], "passed")
        self.assertFalse(result["prose_completed"])
        self.assertEqual(result["output_kind"], "citation_ready_outline")
        self.assertEqual(audit["claims"][0]["readback_ids"], ["RB001"])
        self.assertEqual(audit["claims"][0]["annotation_ids"], ["A001"])
        self.assertEqual(packet["papers"][0]["paper_id"], "P001")
        self.assertIn("# Annotation Evidence Map", annotation_map)
        self.assertIn("## Interaction History for Human-AI Work", annotation_map)
        self.assertIn("Location: page 7", annotation_map)
        self.assertIn(
            "Interaction history restores task context.",
            annotation_map,
        )
        self.assertIn(
            "This passage motivates continuity across interrupted work.",
            annotation_map,
        )
        self.assertIn("How the system interpreted this highlight", annotation_map)
        self.assertIn("Where it appears in the output", annotation_map)
        self.assertIn(
            "Final sentence: Interaction history helps users restore prior task context.",
            annotation_map,
        )

    def test_writer_recovery_is_reported_as_audit_warning(self) -> None:
        review, selection = sample_review_and_selection()

        with patch(
            "literature.academic_synthesis.run_claude_json",
            side_effect=[
                (None, "claim planner unavailable"),
                (None, "claim planner retry unavailable"),
                (None, "claim planner retry unavailable"),
                (None, "prose writer unavailable"),
            ],
        ):
            result = write_academic_synthesis(
                review,
                selection,
                Path("recovered-outline.md"),
                provider="llm",
            )

        audit = json.loads(
            Path(result["citation_audit"]).read_text(encoding="utf-8")
        )
        self.assertEqual(audit["status"], "passed_with_warnings")
        self.assertTrue(audit["writer_errors"])
        self.assertTrue(any("Writer recovery" in item for item in audit["warnings"]))

    def test_claim_planner_retries_non_json_before_fallback(self) -> None:
        review, selection = sample_review_and_selection()
        packet = build_evidence_packet(review, selection)
        plan = deterministic_claim_plan(packet)
        claim = plan["sections"][0]["claims"][0]
        prose = {
            "sections": [
                {
                    "title": plan["sections"][0]["title"],
                    "paragraphs": [
                        {
                            "sentences": [
                                {
                                    "claim_ids": [claim["claim_id"]],
                                    "text": "Interaction history restores task context.",
                                }
                            ]
                        }
                    ],
                }
            ]
        }

        with patch(
            "literature.academic_synthesis.run_claude_json",
            side_effect=[
                (None, "LLM returned non-JSON output"),
                (plan, "LLM (test-model)"),
                (prose, "LLM (test-model)"),
            ],
        ) as writer:
            result = write_academic_synthesis(
                review,
                selection,
                Path("retried-related-work.md"),
                provider="llm",
            )

        self.assertEqual(writer.call_count, 3)
        self.assertTrue(result["prose_completed"])

    def test_invalid_planner_claim_uses_local_valid_subset_without_plan_rewrite(
        self,
    ) -> None:
        review, selection = sample_review_and_selection()
        add_second_direct_paper(review, selection)
        packet = build_evidence_packet(review, selection)
        plan = deterministic_claim_plan(packet)
        invalid_claim = next(
            claim for claim in iter_claims(plan) if claim["claim_id"] == "C003"
        )
        invalid_claim["evidence_ids"] = ["E999"]
        retained_claim = next(
            claim for claim in iter_claims(plan) if claim["claim_id"] == "C001"
        )
        prose = {
            "sections": [
                {
                    "title": plan["sections"][0]["title"],
                    "paragraphs": [
                        {
                            "sentences": [
                                {
                                    "claim_ids": [retained_claim["claim_id"]],
                                    "text": retained_claim["text"],
                                }
                            ]
                        }
                    ],
                }
            ]
        }

        with patch(
            "literature.academic_synthesis.run_claude_json",
            side_effect=[
                (plan, "LLM (planner)"),
                (prose, "LLM (writer)"),
            ],
        ) as writer:
            result = write_academic_synthesis(
                review,
                selection,
                Path("local-plan-repair.md"),
                provider="llm",
            )

        self.assertEqual(writer.call_count, 2)
        self.assertTrue(result["prose_completed"])
        self.assertEqual(result["output_kind"], "academic_related_work")

    def test_llm_writer_emits_completed_related_work_prose(self) -> None:
        review, selection = sample_review_and_selection()
        review["papers"].append(
            {
                "id": "P003",
                "title": "Persistent Context in Collaborative Systems",
                "authors": ["Jamie Chen"],
                "year": "2024",
                "venue": "CSCW",
                "status": "cite",
                "annotations": [
                    {
                        "annotation_id": "A003",
                        "page": "4",
                        "text": "Persistent context supports interrupted collaboration.",
                    }
                ],
            }
        )
        selection["selected_paper_ids"].append("P003")
        selection["selected_annotation_ids"].append("A003")
        selection["selected_evidence"].append(
            {
                "observation_id": "O003",
                "paper_id": "P003",
                "paper_title": "Persistent Context in Collaborative Systems",
                "content_interpretation": (
                    "Persistent context supports resumption of interrupted collaboration."
                ),
                "themes": ["interaction history"],
                "task_relation": "direct",
                "evidence_refs": [
                    {
                        "annotation_id": "A003",
                        "paper_id": "P003",
                        "page": "4",
                        "text": "Persistent context supports interrupted collaboration.",
                    }
                ],
            }
        )
        plan = {
            "title": "Continuity Through Persistent Context",
            "sections": [
                {
                    "title": "Context Across Interrupted Work",
                    "claims": [
                        {
                            "claim_id": "C001",
                            "text": (
                                "Retained interaction records and persistent context "
                                "offer complementary support for resuming interrupted work."
                            ),
                            "readback_ids": ["RB001", "RB002"],
                            "evidence_ids": ["E001", "E002"],
                            "claim_type": "comparison",
                            "certainty": "qualified",
                        }
                    ],
                }
            ],
        }
        prose = {
            "sections": [
                {
                    "title": "Context Across Interrupted Work",
                    "paragraphs": [
                        {
                            "sentences": [
                                {
                                    "claim_ids": ["C001"],
                                    "text": (
                                        "Across individual and collaborative settings, "
                                        "retained interaction records and persistent context "
                                        "provide complementary mechanisms for resuming "
                                        "interrupted work."
                                    ),
                                }
                            ],
                        }
                    ],
                }
            ]
        }

        with patch(
            "literature.academic_synthesis.run_claude_json",
            side_effect=[
                (plan, "LLM (test-model)"),
                (prose, "LLM (test-model)"),
            ],
        ):
            result = write_academic_synthesis(
                review,
                selection,
                Path("llm-related-work.md"),
                provider="llm",
            )

        markdown = Path(result["output"]).read_text(encoding="utf-8")
        self.assertIn("## Related Work", markdown.splitlines())
        self.assertNotIn("Writer:", markdown)
        self.assertNotIn("Grounding selection:", markdown)
        self.assertNotIn("Citation audit:", markdown)
        self.assertNotIn("## Evidence Boundaries", markdown)
        self.assertNotIn("Writer: LLM (test-model)", markdown)
        self.assertIn("Across individual and collaborative settings", markdown)
        self.assertIn("[@smith2025interaction, p. 7; @chen2024persistent, p. 4].", markdown)
        self.assertTrue(result["prose_completed"])
        self.assertEqual(result["output_kind"], "academic_related_work")

    def test_semantic_audit_uses_targeted_patch_and_continues_to_prose(self) -> None:
        review, selection = sample_review_and_selection()
        selection["paper_evidence_review"] = [
            {
                "paper_id": "P001",
                "relation": "direct",
                "reason": "The quotation directly supports task-context restoration.",
            }
        ]
        packet = build_evidence_packet(review, selection)
        plan = deterministic_claim_plan(packet)
        claim = plan["sections"][0]["claims"][0]
        repaired_text = "Interaction history restores task context after interruption."
        repair_patch = {
            "claim_updates": [
                {
                    "claim_id": claim["claim_id"],
                    "action": "rewrite",
                    "text": repaired_text,
                    "claim_type": claim["claim_type"],
                    "certainty": claim["certainty"],
                    "priority": claim.get("priority", "mandatory"),
                }
            ],
            "gap_updates": [],
        }
        prose = {
            "sections": [
                {
                    "title": plan["sections"][0]["title"],
                    "paragraphs": [
                        {
                            "sentences": [
                                {
                                    "claim_ids": [claim["claim_id"]],
                                    "text": repaired_text,
                                }
                            ]
                        }
                    ],
                }
            ]
        }

        with (
            patch(
                "literature.academic_synthesis.run_claude_json",
                side_effect=[
                    (plan, "LLM (planner)"),
                    (repair_patch, "LLM (repair)"),
                    (prose, "LLM (writer)"),
                ],
            ) as writer,
            patch(
                "literature.academic_synthesis.semantic_evidence_audit",
                side_effect=[
                    (
                        [
                            f"{claim['claim_id']} [claim_not_entailed]: "
                            "narrow the claim to the reported capability."
                        ],
                        "LLM (audit)",
                    ),
                    ([], "LLM (audit)"),
                    ([], "LLM (audit)"),
                ],
            ) as audit,
        ):
            result = write_academic_synthesis(
                review,
                selection,
                Path("targeted-repair.md"),
                provider="llm",
            )

        self.assertEqual(writer.call_count, 3)
        self.assertEqual(audit.call_count, 3)
        self.assertTrue(result["prose_completed"])
        self.assertIn(
            repaired_text.removesuffix("."),
            Path(result["output"]).read_text(encoding="utf-8"),
        )

    def test_one_failed_claim_does_not_block_the_llm_prose_writer(self) -> None:
        review, selection = sample_review_and_selection()
        add_second_direct_paper(review, selection)
        selection["paper_evidence_review"] = [
            {
                "paper_id": "P001",
                "relation": "direct",
                "reason": "The quotation supports task-context restoration.",
            },
            {
                "paper_id": "P003",
                "relation": "direct",
                "reason": "The quotation supports interrupted collaboration.",
            },
        ]
        packet = build_evidence_packet(review, selection)
        plan = deterministic_claim_plan(packet)
        retained_claim = next(
            claim for claim in iter_claims(plan) if claim["claim_id"] == "C001"
        )
        prose = {
            "sections": [
                {
                    "title": plan["sections"][0]["title"],
                    "paragraphs": [
                        {
                            "sentences": [
                                {
                                    "claim_ids": [retained_claim["claim_id"]],
                                    "text": retained_claim["text"],
                                }
                            ]
                        }
                    ],
                }
            ]
        }

        with (
            patch(
                "literature.academic_synthesis.run_claude_json",
                side_effect=[
                    (plan, "LLM (planner)"),
                    (None, "repair unavailable"),
                    (prose, "LLM (writer)"),
                ],
            ) as writer,
            patch(
                "literature.academic_synthesis.semantic_evidence_audit",
                side_effect=[
                    (
                        [
                            "C003 [claim_not_entailed]: narrow the claim to "
                            "the reported capability."
                        ],
                        "LLM (audit)",
                    ),
                    ([], "LLM (audit)"),
                ],
            ) as audit,
        ):
            result = write_academic_synthesis(
                review,
                selection,
                Path("degraded-related-work.md"),
                provider="llm",
            )

        markdown = Path(result["output"]).read_text(encoding="utf-8")
        citation_audit_data = json.loads(
            Path(result["citation_audit"]).read_text(encoding="utf-8")
        )
        self.assertEqual(writer.call_count, 3)
        self.assertEqual(audit.call_count, 2)
        self.assertTrue(result["prose_completed"])
        self.assertEqual(result["output_kind"], "academic_related_work")
        self.assertIn("## Related Work", markdown)
        self.assertNotIn("Citation-ready Evidence Outline", markdown)
        self.assertTrue(
            any(
                "quarantined C003" in error
                for error in citation_audit_data["writer_errors"]
            )
        )

    def test_semantic_prose_revision_is_not_rejected_by_a_second_llm_audit(
        self,
    ) -> None:
        review, selection = sample_review_and_selection()
        selection["paper_evidence_review"] = [
            {
                "paper_id": "P001",
                "relation": "direct",
                "reason": "The quotation supports task-context restoration.",
            }
        ]
        packet = build_evidence_packet(review, selection)
        plan = deterministic_claim_plan(packet)
        claim = next(iter(iter_claims(plan)))
        initial_prose = {
            "sections": [
                {
                    "title": plan["sections"][0]["title"],
                    "paragraphs": [
                        {
                            "sentences": [
                                {
                                    "claim_ids": [claim["claim_id"]],
                                    "text": (
                                        "Interaction history establishes a universal "
                                        "solution for interrupted work."
                                    ),
                                }
                            ]
                        }
                    ],
                }
            ]
        }
        corrected_prose = {
            "sections": [
                {
                    "title": plan["sections"][0]["title"],
                    "paragraphs": [
                        {
                            "sentences": [
                                {
                                    "claim_ids": [claim["claim_id"]],
                                    "text": "Interaction history restores task context.",
                                }
                            ]
                        }
                    ],
                }
            ]
        }

        with (
            patch(
                "literature.academic_synthesis.run_claude_json",
                side_effect=[
                    (plan, "LLM (planner)"),
                    (initial_prose, "LLM (writer)"),
                    (corrected_prose, "LLM (semantic revision)"),
                ],
            ) as writer,
            patch(
                "literature.academic_synthesis.semantic_evidence_audit",
                side_effect=[
                    ([], "LLM (audit)"),
                    (
                        [
                            f"{claim['claim_id']} [field_generalization]: "
                            "Narrow the sentence to the reported finding."
                        ],
                        "LLM (audit)",
                    ),
                ],
            ) as audit,
        ):
            result = write_academic_synthesis(
                review,
                selection,
                Path("semantic-prose-revision.md"),
                provider="llm",
            )

        markdown = Path(result["output"]).read_text(encoding="utf-8")
        self.assertEqual(writer.call_count, 3)
        self.assertEqual(audit.call_count, 2)
        self.assertTrue(result["prose_completed"])
        self.assertEqual(result["output_kind"], "academic_related_work")
        self.assertIn("Interaction history restores task context", markdown)
        self.assertNotIn("Citation-ready Evidence Outline", markdown)

    def test_llm_writer_revises_until_final_quality_gate_passes(self) -> None:
        review, selection = sample_review_and_selection()
        add_second_direct_paper(review, selection)
        plan = {
            "title": "Continuity Through Persistent Context",
            "sections": [
                {
                    "title": "Context Across Interrupted Work",
                    "claims": [
                        {
                            "claim_id": "C001",
                            "text": (
                                "Retained interaction records and persistent context offer "
                                "complementary support for resuming interrupted work."
                            ),
                            "readback_ids": ["RB001", "RB002"],
                            "evidence_ids": ["E001", "E002"],
                            "claim_type": "comparison",
                            "certainty": "qualified",
                        }
                    ],
                }
            ],
        }
        invalid_prose = {
            "sections": [
                {
                    "title": "Context Across Interrupted Work",
                    "paragraphs": [
                        {
                            "sentences": [
                                {
                                    "claim_ids": ["C001"],
                                    "text": (
                                        "In recent years, retained records and persistent "
                                        "context have supported interrupted work."
                                    ),
                                }
                            ]
                        }
                    ],
                }
            ]
        }
        corrected_prose = {
            "sections": [
                {
                    "title": "Context Across Interrupted Work",
                    "paragraphs": [
                        {
                            "sentences": [
                                {
                                    "claim_ids": ["C001"],
                                    "text": (
                                        "Across individual and collaborative settings, retained "
                                        "interaction records and persistent context provide "
                                        "complementary mechanisms for resuming interrupted work."
                                    ),
                                }
                            ]
                        }
                    ],
                }
            ]
        }

        with patch(
            "literature.academic_synthesis.run_claude_json",
            side_effect=[
                (plan, "LLM (test-model)"),
                (invalid_prose, "LLM (test-model)"),
                (corrected_prose, "LLM (test-model)"),
            ],
        ) as writer:
            result = write_academic_synthesis(
                review,
                selection,
                Path("revised-related-work.md"),
                provider="llm",
            )

        markdown = Path(result["output"]).read_text(encoding="utf-8")
        audit = json.loads(Path(result["citation_audit"]).read_text(encoding="utf-8"))
        self.assertEqual(writer.call_count, 3)
        self.assertTrue(result["prose_completed"])
        self.assertNotIn("In recent years", markdown)
        self.assertIn("Across individual and collaborative settings", markdown)
        self.assertEqual(audit["status"], "passed_with_warnings")
        self.assertTrue(
            any("generic opening" in error for error in audit["writer_errors"])
        )

    def test_submission_profile_writes_apa_latex_docx_and_merged_bibtex(
        self,
    ) -> None:
        review, selection = sample_review_and_selection()
        existing = Path("existing.bib")
        existing.write_text(
            """@article{preferredHistoryKey,
  title = {Interaction History for Human-AI Work},
  author = {Alex Smith},
  year = {2025},
  doi = {10.1000/example},
}
""",
            encoding="utf-8",
        )

        result = write_academic_synthesis(
            review,
            selection,
            Path("submission.md"),
            provider="deterministic",
            citation_style="apa",
            output_formats=["markdown", "latex", "docx"],
            existing_bibliography=existing,
        )

        markdown = Path(result["output"]).read_text(encoding="utf-8")
        latex = Path(result["latex"]).read_text(encoding="utf-8")
        bibliography = Path(result["bibliography"]).read_text(encoding="utf-8")
        csl = json.loads(Path(result["csl_json"]).read_text(encoding="utf-8"))
        self.assertIn("(Smith, 2025, p. 7)", markdown)
        self.assertIn(r"\cite[p.~7]{preferredHistoryKey}", latex)
        self.assertIn("@article{preferredHistoryKey", bibliography)
        self.assertEqual(csl[0]["id"], "preferredHistoryKey")
        self.assertTrue(Path(result["docx"]).exists())

    def test_writer_rejects_incomplete_citation_metadata(self) -> None:
        review, selection = sample_review_and_selection()
        review["papers"][0]["authors"] = []

        with self.assertRaisesRegex(
            ValueError,
            "Citation metadata is incomplete for P001",
        ):
            write_academic_synthesis(
                review,
                selection,
                Path("incomplete.md"),
                provider="deterministic",
            )

    def test_writer_rejects_truncated_author_attribution(self) -> None:
        review, selection = sample_review_and_selection()
        review["papers"][0]["authors"] = ["Alex Smith", "Jamie Lee…"]

        with self.assertRaisesRegex(
            ValueError,
            "truncated authors",
        ):
            write_academic_synthesis(
                review,
                selection,
                Path("truncated.md"),
                provider="deterministic",
            )

    def test_writer_can_continue_with_incomplete_citation_metadata(self) -> None:
        review, selection = sample_review_and_selection()
        review["papers"][0]["authors"] = ["Alex Smith", "Jamie Lee…"]
        selection["allow_incomplete_citation_metadata"] = True

        with tempfile.TemporaryDirectory() as temp_dir:
            result = write_academic_synthesis(
                review,
                selection,
                Path(temp_dir) / "related-work.md",
                provider="deterministic",
            )

            self.assertTrue(Path(result["output"]).is_file())
            self.assertTrue(Path(result["bibliography"]).is_file())

    def test_large_exclusion_history_is_compacted_for_writer_package(self) -> None:
        excluded = [
            {
                "observation_id": f"O-{index}",
                "paper_id": f"P{index % 8:03d}",
                "reason": "outside selected paper range",
            }
            for index in range(1263)
        ]

        compacted = compact_excluded_evidence_for_package(excluded)

        self.assertLessEqual(len(compacted), 120)
        self.assertEqual(sum(item["count"] for item in compacted), 1263)
        self.assertTrue(
            all(item["record_type"] == "excluded_evidence_summary" for item in compacted)
        )

        review, selection = sample_review_and_selection()
        selection["excluded"] = excluded
        packet = build_evidence_packet(review, selection)
        self.assertEqual(
            sum(item["count"] for item in packet["excluded_evidence"]),
            1263,
        )

    def test_writer_rejects_selected_paper_outside_current_session(self) -> None:
        review, selection = sample_review_and_selection()
        review["review_id"] = "R-current"
        selection["review_id"] = "R-current"
        selection["eligible_session_paper_ids"] = ["P009"]

        with self.assertRaisesRegex(
            ValueError,
            "outside the current literature-review session: P001",
        ):
            build_evidence_packet(review, selection)

    def test_arxiv_bibliography_has_preprint_fields_and_stable_key(self) -> None:
        review, selection = sample_review_and_selection()
        paper = review["papers"][0]
        paper.update(
            {
                "authors": ["RA Fabes", "CL Martin"],
                "year": "2026",
                "venue": "arXiv preprint arXiv:2607.04547",
                "url": "https://arxiv.org/pdf/2607.04547",
                "arxiv_id": "2607.04547",
                "item_type": "preprint",
            }
        )

        result = write_academic_synthesis(
            review,
            selection,
            Path("arxiv-related-work.md"),
            provider="deterministic",
        )
        bibliography = Path(result["bibliography"]).read_text(encoding="utf-8")

        self.assertIn("@misc{fabes2026interaction,", bibliography)
        self.assertIn("author = {RA Fabes and CL Martin}", bibliography)
        self.assertIn("year = {2026}", bibliography)
        self.assertIn(
            "howpublished = {arXiv preprint arXiv:2607.04547}",
            bibliography,
        )
        self.assertIn("eprint = {2607.04547}", bibliography)
        self.assertIn("archivePrefix = {arXiv}", bibliography)


if __name__ == "__main__":
    unittest.main()
