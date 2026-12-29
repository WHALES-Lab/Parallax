import io
import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from core.local_llm import (
    DEFAULT_ANTHROPIC_MODEL,
    analyze_annotation_color_semantics_with_claude,
    analyze_corpus_task_framing_with_claude,
    analyze_case_domain_with_claude,
    analyze_project_brief_for_literature_with_claude,
    analyze_literature_project_request_with_claude,
    analyze_literature_organization_with_claude,
    analyze_literature_search_scope_with_claude,
    answer_gephi_question_with_claude,
    claude_generate,
    claude_generate_messages,
    llm_ssl_context,
    load_project_env,
    plan_gephi_actions_with_llm,
)


class FakeResponse:
    def __init__(self, payload: dict):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


class ClaudeClientTests(unittest.TestCase):
    def test_llm_ssl_context_loads_certifi_and_optional_custom_ca(self) -> None:
        context = unittest.mock.Mock()
        with (
            patch("core.local_llm.ssl.create_default_context", return_value=context),
            patch("core.local_llm.certifi.where", return_value="/certifi/cacert.pem"),
            patch.dict(
                os.environ,
                {"SSL_CERT_FILE": "/organization/root-ca.pem"},
                clear=False,
            ),
        ):
            result = llm_ssl_context()

        self.assertIs(result, context)
        self.assertEqual(
            context.load_verify_locations.call_args_list,
            [
                unittest.mock.call(cafile="/certifi/cacert.pem"),
                unittest.mock.call(cafile="/organization/root-ca.pem"),
            ],
        )

    def test_annotation_color_semantics_accepts_natural_language(self) -> None:
        payload = {
            "meanings": [
                {"color": "#ffd400", "meaning": "central findings"},
                {"color": "#ff6666", "meaning": "limitations"},
            ]
        }
        with patch(
            "core.local_llm.claude_generate",
            return_value=(json.dumps(payload), "LLM (test)"),
        ):
            meanings, source = analyze_annotation_color_semantics_with_claude(
                "I use yellow for the main results, while red flags weaknesses.",
                {"#ffd400": "yellow (#ffd400)", "#ff6666": "red (#ff6666)"},
            )

        self.assertEqual(
            meanings,
            {"#ffd400": "central findings", "#ff6666": "limitations"},
        )
        self.assertEqual(source, "LLM (test)")

    def test_literature_organization_parses_complex_natural_language(self) -> None:
        payload = {
            "sections": [
                {
                    "title": "Measuring Funding Impact",
                    "focus": "Synthesize multidimensional measures before discussing prediction.",
                    "paper_ids": ["P001", "P002", "invented"],
                },
                {
                    "title": "Predicting Future Outcomes",
                    "focus": "Compare predictive approaches and their evidence limits.",
                    "paper_ids": ["P002", "P003"],
                },
                {
                    "title": "Interactive Science Policy Tools",
                    "focus": "Position interactive analysis after measurement and prediction.",
                    "paper_ids": ["P003"],
                },
            ],
            "rationale": "The sections progress from measurement to prediction and use.",
            "confidence": 0.92,
        }
        papers = [
            {"id": "P001", "title": "Measuring scientific impact"},
            {"id": "P002", "title": "Forecasting grant outcomes"},
            {"id": "P003", "title": "Interactive policy analytics"},
        ]
        with patch(
            "core.local_llm.claude_generate",
            return_value=(json.dumps(payload), "LLM (test)"),
        ) as generate:
            plan, source = analyze_literature_organization_with_claude(
                "Begin with measurement, then compare prediction, and finish with tools.",
                papers,
            )

        self.assertEqual(
            [section["title"] for section in plan["sections"]],
            [
                "Measuring Funding Impact",
                "Predicting Future Outcomes",
                "Interactive Science Policy Tools",
            ],
        )
        self.assertEqual(plan["sections"][0]["paper_ids"], ["P001", "P002"])
        self.assertEqual(plan["unassigned_paper_ids"], [])
        self.assertEqual(source, "LLM (test)")
        prompt = generate.call_args.args[0]
        self.assertIn("Researcher instructions", prompt)
        self.assertIn("P003", prompt)
        self.assertIn("Follow the researcher's requested themes, ordering", prompt)

    def test_literature_organization_discards_sections_without_supported_papers(self) -> None:
        payload = {
            "sections": [
                {
                    "title": "Grounded Theme",
                    "focus": "Use the supplied paper evidence.",
                    "paper_ids": ["P001"],
                },
                {
                    "title": "Unsupported Theme",
                    "focus": "This section cites only an unavailable paper.",
                    "paper_ids": ["invented"],
                },
                {
                    "title": "Second Grounded Theme",
                    "focus": "Use the second supplied paper.",
                    "paper_ids": ["P002"],
                },
            ],
            "rationale": "Keep only evidence-backed sections.",
            "confidence": 0.8,
        }
        papers = [
            {"id": "P001", "title": "Paper one"},
            {"id": "P002", "title": "Paper two"},
        ]
        with patch(
            "core.local_llm.claude_generate",
            return_value=(json.dumps(payload), "LLM (test)"),
        ):
            plan, _ = analyze_literature_organization_with_claude(
                "Organize the supported evidence.",
                papers,
            )

        self.assertEqual(
            [section["title"] for section in plan["sections"]],
            ["Grounded Theme", "Second Grounded Theme"],
        )

    def test_gephi_action_planner_filters_operations_through_allowlist(self) -> None:
        payload = {
            "target_scope": "whole_graph",
            "selected_operation_ids": [
                "run_modularity",
                "invent_communities",
                "apply_node_partition_color",
            ],
            "goal_summary": "Detect communities and color the nodes.",
            "confidence": 0.93,
            "rationale": "Community coloring requires a modularity partition.",
        }
        catalog = [
            {"operation_id": "run_modularity", "executable": True},
            {"operation_id": "apply_node_partition_color", "executable": True},
            {"operation_id": "export_graph", "executable": False},
        ]
        with patch(
            "core.local_llm.claude_generate",
            return_value=(json.dumps(payload), "LLM (test)"),
        ):
            result, source = plan_gephi_actions_with_llm(
                "Find communities and show each one in a different color.",
                catalog,
                {"node_attributes": []},
            )

        self.assertEqual(
            result["selected_operation_ids"],
            ["run_modularity", "apply_node_partition_color"],
        )
        self.assertEqual(result["target_scope"], "whole_graph")
        self.assertEqual(source, "LLM (test)")

    def test_grounded_gephi_answer_uses_structured_readback(self) -> None:
        response = {
            "answer": "Alpha is connected to two captured neighbors.",
            "evidence_used": ["latest_selection.selected_nodes"],
            "limitations": ["No publication metadata was captured."],
            "confidence": 0.88,
        }
        with patch(
            "core.local_llm.claude_generate",
            return_value=(json.dumps(response), "Claude (test)"),
        ) as generate:
            answer, source = answer_gephi_question_with_claude(
                "Tell me about the node I just clicked.",
                {
                    "latest_selection": {
                        "kind": "single_node",
                        "selected_nodes": [{"label": "Alpha"}],
                    }
                },
            )

        self.assertEqual(answer["confidence"], 0.88)
        self.assertEqual(source, "Claude (test)")
        prompt = generate.call_args.args[0]
        self.assertIn("latest selection is authoritative", prompt)
        self.assertIn("task-relevant historical Gephi sessions", prompt)
        self.assertIn("at most 350 words", prompt)
        self.assertIn("Treat metric names as labels, not definitions", prompt)
        self.assertIn("Do not use outside domain knowledge", prompt)
        self.assertIn('"label": "Alpha"', prompt)
        self.assertEqual(generate.call_args.kwargs["num_predict"], 1400)

    def test_grounded_gephi_answer_removes_duplicate_compatibility_aliases(self) -> None:
        response = {
            "answer": "The comparison is grounded in both graph summaries.",
            "evidence_used": ["case_payload.cross_session_evidence"],
            "limitations": [],
            "confidence": 0.8,
        }
        packet = {
            "case_id": "gephi",
            "cross_session_evidence": {"marker": "legacy-duplicate"},
            "case_payload": {
                "cross_session_evidence": {"marker": "canonical-evidence"}
            },
        }
        with patch(
            "core.local_llm.claude_generate",
            return_value=(json.dumps(response), "LLM (test)"),
        ) as generate:
            answer_gephi_question_with_claude("Compare the graphs.", packet)

        prompt = generate.call_args.args[0]
        self.assertIn("canonical-evidence", prompt)
        self.assertNotIn("legacy-duplicate", prompt)

    def test_grounded_gephi_answer_retries_invalid_structured_output_once(self) -> None:
        valid = {
            "answer": "University A has the higher captured density.",
            "evidence_used": ["case_payload.cross_session_evidence"],
            "limitations": [],
            "confidence": 0.8,
        }
        with patch(
            "core.local_llm.claude_generate",
            side_effect=[("not-json", "LLM (test)"), (json.dumps(valid), "LLM (test)")],
        ) as generate:
            answer, source = answer_gephi_question_with_claude(
                "Compare the two graphs.",
                {"case_payload": {"cross_session_evidence": []}},
            )

        self.assertEqual(answer["answer"], valid["answer"])
        self.assertEqual(generate.call_count, 2)
        self.assertIn("format retry", source)

    def test_grounded_gephi_answer_rewrites_unsupported_interpretation(self) -> None:
        overclaim = {
            "answer": "University B is more fragmented than University A.",
            "evidence_used": ["community_count"],
            "limitations": [],
            "confidence": 0.8,
        }
        bounded = {
            "answer": "University B has 9 recorded communities; University A has 6.",
            "evidence_used": ["community_count"],
            "limitations": ["Community counts alone do not establish fragmentation."],
            "confidence": 0.8,
        }
        with patch(
            "core.local_llm.claude_generate",
            side_effect=[
                (json.dumps(overclaim), "LLM (test)"),
                (json.dumps(bounded), "LLM (test)"),
            ],
        ) as generate:
            answer, source = answer_gephi_question_with_claude(
                "Compare community counts.",
                {
                    "case_payload": {
                        "cross_session_evidence": [
                            {"dataset": "University A", "community_count": 6},
                            {"dataset": "University B", "community_count": 9},
                        ]
                    }
                },
            )

        self.assertEqual(answer["answer"], bounded["answer"])
        self.assertEqual(generate.call_count, 2)
        self.assertIn("evidence-boundary retry", source)

    def test_literature_search_scope_validates_structured_result(self) -> None:
        payload = {
            "scope_facets": [
                "interaction systems",
                "workflow provenance",
                "continuity",
                "coordination",
                "task resumption",
                "human-AI collaboration",
            ],
            "primary_facets": ["interaction systems", "workflow provenance"],
            "confidence": 0.94,
            "rationale": "The concepts are explicitly stated in the request.",
        }
        with patch(
            "core.local_llm.claude_generate",
            return_value=(json.dumps(payload), "Claude (test)"),
        ):
            result, source = analyze_literature_search_scope_with_claude(
                "Find papers about interaction systems and workflow provenance.",
                deterministic_scope={
                    "scope_facets": ["interaction systems", "workflow provenance"]
                },
            )

        self.assertEqual(result["primary_facets"], ["interaction systems", "workflow provenance"])
        self.assertEqual(result["confidence"], 0.94)
        self.assertEqual(source, "Claude (test)")

    def test_corpus_task_framing_keeps_pitch_separate_from_findings(self) -> None:
        payload = {
            "literature_scope": ["AI for visualization", "visual data exploration"],
            "proposed_gaps": [
                "Existing AI-for-VIS tools may provide limited support for dynamic, open-ended scientific exploration."
            ],
            "current_contribution": {
                "artifact": "visual data exploration tool",
                "capabilities": [
                    "support dynamic scientific exploration",
                    "support continuous reformulation of analytical directions",
                ],
                "statement": "We aim to build a visual data exploration tool.",
            },
            "requested_themes": [],
            "confidence": 0.95,
            "rationale": "The pitch explicitly separates prior work from the proposed tool.",
        }
        with patch(
            "core.local_llm.claude_generate",
            return_value=(json.dumps(payload), "Claude (test)"),
        ):
            result, _ = analyze_corpus_task_framing_with_claude(
                "We aim to build a new visual data exploration tool that solves the current limitation.",
                folder_path="literature_papers",
            )

        self.assertEqual(
            result["current_contribution"]["artifact"],
            "visual data exploration tool",
        )
        self.assertEqual(
            result["current_contribution"]["epistemic_status"],
            "proposed_contribution",
        )
        self.assertEqual(len(result["proposed_gaps"]), 1)

    def test_literature_project_boundary_validates_structured_result(self) -> None:
        payload = {
            "mode": "new_project",
            "confidence": 0.91,
            "rationale": "The request introduces an independent research objective.",
            "scope_facets": ["human-AI interaction", "multi-agent systems"],
            "recency_requested": True,
        }
        with patch(
            "core.local_llm.claude_generate",
            return_value=(json.dumps(payload), "Claude (test)"),
        ):
            result, source = analyze_literature_project_request_with_claude(
                "Find papers about interaction history.",
                active_review_summary={
                    "review_id": "R-existing",
                    "topic": "workflow provenance",
                },
            )

        self.assertEqual(result["mode"], "new_project")
        self.assertEqual(result["confidence"], 0.91)
        self.assertEqual(
            result["scope_facets"],
            ["human-AI interaction", "multi-agent systems"],
        )
        self.assertTrue(result["recency_requested"])
        self.assertEqual(source, "Claude (test)")

    def test_case_router_validates_structured_claude_result(self) -> None:
        payload = {
            "domain": "literature_review",
            "intent": "discover",
            "confidence": 0.92,
            "rationale": "The user is introducing a research topic.",
        }
        with patch(
            "core.local_llm.claude_generate",
            return_value=(json.dumps(payload), "Claude (test)"),
        ):
            result, source = analyze_case_domain_with_claude(
                "I am looking for something about interaction history",
                state_summary={"gephi_session_available": True},
            )

        self.assertEqual(result["domain"], "literature_review")
        self.assertEqual(result["intent"], "discover")
        self.assertEqual(result["confidence"], 0.92)
        self.assertEqual(source, "Claude (test)")

    def test_case_router_keeps_workflow_classification_separate_from_evidence_gaps(self) -> None:
        payload = {
            "domain": "gephi",
            "intent": "analyze",
            "confidence": 0.9,
            "rationale": "The request compares graph selections.",
        }
        with patch(
            "core.local_llm.claude_generate",
            return_value=(json.dumps(payload), "LLM (test)"),
        ) as generate:
            result, _ = analyze_case_domain_with_claude(
                "Compare selected clusters from University A and University B",
                state_summary={"active_dataset": "University A"},
            )

        self.assertEqual(result["domain"], "gephi")
        prompt = generate.call_args.args[0]
        self.assertIn("missing comparison dataset", prompt)

    def test_project_brief_classifier_validates_structured_result(self) -> None:
        payload = {
            "is_project_brief": True,
            "literature_review_relevant": True,
            "summary": "A project about preserving interaction history across human-AI workflows.",
            "literature_scope": "interaction history and continuity in human-AI workflows",
            "scope_facets": ["interaction history", "human-AI workflows"],
            "confidence": 0.94,
            "rationale": "The user describes a coherent research project without requesting search.",
        }
        with patch(
            "core.local_llm.claude_generate",
            return_value=(json.dumps(payload), "Claude (test)"),
        ):
            result, source = analyze_project_brief_for_literature_with_claude(
                "We are designing a project about interaction history in human-AI workflows."
            )

        self.assertTrue(result["is_project_brief"])
        self.assertTrue(result["literature_review_relevant"])
        self.assertEqual(
            result["scope_facets"],
            ["interaction history", "human-AI workflows"],
        )
        self.assertEqual(result["confidence"], 0.94)
        self.assertEqual(source, "Claude (test)")

    def test_project_env_does_not_override_process_environment(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            env_path = Path(temp_dir) / ".env"
            env_path.write_text(
                "ANTHROPIC_API_KEY=file-key\n"
                "TEST_CLAUDE_SETTING=from-file\n",
                encoding="utf-8",
            )
            with patch.dict(
                os.environ,
                {"ANTHROPIC_API_KEY": "process-key"},
                clear=False,
            ):
                os.environ.pop("TEST_CLAUDE_SETTING", None)
                load_project_env(env_path)
                self.assertEqual(
                    os.environ["ANTHROPIC_API_KEY"],
                    "process-key",
                )
                self.assertEqual(
                    os.environ["TEST_CLAUDE_SETTING"],
                    "from-file",
                )
                os.environ.pop("TEST_CLAUDE_SETTING", None)

    def test_missing_key_returns_fallback_without_network(self) -> None:
        with patch.dict(
            os.environ,
            {"ANTHROPIC_API_KEY": ""},
            clear=False,
        ), patch("urllib.request.urlopen") as urlopen:
            text, source = claude_generate("hello")

        self.assertIsNone(text)
        self.assertIn("ANTHROPIC_API_KEY", source)
        urlopen.assert_not_called()

    def test_messages_request_uses_sonnet_46_and_parses_text(self) -> None:
        response = {
            "model": DEFAULT_ANTHROPIC_MODEL,
            "content": [
                {
                    "type": "text",
                    "text": '{"intent":"comparison"}',
                }
            ],
            "stop_reason": "end_turn",
        }
        with patch.dict(
            os.environ,
            {
                "ANTHROPIC_API_KEY": "test-secret-key",
                "ANTHROPIC_MODEL": DEFAULT_ANTHROPIC_MODEL,
                "ANTHROPIC_BASE_URL": "https://api.anthropic.com",
            },
            clear=False,
        ), patch(
            "urllib.request.urlopen",
            return_value=FakeResponse(response),
        ) as urlopen:
            text, source = claude_generate(
                "Classify this task.",
                json_mode=True,
                temperature=0.0,
                num_predict=350,
            )

        self.assertEqual(text, '{"intent":"comparison"}')
        self.assertEqual(source, f"LLM ({DEFAULT_ANTHROPIC_MODEL})")
        request = urlopen.call_args.args[0]
        self.assertIn("context", urlopen.call_args.kwargs)
        self.assertEqual(
            request.full_url,
            "https://api.anthropic.com/v1/messages",
        )
        headers = {key.lower(): value for key, value in request.header_items()}
        self.assertEqual(headers["x-api-key"], "test-secret-key")
        self.assertEqual(headers["anthropic-version"], "2023-06-01")
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(payload["model"], DEFAULT_ANTHROPIC_MODEL)
        self.assertEqual(payload["max_tokens"], 350)
        self.assertIn(
            "Return one valid JSON object only",
            payload["messages"][0]["content"],
        )

    def test_messages_request_can_enable_claude_web_search(self) -> None:
        response = {
            "model": DEFAULT_ANTHROPIC_MODEL,
            "content": [{"type": "text", "text": '{"web_candidates":[]}'}],
            "stop_reason": "end_turn",
        }
        tool = {
            "type": "web_search_20250305",
            "name": "web_search",
            "max_uses": 3,
        }
        with patch.dict(
            os.environ,
            {"ANTHROPIC_API_KEY": "test-secret-key"},
            clear=False,
        ), patch(
            "urllib.request.urlopen",
            return_value=FakeResponse(response),
        ) as urlopen:
            text, _source = claude_generate(
                "Find a paper PDF.",
                json_mode=True,
                tools=[tool],
            )

        request = urlopen.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(text, '{"web_candidates":[]}')
        self.assertEqual(payload["tools"], [tool])

    def test_multi_turn_messages_preserve_writer_conversation(self) -> None:
        response = {
            "model": DEFAULT_ANTHROPIC_MODEL,
            "content": [{"type": "text", "text": '{"revision":"ok"}'}],
            "stop_reason": "end_turn",
        }
        messages = [
            {"role": "user", "content": "Write the grounded section."},
            {"role": "assistant", "content": "Original grounded prose."},
            {"role": "user", "content": "Shorten only the opening."},
        ]
        with patch.dict(
            os.environ,
            {"ANTHROPIC_API_KEY": "test-secret-key"},
            clear=False,
        ), patch(
            "urllib.request.urlopen",
            return_value=FakeResponse(response),
        ) as urlopen:
            text, _source = claude_generate_messages(
                messages,
                system="Remain evidence bounded.",
                json_mode=True,
            )

        self.assertEqual(text, '{"revision":"ok"}')
        payload = json.loads(urlopen.call_args.args[0].data.decode("utf-8"))
        self.assertEqual(payload["system"], "Remain evidence bounded.")
        self.assertEqual(
            [message["role"] for message in payload["messages"]],
            ["user", "assistant", "user"],
        )
        self.assertIn("Original grounded prose", payload["messages"][1]["content"])
        self.assertIn(
            "Return one valid JSON object only",
            payload["messages"][2]["content"],
        )

    def test_http_error_does_not_echo_api_key(self) -> None:
        error = urllib.error.HTTPError(
            "https://api.anthropic.com/v1/messages",
            401,
            "Unauthorized",
            {},
            io.BytesIO(
                json.dumps(
                    {"error": {"message": "invalid x-api-key"}}
                ).encode("utf-8")
            ),
        )
        self.addCleanup(error.close)
        with patch.dict(
            os.environ,
            {"ANTHROPIC_API_KEY": "do-not-print-this-key"},
            clear=False,
        ), patch("urllib.request.urlopen", side_effect=error):
            text, source = claude_generate("hello")

        self.assertIsNone(text)
        self.assertIn("HTTP 401", source)
        self.assertNotIn("do-not-print-this-key", source)

    def test_wrapped_timeout_is_not_retried(self) -> None:
        error = urllib.error.URLError(TimeoutError("timed out"))
        with patch.dict(
            os.environ,
            {"ANTHROPIC_API_KEY": "test-secret-key"},
            clear=False,
        ), patch("urllib.request.urlopen", side_effect=error) as urlopen:
            text, source = claude_generate("hello", timeout=1)

        self.assertIsNone(text)
        self.assertEqual(source, "LLM request timed out")
        self.assertEqual(urlopen.call_count, 1)


if __name__ == "__main__":
    unittest.main()
