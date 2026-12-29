#!/usr/bin/env python3
"""Run repository tests with a machine-readable progress stream."""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
import traceback
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


COMMON_TEST_MODULES = (
    "test_bootstrap",
    "test_cli_input_box",
    "test_cli_cleanup",
    "test_common_ground",
    "test_decision_verification",
    "test_episode_segmentation",
    "test_evidence_adjudication",
    "test_evidence_package",
    "test_grounding_pipeline",
    "test_interaction_events",
    "test_local_llm",
    "test_platform_runtime",
    "test_semantic_observations",
    "test_session_logs",
    "test_smart_help",
    "test_task_semantics",
    "test_terminal_figures",
)

LITERATURE_TEST_MODULES = (
    "test_academic_synthesis",
    "test_annotation_context",
    "test_browser_literature_queue",
    "test_browser_recent_paper",
    "test_citation_metadata",
    "test_citation_outputs",
    "test_literature_corpus",
    "test_literature_grounding",
    "test_literature_request",
    "test_literature_sessions",
    "test_literature_user_study_scale",
    "test_literature_walkthrough",
    "test_pdf_recovery",
    "test_synthesis_flexible_structure",
    "test_synthesis_reconciliation",
    "test_web_cleanup",
    "test_zotero_collection_membership",
    "test_zotero_portability",
    "test_zotero_renamed_collection",
)

GEPHI_TEST_MODULES = (
    "test_gephi_cases",
    "test_gephi_comparison",
    "test_gephi_grounding",
    "test_gephi_layout_transfer",
    "test_gephi_natural_intents",
    "test_gephi_portability",
    "test_gephi_selection_output",
    "test_gephi_transfer_charts",
    "test_prepare_datasets",
    "test_university_patent_dataset",
)


# Bootstrap uses a deliberately small workflow smoke suite. The full module
# lists above remain available for development and CI regression runs.
COMMON_SETUP_TESTS = (
    "test_bootstrap.BootstrapTests.test_install_and_verify_pipeline_succeeds_on_all_supported_platforms",
    "test_bootstrap.BootstrapTests.test_case_flags_keep_workflows_independent",
    "test_bootstrap.BootstrapTests.test_virtual_environment_python_is_platform_specific",
    "test_bootstrap.BootstrapTests.test_dotenv_parser_and_placeholder_detection",
    "test_bootstrap.BootstrapTests.test_python_commands_are_valid_for_powershell_and_posix",
    "test_bootstrap.BootstrapTests.test_cached_dependencies_skip_reinstallation_after_import_check",
    "test_cli_input_box.CliInputBoxTests.test_enter_submits_input",
    "test_cli_input_box.CliInputBoxTests.test_shift_enter_inserts_newline_for_supported_terminal_protocols",
    "test_evidence_package.EvidencePackageTests.test_common_envelope_preserves_case_payload_and_provenance",
    "test_local_llm.ClaudeClientTests.test_llm_ssl_context_loads_certifi_and_optional_custom_ca",
    "test_platform_runtime.PlatformRuntimeTests.test_platform_names_are_normalized",
)

LITERATURE_SETUP_TESTS = (
    "test_bootstrap.BootstrapTests.test_playwright_verification_launches_persistent_observed_browser",
    "test_bootstrap.BootstrapTests.test_literature_setup_requires_normal_chrome_without_testing_browser_fallback",
    "test_bootstrap.BootstrapTests.test_verify_accepts_current_zotero_bridge_that_activates_on_launch",
    "test_bootstrap.BootstrapTests.test_current_zotero_bridge_skips_reinstallation",
    "test_bootstrap.BootstrapTests.test_zotero_bridge_bound_to_old_project_is_reinstalled",
    "test_platform_runtime.PlatformRuntimeTests.test_windows_zotero_discovery_and_launch_use_executable_path",
    "test_local_llm.ClaudeClientTests.test_annotation_color_semantics_accepts_natural_language",
    "test_local_llm.ClaudeClientTests.test_literature_organization_parses_complex_natural_language",
    "test_browser_literature_queue.BrowserLiteratureQueueTests.test_import_button_is_a_reversible_queue_toggle",
    "test_browser_literature_queue.BrowserLiteratureQueueTests.test_observed_browser_prefers_installed_chrome_with_dedicated_profile",
    "test_browser_literature_queue.BrowserLiteratureQueueTests.test_final_queue_reuses_pdf_url_observed_in_live_browser",
    "test_pdf_recovery.PdfRecoveryTests.test_pdf_filename_removes_windows_illegal_characters",
    "test_pdf_recovery.PdfRecoveryTests.test_downloader_accepts_pdf_signature",
    "test_zotero_collection_membership.ZoteroCollectionMembershipTests.test_pdf_import_request_contains_collection_and_metadata",
    "test_zotero_collection_membership.ZoteroCollectionMembershipTests.test_bridge_version_check_requires_collection_support",
    "test_zotero_collection_membership.ZoteroCollectionMembershipTests.test_current_bridge_bound_to_another_project_is_not_ready",
    "test_literature_sessions.LiteratureSessionLifecycleTests.test_windows_pdf_batch_completes_zotero_import_lifecycle",
    "test_literature_sessions.LiteratureSessionLifecycleTests.test_zotero_cite_tag_sets_citation_preference",
    "test_literature_sessions.LiteratureSessionLifecycleTests.test_browser_pdf_preparation_persists_pending_zotero_batch",
    "test_literature_sessions.LiteratureSessionLifecycleTests.test_zotero_import_wait_recovers_full_thirteen_paper_batch_from_database",
    "test_literature_grounding.GroundingSelectionTests.test_next_step_recommends_synthesis_from_current_search_cite_evidence",
    "test_literature_grounding.GroundingSelectionTests.test_synthesis_plan_separates_citation_range_from_direct_evidence",
    "test_literature_grounding.GroundingSelectionTests.test_paper_evidence_review_wraps_without_omitting_reason",
    "test_literature_grounding.GroundingSelectionTests.test_natural_language_variants_trigger_literature_synthesis",
    "test_literature_grounding.GroundingSelectionTests.test_next_step_intent_accepts_equivalent_english_phrasings",
    "test_literature_grounding.GroundingSelectionTests.test_next_step_variants_dispatch_recommendation",
    "test_literature_grounding.GroundingSelectionTests.test_natural_language_variants_identify_existing_synthesis_revision",
    "test_literature_grounding.GroundingSelectionTests.test_annotation_quote_and_comment_have_separate_evidence_roles",
    "test_literature_corpus.LiteratureCorpusTests.test_natural_folder_request_and_explicit_path_are_detected",
    "test_literature_corpus.LiteratureCorpusTests.test_corpus_first_citation_range_only_keeps_annotated_papers",
    "test_literature_corpus.LiteratureCorpusTests.test_large_ready_corpus_offers_synthesis_before_structure",
    "test_literature_corpus.LiteratureCorpusTests.test_confirmed_citation_range_immediately_offers_synthesis",
    "test_academic_synthesis.AcademicSynthesisTests.test_argument_plan_preserves_user_theme_and_bounds_inferred_gap",
    "test_academic_synthesis.AcademicSynthesisTests.test_confirmed_section_structure_is_a_plan_and_prose_contract",
    "test_academic_synthesis.AcademicSynthesisTests.test_semantic_audit_only_accepts_three_material_categories",
)

GEPHI_SETUP_TESTS = (
    "test_bootstrap.BootstrapTests.test_java_version_parser_accepts_java_and_javac_output",
    "test_bootstrap.BootstrapTests.test_gephi_bridge_paths_are_both_required",
    "test_bootstrap.BootstrapTests.test_gephi_bridge_version_reads_module_manifest",
    "test_bootstrap.BootstrapTests.test_current_gephi_bridge_and_source_skip_rebuild",
    "test_platform_runtime.PlatformRuntimeTests.test_linux_launch_uses_discovered_executable_and_arguments",
    "test_gephi_portability.GephiPortabilityTests.test_bridge_installation_status_requires_current_enabled_module",
    "test_gephi_portability.GephiPortabilityTests.test_gephi_api_compatibility_accepts_supported_visualization_module",
    "test_gephi_portability.GephiPortabilityTests.test_windows_installation_and_profile_are_discovered",
    "test_gephi_cases.GephiCaseTests.test_registered_case_uses_top_half_percent_sample",
    "test_gephi_cases.GephiCaseTests.test_natural_language_dispatch_opens_registered_target",
    "test_gephi_cases.GephiCaseTests.test_same_modifications_resolves_university_b_transfer_target",
    "test_gephi_cases.GephiCaseTests.test_compare_resolves_both_registered_datasets",
    "test_gephi_grounding.GephiGroundingTests.test_highest_degree_selection_executes_verified_bridge_command",
    "test_gephi_grounding.GephiGroundingTests.test_gephi_fallback_answers_from_selected_node_attributes",
    "test_gephi_grounding.GephiGroundingTests.test_selected_cluster_top_cpc_groups_are_filtered_and_ranked_deterministically",
    "test_gephi_grounding.GephiGroundingTests.test_grounding_selection_prefers_focused_subgraph",
    "test_gephi_grounding.GephiGroundingTests.test_transfer_plan_uses_previous_distinct_dataset_and_excludes_node_state",
    "test_gephi_grounding.GephiGroundingTests.test_linux_gephi_launcher_passes_session_bridge_and_graph",
    "test_gephi_grounding.GephiLiveLifecycleTests.test_layout_plan_validates_forceatlas_parameters_and_limits",
    "test_gephi_grounding.GephiLiveLifecycleTests.test_modularity_coloring_paraphrases_share_one_compound_plan",
    "test_gephi_grounding.GephiLiveLifecycleTests.test_node_size_and_display_requests_build_executable_plans",
    "test_gephi_grounding.GephiLiveLifecycleTests.test_clicked_focus_becomes_a_single_node_selection_observation",
    "test_gephi_grounding.GephiLiveLifecycleTests.test_native_cluster_selection_supersedes_clicked_focus",
    "test_gephi_grounding.GephiLiveLifecycleTests.test_active_gephi_dispatches_every_action_family_to_its_executor",
    "test_gephi_grounding.GephiLiveLifecycleTests.test_active_gephi_action_preempts_existing_literature_review",
    "test_gephi_grounding.GephiLiveLifecycleTests.test_highest_degree_action_selects_node_without_llm_analysis",
    "test_gephi_grounding.GephiLiveLifecycleTests.test_cli_analysis_uses_captured_node_fallback_when_llm_ssl_fails",
)


def test_modules_for_case(case: str) -> tuple[str, ...]:
    if case == "literature":
        return COMMON_TEST_MODULES + LITERATURE_TEST_MODULES
    if case == "gephi":
        return COMMON_TEST_MODULES + GEPHI_TEST_MODULES
    if case == "all":
        return ()
    raise ValueError(f"Unsupported test case: {case}")


def setup_tests_for_case(case: str) -> tuple[str, ...]:
    if case == "literature":
        return COMMON_SETUP_TESTS + LITERATURE_SETUP_TESTS
    if case == "gephi":
        return COMMON_SETUP_TESTS + GEPHI_SETUP_TESTS
    if case == "all":
        return COMMON_SETUP_TESTS + LITERATURE_SETUP_TESTS + GEPHI_SETUP_TESTS
    raise ValueError(f"Unsupported test case: {case}")


def load_test_suite(case: str, profile: str = "full") -> unittest.TestSuite:
    loader = unittest.defaultTestLoader
    if profile == "setup":
        return loader.loadTestsFromNames([f"tests.{name}" for name in setup_tests_for_case(case)])
    if profile != "full":
        raise ValueError(f"Unsupported test profile: {profile}")
    modules = test_modules_for_case(case)
    if modules:
        return loader.loadTestsFromNames([f"tests.{name}" for name in modules])
    return loader.discover(
        str(PROJECT_ROOT / "tests"),
        pattern="test*.py",
        top_level_dir=str(PROJECT_ROOT),
    )


class ProgressResult(unittest.TextTestResult):
    def __init__(self, *args, protocol, total: int, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.protocol = protocol
        self.total = total

    def stopTest(self, test: unittest.case.TestCase) -> None:
        super().stopTest(test)
        self.protocol.write(f"TEST_PROGRESS {self.testsRun} {self.total}\n")
        self.protocol.flush()


class ProgressRunner(unittest.TextTestRunner):
    def __init__(self, *args, protocol, total: int, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.protocol = protocol
        self.total = total

    def _makeResult(self) -> ProgressResult:
        return ProgressResult(
            self.stream,
            self.descriptions,
            self.verbosity,
            protocol=self.protocol,
            total=self.total,
        )


def emit_result(protocol, payload: dict[str, object]) -> None:
    protocol.write("TEST_RESULT " + json.dumps(payload, ensure_ascii=True) + "\n")
    protocol.flush()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case",
        choices=("all", "literature", "gephi"),
        default="all",
        help="Run the complete suite or only tests relevant to one workflow.",
    )
    parser.add_argument(
        "--profile",
        choices=("setup", "full"),
        default="full",
        help="Run the fast bootstrap smoke suite or the full regression suite.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    protocol = sys.stdout
    captured_output = io.StringIO()
    sys.stdout = captured_output
    sys.stderr = captured_output
    started = time.monotonic()
    try:
        suite = load_test_suite(args.case, args.profile)
        total = suite.countTestCases()
        protocol.write(f"TEST_TOTAL {total}\n")
        protocol.flush()
        result_output = io.StringIO()
        result = ProgressRunner(
            stream=result_output,
            verbosity=0,
            protocol=protocol,
            total=total,
            buffer=True,
        ).run(suite)
        elapsed = time.monotonic() - started
        payload: dict[str, object] = {
            "status": "ok" if result.wasSuccessful() else "failed",
            "case": args.case,
            "profile": args.profile,
            "count": result.testsRun,
            "seconds": round(elapsed, 3),
        }
        if not result.wasSuccessful():
            payload["details"] = result_output.getvalue().strip()
            captured = captured_output.getvalue().strip()
            if captured:
                payload["captured_output"] = captured[-20000:]
        emit_result(protocol, payload)
        return 0 if result.wasSuccessful() else 1
    except BaseException:
        emit_result(
            protocol,
            {
                "status": "failed",
                "count": 0,
                "seconds": round(time.monotonic() - started, 3),
                "details": traceback.format_exc(),
            },
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
