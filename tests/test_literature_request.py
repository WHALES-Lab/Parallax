import unittest
from unittest.mock import patch

import cli
from literature.literature_request import clean_literature_scope, normalize_research_spelling, publication_year_range
from literature.literature_review import extract_review_topic, initialize_review, scholar_url, semantic_scholar_url
from core.task_semantics import build_task_frame, rank_query_portfolio


class LiteratureRequestTests(unittest.TestCase):
    def test_discovery_steps_do_not_become_topics_or_queries(self):
        steps = [
            "I want to begin by searching for relevant papers published between 2020 and 2026",
            "I want to start with a search for related papers published between 2020 and 2026",
            "I'd like to start by finding papers published between 2020 and 2026",
            "we plan to begin by identifying relevant studies published between 2020 and 2026",
            "first search for relevant literature published between 2020 and 2026",
            "begin by collecting scholarly articles published between 2020 and 2026",
            "start by looking for research papers published between 2020 and 2026",
            "I want to begin by searching for relevant papers",
        ]
        for separator in (". ", ", ", " and "):
            for step in steps:
                prompt = "I am starting a new literature review about Human-AI collaboration" + separator + step + "."
                with self.subTest(prompt=prompt):
                    frame = build_task_frame(prompt)
                    request = cli.verified_literature_search_request(prompt, frame, {
                        "scope_facets": ["Human-AI collaboration", "begin by searching", "relevant", "related papers", "collecting"],
                        "primary_facets": ["begin by searching"],
                    })
                    self.assertEqual(request["topic"], "Human-AI collaboration")
                    self.assertEqual(extract_review_topic(prompt), "Human-AI collaboration")
                    self.assertEqual(request["scope_facets"], ["human-AI collaboration"])
                    if "2020" in step:
                        self.assertEqual(request["year_range"], {"start": 2020, "end": 2026})
                    with (
                        patch("literature.literature_review.write_review_state"),
                        patch("literature.literature_review.append_review_event"),
                        patch("literature.literature_review.sync_literature_session_log"),
                    ):
                        review = initialize_review(prompt, search_request=request)
                    queries = [item["query"] for item in rank_query_portfolio(frame)] + review["search_queries"]
                    for query in queries:
                        for pollution in ("begin", "searching", "relevant", "collecting", "2020", "2026"):
                            self.assertNotIn(pollution, query.lower())

    def test_discovery_steps_preserve_substantive_search_topics(self):
        for topic in ("search behavior", "relevance ranking", "mixed-initiative interfaces", '"relevant"'):
            for opening in ("I want to start by finding papers about ", "first search for studies on "):
                scope = clean_literature_scope(opening + topic)
                self.assertEqual(scope, topic)
                self.assertTrue(cli._prompt_supports_literature_facet(opening + topic, topic))
        self.assertEqual(
            clean_literature_scope("Human-AI collaboration. I want to begin by searching for papers about explainability"),
            "Human-AI collaboration, explainability",
        )

    def test_publication_filter_paraphrases_keep_only_research_keywords(self):
        cases = [
            ("I want to only focus on papers that are within 2020", 2020, 2020),
            ("I only want to focus on papers published in 2020", 2020, 2020),
            ("I'd like to focus only on studies published during 2020", 2020, 2020),
            ("we would like to consider only papers published in 2020", 2020, 2020),
            ("only include publications from 2020", 2020, 2020),
            ("include only articles published in 2020", 2020, 2020),
            ("please limit the search to papers from 2020", 2020, 2020),
            ("restrict my review to work published between 2020 and 2024", 2020, 2024),
            ("just papers in the year 2020", 2020, 2020),
            ("papers published in 2020 only", 2020, 2020),
            ("I want papers published in 2020", 2020, 2020),
            ("only 2020 papers", 2020, 2020),
            ("2020 publications only", 2020, 2020),
            ("focus on papers ranging from 2020-2026", 2020, 2026),
            ("papers published from 2020 through 2024", 2020, 2024),
            ("publication years: 2020–2024", 2020, 2024),
        ]
        for separator in (", ", ". ", " and "):
            for condition, start, end in cases:
                prompt = "I am starting a literature review about Human-AI collabortoin" + separator + condition + "."
                with self.subTest(prompt=prompt):
                    frame = build_task_frame(prompt)
                    request = cli.verified_literature_search_request(prompt, frame, None)
                    self.assertEqual(request["topic"], "Human-AI collaboration")
                    self.assertEqual(request["scope_facets"], ["human-AI collaboration"])
                    self.assertEqual(request["year_range"], {"start": start, "end": end})
                    self.assertEqual(frame["request"], prompt)
                    # The initial route and search use the same cleaned concepts.
                    for query in rank_query_portfolio(frame):
                        for pollution in ("i want", "only", "2020", "collabortoin", "published"):
                            self.assertNotIn(pollution, query["query"].lower())
                    with (
                        patch("literature.literature_review.write_review_state"),
                        patch("literature.literature_review.append_review_event"),
                        patch("literature.literature_review.sync_literature_session_log"),
                    ):
                        review = initialize_review(prompt, search_request=request)
                    self.assertEqual(review["papers"], [])
                    for query in review["search_queries"]:
                        self.assertNotIn("collabortoin", query)
                        self.assertNotIn("2020", query)
                        self.assertIn(f"as_ylo={start}", scholar_url(query, review["year_range"]))
                        self.assertIn(f"as_yhi={end}", scholar_url(query, review["year_range"]))
                        self.assertIn(f"year={start}-{end}", semantic_scholar_url(query, review["year_range"]))

    def test_year_boundaries_and_relative_windows(self):
        for text, expected in [
            ("papers since 2020", {"start": 2020, "end": 2026}),
            ("papers after 2020", {"start": 2021, "end": 2026}),
            ("papers from 2020 onwards", {"start": 2020, "end": 2026}),
            ("papers in the last 5 years", {"start": 2022, "end": 2026}),
            ("papers within the past 3 years", {"start": 2024, "end": 2026}),
            ("research on the 2020 election", None),
        ]:
            with self.subTest(text=text):
                self.assertEqual(publication_year_range(text, 2026), expected)
        with self.assertRaisesRegex(ValueError, "reversed"):
            publication_year_range("papers between 2026 and 2020", 2026)

    def test_kickoff_forms_and_continuation_are_distinct(self):
        for opening in ("Start literature review", "Please begin a literature review", "I want to do a literature reivew", "We are starting a litearture review", "I'm beginning a literature review"):
            prompt = f"{opening} about Human-AI collaboration, only papers within 2020."
            with self.subTest(prompt=prompt), patch("cli.analyze_literature_project_request_with_claude") as llm:
                result = cli.classify_literature_project_request(prompt, {"topic": "human-AI collaboration"})
                self.assertEqual(result["mode"], "new_project")
                self.assertEqual(result["search_request"]["year_range"], {"start": 2020, "end": 2020})
                llm.assert_not_called()
        continued = cli.classify_literature_project_request(
            "Continue the current review and find more papers within 2020 based on my highlights.",
            {"topic": "human-AI collaboration"},
        )
        self.assertEqual(continued["mode"], "followup")

    def test_topic_refinements_and_unfamiliar_terms_are_preserved(self):
        for topic in ("human-AI collaboration in video games", "interaction history and provenance", "the 2020 election", "human-AI collaboration with QzetaNet"):
            prompt = f"I am starting a literature review about {topic}, only include papers published in 2020."
            request = cli.verified_literature_search_request(prompt, build_task_frame(prompt), None)
            self.assertEqual(request["topic"], topic)
        scope = clean_literature_scope("Human-AI collaboration, I want to focus on mixed-initiative interfaces in video games")
        self.assertIn("mixed-initiative interfaces in video games", scope)
        self.assertNotIn("I want", scope)
        self.assertEqual(normalize_research_spelling('"collabortoin" and QzetaNet'), '"collabortoin" and QzetaNet')

    def test_llm_cannot_restore_conversational_or_year_keywords(self):
        prompt = "I am starting a literature review about Human-AI collabortoin, I want to only focus on papers within 2020."
        result = cli.verified_literature_search_request(prompt, build_task_frame(prompt), {
            "scope_facets": ["human-AI collaboration", "I want to only", "papers within 2020", "blockchain"],
            "year_range": {"start": 2020, "end": 2026},
        })
        self.assertEqual(result["scope_facets"], ["human-AI collaboration"])
        self.assertEqual(result["year_range"], {"start": 2020, "end": 2020})
        self.assertIn("blockchain", result["rejected_llm_facets"])

    def test_reported_prompt_routes_to_new_review_with_or_without_old_session(self):
        prompt = "I am starting a literature review about Human-AI collabortoin, I want to only focus on papers that are within 2020."
        for old_review in (None, {"topic": "human-AI collaboration", "papers": [{"paper_id": "P015"}]}):
            with (
                self.subTest(active_review=bool(old_review)),
                patch("cli.read_review_state", return_value=old_review),
                patch("cli.read_active_gephi_session", return_value=None),
                patch("cli.read_gephi_session", return_value=None),
                patch("cli.analyze_case_domain_with_claude", return_value=(None, "disabled")),
                patch("cli.record_semantic_route_decision"),
                patch("cli.interactive_available", return_value=True),
                patch("cli.choose_action", return_value="continue"),
                patch("cli.command_literature_review") as start,
                patch("cli.command_literature_followup") as followup,
                patch("cli.literature_action_for_prompt") as stale_action,
            ):
                cli.handle_natural_prompt({"events": [], "decisions": [], "route_decisions": []}, prompt)
            start.assert_called_once()
            self.assertEqual(start.call_args.kwargs["request_analysis"]["year_range"], {"start": 2020, "end": 2020})
            followup.assert_not_called()
            stale_action.assert_not_called()


if __name__ == "__main__":
    unittest.main()
