import asyncio
import time
import unittest
from unittest.mock import AsyncMock, Mock, patch

import requests

from app.services import bounded_research
from app.services import research_runtime
from app.services.research_runtime import (
    DEEP_TIME_LIMIT_SECONDS,
    QUICK_TIME_LIMIT_SECONDS,
    build_research_report,
    run_bounded_thread,
)


class FakeCollection:
    def __init__(self):
        self.updates = []

    async def update_one(self, query, update):
        self.updates.append(update["$set"])


class FakeDatabase:
    def __init__(self):
        self.collection = FakeCollection()

    def __getitem__(self, _name):
        return self.collection


class BoundedResearchTests(unittest.IsolatedAsyncioTestCase):
    async def test_thread_stage_returns_at_its_timeout(self):
        def slow_stage():
            time.sleep(0.1)
            return ["late"]

        started = time.monotonic()
        result = await run_bounded_thread(slow_stage, timeout=0.01)

        self.assertIsNone(result)
        self.assertLess(time.monotonic() - started, 0.08)

    def test_gemini_tries_fast_model_first_without_putting_key_in_url(self):
        unavailable = Mock()
        unavailable.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=Mock(status_code=503)
        )
        successful = Mock()
        successful.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": "Generated summary"}]}}]
        }

        with (
            patch.object(research_runtime.settings, "GOOGLE_API_KEY", "test-api-key"),
            patch.object(research_runtime.settings, "GEMINI_MODEL", "gemini-3.5-flash"),
            patch.object(research_runtime.requests, "post", side_effect=[unavailable, successful]) as post,
        ):
            result = research_runtime._call_gemini("Prompt", timeout=10)

        self.assertEqual(result, "Generated summary")
        self.assertEqual(post.call_count, 2)
        first_call, fallback_call = post.call_args_list
        self.assertIn("gemini-3.5-flash-lite:generateContent", first_call.args[0])
        self.assertIn("gemini-3.5-flash:generateContent", fallback_call.args[0])
        self.assertGreaterEqual(first_call.kwargs["timeout"], 8)
        self.assertEqual(first_call.kwargs["headers"]["x-goog-api-key"], "test-api-key")
        self.assertNotIn("test-api-key", first_call.args[0])
        self.assertNotIn("params", first_call.kwargs)

    async def test_quick_mode_persists_concise_results_and_duration(self):
        database = FakeDatabase()
        papers = [{
            "title": "Source-backed paper",
            "abstract": "A concise source abstract.",
            "source": "Semantic Scholar",
            "year": 2025,
            "citations": 12,
            "url": "https://example.org/paper",
        }]
        ranked_papers = [{
            **papers[0],
            "rank": 1,
            "_score": 0.85,
            "_relevance_score": 0.9,
            "_citation_score": 0.6,
            "_recency_score": 0.8,
            "_authority_score": 1.0,
            "ranking": {
                "final_score": 0.85,
                "relevance": 0.9,
                "citation": 0.6,
                "recency": 0.8,
                "authority": 1.0,
            },
        }]
        web_pages = [{
            "title": "Source-backed web page",
            "snippet": "A concise web source.",
            "url": "https://example.org/page",
            "score": 0.8,
        }]

        with (
            patch.object(bounded_research, "get_database", return_value=database),
            patch.object(bounded_research, "_fetch_semantic_scholar", return_value=papers),
            patch.object(bounded_research, "_fetch_tavily_multi", return_value=web_pages) as tavily_search,
            patch.object(bounded_research, "rank_papers", return_value=ranked_papers),
            patch.object(bounded_research, "rank_web_results", return_value=web_pages),
            patch.object(
                bounded_research,
                "create_concise_report",
                new=AsyncMock(return_value=(
                    "## 2. Executive Summary\nClear summary.\n"
                    "## 3. Evidence-Based Findings\nOne supported finding [S1].\n"
                    "## 6. Research Gaps and Limitations\nLimited evidence.\n"
                    "## 7. Final Conclusion\nThe evidence supports a cautious conclusion.",
                    None,
                )),
            ),
            patch.object(bounded_research.settings, "TAVILY_API_KEY", "test-key"),
        ):
            await bounded_research.run_quick_research_task("quick-id", "research topic")

        result = database.collection.updates[-1]
        self.assertEqual(result["status"], "completed")
        self.assertIn("## 2. Executive Summary", result["results"])
        self.assertIn("- Candidate papers scored: 1;", result["results"])
        self.assertIn("[S1](https://example.org/paper)", result["results"])
        self.assertNotIn("Ranked Candidate Papers", result["results"])
        self.assertNotIn("Academic Research Deep Dive", result["results"])
        self.assertNotIn("Complete Source Registry", result["results"])
        self.assertEqual(result["ranking_model_info"]["total_candidates"], 1)
        self.assertEqual(result["ranking_model_info"]["total_evaluated"], 1)
        self.assertEqual(result["ranking_model_info"]["scoring_status"], "available")
        self.assertLess(result["duration_seconds"], QUICK_TIME_LIMIT_SECONDS)
        self.assertEqual(result["mode"], "quick")
        tavily_search.assert_called_once_with("research topic", 10, False)

    async def test_deep_mode_persists_results_within_its_time_budget(self):
        database = FakeDatabase()
        paper = {
            "title": "Deep source",
            "abstract": "Evidence from the abstract.",
            "source": "Semantic Scholar",
            "year": 2025,
            "citations": 8,
            "url": "https://example.org/paper",
        }
        ranked_paper = {
            **paper,
            "rank": 1,
            "_score": 0.8,
            "_relevance_score": 0.8,
            "_citation_score": 0.5,
            "_recency_score": 0.7,
            "_authority_score": 1.0,
            "ranking": {
                "final_score": 0.8,
                "relevance": 0.8,
                "citation": 0.5,
                "recency": 0.7,
                "authority": 1.0,
            },
        }
        pages = [{
            "title": f"Web evidence {index}",
            "snippet": "Evidence from a web result.",
            "url": f"https://example.org/page/{index}",
            "score": 0.7,
        } for index in range(12)]

        with (
            patch.object(bounded_research, "get_database", return_value=database),
            patch.object(bounded_research, "_fetch_semantic_scholar", return_value=[paper]),
            patch.object(bounded_research, "_fetch_arxiv", return_value=[]),
            patch.object(bounded_research, "_fetch_tavily_multi", return_value=pages) as tavily_search,
            patch.object(bounded_research, "rank_papers", return_value=[ranked_paper]),
            patch.object(bounded_research, "rank_web_results", return_value=pages[:10]),
            patch.object(
                bounded_research,
                "_fetch_web_page",
                side_effect=lambda url, *_args: {
                    "url": url,
                    "content": "Fetched evidence.",
                    "success": True,
                },
            ),
            patch.object(
                bounded_research,
                "create_concise_report",
                new=AsyncMock(return_value=(
                    "## 2. Executive Summary\nDeep summary.\n"
                    "## 3. Evidence-Based Findings\nOne supported finding [S1].\n"
                    "## 6. Research Gaps and Limitations\nLimited evidence.\n"
                    "## 7. Final Conclusion\nThe evidence supports a cautious conclusion.",
                    None,
                )),
            ),
            patch.object(bounded_research.settings, "TAVILY_API_KEY", "test-key"),
        ):
            await bounded_research.run_deep_research_task("deep-id", "research topic")

        result = database.collection.updates[-1]
        self.assertEqual(result["status"], "completed")
        self.assertNotIn("Ranked Candidate Papers", result["results"])
        self.assertIn("## 4. Research Gaps and Limitations", result["results"])
        self.assertIn("## 5. Final Conclusion", result["results"])
        self.assertIn("- Web search results retained: 10.", result["results"])
        self.assertIn("- Full-page fetches: 10 successful, 0 unsuccessful.", result["results"])
        self.assertEqual(result["mode"], "deep")
        self.assertLess(result["duration_seconds"], DEEP_TIME_LIMIT_SECONDS)
        tavily_search.assert_called_once_with("research topic", 10, True)

    async def test_quick_mode_reports_no_sources_and_missing_tavily(self):
        database = FakeDatabase()

        with (
            patch.object(bounded_research, "get_database", return_value=database),
            patch.object(bounded_research, "_fetch_semantic_scholar", return_value=[]),
            patch.object(bounded_research, "_fetch_tavily_multi", return_value=[]),
            patch.object(
                bounded_research,
                "create_concise_report",
                new=AsyncMock(return_value=("No sources", None)),
            ),
            patch.object(bounded_research.settings, "TAVILY_API_KEY", ""),
        ):
            await bounded_research.run_quick_research_task("empty-id", "research topic")

        result = database.collection.updates[-1]
        self.assertEqual(result["status"], "failed")
        self.assertIn("No sources were retrieved", result["results"])
        self.assertIn("Semantic Scholar did not return usable papers.", result["summary_note"])
        self.assertIn("Tavily is not configured", result["summary_note"])

    async def test_ranking_timeout_marks_scores_unavailable(self):
        async def timeout(*_args, **_kwargs):
            return None

        with patch.object(bounded_research, "run_bounded_thread", side_effect=timeout):
            ranked_papers, ranked_web, scores_available, paper_scores_available = await bounded_research._rank_sources(
                "topic",
                [{"title": "Source", "citations": 4}],
                [],
                time.monotonic() + 10,
                paper_limit=2,
                web_limit=2,
            )

        self.assertEqual(ranked_papers, [{"title": "Source", "citations": 4}])
        self.assertEqual(ranked_web, [])
        self.assertFalse(scores_available)
        self.assertFalse(paper_scores_available)

    async def test_quick_ranking_reserves_cold_start_time_for_paper_model(self):
        stage_timeouts = {}

        async def ranking_stage(function, *_args, timeout):
            stage_timeouts[function.__name__] = timeout
            return []

        with patch.object(bounded_research, "run_bounded_thread", side_effect=ranking_stage):
            await bounded_research._rank_sources(
                "topic",
                [{"title": "Paper"}],
                [{"title": "Web page"}],
                time.monotonic() + QUICK_TIME_LIMIT_SECONDS,
                paper_limit=25,
                web_limit=5,
            )

        self.assertGreaterEqual(stage_timeouts["rank_papers"], 24)
        self.assertEqual(stage_timeouts["rank_web_results"], 5)

    def test_report_omits_rankings_and_links_inline_source_citations(self):
        papers = [{"title": f"Paper {index}", "source": "Semantic Scholar"} for index in range(12)]
        papers[0]["url"] = "https://example.org/paper/0"

        report = build_research_report(
            topic="Test topic",
            narrative=(
                "## 2. Executive Summary\nShort summary.\n"
                "## 3. Evidence-Based Findings\nOne finding [S1].\n"
                "## 6. Research Gaps and Limitations\nLimited sample.\n"
                "## 7. Final Conclusion\nEvidence is limited."
            ),
            papers=papers,
            web_pages=[],
            mode="deep",
            ranking_info={
                "total_evaluated": 12,
                "paper_scoring_status": "available",
            },
        )

        self.assertIn("- Candidate papers scored: 12;", report)
        self.assertIn("[S1](https://example.org/paper/0)", report)
        self.assertNotIn("Ranked Candidate Papers", report)
        self.assertNotIn("Academic Research Deep Dive", report)
        self.assertNotIn("Complete Source Registry", report)
        self.assertIn("## 4. Research Gaps and Limitations", report)
        self.assertIn("## 5. Final Conclusion", report)
        self.assertIn("Citation metadata: 0 of 12 academic papers", report)

    def test_report_does_not_claim_unavailable_scores_are_ranked(self):
        report = build_research_report(
            topic="Test topic",
            narrative="## 2. Executive Summary\nNo synthesis.\n## 3. Evidence-Based Findings\nNo findings.",
            papers=[{"title": "Unscored candidate", "source": "arXiv"}],
            web_pages=[],
            mode="quick",
            ranking_info={
                "total_candidates": 1,
                "total_evaluated": 0,
                "paper_scoring_status": "unavailable",
            },
        )

        self.assertIn("Candidate papers retrieved: 1; model scoring was unavailable.", report)
        self.assertIn("## 4. Research Gaps and Limitations", report)
        self.assertIn("## 5. Final Conclusion", report)
        self.assertNotIn("Ranked Candidate Papers", report)


if __name__ == "__main__":
    unittest.main()
