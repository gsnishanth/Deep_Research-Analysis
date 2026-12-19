import unittest
from unittest.mock import patch

from app.services import deep_research_agent


class TavilyResultShapeTests(unittest.TestCase):
    def test_dictionary_response_results_are_deduplicated_and_keep_source_metadata(self):
        response = {
            "results": [
                {
                    "url": "https://example.org/paper",
                    "title": "Research page",
                    "content": "Relevant findings",
                    "score": 0.9,
                    "published_date": "2025-03-04",
                }
            ]
        }

        with patch.object(deep_research_agent.settings, "TAVILY_API_KEY", "test-key"), patch.object(
            deep_research_agent,
            "TavilySearch",
            return_value=type("FakeTavily", (), {"invoke": lambda self, query: response})(),
        ):
            results = deep_research_agent._fetch_tavily_multi("research topic")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["url"], "https://example.org/paper")
        self.assertEqual(results[0]["year"], "2025")
        self.assertEqual(results[0]["published_date"], "2025-03-04")


if __name__ == "__main__":
    unittest.main()
