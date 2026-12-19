import math
import unittest
from unittest.mock import patch

from app.services import ranker


class FixedCrossEncoder:
    def predict(self, pairs):
        return [2.0, -2.0][:len(pairs)]


class RelevanceScoreTests(unittest.TestCase):
    def test_sigmoid_scores_are_stable_across_candidate_sets(self):
        with patch.object(ranker, "_load_model", return_value=FixedCrossEncoder()):
            score_alone = ranker.relevance_scores("query", ["relevant"])[0]
            scores_together = ranker.relevance_scores("query", ["relevant", "unrelated"])

        self.assertAlmostEqual(score_alone, 1 / (1 + math.exp(-2)))
        self.assertAlmostEqual(scores_together[0], score_alone)
        self.assertLess(scores_together[1], scores_together[0])

    def test_missing_metadata_is_excluded_and_remaining_weights_are_normalized(self):
        papers = [
            {"title": "No metadata", "abstract": "text", "year": None, "citations": None, "source": "arXiv"},
            {"title": "Complete metadata", "abstract": "text", "year": 2024, "citations": 10, "source": "journal"},
        ]
        with patch.object(ranker, "relevance_scores", return_value=([0.8, 0.6], [1.4, 0.4])):
            ranked = ranker.rank_papers("query", papers)

        missing = next(paper for paper in ranked if paper["title"] == "No metadata")
        self.assertIsNone(missing["ranking"]["citation"])
        self.assertIsNone(missing["ranking"]["recency"])
        self.assertEqual(missing["ranking"]["weights"]["citation"], 0)
        self.assertEqual(missing["ranking"]["weights"]["recency"], 0)
        self.assertAlmostEqual(sum(missing["ranking"]["weights"].values()), 1)

    def test_citation_scores_distinguish_missing_zero_and_positive_counts(self):
        papers = [
            {"title": "Missing", "abstract": "text", "citations": None, "source": "journal"},
            {"title": "Zero", "abstract": "text", "citations": 0, "source": "journal"},
            {"title": "One", "abstract": "text", "citations": 1, "source": "journal"},
            {"title": "Nine", "abstract": "text", "citations": 9, "source": "journal"},
            {"title": "Invalid", "abstract": "text", "citations": "unknown", "source": "journal"},
        ]
        with patch.object(
            ranker,
            "relevance_scores",
            return_value=([0.5] * len(papers), [0.0] * len(papers)),
        ):
            ranked = ranker.rank_papers("query", papers)

        by_title = {paper["title"]: paper for paper in ranked}
        self.assertIsNone(by_title["Missing"]["ranking"]["citation"])
        self.assertIsNone(by_title["Invalid"]["ranking"]["citation"])
        self.assertEqual(by_title["Zero"]["ranking"]["citation"], 0.0)
        self.assertAlmostEqual(
            by_title["One"]["ranking"]["citation"],
            math.log(2) / math.log(10),
            places=3,
        )
        self.assertEqual(by_title["Nine"]["ranking"]["citation"], 1.0)

    def test_web_ranking_returns_top_ten_without_inventing_metadata(self):
        pages = [
            {"title": f"Page {index}", "url": f"https://example.org/{index}", "snippet": "evidence"}
            for index in range(12)
        ]
        with patch.object(
            ranker,
            "relevance_scores",
            return_value=([0.6] * len(pages), [0.4] * len(pages)),
        ):
            ranked = ranker.rank_web_results("query", pages, top_k=10)

        self.assertEqual(len(ranked), 10)
        self.assertIsNone(ranked[0]["ranking"]["citation"])
        self.assertIsNone(ranked[0]["ranking"]["recency"])
        self.assertNotIn("citations", ranked[0])
        self.assertAlmostEqual(sum(ranked[0]["ranking"]["weights"].values()), 1)

    def test_authority_uses_source_host_not_a_path_keyword(self):
        self.assertEqual(ranker.authority_score("https://arxiv.org/abs/1234"), 0.75)
        self.assertEqual(ranker.authority_score("https://example.org/journal/article"), 0.60)
        self.assertEqual(ranker.authority_score("https://nature.com/articles/example"), 1.00)


if __name__ == "__main__":
    unittest.main()
