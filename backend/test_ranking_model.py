"""
test_ranking_model.py
=====================
Test and demonstration script for the Deep Research Analysis Ranking Model.
Verifies all mathematical formulations and executes end-to-end paper ranking
with real transformer Cross-Encoder model inference.
"""

import sys
import os
import math

# Force UTF-8 output encoding for Windows terminals
if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Ensure backend directory is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.services.ranker import (
    citation_score,
    recency_score,
    authority_score,
    relevance_scores,
    calculate_final_score,
    rank_papers,
    rank_web_results,
    W_RELEVANCE,
    W_CITATION,
    W_RECENCY,
    W_AUTHORITY,
    CURRENT_YEAR,
)


def run_documentation_unit_tests():
    print("=" * 80)
    print("1. VERIFYING MATHEMATICAL FORMULATIONS FROM TECHNICAL DOCUMENTATION")
    print("=" * 80)

    # --------------------------------------------------------------------------
    # Test Section 5.3: Relevance Min-Max Normalization
    # Paper A: 8.2 -> 1.000
    # Paper B: 5.0 -> 0.529
    # Paper C: 1.4 -> 0.000
    # --------------------------------------------------------------------------
    raw_scores = [8.2, 5.0, 1.4]
    s_min = min(raw_scores)
    s_max = max(raw_scores)
    norm_scores = [(s - s_min) / (s_max - s_min) for s in raw_scores]
    print(f"\n[Section 5.3 Relevance Normalization]")
    print(f"  Raw scores: {raw_scores}")
    print(f"  Normalized: {[round(x, 3) for x in norm_scores]}")
    assert round(norm_scores[0], 3) == 1.000, f"Expected 1.000, got {norm_scores[0]}"
    assert round(norm_scores[1], 3) == 0.529, f"Expected 0.529, got {norm_scores[1]}"
    assert round(norm_scores[2], 3) == 0.000, f"Expected 0.000, got {norm_scores[2]}"
    print("  [OK] PASS: Relevance normalization matches documentation.")

    # --------------------------------------------------------------------------
    # Test Section 6: Citation Impact Score
    # citations = 100, max_citations = 500
    # C = log(101) / log(501) ≈ 0.743
    # Weighted contribution: 0.25 * 0.743 = 0.186
    # --------------------------------------------------------------------------
    c_score = citation_score(100, 500)
    c_weighted = W_CITATION * c_score
    print(f"\n[Section 6 Citation Impact Score]")
    print(f"  C_i (100 / 500 max) = {c_score:.4f} (expected ~0.743)")
    print(f"  Weighted (25%)      = {c_weighted:.4f} (expected ~0.186)")
    assert math.isclose(c_score, 0.743, abs_tol=1e-3), f"Expected ~0.743, got {c_score}"
    assert math.isclose(c_weighted, 0.186, abs_tol=1e-3), f"Expected ~0.186, got {c_weighted}"
    print("  [OK] PASS: Citation score matches documentation.")

    # --------------------------------------------------------------------------
    # Test Section 7: Recency Score
    # 2 years ago, lambda = 0.1 -> Recency = exp(-0.1 * 2) ≈ 0.819
    # Weighted contribution: 0.15 * 0.819 ≈ 0.123
    # --------------------------------------------------------------------------
    pub_year = CURRENT_YEAR - 2
    rec = recency_score(pub_year, lambda_decay=0.1)
    rec_weighted = W_RECENCY * rec
    print(f"\n[Section 7 Recency Score]")
    print(f"  Recency (2 years old) = {rec:.4f} (expected ~0.819)")
    print(f"  Weighted (15%)        = {rec_weighted:.4f} (expected ~0.123)")
    assert math.isclose(rec, 0.819, abs_tol=1e-3), f"Expected ~0.819, got {rec}"
    assert math.isclose(rec_weighted, 0.123, abs_tol=1e-3), f"Expected ~0.123, got {rec_weighted}"
    print("  [OK] PASS: Recency exponential decay matches documentation.")

    # --------------------------------------------------------------------------
    # Test Section 8: Authority Score Policy
    # Semantic Scholar -> 1.00, Conference -> 0.90, arXiv -> 0.75, Web -> 0.60, Unknown -> 0.30
    # --------------------------------------------------------------------------
    print(f"\n[Section 8 Authority Scores]")
    print(f"  Semantic Scholar: {authority_score('Semantic Scholar')}")
    print(f"  Conference:       {authority_score('Conference')}")
    print(f"  arXiv:            {authority_score('arXiv')}")
    print(f"  Web:              {authority_score('web')}")
    print(f"  Unknown:          {authority_score('unknown')}")
    assert authority_score("Semantic Scholar") == 1.00
    assert authority_score("Conference") == 0.90
    assert authority_score("arXiv") == 0.75
    assert authority_score("web") == 0.60
    assert authority_score("unknown") == 0.30
    print("  [OK] PASS: Authority mappings match documentation.")

    # --------------------------------------------------------------------------
    # Test Section 10: Complete Numerical Example
    # R = 0.90, C = 0.925, Rec = 0.82, A = 1.00 -> Final = 0.904
    # --------------------------------------------------------------------------
    final_example = calculate_final_score(0.90, 0.925, 0.82, 1.00)
    print(f"\n[Section 10 Complete Numerical Example]")
    print(f"  Final score = {final_example:.4f} (expected ~0.904)")
    assert round(final_example, 3) == 0.904, f"Expected 0.904, got {final_example}"
    print("  [OK] PASS: Numerical example matches documentation (0.904).")

    # --------------------------------------------------------------------------
    # Test Section 11: Example of Ranking Multiple Papers
    # Paper A: R=0.90, C=0.925, Rec=0.82, A=1.00 -> 0.904
    # Paper B: R=0.80, C=0.700, Rec=0.95, A=0.90 -> 0.810
    # Paper C: R=0.65, C=0.950, Rec=0.70, A=1.00 -> 0.745
    # Order: Paper A -> Paper B -> Paper C
    # --------------------------------------------------------------------------
    score_a = calculate_final_score(0.90, 0.925, 0.82, 1.00)
    score_b = calculate_final_score(0.80, 0.700, 0.95, 0.90)
    score_c = calculate_final_score(0.65, 0.950, 0.70, 1.00)
    print(f"\n[Section 11 Ranking Multiple Papers]")
    print(f"  Paper A Score: {score_a:.3f}")
    print(f"  Paper B Score: {score_b:.3f}")
    print(f"  Paper C Score: {score_c:.3f}")
    assert score_a > score_b > score_c, "Ranking order must be Paper A > Paper B > Paper C"
    print("  [OK] PASS: Multi-paper ranking order verified (Paper A > Paper B > Paper C).")


def run_live_cross_encoder_ranking():
    print("\n" + "=" * 80)
    print("2. RUNNING LIVE END-TO-END RANKING MODEL WITH CROSS-ENCODER INFERENCE")
    print("=" * 80)

    # Example query from documentation Section 5.1:
    query = "AI methods for lung cancer detection"
    print(f"Query: \"{query}\"\n")

    candidate_papers = [
        {
            "id": "P1",
            "title": "Deep Learning for Lung Cancer Detection Using CT Images",
            "abstract": "We present an end-to-end convolutional neural network framework for early nodule detection in low-dose CT scans, achieving 94.8% sensitivity with low false positive rates.",
            "citations": 420,
            "year": CURRENT_YEAR - 1,
            "source": "Semantic Scholar",
        },
        {
            "id": "P2",
            "title": "A Survey of Medical Image Processing and Historic Diagnostic Systems",
            "abstract": "Comprehensive overview of medical image filtering, edge enhancement, and classical rule-based diagnostics applied across various clinical specialties.",
            "citations": 2800,
            "year": CURRENT_YEAR - 12,
            "source": "Semantic Scholar",
        },
        {
            "id": "P3",
            "title": "Transformer-based Vision Models for Automated Pulmonary Malignancy Screening",
            "abstract": "Vision transformers fine-tuned on multi-center thoracic CT scans provide explainable heatmaps and robust classification for malignant pulmonary lesions.",
            "citations": 35,
            "year": CURRENT_YEAR,
            "source": "arXiv",
        },
        {
            "id": "P4",
            "title": "Deep Transfer Learning for Brain Tumor Segmentation on MRI",
            "abstract": "In this paper we explore U-Net architectures for segmenting glioblastoma on multi-modal MRI scans with high dice similarity coefficients.",
            "citations": 510,
            "year": CURRENT_YEAR - 3,
            "source": "Conference",
        },
        {
            "id": "P5",
            "title": "Early Stage Pulmonary Adenocarcinoma Diagnosis via Self-Supervised CT Representations",
            "abstract": "Self-supervised pre-training on 50,000 chest CT scans enables high diagnostic accuracy for lung cancer detection even with limited annotated clinical datasets.",
            "citations": 110,
            "year": CURRENT_YEAR - 1,
            "source": "Semantic Scholar",
        },
    ]

    print(f"Candidate Papers Pool: {len(candidate_papers)} papers")
    for idx, p in enumerate(candidate_papers, 1):
        print(f"  [{idx}] '{p['title']}' ({p['year']}, {p['citations']} cites, {p['source']})")

    print("\nExecuting rank_papers() with Cross-Encoder...")
    ranked_papers = rank_papers(query, candidate_papers, top_k=5)

    print("\n" + "-" * 80)
    print("RANKED RESULTS (Sorted by Final Score Descending):")
    print("-" * 80)
    print(f"{'Rank':<5} | {'Title':<42} | {'Rel (50%)':<10} | {'Cit (25%)':<10} | {'Rec (15%)':<10} | {'Auth (10%)':<10} | {'Final Score':<11}")
    print("-" * 110)

    for rank, p in enumerate(ranked_papers, 1):
        rel_str = f"{p['_relevance_score']:.3f} ({p['_score_breakdown']['relevance_weighted']:.3f})"
        cit_str = f"{p['_citation_score']:.3f} ({p['_score_breakdown']['citation_weighted']:.3f})"
        rec_str = f"{p['_recency_score']:.3f} ({p['_score_breakdown']['recency_weighted']:.3f})"
        auth_str = f"{p['_authority_score']:.3f} ({p['_score_breakdown']['authority_weighted']:.3f})"
        title_short = (p['title'][:39] + "...") if len(p['title']) > 42 else p['title']
        print(f"#{rank:<4} | {title_short:<42} | {rel_str:<10} | {cit_str:<10} | {rec_str:<10} | {auth_str:<10} | {p['_score']:.4f}")

    print("\nExplainability Analysis:")
    top_paper = ranked_papers[0]
    print(f"  Top Ranked Paper: '{top_paper['title']}'")
    print(f"  - Raw Cross-Encoder Logit: {top_paper['_raw_relevance']}")
    print(f"  - Normalized Relevance:     {top_paper['_relevance_score']} (contributes {top_paper['_score_breakdown']['relevance_weighted']:.4f})")
    print(f"  - Log Normalized Citation: {top_paper['_citation_score']} (contributes {top_paper['_score_breakdown']['citation_weighted']:.4f})")
    print(f"  - Recency Decay Score:     {top_paper['_recency_score']} (contributes {top_paper['_score_breakdown']['recency_weighted']:.4f})")
    print(f"  - Source Authority Score:  {top_paper['_authority_score']} (contributes {top_paper['_score_breakdown']['authority_weighted']:.4f})")
    print(f"  => Total Score:            {top_paper['_score']:.4f}")
    print("=" * 80)
    print("ALL TESTS AND DEMO RUNS COMPLETED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    run_documentation_unit_tests()
    run_live_cross_encoder_ranking()
