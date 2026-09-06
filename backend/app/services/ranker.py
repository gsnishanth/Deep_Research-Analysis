"""
ranker.py
=========
Multi-signal ranking algorithm for the Deep Research pipeline.
Implements the Deep Research Analysis Ranking Model Technical Specification:

SIGNAL WEIGHTS:
  Relevance        50% (0.50) — Semantic similarity via Cross-Encoder (normalized [0, 1])
  Citation Impact  25% (0.25) — Log-normalized citation count relative to candidate set
  Recency          15% (0.15) — Exponential decay based on publication age: exp(-lambda * age)
  Authority        10% (0.10) — Source quality score based on publisher/repository policy

FORMULAS:
  Relevance Normalization:
    R_i = (S_i - S_min) / (S_max - S_min)

  Citation Normalization:
    C_i = log(1 + citations_i) / log(1 + max_citations)

  Recency Score:
    Age = Current Year - Publication Year
    Rec_i = exp(-lambda * Age)  [default lambda = 0.1]

  Authority Score:
    A_i = source quality policy lookup (1.00 journal/scholar, 0.90 conference, 0.75 preprint, 0.60 web, 0.30 unknown)

  Final Score:
    Final Score = 0.50*R + 0.25*C + 0.15*Rec + 0.10*A
"""

import math
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS & CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

CURRENT_YEAR: int = datetime.now().year

# Signal Weights (must sum to 1.0)
W_RELEVANCE: float = 0.50
W_CITATION: float = 0.25
W_RECENCY: float = 0.15
W_AUTHORITY: float = 0.10

# Exponential recency decay constant (lambda)
DEFAULT_LAMBDA_DECAY: float = 0.10

# Source Authority Policy (Section 8 of Technical Documentation)
# - Highly established journal / publisher or major scholarly source: 1.00
# - Major academic conference: 0.90
# - Recognized preprint / repository (arXiv): 0.75
# - Reliable general website: 0.60
# - Unknown / low-confidence source: 0.30
AUTHORITY_MAP: Dict[str, float] = {
    "semantic scholar": 1.00,
    "journal": 1.00,
    "nature": 1.00,
    "ieee": 1.00,
    "acm": 1.00,
    "springer": 1.00,
    "elsevier": 1.00,
    "pubmed": 1.00,
    "conference": 0.90,
    "neurips": 0.90,
    "icml": 0.90,
    "cvpr": 0.90,
    "acl": 0.90,
    "arxiv": 0.75,
    "preprint": 0.75,
    "biorxiv": 0.75,
    "medrxiv": 0.75,
    "web": 0.60,
    "edu": 0.60,
    "gov": 0.60,
    "org": 0.60,
    "unknown": 0.30,
}

# Cross-Encoder model name
CROSS_ENCODER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Module-level lazy loaded cross-encoder singleton
_cross_encoder = None


def _load_model():
    """
    Lazy singleton loader for the CrossEncoder model.
    Downloads the model once and caches it locally.
    """
    global _cross_encoder
    if _cross_encoder is None:
        from sentence_transformers import CrossEncoder

        logger.info(f"Loading CrossEncoder: {CROSS_ENCODER_MODEL}...")
        _cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL, max_length=512)
        logger.info("CrossEncoder loaded successfully.")
    return _cross_encoder


# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL 1 — CITATION IMPACT SCORE (25%)
# ─────────────────────────────────────────────────────────────────────────────

def citation_score(citations: int, max_citations: int) -> float:
    """
    Calculates logarithmic normalized citation impact:
        C_i = log(1 + citations_i) / log(1 + max_citations)

    Args:
        citations: Citation count of document i.
        max_citations: Highest citation count among candidate documents.

    Returns:
        float in [0.0, 1.0]
    """
    if citations is None or citations < 0:
        citations = 0
    if max_citations <= 0:
        return 0.0

    numerator = math.log(1.0 + citations)
    denominator = math.log(1.0 + max_citations)

    if denominator <= 0:
        return 0.0

    score = numerator / denominator
    return float(min(max(score, 0.0), 1.0))


# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL 2 — RECENCY SCORE (15%)
# ─────────────────────────────────────────────────────────────────────────────

def recency_score(year: Any, lambda_decay: float = DEFAULT_LAMBDA_DECAY) -> float:
    """
    Calculates recency using exponential decay function:
        Age = Current Year - Publication Year
        Recency = exp(-lambda * Age)

    Args:
        year: Publication year (int, string, or None).
        lambda_decay: Decay rate parameter (default: 0.1).

    Returns:
        float in [0.0, 1.0]. If year is missing or invalid, returns neutral 0.5.
    """
    if year is None:
        return 0.5

    try:
        pub_year = int(year)
        # Avoid negative age for papers with future publication dates
        age = max(0, CURRENT_YEAR - pub_year)
        return float(math.exp(-lambda_decay * age))
    except (ValueError, TypeError):
        return 0.5


# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL 3 — SOURCE AUTHORITY SCORE (10%)
# ─────────────────────────────────────────────────────────────────────────────

def authority_score(source: Optional[str]) -> float:
    """
    Calculates source authority based on the predefined source-quality policy:
        1.00 -> Established journals / Semantic Scholar
        0.90 -> Major academic conference
        0.75 -> Recognized preprint (arXiv)
        0.60 -> Reliable general website
        0.30 -> Unknown / low-confidence source

    Args:
        source: Source name or type string.

    Returns:
        float in [0.0, 1.0]
    """
    if not source:
        return AUTHORITY_MAP["unknown"]

    cleaned = str(source).strip().lower()

    # Exact match check
    if cleaned in AUTHORITY_MAP:
        return AUTHORITY_MAP[cleaned]

    # Partial match heuristics
    for key, val in AUTHORITY_MAP.items():
        if key in cleaned:
            return val

    # Default to reliable website quality if web-based, or unknown quality
    if "http" in cleaned or "www" in cleaned or ".com" in cleaned:
        return AUTHORITY_MAP["web"]

    return AUTHORITY_MAP["unknown"]


# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL 4 — RELEVANCE SCORE (50% via CROSS-ENCODER)
# ─────────────────────────────────────────────────────────────────────────────

def relevance_scores(
    query: str,
    documents: List[str],
    return_raw: bool = False,
) -> Tuple[List[float], List[float]] | List[float]:
    """
    Computes semantic relevance between query and documents using a Cross-Encoder,
    then normalizes the scores to [0, 1] using min-max normalization:
        R_i = (S_i - S_min) / (S_max - S_min)

    Args:
        query: Research query string.
        documents: List of document strings (e.g., Title + Abstract).
        return_raw: If True, returns (normalized_scores, raw_scores).

    Returns:
        normalized_scores (or tuple with raw_scores if return_raw=True)
    """
    if not documents:
        return ([], []) if return_raw else []

    # Single document edge case
    if len(documents) == 1:
        model = _load_model()
        pair = [(query, documents[0])]
        raw = model.predict(pair)
        raw_val = float(raw[0])
        # A single retrieved candidate receives 1.0 normalized relevance
        normalized = [1.0]
        return (normalized, [raw_val]) if return_raw else normalized

    model = _load_model()
    pairs = [(query, doc if doc else "") for doc in documents]
    raw_scores = model.predict(pairs)

    # Convert to standard Python float list
    if hasattr(raw_scores, "tolist"):
        raw_list = [float(x) for x in raw_scores.tolist()]
    else:
        raw_list = [float(x) for x in raw_scores]

    s_min = min(raw_list)
    s_max = max(raw_list)

    # Min-max normalization: R_i = (S_i - S_min) / (S_max - S_min)
    if s_max > s_min:
        denom = s_max - s_min
        normalized = [(s - s_min) / denom for s in raw_list]
    else:
        # All documents received identical raw scores
        normalized = [1.0 for _ in raw_list]

    if return_raw:
        return normalized, raw_list
    return normalized


# ─────────────────────────────────────────────────────────────────────────────
# COMPOSITE RANKING FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def calculate_final_score(
    rel: float,
    cit: float,
    rec: float,
    auth: float,
    w_rel: float = W_RELEVANCE,
    w_cit: float = W_CITATION,
    w_rec: float = W_RECENCY,
    w_auth: float = W_AUTHORITY,
) -> float:
    """
    Computes weighted final score:
        Final Score = 0.50*R + 0.25*C + 0.15*Rec + 0.10*A
    """
    return (w_rel * rel) + (w_cit * cit) + (w_rec * rec) + (w_auth * auth)


def rank_papers(
    query: str,
    papers: List[Dict[str, Any]],
    top_k: int = 10,
    lambda_decay: float = DEFAULT_LAMBDA_DECAY,
) -> List[Dict[str, Any]]:
    """
    Main ranking function for research papers.
    Extracts title + abstract, evaluates Cross-Encoder relevance,
    computes citation impact, recency decay, and authority score,
    and sorts descending by the final score.

    Args:
        query: Research query string.
        papers: List of candidate paper dictionaries.
        top_k: Number of top ranked papers to return.
        lambda_decay: Configurable recency decay rate (default: 0.1).

    Returns:
        Top-K paper dicts sorted in descending order of '_score',
        with detailed score breakdowns attached.
    """
    if not papers:
        return []

    # Filter out errored papers if any
    valid_papers = [p.copy() for p in papers if "error" not in p]
    if not valid_papers:
        return []

    # 1. Build document text: Title + Abstract
    doc_texts: List[str] = []
    for p in valid_papers:
        title = p.get("title", "") or ""
        abstract = p.get("abstract", "") or ""
        # Combine title and abstract
        text = f"{title.strip()}\n{abstract.strip()}" if abstract else title.strip()
        doc_texts.append(text)

    # 2. Compute Cross-Encoder relevance scores
    norm_rel, raw_rel = relevance_scores(query, doc_texts, return_raw=True)

    # 3. Maximum citations in candidate set for logarithmic normalization
    citation_counts = [int(p.get("citations") or 0) for p in valid_papers]
    max_cit = max(citation_counts) if citation_counts else 0

    # 4. Compute all signals and final score for each paper
    for idx, p in enumerate(valid_papers):
        r = norm_rel[idx]
        raw_r = raw_rel[idx]
        c = citation_score(int(p.get("citations") or 0), max_cit)
        rec = recency_score(p.get("year"), lambda_decay=lambda_decay)
        auth = authority_score(p.get("source"))

        final = calculate_final_score(r, c, rec, auth)

        # Store scores and explainability breakdown (both legacy _ underscore keys and clean ranking dict)
        p["_score"] = round(final, 4)
        p["_relevance_score"] = round(r, 4)
        p["_raw_relevance"] = round(raw_r, 4)
        p["_citation_score"] = round(c, 4)
        p["_recency_score"] = round(rec, 4)
        p["_authority_score"] = round(auth, 4)
        p["_score_breakdown"] = {
            "relevance_weighted": round(W_RELEVANCE * r, 4),
            "citation_weighted": round(W_CITATION * c, 4),
            "recency_weighted": round(W_RECENCY * rec, 4),
            "authority_weighted": round(W_AUTHORITY * auth, 4),
        }
        p["ranking"] = {
            "final_score": round(final, 4),
            "relevance": round(r, 4),
            "raw_relevance": round(raw_r, 4),
            "citation": round(c, 4),
            "recency": round(rec, 4),
            "authority": round(auth, 4),
            "weights": {
                "relevance": W_RELEVANCE,
                "citation": W_CITATION,
                "recency": W_RECENCY,
                "authority": W_AUTHORITY,
            },
            "weighted_scores": {
                "relevance": round(W_RELEVANCE * r, 4),
                "citation": round(W_CITATION * c, 4),
                "recency": round(W_RECENCY * rec, 4),
                "authority": round(W_AUTHORITY * auth, 4),
            },
            "formula": "Final Score = 0.50*Relevance + 0.25*Citation + 0.15*Recency + 0.10*Authority",
        }

    # 5. Sort papers descending by final score
    ranked = sorted(valid_papers, key=lambda x: x.get("_score", 0.0), reverse=True)
    
    # Assign 1-indexed rank position
    for rank_idx, p in enumerate(ranked, 1):
        p["rank"] = rank_idx
        p["ranking"]["rank"] = rank_idx

    top_results = ranked[:top_k]
    logger.info(
        f"[RANKING ENGINE] Ranked {len(valid_papers)} candidate papers for query='{query}'. "
        f"Top #1: '{top_results[0].get('title')}' (Score: {top_results[0].get('_score')})"
    )
    return top_results


def rank_web_results(
    query: str,
    web_results: List[Dict[str, Any]],
    top_k: int = 10,
    lambda_decay: float = DEFAULT_LAMBDA_DECAY,
) -> List[Dict[str, Any]]:
    """
    Ranks web search results (e.g., from Tavily) using the same hybrid ranking model.

    Args:
        query: Research query string.
        web_results: List of candidate web result dictionaries.
        top_k: Number of top ranked results to return.
        lambda_decay: Recency decay parameter.

    Returns:
        Top-K web results sorted in descending order of '_score'.
    """
    if not web_results:
        return []

    valid_results = [w.copy() for w in web_results if w.get("content") or w.get("snippet") or w.get("title")]
    if not valid_results:
        return []

    # 1. Build document text: Title + Snippet/Content
    doc_texts: List[str] = []
    for w in valid_results:
        title = w.get("title", "") or ""
        content = w.get("content") or w.get("snippet") or ""
        excerpt = content[:500]
        text = f"{title.strip()}\n{excerpt.strip()}" if excerpt else title.strip()
        doc_texts.append(text)

    # 2. Compute Cross-Encoder relevance scores
    norm_rel, raw_rel = relevance_scores(query, doc_texts, return_raw=True)

    # 3. Web citations (typically 0 unless indexed)
    citation_counts = [int(w.get("citations") or 0) for w in valid_results]
    max_cit = max(citation_counts) if citation_counts else 0

    # 4. Compute all signals
    for idx, w in enumerate(valid_results):
        r = norm_rel[idx]
        raw_r = raw_rel[idx]
        c = citation_score(int(w.get("citations") or 0), max_cit)
        rec = recency_score(w.get("year"), lambda_decay=lambda_decay)

        # Infer authority from source or url
        source = w.get("source") or w.get("url") or "web"
        auth = authority_score(source)

        final = calculate_final_score(r, c, rec, auth)

        w["_score"] = round(final, 4)
        w["_relevance_score"] = round(r, 4)
        w["_raw_relevance"] = round(raw_r, 4)
        w["_citation_score"] = round(c, 4)
        w["_recency_score"] = round(rec, 4)
        w["_authority_score"] = round(auth, 4)
        w["_score_breakdown"] = {
            "relevance_weighted": round(W_RELEVANCE * r, 4),
            "citation_weighted": round(W_CITATION * c, 4),
            "recency_weighted": round(W_RECENCY * rec, 4),
            "authority_weighted": round(W_AUTHORITY * auth, 4),
        }
        w["ranking"] = {
            "final_score": round(final, 4),
            "relevance": round(r, 4),
            "raw_relevance": round(raw_r, 4),
            "citation": round(c, 4),
            "recency": round(rec, 4),
            "authority": round(auth, 4),
            "weights": {
                "relevance": W_RELEVANCE,
                "citation": W_CITATION,
                "recency": W_RECENCY,
                "authority": W_AUTHORITY,
            },
            "weighted_scores": {
                "relevance": round(W_RELEVANCE * r, 4),
                "citation": round(W_CITATION * c, 4),
                "recency": round(W_RECENCY * rec, 4),
                "authority": round(W_AUTHORITY * auth, 4),
            },
            "formula": "Final Score = 0.50*Relevance + 0.25*Citation + 0.15*Recency + 0.10*Authority",
        }

    # 5. Sort descending by score
    ranked = sorted(valid_results, key=lambda x: x.get("_score", 0.0), reverse=True)
    for rank_idx, w in enumerate(ranked, 1):
        w["rank"] = rank_idx
        w["ranking"]["rank"] = rank_idx

    return ranked[:top_k]

