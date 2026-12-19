"""
ranker.py
=========
Multi-signal ranking algorithm for the Deep Research pipeline.
Implements the Deep Research Analysis Ranking Model Technical Specification:

SIGNAL WEIGHTS:
  Relevance        50% (0.50) — Semantic similarity via sigmoid-mapped Cross-Encoder logit [0, 1]
  Citation Impact  25% (0.25) — Log-normalized citation count relative to candidate set
  Recency          15% (0.15) — Exponential decay based on publication age: exp(-lambda * age)
  Authority        10% (0.10) — Source quality score based on publisher/repository policy

FORMULAS:
  Relevance Mapping:
    R_i = 1 / (1 + exp(-S_i))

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
from urllib.parse import urlparse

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


def _citation_count(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return None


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

    parsed = urlparse(cleaned)
    if parsed.scheme in {"http", "https"} and parsed.hostname:
        host = parsed.hostname.removeprefix("www.")
        domain_scores = {
            "semanticscholar.org": 1.00,
            "nature.com": 1.00,
            "ieee.org": 1.00,
            "acm.org": 1.00,
            "springer.com": 1.00,
            "elsevier.com": 1.00,
            "sciencedirect.com": 1.00,
            "pubmed.ncbi.nlm.nih.gov": 1.00,
            "neurips.cc": 0.90,
            "icml.cc": 0.90,
            "aclweb.org": 0.90,
            "aclanthology.org": 0.90,
            "arxiv.org": 0.75,
            "biorxiv.org": 0.75,
            "medrxiv.org": 0.75,
        }
        for domain, score in domain_scores.items():
            if host == domain or host.endswith(f".{domain}"):
                return score
        if host.endswith((".edu", ".gov", ".org")):
            return AUTHORITY_MAP["web"]
        return AUTHORITY_MAP["web"]

    # Exact match check
    if cleaned in AUTHORITY_MAP:
        return AUTHORITY_MAP[cleaned]

    # Partial match heuristics
    for key, val in AUTHORITY_MAP.items():
        if key in cleaned:
            return val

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
    then maps each model logit to [0, 1] with a sigmoid. Unlike min-max
    normalization, this score is stable when the candidate set changes and
    does not force the highest-ranked result to 1.0.

    Args:
        query: Research query string.
        documents: List of document strings (e.g., Title + Abstract).
        return_raw: If True, returns (normalized_scores, raw_scores).

    Returns:
        normalized_scores (or tuple with raw_scores if return_raw=True)
    """
    if not documents:
        return ([], []) if return_raw else []

    model = _load_model()
    pairs = [(query, doc if doc else "") for doc in documents]
    raw_scores = model.predict(pairs)

    # Convert to standard Python float list
    if hasattr(raw_scores, "tolist"):
        raw_list = [float(x) for x in raw_scores.tolist()]
    else:
        raw_list = [float(x) for x in raw_scores]

    normalized = [
        1.0 / (1.0 + math.exp(-max(min(score, 709.0), -709.0)))
        for score in raw_list
    ]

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


def _score_available_signals(
    relevance: float,
    citation: Optional[float],
    recency: Optional[float],
    authority: float,
) -> Tuple[float, Dict[str, float], Dict[str, Optional[float]]]:
    scores = {
        "relevance": relevance,
        "citation": citation,
        "recency": recency,
        "authority": authority,
    }
    configured_weights = {
        "relevance": W_RELEVANCE,
        "citation": W_CITATION,
        "recency": W_RECENCY,
        "authority": W_AUTHORITY,
    }
    available_weight = sum(configured_weights[name] for name, score in scores.items() if score is not None)
    weights = {
        name: (weight / available_weight if scores[name] is not None else 0.0)
        for name, weight in configured_weights.items()
    }
    weighted_scores = {
        name: (round(scores[name] * weights[name], 4) if scores[name] is not None else None)
        for name in scores
    }
    final = sum(value for value in weighted_scores.values() if value is not None)
    return round(final, 4), weights, weighted_scores


def _has_year(value: Any) -> bool:
    try:
        int(value)
        return value is not None
    except (ValueError, TypeError):
        return False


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
    citation_counts = [
        count
        for paper in valid_papers
        if (count := _citation_count(paper.get("citations"))) is not None
    ]
    max_cit = max(citation_counts) if citation_counts else 0

    # 4. Compute all signals and final score for each paper
    for idx, p in enumerate(valid_papers):
        r = norm_rel[idx]
        raw_r = raw_rel[idx]
        citations = _citation_count(p.get("citations"))
        c = citation_score(citations, max_cit) if citations is not None else None
        year = p.get("year")
        rec = recency_score(year, lambda_decay=lambda_decay) if _has_year(year) else None
        auth = authority_score(p.get("source"))

        final, effective_weights, weighted_scores = _score_available_signals(r, c, rec, auth)

        # Store scores and explainability breakdown (both legacy _ underscore keys and clean ranking dict)
        p["_score"] = round(final, 4)
        p["_relevance_score"] = round(r, 4)
        p["_raw_relevance"] = round(raw_r, 4)
        p["_citation_score"] = round(c, 4) if c is not None else None
        p["_recency_score"] = round(rec, 4) if rec is not None else None
        p["_authority_score"] = round(auth, 4)
        p["_score_breakdown"] = {
            "relevance_weighted": weighted_scores["relevance"],
            "citation_weighted": weighted_scores["citation"],
            "recency_weighted": weighted_scores["recency"],
            "authority_weighted": weighted_scores["authority"],
        }
        p["ranking"] = {
            "final_score": round(final, 4),
            "relevance": round(r, 4),
            "raw_relevance": round(raw_r, 4),
            "citation": round(c, 4) if c is not None else None,
            "recency": round(rec, 4) if rec is not None else None,
            "authority": round(auth, 4),
            "weights": effective_weights,
            "weighted_scores": weighted_scores,
            "formula": "Weighted available signals; weights are renormalized when metadata is missing",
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
    citation_counts = [
        count
        for result in valid_results
        if (count := _citation_count(result.get("citations"))) is not None
    ]
    max_cit = max(citation_counts) if citation_counts else 0

    # 4. Compute all signals
    for idx, w in enumerate(valid_results):
        r = norm_rel[idx]
        raw_r = raw_rel[idx]
        citations = _citation_count(w.get("citations"))
        c = citation_score(citations, max_cit) if citations is not None else None
        year = w.get("year")
        rec = recency_score(year, lambda_decay=lambda_decay) if _has_year(year) else None

        # Infer authority from source or url
        source = w.get("source") or w.get("url") or "web"
        auth = authority_score(source)

        final, effective_weights, weighted_scores = _score_available_signals(r, c, rec, auth)

        w["_score"] = round(final, 4)
        w["_relevance_score"] = round(r, 4)
        w["_raw_relevance"] = round(raw_r, 4)
        w["_citation_score"] = round(c, 4) if c is not None else None
        w["_recency_score"] = round(rec, 4) if rec is not None else None
        w["_authority_score"] = round(auth, 4)
        w["_score_breakdown"] = {
            "relevance_weighted": weighted_scores["relevance"],
            "citation_weighted": weighted_scores["citation"],
            "recency_weighted": weighted_scores["recency"],
            "authority_weighted": weighted_scores["authority"],
        }
        w["ranking"] = {
            "final_score": round(final, 4),
            "relevance": round(r, 4),
            "raw_relevance": round(raw_r, 4),
            "citation": round(c, 4) if c is not None else None,
            "recency": round(rec, 4) if rec is not None else None,
            "authority": round(auth, 4),
            "weights": effective_weights,
            "weighted_scores": weighted_scores,
            "formula": "Weighted available signals; weights are renormalized when metadata is missing",
        }

    # 5. Sort descending by score
    ranked = sorted(valid_results, key=lambda x: x.get("_score", 0.0), reverse=True)
    for rank_idx, w in enumerate(ranked, 1):
        w["rank"] = rank_idx
        w["ranking"]["rank"] = rank_idx

    return ranked[:top_k]

