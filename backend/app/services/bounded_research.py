import asyncio
import logging
import time
from typing import Optional

from app.core.config import settings
from app.core.database import get_database
from app.services.deep_research_agent import (
    _fetch_arxiv,
    _fetch_semantic_scholar,
    _fetch_tavily_multi,
    _fetch_web_page,
)
from app.services.ranker import rank_papers, rank_web_results
from app.services.research_runtime import (
    DEEP_TIME_LIMIT_SECONDS,
    QUICK_TIME_LIMIT_SECONDS,
    build_research_report,
    create_concise_report,
    remaining_seconds,
    run_bounded_thread,
)

logger = logging.getLogger(__name__)


async def _set_progress(db, task_id: str, step: str, details: Optional[dict] = None) -> None:
    updates = {"status": "processing", "progress_step": step}
    if details is not None:
        updates["progress_details"] = details
    await db["research_tasks"].update_one({"_id": task_id}, {"$set": updates})


def _successful(results) -> list[dict]:
    return [result for result in (results or []) if "error" not in result]


def _sort_papers_by_citations(papers: list[dict]) -> list[dict]:
    return sorted(papers, key=lambda paper: paper.get("citations") or 0, reverse=True)[:10]


def _sort_pages_by_provider_score(pages: list[dict]) -> list[dict]:
    return sorted(pages, key=lambda page: page.get("score") or 0, reverse=True)[:10]


async def _rank_sources(
    topic: str,
    papers: list[dict],
    web_pages: list[dict],
    deadline: float,
    paper_limit: float,
    web_limit: float,
) -> tuple[list[dict], list[dict], bool, bool]:
    ranked_papers = None
    ranked_web = None

    if papers and remaining_seconds(deadline) > web_limit + 3:
        ranked_papers = await run_bounded_thread(
            rank_papers,
            topic,
            papers,
            10,
            timeout=min(paper_limit, remaining_seconds(deadline) - web_limit - 2),
        )

    if web_pages and (ranked_papers is not None or not papers) and remaining_seconds(deadline) > 3:
        ranked_web = await run_bounded_thread(
            rank_web_results,
            topic,
            web_pages,
            10,
            timeout=min(web_limit, remaining_seconds(deadline) - 2),
        )

    scores_available = bool(papers or web_pages) and (
        (not papers or ranked_papers is not None)
        and (not web_pages or ranked_web is not None)
    )
    paper_scores_available = bool(papers) and ranked_papers is not None
    return (
        ranked_papers if ranked_papers is not None else _sort_papers_by_citations(papers),
        ranked_web if ranked_web is not None else _sort_pages_by_provider_score(web_pages),
        scores_available,
        paper_scores_available,
    )


async def _complete_task(
    db,
    task_id: str,
    topic: str,
    started_at: float,
    papers: list[dict],
    ranked_papers: list[dict],
    ranked_web: list[dict],
    report: str,
    summary_note: Optional[str],
    notes: list[str],
    scores_available: bool,
    paper_scores_available: bool,
    mode: str,
    fetched_web_pages: Optional[list[dict]] = None,
) -> None:
    has_sources = bool(papers or ranked_web)
    if not has_sources:
        report = (
            f"# Research summary: {topic}\n\n"
            "No sources were retrieved before the time limit. Check provider connectivity and configuration, then try again."
        )

    citation_values = []
    for paper in papers:
        citations = paper.get("citations")
        if citations is not None:
            try:
                citation_values.append(max(0, int(citations)))
            except (TypeError, ValueError):
                continue

    source_stats = {
        "semantic_scholar_count": sum(paper.get("source") == "Semantic Scholar" for paper in papers),
        "arxiv_count": sum(paper.get("source") == "arXiv" for paper in papers),
        "web_results_count": len(ranked_web),
        "total_citations": sum(citation_values) if citation_values else None,
        "papers_with_citation_data": len(citation_values),
        "papers_without_citation_data": len(papers) - len(citation_values),
    }
    paper_scoring_status = (
        "available" if paper_scores_available else "unavailable" if papers else "no_candidates"
    )
    ranking_model_info = {
        "formula": "Available signals are weighted and renormalized when provider metadata is missing",
        "weights": {"relevance": 0.50, "citation": 0.25, "recency": 0.15, "authority": 0.10},
        "model_name": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "lambda_decay": 0.10,
        "total_ranked": len(ranked_papers),
        "total_candidates": len(papers),
        "total_evaluated": len(papers) if paper_scores_available else 0,
        "scored_papers_count": len(papers) if paper_scores_available else 0,
        "total_returned": len(ranked_papers),
        "paper_scoring_status": paper_scoring_status,
        "scoring_status": "available" if scores_available else "unavailable",
    }
    completion_notes = list(notes)
    if summary_note:
        completion_notes.append(summary_note)
    if has_sources:
        report = build_research_report(
            topic=topic,
            narrative=report,
            papers=papers,
            web_pages=ranked_web,
            mode=mode,
            ranking_info=ranking_model_info,
            notes=completion_notes,
            fetched_web_pages=fetched_web_pages,
        )

    await db["research_tasks"].update_one(
        {"_id": task_id},
        {
            "$set": {
                "status": "completed" if has_sources else "failed",
                "results": report,
                "source_stats": source_stats,
                "ranked_papers": ranked_papers,
                "ranked_web": ranked_web,
                "ranking_model_info": ranking_model_info,
                "summary_note": " ".join(completion_notes) or None,
                "duration_seconds": round(time.monotonic() - started_at, 1),
                "progress_step": "Complete" if has_sources else "No sources retrieved",
                "mode": mode,
            }
        },
    )


async def run_quick_research_task(
    task_id: str,
    topic: str,
    instructions: Optional[str] = None,
) -> None:
    started_at = time.monotonic()
    deadline = started_at + QUICK_TIME_LIMIT_SECONDS
    db = get_database()
    notes = []

    try:
        await _set_progress(db, task_id, "Searching Semantic Scholar and Tavily")
        search_timeout = min(15, max(0, remaining_seconds(deadline) - 40))
        papers_result, web_result = await asyncio.gather(
            run_bounded_thread(_fetch_semantic_scholar, topic, 8, timeout=search_timeout),
            run_bounded_thread(_fetch_tavily_multi, topic, 10, False, timeout=search_timeout),
        )
        papers = _successful(papers_result)
        web_pages = web_result or []

        if not papers:
            notes.append("Semantic Scholar did not return usable papers.")
        if not settings.TAVILY_API_KEY:
            notes.append("Tavily is not configured; web results were not included.")
        elif web_result is None:
            notes.append("Tavily search timed out; web results were not included.")

        await _set_progress(
            db,
            task_id,
            "Ranking retrieved sources",
            {"semantic_scholar": len(papers), "web_results": len(web_pages)},
        )
        ranked_papers, ranked_web, scores_available, paper_scores_available = await _rank_sources(
            topic,
            papers,
            web_pages,
            deadline,
            paper_limit=25,
            web_limit=5,
        )
        if (papers or web_pages) and not scores_available:
            notes.append("Scoring did not finish in time; results are shown without model scores.")

        await _set_progress(db, task_id, "Writing a concise source-based summary")
        report, summary_note = await create_concise_report(
            topic,
            papers,
            ranked_web,
            instructions,
            timeout=min(10, max(0, remaining_seconds(deadline) - 2)),
        )
        await _complete_task(
            db,
            task_id,
            topic,
            started_at,
            papers,
            ranked_papers,
            ranked_web,
            report,
            summary_note,
            notes,
            scores_available,
            paper_scores_available,
            "quick",
        )
    except Exception as exc:
        logger.exception("Quick research task %s failed", task_id)
        await db["research_tasks"].update_one(
            {"_id": task_id},
            {
                "$set": {
                    "status": "failed",
                    "results": f"Quick research could not complete: {exc}",
                    "duration_seconds": round(time.monotonic() - started_at, 1),
                }
            },
        )


async def run_deep_research_task(
    task_id: str,
    topic: str,
    instructions: Optional[str] = None,
) -> None:
    started_at = time.monotonic()
    deadline = started_at + DEEP_TIME_LIMIT_SECONDS
    db = get_database()
    notes = []

    try:
        await _set_progress(db, task_id, "Searching Semantic Scholar, arXiv, and Tavily")
        search_timeout = min(22, max(0, remaining_seconds(deadline) - 75))
        papers_result, arxiv_result, web_result = await asyncio.gather(
            run_bounded_thread(_fetch_semantic_scholar, topic, 12, timeout=search_timeout),
            run_bounded_thread(_fetch_arxiv, topic, 6, timeout=search_timeout),
            run_bounded_thread(_fetch_tavily_multi, topic, 10, True, timeout=search_timeout),
        )
        papers = _successful(papers_result) + _successful(arxiv_result)
        web_pages = web_result or []

        if papers_result is None or arxiv_result is None:
            notes.append("One or more academic searches timed out; available sources are included.")
        if not settings.TAVILY_API_KEY:
            notes.append("Tavily is not configured; web results were not included.")
        elif web_result is None:
            notes.append("Tavily search timed out; web results were not included.")

        await _set_progress(
            db,
            task_id,
            "Ranking academic papers and web pages",
            {
                "semantic_scholar": sum(paper.get("source") == "Semantic Scholar" for paper in papers),
                "arxiv": sum(paper.get("source") == "arXiv" for paper in papers),
                "web_results": len(web_pages),
            },
        )
        ranked_papers, ranked_web, scores_available, paper_scores_available = await _rank_sources(
            topic,
            papers,
            web_pages,
            deadline,
            paper_limit=35,
            web_limit=15,
        )
        if (papers or web_pages) and not scores_available:
            notes.append("Scoring did not finish in time; results are shown without model scores.")

        await _set_progress(
            db,
            task_id,
            "Reading up to 10 top web pages",
            {"web_fetching": min(10, len(ranked_web))},
        )
        page_timeout = min(7, max(0, remaining_seconds(deadline) - 22))

        async def fetch_page(page: dict) -> dict:
            fetched = await run_bounded_thread(
                _fetch_web_page,
                page["url"],
                5,
                timeout=page_timeout,
            )
            if fetched is None:
                fetched = {"url": page["url"], "content": "", "success": False}
            fetched["title"] = page.get("title", page["url"])
            fetched["snippet"] = page.get("snippet", "")
            return fetched

        pages_for_summary = await asyncio.gather(*(fetch_page(page) for page in ranked_web[:10]))
        successful_pages = sum(page.get("success", False) for page in pages_for_summary)
        if ranked_web and successful_pages < len(pages_for_summary):
            notes.append(f"{len(pages_for_summary) - successful_pages} web page(s) could not be fetched; search snippets are retained.")

        await _set_progress(db, task_id, "Writing a concise evidence-based summary")
        report, summary_note = await create_concise_report(
            topic,
            papers,
            pages_for_summary or ranked_web,
            instructions,
            timeout=min(18, max(0, remaining_seconds(deadline) - 2)),
        )
        await _complete_task(
            db,
            task_id,
            topic,
            started_at,
            papers,
            ranked_papers,
            ranked_web,
            report,
            summary_note,
            notes,
            scores_available,
            paper_scores_available,
            "deep",
            fetched_web_pages=pages_for_summary,
        )
    except Exception as exc:
        logger.exception("Deep research task %s failed", task_id)
        await db["research_tasks"].update_one(
            {"_id": task_id},
            {
                "$set": {
                    "status": "failed",
                    "results": f"Deep research could not complete: {exc}",
                    "duration_seconds": round(time.monotonic() - started_at, 1),
                }
            },
        )
