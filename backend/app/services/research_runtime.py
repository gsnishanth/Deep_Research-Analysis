import asyncio
import logging
import os
import re
import time
from datetime import datetime, timezone
from typing import Any, Callable, Optional
from urllib.parse import urlparse

import requests

from app.core.config import settings

logger = logging.getLogger(__name__)

QUICK_TIME_LIMIT_SECONDS = 55
DEEP_TIME_LIMIT_SECONDS = 112


def remaining_seconds(deadline: float) -> float:
    return max(0.0, deadline - time.monotonic())


async def run_bounded_thread(
    function: Callable[..., Any],
    *args: Any,
    timeout: float,
) -> Optional[Any]:
    if timeout <= 0:
        return None
    try:
        return await asyncio.wait_for(asyncio.to_thread(function, *args), timeout=timeout)
    except asyncio.TimeoutError:
        return None
    except (
        ImportError,
        OSError,
        RuntimeError,
        ValueError,
        requests.exceptions.RequestException,
    ) as exc:
        logger.warning("Research stage %s failed: %s", function.__name__, exc)
        return None


def _source_entries(papers: list[dict], web_pages: list[dict]) -> list[dict]:
    entries = []
    paper_ids = {"Semantic Scholar": "S", "arXiv": "A"}
    counters = {"S": 0, "A": 0, "W": 0}

    for paper in papers:
        source = paper.get("source") or "Semantic Scholar"
        prefix = paper_ids.get(source, "S")
        counters[prefix] += 1
        entries.append({
            "id": f"{prefix}{counters[prefix]}",
            "title": paper.get("title") or "Untitled",
            "url": paper.get("url"),
            "year": paper.get("year"),
            "citations": paper.get("citations"),
            "content": (paper.get("abstract") or "").strip()[:500],
        })

    for page in web_pages:
        counters["W"] += 1
        entries.append({
            "id": f"W{counters['W']}",
            "title": page.get("title") or page.get("url", "Web result"),
            "url": page.get("url"),
            "content": (page.get("content") or page.get("snippet") or "").strip()[:400],
        })

    return entries


def _source_notes(papers: list[dict], web_pages: list[dict]) -> list[str]:
    notes = []
    for source in _source_entries(papers, web_pages):
        source_id = source["id"]
        title = source["title"]
        if source_id.startswith(("S", "A")):
            year = source.get("year") or "year unavailable"
            citations = source.get("citations")
            citation_text = f"{citations} citations" if citations is not None else "citation count unavailable"
            metadata = f" ({year}; {citation_text})"
        else:
            metadata = ""
        notes.append(f"[{source_id}] {title}{metadata}. {source['content']}")

    return notes


def fallback_report(topic: str, papers: list[dict], web_pages: list[dict]) -> str:
    notes = _source_notes(papers, web_pages)
    if not notes:
        return (
            "## 2. Executive Summary\n"
            "No sources were retrieved, so no evidence-based summary can be produced.\n\n"
            "## 3. Evidence-Based Findings\n"
            "No findings are reported because no source records were available.\n\n"
            "## 6. Research Gaps and Limitations\n"
            "Provider connectivity or configuration may have limited retrieval.\n\n"
            "## 7. Final Conclusion\n"
            f"The question “{topic}” remains unanswered by this research run."
        )

    report_lines = [
        "## 2. Executive Summary",
        "Automated synthesis did not complete. The retrieved records are listed below without inferred conclusions.",
        "",
        "## 3. Evidence-Based Findings",
        "Source excerpts (not synthesized findings):",
        *[f"- {note}" for note in notes],
        "",
        "## 6. Research Gaps and Limitations",
        "The available evidence is limited to the retrieved records. Missing publication years and citation counts were not inferred.",
        "",
        "## 7. Final Conclusion",
        "No broader conclusion is drawn because automated synthesis was unavailable.",
    ]
    return "\n".join(report_lines)


def _summary_prompt(
    topic: str,
    papers: list[dict],
    web_pages: list[dict],
    instructions: Optional[str],
) -> str:
    notes = _source_notes(papers, web_pages)
    source_notes = "\n".join(notes) or "No sources were retrieved."
    user_instructions = (instructions or "").strip()[:1000]
    return (
        "Write a clear, evidence-grounded research report using only the supplied source notes. "
        "Return content under exactly these four headings, in this order:\n"
        "## 2. Executive Summary\n"
        "## 3. Evidence-Based Findings\n"
        "## 6. Research Gaps and Limitations\n"
        "## 7. Final Conclusion\n"
        "Keep the summary and conclusion concise. Give up to 6 findings; cite every factual finding with "
        "source IDs such as [S1] or [W1]. Distinguish single-source observations from findings supported by "
        "multiple listed sources. Do not invent confidence percentages, hashes, citations, source counts, "
        "consensus, or facts not in the notes. Discuss gaps only as limitations of this retrieved sample, "
        "not claims about all existing research. State when sources disagree or evidence is insufficient.\n\n"
        f"Question: {topic}\n"
        f"User focus: {user_instructions or 'None'}\n\n"
        f"Source notes:\n{source_notes}"
    )


def _call_gemini(prompt: str, timeout: float) -> str:
    api_key = settings.GOOGLE_API_KEY or os.environ.get("GOOGLE_API_KEY", "")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not configured.")

    configured_model = getattr(settings, "GEMINI_MODEL", "gemini-3.5-flash")
    models = list(dict.fromkeys(["gemini-3.5-flash-lite", configured_model]))
    retryable_statuses = {404, 500, 502, 503, 504}
    deadline = time.monotonic() + timeout

    for index, model in enumerate(models):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        is_last_model = index == len(models) - 1
        request_timeout = remaining if is_last_model else max(1.0, remaining - min(2.0, remaining * 0.2))
        try:
            response = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"x-goog-api-key": api_key},
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0.1, "maxOutputTokens": 1200},
                },
                timeout=request_timeout,
            )
            response.raise_for_status()
            payload = response.json()
            parts = payload["candidates"][0]["content"]["parts"]
            text = "\n".join(part.get("text", "") for part in parts if part.get("text"))
            if not text.strip():
                raise ValueError("Gemini returned an empty summary.")
            return text.strip()
        except requests.exceptions.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status not in retryable_statuses or index == len(models) - 1:
                raise
            logger.warning(
                "Gemini model %s returned HTTP %s; trying the fallback model.",
                model,
                status,
            )
        except requests.exceptions.Timeout:
            if index == len(models) - 1:
                raise
            logger.warning("Gemini model %s timed out; trying the fallback model.", model)

    raise requests.exceptions.Timeout("Gemini synthesis exceeded its time budget.")


def _summary_unavailable_note(exc: Exception) -> str:
    if isinstance(exc, RuntimeError) and "GOOGLE_API_KEY is not configured" in str(exc):
        return "Gemini synthesis was skipped because the backend did not load GOOGLE_API_KEY; check backend/.env and restart the API."
    if isinstance(exc, requests.exceptions.HTTPError):
        status = exc.response.status_code if exc.response is not None else None
        if status in {401, 403}:
            return "Gemini rejected the configured credentials; verify the key permissions and restart the API."
        if status in {404, 500, 502, 503, 504}:
            return "Gemini was unavailable after trying the configured and fallback models; retrieved source excerpts are shown."
    if isinstance(exc, requests.exceptions.Timeout):
        return "Gemini exceeded the summary time budget; retrieved source excerpts are shown."
    return "Gemini synthesis was unavailable; retrieved source excerpts are shown."


async def create_concise_report(
    topic: str,
    papers: list[dict],
    web_pages: list[dict],
    instructions: Optional[str],
    timeout: float,
) -> tuple[str, Optional[str]]:
    fallback = fallback_report(topic, papers, web_pages)
    if timeout <= 0:
        return fallback, "Summary time limit reached; showing retrieved source excerpts."

    prompt = _summary_prompt(topic, papers, web_pages, instructions)
    try:
        report = await asyncio.wait_for(
            asyncio.to_thread(_call_gemini, prompt, timeout),
            timeout=timeout,
        )
        return report, None
    except asyncio.TimeoutError:
        return fallback, "AI summary timed out; showing retrieved source excerpts."
    except (
        KeyError,
        OSError,
        RuntimeError,
        ValueError,
        requests.exceptions.RequestException,
    ) as exc:
        logger.warning("AI summary unavailable (%s).", type(exc).__name__)
        return fallback, _summary_unavailable_note(exc)


def _markdown_cell(value: Any) -> str:
    if value is None or value == "":
        return "Not provided"
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _narrative_sections(narrative: str) -> dict[str, str]:
    sections = {"2": [], "3": [], "6": [], "7": []}
    current = None
    for line in narrative.splitlines():
        stripped = line.strip()
        matched = next(
            (number for number in sections if stripped.startswith(f"## {number}")),
            None,
        )
        if matched is not None:
            current = matched
        elif current is not None:
            sections[current].append(line)
        elif stripped:
            sections["2"].append(line)
    return {number: "\n".join(lines).strip() for number, lines in sections.items()}


def _citation_total(papers: list[dict]) -> tuple[int, int, int]:
    counts = []
    for paper in papers:
        value = paper.get("citations")
        if value is None:
            continue
        try:
            counts.append(max(0, int(value)))
        except (TypeError, ValueError):
            continue
    return sum(counts), len(counts), len(papers)


def build_research_report(
    topic: str,
    narrative: str,
    papers: list[dict],
    web_pages: list[dict],
    mode: str,
    ranking_info: dict,
    notes: Optional[list[str]] = None,
    fetched_web_pages: Optional[list[dict]] = None,
) -> str:
    """Assemble the requested concise report and link inline source citations."""
    entries = _source_entries(papers, web_pages)
    source_urls = {
        entry["id"]: entry.get("url")
        for entry in entries
    }

    def link_source(match: re.Match) -> str:
        source_id = match.group(0)[1:-1]
        url = source_urls.get(source_id)
        if not url:
            return match.group(0)
        parsed_url = urlparse(url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            return match.group(0)
        return f"[{source_id}]({url})"

    semantic_count = sum(
        (paper.get("source") or "Semantic Scholar") == "Semantic Scholar"
        for paper in papers
    )
    arxiv_count = sum(paper.get("source") == "arXiv" for paper in papers)
    citation_sum, citation_count, academic_count = _citation_total(papers)
    paper_scoring_status = ranking_info.get("paper_scoring_status", "unavailable")
    evaluated_count = ranking_info.get("total_evaluated", 0)
    narrative_sections = _narrative_sections(narrative)

    report_lines = [
        f"# Research Report: {_markdown_cell(topic)}",
        f"Research Analysis: {datetime.now(timezone.utc).date().isoformat()} | Mode: {mode.title()}",
        "",
        "## 1. Research Coverage",
        f"- Semantic Scholar papers retrieved: {semantic_count}.",
        f"- arXiv preprints retrieved: {arxiv_count}.",
        f"- Web search results retained: {len(web_pages)}.",
        (
            f"- Citation metadata: {citation_count} of {academic_count} academic papers; "
            f"known counts sum to {citation_sum if citation_count else 'unavailable'} across retrieved records."
            if academic_count
            else "- Citation metadata: unavailable because no academic papers were retrieved."
        ),
    ]

    if mode == "deep":
        fetched_pages = fetched_web_pages or []
        successful_fetches = sum(bool(page.get("success")) for page in fetched_pages)
        report_lines.append(
            f"- Full-page fetches: {successful_fetches} successful, "
            f"{len(fetched_pages) - successful_fetches} unsuccessful."
        )
    else:
        report_lines.append("- Full-page fetches: not attempted in Quick mode.")

    if notes:
        report_lines.extend(["- Provider and synthesis notes: " + " ".join(notes)])
    if paper_scoring_status == "available":
        report_lines.append(
            f"- Candidate papers scored: {evaluated_count}; see the Semantic Scores page for rankings."
        )
    elif papers:
        report_lines.append(
            f"- Candidate papers retrieved: {len(papers)}; model scoring was unavailable."
        )
    else:
        report_lines.append("- Candidate papers scored: none.")

    report_lines.extend(["", "## 2. Executive Summary"])
    report_lines.append(narrative_sections["2"] or "No summary was produced.")
    report_lines.extend(["", "## 3. Evidence-Based Findings"])
    report_lines.append(narrative_sections["3"] or "No synthesized findings were produced.")
    report_lines.extend([
        "",
        "## 4. Research Gaps and Limitations",
        narrative_sections["6"] or "No additional limitations were identified in the synthesis.",
        "",
        "## 5. Final Conclusion",
        narrative_sections["7"] or "No conclusion was produced.",
    ])
    report = "\n".join(report_lines)
    return re.sub(r"\[(?:S|A|W)\d+\]", link_source, report)
