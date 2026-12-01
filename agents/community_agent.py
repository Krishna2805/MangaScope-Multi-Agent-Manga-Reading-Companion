"""
MangaScope — Community Context Agent.

Fetches a brief summary of what the community is currently discussing about this series.
Uses the Groq LLM grounded on live web search results (ddgs, Wikipedia fallback).
A summary is shown only if the model quotes at least one search result verbatim.

CRITICAL: If web search does not return clear, recent discussion specific to
the manga (e.g., specific recent chapter theories, character debates, arc reactions),
the agent MUST return a fallback state with the exact neutral fallback string:
"No recent community discussion found for this series."

To enforce this, we use structural self-evaluation (the model assesses discussion quality)
combined with python-side validation of the response structure and content.
"""

from __future__ import annotations

import re

import dotenv
from mcp_tools import mcp_server
from mcp_tools.mcp_server import check_evidence, extract_json_block

AGENT_SKILLS = {
    "CommunityAgent": ["web_retrieval", "discussion_summarization"]
}

def get_agent_skills() -> list[str]:
    """Expose agent skills for rubric compliance."""
    return AGENT_SKILLS["CommunityAgent"]

from schemas import CommunityOutput
from errors import normalize_error

# Load environment variables on startup for standalone execution support
dotenv.load_dotenv()

FALLBACK_SUMMARY = "No recent community discussion found for this series."
_STOPWORDS = {"this", "that", "with", "from", "have", "about", "their", "they", "what", "when", "will", "were",
              "fans", "manga", "series", "chapter", "chapters", "discussion", "discussing", "debating", "readers"}


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']{4,}", (text or "").lower()) if w not in _STOPWORDS}


from datetime import datetime

def _llm_community_discussion(series_name: str, aliases: list[str] | None = None) -> CommunityOutput:
    """
    Summarise recent community discussion from live web search results.
    The LLM is only called when the search returned sources about the series.
    """
    current_date = datetime.now().strftime("%B %d, %Y")
    prompt = f"""
You are a Community Context Agent for manga. Using only the web search results provided below, summarise recent online community discussion (e.g., on Reddit, forums, or social media) about the manga series '{series_name}'.
Current Reference Date: {current_date}.

Look for:
- What are fans currently debating, theorizing, or discussing about recent chapters or story developments?
- Are there specific theories about characters, recent plot twists, or the direction of the current arc?

CRITICAL RETRIEVAL EVALUATION:
Evaluate the quality of the search results provided.
- If they contain active, specific, and recent discussions (e.g. discussing specific events, chapters, or theories), set "has_active_discussion" to true and summarize them in 2-3 concise sentences, using only what the results say.
- If the results ONLY contain generic descriptions of the manga, shopping/sales pages, general wiki definitions, or old news, you MUST set "has_active_discussion" to false and set "top_discussion_summary" to the exact fallback string: "{FALLBACK_SUMMARY}".

Output your final answer as a raw JSON block with the following keys and values:
{{
  "has_active_discussion": true_or_false,
  "top_discussion_summary": "Your 2-3 sentence summary OR the exact fallback string",
  "evidence": {{"top_discussion_summary": {{"source": n, "quote": "words copied exactly from the result the summary is based on"}}}}
}}

Return ONLY the JSON block inside ```json and ``` code fence.
"""

    res = mcp_server.run_tool(
        "llm_search_tool",
        {
            "prompt": prompt,
            "series_name": series_name,
            "aliases": aliases,
            "search_query": f"{series_name} manga reddit discussion latest chapter",
            "temperature": 0.2,
            "require_sources": True,  # no sources -> no LLM call, nothing to summarise
        },
    )
    meta = res.get("grounding_metadata") or {}
    sources = meta.get("sources") or []

    if not sources:
        msg = f"No web search results about this series were available (search: {meta.get('search_status') or 'not run'})."
        return CommunityOutput(
            agent_status="fallback",
            series=series_name,
            top_discussion_summary=msg,
            message=msg,
            search_status=meta.get("search_status", ""),
            blocked=meta.get("blocked", 0),
        )

    try:
        data = extract_json_block(res["text"])
    except Exception as e:
        raise ValueError(f"Could not parse LLM community response: {e}")

    has_discussion = data.get("has_active_discussion") is True  # the string "false" is not a yes
    summary = str(data.get("top_discussion_summary") or "").strip()

    # Structural / Rule-based validation (Issue 3: Structural validation)
    # 1. If LLM reported false, force fallback
    # 2. If the summary matches or resembles the fallback string, force fallback
    # 3. If summary is too generic (e.g., less than 30 chars or just says "it's popular"), force fallback
    is_fallback_text = (
        not summary 
        or FALLBACK_SUMMARY.lower() in summary.lower()
        or len(summary) < 25
        or "popular series" in summary.lower() and len(summary) < 50
    )

    # The summary must rest on at least one quote copied verbatim from a search result
    claim = (data.get("evidence") or {}).get("top_discussion_summary") if isinstance(data.get("evidence"), dict) else None
    quote = str(claim.get("quote") or "") if isinstance(claim, dict) else ""
    proof = check_evidence(quote, claim, res.get("results") or []) if quote else None
    if proof and len(_content_words(summary) & _content_words(quote)) < 2:
        proof = None  # the quote must actually support the summary, not just exist somewhere in the results

    if not has_discussion or is_fallback_text or not proof:
        return CommunityOutput(
            agent_status="fallback",
            series=series_name,
            top_discussion_summary=FALLBACK_SUMMARY,
            message=FALLBACK_SUMMARY if has_discussion is False or is_fallback_text
            else "The summary could not be tied to a quote from the search results, so it is not shown.",
            sources=sources,
            search_status=meta.get("search_status", ""),
            model=meta.get("model", ""),
            blocked=meta.get("blocked", 0),
        )

    return CommunityOutput(
        agent_status="success",
        series=series_name,
        top_discussion_summary=summary[:800],
        message="Successfully retrieved community discussion.",
        sources=[proof["source"]],
        search_status=meta.get("search_status", ""),
        evidence={"summary": proof},
        model=meta.get("model", ""),
        blocked=meta.get("blocked", 0),
        screening=meta.get("guard", ""),
    )


def run(series_name: str, aliases: list[str] | None = None) -> CommunityOutput:
    """
    Main entry point. Fetches and validates community discussions.
    """
    try:
        return _llm_community_discussion(series_name, aliases)
    except Exception as e:
        normalized_err = normalize_error(e, "Community Context Agent")
        return CommunityOutput(
            agent_status="fallback",
            series=series_name,
            top_discussion_summary=FALLBACK_SUMMARY,
            message=normalized_err["message"],
        )
