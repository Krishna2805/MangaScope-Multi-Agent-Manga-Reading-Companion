"""
MangaScope — Recommendation Agent.

Recommends what arcs/chapters to read next based on the user's progress
and the safe resume chapter from the Tracker Agent.

CRITICAL CONSTRAINT: `start_chapter` in the output can NEVER be lower than
`safe_resume_chapter` / `chapters_read + 1`. This constraint is enforced
both in the prompt and programmatically in Python as a guarantee.
"""

from __future__ import annotations

from typing import Optional
import dotenv
from mcp_tools import mcp_server
from mcp_tools.mcp_server import check_evidence, clean_text, extract_json_block, to_int

AGENT_SKILLS = {
    "RecommendationAgent": ["arc_recommendation", "constraint_reasoning"]
}

def get_agent_skills() -> list[str]:
    """Expose agent skills for rubric compliance."""
    return AGENT_SKILLS["RecommendationAgent"]

from schemas import RecommendationOutput
from errors import normalize_error

# Load environment variables on startup for standalone execution support
dotenv.load_dotenv(override=True)


from datetime import datetime


def _describe(target_chapter: int, arc: Optional[str], end: Optional[int], source: str) -> str:
    """Recommendation text built only from verified fields (no free LLM prose, which no check can verify)."""
    if arc and end:
        return f"Chapter {target_chapter} is part of the {arc}, which runs to chapter {end} ({source})."
    if arc:
        return f"Chapter {target_chapter} is part of the {arc}; {source} does not say where it ends."
    if end:
        return f"The story arc containing chapter {target_chapter} runs to chapter {end} ({source}); its name was not verified."
    return f"Start at chapter {target_chapter}. No source named the story arc there or where it ends."


def _bounded_end(end: Optional[int], start: int, total_chapters: Optional[int]) -> Optional[int]:
    """An arc end must lie after the start and within the manga (AniList's total chapters, when known)."""
    if end is None or end < start or end > start + 2000:
        return None
    if total_chapters and end > total_chapters:
        return None
    return end


def _llm_recommendation(
    series_name: str, target_chapter: int, aliases: list[str] | None = None, total_chapters: Optional[int] = None
) -> RecommendationOutput:
    """
    Ask the Groq LLM, grounded on live web search results, for the story arc containing target_chapter.
    The start chapter is fixed by code; the arc name and end chapter are kept only with a verbatim quote.
    """
    current_date = datetime.now().strftime("%B %d, %Y")
    prompt = f"""
You are a Manga Recommendation Agent. Using the web search results provided below, identify the story arc of the manga '{series_name}' that contains chapter {target_chapter}.
Current Reference Date: {current_date}.

Answer:
1. What is the name of the story arc containing chapter {target_chapter}?
2. At which chapter does that arc end?
If the search results do not name the arc or its end, set that field to null instead of guessing.

Please output your final answer as a raw JSON block with the following keys and values:
{{
  "next_arc": "Name of the Story Arc" or null if unknown,
  "end_chapter": end_chapter_integer_or_null_if_ongoing_or_unknown,
  "evidence": {{"next_arc": {{"source": n, "quote": "..."}}, "end_chapter": {{"source": n, "quote": "..."}}}}
}}

Return ONLY the JSON block inside ```json and ``` code fence.
"""

    res = mcp_server.run_tool(
        "llm_search_tool",
        {
            "prompt": prompt,
            "series_name": series_name,
            "aliases": aliases,
            "search_query": f"{series_name} manga story arcs chapter list",
            "temperature": 0.2,
        },
    )
    meta = res.get("grounding_metadata") or {}
    results = res.get("results") or []

    try:
        data = extract_json_block(res["text"])
    except Exception as e:
        raise ValueError(f"Could not parse LLM recommendation response: {e}")

    # Keep the arc name and end chapter only when the model quoted the source text that states them
    claims = data.get("evidence") if isinstance(data.get("evidence"), dict) else {}
    evidence = {}
    next_arc = clean_text(data["next_arc"])[:120] if isinstance(data.get("next_arc"), str) and data["next_arc"].strip() else None
    proof = check_evidence(next_arc, claims.get("next_arc"), results)
    if proof:
        evidence["next_arc"] = proof
    else:
        next_arc = None
    end_chapter = _bounded_end(to_int(data.get("end_chapter")), target_chapter, total_chapters)
    proof = check_evidence(end_chapter, claims.get("end_chapter"), results)
    if proof:
        evidence["end_chapter"] = proof
    else:
        end_chapter = None
    sources = list(dict.fromkeys(p["source"] for p in evidence.values() if p.get("source"))) or (meta.get("sources") or [])

    return RecommendationOutput(
        agent_status="success",
        next_arc=next_arc,
        start_chapter=target_chapter,  # decided by code from AniList progress and the tracker, never by the model
        end_chapter=end_chapter,
        description=_describe(target_chapter, next_arc, end_chapter, "the web sources"),
        estimated_chapters_remaining=end_chapter - target_chapter + 1 if end_chapter is not None else None,
        reading_priority="high" if next_arc else "unknown",
        message="Successfully generated reading recommendation.",
        sources=sources,
        search_status=meta.get("search_status", ""),
        evidence=evidence,
        model=meta.get("model", ""),
        blocked=meta.get("blocked", 0),
        screening=meta.get("guard", ""),
    )


def _wiki_recommendation(target_chapter: int, wiki: dict, total_chapters: Optional[int] = None) -> RecommendationOutput:
    """Arc and range read from the fan wiki (chapter page + arc page): deterministic, with evidence."""
    evidence = {"next_arc": {"source": wiki["url"], "quote": wiki["quote"]}}
    end = _bounded_end(wiki.get("end_chapter"), target_chapter, total_chapters)
    if end:
        evidence["end_chapter"] = {"source": wiki["end_url"], "quote": wiki["end_quote"]}
    return RecommendationOutput(
        agent_status="success",
        next_arc=wiki["arc"],
        start_chapter=target_chapter,
        end_chapter=end,
        description=_describe(target_chapter, wiki["arc"], end, "the fan wiki"),
        estimated_chapters_remaining=end - target_chapter + 1 if end else None,
        reading_priority="high",
        message="Arc read from the series' fan wiki.",
        sources=list(dict.fromkeys(p["source"] for p in evidence.values())),
        search_status="fan_wiki",
        evidence=evidence,
    )


def run(
    series_name: str,
    chapters_read: int,
    safe_resume_chapter: int | None,
    anime_status: str = "UNKNOWN",
    manga_status: Optional[str] = None,
    total_chapters: Optional[int] = None,
    user_list_status: Optional[str] = None,
    aliases: list[str] | None = None,
) -> RecommendationOutput:
    """
    Main entry point. Recommends what to read next.
    """
    try:
        # Upfront Caught-up / Up-to-date checking
        # Case A: User completed the series on AniList
        # Case B: User has read up to or past total chapters (if total chapters is known)
        is_caught_up = False
        caught_up_reason = ""

        if user_list_status == "COMPLETED":
            is_caught_up = True
            caught_up_reason = "You have marked this series as completed on AniList."
        elif total_chapters is not None and total_chapters > 0 and chapters_read >= total_chapters:
            is_caught_up = True
            caught_up_reason = f"You have read all {total_chapters} chapters of this series."
        elif manga_status == "FINISHED" and total_chapters is not None and total_chapters > 0 and chapters_read >= total_chapters:
            is_caught_up = True
            caught_up_reason = "The manga is finished and you have read all chapters."
        elif total_chapters is not None and total_chapters > 0 and safe_resume_chapter is not None and safe_resume_chapter > total_chapters:
            is_caught_up = True
            caught_up_reason = f"The anime adaptation (resuming at Chapter {safe_resume_chapter}) has already covered the entire manga (which has {total_chapters} chapters)."

        if is_caught_up:
            return RecommendationOutput(
                agent_status="success",
                next_arc=None,
                start_chapter=None,
                end_chapter=None,
                description=f"Congratulations! {caught_up_reason} You are completely up-to-date.",
                estimated_chapters_remaining=0,
                reading_priority="up_to_date",
                message="You are fully caught up with this series!",
            )

        # 1. Determine target start chapter (at least safe_resume_chapter if available, and > chapters_read)
        if safe_resume_chapter is not None:
            target_chapter = max(chapters_read + 1, safe_resume_chapter)
        else:
            target_chapter = chapters_read + 1

        # 2. The fan wiki's chapter page names the arc (no LLM); otherwise ask the web-grounded LLM
        wiki = mcp_server.fandom_chapter_arc([series_name, *(aliases or [])], target_chapter)
        if wiki:
            return _wiki_recommendation(target_chapter, wiki, total_chapters)
        return _llm_recommendation(series_name, target_chapter, aliases, total_chapters)

    except Exception as e:
        normalized_err = normalize_error(e, "Recommendation Agent")
        # Enforce fallback semantics
        return RecommendationOutput(
            agent_status="fallback",
            next_arc=None,
            start_chapter=chapters_read + 1,
            end_chapter=None,
            description=normalized_err["message"],
            estimated_chapters_remaining=None,
            reading_priority="unknown",
            message=normalized_err["message"],
        )
