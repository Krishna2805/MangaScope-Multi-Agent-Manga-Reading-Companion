"""
MangaScope — Coordinator Agent.

The orchestrator. Receives user input, calls each agent in sequence,
handles failures gracefully, and synthesizes the final MangaScopeReport.

Data flow (linear, not parallel):
  1. Validate input via guardrails
  2. Call Progress Agent → AniList reading status
  3. Load memory for personalization context
  4. Stop early if the lookup failed or the user has read the whole manga
  5. Call Adaptation Tracker Agent → anime-to-manga chapter mapping
  6. Call Recommendation Agent → arc/chapter recommendation
  7. Call Community Context Agent → discussion summary (only when fetch_community is set)
  8. Contract checks, synthesize all outputs into MangaScopeReport, save to memory and the trace file

Error handling: Each agent call is wrapped in try/except. On failure, the
Coordinator fills in a fallback output with agent_status="fallback" and a
human-readable message; an agent that does not run gets agent_status="skipped".
The report is never missing a section (it is None only when the input fails validation).
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Callable, Optional

from schemas import (
    MangaScopeReport,
    ProgressOutput,
    AdaptationOutput,
    RecommendationOutput,
    CommunityOutput,
)
from guardrails import validate_and_sanitize
from memory import save_memory, get_previous_chapters
from agents import progress_agent, tracker_agent, recommendation_agent, community_agent
from errors import normalize_error


# ── Fallback Factories ───────────────────────────────────────────────────────

def _fallback_progress(series: str, error: str = "") -> ProgressOutput:
    return ProgressOutput(
        agent_status="fallback",
        series=series,
        status="ERROR",
        message=error or "Progress Agent failed unexpectedly.",
    )


def _fallback_adaptation(series: str, error: str = "") -> AdaptationOutput:
    msg = error or "Adaptation Tracker failed unexpectedly."
    return AdaptationOutput(
        agent_status="fallback",
        series=series,
        anime_status="UNKNOWN",
        confidence="unknown",
        note=msg,
        message=msg,
    )


def _fallback_recommendation(error: str = "") -> RecommendationOutput:
    msg = error or "Recommendation Agent failed unexpectedly."
    return RecommendationOutput(
        agent_status="fallback",
        description=msg,
        reading_priority="unknown",
        message=msg,
    )


def _fallback_community(series: str, error: str = "") -> CommunityOutput:
    msg = error or "Community Context Agent failed unexpectedly."
    return CommunityOutput(
        agent_status="fallback",
        series=series,
        top_discussion_summary=msg,
        message=msg,
    )


# ── Orchestration ────────────────────────────────────────────────────────────

class CoordinatorResult:
    """Wraps the final report along with metadata the UI needs."""
    def __init__(self):
        self.report: Optional[MangaScopeReport] = None
        self.validation_error: str = ""
        self.memory_note: str = ""
        self.trace: list[str] = []  # Human-readable trace, saved with the structured one
        self.execution_trace: list[dict] = []  # Structured trace of agent/tool calls


def _check_up_to_date(
    chapters_read: int,
    total_chapters: Optional[int],
    user_list_status: str
) -> tuple[bool, str]:
    """Single source of truth to check if the user is caught up with the manga."""
    if user_list_status == "COMPLETED":
        return True, "User marked the series as completed on AniList."
    if total_chapters is not None and total_chapters > 0 and chapters_read >= total_chapters:
        return True, f"User has read all {total_chapters} chapters of the series."
    return False, ""


def run(
    username: str,
    series_name: str,
    on_step: Optional[Callable[[str, str], None]] = None,
    fetch_community: bool = False,
) -> CoordinatorResult:
    """
    Main entry point. Orchestrates all agents and produces the final report.

    Args:
        username: AniList username.
        series_name: Manga series to look up.
        on_step: Optional callback(step_name, status_message) for UI updates.
                 Called before and after each agent run.
        fetch_community: If True, execute the search-grounded Community Agent.

    Returns:
        CoordinatorResult with the final report and metadata.
    """
    result = CoordinatorResult()
    result.trace.append(f"[Start] Initiating MangaScope run for user '{username}' on series '{series_name}'.")

    def step(name: str, msg: str) -> None:
        if on_step:
            on_step(name, msg)

    # ── Step 0: Validate input ───────────────────────────────────────────
    is_valid, error_msg, username, series_name = validate_and_sanitize(username, series_name)
    if not is_valid:
        result.validation_error = error_msg
        result.trace.append(f"[Validation] Input validation failed: {error_msg}")
        return result

    # ── Step 1: Progress Agent ───────────────────────────────────────────
    step("progress", "Querying AniList...")
    try:
        progress = progress_agent.run(username, series_name)
        result.trace.append(
            f"[Progress] AniList check complete. status={progress.status}, "
            f"chapters_read={progress.chapters_read}, total_chapters={progress.total_chapters}, "
            f"manga_status={progress.manga_status}."
        )
        result.execution_trace.append({
            "agent": "ProgressAgent",
            "skill_used": "anilist_query",
            "input": f"username={username}, series_name={series_name}",
            "output_summary": f"status={progress.status}, chapters_read={progress.chapters_read}",
            "tool_calls": ["mcp.anilist_graphql_tool"]
        })
    except Exception as e:
        norm = normalize_error(e, "Progress Agent")
        progress = _fallback_progress(series_name, norm)
        result.trace.append(f"[Progress] Agent failed: {norm}")
        result.execution_trace.append({
            "agent": "ProgressAgent",
            "skill_used": "anilist_query",
            "input": f"username={username}, series_name={series_name}",
            "output_summary": f"failed: {norm}",
            "tool_calls": ["mcp.anilist_graphql_tool"]
        })
    step("progress", f"Done — {progress.status}")

    # ── Step 1.2: Load memory (personalization only), stored under AniList's title, not the typed one ──
    prev_chapters = get_previous_chapters(username, progress.series or series_name)
    if prev_chapters:
        result.memory_note = f"Last time you checked, you were at Chapter {prev_chapters}."
        result.trace.append(f"[Memory] Found previous reading point for '{username}': Chapter {prev_chapters}.")

    # ── Step 1.5: Programmatic Up-to-Date Verification ──────────────────
    is_caught_up, caught_up_reason = _check_up_to_date(
        chapters_read=progress.chapters_read,
        total_chapters=progress.total_chapters,
        user_list_status=progress.status,
    )

    lookup_failed = progress.status in ("NOT_FOUND", "API_ERROR", "USER_NOT_FOUND", "ERROR")

    if lookup_failed:
        # AniList could not confirm the user/title: no LLM calls, nothing cached, memory untouched
        result.trace.append(f"[Stop] AniList lookup failed ({progress.status}). Skipping tracker and recommendation.")
        adaptation = AdaptationOutput(
            agent_status="skipped",
            series=progress.series or series_name,
            anime_status="UNKNOWN",
            message="Skipped because the AniList lookup failed.",
        )
        recommendation = RecommendationOutput(
            agent_status="skipped",
            reading_priority="unknown",
            message="Skipped because the AniList lookup failed.",
        )
        step("tracker", "Skipped — AniList lookup failed")
        step("recommendation", "Skipped — AniList lookup failed")

    elif is_caught_up:
        # User is caught up: skip tracking and recommendations programmatically
        result.trace.append(f"[CaughtUp] Upfront caught-up trigger hit: {caught_up_reason}. Skipping tracker and LLM recommendation.")
        
        adaptation = AdaptationOutput(
            agent_status="skipped",
            series=progress.series or series_name,
            anime_status="UNKNOWN",
            safe_resume_chapter=None,
            confidence="high",
            note="Skipped because user is fully caught up with the manga.",
            message="Skipped. Series caught up.",
        )
        
        recommendation = RecommendationOutput(
            agent_status="success",
            next_arc=None,
            start_chapter=None,
            end_chapter=None,
            description=f"Congratulations! {caught_up_reason} You are completely up-to-date.",
            estimated_chapters_remaining=0,
            reading_priority="up_to_date",
            message="You are fully caught up with this series!",
        )
        
        result.execution_trace.append({
            "agent": "TrackerAgent",
            "skill_used": "skipped (user caught up)",
            "input": f"series={progress.series or series_name}",
            "output_summary": "skipped",
            "tool_calls": []
        })
        result.execution_trace.append({
            "agent": "RecommendationAgent",
            "skill_used": "skipped (user caught up)",
            "input": f"chapters_read={progress.chapters_read}",
            "output_summary": "reading_priority=up_to_date",
            "tool_calls": []
        })
        
        step("tracker", "Skipped — Caught up")
        step("recommendation", "Skipped — Caught up")

    else:
        # ── Step 2: Adaptation Tracker Agent ─────────────────────────────────
        step("tracker", "Mapping anime to manga chapters...")
        try:
            adaptation = tracker_agent.run(
                series_name=progress.series or series_name,
                anime_entries=progress.anime_entries,
                aliases=progress.aliases,
                anime_list_error=progress.anime_list_error,
                manga_chapters=progress.total_chapters,
            )
            result.trace.append(
                f"[Tracker] Mapping complete. anime_status={adaptation.anime_status}, "
                f"safe_resume_chapter={adaptation.safe_resume_chapter}, confidence={adaptation.confidence}."
            )
            tool_used = ["mcp.llm_search_tool"] * adaptation.llm_calls
            result.execution_trace.append({
                "agent": "TrackerAgent",
                "skill_used": "anime_manga_mapping",
                "input": f"series_name={progress.series or series_name}",
                "output_summary": f"basis={adaptation.basis}, anime_status={adaptation.anime_status}, safe_resume={adaptation.safe_resume_chapter}, confidence={adaptation.confidence}",
                "tool_calls": tool_used
            })
        except Exception as e:
            norm = normalize_error(e, "Adaptation Tracker")
            adaptation = _fallback_adaptation(series_name, norm)
            result.trace.append(f"[Tracker] Agent failed: {norm}")
            result.execution_trace.append({
                "agent": "TrackerAgent",
                "skill_used": "anime_manga_mapping",
                "input": f"series_name={progress.series or series_name}",
                "output_summary": f"failed: {norm}",
                "tool_calls": ["mcp.llm_search_tool"]
            })
        step("tracker", f"Done — confidence: {adaptation.confidence}")

        # ── Step 3: Recommendation Agent (Dependency Chain Guard) ────────────
        # Without a safe resume chapter the recommendation simply starts at chapters_read + 1
        tracker_failed = adaptation.agent_status == "fallback"
        
        if tracker_failed:
            # Block recommendation agent from running with invalid bounds
            recommendation = _fallback_recommendation("Skipped because Adaptation Tracker failed to determine chapter mapping.")
            result.trace.append("[Recommendation] Tracker failed. Skipping recommendation LLM call to prevent inconsistent outputs.")
            result.execution_trace.append({
                "agent": "RecommendationAgent",
                "skill_used": "skipped (tracker failed)",
                "input": f"chapters_read={progress.chapters_read}",
                "output_summary": "skipped",
                "tool_calls": []
            })
            step("recommendation", "Skipped — Tracker failed")
        else:
            step("recommendation", "Finding arcs to read...")
            try:
                recommendation = recommendation_agent.run(
                    series_name=progress.series or series_name,
                    chapters_read=progress.chapters_read,
                    safe_resume_chapter=adaptation.safe_resume_chapter,
                    total_chapters=progress.total_chapters,
                    aliases=progress.aliases,
                )
                result.trace.append(
                    f"[Recommendation] Generated. next_arc={recommendation.next_arc}, "
                    f"start_chapter={recommendation.start_chapter}, priority={recommendation.reading_priority}."
                )
                result.execution_trace.append({
                    "agent": "RecommendationAgent",
                    "skill_used": "arc_recommendation",
                    "input": f"chapters_read={progress.chapters_read}, safe_resume={adaptation.safe_resume_chapter}",
                    "output_summary": f"next_arc={recommendation.next_arc}, start_chapter={recommendation.start_chapter}",
                    # the fan wiki or the caught-up check may have answered without the LLM tool
                    "tool_calls": [] if recommendation.search_status == "fan_wiki" or recommendation.reading_priority == "up_to_date"
                    else ["mcp.llm_search_tool"]
                })
            except Exception as e:
                norm = normalize_error(e, "Recommendation Agent")
                recommendation = _fallback_recommendation(norm)
                result.trace.append(f"[Recommendation] Agent failed: {norm}")
                result.execution_trace.append({
                    "agent": "RecommendationAgent",
                    "skill_used": "arc_recommendation",
                    "input": f"chapters_read={progress.chapters_read}, safe_resume={adaptation.safe_resume_chapter}",
                    "output_summary": f"failed: {norm}",
                    "tool_calls": ["mcp.llm_search_tool"]
                })
            step("recommendation", f"Done — priority: {recommendation.reading_priority}")

    # ── Step 4: Community Context Agent ──────────────────────────────────
    if fetch_community and not lookup_failed:
        step("community", "Fetching community discussion...")
        try:
            community = community_agent.run(progress.series or series_name, progress.aliases)
            result.trace.append(f"[Community] Fetch complete. Status={community.agent_status}, search={community.search_status}.")
            result.execution_trace.append({
                "agent": "CommunityAgent",
                "skill_used": "web_retrieval",
                "input": f"series={progress.series or series_name}",
                "output_summary": f"status={community.agent_status}, search={community.search_status}",
                "tool_calls": ["mcp.llm_search_tool"]
            })
        except Exception as e:
            norm = normalize_error(e, "Community Context Agent")
            community = _fallback_community(series_name, norm)
            result.trace.append(f"[Community] Agent failed: {norm}")
            result.execution_trace.append({
                "agent": "CommunityAgent",
                "skill_used": "web_retrieval",
                "input": f"series={progress.series or series_name}",
                "output_summary": f"failed: {norm}",
                "tool_calls": ["mcp.llm_search_tool"]
            })
        step("community", "Done")
    else:
        community = CommunityOutput(
            agent_status="skipped",
            series=progress.series or series_name,
            top_discussion_summary="Community buzz may contain spoilers. Click below to fetch.",
            message="Skipped to prevent spoilers and optimize API usage.",
        )
        result.trace.append("[Community] Skipped on-demand community context retrieval.")
        result.execution_trace.append({
            "agent": "CommunityAgent",
            "skill_used": "skipped (on-demand protection)",
            "input": f"series={progress.series or series_name}",
            "output_summary": "skipped",
            "tool_calls": []
        })
        step("community", "Skipped")

    # ── Step 4.5: Coordinator-Level Contract Enforcement ──────────────────
    result.trace.append("[Contract] Re-validating schema constraints...")
    
    # Enforce Safe Resume bounds constraint
    if recommendation.agent_status == "success" and recommendation.reading_priority != "up_to_date":
        min_required_chapter = progress.chapters_read + 1
        if adaptation.safe_resume_chapter is not None:
            min_required_chapter = max(min_required_chapter, adaptation.safe_resume_chapter)
        
        if recommendation.start_chapter is None or recommendation.start_chapter < min_required_chapter:
            old_start = recommendation.start_chapter
            recommendation.start_chapter = min_required_chapter
            result.trace.append(f"[Contract] Enforced Constraint: recommendation.start_chapter corrected from {old_start} to {min_required_chapter}.")
            
            # Recalculate remaining chapters if possible
            if recommendation.end_chapter is not None and recommendation.end_chapter >= min_required_chapter:
                recommendation.estimated_chapters_remaining = recommendation.end_chapter - min_required_chapter + 1
            else:
                recommendation.estimated_chapters_remaining = None

    # Unknown anime end point: the recommendation starts at chapters_read + 1, so warn anime watchers
    if (recommendation.agent_status == "success" and recommendation.reading_priority != "up_to_date"
            and adaptation.agent_status == "success" and adaptation.safe_resume_chapter is None):
        recommendation.description += (
            " [The manga chapter matching your anime progress is unknown, so this starts right after your"
            " manga progress; chapters the anime covered may come first.]"
        )

    result.trace.append("[Contract] Re-validation complete. Outputs are guaranteed consistent.")

    # ── Step 5: Synthesize report ────────────────────────────────────────
    report = MangaScopeReport(
        username=username,
        series=progress.series or series_name,
        progress=progress,
        adaptation=adaptation,
        recommendation=recommendation,
        community_context=community,
        generated_at=datetime.now().isoformat(),
    )
    result.report = report

    # ── Step 6: Save memory (only after a successful lookup of a title in the user's list) ──
    try:
        if progress.agent_status == "success" and progress.status != "NOT_IN_LIST":
            save_memory(
                username=username,
                series=progress.series or series_name,
                chapters_read=progress.chapters_read,
                recommendation_given=recommendation.next_arc,
            )
    except Exception:
        pass  # Memory save failure is non-critical

    # ── Step 7: Save Trace Log to Project Workspace ───────────────────────
    try:
        trace_file = os.environ.get("MANGASCOPE_TRACE_FILE") or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "mangascope_trace.json"
        )
        with open(trace_file, "w", encoding="utf-8") as tf:
            json.dump({
                "timestamp": datetime.now().isoformat(),
                "username": username,
                "series": series_name,
                "trace": result.trace,
                "execution_trace": result.execution_trace
            }, tf, indent=2, ensure_ascii=False)
    except Exception:
        pass

    return result
