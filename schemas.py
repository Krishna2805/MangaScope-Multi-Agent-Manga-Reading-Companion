"""
MangaScope — Output schemas for all agents and the final synthesized report.

Every agent sub-output includes an `agent_status` field: "success", "fallback" (it failed) or
"skipped" (the Coordinator did not run it).
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


# ── Agent Sub-Outputs ────────────────────────────────────────────────────────

class AnimeEntry(BaseModel):
    """One anime adaptation of the manga on AniList (a season, ONA or movie), with the user's watch progress."""
    anime_id: int
    title: str
    format: str = ""  # TV, TV_SHORT, ONA, MOVIE
    status: str = ""  # AniList media status: FINISHED, RELEASING, NOT_YET_RELEASED, ...
    episodes: Optional[int] = None  # episodes aired so far (or total when finished)
    start: tuple[int, int, int] = (9999, 12, 31)  # (year, month, day), for ordering
    user_status: Optional[str] = None  # the user's AniList anime-list status, None if not in their list
    user_progress: int = 0  # episodes the user has watched
    prequel_ids: Optional[list[int]] = None  # AniList PREQUEL links (the entry's own continuity); None = could not be read

    @property
    def aired(self) -> bool:
        return self.status in ("FINISHED", "RELEASING")

    @property
    def watched(self) -> bool:
        return self.user_status in ("COMPLETED", "REPEATING") or self.user_progress > 0

    @property
    def finished_watching(self) -> bool:
        return self.user_status in ("COMPLETED", "REPEATING") or (
            self.aired and self.episodes is not None and self.user_progress >= self.episodes
        )


class ProgressOutput(BaseModel):
    """Output from the Progress Agent (AniList reading status)."""
    agent_status: str = Field(default="success", description="'success' or 'fallback'")
    series: str = ""
    status: str = ""  # CURRENT, COMPLETED, PAUSED, DROPPED, PLANNING, REPEATING, NOT_IN_LIST; errors: NOT_FOUND, USER_NOT_FOUND, API_ERROR, ERROR
    chapters_read: int = 0
    volumes_read: int = 0
    user_score: Optional[float] = None
    manga_status: Optional[str] = None  # AniList manga status e.g. FINISHED, RELEASING
    total_chapters: Optional[int] = None  # Total chapters if finished/tracked
    aliases: list[str] = Field(default_factory=list)  # other AniList titles (romaji/english), for web search matching
    anime_entries: list[AnimeEntry] = Field(default_factory=list)  # AniList anime adaptations + user's watch progress
    anime_list_error: str = ""  # set when the user's anime list could not be read
    message: str = ""  # Human-readable status/error message


class AdaptationOutput(BaseModel):
    """Output from the Adaptation Tracker Agent."""
    agent_status: str = Field(default="success", description="'success' or 'fallback'")
    series: str = ""
    anime_status: str = ""  # ONGOING, FINISHED, NO_ADAPTATION
    anime_episodes_aired: Optional[int] = None
    safe_resume_chapter: Optional[int] = None
    confidence: str = "unknown"  # high (user-locked, or nothing to skip), low (fan wiki or quoted web source), unknown
    note: str = ""
    message: str = ""  # Standardised status/error message
    sources: list[str] = Field(default_factory=list)  # URLs the estimate was grounded on
    search_status: str = ""  # ok, no_results, off_target, blocked, failed, cached, fan_wiki ("" = not searched)
    basis: str = ""  # your_anime_progress, whole_anime, no_adaptation
    watched: str = ""  # human-readable summary of the user's anime progress
    evidence: dict[str, dict] = Field(default_factory=dict)  # field -> {"source": url, "quote": text}
    entries_used: list[dict] = Field(default_factory=list)  # per-anime mappings used (for Verify & Lock)
    model: str = ""  # Groq model that answered (empty if no LLM call)
    blocked: int = 0  # search results dropped as possible prompt injection
    screening: str = ""  # prompt-injection screening: on, off, unavailable ("" = no search)
    llm_calls: int = 0


class RecommendationOutput(BaseModel):
    """Output from the Recommendation Agent."""
    agent_status: str = Field(default="success", description="'success' or 'fallback'")
    next_arc: Optional[str] = None
    start_chapter: Optional[int] = None
    end_chapter: Optional[int] = None
    description: str = ""
    estimated_chapters_remaining: Optional[int] = None
    reading_priority: str = ""  # high (arc named), unknown (arc not verified), up_to_date
    message: str = ""  # Standardised status/error message
    sources: list[str] = Field(default_factory=list)
    search_status: str = ""
    evidence: dict[str, dict] = Field(default_factory=dict)
    model: str = ""
    blocked: int = 0
    screening: str = ""


class CommunityOutput(BaseModel):
    """Output from the Community Context Agent."""
    agent_status: str = Field(default="success", description="'success' or 'fallback'")
    series: str = ""
    top_discussion_summary: str = ""
    message: str = ""  # Standardised status/error message
    sources: list[str] = Field(default_factory=list)
    search_status: str = ""
    evidence: dict[str, dict] = Field(default_factory=dict)
    model: str = ""
    blocked: int = 0
    screening: str = ""



# ── Final Synthesized Report ─────────────────────────────────────────────────

class MangaScopeReport(BaseModel):
    """
    The Coordinator's report: one section per agent (run, failed or skipped).
    The result cards are rendered from this structure.
    """
    username: str
    series: str
    progress: ProgressOutput
    adaptation: AdaptationOutput
    recommendation: RecommendationOutput
    community_context: CommunityOutput
    generated_at: str = Field(default_factory=lambda: datetime.now().isoformat())


# ── Memory Schema ────────────────────────────────────────────────────────────

class SeriesMemoryEntry(BaseModel):
    """A single series entry stored in memory."""
    series: str
    chapters_read_at_last_run: int = 0
    recommendation_given: Optional[str] = None


class UserMemory(BaseModel):
    """Top-level memory structure persisted to memory.json."""
    username: str
    last_run: str = Field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d"))
    series_history: list[SeriesMemoryEntry] = Field(default_factory=list)
