"""Unit tests for schemas.py models and AnimeEntry properties."""

import pytest
from pydantic import ValidationError

from schemas import AnimeEntry, MangaScopeReport, ProgressOutput, AdaptationOutput, RecommendationOutput, CommunityOutput, UserMemory


class TestAnimeEntryProperties:
    @pytest.mark.parametrize(
        "status,expected",
        [
            ("FINISHED", True),
            ("RELEASING", True),
            ("NOT_YET_RELEASED", False),
            ("CANCELLED", False),
            ("", False),
        ],
    )
    def test_aired(self, status, expected):
        e = AnimeEntry(anime_id=1, title="Show", status=status)
        assert e.aired is expected

    @pytest.mark.parametrize(
        "user_status,user_progress,expected",
        [
            (None, 0, False),
            ("PLANNING", 0, False),
            ("CURRENT", 0, False),
            ("CURRENT", 1, True),
            ("PAUSED", 3, True),
            ("DROPPED", 2, True),
            ("COMPLETED", 0, True),
            ("REPEATING", 0, True),
        ],
    )
    def test_watched(self, user_status, user_progress, expected):
        e = AnimeEntry(anime_id=1, title="Show", status="FINISHED", episodes=12, user_status=user_status, user_progress=user_progress)
        assert e.watched is expected

    @pytest.mark.parametrize(
        "status,episodes,user_status,user_progress,expected",
        [
            ("FINISHED", 12, "COMPLETED", 0, True),
            ("FINISHED", 12, "REPEATING", 0, True),
            ("FINISHED", 12, "CURRENT", 11, False),
            ("FINISHED", 12, "CURRENT", 12, True),
            ("FINISHED", 12, "CURRENT", 13, True),
            ("RELEASING", 10, "CURRENT", 10, True),
            ("RELEASING", None, "CURRENT", 10, False),
            ("NOT_YET_RELEASED", 0, "CURRENT", 0, False),  # not aired -> not finished even if 0 >= 0
            ("FINISHED", None, "CURRENT", 5, False),
        ],
    )
    def test_finished_watching(self, status, episodes, user_status, user_progress, expected):
        e = AnimeEntry(
            anime_id=1,
            title="Show",
            status=status,
            episodes=episodes,
            user_status=user_status,
            user_progress=user_progress,
        )
        assert e.finished_watching is expected


class TestSchemaValidationAndDefaults:
    def test_user_memory_rejects_bad_nested_types(self):
        with pytest.raises(ValidationError):
            UserMemory(username="alice", series_history=[{"series": "One Piece", "chapters_read_at_last_run": "bad"}])

    def test_report_defaults_and_nested_structure(self):
        report = MangaScopeReport(
            username="alice",
            series="One Piece",
            progress=ProgressOutput(series="One Piece", status="CURRENT", chapters_read=100),
            adaptation=AdaptationOutput(series="One Piece", anime_status="ONGOING"),
            recommendation=RecommendationOutput(start_chapter=101),
            community_context=CommunityOutput(series="One Piece"),
        )
        assert report.progress.agent_status == "success"
        assert report.adaptation.confidence == "unknown"
        assert report.adaptation.llm_calls == 0
        assert report.recommendation.start_chapter == 101
        assert report.generated_at  # ISO timestamp populated
