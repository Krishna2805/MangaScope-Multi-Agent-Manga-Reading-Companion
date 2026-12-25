"""Unit tests for coordinator.py: validation stop, caught-up rules, failure cascading, contract clamping, memory/trace writes."""

import json
import os
import pytest

import coordinator
import memory
from agents import community_agent, progress_agent, recommendation_agent, tracker_agent
from schemas import AdaptationOutput, CommunityOutput, ProgressOutput, RecommendationOutput


class TestCheckUpToDate:
    @pytest.mark.parametrize(
        "chapters_read,total_chapters,status,expected",
        [
            (0, None, "COMPLETED", True),
            (50, 100, "COMPLETED", True),
            (100, 100, "CURRENT", True),
            (101, 100, "CURRENT", True),
            (99, 100, "CURRENT", False),
            (50, 0, "CURRENT", False),  # total_chapters=0 must not trigger caught-up
            (50, None, "CURRENT", False),
        ],
    )
    def test_up_to_date_boundaries(self, chapters_read, total_chapters, status, expected):
        caught_up, _ = coordinator._check_up_to_date(chapters_read, total_chapters, status)
        assert caught_up is expected


class TestCoordinatorFlow:
    def test_validation_failure_stops_before_progress_memory_or_trace(self, monkeypatch):
        monkeypatch.setattr(progress_agent, "run", lambda *a: (_ for _ in ()).throw(AssertionError("progress called")))
        res = coordinator.run("x", "Frieren")  # username too short
        assert res.report is None
        assert "between 2 and 50" in res.validation_error
        assert not os.path.exists(os.environ["MANGASCOPE_TRACE_FILE"])
        assert not os.path.exists(memory.MEMORY_FILE)

    def test_not_in_list_does_not_save_memory_but_runs_tracker_and_rec(self, monkeypatch):
        monkeypatch.setattr(
            progress_agent,
            "run",
            lambda u, s: ProgressOutput(agent_status="success", series="Frieren: Beyond", status="NOT_IN_LIST", chapters_read=0, total_chapters=140),
        )
        monkeypatch.setattr(
            tracker_agent,
            "run",
            lambda **kw: AdaptationOutput(agent_status="success", series="Frieren: Beyond", anime_status="FINISHED", safe_resume_chapter=61, confidence="low", llm_calls=0),
        )
        monkeypatch.setattr(
            recommendation_agent,
            "run",
            lambda *a, **kw: RecommendationOutput(agent_status="success", next_arc="El Dorado", start_chapter=61, end_chapter=104, estimated_chapters_remaining=44, reading_priority="high", search_status="fan_wiki"),
        )
        steps = []
        res = coordinator.run("alice", "Frieren", on_step=lambda k, m: steps.append((k, m)))
        assert res.report is not None
        assert res.report.series == "Frieren: Beyond"
        assert res.report.community_context.agent_status == "skipped"
        assert memory.load_memory("alice") is None  # NOT_IN_LIST must NOT be saved
        assert os.path.exists(os.environ["MANGASCOPE_TRACE_FILE"])
        assert ("progress", "Done — NOT_IN_LIST") in steps
        # Fan wiki recommendation leaves tool_calls empty in execution_trace
        rec_trace = next(e for e in res.execution_trace if e["agent"] == "RecommendationAgent")
        assert rec_trace["tool_calls"] == []

    def test_memory_lookup_uses_resolved_series_title_and_zero_chapters_omits_note(self, monkeypatch):
        memory.save_memory("alice", "Frieren: Beyond Journey's End", 0)
        monkeypatch.setattr(
            progress_agent,
            "run",
            lambda u, s: ProgressOutput(agent_status="success", series="Frieren: Beyond Journey's End", status="CURRENT", chapters_read=10, total_chapters=140),
        )
        monkeypatch.setattr(
            tracker_agent,
            "run",
            lambda **kw: AdaptationOutput(agent_status="success", series="Frieren: Beyond Journey's End", anime_status="FINISHED", safe_resume_chapter=61, confidence="low"),
        )
        monkeypatch.setattr(
            recommendation_agent,
            "run",
            lambda *a, **kw: RecommendationOutput(agent_status="success", start_chapter=61, reading_priority="unknown"),
        )
        res = coordinator.run("alice", "Frieren")
        assert res.memory_note == ""  # 0 chapters read previously -> no note

        # Now save 25 and re-run with typed alias "Frieren": memory note must find chapter 25 via resolved title
        memory.save_memory("alice", "Frieren: Beyond Journey's End", 25)
        res2 = coordinator.run("alice", "Frieren")
        assert res2.memory_note == "Last time you checked, you were at Chapter 25."

    def test_tracker_failure_skips_recommendation_and_community_runs_when_requested(self, monkeypatch):
        monkeypatch.setattr(
            progress_agent,
            "run",
            lambda u, s: ProgressOutput(agent_status="success", series="Show", status="CURRENT", chapters_read=5),
        )
        monkeypatch.setattr(tracker_agent, "run", lambda **kw: (_ for _ in ()).throw(RuntimeError("tracker crashed")))
        monkeypatch.setattr(
            recommendation_agent,
            "run",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("recommendation must not run")),
        )
        monkeypatch.setattr(
            community_agent,
            "run",
            lambda *a: CommunityOutput(agent_status="success", series="Show", top_discussion_summary="Buzz", search_status="ok"),
        )

        res = coordinator.run("alice", "Show", fetch_community=True)
        assert res.report.adaptation.agent_status == "fallback"
        assert res.report.recommendation.agent_status == "fallback"
        assert "Adaptation Tracker failed" in res.report.recommendation.message
        assert res.report.community_context.agent_status == "success"

    def test_contract_clamps_start_chapter_and_recalculates_remaining_and_warns_unknown_anime_end(self, monkeypatch):
        monkeypatch.setattr(
            progress_agent,
            "run",
            lambda u, s: ProgressOutput(agent_status="success", series="Show", status="CURRENT", chapters_read=20, total_chapters=100),
        )
        monkeypatch.setattr(
            tracker_agent,
            "run",
            lambda **kw: AdaptationOutput(agent_status="success", series="Show", anime_status="FINISHED", safe_resume_chapter=None, confidence="unknown"),
        )
        # Simulate recommendation returning too-low start_chapter=5 and end_chapter=30
        monkeypatch.setattr(
            recommendation_agent,
            "run",
            lambda *a, **kw: RecommendationOutput(
                agent_status="success",
                next_arc="Arc A",
                start_chapter=5,
                end_chapter=30,
                description="Arc A.",
                estimated_chapters_remaining=26,
                reading_priority="high",
            ),
        )
        res = coordinator.run("alice", "Show")
        rec = res.report.recommendation
        assert rec.start_chapter == 21  # clamped to chapters_read + 1
        assert rec.estimated_chapters_remaining == 10  # 30 - 21 + 1
        assert "manga chapter matching your anime progress is unknown" in rec.description

        # If end_chapter < min_required_chapter after clamp, remaining becomes None
        monkeypatch.setattr(
            recommendation_agent,
            "run",
            lambda *a, **kw: RecommendationOutput(
                agent_status="success",
                next_arc="Old Arc",
                start_chapter=5,
                end_chapter=15,
                description="Old Arc.",
                estimated_chapters_remaining=11,
                reading_priority="high",
            ),
        )
        res2 = coordinator.run("alice", "Show")
        assert res2.report.recommendation.start_chapter == 21
        assert res2.report.recommendation.estimated_chapters_remaining is None

    def test_caught_up_with_fetch_community_still_runs_community(self, monkeypatch):
        monkeypatch.setattr(
            progress_agent,
            "run",
            lambda u, s: ProgressOutput(agent_status="success", series="Show", status="COMPLETED", chapters_read=100, total_chapters=100),
        )
        monkeypatch.setattr(
            community_agent,
            "run",
            lambda *a: CommunityOutput(agent_status="success", series="Show", top_discussion_summary="Finale buzz", search_status="ok"),
        )
        res = coordinator.run("alice", "Show", fetch_community=True)
        assert res.report.adaptation.agent_status == "skipped"
        assert res.report.recommendation.reading_priority == "up_to_date"
        assert res.report.community_context.agent_status == "success"
        # Saved to memory with recommendation_given=None
        assert memory.get_previous_chapters("alice", "Show") == 100

    def test_recommendation_and_community_exceptions_produce_fallbacks(self, monkeypatch):
        monkeypatch.setattr(
            progress_agent,
            "run",
            lambda u, s: ProgressOutput(agent_status="success", series="Show", status="CURRENT", chapters_read=10, total_chapters=100),
        )
        monkeypatch.setattr(
            tracker_agent,
            "run",
            lambda **kw: AdaptationOutput(agent_status="success", series="Show", anime_status="FINISHED", safe_resume_chapter=20, confidence="low"),
        )
        monkeypatch.setattr(recommendation_agent, "run", lambda *a, **kw: (_ for _ in ()).throw(ValueError("rec boom")))
        monkeypatch.setattr(community_agent, "run", lambda *a: (_ for _ in ()).throw(RuntimeError("comm boom")))

        res = coordinator.run("alice", "Show", fetch_community=True)
        assert res.report.recommendation.agent_status == "fallback"
        assert "rec boom" in res.report.recommendation.message
        assert res.report.community_context.agent_status == "fallback"
        assert "Unexpected" in res.report.community_context.message or "unexpected" in res.report.community_context.message

