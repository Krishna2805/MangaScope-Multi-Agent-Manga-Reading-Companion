"""Unit tests for agents/recommendation_agent.py."""

import json
import pytest

from agents import recommendation_agent
from mcp_tools import mcp_server


class TestDescribeAndBoundedEnd:
    @pytest.mark.parametrize(
        "target,arc,end,expected_substr",
        [
            (10, "East Blue", 100, "East Blue, which runs to chapter 100 (wiki)"),
            (10, "East Blue", None, "does not say where it ends"),
            (10, None, 100, "its name was not verified"),
            (10, None, None, "Start at chapter 10. No source named"),
        ],
    )
    def test_describe_all_four_branches(self, target, arc, end, expected_substr):
        assert expected_substr in recommendation_agent._describe(target, arc, end, "wiki")

    @pytest.mark.parametrize(
        "end,start,total,expected",
        [
            (None, 10, 100, None),
            (9, 10, 100, None),  # before start
            (10, 10, 100, 10),   # single-chapter arc allowed
            (2010, 10, None, 2010),  # start + 2000 boundary allowed
            (2011, 10, None, None),  # start + 2001 rejected
            (100, 10, 100, 100),  # equal to total_chapters allowed
            (101, 10, 100, None),  # past total_chapters rejected
        ],
    )
    def test_bounded_end_limits(self, end, start, total, expected):
        assert recommendation_agent._bounded_end(end, start, total) == expected


class TestRecommendationRun:
    def test_anime_past_total_chapters_short_circuits_without_wiki_or_llm(self, monkeypatch):
        monkeypatch.setattr(mcp_server, "fandom_chapter_arc", lambda *a: (_ for _ in ()).throw(AssertionError("wiki called")))
        monkeypatch.setattr(mcp_server, "run_tool", lambda *a: (_ for _ in ()).throw(AssertionError("llm called")))
        out = recommendation_agent.run("Show", chapters_read=10, safe_resume_chapter=109, total_chapters=108)
        assert (out.agent_status, out.reading_priority, out.estimated_chapters_remaining, out.start_chapter) == ("success", "up_to_date", 0, None)

    def test_target_chapter_clamps_to_max_of_read_plus_1_and_safe_resume(self, monkeypatch):
        seen_chapters = []
        monkeypatch.setattr(
            mcp_server,
            "fandom_chapter_arc",
            lambda titles, ch: seen_chapters.append(ch) or {"arc": "Sky Arc", "url": "https://w.com", "quote": "q", "end_chapter": 80, "end_url": "https://w.com/a", "end_quote": "eq"},
        )
        out1 = recommendation_agent.run("Show", chapters_read=50, safe_resume_chapter=30)
        out2 = recommendation_agent.run("Show", chapters_read=10, safe_resume_chapter=None)
        assert seen_chapters == [51, 11]
        assert (out1.start_chapter, out1.estimated_chapters_remaining, out1.search_status) == (51, 30, "fan_wiki")
        assert (out2.start_chapter, out2.estimated_chapters_remaining) == (11, 70)

    def test_wiki_end_chapter_dropped_if_exceeds_total_chapters(self, monkeypatch):
        monkeypatch.setattr(
            mcp_server,
            "fandom_chapter_arc",
            lambda titles, ch: {"arc": "Final Arc", "url": "https://w.com", "quote": "q", "end_chapter": 150, "end_url": "https://w.com/a", "end_quote": "eq"},
        )
        out = recommendation_agent.run("Show", chapters_read=90, safe_resume_chapter=91, total_chapters=120)
        assert (out.next_arc, out.end_chapter, out.estimated_chapters_remaining) == ("Final Arc", None, None)
        assert "end_chapter" not in out.evidence

    def test_llm_recommendation_handles_empty_sources_and_bad_json_fallback(self, monkeypatch):
        monkeypatch.setattr(mcp_server, "fandom_chapter_arc", lambda *a: None)
        monkeypatch.setattr(
            mcp_server,
            "run_tool",
            lambda n, p: {"text": "", "results": [], "grounding_metadata": {"search_status": "no_results", "sources": []}},
        )
        out = recommendation_agent.run("Show", chapters_read=5, safe_resume_chapter=10)
        assert (out.agent_status, out.start_chapter, out.next_arc, out.reading_priority) == ("success", 10, None, "unknown")

        # Invalid JSON triggers fallback while preserving clamped start_chapter
        monkeypatch.setattr(
            mcp_server,
            "run_tool",
            lambda n, p: {"text": "not json", "results": [], "grounding_metadata": {"search_status": "ok", "sources": ["https://a.com"]}},
        )
        fb = recommendation_agent.run("Show", chapters_read=12, safe_resume_chapter=8)
        assert (fb.agent_status, fb.start_chapter, fb.reading_priority) == ("fallback", 13, "unknown")
        assert "Failed to parse" in fb.message

    def test_llm_recommendation_keeps_meta_sources_when_evidence_rejected(self, monkeypatch):
        monkeypatch.setattr(mcp_server, "fandom_chapter_arc", lambda *a: None)
        body = {"next_arc": "Fake Arc", "end_chapter": 40, "evidence": {}}
        monkeypatch.setattr(
            mcp_server,
            "run_tool",
            lambda n, p: {
                "text": "```json\n" + json.dumps(body) + "\n```",
                "results": [{"title": "Show", "body": "Some text", "href": "https://a.com"}],
                "grounding_metadata": {"search_status": "ok", "sources": ["https://a.com"], "model": "m1", "blocked": 1, "guard": "on"},
            },
        )
        out = recommendation_agent.run("Show", chapters_read=0, safe_resume_chapter=20)
        assert (out.next_arc, out.end_chapter, out.reading_priority) == (None, None, "unknown")
        assert (out.sources, out.model, out.blocked, out.screening) == (["https://a.com"], "m1", 1, "on")

    def test_llm_recommendation_computes_exact_remaining_chapters_with_evidence(self, monkeypatch):
        monkeypatch.setattr(mcp_server, "fandom_chapter_arc", lambda *a: None)
        quote = "The Shibuya Incident arc spans chapters 79 to 136."
        body = {
            "next_arc": "Shibuya Incident",
            "end_chapter": 136,
            "evidence": {
                "next_arc": {"source": 1, "quote": quote},
                "end_chapter": {"source": 1, "quote": quote},
            },
        }
        monkeypatch.setattr(
            mcp_server,
            "run_tool",
            lambda n, p: {
                "text": "```json\n" + json.dumps(body) + "\n```",
                "results": [{"title": "JJK", "body": quote, "href": "https://a.com/jjk"}],
                "grounding_metadata": {"search_status": "ok", "sources": ["https://a.com/jjk"], "model": "m1"},
            },
        )
        out = recommendation_agent.run("JJK", chapters_read=78, safe_resume_chapter=80)
        assert (out.next_arc, out.start_chapter, out.end_chapter, out.estimated_chapters_remaining) == ("Shibuya Incident", 80, 136, 57)
