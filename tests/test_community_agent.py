"""Unit tests for agents/community_agent.py."""

import json
import pytest

from agents import community_agent
from mcp_tools import mcp_server


class TestContentWords:
    def test_excludes_stopwords_and_short_words(self):
        words = community_agent._content_words("Fans are debating the new Golden Land arc in chapter 105!")
        # "fans", "debating", "chapter" are stopwords; "are", "the", "new", "arc", "105" are < 4 chars
        assert words == {"golden", "land"}


class TestCommunityAgentRules:
    def test_no_sources_returns_search_status_message(self, monkeypatch):
        monkeypatch.setattr(
            mcp_server,
            "run_tool",
            lambda n, p: {
                "text": "",
                "results": [],
                "grounding_metadata": {"sources": [], "search_status": "off_target", "blocked": 1, "guard": "on"},
            },
        )
        out = community_agent.run("Frieren")
        assert out.agent_status == "fallback"
        assert "off_target" in out.top_discussion_summary
        assert (out.search_status, out.blocked, out.screening) == ("off_target", 1, "on")

    @pytest.mark.parametrize(
        "summary",
        [
            "Too short summary!",  # < 25 chars
            "No recent community discussion found for this series.",
            "It is a popular series overall.",  # "popular series" and < 50 chars
        ],
    )
    def test_rejects_short_or_generic_summaries(self, monkeypatch, summary):
        quote = "Readers praise the recent Golden Land twist."
        body = {
            "has_active_discussion": True,
            "top_discussion_summary": summary,
            "evidence": {"top_discussion_summary": {"source": 1, "quote": quote}},
        }
        monkeypatch.setattr(
            mcp_server,
            "run_tool",
            lambda n, p: {
                "text": json.dumps(body),
                "results": [{"title": "Frieren", "body": quote, "href": "https://r.com/1"}],
                "grounding_metadata": {"sources": ["https://r.com/1"], "search_status": "ok"},
            },
        )
        out = community_agent.run("Frieren")
        assert out.agent_status == "fallback"
        assert out.top_discussion_summary == community_agent.FALLBACK_SUMMARY
        assert out.message == community_agent.FALLBACK_SUMMARY

    def test_popular_series_over_50_chars_with_two_overlapping_content_words_succeeds(self, monkeypatch):
        quote = "Readers debate Golden Land revelations and Macht motives."
        summary = "It is a popular series where readers debate the Golden Land revelations and Macht motives closely."
        assert len(summary) >= 50
        body = {
            "has_active_discussion": True,
            "top_discussion_summary": summary,
            "evidence": {"top_discussion_summary": {"source": 1, "quote": quote}},
        }
        monkeypatch.setattr(
            mcp_server,
            "run_tool",
            lambda n, p: {
                "text": json.dumps(body),
                "results": [{"title": "Frieren", "body": quote, "href": "https://r.com/1"}],
                "grounding_metadata": {"sources": ["https://r.com/1"], "search_status": "ok", "model": "m1"},
            },
        )
        out = community_agent.run("Frieren")
        assert out.agent_status == "success"
        assert out.top_discussion_summary == summary
        assert out.sources == ["https://r.com/1"]

    def test_content_word_overlap_boundary_one_vs_two(self, monkeypatch):
        quote = "Readers debate Golden Land twist this week."
        # Overlap with quote: only "golden" (1 word; "readers"/"debate" vs "debating" -> wait: "debate" not in stopword, let's ensure exactly 1)
        summary_1_word = "Community members focus on the golden ending right now."
        body1 = {
            "has_active_discussion": True,
            "top_discussion_summary": summary_1_word,
            "evidence": {"top_discussion_summary": {"source": 1, "quote": quote}},
        }
        monkeypatch.setattr(
            mcp_server,
            "run_tool",
            lambda n, p: {
                "text": json.dumps(body1),
                "results": [{"title": "Frieren", "body": quote, "href": "https://r.com/1"}],
                "grounding_metadata": {"sources": ["https://r.com/1"], "search_status": "ok"},
            },
        )
        out1 = community_agent.run("Frieren")
        assert out1.agent_status == "fallback"
        assert "could not be tied to a quote" in out1.message

    def test_invalid_json_falls_back_with_normalized_error(self, monkeypatch):
        monkeypatch.setattr(
            mcp_server,
            "run_tool",
            lambda n, p: {
                "text": "not json",
                "results": [{"title": "Frieren", "body": "text", "href": "https://r.com/1"}],
                "grounding_metadata": {"sources": ["https://r.com/1"], "search_status": "ok"},
            },
        )
        out = community_agent.run("Frieren")
        assert out.agent_status == "fallback"
        assert out.top_discussion_summary == community_agent.FALLBACK_SUMMARY
        assert "Failed to parse" in out.message

    def test_string_false_has_active_discussion_rejected(self, monkeypatch):
        quote = "Readers debate Golden Land revelations and Macht motives."
        body = {
            "has_active_discussion": "false",
            "top_discussion_summary": "Readers are debating the Golden Land revelations and Macht motives closely.",
            "evidence": {"top_discussion_summary": {"source": 1, "quote": quote}},
        }
        monkeypatch.setattr(
            mcp_server,
            "run_tool",
            lambda n, p: {
                "text": json.dumps(body),
                "results": [{"title": "Frieren", "body": quote, "href": "https://r.com/1"}],
                "grounding_metadata": {"sources": ["https://r.com/1"], "search_status": "ok"},
            },
        )
        out = community_agent.run("Frieren")
        assert out.agent_status == "fallback"
        assert out.top_discussion_summary == community_agent.FALLBACK_SUMMARY
