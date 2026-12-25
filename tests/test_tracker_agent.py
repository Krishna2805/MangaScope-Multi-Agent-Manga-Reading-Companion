"""Unit tests for agents/tracker_agent.py: store/TTL/import/export, bounds, prequels, movies, and partial/finished logic."""

import json
from datetime import date, timedelta
import pytest

from agents import tracker_agent
from mcp_tools import mcp_server
from schemas import AnimeEntry


def _entry(aid, title, fmt="TV", status="FINISHED", episodes=12, start=(2022, 1, 1), user_status=None, user_progress=0, prequel_ids=None):
    return AnimeEntry(
        anime_id=aid,
        title=title,
        format=fmt,
        status=status,
        episodes=episodes,
        start=start,
        user_status=user_status,
        user_progress=user_progress,
        prequel_ids=prequel_ids,
    )


class TestStoreAndTTLAndValidation:
    def test_ttl_boundaries_and_high_confidence_never_expires(self, monkeypatch):
        monkeypatch.setenv("MAPPING_TTL_DAYS", "10")
        today = date.today()
        assert tracker_agent._is_fresh({"confidence": "high", "cached_at": "1999-01-01"}) is True
        assert tracker_agent._is_fresh({"confidence": "high", "cached_at": "invalid"}) is True
        assert tracker_agent._is_fresh({"confidence": "low", "cached_at": (today - timedelta(days=10)).isoformat()}) is True
        assert tracker_agent._is_fresh({"confidence": "low", "cached_at": (today - timedelta(days=11)).isoformat()}) is False
        assert tracker_agent._is_fresh({"confidence": "low", "cached_at": (today + timedelta(days=1)).isoformat()}) is False
        assert tracker_agent._is_fresh({"confidence": "low", "cached_at": "not-a-date"}) is False

        monkeypatch.setenv("MAPPING_TTL_DAYS", "-5")
        assert tracker_agent._ttl_days() == 0
        monkeypatch.setenv("MAPPING_TTL_DAYS", "bad")
        assert tracker_agent._ttl_days() == 30

    def test_chapter_bounds_and_clean_entry_rules(self):
        assert tracker_agent._chapter(1) == 1
        assert tracker_agent._chapter(tracker_agent.MAX_CHAPTER) == tracker_agent.MAX_CHAPTER
        assert tracker_agent._chapter(0) is None
        assert tracker_agent._chapter(tracker_agent.MAX_CHAPTER + 1) is None
        assert tracker_agent._chapter(True) is None

        assert tracker_agent._clean_entry({"first_chapter": 10, "last_chapter": 5}) is None
        assert tracker_agent._clean_entry({"first_chapter": None, "last_chapter": None}) is None
        cleaned = tracker_agent._clean_entry({
            "title": "  S\u200b1  ",
            "first_chapter": 1,
            "confidence": "weird",
            "sources": ["javascript:bad", "https://ok.example/1"],
            "evidence": {"first_chapter": {"source": "https://ok.example/1", "quote": "q"}, "other": {"source": "https://x.com", "quote": "z"}},
        })
        assert cleaned["confidence"] == "low"
        assert cleaned["sources"] == ["https://ok.example/1"]
        assert list(cleaned["evidence"]) == ["first_chapter"]
        assert cleaned["title"] == "  S1  "

    def test_seed_copied_on_first_read_and_unlock_behavior(self, tmp_path, monkeypatch):
        seed = tmp_path / "seed.json"
        seed.write_text(json.dumps({"anime:7": {"title": "Seeded", "last_chapter": 50, "confidence": "high"}}), encoding="utf-8")
        monkeypatch.setattr(tracker_agent, "SEED_FILE", str(seed))

        assert tracker_agent.get_mapping(7)["last_chapter"] == 50
        assert tracker_agent.unlock_mapping("anime:7") is True
        assert tracker_agent.unlock_mapping("anime:7") is False
        assert tracker_agent.get_mapping(7) is None

    def test_save_mapping_never_overwrites_locked_unless_forced(self):
        assert tracker_agent.lock_mapping(42, "Locked Show", 1, 55) is True
        assert tracker_agent.save_mapping(42, {"title": "Web Show", "last_chapter": 60, "confidence": "low"}) is False
        assert tracker_agent.get_mapping(42)["last_chapter"] == 55
        assert tracker_agent.save_mapping(42, {"title": "Re-locked", "last_chapter": 60, "confidence": "high"}, overwrite_lock=True) is True
        assert tracker_agent.get_mapping(42)["last_chapter"] == 60

    def test_import_locked_exact_limit_500_vs_501_and_bad_entries_do_not_write(self):
        ok_500 = {f"anime:{i}": {"title": f"S{i}", "last_chapter": i + 1} for i in range(500)}
        imported, problems = tracker_agent.import_locked(json.dumps(ok_500))
        assert imported == 500
        assert problems == []

        too_many = {f"anime:{i}": {"title": f"S{i}", "last_chapter": 1} for i in range(501)}
        assert tracker_agent.import_locked(json.dumps(too_many))[0] == 0

        # Zero valid entries -> returns 0 and leaves store untouched (no empty write)
        imported_bad, probs = tracker_agent.import_locked(json.dumps({"bad_key": {"last_chapter": 5}}))
        assert imported_bad == 0
        assert len(probs) == 1


class TestApplyBoundAndWithStored:
    def test_apply_bound_drops_impossibly_high_and_same_quote_partner(self):
        # Same quote for first & last -> dropping last=500 also drops first=1
        same_quote = {
            "first_chapter": 1,
            "last_chapter": 500,
            "confidence": "low",
            "evidence": {
                "first_chapter": {"source": "https://a.com", "quote": "adapts chapters 1 to 500"},
                "last_chapter": {"source": "https://a.com", "quote": "adapts chapters 1 to 500"},
            },
            "note": "",
        }
        out = tracker_agent._apply_bound(same_quote, 200)
        assert (out["first_chapter"], out["last_chapter"], out["confidence"]) == (None, None, "unknown")
        assert out["evidence"] == {}

        # Different quotes -> only the out-of-bound field is dropped
        diff_quote = {
            "first_chapter": 1,
            "last_chapter": 200,  # equal to bound -> kept!
            "confidence": "low",
            "evidence": {
                "first_chapter": {"source": "https://a.com", "quote": "starts at chapter 1"},
                "last_chapter": {"source": "https://a.com", "quote": "ends at chapter 200"},
            },
            "note": "",
        }
        out_ok = tracker_agent._apply_bound(diff_quote, 200)
        assert (out_ok["first_chapter"], out_ok["last_chapter"]) == (1, 200)

    def test_with_stored_precedence_and_contradiction_resolution(self):
        found = {"first_chapter": 10, "last_chapter": 50, "confidence": "low", "evidence": {"first_chapter": {"source": "u1", "quote": "q1"}}}
        locked_hi = {"first_chapter": 60, "last_chapter": None, "confidence": "high", "evidence": {}}
        # Merged 60 > 50 contradicts: high-confidence stored wins
        assert tracker_agent._with_stored(found, locked_hi) == locked_hi

        cached_lo = {"first_chapter": 60, "last_chapter": None, "confidence": "low", "evidence": {}}
        # Low-confidence stored does not overwrite found's 10
        merged = tracker_agent._with_stored(found, cached_lo)
        assert (merged["first_chapter"], merged["last_chapter"]) == (10, 50)


class TestPrequelsOffsetAndPlausibleMax:
    def test_cycle_in_prequel_ids_does_not_loop_and_ona_vs_tv_families(self):
        a = _entry(1, "TV1", fmt="TV", episodes=12, start=(2020, 1, 1), prequel_ids=[2])
        b = _entry(2, "TV2", fmt="TV", episodes=24, start=(2021, 1, 1), prequel_ids=[1])
        ona = _entry(3, "ONA1", fmt="ONA", episodes=6, start=(2021, 6, 1), prequel_ids=[2])
        # Cycle safe: earlier_entries for b includes a
        assert [e.anime_id for e in tracker_agent._earlier_entries([a, b, ona], b)] == [1]
        # ONA family ignores TV episodes
        assert tracker_agent._episode_offset([a, b, ona], ona) == 0
        # Plausible max floors at 40, caps by manga_chapters
        tiny = _entry(9, "Tiny", fmt="TV", episodes=1, start=(2022, 1, 1), prequel_ids=[])
        assert tracker_agent._plausible_max([tiny], tiny, None) == 40
        assert tracker_agent._plausible_max([tiny], tiny, 25) == 25
        # Movie uses 24 episode equivalent
        mv = _entry(10, "Film", fmt="MOVIE", episodes=1, start=(2022, 1, 1), prequel_ids=[])
        assert tracker_agent._plausible_max([mv], mv, None) == 288


class TestTrackerRunScenarios:
    def test_llm_entry_mapping_drops_inverted_chapters(self, monkeypatch):
        res = {
            "text": '```json\n{"first_chapter": 80, "last_chapter": 60, "evidence": {"first_chapter": {"source": 1, "quote": "adapts chapter 80"}, "last_chapter": {"source": 1, "quote": "adapts chapter 60"}}}\n```',
            "results": [{"title": "S", "body": "adapts chapter 80 and adapts chapter 60", "href": "https://a.com"}],
            "grounding_metadata": {"search_status": "ok", "model": "m", "guard": "on", "blocked": 0},
            "finish_reason": "stop",
        }
        monkeypatch.setattr(mcp_server, "run_tool", lambda n, p: res)
        out = tracker_agent._llm_entry_mapping("Show", _entry(1, "S1"), [])
        assert (out["first_chapter"], out["last_chapter"], out["evidence"]) == (None, None, {})

    def test_releasing_entry_is_not_cached_to_disk(self, monkeypatch):
        s1 = _entry(101, "Airing S1", status="RELEASING", episodes=5, user_status="COMPLETED", user_progress=5, prequel_ids=[])
        res = {
            "text": '```json\n{"first_chapter": 1, "last_chapter": 15, "evidence": {"last_chapter": {"source": 1, "quote": "covers up to chapter 15"}}}\n```',
            "results": [{"title": "Show", "body": "covers up to chapter 15", "href": "https://a.com"}],
            "grounding_metadata": {"search_status": "ok", "model": "m", "guard": "on", "blocked": 0},
            "finish_reason": "stop",
        }
        monkeypatch.setattr(mcp_server, "fandom_episode_chapters", lambda t, e: None)
        monkeypatch.setattr(mcp_server, "run_tool", lambda n, p: res)
        out = tracker_agent.run("Show", [s1])
        assert out.safe_resume_chapter == 16
        assert tracker_agent.get_mapping(101) is None  # airing season must not be cached

    def test_partway_through_second_season_falls_back_to_first_season_end_when_first_chapter_unknown(self, monkeypatch):
        s1 = _entry(1, "S1", episodes=12, start=(2020, 1, 1), user_status="COMPLETED", user_progress=12, prequel_ids=[])
        s2 = _entry(2, "S2", episodes=12, start=(2021, 1, 1), user_status="CURRENT", user_progress=3, prequel_ids=[1])
        monkeypatch.setattr(mcp_server, "fandom_episode_chapters", lambda t, ep: {"chapter": 45, "url": "https://w.com", "quote": "ep12=45"} if ep == 12 else None)
        monkeypatch.setattr(tracker_agent, "_llm_entry_mapping", lambda s, e, a: {
            "search_status": "no_results", "model": "", "guard": "", "blocked": 0, "llm_calls": 0,
            "first_chapter": None, "last_chapter": None, "evidence": {}, "sources": [], "note": "",
        })
        out = tracker_agent.run("Show", [s1, s2])
        assert out.safe_resume_chapter == 46
        assert [u["anime_id"] for u in out.entries_used] == [2, 1]

    def test_unwatched_later_tv_and_announced_upcoming_noted(self, monkeypatch):
        s1 = _entry(1, "S1", episodes=12, start=(2020, 1, 1), user_status="COMPLETED", user_progress=12, prequel_ids=[])
        s2 = _entry(2, "S2", episodes=12, start=(2021, 1, 1), prequel_ids=[1])  # not watched
        s3 = _entry(3, "S3", status="NOT_YET_RELEASED", episodes=None, start=(2026, 1, 1))
        monkeypatch.setattr(mcp_server, "fandom_episode_chapters", lambda t, ep: {"chapter": 30, "url": "https://w.com", "quote": "q"})
        out = tracker_agent.run("Show", [s1, s2, s3])
        assert "Not watched yet: S2." in out.note
        assert "Announced: S3." in out.note

    def test_partial_chapter_1_wiki_mapping_sets_resume_1_with_special_note(self, monkeypatch):
        s1 = _entry(1, "S1", episodes=12, start=(2020, 1, 1), user_status="CURRENT", user_progress=1, prequel_ids=[])
        monkeypatch.setattr(mcp_server, "fandom_episode_chapters", lambda t, ep: {"chapter": 0, "url": "https://w.com", "quote": "Ch 1 (partially)"})
        out = tracker_agent.run("Show", [s1])
        assert out.safe_resume_chapter == 1
        assert "adapts only part of chapter 1" in out.note

    def test_run_handles_unexpected_exception_with_fallback(self, monkeypatch):
        monkeypatch.setattr(tracker_agent, "_episode_offset", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
        out = tracker_agent.run("Show", [_entry(1, "S1")])
        assert (out.agent_status, out.anime_status, out.confidence) == ("fallback", "UNKNOWN", "unknown")
