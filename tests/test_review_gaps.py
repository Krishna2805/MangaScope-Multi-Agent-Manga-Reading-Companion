"""Cases a reviewer found missing: each one fails when the named rule is broken."""

import pytest

import memory
from agents import tracker_agent
from mcp_tools import mcp_server
from schemas import AnimeEntry


def _tv(anime_id, title, year, **kw):
    return AnimeEntry(anime_id=anime_id, title=title, format="TV", episodes=12, start=(year, 1, 1), **{"status": "FINISHED", **kw})


def test_memory_follows_anilist_when_progress_goes_down():
    """AniList is the truth: a corrected or restarted read-through replaces the higher old number."""
    memory.save_memory("alice", "Frieren", 80)
    memory.save_memory("alice", "Frieren", 12)
    assert memory.get_previous_chapters("alice", "Frieren") == 12


@pytest.mark.parametrize("chapter,expected_end", [(40, 60), (60, 60), (61, None), (39, None)])
def test_arc_range_includes_its_first_and_last_chapter(monkeypatch, chapter, expected_end):
    pages = {f"Chapter {chapter}": "|arc = [[Test Arc]]\n", "Test Arc": "|chapters = [[Chapter 40]] - [[Chapter 60]]\n"}
    monkeypatch.setattr(mcp_server, "_find_wiki", lambda titles: "show")
    monkeypatch.setattr(mcp_server, "_wiki_page", lambda wiki, title: (title, pages[title]))
    found = mcp_server.fandom_chapter_arc(["Show"], chapter)
    assert found["arc"] == "Test Arc"
    assert found["end_chapter"] == expected_end


def test_confidence_is_that_of_the_weakest_mapping_used(monkeypatch):
    """Season 2 only has a web-quoted number (low), the resume point comes from the locked season 1 (high): show low."""
    s1 = _tv(1, "S1", 2020, user_status="COMPLETED", user_progress=12, prequel_ids=[])
    s2 = _tv(2, "S2", 2021, user_status="CURRENT", user_progress=3, prequel_ids=[1])
    assert tracker_agent.lock_mapping(1, "S1", 1, 45)
    quote = "season two ends with chapter 80"
    monkeypatch.setattr(mcp_server, "fandom_episode_chapters", lambda titles, episode: None)
    monkeypatch.setattr(mcp_server, "run_tool", lambda name, payload: {
        "text": '{"first_chapter": null, "last_chapter": 80, "evidence": {"last_chapter": {"source": 1, "quote": "%s"}}}' % quote,
        "results": [{"title": "Show", "body": quote, "href": "https://a.example/1"}],
        "grounding_metadata": {"search_status": "ok"}, "finish_reason": "stop"})
    out = tracker_agent.run("Show", [s1, s2])
    assert out.safe_resume_chapter == 46
    assert out.confidence == "low"


def test_a_watched_later_season_is_not_listed_as_unwatched(monkeypatch):
    """A long-running show that is still airing is the target even if a later, finished spin-off was watched too."""
    airing = _tv(1, "Main", 2020, status="RELEASING", user_status="CURRENT", user_progress=12, prequel_ids=[])
    watched = _tv(2, "Watched Spin-off", 2022, user_status="COMPLETED", user_progress=12, prequel_ids=[])
    unwatched = _tv(3, "Unwatched Spin-off", 2023, prequel_ids=[])
    monkeypatch.setattr(mcp_server, "fandom_episode_chapters",
                        lambda titles, episode: {"chapter": 30, "url": "https://w.example/e", "quote": "q"})
    out = tracker_agent.run("Show", [airing, watched, unwatched])
    assert "Not watched yet: Unwatched Spin-off." in out.note
