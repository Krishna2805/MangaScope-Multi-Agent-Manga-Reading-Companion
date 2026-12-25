"""Unit tests for agents/progress_agent.py."""

import pytest

from agents import progress_agent
from mcp_tools import mcp_server
from schemas import AnimeEntry


def _edge(anime_id, title, fmt="TV", status="FINISHED", episodes=12, next_ep=None, start=None, rel="ADAPTATION", mtype="ANIME"):
    return {
        "relationType": rel,
        "node": {
            "id": anime_id,
            "type": mtype,
            "format": fmt,
            "status": status,
            "episodes": episodes,
            "nextAiringEpisode": {"episode": next_ep} if next_ep is not None else None,
            "startDate": start or {},
            "title": {"english": title, "romaji": None},
        },
    }


class TestAnimeEntriesParsing:
    def test_filters_formats_and_relations_computes_releasing_episodes_and_sorts(self):
        media = {
            "relations": {
                "edges": [
                    _edge(10, "Later Movie", fmt="MOVIE", episodes=1, start={"year": 2024, "month": 5, "day": 1}),
                    _edge(11, "Airing S2", fmt="TV", status="RELEASING", episodes=24, next_ep=8, start={"year": 2023, "month": 10, "day": 1}),
                    _edge(12, "Earliest ONA", fmt="ONA", status="FINISHED", episodes=6, start={"year": 2022}),
                    _edge(13, "OVA Ignored", fmt="OVA", episodes=2, start={"year": 2021}),
                    _edge(14, "Special Ignored", fmt="SPECIAL", episodes=1, start={"year": 2021}),
                    _edge(15, "Source Ignored", fmt="TV", rel="SOURCE", mtype="MANGA", start={"year": 2020}),
                    _edge(16, "Undated", fmt="TV_SHORT", status="NOT_YET_RELEASED", episodes=None),
                ]
            }
        }
        entries = progress_agent._anime_entries(media)
        assert [e.anime_id for e in entries] == [12, 11, 10, 16]
        assert entries[1].episodes == 7  # nextAiringEpisode 8 -> 7 aired so far
        assert entries[0].start == (2022, 12, 31)
        assert entries[3].start == (9999, 12, 31)


class TestAttachWatchProgressAndPrequels:
    def test_attach_watch_progress_parses_statuses_and_clamps_negative_progress(self, monkeypatch):
        entries = [AnimeEntry(anime_id=1, title="S1"), AnimeEntry(anime_id=2, title="S2")]
        monkeypatch.setattr(
            mcp_server,
            "run_tool",
            lambda name, payload: {
                "status_code": 200,
                "data": {
                    "data": {
                        "Page": {
                            "mediaList": [
                                {"mediaId": 1, "status": "CURRENT", "progress": -5},
                                {"mediaId": 2, "status": "WEIRD_STATUS", "progress": 7},
                            ]
                        }
                    }
                },
            },
        )
        err = progress_agent._attach_watch_progress("alice", entries)
        assert err == ""
        assert (entries[0].user_status, entries[0].user_progress) == ("CURRENT", 0)
        assert (entries[1].user_status, entries[1].user_progress) == (None, 7)

    def test_attach_watch_progress_returns_error_on_graphql_errors(self, monkeypatch):
        entries = [AnimeEntry(anime_id=1, title="S1")]
        monkeypatch.setattr(
            mcp_server,
            "run_tool",
            lambda name, payload: {"status_code": 200, "data": {"errors": [{"message": "Rate limit"}], "data": None}},
        )
        err = progress_agent._attach_watch_progress("alice", entries)
        assert "Could not read alice's anime list" in err

    def test_attach_prequels_sets_ids_and_ignores_errors_leaving_none(self, monkeypatch):
        entries = [AnimeEntry(anime_id=1, title="S1"), AnimeEntry(anime_id=2, title="S2")]
        monkeypatch.setattr(
            mcp_server,
            "run_tool",
            lambda name, payload: {
                "status_code": 200,
                "data": {
                    "data": {
                        "Page": {
                            "media": [
                                {"id": 1, "relations": {"edges": []}},
                                {"id": 2, "relations": {"edges": [
                                    {"relationType": "PREQUEL", "node": {"id": 1, "type": "ANIME"}},
                                    {"relationType": "ADAPTATION", "node": {"id": 99, "type": "MANGA"}},
                                ]}},
                            ]
                        }
                    }
                },
            },
        )
        progress_agent._attach_prequels(entries)
        assert entries[0].prequel_ids == []
        assert entries[1].prequel_ids == [1]

        entries2 = [AnimeEntry(anime_id=1, title="S1")]
        monkeypatch.setattr(
            mcp_server,
            "run_tool",
            lambda name, payload: {"status_code": 500, "data": {"errors": [{"message": "err"}]}},
        )
        progress_agent._attach_prequels(entries2)
        assert entries2[0].prequel_ids is None


class TestBestMatchAndSearchManga:
    def test_best_match_prefers_exact_then_manga_format_then_popularity(self):
        cands = [
            {"id": 1, "format": "NOVEL", "popularity": 90000, "synonyms": [], "title": {"english": "Solo Leveling", "romaji": None}},
            {"id": 2, "format": "MANGA", "popularity": 50000, "synonyms": [], "title": {"english": "Solo Leveling Side Story", "romaji": None}},
            {"id": 3, "format": "MANGA", "popularity": 10000, "synonyms": ["Solo Leveling"], "title": {"english": None, "romaji": "Na Honjaman Level Up"}},
        ]
        # Exact/short match + MANGA beats NOVEL with higher popularity and non-exact MANGA
        assert progress_agent._best_match("Solo Leveling", cands)["id"] == 3
        # Short title before ':' also counts as exact match, with popularity breaking ties among MANGA
        cands_colon = [
            {"id": 10, "format": "MANGA", "popularity": 500, "synonyms": [], "title": {"english": "Frieren: Short", "romaji": None}},
            {"id": 11, "format": "MANGA", "popularity": 5000, "synonyms": [], "title": {"english": "Frieren: Beyond", "romaji": None}},
        ]
        assert progress_agent._best_match("Frieren", cands_colon)["id"] == 11
        # Non-ASCII-only query has empty _norm -> falls back to AniList's first candidate
        assert progress_agent._best_match("進撃の巨人", cands)["id"] == 1

    def test_search_manga_aliases_and_error_vs_not_found(self, monkeypatch):
        monkeypatch.setattr(
            mcp_server,
            "run_tool",
            lambda name, payload: {
                "status_code": 200,
                "data": {
                    "data": {
                        "Page": {
                            "media": [{
                                "id": 77,
                                "format": "MANGA",
                                "popularity": 100,
                                "synonyms": [],
                                "title": {"english": "Frieren: Beyond Journey's End", "romaji": "Sousou no Frieren"},
                                "status": "RELEASING",
                                "chapters": None,
                                "relations": {"edges": []},
                            }]
                        }
                    }
                },
            },
        )
        media, title, aliases, _ = progress_agent._search_manga("Frieren")
        assert title == "Frieren: Beyond Journey's End"
        assert aliases == ["Sousou no Frieren", "Frieren"]

        # Empty media on 200 -> not found (None)
        monkeypatch.setattr(mcp_server, "run_tool", lambda n, p: {"status_code": 200, "data": {"data": {"Page": {"media": []}}}})
        assert progress_agent._search_manga("Unknown")[0] is None

        # 503 with error dict -> raises RuntimeError
        monkeypatch.setattr(mcp_server, "run_tool", lambda n, p: {"status_code": 503, "data": {"error": "down"}})
        with pytest.raises(RuntimeError):
            progress_agent._search_manga("Frieren")


class TestListProgressAndRun:
    def test_list_progress_404_and_graphql_not_found_and_null_medialist(self, monkeypatch):
        monkeypatch.setattr(mcp_server, "run_tool", lambda n, p: {"status_code": 404, "data": {}})
        assert progress_agent._list_progress("alice", 1, "Show").status == "NOT_IN_LIST"

        monkeypatch.setattr(mcp_server, "run_tool", lambda n, p: {"status_code": 200, "data": {"errors": [{"message": "Not Found."}]}})
        assert progress_agent._list_progress("alice", 1, "Show").status == "NOT_IN_LIST"

        monkeypatch.setattr(mcp_server, "run_tool", lambda n, p: {"status_code": 200, "data": {"data": {"MediaList": None}}})
        assert progress_agent._list_progress("alice", 1, "Show").status == "NOT_IN_LIST"

    def test_list_progress_500_checks_user_existence(self, monkeypatch):
        def fake_tool(name, payload):
            if "mediaId" in payload["variables"]:
                return {"status_code": 500, "data": {"errors": [{"message": "Internal"}]}}
            return {"status_code": 200, "data": {"data": {"User": {"id": 9}}}}  # user DOES exist

        monkeypatch.setattr(mcp_server, "run_tool", fake_tool)
        out = progress_agent._list_progress("alice", 1, "Show")
        assert (out.agent_status, out.status) == ("fallback", "API_ERROR")

    def test_run_handles_anime_list_exception_gracefully(self, monkeypatch):
        def fake_tool(name, payload):
            q = payload["query"]
            if "media(search:" in q:
                return {"status_code": 200, "data": {"data": {"Page": {"media": [{
                    "id": 5, "format": "MANGA", "popularity": 10, "synonyms": [],
                    "title": {"english": "Show", "romaji": None}, "status": "FINISHED", "chapters": 120,
                    "relations": {"edges": [_edge(50, "Show Anime")]},
                }]}}}}
            if "MediaList(" in q:
                return {"status_code": 200, "data": {"data": {"MediaList": {"status": "CURRENT", "progress": 30, "progressVolumes": 3, "score": 8.5}}}}
            raise RuntimeError("anime list query blew up")

        monkeypatch.setattr(mcp_server, "run_tool", fake_tool)
        out = progress_agent.run("alice", "Show")
        assert out.agent_status == "success"
        assert (out.chapters_read, out.total_chapters, out.user_score) == (30, 120, 8.5)
        assert "Could not read the anime list" in out.anime_list_error
