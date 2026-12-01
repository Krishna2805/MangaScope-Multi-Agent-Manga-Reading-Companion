"""
MangaScope — Progress Agent.

Queries the AniList GraphQL API to get a user's reading status for a given
manga series. Returns structured ProgressOutput.

Critical: GraphQL APIs return HTTP 200 even on logical failures. Both the
`errors` key and null-data checks are mandatory after every call.
"""

from __future__ import annotations

import dotenv
from schemas import AnimeEntry, ProgressOutput
from errors import normalize_error
from mcp_tools import mcp_server
from mcp_tools.mcp_server import _norm, _title_key, clean_text, to_int

# Load environment variables on startup for standalone execution support
dotenv.load_dotenv(override=True)

AGENT_SKILLS = {
    "ProgressAgent": ["anilist_query", "reading_status_extraction"]
}

def get_agent_skills() -> list[str]:
    """Expose agent skills for rubric compliance."""
    return AGENT_SKILLS["ProgressAgent"]

# ── GraphQL Queries ──────────────────────────────────────────────────────────

SEARCH_MANGA_QUERY = """
query ($search: String) {
  Page(perPage: 10) {
  media(search: $search, type: MANGA, isAdult: false, sort: SEARCH_MATCH) {
    id
    format
    popularity
    synonyms
    title {
      romaji
      english
    }
    status
    chapters
    relations {
      edges {
        relationType
        node {
          id
          type
          format
          status
          episodes
          nextAiringEpisode { episode }
          startDate { year month day }
          title { romaji english }
        }
      }
    }
  }
  }
}
"""

USER_ANIME_QUERY = """
query ($userName: String, $ids: [Int]) {
  Page(perPage: 50) {
    mediaList(userName: $userName, mediaId_in: $ids, type: ANIME) {
      mediaId
      status
      progress
    }
  }
}
"""

ANIME_RELATIONS_QUERY = """
query ($ids: [Int]) {
  Page(perPage: 50) {
    media(id_in: $ids, type: ANIME) {
      id
      relations { edges { relationType node { id type } } }
    }
  }
}
"""

USER_LIST_STATUSES = ("CURRENT", "PLANNING", "COMPLETED", "DROPPED", "PAUSED", "REPEATING")

# Anime formats that adapt the story; music videos, PVs-as-specials etc. are ignored
ADAPTATION_FORMATS = ("TV", "TV_SHORT", "ONA", "MOVIE")

USER_QUERY = """
query ($userName: String) {
  User(name: $userName) {
    id
  }
}
"""

USER_MANGA_LIST_QUERY = """
query ($userName: String, $mediaId: Int) {
  MediaList(userName: $userName, mediaId: $mediaId, type: MANGA) {
    status
    progress
    progressVolumes
    score
    media {
      id
      title {
        romaji
        english
      }
      status
      chapters
    }
  }
}
"""


def _anilist_request(query: str, variables: dict) -> tuple[dict, int]:
    """
    Make a GraphQL request using the centralized MCP tool layer.
    """
    res = mcp_server.run_tool(
        "anilist_graphql_tool",
        {"query": query, "variables": variables, "timeout": 15}
    )
    return res["data"], res["status_code"]


def _anime_entries(media: dict) -> list[AnimeEntry]:
    """The manga's anime adaptations from AniList relations, oldest first."""
    entries = []
    for edge in (media.get("relations") or {}).get("edges") or []:
        node = edge.get("node") or {}
        if edge.get("relationType") != "ADAPTATION" or node.get("type") != "ANIME" or node.get("format") not in ADAPTATION_FORMATS:
            continue
        episodes = node.get("episodes")
        if node.get("status") == "RELEASING" and node.get("nextAiringEpisode"):
            episodes = node["nextAiringEpisode"]["episode"] - 1  # aired so far
        start = node.get("startDate") or {}
        entries.append(AnimeEntry(
            anime_id=node["id"],
            title=clean_text((node.get("title") or {}).get("english") or (node.get("title") or {}).get("romaji") or str(node["id"]))[:200],
            format=node.get("format") or "",
            status=node.get("status") or "",
            episodes=episodes,
            start=(start.get("year") or 9999, start.get("month") or 12, start.get("day") or 31),
        ))
    return sorted(entries, key=lambda e: e.start)


def _attach_watch_progress(username: str, entries: list[AnimeEntry]) -> str:
    """Fill each entry's user_status/user_progress from the user's anime list. Returns an error text or ""."""
    if not entries:
        return ""
    data, status_code = _anilist_request(USER_ANIME_QUERY, {"userName": username, "ids": [e.anime_id for e in entries]})
    page = ((data.get("data") or {}).get("Page") or {})
    if status_code != 200 or data.get("errors") or page.get("mediaList") is None:
        return f"Could not read {username}'s anime list (HTTP {status_code})."
    by_id = {row.get("mediaId"): row for row in page["mediaList"] if isinstance(row, dict)}
    for e in entries:
        row = by_id.get(e.anime_id)
        if row:
            e.user_status = row.get("status") if row.get("status") in USER_LIST_STATUSES else None
            e.user_progress = max(0, to_int(row.get("progress")) or 0)
    return ""


def _attach_prequels(entries: list[AnimeEntry]) -> None:
    """Record each entry's PREQUEL links, so episode numbering follows one continuity (a reboot starts again at 1)."""
    if not entries:
        return
    data, status_code = _anilist_request(ANIME_RELATIONS_QUERY, {"ids": [e.anime_id for e in entries]})
    rows = (((data.get("data") or {}).get("Page") or {}).get("media")) or []
    if status_code != 200 or data.get("errors"):
        return  # tracker falls back to ordering by start date
    by_id = {e.anime_id: e for e in entries}
    for row in rows:
        entry = by_id.get(row.get("id"))
        if entry:
            entry.prequel_ids = [edge["node"]["id"] for edge in ((row.get("relations") or {}).get("edges") or [])
                                 if edge.get("relationType") == "PREQUEL" and (edge.get("node") or {}).get("type") == "ANIME"]


def _best_match(query: str, candidates: list[dict]):
    """
    AniList's own ranking can put an obscure title first (a synonym containing the query). Prefer an exact
    match of the full or short title (before ':'), then the MANGA format over novels/one-shots, then popularity.
    """
    if not candidates:
        return None
    wanted = _norm(query)

    def score(m):
        titles = m.get("title") or {}
        names = [titles.get("english"), titles.get("romaji"), *[str(s)[:200] for s in (m.get("synonyms") or [])[:20]]]
        exact = bool(wanted) and any(_norm(n) == wanted for n in names if n)  # "" never matches "" (emoji-only input)
        short = bool(wanted) and any(_title_key(n) == wanted for n in names if n)
        return (exact or short, m.get("format") == "MANGA", m.get("popularity") or 0)
    best = max(candidates, key=score)
    return best if score(best)[0] else candidates[0]


def _search_manga(series_name: str) -> tuple[int | None, str, list[str], list[AnimeEntry]]:
    """
    Search AniList for a manga by name.
    Returns (anilist_id, resolved_title, aliases, anime_entries), or (None, "", [], []) when AniList has no such title.
    aliases are the other titles (romaji/english and the name the user typed) for web search matching.
    Raises RuntimeError when AniList could not be queried (network, 5xx, rate limit, bad JSON, GraphQL errors).
    """
    data, status_code = _anilist_request(SEARCH_MANGA_QUERY, {"search": series_name})

    if data.get("errors") and status_code != 404:  # partial data next to errors is not trusted
        detail = (data["errors"][0] or {}).get("message") or "no details"
        raise RuntimeError(f"AniList request failed (HTTP {status_code}): {str(detail)[:200]}")
    candidates = (((data.get("data") or {}).get("Page") or {}).get("media")) or []
    media = _best_match(series_name, candidates)
    if media:
        titles = media.get("title") or {}
        title = clean_text(titles.get("english") or titles.get("romaji") or series_name)[:200]
        names = (titles.get("english"), titles.get("romaji"), series_name)
        aliases = list(dict.fromkeys(clean_text(n)[:200] for n in names if n and clean_text(n)[:200] != title))
        return media["id"], title, aliases, _anime_entries(media)
    if status_code == 404 or (status_code == 200 and not data.get("errors") and "error" not in data):
        return None, "", [], []  # AniList answered: no such title
    errors = data.get("errors") or [{}]
    detail = data.get("error") or errors[0].get("message") or "no details"
    raise RuntimeError(f"AniList request failed (HTTP {status_code}): {str(detail)[:200]}")


def _user_exists(username: str) -> bool | None:
    """True/False if AniList answered, None if it could not be asked."""
    data, status_code = _anilist_request(USER_QUERY, {"userName": username})
    if (data.get("data") or {}).get("User"):
        return True
    if status_code == 404:
        return False
    return None


def run(username: str, series_name: str) -> ProgressOutput:
    """
    Main entry point. Queries AniList for the user's progress on a manga.
    
    Steps:
      1. Search AniList for the manga to get its ID.
      2. Query the user's list for that specific manga.
      3. Return structured output with agent_status.
    """
    # Step 1 — Resolve manga ID
    try:
        manga_id, resolved_title, aliases, anime_entries = _search_manga(series_name)
    except Exception as e:
        return ProgressOutput(
            agent_status="fallback",
            series=series_name,
            status="API_ERROR",
            message=f"Could not query AniList, so progress is unknown: {e}",
        )

    if manga_id is None:
        return ProgressOutput(
            agent_status="fallback",
            series=series_name,
            status="NOT_FOUND",
            message=f"AniList has no manga titled '{series_name}' (it may be an anime original or misspelled).",
        )

    out = _list_progress(username, manga_id, resolved_title)
    out.aliases = aliases
    if out.agent_status == "success":
        try:
            out.anime_list_error = _attach_watch_progress(username, anime_entries)
            _attach_prequels(anime_entries)
        except Exception as e:
            out.anime_list_error = f"Could not read the anime list: {e}"
    out.anime_entries = anime_entries
    return out


def _list_progress(username: str, manga_id: int, resolved_title: str) -> ProgressOutput:
    """Step 2 — Query the user's list entry for a resolved manga."""
    try:
        data, status_code = _anilist_request(
            USER_MANGA_LIST_QUERY,
            {"userName": username, "mediaId": manga_id},
        )
    except Exception as e:
        norm = normalize_error(e, "Progress Agent (User List)")
        return ProgressOutput(
            agent_status="fallback",
            series=resolved_title,
            anilist_id=manga_id,
            status="API_ERROR",
            message=norm["message"],
        )

    # Step 2a — Handle HTTP-level errors (AniList uses 404 for "not in list")
    if status_code == 404:
        return ProgressOutput(
            agent_status="success",
            series=resolved_title,
            anilist_id=manga_id,
            status="NOT_IN_LIST",
            message=f"'{resolved_title}' is not in {username}'s manga list.",
        )
    if status_code >= 400:
        error_msg = ""
        if "errors" in data and data["errors"]:
            error_msg = data["errors"][0].get("message", "")
        error_msg = error_msg or data.get("error", "")
        # AniList answers an unknown user with a generic 500; ask directly whether the user exists
        if _user_exists(username) is False:
            return ProgressOutput(
                agent_status="fallback",
                series=resolved_title,
                anilist_id=manga_id,
                status="USER_NOT_FOUND",
                message=f"AniList user '{username}' does not exist.",
            )
        return ProgressOutput(
            agent_status="fallback",
            series=resolved_title,
            anilist_id=manga_id,
            status="API_ERROR",
            message=f"AniList error (HTTP {status_code}): {error_msg or 'no details'}",
        )

    # Step 2a — Check for API-level errors (GraphQL returns 200 on errors!)
    if "errors" in data:
        error_msg = data["errors"][0].get("message", "Unknown AniList error")
        # "Not Found." usually means the user has no entry for this manga
        if "not found" in error_msg.lower():
            return ProgressOutput(
                agent_status="success",
                series=resolved_title,
                anilist_id=manga_id,
                status="NOT_IN_LIST",
                message=f"'{resolved_title}' is not in {username}'s manga list.",
            )
        return ProgressOutput(
            agent_status="fallback",
            series=resolved_title,
            anilist_id=manga_id,
            status="API_ERROR",
            message=error_msg,
        )

    # Step 2b — Check for null data
    media_list = data.get("data", {}).get("MediaList")
    if media_list is None:
        return ProgressOutput(
            agent_status="success",
            series=resolved_title,
            anilist_id=manga_id,
            status="NOT_IN_LIST",
            message=f"'{resolved_title}' is not in {username}'s manga list.",
        )

    # Step 3 — Parse the response
    media_data = media_list.get("media", {})
    manga_status = media_data.get("status")
    total_chapters = media_data.get("chapters")

    return ProgressOutput(
        agent_status="success",
        series=resolved_title,
        anilist_id=manga_id,
        status=media_list.get("status") if media_list.get("status") in USER_LIST_STATUSES else "UNKNOWN",
        chapters_read=media_list.get("progress", 0) or 0,
        volumes_read=media_list.get("progressVolumes", 0) or 0,
        user_score=media_list.get("score"),
        manga_status=manga_status,
        total_chapters=total_chapters,
        message="Successfully retrieved reading progress.",
    )
