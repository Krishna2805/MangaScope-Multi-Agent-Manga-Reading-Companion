"""
MangaScope — Adaptation Tracker Agent.

Works out where to resume the manga from what the user has actually watched.

  1. AniList (via the Progress Agent) lists the manga's anime adaptations (seasons, ONAs, movies)
     and the user's watch progress for each. No aired adaptation -> answer directly, no LLM.
  2. The furthest entry the user watched decides the question:
       finished it      -> resume after the last chapter that entry adapts
       partway through  -> resume at the first chapter that entry adapts (nothing skipped)
       watched nothing  -> assume the whole aired anime was watched (and say so)
  3. Per-entry chapter numbers come from the local mapping store (user-locked: confidence high,
     never expire) or from the Groq LLM over a live web search. A web number is kept only if the
     model quotes the source sentence that states it (confidence low, cached MAPPING_TTL_DAYS days);
     otherwise it is dropped (confidence unknown) and the user can enter it with Verify & Lock.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import threading
from datetime import date, datetime
from typing import Optional

import dotenv
from mcp_tools import mcp_server
from mcp_tools.mcp_server import check_evidence, clean_text, extract_json_block, safe_href, to_int

AGENT_SKILLS = {
    "TrackerAgent": ["anime_manga_mapping", "chapter_alignment"]
}

def get_agent_skills() -> list[str]:
    """Expose agent skills for rubric compliance."""
    return AGENT_SKILLS["TrackerAgent"]

from schemas import AdaptationOutput, AnimeEntry
from errors import normalize_error

# Load environment variables on startup for standalone execution support
dotenv.load_dotenv(override=True)

# Runtime mapping store (git-ignored) and the tracked seed it is created from on first run
MAPPINGS_FILE = os.path.join(os.path.dirname(__file__), "verified_mappings.json")
SEED_FILE = os.path.join(os.path.dirname(__file__), "verified_mappings.example.json")
DISCLAIMER = "Chapter numbers quoted from web sources. Verify before reading to avoid spoilers."

MAX_CHAPTER = 20000
KEY_PATTERN = re.compile(r"^anime:[0-9]{1,9}$")  # ASCII digits only ("anime:١" is not anime:1)
_RANK = {"high": 2, "low": 1, "unknown": 0}
_STORE_LOCK = threading.RLock()  # Streamlit sessions are threads of one process: serialize read-modify-write


# ── Mapping store ────────────────────────────────────────────────────────────

def _ttl_days() -> int:
    try:
        return max(0, int(os.environ.get("MAPPING_TTL_DAYS", "30")))
    except ValueError:
        return 30


def _is_fresh(entry: dict) -> bool:
    """User-locked (high) entries never expire; other entries need a cached_at within the TTL (not in the future)."""
    if entry.get("confidence") == "high":
        return True
    try:
        cached = date.fromisoformat(str(entry.get("cached_at")))
    except ValueError:
        return False  # no or bad timestamp: treat as expired
    return 0 <= (date.today() - cached).days <= _ttl_days()


def _read_store() -> dict:
    """All stored entries (creating the runtime file from the seed on first run). A corrupt file is set aside."""
    with _STORE_LOCK:
        if not os.path.exists(MAPPINGS_FILE) and os.path.exists(SEED_FILE):
            shutil.copyfile(SEED_FILE, MAPPINGS_FILE)
        try:
            with open(MAPPINGS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, RecursionError):
            # Keep the damaged file for the user instead of silently overwriting it on the next save
            try:
                os.replace(MAPPINGS_FILE, f"{MAPPINGS_FILE}.corrupt-{datetime.now():%Y%m%d-%H%M%S}")
            except OSError:
                pass
            return {}
        return data if isinstance(data, dict) else {}


def _write_store(data: dict) -> bool:
    """Atomic write: a crash mid-write never leaves a truncated mappings file."""
    with _STORE_LOCK:
        try:
            fd, tmp = tempfile.mkstemp(dir=os.path.dirname(MAPPINGS_FILE), suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            os.replace(tmp, MAPPINGS_FILE)
            return True
        except OSError:
            return False


def _chapter(value) -> Optional[int]:
    n = to_int(value)
    return n if n is not None and 1 <= n <= MAX_CHAPTER else None


def _safe_sources(sources) -> list[str]:
    """Only plain http(s) URLs are kept, so a stored or imported entry can never smuggle a javascript: link into the UI."""
    if not isinstance(sources, list):
        return []
    return [u for u in (safe_href(s) for s in sources[:10] if isinstance(s, str)) if u]


def _clean_entry(raw) -> Optional[dict]:
    """Validated copy of a stored mapping, or None if it is malformed (never raises)."""
    try:
        if not isinstance(raw, dict):
            return None
        first, last = _chapter(raw.get("first_chapter")), _chapter(raw.get("last_chapter"))
        if first is None and last is None or (first and last and first > last):
            return None
        confidence = raw.get("confidence") if raw.get("confidence") in ("high", "low") else "low"
        evidence_raw = raw.get("evidence") if isinstance(raw.get("evidence"), dict) else {}
        evidence = {k: {"source": safe_href(v.get("source")), "quote": clean_text(v.get("quote"))[:400]}
                    for k, v in evidence_raw.items()
                    if k in ("first_chapter", "last_chapter") and isinstance(v, dict)}
        return {
            "title": clean_text(raw.get("title") if isinstance(raw.get("title"), str) else "")[:200],
            "first_chapter": first,
            "last_chapter": last,
            "confidence": confidence,
            "note": clean_text(raw.get("note") if isinstance(raw.get("note"), str) else "")[:500],
            "sources": _safe_sources(raw.get("sources")),
            "evidence": evidence,
            "cached_at": str(raw.get("cached_at") or "")[:10],
        }
    except Exception:
        return None


def get_mapping(anime_id: int) -> Optional[dict]:
    entry = _clean_entry(_read_store().get(f"anime:{anime_id}"))
    return entry if entry and _is_fresh(entry) else None


def save_mapping(anime_id: int, mapping: dict, overwrite_lock: bool = False) -> bool:
    """Store a mapping. An automatic (web) save never replaces an entry the user has locked meanwhile."""
    entry = _clean_entry({**mapping, "cached_at": date.today().isoformat()})
    if entry is None:
        return False
    key = f"anime:{int(anime_id)}"
    with _STORE_LOCK:
        store = _read_store()
        current = _clean_entry(store.get(key))
        if current and current["confidence"] == "high" and not overwrite_lock:
            return False
        store[key] = entry
        return _write_store(store)


def lock_mapping(anime_id: int, title: str, first_chapter, last_chapter, sources=None) -> bool:
    """Save a user-verified mapping (confidence high, never expires)."""
    return save_mapping(anime_id, {
        "title": title, "first_chapter": first_chapter, "last_chapter": last_chapter,
        "confidence": "high", "note": "User verified.", "sources": sources or [],
    }, overwrite_lock=True)


def unlock_mapping(key: str) -> bool:
    with _STORE_LOCK:
        store = _read_store()
        if key not in store:
            return False
        del store[key]
        return _write_store(store)


def locked_mappings() -> dict:
    """All user-verified entries, keyed 'anime:<id>'."""
    out = {}
    for key, raw in _read_store().items():
        entry = _clean_entry(raw) if KEY_PATTERN.match(str(key)) else None
        if entry and entry["confidence"] == "high":
            out[key] = entry
    return out


def export_locked() -> str:
    return json.dumps(locked_mappings(), indent=2, ensure_ascii=False)


def _no_duplicate_keys(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError(f"duplicate key {next(k for k in keys if keys.count(k) > 1)!r}"[:80])
    return dict(pairs)


def import_locked(data: bytes | str, max_entries: int = 500) -> tuple[int, list[str]]:
    """Merge user-verified mappings from an exported JSON file. Returns (imported, problems)."""
    try:
        text = data.decode("utf-8") if isinstance(data, bytes) else data
        parsed = json.loads(text, object_pairs_hook=_no_duplicate_keys)
    except UnicodeDecodeError:
        return 0, ["The file is not UTF-8 text."]
    except (ValueError, RecursionError) as e:  # RecursionError: deeply nested input such as [[[[...]]]]
        return 0, [f"Not valid JSON: {str(e)[:120]}"]
    if not isinstance(parsed, dict):
        return 0, ["The file must contain a JSON object."]
    if len(parsed) > max_entries:
        return 0, [f"Too many entries ({len(parsed)} > {max_entries})."]
    problems, imported = [], 0
    with _STORE_LOCK:
        store = _read_store()
        for key, raw in parsed.items():
            entry = _clean_entry(raw) if KEY_PATTERN.match(str(key)) else None
            if entry is None:
                problems.append(f"Skipped {clean_text(str(key))[:40]!r}: not a valid mapping.")
                continue
            store[key] = {**entry, "confidence": "high", "note": "Imported as user verified.",
                          "cached_at": date.today().isoformat()}
            imported += 1
        if imported and not _write_store(store):
            return 0, ["Could not write the mappings file."]
    return imported, problems


# ── Per-entry mapping lookup ─────────────────────────────────────────────────

def _llm_entry_mapping(series_name: str, entry: AnimeEntry, aliases: list[str]) -> dict:
    """Ask the LLM, over a web search, which chapters one anime entry adapts. Keeps only quoted numbers."""
    airing = entry.status == "RELEASING"
    episodes = f"{entry.episodes} episodes{' aired so far' if airing else ''}" if entry.episodes else "episode count unknown"
    target = f"latest aired episode (episode {entry.episodes})" if airing and entry.episodes else "final episode"
    prompt = f"""
The anime '{entry.title}' ({entry.format}, {episodes}, started {entry.start[0]}) is an adaptation of the manga '{series_name}'.
Current Reference Date: {datetime.now():%B %d, %Y}.

Using only the numbered web search results below, answer:
1. first_chapter: the first manga chapter this anime entry adapts.
2. last_chapter: the last manga chapter adapted by its {target}.

Output a JSON block:
{{
  "first_chapter": integer_or_null,
  "last_chapter": integer_or_null,
  "evidence": {{"first_chapter": {{"source": n, "quote": "..."}}, "last_chapter": {{"source": n, "quote": "..."}}}}
}}
Return ONLY the JSON block inside ```json and ``` code fence.
"""
    res = mcp_server.run_tool("llm_search_tool", {
        "prompt": prompt,
        "series_name": series_name,
        "aliases": [*aliases, entry.title],
        "search_query": f"{entry.title} anime manga chapters adapted",
        "temperature": 0.1,
        "require_sources": True,  # no sources -> nothing to quote -> no LLM call
    })
    meta = res.get("grounding_metadata") or {}
    out = {"search_status": meta.get("search_status", ""), "model": meta.get("model", ""), "guard": meta.get("guard", ""),
           "blocked": meta.get("blocked", 0), "llm_calls": 0 if res.get("finish_reason") == "skipped_no_sources" else 1,
           "first_chapter": None, "last_chapter": None, "evidence": {}, "sources": [], "note": ""}
    if not res.get("text"):
        return out
    data = extract_json_block(res["text"])
    results = res.get("results") or []
    for field in ("first_chapter", "last_chapter"):
        proof = check_evidence(_chapter(data.get(field)), (data.get("evidence") or {}).get(field), results)
        if proof:
            out[field] = _chapter(data.get(field))
            out["evidence"][field] = proof
    if out["first_chapter"] and out["last_chapter"] and out["first_chapter"] > out["last_chapter"]:
        out.update(first_chapter=None, last_chapter=None, evidence={})
    out["sources"] = list(dict.fromkeys(p["source"] for p in out["evidence"].values()))
    # The model's free-text note is not kept: it is the one output no check can verify (an injected page
    # could make it say anything). The card's text is written by code from the verified numbers.
    out["note"] = "Quoted from web search results." if out["evidence"] else ""
    return out


def _apply_bound(mapping: dict, bound: Optional[int]) -> dict:
    """
    Drop chapter numbers no source should be able to claim: beyond the manga's total chapters (AniList) or far
    beyond what the episodes aired so far could cover. Stops a lying page ("adapts chapters 1 to 9999") that a
    verbatim quote alone cannot catch.
    """
    dropped, bad_quotes = [], set()
    evidence = mapping.get("evidence") or {}
    for field in ("first_chapter", "last_chapter"):
        value = mapping.get(field)
        if bound and value is not None and value > bound:
            dropped.append(value)
            bad_quotes.add((evidence.get(field) or {}).get("quote"))
    for field in ("first_chapter", "last_chapter"):
        # a source that states an impossible number is not trusted for its other numbers either
        if mapping.get(field) in dropped or (evidence.get(field) or {}).get("quote") in bad_quotes - {None}:
            mapping[field] = None
            evidence.pop(field, None)
    if dropped:
        mapping["note"] = (f"{mapping.get('note', '')} Ignored implausible chapter number(s) {dropped}: "
                           f"more than {bound} for this point in the anime.").strip()
        if mapping.get("first_chapter") is None and mapping.get("last_chapter") is None:
            mapping["confidence"] = "unknown"
    return mapping


def _fandom_mapping(titles: list[str], entry: AnimeEntry, episode: Optional[int], bound: Optional[int] = None) -> Optional[dict]:
    """Chapter reached by `episode` (absolute numbering) according to the series' fan wiki, as a mapping dict."""
    found = mcp_server.fandom_episode_chapters(titles, episode) if episode else None
    if not found:
        return None
    proof = {"source": found["url"], "quote": found["quote"]}
    mapping = _apply_bound({"title": entry.title, "first_chapter": None, "last_chapter": found["chapter"], "confidence": "low",
                            "sources": [found["url"]], "evidence": {"last_chapter": proof}, "note": "From the fan wiki's episode page.",
                            "search_status": "fan_wiki", "model": "", "blocked": 0, "llm_calls": 0}, bound)
    return mapping if mapping["last_chapter"] is not None else None


def _entry_mapping(series_name: str, entry: AnimeEntry, aliases: list[str], last_episode: Optional[int] = None,
                   bound: Optional[int] = None) -> dict:
    """
    Mapping for one anime entry: the store first (user-locked or cached), then the fan wiki's page for the
    entry's last episode (`last_episode`, absolute numbering), then the LLM over a web search.
    """
    cached = get_mapping(entry.anime_id)
    if cached:
        cached = {**cached, "search_status": "cached", "model": "", "blocked": 0, "llm_calls": 0}
        if cached["note"] != "User verified.":  # web-cached and imported numbers are re-checked against today's facts
            cached = _apply_bound(cached, bound)
        if cached["first_chapter"] is not None or cached["last_chapter"] is not None:
            return cached
    wiki = _fandom_mapping([series_name, *aliases], entry, last_episode, bound)
    if wiki:
        if entry.status == "FINISHED":
            save_mapping(entry.anime_id, wiki)
        return wiki
    found = _apply_bound(_llm_entry_mapping(series_name, entry, aliases), bound)
    verified = found["first_chapter"] is not None or found["last_chapter"] is not None
    found["confidence"] = "low" if verified else "unknown"
    found["title"] = entry.title
    if verified and entry.status == "FINISHED":  # an airing season's numbers change weekly: not cached
        save_mapping(entry.anime_id, found)
    return found


# ── Agent ────────────────────────────────────────────────────────────────────

def _episode_offset(aired: list[AnimeEntry], target: AnimeEntry) -> int:
    """
    Episodes before `target` in fan-wiki (absolute) numbering: the episodes of its own continuity's earlier entries
    of the same kind (TV or ONA; movies are walked through but not counted), following AniList PREQUEL links.
    A reboot such as Fullmetal Alchemist: Brotherhood has no prequel, so its numbering starts at 0.
    Without relation data (old responses), falls back to all earlier entries of the same kind.
    """
    family = ("ONA",) if target.format == "ONA" else ("TV", "TV_SHORT")
    if not any(e.prequel_ids for e in aired):
        return sum(e.episodes or 0 for e in aired if e.start < target.start and e.format in family)
    by_id = {e.anime_id: e for e in aired}
    seen, stack, total = {target.anime_id}, list(target.prequel_ids), 0
    while stack:
        anime_id = stack.pop()
        entry = by_id.get(anime_id)
        if entry is None or anime_id in seen:
            continue
        seen.add(anime_id)
        if entry.format in family:
            total += entry.episodes or 0
        stack.extend(entry.prequel_ids)
    return total


def _plausible_max(aired: list[AnimeEntry], entry: AnimeEntry, manga_chapters: Optional[int]) -> int:
    """Generous upper bound for the chapters an anime entry can reach: 12 per episode so far, capped by the manga."""
    episodes = _episode_offset(aired, entry) + (24 if entry.format == "MOVIE" else (entry.episodes or 12))
    bound = max(40, 12 * episodes)
    return min(bound, manga_chapters) if manga_chapters else bound


def _progress_label(e: AnimeEntry) -> str:
    total = e.episodes if e.episodes is not None else "?"
    return f"{e.title} ({e.user_progress}/{total})"


def run(
    series_name: str,
    anime_entries: list[AnimeEntry] | None = None,
    aliases: list[str] | None = None,
    anime_list_error: str = "",
    manga_chapters: Optional[int] = None,
) -> AdaptationOutput:
    """Main entry point. Determines the safe manga chapter to resume from, based on the user's anime progress."""
    try:
        all_entries = anime_entries or []
        aired = [e for e in all_entries if e.aired]
        upcoming = [e.title for e in all_entries if e.status == "NOT_YET_RELEASED"]
        aliases = aliases or []

        if not aired:
            note = "AniList lists no aired anime adaptation of this manga"
            note += f" ({upcoming[0]} is announced)." if upcoming else "."
            return AdaptationOutput(
                agent_status="success", series=series_name, anime_status="NO_ADAPTATION",
                safe_resume_chapter=1, confidence="high", basis="no_adaptation",
                note=note + " Nothing to skip: read from Chapter 1 (or your own manga progress).",
                message="Answered from AniList.",
            )

        anime_status = "ONGOING" if any(e.status == "RELEASING" for e in aired) else "FINISHED"
        episodes_aired = sum(e.episodes or 0 for e in aired if e.format != "MOVIE") or None
        watched = [e for e in aired if e.watched]

        if watched:
            basis, target = "your_anime_progress", watched[-1]
            finished = target.finished_watching or (
                target.status == "RELEASING" and target.episodes is not None and target.user_progress >= target.episodes)
            summary = "You watched: " + ", ".join(_progress_label(e) for e in watched)
        else:
            basis, target, finished = "whole_anime", aired[-1], True
            summary = ("No anime progress for this series on your AniList"
                       + (f" ({anime_list_error})" if anime_list_error else "")
                       + ", so this assumes you watched everything aired.")

        mappings, used = [], []
        offset = _episode_offset(aired, target)
        exact, mapped_title, caveat = None, target.title, ""
        if not finished and target.user_progress > 0 and target.format != "MOVIE":
            # Fan wiki for the exact episode the user stopped at: resume right after it, no re-reading
            exact = _fandom_mapping([series_name, *aliases], target, offset + target.user_progress,
                                    _plausible_max(aired, target, manga_chapters))
        if exact:
            mappings.append(exact)
            chapter_eq = exact["last_chapter"]
            resume = chapter_eq + 1
            finished_note = f"Episode {target.user_progress} of {target.title} reaches chapter {chapter_eq}"
        else:
            finished_note = ""
            # Movies have no "Episode N" wiki page: they go straight to the store / web search
            last_episode = offset + target.episodes if finished and target.episodes and target.format != "MOVIE" else None
            m = _entry_mapping(series_name, target, aliases, last_episode, _plausible_max(aired, target, manga_chapters))
            mappings.append(m)
            used.append({"anime_id": target.anime_id, "title": target.title, "first_chapter": m["first_chapter"],
                         "last_chapter": m["last_chapter"], "confidence": m["confidence"],
                         "needed": "last_chapter" if finished else "first_chapter"})

            if finished:
                chapter_eq = m["last_chapter"]
                resume = chapter_eq + 1 if chapter_eq else None
                earlier = [e for e in watched if e.format != "MOVIE" and e.finished_watching and e.start < target.start]
                if resume is None and target.format == "MOVIE" and earlier:
                    # Unmapped movie: fall back to the last series season the user finished (safe, may re-read)
                    prev = earlier[-1]
                    pm = _entry_mapping(series_name, prev, aliases,
                                        _episode_offset(aired, prev) + prev.episodes if prev.episodes else None,
                                        _plausible_max(aired, prev, manga_chapters))
                    mappings.append(pm)
                    used.append({"anime_id": prev.anime_id, "title": prev.title,
                                 "first_chapter": pm["first_chapter"], "last_chapter": pm["last_chapter"],
                                 "confidence": pm["confidence"], "needed": "last_chapter"})
                    if pm["last_chapter"]:
                        chapter_eq, resume, mapped_title = pm["last_chapter"], pm["last_chapter"] + 1, prev.title
                        caveat = (f" No source maps the movie {target.title}, so this is based on {prev.title};"
                                  " the movie may already cover the next chapters.")
            else:
                resume = m["first_chapter"]
                previous = [e for e in aired if e.start < target.start and e.format != "MOVIE"]
                if resume is None and previous:  # derive from where the previous entry ends
                    prev = previous[-1]
                    pm = _entry_mapping(series_name, prev, aliases,
                                        _episode_offset(aired, prev) + prev.episodes if prev.episodes else None,
                                        _plausible_max(aired, prev, manga_chapters))
                    mappings.append(pm)
                    used.append({"anime_id": prev.anime_id, "title": prev.title,
                                 "first_chapter": pm["first_chapter"], "last_chapter": pm["last_chapter"],
                                 "confidence": pm["confidence"], "needed": "last_chapter"})
                    if pm["last_chapter"]:
                        resume = pm["last_chapter"] + 1
                elif resume is None and not previous:
                    resume = 1  # partway through the first adaptation: nothing to skip
                chapter_eq = resume - 1 if resume else None

        relevant = [x for x in mappings if x["confidence"] != "unknown"] or mappings
        confidence = "unknown" if resume is None else min((x["confidence"] for x in relevant), key=_RANK.get)
        if resume == 1 and not finished and len(used) == 1 and used[0]["first_chapter"] is None:
            confidence = "high"  # first adaptation, nothing to skip: no number needed

        if resume is None:
            note = (f"No source states which manga chapter {target.title} "
                    f"{'ends at' if finished else 'starts at'}, so the resume point is unknown. "
                    "If you know it, enter it with Verify & Lock.")
        elif exact:
            note = f"{finished_note}, so resume at chapter {resume}."
        elif finished:
            note = f"{mapped_title} adapts up to chapter {chapter_eq}, so resume at chapter {resume}.{caveat}"
        else:
            note = (f"You're partway through {target.title}, whose material starts at chapter {resume}. "
                    "Resuming there skips nothing (you'll re-read some of what you watched).")
        later = [e.title for e in aired if e.start > target.start and e.format in ("TV", "TV_SHORT")]
        if later and basis == "your_anime_progress":
            note += f" Not watched yet: {', '.join(later)}."
        if upcoming:
            note += f" Announced: {', '.join(upcoming)}."

        evidence = {}
        for x in mappings:
            for field, p in (x.get("evidence") or {}).items():
                label = "chapter reached" if x is exact else field.replace("_", " ")
                evidence[f"{x.get('title') or target.title}: {label}"] = p
        sources = list(dict.fromkeys(s for x in mappings for s in _safe_sources(x.get("sources"))))
        statuses = [x["search_status"] for x in mappings]
        return AdaptationOutput(
            agent_status="success",
            series=series_name,
            anime_status=anime_status,
            anime_episodes_aired=episodes_aired,
            manga_chapter_equivalent=chapter_eq,
            safe_resume_chapter=resume,
            confidence=confidence,
            note=note,
            message="Resolved from your AniList anime progress." if basis == "your_anime_progress" else "Resolved for the whole aired anime.",
            sources=sources,
            search_status="cached" if all(s == "cached" for s in statuses) else next((s for s in statuses if s != "cached"), ""),
            basis=basis,
            watched=summary,
            evidence=evidence,
            entries_used=used,
            model=next((x["model"] for x in reversed(mappings) if x.get("model")), ""),
            blocked=sum(x.get("blocked", 0) for x in mappings),
            screening="unavailable" if any(x.get("guard") == "unavailable" for x in mappings) else "",
            llm_calls=sum(x.get("llm_calls", 0) for x in mappings),
        )

    except Exception as e:
        normalized_err = normalize_error(e, "Adaptation Tracker")
        return AdaptationOutput(
            agent_status="fallback",
            series=series_name,
            anime_status="UNKNOWN",
            confidence="unknown",
            note=normalized_err["message"],
            message=normalized_err["message"],
        )
