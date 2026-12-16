"""
MangaScope — Memory layer.

Persists lightweight user context to memory.json for personalization only.
Memory is NEVER used as a cache — live AniList calls always happen regardless.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unicodedata
from datetime import datetime
from typing import Optional

from schemas import UserMemory

MEMORY_FILE = os.path.join(os.path.dirname(__file__), "memory.json")
_LOCK = threading.RLock()  # Streamlit sessions are threads of one process: serialize read-modify-write


def _clean_title(title: str) -> str:
    """Normalize a series name for comparison: letters and digits of any script, case-folded (進撃の巨人 stays distinct)."""
    return "".join(ch for ch in unicodedata.normalize("NFKC", str(title or "")).casefold() if ch.isalnum())


def read_json(path: str):
    """
    Parsed JSON file, or None if it is missing. A file that is not valid JSON is set aside and counts as missing.
    Raises OSError when the file cannot be read right now (e.g. locked by another program): callers must not save then,
    or they would replace good data with an empty store.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None
    except (ValueError, RecursionError):  # invalid JSON or UTF-8, nesting bomb
        os.replace(path, f"{path}.corrupt-{datetime.now():%Y%m%d-%H%M%S}")
        return None


def write_json(path: str, data) -> bool:
    """Atomic write: a crash mid-write never leaves a truncated file."""
    tmp = None
    try:
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)), suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
        return True
    except OSError:
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        return False


def _read_all() -> list:
    """All user records; a missing or malformed file counts as empty (personalization is optional)."""
    with _LOCK:
        raw = read_json(MEMORY_FILE)
    raw = [raw] if isinstance(raw, dict) else raw
    return [r for r in raw if isinstance(r, dict) and isinstance(r.get("username"), str)] if isinstance(raw, list) else []


def load_memory(username: str) -> Optional[UserMemory]:
    """
    Load memory for a specific user from memory.json.
    Returns None if no memory exists or the file is corrupted or unreadable.
    """
    try:
        users = _read_all()
    except OSError:
        return None
    for entry in users:
        if entry["username"].lower() == username.lower():
            try:
                return UserMemory(**entry)
            except Exception:  # schema-invalid record: ignore it rather than abort the analysis
                return None
    return None


def save_memory(
    username: str,
    series: str,
    chapters_read: int,
    recommendation_given: Optional[str] = None,
) -> None:
    """
    Save or update memory for a user+series combination.
    Merges into existing memory.json without overwriting other users/series. Skipped if the file cannot be read now.
    """
    with _LOCK:
        try:
            _save_locked(username, series, chapters_read, recommendation_given)
        except OSError:
            pass


def _save_locked(username: str, series: str, chapters_read: int, recommendation_given: Optional[str]) -> None:
    all_users = _read_all()

    # Find or create user entry
    user_entry = None
    for entry in all_users:
        if entry.get("username", "").lower() == username.lower():
            user_entry = entry
            break

    if user_entry is None:
        user_entry = {
            "username": username,
            "series_history": [],
        }
        all_users.append(user_entry)

    # Update last_run
    user_entry["last_run"] = datetime.now().strftime("%Y-%m-%d")

    # Find or create series entry within user
    series_found = False
    if not isinstance(user_entry.get("series_history"), list):
        user_entry["series_history"] = []
    for s in user_entry["series_history"]:
        if isinstance(s, dict) and _clean_title(s.get("series", "")) == _clean_title(series):
            # Update the stored name to match the latest casing/branding (like [Oshi no Ko])
            s["series"] = series
            s["chapters_read_at_last_run"] = chapters_read
            if recommendation_given is not None:
                s["recommendation_given"] = recommendation_given
            series_found = True
            break

    if not series_found:
        user_entry["series_history"].append({
            "series": series,
            "chapters_read_at_last_run": chapters_read,
            "recommendation_given": recommendation_given,
        })

    write_json(MEMORY_FILE, all_users)


def get_previous_chapters(username: str, series: str) -> Optional[int]:
    """
    Quick helper: returns chapters_read from the last run for a series,
    or None if no memory exists.
    """
    mem = load_memory(username)
    if mem is None:
        return None
    for s in mem.series_history:
        if _clean_title(s.series) == _clean_title(series):
            return s.chapters_read_at_last_run
    return None
