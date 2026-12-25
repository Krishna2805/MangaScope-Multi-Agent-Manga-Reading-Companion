"""Shared test isolation for MangaScope: redirect all state files to tmp_path, reset caches, and block live network."""

import os
import sys
import pytest

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


@pytest.fixture(autouse=True)
def _isolate_state_and_block_network(tmp_path, monkeypatch):
    import memory
    import requests
    from agents import tracker_agent
    from mcp_tools import mcp_server

    state_dir = tmp_path / "state"
    state_dir.mkdir()

    monkeypatch.setattr(memory, "MEMORY_FILE", str(state_dir / "memory.json"))
    monkeypatch.setattr(tracker_agent, "MAPPINGS_FILE", str(state_dir / "verified_mappings.json"))
    monkeypatch.setattr(tracker_agent, "SEED_FILE", str(state_dir / "no_seed.json"))
    monkeypatch.setenv("MANGASCOPE_TRACE_FILE", str(state_dir / "trace.json"))

    mcp_server._wiki_cache.clear()
    monkeypatch.setattr(mcp_server, "_groq_client", None)

    def _no_network(*args, **kwargs):
        raise AssertionError("Real network or external API call is forbidden in tests")

    monkeypatch.setattr(requests.sessions.Session, "request", _no_network)
    monkeypatch.setattr(mcp_server, "DDGS", None)
    monkeypatch.setattr(mcp_server, "Groq", _no_network)
    yield
    mcp_server._wiki_cache.clear()
