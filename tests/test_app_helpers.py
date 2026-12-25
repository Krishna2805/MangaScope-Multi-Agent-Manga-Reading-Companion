"""Unit tests for pure helper functions in app.py."""

import importlib
import time

import pytest

from schemas import AdaptationOutput


@pytest.fixture(autouse=True)
def _load_app(_isolate_state_and_block_network):
    """Importing app.py runs the whole page, which reads the mapping store: only do it once the store points to tmp_path."""
    global app
    app = importlib.import_module("app")


class TestEscapingAndLinks:
    def test_esc_handles_none_and_html_chars(self):
        assert app.esc(None) == ""
        assert app.esc('<script>alert("x")</script>') == "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;"

    def test_md_escape_strips_invisible_and_escapes_markdown(self):
        out = app.md_escape("A\u200b[link](http://x) *bold* `code`!")
        assert "\u200b" not in out
        assert out == r"A\[link\]\(http://x\) \*bold\* \`code\`\!"

    def test_link_allows_plain_http_https_and_rejects_unsafe(self):
        assert app.link("javascript:alert(1)") == ""
        assert app.link("https://user@evil.com/") == ""
        rendered = app.link('https://example.com/path?a=1')
        assert rendered == '<a href="https://example.com/path?a=1" target="_blank" rel="noopener noreferrer nofollow">example.com</a>'


class TestGroundingAndEvidenceHtml:
    def test_grounding_html_branches(self):
        anilist_out = AdaptationOutput(series="S", sources=[])
        assert "Answered from AniList data." in app.grounding_html(anilist_out, from_anilist=True)

        cached_no_src = AdaptationOutput(series="S", search_status="cached", sources=[])
        assert "(entered by you)." in app.grounding_html(cached_no_src)

        cached_with_src = AdaptationOutput(series="S", search_status="cached", sources=["https://a.com/1"])
        assert "From your saved mappings · sources:" in app.grounding_html(cached_with_src)
        assert "a.com" in app.grounding_html(cached_with_src)

        web_ok = AdaptationOutput(series="S", search_status="ok", sources=["https://b.org/x"])
        assert "Web sources:" in app.grounding_html(web_ok)

        hidden_links = AdaptationOutput(series="S", search_status="ok", sources=["javascript:alert(1)"])
        assert "links were hidden" in app.grounding_html(hidden_links)

        unverified = AdaptationOutput(
            series="S",
            search_status="no_results",
            sources=[],
            blocked=2,
            screening="unavailable",
            model="m<1>",
        )
        html_out = app.grounding_html(unverified)
        assert "Unverified – no web context (search: no_results)." in html_out
        assert "2 search result(s) dropped" in html_out
        assert "screening was unavailable" in html_out
        assert "Answered by m&lt;1&gt;" in html_out

    def test_evidence_html_renders_labels_and_escapes_quotes(self):
        assert app.evidence_html({}) == ""
        ev = {
            "next_arc": {"quote": "<b>Arc</b>", "source": "https://a.com/1"},
            "first_chapter": {"quote": "Ch 1", "source": "javascript:bad"},
        }
        rendered = app.evidence_html(ev)
        assert "Evidence (2)" in rendered
        assert "<strong>Arc</strong>" in rendered
        assert "<strong>first chapter</strong>" in rendered
        assert "&lt;b&gt;Arc&lt;/b&gt;" in rendered
        assert "javascript:" not in rendered


class TestCooldownLeft:
    def test_cooldown_boundaries(self, monkeypatch):
        now = 1000.0
        monkeypatch.setattr(time, "time", lambda: now)

        monkeypatch.setattr(app.st, "session_state", {})
        assert app._cooldown_left() == 0

        monkeypatch.setattr(app.st, "session_state", {"last_run_at": 1000.0})
        assert app._cooldown_left() == 10

        monkeypatch.setattr(app.st, "session_state", {"last_run_at": 990.5})
        assert app._cooldown_left() == 1

        monkeypatch.setattr(app.st, "session_state", {"last_run_at": 990.0})
        assert app._cooldown_left() == 0
