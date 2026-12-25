"""Unit tests for mcp_tools/mcp_server.py: text cleaning, JSON extraction, evidence rules, wiki parser, search, and Groq model chain."""

import json
import groq
import httpx
import pytest
import requests

from mcp_tools import mcp_server


def _req():
    return httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def _resp(status: int):
    return httpx.Response(status, request=_req())


class TestTextAndJsonHelpers:
    def test_norm_and_clean_text_and_loose(self):
        assert mcp_server._norm("Hunter × Hunter: Ōkami!") == "hunterxhunterokami"
        assert mcp_server._norm("進撃の巨人") == ""
        assert mcp_server.clean_text("a\nb\tc\u200b\u202e\x00\ufeffd") == "a\nb\tcd"
        assert mcp_server.clean_text(None) == ""
        assert mcp_server._loose("  “Frieren’s”\u00a0Arc\u2014Ch.\n  60  ") == '"frieren\'s" arc-ch. 60'

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ('```json\n{"a": 1}\n```', {"a": 1}),
            ('```JSON\n{"a": 2}', {"a": 2}),  # unclosed fence & uppercase JSON
            ('Here is it:\n```bad\nnot json\n```\n{"a": 3}\ntrailing', {"a": 3}),  # fallback to braced
            ('{"a": 4}', {"a": 4}),
            ('["list"]\n{"a": 5}', {"a": 5}),
        ],
    )
    def test_extract_json_block_valid(self, raw, expected):
        assert mcp_server.extract_json_block(raw) == expected

    @pytest.mark.parametrize("raw", ["", None, "[1, 2, 3]", "no braces", '{"broken": ', "```json\n[1,2]\n```"])
    def test_extract_json_block_rejects_non_dict_or_invalid(self, raw):
        with pytest.raises(ValueError):
            mcp_server.extract_json_block(raw)

    def test_extract_json_block_truncates_at_20000_chars(self):
        # JSON placed past 20,000 chars is beyond the scan cap
        raw = ("x" * 20005) + '{"a": 1}'
        with pytest.raises(ValueError):
            mcp_server.extract_json_block(raw)

    @pytest.mark.parametrize(
        "val,expected",
        [
            (0, 0),
            (42, 42),
            (-3, -3),
            (12.0, 12),
            ("  1234567 ", 1234567),  # max 7 digits
            ("12345678", None),  # 8 digits rejected
            (True, None),
            (False, None),
            (12.9, None),
            (float("inf"), None),
            (float("nan"), None),
            ("-5", None),
            ("12a", None),
            ("12.0", None),
            (None, None),
        ],
    )
    def test_to_int_rules(self, val, expected):
        assert mcp_server.to_int(val) == expected


class TestCheckEvidence:
    RESULTS = [
        {"title": "Guide", "body": "Season 1 adapts chapters 1 to 60 and costs $60.99 or 600 yen.", "href": "https://ex.com/1"},
        {"title": "Arcs", "body": "The Kōshien arc spans chapters 10–40. Season 2 does not adapt chapter 178.", "href": "https://ex.com/2"},
        {"title": "ChAbbr", "body": "Resumes at ch. 60 in the manga and 60 manga chapters total.", "href": "https://ex.com/3"},
    ]

    def test_accepts_exact_and_loose_typographic_match(self):
        res = mcp_server.check_evidence(60, {"source": 1, "quote": '  "adapts chapters 1 to 60"  '}, self.RESULTS)
        assert res == {"source": "https://ex.com/1", "quote": "adapts chapters 1 to 60"}

        res2 = mcp_server.check_evidence("Kōshien arc", {"source": 2, "quote": "The Koshien arc spans chapters 10-40"}, self.RESULTS)
        # Wait: NFKC does NOT strip macron on ō, so "Koshien" != "Kōshien"
        assert res2 is None
        res3 = mcp_server.check_evidence("Kōshien arc", {"source": 2, "quote": "The Kōshien arc spans chapters 10-40"}, self.RESULTS)
        assert res3 == {"source": "https://ex.com/2", "quote": "The Kōshien arc spans chapters 10-40"}

    def test_rejects_short_quote_bad_source_and_negations(self):
        short_res = [{"title": "T", "body": "Arc one!", "href": "https://ex.com/s"}]
        assert mcp_server.check_evidence("Arc", {"source": 1, "quote": "Arc one"}, short_res) is None  # 7 chars < 8
        assert mcp_server.check_evidence("Arc", {"source": 1, "quote": "Arc one!"}, short_res) is not None  # 8 chars accepted
        assert mcp_server.check_evidence(60, {"source": 0, "quote": "adapts chapters 1 to 60"}, self.RESULTS) is None
        assert mcp_server.check_evidence(60, {"source": 4, "quote": "adapts chapters 1 to 60"}, self.RESULTS) is None
        assert mcp_server.check_evidence(60, {"source": True, "quote": "adapts chapters 1 to 60"}, self.RESULTS) is None
        assert mcp_server.check_evidence(None, {"source": 1, "quote": "adapts chapters 1 to 60"}, self.RESULTS) is None
        assert mcp_server.check_evidence(178, {"source": 2, "quote": "Season 2 does not adapt chapter 178"}, self.RESULTS) is None

    def test_rejects_price_decimal_large_number_and_substring_word(self):
        assert mcp_server.check_evidence(60, {"source": 1, "quote": "costs $60.99 or 600 yen"}, self.RESULTS) is None
        assert mcp_server.check_evidence(60, {"source": 3, "quote": "60 manga chapters total"}, self.RESULTS) is not None
        assert mcp_server.check_evidence("arc", {"source": 2, "quote": "Season 2 does not"}, self.RESULTS) is None
        # Span > 40 chars between "chapter" and number fails
        long_body = [{"title": "T", "body": "chapter " + ("x" * 45) + " 60", "href": "https://ex.com/long"}]
        assert mcp_server.check_evidence(60, {"source": 1, "quote": long_body[0]["body"]}, long_body) is None

    @pytest.mark.parametrize("quote", [
        "Resumes at ch. 60 in the manga", "Resumes at ch.60 in the manga", "Season one ends with Ch. 60",
        "covers ch. 1-60 of it", "Resumes at ch 60 in the manga", "Resumes at chapter 60 in the manga",
    ])
    def test_every_spelling_of_chapter_is_accepted(self, quote):
        results = [{"title": "T", "body": quote, "href": "https://ex.com/1"}]
        assert mcp_server.check_evidence(60, {"source": 1, "quote": quote}, results) == {"source": "https://ex.com/1", "quote": quote}

    @pytest.mark.parametrize("quote", [
        "Resumes at ch. 600 in the manga", "Resumes at ch.60.5 in the manga", "Resumes at ch. 1.60 in the manga",
        "Resumes at ch. 5. It has 60 comments", "Watch 60 episodes of it", "The branch.60 build is out", "It costs ch. $60 there",
    ])
    def test_numbers_that_are_not_that_chapter_stay_rejected(self, quote):
        results = [{"title": "T", "body": quote, "href": "https://ex.com/1"}]
        assert mcp_server.check_evidence(60, {"source": 1, "quote": quote}, results) is None


class TestTitleKeyAndSlugsAndUrls:
    def test_title_key_colon_and_short_prefix(self):
        assert mcp_server._title_key("The Apothecary Diaries: Season 2") == "apothecarydiaries"
        assert mcp_server._title_key("Re:ZERO -Starting Life-") == "rezerostartinglife"  # "re" < 4 chars

    def test_wiki_slugs_dedup_and_cap_6(self):
        slugs = mcp_server._wiki_slugs([
            "The Apothecary Diaries: Part 1",
            "Jujutsu Kaisen",
            "One Piece",
            "進撃の巨人",  # no ASCII words -> skipped
            "Bleach",
        ])
        assert slugs == ["apothecary-diaries", "apothecarydiaries", "jujutsu-kaisen", "jujutsukaisen", "one-piece", "onepiece"]

    @pytest.mark.parametrize(
        "url,valid",
        [
            ("https://example.com/a/b?q=1#x", True),
            ("http://sub.domain.org:8080/p", True),
            ("ftp://example.com/a", False),
            ("javascript:alert(1)", False),
            ("data:text/html,hi", False),
            ("https://user@example.com/", False),
            ("https://example.com/a b", False),
            ('https://example.com/a"b', False),
            ("https://example.com/a\\b", False),
            ("", False),
        ],
    )
    def test_safe_href(self, url, valid):
        out = mcp_server.safe_href(url)
        assert (out == url) if valid else (out == "")


class TestFandomWiki:
    def test_fandom_api_rejects_bad_slug_and_handles_http_codes(self, monkeypatch):
        called = []
        monkeypatch.setattr(mcp_server.requests, "get", lambda *a, **kw: called.append(a))
        assert mcp_server._fandom_api("bad.host") is None
        assert mcp_server._fandom_api("BAD") is None
        assert mcp_server._fandom_api("a" * 61) is None
        assert called == []

        class Resp:
            def __init__(self, code, ctype="application/json", body=None):
                self.status_code = code
                self.headers = {"content-type": ctype}
                self._body = body or {}

            def json(self):
                return self._body

        monkeypatch.setattr(mcp_server.requests, "get", lambda *a, **kw: Resp(429))
        with pytest.raises(RuntimeError):
            mcp_server._fandom_api("frieren", action="query")

        monkeypatch.setattr(mcp_server.requests, "get", lambda *a, **kw: Resp(502))
        with pytest.raises(RuntimeError):
            mcp_server._fandom_api("frieren", action="query")

        monkeypatch.setattr(mcp_server.requests, "get", lambda *a, **kw: Resp(404))
        assert mcp_server._fandom_api("frieren", action="query") is None

        monkeypatch.setattr(mcp_server.requests, "get", lambda *a, **kw: Resp(200, ctype="text/html"))
        assert mcp_server._fandom_api("frieren", action="query") is None

    def test_fandom_episode_chapters_fields_refs_and_partial(self, monkeypatch):
        pages = {
            "Episode 1": "{{Ep\n|adapted_from = Ch. 3, Ch. 4 <!-- Ch. 99 -->\n}}",
            "Episode 2": "{{Ep\n|chapters = 10 - 14\n}}",
            "Episode 3": "{{Ep\n|manga = [[Chapter 20]] (p. 1-5)\n}}",
            "Episode 4": "{{Ep\n|manga = [[Chapter 1]] (partially)\n}}",
            "Episode 5": "{{Ep\n|manga = 10 - 14\n}}",  # bare numbers NOT allowed in |manga= field
            "Episode 6": "{{Ep\n|source = [[Chapter 7]]<ref>see [[Chapter 88]]</ref>\n}}",
        }

        def fake_api(wiki, **params):
            if params.get("meta") == "siteinfo":
                return {"query": {"general": {"sitename": "Sample Manga Wiki"}}}
            p = pages.get(params.get("page"))
            return {"parse": {"title": params["page"], "wikitext": {"*": p}}} if p else None

        monkeypatch.setattr(mcp_server, "_fandom_api", fake_api)

        assert mcp_server.fandom_episode_chapters(["Sample Manga"], 1)["chapter"] == 4
        assert mcp_server.fandom_episode_chapters(["Sample Manga"], 2)["chapter"] == 14
        assert mcp_server.fandom_episode_chapters(["Sample Manga"], 3)["chapter"] == 19
        assert mcp_server.fandom_episode_chapters(["Sample Manga"], 4)["chapter"] == 0
        assert mcp_server.fandom_episode_chapters(["Sample Manga"], 5) is None
        assert mcp_server.fandom_episode_chapters(["Sample Manga"], 6)["chapter"] == 7
        assert mcp_server.fandom_episode_chapters(["Sample Manga"], 0) is None

    def test_fandom_chapter_arc_range_bounds_and_missing_arc_page(self, monkeypatch):
        pages = {
            "Chapter 15": "{{Ch\n|arc = [[Early Arc#Intro|Early Arc]]\n}}",
            "Early Arc": "{{Arc\n|chapters = [[Chapter 10]] - [[Chapter 25]]\n}}",
            "Chapter 50": "{{Ch\n|arc = [[Mismatch Arc]]\n}}",
            "Mismatch Arc": "{{Arc\n|chapters = [[Chapter 1]] - [[Chapter 20]]\n}}",  # 50 not in 1..20
            "Chapter 90": "{{Ch\n|arc = Solo Arc\n}}",
        }

        def fake_api(wiki, **params):
            if params.get("meta") == "siteinfo":
                return {"query": {"general": {"sitename": "Test Wiki"}}}
            if params.get("page") == "Solo Arc":
                raise RuntimeError("arc page transient failure")
            p = pages.get(params.get("page"))
            return {"parse": {"title": params["page"], "wikitext": {"*": p}}} if p else None

        monkeypatch.setattr(mcp_server, "_fandom_api", fake_api)

        ok = mcp_server.fandom_chapter_arc(["Test"], 15)
        assert (ok["arc"], ok["end_chapter"]) == ("Early Arc", 25)

        out_of_range = mcp_server.fandom_chapter_arc(["Test"], 50)
        assert (out_of_range["arc"], out_of_range["end_chapter"]) == ("Mismatch Arc", None)

        partial = mcp_server.fandom_chapter_arc(["Test"], 90)
        assert (partial["arc"], partial["end_chapter"]) == ("Solo Arc", None)


class TestSearchAndScreening:
    def test_screen_results_threshold_and_off_switch(self, monkeypatch):
        hits = [{"title": "A", "body": "0.49"}, {"title": "B", "body": "0.50"}]
        monkeypatch.setenv("PROMPT_GUARD_MODEL", "off")
        meta = {}
        assert mcp_server._screen_results(hits, meta) == hits
        assert meta["guard"] == "off"

        monkeypatch.setenv("PROMPT_GUARD_MODEL", "guard-m")
        monkeypatch.setattr(mcp_server, "_injection_score", lambda t: 0.49 if "0.49" in t else 0.5)
        meta2 = {}
        kept = mcp_server._screen_results(hits, meta2)
        assert kept == [hits[0]]
        assert meta2 == {"blocked": 1, "guard": "on"}

    def test_search_truncates_filters_and_preserves_blocked_over_wiki_off_target(self, monkeypatch):
        ddgs_hits = [
            "not-a-dict",
            {"title": "One Piece", "body": "bad " + ("x" * 2000), "href": "javascript:alert(1)"},
            {"title": "One Piece", "body": "Inject", "href": "https://evil.example/1"},
        ]
        wiki_hits = [{"title": "Naruto", "body": "Unrelated", "href": "https://en.wikipedia.org/wiki/Naruto"}]
        monkeypatch.setattr(mcp_server, "_live_web_search", lambda q: ddgs_hits)
        monkeypatch.setattr(mcp_server, "_wikipedia_search", lambda q: wiki_hits)
        monkeypatch.setattr(mcp_server, "_injection_score", lambda t: 0.9)

        out = mcp_server._search("q", "One Piece")
        assert out["results"] == []
        assert out["meta"]["blocked"] == 1
        assert out["meta"]["search_status"] == "blocked"

    def test_search_truncates_title_and_body_before_screening(self, monkeypatch):
        seen = []
        monkeypatch.setattr(mcp_server, "_live_web_search", lambda q: [
            {"title": "One Piece " + "T" * 400, "body": "B" * 2000, "href": "https://ex.com/a"}
        ])
        monkeypatch.setattr(mcp_server, "_wikipedia_search", lambda q: [])
        monkeypatch.setattr(mcp_server, "_injection_score", lambda t: seen.append(t) or 0.1)

        out = mcp_server._search("q", "One Piece")
        assert len(out["results"][0]["title"]) == 300
        assert len(out["results"][0]["body"]) == 1600
        assert len(seen[0]) <= 300 + 1 + 1600

    def test_search_reports_ddgs_failure_even_when_wikipedia_empty(self, monkeypatch):
        monkeypatch.setattr(mcp_server, "_live_web_search", lambda q: (_ for _ in ()).throw(RuntimeError("ddgs down")))
        monkeypatch.setattr(mcp_server, "_wikipedia_search", lambda q: [])
        out = mcp_server._search("q", "One Piece")
        assert out["meta"]["search_status"] == "failed"
        assert "ddgs: ddgs down" in out["meta"]["search_error"]


class TestGroqCompletionAndRunTool:
    def test_model_chain_dedup_and_token_parsing(self, monkeypatch):
        monkeypatch.setenv("GROQ_MODEL", "m1")
        monkeypatch.setenv("GROQ_FALLBACK_MODELS", "m1, m2:750, m3:bad, m2:999")
        monkeypatch.setenv("GROQ_MAX_TOKENS", "notanint")
        assert mcp_server._model_chain() == [("m1", 4000), ("m2", 750), ("m3", 4000)]

    def test_complete_reasoning_effort_only_for_gpt_oss_and_blank_text_falls_back(self, monkeypatch):
        seen_kwargs = []

        def create(**kw):
            seen_kwargs.append(kw)
            if kw["model"] == "openai/gpt-oss-120b":
                return type("R", (), {"choices": [type("C", (), {"message": type("M", (), {"content": "   "}), "finish_reason": "length"})()]})()
            return type("R", (), {"choices": [type("C", (), {"message": type("M", (), {"content": '{"ok":1}'}), "finish_reason": "stop"})()]})()

        client = type("Cl", (), {"chat": type("Ch", (), {"completions": type("Cp", (), {"create": staticmethod(create)})()})()})()
        monkeypatch.setattr(mcp_server, "_get_groq_client", lambda: client)
        monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")
        monkeypatch.setenv("GROQ_FALLBACK_MODELS", "qwen/qwen3.8-27b:1200")
        monkeypatch.setenv("GROQ_REASONING_EFFORT", "medium")

        out = mcp_server._complete([{"role": "user", "content": "hi"}], 0.1)
        assert out["model"] == "qwen/qwen3.8-27b"
        assert seen_kwargs[0]["reasoning_effort"] == "medium"
        assert "reasoning_effort" not in seen_kwargs[1]
        assert seen_kwargs[1]["max_tokens"] == 1200

    def test_complete_payload_too_large_413_falls_back_but_auth_error_raises(self, monkeypatch):
        def create(**kw):
            if kw["model"] == "m1":
                raise groq.APIStatusError("too big", response=_resp(413), body=None)
            return type("R", (), {"choices": [type("C", (), {"message": type("M", (), {"content": "{}"}), "finish_reason": "stop"})()]})()

        client = type("Cl", (), {"chat": type("Ch", (), {"completions": type("Cp", (), {"create": staticmethod(create)})()})()})()
        monkeypatch.setattr(mcp_server, "_get_groq_client", lambda: client)
        monkeypatch.setenv("GROQ_MODEL", "m1")
        monkeypatch.setenv("GROQ_FALLBACK_MODELS", "m2")
        assert mcp_server._complete([], 0.2)["model"] == "m2"

        def fail_auth(**kw):
            raise groq.AuthenticationError("bad key", response=_resp(401), body=None)

        client2 = type("Cl", (), {"chat": type("Ch", (), {"completions": type("Cp", (), {"create": staticmethod(fail_auth)})()})()})()
        monkeypatch.setattr(mcp_server, "_get_groq_client", lambda: client2)
        with pytest.raises(groq.AuthenticationError):
            mcp_server._complete([], 0.2)

    def test_get_groq_client_missing_key_raises_config_error(self, monkeypatch):
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        with pytest.raises(mcp_server.ConfigError):
            mcp_server._get_groq_client()

    def test_run_tool_anilist_non_json_and_network_error_and_unknown_tool(self, monkeypatch):
        class BadJsonResp:
            status_code = 502
            def json(self):
                raise ValueError("not json")

        monkeypatch.setattr(mcp_server.requests, "post", lambda *a, **kw: BadJsonResp())
        res = mcp_server.run_tool("anilist_graphql_tool", {"query": "q", "variables": {}})
        assert res == {"status_code": 502, "data": {"error": "Invalid JSON response (HTTP 502)"}}

        monkeypatch.setattr(mcp_server.requests, "post", lambda *a, **kw: (_ for _ in ()).throw(requests.exceptions.Timeout("slow")))
        res2 = mcp_server.run_tool("anilist_graphql_tool", {"query": "q"})
        assert res2["status_code"] == 503
        assert "Could not reach AniList" in res2["data"]["error"]

        with pytest.raises(ValueError, match="Unknown tool name"):
            mcp_server.run_tool("bad_tool", {})

    def test_wikipedia_search_sorts_by_index_and_formats_urls(self, monkeypatch):
        class FakeResp:
            def raise_for_status(self):
                pass
            def json(self):
                return {"query": {"pages": {
                    "2": {"title": "Page Two", "extract": "Second", "index": 2},
                    "1": {"title": "Page One", "extract": "First", "index": 1},
                }}}

        monkeypatch.setattr(mcp_server.requests, "get", lambda *a, **kw: FakeResp())
        res = mcp_server._wikipedia_search("q", max_results=2)
        assert res == [
            {"title": "Page One", "body": "First", "href": "https://en.wikipedia.org/wiki/Page_One"},
            {"title": "Page Two", "body": "Second", "href": "https://en.wikipedia.org/wiki/Page_Two"},
        ]

    def test_live_web_search_requires_ddgs_and_injection_score_parses_float(self, monkeypatch):
        monkeypatch.setattr(mcp_server, "DDGS", None)
        with pytest.raises(RuntimeError, match="ddgs package"):
            mcp_server._live_web_search("q")

        fake_ddgs_cls = lambda timeout: type("D", (), {"text": lambda self, q, max_results: [{"title": "T", "href": "https://a.com", "body": "B"}]})()
        monkeypatch.setattr(mcp_server, "DDGS", fake_ddgs_cls)
        assert mcp_server._live_web_search("q", max_results=3) == [{"title": "T", "href": "https://a.com", "body": "B"}]

        client = type("Cl", (), {"chat": type("Ch", (), {"completions": type("Cp", (), {
            "create": staticmethod(lambda **kw: type("R", (), {"choices": [type("C", (), {"message": type("M", (), {"content": " 0.87 "})()})()]})())
        })()})()})()
        monkeypatch.setattr(mcp_server, "_get_groq_client", lambda: client)
        assert mcp_server._injection_score("hello") == pytest.approx(0.87)

    def test_complete_raises_when_all_models_return_blank(self, monkeypatch):
        client = type("Cl", (), {"chat": type("Ch", (), {"completions": type("Cp", (), {
            "create": staticmethod(lambda **kw: type("R", (), {"choices": [type("C", (), {"message": type("M", (), {"content": ""}), "finish_reason": "length"})()]})())
        })()})()})()
        monkeypatch.setattr(mcp_server, "_get_groq_client", lambda: client)
        monkeypatch.setenv("GROQ_MODEL", "m1")
        monkeypatch.setenv("GROQ_FALLBACK_MODELS", "m2")
        with pytest.raises(ValueError, match="LLM returned no text"):
            mcp_server._complete([], 0.1)
