"""Unit tests for errors.normalize_error and secret redaction."""

import logging
import groq
import httpx
import pytest
import requests

import errors
from mcp_tools.mcp_server import ConfigError


def _req():
    return httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def _resp(status: int):
    return httpx.Response(status, request=_req())


class TestRedact:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("key gsk_abcdef is bad", "key gsk_*** is bad"),
            ("key sk-123456 is bad", "key sk-*** is bad"),
            ("auth Bearer tok_123456 here", "auth Bearer *** here"),
            ("short gsk_12345 stays", "short gsk_12345 stays"),  # 5 chars < 6 threshold
            ("exact gsk_123456 masked", "exact gsk_*** masked"),  # 6 chars masked
        ],
    )
    def test_secret_boundary_redaction(self, raw, expected):
        assert errors._redact(raw) == expected


class TestNormalizeError:
    def test_requests_subclass_ordering(self):
        # Timeout / ConnectionError / HTTPError all map distinctly
        t_msg = errors.normalize_error(requests.exceptions.ConnectTimeout("timed out"), "Progress Agent")
        c_msg = errors.normalize_error(requests.exceptions.ConnectionError("refused"), "Progress Agent")
        h_msg = errors.normalize_error(requests.exceptions.HTTPError("502 Bad Gateway"), "Progress Agent")
        assert "timed out" in t_msg and "Progress Agent" in t_msg
        assert "Could not connect" in c_msg and "Progress Agent" in c_msg
        assert "External service error" in h_msg and "502 Bad Gateway" in h_msg

    def test_groq_error_hierarchy_and_timeout_before_connection(self):
        # APITimeoutError is a subclass of APIConnectionError; it must hit the timeout message first
        timeout_err = groq.APITimeoutError(request=_req())
        conn_err = groq.APIConnectionError(request=_req())
        auth_err = groq.AuthenticationError("invalid", response=_resp(401), body=None)
        rate_err = groq.RateLimitError("429", response=_resp(429), body=None)
        bad_req = groq.BadRequestError("bad param", response=_resp(400), body=None)
        generic_api = groq.APIError("server glitch", request=_req(), body=None)

        assert "timed out" in errors.normalize_error(timeout_err, "Tracker")
        assert "Could not reach the Groq API" in errors.normalize_error(conn_err, "Tracker")
        assert "API key" in errors.normalize_error(auth_err, "Tracker")
        assert "429" in errors.normalize_error(rate_err, "Tracker")
        assert "rejected the request" in errors.normalize_error(bad_req, "Tracker")
        assert "Groq API error in Tracker: server glitch" == errors.normalize_error(generic_api, "Tracker")

    def test_config_parse_and_unexpected_errors(self):
        assert errors.normalize_error(ConfigError("Missing GROQ_API_KEY"), "Rec") == "Missing GROQ_API_KEY"
        for exc in (ValueError("bad json"), KeyError("missing_k"), TypeError("wrong type")):
            msg = errors.normalize_error(exc, "Comm")
            assert msg.startswith("Failed to parse or validate data structure in Comm:")
        assert errors.normalize_error(RuntimeError("internal stack"), "Comm") == "An unexpected error occurred in Comm."

    def test_detail_truncation_and_redaction_in_output_and_logs(self, caplog):
        secret = "sk-TOPSECRET999"
        long_err = ValueError(f"{secret} " + "x" * 200)
        with caplog.at_level(logging.ERROR, logger="MangaScope"):
            msg = errors.normalize_error(long_err, "AgentX")
        assert "TOPSECRET999" not in msg
        assert "sk-***" in msg
        # detail is capped at 160 chars before formatting
        prefix = "Failed to parse or validate data structure in AgentX: "
        assert len(msg) <= len(prefix) + 160
        assert "TOPSECRET999" not in caplog.text
        assert "sk-***" in caplog.text
