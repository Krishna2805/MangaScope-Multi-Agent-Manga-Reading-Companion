"""
MangaScope — Global Orchestration-Level Error Normalizer.

Translates diverse exceptions (network, API, parsing, etc.) from various agents
into standard, user-friendly error messages.
"""

from __future__ import annotations

import logging
import re
import groq
import requests
from mcp_tools.mcp_server import ConfigError

# Configure basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("MangaScope")

_SECRET = re.compile(r"(gsk_|sk-|Bearer\s+)[A-Za-z0-9_\-]{6,}")


def _redact(text: str) -> str:
    return _SECRET.sub(lambda m: m.group(1) + "***", text)


def normalize_error(error: Exception, agent_name: str) -> str:
    """User-facing message for an exception raised in `agent_name`; anything shaped like an API key is redacted."""
    detail = str(error)[:160]
    # Logged without the traceback (exception text can carry request details); secrets redacted
    logger.error(_redact(f"Error in {agent_name}: {type(error).__name__} - {error}"))

    messages = [  # first match wins: subclasses before their base class
        (requests.exceptions.Timeout, f"Connection timed out while fetching data for {agent_name}. Please try again later."),
        (requests.exceptions.ConnectionError, f"Could not connect to the server for {agent_name}. Check your internet connection."),
        (requests.exceptions.HTTPError, f"External service error encountered by {agent_name}: {detail}"),
        (ConfigError, str(error)),
        (groq.AuthenticationError, "Groq rejected the API key. Check GROQ_API_KEY in your .env file."),
        (groq.RateLimitError, "Groq rate or daily token limit reached (429). Wait a minute or check your Groq usage."),
        (groq.APITimeoutError, f"The Groq API timed out for {agent_name}. Please try again."),
        (groq.APIConnectionError, f"Could not reach the Groq API for {agent_name}. Check your internet connection."),
        (groq.BadRequestError, f"Groq rejected the request for {agent_name}: {detail}"),
        (groq.APIError, f"Groq API error in {agent_name}: {detail}"),
        ((ValueError, KeyError, TypeError), f"Failed to parse or validate data structure in {agent_name}: {detail}"),
    ]
    message = next((text for kind, text in messages if isinstance(error, kind)), f"An unexpected error occurred in {agent_name}.")
    return _redact(message)
