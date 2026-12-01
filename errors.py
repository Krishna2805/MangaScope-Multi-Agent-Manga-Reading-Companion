"""
MangaScope — Global Orchestration-Level Error Normalizer.

Translates diverse exceptions (network, API, parsing, etc.) from various agents
into standard, user-friendly error messages and clean fallback states.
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


def _normalize_error(error: Exception, agent_name: str) -> dict:
    """
    Normalize an exception into a standard dictionary format for agent fallbacks.

    Args:
        error: The caught exception.
        agent_name: Name of the agent that encountered the error.

    Returns:
        dict: Containing standard keys:
            - "agent_status": "fallback"
            - "message": A clean, user-friendly error message
            - "raw_error_type": Type name of the original exception
    """
    error_type = type(error).__name__
    # Logged without the traceback (exception text can carry request details); secrets redacted
    logger.error(_SECRET.sub(lambda m: m.group(1) + "***", f"Error in {agent_name}: {error_type} - {error}"))

    # 1. HTTP/Network Errors
    if isinstance(error, requests.exceptions.Timeout):
        return {
            "agent_status": "fallback",
            "message": f"Connection timed out while fetching data for {agent_name}. Please try again later.",
            "raw_error_type": error_type,
        }
    elif isinstance(error, requests.exceptions.ConnectionError):
        return {
            "agent_status": "fallback",
            "message": f"Could not connect to the server for {agent_name}. Check your internet connection.",
            "raw_error_type": error_type,
        }
    elif isinstance(error, requests.exceptions.HTTPError):
        status_code = error.response.status_code if error.response is not None else "unknown"
        if status_code == 404:
            return {
                "agent_status": "fallback",
                "message": f"Requested resource for {agent_name} was not found (404).",
                "raw_error_type": error_type,
            }
        elif status_code == 429:
            return {
                "agent_status": "fallback",
                "message": f"Rate limit exceeded (429) for {agent_name}. Please wait a moment before retrying.",
                "raw_error_type": error_type,
            }
        return {
            "agent_status": "fallback",
            "message": f"External service error (HTTP {status_code}) encountered by {agent_name}.",
            "raw_error_type": error_type,
        }

    # 2. Configuration and Groq API errors
    groq_messages = [
        (ConfigError, str(error)),
        (groq.AuthenticationError, "Groq rejected the API key. Check GROQ_API_KEY in your .env file."),
        (groq.RateLimitError, "Groq rate or daily token limit reached (429). Wait a minute or check your Groq usage."),
        (groq.APITimeoutError, f"The Groq API timed out for {agent_name}. Please try again."),
        (groq.APIConnectionError, f"Could not reach the Groq API for {agent_name}. Check your internet connection."),
        (groq.BadRequestError, f"Groq rejected the request for {agent_name}: {str(error)[:160]}"),
        (groq.APIError, f"Groq API error in {agent_name}: {str(error)[:160]}"),
    ]
    for exc_type, message in groq_messages:
        if isinstance(error, exc_type):
            return {"agent_status": "fallback", "message": message, "raw_error_type": error_type}

    # 3. JSON Parsing / Schema Validation Errors
    if isinstance(error, (ValueError, KeyError, TypeError)):
        return {
            "agent_status": "fallback",
            "message": f"Failed to parse or validate data structure in {agent_name}: {str(error)[:160]}",
            "raw_error_type": error_type,
        }

    # 4. Fallback for all other exceptions
    return {
        "agent_status": "fallback",
        "message": f"An unexpected error occurred in {agent_name}.",
        "raw_error_type": error_type,
    }


_SECRET = re.compile(r"(gsk_|sk-|Bearer\s+)[A-Za-z0-9_\-]{6,}")


def normalize_error(error: Exception, agent_name: str) -> dict:
    """Normalize an exception into a user-facing fallback dict; anything shaped like an API key is redacted."""
    out = _normalize_error(error, agent_name)
    out["message"] = _SECRET.sub(lambda m: m.group(1) + "***", str(out.get("message", "")))
    return out
