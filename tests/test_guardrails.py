"""Unit tests for guardrails.validate_and_sanitize."""

import pytest

from guardrails import BLOCKED_SERIES_KEYWORDS, MAX_FIELD_LENGTH, MIN_FIELD_LENGTH, validate_and_sanitize


class TestValidateAndSanitize:
    @pytest.mark.parametrize(
        "raw_user,raw_series,expected_user,expected_series",
        [
            ("ab", "xy", "ab", "xy"),  # exact MIN_FIELD_LENGTH = 2 on both
            ("A" * MAX_FIELD_LENGTH, "B" * MAX_FIELD_LENGTH, "A" * MAX_FIELD_LENGTH, "B" * MAX_FIELD_LENGTH),
            ("  User_09-az  ", "  [Oshi no Ko]: First Act  ", "User_09-az", "[Oshi no Ko]: First Act"),
            ("u\u200bs\u202eer_1\ufeff", "Frie\u200bren\x00\u202e", "user_1", "Frieren"),
            ("alice", "進撃の巨人", "alice", "進撃の巨人"),
        ],
    )
    def test_valid_inputs_and_sanitization(self, raw_user, raw_series, expected_user, expected_series):
        ok, err, out_user, out_series = validate_and_sanitize(raw_user, raw_series)
        assert ok is True
        assert err == ""
        assert out_user == expected_user
        assert out_series == expected_series

    @pytest.mark.parametrize(
        "raw_user,raw_series,expected_substr",
        [
            ("", "Frieren", "Username is required"),
            ("   \t\n ", "Frieren", "Username is required"),
            ("\u200b\u202e", "Frieren", "Username is required"),
            ("alice", "", "Series name is required"),
            ("alice", "  \u200b\x00 ", "Series name is required"),
        ],
    )
    def test_empty_and_invisible_only_rejected(self, raw_user, raw_series, expected_substr):
        ok, err, _, _ = validate_and_sanitize(raw_user, raw_series)
        assert ok is False
        assert expected_substr in err

    @pytest.mark.parametrize(
        "raw_user,raw_series,expected_substr",
        [
            ("a", "Frieren", f"between {MIN_FIELD_LENGTH} and {MAX_FIELD_LENGTH}"),
            ("a\u200b", "Frieren", f"between {MIN_FIELD_LENGTH} and {MAX_FIELD_LENGTH}"),  # invisible char must not pad length
            ("a" * (MAX_FIELD_LENGTH + 1), "Frieren", f"between {MIN_FIELD_LENGTH} and {MAX_FIELD_LENGTH}"),
            ("alice", "x", f"between {MIN_FIELD_LENGTH} and {MAX_FIELD_LENGTH}"),
            ("alice", "x\u200b", f"between {MIN_FIELD_LENGTH} and {MAX_FIELD_LENGTH}"),
            ("alice", "x" * (MAX_FIELD_LENGTH + 1), f"between {MIN_FIELD_LENGTH} and {MAX_FIELD_LENGTH}"),
        ],
    )
    def test_length_boundaries_rejected(self, raw_user, raw_series, expected_substr):
        ok, err, _, _ = validate_and_sanitize(raw_user, raw_series)
        assert ok is False
        assert expected_substr in err

    def test_invisible_chars_dropped_before_max_length_check(self):
        # 50 real chars + 3 invisible chars must pass after clean_text strips the invisible ones
        ok, err, user, series = validate_and_sanitize("u" * 50 + "\u200b\u202e\ufeff", "s" * 50 + "\u200b\x00\u202e")
        assert ok is True
        assert err == ""
        assert user == "u" * 50
        assert series == "s" * 50

    @pytest.mark.parametrize(
        "bad_user",
        ["al ice", "alice.bob", "alice@x", "al\tice", "al\nice", "üser", "alice!", "進撃"],
    )
    def test_invalid_username_characters_rejected(self, bad_user):
        ok, err, out_user, _ = validate_and_sanitize(bad_user, "Frieren")
        assert ok is False
        assert "letters, numbers, underscores, and hyphens" in err
        assert out_user == bad_user.strip()

    @pytest.mark.parametrize(
        "series_input",
        ["hentai", "HENTAI", "My Explicit Story", "Adult Comedy", "hen\u200btai", "aDuLt"],
    )
    def test_blocked_keywords_case_insensitive_and_after_cleaning(self, series_input):
        ok, err, _, _ = validate_and_sanitize("alice", series_input)
        assert ok is False
        assert err == "This series cannot be processed."
        assert BLOCKED_SERIES_KEYWORDS == ["hentai", "explicit", "adult"]
