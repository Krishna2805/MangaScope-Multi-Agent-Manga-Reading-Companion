"""Unit tests for memory.py: title normalization, atomic I/O, corrupt recovery, locking, and merge semantics."""

import json
import os
from datetime import date
import pytest

import memory


class TestCleanTitle:
    def test_normalization_preserves_scripts_and_folds_fullwidth(self):
        assert memory._clean_title("[Oshi no Ko]") == "oshinoko"
        assert memory._clean_title("Oshi-no-Ko!") == "oshinoko"
        assert memory._clean_title("Ｆｕｌｌｗｉｄｔｈ １２") == "fullwidth12"
        assert memory._clean_title("進撃の巨人") != memory._clean_title("鬼滅の刃")
        assert memory._clean_title("進撃の巨人") == "進撃の巨人"
        assert memory._clean_title(None) == ""


class TestReadWriteJson:
    def test_missing_file_returns_none(self, tmp_path):
        assert memory.read_json(str(tmp_path / "missing.json")) is None

    def test_invalid_json_and_bad_utf8_quarantined_not_overwritten(self, tmp_path):
        bad_json = tmp_path / "bad.json"
        bad_json.write_text('{"a": ', encoding="utf-8")
        assert memory.read_json(str(bad_json)) is None
        assert not bad_json.exists()
        assert any(p.name.startswith("bad.json.corrupt-") for p in tmp_path.iterdir())

        bad_utf8 = tmp_path / "utf8.json"
        bad_utf8.write_bytes(b"\xff\xfe")
        assert memory.read_json(str(bad_utf8)) is None
        assert not bad_utf8.exists()
        assert any(p.name.startswith("utf8.json.corrupt-") for p in tmp_path.iterdir())

    def test_deep_nesting_quarantined(self, tmp_path):
        deep = tmp_path / "deep.json"
        deep.write_text("[" * 5000 + "]" * 5000, encoding="utf-8")
        assert memory.read_json(str(deep)) is None
        assert any(p.name.startswith("deep.json.corrupt-") for p in tmp_path.iterdir())

    def test_os_error_propagates_without_quarantine(self, tmp_path):
        target = tmp_path / "locked.json"
        target.write_text('{"ok": 1}', encoding="utf-8")
        with pytest.MonkeyPatch.context() as mp:
            def _raise(*a, **kw):
                raise PermissionError("file locked")
            mp.setattr("builtins.open", _raise)
            with pytest.raises(OSError):
                memory.read_json(str(target))
        assert target.exists()

    def test_write_json_unicode_and_cleanup_on_failure(self, tmp_path):
        sub = tmp_path / "io"
        sub.mkdir()
        target = sub / "out.json"
        assert memory.write_json(str(target), {"title": "進撃の巨人"}) is True
        assert json.loads(target.read_text(encoding="utf-8")) == {"title": "進撃の巨人"}

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(memory.os, "replace", lambda *a: (_ for _ in ()).throw(PermissionError("locked")))
            assert memory.write_json(str(target), {"title": "changed"}) is False
        # Original file untouched and no leftover .tmp files
        assert json.loads(target.read_text(encoding="utf-8")) == {"title": "進撃の巨人"}
        assert [p.name for p in sub.iterdir()] == ["out.json"]

    def test_write_json_missing_dir_returns_false(self, tmp_path):
        assert memory.write_json(str(tmp_path / "no_such_dir" / "out.json"), {"a": 1}) is False


class TestMemoryPersistence:
    def test_save_merges_users_and_series_and_matches_case_insensitively(self):
        memory.save_memory("Alice", "Frieren", 10, recommendation_given="Northern Plateau")
        memory.save_memory("Bob", "One Piece", 500, recommendation_given="Dressrosa")
        # Updating Alice with different casing & branding updates series name and chapters, keeps Bob
        memory.save_memory("alice", "FRIEREN!", 25, recommendation_given=None)
        # Adding a second series for Alice keeps Frieren
        memory.save_memory("ALICE", "Dandadan", 3, recommendation_given="Turbo Granny")

        assert memory.get_previous_chapters("Alice", "frieren") == 25
        assert memory.get_previous_chapters("alice", "Dandadan") == 3
        assert memory.get_previous_chapters("bob", "One Piece") == 500

        alice_mem = memory.load_memory("alice")
        assert alice_mem is not None
        assert alice_mem.last_run == date.today().strftime("%Y-%m-%d")
        frieren_entry = next(s for s in alice_mem.series_history if "frieren" in s.series.lower())
        assert frieren_entry.series == "FRIEREN!"
        # Passing recommendation_given=None preserves the earlier recommendation
        assert frieren_entry.recommendation_given == "Northern Plateau"

    def test_legacy_dict_root_and_invalid_entries_handled(self):
        with open(memory.MEMORY_FILE, "w", encoding="utf-8") as f:
            json.dump({"username": "LegacyUser", "series_history": [{"series": "Bleach", "chapters_read_at_last_run": 42}]}, f)
        assert memory.get_previous_chapters("legacyuser", "Bleach") == 42

        # Schema-invalid user record yields None instead of crashing
        with open(memory.MEMORY_FILE, "w", encoding="utf-8") as f:
            json.dump([{"username": "BadUser", "series_history": "not-a-list"}], f)
        assert memory.load_memory("BadUser") is None
        # Saving repairs non-list series_history for that user
        memory.save_memory("BadUser", "Bleach", 12)
        assert memory.get_previous_chapters("BadUser", "Bleach") == 12

    def test_save_skipped_when_read_raises_oserror(self):
        memory.save_memory("Alice", "Frieren", 77)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(memory, "_read_all", lambda: (_ for _ in ()).throw(PermissionError("locked")))
            memory.save_memory("Alice", "Frieren", 99)
        assert memory.get_previous_chapters("Alice", "Frieren") == 77
