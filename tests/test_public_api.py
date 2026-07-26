"""End-to-end tests of the module-level API, decorators, and CLI."""

from __future__ import annotations

import asyncio
import json

import pytest

import ai_cache
from ai_cache.cli import main
from ai_cache.errors import NotEnabledError


@pytest.fixture
def enabled(tmp_path):
    engine = ai_cache.enable(cache_dir=str(tmp_path / "c"), backend="sqlite")
    yield engine
    ai_cache.disable()


class TestLifecycle:
    def test_enable_and_disable(self, tmp_path) -> None:
        assert ai_cache.is_enabled() is False
        ai_cache.enable(cache_dir=str(tmp_path))
        assert ai_cache.is_enabled() is True
        ai_cache.disable()
        assert ai_cache.is_enabled() is False

    def test_disable_is_idempotent(self) -> None:
        ai_cache.disable()
        ai_cache.disable()

    def test_enabling_twice_reconfigures_rather_than_stacking(self, tmp_path) -> None:
        first = ai_cache.enable(cache_dir=str(tmp_path), ttl="1h")
        second = ai_cache.enable(cache_dir=str(tmp_path), ttl="2h")
        assert second.config.ttl == 7200
        assert first is not second
        ai_cache.disable()

    def test_management_calls_require_an_enabled_cache(self) -> None:
        for call in (ai_cache.get_stats, ai_cache.clear, ai_cache.maintain):
            with pytest.raises(NotEnabledError):
                call()

    def test_not_enabled_error_is_still_a_runtime_error(self) -> None:
        """Existing `except RuntimeError` handlers must keep working."""
        assert issubclass(NotEnabledError, RuntimeError)

    def test_scopes_are_no_ops_when_disabled(self) -> None:
        with ai_cache.bypass():
            pass
        with ai_cache.scope(namespace="x"):
            pass

    def test_configure_changes_settings_in_place(self, enabled) -> None:
        ai_cache.configure(ttl="30m")
        assert ai_cache.get_engine().config.ttl == 1800

    def test_ttl_accepts_human_durations(self, tmp_path) -> None:
        engine = ai_cache.enable(cache_dir=str(tmp_path), ttl="24h")
        assert engine.config.ttl == 86400
        ai_cache.disable()


class TestDecorator:
    def test_repeat_calls_run_the_body_once(self, enabled) -> None:
        calls = []

        @ai_cache.cached()
        def compute(x: int) -> int:
            calls.append(x)
            return x * 2

        assert compute(5) == 10
        assert compute(5) == 10
        assert calls == [5]

    def test_keyword_and_positional_calls_share_a_key(self, enabled) -> None:
        calls = []

        @ai_cache.cached()
        def greet(name: str, greeting: str = "hello") -> str:
            calls.append(name)
            return f"{greeting} {name}"

        greet("ada")
        greet(name="ada")
        greet("ada", "hello")
        assert len(calls) == 1

    def test_different_arguments_are_not_confused(self, enabled) -> None:
        @ai_cache.cached()
        def double(x: int) -> int:
            return x * 2

        assert double(2) == 4
        assert double(3) == 6

    def test_ignored_parameters_do_not_fragment_the_cache(self, enabled) -> None:
        calls = []

        @ai_cache.cached(ignore=["client"])
        def ask(prompt: str, client=None) -> str:
            calls.append(prompt)
            return "answer"

        ask("q", client=object())
        ask("q", client=object())
        assert len(calls) == 1

    def test_custom_key_functions_are_used(self, enabled) -> None:
        calls = []

        @ai_cache.cached(key=lambda *a, **k: "constant")
        def anything(x) -> str:
            calls.append(x)
            return "same"

        anything(1)
        anything(2)
        assert len(calls) == 1

    def test_async_functions_are_cached(self, enabled) -> None:
        calls = []

        @ai_cache.cached()
        async def fetch(x: int) -> int:
            calls.append(x)
            return x + 1

        async def run():
            return await fetch(1), await fetch(1)

        assert asyncio.run(run()) == (2, 2)
        assert calls == [1]

    def test_pass_through_when_caching_is_disabled(self) -> None:
        calls = []

        @ai_cache.cached()
        def compute(x: int) -> int:
            calls.append(x)
            return x

        compute(1)
        compute(1)
        assert len(calls) == 2

    def test_cache_clear_drops_only_this_function(self, enabled) -> None:
        calls = []

        @ai_cache.cached()
        def compute(x: int) -> int:
            calls.append(x)
            return x

        compute(1)
        compute.cache_clear()
        compute(1)
        assert len(calls) == 2

    def test_metadata_is_preserved(self, enabled) -> None:
        @ai_cache.cached()
        def documented(x: int) -> int:
            """Docstring."""
            return x

        assert documented.__name__ == "documented"
        assert documented.__doc__ == "Docstring."


class TestManagement:
    def _seed(self, engine, n: int = 3, model: str = "gpt-4o") -> None:
        for i in range(n):
            engine.store("openai", model, {"messages": [{"content": str(i)}]}, {"reply": i})

    def test_clear_removes_everything(self, enabled) -> None:
        self._seed(enabled)
        assert ai_cache.clear() == 3
        assert enabled.backend.count() == 0

    def test_invalidate_by_model(self, enabled) -> None:
        self._seed(enabled, 2, "gpt-4o")
        self._seed(enabled, 1, "gpt-4o-mini")
        assert ai_cache.invalidate(model="gpt-4o") == 2

    def test_invalidate_by_age_accepts_durations(self, enabled) -> None:
        self._seed(enabled)
        assert ai_cache.invalidate(older_than="7d") == 0

    def test_entries_lists_what_is_stored(self, enabled) -> None:
        self._seed(enabled)
        assert len(ai_cache.entries()) == 3

    def test_stats_report_savings(self, enabled) -> None:
        request = {"messages": [{"content": "x"}]}
        enabled.store(
            "openai",
            "gpt-4o",
            request,
            {"usage": {"prompt_tokens": 1000, "completion_tokens": 1000}},
        )
        enabled.lookup("openai", "gpt-4o", request)
        stats = ai_cache.get_stats()
        assert stats["hits"] == 1
        assert stats["cost_saved_usd"] > 0

    def test_prometheus_export(self, enabled) -> None:
        assert "ai_cache_hits_total" in ai_cache.get_stats(prometheus=True)

    def test_event_listeners_fire(self, enabled) -> None:
        seen = []
        ai_cache.on_event(seen.append)
        enabled.lookup("openai", "gpt-4o", {"messages": []})
        assert len(seen) == 1


class TestCLI:
    @pytest.fixture
    def populated(self, tmp_path):
        directory = str(tmp_path / "cli")
        engine = ai_cache.enable(cache_dir=directory)
        for i in range(3):
            request = {"messages": [{"role": "user", "content": f"q{i}"}]}
            engine.store(
                "openai",
                "gpt-4o",
                request,
                {"reply": i, "usage": {"prompt_tokens": 100, "completion_tokens": 50}},
            )
            engine.lookup("openai", "gpt-4o", request)
        ai_cache.disable()
        return directory

    def test_no_arguments_prints_help(self, capsys) -> None:
        assert main([]) == 0
        assert "usage:" in capsys.readouterr().out

    @pytest.mark.parametrize("command", ["stats", "ls", "config"])
    def test_read_commands_succeed(self, populated, command, capsys) -> None:
        assert main([command, "--cache-dir", populated, "--no-color"]) == 0
        assert capsys.readouterr().out.strip()

    def test_stats_json_is_parseable(self, populated, capsys) -> None:
        main(["stats", "--cache-dir", populated, "--json"])
        assert "hits" in json.loads(capsys.readouterr().out)

    def test_ls_shows_stored_entries(self, populated, capsys) -> None:
        main(["ls", "--cache-dir", populated, "--json"])
        assert len(json.loads(capsys.readouterr().out)) == 3

    def test_global_flags_work_after_the_subcommand(self, populated, capsys) -> None:
        """`ai-cache stats --json` is what users actually type."""
        assert main(["stats", "--json", "--cache-dir", populated]) == 0
        json.loads(capsys.readouterr().out)

    def test_show_accepts_a_key_prefix(self, populated, capsys) -> None:
        main(["ls", "--cache-dir", populated, "--json"])
        key = json.loads(capsys.readouterr().out)[0]["key"]
        assert main(["show", key[:10], "--cache-dir", populated, "--no-color"]) == 0

    def test_show_reports_a_missing_key(self, populated, capsys) -> None:
        assert main(["show", "deadbeef", "--cache-dir", populated, "--no-color"]) == 1

    def test_explain_prints_the_key_and_dropped_params(self, populated, tmp_path, capsys) -> None:
        request = tmp_path / "req.json"
        request.write_text(
            json.dumps(
                {
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "q1"}],
                    "timeout": 30,
                }
            )
        )
        assert main(["explain", str(request), "--cache-dir", populated, "--json"]) == 0
        result = json.loads(capsys.readouterr().out)
        assert "timeout" in result["dropped"]
        assert "messages" in result["normalized"]

    def test_explain_rejects_malformed_json(self, populated, tmp_path, capsys) -> None:
        bad = tmp_path / "bad.json"
        bad.write_text("{not json")
        assert main(["explain", str(bad), "--cache-dir", populated, "--no-color"]) == 2

    def test_clear_requires_confirmation_or_yes(self, populated, capsys) -> None:
        assert main(["clear", "--cache-dir", populated, "--yes", "--no-color"]) == 0
        capsys.readouterr()  # discard the clear command's own output
        main(["ls", "--cache-dir", populated, "--json"])
        assert json.loads(capsys.readouterr().out) == []

    def test_invalidate_refuses_to_wipe_everything(self, populated, capsys) -> None:
        """Deleting the whole cache must be an explicit `clear`, not a no-filter
        invalidate that a scripting mistake could trigger."""
        assert main(["invalidate", "--cache-dir", populated, "--no-color"]) == 2

    def test_invalidate_by_model(self, populated, capsys) -> None:
        assert (
            main(["invalidate", "--model", "gpt-4o", "--cache-dir", populated, "--no-color"]) == 0
        )
        assert "3" in capsys.readouterr().out

    def test_prune_enforces_limits(self, populated, capsys) -> None:
        assert main(["prune", "--max-entries", "1", "--cache-dir", populated, "--no-color"]) == 0

    def test_export_then_import_roundtrips(self, populated, tmp_path, capsys) -> None:
        dump = tmp_path / "dump.jsonl"
        assert main(["export", "-o", str(dump), "--cache-dir", populated]) == 0
        assert len(dump.read_text().strip().splitlines()) == 3

        fresh = str(tmp_path / "fresh")
        assert main(["import", str(dump), "--cache-dir", fresh, "--no-color"]) == 0
        capsys.readouterr()  # discard the export/import progress lines
        main(["ls", "--cache-dir", fresh, "--json"])
        assert len(json.loads(capsys.readouterr().out)) == 3
