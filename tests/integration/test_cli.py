"""The CLI.

The CLI talks to the database directly rather than to a running server, because
`keys create` has to work before you have a key and `db upgrade` has to work when
the server won't start. These tests drive it the same way, against a temp database.
"""

import json
import os
from datetime import datetime
from unittest import mock

import pytest
from click import unstyle
from typer.testing import CliRunner
from uvicorn.importer import import_from_string

# Typer/Rich caches the terminal width when the CLI module is imported, and CI
# runners can expose a width that splits option names in usage errors.
os.environ["COLUMNS"] = "200"

from localgate.cli import app  # noqa: E402

runner = CliRunner()


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Point the CLI at a scratch database, and away from the developer's real one.

    Both matter: LOCALGATE_DATABASE_URL for .env, and the cwd for the
    localgate.config.json that an admin-established database would live in.
    """
    monkeypatch.setenv("LOCALGATE_DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path}/cli.db")
    monkeypatch.setenv("LOCALGATE_BACKEND_TYPE", "fake")
    monkeypatch.setenv("LOCALGATE_ADMIN_KEY", "cli-admin-key")
    monkeypatch.chdir(tmp_path)


def test_version(env):
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip()


def test_version_flag(env):
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.stdout.strip()


def test_version_flag_matches_the_version_subcommand(env):
    flag_result = runner.invoke(app, ["--version"])
    subcommand_result = runner.invoke(app, ["version"])
    assert flag_result.stdout == subcommand_result.stdout


def test_backends_lists_the_installed_adapters(env):
    result = runner.invoke(app, ["backends"])
    assert result.exit_code == 0
    assert "ollama" in result.stdout
    assert "vllm" in result.stdout


@pytest.mark.parametrize(
    "args",
    [
        ["health"],
        ["serve", "--local"],
        ["serve", "--local", "--reload"],
        ["serve", "--local", "--workers", "2"],
        ["code", "hello", "--local"],
        ["bench", "agent"],
    ],
)
def test_bad_backend_type_is_a_configuration_error(env, monkeypatch, args):
    monkeypatch.setenv("LOCALGATE_BACKEND_TYPE", "olama")
    start_server = mock.Mock()
    monkeypatch.setattr("uvicorn.run", start_server)
    result = runner.invoke(app, args)
    assert result.exit_code == 2, (result.output, result.exception)
    assert "Configuration error" in result.stderr
    assert "'olama'" in result.stderr
    assert "ollama" in result.stderr
    assert "Traceback" not in result.output
    start_server.assert_not_called()


@pytest.mark.parametrize("args", [["health"], ["serve", "--local", "--reload"]])
def test_bad_pool_backend_type_is_a_configuration_error(env, monkeypatch, args):
    monkeypatch.setenv(
        "LOCALGATE_BACKENDS",
        json.dumps([{"name": "typo", "type": "olama", "url": "http://localhost:11434"}]),
    )
    start_server = mock.Mock()
    monkeypatch.setattr("uvicorn.run", start_server)
    result = runner.invoke(app, args)
    assert result.exit_code == 2, (result.output, result.exception)
    assert "Configuration error" in result.stderr
    assert "'olama'" in result.stderr
    assert "ollama" in result.stderr
    assert "Traceback" not in result.output
    start_server.assert_not_called()


def test_bad_backend_type_in_an_interactive_session(env, monkeypatch):
    monkeypatch.setenv("LOCALGATE_BACKEND_TYPE", "olama")
    monkeypatch.setattr("localgate.cli._interactive", lambda: True)
    result = runner.invoke(app, ["code"])
    assert result.exit_code == 2, (result.output, result.exception)
    assert "Unknown backend_type 'olama'" in result.stderr


def test_bad_backend_type_does_not_block_diagnostics(env, monkeypatch):
    monkeypatch.setenv("LOCALGATE_BACKEND_TYPE", "olama")
    backends = runner.invoke(app, ["backends"])
    assert backends.exit_code == 0
    assert "ollama" in backends.stdout
    doctor = runner.invoke(app, ["doctor"])
    assert "olama" in doctor.stdout
    assert "database" in doctor.stdout
    assert "Configuration error" not in doctor.output
    assert "Traceback" not in doctor.output


def test_bench_rejects_missing_json_directory_before_running(env, monkeypatch):
    run_bench = mock.AsyncMock(return_value=[])
    monkeypatch.setattr("localgate.agent.bench.run_bench", run_bench)

    result = runner.invoke(app, ["bench", "agent", "--json", "missing-folder/results.json"])

    run_bench.assert_not_awaited()
    assert result.exit_code == 2
    assert "missing-folder" in result.stderr


def test_bench_rejects_a_directory_as_the_json_file_before_running(env, monkeypatch, tmp_path):
    run_bench = mock.AsyncMock(return_value=[])
    monkeypatch.setattr("localgate.agent.bench.run_bench", run_bench)

    result = runner.invoke(app, ["bench", "agent", "--json", str(tmp_path)])

    run_bench.assert_not_awaited()
    assert result.exit_code == 2
    assert "Is a directory" in result.stderr


def test_a_new_admin_key_is_shown_even_if_the_backend_type_is_wrong(env, monkeypatch):
    monkeypatch.delenv("LOCALGATE_ADMIN_KEY", raising=False)
    monkeypatch.setenv("LOCALGATE_BACKEND_TYPE", "olama")
    monkeypatch.setattr("uvicorn.run", mock.Mock())

    result = runner.invoke(app, ["serve", "--local"])

    assert result.exit_code == 2
    assert "Unknown backend_type 'olama'" in result.stderr
    saved = runner.invoke(app, ["admin-key"]).stdout.split()[0]
    assert f"admin key   {saved}" in result.stdout


def test_voice_say_reports_missing_output_directory(env, monkeypatch):
    monkeypatch.setattr("localgate.voice.tts.PiperTTS.synthesize_sync", lambda *args: b"audio")

    result = runner.invoke(app, ["voice", "say", "hi", "--out", "missing-folder/hi.wav"])

    assert result.exit_code == 1
    assert "missing-folder" in result.stderr
    assert "Traceback" not in result.stderr


def test_db_upgrade_then_current(env):
    upgrade = runner.invoke(app, ["db", "upgrade"])
    assert upgrade.exit_code == 0
    assert "up to date" in upgrade.stdout

    current = runner.invoke(app, ["db", "current"])
    assert current.exit_code == 0
    assert "0010" in current.stdout


def test_db_current_on_an_unmigrated_database_says_what_to_do(env):
    result = runner.invoke(app, ["db", "current"])
    assert result.exit_code == 1
    assert "localgate db upgrade" in result.stdout


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("foo://bar/baz", "Could not connect"),
        ("mysql+aiomysql://user:pass@host/db", "Missing database driver"),
        ("postgresql://user:pass@host/db", "postgresql+asyncpg://"),
    ],
)
def test_db_set_url_reports_bad_or_missing_drivers_without_saving(env, monkeypatch, url, expected):
    saved = mock.Mock()
    monkeypatch.setattr("localgate.cli.save_database_url", saved)

    result = runner.invoke(app, ["db", "set-url", url])

    assert result.exit_code == 1
    assert expected in result.output
    assert "Traceback" not in result.output
    saved.assert_not_called()


def test_db_set_url_saves_verified_sqlite_url(env, tmp_path, monkeypatch):
    saved = mock.Mock()
    monkeypatch.setattr("localgate.cli.save_database_url", saved)
    url = f"sqlite+aiosqlite:///{tmp_path}/saved.db"

    result = runner.invoke(app, ["db", "set-url", url])

    assert result.exit_code == 0, result.output
    saved.assert_called_once_with(url)


def test_keys_create_prints_the_key_and_reports_reveal_availability(env):
    result = runner.invoke(app, ["keys", "create", "--name", "my-app", "--rate-limit", "30"])
    out = unstyle(result.stdout)
    assert result.exit_code == 0
    assert "lg_" in out
    assert "30/min" in out
    assert "an admin can show it again" in out
    assert "cannot be shown again" not in out


def test_keys_create_says_cannot_be_shown_again_when_reveal_disabled(env, monkeypatch):
    monkeypatch.setenv("LOCALGATE_API_KEY_REVEAL_ENABLED", "false")
    result = runner.invoke(app, ["keys", "create", "--name", "hidden-app", "--rate-limit", "30"])
    out = unstyle(result.stdout)
    assert result.exit_code == 0
    assert "lg_" in out
    assert "cannot be shown again" in out


def test_keys_create_works_on_a_fresh_database_without_db_upgrade_first(env):
    """Creating your first key is how you start — it must not fail because nobody has
    run `db upgrade` yet."""
    result = runner.invoke(app, ["keys", "create", "--name", "first"])
    assert result.exit_code == 0
    assert "lg_" in result.stdout


def test_keys_list_shows_the_created_key(env):
    runner.invoke(app, ["keys", "create", "--name", "listed-app"])

    result = runner.invoke(app, ["keys", "list"])
    assert result.exit_code == 0
    assert "listed-app" in result.stdout
    assert "active" in result.stdout


def test_keys_list_on_an_empty_database_explains_the_next_step(env):
    runner.invoke(app, ["db", "upgrade"])

    result = runner.invoke(app, ["keys", "list"])
    assert result.exit_code == 0
    assert "localgate keys create" in result.stdout


def test_keys_revoke(env):
    import json

    assert runner.invoke(app, ["keys", "create", "--name", "doomed"]).exit_code == 0
    key_id = json.loads(runner.invoke(app, ["keys", "list", "--json"]).stdout)[0]["id"]

    assert runner.invoke(app, ["keys", "revoke", key_id]).exit_code == 0

    after = json.loads(runner.invoke(app, ["keys", "list", "--json"]).stdout)
    assert after[0]["revoked"] is True


def test_revoking_a_key_twice_is_audited_once(env):
    import json

    assert runner.invoke(app, ["keys", "create", "--name", "doomed"]).exit_code == 0
    key_id = json.loads(runner.invoke(app, ["keys", "list", "--json"]).stdout)[0]["id"]

    assert runner.invoke(app, ["keys", "revoke", key_id]).exit_code == 0
    assert runner.invoke(app, ["keys", "revoke", key_id]).exit_code == 0

    events = json.loads(runner.invoke(app, ["audit", "--json"]).stdout)
    assert [(e["actor"], e["action"], e["target"]) for e in events] == [
        ("cli", "key.revoked", key_id),
        ("cli", "key.created", key_id),
    ]


def test_revoking_an_unknown_key_fails_loudly(env):
    runner.invoke(app, ["db", "upgrade"])

    result = runner.invoke(app, ["keys", "revoke", "no-such-key"])
    assert result.exit_code == 1


def test_keys_usage_unknown_id_fails_like_revoke(env):
    assert runner.invoke(app, ["db", "upgrade"]).exit_code == 0
    missing_id = "no-such-key"
    revoked = runner.invoke(app, ["keys", "revoke", missing_id])
    usage = runner.invoke(app, ["keys", "usage", missing_id])
    assert usage.exit_code == revoked.exit_code == 1
    assert usage.stdout == ""
    assert usage.stderr == revoked.stderr == "No API key with id 'no-such-key'.\n"


def test_keys_usage_existing_unused_key_returns_zero_counts(env):
    assert runner.invoke(app, ["keys", "create", "--name", "unused"]).exit_code == 0
    key_id = json.loads(runner.invoke(app, ["keys", "list", "--json"]).stdout)[0]["id"]
    result = runner.invoke(app, ["keys", "usage", key_id])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        "api_key_id": key_id,
        "request_count": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "avg_latency_ms": 0.0,
    }
    # Revoking a key preserves its usage history.
    assert runner.invoke(app, ["keys", "revoke", key_id]).exit_code == 0
    revoked = runner.invoke(app, ["keys", "usage", key_id])
    assert revoked.exit_code == 0, revoked.output
    assert json.loads(revoked.stdout) == json.loads(result.stdout)


def test_running_against_an_unmigrated_database_says_how_to_fix_it(env):
    """The most likely failure on a fresh install deserves a sentence, not a
    SQLAlchemy traceback."""
    result = runner.invoke(app, ["keys", "list"])
    assert result.exit_code == 1
    assert "localgate db upgrade" in result.output
    assert "Traceback" not in result.output


def test_health_reports_backend_and_database(env):
    runner.invoke(app, ["db", "upgrade"])

    result = runner.invoke(app, ["health"])
    assert result.exit_code == 0
    assert "backend" in result.stdout
    assert "database" in result.stdout


def test_health_exits_nonzero_when_the_backend_is_unreachable(env, monkeypatch):
    """The exit code is the point: `localgate health` belongs in a deploy script."""
    monkeypatch.setenv("LOCALGATE_BACKEND_TYPE", "ollama")
    monkeypatch.setenv("LOCALGATE_BACKEND_URL", "http://127.0.0.1:1")  # nothing listens here
    runner.invoke(app, ["db", "upgrade"])

    result = runner.invoke(app, ["health"])
    assert result.exit_code == 1
    assert "unreachable" in result.stdout


def test_health_checks_every_entry_in_localgate_backends(env, monkeypatch):
    backends = [
        {"name": "gpu-ok", "type": "fake", "url": "http://gpu-ok.local:11434"},
        {"name": "gpu-down", "type": "ollama", "url": "http://127.0.0.1:1"},
    ]
    monkeypatch.setenv("LOCALGATE_BACKENDS", json.dumps(backends))
    # Point the single-backend setting elsewhere to confirm LOCALGATE_BACKENDS wins.
    monkeypatch.setenv("LOCALGATE_BACKEND_URL", "http://ignored-single.local:11434")
    runner.invoke(app, ["db", "upgrade"])

    result = runner.invoke(app, ["health"])
    assert result.exit_code == 1
    lines = [line for line in result.stdout.splitlines() if "backend" in line]
    assert len(lines) == 2
    assert lines[0] == "✓ backend  gpu-ok (fake at http://gpu-ok.local:11434) (1 model)"
    assert "gpu-down" in lines[1]
    assert "http://127.0.0.1:1" in lines[1]
    assert "unreachable" in lines[1]
    assert "ignored-single.local" not in result.stdout


def test_health_succeeds_when_all_localgate_backends_are_reachable(env, monkeypatch):
    backends = [
        {"name": "gpu-a", "type": "fake", "url": "http://gpu-a.local:11434"},
        {"name": "gpu-b", "type": "fake", "url": "http://gpu-b.local:11434"},
    ]
    monkeypatch.setenv("LOCALGATE_BACKENDS", json.dumps(backends))
    runner.invoke(app, ["db", "upgrade"])

    result = runner.invoke(app, ["health"])
    assert result.exit_code == 0, result.output
    lines = [line for line in result.stdout.splitlines() if "backend" in line]
    assert len(lines) == 2
    assert lines[0] == "✓ backend  gpu-a (fake at http://gpu-a.local:11434) (1 model)"
    assert lines[1] == "✓ backend  gpu-b (fake at http://gpu-b.local:11434) (1 model)"


def test_a_bad_config_is_a_readable_message_not_a_traceback(env, monkeypatch):
    monkeypatch.setenv("LOCALGATE_ENVIRONMENT", "production")
    monkeypatch.setenv("LOCALGATE_ADMIN_KEY", "change-me-in-production")

    result = runner.invoke(app, ["keys", "list"])
    assert result.exit_code == 2
    assert "Configuration error" in result.output
    assert "Traceback" not in result.output


# ---------------------------------------------------------------- admin key


@pytest.fixture
def fresh(tmp_path, monkeypatch):
    """A pip install's first run: no LOCALGATE_ADMIN_KEY anywhere."""
    monkeypatch.setenv("LOCALGATE_DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path}/cli.db")
    monkeypatch.setenv("LOCALGATE_BACKEND_TYPE", "fake")
    monkeypatch.chdir(tmp_path)


def test_first_serve_generates_and_saves_a_private_admin_key(fresh, monkeypatch):
    from localgate import paths
    from localgate.config import INSECURE_ADMIN_KEY

    started: list[str] = []
    monkeypatch.setattr(
        "uvicorn.run", lambda app, **kwargs: started.append(app.state.settings.admin_key)
    )
    result = runner.invoke(app, ["serve"])
    assert result.exit_code == 0, result.output
    assert "generated an admin key" in result.stdout
    saved = paths.user_env_file().read_text()
    (key,) = [
        line.split("=", 1)[1]
        for line in saved.splitlines()
        if line.startswith("LOCALGATE_ADMIN_KEY=")
    ]
    assert key in result.stdout
    assert started == [key] and key != INSECURE_ADMIN_KEY

    # Second run: the saved key is reused, not replaced or printed again.
    result = runner.invoke(app, ["serve"])
    assert "generated an admin key" not in result.stdout
    assert started == [key, key]


def test_serve_leaves_an_explicitly_configured_key_alone(fresh, monkeypatch):
    from localgate import paths

    monkeypatch.setenv("LOCALGATE_ADMIN_KEY", "chosen-by-the-operator")
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: None)
    result = runner.invoke(app, ["serve"])
    assert "generated an admin key" not in result.stdout
    assert not paths.user_env_file().exists()


def test_admin_key_shows_the_key_and_where_it_comes_from(fresh, monkeypatch):
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: None)
    runner.invoke(app, ["serve"])
    result = runner.invoke(app, ["admin-key"])
    assert result.exit_code == 0
    assert result.stdout.strip() and "localgate.env" in result.stderr


def test_admin_key_before_any_setup_says_how_to_create_one(fresh):
    result = runner.invoke(app, ["admin-key"])
    assert result.exit_code == 1
    assert "localgate serve" in result.stdout


def test_admin_key_rotate_replaces_the_saved_key(fresh, monkeypatch):
    from localgate import paths

    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: None)
    runner.invoke(app, ["serve"])
    before = paths.user_env_file().read_text()
    result = runner.invoke(app, ["admin-key", "--rotate"])
    assert result.exit_code == 0
    after = paths.user_env_file().read_text()
    assert before != after and after.count("LOCALGATE_ADMIN_KEY=") == 1


def test_admin_key_rotate_refuses_when_the_key_is_set_elsewhere(fresh, monkeypatch):
    monkeypatch.setenv("LOCALGATE_ADMIN_KEY", "from-the-environment")
    result = runner.invoke(app, ["admin-key", "--rotate"])
    assert result.exit_code == 2
    assert "environment variable" in result.stderr


# ---------------------------------------------------------------- accounts


def test_users_create_list_passwd_delete(env):
    created = runner.invoke(
        app,
        ["users", "create", "--email", "Ana@Example.com"],
        input="correct horse\ncorrect horse\n",
    )
    assert created.exit_code == 0, created.output
    assert "ana@example.com" in runner.invoke(app, ["users", "list"]).stdout

    duplicate = runner.invoke(
        app, ["users", "create", "--email", "ana@example.com"], input="another one\nanother one\n"
    )
    assert duplicate.exit_code == 1

    changed = runner.invoke(
        app, ["users", "passwd", "ana@example.com"], input="new password\nnew password\n"
    )
    assert changed.exit_code == 0
    assert runner.invoke(app, ["users", "delete", "ana@example.com"]).exit_code == 0
    assert "No accounts yet" in runner.invoke(app, ["users", "list"]).stdout


def test_users_list_as_json_never_includes_the_password_hash(env):
    runner.invoke(app, ["db", "upgrade"])
    empty = runner.invoke(app, ["users", "list", "--json"])
    assert empty.exit_code == 0, empty.output
    assert json.loads(empty.stdout) == []

    runner.invoke(
        app,
        ["users", "create", "--email", "ana@example.com"],
        input="correct horse\ncorrect horse\n",
    )
    (user,) = json.loads(runner.invoke(app, ["users", "list", "--json"]).stdout)
    assert set(user) == {"id", "email", "created_at", "last_login_at"}
    assert user["email"] == "ana@example.com"
    assert user["last_login_at"] is None


def test_users_create_rejects_a_short_password(env):
    result = runner.invoke(
        app,
        ["users", "create", "--email", "ana@example.com"],
        input="short\nshort\ncorrect horse\ncorrect horse\n",
    )
    assert result.exit_code == 0
    assert "at least 8 characters" in result.stdout


# ---------------------------------------------------------------- key limits


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--name", ""),
        ("--name", "   "),
        ("--name", "x" * 101),
        *[
            (option, value)
            for option in ("--rate-limit", "--max-tokens", "--quota", "--max-concurrent")
            for value in ("0", "-5")
        ],
    ],
)
def test_keys_create_rejects_invalid_limits_and_name(env, option, value):
    assert runner.invoke(app, ["db", "upgrade"]).exit_code == 0
    args = ["keys", "create"] if option == "--name" else ["keys", "create", "--name", "x"]
    result = runner.invoke(app, [*args, option, value], env={"COLUMNS": "200"})
    assert result.exit_code == 2, result.output
    assert option in unstyle(result.output + result.stderr)
    assert json.loads(runner.invoke(app, ["keys", "list", "--json"]).stdout) == []


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--name", ""),
        ("--name", "   "),
        ("--name", "x" * 101),
        ("--rate-limit", "0"),
        *[
            (option, "-5")
            for option in ("--rate-limit", "--max-tokens", "--quota", "--max-concurrent")
        ],
    ],
)
def test_keys_update_rejects_invalid_limits_without_changing_key(env, option, value):
    assert runner.invoke(app, ["keys", "create", "--name", "x"]).exit_code == 0
    before = json.loads(runner.invoke(app, ["keys", "list", "--json"]).stdout)
    result = runner.invoke(
        app, ["keys", "update", before[0]["id"], option, value], env={"COLUMNS": "200"}
    )
    assert result.exit_code == 2, result.output
    assert option in unstyle(result.output + result.stderr)
    assert json.loads(runner.invoke(app, ["keys", "list", "--json"]).stdout) == before


def test_keys_update_zero_still_clears_optional_limits(env):
    created = runner.invoke(
        app,
        [
            "keys",
            "create",
            "--name",
            "x",
            "--max-tokens",
            "20",
            "--quota",
            "10",
            "--max-concurrent",
            "2",
        ],
    )
    assert created.exit_code == 0, created.output
    before = json.loads(runner.invoke(app, ["keys", "list", "--json"]).stdout)
    assert len(before[0]["limits"]) == 3
    updated = runner.invoke(
        app,
        [
            "keys",
            "update",
            before[0]["id"],
            "--max-tokens",
            "0",
            "--quota",
            "0",
            "--max-concurrent",
            "0",
        ],
    )
    assert updated.exit_code == 0, updated.output
    after = json.loads(runner.invoke(app, ["keys", "list", "--json"]).stdout)
    assert after[0]["limits"] == []
    assert after[0]["rate_limit_per_min"] == before[0]["rate_limit_per_min"]


def test_keys_create_and_update_set_limits(env):
    created = runner.invoke(
        app,
        [
            "keys", "create", "--name", "phone", "--models", "llama3,qwen2.5-coder:7b",
            "--max-tokens", "256", "--quota", "100000", "--quota-period", "day",
            "--expires", "30d", "--no-store-conversations",
        ],
    )  # fmt: skip
    assert created.exit_code == 0, created.output
    assert "models llama3,qwen2.5-coder:7b" in created.stdout
    assert "100,000 tokens/day" in created.stdout
    assert "conversations not stored" in created.stdout

    rows = json.loads(runner.invoke(app, ["keys", "list", "--json"]).stdout)
    key_id = rows[0]["id"]
    updated = runner.invoke(
        app,
        ["keys", "update", key_id, "--models", "any", "--max-tokens", "0", "--expires", "never"],
    )
    assert updated.exit_code == 0, updated.output
    assert "models" not in updated.stdout and "max 256" not in updated.stdout
    assert "100,000 tokens/day" in updated.stdout  # untouched


def test_keys_update_with_nothing_to_change_says_so(env):
    runner.invoke(app, ["keys", "create", "--name", "x"])
    key_id = json.loads(runner.invoke(app, ["keys", "list", "--json"]).stdout)[0]["id"]
    result = runner.invoke(app, ["keys", "update", key_id])
    assert result.exit_code == 2


def test_keys_update_renames_key_and_audits(env):
    assert runner.invoke(app, ["keys", "create", "--name", "old-name"]).exit_code == 0
    key_id = json.loads(runner.invoke(app, ["keys", "list", "--json"]).stdout)[0]["id"]

    renamed = runner.invoke(app, ["keys", "update", key_id, "--name", "new-name"])
    assert renamed.exit_code == 0, renamed.output
    assert "new-name" in renamed.stdout

    rows = json.loads(runner.invoke(app, ["keys", "list", "--json"]).stdout)
    assert rows[0]["name"] == "new-name"

    audit_rows = json.loads(runner.invoke(app, ["audit", "--json"]).stdout)
    updated = [r for r in audit_rows if r["action"] == "key.updated" and r["target"] == key_id]
    assert updated and updated[0]["details"]["name"] == "new-name"
    assert updated[0]["details"]["changes"] == {"name": "new-name"}


def test_bad_expiry_is_rejected(env):
    result = runner.invoke(app, ["keys", "create", "--name", "x", "--expires", "soonish"])
    assert result.exit_code != 0


def test_a_key_created_with_a_past_expiry_is_refused(env):
    """A new key that is already dead is a mistake, not a choice (#137).

    Ending a key now is `keys update --expires`, which is still allowed.
    """
    result = runner.invoke(app, ["keys", "create", "--name", "x", "--expires", "2020-01-01"])
    assert result.exit_code == 2, result.output
    assert "must be in the future" in unstyle(result.output)


def test_a_duration_too_long_gives_an_error_not_a_traceback(env):
    result = runner.invoke(app, ["keys", "create", "--name", "x", "--expires", "99999999999d"])
    assert result.exit_code == 2, result.output
    assert "too long" in unstyle(result.output)
    assert "Traceback" not in result.output


# ---------------------------------------------------------------- sharing


def test_serve_share_listens_on_the_network_and_prints_addresses(fresh, monkeypatch):
    started: list[dict] = []
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: started.append(kwargs))
    monkeypatch.setattr(
        "localgate.cli.share_urls",
        lambda port, public_url=None: [
            {"label": "Local network", "url": f"http://192.168.1.20:{port}"}
        ],
    )
    result = runner.invoke(app, ["serve", "--share"])
    assert result.exit_code == 0, result.output
    assert started[0]["host"] == "0.0.0.0"
    assert "http://192.168.1.20:8000/v1" in result.stdout
    assert "/dashboard/#/share" in result.stdout


def test_serve_refuses_the_network_with_the_placeholder_key(fresh, monkeypatch):
    from localgate.config import INSECURE_ADMIN_KEY

    monkeypatch.setenv("LOCALGATE_ADMIN_KEY", INSECURE_ADMIN_KEY)
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: pytest.fail("must not start"))
    result = runner.invoke(app, ["serve", "--host", "192.168.1.20"])
    assert result.exit_code == 2
    assert "placeholder admin key" in result.stderr


def test_compose_deploy_reaches_the_gateway_from_caddy(env, tmp_path):
    out = tmp_path / "deploy"
    result = runner.invoke(
        app,
        ["deploy", "--domain", "gw.example.com", "--target", "compose", "--output-dir", str(out)],
    )
    assert result.exit_code == 0, result.output
    assert "reverse_proxy localgate:8000" in (out / "Caddyfile").read_text()
    assert "LOCALGATE_HOST=0.0.0.0" in (out / "localgate.env").read_text()
    assert "--proxy-headers" in (out / "docker-compose.yml").read_text()


def test_account_changes_from_the_cli_are_audited(env):
    runner.invoke(
        app,
        ["users", "create", "--email", "ana@example.com"],
        input="correct horse\ncorrect horse\n",
    )
    runner.invoke(app, ["users", "delete", "ana@example.com"])
    result = runner.invoke(app, ["audit"])
    assert result.exit_code == 0
    lines = result.stdout.splitlines()
    assert "user.deleted ana@example.com" in lines[0] and "cli" in lines[0]
    assert "user.created ana@example.com" in lines[1]


def test_key_changes_from_the_cli_are_audited(env):
    created = runner.invoke(
        app, ["keys", "create", "--name", "my-app", "--expires", "2099-01-01", "--max-tokens", "64"]
    )
    raw_key = created.stdout.split()[0]
    key_id = json.loads(runner.invoke(app, ["keys", "list", "--json"]).stdout)[0]["id"]
    # A date isn't JSON: unconverted, it would lose the whole entry without an error.
    updated = runner.invoke(
        app, ["keys", "update", key_id, "--expires", "2098-01-01", "--max-tokens", "0"]
    )
    revoked = runner.invoke(app, ["keys", "revoke", key_id])
    assert (created.exit_code, updated.exit_code, revoked.exit_code) == (0, 0, 0)

    output = runner.invoke(app, ["audit", "--json"]).stdout
    events = json.loads(output)
    assert [(e["actor"], e["action"], e["target"]) for e in events] == [
        ("cli", "key.revoked", key_id),
        ("cli", "key.updated", key_id),
        ("cli", "key.created", key_id),
    ]
    assert events[2]["details"] == {
        "name": "my-app",
        "limits": {
            "rate_limit_per_min": 60,
            "max_tokens": 64,
            "expires_at": "2099-01-01T00:00:00+00:00",
        },
    }
    assert events[1]["details"] == {
        "name": "my-app",
        "changes": {"max_tokens": None, "expires_at": "2098-01-01T00:00:00+00:00"},
    }
    assert raw_key not in output


@pytest.mark.parametrize("command", [["update", "--rate-limit", "5"], ["revoke"]])
def test_an_unknown_key_leaves_no_audit_entry(env, command):
    runner.invoke(app, ["db", "upgrade"])
    assert runner.invoke(app, ["keys", *command, "no-such-id"]).exit_code == 1
    assert json.loads(runner.invoke(app, ["audit", "--json"]).stdout) == []


def test_audit_as_json(env):
    runner.invoke(app, ["db", "upgrade"])
    empty = runner.invoke(app, ["audit", "--json"])
    assert empty.exit_code == 0, empty.output
    assert json.loads(empty.stdout) == []

    runner.invoke(
        app,
        ["users", "create", "--email", "ana@example.com"],
        input="correct horse\ncorrect horse\n",
    )
    runner.invoke(app, ["users", "delete", "ana@example.com"])
    events = json.loads(runner.invoke(app, ["audit", "--json"]).stdout)
    assert [(e["actor"], e["action"], e["target"]) for e in events] == [
        ("cli", "user.deleted", "ana@example.com"),
        ("cli", "user.created", "ana@example.com"),
    ]
    assert set(events[0]) == {"at", "actor", "action", "target", "details", "ip"}
    assert datetime.fromisoformat(events[0]["at"]).tzinfo is not None

    latest = json.loads(runner.invoke(app, ["audit", "--json", "--limit", "1"]).stdout)
    assert latest == events[:1]


@pytest.mark.parametrize(("subcommand", "tool"), [("status", "systemctl"), ("logs", "journalctl")])
def test_service_commands_report_missing_tools(env, monkeypatch, subcommand, tool):
    plan = mock.Mock(path=None, status=[tool], logs=[tool])
    monkeypatch.setattr("localgate.cli._service_plan", lambda args: plan)
    monkeypatch.setattr("localgate.cli.subprocess.run", mock.Mock(side_effect=FileNotFoundError))

    result = runner.invoke(app, ["service", subcommand])

    assert result.exit_code == 1, result.output
    assert f"{tool} isn't available on this machine." in result.output
    assert "Traceback" not in result.output


def test_serve_shares_by_default_and_local_keeps_it_here(fresh, monkeypatch):
    started: list[dict] = []
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: started.append(kwargs))
    monkeypatch.setattr("localgate.cli.share_urls", lambda port, public_url=None: [])
    assert runner.invoke(app, ["serve"]).exit_code == 0
    assert runner.invoke(app, ["serve", "--local"]).exit_code == 0
    assert [s["host"] for s in started] == ["0.0.0.0", "127.0.0.1"]


def test_an_explicit_host_setting_is_respected(fresh, monkeypatch):
    started: list[dict] = []
    monkeypatch.setenv("LOCALGATE_HOST", "127.0.0.1")
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: started.append(kwargs))
    assert runner.invoke(app, ["serve"]).exit_code == 0
    assert started[0]["host"] == "127.0.0.1"


def test_serve_public_opens_a_tunnel_and_tells_the_app(fresh, monkeypatch):
    from localgate import cli

    stopped: list[bool] = []

    class FakeTunnel:
        url = "https://quiet-forest.trycloudflare.com"

        def stop(self):
            stopped.append(True)

    seen: list = []
    monkeypatch.setattr(cli, "_start_tunnel", lambda port: FakeTunnel())
    monkeypatch.setattr(
        "localgate.cli.share_urls",
        lambda port, public_url=None: [{"label": "Public", "url": public_url}],
    )
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: seen.append(app.state.settings))
    result = runner.invoke(app, ["serve", "--public"])
    assert result.exit_code == 0, result.output
    assert "https://quiet-forest.trycloudflare.com/v1" in result.stdout
    assert seen[0].public_url == "https://quiet-forest.trycloudflare.com"
    assert seen[0].behind_tunnel is True
    assert stopped == [True]  # the tunnel closes with the server


@pytest.fixture
def child_apps(monkeypatch):
    """What `serve` hands to uvicorn, with the app a child process would build from it.

    uvicorn only reloads (or runs workers) when it gets an import string. The child has
    nothing but that string and the environment, so an option missing there is lost.
    """
    started: list[tuple[dict, object]] = []

    def run(target, **kwargs):
        assert isinstance(target, str), "uvicorn exits with code 3 when it gets an app object"
        assert kwargs["factory"] is True
        started.append((kwargs, import_from_string(target)().state.settings))

    monkeypatch.setattr("uvicorn.run", run)
    monkeypatch.setattr("localgate.cli.share_urls", lambda port, public_url=None: [])
    with mock.patch.dict(os.environ):  # `serve` sets variables for the child
        yield started


@pytest.mark.parametrize(
    ("option", "host", "announced"), [("--share", "0.0.0.0", True), ("--local", "127.0.0.1", False)]
)
def test_serve_reload_keeps_the_options_in_the_child(fresh, child_apps, option, host, announced):
    result = runner.invoke(app, ["serve", "--reload", option, "--port", "9000"])
    assert result.exit_code == 0, result.output
    ((kwargs, settings),) = child_apps
    assert kwargs["reload"] is True
    assert (kwargs["host"], kwargs["port"]) == (host, 9000)
    assert settings.port == 9000
    assert settings.discovery_enabled is announced


def test_serve_reload_tells_the_child_about_the_tunnel(fresh, child_apps, monkeypatch):
    tunnel = mock.Mock(url="https://quiet-forest.trycloudflare.com")
    monkeypatch.setattr("localgate.cli._start_tunnel", lambda port: tunnel)
    result = runner.invoke(app, ["serve", "--reload", "--local", "--public"])
    assert result.exit_code == 0, result.output
    ((_, settings),) = child_apps
    assert settings.public_url == tunnel.url
    assert settings.behind_tunnel is True
    tunnel.stop.assert_called_once()  # it closes with the server


def test_serve_workers_know_the_port_they_are_on(fresh, child_apps):
    result = runner.invoke(app, ["serve", "--local", "--workers", "2", "--port", "9000"])
    assert result.exit_code == 0, result.output
    ((kwargs, settings),) = child_apps
    assert kwargs["workers"] == 2
    assert settings.port == 9000


@pytest.mark.parametrize(
    ("extra_args", "expected_proxy_headers", "expected_allow_ips"),
    [
        ([], False, None),
        (["--no-proxy-headers"], False, None),
        (["--proxy-headers"], True, None),
        (["--proxy-headers", "--forwarded-allow-ips", "127.0.0.1"], True, "127.0.0.1"),
    ],
)
def test_serve_always_passes_proxy_headers_to_uvicorn(
    fresh, monkeypatch, extra_args, expected_proxy_headers, expected_allow_ips
):
    started: list[dict] = []
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: started.append(kwargs))
    result = runner.invoke(app, ["serve", "--local", *extra_args])
    assert result.exit_code == 0, result.output
    assert started[0]["proxy_headers"] is expected_proxy_headers
    assert started[0].get("forwarded_allow_ips") == expected_allow_ips


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--forwarded-allow-ips", "127.0.0.1"],
        ["--no-proxy-headers", "--forwarded-allow-ips", "*"],
    ],
)
def test_serve_rejects_forwarded_allow_ips_without_proxy_headers(fresh, monkeypatch, extra_args):
    started: list[dict] = []
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: started.append(kwargs))
    result = runner.invoke(app, ["serve", "--local", *extra_args])
    assert result.exit_code == 2
    assert "--forwarded-allow-ips requires --proxy-headers" in result.output
    assert started == []


def test_serve_public_with_proxy_headers_off_still_treats_tunnel_requests_as_internet(
    fresh, monkeypatch
):
    from types import SimpleNamespace

    from localgate import cli
    from localgate.core.netinfo import client_address, is_internet_request, via_tunnel

    class FakeTunnel:
        url = "https://quiet-forest.trycloudflare.com"

        def stop(self):
            pass

    captured: list[tuple[object, dict]] = []
    monkeypatch.setattr(cli, "_start_tunnel", lambda port: FakeTunnel())
    monkeypatch.setattr(
        "localgate.cli.share_urls",
        lambda port, public_url=None: [{"label": "Public", "url": public_url}],
    )
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: captured.append((app, kwargs)))

    result = runner.invoke(app, ["serve", "--local", "--public"])
    assert result.exit_code == 0, result.output
    application, kwargs = captured[0]
    assert kwargs["proxy_headers"] is False

    # With proxy_headers=False uvicorn leaves request.client.host as 127.0.0.1,
    # so via_tunnel() identifies the Cloudflare tunnel request and its real caller IP.
    req = SimpleNamespace(
        client=SimpleNamespace(host="127.0.0.1"),
        headers={"cf-connecting-ip": "203.0.113.9"},
        app=application,
    )
    assert via_tunnel(req) is True
    assert client_address(req) == "203.0.113.9"
    assert is_internet_request(req) is True


def test_keys_can_be_limited_to_a_network(env):
    created = runner.invoke(app, ["keys", "create", "--name", "phone", "--network", "local"])
    assert created.exit_code == 0, created.output
    assert "local only" in created.stdout
    bad = runner.invoke(app, ["keys", "create", "--name", "x", "--network", "moon"])
    assert bad.exit_code != 0


def test_doctor_names_the_file_the_database_url_came_from(env, tmp_path, monkeypatch):
    env_var = runner.invoke(app, ["doctor"])
    assert "LOCALGATE_DATABASE_URL env var" in env_var.stdout

    monkeypatch.delenv("LOCALGATE_DATABASE_URL")
    default = runner.invoke(app, ["doctor"])
    assert "default (data_dir)" in default.stdout

    (tmp_path / ".env").write_text("LOCALGATE_DATABASE_URL=sqlite+aiosqlite:///./other.db\n")
    from_file = runner.invoke(app, ["doctor"])
    assert "sqlite+aiosqlite:///./other.db" in from_file.stdout
    assert f"LOCALGATE_DATABASE_URL in {(tmp_path / '.env').resolve()}" in from_file.stdout


def test_keys_create_and_update_allow_names_with_spaces_inside(env):
    created = runner.invoke(app, ["keys", "create", "--name", "my app"])
    assert created.exit_code == 0, created.output
    key_id = json.loads(runner.invoke(app, ["keys", "list", "--json"]).stdout)[0]["id"]
    updated = runner.invoke(app, ["keys", "update", key_id, "--name", "my other app"])
    assert updated.exit_code == 0, updated.output
    assert json.loads(runner.invoke(app, ["keys", "list", "--json"]).stdout)[0]["name"] == (
        "my other app"
    )


def test_users_passwd_unknown_account_does_not_prompt(env, monkeypatch):
    runner.invoke(app, ["db", "upgrade"])
    prompt = mock.Mock(side_effect=AssertionError("must not prompt for an unknown account"))
    monkeypatch.setattr("localgate.cli._prompt_password", prompt)

    result = runner.invoke(app, ["users", "passwd", "Missing@Example.com"])

    assert result.exit_code == 1
    assert "No account for missing@example.com." in result.stderr
    prompt.assert_not_called()


@pytest.mark.parametrize("port", ["0", "65536", "99999"])
def test_serve_and_service_install_reject_impossible_ports(env, port):
    for args in (["serve", "--port", port], ["service", "install", "--port", port]):
        result = runner.invoke(app, args, env={"COLUMNS": "200"})
        assert result.exit_code == 2, result.output
        assert "--port" in unstyle(result.output + result.stderr)


@pytest.mark.parametrize("value", ["0", "-5"])
@pytest.mark.parametrize(("command", "option"), [("serve", "--workers"), ("code", "--max-turns")])
def test_cli_rejects_non_positive_worker_and_turn_limits_before_setup(
    env, monkeypatch, command, option, value
):
    settings = mock.Mock(side_effect=AssertionError("must not load settings"))
    ensure_key = mock.Mock(side_effect=AssertionError("must not create an admin key"))
    monkeypatch.setattr("localgate.cli._settings", settings)
    monkeypatch.setattr("localgate.cli._ensure_admin_key", ensure_key)
    args = [command, option, value]
    if command == "code":
        args.append("hello")

    result = runner.invoke(app, args, env={"COLUMNS": "200"})

    assert result.exit_code == 2, result.output
    assert option in unstyle(result.stderr)
    settings.assert_not_called()
    ensure_key.assert_not_called()


@pytest.mark.parametrize("workers", [[], ["--workers", "1"]])
def test_serve_accepts_single_worker_and_default(env, monkeypatch, workers):
    run = mock.Mock()
    monkeypatch.setattr("uvicorn.run", run)
    monkeypatch.setattr("localgate.cli._first_account_setup", lambda settings: None)

    result = runner.invoke(app, ["serve", "--local", *workers])

    assert result.exit_code == 0, result.output
    run.assert_called_once()
    assert not isinstance(run.call_args.args[0], str)


@pytest.mark.parametrize(("turns", "expected"), [([], 20), (["--max-turns", "1"], 1)])
def test_code_accepts_single_turn_and_default(env, monkeypatch, turns, expected):
    run = mock.AsyncMock(return_value=mock.Mock(declined_a_write=False))
    monkeypatch.setattr("localgate.agent.repl.run_single_shot", run)

    result = runner.invoke(
        app, ["code", "--local", "--no-memory", "--no-mcp", "--no-commands", *turns, "hello"]
    )

    assert result.exit_code == 0, result.output
    run.assert_awaited_once()
    assert run.call_args.kwargs["max_turns"] == expected


@pytest.mark.parametrize("limit", ["0", "-1"])
def test_audit_rejects_non_positive_limit(env, limit):
    result = runner.invoke(app, ["audit", "--limit", limit], env={"COLUMNS": "200"})
    assert result.exit_code == 2, result.output
    assert "--limit" in unstyle(result.output + result.stderr)


def test_init_dry_run_creates_nothing(tmp_path, monkeypatch):
    config = tmp_path / "config"
    data = tmp_path / "data"
    monkeypatch.setenv("LOCALGATE_CONFIG_DIR", str(config))
    monkeypatch.setenv("LOCALGATE_DATA_DIR", str(data))
    monkeypatch.delenv("LOCALGATE_ADMIN_KEY", raising=False)

    result = runner.invoke(app, ["init", "--dry-run"])

    assert result.exit_code == 0, result.output
    assert "[dry-run] config dir" in result.stdout
    assert "[dry-run] Would write admin key to env file (0600)." in result.stdout
    assert not config.exists()
    assert not data.exists()
    assert not (config / "localgate.env").exists()


def test_init_dry_run_keeps_existing_admin_key_and_force_writes_new(tmp_path, monkeypatch):
    config = tmp_path / "config"
    data = tmp_path / "data"
    monkeypatch.setenv("LOCALGATE_CONFIG_DIR", str(config))
    monkeypatch.setenv("LOCALGATE_DATA_DIR", str(data))
    monkeypatch.setenv("LOCALGATE_ADMIN_KEY", "existing-key")

    result = runner.invoke(app, ["init", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "[dry-run] Would keep existing admin key." in result.stdout
    assert not config.exists()
    assert not data.exists()

    # A key stored in the env file (not the environment) is also kept.
    monkeypatch.delenv("LOCALGATE_ADMIN_KEY", raising=False)
    config.mkdir()
    env_file = config / "localgate.env"
    env_file.write_text("LOCALGATE_ADMIN_KEY=file-key\n", encoding="utf-8")
    result = runner.invoke(app, ["init", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "[dry-run] Would keep existing admin key." in result.stdout
    assert env_file.read_text(encoding="utf-8") == "LOCALGATE_ADMIN_KEY=file-key\n"
    assert not data.exists()

    result = runner.invoke(app, ["init", "--dry-run", "--force"])
    assert result.exit_code == 0, result.output
    assert "[dry-run] Would write a new admin key to env file (0600)." in result.stdout
    assert env_file.read_text(encoding="utf-8") == "LOCALGATE_ADMIN_KEY=file-key\n"
    assert not data.exists()


def test_health_json_reports_backends_and_database(env):
    runner.invoke(app, ["db", "upgrade"])

    result = runner.invoke(app, ["health", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["backends"]
    assert all("name" in b and isinstance(b["reachable"], bool) for b in payload["backends"])
    assert payload["database"]["connected"] is True
    assert payload["database"]["dialect"].startswith("sqlite")
    assert "✓" not in result.stdout


def test_health_json_keeps_nonzero_exit_on_unreachable_backend(env, monkeypatch):
    monkeypatch.setenv("LOCALGATE_BACKEND_TYPE", "ollama")
    monkeypatch.setenv("LOCALGATE_BACKEND_URL", "http://127.0.0.1:1")
    runner.invoke(app, ["db", "upgrade"])

    result = runner.invoke(app, ["health", "--json"])
    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert all(b["reachable"] is False for b in payload["backends"])
    assert "unreachable" not in result.stdout
