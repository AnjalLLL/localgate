"""config.Settings — defaults, env overrides, and fail-fast validation."""

import pytest
from pydantic import ValidationError

from localgate import paths
from localgate.app import resolve_database_url
from localgate.config import INSECURE_ADMIN_KEY, Settings, load_settings
from localgate.core.db_config_store import save_database_url


def test_defaults_are_sensible():
    settings = Settings(_env_file=None)
    assert settings.backend_type == "ollama"
    assert settings.memory_enabled is True
    assert settings.database_url.startswith("sqlite")
    assert settings.environment == "development"


def test_env_var_override(monkeypatch):
    monkeypatch.setenv("LOCALGATE_BACKEND_TYPE", "vllm")
    monkeypatch.setenv("LOCALGATE_BACKEND_URL", "http://gpu:8000")
    monkeypatch.setenv("LOCALGATE_PORT", "9999")
    settings = Settings(_env_file=None)
    assert settings.backend_type == "vllm"
    assert settings.backend_url == "http://gpu:8000"
    assert settings.port == 9999


@pytest.mark.parametrize(
    ("backend_type", "url"),
    [
        ("ollama", "http://localhost:11434"),
        ("llamacpp", "http://localhost:8080"),
        ("lmstudio", "http://localhost:1234"),
        ("fake", ""),
    ],
)
@pytest.mark.parametrize("unset", [None, ""], ids=["missing", "empty"])
def test_without_a_url_each_backend_uses_its_own_address(monkeypatch, backend_type, url, unset):
    monkeypatch.setenv("LOCALGATE_BACKEND_TYPE", backend_type)
    if unset is not None:
        monkeypatch.setenv("LOCALGATE_BACKEND_URL", unset)
    assert Settings(_env_file=None).backend_url == url


@pytest.mark.parametrize("backend_type", ["vllm", "openai_compat", "localgate"])
def test_a_backend_on_localgates_own_port_needs_a_url(backend_type):
    """Port 8000 is where they usually listen, and where localgate does."""
    with pytest.raises(ValidationError, match="needs LOCALGATE_BACKEND_URL"):
        Settings(_env_file=None, backend_type=backend_type)
    # Each entry of LOCALGATE_BACKENDS has its own URL.
    pool = [{"name": "gpu", "type": backend_type, "url": "http://gpu:8000"}]
    assert Settings(_env_file=None, backend_type=backend_type, backends=pool).backends


def test_a_given_url_is_kept_for_every_backend():
    for backend_type in ("ollama", "lmstudio", "openai_compat", "fake"):
        settings = Settings(_env_file=None, backend_type=backend_type, backend_url="http://gpu:1")
        assert settings.backend_url == "http://gpu:1"


def test_constructor_kwargs_override_defaults():
    assert Settings(_env_file=None, default_model="custom-model").default_model == "custom-model"


def test_production_refuses_to_start_with_the_placeholder_admin_key():
    """The worst failure mode is the quiet one: a gateway serving production traffic
    with the key that is printed in the docs. It must not be possible."""
    with pytest.raises(ValidationError, match="LOCALGATE_ADMIN_KEY"):
        Settings(_env_file=None, environment="production", admin_key=INSECURE_ADMIN_KEY)


def test_production_starts_with_a_real_admin_key():
    settings = Settings(_env_file=None, environment="production", admin_key="a-real-secret")
    assert settings.uses_insecure_admin_key is False


def test_development_tolerates_the_placeholder_key_but_flags_it():
    """Local development has to stay zero-config; a warning is the right response there."""
    assert Settings(_env_file=None).uses_insecure_admin_key is True


def test_chunk_overlap_at_or_above_chunk_size_is_rejected():
    """An overlap >= chunk_size never advances the window, so chunking would not
    terminate. Refusing the config beats hanging on the first request."""
    with pytest.raises(ValidationError, match="chunk_overlap"):
        Settings(_env_file=None, chunk_size=100, chunk_overlap=100)


def test_model_aliases_parse_from_a_json_env_var(monkeypatch):
    monkeypatch.setenv("LOCALGATE_MODEL_ALIASES", '{"fast": "phi4-mini", "smart": "llama3:70b"}')
    assert Settings(_env_file=None).model_aliases == {"fast": "phi4-mini", "smart": "llama3:70b"}


@pytest.mark.parametrize("raw", ["", "   "])
def test_model_aliases_empty_env_var_means_no_aliases(monkeypatch, raw):
    monkeypatch.setenv("LOCALGATE_MODEL_ALIASES", raw)
    assert Settings(_env_file=None).model_aliases == {}


def test_model_aliases_empty_dotenv_value_means_no_aliases(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("LOCALGATE_MODEL_ALIASES=\n", encoding="utf-8")
    assert Settings(_env_file=env_file).model_aliases == {}


@pytest.mark.parametrize("raw", ["fast=phi4-mini", '["fast"]'])
def test_model_aliases_invalid_json_names_setting_with_example(monkeypatch, raw):
    monkeypatch.setenv("LOCALGATE_MODEL_ALIASES", raw)
    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None)
    message = str(exc_info.value)
    assert "LOCALGATE_MODEL_ALIASES" in message
    assert '{"fast": "phi4-mini"}' in message


def test_cors_origins_accept_the_comma_separated_form_people_actually_type(monkeypatch):
    monkeypatch.setenv("LOCALGATE_CORS_ORIGINS", "http://a.test, http://b.test")
    assert Settings(_env_file=None).cors_origins == ["http://a.test", "http://b.test"]


def test_cors_origins_also_accept_json(monkeypatch):
    monkeypatch.setenv("LOCALGATE_CORS_ORIGINS", '["http://a.test"]')
    assert Settings(_env_file=None).cors_origins == ["http://a.test"]


def test_resolve_model_maps_an_alias_to_its_target():
    settings = Settings(_env_file=None, model_aliases={"fast": "phi4-mini"})
    assert settings.resolve_model("fast") == "phi4-mini"


def test_resolve_model_passes_through_an_unaliased_name():
    settings = Settings(_env_file=None, model_aliases={"fast": "phi4-mini"})
    assert settings.resolve_model("llama3") == "llama3"


def test_resolve_model_falls_back_to_the_default_when_none_is_requested():
    assert Settings(_env_file=None, default_model="llama3").resolve_model(None) == "llama3"


def test_an_out_of_range_port_is_rejected():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, port=99999)


def test_admin_networks_default_to_private_and_reject_garbage():
    settings = Settings(_env_file=None)
    assert settings.is_trusted_address("127.0.0.1")
    assert settings.is_trusted_address("192.168.1.20")
    assert settings.is_trusted_address("100.101.102.103")  # Tailscale
    assert settings.is_trusted_address("::ffff:10.0.0.5")  # IPv4-mapped
    assert not settings.is_trusted_address("203.0.113.9")
    assert not settings.is_trusted_address(None)

    narrow = Settings(_env_file=None, admin_allowed_networks="127.0.0.1/32")
    assert not narrow.is_trusted_address("192.168.1.20")
    everyone = Settings(_env_file=None, admin_allowed_networks="*")
    assert everyone.is_trusted_address("203.0.113.9")

    with pytest.raises(ValueError, match="not a network"):
        Settings(_env_file=None, admin_allowed_networks="localhost-ish")


def test_backends_parse_from_json():
    settings = Settings(
        _env_file=None,
        backends='[{"name": "big", "url": "http://gpu:11434", "models": ["llama3:70b"]}]',
    )
    (spec,) = settings.backends
    assert (spec.name, spec.type, spec.models) == ("big", "ollama", ["llama3:70b"])


def _write_env_files(tmp_path, monkeypatch, project: str | None, user: str | None) -> None:
    monkeypatch.chdir(tmp_path)
    if project is not None:
        (tmp_path / ".env").write_text(f"LOCALGATE_DATABASE_URL={project}\n")
    if user is not None:
        paths.ensure_config_dir()
        paths.user_env_file().write_text(f"LOCALGATE_DATABASE_URL={user}\n")


PROJECT_URL = "sqlite+aiosqlite:///./project.db"
USER_URL = "sqlite+aiosqlite:///./user.db"
ENV_URL = "sqlite+aiosqlite:///./env.db"


@pytest.mark.parametrize(
    ("env", "project", "user", "expected"),
    [
        (ENV_URL, PROJECT_URL, USER_URL, ENV_URL),
        (None, PROJECT_URL, USER_URL, PROJECT_URL),
        (None, None, USER_URL, USER_URL),
        ("", "", USER_URL, USER_URL),
    ],
)
def test_database_url_order(tmp_path, monkeypatch, env, project, user, expected):
    _write_env_files(tmp_path, monkeypatch, project, user)
    if env is not None:
        monkeypatch.setenv("LOCALGATE_DATABASE_URL", env)
    assert load_settings().database_url == expected


def test_database_url_defaults_to_the_data_directory(tmp_path, monkeypatch):
    _write_env_files(tmp_path, monkeypatch, None, None)
    default_db = paths.data_dir() / "localgate.db"
    assert load_settings().database_url == f"sqlite+aiosqlite:///{default_db}"


def test_a_saved_database_url_wins_over_an_env_file(tmp_path, monkeypatch):
    _write_env_files(tmp_path, monkeypatch, PROJECT_URL, USER_URL)
    save_database_url("sqlite+aiosqlite:///./saved.db")
    assert resolve_database_url(load_settings()) == "sqlite+aiosqlite:///./saved.db"
