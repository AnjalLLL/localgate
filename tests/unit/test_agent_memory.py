"""AgentMemory wires the coding agent into the same conversation/RAG tables
`chat.py` uses. These tests exercise the mechanism against a real (in-memory
SQLite) database and the deterministic `FakeBackend`, the same pattern
`tests/integration/test_rag_pipeline.py` uses for the HTTP path.
"""

import json

import pytest
from sqlalchemy import select

from localgate.agent.memory import (
    AgentMemory,
    get_or_create_local_agent_key_id,
    list_project_sessions,
    project_session_id,
    set_current_project_session,
    start_new_project_session,
)
from localgate.backends.fake import FakeBackend
from localgate.config import Settings
from localgate.db.engine import init_models, make_engine, make_session_factory
from localgate.db.models import MemoryChunk
from localgate.db.repositories.conversations import ConversationRepository
from localgate.db.repositories.keys import APIKeyRepository
from localgate.db.repositories.usage import UsageRepository


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        database_url="sqlite+aiosqlite:///:memory:",
        backend_type="fake",
        backend_url="",
        memory_enabled=True,
        embedding_model="fake",
        chunk_size=512,
        chunk_overlap=50,
        max_retrieved_chunks=5,
        memory_min_score=0.0,
    )


@pytest.fixture
async def session_factory(settings):
    engine = make_engine(settings.database_url)
    await init_models(engine)
    factory = make_session_factory(engine)
    yield factory
    await engine.dispose()


@pytest.fixture
def backend() -> FakeBackend:
    return FakeBackend()


# --------------------------------------------------------------- session id / key


def test_project_session_id_is_stable_across_calls(tmp_path):
    first = project_session_id(tmp_path)
    second = project_session_id(tmp_path)
    assert first == second


def test_project_session_id_writes_a_marker_file(tmp_path):
    session_id = project_session_id(tmp_path)
    marker = tmp_path / ".localgate" / "session_id"
    assert marker.is_file()
    assert marker.read_text().strip() == session_id


def test_project_session_id_reuses_the_current_entry_in_the_index(tmp_path):
    first = project_session_id(tmp_path)
    index = json.loads((tmp_path / ".localgate" / "sessions.json").read_text())
    assert index["current"] == first
    assert [s["id"] for s in index["sessions"]] == [first]
    assert project_session_id(tmp_path) == first


def test_project_session_id_migrates_a_legacy_marker_file(tmp_path):
    marker_dir = tmp_path / ".localgate"
    marker_dir.mkdir()
    (marker_dir / "session_id").write_text("legacy-id-123\n")
    assert project_session_id(tmp_path) == "legacy-id-123"
    assert [s["id"] for s in list_project_sessions(tmp_path)] == ["legacy-id-123"]


def test_start_new_project_session_becomes_current_and_is_listed(tmp_path):
    first = project_session_id(tmp_path)
    second = start_new_project_session(tmp_path)
    assert second != first
    assert project_session_id(tmp_path) == second
    ids = {s["id"] for s in list_project_sessions(tmp_path)}
    assert ids == {first, second}


def test_set_current_project_session_switches_back(tmp_path):
    first = project_session_id(tmp_path)
    start_new_project_session(tmp_path)
    set_current_project_session(tmp_path, first)
    assert project_session_id(tmp_path) == first
    marker = tmp_path / ".localgate" / "session_id"
    assert marker.read_text().strip() == first


def test_list_project_sessions_is_most_recent_first(tmp_path):
    first = project_session_id(tmp_path)
    second = start_new_project_session(tmp_path)
    ids = [s["id"] for s in list_project_sessions(tmp_path)]
    assert ids == [second, first]


async def test_get_or_create_local_agent_key_id_is_idempotent(session_factory, settings):
    async with session_factory() as db_session:
        first = await get_or_create_local_agent_key_id(db_session, settings)
    async with session_factory() as db_session:
        second = await get_or_create_local_agent_key_id(db_session, settings)
        keys = await APIKeyRepository(db_session).list_all()
    assert first == second
    assert len(keys) == 1


# --------------------------------------------------------------------- record_turn


async def test_record_turn_persists_conversation_messages(session_factory, settings, backend):
    async with session_factory() as db_session:
        api_key_id = await get_or_create_local_agent_key_id(db_session, settings)
    memory = AgentMemory(session_factory, backend, settings, "session-1", api_key_id)

    await memory.record_turn("what does app.py do?", "it defines add()")

    async with session_factory() as db_session:
        messages = await ConversationRepository(db_session).recent("session-1", api_key_id)
    assert [m.role for m in messages] == ["user", "assistant"]
    assert messages[0].content == "what does app.py do?"
    assert messages[1].content == "it defines add()"


async def test_record_turn_stores_memory_chunks_when_enabled(session_factory, settings, backend):
    async with session_factory() as db_session:
        api_key_id = await get_or_create_local_agent_key_id(db_session, settings)
    memory = AgentMemory(session_factory, backend, settings, "session-1", api_key_id)

    await memory.record_turn("remember this", "noted")

    async with session_factory() as db_session:
        chunks = (await db_session.execute(select(MemoryChunk))).scalars().all()
    assert len(chunks) >= 1


async def test_record_turn_embeds_a_long_turn_as_one_batch(session_factory, settings, backend):
    settings.chunk_size, settings.chunk_overlap = 10, 0
    async with session_factory() as db_session:
        api_key_id = await get_or_create_local_agent_key_id(db_session, settings)
    calls: list[list[str]] = []

    async def embed_many(texts: list[str], model: str) -> list[list[float]]:
        calls.append(texts)
        return [await backend.embed(text, model) for text in texts]

    backend.embed_many = embed_many
    memory = AgentMemory(session_factory, backend, settings, "session-1", api_key_id)

    await memory.record_turn(" ".join(f"word{n}" for n in range(40)), "noted")

    async with session_factory() as db_session:
        chunks = (await db_session.execute(select(MemoryChunk))).scalars().all()
    assert len(calls) == 1
    assert len(calls[0]) > 1
    assert {c.content: c.embedding for c in chunks} == {
        text: await backend.embed(text, "fake") for text in calls[0]
    }


async def test_record_turn_skips_memory_chunks_when_disabled(session_factory, settings, backend):
    settings.memory_enabled = False
    async with session_factory() as db_session:
        api_key_id = await get_or_create_local_agent_key_id(db_session, settings)
    memory = AgentMemory(session_factory, backend, settings, "session-1", api_key_id)

    await memory.record_turn("remember this", "noted")

    async with session_factory() as db_session:
        chunks = (await db_session.execute(select(MemoryChunk))).scalars().all()
        messages = await ConversationRepository(db_session).recent("session-1", api_key_id)
    assert chunks == []
    assert len(messages) == 2  # conversation history is kept even with memory off


# ------------------------------------------------------------------------- augment


async def test_augment_is_a_noop_when_memory_disabled(session_factory, settings, backend):
    settings.memory_enabled = False
    async with session_factory() as db_session:
        api_key_id = await get_or_create_local_agent_key_id(db_session, settings)
    memory = AgentMemory(session_factory, backend, settings, "session-1", api_key_id)

    messages = [{"role": "user", "content": "hello"}]
    assert await memory.augment(messages) is messages


async def test_augment_is_a_noop_with_no_user_message(session_factory, settings, backend):
    async with session_factory() as db_session:
        api_key_id = await get_or_create_local_agent_key_id(db_session, settings)
    memory = AgentMemory(session_factory, backend, settings, "session-1", api_key_id)

    messages = [{"role": "system", "content": "you are an assistant"}]
    assert await memory.augment(messages) is messages


async def test_augment_is_a_noop_with_nothing_stored_yet(session_factory, settings, backend):
    async with session_factory() as db_session:
        api_key_id = await get_or_create_local_agent_key_id(db_session, settings)
    memory = AgentMemory(session_factory, backend, settings, "session-1", api_key_id)

    messages = [{"role": "user", "content": "anything"}]
    assert await memory.augment(messages) is messages


async def test_augment_injects_a_matching_recalled_chunk(session_factory, settings, backend):
    async with session_factory() as db_session:
        api_key_id = await get_or_create_local_agent_key_id(db_session, settings)
    memory = AgentMemory(session_factory, backend, settings, "session-1", api_key_id)

    await memory.record_turn(
        "the deploy script lives in scripts/deploy.sh", "got it, noted the path"
    )

    messages = [
        {"role": "system", "content": "You are a coding assistant."},
        {"role": "user", "content": "the deploy script lives in scripts/deploy.sh"},
    ]
    augmented = await memory.augment(messages)

    assert len(augmented) == 3
    assert augmented[1]["role"] == "system"
    assert "Context recalled" in augmented[1]["content"]
    assert augmented[0]["content"] == "You are a coding assistant."  # original system prompt first
    assert augmented[2] == messages[1]  # the live user turn is untouched


async def test_augment_does_not_leak_across_sessions(session_factory, settings, backend):
    async with session_factory() as db_session:
        api_key_id = await get_or_create_local_agent_key_id(db_session, settings)
    session_a = AgentMemory(session_factory, backend, settings, "session-a", api_key_id)
    session_b = AgentMemory(session_factory, backend, settings, "session-b", api_key_id)

    await session_a.record_turn("secret project codename is falcon", "understood")

    messages = [{"role": "user", "content": "secret project codename is falcon"}]
    augmented = await session_b.augment(messages)
    assert augmented is messages  # nothing recalled — session-b has no history


# --------------------------------------------------------------------- usage/history


async def test_record_usage_persists_a_usage_record(session_factory, settings, backend):
    async with session_factory() as db_session:
        api_key_id = await get_or_create_local_agent_key_id(db_session, settings)
    memory = AgentMemory(session_factory, backend, settings, "session-1", api_key_id)

    await memory.record_usage("scripted-model", 100, 20)

    async with session_factory() as db_session:
        summary = await UsageRepository(db_session).summary_for_key(api_key_id)
    assert summary["request_count"] == 1
    assert summary["prompt_tokens"] == 100
    assert summary["completion_tokens"] == 20


async def test_load_history_returns_stored_turns_oldest_first(session_factory, settings, backend):
    async with session_factory() as db_session:
        api_key_id = await get_or_create_local_agent_key_id(db_session, settings)
    memory = AgentMemory(session_factory, backend, settings, "session-1", api_key_id)

    await memory.record_turn("first question", "first answer")
    await memory.record_turn("second question", "second answer")

    history = await memory.load_history()
    assert [m["content"] for m in history] == [
        "first question",
        "first answer",
        "second question",
        "second answer",
    ]


# ------------------------------------------------------- ledger and tool-call log


async def test_ledger_round_trips_and_is_scoped_by_owner(session_factory, backend, settings):
    from localgate.agent.context import SessionLedger  # noqa: PLC0415

    mine = AgentMemory(session_factory, backend, settings, "s1", "owner-a")
    theirs = AgentMemory(session_factory, backend, settings, "s1", "owner-b")
    ledger = SessionLedger(goal="ship it", files_changed={"a.py": "modified"})
    await mine.save_ledger(ledger)
    ledger.decisions.append("use sqlite")
    await mine.save_ledger(ledger)
    assert await mine.load_ledger() == ledger
    assert (await theirs.load_ledger()).goal == ""


async def test_tool_calls_are_logged_with_owner_run_and_model(session_factory, backend, settings):
    from localgate.agent.loop import ToolLogEntry  # noqa: PLC0415
    from localgate.db.repositories.tool_calls import ToolCallRepository  # noqa: PLC0415

    memory = AgentMemory(session_factory, backend, settings, "s1", "owner-a")
    await memory.record_tool_call(
        ToolLogEntry("run-1", "s1", "qwen", "read_file", {"path": "a.py"}, True, 12)
    )
    async with session_factory() as db:
        rows = await ToolCallRepository(db).recent_for_owner("owner-a")
        other = await ToolCallRepository(db).recent_for_owner("owner-b")
    assert [(r.tool_name, r.run_id, r.model, r.duration_ms) for r in rows] == [
        ("read_file", "run-1", "qwen", 12)
    ]
    assert other == []


def test_list_project_sessions_orders_ties_by_creation(tmp_path, monkeypatch):
    """Two sessions created within one clock tick (common on Windows) still list
    newest first."""
    import localgate.agent.memory as memory_module  # noqa: PLC0415

    monkeypatch.setattr(memory_module, "_now_iso", lambda: "2026-10-28T10:00:00+00:00")
    first = project_session_id(tmp_path)
    second = start_new_project_session(tmp_path)
    third = start_new_project_session(tmp_path)
    assert [s["id"] for s in list_project_sessions(tmp_path)] == [third, second, first]
