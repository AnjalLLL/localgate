"""`DELETE /v1/conversations/{session_id}`: forget one conversation, and nothing else."""

import asyncio

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError

from localgate.db.models import ConversationMessage, ConversationSummary, MemoryChunk, UsageRecord
from localgate.db.repositories.conversations import ConversationRepository

STORED = (ConversationMessage, ConversationSummary, MemoryChunk)


async def _chat(client, headers, session_id: str, text: str = "My name is Ana", **extra) -> None:
    resp = await client.post(
        "/v1/chat/completions",
        headers={**headers, "X-Session-Id": session_id},
        json={"model": "fake-model", "messages": [{"role": "user", "content": text}], **extra},
    )
    assert resp.status_code == 200, resp.text


async def _rows(db_session, api_key_id: str, session_id: str) -> list[int]:
    """How many messages, summaries and memory chunks are stored."""
    return [
        (
            await db_session.execute(
                select(func.count())
                .select_from(model)
                .where(model.api_key_id == api_key_id, model.session_id == session_id)
            )
        ).scalar_one()
        for model in STORED
    ]


@pytest.fixture
def summarizing(app):
    """Summarize early, so a short chat stores all three kinds of rows."""
    app.state.settings.summarize_after_messages = 6


@pytest.fixture
async def other_key(client, admin_headers) -> tuple[str, dict[str, str]]:
    created = (await client.post("/admin/keys", headers=admin_headers, json={"name": "b"})).json()
    return created["id"], {"Authorization": f"Bearer {created['api_key']}"}


async def test_everything_of_that_conversation_is_deleted_and_nothing_else(
    client, api_key, auth_headers, other_key, db_session, app, summarizing
):
    key_id = api_key[0]
    other_id, other_headers = other_key
    for _ in range(3):
        await _chat(client, auth_headers, "gone")
        await _chat(client, auth_headers, "kept")
        await _chat(client, other_headers, "gone")  # the same id, but another key's
    kept = await _rows(db_session, key_id, "kept")
    others = await _rows(db_session, other_id, "gone")
    assert all(await _rows(db_session, key_id, "gone")) and all(kept) and all(others)

    resp = await client.delete("/v1/conversations/gone", headers=auth_headers)
    assert resp.status_code == 200
    assert resp.json() == {"session_id": "gone", "deleted": True}

    assert await _rows(db_session, key_id, "gone") == [0, 0, 0]
    assert await _rows(db_session, key_id, "kept") == kept
    assert await _rows(db_session, other_id, "gone") == others
    used = select(func.count()).select_from(UsageRecord).where(UsageRecord.api_key_id == key_id)
    assert (await db_session.execute(used)).scalar_one() == 6

    assert (await client.get("/v1/conversations/gone", headers=auth_headers)).status_code == 404
    listed = (await client.get("/v1/conversations", headers=auth_headers)).json()
    assert [row["session_id"] for row in listed] == ["kept"]

    await _chat(client, auth_headers, "gone")
    sent = app.state.backend.calls[-1]["messages"]
    assert [m["role"] for m in sent] == ["user"]  # nothing recalled


async def test_another_keys_conversation_looks_like_one_that_does_not_exist(
    client, api_key, auth_headers, other_key, db_session
):
    await _chat(client, auth_headers, "private")
    before = await _rows(db_session, api_key[0], "private")

    theirs = await client.delete("/v1/conversations/private", headers=other_key[1])
    missing = await client.delete("/v1/conversations/missing", headers=other_key[1])
    assert theirs.status_code == missing.status_code == 404
    assert theirs.text == missing.text.replace("missing", "private")
    assert await _rows(db_session, api_key[0], "private") == before


async def test_a_failure_deletes_nothing(client, api_key, auth_headers, db_session, summarizing):
    for _ in range(3):
        await _chat(client, auth_headers, "stuck")
    before = await _rows(db_session, api_key[0], "stuck")
    assert all(before)
    await db_session.execute(
        text(
            "CREATE TRIGGER refuse BEFORE DELETE ON memory_chunks "
            "BEGIN SELECT RAISE(ABORT, 'refused'); END"
        )
    )
    await db_session.commit()

    with pytest.raises(IntegrityError):
        await ConversationRepository(db_session).delete("stuck", api_key[0])
    await db_session.rollback()
    assert await _rows(db_session, api_key[0], "stuck") == before


@pytest.fixture
def on_disk(settings, tmp_path):
    """A database file, where each session has its own connection. List it before the
    fixtures that start the app."""
    settings.database_url = f"sqlite+aiosqlite:///{(tmp_path / 'localgate.db').as_posix()}"


async def test_deleting_while_a_long_turn_is_stored_leaves_nothing(
    on_disk, client, api_key, auth_headers, db_session
):
    """A long turn is stored as many memory chunks. A delete that comes as soon as the
    first of them is there must get them all."""
    words = " ".join(f"word{i}" for i in range(5000))
    turn = asyncio.create_task(_chat(client, auth_headers, "long", words))
    while not turn.done() and not (await _rows(db_session, api_key[0], "long"))[2]:
        await asyncio.sleep(0)
    resp = await client.delete("/v1/conversations/long", headers=auth_headers)
    assert resp.status_code == 200
    await turn

    assert await _rows(db_session, api_key[0], "long") == [0, 0, 0]


@pytest.mark.parametrize("slow_step", ["embed", "summary", "summary embed"])
async def test_memory_still_being_written_does_not_bring_it_back(
    client, api_key, auth_headers, db_session, app, monkeypatch, summarizing, slow_step
):
    """Embedding and summarizing a turn take a while, and a streaming client already has
    its reply by then. Deleting at that moment must not leave memory behind."""
    backend = app.state.backend
    started, resume = asyncio.Event(), asyncio.Event()
    chat, embed = backend.chat, backend.embed

    async def pause(step: str) -> None:
        if step == slow_step:
            started.set()
            await resume.wait()

    async def slow_chat(request):
        if "running summary" in str(request["messages"][0]["content"]):
            await pause("summary")
        return await chat(request)

    async def slow_embed(text, model):
        if text.startswith("User: "):  # a turn
            await pause("embed")
        elif text.startswith("Echo: Conversation:"):  # the summary
            await pause("summary embed")
        return await embed(text, model)

    for _ in range(2):
        await _chat(client, auth_headers, "busy")
    monkeypatch.setattr(backend, "chat", slow_chat)
    monkeypatch.setattr(backend, "embed", slow_embed)

    last_turn = asyncio.create_task(_chat(client, auth_headers, "busy"))
    await asyncio.wait_for(started.wait(), 10)
    resp = await client.delete("/v1/conversations/busy", headers=auth_headers)
    assert resp.status_code == 200
    resume.set()
    await last_turn

    assert await _rows(db_session, api_key[0], "busy") == [0, 0, 0]


async def test_conversation_list_pages_are_stable_and_key_scoped(
    client, api_key, auth_headers, other_key, db_session
):
    from datetime import datetime, timezone

    timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for key, names in [(api_key[0], ["c", "a", "b"]), (other_key[0], ["foreign"])]:
        for name in names:
            db_session.add(
                ConversationMessage(
                    session_id=name,
                    api_key_id=key,
                    role="user",
                    content="hello",
                    created_at=timestamp,
                )
            )
    await db_session.commit()

    first = await client.get("/v1/conversations?limit=2", headers=auth_headers)
    second = await client.get("/v1/conversations?limit=2&offset=2", headers=auth_headers)
    assert first.status_code == second.status_code == 200
    assert [row["session_id"] for row in first.json()] == ["a", "b"]
    assert [row["session_id"] for row in second.json()] == ["c"]
    empty = await client.get("/v1/conversations?offset=3", headers=auth_headers)
    assert empty.json() == []
    invalid = await client.get("/v1/conversations?offset=-1", headers=auth_headers)
    assert invalid.status_code == 422
