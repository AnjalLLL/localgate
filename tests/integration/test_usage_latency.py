"""`avg_latency_ms`: every request that reached a backend counts, cached replies don't."""

import asyncio

import pytest

from localgate.backends.fake import FakeBackend
from localgate.db.repositories.usage import UsageRepository


class SlowEmbeddings(FakeBackend):
    async def embed_many(self, texts: list[str], model: str) -> list[list[float]]:
        await asyncio.sleep(0.05)
        return await super().embed_many(texts, model)


async def test_embeddings_record_how_long_they_took(app, client, auth_headers):
    app.state.pool.primary.backend = SlowEmbeddings()

    resp = await client.post(
        "/v1/embeddings", headers=auth_headers, json={"model": "m", "input": "hello"}
    )

    assert resp.status_code == 200
    usage = (await client.get("/v1/usage", headers=auth_headers)).json()
    assert usage["avg_latency_ms"] >= 45


@pytest.mark.parametrize(
    ("records", "average"),
    [
        ([(400, False), (200, False), (0, True), (0, True)], 300.0),
        ([(0, True), (0, True)], 0.0),
        ([], 0.0),
    ],
)
async def test_cached_replies_are_left_out_of_the_average(app, api_key, records, average):
    async with app.state.session_factory() as session:
        repo = UsageRepository(session)
        for latency_ms, cached in records:
            await repo.record(api_key[0], "m", 3, 2, latency_ms=latency_ms, cached=cached)

        for usage in (await repo.summary_for_key(api_key[0]), await repo.totals()):
            assert usage["avg_latency_ms"] == average
            assert usage["request_count"] == len(records)
            assert usage["total_tokens"] == 5 * len(records)
