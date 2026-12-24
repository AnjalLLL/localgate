"""Daily usage totals, which are grouped in SQL that differs per database.

Runs on SQLite, and also on Postgres when ``LOCALGATE_TEST_POSTGRES_URL`` points at an
empty database, as in CI's Postgres job.
"""

import os
import random
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import delete, select, text

from localgate.db.engine import init_models, make_engine, make_session_factory
from localgate.db.models import APIKey, UsageRecord
from localgate.db.repositories.usage import UsageRepository

POSTGRES_URL = os.environ.get("LOCALGATE_TEST_POSTGRES_URL")
KEY_ID = "daily-totals-key"


@pytest.fixture(
    params=[
        "sqlite",
        pytest.param(
            "postgres",
            marks=pytest.mark.skipif(not POSTGRES_URL, reason="needs LOCALGATE_TEST_POSTGRES_URL"),
        ),
    ]
)
async def session(request):
    postgres = request.param == "postgres"
    engine = make_engine(POSTGRES_URL if postgres else "sqlite+aiosqlite:///:memory:")
    await init_models(engine)
    async with make_session_factory(engine)() as session:
        session.add(APIKey(id=KEY_ID, name="daily", key_hash=KEY_ID, key_prefix="lg_daily"))
        await session.commit()
        yield session
        await session.rollback()
        await session.execute(delete(UsageRecord).where(UsageRecord.api_key_id == KEY_ID))
        await session.execute(delete(APIKey).where(APIKey.id == KEY_ID))
        await session.commit()
    await engine.dispose()


def _record(created_at: datetime, prompt: int, completion: int) -> UsageRecord:
    return UsageRecord(
        api_key_id=KEY_ID,
        model="m",
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
        created_at=created_at,
    )


def _midnight(days_ago: int) -> datetime:
    today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    return today - timedelta(days=days_ago)


async def _use_timezone(session, name: str) -> None:
    """For this session's open connection. SQLite has no such setting."""
    if session.get_bind().dialect.name == "postgresql":
        await session.execute(text(f"SET TIME ZONE '{name}'"))


async def _added_up_in_python(session, days: int) -> list[dict]:
    """How the totals were computed before they moved to SQL."""
    since = datetime.now(timezone.utc) - timedelta(days=days)
    stmt = select(UsageRecord).where(UsageRecord.created_at >= since)
    buckets: dict[str, dict[str, int]] = {}
    for record in (await session.execute(stmt)).scalars():
        day = record.created_at.date().isoformat()
        bucket = buckets.setdefault(
            day, {"prompt_tokens": 0, "completion_tokens": 0, "requests": 0}
        )
        bucket["prompt_tokens"] += record.prompt_tokens
        bucket["completion_tokens"] += record.completion_tokens
        bucket["requests"] += 1
    return [{"date": day, **totals} for day, totals in sorted(buckets.items())]


# Ahead of UTC and behind it: a day taken in the session's timezone would be wrong
# on one side of midnight in each.
@pytest.mark.parametrize("zone", ["UTC", "Pacific/Auckland", "America/Los_Angeles"])
async def test_days_split_at_midnight_utc(session, zone):
    midnight = _midnight(3)
    session.add_all(
        [
            _record(midnight - timedelta(microseconds=1), 1, 10),
            _record(midnight, 2, 20),
            _record(midnight + timedelta(hours=23, minutes=59), 4, 40),
            # Two days later: the day between has no requests and is left out.
            _record(midnight + timedelta(days=2), 8, 80),
        ]
    )
    await session.commit()
    await _use_timezone(session, zone)

    assert await UsageRepository(session).daily_totals(days=14) == [
        {
            "date": (midnight - timedelta(days=1)).date().isoformat(),
            "prompt_tokens": 1,
            "completion_tokens": 10,
            "requests": 1,
        },
        {
            "date": midnight.date().isoformat(),
            "prompt_tokens": 6,
            "completion_tokens": 60,
            "requests": 2,
        },
        {
            "date": (midnight + timedelta(days=2)).date().isoformat(),
            "prompt_tokens": 8,
            "completion_tokens": 80,
            "requests": 1,
        },
    ]


@pytest.mark.parametrize("days", [1, 14, 365])
async def test_sql_totals_match_adding_the_rows_up(session, days):
    rng = random.Random(44)
    now = datetime.now(timezone.utc)
    # An hour off the full days, so no record crosses the cutoff between the two queries.
    session.add_all(
        _record(
            now - timedelta(days=rng.randrange(400), hours=1, seconds=rng.randrange(80_000)),
            rng.randrange(5_000),
            rng.randrange(5_000),
        )
        for _ in range(1_000)
    )
    await session.commit()
    await _use_timezone(session, "Asia/Kolkata")

    expected = await _added_up_in_python(session, days)
    assert expected
    assert await UsageRepository(session).daily_totals(days=days) == expected


async def test_no_requests_gives_an_empty_list(session):
    assert await UsageRepository(session).daily_totals() == []
