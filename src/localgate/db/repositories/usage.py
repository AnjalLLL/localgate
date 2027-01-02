"""Data access for usage / token accounting records."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import ColumnElement, case, desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from localgate.db.models import APIKey, UsageRecord


def _average_latency() -> ColumnElement[float]:
    """Mean latency of the requests that reached a backend. Cached replies are saved
    with 0 ms, so they are left out. 0 when there is nothing to average."""
    timed = case((UsageRecord.cached.is_(False), UsageRecord.latency_ms))
    return func.coalesce(func.avg(timed), 0)


class UsageRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def record(
        self,
        api_key_id: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: int = 0,
        cached: bool = False,
    ) -> UsageRecord:
        record = UsageRecord(
            api_key_id=api_key_id,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=latency_ms,
            cached=cached,
        )
        self.session.add(record)
        await self.session.commit()
        return record

    async def tokens_since(self, api_key_id: str, since: datetime) -> int:
        """Tokens a key used from ``since`` on, for quotas. Cached replies are
        left out: they cost the GPU nothing."""
        stmt = select(func.coalesce(func.sum(UsageRecord.total_tokens), 0)).where(
            UsageRecord.api_key_id == api_key_id,
            UsageRecord.created_at >= since,
            UsageRecord.cached.is_(False),
        )
        return int((await self.session.execute(stmt)).scalar_one())

    async def summary_for_key(self, api_key_id: str) -> dict:
        stmt = select(
            func.count(UsageRecord.id),
            func.coalesce(func.sum(UsageRecord.prompt_tokens), 0),
            func.coalesce(func.sum(UsageRecord.completion_tokens), 0),
            _average_latency(),
        ).where(UsageRecord.api_key_id == api_key_id)
        request_count, prompt_tokens, completion_tokens, avg_latency = (
            await self.session.execute(stmt)
        ).one()
        return {
            "api_key_id": api_key_id,
            "request_count": request_count,
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "total_tokens": int(prompt_tokens) + int(completion_tokens),
            "avg_latency_ms": round(float(avg_latency), 1),
        }

    async def totals(self) -> dict:
        """Gateway-wide totals for the dashboard header."""
        stmt = select(
            func.count(UsageRecord.id),
            func.coalesce(func.sum(UsageRecord.total_tokens), 0),
            _average_latency(),
        )
        request_count, total_tokens, avg_latency = (await self.session.execute(stmt)).one()
        return {
            "request_count": request_count,
            "total_tokens": int(total_tokens),
            "avg_latency_ms": round(float(avg_latency), 1),
        }

    async def by_key(self) -> list[dict]:
        """Per-key breakdown, including keys that have never been used.

        The outer join is deliberate: a key with zero requests is exactly the key
        an operator is looking for when auditing, and an inner join would hide it.
        """
        stmt = (
            select(
                APIKey.id,
                APIKey.name,
                APIKey.revoked,
                func.count(UsageRecord.id).label("request_count"),
                func.coalesce(func.sum(UsageRecord.total_tokens), 0).label("total_tokens"),
            )
            .select_from(APIKey)
            .outerjoin(UsageRecord, UsageRecord.api_key_id == APIKey.id)
            .group_by(APIKey.id, APIKey.name, APIKey.revoked)
            .order_by(desc("total_tokens"))
        )
        result = await self.session.execute(stmt)
        return [
            {
                "api_key_id": row.id,
                "name": row.name,
                "revoked": row.revoked,
                "request_count": row.request_count,
                "total_tokens": int(row.total_tokens),
            }
            for row in result
        ]

    async def by_model(self) -> list[dict]:
        stmt = (
            select(
                UsageRecord.model,
                func.count(UsageRecord.id).label("request_count"),
                func.coalesce(func.sum(UsageRecord.total_tokens), 0).label("total_tokens"),
            )
            .group_by(UsageRecord.model)
            .order_by(desc("total_tokens"))
        )
        result = await self.session.execute(stmt)
        return [
            {
                "model": row.model,
                "request_count": row.request_count,
                "total_tokens": int(row.total_tokens),
            }
            for row in result
        ]

    async def daily_totals(self, days: int = 14) -> list[dict]:
        """Tokens per UTC day, for the dashboard's usage-over-time chart. Days
        without requests are left out.
        """
        since = datetime.now(timezone.utc) - timedelta(days=days)
        stmt = (
            select(
                self._utc_day().label("day"),
                func.coalesce(func.sum(UsageRecord.prompt_tokens), 0).label("prompt_tokens"),
                func.coalesce(func.sum(UsageRecord.completion_tokens), 0).label(
                    "completion_tokens"
                ),
                func.count(UsageRecord.id).label("requests"),
            )
            .where(UsageRecord.created_at >= since)
            .group_by("day")
            .order_by("day")
        )
        return [
            {
                "date": row.day,
                "prompt_tokens": int(row.prompt_tokens),
                "completion_tokens": int(row.completion_tokens),
                "requests": row.requests,
            }
            for row in await self.session.execute(stmt)
        ]

    def _utc_day(self) -> ColumnElement[str]:
        """``created_at`` as a ``YYYY-MM-DD`` UTC day, which each database spells its own way.

        Postgres converts a timestamp to the *session's* timezone before formatting
        it, so it has to be told to use UTC. SQLite holds plain UTC text already.
        """
        if self.session.get_bind().dialect.name == "postgresql":
            return func.to_char(func.timezone("UTC", UsageRecord.created_at), "YYYY-MM-DD")
        return func.strftime("%Y-%m-%d", UsageRecord.created_at)
