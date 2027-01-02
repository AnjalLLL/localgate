"""Data access for stored conversation turns and rolling summaries."""

from __future__ import annotations

from datetime import datetime
from typing import Any, cast

from sqlalchemy import CursorResult, delete, desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from localgate.db.models import ConversationMessage, ConversationSummary, MemoryChunk


class ConversationRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def add_message(
        self, session_id: str, api_key_id: str, role: str, content: str
    ) -> ConversationMessage:
        message = ConversationMessage(
            session_id=session_id, api_key_id=api_key_id, role=role, content=content
        )
        self.session.add(message)
        # Read back before the commit: right after it, the conversation may be deleted.
        await self.session.flush()
        await self.session.refresh(message)
        await self.session.commit()
        return message

    async def recent(
        self, session_id: str, api_key_id: str, limit: int = 20, offset: int = 0
    ) -> list[ConversationMessage]:
        """The newest ``limit`` messages after skipping ``offset``, returned oldest-first."""
        stmt = (
            select(ConversationMessage)
            .where(
                ConversationMessage.session_id == session_id,
                ConversationMessage.api_key_id == api_key_id,
            )
            .order_by(desc(ConversationMessage.created_at), desc(ConversationMessage.id))
            .limit(limit)
            .offset(offset)
        )
        result = await self.session.execute(stmt)
        return list(reversed(result.scalars().all()))

    async def exists(self, session_id: str, api_key_id: str) -> bool:
        """Whether this key has at least one stored message in ``session_id``."""
        stmt = (
            select(ConversationMessage.id)
            .where(
                ConversationMessage.session_id == session_id,
                ConversationMessage.api_key_id == api_key_id,
            )
            .limit(1)
        )
        return (await self.session.execute(stmt)).scalar_one_or_none() is not None

    async def messages_after(
        self, session_id: str, api_key_id: str, after: datetime | None
    ) -> list[ConversationMessage]:
        """Every message newer than ``after``, oldest-first. ``None`` means all of them."""
        stmt = select(ConversationMessage).where(
            ConversationMessage.session_id == session_id,
            ConversationMessage.api_key_id == api_key_id,
        )
        if after is not None:
            stmt = stmt.where(ConversationMessage.created_at > after)
        stmt = stmt.order_by(ConversationMessage.created_at)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def count(self, session_id: str, api_key_id: str) -> int:
        stmt = select(func.count(ConversationMessage.id)).where(
            ConversationMessage.session_id == session_id,
            ConversationMessage.api_key_id == api_key_id,
        )
        return int((await self.session.execute(stmt)).scalar_one())

    async def commit_if_stored(self, message_id: str) -> bool:
        """Commit what was added to the session, or drop it if this message is gone.

        Memory is written well after the message it comes from, and by then the
        conversation may have been deleted. A delete can't come between the check and
        the commit: the flush takes SQLite's write lock, and elsewhere the message row
        is locked.
        """
        await self.session.flush()
        stmt = (
            select(ConversationMessage.id)
            .where(ConversationMessage.id == message_id)
            .with_for_update(read=True)
        )
        if (await self.session.execute(stmt)).scalar_one_or_none() is None:
            await self.session.rollback()
            return False
        await self.session.commit()
        return True

    async def delete(self, session_id: str, api_key_id: str) -> bool:
        """Delete everything a later turn could recall of this session, in one
        transaction. False if the key has nothing stored under that id."""
        deleted = 0
        for model in (ConversationMessage, ConversationSummary, MemoryChunk):
            # Cast for the row count, as in `APIKeyRepository.revoke`.
            result = cast(
                CursorResult[Any],
                await self.session.execute(
                    delete(model).where(
                        model.session_id == session_id, model.api_key_id == api_key_id
                    )
                ),
            )
            deleted += result.rowcount
        await self.session.commit()
        return deleted > 0

    async def list_sessions(
        self, api_key_id: str | None = None, limit: int = 50, offset: int = 0
    ) -> list[dict]:
        """Session index for the dashboard: id, message count, last activity."""
        stmt = (
            select(
                ConversationMessage.session_id,
                func.count(ConversationMessage.id).label("message_count"),
                func.max(ConversationMessage.created_at).label("last_message_at"),
            )
            .group_by(ConversationMessage.session_id)
            .order_by(desc("last_message_at"), ConversationMessage.session_id)
            .limit(limit)
            .offset(offset)
        )
        if api_key_id is not None:
            stmt = stmt.where(ConversationMessage.api_key_id == api_key_id)

        result = await self.session.execute(stmt)
        return [
            {
                "session_id": row.session_id,
                "message_count": row.message_count,
                "last_message_at": row.last_message_at.isoformat() if row.last_message_at else None,
            }
            for row in result
        ]

    async def list_all_sessions(self, limit: int = 100) -> list[dict]:
        """Every owner's sessions, for admins. Grouped by owner *and* session id:
        two keys may use the same session id, and their histories never merge."""
        stmt = (
            select(
                ConversationMessage.api_key_id,
                ConversationMessage.session_id,
                func.count(ConversationMessage.id).label("message_count"),
                func.max(ConversationMessage.created_at).label("last_message_at"),
            )
            .group_by(ConversationMessage.api_key_id, ConversationMessage.session_id)
            .order_by(desc("last_message_at"))
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return [
            {
                "api_key_id": row.api_key_id,
                "session_id": row.session_id,
                "message_count": row.message_count,
                "last_message_at": row.last_message_at.isoformat() if row.last_message_at else None,
            }
            for row in result
        ]


class SummaryRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def latest(self, session_id: str, api_key_id: str) -> ConversationSummary | None:
        stmt = (
            select(ConversationSummary)
            .where(
                ConversationSummary.session_id == session_id,
                ConversationSummary.api_key_id == api_key_id,
            )
            .order_by(desc(ConversationSummary.covers_until))
            .limit(1)
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def add(
        self,
        session_id: str,
        api_key_id: str,
        content: str,
        covers_until: datetime,
        message_count: int,
    ) -> ConversationSummary:
        """Add a summary without committing it: see
        :meth:`ConversationRepository.commit_if_stored`."""
        summary = ConversationSummary(
            session_id=session_id,
            api_key_id=api_key_id,
            content=content,
            covers_until=covers_until,
            message_count=message_count,
        )
        self.session.add(summary)
        await self.session.flush()
        await self.session.refresh(summary)
        return summary
