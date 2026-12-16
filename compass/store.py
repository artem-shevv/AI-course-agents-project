from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID, uuid4

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from .config import RUN_SECONDS, SESSION_DAYS


class Store:
    def __init__(self, dsn: str):
        self.pool = AsyncConnectionPool(
            dsn, open=False, min_size=1, max_size=12,
            kwargs={"row_factory": dict_row}, timeout=8,
        )

    async def open(self):
        await self.pool.open(wait=True)
        async with self.pool.connection() as conn:
            await conn.execute(Path(__file__).with_name("schema.sql").read_text(encoding="utf-8"))

    async def read(self, sql: str, values: tuple = ()) -> list[dict]:
        async with self.pool.connection() as conn:
            return await (await conn.execute(sql, values)).fetchall()

    async def one(self, sql: str, values: tuple = ()) -> dict | None:
        async with self.pool.connection() as conn:
            return await (await conn.execute(sql, values)).fetchone()

    async def account(self, username: str) -> dict | None:
        return await self.one("SELECT id, username, password_hash FROM accounts WHERE username=%s", (username,))

    async def create_account(self, username: str, password_hash: str) -> dict | None:
        return await self.one(
            """INSERT INTO accounts (id, username, password_hash) VALUES (%s, %s, %s)
            ON CONFLICT (username) DO NOTHING RETURNING id, username""",
            (uuid4(), username, password_hash),
        )

    async def start_session(self, account_id: UUID, digest: str, previous: str | None):
        expires = datetime.now(timezone.utc) + timedelta(days=SESSION_DAYS)
        async with self.pool.connection() as conn:
            await conn.execute("DELETE FROM sessions WHERE expires_at <= now() OR digest=%s", (previous,))
            await conn.execute(
                "INSERT INTO sessions VALUES (%s, %s, %s)", (digest, account_id, expires),
            )

    async def get_user(self, digest: str) -> dict | None:
        return await self.one(
            """SELECT a.id, a.username FROM sessions s JOIN accounts a ON a.id=s.account_id
            WHERE s.digest=%s AND s.expires_at>now()""", (digest,),
        )

    async def end_session(self, digest: str):
        async with self.pool.connection() as conn:
            await conn.execute("DELETE FROM sessions WHERE digest=%s", (digest,))

    async def conversations(self, account_id: UUID) -> list[dict]:
        return await self.read(
            """SELECT id, title, updated_at FROM conversations WHERE account_id=%s
            ORDER BY updated_at DESC, id LIMIT 100""", (account_id,),
        )

    async def create_conversation(self, account_id: UUID) -> dict:
        return await self.one(
            """INSERT INTO conversations (id, account_id) VALUES (%s, %s)
            RETURNING id, title, updated_at""", (uuid4(), account_id),
        )

    async def conversation(self, conversation_id: UUID, account_id: UUID) -> dict | None:
        return await self.one(
            """SELECT id, title, updated_at FROM conversations WHERE id=%s AND account_id=%s""",
            (conversation_id, account_id),
        )

    async def delete_conversation(self, conversation_id: UUID, account_id: UUID) -> bool:
        # Use the same lease predicate as claim: either the run starts or the deletion wins.
        deleted = await self.one(
            """DELETE FROM conversations WHERE id=%s AND account_id=%s
            AND (run_id IS NULL OR run_expires_at<=now()) RETURNING id""",
            (conversation_id, account_id),
        )
        return deleted is not None

    async def turns(self, conversation_id: UUID, account_id: UUID, limit: int = 100) -> list[dict]:
        rows = await self.read(
            """SELECT t.id, t.question, t.answer, t.places, t.steps, t.usage, t.created_at
            FROM turns t JOIN conversations c ON c.id=t.conversation_id WHERE c.id=%s AND c.account_id=%s
            ORDER BY t.created_at DESC, t.id DESC LIMIT %s""",
            (conversation_id, account_id, limit),
        )
        return rows[::-1]

    async def claim(self, conversation_id: UUID, account_id: UUID, run_id: UUID) -> bool:
        row = await self.one(
            """UPDATE conversations SET run_id=%s, run_expires_at = now() + %s
            WHERE id=%s AND account_id=%s AND (run_id IS NULL OR run_expires_at<=now())
            RETURNING id""",
            (run_id, timedelta(seconds=RUN_SECONDS + 25), conversation_id, account_id),
        )
        return row is not None

    async def release(self, conversation_id: UUID, run_id: UUID):
        async with self.pool.connection() as conn:
            await conn.execute(
                """UPDATE conversations SET run_id=NULL, run_expires_at=NULL
                WHERE id=%s AND run_id=%s""", (conversation_id, run_id),
            )

    async def finish(self, conversation_id: UUID, run_id: UUID, question: str, result: dict) -> dict:
        title = " ".join(question.split())[:55]
        async with self.pool.connection() as conn:
            claimed = await (
                await conn.execute(
                    """UPDATE conversations SET run_id=NULL, run_expires_at=NULL, updated_at=now(),
                    title=CASE WHEN NOT EXISTS (SELECT 1 FROM turns WHERE conversation_id=%s)
                    THEN %s ELSE title END WHERE id=%s AND run_id=%s RETURNING id""",
                    (conversation_id, title, conversation_id, run_id),
                )
            ).fetchone()
            if claimed is None:
                raise RuntimeError("Run lease expired")
            saved = await (
                await conn.execute(
                    """INSERT INTO turns (id, conversation_id, question, answer, places, steps, usage)
                    VALUES (%s,%s,%s,%s,%s,%s,%s)
                    RETURNING id, question, answer, places, steps, usage, created_at""",
                    (run_id, conversation_id, question, result["answer"], Jsonb(result["places"]),
                     Jsonb(result["steps"]), Jsonb(result["usage"])),
                )
            ).fetchone()
        return saved
