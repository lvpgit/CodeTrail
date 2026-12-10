"""SQLite 会话快照存储。每个会话仅保存最新状态，事务失败时保留原记录。"""

import json
import os
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from codetrail.session_state import SessionState

SCHEMA_VERSION = 1


def workspace_key(path: Path) -> str:
    """统一绝对路径、符号链接和 Windows 大小写，作为会话目录标识。"""
    return os.path.normcase(str(path.resolve()))


class SessionStoreError(Exception):
    """存储不可用、数据损坏、目录不匹配或并发写入冲突。"""


@dataclass(frozen=True)
class SessionRecord:
    id: str
    title: str
    working_dir: str
    model: str
    created_at: str
    updated_at: str
    revision: int
    state: SessionState


class SessionStore:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def _connect(self):
        connection = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(self.path, timeout=1)
            connection.row_factory = sqlite3.Row
            connection.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL,
                    working_dir TEXT NOT NULL, model TEXT NOT NULL,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                    schema_version INTEGER NOT NULL, revision INTEGER NOT NULL,
                    state_json TEXT NOT NULL
                )
            """)
            yield connection
        except (OSError, sqlite3.Error) as exc:
            raise SessionStoreError(f"Session database unavailable: {exc}") from exc
        finally:
            if connection is not None:
                connection.close()

    def list_sessions(self, working_dir: Path) -> list[dict]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT id, title, model, updated_at FROM sessions WHERE working_dir = ? "
                "ORDER BY updated_at DESC, id DESC", (workspace_key(working_dir),),
            ).fetchall()
        return [dict(row) for row in rows]

    def latest(self, working_dir: Path) -> SessionRecord | None:
        rows = self.list_sessions(working_dir)
        return self.load(rows[0]["id"], working_dir) if rows else None

    def load(self, session_id: str, working_dir: Path) -> SessionRecord:
        with self._connect() as db:
            row = db.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if row is None:
            raise SessionStoreError("Session not found; use /sessions to see available IDs")
        if row["working_dir"] != workspace_key(working_dir):
            raise SessionStoreError("Session belongs to a different working directory")
        if row["schema_version"] != SCHEMA_VERSION:
            raise SessionStoreError("Unsupported session format version")
        try:
            state = SessionState.from_dict(json.loads(row["state_json"]))
            if type(row["revision"]) is not int or row["revision"] < 1:
                raise ValueError("Invalid session revision")
        except (ValueError, TypeError) as exc:
            raise SessionStoreError(f"Invalid session snapshot: {exc}") from exc
        return SessionRecord(
            row["id"], row["title"], row["working_dir"], row["model"],
            row["created_at"], row["updated_at"], row["revision"], state,
        )

    def save(
        self, session_id: str, state: SessionState, working_dir: Path,
        model: str, expected_revision: int = 0,
    ) -> SessionRecord:
        try:
            state = SessionState.from_dict(state.to_dict())
            payload = json.dumps(state.to_dict(), ensure_ascii=False, allow_nan=False)
        except (ValueError, TypeError) as exc:
            raise SessionStoreError(f"Cannot save invalid state: {exc}") from exc
        directory = workspace_key(working_dir)
        title = "Empty conversation"
        if state.messages:
            content = state.messages[0]["content"]
            if isinstance(content, list):
                content = " ".join(b.get("text", "") for b in content)
            title = " ".join(content.split())[:80] or "Conversation"
        with self._connect() as db, db:
            db.execute("BEGIN IMMEDIATE")
            old = db.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
            revision = old["revision"] if old else 0
            if revision != expected_revision:
                raise SessionStoreError("Session changed in another process; refusing to overwrite")
            if old and (old["working_dir"] != directory or old["schema_version"] != SCHEMA_VERSION):
                raise SessionStoreError("Session directory or format version mismatch")
            now = datetime.now(UTC).isoformat(timespec="microseconds")
            created = old["created_at"] if old else now
            if old and state.messages and old["title"] != "Empty conversation":
                title = old["title"]
            db.execute(
                "INSERT OR REPLACE INTO sessions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (session_id, title, directory, model, created, now,
                 SCHEMA_VERSION, revision + 1, payload),
            )
        return SessionRecord(session_id, title, directory, model, created, now, revision + 1, state)
