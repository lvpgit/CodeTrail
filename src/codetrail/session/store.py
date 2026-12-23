"""SQLite 会话快照存储。每个会话仅保存最新状态，事务失败时保留原记录。"""

import json
import os
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from codetrail.session.state import SessionState

SCHEMA_VERSION = 4
SUPPORTED_VERSIONS = (1, 2, 3, SCHEMA_VERSION)


def workspace_key(path: Path) -> str:
    """把目录路径转成可比较的字符串，用来判断会话是否属于当前项目。

    解析绝对路径和符号链接，Windows 下再统一大小写，避免同一目录被当成不同项目。
    """
    return os.path.normcase(str(path.resolve()))


class SessionStoreError(Exception):
    """存储不可用、数据损坏、目录不匹配或并发写入冲突。"""


@dataclass(frozen=True)
class SessionRecord:
    """数据库中的一条会话记录，包含状态数据、所属目录、保存时间和写入版本。"""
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
        """记住数据库文件位置；此时不打开或创建文件。"""
        self.path = path

    @contextmanager
    def _connect(self):
        """打开数据库并准备 sessions 表，供 with 语句内的查询或写入使用。

        目录和表不存在时创建，离开 with 时关闭连接。
        文件或 SQLite 错误统一转成 SessionStoreError；写入事务由 save() 控制。
        """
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
        """列出指定工作目录的会话，最近保存的排在前面。

        返回 ID、标题、模型名和更新时间，不读取完整消息；没有会话时返回空列表。
        """
        with self._connect() as db:
            rows = db.execute(
                "SELECT id, title, model, updated_at FROM sessions WHERE working_dir = ? "
                "ORDER BY updated_at DESC, id DESC", (workspace_key(working_dir),),
            ).fetchall()
        return [dict(row) for row in rows]

    def latest(self, working_dir: Path) -> SessionRecord | None:
        """读取指定目录最近保存的一条会话；没有记录时返回 None。

        最新记录损坏时向调用方报错，不自动改用更早记录。
        """
        rows = self.list_sessions(working_dir)
        return self.load(rows[0]["id"], working_dir) if rows else None

    def load(self, session_id: str, working_dir: Path) -> SessionRecord:
        """从数据库读取指定 ID 的会话，检查后返回 SessionRecord。

        检查会话是否存在、是否属于 working_dir、格式版本和状态数据是否有效。
        不符合要求时抛出 SessionStoreError；本方法不改变 Agent 内存中的会话。
        """
        with self._connect() as db:
            row = db.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if row is None:
            raise SessionStoreError("Session not found; use /sessions to see available IDs")
        if row["working_dir"] != workspace_key(working_dir):
            raise SessionStoreError("Session belongs to a different working directory")
        if row["schema_version"] not in SUPPORTED_VERSIONS:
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
        """将 state 保存为该会话的最新快照，并返回保存后的记录。

        新会话使用 expected_revision=0；更新时传入上次读到或保存成功的 revision。
        如果数据库版本已被其他终端更新，拒绝覆盖并抛出 SessionStoreError。
        数据先校验再写入，写入失败时事务回滚；成功后 revision 加一。
        同一个 session_id 只保留最新状态，不追加历史备份，也不修改传入的 state。
        """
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
            if old and (
                old["working_dir"] != directory or old["schema_version"] not in SUPPORTED_VERSIONS
            ):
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
