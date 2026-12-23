"""按工作目录保存用户确认的长期记忆，与会话快照各自提交。"""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from codetrail.session.store import workspace_key


class MemoryStoreError(ValueError):
    """记忆参数无效、数据库不可用或待修改的记录已经变化。"""


def _text(value: str, field: str, limit: int) -> str:
    """拒绝空值和终端控制字符，确认面板中展示的内容就是最终保存的内容。"""
    if not isinstance(value, str) or not 0 < len(value.strip()) <= limit:
        raise MemoryStoreError(f"{field} must contain 1–{limit} characters.")
    value = value.strip()
    if not value.isprintable():
        raise MemoryStoreError(f"{field} must be printable single-line text.")
    return value


def normalize_key(key: str) -> str:
    key = _text(key, "key", 64).casefold()
    if not re.fullmatch(r"[\w.-]{1,64}", key):
        raise MemoryStoreError("Use letters, numbers, underscores, dots or hyphens for key.")
    return key


@dataclass(frozen=True)
class Memory:
    """一条待确认或已保存的记忆。新建时 id 为空，更新时保留原记录的版本信息。"""

    key: str
    content: str
    category: str = "general"
    keywords: tuple[str, ...] = ()
    pinned: bool = False
    id: int | None = None
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        """dataclass 生成的 __init__ 结束后自动调用：校验并规范化字段。对象已冻结，只能用 object.__setattr__ 写回。"""
        if type(self.pinned) is not bool:
            raise MemoryStoreError("pinned must be true or false.")
        if not isinstance(self.keywords, (list, tuple)) or len(self.keywords) > 12:
            raise MemoryStoreError("keywords must be a list of up to 12 strings.")
        tags = dict.fromkeys(_text(tag, "keyword", 64).casefold() for tag in self.keywords)
        object.__setattr__(self, "keywords", tuple(tags))
        object.__setattr__(self, "key", normalize_key(self.key))
        object.__setattr__(self, "category", _text(self.category, "category", 64))
        object.__setattr__(self, "content", _text(self.content, "content", 2000))

    def reference(self) -> dict:
        """自动召回只发送正文和识别它所需的信息，省去时间、目录和匹配用的标签。"""
        return {"key": self.key, "category": self.category, "content": self.content}


class MemoryStore:
    """实例绑定一个工作目录。所有查询、更新和删除都在 SQL 中限定该目录。"""

    def __init__(self, path: Path, working_dir: Path):
        self.path = path
        self.workspace = workspace_key(working_dir)

    @contextmanager
    def _connect(self, *, write: bool = False):
        """首次确认写入时建表。只读模式下，旧版数据库或空项目无需迁移。"""
        try:
            if write:
                self.path.parent.mkdir(parents=True, exist_ok=True)
            elif not self.path.exists():
                yield None
                return
            uri = self.path.absolute().as_uri() + ("?mode=rwc" if write else "?mode=ro")
            with closing(sqlite3.connect(uri, uri=True, timeout=1)) as db, db:
                db.row_factory = sqlite3.Row
                if write:
                    db.execute("""
                        CREATE TABLE IF NOT EXISTS memories (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            working_dir TEXT NOT NULL, key TEXT NOT NULL,
                            content TEXT NOT NULL, category TEXT NOT NULL,
                            keywords TEXT NOT NULL, pinned INTEGER NOT NULL,
                            created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                            UNIQUE(working_dir, key)
                        )
                    """)
                elif not db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memories'"
                ).fetchone():
                    yield None
                    return
                yield db
        except sqlite3.IntegrityError as exc:
            raise MemoryStoreError("Key already exists. Refresh /memory before updating.") from exc
        except (OSError, sqlite3.Error) as exc:
            raise MemoryStoreError("Memory database unavailable.") from exc

    @staticmethod
    def _decode(row: sqlite3.Row) -> Memory:
        try:
            if row["pinned"] not in (0, 1):
                raise ValueError
            return Memory(
                id=row["id"], key=row["key"], content=row["content"], category=row["category"],
                keywords=json.loads(row["keywords"]), pinned=bool(row["pinned"]),
                created_at=row["created_at"], updated_at=row["updated_at"],
            )
        except (ValueError, TypeError, IndexError) as exc:
            raise MemoryStoreError("Invalid record in memory database.") from exc

    def list_all(self) -> list[Memory]:
        """同分时优先最近修改的记忆，固定 ID 排序让结果可重复。"""
        with self._connect() as db:
            if db is None:
                return []
            rows = db.execute(
                "SELECT * FROM memories WHERE working_dir=? ORDER BY updated_at DESC, id DESC",
                (self.workspace,),
            )
            return [self._decode(row) for row in rows]

    def get(self, identifier: int | str) -> Memory | None:
        """命令按数字 ID 修改，模型按稳定的 key 查找需要更新的记录。"""
        if isinstance(identifier, str):
            identifier = normalize_key(identifier)
            column = "key"
        else:
            if type(identifier) is not int or not 0 < identifier < 2**63:
                raise MemoryStoreError("Invalid memory ID.")
            column = "id"
        with self._connect() as db:
            if db is None:
                return None
            row = db.execute(
                f"SELECT * FROM memories WHERE working_dir=? AND {column}=?",
                (self.workspace, identifier),
            ).fetchone()
            return self._decode(row) if row else None

    def save(self, item: Memory) -> Memory:
        """按确认时的版本写入，避免用户确认期间另一个终端的修改被覆盖。"""
        now = datetime.now(UTC).isoformat(timespec="microseconds")
        values = (
            item.content, item.category, json.dumps(item.keywords, ensure_ascii=False),
            int(item.pinned), now, self.workspace, item.key,
        )
        with self._connect(write=True) as db:
            if item.id is None:
                cursor = db.execute(
                    """INSERT INTO memories
                       (content, category, keywords, pinned, updated_at,
                        working_dir, key, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (*values, now),
                )
                return replace(item, id=cursor.lastrowid, created_at=now, updated_at=now)
            cursor = db.execute(
                """UPDATE memories SET content=?, category=?, keywords=?, pinned=?, updated_at=?
                   WHERE working_dir=? AND key=? AND id=? AND updated_at=?""",
                (*values, item.id, item.updated_at),
            )
            if cursor.rowcount != 1:
                raise MemoryStoreError("Memory changed or deleted. Refresh /memory and retry.")
            return replace(item, updated_at=now)

    def delete(self, item: Memory) -> None:
        """只删除指定版本的记忆，保留会话快照及其他项目的记录。"""
        with self._connect(write=True) as db:
            cursor = db.execute(
                "DELETE FROM memories WHERE working_dir=? AND id=? AND key=? AND updated_at=?",
                (self.workspace, item.id, item.key, item.updated_at),
            )
            if cursor.rowcount != 1:
                raise MemoryStoreError("Memory changed or deleted. Refresh /memory and retry.")
