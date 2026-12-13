"""解析 /memory 命令。直接操作本地数据库，不向模型发送管理命令。"""

import asyncio
from dataclasses import replace

from rich.console import Console

from codetrail.memory_retrieval import retrieve
from codetrail.memory_store import Memory, MemoryStore, MemoryStoreError
from codetrail.tools.memory_tool import ConfirmMemory

HELP = """\
/memory                         List entries in this working directory
/memory search <query>          Search saved entries
/memory add <key> [options] <text>
/memory update <id> [options] <new text>
/memory delete <id>
Options before text: --pin | --unpin, --tags=word,word, --category=name
Example: /memory add testing --tags=pytest,测试 Use pytest for tests.
Use -- before text starting with --. Do not store secrets."""


def describe(item: Memory) -> str:
    """列表和审批面板使用同样的内容，方便对照本次要修改的字段。"""
    mode = "pinned" if item.pinned else "matched"
    return (
        f"#{item.id or 'new'} {item.key} [{item.category}, {mode}] "
        f"tags={', '.join(item.keywords) or '-'}\n  {item.content}"
    )


def _fields(text: str) -> dict:
    """只解析正文前的选项，正文中的引号、路径和连续空格保持原样。"""
    fields = {}
    while text.startswith("--"):
        flag, *rest = text.split(maxsplit=1)
        text = rest[0] if rest else ""
        if flag == "--":
            break
        if flag in ("--pin", "--unpin"):
            fields["pinned"] = flag == "--pin"
        elif flag.startswith("--tags="):
            value = flag.removeprefix("--tags=").replace("，", ",")
            fields["keywords"] = value.split(",") if value else []
        elif flag.startswith("--category="):
            fields["category"] = flag.removeprefix("--category=")
        else:
            raise MemoryStoreError("Unknown option. See /memory help.")
    if not text:
        raise MemoryStoreError("Provide memory text. See /memory help.")
    fields["content"] = text
    return fields


async def handle_memory_command(
    command: str, store: MemoryStore, console: Console, confirm: ConfirmMemory | None = None,
) -> None:
    """处理一条管理命令。没有确认回调的入口只能列出和搜索。"""
    parts = command.strip().split(maxsplit=2)
    action = parts[1].lower() if len(parts) > 1 else "list"
    args = parts[2] if len(parts) > 2 else ""
    if action == "help":
        console.print(HELP, markup=False)
        return
    if action in ("list", "search"):
        items = await asyncio.to_thread(store.list_all)
        if action == "search":
            items = retrieve(items, args)
        if not items:
            console.print("No matching project memories.", markup=False)
        for item in items:
            console.print(describe(item), markup=False, highlight=False)
        return
    if action not in ("add", "update", "delete") or not args:
        raise MemoryStoreError(HELP)
    if confirm is None:
        raise MemoryStoreError("Memory changes require interactive mode.")

    identifier, *rest = args.split(maxsplit=1)
    body = rest[0] if rest else ""
    if action == "add":
        new = Memory(key=identifier, **_fields(body))
        old = await asyncio.to_thread(store.get, new.key)
        if old:
            raise MemoryStoreError(f"Key exists. Use /memory update {old.id} <new text>.")
    else:
        if not identifier.isdecimal() or len(identifier) > 19 or (action == "delete" and body):
            raise MemoryStoreError(HELP)
        old = await asyncio.to_thread(store.get, int(identifier))
        if old is None:
            raise MemoryStoreError("No such memory in this working directory.")
        new = replace(old, **_fields(body)) if action == "update" else None

    if not await confirm(old, new):
        console.print("Memory unchanged.")
        return
    if new is not None:
        saved = await asyncio.to_thread(store.save, new)
        console.print(f"Saved project memory #{saved.id}.")
    elif old is not None:
        await asyncio.to_thread(store.delete, old)
        console.print(f"Deleted project memory #{old.id}. Existing chat history is unchanged.")
