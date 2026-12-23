"""在主模型请求中省略已经用于定位文件的旧列表，保留实际读取的文件内容。"""

import json
import re
from collections.abc import Iterator
from pathlib import Path

from codetrail.context.history import validate_history
from codetrail.context.read_preview import complete_read

_MIN_SAVINGS_TOKENS = 64

# 只把这些表述当作保留信号。用户可能要对比、统计或重新选择候选文件。
_NEEDS_LIST = re.compile(
    r"候选|列表|目录树|列出|清单|文件名|所有文件|全部文件|哪些|哪几个|多少个?文件|"
    r"其他文件|其它文件|剩下的|其余|相比|比较|对比|逐个|每个文件|搜索结果|匹配项|"
    r"\b(?:list|candidates?|compare|alternatives?|other files|all files|how many|"
    r"search results|file names?|filenames?|directory tree|which files|what files)\b",
    re.IGNORECASE,
)


def _paths(call: dict, text: str, working_dir: Path) -> set[Path]:
    """从 Glob 的路径列表或 ListDir 的缩进树还原文件路径，不查询当前磁盘。"""
    if call["name"] == "Glob":
        # Glob 即使指定了子目录，也返回相对于工作目录的路径。
        return {working_dir / line for line in text.splitlines()}

    root = working_dir / (call["input"].get("path") or ".")
    parents = [root]
    files = set()
    for line in text.splitlines():
        name = line.lstrip(" ")
        indent = len(line) - len(name)
        depth = indent // 2
        if not name or indent % 2 or depth >= len(parents):
            return set()
        del parents[depth + 1:]
        path = parents[-1] / name
        if name.endswith("/"):
            parents.append(path)
        else:
            files.add(path)
    return files


def _used_listings(turn: list[dict], working_dir: Path) -> Iterator[tuple[int, int, str]]:
    """找出同一轮里先列目录、后成功读取唯一候选文件的结果，给出位置和替代说明。"""
    reads: set[Path] = set()
    # 逆序查看工具批次。先检查列表再登记本批 Read，同批并发不能证明先看过列表。
    for i in range(len(turn) - 1, 0, -1):
        result = turn[i]
        if result["role"] != "user" or not isinstance(result["content"], list):
            continue
        previous = turn[i - 1]["content"]
        if not isinstance(previous, list):
            continue
        calls = {b["id"]: b for b in previous if b["type"] == "tool_use"}
        batch = set()
        for j, block in enumerate(result["content"]):
            if block.get("type") != "tool_result" or block.get("is_error"):
                continue
            call = calls[block["tool_use_id"]]
            text = block["content"]
            if call["name"] == "Read":
                path = call["input"].get("path")
                if isinstance(path, str) and path and complete_read(text):
                    batch.add(working_dir / path)
            elif reads and call["name"] in ("Glob", "ListDir"):
                found = reads & _paths(call, text, working_dir)
                if len(found) != 1:
                    continue
                selected, = found
                if selected.is_relative_to(working_dir):
                    selected = selected.relative_to(working_dir)
                name = json.dumps(selected.as_posix(), ensure_ascii=False)
                note = (
                    f"[Listing omitted. Later read {name}. "
                    f"Repeat {call['name']} for current entries.]"
                )
                # 沿用每 3 字节约 1 Token 的估算，扣除说明文字后收益小的列表保留全文。
                if len(text.encode()) - len(note.encode()) >= 3 * _MIN_SAVINGS_TOKENS:
                    yield i, j, note
        reads.update(batch)


def prune_search_results(messages: list[dict], working_dir: Path) -> list[dict]:
    """为主请求缩短已结束交互中的定位列表，遇到用户追问候选项时重新使用原文。"""
    # 对没有查询的交互跳过逐行解析，长对话中常常只有一轮需要检查。
    listings = {
        i for i, m in enumerate(messages)
        if m["role"] == "assistant" and isinstance(m["content"], list)
        and any(b.get("name") in ("Glob", "ListDir") for b in m["content"])
    }
    if not listings:
        return messages
    starts = validate_history(messages)
    view = messages
    for n in range(len(starts) - 1, -1, -1):
        start = starts[n]
        query = messages[start]["content"]
        if not isinstance(query, str) or _NEEDS_LIST.search(query):
            break  # 这轮可能用到之前的列表，保留它和更早的记录。
        if n == len(starts) - 1 or listings.isdisjoint(range(start, starts[n + 1])):
            continue
        turn = messages[start:starts[n + 1]]
        last = turn[-1]
        if last["role"] != "assistant":
            continue
        for i, j, note in _used_listings(turn, working_dir):
            # 只复制需要改写的结果。工具 ID、同批其他结果和保存的会话都保持原样。
            if view is messages:
                view = messages.copy()
            if view[start + i] is turn[i]:
                view[start + i] = {**turn[i], "content": turn[i]["content"].copy()}
            block = turn[i]["content"][j]
            view[start + i]["content"][j] = {**block, "content": note}
    return view
