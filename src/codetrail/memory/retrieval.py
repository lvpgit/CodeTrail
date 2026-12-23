"""对当前目录的小规模记忆做关键词检索，按整条记录控制注入量。"""

import json
import re

from codetrail.memory.store import Memory, MemoryStoreError
from codetrail.session.tracing import annotate


def retrieve(items: list[Memory], query: str, *, automatic: bool = False) -> list[Memory]:
    """按和query的相关程度从高到低返回 Memory 列表。它比的是关键词命中次数，不是语义相似度。
    自动模式优先常驻项，其余按命中数排序。主动搜索还支持搜正文和类别。

    输入按更新时间从新到旧排列，同分沿用该顺序。中文关键词可在句子中直接命中，
    英文单词按字母数字边界判断，避免将 go 匹配到 google。
    """
    if not isinstance(query, str) or not query.strip():
        if not automatic:
            raise MemoryStoreError("Enter a non-empty memory search query.")
        query = ""
    query = query.strip().casefold()
    ranked = []
    for item in items:
        terms = {item.key, *item.keywords}
        hits = 0
        for term in terms:
            if term.isascii():
                if re.search(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])", query):
                    hits += 1
            elif term in query:
                hits += 1
        if not automatic and any(
            query in field.casefold() for field in (*terms, item.content, item.category)
        ):
            hits += 1
        pinned = automatic and item.pinned
        if pinned or hits:
            ranked.append(((pinned, hits), item))
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in ranked]


def format_memories(
    items: list[Memory], *, limit: int, budget: int, prefix: str,
) -> str:
    """按优先级逐条试放，计入标题和 JSON 转义。放不下的整条跳过，继续试短记录。"""
    if budget <= 0 or limit <= 0:
        annotate(selected=0)
        return ""
    selected = []
    result = ""
    for item in items:
        entry = item.reference()
        candidate = prefix + json.dumps(
            [*selected, entry], ensure_ascii=False, separators=(",", ":"),
        )
        # 按 estimate_context 的 UTF-8 字节数 / 3 计算追加字符串的开销。
        # 去掉两端引号，保留内容作为 JSON 字符串时的转义开销。
        size = len(json.dumps(candidate, ensure_ascii=False).encode("utf-8")) - 2
        if size > budget * 3:
            continue
        selected.append(entry)
        result = candidate
        if len(selected) >= limit:
            break
    annotate(selected=len(selected))
    return result
