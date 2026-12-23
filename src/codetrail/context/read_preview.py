"""为 Read 添加行号，识别完整的读取范围，并在结果过长时标出省略的行。"""

import json
import re

from codetrail.utils import MAX_RESULT_CHARS

_HEADER = re.compile(r"\[Read: (\d+) lines; range (\d+)-(\d+)\]")


def format_read(lines: list[str], path: str, start: int, end: int) -> str:
    """返回指定区间的带行号文本，过长时保留区间首尾并提示如何补读。"""
    first = max(1, start)
    last = len(lines) if end == -1 else min(end, len(lines))
    if first > last:
        return ""

    text = "\n".join(f"{i:>5}. {lines[i - 1]}" for i in range(first, last + 1))
    # 部分读取时，末行行号不能代表文件总行数，后续缩短预览也需要这两个数字。
    if first != 1 or last != len(lines):
        text = f"[Read: {len(lines)} lines; range {first}-{last}]\n{text}"
    return preview_read(text, path, MAX_RESULT_CHARS)


def complete_read(text: str) -> tuple[int, int, list[str]] | None:
    """从 Read 的实际结果取出文件总行数、起始行和逐行正文，跳过目录和不完整的预览。"""
    lines = text.split("\n")
    if header := _HEADER.fullmatch(lines[0]):
        total, first, last = map(int, header.groups())
        lines = lines[1:]
        if not 1 <= first <= last <= total or len(lines) != last - first + 1:
            return None
    else:
        total, first = len(lines), 1
    # 截断提示没有行号。逐行核对也可以排除旧版截断结果和非文本返回值。
    if not all(line.startswith(f"{i:>5}. ") for i, line in enumerate(lines, first)):
        return None
    return total, first, lines


def preview_read(text: str, path: str, limit: int) -> str:
    """返回只含首尾的文件预览，缺失范围按原始行号计算。无法识别的结果返回空串。

    只使用这次工具调用留下的内容。构造请求时文件可能已经改过，不能重新打开它。
    """
    if len(text) <= limit:
        return text
    if match := _HEADER.match(text):
        header = match[0]
        first, last = int(match[2]), int(match[3])
        body = text[match.end() + 1:]
    else:
        # 整个文件都放得下时，Read 只返回带行号的原文。目录和旧版截断结果另走通用预览。
        tail = re.match(r" *(\d+)\. ", text[text.rfind("\n") + 1:])
        if not text.startswith("    1. ") or not tail:
            return ""
        first, last = 1, int(tail[1])
        header = f"[Read: {last} lines; range 1-{last}]"
        body = text

    # 文件正文的每一行都有行号，只有上次生成的省略提示会以换行加方括号开头。
    left, gap, rest = body.partition("\n[...")
    right = rest.partition("\n")[2] if gap else body
    name = json.dumps(path, ensure_ascii=False)
    target = name if path and len(name) <= 64 else "the same file"
    hint = f"Read {target} with start/end for a smaller range (current file)"
    if first == last:
        hint = "a single line cannot be split with start/end"

    # 先按最长行号预留提示空间，首尾尽量按完整行截取。一个边界行都放不下才展示片段。
    marker = f"\n[... lines {last}-{last} not fully shown; {hint} ...]\n"
    width = (limit - len(header) - 1 - len(marker)) // 2
    if width <= 0:
        return ""
    head = left[:width]
    tail_text = right[-width:]
    if len(left) > width and "\n" in head:
        head = head.rsplit("\n", 1)[0]
    if len(right) > width and "\n" in tail_text:
        tail_text = tail_text.split("\n", 1)[1]

    head_partial = len(head) < len(left) and left[len(head)] != "\n"
    tail_partial = len(tail_text) < len(right) and right[-len(tail_text) - 1] != "\n"
    # 边界行只显示了一部分时，它也在需要补读的范围内。
    lo = first if head_partial else first + head.count("\n") + 1
    hi = last if tail_partial else last - tail_text.count("\n") - 1
    if first == last:
        missing = f"line {first} partially shown"
    elif head_partial or tail_partial:
        missing = f"lines {lo}-{hi} not fully shown"
    else:
        missing = f"omitted lines {lo}-{hi}"
    return f"{header}\n{head}\n[... {missing}; {hint} ...]\n{tail_text}"
