"""识别本轮用户明确提出的记忆请求，避免仅凭模型的文字判断写入成功。"""

import re

# 只匹配直接请求，避免把“你还记住了什么”“不要记住”等普通对话当成写操作。
_REQUEST = re.compile(
    r"^(?:(?:麻烦|请|帮我|请帮我)(?:你)?\s*)?(?:记住|记下|记到长期记忆|保存到长期记忆)"
    r"(?!了吗|了没|是什么意思)"
    r"|^(?:please\s+)?remember\b(?!\s+(?:when|how|what|who|why)\b)"
    r"|[，,。]\s*(?:请|请你|帮我)?记住(?:我的名字|我的姓名)?[。！! ]*$",
    re.IGNORECASE,
)
_TEMPORARY = re.compile(
    r"不要记|别记|不用记|不要保存|不保存|暂时|仅限|只在|本轮|这次对话|当前会话|本次会话|"
    r"this (?:chat|session|conversation) only",
    re.IGNORECASE,
)


def requests_memory_write(text: str) -> bool:
    """只检查用户原话。匹配后需核对工具结果，本身不代表用户已批准写入。"""
    text = text.strip()
    return bool(_REQUEST.search(text) and not _TEMPORARY.search(text))


_NAME = re.compile(
    r"(?:我的名字(?:是|叫|为)|我的姓名(?:是|叫|为)|我叫|my name is\s+)"
    r"\s*[：:]?\s*(?P<name>[\u3400-\u9fff·]{1,8}|[a-zA-Z][a-zA-Z' -]{0,49})",
    re.IGNORECASE,
)


def name_proposal(text: str) -> dict | None:
    """漏调工具时，只为明确、单独的姓名陈述生成草稿，绝不从模型回复或旧消息猜姓名。"""
    if not requests_memory_write(text):
        return None
    statement = _REQUEST.sub("", text.strip()).strip(" ，,：:。！!.")
    match = _NAME.fullmatch(statement)
    if not match or match["name"] in {"什么", "谁", "啥", "什么名字"}:
        return None
    return {
        "key": "user_name",
        "content": f"用户的名字是{match['name']}。",
        "category": "profile",
        "keywords": ["名字", "姓名", "称呼", "name"],
        "pinned": True,
    }


def unsaved_reply(text: str, status: str) -> str:
    """用程序核实的结果替代口头承诺，保留同一回复中的追问或其他任务答案。"""
    parts = re.split(r"(?<=[。！？!?\n])|(?<=\.)\s+", text.strip())
    remaining = "".join(
        part for part in parts
        if not re.search(
            r"记住|记下|记好|记牢|已.{0,6}(?:保存|写入|记录|存储|存入)|"
            r"\b(?:remember(?:ed)?|saved|stored|noted)\b", part, re.IGNORECASE,
        )
    ).strip()
    return f"{status}\n\n{remaining}" if remaining else status
