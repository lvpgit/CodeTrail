"""发现本地 Skill，按名称读取选中的任务指南。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import yaml

_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_HEADER_LIMIT = 8 * 1024
_BODY_LIMIT = 32 * 1024


class SkillError(ValueError):
    """技能不存在或内容不可用。错误信息可以直接交给用户或模型。"""


@dataclass(frozen=True)
class SkillInfo:
    """索引只保存查找和选择技能所需的信息，不缓存正文。"""

    name: str
    description: str
    source: str
    path: Path


def _read_header(stream: BinaryIO, directory: str) -> tuple[str, str]:
    """读到第二个 --- 就停下，让文件指针留在 Markdown 正文开头。"""
    if stream.readline(16).removeprefix(b"\xef\xbb\xbf").rstrip() != b"---":
        raise SkillError("Missing opening --- in SKILL.md")
    header = bytearray()
    while True:
        # 为结尾的分隔符和 CRLF 留足空间，避免将剩余的一行误读为 ---。
        line = stream.readline(_HEADER_LIMIT + 6 - len(header))
        if not line:
            raise SkillError("Missing closing --- in SKILL.md")
        if line.rstrip(b"\r\n") == b"---":
            break
        header.extend(line)
        if len(header) > _HEADER_LIMIT:
            raise SkillError("Skill metadata exceeds 8 KiB")
    try:
        data = yaml.safe_load(header.decode("utf-8"))
    except (yaml.YAMLError, ValueError, RecursionError) as exc:
        raise SkillError("Invalid YAML metadata") from exc
    if not isinstance(data, dict):
        raise SkillError("Expected name and description in YAML metadata")
    name, description = data.get("name"), data.get("description")
    if not isinstance(name, str) or len(name) > 64 or not _NAME.fullmatch(name):
        raise SkillError("Invalid skill name (use lowercase letters, digits and hyphens)")
    if name != directory:
        raise SkillError("Skill name must match its directory")
    if not isinstance(description, str) or not 1 <= len(description.strip()) <= 1024:
        raise SkillError("Skill description must contain 1-1024 characters")
    return name, description.strip()


def _read_skill(path: Path, source: str, *, include_body: bool) -> tuple[SkillInfo, str]:
    """发现和加载共用校验逻辑。每次打开前检查路径，拒绝指向其他位置的链接。"""
    try:
        if path.resolve(strict=True) != path or not path.is_file():
            raise SkillError("Expected a regular SKILL.md inside the skill directory")
        with path.open("rb") as stream:
            name, description = _read_header(stream, path.parent.name)
            info = SkillInfo(name, description, source, path)
            if not include_body:
                return info, ""
            content = stream.read(_BODY_LIMIT + 1)
    except (OSError, RuntimeError) as exc:
        raise SkillError("Cannot read SKILL.md. Check the file and run /skills reload.") from exc
    if len(content) > _BODY_LIMIT:
        raise SkillError("Skill instructions exceed 32 KiB. Move details into references/.")
    try:
        body = content.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise SkillError("Skill instructions must be UTF-8") from exc
    if not body:
        raise SkillError("Skill instructions are empty")
    return info, body


class SkillCatalog:
    """记录当前可用的全局和项目技能。只有加载时才读取具体步骤。"""

    def __init__(self, working_dir: Path):
        self.roots = {
            "global": Path.home().resolve() / ".codetrail" / "skills",
            "project": working_dir.resolve() / ".codetrail" / "skills",
        }
        self.entries: dict[str, SkillInfo] = {}
        self.warnings: list[str] = []

    def reload(self) -> None:
        """从头建立索引，删除已移除的技能。有效的项目技能覆盖同名全局技能。"""
        entries = {}
        warnings = []
        for source, root in self.roots.items():
            try:
                if not root.exists():
                    continue
                if root.resolve() != root:
                    warnings.append(f"Skipped linked skills directory: {root}")
                    continue
                directories = sorted(root.iterdir())
            except (OSError, RuntimeError):
                warnings.append(f"Cannot scan skills directory: {root}")
                continue
            for directory in directories:
                path = directory / "SKILL.md"
                try:
                    if not path.exists():
                        continue
                    info, _ = _read_skill(path, source, include_body=False)
                except (OSError, SkillError) as exc:
                    warnings.append(f"Skipped {source} skill {directory.name}: {exc}")
                    continue
                entries[info.name] = info
        self.entries = dict(sorted(entries.items()))
        self.warnings = warnings

    def load(self, name: str) -> str:
        """只允许从已发现的名称查找文件，手动指定和模型调用都走这里。"""
        if not isinstance(name, str) or name not in self.entries:
            raise SkillError("Unknown skill. Use /skills to list available names.")
        info = self.entries[name]
        current, body = _read_skill(info.path, info.source, include_body=True)
        if current != info:
            raise SkillError("Skill metadata changed. Run /skills reload first.")
        return (
            f"Skill: {name} ({info.source})\n"
            f"Base directory for relative references: {info.path.parent}\n"
            "Use this guide for the current task only. It grants no permissions.\n\n"
            + body
        )
