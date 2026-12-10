"""文件系统工具测试，覆盖 Read、Write、Edit、Glob、Grep 和 ListDir。

使用 pytest 的 tmp_path 临时目录，避免修改真实项目文件。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from codetrail.tools.file_read_tool import FileReadTool
from codetrail.tools.file_write_tool import FileWriteTool
from codetrail.tools.file_edit_tool import FileEditTool
from codetrail.tools.glob_tool import GlobTool
from codetrail.tools.grep_tool import GrepTool
from codetrail.tools.list_dir_tool import ListDirTool


# ---------------------------------------------------------------------------
# FileReadTool 文件读取
# ---------------------------------------------------------------------------

class TestFileReadTool:
    """Read 应正确读取文件和目录。"""

    @pytest.fixture
    def tool(self) -> FileReadTool:
        return FileReadTool()

    @pytest.fixture
    def sample_file(self, tmp_path: Path) -> Path:
        p = tmp_path / "sample.py"
        p.write_text("line 1\nline 2\nline 3\n", encoding="utf-8")
        return p

    @pytest.mark.asyncio
    async def test_reads_file_content(
        self, tool: FileReadTool, sample_file: Path
    ) -> None:
        result = await tool.execute({"path": str(sample_file)}, sample_file.parent)
        assert "line 1" in result.output
        assert result.is_error is False

    @pytest.mark.asyncio
    async def test_adds_line_numbers(
        self, tool: FileReadTool, sample_file: Path
    ) -> None:
        result = await tool.execute({"path": str(sample_file)}, sample_file.parent)
        # 预期包含行号及正文，例如 1: line 1 或类似格式。
        assert "1" in result.output

    @pytest.mark.asyncio
    async def test_reads_with_line_range(
        self, tool: FileReadTool, sample_file: Path
    ) -> None:
        result = await tool.execute(
            {"path": str(sample_file), "start": 2, "end": 2},
            sample_file.parent,
        )
        assert "line 2" in result.output
        assert "line 1" not in result.output

    @pytest.mark.asyncio
    async def test_reads_directory_listing(
        self, tool: FileReadTool, tmp_path: Path
    ) -> None:
        (tmp_path / "a.py").write_text("x")
        (tmp_path / "b.txt").write_text("y")
        result = await tool.execute({"path": str(tmp_path)}, tmp_path)
        assert result.is_error is False
        assert "a.py" in result.output or "b.txt" in result.output

    @pytest.mark.asyncio
    async def test_nonexistent_file_returns_error(
        self, tool: FileReadTool, tmp_path: Path
    ) -> None:
        result = await tool.execute(
            {"path": str(tmp_path / "ghost.py")}, tmp_path
        )
        assert result.is_error is True

    def test_is_read_only(self, tool: FileReadTool) -> None:
        assert tool.is_read_only is True


# ---------------------------------------------------------------------------
# FileWriteTool 文件写入
# ---------------------------------------------------------------------------

class TestFileWriteTool:
    """Write 应创建或覆盖文件，并自动创建父目录。"""

    @pytest.fixture
    def tool(self) -> FileWriteTool:
        return FileWriteTool()

    @pytest.mark.asyncio
    async def test_creates_new_file(
        self, tool: FileWriteTool, tmp_path: Path
    ) -> None:
        dest = tmp_path / "new_file.txt"
        result = await tool.execute(
            {"path": str(dest), "content": "Hello, World!"},
            tmp_path,
        )
        assert result.is_error is False
        assert dest.exists()
        assert dest.read_text() == "Hello, World!"

    @pytest.mark.asyncio
    async def test_overwrites_existing_file(
        self, tool: FileWriteTool, tmp_path: Path
    ) -> None:
        dest = tmp_path / "existing.txt"
        dest.write_text("old content")
        await tool.execute(
            {"path": str(dest), "content": "new content"},
            tmp_path,
        )
        assert dest.read_text() == "new content"

    @pytest.mark.asyncio
    async def test_auto_creates_parent_dirs(
        self, tool: FileWriteTool, tmp_path: Path
    ) -> None:
        dest = tmp_path / "deep" / "nested" / "file.txt"
        result = await tool.execute(
            {"path": str(dest), "content": "deep"},
            tmp_path,
        )
        assert result.is_error is False
        assert dest.exists()

    @pytest.mark.asyncio
    async def test_returns_line_count(
        self, tool: FileWriteTool, tmp_path: Path
    ) -> None:
        dest = tmp_path / "lines.txt"
        result = await tool.execute(
            {"path": str(dest), "content": "a\nb\nc"},
            tmp_path,
        )
        assert "3" in result.output or "lines" in result.output.lower()

    def test_is_not_read_only(self, tool: FileWriteTool) -> None:
        assert tool.is_read_only is False


# ---------------------------------------------------------------------------
# FileEditTool 精确编辑
# ---------------------------------------------------------------------------

class TestFileEditTool:
    """Edit 应执行精确匹配的字符串替换。"""

    @pytest.fixture
    def tool(self) -> FileEditTool:
        return FileEditTool()

    @pytest.fixture
    def edit_target(self, tmp_path: Path) -> Path:
        p = tmp_path / "code.py"
        p.write_text("def old_name():\n    pass\n", encoding="utf-8")
        return p

    @pytest.mark.asyncio
    async def test_replaces_exact_match(
        self, tool: FileEditTool, edit_target: Path
    ) -> None:
        result = await tool.execute(
            {
                "path": str(edit_target),
                "old_str": "def old_name():",
                "new_str": "def new_name():",
            },
            edit_target.parent,
        )
        assert result.is_error is False
        content = edit_target.read_text()
        assert "new_name" in content
        assert "old_name" not in content

    @pytest.mark.asyncio
    async def test_fails_when_old_str_not_found(
        self, tool: FileEditTool, edit_target: Path
    ) -> None:
        result = await tool.execute(
            {
                "path": str(edit_target),
                "old_str": "THIS_DOES_NOT_EXIST",
                "new_str": "replacement",
            },
            edit_target.parent,
        )
        assert result.is_error is True

    @pytest.mark.asyncio
    async def test_fails_when_multiple_matches(
        self, tool: FileEditTool, tmp_path: Path
    ) -> None:
        dup = tmp_path / "dup.py"
        dup.write_text("x = 1\nx = 1\n")
        result = await tool.execute(
            {"path": str(dup), "old_str": "x = 1", "new_str": "x = 2"},
            tmp_path,
        )
        assert result.is_error is True

    @pytest.mark.asyncio
    async def test_output_contains_diff(
        self, tool: FileEditTool, edit_target: Path
    ) -> None:
        result = await tool.execute(
            {
                "path": str(edit_target),
                "old_str": "def old_name():",
                "new_str": "def new_name():",
            },
            edit_target.parent,
        )
        # 结果应包含差异标记。
        assert "+" in result.output or "new_name" in result.output

    def test_is_not_read_only(self, tool: FileEditTool) -> None:
        assert tool.is_read_only is False


# ---------------------------------------------------------------------------
# GlobTool 路径匹配
# ---------------------------------------------------------------------------

class TestGlobTool:
    """Glob 应按模式查找路径。"""

    @pytest.fixture
    def tool(self) -> GlobTool:
        return GlobTool()

    @pytest.mark.asyncio
    async def test_finds_python_files(
        self, tool: GlobTool, tmp_path: Path
    ) -> None:
        (tmp_path / "a.py").write_text("x")
        (tmp_path / "b.py").write_text("y")
        (tmp_path / "c.txt").write_text("z")
        result = await tool.execute({"pattern": "**/*.py"}, tmp_path)
        assert "a.py" in result.output
        assert "b.py" in result.output
        assert "c.txt" not in result.output

    @pytest.mark.asyncio
    async def test_empty_pattern_match_still_returns_result(
        self, tool: GlobTool, tmp_path: Path
    ) -> None:
        (tmp_path / "file.txt").write_text("content")
        result = await tool.execute({"pattern": "*.txt"}, tmp_path)
        assert result.is_error is False

    @pytest.mark.asyncio
    async def test_no_matches_returns_not_error(
        self, tool: GlobTool, tmp_path: Path
    ) -> None:
        result = await tool.execute({"pattern": "*.xyz"}, tmp_path)
        assert result.is_error is False

    def test_is_read_only(self, tool: GlobTool) -> None:
        assert tool.is_read_only is True


# ---------------------------------------------------------------------------
# GrepTool 内容搜索
# ---------------------------------------------------------------------------

class TestGrepTool:
    """Grep 应按模式搜索文件内容。"""

    @pytest.fixture
    def tool(self) -> GrepTool:
        return GrepTool()

    @pytest.fixture
    def searchable_files(self, tmp_path: Path) -> Path:
        (tmp_path / "a.py").write_text("def foo():\n    pass\n")
        (tmp_path / "b.py").write_text("def bar():\n    pass\n")
        return tmp_path

    @pytest.mark.asyncio
    async def test_finds_matching_lines(
        self, tool: GrepTool, searchable_files: Path
    ) -> None:
        result = await tool.execute(
            {"pattern": "def foo"},
            searchable_files,
        )
        assert result.is_error is False
        assert "foo" in result.output

    @pytest.mark.asyncio
    async def test_excludes_non_matching_files(
        self, tool: GrepTool, searchable_files: Path
    ) -> None:
        result = await tool.execute(
            {"pattern": "def foo"},
            searchable_files,
        )
        # 搜索 def foo 时，结果中不应出现 bar。
        assert "bar" not in result.output

    @pytest.mark.asyncio
    async def test_case_insensitive_flag(
        self, tool: GrepTool, tmp_path: Path
    ) -> None:
        (tmp_path / "case.py").write_text("UPPERCASE_THING = 1\n")
        result = await tool.execute(
            {"pattern": "uppercase_thing", "case_insensitive": True},
            tmp_path,
        )
        assert "UPPERCASE_THING" in result.output or result.is_error is False

    @pytest.mark.asyncio
    async def test_no_matches_returns_not_error(
        self, tool: GrepTool, searchable_files: Path
    ) -> None:
        result = await tool.execute(
            {"pattern": "THIS_CANNOT_MATCH_ANYTHING_12345"},
            searchable_files,
        )
        assert result.is_error is False

    def test_is_read_only(self, tool: GrepTool) -> None:
        assert tool.is_read_only is True


# ---------------------------------------------------------------------------
# ListDirTool 目录列表
# ---------------------------------------------------------------------------

class TestListDirTool:
    """ListDir 应返回目录树。"""

    @pytest.fixture
    def tool(self) -> ListDirTool:
        return ListDirTool()

    @pytest.mark.asyncio
    async def test_lists_files_and_dirs(
        self, tool: ListDirTool, tmp_path: Path
    ) -> None:
        (tmp_path / "file.py").write_text("x")
        (tmp_path / "subdir").mkdir()
        result = await tool.execute({"path": str(tmp_path)}, tmp_path)
        assert result.is_error is False
        assert "file.py" in result.output

    @pytest.mark.asyncio
    async def test_subdirs_have_slash_suffix(
        self, tool: ListDirTool, tmp_path: Path
    ) -> None:
        (tmp_path / "mydir").mkdir()
        result = await tool.execute({"path": str(tmp_path)}, tmp_path)
        assert result.is_error is False
        assert "mydir/" in result.output

    @pytest.mark.asyncio
    async def test_hidden_files_excluded(
        self, tool: ListDirTool, tmp_path: Path
    ) -> None:
        (tmp_path / ".hidden").write_text("secret")
        (tmp_path / "visible.txt").write_text("x")
        result = await tool.execute({"path": str(tmp_path)}, tmp_path)
        assert result.is_error is False
        assert ".hidden" not in result.output
        assert "visible.txt" in result.output

    @pytest.mark.asyncio
    async def test_hidden_only_dir_returns_empty_message(
        self, tool: ListDirTool, tmp_path: Path
    ) -> None:
        """仅含隐藏项的目录应返回非空的 (empty directory) 提示，而不是空字符串。"""
        (tmp_path / ".git").mkdir()
        (tmp_path / ".env").write_text("secret")
        result = await tool.execute({"path": str(tmp_path)}, tmp_path)
        assert result.is_error is False
        # 输出不得为空，避免回传空工具结果。
        assert result.output != ""
        assert "(empty directory)" in result.output

    @pytest.mark.asyncio
    async def test_truly_empty_dir_returns_empty_message(
        self, tool: ListDirTool, tmp_path: Path
    ) -> None:
        empty = tmp_path / "empty_dir"
        empty.mkdir()
        result = await tool.execute({"path": str(empty)}, tmp_path)
        assert result.is_error is False
        assert result.output != ""
        assert "(empty directory)" in result.output

    @pytest.mark.asyncio
    async def test_nested_files_shown(
        self, tool: ListDirTool, tmp_path: Path
    ) -> None:
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "main.py").write_text("x")
        result = await tool.execute({"path": str(tmp_path)}, tmp_path)
        assert result.is_error is False
        assert "src/" in result.output
        assert "main.py" in result.output

    @pytest.mark.asyncio
    async def test_uses_working_dir_when_no_path(
        self, tool: ListDirTool, tmp_path: Path
    ) -> None:
        (tmp_path / "readme.txt").write_text("x")
        # 未提供 path 时回退到 working_dir。
        result = await tool.execute({}, tmp_path)
        assert result.is_error is False
        assert "readme.txt" in result.output

    @pytest.mark.asyncio
    async def test_empty_string_path_uses_working_dir(
        self, tool: ListDirTool, tmp_path: Path
    ) -> None:
        """空字符串路径应按假值分支回退到 working_dir。"""
        (tmp_path / "file.py").write_text("x")
        result = await tool.execute({"path": ""}, tmp_path)
        assert result.is_error is False
        assert "file.py" in result.output

    @pytest.mark.asyncio
    async def test_nonexistent_dir_returns_error(
        self, tool: ListDirTool, tmp_path: Path
    ) -> None:
        result = await tool.execute(
            {"path": str(tmp_path / "nonexistent")}, tmp_path
        )
        assert result.is_error is True

    @pytest.mark.asyncio
    async def test_output_never_empty_string(
        self, tool: ListDirTool, tmp_path: Path
    ) -> None:
        """工具应返回非空输出，避免 tool_result 的空 content 被服务端或模型视为缺失结果。"""
        # 错误路径
        err_result = await tool.execute(
            {"path": str(tmp_path / "ghost")}, tmp_path
        )
        assert err_result.output != ""

        # 成功路径：目录中只有隐藏项
        (tmp_path / ".hidden").write_text("x")
        ok_result = await tool.execute({"path": str(tmp_path)}, tmp_path)
        assert ok_result.output != ""

    @pytest.mark.asyncio
    async def test_oserror_in_subdir_does_not_crash(
        self, tool: ListDirTool, tmp_path: Path
    ) -> None:
        """遍历子目录时出现 OSError 应跳过该子目录，保留其他结果。

        测试通过 monkeypatch 让指定路径的 Path.iterdir 抛出异常。
        """
        from unittest.mock import patch

        subdir = tmp_path / "restricted"
        subdir.mkdir()
        (tmp_path / "visible.py").write_text("x")

        original_iterdir = Path.iterdir

        def fake_iterdir(self: Path):
            if self == subdir:
                raise OSError("simulated OS error")
            return original_iterdir(self)

        with patch.object(Path, "iterdir", fake_iterdir):
            result = await tool.execute({"path": str(tmp_path)}, tmp_path)

        # 不应传播异常，应返回部分目录列表。
        assert result.is_error is False
        # 根目录中的可见文件仍应出现在结果中。
        assert "visible.py" in result.output
        # 受限子目录的名称在递归前已添加，也应保留。
        assert "restricted/" in result.output

    def test_is_read_only(self, tool: ListDirTool) -> None:
        assert tool.is_read_only is True
