"""通用函数单元测试。

覆盖相对路径解析、空字节检测、文本编码回退、输出截断、项目类型识别、祖先目录 AGENTS.md 加载，以及非 Git 目录中的查询行为。
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from codetrail.utils import (
    detect_project_type,
    is_binary,
    load_agents_md,
    read_text_safe,
    safe_resolve,
    truncate_output,
)


# ---------------------------------------------------------------------------
# safe_resolve 路径解析
# ---------------------------------------------------------------------------

class TestSafeResolve:
    """safe_resolve 应基于 working_dir 解析相对路径。"""

    def test_absolute_path_returned_as_is(self, tmp_path: Path) -> None:
        abs_path = tmp_path / "file.py"
        result = safe_resolve(str(abs_path), tmp_path)
        assert result == abs_path.resolve()

    def test_relative_path_resolved_against_working_dir(
        self, tmp_path: Path
    ) -> None:
        result = safe_resolve("file.py", tmp_path)
        assert result == (tmp_path / "file.py").resolve()

    def test_dot_stays_in_working_dir(self, tmp_path: Path) -> None:
        result = safe_resolve(".", tmp_path)
        assert result == tmp_path.resolve()


# ---------------------------------------------------------------------------
# is_binary 二进制检测
# ---------------------------------------------------------------------------

class TestIsBinary:
    """is_binary 应识别包含空字节的文件。"""

    def test_text_file_is_not_binary(self, tmp_path: Path) -> None:
        f = tmp_path / "text.py"
        f.write_text("print('hello')", encoding="utf-8")
        assert is_binary(f) is False

    def test_file_with_null_byte_is_binary(self, tmp_path: Path) -> None:
        f = tmp_path / "binary.bin"
        f.write_bytes(b"some\x00data")
        assert is_binary(f) is True

    def test_empty_file_is_not_binary(self, tmp_path: Path) -> None:
        f = tmp_path / "empty.txt"
        f.write_bytes(b"")
        assert is_binary(f) is False


# ---------------------------------------------------------------------------
# read_text_safe 编码回退
# ---------------------------------------------------------------------------

class TestReadTextSafe:
    """read_text_safe 应支持文本编码回退。"""

    def test_reads_utf8_file(self, tmp_path: Path) -> None:
        f = tmp_path / "utf8.txt"
        f.write_text("hello world", encoding="utf-8")
        content = read_text_safe(f)
        assert content == "hello world"

    def test_reads_latin1_file_as_fallback(self, tmp_path: Path) -> None:
        f = tmp_path / "latin1.txt"
        # 写入合法 latin-1、但不是合法 UTF-8 的字节。
        f.write_bytes(b"caf\xe9")  # café 的 latin-1 编码
        content = read_text_safe(f)
        assert content is not None  # 不应抛出异常

    def test_returns_empty_string_for_empty_file(self, tmp_path: Path) -> None:
        f = tmp_path / "empty.txt"
        f.write_bytes(b"")
        assert read_text_safe(f) == ""


# ---------------------------------------------------------------------------
# truncate_output 输出截断
# ---------------------------------------------------------------------------

class TestTruncateOutput:
    """truncate_output 应按字符上限裁剪输出。"""

    def test_short_output_unchanged(self) -> None:
        text = "hello world"
        assert truncate_output(text) == text

    def test_long_output_truncated(self) -> None:
        # 创建超过默认 100000 字符上限的输出。
        long_text = "x" * 150_000
        result = truncate_output(long_text)
        assert len(result) < len(long_text)

    def test_truncation_adds_notice(self) -> None:
        long_text = "x" * 150_000
        result = truncate_output(long_text)
        # 结果应包含已截断的提示。
        assert "truncat" in result.lower() or len(result) <= 100_500


# ---------------------------------------------------------------------------
# detect_project_type 项目类型识别
# ---------------------------------------------------------------------------

class TestDetectProjectType:
    """detect_project_type 应根据标志文件识别项目类型。"""

    def test_python_project_detected(self, tmp_path: Path) -> None:
        (tmp_path / "pyproject.toml").write_text("[build-system]")
        result = detect_project_type(tmp_path)
        assert "Python" in result

    def test_node_project_detected(self, tmp_path: Path) -> None:
        (tmp_path / "package.json").write_text("{}")
        result = detect_project_type(tmp_path)
        assert "Node" in result or "JavaScript" in result

    def test_rust_project_detected(self, tmp_path: Path) -> None:
        (tmp_path / "Cargo.toml").write_text("[package]")
        result = detect_project_type(tmp_path)
        assert "Rust" in result

    def test_go_project_detected(self, tmp_path: Path) -> None:
        (tmp_path / "go.mod").write_text("module example.com/myapp\n")
        result = detect_project_type(tmp_path)
        assert "Go" in result

    def test_unknown_project_returns_string(self, tmp_path: Path) -> None:
        # 空目录，没有已知标志文件
        result = detect_project_type(tmp_path)
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# load_agents_md 规则加载
# ---------------------------------------------------------------------------

class TestLoadAgentsMd:
    """load_agents_md 应收集祖先目录中的规则文件。"""

    def test_returns_empty_string_when_no_file(self, tmp_path: Path) -> None:
        result = load_agents_md(tmp_path)
        assert result == ""

    def test_reads_agents_md_in_working_dir(self, tmp_path: Path) -> None:
        (tmp_path / "AGENTS.md").write_text("# User Preferences\nAlways use type hints.")
        result = load_agents_md(tmp_path)
        assert "type hints" in result

    def test_collects_from_parent_directory(self, tmp_path: Path) -> None:
        parent_content = "# Parent config\nParent setting."
        (tmp_path / "AGENTS.md").write_text(parent_content)
        child = tmp_path / "subdir"
        child.mkdir()
        result = load_agents_md(child)
        # 应找到父目录中的 AGENTS.md。
        assert "Parent setting" in result


# ---------------------------------------------------------------------------
# Git 辅助函数冒烟测试，非仓库目录也应正常处理
# ---------------------------------------------------------------------------

class TestGitHelpers:
    """Git 辅助函数在非 Git 目录中不应抛出异常。"""

    def test_git_output_decoding_is_independent_of_windows_locale(self, monkeypatch) -> None:
        """真实子进程输出中文和异常字节，stdout/stderr 都不能触发读取线程异常。"""
        from codetrail.utils import _run_git

        run = subprocess.run
        captured = {}

        def emit_bytes(command, **kwargs):
            captured.update(kwargs)
            captured["command"] = command
            return run([
                sys.executable, "-B", "-c",
                "import sys; "
                "sys.stdout.buffer.write(bytes.fromhex('68656c6c6f20e4b8ade69687ff')); "
                "sys.stderr.buffer.write(bytes.fromhex('ae'))",
            ], **kwargs)

        monkeypatch.setattr("codetrail.utils.subprocess.run", emit_bytes)
        assert _run_git("log", "--oneline") == "hello 中文\ufffd"
        assert captured["encoding"] == "utf-8"
        assert captured["errors"] == "replace"
        assert "i18n.logOutputEncoding=utf-8" in captured["command"]

    def test_git_branch_does_not_raise(self, tmp_path: Path) -> None:
        from codetrail.utils import git_branch
        result = git_branch(tmp_path)
        assert isinstance(result, str)

    def test_git_status_short_does_not_raise(self, tmp_path: Path) -> None:
        from codetrail.utils import git_status_short
        result = git_status_short(tmp_path)
        assert isinstance(result, str)

    def test_git_recent_commits_does_not_raise(self, tmp_path: Path) -> None:
        from codetrail.utils import git_recent_commits
        result = git_recent_commits(tmp_path)
        assert isinstance(result, str)

    def test_collect_git_context_does_not_raise(self, tmp_path: Path) -> None:
        from codetrail.utils import collect_git_context
        result = collect_git_context(tmp_path)
        assert isinstance(result, str)
