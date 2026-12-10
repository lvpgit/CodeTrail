"""统计 src/ 下除 ui.py 外所有 Python 文件的有效代码行数，排除注释和空行。"""

import os

SRC_DIR = os.path.join(os.path.dirname(__file__), "src")
EXCLUDE_FILES = {"ui.py"}


def count_code_lines(filepath: str) -> tuple[int, int, int]:
    """返回 (total_lines, comment_lines, code_lines)，分别为总行数、注释行数和代码行数。"""
    total = 0
    comment_lines = 0
    blank_lines = 0
    in_multiline = False
    multiline_char = None

    with open(filepath, encoding="utf-8", errors="ignore") as f:
        for line in f:
            total += 1
            stripped = line.strip()

            if in_multiline:
                comment_lines += 1
                if multiline_char in stripped:
                    in_multiline = False
                continue

            if not stripped:
                blank_lines += 1
                continue

            matched = False
            for q in ('"""', "'''"):
                if stripped.startswith(q):
                    count = stripped.count(q)
                    if count >= 2:
                        comment_lines += 1
                    else:
                        in_multiline = True
                        multiline_char = q
                        comment_lines += 1
                    matched = True
                    break

            if not matched and stripped.startswith("#"):
                comment_lines += 1

    code_lines = total - comment_lines - blank_lines
    return total, comment_lines, code_lines


def collect_py_files(root: str, exclude: set | None = None) -> list[str]:
    exclude = exclude or set()
    result = []
    for dirpath, _, filenames in os.walk(root):
        if "__pycache__" in dirpath:
            continue
        for fname in sorted(filenames):
            if fname.endswith(".py") and fname not in exclude:
                result.append(os.path.join(dirpath, fname))
    return sorted(result)


def main():
    py_files = collect_py_files(SRC_DIR, exclude=EXCLUDE_FILES)

    total_all = comment_all = code_all = 0
    print(f"{'File':<60} {'Total':>7} {'Comment':>8} {'Code':>7}")
    print("-" * 85)

    for fp in py_files:
        rel = os.path.relpath(fp, os.path.dirname(__file__))
        t, c, code = count_code_lines(fp)
        total_all += t
        comment_all += c
        code_all += code
        print(f"{rel:<60} {t:>7} {c:>8} {code:>7}")

    print("-" * 85)
    print(f"{'TOTAL (excludes ui.py)':<60} {total_all:>7} {comment_all:>8} {code_all:>7}")


if __name__ == "__main__":
    main()
