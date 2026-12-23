"""仅在测试容器内运行。通过标准输入接收本次源码和测试，不挂载宿主机目录。"""

import json
import subprocess
import sys
from pathlib import Path


def main() -> None:
    """在容器临时目录运行一次 pytest，把退出码、输出和验收报告交还评测程序。"""
    request = json.load(sys.stdin)
    for name, content in request["files"].items():
        path = Path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    try:
        result = subprocess.run(
            [sys.executable, *request["args"]], timeout=request["timeout"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
    except subprocess.TimeoutExpired:
        print(json.dumps({"code": None, "output": "Test timeout"}))
        return
    report = Path("results.xml")
    print(json.dumps({
        "code": result.returncode,
        "output": result.stdout.decode("utf-8", errors="replace")[-64000:],
        "xml": report.read_text(encoding="utf-8") if report.is_file() else "",
    }))


if __name__ == "__main__":
    main()
