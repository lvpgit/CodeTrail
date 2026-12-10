"""模块执行入口：支持 python -m codetrail。

Python 以模块方式运行本包时，调用 main.py 定义的 Click CLI。
"""

from codetrail.main import cli

if __name__ == "__main__":
    cli()
