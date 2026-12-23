"""保留 python -m evals.verifier 命令，启动独立的验证器评测。"""

from evals.experiments.verifier.run import main

if __name__ == "__main__":
    raise SystemExit(main())
