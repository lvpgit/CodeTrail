"""让不同配置的 CodeTrail 在相同任务上接受统一验收，便于比较成功率和执行成本。"""

from pathlib import Path

EVALS_DIR = Path(__file__).resolve().parent
DATASETS_DIR = EVALS_DIR / "datasets"
REPORTS_DIR = EVALS_DIR / "reports"
