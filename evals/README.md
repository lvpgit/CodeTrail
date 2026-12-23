# 评测目录怎么读

想知道**一次评测怎么跑**，看 `framework/`。想知道**这次比较什么**，看 `experiments/`。想复现某一步优化前后的差异，看 `pilots/`。

```text
evals/
├── run.py          主入口，解析参数、选题、启动批量评测
├── verifier.py     独立验证器评测的命令入口
├── framework/      通用流程，负责执行、判分、统计和报告
├── experiments/    实验设计，决定选哪些题、开启哪些能力
│   ├── groups.py       组名对应的规划、验证和上下文开关
│   ├── selection.py    读清单、选题、分组
│   ├── context/        多轮对话、用量统计和对照表
│   └── verifier/       单独评估生成的补测能否发现缺陷
├── pilots/         阶段性对照，保留早期单项实验的配对规则和固定历史
├── datasets/       题目、实验清单和离线参考答案
├── calibration/    用已知对错的答案检查题目和评分规则
├── reports/        本地运行结果，按日期和时间分目录
└── Dockerfile      构建执行 Python 测试的评测镜像
```

## 跟一次评测

在仓库根目录预览选题。以下命令只列出题目和分组，不调用模型。

```bash
python -m evals.run --list
python -m evals.run --dataset context-recent --compare-recent --list
python -m evals.verifier --list
```

以第二条为例，要比较按条数和按 Token 保留近期对话。去掉 `--list` 后，程序默认离线回放，按下面的顺序运行。

1. [选题](experiments/selection.py)读取[题库清单](datasets/context-recent/manifest.json)，[阶段对照](pilots/context.py)为每道题选出两组。
2. [批量调度](framework/suite.py)按题目、重复次数和组别分配任务。[单题执行器](framework/runner.py)为每次答题准备独立工作区，按[实验组配置](experiments/groups.py)创建 Agent。
3. [多轮对话](experiments/context/dialogue.py)逐轮提交输入。[评分器](framework/graders.py)核对过程和最终答案，[上下文指标](experiments/context/metrics.py)统计每轮用量。
4. [通用报告](framework/report.py)汇总结果，加入[上下文对照表](experiments/context/report.py)。离线结果用于检查流程，只有加 `--live` 才会请求真实模型，可能产生费用。

## 要改什么，去哪里

| 目标 | 先看这里 |
| --- | --- |
| 增加题目 | 默认题放在 [default](datasets/default/)。专项题放在对应题库的 `tasks/`，并在同级题库的 `manifest.json` 登记 |
| 复现单项优化 | [配对规则](pilots/context.py)控制原话、近期预算和工具结果清理的对照。[固定历史](pilots/fixed_history.py)让两组从同一个压缩点起跑 |
| 检查某个实验组用了哪些策略 | 先看 [groups.py](experiments/groups.py)，再看题库清单里的预算和分组。历史实验保留了当时的开关，可能与日常对话的默认设置不同 |
| 修改评分或运行环境 | [graders.py](framework/graders.py)决定如何验收，[workspace.py](framework/workspace.py)决定提供哪些工具、如何执行测试 |
| 单独评估补测质量 | [独立实验入口](experiments/verifier/run.py)让同一份补测分别检查正确版和缺陷版 |

`pilots/` 保存阶段性实验代码。`--pilot` 只选清单里标为试跑的题目。两者可以独立使用。
