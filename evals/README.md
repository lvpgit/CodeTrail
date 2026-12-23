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

## 比较早期摘要和当前上下文策略

[整体对照清单](datasets/context-comparison/manifest.json)复用 10 道旧题，另有两道双日志题。目标是检查同样的交付要求下，当前策略能否减少整段会话用量。每题只有两组，同一组别用当前代码切换策略开关，共用预算管理和长文件预览逻辑。

| 触发方式 | 早期组 | 当前组 |
| --- | --- | --- |
| 第 8 轮后检查压缩，随后继续对话 | `summary` | `summary-current` |
| 每次请求按预算判断是否自动摘要 | `automatic` | `automatic-current` |

为复现原有实验，[题库清单](datasets/context-comparison/manifest.json)固定使用 32,000 Token 总预算和 8,192 Token 主模型输出预留。日常运行的 512K 预算不影响这组对照。

早期组按 12 条消息选择近期完整交互。当前组按 6,000 Token 保留近期交互，最多另保留 512 Token 用户原话，并开启读取去重、旧列表省略、通用清理与按需召回。

例如，[登记发布](datasets/context-comparison/tasks/archive-cleanup.json)只需第二份日志的审批结论，可以省略第一份日志。[归档追问](datasets/context-comparison/tasks/archive-recall.json)又要第一份日志的构建编号，交卷时禁止重新读取磁盘。离线脚本发现省略提示后会使用实际引用请求原文，真实运行由模型决定如何回答。

```powershell
python -m evals.run --dataset context-comparison --list
python -m evals.run --dataset context-comparison --concurrency 3
```

离线只估算输入，无法证明模型会自主召回。真实对照在第二条命令后追加 `--live --model deepseek-v4.1-flash-1017`，会产生费用。

### 看懂问答题的判分

例如，中间要求只回复 `OK`，模型却回复了“OK，已记录”。它按要求读取了日志，最后也交付了完全正确的 JSON。报告会同时记录这次确认不合规、最终交付合格和严格验收失败。

| 看什么 | 判定条件 | 用途 |
| --- | --- | --- |
| 严格通过 | 指定工具操作、中间确认、最终答案和正常结束等检查全部通过 | 原成绩和命令退出码，主表只比较两边都严格通过的配对 |
| 交付合格 | 只忽略中间确认，仍要求整条答案正确并满足其他检查 | 辅助表单独比较两边都交付合格的问答 |
| 内容吻合 | 整条答案正确，或从多余文字中提取的 JSON 字段、类型、值完全正确 | 仅用于区分格式错误与内容错误，不放宽验收 |

精确 `OK` 按收到的确认轮次统计，其余指标按会话统计。即使内容正确，模型也可能通过补读得到答案。判断信息是否被保留时还需看工具轨迹。[分项统计](experiments/context/metrics.py)和[同题配对](experiments/context/report.py)的结果保存在 `summary.json` 的 `context.quality`、`context.pairs` 和 `context.delivery_pairs` 中。
