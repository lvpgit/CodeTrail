# CodeTrail

基于 Python 的轻量终端 Agent，通过文件操作与命令执行，辅助完成编程和本地自动化任务。

CodeTrail 基于 [nanocode](https://github.com/nanocode-project/nanocode) 二次开发。原有 Agent 主循环、工具体系和子 Agent 能力来自上游；本项目完成命名与入口统一，并在原有 `/compact` 基础上新增完整交互裁剪和工具消息配对检查。项目遵循 MIT 许可证，原始版权声明保留在 [LICENSE](LICENSE) 中。

## 当前能力

- 通过 Anthropic SDK 发起流式模型请求，循环执行工具并回传结果。
- 读取、写入、编辑和搜索文件，执行命令，向用户提问。
- 并发调度只读工具，顺序执行其他工具；交互模式支持人工批准。
- 将任务委托给独立消息上下文的子 Agent。
- 显示累计 Token 用量，提供 `/help`、`/clear`、`/compact`、`/usage`、`/config`、`/exit`。

典型任务包括修改 Python 函数并运行已有测试、整理 Markdown 文档、通过脚本处理本地 CSV/JSON 文件。具体能力取决于模型、工具、权限和本地环境。

当前 `/compact` 是消息裁剪，不生成摘要；模型对话保存在内存中，尚不支持完整会话保存与恢复。人工批准和危险命令规则不提供系统沙箱隔离。

### 上下文裁剪规则

一次交互从用户输入开始，包含其后的模型回答、工具调用及结果，直到下一条用户输入之前。工具结果虽然也使用 `role="user"`，但不会被当成新交互的起点。

- `/compact` 默认以 6 条消息为目标，保留目标内最近的完整交互；`Agent.compact_history(keep_recent=...)` 可指定其他正整数目标。
- 最新交互本身超过目标时仍完整保留，界面会说明原因。因此该目标不是硬上限，也不是 Token 预算。
- 裁剪前检查工具调用及其紧邻结果：ID 必须非空、同一消息内不得重复、结果必须与前一条调用完整配对。多个工具和连续工具轮均不会被拆开。
- 已有错配、孤立结果或未完成的工具调用会使裁剪被拒绝，原历史保持不变。不会伪造结果、重放工具或自动清空消息；用户可主动用 `/clear` 开始新对话。
- 保留的消息内容及累计轮数不变。最后一条尚未获得模型回复的普通用户输入可以保留。

例如 `[用户输入, 工具调用 A, 工具结果 A, 最终回答]` 共 4 条消息，以 2 条为目标时仍保留全部 4 条；原来的直接切片会只留下工具结果和回答。

实现见 [history.py](src/codetrail/history.py)，入口见 [Agent.compact_history](src/codetrail/agent.py)。这项改进只保证裁剪边界和工具配对，不是完整 API 格式校验，不修复中断任务，也没有实现自动摘要、长期记忆或会话恢复。

### 命令执行可靠性

在上游已有命令执行和超时提示的基础上，新增超时、任务取消后的资源清理。这是执行可靠性的工程改进，不增加新的模型或 Agent 功能。

- 超时返回错误前先尝试终止命令树、排空输出管道并回收直接进程；取消时执行同样的清理，再向上层传播 `CancelledError`。
- 启动过程中发生取消，也会等到取得进程句柄后清理；清理期间再次取消不会直接放弃回收。
- Windows 使用 `taskkill /PID <本次进程 ID> /T /F`；Unix 为命令创建独立会话，再终止该进程组。
- 清理失败会记录警告，并尝试终止直接进程。管道排空与进程等待分别设有超时，命令超时后的实际返回时间可能包含额外清理时间。

边界：Windows 的树清理依赖 shell 尚未退出及系统权限；已失去父子关系的后台进程、Unix 中脱离原进程组的程序不保证被清理。直接进程的回收与所有后代的退出不是同一件事；Windows 后代退出信号可能稍后才就绪，实际进程测试在有限时间内检查它们均已退出。该实现不提供系统沙箱隔离。

实现见 [bash_tool.py](src/codetrail/tools/bash_tool.py)。Windows 已有真实受控进程树测试；Unix 分支有模拟测试，尚未在 Unix 上进行真实进程验证。

## 安装

需要 Python 3.11 或更高版本。在项目根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Linux/macOS 使用 `.venv/bin/python` 替换上述 Python 路径。只运行程序时，可以安装 `-e .`，无需开发依赖。

本项目尚未提供新的远程仓库地址或发布安装包，当前以源码安装为准。

## 配置与启动

首次配置时，将 `.env.example` 复制为 `.env`，填写凭据、模型以及需要的服务地址。已有 `.env` 时直接编辑，不要用示例覆盖实际配置。

```powershell
Copy-Item .env.example .env
```

程序使用 **Anthropic Messages 协议**。代理或第三方服务必须提供兼容接口，仅支持 OpenAI Chat Completions 协议的地址不能直接使用。

| 环境变量 | 用途 |
|---|---|
| `ANTHROPIC_API_KEY` | API Key |
| `ANTHROPIC_AUTH_TOKEN` | 备用认证凭据 |
| `ANTHROPIC_BASE_URL` | 兼容服务的接口地址，未设置时使用 SDK 默认地址 |
| `CODETRAIL_MODEL` | 模型名称，优先于 `ANTHROPIC_MODEL` |
| `CODETRAIL_MAX_TOKENS` | 单次输出 Token 上限 |
| `CODETRAIL_MAX_TURNS` | 一次用户任务的模型调用轮数上限 |

启动交互模式：

```powershell
.\.venv\Scripts\codetrail.exe
```

激活虚拟环境后，也可以直接使用以下命令：

```bash
codetrail
python -m codetrail
codetrail -C /path/to/project
codetrail -p "读取 README 并总结项目用途"
codetrail --help
```

单次输入模式会自动批准工具调用。需要逐次人工审核时使用交互模式；交互模式的 `--auto` 选项同样会开启自动批准。

## 配置文件与输入历史

| 内容 | 路径 |
|---|---|
| 项目配置 | `./codetrail.json`，位于指定工作目录 |
| 全局配置 | `~/.codetrail/codetrail.json` |
| 终端输入历史 | `~/.codetrail/history` |

Windows 上 `~` 对应用户主目录。输入历史用于回溯已输入的文本，不是模型的完整对话记录。

```bash
codetrail --config-set model your-model --config-global
codetrail --config-set max_turns 20
codetrail --config /path/to/codetrail.json
```

配置加载顺序为环境变量（含 `.env`）、合并后的全局/项目 JSON 配置、CLI 参数。JSON 如何覆盖运行设置按字段决定，详见 `CodeTrailConfig.apply_to()`，并非所有字段都遵循同一优先级。

本版本不兼容旧包名、旧启动命令、`NANOCODE_*` 变量以及旧版默认配置路径。`.env` 中的 `ANTHROPIC_*` 变量继续使用。不会自动迁移旧全局配置或历史文件。

## 代码结构

```text
src/codetrail/
├── __init__.py          # 版本信息
├── __main__.py          # python -m codetrail 入口
├── main.py              # Click 命令行入口
├── config.py            # 运行设置与环境变量
├── codetrail_config.py  # JSON 配置加载与保存
├── api_client.py        # Anthropic 流式接口
├── agent.py             # 主循环、消息历史、工具调度
├── history.py           # 完整交互裁剪与工具消息配对检查
├── sub_agent.py         # 子 Agent
├── prompts.py           # 系统提示词
├── ui.py                # 终端展示、输入与人工批准
├── utils.py             # 文件、Git 等辅助方法
└── tools/               # 文件操作、搜索、命令和任务委托工具
```

基本流程：用户输入 → 模型请求 → 工具调用与权限判断 → 执行工具 → 回传结果 → 继续请求或结束。

## 开发验证

安装开发依赖后，可运行使用模拟模型响应的现有测试：

```bash
python -m pytest tests -q
```

危险命令用例已模拟子进程创建，并断言没有启动操作，避免规则失效时真的执行危险字符串。同时修复了根路径 `/` 后使用单词边界导致 `rm -rf /` 漏拦截的问题。测试通过情况应以实际运行结果为准。

上下文裁剪的离线回归测试可单独运行，不调用模型 API：

```bash
python -m pytest tests/unit/test_history_compaction.py tests/unit/test_agent.py -q
```

测试覆盖窗口落在工具结果处、并行和连续工具调用、过小窗口、错配与中断历史、界面提示，以及裁剪后继续请求且不重复执行工具。它们验证程序行为，不代表真实模型任务成功率或 Token 收益。

命令清理测试可单独运行：

```bash
python -m pytest tests/unit/tools/test_bash_tool.py tests/unit/tools/test_bash_cleanup.py tests/integration/test_bash_process_cleanup.py -q
```

其中模拟测试覆盖超时、取消、重复取消、启动竞态和清理失败；Windows 集成测试创建只进行等待的 Python 父子进程，检查超时或取消后进程退出、下一条命令可执行。受限环境可能禁止进程树终止，需在具备相应权限的本地终端运行；非 Windows 平台跳过这两项集成测试。

会话恢复、Token 预算等后续功能，在实现和验证后再记录为新增能力。`pic/` 中保留的是上游展示资源，未作为 CodeTrail 的运行验证或新品牌图标。
