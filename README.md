# CodeTrail

基于 Python 的轻量终端 Agent，通过文件操作与命令执行，辅助完成编程和本地自动化任务。

CodeTrail 基于 [nanocode](https://github.com/nanocode-project/nanocode) 二次开发。原有 Agent 主循环、工具体系和子 Agent 能力来自上游；本项目新增完整交互裁剪、工具消息配对检查、本地会话保存与重启续聊、手动与自动上下文摘要，并改进命令超时和取消后的进程清理。项目遵循 MIT 许可证，原始版权声明保留在 [LICENSE](LICENSE) 中。

## 当前能力

- 通过 Anthropic SDK 发起流式模型请求，循环执行工具并回传结果。
- 读取、写入、编辑和搜索文件，执行命令，向用户提问。
- 并发调度只读工具，顺序执行其他工具；交互模式支持人工批准。
- 将任务委托给独立消息上下文的子 Agent。
- 连接 stdio / Streamable HTTP MCP 服务，将发现的工具接入主 Agent；用 `/mcp` 查看状态。
- 按需加载 Skill 任务指南。模型可以通过 `LoadSkill` 选择指南，也可以用 `/skill` 手动指定。
- 显示累计 Token 用量，提供 `/help`、`/clear`、`/compact`、`/usage`、`/config`、`/exit`。
- 按工作目录自动恢复最近保存的会话，通过 `/sessions`、`/resume <ID>`、`/new` 管理会话。

典型任务包括修改 Python 函数并运行已有测试、整理 Markdown 文档、通过脚本处理本地 CSV/JSON 文件。具体能力取决于模型、工具、权限和本地环境。

`/compact` 调用当前模型生成旧上下文摘要；自动模式在主 Agent 每次请求前检查估算预算，超出时调用同一套摘要逻辑。交互模式在内存中运行对话，并将可恢复的快照保存到 SQLite；不支持恢复执行到一半的工具或审核界面。人工批准和危险命令规则不提供系统沙箱隔离。

### 会话保存与重启续聊

默认数据库为 `~/.codetrail/sessions.db`（Windows 通常为 `C:\Users\用户名\.codetrail\sessions.db`），使用 Python 标准库 SQLite，不需要额外数据库服务。

启动交互模式时，自动加载**当前工作目录最近一次成功保存的会话**，显示 ID、标题、保存时间和消息数。目录按解析后的绝对路径匹配，Windows 同时规范大小写；不会自动混入其他目录的上下文。无记录时创建内存中的新会话，首次正常返回并通过消息校验后保存。最新记录损坏或版本不支持时明确提示并开启新会话，不静默改用更早记录。

| 命令 | 行为 |
|---|---|
| `/sessions` | 按保存时间倒序列出当前工作目录会话，`*` 标记当前项 |
| `/history`、`/history all` | 查看最近 3 次用户交互，或当前保留的全部历史内容 |
| `/resume <ID>` | 使用列表中的完整 ID 加载会话，并保存一次以记录选择，成为下次启动默认项 |
| `/new` | 新建并保存空会话，旧会话保留，新会话成为下次启动默认项 |
| `/compact` | 调用当前模型摘要旧消息，保留近期完整交互，成功后保存摘要与消息 |
| `/clear` | 清空当前会话的摘要、消息、轮数和用量，并覆盖其已保存状态；失败时保持当前内存状态 |

恢复只加载数据，不调用模型、不重放工具。新的普通输入或 `/compact` 可以触发请求。使用当前配置创建的客户端、工具和系统提示词；历史模型名与当前配置不同时提示差异，不自动修改模型、凭据或批准设置。单次 `-p` 模式也检查主 Agent 的上下文预算，但不自动保存或恢复会话。

启动恢复或 `/resume` 切换后，会在终端自动展示最近 3 次用户输入及后续回复，以分隔线区分历史和新对话。工具调用及结果标记为历史记录；默认每段文本最多显示 4000 字符，工具参数和结果各显示 500 字符，超出时提示查看 `/history all`。这些限制只影响显示，不会裁剪 `messages` 或数据库；完整模式也不能找回已被 `/compact` 或 `/clear` 移除的内容。

快照包含近期消息、`context_summary` 摘要、累计主循环轮数与 Token 用量，以及会话 ID、标题、项目目录、模型名、时间和格式版本。标题从首条输入截取，不调用模型生成；不序列化整个 Agent 或 Settings，也不把配置中的 API Key 保存为快照字段。保留的消息正文和工具结果仍会原样保存。统计恢复到最近快照的数值，不代表完整计费账单。当前快照版本为 2，兼容读取版本 1（摘要默认为空），下次保存时写入版本 2。

每次 `agent.run()` 正常返回且消息校验通过后自动保存；正常返回不等于任务成功，工具错误和用户拒绝也可以构成合法历史。异常或中断不覆盖上一份快照。切换前若有未保存内容会先尝试保存；失败则保持当前会话。中断上下文无法保存时可用 `/clear` 显式丢弃，或重启恢复上次快照。

数据库事务失败时保留旧记录并提示，内存对话仍可用。`revision` 检查会拒绝过期终端覆盖其他终端刚保存的版本，不提供并发合并功能。每个会话仅保留最新快照，不是完整消息归档或多版本检查点；恢复前已发生的文件修改不会回滚。运行中的子 Agent、协程位置和待批准动作不持久化，只有主 Agent 已接收的子任务结果随消息保存。

阅读顺序：[session_state.py](src/codetrail/session_state.py) 定义可恢复数据与校验 → [session_store.py](src/codetrail/session_store.py) 负责事务存储 → [agent.py](src/codetrail/agent.py) 导出与恢复 → [ui.py](src/codetrail/ui.py) 控制保存和切换时机。

### 上下文摘要与保留规则

主模型接收系统提示词、历史摘要、近期消息和工具定义。摘要单独保存在 `Agent.context_summary`，作为历史参考加入系统提示词。近期消息保存在 `Agent.messages`，必要时请求中会使用工具输出预览。`/history` 和恢复会话时会分别展示摘要与保留的原始消息。

手动 `/compact` 和自动模式共用 `Agent._summarize_history()`。它先确定完整交互边界，再将已有摘要和旧消息交给当前模型生成新摘要，保留目标、约束、关键改动、验证情况和待办。摘要请求不提供工具，也不进入工具执行循环。每次摘要会增加一次模型调用及相应费用，用量计入 `/usage`，不占主循环 `max_turns`。

一次交互从用户输入开始，包含其后的模型回答、工具调用及结果，直到下一条用户输入之前。工具结果虽然也使用 `role="user"`，但不会被当成新交互的起点。

- 摘要默认以 12 条原始消息为保留目标，由 `compact_keep_recent` 配置，保留目标内最近的完整交互；程序调用 `summarize_history(keep_recent=...)` 可临时覆盖配置。
- 最新交互本身超过目标时仍完整保留。因此该目标不是硬上限，也不是 Token 预算。
- 裁剪前检查工具调用及其紧邻结果：ID 必须非空、同一消息内不得重复、结果必须与前一条调用完整配对。多个工具和连续工具轮均不会被拆开。
- 已有错配、孤立结果或未完成的工具调用会使摘要被拒绝，原历史保持不变。不会伪造结果、重放工具或自动清空消息；用户可主动用 `/clear` 开始新对话。
- 保留的消息内容及累计轮数不变。最后一条尚未获得模型回复的普通用户输入可以保留。

例如 `[用户输入, 工具调用 A, 工具结果 A, 最终回答]` 共 4 条消息，以 2 条为目标时仍保留全部 4 条；原来的直接切片会只留下工具结果和回答。

摘要为空、输出被截断、包含工具调用、调用失败或取消、估算体积未减小时，都不替换原消息和原摘要；已经产生的模型用量不回滚。没有可摘要的旧交互时直接返回，不请求模型。手动成功后立即尝试保存；自动摘要在本次 `agent.run()` 正常返回并通过快照校验后随消息保存。后续执行若异常或中断，磁盘仍保留上一份成功快照。

摘要响应校验失败时，提示会区分输出上限、空正文、工具调用和非正常结束，并显示 `stop_reason`、输出 Token 数、正文字符数及内容块类型，不展示响应正文或思考内容。若 `stop_reason='max_tokens'`，说明摘要达到输出上限，不能把已有片段视为完整摘要；可按提示调高 `summary_max_tokens` 后重试，这会增加允许的输出量，可能增加费用。若停止原因为 `end_turn` 但正文为空，或服务商没有返回正常停止原因，应检查兼容接口响应，而不是直接放宽校验。

自动模式在**主 Agent 每次模型请求前**检查预算，包括工具结果返回后的下一轮。配置默认如下：

| 配置 | 默认值 | 含义 / 环境变量 |
|---|---|---|
| `auto_compact` | `true` | 自动摘要开关；`CODETRAIL_AUTO_COMPACT` |
| `context_budget` | `32000` | 输入及输出预留的估算 Token 总预算；`CODETRAIL_CONTEXT_BUDGET` |
| `summary_max_tokens` | `8192` | 摘要请求最大输出；`CODETRAIL_SUMMARY_MAX_TOKENS` |
| `compact_keep_recent` | `12` | 保留近期消息条数软目标（正整数，不是用户对话轮数）；`CODETRAIL_COMPACT_KEEP_RECENT` |

```text
/config set auto_compact false
/config set context_budget 64000
/config set summary_max_tokens 8192
/config set compact_keep_recent 12
```

`/config set` 对这四个字段立即生效并写入项目 JSON；启动时优先级为项目 JSON > 全局 JSON > 环境变量 > 默认值。关闭自动摘要后仍检查预算，超出时提示手动 `/compact` 或调整配置。上面的预算只是配置示例，应根据实际服务商窗口设置，程序不自动查询模型窗口。增加 `compact_keep_recent` 能保留更多原始细节，也会减少压缩幅度；它不会恢复此前已经移除的旧原文。

本地估算包含系统提示、摘要、消息和工具定义，按 UTF-8 字节数 / 3 加消息开销计算。主请求预留 `max_tokens`，摘要请求预留 `summary_max_tokens`。估算可能与服务商实际计数不同。

**为什么只保留 4 条消息还会超预算？** 一次搜索就可能返回几万字，条数无法限制每条消息的大小。开启自动压缩时，程序这样处理。

- 按条数保留后仍超预算时，按完整交互把较早内容移入摘要，至少保留当前任务。每次检查最多发一次摘要请求。
- 如果仅当前任务加系统提示、已有摘要、工具定义和输出预留就超预算，先尝试只在请求副本里保留长工具输出的首尾。能放下就直接继续，不调用摘要模型。工具调用、结果 ID、报错标记、人工答复和 Skill 指令都保留。
- 主请求或摘要材料使用预览时，终端会提示。模型看不到省略的中间内容。预览本身不改写原始消息，但摘要成功后旧交互仍会被摘要替换，重要细节应按需重新读取。
- 预览后仍放不下或摘要失败时，停止并保留上次成功快照。可用 `/exit` 退出后在原目录重启。`/clear` 会清空当前会话已保存的历史。当前未实现分块摘要，子 Agent 的独立循环也未接入这套检查。

阅读顺序：[compaction.py](src/codetrail/compaction.py) 的估算与摘要提示 → [history.py](src/codetrail/history.py) 的交互边界 → [agent.py](src/codetrail/agent.py) 的 `_prepare_context()` / `summarize_history()` → [ui.py](src/codetrail/ui.py) 的 `_dispatch_command()`。原 `Agent.compact_history()` 仍是纯裁剪辅助接口，不调用模型；现在 `/compact` 已改用摘要入口。摘要是有损压缩，不是完整原文归档或跨会话知识检索，也不能恢复中断任务。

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

## Skill 任务指南

项目提供 [代码审查](.codetrail/skills/code-review/SKILL.md) 和 [编写测试](.codetrail/skills/write-test/SKILL.md) 两个示例。旧环境需更新项目依赖以安装 PyYAML。进入 CodeTrail 后可以这样使用。

```text
/skills
/skill code-review 审查 src/codetrail/agent.py 的工具调度逻辑
/skill write-test 为指定函数补充边界测试
```

也可以直接提出任务，让模型根据技能描述选择是否调用 `LoadSkill`。程序启动时扫描全局及项目的 `.codetrail/skills/<名称>/SKILL.md`，项目同名技能优先。新增技能后用 `/skills reload` 刷新目录。加载正文不会自动执行指南中的命令，后续操作沿用已有工具权限。

查看目录不请求模型，实际任务会请求模型。详细流程、编写示例和离线验证方法见 [Skill 接入与实现](docs/Skill接入与实现.md)。

## MCP 工具接入

CodeTrail 现在可以作为 MCP 客户端，发现外部服务的工具并交给模型选择调用。支持 stdio 和 Streamable HTTP；依赖已声明在 `pyproject.toml`。详细实现及阅读顺序见 [MCP 接入与实现](docs/MCP接入与实现.md)。

先使用项目内置的演示服务，从项目根目录运行：

```powershell
.\.venv\Scripts\python.exe -m codetrail --config mcp.stdio.example.json
```

此命令沿用环境变量和 `.env` 中的模型配置，并使用指定 JSON；不会额外合并默认项目或全局 JSON。若模型配置只在其他 JSON 文件中，请把示例的 `mcp_servers` 字段合入原配置，然后照常启动。不要覆盖原配置中的其他字段。

程序自动启动本地 MCP 子进程。在交互界面输入 `/mcp` 查看连接和工具名，再输入“请使用 demo 的 add_numbers 工具计算 12 + 30”，批准后应得到 42。还可以请求 `lookup_topic` 查询 `sessions`、`compaction` 或 `mcp`。**连接、发现工具和示例工具自身不调用模型；普通对话仍会调用你配置的模型并可能产生费用。**

HTTP 模式需要两个终端。第一个启动服务：

```powershell
.\.venv\Scripts\python.exe -m codetrail.mcp_demo --transport streamable-http --port 8000
```

第二个启动客户端：

```powershell
.\.venv\Scripts\python.exe -m codetrail --config mcp.http.example.json
```

示例仅监听本机，未实现认证。未来连接 Linux 上部署的服务时，在 HTTP 配置中填写该服务的 MCP URL；本次只验证了本机连接，没有部署远程服务。

- `mcp_servers` 是“服务名 → 配置”的对象，服务名只能包含 1–24 个字母、数字、下划线或连字符。
- stdio 的 `{python}` 表示当前 CodeTrail 使用的 Python；`args` 是参数数组；可选 `cwd` 相对 CodeTrail 工作目录解析。
- HTTP 的 `headers_from_env` 从环境变量取请求头，例如 `{"Authorization": "MY_MCP_AUTH"}`；该变量应包含完整头值，例如 `Bearer ...`。stdio 用 `env_from_env` 将指定环境变量映射给子进程。
- `enabled` 默认 `true`，`timeout` 默认 30 秒，用于连接发现、单次工具调用和关闭等待；关闭超时后还需取消并等待 SDK 清理。
- 默认配置加载时，项目 `mcp_servers` 整体覆盖全局同名字段，`{}` 表示不接入任何 MCP 服务。修改配置后需要重启。
- MCP 工具统一走非只读工具的审核及顺序执行流程。`--auto`、`-p` 和界面中的全部批准沿用现有自动批准行为；缺少审核回调且未开启自动批准时拒绝执行。启动已配置的 stdio 程序发生在工具审核之前，配置可信服务是使用前提。
- 工具失败或超时返回错误结果，适配层不自动重试；模型仍可能提出新的工具调用。一个服务连接失败不阻止其他服务和内置工具使用。退出客户端关闭连接，stdio 进程交由 SDK 回收；独立运行的 HTTP 服务继续运行。

当前接入的是 MCP Tools：文本和结构化结果转为现有 `ToolResult`，过长输出按已有规则截断；图片等内容只提示类型。尚未实现 Resources、Prompts、OAuth、断线重连或运行中刷新工具列表，默认子 Agent 也不开放 MCP 工具。人工批准不提供沙箱隔离。

## 配置文件与输入历史

| 内容 | 路径 |
|---|---|
| 项目配置 | `./codetrail.json`，位于指定工作目录 |
| 全局配置 | `~/.codetrail/codetrail.json` |
| 终端输入历史 | `~/.codetrail/history` |
| 会话快照数据库 | `~/.codetrail/sessions.db` |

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
├── mcp_config.py        # MCP 配置校验与环境变量引用
├── mcp_client.py        # MCP 连接、工具发现与 BaseTool 适配
├── mcp_demo.py          # 可通过 stdio 或 HTTP 运行的示例 MCP 服务
├── skills.py            # 全局和项目技能目录、元数据校验及正文加载
├── agent.py             # 主循环、消息历史、工具调度
├── history.py           # 完整交互裁剪与工具消息配对检查
├── compaction.py        # 摘要提示词、历史摘要注入与本地预算估算
├── session_state.py     # 会话快照数据与加载校验
├── session_store.py     # SQLite 会话保存、加载与目录隔离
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

MCP 可离线验证，无需模型 API Key：

```bash
python -m pytest tests/unit/test_mcp.py tests/integration/test_mcp_transports.py tests/unit/test_session_ui.py -q
```

单元测试使用模拟 MCP 客户端和模型，验证配置、工具发现、批准与拒绝、失败和取消、两个程序入口及会话保存。集成测试启动真实本地 stdio 服务和随机端口 HTTP 服务，验证工具参数、结果、服务端错误、认证头，以及 JSON/SSE 响应和 HTTP 会话。测试不证明真实模型一定选择正确工具，也不代表已验证第三方平台兼容性。

危险命令用例已模拟子进程创建，并断言没有启动操作，避免规则失效时真的执行危险字符串。同时修复了根路径 `/` 后使用单词边界导致 `rm -rf /` 漏拦截的问题。测试通过情况应以实际运行结果为准。

上下文裁剪的离线回归测试可单独运行，不调用模型 API：

```bash
python -m pytest tests/unit/test_history_compaction.py tests/unit/test_compaction.py tests/unit/test_compaction_config.py tests/unit/test_agent.py -q
```

测试覆盖窗口落在工具结果处、并行和连续工具调用、错配与中断历史、摘要合并、失败与取消不丢上下文、工具返回后再次检查预算、超预算停止及配置校验。它们验证程序行为，不代表真实模型摘要质量、任务成功率或实测 Token 收益。

命令清理测试可单独运行：

```bash
python -m pytest tests/unit/tools/test_bash_tool.py tests/unit/tools/test_bash_cleanup.py tests/integration/test_bash_process_cleanup.py -q
```

其中模拟测试覆盖超时、取消、重复取消、启动竞态和清理失败；Windows 集成测试创建只进行等待的 Python 父子进程，检查超时或取消后进程退出、下一条命令可执行。受限环境可能禁止进程树终止，需在具备相应权限的本地终端运行；非 Windows 平台跳过这两项集成测试。

会话持久化可用临时数据库和模拟模型离线验证：

```bash
python -m pytest tests/unit/test_session_store.py tests/unit/test_session_ui.py -q
```

测试覆盖独立 Python 进程读取、自动恢复最近会话、目录隔离、重启续聊、工具不重放、清空与摘要后重启、旧快照兼容、事务写入失败、数据损坏与并发覆盖冲突；使用离线 HTTP transport 检查恢复摘要传入真实 SDK，以及摘要请求不携带工具、使用独立输出限制。测试不会读写真实用户的会话数据库，也不调用付费模型。

精确 Token 计数、分块摘要、子 Agent 预算和中断任务恢复等后续功能，在实现和验证后再记录为新增能力。`pic/` 中保留的是上游展示资源，未作为 CodeTrail 的运行验证或新品牌图标。
