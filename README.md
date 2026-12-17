# ![CodeTrail](pic/codetrail.svg)

CodeTrail 是一款用 Python 开发的终端编程 Agent。你可以在项目目录中用自然语言提出任务，让它查找代码、修改文件、运行测试，并根据执行结果继续排查问题。

![CodeTrail 终端演示：列出计划，复现加法测试失败，修复运算符并重新运行 pytest](pic/codetrail-demo.gif)

上图节选了一次 `/verify` 任务的终端输出和代码差异。演示使用预设的模型回复，在临时项目中实际修改文件并运行了两次 pytest。第一次测试失败，修复后复测通过。

[快速开始](#快速开始) · [日常使用](#日常使用) · [会话与记忆](#会话与记忆) · [Skill 与 MCP](#skill-与-mcp) · [配置参考](#配置参考) · [开发与测试](#开发与测试)

## 快速开始

需要 **Python 3.11 或更高版本**。运行编程任务还需要支持 **Anthropic Messages 协议和工具调用**的模型服务。

### 1. 安装

在项目根目录打开终端。以下命令创建虚拟环境，并安装当前项目及开发依赖。只运行程序时可以将 `pip install -e ".[dev]"` 换成 `pip install -e .`。

如果只需要安装运行依赖，可以在激活虚拟环境后执行 `python -m pip install -r requirements.txt`。要使用 `codetrail` 命令，请按下方步骤安装项目，安装时会一并处理依赖。

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
if (-not (Test-Path -LiteralPath .env)) { Copy-Item -LiteralPath .env.example -Destination .env }
```

**Linux / macOS**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
test -e .env || cp .env.example .env
```

### 2. 配置模型

编辑项目根目录的 `.env`。安装步骤会保留已有文件，配置字段可参考 [.env.example](.env.example)。

| 环境变量 | 如何填写 |
|---|---|
| `ANTHROPIC_API_KEY` | 填写模型服务的密钥。也可以使用 `ANTHROPIC_AUTH_TOKEN` 作为备用凭据 |
| `ANTHROPIC_BASE_URL` | 兼容服务提供的 Anthropic 接口基础地址。使用 SDK 默认地址时留空 |
| `CODETRAIL_MODEL` | 填写该服务实际支持的模型名称。示例中的 `qwen-plus` 需要匹配对应的服务地址 |

如果出现 `404 page not found (path: /v1/messages)`，先确认服务支持 Anthropic Messages，再检查基础地址是否漏掉或重复了路径前缀。仅支持 OpenAI Chat Completions 的地址无法直接使用。

### 3. 启动并试用

| 系统 | 从项目根目录启动 |
|---|---|
| Windows PowerShell | `.\.venv\Scripts\codetrail.exe` |
| Linux / macOS | `.venv/bin/codetrail` |

启动时会展示配置并询问是否修改。已配置好时按回车跳过。进入交互界面后，可以先输入 `/config` 查看运行参数，再输入 `/skills` 查看可用指南。这两个命令都不会请求模型。

尝试提交一条只读任务。

```text
阅读 src/codetrail/agent.py，解释一次用户输入为什么会触发多次模型请求。只读代码，不修改文件。
```

普通任务和生成历史摘要会请求模型，可能产生费用。用 `/usage` 查看累计 Token 用量，输入 `/exit` 退出。

## 日常使用

### 执行编程任务

CodeTrail 会把可用工具及其参数格式交给模型。模型提出调用后，程序检查权限、执行工具，再把结果交回模型。你可以在终端查看调用过程、审阅文件改动和决定是否允许执行命令。

| 你可以这样说 | CodeTrail 可使用的能力 |
|---|---|
| 项目原来用 pytest，现在改用 unittest。检查长期记忆的更新逻辑，先给出代码依据，等我确认后再补充回归测试 | 搜索相关代码、读取实现并在修改前等待确认 |
| 找出所有调用 `restore_state` 的位置，解释会话在哪里恢复 | `Glob`、`Grep` 和 `Read` 查找、读取相关代码 |
| 修复这个函数的边界条件，运行已有测试并报告失败原因 | `Edit` 修改指定片段，`Bash` 运行测试并返回输出 |
| 先列计划，再分步排查、修改和验证，每完成一步更新进度 | `TodoWrite` 创建或调整当前会话的任务清单 |
| 单独调查配置加载顺序，再把结论交给当前任务 | `Task` 委派给拥有独立消息列表的子 Agent |
| 按项目里的代码审查指南检查这次改动 | `LoadSkill` 加载指南，模型据此选择后续工具 |

一次响应可以请求多个工具。程序先并发调度只读工具，再依次执行其他工具，最后按调用顺序回传结果。模型可以根据错误继续处理，也可能停止。需要验证修改时，请检查实际执行的命令、退出状态和测试输出。

### 选择运行方式

激活虚拟环境后，可以使用 `codetrail` 或 `python -m codetrail`。

```bash
codetrail
codetrail -C ./my-project
codetrail -p "读取 README.md，概括项目用途"
codetrail --help
```

- **交互模式**默认在编辑、写文件、执行命令和调用 MCP 工具前询问。输入 `y` 或回车批准本次，`n` 拒绝，`a` 为后续常规工具开启自动批准。
- **单次模式**用 `-p` 执行一个任务后退出，不恢复或保存交互会话。`-p` 和 `--auto` 都会自动批准常规工具。需要逐次审核时请使用默认交互模式。
- **权限范围**由本机用户和所连接服务决定。子 Agent 有独立对话，但共享工作目录。人工确认和命令拦截规则不提供系统沙箱。命令超时或任务取消后，程序会尝试清理进程树，已发生的文件修改不会自动撤销。

### 跟踪多步任务

对于复杂任务，模型可以调用 `TodoWrite` 列出计划并随执行结果更新。也可以明确要求“先用 TodoWrite 列计划，每完成一步更新进度，测试未通过时保留待办”。终端用 `✓`、`→`、`○` 分别标出已完成、进行中和待办。

输入 `/plan` 查看当前清单，`/plan clear` 只清空计划。未完成的计划随会话恢复，压缩历史后仍会提供给主模型。恢复后需要用户继续发起任务。清单进度由模型报告，核实修改和测试结果时可结合 `/trace` 与实际工具输出。

### 要求修复后通过测试

在 Python 项目中输入 `/verify 修复加法函数，确保所有测试通过`。也可以直接说“修复加法函数，确保现有测试全部通过”。自然语言只识别部分明确要求测试通过的说法，需要确定启用时用 `/verify`。

主 Agent 通过 Bash 单独执行 `python -m pytest -q` 等命令。程序检查退出码和测试范围，失败时把输出交给模型分析、修改和复测。缺少有效结果时不能把整份计划标为完成。测试通过后再修改文件，需要复测。单次任务累计验证失败 3 次或用户拒绝操作时停止，保留已经发生的改动。

输入 `/trace` 查看每次验证的退出码和纠错反馈。当前只核实受支持的 pytest 命令，测试覆盖范围和未被测试的需求仍需单独确认。只想了解测试现状时，可以直接要求“只运行测试并报告结果，不要改代码”。

### 回看一次任务的执行轨迹

在交互界面输入 `/trace` 查看当前工作目录最近一次任务的耗时、模型请求、Token 用量、工具执行和审批结果。`/trace list` 列出最近 10 条，`/trace 12` 查看编号为 12 的轨迹。查询只读本地数据，退出后也可以用 `codetrail -p "/trace"` 查看。

同编号的“模型请求”和“模型回复”合起来算一次调用。回复行显示模型请求的工具或最终答复，接下来的工具步骤显示程序实际做了什么。例如模型请求调用 `Edit`，随后出现“工具未执行  denied  Edit”，说明这次修改未获批准。

## 会话与记忆

### 继续上次的对话

在同一工作目录重新启动时，CodeTrail 会恢复最近成功保存的会话，并展示最近 3 次交互。恢复过程不会请求模型或重新执行旧工具。项目根目录与子目录分别管理会话。

| 命令 | 作用 |
|---|---|
| `/sessions` | 列出当前工作目录的会话，`*` 表示当前会话 |
| `/resume <ID>` | 用完整 ID 切换到指定会话，下次启动优先恢复它 |
| `/history`、`/history all` | 查看近期交互或当前仍保留的全部历史 |
| `/plan`、`/plan clear` | 查看或清空本会话的任务清单，保留对话历史 |
| `/new` | 新建空会话，保留原会话 |
| `/clear` | 清空当前会话的消息、计划、摘要、轮数与用量，并覆盖已保存的快照 |

每个会话保留一份最新快照。一次任务正常返回并通过校验后，程序会尝试保存。若任务异常中断，可以用 `/exit` 退出，再从原目录启动以恢复上次快照。运行到一半的命令、审批和协程无法从快照继续。

### 让新会话沿用项目约定

可以直接说“请记住，本项目用 pytest 运行测试”，也可以用本地命令管理记忆。

```text
/memory add test_framework --tags=测试,pytest 本项目使用 pytest 运行测试。
/memory search 测试
/memory
```

假设查到的记录编号为 2，后来项目改用 unittest，可以一起更新正文和关键词。

```text
/memory update 2 --tags=测试,unittest 本项目使用 unittest 运行测试。
```

- **写入**　模型通过 `SaveMemory` 提出内容。相同工作目录和 `key` 对应同一条记录，换键可能产生重复。每次新增、更新或删除都要单独输入 `y` 或 `yes` 确认，直接回车会拒绝。单次模式只允许读取。
- **读取**　主 Agent 每次处理新输入时自动检索一次，优先选取常驻记录，再按关键词匹配普通记录。模型还可以用 `SearchMemory` 补查。`/memory help` 可查看所有管理命令。
- **保存范围**　`/new`、`/clear` 和 `/compact` 都会保留项目记忆。会话和记忆以明文保存在本地 SQLite 中，选中的内容会随请求发给模型。请勿保存密钥或令牌。

### 控制长对话的上下文

每次主模型请求前，CodeTrail 都会估算系统提示词、历史、工具定义和输出预留占用的空间。超出预算时，可以把较早的完整交互合并成摘要，或只在本次请求里发送长工具输出的首尾预览。压缩时会保留工具调用与对应结果的配对关系。

输入 `/compact` 可手动生成摘要。摘要经校验通过后会替换旧消息并尝试保存，`/history all` 无法找回已被摘要替代的原文。工具输出预览只影响发送的副本。若没有可摘要的旧交互，或最新输入仍然太大，可以缩小任务范围、减少工具输出，或用 `/new` 另开会话。

## Skill 与 MCP

**Skill 提供完成任务的步骤，MCP 让 CodeTrail 调用外部服务提供的工具。** 两者可以一起使用，例如按审查指南检查改动，再通过已连接的服务查询相关资料。

### Skill 任务指南

项目包含[代码审查](.codetrail/skills/code-review/SKILL.md)和[编写测试](.codetrail/skills/write-test/SKILL.md)两份示例。启动时只加载名称和描述，模型可以按需调用 `LoadSkill` 读取正文。也可以直接指定指南，让第一次请求就带上完整步骤。

```text
/skills
/skill code-review 审查 src/codetrail/agent.py 的工具调度逻辑
/skill write-test 为 normalize_key 补充边界测试
```

自定义指南放在 `~/.codetrail/skills/<名称>/SKILL.md` 或 `<工作目录>/.codetrail/skills/<名称>/SKILL.md`。项目同名指南优先。新增或修改目录信息后执行 `/skills reload`。加载指南不会自动执行脚本，后续工具仍按权限规则处理。

### MCP 工具接入

CodeTrail 启动时连接已配置的 MCP 服务，发现并注册工具。下面的例子使用项目自带的[演示服务](src/codetrail/mcp_demo.py)。在已激活虚拟环境的项目根目录，选择一种方式运行。

**stdio** 由 CodeTrail 按[示例配置](mcp.stdio.example.json)启动本地子进程。

```bash
python -m codetrail --config mcp.stdio.example.json
```

**Streamable HTTP** 连接独立运行的服务。先在一个终端启动本地演示服务，再从另一个终端加载 [HTTP 示例配置](mcp.http.example.json)。

```bash
# 终端一
python -m codetrail.mcp_demo --transport streamable-http --port 8000

# 终端二
python -m codetrail --config mcp.http.example.json
```

输入 `/mcp` 检查连接和工具名，再要求“请使用 demo 的 add_numbers 计算 12 + 30”。核对工具调用记录中的参数及返回值 `42`。查看连接状态不调用模型，提交自然语言任务会请求模型。

日常使用时，可把示例中的 `mcp_servers` 合入项目 `codetrail.json` 后重启。接入兼容的远程服务时填写完整 MCP 地址，通过 `headers_from_env` 引用环境变量中的认证头。当前支持 MCP Tools。演示 HTTP 服务仅监听本机且没有认证。**stdio 程序会在工具审批之前启动，请先检查配置中的启动命令。**

## 配置参考

### 文件位置与生效顺序

| 位置 | 用途 |
|---|---|
| `.env` | 从进程启动目录加载，补充尚未设置的环境变量 |
| `~/.codetrail/codetrail.json` | 当前用户的全局配置 |
| `<工作目录>/codetrail.json` | 项目配置，同名字段优先于全局配置。`mcp_servers` 整体覆盖 |
| `~/.codetrail/sessions.db` | 会话快照与项目记忆，按工作目录区分 |
| `~/.codetrail/traces.db` | 每次任务的执行指标，按工作目录查询，`/clear` 不会删除 |
| `~/.codetrail/history` | 供终端上、下键翻阅的输入记录 |

`-C` 改变工作目录，但不改变 `.env` 的查找位置。`--config <文件>` 只加载指定的 JSON，跳过默认全局和项目 JSON，仍读取环境变量。

模型凭据和地址优先使用环境中的非空值。模型名先取 `CODETRAIL_MODEL` 或 `ANTHROPIC_MODEL`，结果等于代码默认值时才应用 JSON 中的 `model`。可以用 `--model` 明确指定本次模型。检查配置时用 `/config path` 查看默认路径，`/config` 查看生效值。

### 常用参数

| JSON 字段 | 默认值 | 控制范围 |
|---|---:|---|
| `max_tokens` | 8192 | 单次主模型请求的输出上限 |
| `max_turns` | 50 | 一条用户输入允许的主模型调用轮数 |
| `auto_compact` | `true` | 超预算时自动尝试摘要或工具输出预览 |
| `context_budget` | 32000 | 单次请求的估算总预算，包含输出预留 |
| `summary_max_tokens` | 8192 | 单次摘要请求的输出上限 |
| `compact_keep_recent` | 12 | 尽量保留的原始消息条数，实际按完整交互划分 |
| `memory_top_k` | 5 | 一次检索最多交给模型的记忆条数 |
| `memory_max_tokens` | 1000 | 记忆片段可占用的估算 Token 上限 |

这些字段也可通过 `CODETRAIL_` 加大写字段名设置，例如 `CODETRAIL_CONTEXT_BUDGET`。JSON 中的显式值覆盖对应环境值。交互中用 `/config set memory_top_k 3` 修改项目设置，用 `/config global memory_top_k 5` 设置全局默认值。全局配置和 MCP 连接变更后请重启。

## 开发与测试

从 [CLI 入口](src/codetrail/main.py) 和[终端交互](src/codetrail/ui.py) 开始，沿 [Agent 主循环](src/codetrail/agent.py) 查看[流式请求](src/codetrail/api_client.py)、[工具注册与执行](src/codetrail/tools/base.py)和[子任务委派](src/codetrail/sub_agent.py)。

| 机制 | 源码入口 |
|---|---|
| 上下文管理 | [交互边界](src/codetrail/history.py)、[预算与摘要](src/codetrail/compaction.py) |
| 任务规划 | [清单状态和校验](src/codetrail/planning.py)、[TodoWrite 工具](src/codetrail/tools/todo_tool.py) |
| 测试验证与自我纠错 | [验证条件与执行结果](src/codetrail/verification.py)、[主循环与反馈](src/codetrail/agent.py) |
| 会话与记忆 | [状态校验](src/codetrail/session_state.py)、[会话存储](src/codetrail/session_store.py)、[记忆存储](src/codetrail/memory_store.py)、[记忆检索](src/codetrail/memory_retrieval.py) |
| 扩展能力 | [Skill 目录](src/codetrail/skills.py)、[MCP 客户端](src/codetrail/mcp_client.py) |
| 命令执行 | [进程启动、超时与清理](src/codetrail/tools/bash_tool.py) |
| 执行轨迹 | [步骤计时、层级记录与 SQLite 存储](src/codetrail/tracing.py) |

安装开发依赖并激活虚拟环境后，可先用模拟模型和临时数据库运行以下测试，无需付费模型。

```bash
python -m pytest tests/unit/test_memory.py tests/unit/test_skills.py tests/unit/test_tracing.py tests/unit/test_planning.py -q
python -m pytest tests/unit/test_verification.py tests/integration/test_verification.py -q
python -m pytest tests/unit/test_session_store.py tests/unit/test_history_compaction.py tests/unit/test_compaction.py -q
```

运行完整测试使用 `python -m pytest tests -q`。部分集成测试会创建本地进程、监听本机临时端口或检查进程退出，需要相应的系统权限。

<details>
<summary>第三方代码版权与许可声明</summary>

```text
MIT License

Copyright (c) 2025 nanobot contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

</details>
