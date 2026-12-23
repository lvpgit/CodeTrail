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
阅读 src/codetrail/core/agent.py，解释一次用户输入为什么会触发多次模型请求。只读代码，不修改文件。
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
| 查清之前那次订单查询实际返回了什么 | `RecallToolResult` 可以按引用分段取回通用清理省略的原文，无需再次查询订单系统 |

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

输入 `/trace` 查看每次验证的退出码和纠错反馈。只想了解测试现状时，可以直接要求“只运行测试并报告结果，不要改代码”。

主 Agent 负责修改代码、运行已有测试，独立验证器 [Verifier](src/codetrail/core/verifier.py) 负责找出已有断言遗漏的场景。普通对话中，本轮通过 `Edit` 或 `Write` 改过文件并跑通 pytest 后，程序才会请求验证器。明确要求验证时（如 `/verify`），已有测试通过即可触发。验证器可以提出 [RunExtraTests](src/codetrail/tools/extra_tests_tool.py) 补测，也可以用 `SkipExtraTests` 说明跳过原因。

每次复核会用同一个模型发起独立请求，发送本轮需求、相关源码及测试片段和 pytest 结果。仅在强制补测因输出达到上限而截断时，程序会再请求一次最小用例，两次请求都计入用量。`/trace` 能查看验证器的调用和决策。若要求已有测试与补测都通过，请使用下面的命令。验证器未能给出有效用例时，强制补测会明确报告未完成。

```text
/verify --extra 修复 average 函数，保留小数，空列表返回 0
```

例如补测发现 `average([])` 抛出除零错误，程序会在本轮保存失败用例。模型通过 `Edit` 或 `Write` 改变文件内容，按原范围重跑已有测试并通过后，程序自动复测同一份用例。只重跑已有测试不会重复触发这次失败的补测。若模型发现断言与需求冲突，可调用 `ReportTestConflict` 说明依据并停止，任务仍记为未验证。

交互模式默认在执行前展示补测源码供审核。测试文件在临时目录，用完删除，Python 代码仍以当前用户权限在本机运行。自动批准和单次提示模式会跳过询问。模型可能漏掉边界条件或写错断言，补测结果仍需结合需求判断。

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

每次主模型请求前，CodeTrail 都会估算系统提示词、历史、工具定义和输出预留占用的空间。默认总预算为 524,288 Token，扣除 32,768 Token 输出预留后，输入可用约 491,520 Token。接入窗口较小的模型时，请按服务商限制调低这两项。超出预算时，可以把较早的完整交互合并成摘要，或只在本次请求里发送长工具输出的首尾预览。压缩时会保留工具调用与对应结果的配对关系。

**旧工具输出什么时候会被批量省略？** 主请求默认保护最近两轮，再向前保留约 20,000 Token 的普通工具输出。对更早的成功结果，扣除占位说明、恢复工具定义和已有去重收益后，整批至少能再省 5,000 Token 才采用。适用于搜索、日志、MCP 查询等文本结果。人工答复、技能、错误和 pytest 验证等重要记录跳过这一步。用 `/trace` 查看“批量清理旧工具结果”。

**模型后来又需要原文怎么办？** 通用清理会留下 `ref`。主模型可调用只读工具 [RecallToolResult](src/codetrail/tools/recall_tool.py)，每次最多取回 2,000 个字符。工具只读取本次请求中带引用的历史输出，不会重新执行命令或调用 MCP。原文被摘要替换或清空后，旧引用失效。调用工具后的模型请求仍会消耗 Token。

**找到文件后，模型还会反复看到整个目录吗？** 如果某轮先用 `Glob` 或 `ListDir` 找文件，之后只读了其中一个，后续主请求可以用一行说明代替长列表。原始列表还在会话中时，用户追问“最初的列表里还有哪些文件”，程序会把它重新发给模型。输入 `/trace` 可查看“省略旧文件列表”。

**重复读取同一文件时会发生什么？** 每次 `Read` 仍然读取磁盘。估算预算前，程序先比较同一文件的读取结果。例如先读第 1～80 行，再读第 51～100 行，若第 51～80 行完全一致，就只在第一次结果中用简短说明代替这段正文。最新结果和两次调用记录都保留。去重只影响模型请求，不改写已保存的正文。用 `/trace` 查看缩短的结果数和估算减少的输入量。

输入 `/compact` 可手动生成摘要。压缩后，模型能看到**历史摘要 + 少量早期用户原话 + 近期对话 + 当前请求**。

**本轮输入很长怎么办？** 自动压缩时，程序保留完整用户输入。旧历史很短或仅当前任务就超限时，先尝试缩短工具结果，再按剩余空间临时降低这一次的输出上限。其他情况优先摘要旧交互。例如总预算为 524,288，精简后输入仍占 500,000 时，本次输出上限可以从 32,768 调到 24,288。下一次请求重新计算，不修改配置。

自动调整通常至少给输出留 1,024 个 Token，配置更小时沿用配置。摘要请求也会独立计算自己的上限。临时上限可能使回答提前结束，终端会提示。若完整输入、系统提示词、工具定义和最低输出空间仍放不下，程序会停止并说明预算不足，不会截断用户原话发送。

**如果新摘要更长怎么办？** 程序先试算替换前后的主请求大小。新摘要没省空间时，`/compact` 会保留原对话并提示跳过。自动压缩时，只有原历史经过本地调整后符合预算才能继续。空摘要、摘要输出截断等错误仍会中止本次压缩。用 `/trace` 查看原因，已经发生的摘要请求计入用量。

**保留哪些近期对话？** 需要摘要时，从最新一轮往前累计原文大小，默认目标为 20,000 个估算 Token。每轮包含用户输入、助手回复以及中间的工具调用和结果。放不下某一轮时，该轮和更早的对话一起进入摘要。最新一轮始终保留。若原文都在目标内，手动压缩会跳过。自动压缩还会检查整次请求能否放下，必要时再减少保留的轮数。

**怎样保留早期要求？** 程序从移入摘要的对话中优先保留较新的完整用户原话，跳过工具返回的日志和程序附加的 Skill 指南。后来的更正和当前请求优先。选取原话在本地完成，无需额外调用模型。

摘要和选中的原话随会话保存，`/history all` 可查看保留内容。未保留的旧消息无法从快照找回。原话占用剩余预算，空间紧张时会少发或不发。用 `/config set compact_user_tokens 0` 可以关闭。

`Read` 返回的带行号文本超过 10 万字符时，工具保留所读范围的首尾，标明总行数和缺失行号。若请求仍超出预算，程序只在发送副本中进一步缩短预览，重新标出缺失范围。模型可以指定 `start` 和 `end` 补读当前文件，例如用 `start=450, end=470` 查看第 460 行附近的内容。文件修改后，补读会看到新版本。

若没有可摘要的旧交互，或最新输入仍然太大，可以缩小任务范围、减少工具输出，或用 `/new` 另开会话。

## Skill 与 MCP

**Skill 提供完成任务的步骤，MCP 让 CodeTrail 调用外部服务提供的工具。** 两者可以一起使用，例如按审查指南检查改动，再通过已连接的服务查询相关资料。

### Skill 任务指南

项目包含[代码审查](.codetrail/skills/code-review/SKILL.md)和[编写测试](.codetrail/skills/write-test/SKILL.md)两份示例。启动时只加载名称和描述，模型可以按需调用 `LoadSkill` 读取正文。也可以直接指定指南，让第一次请求就带上完整步骤。

```text
/skills
/skill code-review 审查 src/codetrail/core/agent.py 的工具调度逻辑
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
| `max_tokens` | 32768 | 主模型和子 Agent 单次请求的输出上限 |
| `verifier_max_tokens` | 16384 | 验证器首次生成补测时的输出上限 |
| `verifier_retry_max_tokens` | 32768 | 强制补测截断后精简重试的输出上限，实际值还受剩余上下文预算限制 |
| `max_turns` | 50 | 一条用户输入允许的主模型调用轮数 |
| `auto_compact` | `true` | 主请求超预算时自动尝试摘要、工具结果预览或临时调整输出上限 |
| `deduplicate_reads` | `true` | 在主请求和摘要请求内分别省略重复的读取内容。可用 `/config set deduplicate_reads false` 关闭 |
| `prune_search_results` | `true` | 仅在主请求中省略已用于定位文件的旧列表。可用 `/config set prune_search_results false` 关闭 |
| `prune_tool_results` | `true` | 通用清理开关。用 `/config set prune_tool_results false` 关闭，不影响专项清理 |
| `tool_prune_protect_tokens` | `20000` | 最近两轮之外额外保护的普通工具正文预算，达到阈值的整条结果也保留 |
| `tool_prune_min_tokens` | `5000` | 整批至少需要额外省下的估算输入 Token。两个清理阈值都填正整数 |
| `context_budget` | 524288 | 单次请求的估算总预算，包含输出预留 |
| `summary_max_tokens` | 8192 | 单次摘要请求的输出上限 |
| `compact_recent_tokens` | 20000 | 生成摘要时，近期完整交互的估算 Token 目标。设为 0 切回按条数保留 |
| `compact_keep_recent` | 12 | 只有 `compact_recent_tokens=0` 时使用，按消息条数选择完整交互 |
| `compact_user_tokens` | 4096 | 已摘要的用户原话及说明最多占用的估算 Token 数，0 关闭 |
| `memory_top_k` | 5 | 一次检索最多交给模型的记忆条数 |
| `memory_max_tokens` | 2000 | 记忆片段可占用的估算 Token 上限 |

这些字段也可通过 `CODETRAIL_` 加大写字段名设置，例如 `CODETRAIL_CONTEXT_BUDGET`。JSON 中的显式值覆盖对应环境值。交互中用 `/config set memory_top_k 3` 修改项目设置，用 `/config global memory_top_k 5` 设置全局默认值。全局配置和 MCP 连接变更后请重启。

验证器的两项上限独立于主模型。调用 `/trace` 可以对照每次请求的输出上限、实际输出量和停止原因。按需补测和独立评测都只用首次上限。

## 开发与测试

```text
src/codetrail/
├── main.py、terminal/   命令入口、终端交互和斜杠命令
├── config/             配置文件、环境变量与运行参数
├── core/               Agent 主循环、子任务、规划、验证和 Skill
├── llm/                系统提示词和模型请求
├── tools/、mcp/         工具注册与执行、MCP 服务接入
├── context/            历史消息、上下文压缩与工具结果清理
├── session/            会话恢复和执行轨迹
└── memory/             项目长期记忆的存储与检索
```

从 [CLI 入口](src/codetrail/main.py) 和[终端交互](src/codetrail/terminal/ui.py) 开始，沿 [Agent 主循环](src/codetrail/core/agent.py) 查看[流式请求](src/codetrail/llm/api_client.py)、[工具注册与执行](src/codetrail/tools/base.py)和[子任务委派](src/codetrail/core/sub_agent.py)。

| 机制 | 源码入口 |
|---|---|
| 上下文管理 | [交互边界](src/codetrail/context/history.py)、[预算与摘要](src/codetrail/context/compaction.py)、[长文件预览](src/codetrail/context/read_preview.py) |
| 任务规划 | [清单状态和校验](src/codetrail/core/planning.py)、[TodoWrite 工具](src/codetrail/tools/todo_tool.py) |
| 测试验证与自我纠错 | [验证条件与执行结果](src/codetrail/core/verification.py)、[主循环与反馈](src/codetrail/core/agent.py) |
| 会话与记忆 | [状态校验](src/codetrail/session/state.py)、[会话存储](src/codetrail/session/store.py)、[记忆存储](src/codetrail/memory/store.py)、[记忆检索](src/codetrail/memory/retrieval.py) |
| 扩展能力 | [Skill 目录](src/codetrail/core/skills.py)、[MCP 客户端](src/codetrail/mcp/client.py) |
| 命令执行 | [进程启动、超时与清理](src/codetrail/tools/bash_tool.py) |
| 执行轨迹 | [步骤计时、层级记录与 SQLite 存储](src/codetrail/session/tracing.py) |

安装开发依赖并激活虚拟环境后，可先用模拟模型和临时数据库运行以下测试，无需付费模型。

```bash
python -m pytest tests/unit/test_memory.py tests/unit/test_skills.py tests/unit/test_tracing.py tests/unit/test_planning.py -q
python -m pytest tests/unit/test_verification.py tests/integration/test_verification.py -q
python -m pytest tests/unit/test_session_store.py tests/unit/test_history_compaction.py tests/unit/test_compaction.py -q
```

运行完整测试使用 `python -m pytest tests -q`。部分集成测试会创建本地进程、监听本机临时端口或检查进程退出，需要相应的系统权限。

## 独立评测

[评测目录导航](evals/README.md)列出了框架、专项实验、阶段性对照和题库的位置。阅读执行流程从 `framework/` 开始，查看每个实验组开启的能力从 `experiments/groups.py` 开始。

在仓库根目录运行 [评测入口](evals/run.py)，与日常对话分开。默认回放预设模型回复，实际执行工具和独立评分。需要安装开发依赖中的 pytest。

```bash
python -m evals.run --list
python -m evals.run --task fix-add --task fix-average
python -m evals.run --compare
```

预设的 `fix-average` 只修复了小数问题，公开测试通过，但隐藏的空列表用例失败。离线结果只用于检查流程。每批报告按开始时的北京时间保存到 `evals/reports/YYYY-MM-DD/HH-MM-SS/`，同一秒内的后续批次追加 `-02`、`-03` 等序号。每批包含 `report.md`、`summary.json`、`results.jsonl`。

阅读报告时先看“分项成绩”。功能正确率按答案、文件或公开与隐藏测试判定。指令遵循率检查正常结束的修改题是否按约定回复，并在要求时先复现问题。完整任务仍须满足全部验收条件。自我纠错率只统计修改后遇到的公开用例失败和无争议的补测失败。没有纠错机会时显示横线。

例如代码通过全部测试，最终回复却是“DONE，已修复”，功能通过，完整任务仍失败。可在“每次执行”查看回复类别和停止原因。程序只记录类别，不保存最终回复正文。`summary.json` 中的 `overall` 汇总整批，`groups` 按组统计。耗时、Token 和缓存读取单列。

在 `report.md` 的“失败材料”列可查看未通过的修改类任务。每次失败单独保存在 `failures/<题号>-<组别>-<重复编号>/`，包含最终文件 `candidate/`、改动 `changes.diff` 和代码题的测试详情 `pytest.txt`。整题失败时，每次补测的源码都会按日志编号保存为 `extra-编号.py.txt`，包括已经通过的补测。超时只保留当时已有的内容。附件可能包含生成的代码和隐藏断言，分享前请检查。

默认题库有 10 题，`--compare` 依次运行基础组、开启 TodoWrite 的规划组、再加 pytest 强制验证的完整组。可用 `--repeat 3` 重复运行。每题默认最多 12 轮、120 秒。

用 `--compare-verification` 比较只跑已有测试的 `full` 和强制补测的 `enhanced`。加 `--include-auto` 可加入独立验证器按需补测的 `auto`，也可以用 `--variant auto` 单独运行。三组只选 Python 题，使用同一份公开测试和隐藏验收。`full` 不请求验证器，另外两组在公开测试通过后才请求验证器。离线示例预设了空列表遗漏和修复步骤，报告区分补测总次数和其中的自动复测次数。打开“自主补测决策”表，可以对照模型选择的原因、实际补测次数和隐藏验收结果。

```powershell
python -m evals.run --task fix-average --compare-verification --include-auto
python -m evals.run --dataset agent-v2 --pilot --compare-verification --include-auto --list
```

[专项题集 agent-v1](evals/datasets/agent-v1/manifest.json) 按题目配对比较规划、验证和纠错表现。`--pilot` 选 P2、V1、C2 各两组各一次，共 6 次。去掉它会按清单跑 12 题 × 2 组 × 3 次，共 72 次。可用 `--task V1 --repeat 1` 单独选题。

[进阶题集 agent-v2](evals/datasets/agent-v2/manifest.json) 有 9 道 Python 修复题。原命令 `--pilot` 选 3 道试跑题，`--holdout` 选另 6 道。后 6 道已经用于分析失败和调整验证流程，后续归入开发回归集。

### 回归检查和独立对照

| 题集 | 使用场景 | 默认安排 |
| --- | --- | --- |
| [agent-regression](evals/datasets/agent-regression/manifest.json) | 复查 P5、P6、V5、V6、C5、C6，沿用原题文件 | 6 题 × 2 组 × 1 次 |
| [agent-v3](evals/datasets/agent-v3/manifest.json) | 30 道新编 Python 任务，覆盖解析、统计查询、时间计算、状态管理、跨模块协作和 Agent 工具逻辑 | 30 题 × 2 组 × 1 次 |

两份新清单默认比较 `full` 和 `enhanced`，每次最多 20 轮、300 秒。加入按需补测组后，30 道新题共运行 90 次。清单中的难度是出题时的预估。

```powershell
# 只预览分组与次数
python -m evals.run --dataset agent-regression --list
python -m evals.run --dataset agent-v3 --holdout --list
python -m evals.run --dataset agent-v3 --holdout --compare-verification --include-auto --list

# 离线校准新题，再回放回归集
python -m pytest -q evals/calibration/test_agent_v3.py
python -m evals.run --dataset agent-regression --concurrency 3
```

```powershell
# 先核对题目、组别和运行次数，不请求模型
python -m evals.run --dataset agent-v1 --pilot --list

# 首次使用时在 Docker 中构建 pytest 镜像，只发送 Dockerfile
Get-Content -Raw -Encoding UTF8 evals/Dockerfile | docker build -t codetrail-pytest:3.13 -

# 真实试跑，可能产生费用。去掉 --live 则离线回放
python -m evals.run --dataset agent-v1 --pilot --live --pytest-image codetrail-pytest:3.13
```

一次执行可能请求模型多次。在线代码题用 `--pytest-image` 让公开测试、补充测试和隐藏测试分别运行在禁网容器中。另一选项 `--allow-local-code` 会直接在本机运行模型生成的 Python，仅适用于已隔离的环境。只读题可直接用 `python -m evals.run --live --task find-handler`。

### 多轮上下文评测

用 [context-v1](evals/datasets/context-v1/manifest.json) 检查 Agent 能否同时保留早期要求和后续更正。以下命令离线回放 4 道试跑题，共 10 次会话。

```powershell
python -m evals.run --dataset context-v1 --pilot --concurrency 3
```

原分组保持关闭原话的基线。加 `--compare-quotes` 可比较同一道题开启和关闭原话的表现，4 道试跑题共 8 次会话。固定压缩点比较 `summary` 和 `summary-quotes`，自动触发比较 `automatic` 和 `automatic-quotes`。在 `results.jsonl` 的摘要事件中，`quote_count` 和 `quote_tokens` 分别记录压缩时保留的原话条数和估算开销。

用 `--compare-recent` 比较按条数和按 Token 保留近期对话。两组都开启早期原话。下面两道题要求根据多次更正填写发布单，只改变读取日志的时机。先读日志再更正参数的 [release-early-log.json](evals/datasets/context-recent/tasks/release-early-log.json) 检查能否多留短问答。临近提交才读日志的 [release-late-log.json](evals/datasets/context-recent/tasks/release-late-log.json) 检查长日志是否进入摘要。

```powershell
python -m evals.run --dataset context-recent --pilot --compare-recent
```

报告列出每次成功压缩后保留的消息数和估算 Token。没有替换历史时，报告会区分跳过和中断，并说明原因。逐轮记录在 `results.jsonl` 中。

看结果时可以先查三项。**摘要用量**含生成后未采用的摘要，已经计入总量。**交卷补读**统计最终一轮再次读取先前日志的次数。**内嵌对象检查**帮助判断模型是否给正确的 JSON 多加了说明文字或代码围栏。整份答案无法解析时，严格判分仍算失败。

把 `--pilot` 换成 `--holdout` 可运行 [8 个对照用例](evals/datasets/context-recent/manifest.json)，两组共 16 次会话。前 6 个用例共用一份故障处置单，要求结合用户更正和日志中的错误码、服务名填写 8 个字段。第 8 轮检查是否需要摘要，表头的轮数从检查后算起，包含最终提交。

| 日志长度 | 再对话 1 轮 | 再对话 3 轮 | 再对话 5 轮 |
|---|---|---|---|
| 180 行 | [incident-180-1.json](evals/datasets/context-recent/tasks/incident-180-1.json) | [incident-180-3.json](evals/datasets/context-recent/tasks/incident-180-3.json) | [incident-180-5.json](evals/datasets/context-recent/tasks/incident-180-5.json) |
| 850 行 | [incident-850-1.json](evals/datasets/context-recent/tasks/incident-850-1.json) | [incident-850-3.json](evals/datasets/context-recent/tasks/incident-850-3.json) | [incident-850-5.json](evals/datasets/context-recent/tasks/incident-850-5.json) |

另两题依靠实际预算触发自动压缩。[sync-cutover.json](evals/datasets/context-recent/tasks/sync-cutover.json) 检查多次读取日志后能否保留同步参数及更正，[export-retry.json](evals/datasets/context-recent/tasks/export-retry.json) 检查跨多次压缩后能否准确提交导出配置和日志中的校验值。

```powershell
python -m evals.run --dataset context-recent --holdout --compare-recent --concurrency 3
```

默认离线回放。真实运行需额外加 `--live`，会产生模型费用。固定轮次和自动压缩分开统计。报告区分最终答案与完整任务，完整任务还要求中间轮只回复 `OK`，并按题意读取整份日志。两组没有在同一题、同一次重复中都通过时，节省比例显示为 `—`。

先看 `report.md` 的“失败定位”。例如中间轮要求只回复 `OK`，模型却补充了解释，即使最终 JSON 正确，完整任务仍会失败。JSON 无法解析时不显示字段得分。解析出对象后，报告区分缺字段、类型错误、值错误和额外字段。详细类别保存在 `results.jsonl` 的 `trace[].ack_kind` 和 `context.json_issues`。

比较用量时只配对双方都完整通过的同题同次会话。离线回放只估算输入。真实评测的上下文专项统计完整输入和输出，包含缓存读写及摘要请求，不能直接换算为费用降幅。

**为什么交卷时用得更少，整段对话却可能用得更多？** 以从 850 行日志提取错误码和服务名、下一轮提交处置单的 [incident-850-1.json](evals/datasets/context-recent/tasks/incident-850-1.json) 为例。2026 年 12 月 22 日用 `deepseek-v4.1-flash-1017` 跑上述 8 道题，每组各一次。按第 8 轮结束后检查压缩的规则，两组在这道题都完整通过。

| 保留方式 | 前 8 轮主模型 Token | 生成摘要 Token | 交卷轮 Token | 整段 Token |
|---|---:|---:|---:|---:|
| 12 条消息 | 32,394 | 1,021 | 11,803 | 45,218 |
| 6,000 Token | 32,558 | 11,819 | 4,299 | 48,676 |

按条数保留时，长日志留在近期原文里，生成的摘要没省空间，程序跳过了替换。按 Token 保留时，模型总结了长日志，交卷时又局部补读了一次。交卷轮少用 7,504 个 Token，生成摘要多用 10,798 个，加上前 8 轮主模型的差异，整段多用 3,458 个。这是本轮唯一双方都完整通过的题，不能据此判断哪种策略总体更省。

### 从相同的对话历史开始比较

如果希望排除模型在压缩前的回复差异，可以加 `--fixed-history`。下面的命令只选表中 6 道有固定检查点的处置单题，两个保留策略共跑 12 次。默认离线，追加 `--list` 可预览题目。

```powershell
python -m evals.run --dataset context-recent --holdout --compare-recent --fixed-history --concurrency 3
```

每道题先在本地生成一次前 8 轮对话，实际读取题目日志，预设中间回复为 `OK`。两组分别恢复这份快照，再执行压缩检查和剩余对话。报告只统计从压缩检查开始的用量和后续表现，生成快照的步骤不计分。`results.jsonl` 中同题两组的 `history_sha256` 应相同。

加 `--live` 会为摘要和后续对话调用付费模型，前 8 轮仍在本地生成。去掉 `--fixed-history` 可从第一轮开始做端到端评测，包含两道自动压缩题。两种模式的用量起点不同，应分开比较。

### 重复读取去重对照

同一份日志会被实际读取多次。读取两次后按更正提交同步配置 [sync-cutover.json](evals/datasets/context-recent/tasks/sync-cutover.json)（R09），读取三次后提交导出计划和校验值 [export-retry.json](evals/datasets/context-recent/tasks/export-retry.json)（R10）。下列命令只做离线回放。

```powershell
python -m evals.run --dataset context-recent --compare-dedup --task sync-cutover --task export-retry --concurrency 2
```

上下文评测的原有组保持关闭去重。`--compare-dedup` 固定近期原文和用户原话预算，对比关闭去重的 `-recent` 组和开启去重的 `-dedup` 组。先检查任务是否完成、读取次数是否符合要求，再比较摘要次数和整段会话用量。单次请求省略的内容可能改变后续压缩时机，不能直接累加作为整段节省量。

### 旧文件列表对照

先找出构建日志，再按更正后的负责人和优先级提交故障通报，检查后续请求能否省略目录 [locate-build.json](evals/datasets/context-prune/tasks/locate-build.json)（S01）。另一题登记工单后追问最初目录中的 XML 文件，检查能否恢复列表 [revisit-list.json](evals/datasets/context-prune/tasks/revisit-list.json)（S02）。

```powershell
python -m evals.run --dataset context-prune --concurrency 2
```

默认离线回放。两组都开启读取去重，只有 `automatic-prune` 省略旧文件列表。报告分别统计生效次数和整段会话的估算输入量。

### 并发评测

默认串行执行。`--concurrency 3` 让最多 3 次独立答题同时进行。每完成一次答题和评分，空出的名额就可以执行下一项。同一次答题内，模型仍要等工具返回结果才能继续。并发不改变总次数，也不限制每分钟请求数。遇到模型服务限流或 Docker 资源紧张时，可以先调到 2 或 1。

```powershell
# 预览 30 题的双组安排，去掉 --list 可离线回放
python -m evals.run --dataset agent-v3 --holdout --concurrency 3 --list
```

`results.jsonl` 按完成顺序逐条写入，`trial_index` 标记原定顺序。`report.md` 按原定顺序展示，并记录并发上限和整批耗时。

### 单独评测 Verifier

用 [evals.verifier](evals/experiments/verifier/run.py) 独立检查补测能否发现已知缺陷。每题只给验证器公开需求、规则、函数签名和已有测试。生成一份补测后，分别运行在固定的正确版和缺陷版上。报告统计有效补测率、缺陷检出率、正确实现误判率和耗时。

```powershell
# 离线校准六道开发题，执行预设补测，不请求模型
python -m evals.verifier --concurrency 3
# 预览真实请求数量
python -m evals.verifier --live --list
# 真实模型试跑一道题，会产生费用，需准备好本地禁网测试镜像
python -m evals.verifier --live --task V5 --pytest-image codetrail-pytest:3.13
```

可用 `--model` 仅覆盖本批模型。离线回放包含预设漏检和误判，成绩只用于校准。
