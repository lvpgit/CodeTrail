# CodeTrail 的 Skill 如何按需加载

**Skill 是写给 Agent 的任务指南。** 例如审查代码时，希望模型先确认改动范围，再检查调用方和测试，最后说明哪些问题能复现。把这些要求写进 `SKILL.md`，以后做同类任务就能复用。

这次开发的是一套加载机制。程序负责找到可用指南、在合适的时机读取正文、把正文交给模型。模型根据指南继续做事，实际读文件、执行命令和调用 MCP 工具仍由原有 Agent 循环调度。

## 先试一次代码审查

从项目根目录正常启动 CodeTrail。项目自带 [code-review](../.codetrail/skills/code-review/SKILL.md) 和 [write-test](../.codetrail/skills/write-test/SKILL.md) 两份示例。

| 在终端输入 | 会发生什么 |
|---|---|
| `/skills` | 显示技能名、来源和描述。只查看目录，不调用模型 |
| `/skills reload` | 重新扫描文件，立即更新目录和可用工具，不调用模型 |
| `请审查 agent.py 的工具调度逻辑` | 由模型根据描述判断是否需要加载 `code-review` |
| `/skill code-review 审查 agent.py 的工具调度逻辑` | 直接读取指定指南，第一次请求就带上任务与正文 |
| `/skill code-review` | 直接按指南发起任务。示例默认查看当前工作区的变更 |

想确认是否真的加载了技能，可以观察自动模式下的 `LoadSkill` 工具记录。手动模式已提前加载正文，无需等待这条工具记录。两种任务都会请求模型，可能产生费用。

## 第一步，启动时只建立目录

启动交互模式或单次任务时，[Agent.reload_skills()](../src/codetrail/agent.py) 调用 [SkillCatalog.reload()](../src/codetrail/skills.py)，依次扫描两个位置。

| 范围 | 路径 |
|---|---|
| 全局 | `~/.codetrail/skills/<技能名>/SKILL.md` |
| 项目 | `<工作目录>/.codetrail/skills/<技能名>/SKILL.md` |

工作目录可以通过 `-C` 指定。有效的项目技能会覆盖同名全局技能，`/skills` 中的 `[project]` 和 `[global]` 表明实际来源。

以简化的代码审查技能为例，文件分成两部分。

```markdown
---
name: code-review
description: 用户要求审查代码或检查 Git 变更时使用。
---

先阅读变更和相关调用方，检查可能引入的回归。
说明问题位置、触发条件、实际影响和修复建议。
只做审查时不要修改文件。
```

扫描时，`_read_header()` 读到第二个分隔符 `---` 就停止。两条分隔符之间是 YAML 元数据，说明“叫什么、什么时候用”。后面的 Markdown 正文说明“具体怎么做”，等选中后再读。这种分阶段提供信息的方式叫**渐进式披露**。

内存索引保存名称、描述、来源和文件路径。每次用户提交任务时，[build_system_prompt()](../src/codetrail/prompts.py) 只把名称和描述放进系统提示词的 `Available Skills` 部分。无论有多少份指南，工具注册表里都只需一个 `LoadSkill`。没有技能时，这个工具和目录都不加入请求。

## 第二步，选中后怎样把正文交给模型

两种入口共用 [SkillCatalog.load()](../src/codetrail/skills.py)。它按名称从索引中找到文件，复查元数据，读取正文，并附上技能所在目录，方便模型定位指南引用的文件。

### 模型自动选择

1. 用户说“帮我审查这次改动”。模型从目录看到 `code-review` 的适用场景，通过 Function Calling 提出一次工具调用。

   ```json
   {
     "type": "tool_use",
     "id": "skill_1",
     "name": "LoadSkill",
     "input": {"name": "code-review"}
   }
   ```

2. Agent 查找并执行 [LoadSkillTool.run()](../src/codetrail/tools/skill_tool.py)。工具只读取指南，返回 `ToolResult`。此时还没有执行代码审查。
3. Agent 将正文放进 `tool_result`，用 `tool_use_id = "skill_1"` 和上面的请求配对，追加到 `messages`。下一轮模型请求才会带上这份指南。
4. 模型读到指南后，可以再请求 `Read`、`Grep`、`Bash` 或已接入的 MCP 工具。Agent 逐次判断权限并回传结果，直到模型回答或达到运行限制。

### 用户手动指定

用户输入 `/skill code-review 审查 agent.py` 时，[ui.py 中的 _expand_skill_command()](../src/codetrail/ui.py) 先读取正文，附在原始命令和任务后面，再把组合后的文本交给 `Agent.run()`。

因此第一条用户消息就包含指南，省去请求模型选择技能的那一轮。手动指定可以确保这份指南被提供给模型，实际遵循哪些步骤仍取决于模型。需要严格保证某个步骤执行时，应在程序里增加检查。

## 第三步，加载之后会保留多久

- **目录和正文都计入上下文预算。** 目录占用系统提示词预算，正文占用消息预算。交互模式下，正常保存会话时两种入口的正文都随消息进入 SQLite。重启只恢复历史，不会重放工具调用。单次 `-p` 模式不保存会话。
- **指南用于当前任务。** 程序没有跨任务的“激活技能”开关。旧正文可能仍在历史中，也可能被摘要。修改文件或执行 `/skills reload` 不会改写已保存的消息。
- **加载指南属于只读操作。** 加载不会自动执行脚本，也不授予新的工具权限。模型可按需通过 `Read` 读取指南引用的文件。其他操作沿用原有审核规则，包括 `--auto` 和 `-p` 的自动批准行为。默认子 Agent 不注册 `LoadSkill`。

## 添加自己的技能

创建 `.codetrail/skills/<技能名>/SKILL.md`，按上面的示例写好元数据和正文，保存为 UTF-8，再执行 `/skills reload`。不需要修改 `codetrail.json` 或 Python 代码。

第一版参考 [Agent Skills 文件格式](https://agentskills.io/specification)，读取 `name` 和 `description`。名称须与目录名一致，限 1–64 个小写英文字母、数字或连字符，连字符不能连续或位于首尾。描述最长 1024 字符，建议写清适用场景。仅修改正文时，下次加载直接读取新内容。添加、移除、改名或修改描述后需要刷新目录。

项目对元数据和正文分别设了 8 KiB、32 KiB 上限。元数据无效时跳过该技能，原因可在 `/skills` 查看。正文为空、过大或文件已删除时，手动命令会提示错误并停止本次提交，自动调用会把错误结果交给模型。过长的说明可以拆到 `references/`，在正文中标明何时读取。

## 如何验证

只查看本地索引可以运行 `codetrail -p "/skills"`，无需模型密钥。开发环境可从项目根目录运行以下离线测试。

```powershell
.\.venv\Scripts\python.exe -B -m pytest tests/unit/test_skills.py tests/unit/test_session_ui.py -k skill -q
```

[加载测试](../tests/unit/test_skills.py) 检查模型收到的请求，验证自动选择时首轮只见目录、下一轮只得到选中指南，以及后续写入仍需审核。[界面测试](../tests/unit/test_session_ui.py) 检查刷新、手动指定和重启恢复。测试用模拟模型指定调用，无法衡量真实模型选择技能的准确率。
