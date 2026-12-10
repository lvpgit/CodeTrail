# CodeTrail

基于 Python 的轻量终端 Agent，通过文件操作与命令执行，辅助完成编程和本地自动化任务。

CodeTrail 基于 [nanocode](https://github.com/nanocode-project/nanocode) 二次开发。本版本是后续功能开发的起点，完成项目命名与入口统一；原有 Agent 主循环、工具体系和子 Agent 能力来自上游。项目遵循 MIT 许可证，原始版权声明保留在 [LICENSE](LICENSE) 中。

## 当前能力

- 通过 Anthropic SDK 发起流式模型请求，循环执行工具并回传结果。
- 读取、写入、编辑和搜索文件，执行命令，向用户提问。
- 并发调度只读工具，顺序执行其他工具；交互模式支持人工批准。
- 将任务委托给独立消息上下文的子 Agent。
- 显示累计 Token 用量，提供 `/help`、`/clear`、`/compact`、`/usage`、`/config`、`/exit`。

典型任务包括修改 Python 函数并运行已有测试、整理 Markdown 文档、通过脚本处理本地 CSV/JSON 文件。具体能力取决于模型、工具、权限和本地环境。

当前 `/compact` 是消息裁剪，不生成摘要；模型对话保存在内存中，尚不支持完整会话保存与恢复。人工批准和危险命令规则不提供系统沙箱隔离。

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
python -m pytest tests -q -k "not test_blocked_commands_return_error"
```

这里排除上游遗留的危险命令用例：该用例会把危险字符串直接交给工具执行，目前尚未用模拟子进程隔离。后续修正测试隔离后，再纳入完整测试集。测试通过情况应以实际运行结果为准。

后续上下文管理、工具执行可靠性、会话恢复等改进，在实现和验证后再记录为新增能力。`pic/` 中保留的是上游展示资源，未作为 CodeTrail 的运行验证或新品牌图标。
