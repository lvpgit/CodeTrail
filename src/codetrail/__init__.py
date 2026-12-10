"""CodeTrail：辅助编程与本地自动化的轻量终端 Agent。

使用 Anthropic Messages 协议，可连接提供相同协议的 Anthropic、Qwen/DashScope、KIMI/Moonshot 及兼容代理。用户发送消息后，模型可以请求工具调用；程序执行工具并回传结果，循环直到模型结束回答。

主要模块：config 管理配置；api_client 封装模型接口；agent 调度主循环；sub_agent 执行委托任务；tools 提供工具；prompts 构建提示词；ui 处理终端交互；utils 提供通用辅助函数；main 提供 Click 入口。
"""

__version__ = "0.1.0"
