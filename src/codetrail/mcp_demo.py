"""可独立运行的示例 MCP 服务，只查询内置资料，不访问模型、数据库或用户文件。"""

import argparse

from mcp.server import MCPServer

server = MCPServer("CodeTrail demo", log_level="WARNING")
TOPICS = {
    "sessions": "会话保存到 SQLite；启动时按工作目录恢复最近保存的消息与摘要。",
    "compaction": "摘要旧消息，保留近期完整交互；不拆散工具调用与结果。",
    "mcp": "MCP 工具经注册表交给模型选择，执行前沿用主 Agent 的权限判断。",
}


@server.tool()
def lookup_topic(topic: str) -> dict[str, str]:
    """查询示例项目资料；topic 可选 sessions、compaction 或 mcp。"""
    if topic not in TOPICS:
        raise ValueError("Unknown topic; choose sessions, compaction or mcp")
    return {"topic": topic, "description": TOPICS[topic]}


@server.tool()
def add_numbers(a: int, b: int) -> int:
    """返回两个整数的和，用于验证工具参数和结果是否正确传输。"""
    return a + b


def main() -> None:
    """按命令行参数运行 stdio 或 HTTP 服务；HTTP 默认仅监听本机。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.transport == "stdio":
        server.run(transport="stdio")
    else:
        server.run(transport="streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
