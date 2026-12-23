"""封装 Anthropic 协议客户端，提供异步流、重试辅助函数和累计 Token 统计。

可连接提供 Anthropic 兼容接口的服务。stream_message 产生 text、thinking、tool_use_start 和 done 等事件。自定义重试辅助函数针对 429、5xx 和连接异常；流消费阶段位于该辅助函数之外。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, AsyncGenerator

import anthropic

from codetrail.config.settings import Settings
from codetrail.session.tracing import span

logger = logging.getLogger("codetrail")


# ============================================================================
# Token 用量统计
# ============================================================================

@dataclass
class TokenUsage:
    """会话累计 Token 统计，记录 Anthropic API 返回的四类用量。"""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0

    @property
    def total(self) -> int:
        """输入与输出 Token 数之和。"""
        return self.input_tokens + self.output_tokens

    def add(self, usage: dict[str, Any]) -> None:
        """将 usage 字典中的 input_tokens、output_tokens、cache_read_input_tokens 等计数累加到会话统计。"""
        self.input_tokens += usage.get("input_tokens", 0)
        self.output_tokens += usage.get("output_tokens", 0)
        # SDK 的可选缓存字段可能显式为 None，此时没有可累加的缓存用量。
        self.cache_read_tokens += usage.get("cache_read_input_tokens") or 0
        self.cache_creation_tokens += usage.get("cache_creation_input_tokens") or 0

    def summary(self) -> str:
        """生成单行用量摘要，例如 in=1,234 | out=567 | cache_read=890。"""
        parts = [f"in={self.input_tokens:,}", f"out={self.output_tokens:,}"]
        if self.cache_read_tokens:
            parts.append(f"cache_read={self.cache_read_tokens:,}")
        return " | ".join(parts)


# ============================================================================
# 流事件与响应类型
# ============================================================================

@dataclass
class StreamEvent:
    """一次流式事件。

    type 可为 text、thinking、tool_use_start、thinking_start 或 done；data 保存文本或其他载荷，done 携带完整 AssistantResponse。
    """
    type: str
    data: Any = None


@dataclass
class ToolUseBlock:
    """解析后的 tool_use 块，包含调用 id、工具 name 和参数字典 input。"""
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class TextBlock:
    """模型返回的文本内容块。"""
    text: str


@dataclass
class ThinkingBlock:
    """扩展思考内容块，本项目仅用于显示。"""
    thinking: str


@dataclass
class AssistantResponse:
    """流结束后的完整响应，包含内容块、停止原因和本次 Token 用量。"""
    content_blocks: list[TextBlock | ToolUseBlock | ThinkingBlock]
    stop_reason: str
    usage: dict[str, Any]

    @property
    def text(self) -> str:
        """将响应中的所有 TextBlock 文本连接为一个字符串。"""
        return "".join(
            b.text for b in self.content_blocks if isinstance(b, TextBlock)
        )

    @property
    def tool_uses(self) -> list[ToolUseBlock]:
        """提取响应中的全部 ToolUseBlock 实例。"""
        return [b for b in self.content_blocks if isinstance(b, ToolUseBlock)]

    @property
    def has_tool_use(self) -> bool:
        """当停止原因为 tool_use 时返回 True。"""
        return self.stop_reason == "tool_use"


# ============================================================================
# API 客户端
# ============================================================================

async def request_model(
    client: APIClient, role: str, *, on_event: Callable[[StreamEvent], None] | None = None,
    **request: Any,
) -> AssistantResponse | None:
    """返回一次请求的完整响应，并在轨迹中区分请求的输出上限与实际用量。"""
    with span("model", role=role) as step:
        # 子 Agent 未显式传上限时，真实客户端会沿用共享配置。回放可能没有客户端配置。
        limit = request.get("max_tokens")
        if limit is None and getattr(client, "settings", None) is not None:
            limit = client.settings.max_tokens
        if limit is not None:
            step.data["max_tokens"] = limit
        response = None
        async for event in client.stream_message(**request):
            if on_event:
                on_event(event)
            if event.type == "done":
                response = event.data
        if response is None:
            step.status = "no_response"
            return None
        step.data["stop"] = response.stop_reason
        # 只记录是否有文本和请求的工具名。正文和参数不进入轨迹。
        step.data["has_text"] = bool(response.text.strip())
        if calls := response.tool_uses:
            step.data["tools"] = [call.name for call in calls]
        for key in ("input_tokens", "output_tokens", "cache_read_input_tokens",
                    "cache_creation_input_tokens"):
            if response.usage.get(key) is not None:
                step.data[key] = response.usage[key]
        return response


class APIClient:
    """Anthropic Messages API 的异步流式客户端。

    每个 Agent 会话创建一次，子 Agent 共享父客户端以累计用量。settings 提供凭据、模型和超时；没有可用凭据时抛出 ValueError。
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.usage = TokenUsage()
        self._client = self._build_client()

    def _build_client(self) -> anthropic.AsyncAnthropic:
        """构造底层异步 Anthropic SDK 客户端；没有可用凭据时抛出 ValueError。"""
        api_key = self.settings.effective_api_key
        if not api_key:
            raise ValueError(
                "No API key found. Set ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN."
            )

        kwargs: dict[str, Any] = {
            "api_key": api_key,
            "timeout": self.settings.timeout,
        }
        if self.settings.base_url:
            kwargs["base_url"] = self.settings.base_url

        return anthropic.AsyncAnthropic(**kwargs)

    async def close(self) -> None:
        """结束会话时释放模型客户端持有的 HTTP 连接。"""
        await self._client.close()

    async def reload(self) -> None:
        """按新配置替换 SDK 连接。主 Agent 和子 Agent 仍共用当前客户端。"""
        previous = self._client
        self._client = self._build_client()
        await previous.close()

    # ------------------------------------------------------------------
    # 流式消息调用
    # ------------------------------------------------------------------

    async def stream_message(
        self,
        messages: list[dict[str, Any]],
        system: str | list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
    ) -> AsyncGenerator[StreamEvent, None]:
        """向模型发送一次请求，并逐步返回文本、思考和工具开始等流事件。

        messages 是要发送的历史，system 是本次系统提示词，tools 是可选的工具定义。
        max_tokens 只覆盖本次请求的输出上限，省略时使用 Settings.max_tokens。
        调用方通过 async for 接收事件；流正常读完后，最后一条 done 事件携带完整响应，
        包括正文、工具调用、停止原因和本次用量。累计用量也会在这里更新。
        本方法不执行工具、不追加 Agent 历史；请求或读流异常会向调用方抛出。
        """
        request: dict[str, Any] = {
            "model": self.settings.model,
            "max_tokens": self.settings.max_tokens if max_tokens is None else max_tokens,
            "messages": messages,
            "system": system,
        }
        if tools:
            request["tools"] = tools

        stream_ctx = await self._call_with_retry(request)

        # 消费流并逐个向调用方产生事件。
        # get_final_message() 必须在 async with 内调用，
        # 保证流上下文仍然打开；在 __aexit__ 后调用时，
        # 某些 SDK 版本可能返回已关闭或只累积了一部分的对象，
        # 导致内容块缺失。
        async with stream_ctx as stream:
            async for event in stream:
                etype = event.type

                if etype == "content_block_start":
                    block = event.content_block
                    if block.type == "tool_use":
                        yield StreamEvent("tool_use_start", block.name)
                    elif block.type == "thinking":
                        yield StreamEvent("thinking_start")

                elif etype == "content_block_delta":
                    delta = event.delta
                    if delta.type == "text_delta":
                        yield StreamEvent("text", delta.text)
                    elif delta.type == "thinking_delta":
                        yield StreamEvent("thinking", delta.thinking)

            # 在流上下文仍然打开时获取完整消息；
            # 上面的 async for 已消费完原始事件，
            # 但上下文管理器尚未调用 __aexit__。
            final_message = await stream.get_final_message()

        content_blocks = self._parse_content_blocks(final_message)
        usage_dict = self._extract_usage(final_message)

        assistant_resp = AssistantResponse(
            content_blocks=content_blocks,
            stop_reason=final_message.stop_reason,
            usage=usage_dict,
        )
        yield StreamEvent("done", assistant_resp)

    # ------------------------------------------------------------------
    # 响应解析辅助函数
    # ------------------------------------------------------------------

    def _parse_content_blocks(
        self, message: Any
    ) -> list[TextBlock | ToolUseBlock | ThinkingBlock]:
        """将 SDK 最终 Message 的内容转换为 TextBlock、ToolUseBlock 或 ThinkingBlock 列表。"""
        blocks: list[TextBlock | ToolUseBlock | ThinkingBlock] = []
        for block in message.content:
            if block.type == "text":
                blocks.append(TextBlock(text=block.text))
            elif block.type == "tool_use":
                blocks.append(ToolUseBlock(
                    id=block.id, name=block.name, input=block.input,
                ))
            elif block.type == "thinking":
                blocks.append(ThinkingBlock(thinking=block.thinking))
        return blocks

    def _extract_usage(self, message: Any) -> dict[str, Any]:
        """读取模型响应中的本次用量，累加到客户端统计后返回这次的用量字典。

        返回值是单次用量，self.usage 是累计用量；不要把返回值再累加一次。
        响应没有 usage 时返回空字典，不改变统计。
        """
        usage_dict: dict[str, Any] = {}
        if hasattr(message, "usage") and message.usage:
            u = message.usage
            usage_dict = {
                "input_tokens": getattr(u, "input_tokens", 0),
                "output_tokens": getattr(u, "output_tokens", 0),
                "cache_read_input_tokens": getattr(
                    u, "cache_read_input_tokens", 0
                ),
                "cache_creation_input_tokens": getattr(
                    u, "cache_creation_input_tokens", 0
                ),
            }
            self.usage.add(usage_dict)
        return usage_dict

    # ------------------------------------------------------------------
    # 重试包装
    # ------------------------------------------------------------------

    async def _call_with_retry(
        self,
        request: dict[str, Any],
        max_retries: int = 3,
    ) -> Any:
        """创建 SDK 的流上下文对象，创建调用报错时按错误类型决定是否重试。

        429、5xx 和连接错误会等待后重试，最多重试 max_retries 次；其他状态错误直接抛出。
        注意：这里只调用 messages.stream()，实际打开连接和读取流在调用方的 async with 中。
        那些阶段发生的异常不在本函数的 try 内，不能认为这里覆盖了整个请求的重试。
        """
        last_error: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                return self._client.messages.stream(**request)
            except anthropic.RateLimitError as exc:
                last_error = exc
                wait = min(2 ** attempt * 5, 60)
                logger.warning(
                    "Rate limited (attempt %d/%d), retrying in %ds",
                    attempt + 1, max_retries + 1, wait,
                )
                await asyncio.sleep(wait)
            except anthropic.APIStatusError as exc:
                if exc.status_code >= 500:
                    last_error = exc
                    wait = min(2 ** attempt * 2, 30)
                    logger.warning(
                        "Server error %d (attempt %d/%d), retrying in %ds",
                        exc.status_code, attempt + 1, max_retries + 1, wait,
                    )
                    await asyncio.sleep(wait)
                else:
                    raise  # 非 429 的其他 4xx 不重试
            except anthropic.APIConnectionError as exc:
                last_error = exc
                wait = min(2 ** attempt * 2, 30)
                logger.warning(
                    "Connection error (attempt %d/%d), retrying in %ds",
                    attempt + 1, max_retries + 1, wait,
                )
                await asyncio.sleep(wait)
        raise last_error  # type: ignore[misc]

    # ------------------------------------------------------------------
    # 等待完整响应的便捷接口
    # ------------------------------------------------------------------

    async def send_message(
        self,
        messages: list[dict[str, Any]],
        system: str,
        tools: list[dict[str, Any]] | None = None,
    ) -> AssistantResponse:
        """发送一次请求，等流结束后直接返回完整的 AssistantResponse。

        输入与 stream_message() 相同，但调用方不用逐个处理流事件，只需 await 返回结果。
        没有收到 done 响应时触发断言；请求过程中的异常继续向外抛出。
        """
        resp: AssistantResponse | None = None
        async for event in self.stream_message(messages, system, tools):
            if event.type == "done":
                resp = event.data
        assert resp is not None, "stream_message must yield a 'done' event"
        return resp
