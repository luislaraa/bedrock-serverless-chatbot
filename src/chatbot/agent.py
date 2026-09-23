"""The tool-use loop on top of the Bedrock Converse API.

    user text ─► Converse ─► stopReason == "tool_use"? ─yes─► run every toolUse block,
                    ▲                                         send all toolResults back
                    └─────────────────────────────────────────┘
                                   │ no
                                   ▼
                        final assistant text ─► persist turn

The loop is bounded (``max_iterations``) so a confused model cannot spin forever
and run up a bill. A turn is only persisted when it ends cleanly, so the stored
history is always a valid Converse conversation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from aws_lambda_powertools.metrics import MetricUnit

from chatbot.observability import logger, metrics, tracer
from chatbot.prompts import SYSTEM_PROMPT
from chatbot.tools import ToolContext, ToolDeps, execute_tool, tool_config

Message = dict[str, Any]

FALLBACK_REPLY = "Sorry, I couldn't complete that request. Please try again, or rephrase your question."
GUARDRAIL_REPLY = "Sorry, I can only help with questions about Bicivento bikes, stations and reservations."
TRUNCATED_SUFFIX = "\n\n(My answer was cut short. Ask me to continue if you need more.)"


@dataclass
class TurnResult:
    reply: str
    messages: list[Message]
    stop_reason: str
    persist: bool
    tool_calls: list[str] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class AgentConfig:
    model_id: str
    max_output_tokens: int = 2048
    max_iterations: int = 6
    effort: str = ""
    guardrail_id: str = ""
    guardrail_version: str = ""
    prompt_caching: bool = True

    @property
    def guardrail_enabled(self) -> bool:
        return bool(self.guardrail_id and self.guardrail_version)


def _text_of(message: Message) -> str:
    return "".join(block["text"] for block in message.get("content", []) if "text" in block).strip()


def _tool_uses(message: Message) -> list[dict[str, Any]]:
    return [block["toolUse"] for block in message.get("content", []) if "toolUse" in block]


class ChatAgent:
    def __init__(self, bedrock_runtime: Any, config: AgentConfig, deps: ToolDeps) -> None:
        self._client = bedrock_runtime
        self._config = config
        self._deps = deps

    def _user_message(self, text: str) -> Message:
        if self._config.guardrail_enabled:
            # Only content wrapped in guardContent is evaluated by the guardrail's
            # prompt-attack filter; the system prompt and tool results are not.
            return {"role": "user", "content": [{"guardContent": {"text": {"text": text}}}]}
        return {"role": "user", "content": [{"text": text}]}

    def _request(self, messages: list[Message]) -> dict[str, Any]:
        cfg = self._config
        system: list[dict[str, Any]] = [{"text": SYSTEM_PROMPT}]
        if cfg.prompt_caching:
            system.append({"cachePoint": {"type": "default"}})
        request: dict[str, Any] = {
            "modelId": cfg.model_id,
            "system": system,
            "messages": messages,
            "toolConfig": tool_config(cache=cfg.prompt_caching),
            # No temperature/top_p: current Claude models reject sampling parameters.
            "inferenceConfig": {"maxTokens": cfg.max_output_tokens},
        }
        if cfg.effort:
            request["outputConfig"] = {"effort": cfg.effort}
        if cfg.guardrail_enabled:
            request["guardrailConfig"] = {
                "guardrailIdentifier": cfg.guardrail_id,
                "guardrailVersion": cfg.guardrail_version,
                "trace": "enabled",
            }
        return request

    @tracer.capture_method
    def run_turn(self, history: list[Message], user_text: str, ctx: ToolContext) -> TurnResult:
        messages = [*history, self._user_message(user_text)]
        usage = {"inputTokens": 0, "outputTokens": 0, "cacheReadInputTokens": 0, "cacheWriteInputTokens": 0}
        tool_calls: list[str] = []

        for iteration in range(1, self._config.max_iterations + 1):
            response = self._client.converse(**self._request(messages))
            for key in usage:
                usage[key] += int(response.get("usage", {}).get(key, 0))
            metrics.add_metric(name="ModelCalls", unit=MetricUnit.Count, value=1)

            stop_reason = response["stopReason"]
            assistant = response["output"]["message"]
            logger.info("Model responded", extra={"iteration": iteration, "stop_reason": stop_reason})

            if stop_reason in ("guardrail_intervened", "content_filtered"):
                # Do not persist blocked content; the conversation continues as if it never happened.
                metrics.add_metric(name="GuardrailInterventions", unit=MetricUnit.Count, value=1)
                return self._finish(
                    _text_of(assistant) or GUARDRAIL_REPLY, history, stop_reason, False, tool_calls, usage
                )

            messages.append(assistant)
            tool_uses = _tool_uses(assistant)

            if stop_reason == "tool_use" and tool_uses:
                results = []
                for tool_use in tool_uses:
                    tool_calls.append(tool_use["name"])
                    results.append(execute_tool(tool_use, self._deps, ctx))
                # All results for one assistant turn go back in a single user message.
                messages.append({"role": "user", "content": results})
                continue

            if tool_uses:
                # e.g. max_tokens hit in the middle of a tool call: history would be invalid.
                return self._finish(FALLBACK_REPLY, history, stop_reason, False, tool_calls, usage)

            if stop_reason in ("end_turn", "stop_sequence"):
                return self._finish(
                    _text_of(assistant) or FALLBACK_REPLY, messages, stop_reason, True, tool_calls, usage
                )

            if stop_reason == "max_tokens":
                return self._finish(
                    _text_of(assistant) + TRUNCATED_SUFFIX, messages, stop_reason, True, tool_calls, usage
                )

            logger.warning("Unexpected stop reason", extra={"stop_reason": stop_reason})
            return self._finish(FALLBACK_REPLY, history, stop_reason, False, tool_calls, usage)

        logger.warning("Tool loop exceeded max iterations", extra={"max_iterations": self._config.max_iterations})
        metrics.add_metric(name="ToolLoopExhausted", unit=MetricUnit.Count, value=1)
        return self._finish(FALLBACK_REPLY, history, "max_iterations", False, tool_calls, usage)

    @staticmethod
    def _finish(
        reply: str,
        messages: list[Message],
        stop_reason: str,
        persist: bool,
        tool_calls: list[str],
        usage: dict[str, int],
    ) -> TurnResult:
        metrics.add_metric(name="InputTokens", unit=MetricUnit.Count, value=usage["inputTokens"])
        metrics.add_metric(name="OutputTokens", unit=MetricUnit.Count, value=usage["outputTokens"])
        metrics.add_metric(name="CacheReadInputTokens", unit=MetricUnit.Count, value=usage["cacheReadInputTokens"])
        return TurnResult(reply, messages, stop_reason, persist, tool_calls, usage)
