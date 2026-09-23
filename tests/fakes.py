"""Test doubles: a scripted Bedrock model and a keyword retriever.

``ScriptedBedrock`` validates every request against botocore's real Converse
service model, so a malformed request fails the test exactly like it would
fail against Bedrock, without any network access.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import botocore.session
from botocore.validate import validate_parameters

from chatbot.retrieval import Passage

_CONVERSE_INPUT = (
    botocore.session.get_session().get_service_model("bedrock-runtime").operation_model("Converse").input_shape
)


def assistant_text(text: str, stop_reason: str = "end_turn") -> dict[str, Any]:
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
        "stopReason": stop_reason,
        "usage": {"inputTokens": 100, "outputTokens": 20, "totalTokens": 120},
        "metrics": {"latencyMs": 10},
    }


def assistant_tool_calls(*calls: tuple[str, str, dict[str, Any]], preamble: str | None = None) -> dict[str, Any]:
    """calls = (tool_use_id, tool_name, input)."""
    content: list[dict[str, Any]] = [{"text": preamble}] if preamble else []
    content += [{"toolUse": {"toolUseId": tid, "name": name, "input": args}} for tid, name, args in calls]
    return {
        "output": {"message": {"role": "assistant", "content": content}},
        "stopReason": "tool_use",
        "usage": {"inputTokens": 100, "outputTokens": 30, "totalTokens": 130, "cacheReadInputTokens": 80},
        "metrics": {"latencyMs": 10},
    }


Step = dict[str, Any] | Callable[[dict[str, Any]], dict[str, Any]]


class ScriptedBedrock:
    """Returns pre-scripted Converse responses in order and records every request."""

    def __init__(self, steps: list[Step]) -> None:
        self._steps = list(steps)
        self.requests: list[dict[str, Any]] = []

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        validate_parameters(kwargs, _CONVERSE_INPUT)
        self.requests.append(copy.deepcopy(kwargs))
        if not self._steps:
            raise AssertionError("ScriptedBedrock ran out of scripted responses")
        step = self._steps.pop(0)
        return step(kwargs) if callable(step) else step

    @property
    def remaining(self) -> int:
        return len(self._steps)


class KeywordRetriever:
    def __init__(self, passages: dict[str, str]) -> None:
        self._passages = passages
        self.queries: list[str] = []

    def search(self, query: str, top_k: int) -> list[Passage]:
        self.queries.append(query)
        words = set(query.lower().split())
        hits = [
            Passage(text, source, 1.0) for source, text in self._passages.items() if words & set(text.lower().split())
        ]
        return hits[:top_k]
