"""Conversation memory in DynamoDB.

The full Converse message list (text, toolUse, toolResult, reasoning blocks) is
stored append-only as a JSON document, so the model sees exactly what it
produced on previous turns. Items expire through DynamoDB TTL.
"""

from __future__ import annotations

import base64
import json
import time
from typing import Any

from boto3.dynamodb.types import TypeDeserializer, TypeSerializer

_serializer = TypeSerializer()
_deserializer = TypeDeserializer()

# DynamoDB items are capped at 400 KB. Stay well below that and trim the oldest
# complete exchanges when a conversation grows past either limit.
MAX_HISTORY_BYTES = 300_000

Message = dict[str, Any]


def _encode(obj: Any) -> Any:
    if isinstance(obj, bytes | bytearray):
        return {"__b64__": base64.b64encode(bytes(obj)).decode("ascii")}
    raise TypeError(f"Unsupported type in conversation history: {type(obj).__name__}")


def _decode(obj: dict[str, Any]) -> Any:
    if set(obj) == {"__b64__"}:
        return base64.b64decode(obj["__b64__"])
    return obj


def dumps_history(messages: list[Message]) -> str:
    return json.dumps(messages, default=_encode, separators=(",", ":"))


def loads_history(raw: str) -> list[Message]:
    return json.loads(raw, object_hook=_decode)


def _is_user_text_turn(message: Message) -> bool:
    """A user message that starts a new exchange (as opposed to a toolResult message)."""
    return message["role"] == "user" and not any("toolResult" in block for block in message["content"])


def trim_history(messages: list[Message], max_messages: int, max_bytes: int = MAX_HISTORY_BYTES) -> list[Message]:
    """Drop the oldest *complete* exchanges until the history fits.

    Cutting only at user-text boundaries guarantees we never leave an orphaned
    toolResult whose matching toolUse was removed, which Converse would reject.
    """
    trimmed = list(messages)
    while trimmed and (len(trimmed) > max_messages or len(dumps_history(trimmed)) > max_bytes):
        next_start = next((i for i in range(1, len(trimmed)) if _is_user_text_turn(trimmed[i])), None)
        if next_start is None:
            return []
        trimmed = trimmed[next_start:]
    return trimmed


class SessionStore:
    def __init__(self, client: Any, table_name: str, ttl_hours: int = 24, max_messages: int = 40) -> None:
        self._client = client
        self._table = table_name
        self._ttl_seconds = ttl_hours * 3600
        self._max_messages = max_messages

    def load(self, session_id: str) -> tuple[list[Message], str | None]:
        """Return (history, owner_id). owner_id is who created the session, if anyone."""
        resp = self._client.get_item(
            TableName=self._table,
            Key={"session_id": {"S": session_id}},
            ConsistentRead=True,
        )
        item = resp.get("Item")
        if not item:
            return [], None
        data = {k: _deserializer.deserialize(v) for k, v in item.items()}
        if int(data.get("expires_at", 0)) <= int(time.time()):
            # TTL deletion is eventually consistent; treat expired items as gone.
            return [], None
        return loads_history(data["messages"]), data.get("owner_id")

    def save(self, session_id: str, owner_id: str, messages: list[Message]) -> None:
        history = trim_history(messages, self._max_messages)
        now = int(time.time())
        item = {
            "session_id": session_id,
            "owner_id": owner_id,
            "messages": dumps_history(history),
            "message_count": len(history),
            "updated_at": now,
            "expires_at": now + self._ttl_seconds,
        }
        self._client.put_item(
            TableName=self._table,
            Item={k: _serializer.serialize(v) for k, v in item.items()},
            # A session can only ever be written by the identity that created it.
            ConditionExpression="attribute_not_exists(session_id) OR owner_id = :o",
            ExpressionAttributeValues={":o": {"S": owner_id}},
        )
