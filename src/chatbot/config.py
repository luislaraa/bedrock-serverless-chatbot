"""Runtime configuration, read once from environment variables set by template.yaml."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache


def _env(name: str, default: str | None = None) -> str:
    value = os.environ.get(name, default)
    if value is None:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


@dataclass(frozen=True)
class Settings:
    model_id: str
    model_effort: str
    max_output_tokens: int
    max_tool_iterations: int
    sessions_table: str
    stations_table: str
    reservations_table: str
    session_ttl_hours: int
    max_history_messages: int
    reservation_hold_minutes: int
    retrieval_mode: str  # "s3-embeddings" | "knowledge-base"
    knowledge_base_id: str
    knowledge_bucket: str
    index_key: str
    embedding_model_id: str
    retrieval_top_k: int
    guardrail_id: str
    guardrail_version: str

    @property
    def guardrail_enabled(self) -> bool:
        return bool(self.guardrail_id and self.guardrail_version)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        model_id=_env("MODEL_ID"),
        model_effort=_env("MODEL_EFFORT", ""),
        max_output_tokens=int(_env("MAX_OUTPUT_TOKENS", "2048")),
        max_tool_iterations=int(_env("MAX_TOOL_ITERATIONS", "6")),
        sessions_table=_env("SESSIONS_TABLE"),
        stations_table=_env("STATIONS_TABLE"),
        reservations_table=_env("RESERVATIONS_TABLE"),
        session_ttl_hours=int(_env("SESSION_TTL_HOURS", "24")),
        max_history_messages=int(_env("MAX_HISTORY_MESSAGES", "40")),
        reservation_hold_minutes=int(_env("RESERVATION_HOLD_MINUTES", "20")),
        retrieval_mode=_env("RETRIEVAL_MODE", "s3-embeddings"),
        knowledge_base_id=_env("KNOWLEDGE_BASE_ID", ""),
        knowledge_bucket=_env("KNOWLEDGE_BUCKET", ""),
        index_key=_env("INDEX_KEY", "index/embeddings.json"),
        embedding_model_id=_env("EMBEDDING_MODEL_ID", "amazon.titan-embed-text-v2:0"),
        retrieval_top_k=int(_env("RETRIEVAL_TOP_K", "3")),
        guardrail_id=_env("GUARDRAIL_ID", ""),
        guardrail_version=_env("GUARDRAIL_VERSION", ""),
    )
