"""Lambda entry point behind an API Gateway HTTP API.

Routes:
    POST /chat    {"message": "...", "session_id": "<uuid, optional>"}
    GET  /health
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Any

import boto3
from aws_lambda_powertools.event_handler import APIGatewayHttpResolver, Response, content_types
from aws_lambda_powertools.logging import correlation_paths
from aws_lambda_powertools.utilities.typing import LambdaContext
from botocore.config import Config
from botocore.exceptions import ClientError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from chatbot.agent import AgentConfig, ChatAgent
from chatbot.config import Settings, get_settings
from chatbot.observability import logger, metrics, tracer
from chatbot.repository import ReservationRepository, StationRepository
from chatbot.retrieval import KnowledgeBaseRetriever, Retriever, S3EmbeddingsRetriever, TitanEmbedder
from chatbot.session_store import SessionStore
from chatbot.tools import ToolContext, ToolDeps

app = APIGatewayHttpResolver()

BEDROCK_CONFIG = Config(retries={"mode": "adaptive", "max_attempts": 4}, read_timeout=60, connect_timeout=5)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    message: str = Field(min_length=1, max_length=2000)
    session_id: uuid.UUID | None = None


@dataclass
class ChatService:
    agent: ChatAgent
    sessions: SessionStore


def build_retriever(settings: Settings, bedrock_runtime: Any) -> Retriever:
    if settings.retrieval_mode == "knowledge-base":
        return KnowledgeBaseRetriever(
            boto3.client("bedrock-agent-runtime", config=BEDROCK_CONFIG), settings.knowledge_base_id
        )
    if settings.retrieval_mode == "s3-embeddings":
        embedder = TitanEmbedder(bedrock_runtime, settings.embedding_model_id)
        return S3EmbeddingsRetriever(boto3.client("s3"), settings.knowledge_bucket, settings.index_key, embedder)
    raise ValueError(f"Unknown RETRIEVAL_MODE: {settings.retrieval_mode}")


def build_service(
    settings: Settings,
    bedrock_runtime: Any | None = None,
    dynamodb: Any | None = None,
    retriever: Retriever | None = None,
) -> ChatService:
    bedrock_runtime = bedrock_runtime or boto3.client("bedrock-runtime", config=BEDROCK_CONFIG)
    dynamodb = dynamodb or boto3.client("dynamodb")
    deps = ToolDeps(
        stations=StationRepository(dynamodb, settings.stations_table),
        reservations=ReservationRepository(
            dynamodb, settings.reservations_table, settings.stations_table, settings.reservation_hold_minutes
        ),
        retriever=retriever or build_retriever(settings, bedrock_runtime),
        retrieval_top_k=settings.retrieval_top_k,
    )
    agent = ChatAgent(
        bedrock_runtime,
        AgentConfig(
            model_id=settings.model_id,
            max_output_tokens=settings.max_output_tokens,
            max_iterations=settings.max_tool_iterations,
            effort=settings.model_effort,
            guardrail_id=settings.guardrail_id,
            guardrail_version=settings.guardrail_version,
        ),
        deps,
    )
    sessions = SessionStore(
        dynamodb, settings.sessions_table, settings.session_ttl_hours, settings.max_history_messages
    )
    return ChatService(agent=agent, sessions=sessions)


_service: ChatService | None = None


def get_service() -> ChatService:
    # Built lazily and reused across warm invocations (clients, cached FAQ index).
    global _service
    if _service is None:
        _service = build_service(get_settings())
    return _service


def set_service(service: ChatService | None) -> None:
    """Test hook: inject a service wired to fakes."""
    global _service
    _service = service


def _json(status: int, body: dict[str, Any]) -> Response:
    return Response(status_code=status, content_type=content_types.APPLICATION_JSON, body=json.dumps(body))


def resolve_customer_id(event: dict[str, Any], session_id: str) -> str:
    """Identity comes from the authorizer, never from the request body or the model.

    With a JWT authorizer attached to the HTTP API, the token's ``sub`` claim is used.
    Without one (the default demo setup) each session is its own anonymous customer,
    so reservations are only visible inside the session that created them.
    """
    claims = event.get("requestContext", {}).get("authorizer", {}).get("jwt", {}).get("claims", {})
    if claims.get("sub"):
        return f"user#{claims['sub']}"
    return f"anon#{session_id}"


@app.get("/health")
def health() -> Response:
    return _json(200, {"status": "ok"})


@app.post("/chat")
@tracer.capture_method
def chat() -> Response:
    try:
        request = ChatRequest.model_validate(app.current_event.json_body or {})
    except (ValidationError, json.JSONDecodeError) as exc:
        errors = exc.errors(include_url=False, include_context=False) if isinstance(exc, ValidationError) else []
        return _json(400, {"error": "Invalid request body.", "details": [e["msg"] for e in errors]})

    session_id = str(request.session_id or uuid.uuid4())
    customer_id = resolve_customer_id(app.current_event.raw_event, session_id)
    logger.append_keys(session_id=session_id)
    service = get_service()

    history, owner = service.sessions.load(session_id)
    if owner and owner != customer_id:
        return _json(404, {"error": "Session not found."})

    try:
        result = service.agent.run_turn(history, request.message, ToolContext(customer_id, session_id))
    except ClientError as exc:
        code = exc.response["Error"]["Code"]
        logger.exception("Bedrock call failed", extra={"error_code": code})
        status = 429 if code in ("ThrottlingException", "ServiceQuotaExceededException") else 502
        return _json(status, {"error": "The assistant is temporarily unavailable. Please try again shortly."})

    if result.persist:
        service.sessions.save(session_id, customer_id, result.messages)

    return _json(200, {"session_id": session_id, "reply": result.reply, "tools_used": result.tool_calls})


@logger.inject_lambda_context(correlation_id_path=correlation_paths.API_GATEWAY_HTTP, log_event=False)
@tracer.capture_lambda_handler
@metrics.log_metrics
def lambda_handler(event: dict[str, Any], context: LambdaContext) -> dict[str, Any]:
    return app.resolve(event, context)
