"""End-to-end tests of the Lambda handler and the tool-use loop.

Real code paths from API Gateway event to DynamoDB (moto), with a scripted fake
model standing in for Bedrock. Each scripted step can inspect the request it
receives, which is how we assert that conversation memory and tool results
actually reach the model.
"""

from __future__ import annotations

import copy
import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError

from chatbot import app as app_module
from chatbot.agent import FALLBACK_REPLY
from chatbot.config import Settings
from tests.conftest import RESERVATIONS_TABLE, SESSIONS_TABLE, STATIONS_TABLE
from tests.fakes import ScriptedBedrock, assistant_text, assistant_tool_calls

pytestmark = pytest.mark.integration

EVENT_TEMPLATE = json.loads((Path(__file__).resolve().parents[2] / "events" / "chat.json").read_text())


@dataclass
class LambdaContext:
    function_name: str = "ChatFunction"
    memory_limit_in_mb: int = 512
    invoked_function_arn: str = "arn:aws:lambda:eu-west-1:test-account:function:ChatFunction"
    aws_request_id: str = "test-request"


def settings(**overrides: Any) -> Settings:
    base = {
        "model_id": "eu.anthropic.claude-opus-5",
        "model_effort": "medium",
        "max_output_tokens": 1024,
        "max_tool_iterations": 4,
        "sessions_table": SESSIONS_TABLE,
        "stations_table": STATIONS_TABLE,
        "reservations_table": RESERVATIONS_TABLE,
        "session_ttl_hours": 1,
        "max_history_messages": 40,
        "reservation_hold_minutes": 20,
        "retrieval_mode": "s3-embeddings",
        "knowledge_base_id": "",
        "knowledge_bucket": "unused",
        "index_key": "index/embeddings.json",
        "embedding_model_id": "unused",
        "retrieval_top_k": 3,
        "guardrail_id": "",
        "guardrail_version": "",
    }
    return Settings(**(base | overrides))


@pytest.fixture
def wire(ddb, retriever):
    """Returns a function that wires the Lambda to a scripted model."""

    def _wire(steps, **overrides) -> ScriptedBedrock:
        model = ScriptedBedrock(steps)
        app_module.set_service(
            app_module.build_service(settings(**overrides), bedrock_runtime=model, dynamodb=ddb, retriever=retriever)
        )
        return model

    yield _wire
    app_module.set_service(None)


def invoke(body: dict[str, Any] | str, claims: dict[str, str] | None = None) -> tuple[int, dict[str, Any]]:
    event = copy.deepcopy(EVENT_TEMPLATE)
    event["body"] = body if isinstance(body, str) else json.dumps(body)
    if claims:
        event["requestContext"]["authorizer"] = {"jwt": {"claims": claims, "scopes": []}}
    response = app_module.lambda_handler(event, LambdaContext())
    return response["statusCode"], json.loads(response["body"])


def last_tool_result(request: dict[str, Any]) -> dict[str, Any]:
    block = request["messages"][-1]["content"][-1]["toolResult"]
    return block["content"][0]["json"]


def station_bikes(ddb, station_id: str, counter: str) -> int:
    item = ddb.get_item(TableName=STATIONS_TABLE, Key={"station_id": {"S": station_id}})["Item"]
    return int(item[counter]["N"])


# --------------------------------------------------------------------------- #


def test_full_conversation_reserve_and_cancel(wire, ddb):
    session_id = str(uuid.uuid4())

    def confirm_booking(request):
        rid = last_tool_result(request)["reservation"]["reservation_id"]
        return assistant_text(f"Done! Your reservation {rid} holds an electric bike at Retiro - Puerta de Alcala.")

    def cancel_from_memory(request):
        # The model finds the reservation id in the conversation history loaded from DynamoDB.
        history = json.dumps(request["messages"])
        rid = history.split('"reservation_id": "')[1].split('"')[0]
        return assistant_tool_calls(("tu-3", "cancel_reservation", {"reservation_id": rid}))

    model = wire(
        [
            # Turn 1: availability question -> tool call -> answer
            assistant_tool_calls(("tu-1", "get_station_availability", {"district": "Retiro"})),
            assistant_text("Retiro - Puerta de Alcala (ST-010) has 6 electric bikes. Shall I reserve one?"),
            # Turn 2: user confirms -> create_reservation -> answer that uses the tool result
            assistant_tool_calls(("tu-2", "create_reservation", {"station_id": "ST-010", "bike_type": "electric"})),
            confirm_booking,
            # Turn 3: user cancels -> model uses memory -> cancel -> answer
            cancel_from_memory,
            assistant_text("Your reservation has been cancelled."),
        ]
    )

    status, body = invoke({"message": "Any electric bikes around Retiro?", "session_id": session_id})
    assert status == 200
    assert body["session_id"] == session_id
    assert body["tools_used"] == ["get_station_availability"]

    status, body = invoke({"message": "Yes please, reserve one at ST-010", "session_id": session_id})
    assert status == 200
    assert body["tools_used"] == ["create_reservation"]
    assert "RES-" in body["reply"]
    assert station_bikes(ddb, "ST-010", "bikes_electric") == 5

    status, body = invoke({"message": "Actually, cancel it.", "session_id": session_id})
    assert status == 200
    assert body["reply"] == "Your reservation has been cancelled."
    assert station_bikes(ddb, "ST-010", "bikes_electric") == 6

    assert model.remaining == 0
    # Turn 3's first request carries the full stored history: 2 turns x (user, assistant, tool result, assistant)
    # plus the new user message.
    assert len(model.requests[4]["messages"]) == 9
    reservation_items = ddb.scan(TableName=RESERVATIONS_TABLE)["Items"]
    assert [i["status"]["S"] for i in reservation_items] == ["CANCELLED"]
    assert reservation_items[0]["customer_id"]["S"] == f"anon#{session_id}"


def test_parallel_tool_calls_are_answered_in_one_message(wire):
    model = wire(
        [
            assistant_tool_calls(
                ("a", "get_station_availability", {"station_id": "ST-001"}),
                ("b", "search_faq", {"query": "day pass price"}),
                preamble="Let me check both.",
            ),
            assistant_text("Sol has 4 e-bikes and a day pass is 6 EUR."),
        ]
    )

    status, body = invoke({"message": "E-bikes at Sol, and how much is a day pass?"})

    assert status == 200
    assert body["tools_used"] == ["get_station_availability", "search_faq"]
    results_message = model.requests[1]["messages"][-1]
    assert results_message["role"] == "user"
    assert [b["toolResult"]["toolUseId"] for b in results_message["content"]] == ["a", "b"]


def test_model_recovers_from_invalid_tool_input(wire, ddb):
    def check_error_then_retry(request):
        result = request["messages"][-1]["content"][0]["toolResult"]
        assert result["status"] == "error"
        assert result["content"][0]["json"]["error"] == "Invalid tool input."
        return assistant_tool_calls(("t2", "create_reservation", {"station_id": "ST-001", "bike_type": "classic"}))

    wire(
        [
            assistant_tool_calls(
                ("t1", "create_reservation", {"station_id": "Puerta del Sol", "bike_type": "classic"})
            ),
            check_error_then_retry,
            assistant_text("Reserved!"),
        ]
    )

    status, body = invoke({"message": "Yes, reserve a classic bike at Sol."})
    assert status == 200
    assert body["reply"] == "Reserved!"
    assert station_bikes(ddb, "ST-001", "bikes_classic") == 7


def test_runaway_tool_loop_is_bounded_and_not_persisted(wire, ddb):
    loop = assistant_tool_calls(("t", "get_station_availability", {"station_id": "ST-001"}))
    session_id = str(uuid.uuid4())
    model = wire([loop] * 3, max_tool_iterations=3)

    status, body = invoke({"message": "hi", "session_id": session_id})

    assert status == 200
    assert body["reply"] == FALLBACK_REPLY
    assert len(model.requests) == 3
    assert "Item" not in ddb.get_item(TableName=SESSIONS_TABLE, Key={"session_id": {"S": session_id}})


def test_guardrail_settings_reach_every_model_call(wire):
    model = wire(
        [
            assistant_tool_calls(("t", "search_faq", {"query": "helmet rules"})),
            assistant_text("Helmets are recommended."),
        ],
        guardrail_id="gr-demo",
        guardrail_version="3",
    )
    status, _ = invoke({"message": "Do I need a helmet?"})
    assert status == 200
    assert all(r["guardrailConfig"]["guardrailVersion"] == "3" for r in model.requests)
    assert model.requests[0]["messages"][0]["content"][0] == {"guardContent": {"text": {"text": "Do I need a helmet?"}}}


def test_session_of_another_authenticated_user_is_not_found(wire):
    session_id = str(uuid.uuid4())
    wire([assistant_text("Hi Alice!")])
    assert invoke({"message": "hi", "session_id": session_id}, claims={"sub": "alice"})[0] == 200

    status, body = invoke({"message": "what did I say?", "session_id": session_id}, claims={"sub": "mallory"})
    assert status == 404
    assert body == {"error": "Session not found."}


@pytest.mark.parametrize(
    "body",
    [
        {"message": ""},
        {"message": "x" * 2001},
        {"message": "hi", "session_id": "not-a-uuid"},
        {"message": "hi", "customer_id": "someone-else"},
        "{not json",
    ],
)
def test_invalid_requests_are_rejected_before_calling_the_model(wire, body):
    model = wire([])
    status, response = invoke(body)
    assert status == 400
    assert response["error"] == "Invalid request body."
    assert model.requests == []


def test_bedrock_throttling_returns_429(wire):
    def throttle(_request):
        raise ClientError({"Error": {"Code": "ThrottlingException", "Message": "slow down"}}, "Converse")

    wire([throttle])
    status, body = invoke({"message": "hi"})
    assert status == 429
    assert "temporarily unavailable" in body["error"]


def test_health_route(wire):
    wire([])
    event = json.loads((Path(__file__).resolve().parents[2] / "events" / "health.json").read_text())
    response = app_module.lambda_handler(event, LambdaContext())
    assert response["statusCode"] == 200
    assert json.loads(response["body"]) == {"status": "ok"}
