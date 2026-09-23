"""Shared fixtures. Everything runs offline: moto for DynamoDB/S3, fakes for Bedrock."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

# Must be set before boto3 clients or Powertools are created anywhere.
os.environ.update(
    {
        "AWS_ACCESS_KEY_ID": "testing",
        "AWS_SECRET_ACCESS_KEY": "testing",
        "AWS_SESSION_TOKEN": "testing",
        "AWS_DEFAULT_REGION": "eu-west-1",
        "AWS_CONFIG_FILE": os.devnull,
        "AWS_SHARED_CREDENTIALS_FILE": os.devnull,
        "POWERTOOLS_TRACE_DISABLED": "true",
        "POWERTOOLS_METRICS_NAMESPACE": "Test",
        "POWERTOOLS_LOG_LEVEL": "WARNING",
    }
)

import boto3
import pytest
from moto import mock_aws

from chatbot.repository import ReservationRepository, StationRepository
from chatbot.tools import ToolContext, ToolDeps
from tests.fakes import KeywordRetriever

SEED = json.loads((Path(__file__).resolve().parent.parent / "data" / "seed" / "stations.json").read_text())
FIXED_NOW = datetime(2026, 9, 23, 10, 0, tzinfo=UTC)

SESSIONS_TABLE = "test-sessions"
STATIONS_TABLE = "test-stations"
RESERVATIONS_TABLE = "test-reservations"


def _create_table(client, name: str, key: str) -> None:
    client.create_table(
        TableName=name,
        BillingMode="PAY_PER_REQUEST",
        AttributeDefinitions=[{"AttributeName": key, "AttributeType": "S"}],
        KeySchema=[{"AttributeName": key, "KeyType": "HASH"}],
    )


@pytest.fixture
def aws() -> Iterator[None]:
    with mock_aws():
        yield


@pytest.fixture
def ddb(aws):
    client = boto3.client("dynamodb", region_name="eu-west-1")
    _create_table(client, SESSIONS_TABLE, "session_id")
    _create_table(client, STATIONS_TABLE, "station_id")
    _create_table(client, RESERVATIONS_TABLE, "reservation_id")
    table = boto3.resource("dynamodb", region_name="eu-west-1").Table(STATIONS_TABLE)
    for station in SEED:
        table.put_item(Item=station)
    return client


@pytest.fixture
def clock():
    return lambda: FIXED_NOW


@pytest.fixture
def stations(ddb) -> StationRepository:
    return StationRepository(ddb, STATIONS_TABLE)


@pytest.fixture
def reservations(ddb, clock) -> ReservationRepository:
    return ReservationRepository(ddb, RESERVATIONS_TABLE, STATIONS_TABLE, hold_minutes=20, clock=clock)


@pytest.fixture
def retriever() -> KeywordRetriever:
    return KeywordRetriever(
        {
            "prices-and-passes.md": "The day pass costs 6 EUR and includes unlimited rides of up to 45 minutes.",
            "riding-rules.md": "Riders must be at least 16 years old.",
        }
    )


@pytest.fixture
def tool_deps(stations, reservations, retriever, clock) -> ToolDeps:
    return ToolDeps(stations=stations, reservations=reservations, retriever=retriever, retrieval_top_k=3, clock=clock)


@pytest.fixture
def ctx() -> ToolContext:
    return ToolContext(customer_id="anon#session-a", session_id="session-a")
