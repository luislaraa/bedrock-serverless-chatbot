"""DynamoDB data access for stations and reservations.

Reservations are created and cancelled with ``TransactWriteItems`` so the bike
counter on the station and the reservation record can never drift apart, even
under concurrent requests.
"""

from __future__ import annotations

import secrets
import string
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from boto3.dynamodb.types import TypeDeserializer, TypeSerializer
from botocore.exceptions import ClientError

_serializer = TypeSerializer()
_deserializer = TypeDeserializer()

BIKE_COUNTER = {"classic": "bikes_classic", "electric": "bikes_electric"}
RESERVATION_RECORD_RETENTION_DAYS = 30


def _to_ddb(item: dict[str, Any]) -> dict[str, Any]:
    return {k: _serializer.serialize(v) for k, v in item.items()}


def _from_ddb(item: dict[str, Any]) -> dict[str, Any]:
    return {k: _deserializer.deserialize(v) for k, v in item.items()}


def utc_now() -> datetime:
    return datetime.now(UTC)


class DomainError(Exception):
    """An expected business error. Its message is safe to show to the model and the user."""


class StationNotFound(DomainError):
    pass


class NoBikesAvailable(DomainError):
    pass


class ReservationNotFound(DomainError):
    pass


class ReservationNotActive(DomainError):
    pass


@dataclass(frozen=True)
class Station:
    station_id: str
    name: str
    district: str
    address: str
    bikes_classic: int
    bikes_electric: int
    docks_free: int
    status: str

    @classmethod
    def from_item(cls, item: dict[str, Any]) -> Station:
        return cls(
            station_id=item["station_id"],
            name=item["name"],
            district=item["district"],
            address=item["address"],
            bikes_classic=int(item["bikes_classic"]),
            bikes_electric=int(item["bikes_electric"]),
            docks_free=int(item["docks_free"]),
            status=item["status"],
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Reservation:
    reservation_id: str
    customer_id: str
    station_id: str
    bike_type: str
    status: str
    created_at: str
    hold_expires_at: str

    @classmethod
    def from_item(cls, item: dict[str, Any]) -> Reservation:
        return cls(
            reservation_id=item["reservation_id"],
            customer_id=item["customer_id"],
            station_id=item["station_id"],
            bike_type=item["bike_type"],
            status=item["status"],
            created_at=item["created_at"],
            hold_expires_at=item["hold_expires_at"],
        )

    def effective_status(self, now: datetime) -> str:
        if self.status == "ACTIVE" and now >= datetime.fromisoformat(self.hold_expires_at):
            return "EXPIRED"
        return self.status

    def public_view(self, now: datetime) -> dict[str, Any]:
        """What the model (and therefore the user) may see. Never includes customer_id."""
        return {
            "reservation_id": self.reservation_id,
            "station_id": self.station_id,
            "bike_type": self.bike_type,
            "status": self.effective_status(now),
            "created_at": self.created_at,
            "hold_expires_at": self.hold_expires_at,
        }


def new_reservation_id() -> str:
    alphabet = string.ascii_uppercase + string.digits
    return "RES-" + "".join(secrets.choice(alphabet) for _ in range(8))


class StationRepository:
    def __init__(self, client: Any, table_name: str) -> None:
        self._client = client
        self._table = table_name

    def get(self, station_id: str) -> Station:
        resp = self._client.get_item(
            TableName=self._table,
            Key=_to_ddb({"station_id": station_id}),
            ConsistentRead=True,
        )
        if "Item" not in resp:
            raise StationNotFound(f"Station {station_id} does not exist.")
        return Station.from_item(_from_ddb(resp["Item"]))

    def list_by_district(self, district: str, limit: int = 10) -> list[Station]:
        # The fleet is small (tens of stations), so a filtered scan is cheaper and simpler
        # than maintaining a GSI. Swap for a GSI on `district` if the fleet grows.
        stations: list[Station] = []
        kwargs: dict[str, Any] = {
            "TableName": self._table,
            "FilterExpression": "district = :d",
            "ExpressionAttributeValues": _to_ddb({":d": district}),
        }
        while True:
            resp = self._client.scan(**kwargs)
            stations.extend(Station.from_item(_from_ddb(i)) for i in resp.get("Items", []))
            if len(stations) >= limit or "LastEvaluatedKey" not in resp:
                break
            kwargs["ExclusiveStartKey"] = resp["LastEvaluatedKey"]
        return sorted(stations, key=lambda s: s.station_id)[:limit]

    def put(self, station: Station) -> None:
        self._client.put_item(TableName=self._table, Item=_to_ddb(station.to_dict()))


class ReservationRepository:
    def __init__(
        self,
        client: Any,
        reservations_table: str,
        stations_table: str,
        hold_minutes: int = 20,
        clock: Callable[[], datetime] = utc_now,
        id_factory: Callable[[], str] = new_reservation_id,
    ) -> None:
        self._client = client
        self._table = reservations_table
        self._stations_table = stations_table
        self._hold = timedelta(minutes=hold_minutes)
        self._clock = clock
        self._new_id = id_factory

    def create(self, customer_id: str, station_id: str, bike_type: str) -> Reservation:
        counter = BIKE_COUNTER[bike_type]
        now = self._clock()
        reservation = Reservation(
            reservation_id=self._new_id(),
            customer_id=customer_id,
            station_id=station_id,
            bike_type=bike_type,
            status="ACTIVE",
            created_at=now.isoformat(),
            hold_expires_at=(now + self._hold).isoformat(),
        )
        item = asdict(reservation) | {
            "expires_at": int((now + timedelta(days=RESERVATION_RECORD_RETENTION_DAYS)).timestamp())
        }
        try:
            self._client.transact_write_items(
                TransactItems=[
                    {
                        "Update": {
                            "TableName": self._stations_table,
                            "Key": _to_ddb({"station_id": station_id}),
                            "UpdateExpression": "SET #c = #c - :one",
                            "ConditionExpression": "attribute_exists(station_id) AND #c > :zero AND #s = :active",
                            "ExpressionAttributeNames": {"#c": counter, "#s": "status"},
                            "ExpressionAttributeValues": _to_ddb({":one": 1, ":zero": 0, ":active": "ACTIVE"}),
                        }
                    },
                    {
                        "Put": {
                            "TableName": self._table,
                            "Item": _to_ddb(item),
                            "ConditionExpression": "attribute_not_exists(reservation_id)",
                        }
                    },
                ]
            )
        except ClientError as exc:
            if exc.response["Error"]["Code"] != "TransactionCanceledException":
                raise
            reasons = exc.response.get("CancellationReasons") or []
            if reasons and reasons[0].get("Code") == "ConditionalCheckFailed":
                # Distinguish "station does not exist" from "no bikes / station closed".
                StationRepository(self._client, self._stations_table).get(station_id)
                raise NoBikesAvailable(
                    f"No {bike_type} bikes are available to reserve at station {station_id} right now."
                ) from exc
            raise
        return reservation

    def get_for_customer(self, reservation_id: str, customer_id: str) -> Reservation:
        resp = self._client.get_item(
            TableName=self._table,
            Key=_to_ddb({"reservation_id": reservation_id}),
            ConsistentRead=True,
        )
        item = resp.get("Item")
        # Reservations owned by someone else are reported as "not found" so that
        # guessing ids leaks nothing about other customers.
        if not item or _from_ddb(item)["customer_id"] != customer_id:
            raise ReservationNotFound(f"Reservation {reservation_id} was not found for this customer.")
        return Reservation.from_item(_from_ddb(item))

    def cancel(self, reservation_id: str, customer_id: str) -> Reservation:
        reservation = self.get_for_customer(reservation_id, customer_id)
        now = self._clock()
        status = reservation.effective_status(now)
        if status != "ACTIVE":
            raise ReservationNotActive(f"Reservation {reservation_id} cannot be cancelled because it is {status}.")
        counter = BIKE_COUNTER[reservation.bike_type]
        try:
            self._client.transact_write_items(
                TransactItems=[
                    {
                        "Update": {
                            "TableName": self._table,
                            "Key": _to_ddb({"reservation_id": reservation_id}),
                            "UpdateExpression": "SET #s = :cancelled, cancelled_at = :now",
                            "ConditionExpression": "#s = :active AND customer_id = :cid",
                            "ExpressionAttributeNames": {"#s": "status"},
                            "ExpressionAttributeValues": _to_ddb(
                                {
                                    ":cancelled": "CANCELLED",
                                    ":active": "ACTIVE",
                                    ":cid": customer_id,
                                    ":now": now.isoformat(),
                                }
                            ),
                        }
                    },
                    {
                        "Update": {
                            "TableName": self._stations_table,
                            "Key": _to_ddb({"station_id": reservation.station_id}),
                            "UpdateExpression": "SET #c = #c + :one",
                            "ExpressionAttributeNames": {"#c": counter},
                            "ExpressionAttributeValues": _to_ddb({":one": 1}),
                        }
                    },
                ]
            )
        except ClientError as exc:
            if exc.response["Error"]["Code"] == "TransactionCanceledException":
                raise ReservationNotActive(
                    f"Reservation {reservation_id} was changed concurrently and could not be cancelled."
                ) from exc
            raise
        return Reservation(**{**asdict(reservation), "status": "CANCELLED"})
