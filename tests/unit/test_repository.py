from datetime import timedelta

import pytest

from chatbot.repository import (
    NoBikesAvailable,
    ReservationNotActive,
    ReservationNotFound,
    ReservationRepository,
    StationNotFound,
)
from tests.conftest import FIXED_NOW, RESERVATIONS_TABLE, STATIONS_TABLE


def test_get_station(stations):
    station = stations.get("ST-001")
    assert station.name == "Puerta del Sol"
    assert station.bikes_electric == 4


def test_get_unknown_station(stations):
    with pytest.raises(StationNotFound):
        stations.get("ST-999")


def test_list_by_district_is_sorted_and_filtered(stations):
    result = stations.list_by_district("Centro")
    assert [s.station_id for s in result] == ["ST-001", "ST-002", "ST-003"]


def test_create_reservation_decrements_counter_atomically(reservations, stations):
    reservation = reservations.create("anon#a", "ST-001", "electric")

    assert reservation.reservation_id.startswith("RES-")
    assert reservation.status == "ACTIVE"
    assert reservation.hold_expires_at == (FIXED_NOW + timedelta(minutes=20)).isoformat()
    assert stations.get("ST-001").bikes_electric == 3
    assert stations.get("ST-001").bikes_classic == 8  # untouched


def test_create_reservation_without_stock(reservations):
    with pytest.raises(NoBikesAvailable):
        reservations.create("anon#a", "ST-002", "electric")  # 0 electric bikes


def test_create_reservation_at_station_in_maintenance(reservations):
    with pytest.raises(NoBikesAvailable):
        reservations.create("anon#a", "ST-012", "classic")


def test_create_reservation_unknown_station(reservations):
    with pytest.raises(StationNotFound):
        reservations.create("anon#a", "ST-999", "classic")


def test_last_bike_can_only_be_reserved_once(reservations):
    reservations.create("anon#a", "ST-003", "electric")  # the only electric bike
    with pytest.raises(NoBikesAvailable):
        reservations.create("anon#b", "ST-003", "electric")


def test_cancel_restores_counter(reservations, stations):
    reservation = reservations.create("anon#a", "ST-010", "classic")
    cancelled = reservations.cancel(reservation.reservation_id, "anon#a")

    assert cancelled.status == "CANCELLED"
    assert stations.get("ST-010").bikes_classic == 10
    assert reservations.get_for_customer(reservation.reservation_id, "anon#a").status == "CANCELLED"


def test_cancel_twice_fails(reservations):
    reservation = reservations.create("anon#a", "ST-010", "classic")
    reservations.cancel(reservation.reservation_id, "anon#a")
    with pytest.raises(ReservationNotActive):
        reservations.cancel(reservation.reservation_id, "anon#a")


def test_other_customers_cannot_see_or_cancel(reservations):
    reservation = reservations.create("anon#a", "ST-010", "classic")
    with pytest.raises(ReservationNotFound):
        reservations.get_for_customer(reservation.reservation_id, "anon#intruder")
    with pytest.raises(ReservationNotFound):
        reservations.cancel(reservation.reservation_id, "anon#intruder")


def test_expired_hold_cannot_be_cancelled(ddb, reservations):
    reservation = reservations.create("anon#a", "ST-010", "classic")
    later = ReservationRepository(
        ddb, RESERVATIONS_TABLE, STATIONS_TABLE, clock=lambda: FIXED_NOW + timedelta(minutes=21)
    )
    assert (
        later.get_for_customer(reservation.reservation_id, "anon#a").effective_status(FIXED_NOW + timedelta(minutes=21))
        == "EXPIRED"
    )
    with pytest.raises(ReservationNotActive):
        later.cancel(reservation.reservation_id, "anon#a")


def test_public_view_hides_customer_id(reservations):
    reservation = reservations.create("anon#a", "ST-010", "classic")
    view = reservation.public_view(FIXED_NOW)
    assert "customer_id" not in view
    assert view["status"] == "ACTIVE"
