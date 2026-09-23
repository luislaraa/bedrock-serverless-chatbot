import pytest
from pydantic import ValidationError

from chatbot.tool_schemas import (
    CancelReservationInput,
    CreateReservationInput,
    GetStationAvailabilityInput,
    SearchFaqInput,
)


def test_availability_needs_exactly_one_filter():
    assert GetStationAvailabilityInput(station_id="ST-001").station_id == "ST-001"
    assert GetStationAvailabilityInput(district="Retiro").district == "Retiro"
    with pytest.raises(ValidationError):
        GetStationAvailabilityInput()
    with pytest.raises(ValidationError):
        GetStationAvailabilityInput(station_id="ST-001", district="Retiro")


@pytest.mark.parametrize("bad", ["ST-1", "st-001", "ST-001; DROP TABLE", "../ST-001", ""])
def test_station_id_pattern(bad):
    with pytest.raises(ValidationError):
        CreateReservationInput(station_id=bad, bike_type="classic")


def test_bike_type_is_an_enum():
    with pytest.raises(ValidationError):
        CreateReservationInput(station_id="ST-001", bike_type="tandem")


def test_extra_fields_are_rejected():
    # The model must not be able to smuggle in e.g. a customer_id.
    with pytest.raises(ValidationError):
        CancelReservationInput(reservation_id="RES-ABCDEFGH", customer_id="someone-else")


def test_whitespace_is_stripped():
    assert CancelReservationInput(reservation_id="  RES-ABCDEFGH ").reservation_id == "RES-ABCDEFGH"


def test_faq_query_length():
    with pytest.raises(ValidationError):
        SearchFaqInput(query="hi")
    with pytest.raises(ValidationError):
        SearchFaqInput(query="x" * 301)
