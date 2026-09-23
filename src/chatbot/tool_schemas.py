"""Pydantic models for every tool input.

The same models produce the JSON Schema sent to Bedrock (``toolSpec.inputSchema``)
and validate whatever the model sends back before any handler runs. The model's
output is untrusted input: a validation failure is returned to the model as a
tool error so it can correct itself, and nothing touches DynamoDB.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

STATION_ID_PATTERN = r"^ST-\d{3}$"
RESERVATION_ID_PATTERN = r"^RES-[A-Z0-9]{8}$"

District = Literal["Centro", "Retiro", "Chamberi", "Salamanca", "Arganzuela", "Moncloa"]


class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class GetStationAvailabilityInput(ToolInput):
    """Look up live bike and dock availability, either for one station or for a whole district."""

    station_id: str | None = Field(default=None, pattern=STATION_ID_PATTERN, description="Station id such as ST-001.")
    district: District | None = Field(default=None, description="Madrid district to list stations for.")

    @model_validator(mode="after")
    def exactly_one_filter(self) -> GetStationAvailabilityInput:
        if (self.station_id is None) == (self.district is None):
            raise ValueError("Provide exactly one of station_id or district.")
        return self


class CreateReservationInput(ToolInput):
    """Hold one bike at a station for the signed-in customer. Only call after the user explicitly confirms."""

    station_id: str = Field(pattern=STATION_ID_PATTERN, description="Station id such as ST-001.")
    bike_type: Literal["classic", "electric"] = Field(description="Type of bike to hold.")


class ReservationIdInput(ToolInput):
    reservation_id: str = Field(pattern=RESERVATION_ID_PATTERN, description="Reservation id such as RES-7K2M9QXA.")


class GetReservationInput(ReservationIdInput):
    """Fetch the status of one of the current customer's reservations."""


class CancelReservationInput(ReservationIdInput):
    """Cancel one of the current customer's active reservations. Only call after the user explicitly confirms."""


class SearchFaqInput(ToolInput):
    """Search Bicivento's help-centre articles (prices, passes, rules, accounts, accidents, lost items)."""

    query: str = Field(min_length=3, max_length=300, description="A short natural-language search query.")
