"""Offline tests: they check the schema and the routing rules without calling the API."""

import json
from datetime import date, timedelta
from unittest.mock import patch

from google.genai import errors
from pydantic import ValidationError

from evaluate import FakeClient
from extractor import TripRequest, extract, route

FUTURE = (date.today() + timedelta(days=15)).isoformat()
GOOD = {
    "request_type": "new_trip", "origin": "Houston Hobby", "destination": "Teterboro",
    "departure_date": FUTURE, "passengers": 4, "urgent": False,
    "summary": "Laura requests a flight for 4 from Houston Hobby to Teterboro.",
}


def test_validators() -> None:
    TripRequest.model_validate(GOOD)
    for field, bad_value in [("departure_date", "2026-02-30"), ("departure_date", "2025-01-01"), ("passengers", 0)]:
        try:
            TripRequest.model_validate({**GOOD, field: bad_value})
        except ValidationError:
            continue
        raise AssertionError(f"not caught: {field}={bad_value}")


def test_routing() -> None:
    def make(**changes: object) -> TripRequest:
        return TripRequest.model_validate({**GOOD, **changes})

    assert route(make()) == ("saved", [])
    assert route(make(urgent=True)) == ("saved_urgent", [])
    assert route(make(origin=None, passengers=None)) == ("partial_needs_review", ["origin", "passengers"])
    assert route(make(request_type="change", origin=None, destination=None)) == ("saved", [])
    assert route(make(request_type="question")) == ("needs_review", [])
    assert route(make(request_type="not_relevant")) == ("not_relevant", [])
    assert route(None) == ("invalid_needs_review", [])


def test_extract_with_fake_client() -> None:
    overloaded = errors.ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "overloaded"}})
    fake = FakeClient([overloaded, json.dumps({**GOOD, "passengers": 0}), json.dumps(GOOD)])
    with patch("extractor.MODELS", ["model-a", "model-b"]):
        request = extract("Hi team, we need to fly 4 people from Houston Hobby to Teterboro.", client=fake)
        # 503 on model-a falls back to model-b; its invalid answer gets one repair attempt
        assert request == TripRequest.model_validate(GOOD)
        assert [call["model"] for call in fake.calls] == ["model-a", "model-b", "model-a"]
        assert "Your previous answer" in fake.calls[2]["contents"]
        assert extract("Hi team", client=FakeClient(["not json", "still not json"])) is None


if __name__ == "__main__":
    for test in (test_validators, test_routing, test_extract_with_fake_client):
        test()
        print(f"PASS  {test.__name__}")
