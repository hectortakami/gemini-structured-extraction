"""
Trip Request Extractor: turn a client email into a validated trip request and decide where it goes.

To reuse this pipeline for another scenario, change three things:
the schema (TripRequest), the instructions (SYSTEM) and the routing rules (route).
"""

import os
from datetime import date
from typing import Literal

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field, ValidationError, field_validator


class TripRequest(BaseModel):
    # ==================================
    # 1. Descriptions guide the model
    # ==================================

    # Closed list: the model must pick one of these options
    request_type: Literal["new_trip", "change", "cancellation", "question", "not_relevant"]
    # Optional fields can be null; the code decides what to do when they are
    origin: str | None = Field(description="Departure airport or city; null if not stated")
    destination: str | None = Field(description="Arrival airport or city; null if not stated")
    # YYYY-MM-DD. A null date is checked in code and sends the request to a person
    departure_date: str | None = Field(
        description="Departure date as YYYY-MM-DD. Resolve relative dates like 'tomorrow' "
        "using today's date. Null if not stated."
    )
    passengers: int | None = Field(description="Number of passengers as a whole number; null if not stated")
    # Objective criterion so the model doesn't guess: explicitly urgent, or needed within 24 hours
    urgent: bool = Field(
        description="True only if the email says it is urgent or asks for something within 24 hours"
    )
    summary: str = Field(description="One sentence in English describing the email, for the person who reviews it")

    # ==================================
    # 2. Validators enforce the rules
    # ==================================
    # Anything that must be true, like a real date or at least one passenger, I check in code.

    @field_validator("departure_date")
    @classmethod
    def real_future_date(cls, value: str | None) -> str | None:
        if value is None:
            return value  # missing data is allowed; routing sends it to a person
        parsed = date.fromisoformat(value)  # raises ValueError if it isn't a real YYYY-MM-DD date
        if parsed < date.today():
            raise ValueError("departure_date cannot be in the past")
        return value

    @field_validator("passengers")
    @classmethod
    def valid_pax_count(cls, value: int | None) -> int | None:
        if value is None:
            return value
        if value < 1:
            raise ValueError("passengers cannot be less than 1")
        return value


# ==================================
# 3. Model client
# ==================================
load_dotenv()
_client: genai.Client | None = None


def get_client() -> genai.Client:
    """Create the Gemini client on first use, so importing this module (and the offline tests) needs no key."""
    global _client
    if _client is None:
        _client = genai.Client(
            api_key=os.environ["GEMINI_API_KEY"],
            enterprise=False,
            # Each model gets 3 attempts with exponential backoff (about 1s, then 2s) for 408, 429 and 5xx errors
            http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=3)),
        )
    return _client


def __getattr__(name: str) -> object:
    # Keeps `extractor.client` working now that the client is created lazily
    if name == "client":
        return get_client()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# Models to try in order. If one is overloaded or unavailable, the next one answers.
MODELS = [
    name.strip()
    for name in os.getenv("GEMINI_MODELS", "gemini-3.5-flash,gemini-3.5-flash-lite,gemini-3.7-flash").split(",")
    if name.strip()
]
# Errors where another model can help: not found, rate limit, server overload.
# Anything else (bad key, bad request) is raised right away: switching models won't fix it.
FALLBACK_STATUS = {404, 429, 500, 502, 503, 504}

SYSTEM = (
    "You extract trip requests from client emails for a private flight trip-planning team. "
    "Use null for anything the email does not state. Never invent airports, dates or passenger counts. "
    "Emails that are not about a trip, such as promotions, are not_relevant."
)


def generate_with_fallback(
    prompt: str, config: types.GenerateContentConfig, client: genai.Client | None = None
) -> tuple[str, str]:
    """Try each model in MODELS until one answers. Returns (text, model that answered).

    `client` defaults to the Gemini client; tests pass a fake with the same `models.generate_content` method.
    """
    client = client or get_client()
    last_error: errors.APIError | None = None
    for model in MODELS:
        try:
            response = client.models.generate_content(model=model, contents=prompt, config=config)
            return response.text or "", model
        except errors.APIError as err:
            if err.code not in FALLBACK_STATUS:
                raise
            print(f"  [fallback] {model} failed with {err.code} {err.status}; trying the next model")
            last_error = err
    raise RuntimeError(f"All models failed: {', '.join(MODELS)}") from last_error


# ==================================
# 4. Extraction with one repair attempt
# ==================================
def build_prompt(email: str) -> str:
    # Today's date lets the model turn "tomorrow" or "next Friday" into a real date
    return f"Today is {date.today().isoformat()}.\n\nEmail:\n{email}"


def call_model(prompt: str, client: genai.Client | None = None) -> tuple[str, str]:
    """Send a prompt to the model. Returns (raw JSON answer, model that answered)."""
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM,
        response_mime_type="application/json",
        response_json_schema=TripRequest.model_json_schema(),
    )
    return generate_with_fallback(prompt, config, client)


def extract(email: str, max_repairs: int = 1, client: genai.Client | None = None) -> TripRequest | None:
    """Extract and validate one email. Returns None if the output is still invalid: a person reviews it."""
    prompt = build_prompt(email)
    for attempt in range(max_repairs + 1):
        raw, model = call_model(prompt, client)
        try:
            return TripRequest.model_validate_json(raw)
        except ValidationError as err:
            print(f"  [repair] {model} returned invalid output (attempt {attempt + 1}): {err.errors()[0]['msg']}")
            prompt = (
                f"{build_prompt(email)}\n\nYour previous answer:\n{raw}\n\nIt failed validation:\n{err}\n\n"
                "Return a corrected answer. Use null if the email doesn't support a valid value. "
                "Never invent data to pass validation."
            )
    return None


# ==================================
# 5. Routing: business rules live in code, not in the prompt
# ==================================
MANDATORY_FOR_NEW_TRIP = ("origin", "destination", "departure_date", "passengers")


def route(request: TripRequest | None) -> tuple[str, list[str]]:
    """Decide where an email goes. Returns (status, missing mandatory fields)."""
    if request is None:
        return "invalid_needs_review", []
    if request.request_type == "not_relevant":
        return "not_relevant", []
    if request.request_type == "question":
        return "needs_review", []
    missing = []
    if request.request_type == "new_trip":
        missing = [name for name in MANDATORY_FOR_NEW_TRIP if getattr(request, name) is None]
    if missing:
        return "partial_needs_review", missing
    return ("saved_urgent" if request.urgent else "saved"), []


if __name__ == "__main__":
    emails = [
        "Hi team, we need to fly 4 people from Houston Hobby to Teterboro on December 18. Thanks, Laura",
        "URGENT: Mr. Lee's flight tomorrow needs to leave at 7am instead of 10am.",
        "We're thinking about a family trip to Cabo sometime in January.",
        "Black Friday deal: 40% off luxury watches this weekend only!",
    ]
    for email in emails:
        print(f"\nEMAIL: {email}")
        request = extract(email)
        status, missing = route(request)
        print(f"STATUS: {status}" + (f" (missing: {', '.join(missing)})" if missing else ""))
        if request:
            print(f"DATA: {request.model_dump_json()}")
