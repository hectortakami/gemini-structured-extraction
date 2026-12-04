"""Offline tests for the evaluation harness: no API key, no network, the model is a fake client."""

import io
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from evaluate import (
    SCORED_FIELDS, STATUSES, FakeClient, evaluate, fake_answers, field_matches, first, load_cases, main, summarize,
)
from extractor import TripRequest, route


@contextmanager
def offline() -> Iterator[None]:
    """Remove the API key and make any attempt to reach the network or build the real client fail the test."""
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("an offline test tried to use the network or the real Gemini client")

    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ))
        os.environ.pop("GEMINI_API_KEY", None)
        for target in ("socket.socket.connect", "socket.create_connection", "socket.getaddrinfo",
                       "extractor.get_client", "evaluate.get_client"):
            stack.enter_context(patch(target, refuse))
        yield


def test_import_needs_no_key() -> None:
    env = {key: value for key, value in os.environ.items() if key != "GEMINI_API_KEY"}
    subprocess.run([sys.executable, "-c", "import extractor, evaluate"], env=env, check=True,
                   cwd=Path(__file__).parent)


def test_dataset_coverage() -> None:
    cases = load_cases()
    assert len(cases) >= 20
    assert {case["expected"]["status"] for case in cases} == set(STATUSES)
    request_types = {first(case["expected"].get("request_type")) for case in cases} - {None}
    assert request_types == {"new_trip", "change", "cancellation", "question", "not_relevant"}


def test_labels_follow_routing_rules() -> None:
    # Every labeled record must be valid and route to its labeled status, or the labels contradict the rules
    for case in load_cases():
        expected = case["expected"]
        if expected["status"] == "invalid_needs_review":
            continue
        record = {name: first(expected[name]) for name in SCORED_FIELDS}
        request = TripRequest.model_validate({**record, "summary": "label check"})
        assert route(request)[0] == expected["status"], case["id"]


def test_field_matching() -> None:
    assert field_matches(["Westchester (HPN)", "HPN"], "westchester  HPN")
    assert field_matches(["2026-12-05", None], None)
    assert not field_matches("Teterboro", "Teterboro Airport")
    assert not field_matches(1, True)  # a boolean never matches a number


def test_fake_run_is_offline_and_perfect() -> None:
    cases = load_cases()
    clients: dict[str, FakeClient] = {}

    def client_for(case: dict) -> FakeClient:
        clients[case["id"]] = FakeClient(fake_answers(case))
        return clients[case["id"]]

    with offline(), redirect_stdout(io.StringIO()):
        results = evaluate(cases, client_for)
    summary = summarize(results)
    assert summary["routing"]["accuracy"] == 1.0
    assert summary["all_fields"]["accuracy"] == 1.0
    assert summary["errors"] == 0
    # The scripted cases go through the repair attempt
    assert len(clients["new-trip-past-date"].calls) == 2
    assert len(clients["invalid-not-json"].calls) == 2
    assert "Your previous answer" in clients["new-trip-past-date"].calls[1]["contents"]


def test_scoring_counts_mistakes() -> None:
    case = next(case for case in load_cases() if case["id"] == "new-trip-complete")
    good = json.loads(fake_answers(case)[0])
    wrong = json.dumps({**good, "origin": "Houston Intercontinental", "urgent": True})
    answers = {
        "wrong-fields": [wrong],              # valid but wrong: saved_urgent instead of saved
        "never-valid": ["nope", "nope"],      # invalid twice: no record at all
        "api-error": [],                      # the fake raises: counted as an error
    }
    cases = [{**case, "id": case_id} for case_id in answers]

    with offline(), redirect_stdout(io.StringIO()):
        results = evaluate(cases, lambda case: FakeClient(answers[case["id"]]))
    by_id = {result["id"]: result for result in results}

    assert by_id["wrong-fields"]["status"] == "saved_urgent"
    assert [name for name, ok in by_id["wrong-fields"]["fields"].items() if not ok] == ["origin", "urgent"]
    assert by_id["never-valid"]["status"] == "invalid_needs_review"
    assert not any(by_id["never-valid"]["fields"].values())
    assert by_id["api-error"]["status"] == "error" and by_id["api-error"]["error"]

    summary = summarize(results)
    assert summary["routing"] == {"correct": 0, "total": 3, "accuracy": 0.0}
    assert summary["fields"]["origin"]["correct"] == 0
    assert summary["fields"]["destination"] == {"correct": 1, "total": 3, "accuracy": 1 / 3}
    assert summary["errors"] == 1


def test_cli_fake_run_writes_json() -> None:
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "results.json"
        with offline(), redirect_stdout(io.StringIO()) as printed:
            assert main(["--fake", "--json", str(output)]) == 0
        report = json.loads(output.read_text())
    assert report["summary"]["routing"]["accuracy"] == 1.0
    assert len(report["results"]) == len(load_cases())
    assert "Routing accuracy" in printed.getvalue()


if __name__ == "__main__":
    for test in (test_import_needs_no_key, test_dataset_coverage, test_labels_follow_routing_rules,
                 test_field_matching, test_fake_run_is_offline_and_perfect, test_scoring_counts_mistakes,
                 test_cli_fake_run_writes_json):
        test()
        print(f"PASS  {test.__name__}")
