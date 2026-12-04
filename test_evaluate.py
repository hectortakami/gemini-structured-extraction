"""Offline unit and integration tests for the evaluation harness and fake model client."""

from __future__ import annotations

import io
import json
import os
import socket
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

from google.genai import errors

import evaluate
import extractor


class EvaluationHarnessTests(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_client = extractor.client
        self._orig_api_key = os.environ.pop("GEMINI_API_KEY", None)
        extractor.client = None

    def tearDown(self) -> None:
        extractor.client = self._orig_client
        if self._orig_api_key is not None:
            os.environ["GEMINI_API_KEY"] = self._orig_api_key
        else:
            os.environ.pop("GEMINI_API_KEY", None)

    def test_dataset_coverage_and_schema(self) -> None:
        cases = evaluate.load_dataset()
        self.assertGreaterEqual(len(cases), 20)

        ids = [c["id"] for c in cases]
        self.assertEqual(len(ids), len(set(ids)), "Dataset case IDs must be unique")

        seen_request_types: set[str] = set()
        seen_statuses: set[str] = set()

        for case in cases:
            self.assertTrue(case["id"].strip())
            self.assertTrue(case["email"].strip())
            expected = case["expected"]
            seen_statuses.add(expected["status"])

            req_data = expected["request"]
            if req_data is None:
                self.assertEqual(expected["status"], "invalid_needs_review")
                self.assertEqual(expected["missing"], [])
            else:
                req = extractor.TripRequest.model_validate(req_data)
                seen_request_types.add(req.request_type)
                status, missing = extractor.route(req)
                self.assertEqual(status, expected["status"], f"Routing mismatch in {case['id']}")
                self.assertEqual(missing, expected["missing"], f"Missing mismatch in {case['id']}")

        self.assertEqual(
            seen_request_types,
            {"new_trip", "change", "cancellation", "question", "not_relevant"},
        )
        self.assertEqual(
            seen_statuses,
            {
                "saved",
                "saved_urgent",
                "partial_needs_review",
                "needs_review",
                "invalid_needs_review",
                "not_relevant",
            },
        )

    def test_offline_evaluation_full_dataset_no_api_key(self) -> None:
        def block_network(*args: object, **kwargs: object) -> None:
            raise AssertionError("Network call attempted during offline evaluation")

        with (
            patch.object(socket, "create_connection", side_effect=block_network),
            patch.object(extractor, "get_client", side_effect=AssertionError("real client must not be called")),
            redirect_stdout(io.StringIO()),
        ):
            report = evaluate.run_evaluation(offline=True)

        self.assertEqual(report["mode"], "offline")
        self.assertEqual(report["total_cases"], 26)
        self.assertEqual(report["field_evaluated_cases"], 24)
        self.assertEqual(report["routing_accuracy"], 1.0)
        self.assertEqual(report["routing_exact_accuracy"], 1.0)
        self.assertEqual(report["failures"], [])
        for field_name in evaluate.EVAL_FIELDS:
            stats = report["per_field_accuracy"][field_name]
            self.assertEqual(stats["correct"], 24, f"Expected 24/24 for {field_name}")
            self.assertEqual(stats["accuracy"], 1.0)

        formatted = evaluate.format_report(report)
        self.assertIn("Routing status accuracy: 26/26 (100.0%)", formatted)
        self.assertIn("Per-field accuracy:", formatted)

    def test_evaluation_reports_imperfect_predictions_and_normalization(self) -> None:
        future = (date.today() + timedelta(days=10)).isoformat()
        sample_cases = [
            {
                "id": "exact_normalized_match",
                "email": "Fly 4 people from Houston Hobby to Teterboro in 10 days.",
                "expected": {
                    "request": {
                        "request_type": "new_trip",
                        "origin": "Houston Hobby",
                        "destination": "Teterboro",
                        "departure_date": future,
                        "passengers": 4,
                        "urgent": False,
                        "summary": "Trip from Houston Hobby to Teterboro.",
                    },
                    "status": "saved",
                    "missing": [],
                },
            },
            {
                "id": "wrong_passengers_and_empty_summary",
                "email": "Fly 4 people from Boston to Miami in 10 days.",
                "expected": {
                    "request": {
                        "request_type": "new_trip",
                        "origin": "Boston",
                        "destination": "Miami",
                        "departure_date": future,
                        "passengers": 4,
                        "urgent": False,
                        "summary": "Trip from Boston to Miami.",
                    },
                    "status": "saved",
                    "missing": [],
                },
            },
            {
                "id": "missing_origin_causes_routing_mismatch",
                "email": "Fly 2 people from Dallas to Aspen in 10 days.",
                "expected": {
                    "request": {
                        "request_type": "new_trip",
                        "origin": "Dallas",
                        "destination": "Aspen",
                        "departure_date": future,
                        "passengers": 2,
                        "urgent": False,
                        "summary": "Trip from Dallas to Aspen.",
                    },
                    "status": "saved",
                    "missing": [],
                },
            },
            {
                "id": "wrong_request_type",
                "email": "Black Friday 50% off watches!",
                "expected": {
                    "request": {
                        "request_type": "not_relevant",
                        "origin": None,
                        "destination": None,
                        "departure_date": None,
                        "passengers": None,
                        "urgent": False,
                        "summary": "Promo email.",
                    },
                    "status": "not_relevant",
                    "missing": [],
                },
            },
        ]

        fake_client = evaluate.FakeGeminiClient(
            {
                sample_cases[0]["email"]: {
                    "request_type": "new_trip",
                    "origin": "  houston   hobby ",
                    "destination": "teterboro",
                    "departure_date": future,
                    "passengers": 4,
                    "urgent": False,
                    "summary": "Flight for four.",
                },
                sample_cases[1]["email"]: {
                    "request_type": "new_trip",
                    "origin": "Boston",
                    "destination": "Miami",
                    "departure_date": future,
                    "passengers": 5,
                    "urgent": False,
                    "summary": "   ",
                },
                sample_cases[2]["email"]: {
                    "request_type": "new_trip",
                    "origin": None,
                    "destination": "Aspen",
                    "departure_date": future,
                    "passengers": 2,
                    "urgent": False,
                    "summary": "Flight to Aspen.",
                },
                sample_cases[3]["email"]: {
                    "request_type": "question",
                    "origin": None,
                    "destination": None,
                    "departure_date": None,
                    "passengers": None,
                    "urgent": False,
                    "summary": "Classified as question mistakenly.",
                },
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            ds_path = Path(tmpdir) / "subset.json"
            ds_path.write_text(json.dumps(sample_cases), encoding="utf-8")
            with patch.object(extractor, "get_client", side_effect=AssertionError("real client must not be called")):
                report = evaluate.run_evaluation(dataset_path=ds_path, client=fake_client)

        self.assertEqual(report["total_cases"], 4)
        self.assertEqual(report["routing_correct"], 2)
        self.assertAlmostEqual(report["routing_accuracy"], 0.5)
        self.assertEqual(report["per_field_accuracy"]["request_type"]["correct"], 3)
        self.assertEqual(report["per_field_accuracy"]["origin"]["correct"], 3)
        self.assertEqual(report["per_field_accuracy"]["destination"]["correct"], 4)
        self.assertEqual(report["per_field_accuracy"]["passengers"]["correct"], 3)
        self.assertEqual(report["per_field_accuracy"]["summary"]["correct"], 3)
        self.assertEqual(len(report["failures"]), 3)

    def test_extract_repair_loop_succeeds_offline(self) -> None:
        future = (date.today() + timedelta(days=5)).isoformat()
        email = "Book 4 passengers from KTEB to KOPF in 5 days."
        bad_payload = {
            "request_type": "new_trip",
            "origin": "KTEB",
            "destination": "KOPF",
            "departure_date": future,
            "passengers": 0,
            "urgent": False,
            "summary": "Invalid passenger count.",
        }
        good_payload = {**bad_payload, "passengers": 4, "summary": "Flight from KTEB to KOPF for 4."}
        fake_client = evaluate.FakeGeminiClient({email: [bad_payload, good_payload]})

        with redirect_stdout(io.StringIO()):
            result = extractor.extract(email, max_repairs=1, client=fake_client)

        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result.passengers, 4)
        self.assertEqual(len(fake_client.models.calls), 2)
        self.assertIn("Your previous answer:", fake_client.models.calls[1]["contents"])
        self.assertIn("passengers cannot be less than 1", fake_client.models.calls[1]["contents"])

    def test_extract_unrecoverable_invalid_routes_to_invalid_needs_review(self) -> None:
        email = "Please fly 2 people from Miami to Nassau on 2020-01-15."
        invalid_payload = {
            "request_type": "new_trip",
            "origin": "Miami",
            "destination": "Nassau",
            "departure_date": "2020-01-15",
            "passengers": 2,
            "urgent": False,
            "summary": "Past date request.",
        }
        fake_client = evaluate.FakeGeminiClient({email: [invalid_payload, "{not valid json"]})

        with redirect_stdout(io.StringIO()):
            result = extractor.extract(email, max_repairs=1, client=fake_client)

        self.assertIsNone(result)
        self.assertEqual(extractor.route(result), ("invalid_needs_review", []))
        self.assertEqual(len(fake_client.models.calls), 2)

    def test_generate_with_fallback_switches_model_on_retryable_status(self) -> None:
        if len(extractor.MODELS) < 2:
            self.skipTest("Need at least 2 configured models to test fallback")
        email = "Cancel booking #4821."
        valid_payload = {
            "request_type": "cancellation",
            "origin": None,
            "destination": None,
            "departure_date": None,
            "passengers": None,
            "urgent": False,
            "summary": "Cancel booking #4821.",
        }
        err_429 = errors.APIError(429, {"error": {"message": "Rate limited", "status": "RESOURCE_EXHAUSTED"}})
        fake_client = evaluate.FakeGeminiClient({email: [err_429, valid_payload]})

        with redirect_stdout(io.StringIO()):
            result = extractor.extract(email, client=fake_client)

        self.assertIsNotNone(result)
        self.assertEqual(len(fake_client.models.calls), 2)
        self.assertEqual(fake_client.models.calls[0]["model"], extractor.MODELS[0])
        self.assertEqual(fake_client.models.calls[1]["model"], extractor.MODELS[1])

    def test_generate_with_fallback_raises_immediately_on_non_fallback_status(self) -> None:
        email = "Cancel booking #4821."
        err_400 = errors.APIError(400, {"error": {"message": "Bad request", "status": "INVALID_ARGUMENT"}})
        fake_client = evaluate.FakeGeminiClient({email: [err_400]})

        with self.assertRaises(errors.APIError):
            extractor.extract(email, client=fake_client)

        self.assertEqual(len(fake_client.models.calls), 1)

    def test_cli_offline_strict_and_json(self) -> None:
        stdout_text = io.StringIO()
        with patch.object(extractor, "get_client", side_effect=AssertionError("real client must not be called")):
            with redirect_stdout(stdout_text):
                rc = evaluate.main(["--offline", "--strict"])
        self.assertEqual(rc, 0)
        self.assertIn("All cases passed.", stdout_text.getvalue())

        stdout_json = io.StringIO()
        stderr_json = io.StringIO()
        with patch.object(extractor, "get_client", side_effect=AssertionError("real client must not be called")):
            with redirect_stdout(stdout_json), redirect_stderr(stderr_json):
                rc_json = evaluate.main(["--offline", "--json"])
        self.assertEqual(rc_json, 0)
        parsed = json.loads(stdout_json.getvalue())
        self.assertEqual(parsed["total_cases"], 26)
        self.assertEqual(parsed["routing_accuracy"], 1.0)
        self.assertIn("[repair]", stderr_json.getvalue())

        with patch.object(evaluate, "load_dotenv"), self.assertRaises(SystemExit) as ctx:
            evaluate.main([])
        self.assertIn("GEMINI_API_KEY", str(ctx.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
