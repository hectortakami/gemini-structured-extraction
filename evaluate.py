"""Evaluation harness for the Trip Request Extractor pipeline.

Runs the extractor + router over a labeled dataset (`eval_dataset.json`) and reports
per-field accuracy and routing accuracy. Supports both live Gemini runs and fully
offline runs via an injectable fake model client.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

import extractor

DEFAULT_DATASET_PATH = Path(__file__).with_name("eval_dataset.json")
EVAL_FIELDS = (
    "request_type",
    "origin",
    "destination",
    "departure_date",
    "passengers",
    "urgent",
    "summary",
)
FIELD_MATCH_MODES = {
    "request_type": "exact",
    "origin": "normalized_str",
    "destination": "normalized_str",
    "departure_date": "exact",
    "passengers": "exact",
    "urgent": "exact",
    "summary": "non_empty_str",
}
_DATE_PLACEHOLDER_RE = re.compile(r"\{\{(date|iso):([+-]?\d+)\}\}")


@dataclass
class FakeResponse:
    text: str | None


@dataclass
class FakeModels:
    responses_by_email: dict[str, Any] = field(default_factory=dict)
    default_response: str | None = None
    responder: Callable[[str, str, Any], str] | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)
    _call_counts: dict[str, int] = field(default_factory=dict)

    @staticmethod
    def extract_email_from_prompt(contents: str) -> str:
        """Extract the original email body from an initial or repair prompt."""
        marker = "\n\nEmail:\n"
        start = contents.find(marker)
        if start == -1:
            return contents
        body = contents[start + len(marker) :]
        repair_marker = "\n\nYour previous answer:\n"
        end = body.find(repair_marker)
        return body if end == -1 else body[:end]

    @staticmethod
    def _coerce_text(value: Any) -> str:
        if isinstance(value, str):
            return value
        if hasattr(value, "model_dump_json"):
            return value.model_dump_json()
        return json.dumps(value)

    def generate_content(self, *, model: str, contents: str, config: Any = None) -> FakeResponse:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.responder is not None:
            return FakeResponse(text=self.responder(model, contents, config))

        email = self.extract_email_from_prompt(contents)
        if email not in self.responses_by_email:
            if self.default_response is not None:
                return FakeResponse(text=self.default_response)
            raise KeyError(f"No fake response configured for email: {email!r}")

        entry = self.responses_by_email[email]
        if isinstance(entry, (list, tuple)):
            idx = self._call_counts.get(email, 0)
            self._call_counts[email] = idx + 1
            chosen = entry[min(idx, len(entry) - 1)]
        else:
            chosen = entry

        if isinstance(chosen, Exception):
            raise chosen
        return FakeResponse(text=self._coerce_text(chosen))


class FakeGeminiClient:
    """Drop-in offline replacement for google.genai.Client in tests and offline evals."""

    def __init__(
        self,
        responses_by_email: dict[str, Any] | None = None,
        *,
        default_response: str | None = None,
        responder: Callable[[str, str, Any], str] | None = None,
    ) -> None:
        self.models = FakeModels(
            responses_by_email=dict(responses_by_email or {}),
            default_response=default_response,
            responder=responder,
        )


def resolve_placeholders(text: str, today: date | None = None) -> str:
    """Resolve `{{date:+N}}` and `{{iso:+N}}` placeholders relative to `today`."""
    base = today or date.today()

    def _replace(match: re.Match[str]) -> str:
        kind, offset_str = match.group(1), match.group(2)
        target = base + timedelta(days=int(offset_str))
        if kind == "iso":
            return target.isoformat()
        return f"{target.strftime('%B')} {target.day}, {target.year}"

    return _DATE_PLACEHOLDER_RE.sub(_replace, text)


def load_dataset(path: Path | str = DEFAULT_DATASET_PATH, today: date | None = None) -> list[dict[str, Any]]:
    """Load labeled evaluation cases and resolve date placeholders."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = raw["cases"] if isinstance(raw, dict) and "cases" in raw else raw
    resolved: list[dict[str, Any]] = []
    for item in cases:
        expected = dict(item["expected"])
        req = expected.get("request")
        if req is not None:
            req = dict(req)
            if isinstance(req.get("departure_date"), str):
                req["departure_date"] = resolve_placeholders(req["departure_date"], today=today)
            expected["request"] = req
        resolved.append(
            {
                "id": item["id"],
                "email": resolve_placeholders(item["email"], today=today),
                "expected": expected,
            }
        )
    return resolved


def _simulated_invalid_payload(email: str) -> dict[str, Any]:
    """Produce a schema-shaped payload that intentionally fails Pydantic validators."""
    return {
        "request_type": "new_trip",
        "origin": "Miami" if "Miami" in email else "Teterboro",
        "destination": "Nassau" if "Nassau" in email else "Bedford",
        "departure_date": "2020-01-15" if "2020-01-15" in email else (date.today() + timedelta(days=7)).isoformat(),
        "passengers": 0 if "0 passengers" in email else 2,
        "urgent": False,
        "summary": "Simulated invalid extraction that fails Pydantic field validation.",
    }


def build_offline_client(cases: Sequence[dict[str, Any]]) -> FakeGeminiClient:
    """Create a FakeGeminiClient backed by the expected outputs of `cases`."""
    responses: dict[str, Any] = {}
    for case in cases:
        req = case["expected"].get("request")
        if req is None:
            responses[case["email"]] = _simulated_invalid_payload(case["email"])
        else:
            responses[case["email"]] = req
    return FakeGeminiClient(responses)


def _norm_str(value: Any) -> str | None:
    if value is None:
        return None
    return " ".join(str(value).split()).casefold()


def fields_match(field_name: str, actual: Any, expected: Any) -> bool:
    """Compare one extracted field against its expected value."""
    mode = FIELD_MATCH_MODES[field_name]
    if mode == "normalized_str":
        return _norm_str(actual) == _norm_str(expected)
    if mode == "non_empty_str":
        return isinstance(actual, str) and bool(actual.strip())
    return actual == expected


def evaluate_case(case: dict[str, Any], client: extractor.ModelClient | None = None) -> dict[str, Any]:
    """Run extraction and routing on one labeled case and compare against expectations."""
    expected = case["expected"]
    expected_request = expected.get("request")
    expected_status = expected["status"]
    expected_missing = list(expected.get("missing", []))

    actual_request = extractor.extract(case["email"], client=client)
    actual_status, actual_missing = extractor.route(actual_request)

    routing_match = actual_status == expected_status
    missing_match = actual_missing == expected_missing

    field_results: dict[str, bool] | None = None
    if expected_request is not None:
        field_results = {}
        for name in EVAL_FIELDS:
            if actual_request is None:
                field_results[name] = False
            else:
                field_results[name] = fields_match(name, getattr(actual_request, name), expected_request[name])

    all_fields_match = True if field_results is None else all(field_results.values())
    return {
        "id": case["id"],
        "expected_status": expected_status,
        "actual_status": actual_status,
        "expected_missing": expected_missing,
        "actual_missing": actual_missing,
        "routing_match": routing_match,
        "missing_match": missing_match,
        "expected_request_type": expected_request["request_type"] if expected_request else None,
        "actual_request": actual_request.model_dump() if actual_request is not None else None,
        "expected_request": expected_request,
        "field_results": field_results,
        "passed": routing_match and missing_match and all_fields_match,
    }


def run_evaluation(
    dataset_path: Path | str = DEFAULT_DATASET_PATH,
    *,
    client: extractor.ModelClient | None = None,
    offline: bool = False,
    today: date | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run the full pipeline over `dataset_path` and compute accuracy metrics."""
    cases = load_dataset(dataset_path, today=today)
    if limit is not None:
        cases = cases[:limit]
    if not cases:
        raise ValueError("Evaluation dataset is empty.")

    active_client = client
    if offline and active_client is None:
        active_client = build_offline_client(cases)

    results = [evaluate_case(case, client=active_client) for case in cases]
    total_cases = len(results)
    routing_correct = sum(1 for r in results if r["routing_match"])
    routing_exact_correct = sum(1 for r in results if r["routing_match"] and r["missing_match"])

    field_cases = [r for r in results if r["field_results"] is not None]
    field_total = len(field_cases)
    per_field_accuracy: dict[str, dict[str, Any]] = {}
    for name in EVAL_FIELDS:
        correct = sum(1 for r in field_cases if r["field_results"][name])
        per_field_accuracy[name] = {
            "correct": correct,
            "total": field_total,
            "accuracy": (correct / field_total) if field_total else 0.0,
            "match_mode": FIELD_MATCH_MODES[name],
        }

    by_request_type: dict[str, dict[str, Any]] = {}
    for r in results:
        key = r["expected_request_type"] or "invalid_unparsed"
        bucket = by_request_type.setdefault(key, {"total": 0, "routing_correct": 0})
        bucket["total"] += 1
        if r["routing_match"]:
            bucket["routing_correct"] += 1

    by_status: dict[str, dict[str, Any]] = {}
    for r in results:
        key = r["expected_status"]
        bucket = by_status.setdefault(key, {"total": 0, "routing_correct": 0})
        bucket["total"] += 1
        if r["routing_match"]:
            bucket["routing_correct"] += 1

    failures = [r for r in results if not r["passed"]]
    return {
        "mode": "offline" if (offline or client is not None) else "live",
        "dataset": str(dataset_path),
        "total_cases": total_cases,
        "field_evaluated_cases": field_total,
        "routing_correct": routing_correct,
        "routing_accuracy": routing_correct / total_cases,
        "routing_exact_correct": routing_exact_correct,
        "routing_exact_accuracy": routing_exact_correct / total_cases,
        "per_field_accuracy": per_field_accuracy,
        "by_request_type": by_request_type,
        "by_status": by_status,
        "failures": failures,
        "results": results,
    }


def format_report(report: dict[str, Any]) -> str:
    """Format an evaluation report dictionary into a readable terminal summary."""
    lines = [
        f"Evaluation Report ({report['mode']})",
        f"Dataset: {report['dataset']}",
        f"Cases: {report['total_cases']} total ({report['field_evaluated_cases']} with expected TripRequest fields)",
        "",
        (
            f"Routing status accuracy: {report['routing_correct']}/{report['total_cases']} "
            f"({report['routing_accuracy'] * 100:.1f}%)"
        ),
        (
            f"Routing exact accuracy (status + missing): {report['routing_exact_correct']}/{report['total_cases']} "
            f"({report['routing_exact_accuracy'] * 100:.1f}%)"
        ),
        "",
        "Per-field accuracy:",
    ]
    for name in EVAL_FIELDS:
        stats = report["per_field_accuracy"][name]
        lines.append(
            f"  {name:<15} {stats['correct']:>2}/{stats['total']:<2} "
            f"({stats['accuracy'] * 100:5.1f}%)  [{stats['match_mode']}]"
        )

    lines.append("")
    lines.append("Routing by expected status:")
    for status, stats in report["by_status"].items():
        lines.append(f"  {status:<21} {stats['routing_correct']}/{stats['total']}")

    lines.append("")
    lines.append("Cases by expected request_type:")
    for req_type, stats in report["by_request_type"].items():
        lines.append(f"  {req_type:<21} {stats['routing_correct']}/{stats['total']}")

    if report["failures"]:
        lines.append("")
        lines.append(f"Failures ({len(report['failures'])}):")
        for failure in report["failures"]:
            failed_fields = (
                [k for k, ok in failure["field_results"].items() if not ok]
                if failure["field_results"] is not None
                else []
            )
            lines.append(
                f"  - {failure['id']}: status={failure['actual_status']} (expected {failure['expected_status']}), "
                f"missing={failure['actual_missing']} (expected {failure['expected_missing']}), "
                f"failed_fields={failed_fields}"
            )
    else:
        lines.append("")
        lines.append("All cases passed.")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Trip Request Extractor over a labeled email dataset.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH, help="Path to labeled JSON dataset.")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run fully offline using FakeGeminiClient (no API key or network calls).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N cases.")
    parser.add_argument("--json", action="store_true", help="Print the full report as JSON.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with status 1 if any routing or field check fails.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if not args.offline:
        load_dotenv()
        if not os.getenv("GEMINI_API_KEY") and extractor.client is None:
            raise SystemExit(
                "GEMINI_API_KEY is not set. Set it in .env or the environment for live evaluation, "
                "or pass --offline to run with the fake model client."
            )

    if args.json:
        # Keep stdout strictly valid JSON; route extractor repair/fallback logs to stderr.
        with contextlib.redirect_stdout(sys.stderr):
            report = run_evaluation(dataset_path=args.dataset, offline=args.offline, limit=args.limit)
        print(json.dumps(report, indent=2))
    else:
        report = run_evaluation(dataset_path=args.dataset, offline=args.offline, limit=args.limit)
        print(format_report(report))

    if args.strict and report["failures"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
