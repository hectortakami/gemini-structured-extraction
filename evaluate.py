"""
Evaluation harness: run the pipeline over a labeled set of emails and report per-field and routing accuracy.

python evaluate.py          # live: calls Gemini, needs GEMINI_API_KEY
python evaluate.py --fake   # offline: a fake model client replays scripted answers; no key, no network
"""

import argparse
import json
import re
import sys
from collections.abc import Callable, Iterable
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from extractor import extract, get_client, route

DATASET = Path(__file__).with_name("eval_dataset.json")
# summary is free text with no single right answer, so it is not scored
SCORED_FIELDS = ("request_type", "origin", "destination", "departure_date", "passengers", "urgent")
STATUSES = ("saved", "saved_urgent", "partial_needs_review", "needs_review", "invalid_needs_review", "not_relevant")


# ==================================
# 1. Dataset
# ==================================
# Dates are relative to the day of the run, so the labels never fall into the past
DATE_TEMPLATE = re.compile(r"\{(date|day|iso):([+-]\d+)\}")


def render(value: Any, today: date) -> Any:
    """Resolve {date:+N} ('December 18, 2026'), {day:+N} ('December 18') and {iso:+N} ('2026-12-18')."""
    if isinstance(value, str):
        def resolve(match: re.Match[str]) -> str:
            day = today + timedelta(days=int(match.group(2)))
            if match.group(1) == "iso":
                return day.isoformat()
            text = f"{day:%B} {day.day}"
            return f"{text}, {day.year}" if match.group(1) == "date" else text
        return DATE_TEMPLATE.sub(resolve, value)
    if isinstance(value, list):
        return [render(item, today) for item in value]
    if isinstance(value, dict):
        return {key: render(item, today) for key, item in value.items()}
    return value


def load_cases(path: Path = DATASET, today: date | None = None) -> list[dict]:
    """Load the labeled emails, resolve their dates and check that every label is complete."""
    cases = render(json.loads(path.read_text())["cases"], today or date.today())
    seen = set()
    for case in cases:
        expected = case["expected"]
        if case["id"] in seen:
            raise ValueError(f"duplicate case id: {case['id']}")
        seen.add(case["id"])
        if expected["status"] not in STATUSES:
            raise ValueError(f"{case['id']}: unknown status {expected['status']!r}")
        if expected["status"] != "invalid_needs_review":
            missing = [name for name in SCORED_FIELDS if name not in expected]
            if missing:
                raise ValueError(f"{case['id']}: expected is missing {', '.join(missing)}")
        if case.get("offline_only") and not case.get("fake_responses"):
            raise ValueError(f"{case['id']}: offline_only cases need fake_responses")
    return cases


# ==================================
# 2. Fake model client, for offline runs
# ==================================
class FakeClient:
    """Offline stand-in for genai.Client: returns scripted answers in order and records every call.

    An answer can be a string (the model's raw text) or an exception to raise, such as errors.ServerError.
    """

    def __init__(self, answers: Iterable[str | Exception]):
        self.answers = list(answers)
        self.calls: list[dict] = []
        self.models = SimpleNamespace(generate_content=self.generate_content)

    def generate_content(self, *, model: str, contents: str, config: object = None) -> SimpleNamespace:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if not self.answers:
            raise AssertionError("FakeClient has no scripted answers left")
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(text=answer)


def first(value: Any) -> Any:
    return value[0] if isinstance(value, list) else value


def fake_answers(case: dict) -> list[str]:
    """The case's scripted answers, or else a perfect answer built from its labels."""
    if "fake_responses" in case:
        return [item if isinstance(item, str) else json.dumps(item) for item in case["fake_responses"]]
    answer = {name: first(case["expected"][name]) for name in SCORED_FIELDS}
    answer["summary"] = f"Labeled answer for {case['id']}."
    return [json.dumps(answer)]


# ==================================
# 3. Running and scoring
# ==================================
def normalize(value: Any) -> tuple[type, Any]:
    # Text is compared ignoring case and punctuation; the type is kept so that True never matches 1
    if isinstance(value, str):
        return str, " ".join(re.sub(r"\W+", " ", value.casefold()).split())
    return type(value), value


def field_matches(expected: Any, actual: Any) -> bool:
    accepted = expected if isinstance(expected, list) else [expected]
    return normalize(actual) in [normalize(item) for item in accepted]


def run_case(case: dict, client: Any = None) -> dict:
    """Run one email through extract() and route(), and compare the result with its labels."""
    expected = case["expected"]
    try:
        request = extract(case["email"], client=client)
        status, missing = route(request)
        error = None
    except Exception as err:  # one failing email must not stop the run
        request, status, missing, error = None, "error", [], f"{type(err).__name__}: {err}"
    predicted = request.model_dump() if request else None
    fields = {}
    if expected["status"] != "invalid_needs_review":
        fields = {
            name: predicted is not None and field_matches(expected[name], predicted[name]) for name in SCORED_FIELDS
        }
    return {
        "id": case["id"],
        "expected": expected,
        "status": status,
        "status_ok": status == expected["status"],
        "missing": missing,
        "fields": fields,
        "predicted": predicted,
        "error": error,
    }


def evaluate(
    cases: list[dict],
    client_for: Callable[[dict], Any] = lambda case: None,
    log: Callable[[str], None] | None = None,
) -> list[dict]:
    """Run every case. client_for(case) gives the model client for it; None means the real Gemini client."""
    results = []
    for number, case in enumerate(cases, 1):
        if log:
            log(f"[{number}/{len(cases)}] {case['id']}")
        results.append(run_case(case, client_for(case)))
    return results


def ratio(correct: int, total: int) -> dict:
    return {"correct": correct, "total": total, "accuracy": correct / total if total else None}


def summarize(results: list[dict]) -> dict:
    scored = [result for result in results if result["fields"]]
    by_status = {}
    for status in STATUSES:
        group = [result for result in results if result["expected"]["status"] == status]
        if group:
            by_status[status] = ratio(sum(result["status_ok"] for result in group), len(group))
    return {
        "cases": len(results),
        "errors": sum(result["error"] is not None for result in results),
        "routing": ratio(sum(result["status_ok"] for result in results), len(results)),
        "routing_by_status": by_status,
        "fields": {name: ratio(sum(result["fields"][name] for result in scored), len(scored)) for name in SCORED_FIELDS},
        "all_fields": ratio(sum(all(result["fields"].values()) for result in scored), len(scored)),
    }


def percent(score: dict) -> str:
    accuracy = "n/a" if score["accuracy"] is None else f"{score['accuracy']:.1%}"
    return f"{score['correct']:>3}/{score['total']:<3} {accuracy:>7}"


def format_report(summary: dict, results: list[dict]) -> str:
    lines = [f"\nRouting accuracy        {percent(summary['routing'])}"]
    lines += [f"  {status:<21} {percent(score)}" for status, score in summary["routing_by_status"].items()]
    lines.append(f"\nField accuracy ({summary['all_fields']['total']} cases with an expected record)")
    lines += [f"  {name:<21} {percent(score)}" for name, score in summary["fields"].items()]
    lines.append(f"  {'all fields correct':<21} {percent(summary['all_fields'])}")

    mismatches = []
    for result in results:
        problems = []
        if not result["status_ok"]:
            problems.append(f"status {result['status']} (expected {result['expected']['status']})")
        for name, ok in result["fields"].items():
            if not ok:
                got = result["predicted"][name] if result["predicted"] else "no record"
                problems.append(f"{name}: expected {result['expected'][name]!r}, got {got!r}")
        if result["error"]:
            problems.append(result["error"])
        if problems:
            mismatches.append(f"  {result['id']}\n" + "\n".join(f"    - {problem}" for problem in problems))
    lines.append(f"\nMismatches: {len(mismatches)}" + (f" (errors: {summary['errors']})" if summary["errors"] else ""))
    lines += mismatches
    return "\n".join(lines)


# ==================================
# 4. Command line
# ==================================
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the trip request pipeline on a labeled dataset.")
    parser.add_argument(
        "--fake", action="store_true", help="offline run: a fake client replays scripted answers, no API calls"
    )
    parser.add_argument("--dataset", type=Path, default=DATASET, help="labeled cases (default: eval_dataset.json)")
    parser.add_argument("--json", type=Path, help="also write the summary and per-case results to this file")
    args = parser.parse_args(argv)

    cases = load_cases(args.dataset)
    if args.fake:
        client_for: Callable[[dict], Any] = lambda case: FakeClient(fake_answers(case))
        print(f"Offline run with a fake model client: {len(cases)} cases")
    else:
        skipped = [case["id"] for case in cases if case.get("offline_only")]
        cases = [case for case in cases if not case.get("offline_only")]
        try:
            get_client()  # fail before the first case if the key is missing
        except KeyError:
            raise SystemExit("GEMINI_API_KEY is not set. Add it to .env, or use --fake for an offline run.")
        client_for = lambda case: None
        print(f"Live run against Gemini: {len(cases)} cases (skipped offline-only: {', '.join(skipped) or 'none'})")

    results = evaluate(cases, client_for, log=print)
    summary = summarize(results)
    print(format_report(summary, results))
    if args.json:
        args.json.write_text(json.dumps({"summary": summary, "results": results}, indent=2))
        print(f"\nWrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
