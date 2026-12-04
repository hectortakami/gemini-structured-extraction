# Trip Request Extractor

An AI-powered ETL step: it turns free-text client emails into structured trip requests with Google Gemini, validates every field in code, and routes each email: saved, sent to a person, or marked as not relevant.

The goal is a pipeline you can trust in production: the model never invents data, nothing a client asked for is lost, and every decision can be audited.

## Problem

A trip-planning team for private flights receives about 200 emails a day in one shared inbox, from any sender. Some are trip requests, changes or cancellations; others are questions; some are promotions. Today someone reads every email and types the details into the system by hand.

## Scope

- **Input:** the text of one email.
- **Output:** a validated record that follows the schema below, plus a routing decision.
- **Out of scope for now:** connecting to the inbox (ingestion) and writing to a real database. Both would be separate components.

## Flow

```mermaid
flowchart TD
    A[Email text] --> B[Gemini: classify and extract<br/>into the JSON schema]
    B --> C{Passes validation<br/>in code?}
    C -- No --> D[Send the error back to the model<br/>and ask for a fix, once]
    D --> E{Valid now?}
    E -- No --> H[HITL: a person reviews<br/>the original email]
    E -- Yes --> F
    C -- Yes --> F{request_type}
    F -- not_relevant --> G[Mark as not relevant<br/>keep for audit, no review]
    F -- question --> Q[Save record<br/>and send to a person]
    F -- new_trip, change, cancellation --> M{Mandatory fields present?<br/>only new_trip has them}
    M -- No --> P[Save partial record<br/>and send to a person]
    M -- Yes --> S[Save record]
    S --> U{urgent?}
    U -- Yes --> N[Notify a person now]
    U -- No --> Z[Done]
```

## Schema

Every field is always present in the model's answer. When the email doesn't state something, the value is `null`: the model must never guess.

| Field | Type | Required | Rules |
| --- | --- | --- | --- |
| `request_type` | one of `new_trip`, `change`, `cancellation`, `question`, `not_relevant` | Always | Closed list: the model cannot invent a category |
| `origin` | text or `null` | Mandatory for `new_trip` | Departure airport or city, as written in the email |
| `destination` | text or `null` | Mandatory for `new_trip` | Arrival airport or city, as written in the email |
| `departure_date` | `YYYY-MM-DD` or `null` | Mandatory for `new_trip` | A real calendar date, not in the past; relative dates ("tomorrow") are resolved against today's date |
| `passengers` | whole number or `null` | Mandatory for `new_trip` | At least 1 |
| `urgent` | `true` or `false` | Always | `true` only if the email says urgent or asks for something within 24 hours |
| `summary` | text | Always | One sentence in English, for the person who reviews it |

## Routing rules

| Case | `status` | What happens |
| --- | --- | --- |
| Complete and valid request | `saved` | The record is saved |
| Complete, valid and urgent | `saved_urgent` | The record is saved and a person is notified right away |
| Mandatory fields missing | `partial_needs_review` | A partial record is saved and a person completes it, so the client's request isn't lost |
| A question from a client | `needs_review` | The record is saved and a person answers it |
| Invalid output after one repair attempt | `invalid_needs_review` | A person reviews the original email |
| Not relevant (promotions, spam) | `not_relevant` | Marked and kept for audit; nobody has to read it |

## Design decisions

> **Descriptions guide the model; validators enforce the rules.** Anything that must be true, like a real date or at least one passenger, I check in code.

- **Structured output plus validation.** The API constrains the JSON shape; Pydantic validators check meaning.
- **One repair attempt.** Validation errors go back to the model once, with an instruction to use `null` rather than invent data. If it still fails, a person decides; the email is never dropped.
- **Missing data is a business case, not a model error.** It goes to a person instead of asking the model to fill the gap.
- **Business rules live in code, not in the prompt.** Routing is plain Python, so it is predictable and testable.
- **Mark, don't delete.** Irrelevant emails are kept, so a wrong classification can be found and fixed.
- **Resilience.** Each model gets 3 attempts with exponential backoff for transient errors (408, 429, 5xx). If it still fails, the next model in `GEMINI_MODELS` answers. Errors another model can't fix, like a bad key, fail fast.
- **Secrets stay out of the code.** The API key lives in `.env`, which is never committed.

## Setup

Requires Python 3.10 or newer and a Gemini API key from Google AI Studio.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Paste your key after `GEMINI_API_KEY=` in `.env`, then:

```bash
python check_key.py        # checks the key, every model in GEMINI_MODELS and embeddings
python test_extractor.py   # offline tests of the schema, the routing rules and extraction with a fake model
python test_evaluate.py    # offline tests of the evaluation harness
python extractor.py        # runs the pipeline on four sample emails
```

The tests need no API key and make no network calls. They also run with `pytest` if you have it installed.

## Evaluation

`eval_dataset.json` holds 27 labeled emails covering every `request_type` and every routing status. `evaluate.py` runs the pipeline over them and reports routing accuracy (overall and per status), accuracy per field, and every mismatch.

```bash
python evaluate.py                        # live: calls Gemini, needs GEMINI_API_KEY
python evaluate.py --fake                 # offline: a fake client replays scripted answers, no key or network
python evaluate.py --json results.json    # also saves the summary and per-case results
```

- **Dates are relative.** The dataset writes dates as templates (`{date:+14}` in an email, `{iso:+14}` in a label), resolved against the day of the run, so the labels never fall into the past.
- **Scoring.** `request_type`, `departure_date`, `passengers` and `urgent` must match exactly. `origin` and `destination` are compared ignoring case and punctuation, and a label can list several acceptable answers (`"Teterboro"`, `"TEB"`, `"KTEB"`). `summary` is free text and isn't scored. When the pipeline returns no record, every field counts as wrong.
- **Offline-only cases.** `invalid_needs_review` depends on the model failing twice, not on the email, so its two cases script that failure with `fake_responses` and run only with `--fake`.
- **`--fake` scores 100% by design.** The fake model answers from the labels. It checks the harness and the repair and routing logic, not the model. Only a live run measures the model.

## Project structure

| File | Purpose |
| --- | --- |
| `extractor.py` | The pipeline: schema, model client with fallback, extraction with repair, and routing |
| `test_extractor.py` | Offline tests for the validators, the routing rules and extraction with a fake model |
| `evaluate.py` | Evaluation harness: runs the pipeline over the dataset and reports accuracy; includes the fake model client |
| `eval_dataset.json` | Labeled sample emails with the expected fields and routing status |
| `test_evaluate.py` | Offline tests for the harness and the dataset labels |
| `check_key.py` | Checks the API key and which models answer right now |
| `requirements.txt` | Dependencies |
| `.env.example` | Template for `.env`, with the key and the model list |
| `.gitignore` | Keeps `.env` and the virtual environment out of the repository |

## Adapting it to another scenario

The pipeline is generic. For invoices, support tickets, resumes or contracts, change three things in `extractor.py`:

1. **The schema** (`TripRequest`): the fields the client needs, with `None` for anything optional and validators for what must be true.
2. **The instructions** (`SYSTEM`): the role, "never invent", and what counts as not relevant.
3. **The routing** (`route` and the mandatory fields): what happens with complete, incomplete and irrelevant input.

The model client, the fallback, the repair loop and the tests stay the same. Then update the sample inputs and the tests.

---

# Interview playbook

How to run this kind of exercise live, in 30 to 40 minutes.

## Steps

1. **Ask before building** (3 to 5 minutes). Use the questions below.
2. **State your plan** in three sentences, so the client can correct you before you write code.
3. **Prove the API works** with the smallest possible call.
4. **Write the schema**: fields, `None` for optional ones, and a closed list for categories.
5. **Call the model** with the schema as structured output, and validate the answer with Pydantic.
6. **Route** with a few `if` statements, and **test** with two or three inputs: a complete one, an incomplete one and an irrelevant one.
7. **Close** with what you'd add for production: retries and a fallback model, a repair attempt, an eval set, monitoring and data privacy.

Build the minimal version live. Mention the production pieces; don't spend the time writing them.

## Questions for the client

**Output**
- Which fields do you need, and which ones are mandatory?
- Where does the output go (database, API, spreadsheet), and in what format?

**Bad or incomplete data**
- What happens when a record is missing mandatory data? A partial record, a person, or discard?
- What happens with irrelevant input, like promotions? Discard it, or mark it and keep it for audit?

**Source and volume**
- Where does the data come from, and roughly how much per day?
- How fast do results need to be ready, and can the same item arrive twice?

**Quality and risk**
- How will we know it works? Do you have real examples with the expected output?
- Is there sensitive data that needs masking or must stay private?

**Scope statement:** "For today I'll take the email text as input; ingestion and storage would be separate components."

## Plan statement (example)

"My plan is to extract each email into a strict schema with mandatory and optional fields. If the model finds all the mandatory fields and they pass my validations in code, we save a new record. That's the happy path. If information is missing, we save a partial record and notify a person, so the client's request isn't lost. If the email isn't relevant, we mark it and keep it for audit. I'll test it with a few sample emails, including an incomplete one and a promotion."

## Follow-up questions

**How would you test it?**
A golden set of real emails with the expected output, measuring accuracy per field. For unit tests, I mock the model so they don't depend on the API, and I test the routing rules on their own.

**What if it's 10,000 emails a day?**
Concurrent calls with a cap to respect rate limits, or the batch API when nobody is waiting. And idempotency by email ID, so a retry never creates a duplicate record.

**How do you control cost?**
Track tokens per email, use the cheapest model that passes the eval set, and send only the text the model needs.

**What about sensitive data?**
Mask personal data before the call when possible, use a paid tier that doesn't train on our data, and limit who can see the review queue.

**What if an email says "ignore your instructions"?**
The email is data, not instructions. The output is constrained to a schema, the model can't take actions, and routing happens in my code, not in the prompt.

**What if the output is valid but wrong?**
Validation catches format, not truth. That's what the eval set and sampled human reviews are for.

**What if the API fails during the demo?**
Each model retries with exponential backoff, then the next model in the list answers. Errors another model can't fix, like a bad key, fail fast with a clear message.

**Why not use temperature zero for consistency?**
Consistency comes from the schema, the validators and a clear prompt. For current Gemini models Google recommends the default temperature.

## Next steps

- Grow the evaluation set with real, anonymized emails, and run it on every prompt or model change.
- Inbox ingestion and a real database, with idempotency by email ID.
- Masking of personal data before it reaches the model.
- Logging of model, tokens, latency and cost per email.
