"""Run before practicing or presenting: checks the API key, every model in GEMINI_MODELS and embeddings."""

import os

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()
key = os.getenv("GEMINI_API_KEY", "")
if not key:
    raise SystemExit("FAILED: no key. Paste it after GEMINI_API_KEY= in .env and save the file.")
print(f"Key loaded from .env ({len(key)} characters)")

client = genai.Client(
    api_key=key,
    enterprise=False,
    http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=3)),
)
models = [m.strip() for m in os.getenv("GEMINI_MODELS", "gemini-3.5-flash").split(",") if m.strip()]

working = []
for model in models:
    try:
        reply = client.models.generate_content(model=model, contents="Reply with one word: ready")
        print(f"OK      {model}: {(reply.text or '').strip()}")
        working.append(model)
    except errors.APIError as err:
        print(f"FAILED  {model}: HTTP {err.code} {err.status}: {err.message}")

try:
    result = client.models.embed_content(model="gemini-embedding-001", contents=["hello"])
    values = result.embeddings[0].values if result.embeddings else None
    print(f"OK      gemini-embedding-001: {len(values or [])} dimensions")
except errors.APIError as err:
    print(f"FAILED  gemini-embedding-001: HTTP {err.code} {err.status}: {err.message}")

if working:
    print(f"\nReady. Put the working models first in GEMINI_MODELS: {', '.join(working)}")
else:
    print("\nNo model answered. Check the key, the billing of its project, or try again in a few minutes.")
