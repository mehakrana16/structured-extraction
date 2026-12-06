# Task 1 - Structured Prompt Design & Schema Enforcement

Extracts structured JSON from messy customer-support text using Google Gemini (google-genai SDK),
a strict Pydantic schema, a versioned few-shot prompt, and retry/repair logic.

## Setup
    python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
    pip install -r requirements.txt
    cp .env.example .env                                  # then paste your GEMINI_API_KEY

## Run
    python run.py --delay 4          # real API, 15 inputs (delay avoids free-tier rate limits)
    python run.py --mock             # offline demo with injected 429 / broken JSON / bad enum
    pytest -q                        # unit tests for retry + validation

Output: outputs/results.json  (prompt_version, total, valid, per-input data + attempts)

## Checklist mapping
| Requirement | Where |
|---|---|
| API access via SDK + env vars | extractor/clients.py (GeminiClient), .env |
| Strict schema (Pydantic) | extractor/schema.py (enums, ranges, email/currency validators) |
| Versioned prompt + few-shot | extractor/prompts.py (ACTIVE_VERSION, 3 examples) |
| Retry + error handling | extractor/pipeline.py (backoff on 429/5xx/timeouts, self-repair on bad JSON) |
| 15 inputs, 100% valid | data/test_inputs.json + run.py final re-validation |
