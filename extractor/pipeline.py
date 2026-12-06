"""Extraction with retry, backoff and self-repair on malformed output."""
import json
import logging
import random
import time
from typing import Any, Dict

from pydantic import ValidationError

from .prompts import ACTIVE_VERSION, build_contents, get_system
from .schema import TicketExtraction

log = logging.getLogger("extractor")
RETRYABLE_CODES = {408, 429, 500, 502, 503, 504}


def is_retryable(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in RETRYABLE_CODES:
        return True
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    return type(exc).__name__ in {"ReadTimeout", "ConnectTimeout", "TimeoutException", "ServerError", "RemoteProtocolError"}


def _strip_fences(raw: str) -> str:
    raw = (raw or "").strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1]
        raw = raw.rsplit("```", 1)[0]
    return raw.strip()


def extract(text: str, client, max_attempts: int = 5, base_delay: float = 1.0, max_delay: float = 30.0,
            sleep=time.sleep) -> Dict[str, Any]:
    """Never raises. Returns {ok, data, attempts, prompt_version, error}."""
    if not isinstance(text, str) or not text.strip():
        return {"ok": False, "data": None, "attempts": 0, "prompt_version": ACTIVE_VERSION, "error": "empty input"}

    system = get_system()
    base = build_contents(text)
    contents = list(base)
    last_error = "unknown"

    for attempt in range(1, max_attempts + 1):
        raw = None
        try:
            raw = client.generate(system, contents, TicketExtraction)
            if not raw or not raw.strip():
                raise ValueError("empty model response")
            parsed = TicketExtraction.model_validate_json(_strip_fences(raw))
            return {"ok": True, "data": json.loads(parsed.model_dump_json()), "attempts": attempt,
                    "prompt_version": ACTIVE_VERSION, "error": None}
        except (ValidationError, ValueError) as e:  # malformed JSON or schema violation
            last_error = f"malformed/invalid output: {str(e)[:300]}"
            log.warning("attempt %d/%d invalid output: %s", attempt, max_attempts, last_error)
            # self-repair: show the model its own bad output + the validation error
            contents = list(base) + [
                ("model", (raw or "")[:2000] or "{}"),
                ("user", f"Your previous output was invalid: {str(e)[:300]}. Return corrected JSON only."),
            ]
            sleep(0.2)
        except Exception as e:  # API / network errors
            last_error = f"{type(e).__name__}: {str(e)[:300]}"
            if not is_retryable(e):
                log.error("non-retryable error: %s", last_error)
                return {"ok": False, "data": None, "attempts": attempt, "prompt_version": ACTIVE_VERSION, "error": last_error}
            delay = min(max_delay, base_delay * 2 ** (attempt - 1)) + random.uniform(0, 0.5)
            log.warning("attempt %d/%d retryable error (%s); sleeping %.1fs", attempt, max_attempts, last_error, delay)
            sleep(delay)

    return {"ok": False, "data": None, "attempts": max_attempts, "prompt_version": ACTIVE_VERSION,
            "error": f"gave up after {max_attempts} attempts: {last_error}"}
