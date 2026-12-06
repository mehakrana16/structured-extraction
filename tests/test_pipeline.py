import json
import pytest
from extractor.pipeline import extract
from extractor.clients import MockClient, MockRateLimit
from extractor.schema import TicketExtraction

GOOD = MockClient._heuristic("Refund please for order ORD-123, $20")


class Scripted:
    def __init__(self, steps): self.steps, self.calls = list(steps), 0
    def generate(self, system, contents, schema):
        self.calls += 1
        s = self.steps.pop(0)
        if isinstance(s, Exception): raise s
        return s


def nosleep(_): pass


def test_success_first_try():
    r = extract("refund please", Scripted([json.dumps(GOOD)]), sleep=nosleep)
    assert r["ok"] and r["attempts"] == 1


def test_retries_rate_limit_then_succeeds():
    r = extract("x y z", Scripted([MockRateLimit("429"), json.dumps(GOOD)]), sleep=nosleep)
    assert r["ok"] and r["attempts"] == 2


def test_repairs_malformed_json():
    r = extract("x y z", Scripted(['{"broken', json.dumps(GOOD)]), sleep=nosleep)
    assert r["ok"] and r["attempts"] == 2


def test_rejects_bad_enum_then_gives_up_without_crashing():
    bad = dict(GOOD, category="nope")
    r = extract("x y z", Scripted([json.dumps(bad)] * 3), max_attempts=3, sleep=nosleep)
    assert not r["ok"] and "gave up" in r["error"]


def test_non_retryable_error_fails_fast():
    r = extract("x y z", Scripted([ValueError.__new__(ValueError)] if False else [RuntimeError("auth")]), sleep=nosleep)
    assert not r["ok"] and r["attempts"] == 1


def test_empty_input():
    assert extract("   ", MockClient())["ok"] is False


def test_invalid_email_rejected():
    with pytest.raises(Exception):
        TicketExtraction.model_validate(dict(GOOD, customer_email="not-an-email"))
