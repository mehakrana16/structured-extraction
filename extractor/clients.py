"""LLM clients. Gemini is real; MockClient lets you test the whole pipeline without an API key."""
import json
import os
import re
from typing import List, Tuple, Type

from pydantic import BaseModel


class GeminiClient:
    def __init__(self, model: str = None, timeout_s: int = 30):
        from dotenv import load_dotenv
        from google import genai

        load_dotenv()
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        self.timeout_ms = timeout_s * 1000
        self.client = genai.Client(api_key=api_key)

    def generate(self, system: str, contents: List[Tuple[str, str]], schema: Type[BaseModel]) -> str:
        from google.genai import types

        msgs = [types.Content(role=r, parts=[types.Part(text=t)]) for r, t in contents]
        resp = self.client.models.generate_content(
            model=self.model,
            contents=msgs,
            config=types.GenerateContentConfig(
                system_instruction=system,
                response_mime_type="application/json",
                response_schema=schema,  # schema enforcement on the provider side
                temperature=0,
                http_options=types.HttpOptions(timeout=self.timeout_ms),
            ),
        )
        return resp.text


class MockRateLimit(Exception):
    code = 429


class MockClient:
    """Offline heuristic 'LLM'. Deliberately injects a 429, broken JSON and a bad enum
    so you can SEE the retry logic recover."""

    def __init__(self, inject_failures: bool = True):
        self.calls = 0
        self.inject = inject_failures

    def generate(self, system, contents, schema) -> str:
        self.calls += 1
        last_user = contents[-1][1]
        if self.inject:
            if self.calls == 3:
                raise MockRateLimit("429 Too Many Requests (simulated)")
            if self.calls == 6:
                return '```json\n{"ticket_summary": "oops'  # malformed / truncated
            if self.calls == 9:
                d = self._heuristic(last_user)
                d["category"] = "not_a_real_category"  # schema violation
                return json.dumps(d)
        if "Your previous output was invalid" in last_user:
            last_user = contents[-3][1]
        return json.dumps(self._heuristic(last_user))

    @staticmethod
    def _heuristic(text: str) -> dict:
        t = text.lower()
        email = re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text)
        order = re.search(r"\b(?:INV|ORD|ORDER|TKT|#)[-# ]?[A-Z0-9-]{3,}", text, re.I)
        num = r"(\d[\d,]*(?:\.\d+)?)"
        curw = r"(\$|\brs\.?|₹|€|\binr\b|\beur\b|\busd\b)"
        amt = re.search(curw + r"\s?" + num, text, re.I)
        val_g, cur_g = 2, 1
        if not amt:
            amt = re.search(num + r"\s?" + curw, text, re.I)
            val_g, cur_g = 1, 2
        cur = None
        if amt:
            sym = amt.group(cur_g).lower()
            cur = "USD" if sym in ("$", "usd") else "EUR" if sym in ("€", "eur") else "INR"
        cat = "other"
        for key, c in [("refund", "refund_return"), ("password", "account_access"), ("login", "account_access"),
                       ("delete my", "account_access"), ("invoice", "billing"), ("charged", "billing"),
                       ("subscription", "billing"), ("delivery", "shipping_delivery"), ("shipped", "shipping_delivery"),
                       ("courier", "shipping_delivery"), ("error", "technical_issue"), ("crash", "technical_issue"),
                       ("not working", "technical_issue"), ("stars", "product_feedback"), ("feature", "product_feedback")]:
            if key in t:
                cat = c
                break
        neg = any(w in t for w in ["angry", "worst", "terrible", "unacceptable", "!!!", "asap", "now", "down", "disappoint"])
        pos = any(w in t for w in ["love", "great", "thank", "awesome", "5 stars"])
        urgent = any(w in t for w in ["production", "down", "gdpr", "legal", "lawyer", "hacked"])
        return {
            "ticket_summary": (text.replace("<ticket>", "").replace("</ticket>", "").strip()[:140] or "No content") + ".",
            "category": cat,
            "priority": "urgent" if urgent else "high" if neg else "low" if pos else "medium",
            "sentiment": "negative" if neg else "positive" if pos else "neutral",
            "customer_name": None,
            "customer_email": email.group(0) if email else None,
            "order_id": order.group(0).strip() if order else None,
            "product": None,
            "amount_mentioned": float(amt.group(val_g).replace(",", "")) if amt else None,
            "currency": cur,
            "requires_human_escalation": urgent,
            "action_items": [],
            "confidence": 0.5,
        }
