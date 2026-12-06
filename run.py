"""Usage:
    python run.py            # real Gemini calls (needs GEMINI_API_KEY in .env)
    python run.py --mock     # offline test with injected failures (no key needed)
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

from extractor.pipeline import extract
from extractor.prompts import ACTIVE_VERSION
from extractor.schema import TicketExtraction


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="use offline mock client")
    ap.add_argument("--input", default="data/test_inputs.json")
    ap.add_argument("--output", default="outputs/results.json")
    ap.add_argument("--delay", type=float, default=0.0, help="seconds between calls (use 4 for free tier)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.mock:
        from extractor.clients import MockClient
        client = MockClient()
    else:
        from extractor.clients import GeminiClient
        client = GeminiClient()

    items = json.loads(Path(args.input).read_text(encoding="utf-8"))
    results, valid = [], 0
    for item in items:
        res = extract(item["text"], client)
        if res["ok"]:
            TicketExtraction.model_validate(res["data"])  # final independent re-validation
            valid += 1
        results.append({"id": item["id"], "input": item["text"], **res})
        print(f"[{item['id']:>2}] {'OK  ' if res['ok'] else 'FAIL'} attempts={res['attempts']}")
        if args.delay:
            time.sleep(args.delay)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(
        {"prompt_version": ACTIVE_VERSION, "total": len(items), "valid": valid, "results": results},
        ensure_ascii=False, indent=2), encoding="utf-8")

    pct = 100 * valid / len(items)
    print(f"\nValid schema-compliant outputs: {valid}/{len(items)} ({pct:.0f}%) -> {args.output}")
    return 0 if valid == len(items) else 1


if __name__ == "__main__":
    sys.exit(main())
