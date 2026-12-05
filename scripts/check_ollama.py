"""
Smoke-test the Ollama provider against a running local model.

    ollama serve                 # in one terminal
    ollama pull qwen2.5:3b       # once
    python scripts/check_ollama.py [model]

It runs categorization, insight narration and one chat question on a small sample,
and prints what the model returned. It exits non-zero if the server is unreachable
or a call fails, so it can be used as a manual check.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import pandas as pd  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.llm.providers import CATEGORIES, OllamaProvider  # noqa: E402
from app.llm.tools import ToolKit  # noqa: E402


def main() -> int:
    model = sys.argv[1] if len(sys.argv) > 1 else get_settings().ollama_model
    provider = OllamaProvider(get_settings().ollama_host, model)
    print(f"Provider: ollama, model: {model}, host: {provider.host}")

    descriptions = ["Safeway weekly shop", "Netflix monthly", "Shell fuel", "Pharmacy copay"]
    try:
        cats, usage = provider.categorize(descriptions, CATEGORIES)
        print("\nCategorize:")
        for d, (cat, conf) in zip(descriptions, cats):
            print(f"  {d!r} -> {cat} ({conf:.2f})")
        print(f"  tokens in/out: {usage.input_tokens}/{usage.output_tokens}, {usage.latency_ms} ms")

        facts = {"summary": {"total_spending": 1200.0, "expense_count": 40, "avg_expense": 30.0}}
        bullets, _ = provider.narrate(facts)
        print("\nNarrate:")
        for b in bullets:
            print(f"  - {b}")

        df = pd.DataFrame({
            "date": pd.to_datetime(["2026-01-05", "2026-01-12", "2026-02-03"]),
            "amount": [120.0, 45.5, 60.0],
            "description": ["Safeway weekly shop", "Shell fuel", "Pharmacy copay"],
            "category": ["Groceries", "Transportation", "Healthcare"],
            "is_anomaly": [False, False, True],
        })
        results = {"summary": {"total_spending": 225.5, "expense_count": 3, "avg_expense": 75.2}}
        answer = provider.chat("How much did I spend on groceries?", ToolKit(df, results))
        print("\nChat:")
        print(f"  tools: {[c['name'] for c in answer.tool_calls]}")
        print(f"  answer: {answer.answer}")
    except RuntimeError as exc:
        print(f"\nFAILED: {exc}")
        return 1
    print("\nOK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
