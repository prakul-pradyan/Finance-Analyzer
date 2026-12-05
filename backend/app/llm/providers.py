"""
LLM providers behind one interface.

- LocalProvider (default, free): keyword rules for categorization, a rule-based
  intent router for chat, and template text for insights. It runs offline with
  no API key, so the whole app works for anyone who clones the repo.
- ClaudeProvider: uses the Anthropic API with tool use (chat), structured JSON
  output (categorization) and grounded narration (insights). It is only selected
  when ANTHROPIC_API_KEY is set and LLM_PROVIDER allows it.

Both providers are exercised by the same tests and evals. The Claude provider
is tested against a fake client, since a live call needs a paid key.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from app.core.config import get_settings

PROMPT_VERSION = "2026-12-v1"
CATEGORIES = [
    "Groceries", "Rent", "Utilities", "Entertainment", "Dining", "Transportation",
    "Healthcare", "Shopping", "Subscriptions", "Salary",
]


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    model: str = ""
    provider: str = ""


@dataclass
class ChatResult:
    answer: str
    tool_calls: list[dict] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)


class ToolRunner(Protocol):
    def schemas(self) -> list[dict]: ...
    def run(self, name: str, args: dict) -> dict: ...


# ---------------------------------------------------------------------------
# Local (free, offline) provider
# ---------------------------------------------------------------------------

_KEYWORDS: dict[str, list[str]] = {
    "Groceries": ["safeway", "costco", "aldi", "kroger", "trader joe", "whole foods", "produce",
                  "supermarket", "grocer", "market"],
    "Dining": ["pizza", "mcdonald", "thai", "panda", "restaurant", "cafe", "coffee", "takeout",
               "starbucks", "doordash", "ubereats", "burger", "diner", "bistro"],
    "Transportation": ["uber", "lyft", "toll", "parking", "gas station", "fuel", "bus pass", "bus ",
                       "oil change", "car wash", "train", "metro", "taxi"],
    "Utilities": ["electric", "gas company", "water bill", "internet", "utility", "power bill", "sewer"],
    "Rent": ["rent", "lease", "housing", "mortgage"],
    "Entertainment": ["movie", "theater", "theatre", "concert", "tickets", "museum", "theme park",
                      "comedy", "cinema", "game"],
    "Healthcare": ["pharmacy", "doctor", "clinic", "urgent care", "hospital", "copay", "dental",
                   "prescription", "medical"],
    "Subscriptions": ["netflix", "spotify", "gym", "subscription", "membership", "premium", "hulu"],
    "Shopping": ["amazon", "apple store", "nike", "ikea", "target", "store", "online purchase", "shop"],
    "Salary": ["salary", "payroll", "paycheck"],
}


def _local_category(description: str) -> tuple[str | None, float]:
    d = f" {description.lower()} "
    for cat, words in _KEYWORDS.items():
        if any(w in d for w in words):
            return cat, 0.8
    return None, 0.0


class LocalProvider:
    name = "local"
    model = "rules-v1"

    def categorize(self, descriptions: list[str], categories: list[str]) -> tuple[list[tuple[str | None, float]], Usage]:
        t0 = time.perf_counter()
        out = []
        for d in descriptions:
            cat, conf = _local_category(d)
            out.append((cat if cat in categories else None, conf))
        return out, Usage(0, 0, int((time.perf_counter() - t0) * 1000), self.model, self.name)

    def narrate(self, facts: dict) -> tuple[list[str], Usage]:
        bullets: list[str] = []
        s = facts.get("summary", {})
        if s:
            bullets.append(
                f"You spent {s['total_spending']:,.2f} across {s['expense_count']} expense transactions "
                f"(average {s['avg_expense']:,.2f})."
            )
        cats = facts.get("top_categories", [])
        if cats:
            top = cats[0]
            share = 100 * top["amount"] / max(s.get("total_spending", 0) or 1, 1)
            bullets.append(f"{top['category']} is your largest category at {top['amount']:,.2f} ({share:.0f}% of spending).")
        f = facts.get("forecast")
        if f and f.get("available"):
            bullets.append(
                f"The best forecast model ({f['best_model']}) projects {f['total_predicted_30d']:,.2f} over the next "
                f"{f['horizon_days']} days; its 90% interval half-width is about {f['interval_halfwidth']:,.2f} per day."
            )
        a = facts.get("anomalies", {})
        if a.get("available"):
            bullets.append(f"{a['total_anomalies']} transactions ({a['anomaly_rate']}%) were flagged as unusual.")
        return bullets, Usage(0, 0, 0, self.model, self.name)

    def chat(self, question: str, tools: ToolRunner) -> ChatResult:
        q = question.lower()
        calls: list[tuple[str, dict]] = []

        if re.search(r"anomal|unusual|suspicious|flag|outlier", q):
            calls.append(("list_anomalies", {"limit": 5}))
        elif re.search(r"forecast|predict|projection|next (month|30|week)|future", q):
            calls.append(("get_forecast", {}))
        elif re.search(r"segment|cluster|profile|group", q):
            calls.append(("get_segments", {}))
        elif re.search(r"by month|monthly|per month|trend|over time", q):
            calls.append(("get_monthly_totals", {}))
        elif re.search(r"find|search|show.*transactions|list.*transactions", q):
            term = re.sub(r"^.*?(find|search|show|list)\s+(transactions?\s+)?(for|with|matching|containing)?\s*", "", q).strip(" ?.")
            calls.append(("search_transactions", {"query": term or question}))
        else:
            cat = None
            for c in CATEGORIES:
                if c.lower() in q:
                    cat = c
                    break
            if cat and re.search(r"how much|spent|spend|total", q):
                calls.append(("get_spend_by_category", {"category": cat}))
            elif re.search(r"categor|breakdown|where|most", q):
                calls.append(("get_spend_by_category", {}))
            else:
                calls.append(("get_summary", {}))

        results = []
        for name, args in calls:
            out = tools.run(name, args)
            results.append({"name": name, "input": args, "output": out})
        answer = _compose_answer(results)
        return ChatResult(
            answer=answer,
            tool_calls=results,
            usage=Usage(0, 0, 0, self.model, self.name),
        )


def _money(x: float) -> str:
    return f"{x:,.2f}"


def _compose_answer(results: list[dict]) -> str:
    parts = []
    for r in results:
        o = r["output"]
        if "error" in o:
            parts.append(o["error"])
            continue
        n = r["name"]
        if n == "get_summary":
            parts.append(
                f"Across {o['expense_count']} expenses you spent {_money(o['total_spending'])} "
                f"(average {_money(o['avg_expense'])}). Income recorded: {_money(o['total_income'])}."
                + (f" Your largest category is {o['top_category']}." if o.get("top_category") else "")
            )
        elif n == "get_spend_by_category":
            if "category" in r["input"]:
                parts.append(f"You spent {_money(o['amount'])} on {r['input']['category']} ({o['count']} transactions).")
            else:
                top = o["categories"][:5]
                parts.append("Top categories: " + ", ".join(f"{c['category']} {_money(c['amount'])}" for c in top) + ".")
        elif n == "get_monthly_totals":
            months = o["months"]
            if months:
                parts.append("Monthly spending: " + ", ".join(f"{m['month']} {_money(m['amount'])}" for m in months) + ".")
            else:
                parts.append("No monthly spending found.")
        elif n == "list_anomalies":
            if not o["anomalies"]:
                parts.append("No unusual transactions were flagged.")
            else:
                parts.append(
                    f"{o['total']} transactions were flagged as unusual. The most unusual: "
                    + "; ".join(f"{a['date']} {a['description']} {_money(a['amount'])}" for a in o["anomalies"][:3])
                    + "."
                )
        elif n == "get_forecast":
            if o.get("available"):
                parts.append(
                    f"Forecast for the next {o['horizon_days']} days: {_money(o['total_predicted_30d'])} total, "
                    f"using {o['best_model']} (90% interval half-width about {_money(o['interval_halfwidth'] or 0)} per day)."
                )
            else:
                parts.append(o.get("reason", "A forecast is not available for this upload."))
        elif n == "get_segments":
            if o["clusters"]:
                parts.append("Spending segments: " + "; ".join(
                    f"{c['label']} ({c['num_months']} months, avg {_money(c['avg_total_spending'])})" for c in o["clusters"]
                ) + ".")
            else:
                parts.append("Segmentation needs more months of data.")
        elif n == "search_transactions":
            if o["matches"]:
                parts.append(f"Found {o['total']} matching transactions. Latest: " + "; ".join(
                    f"{m['date']} {m['description']} {_money(m['amount'])}" for m in o["matches"][:3]) + ".")
            else:
                parts.append("No matching transactions.")
    if not parts:
        parts.append("I could not find an answer for that. Try asking about totals, categories, months, anomalies or forecasts.")
    return " ".join(parts)


def local_insight_bullets(facts: dict) -> list[str]:
    return LocalProvider().narrate(facts)[0]


# ---------------------------------------------------------------------------
# Claude provider (optional, paid API; only used when a key is configured)
# ---------------------------------------------------------------------------

class ClaudeProvider:
    name = "claude"

    def __init__(self, api_key: str, haiku: str, sonnet: str, client: Any | None = None):
        self.haiku = haiku
        self.sonnet = sonnet
        self.model = sonnet
        if client is None:
            import anthropic  # imported lazily so the local setup never needs it
            client = anthropic.Anthropic(api_key=api_key)
        self.client = client

    def categorize(self, descriptions: list[str], categories: list[str]) -> tuple[list[tuple[str | None, float]], Usage]:
        t0 = time.perf_counter()
        numbered = "\n".join(f"{i}. {d}" for i, d in enumerate(descriptions))
        prompt = (
            "Assign each transaction description to exactly one category from this list: "
            f"{', '.join(categories)}. If unsure, use null. Reply ONLY with JSON: "
            '{"items": [{"index": int, "category": string|null, "confidence": float between 0 and 1}]}\n\n'
            + numbered
        )
        resp = self.client.messages.create(
            model=self.haiku, max_tokens=2048,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        data = _parse_json(text)
        out: list[tuple[str | None, float]] = [(None, 0.0)] * len(descriptions)
        for item in data.get("items", []):
            i = item.get("index")
            if isinstance(i, int) and 0 <= i < len(descriptions):
                cat = item.get("category")
                valid = cat in categories
                out[i] = (cat, float(item.get("confidence") or 0.0)) if valid else (None, 0.0)
        usage = Usage(resp.usage.input_tokens, resp.usage.output_tokens,
                      int((time.perf_counter() - t0) * 1000), self.haiku, self.name)
        return out, usage

    def narrate(self, facts: dict) -> tuple[list[str], Usage]:
        t0 = time.perf_counter()
        prompt = (
            "You write short, plain-English financial insights for one user. Use ONLY the numbers in the "
            "JSON facts below. Do not compute new totals or invent figures. Return 3 to 5 bullet points, "
            "one per line, starting with '- '.\n\nFacts:\n" + json.dumps(facts, default=str)
        )
        resp = self.client.messages.create(
            model=self.sonnet, max_tokens=600, messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        bullets = [ln[2:].strip() for ln in text.splitlines() if ln.strip().startswith("- ")]
        usage = Usage(resp.usage.input_tokens, resp.usage.output_tokens,
                      int((time.perf_counter() - t0) * 1000), self.sonnet, self.name)
        return bullets or [text.strip()], usage

    def chat(self, question: str, tools: ToolRunner) -> ChatResult:
        t0 = time.perf_counter()
        system = (
            "You are a personal finance assistant. Answer the user's question using ONLY the tools provided. "
            "Never invent amounts; if a tool returns no data, say so. Keep answers short and specific."
        )
        messages: list[dict] = [{"role": "user", "content": question}]
        calls: list[dict] = []
        in_tok = out_tok = 0
        answer = ""
        for _ in range(5):  # tool-use round limit
            resp = self.client.messages.create(
                model=self.sonnet, max_tokens=800, system=system,
                tools=tools.schemas(), messages=messages,
            )
            in_tok += resp.usage.input_tokens
            out_tok += resp.usage.output_tokens
            messages.append({"role": "assistant", "content": resp.content})
            if resp.stop_reason != "tool_use":
                answer = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
                break
            results = []
            for block in resp.content:
                if getattr(block, "type", "") == "tool_use":
                    output = tools.run(block.name, dict(block.input or {}))
                    calls.append({"name": block.name, "input": dict(block.input or {}), "output": output})
                    results.append({
                        "type": "tool_result", "tool_use_id": block.id,
                        "content": json.dumps(output, default=str),
                    })
            messages.append({"role": "user", "content": results})
        usage = Usage(in_tok, out_tok, int((time.perf_counter() - t0) * 1000), self.sonnet, self.name)
        return ChatResult(answer=answer or "I could not complete that request.", tool_calls=calls, usage=usage)


# ---------------------------------------------------------------------------
# Ollama provider (free, local model; opt-in with LLM_PROVIDER=ollama)
# ---------------------------------------------------------------------------

def _http_post(url: str, body: dict, timeout: float) -> dict:
    """POST JSON with the standard library, so Ollama needs no extra dependency."""
    import urllib.error
    import urllib.request

    req = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Ollama returned HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:200]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Ollama is not reachable at {url}: {exc.reason}") from exc


class OllamaProvider:
    """
    The same three operations as the Claude provider, served by a local model
    through Ollama's HTTP API. Nothing leaves the machine and nothing is billed.

    Output quality depends on the model: small instruction-tuned models handle
    categorization and insights well; chat needs a model that supports tool
    calling (for example qwen2.5 or llama3.1). If a model lacks tool support,
    Ollama returns an error and ResilientProvider falls back to the rules engine.
    """

    name = "ollama"

    def __init__(self, host: str, model: str, post=None, timeout: float = 120.0):
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._post = post or _http_post

    def _chat(self, messages: list[dict], tools: list[dict] | None = None, json_mode: bool = False) -> dict:
        body: dict[str, Any] = {
            "model": self.model, "messages": list(messages), "stream": False,
            "options": {"temperature": 0},
        }
        if tools:
            body["tools"] = tools
        if json_mode:
            body["format"] = "json"
        return self._post(f"{self.host}/api/chat", body, self.timeout)

    def _usage(self, resp: dict, t0: float) -> Usage:
        return Usage(
            int(resp.get("prompt_eval_count") or 0), int(resp.get("eval_count") or 0),
            int((time.perf_counter() - t0) * 1000), self.model, self.name,
        )

    def categorize(self, descriptions: list[str], categories: list[str]) -> tuple[list[tuple[str | None, float]], Usage]:
        t0 = time.perf_counter()
        numbered = "\n".join(f"{i}. {d}" for i, d in enumerate(descriptions))
        prompt = (
            "Assign each transaction description to exactly one category from this list: "
            f"{', '.join(categories)}. If unsure, use null. Reply ONLY with JSON: "
            '{"items": [{"index": int, "category": string|null, "confidence": float between 0 and 1}]}\n\n'
            + numbered
        )
        resp = self._chat([{"role": "user", "content": prompt}], json_mode=True)
        data = _parse_json(resp.get("message", {}).get("content", ""))
        out: list[tuple[str | None, float]] = [(None, 0.0)] * len(descriptions)
        for item in data.get("items", []):
            i = item.get("index")
            if isinstance(i, int) and 0 <= i < len(descriptions):
                cat = item.get("category")
                if cat in categories:
                    try:
                        conf = min(max(float(item.get("confidence") or 0.0), 0.0), 1.0)
                    except (TypeError, ValueError):
                        conf = 0.0
                    out[i] = (cat, conf)
        return out, self._usage(resp, t0)

    def narrate(self, facts: dict) -> tuple[list[str], Usage]:
        t0 = time.perf_counter()
        prompt = (
            "You write short, plain-English financial insights for one user. Use ONLY the numbers in the "
            "JSON facts below. Do not compute new totals or invent figures. Return 3 to 5 bullet points, "
            "one per line, starting with '- '.\n\nFacts:\n" + json.dumps(facts, default=str)
        )
        resp = self._chat([{"role": "user", "content": prompt}])
        text = resp.get("message", {}).get("content", "")
        bullets = [ln[2:].strip() for ln in text.splitlines() if ln.strip().startswith("- ")]
        return bullets or [text.strip()], self._usage(resp, t0)

    def chat(self, question: str, tools: ToolRunner) -> ChatResult:
        t0 = time.perf_counter()
        ollama_tools = [
            {"type": "function", "function": {"name": s["name"], "description": s["description"],
                                              "parameters": s["input_schema"]}}
            for s in tools.schemas()
        ]
        messages: list[dict] = [
            {"role": "system", "content": (
                "You are a personal finance assistant. Answer the user's question using ONLY the tools provided. "
                "Never invent amounts; if a tool returns no data, say so. Keep answers short and specific."
            )},
            {"role": "user", "content": question},
        ]
        calls: list[dict] = []
        in_tok = out_tok = 0
        answer = ""
        for _ in range(5):  # tool-use round limit, same as the Claude provider
            resp = self._chat(messages, tools=ollama_tools)
            in_tok += int(resp.get("prompt_eval_count") or 0)
            out_tok += int(resp.get("eval_count") or 0)
            msg = resp.get("message", {})
            messages.append(msg)
            requested = msg.get("tool_calls") or []
            if not requested:
                answer = (msg.get("content") or "").strip()
                break
            for tc in requested:
                fn = tc.get("function", {})
                name = fn.get("name", "")
                args = fn.get("arguments") or {}
                if isinstance(args, str):  # some models send arguments as a JSON string
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                output = tools.run(name, dict(args))
                calls.append({"name": name, "input": dict(args), "output": output})
                messages.append({"role": "tool", "name": name, "content": json.dumps(output, default=str)})
        usage = Usage(in_tok, out_tok, int((time.perf_counter() - t0) * 1000), self.model, self.name)
        return ChatResult(answer=answer or "I could not complete that request.", tool_calls=calls, usage=usage)


class ResilientProvider:
    """
    Wraps a paid provider so an API outage degrades to the free local provider
    instead of failing the whole upload or chat. `name` reflects whichever
    provider actually served the most recent call.
    """

    def __init__(self, primary):
        self.primary = primary
        self.fallback = LocalProvider()
        self.name = primary.name
        self.fallback_count = 0
        self.last_error: str | None = None

    def _call(self, method: str, *args):
        if self.primary.name == "local":
            self.name = "local"
            return getattr(self.primary, method)(*args)
        try:
            out = getattr(self.primary, method)(*args)
            self.name = self.primary.name
            return out
        except Exception as exc:  # network, auth, rate limit, malformed output
            self.fallback_count += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            self.name = "local"
            return getattr(self.fallback, method)(*args)

    def categorize(self, descriptions, categories):
        return self._call("categorize", descriptions, categories)

    def narrate(self, facts):
        return self._call("narrate", facts)

    def chat(self, question, tools):
        return self._call("chat", question, tools)


def _parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------

def get_provider(client: Any | None = None):
    s = get_settings()
    choice = s.llm_provider.lower()
    if choice == "ollama":
        return OllamaProvider(s.ollama_host, s.ollama_model)
    if choice == "local" or (choice == "auto" and not s.anthropic_api_key):
        return LocalProvider()
    if choice in ("claude", "auto"):
        if not s.anthropic_api_key and client is None:
            raise RuntimeError("LLM_PROVIDER=claude requires ANTHROPIC_API_KEY.")
        return ClaudeProvider(s.anthropic_api_key or "", s.claude_haiku_model, s.claude_sonnet_model, client)
    raise RuntimeError(f"Unknown LLM_PROVIDER: {choice}")
