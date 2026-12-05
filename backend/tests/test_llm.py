"""LLM layer tests: PII redaction, hybrid routing and caching, providers, tools and grounding.

The Claude provider is exercised with a fake client that replays scripted responses, so these
tests need no API key and cost nothing.
"""
from types import SimpleNamespace

import pandas as pd
import pytest

from app.core.pii import redact
from app.llm.categorize import cache_key, route_categories
from app.llm.insights import check_grounding
from app.llm.providers import CATEGORIES, ClaudeProvider, LocalProvider, ResilientProvider
from app.llm.tools import ToolKit


# ---- PII -----------------------------------------------------------------------

@pytest.mark.parametrize("text,label", [
    ("pay to jane.doe@example.com", "[EMAIL]"),
    ("card 4111 1111 1111 1111 declined", "[CARD]"),
    ("call 555-867-5309 about refund", "[PHONE]"),
    ("ssn 123-45-6789", "[SSN]"),
    ("transfer to acct #12345678", "[ACCOUNT]"),
    ("GB29 NWBK 6016 1331 9268 19 payment", "[IBAN]"),
])
def test_redaction_removes_common_identifiers(text, label):
    assert label in redact(text)


def test_redaction_leaves_ordinary_merchants_alone():
    assert redact("Trader Joe's groceries") == "Trader Joe's groceries"
    assert redact(None) == ""


# ---- Local provider ------------------------------------------------------------

def test_local_provider_categorizes_common_merchants():
    cats, usage = LocalProvider().categorize(["Safeway essentials", "Netflix monthly", "mystery vendor"], CATEGORIES)
    assert cats[0] == ("Groceries", 0.8)
    assert cats[1] == ("Subscriptions", 0.8)
    assert cats[2] == (None, 0.0)
    assert usage.input_tokens == 0 and usage.provider == "local"


def test_local_chat_routes_questions_to_the_right_tools(sample_df):
    tk = ToolKit(_txn_frame(sample_df), {})
    lp = LocalProvider()
    assert lp.chat("What are my anomalies?", tk).tool_calls[0]["name"] == "list_anomalies"
    assert lp.chat("Forecast my spending", tk).tool_calls[0]["name"] == "get_forecast"
    assert lp.chat("spending by month please", tk).tool_calls[0]["name"] == "get_monthly_totals"
    res = lp.chat("How much did I spend on Groceries?", tk)
    assert res.tool_calls[0]["name"] == "get_spend_by_category"
    assert "Groceries" in res.answer


def test_forecast_answer_when_unavailable():
    tk = ToolKit(pd.DataFrame(columns=["date", "amount", "description", "category", "is_anomaly"]),
                 {"prediction": {"available": False, "reason": "Need more history."}})
    res = LocalProvider().chat("forecast?", tk)
    assert "Need more history." in res.answer


def _txn_frame(sample_df: pd.DataFrame) -> pd.DataFrame:
    df = sample_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["description"] = df["description"].fillna("")
    df["category"] = df["category"]
    df["is_anomaly"] = False
    return df[["date", "amount", "description", "category", "is_anomaly"]]


# ---- Hybrid routing + cache -------------------------------------------------------

class CountingProvider:
    name = "local"

    def __init__(self, answers=None):
        self.calls = 0
        self.texts_seen: list[str] = []
        self.answers = answers or {}

    def categorize(self, descriptions, categories):
        self.calls += 1
        self.texts_seen.extend(descriptions)
        from app.llm.providers import Usage
        return [(self.answers.get(d), 0.9 if self.answers.get(d) else 0.0) for d in descriptions], Usage(model="fake", provider="local")


def test_routing_sends_only_unresolved_rows_and_caches_duplicates():
    df = pd.DataFrame({
        "date": pd.to_datetime(["2025-01-01"] * 4),
        "amount": [10.0, 10.0, 10.0, 10.0],
        "description": ["Corner Bistro", "corner bistro", "Mystery Co", "Shop X"],
        "category": [None, None, None, "Travel"],
    })
    prov = CountingProvider({"Corner Bistro": "Dining", "Mystery Co": None})
    out, sources = route_categories(df, None, prov, db=None, threshold=0.6)

    assert prov.calls == 1                      # one batch for the two distinct unresolved descriptions
    assert "Shop X" not in prov.texts_seen      # labeled rows never reach the provider
    assert list(out["predicted_category"]) == ["Dining", "Dining", "Uncategorized", "Travel"]
    assert list(out["category_source"]) == ["local", "local", "unresolved", "csv"]


def test_cache_key_is_normalized_and_redacted():
    assert cache_key("Netflix  ") == cache_key("netflix")
    assert cache_key("pay jane@example.com") == cache_key("pay bob@example.com")  # same after redaction


def test_pii_never_reaches_the_provider():
    seen = []

    class Spy(CountingProvider):
        def categorize(self, descriptions, categories):
            seen.extend(descriptions)
            return super().categorize(descriptions, categories)

    df = pd.DataFrame({"date": pd.to_datetime(["2025-01-01"]), "amount": [5.0],
                       "description": ["refund to jane@example.com"], "category": [None]})
    route_categories(df, None, Spy(), db=None)
    assert seen and all("@" not in s for s in seen)


# ---- Claude provider with a fake client ----------------------------------------------

def _resp(text=None, tool_use=None, stop="end_turn", in_tok=12, out_tok=7):
    content = []
    if text is not None:
        content.append(SimpleNamespace(type="text", text=text))
    if tool_use is not None:
        content.append(SimpleNamespace(type="tool_use", id="tu1", name=tool_use[0], input=tool_use[1]))
    return SimpleNamespace(content=content, stop_reason=stop,
                           usage=SimpleNamespace(input_tokens=in_tok, output_tokens=out_tok))


class FakeMessages:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests: list[dict] = []

    def create(self, **kwargs):
        # Snapshot the messages: the provider keeps appending to the same list after each call.
        self.requests.append({**kwargs, "messages": list(kwargs.get("messages", []))})
        if not self.responses:
            raise RuntimeError("no scripted response left")
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


class FakeClient:
    def __init__(self, responses):
        self.messages = FakeMessages(responses)


def test_claude_categorize_parses_json_and_rejects_unknown_categories():
    client = FakeClient([_resp(text='{"items": [{"index": 0, "category": "Dining", "confidence": 0.93},'
                                     ' {"index": 1, "category": "Bogus", "confidence": 0.5}]}')])
    p = ClaudeProvider("k", "claude-haiku-5-5", "claude-sonnet-5-5", client=client)
    out, usage = p.categorize(["burger place", "???"], CATEGORIES)
    assert out == [("Dining", 0.93), (None, 0.0)]
    assert usage.input_tokens == 12
    assert client.messages.requests[0]["model"] == "claude-haiku-5-5"


def test_claude_chat_runs_tool_loop_then_answers():
    client = FakeClient([
        _resp(tool_use=("get_summary", {}), stop="tool_use"),
        _resp(text="You spent 100.00 across 3 expenses.", stop="end_turn"),
    ])
    p = ClaudeProvider("k", "h", "s", client=client)
    tk = ToolKit(_txn_frame(pd.DataFrame({
        "Date": ["2025-01-01", "2025-01-02", "2025-01-03"], "Amount": [40, 30, 30],
        "Description": ["a", "b", "c"], "Category": ["Dining", "Dining", "Groceries"],
    }).rename(columns=str.lower)), {})
    res = p.chat("total?", tk)
    assert res.answer.startswith("You spent")
    assert res.tool_calls[0]["name"] == "get_summary"
    assert res.tool_calls[0]["output"]["expense_count"] == 3
    # The second request must carry the tool result back to the model.
    second = client.messages.requests[1]["messages"][-1]
    assert second["role"] == "user" and second["content"][0]["type"] == "tool_result"


def test_resilient_provider_falls_back_when_the_paid_call_fails():
    client = FakeClient([RuntimeError("simulated outage")])
    rp = ResilientProvider(ClaudeProvider("k", "h", "s", client=client))
    out, _ = rp.categorize(["Safeway"], CATEGORIES)
    assert out[0][0] == "Groceries"          # served by the local rules
    assert rp.name == "local" and rp.fallback_count == 1
    assert "simulated outage" in rp.last_error


# ---- Grounding -------------------------------------------------------------------------

def test_grounding_check_flags_invented_numbers():
    facts = {"summary": {"total_spending": 1234.5}, "forecast": {"total_predicted_30d": 999.99}}
    assert check_grounding(["You spent 1,234.50 in total."], facts) == []
    assert check_grounding(["You will spend 77,777.77 next month."], facts) == ["77,777.77"]
