"""
Ollama provider tests. A scripted fake replaces the HTTP call, so these tests need no
running model. scripts/check_ollama.py exercises the real local server.
"""
import json

import pytest

from app.core.config import get_settings
from app.llm.providers import (
    CATEGORIES, LocalProvider, OllamaProvider, ResilientProvider, get_provider,
)
from app.llm.tools import TOOL_SCHEMAS


class ScriptedPost:
    """Returns queued responses and records every request body."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.bodies: list[dict] = []
        self.urls: list[str] = []

    def __call__(self, url, body, timeout):
        self.urls.append(url)
        self.bodies.append(body)
        if not self.responses:
            raise AssertionError("unexpected extra request")
        out = self.responses.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def message(content="", tool_calls=None, **counts):
    return {
        "message": {"role": "assistant", "content": content, **({"tool_calls": tool_calls} if tool_calls else {})},
        "prompt_eval_count": counts.get("prompt", 11),
        "eval_count": counts.get("out", 7),
    }


class FakeRunner:
    def __init__(self):
        self.ran: list[tuple[str, dict]] = []

    def schemas(self):
        return TOOL_SCHEMAS

    def run(self, name, args):
        self.ran.append((name, args))
        return {"ok": True, "tool": name}


def test_categorize_parses_json_and_drops_unknown_categories():
    reply = json.dumps({"items": [
        {"index": 0, "category": "Groceries", "confidence": 0.9},
        {"index": 1, "category": "Made up", "confidence": 0.8},
        {"index": 2, "category": "Dining", "confidence": 7},
        {"index": 9, "category": "Rent", "confidence": 0.5},
    ]})
    post = ScriptedPost(message(reply))
    out, usage = OllamaProvider("http://x", "m", post=post).categorize(["a", "b", "c"], CATEGORIES)

    assert out[0] == ("Groceries", 0.9)
    assert out[1] == (None, 0.0)          # category not in the list
    assert out[2] == ("Dining", 1.0)      # confidence clamped to 1
    assert len(out) == 3                  # out-of-range index ignored
    assert post.bodies[0]["format"] == "json"
    assert post.bodies[0]["stream"] is False
    assert post.urls[0] == "http://x/api/chat"
    assert usage.provider == "ollama" and usage.input_tokens == 11 and usage.output_tokens == 7


def test_categorize_handles_malformed_model_output():
    post = ScriptedPost(message("I think these are groceries."))
    out, _ = OllamaProvider("http://x", "m", post=post).categorize(["a"], CATEGORIES)
    assert out == [(None, 0.0)]


def test_narrate_keeps_only_bullet_lines():
    text = "Here you go:\n- Spending was 100.00.\n- Groceries led.\nThanks!"
    bullets, usage = OllamaProvider("http://x", "m", post=ScriptedPost(message(text))).narrate({"summary": {}})
    assert bullets == ["Spending was 100.00.", "Groceries led."]
    assert usage.provider == "ollama"


def test_chat_runs_tool_then_answers():
    tool_call = {"function": {"name": "get_summary", "arguments": {}}}
    post = ScriptedPost(message(tool_calls=[tool_call]), message("You spent 100.00 in total."))
    runner = FakeRunner()
    result = OllamaProvider("http://x", "m", post=post).chat("How much did I spend?", runner)

    assert result.answer == "You spent 100.00 in total."
    assert runner.ran == [("get_summary", {})]
    assert result.tool_calls[0]["name"] == "get_summary"
    # The tools were sent in Ollama's function format, and the tool result was fed back.
    first = post.bodies[0]
    assert first["tools"][0]["type"] == "function"
    assert first["tools"][0]["function"]["name"] == "get_summary"
    second_messages = post.bodies[1]["messages"]
    assert second_messages[-1]["role"] == "tool"
    assert json.loads(second_messages[-1]["content"]) == {"ok": True, "tool": "get_summary"}


def test_chat_accepts_arguments_sent_as_a_json_string():
    tool_call = {"function": {"name": "list_anomalies", "arguments": '{"limit": 3}'}}
    post = ScriptedPost(message(tool_calls=[tool_call]), message("Nothing unusual."))
    runner = FakeRunner()
    OllamaProvider("http://x", "m", post=post).chat("anything unusual?", runner)
    assert runner.ran == [("list_anomalies", {"limit": 3})]


def test_chat_stops_after_the_round_limit():
    tool_call = {"function": {"name": "get_summary", "arguments": {}}}
    post = ScriptedPost(*[message(tool_calls=[tool_call]) for _ in range(5)])
    result = OllamaProvider("http://x", "m", post=post).chat("loop forever", FakeRunner())
    assert len(post.bodies) == 5
    assert result.answer == "I could not complete that request."


def test_resilient_provider_falls_back_when_ollama_is_down():
    down = OllamaProvider("http://x", "m", post=ScriptedPost(RuntimeError("Ollama is not reachable")))
    wrapped = ResilientProvider(down)
    out, _ = wrapped.categorize(["Safeway essentials"], CATEGORIES)
    assert out[0][0] == "Groceries"          # served by the rules engine
    assert wrapped.name == "local"
    assert wrapped.fallback_count == 1
    assert "not reachable" in wrapped.last_error


def test_local_provider_is_unaffected():
    assert LocalProvider().name == "local"


def test_get_provider_selects_ollama(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "llm_provider", "ollama")
    monkeypatch.setattr(settings, "ollama_model", "llama3.1:8b")
    provider = get_provider()
    assert isinstance(provider, OllamaProvider)
    assert provider.model == "llama3.1:8b"
    assert provider.host == settings.ollama_host


def test_auto_mode_still_defaults_to_the_free_rules_engine(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "llm_provider", "auto")
    monkeypatch.setattr(settings, "anthropic_api_key", None)
    assert isinstance(get_provider(), LocalProvider)


@pytest.mark.parametrize("host", ["http://127.0.0.1:11434/", "http://127.0.0.1:11434"])
def test_trailing_slash_is_normalised(host):
    assert OllamaProvider(host, "m").host == "http://127.0.0.1:11434"
