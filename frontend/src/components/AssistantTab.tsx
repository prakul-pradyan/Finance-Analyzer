import { providerName } from "../format";
import { useRef, useState, type FormEvent } from "react";
import { api } from "../api";
import { errorMessage } from "../auth";
import { Button } from "./Button";
import type { ChatResponse } from "../types";

const SUGGESTIONS = [
  "What is my total spending?",
  "How much did I spend on Dining?",
  "Show my spending by month",
  "Which transactions look unusual?",
  "Forecast my spending for the next month",
];

interface Turn {
  role: "user" | "assistant";
  text: string;
  tools?: ChatResponse["tool_calls"];
  provider?: string;
  error?: boolean;
}

export function AssistantTab({ uploadId }: { uploadId: number }) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const endRef = useRef<HTMLDivElement>(null);

  async function ask(question: string) {
    const q = question.trim();
    if (!q || busy) return;
    setInput("");
    setTurns((t) => [...t, { role: "user", text: q }]);
    setBusy(true);
    try {
      const res = await api.post<ChatResponse>(`/uploads/${uploadId}/chat`, { message: q });
      setTurns((t) => [...t, { role: "assistant", text: res.answer, tools: res.tool_calls, provider: res.provider }]);
    } catch (err) {
      setTurns((t) => [...t, { role: "assistant", text: errorMessage(err), error: true }]);
    } finally {
      setBusy(false);
      setTimeout(() => endRef.current?.scrollIntoView({ behavior: "smooth" }), 50);
    }
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault();
    ask(input);
  }

  return (
    <section className="card chat">
      <h2>Ask about your money</h2>
      <p className="muted small">
        The assistant answers only with figures from typed tools over this upload. It never writes database queries.
        Each answer shows the tools it used.
      </p>

      <div className="chat-log" aria-live="polite">
        {turns.length === 0 && (
          <div className="suggestions">
            {SUGGESTIONS.map((s) => (
              <Button key={s} variant="chip" onClick={() => ask(s)}>{s}</Button>
            ))}
          </div>
        )}
        {turns.map((t, i) => (
          <div key={i} className={`msg msg-${t.role} ${t.error ? "msg-error" : ""}`}>
            <div className="msg-text">{t.text}</div>
            {t.tools && t.tools.length > 0 && (
              <div className="tool-trace">
                {t.tools.map((tc, j) => (
                  <code key={j} title={JSON.stringify(tc.output)}>
                    {tc.name}
                    {Object.keys(tc.input).length > 0 && `(${JSON.stringify(tc.input)})`}
                  </code>
                ))}
                <span className="hint">answered by {providerName(t.provider)}</span>
              </div>
            )}
          </div>
        ))}
        {busy && <div className="msg msg-assistant muted">Thinking…</div>}
        <div ref={endRef} />
      </div>

      <form onSubmit={onSubmit} className="chat-input">
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="e.g. How much did I spend on groceries?"
          maxLength={500}
          aria-label="Question"
        />
        <Button type="submit" variant="primary" loading={busy} disabled={!input.trim()}>Ask</Button>
      </form>
    </section>
  );
}
