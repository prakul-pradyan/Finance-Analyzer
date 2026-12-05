# Model card: LLM layer (categorization fallback, chat assistant, insight writer)

## Summary
Three LLM-backed features behind one provider interface:
1. **Categorization fallback** for low-confidence transactions (batched, 20 per call).
2. **Chat assistant** that answers questions by calling typed tools over one upload.
3. **Insight writer** that turns computed facts into 3–5 bullet points.

Three providers implement the interface:
- **Local** (default, free): keyword rules for categories, a regex router for chat, and templates for text.
  Needs no key, so the app runs fully offline.
- **Ollama** (free, opt-in with `LLM_PROVIDER=ollama`): an open-weight model on the user's machine through Ollama's
  HTTP API (default `qwen2.5:3b`). Same three operations, JSON output for categorization, and tool calling for
  chat. Covered by unit tests against a scripted fake; `scripts/check_ollama.py` runs it live. **Not run live in
  this project** (Ollama was not installed), and output quality has not been measured, so treat its answers as
  unverified until the check and the evaluation harness have been run against a real model.
- **Claude** (optional): Haiku 5.5 for categorization, Sonnet 5.5 for chat and insights. Active only when
  `ANTHROPIC_API_KEY` is set. **Not exercised live in this project** (no paid key was used). Its code path
  is covered by unit tests against a scripted fake client.

## Design rules
- The model never writes SQL. Chat calls one of seven fixed tools, and each tool is scoped to one upload.
- Figures come from code. The insight prompt forbids new numbers, and the response is checked: any number
  that cannot be traced to the facts is reported to the user as `ungrounded_numbers`.
- If the Claude call fails for any reason (network, auth, rate limit, malformed output), the request
  falls back to the local provider. The fallback count and last error are stored with the analysis metadata (`meta` result).
- PII is redacted before any description leaves the process.

## Cost and logging
Every LLM call is written to `llm_calls` with provider, model, prompt version, token counts, and latency.
Users see their own totals at `/api/me/usage`. The local provider costs nothing. Claude costs are recorded as
token counts; the dollar amount is left at 0 because pricing is set by the operator, not hard-coded.

## Evaluation
- Chat: 6 fixed questions, 100% tool selection and answer correctness against independently computed
  ground truth (local router). This measures the router, not open-ended language.
- Categorization: see the categorizer card. The local rules' contribution is measured there.
- Claude: **not evaluated**. Running the eval needs a paid key, which this project does not use.

## Limitations and risks
- Prompt injection: a malicious merchant description could try to steer the categorizer. The output is
  restricted to a fixed category list, so the damage is limited to a wrong category label.
- Redaction is pattern-based. It is not a guarantee against every kind of personal data.
- The local chat router only understands the phrasings it was written for.
