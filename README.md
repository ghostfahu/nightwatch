# Night Watch — BYTE CITY AI Hackathon (RUET CSE Fest 2K27), Mission 01

Real-time fraud rule engine for Byte City Bank. One HTTP service:

- `GET /health` → `{"status":"ok"}`
- `POST /decide` → one event in, one decision out (Problem Statement §7–§8)

## Tech stack
- Python 3.12, FastAPI, Uvicorn (exactly **one** worker: all night state is in memory)
- httpx for calls to the LLM API
- An LLM (Anthropic Claude, OpenAI or Google Gemini — whichever key is set) to translate the desk's
  spoken English rules into exact JSON conditions

## How it works
| File | What it does |
|---|---|
| `app/main.py` | The two endpoints; JSON parsing |
| `app/validation.py` | 400 errors: MALFORMED_JSON, MISSING_FIELD, INVALID_FIELD, UNKNOWN_TYPE, UNKNOWN_SESSION, UNKNOWN_ACCOUNT |
| `app/session.py` | One `Session` per night: puts events back in `seq` order (waits `gap_timeout_ms` for a missing seq, then gives it up → later copy gets 409 STALE_SEQ), idempotency (same payload → same stored answer, different → 409 PAYLOAD_MISMATCH), per-night lock (no double spending in a rush), ledger, holds, analyst capacity, verdicts, freezes, the 7-step decision pipeline |
| `app/facts.py` | Every built-in fact and feature of the keyword table, and the strict condition evaluator (missing facts, strict types, NFC + lower-case `contains_any`) |
| `app/compiler.py` | Rule compiler. The LLM receives the official rule language + keyword table and returns JSON; the JSON is checked strictly, and the outcome (decision / reason / freeze / stop) is cross-checked against the desk's fixed outcome words. Results are cached by rule text. On failure → 422 COMPILATION_FAILED |
| `tests/replay.py` | Replays `Night_Watch_Night_0.json` against any URL and diffs every answer |
| `tests/test_local.py` | Offline tests with a fake LLM (Night 0, validation, ledger, holds, capacity, verdicts, freeze, idempotency, gaps, out-of-order, a 30-request rush, features) |

Interpretation choice: when several non-stop rules match, the final decision is the most severe one
(DECLINE > HOLD > APPROVE); `reason_codes` are the matched rules' reasons in evaluation order, without
duplicates and without NONE (`["NONE"]` if nothing is left).

## Run
```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...        # or OPENAI_API_KEY=... or GEMINI_API_KEY=...
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```
Optional env: `LLM_PROVIDER` (anthropic|openai|gemini), `LLM_MODEL`, `GEMINI_THINKING`, `COMPILE_BUDGET_S` (default 7.0).

Test:
```bash
python tests/test_local.py                       # offline, no key needed
python tests/replay.py https://<your-service>    # against the deployed service (uses the real LLM)
```

## Deploy
Docker (`Dockerfile`) or Procfile. Keep it always-on (no sleeping free tier) until results are announced.

## AI tools used
- **Claude (Anthropic)** — AI coding assistant used to write this code.
- LLM API at runtime (Claude / GPT / Gemini, see above) — translates rule texts into JSON conditions.

## Credits
FastAPI, Uvicorn, httpx (open source). Problem statement and rule language by the Department of CSE, RUET.
