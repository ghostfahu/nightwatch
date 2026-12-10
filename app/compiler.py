"""Turns the desk's spoken English rules into exact compiled rules (Rule Language §1).

An LLM links the phrases of each rule to keywords. Its JSON output is then checked
strictly, and the outcome part (decision, reason, freeze, stop) is cross-checked against
the fixed outcome words the desk always uses (Rule Language §1.7).
"""
import asyncio
import json
import os
import re
import time
from pathlib import Path

import httpx

from .validation import DECISIONS, REASONS

RULE_LANGUAGE = (Path(__file__).parent / "rule_language.txt").read_text(encoding="utf-8")

OPS = {"eq", "neq", "gt", "gte", "lt", "lte", "in", "not_in", "contains_any", "is_missing"}

SYSTEM_PROMPT = """You are the compiler of the Night Watch bank rule language.
You receive ONE rule spoken in English by the bank's risk desk. Translate it into the exact rule.

Answer with ONLY one JSON object, no markdown, no commentary:
{"when": <condition>, "decision": "APPROVE"|"HOLD"|"DECLINE",
 "reason": "ACCOUNT_TAKEOVER"|"MULE_ACTIVITY"|"SOCIAL_ENGINEERING_SCAM"|"CARD_TESTING"|"DORMANT_REACTIVATION"|"NONE",
 "freeze": true|false, "stop": true|false}

<condition> is one of:
  {"fact": <keyword>, "op": <operator>, "value": <value>}
  {"all": [<condition>, ...]}   {"any": [<condition>, ...]}   {"not": <condition>}

Hard requirements:
- Use exactly the keywords of the keyword table below (event.<path>, built-in facts, f.<feature>).
  Pick the ONE keyword whose meaning, event types, key (same account / customer / card / device / payee),
  window in minutes, filter and "current event counts or not" match the words.
- If the text names something the table does NOT define (e.g. a risk score, a feature with a window the
  table does not list such as failed logins in 40 minutes), use the fact "undefined.<short_snake_name>".
  Never substitute a different window or a similar keyword.
- Numbers: whole numbers exactly as written. "X or more"/"at least X" = gte, "X or less"/"no more than X" = lte,
  "more than X" = gt, "less than X" = lt. "N minutes ago or less" about a "minutes since" fact = lte N.
- Types are strict. "the number 1" -> 1 (integer). "the string \\"7000\\"" -> "7000". true/false are booleans, null is null.
- Quoted values are copied exactly (case, spaces, Bangla) without the quotes.
- Published enum values said in plain words map to the exact enum string, e.g. "sent by RTGS" -> event.rail eq "RTGS",
  "elderly customers" -> event.customer.segment eq "ELDERLY", "aged 60 or more" -> event.customer.age_band eq "60+",
  "online" -> event.entry_mode eq "ONLINE". Event types are the upper-case keywords (TRANSFER, MFS_CASHOUT, ...).
- "is one of" -> in, "is none of" -> not_in (arrays, every element in order, also for one element),
  "is not equal to"/"is something other than" -> neq, "it is not the case that ..." -> not over the whole group,
  "is missing or null" -> is_missing (value null), "contains any of these, ignoring case: ..." -> contains_any.
  "one of an empty list of values" -> in []. "all of an empty list of conditions" -> {"all": []}, "any one of an empty list" -> {"any": []}.
- Grouping: "both A and B" -> all, "either A or B" -> any, "all of these" -> all, "any one of these" -> any,
  "three things: ..." -> all of the three. Keep nesting exactly as spoken.
- A transfer "to a payee they have never paid before" is just counterparty.is_new eq true (it is missing on other events).
  Do not add extra conditions that are not said. Do not add event.type checks unless the text explicitly
  conditions on the kind of event as its own separate condition.
- Outcome words: approve/hold/decline it; reason "as an account takeover", "as mule activity", "as a social
  engineering scam", "as card testing", "as a dormant reactivation", "with no fraud reason" (NONE);
  "freeze the account" -> freeze true (only on DECLINE; otherwise false);
  "don't check any further rules" -> stop true; "keep checking the rest" -> stop false.

Worked example. Text: "If the customer's SIM was swapped 60 minutes ago or less, and it's a transfer to a payee they have never paid before, and on top of both of those either the amount is 50000 Taka or more or the account has already sent 1 or more outgoing payments (transfers, MFS cash-outs, card payments or bill payments) in the 10 minutes before this one, then decline it as an account takeover, freeze the account, and don't check any further rules."
Answer: {"when":{"all":[{"fact":"f.mins_since_sim_swap","op":"lte","value":60},{"fact":"counterparty.is_new","op":"eq","value":true},{"any":[{"fact":"event.amount","op":"gte","value":50000},{"fact":"f.out_count_10m","op":"gte","value":1}]}]},"decision":"DECLINE","reason":"ACCOUNT_TAKEOVER","freeze":true,"stop":true}

=== THE OFFICIAL RULE LANGUAGE AND KEYWORD TABLE ===
""" + RULE_LANGUAGE


class CompileError(Exception):
    pass


_cache = {}          # rule text -> compiled body (without id)
_inflight = {}       # rule text -> asyncio.Task


# ---------------------------------------------------------------- providers
def _provider():
    p = os.getenv("LLM_PROVIDER", "").lower()
    if p:
        return p
    for name, var in (("anthropic", "ANTHROPIC_API_KEY"), ("openai", "OPENAI_API_KEY"),
                      ("gemini", "GEMINI_API_KEYS"), ("gemini", "GEMINI_API_KEY")):
        if os.getenv(var):
            return name
    raise CompileError("no LLM API key configured")


_client = None
_attempt = 0


_models_cache = None
_bad_models = set()


def _gemini_keys():
    return [k.strip() for k in (os.getenv("GEMINI_API_KEYS", "") + "," + os.getenv("GEMINI_API_KEY", "")).split(",") if k.strip()]


async def _gemini_models(keys):
    env = os.getenv("GEMINI_MODELS") or os.getenv("LLM_MODEL")
    if env:
        return [m.strip() for m in env.split(",") if m.strip()]
    return ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-2.5-flash-lite"]


def _http():
    global _client
    if _client is None:
        _client = httpx.AsyncClient(timeout=httpx.Timeout(7.0, connect=3.0))
    return _client


async def _ask_llm(text, timeout):
    p = _provider()
    user = "Rule text:\n" + text
    if p == "anthropic":
        r = await _http().post(
            "https://api.anthropic.com/v1/messages", timeout=timeout,
            headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01",
                     "content-type": "application/json"},
            json={"model": os.getenv("LLM_MODEL", "claude-haiku-4-5"), "max_tokens": 2000,
                  "temperature": 0, "system": SYSTEM_PROMPT,
                  "messages": [{"role": "user", "content": user}]})
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json()["content"])
    if p == "openai":
        r = await _http().post(
            "https://api.openai.com/v1/chat/completions", timeout=timeout,
            headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]},
            json={"model": os.getenv("LLM_MODEL", "gpt-4.1-mini"), "temperature": 0,
                  "response_format": {"type": "json_object"},
                  "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                               {"role": "user", "content": user}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    if p == "gemini":
        global _attempt
        keys = _gemini_keys()
        if not keys:
            raise CompileError("no LLM API key configured")
        models = [m for m in await _gemini_models(keys) if m not in _bad_models] or list(await _gemini_models(keys))
        pairs = [(m, k) for m in models for k in keys]
        model, key = pairs[_attempt % len(pairs)]
        _attempt += 1
        cfg = {"temperature": 0, "responseMimeType": "application/json"}
        if "2.5" in model:
            cfg["thinkingConfig"] = {"thinkingBudget": int(os.getenv("GEMINI_THINKING", "0"))}
        r = await _http().post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            timeout=timeout, headers={"x-goog-api-key": key},
            json={"systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                  "contents": [{"role": "user", "parts": [{"text": user}]}],
                  "generationConfig": cfg})
        if r.status_code >= 400:
            print("GEMINI ERROR", model, r.status_code, r.text[:300].replace("\n", " "), flush=True)
        if r.status_code == 404:
            _bad_models.add(model)
            print("model unavailable, skipping:", model, flush=True)
        r.raise_for_status()
        parts = r.json()["candidates"][0]["content"]["parts"]
        return "".join(x.get("text", "") for x in parts)
    raise CompileError("unknown provider " + p)


# ---------------------------------------------------------------- checking
def _check_cond(c, depth=0):
    if depth > 12 or not isinstance(c, dict):
        raise CompileError("bad condition")
    if "all" in c or "any" in c:
        k = "all" if "all" in c else "any"
        if len(c) != 1 or not isinstance(c[k], list):
            raise CompileError("bad group")
        for x in c[k]:
            _check_cond(x, depth + 1)
    elif "not" in c:
        if len(c) != 1:
            raise CompileError("bad not")
        _check_cond(c["not"], depth + 1)
    else:
        if not isinstance(c.get("fact"), str) or c.get("op") not in OPS:
            raise CompileError("bad leaf")
        op, v = c["op"], c.get("value")
        if op in ("gt", "gte", "lt", "lte") and (not isinstance(v, int) or isinstance(v, bool)):
            raise CompileError("numeric op needs integer")
        if op in ("in", "not_in", "contains_any") and not isinstance(v, list):
            raise CompileError("list op needs array")
        if op == "is_missing":
            c["value"] = None


def _strip_json(s):
    s = s.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j < 0:
        raise CompileError("no JSON")
    return json.loads(s[i:j + 1])


_QUOTED = re.compile(r"\"[^\"]*\"|“[^”]*”")
REASON_WORDS = [("account takeover", "ACCOUNT_TAKEOVER"), ("mule activity", "MULE_ACTIVITY"),
                ("social engineering scam", "SOCIAL_ENGINEERING_SCAM"), ("card testing", "CARD_TESTING"),
                ("dormant reactivation", "DORMANT_REACTIVATION"), ("no fraud reason", "NONE")]


def outcome_from_words(text):
    """Deterministic reading of the fixed outcome words. Returns dict of the parts it is sure about."""
    t = _QUOTED.sub(" ", text).lower().replace("’", "'")
    out = {}
    dec = set()
    for w, d in ((r"approv(e|es|ing)", "APPROVE"), (r"hold(s|ing)?", "HOLD"),
                 (r"declin(e|es|ing)", "DECLINE")):
        if re.search(r"\b" + w + r"\b", t):
            dec.add(d)
    if len(dec) == 1:
        out["decision"] = dec.pop()
    rs = {code for w, code in REASON_WORDS if w in t}
    if len(rs) == 1:
        out["reason"] = rs.pop()
    has_stop = "further rules" in t
    has_cont = "keep checking" in t or "checking the rest" in t
    if has_stop != has_cont:
        out["stop"] = has_stop
    out["freeze"] = bool(re.search(r"\bfreez(e|es|ing)\b", t))
    return out


def _finish(raw, text):
    if not isinstance(raw, dict) or "when" not in raw:
        raise CompileError("no when")
    _check_cond(raw["when"])
    words = outcome_from_words(text)
    decision = words.get("decision", raw.get("decision"))
    reason = words.get("reason", raw.get("reason"))
    stop = words.get("stop", raw.get("stop"))
    freeze = words.get("freeze", bool(raw.get("freeze")))
    if decision not in DECISIONS or reason not in REASONS or not isinstance(stop, bool):
        raise CompileError("bad outcome")
    return {"when": raw["when"], "decision": decision, "reason": reason,
            "freeze": bool(freeze) and decision == "DECLINE", "stop": stop}


async def _compile_text(text, deadline):
    last = None
    while True:  # retry (rate limit, network error, bad JSON, failed checks) until the deadline
        left = deadline - time.monotonic()
        if left < 1.2:
            break
        try:
            raw = _strip_json(await _ask_llm(text, timeout=left - 0.3))
            return _finish(raw, text)
        except Exception as e:
            last = e
            print("compile attempt failed:", repr(e)[:300], flush=True)
            if isinstance(e, httpx.HTTPStatusError) and e.response.status_code == 429:
                await asyncio.sleep(0.4)
    raise CompileError(f"could not compile: {last!r}")


async def compile_text(text, deadline):
    if text in _cache:
        return _cache[text]
    task = _inflight.get(text)
    if task is None:
        task = asyncio.ensure_future(_compile_text(text, deadline))
        _inflight[text] = task
    try:
        body = await task
    finally:
        _inflight.pop(text, None)
    _cache[text] = body
    return body


async def compile_ruleset(ruleset, deadline):
    """Returns the list of compiled enabled rules in evaluation order. Raises CompileError."""
    enabled = [r for r in ruleset["rules"] if r["enabled"]]
    enabled.sort(key=lambda r: (r["priority"], r["id"]))
    bodies = await asyncio.gather(*(compile_text(r["text"], deadline) for r in enabled),
                                  return_exceptions=True)
    out = []
    for r, b in zip(enabled, bodies):
        if isinstance(b, Exception):
            raise CompileError(str(b))
        out.append(dict(b, id=r["id"]))
    return out
