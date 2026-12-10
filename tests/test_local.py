"""Offline tests: the LLM is replaced by a fake that returns hand-written translations,
so the engine (ordering, ledger, features, pipeline) can be tested without an API key."""
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import httpx  # noqa: E402

from app import compiler  # noqa: E402
from app.main import app  # noqa: E402
from tests.replay import run  # noqa: E402

ATO02 = {"when": {"all": [{"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
                          {"fact": "counterparty.is_new", "op": "eq", "value": True},
                          {"any": [{"fact": "event.amount", "op": "gte", "value": 50000},
                                   {"fact": "f.out_count_10m", "op": "gte", "value": 1}]}]},
         "decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True, "stop": True}
ATO03 = {"when": {"all": [{"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
                          {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60}]},
         "decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False, "stop": False}
FAKE = {}
FEAT = "FEAT: decline it with no fraud reason and don't check any further rules."


async def fake_llm(text, timeout):
    if text in FAKE:
        return json.dumps(FAKE[text])
    if "failed to log in 2 or more" in text:
        return json.dumps(ATO03)
    if "SIM" in text:
        return json.dumps(ATO02)
    raise RuntimeError("fake LLM does not know: " + text)

compiler._ask_llm = fake_llm
BASE = "http://t"
fails = 0


def check(name, cond):
    global fails
    print(("  ok   " if cond else "  FAIL ") + name)
    fails += 0 if cond else 1


def cust(i="C-1", **kw):
    c = {"id": i, "segment": "SALARIED", "age_band": "26-35", "account_age_days": 100,
         "last_active_days": 1, "avg_monthly_out": 30000, "home_geo": "Dhaka"}
    c.update(kw)
    return c


def ts(m):
    return f"2026-12-10T{22 + m // 60:02d}:{m % 60:02d}:00+06:00"


def start(sid, rules, accounts=None, cap=5, gap=1500):
    return {"session_id": sid, "seq": 1, "type": "SESSION_START", "ts": ts(0), "received_at": ts(0),
            "config": {"night_start": ts(0), "night_end": "2026-12-11T04:00:00+06:00",
                       "hold_capacity_per_hour": cap, "gap_timeout_ms": gap,
                       "accounts": accounts or [{"account_id": "A-1", "customer_id": "C-1", "balance": 100000},
                                                {"account_id": "A-2", "customer_id": "C-2", "balance": 5000}],
                       "rules": {"version": "T", "default": {"decision": "APPROVE", "reason": "NONE"},
                                 "rules": rules}}}


def tr(sid, seq, m, amt, cp="X-9", rail="NPSB", first_seen=None, acct="A-1", c="C-1", memo=None):
    e = {"session_id": sid, "seq": seq, "type": "TRANSFER", "ts": ts(m), "received_at": ts(m),
         "customer": cust(c), "account_id": acct, "amount": amt, "rail": rail, "device_id": "D-1",
         "geo": "Dhaka", "counterparty": {"account_id": cp, "bank": "B", "name": "N", "first_seen": first_seen}}
    if memo is not None:
        e["memo"] = memo
    return e


def simple(sid, seq, m, typ, **kw):
    e = {"session_id": sid, "seq": seq, "type": typ, "ts": ts(m), "received_at": ts(m)}
    e.update(kw)
    return e


async def main():
    tx = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=tx, base_url=BASE) as c:
        print("Night 0 replay")
        night = json.load(open(Path(__file__).parent / "Night_Watch_Night_0.json", encoding="utf-8"))
        ok, total = await run(c, BASE, night)
        check(f"Night 0 {ok}/{total}", ok == total)

        post = lambda e: c.post("/decide", json=e)  # noqa: E731

        print("Validation")
        r = await c.post("/decide", content=b"{bad")
        check("malformed", r.status_code == 400 and r.json() == {"error": "MALFORMED_JSON"})
        r = await c.post("/decide", content=b"[1]")
        check("not object", r.json() == {"error": "MALFORMED_JSON"})
        r = await post(simple("NOPE", 2, 1, "SIM_SWAP", customer=cust()))
        check("unknown session", r.json() == {"error": "UNKNOWN_SESSION"})
        r = await post(simple("NOPE", 2, 1, "TELEPORT"))
        check("unknown type", r.json() == {"error": "UNKNOWN_TYPE"})

        FAKE["BIG: hold it as mule activity and keep checking the rest."] = {"when": {"fact": "event.amount", "op": "gte", "value": 3000},
                         "decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False, "stop": False}
        FAKE["FRZ: decline it as a social engineering scam and freeze the account, and don't check any further rules."] = {"when": {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
                         "decision": "DECLINE", "reason": "SOCIAL_ENGINEERING_SCAM", "freeze": True, "stop": True}
        rules = [{"id": "R1", "priority": 1, "enabled": True, "text": "FRZ: decline it as a social engineering scam and freeze the account, and don't check any further rules."},
                 {"id": "R2", "priority": 2, "enabled": True, "text": "BIG: hold it as mule activity and keep checking the rest."}]
        S = "S-A"
        r = await post(start(S, rules, cap=1))
        check("start ack", r.json()["decision"] == "ACK")
        e = tr(S, 2, 1, 0)
        r = await post(e)
        check("amount 0 invalid", r.json() == {"error": "INVALID_FIELD"})
        e = tr(S, 2, 1, 100); del e["counterparty"]["first_seen"]
        r = await post(e)
        check("first_seen key missing", r.json() == {"error": "MISSING_FIELD"})
        r = await post(tr(S, 2, 1, 100, acct="A-77"))
        check("unknown account", r.json() == {"error": "UNKNOWN_ACCOUNT"})

        print("Ledger / holds / capacity / verdict / freeze")
        r = await post(tr(S, 2, 1, 4000, cp="X-BAD"))
        b = r.json()
        check("hold", b["decision"] == "HOLD" and b["balance_after"] == 96000 and b["reason_codes"] == ["MULE_ACTIVITY"])
        r = await post(tr(S, 3, 2, 4000, cp="X-OK"))
        b = r.json()
        check("capacity exceeded -> approve", b["decision"] == "APPROVE" and b["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
              and b["matched_rules"] == ["R2"] and b["balance_after"] == 92000)
        r = await post(simple(S, 4, 3, "ANALYST_VERDICT", ref_seq=2, verdict="FRAUD"))
        check("verdict ack", r.json()["decision"] == "ACK")
        r = await post(tr(S, 5, 4, 100, cp="X-9"))
        check("balance after release", r.json()["balance_after"] == 100000 - 4000 - 100)
        r = await post(tr(S, 6, 5, 100, cp="X-BAD"))
        b = r.json()
        check("confirmed fraud -> decline+freeze", b["decision"] == "DECLINE" and b["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
              and b["facts"]["counterparty.confirmed_fraud"] is True)
        r = await post(tr(S, 7, 6, 100))
        check("frozen", r.json()["reason_codes"] == ["ACCOUNT_FROZEN"] and r.json()["matched_rules"] == [])
        r = await post(simple(S, 8, 7, "SALARY_CREDIT", customer=cust(), account_id="A-1", amount=500, source="X"))
        check("credit into frozen", r.json()["decision"] == "APPROVE" and r.json()["balance_after"] == 96400)
        r = await post(tr(S, 9, 8, 6000, acct="A-2", c="C-2"))
        check("insufficient", r.json()["reason_codes"] == ["INSUFFICIENT_FUNDS"])

        print("Idempotency / ordering")
        r = await post(tr(S, 9, 8, 6000, acct="A-2", c="C-2"))
        check("duplicate same answer", r.json()["reason_codes"] == ["INSUFFICIENT_FUNDS"])
        r = await post(tr(S, 9, 8, 7000, acct="A-2", c="C-2"))
        check("payload mismatch", r.status_code == 409 and r.json() == {"error": "PAYLOAD_MISMATCH"})
        # seq 10 is lost; 11 arrives and must wait gap_timeout then be processed
        t0 = asyncio.get_event_loop().time()
        r = await post(simple(S, 11, 10, "SIM_SWAP", customer=cust()))
        waited = asyncio.get_event_loop().time() - t0
        check(f"gap give-up after {waited:.2f}s", r.json()["decision"] == "ACK" and 1.4 < waited < 2.5)
        r = await post(simple(S, 10, 9, "SIM_SWAP", customer=cust()))
        check("late copy stale", r.status_code == 409 and r.json() == {"error": "STALE_SEQ"})
        # out of order wave 13,12
        a = asyncio.ensure_future(post(tr(S, 13, 12, 50, acct="A-2", c="C-2")))
        await asyncio.sleep(0.05)
        b2 = await post(tr(S, 12, 11, 50, acct="A-2", c="C-2"))
        a = await a
        check("ooo order", b2.json()["balance_after"] == 4950 and a.json()["balance_after"] == 4900)

        print("Concurrency rush")
        S2 = "S-B"
        await post(start(S2, [], accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 1000}]))
        rs = await asyncio.gather(*(post(tr(S2, q, q, 100)) for q in range(2, 32)))
        appr = sum(1 for x in rs if x.json()["decision"] == "APPROVE")
        check(f"rush: approved {appr} of 30 with 1000 Taka", appr == 10 and all(x.status_code == 200 for x in rs))

        print("Features")
        FAKE[FEAT] = {"when": {"all": [{"fact": "f.out_count_10m", "op": "gte", "value": 99},
                                         {"fact": "f.senders_15m", "op": "gte", "value": 99},
                                         {"fact": "f.last_memo", "op": "contains_any", "value": ["ZZZ"]},
                                         {"fact": "f.tr_max_60m", "op": "gte", "value": 99},
                                         {"fact": "txn.amount_pct_of_monthly_avg", "op": "gte", "value": 99999},
                                         {"fact": "counterparty.first_seen_days", "op": "gte", "value": 99999},
                                         {"fact": "counterparty.mins_since_beneficiary_add", "op": "gte", "value": 99999},
                                         {"fact": "undefined.risk_score", "op": "gte", "value": 1}]},
                        "decision": "DECLINE", "reason": "NONE", "freeze": False, "stop": True}
        S3 = "S-C"
        await post(start(S3, [{"id": "F", "priority": 1, "enabled": True, "text": FEAT}],
                         accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 10**6},
                                   {"account_id": "A-2", "customer_id": "C-2", "balance": 10**6}]))
        await post(simple(S3, 2, 0, "BENEFICIARY_ADD", customer=cust(), beneficiary={"account_id": "X-9", "bank": "B", "name": "N"}))
        await post(tr(S3, 3, 5, 700, memo="Hello Bhai"))
        await post(tr(S3, 4, 10, 900, acct="A-2", c="C-2"))
        r = await post(tr(S3, 5, 15, 300, first_seen="2026-12-01"))
        f = r.json()["facts"]
        check("features " + json.dumps(f), f == {"f.out_count_10m": 1, "f.senders_15m": 2, "f.last_memo": "Hello Bhai",
                                                 "f.tr_max_60m": 700, "txn.amount_pct_of_monthly_avg": 1,
                                                 "counterparty.first_seen_days": 9,
                                                 "counterparty.mins_since_beneficiary_add": 15})
    print("\nALL PASSED" if fails == 0 else f"\n{fails} FAILED")


asyncio.run(main())
