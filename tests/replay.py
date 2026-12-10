"""Replays a Night file (e.g. Night_Watch_Night_0.json) against a running service and diffs answers.

Usage:  python tests/replay.py https://your-service.example.com [tests/Night_Watch_Night_0.json]
"""
import asyncio
import json
import sys
import uuid

import httpx

GRADED = ["decision", "reason_codes", "matched_rules", "actions", "balance_after", "facts", "error"]


def diff(expected, got):
    bad = []
    for k in GRADED:
        e, g = expected.get(k), got.get(k)
        if k == "facts" and isinstance(e, dict):
            g = g or {}
            for fk, fv in e.items():
                if g.get(fk, "<absent>") != fv:
                    bad.append(f"facts.{fk}: expected {fv!r} got {g.get(fk, '<absent>')!r}")
        elif e != g and not (e is None and k in ("balance_after", "facts", "error")):
            bad.append(f"{k}: expected {e!r} got {g!r}")
    return bad


async def run(client, base, night, fresh_session=True):
    sid = "T-" + uuid.uuid4().hex[:8] if fresh_session else None
    ok = total = 0
    dels = night["deliveries"]
    i = 0
    while i < len(dels):
        group = [dels[i]]
        if dels[i].get("wave") not in ("seq", None):
            while i + 1 < len(dels) and dels[i + 1].get("wave") == dels[i].get("wave"):
                i += 1
                group.append(dels[i])
        i += 1

        async def send(d, delay):
            await asyncio.sleep(delay)
            ev = dict(d["event"])
            if sid:
                ev["session_id"] = sid
            r = await client.post(base + "/decide", json=ev, timeout=10)
            try:
                body = r.json()
            except Exception:
                body = {"_raw": r.text}
            return d, r.status_code, body

        results = await asyncio.gather(*(send(d, 0.03 * k) for k, d in enumerate(group)))
        for d, st, body in results:
            total += 1
            problems = ([f"status: expected {d['status']} got {st}"] if st != d["status"] else []) \
                + diff(d["body"], body)
            seq = d["event"].get("seq")
            if problems:
                print(f"  FAIL seq {seq} {d['event'].get('type')}: " + "; ".join(problems))
            else:
                ok += 1
    return ok, total


async def main():
    base = sys.argv[1].rstrip("/")
    path = sys.argv[2] if len(sys.argv) > 2 else "tests/Night_Watch_Night_0.json"
    night = json.load(open(path, encoding="utf-8"))
    async with httpx.AsyncClient() as c:
        print((await c.get(base + "/health", timeout=90)).json())
        ok, total = await run(c, base, night)
    print(f"{night.get('night')}: {ok}/{total} deliveries fully correct")


if __name__ == "__main__":
    asyncio.run(main())
