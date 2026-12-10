"""One Session = one simulated night: ordering, idempotency, ledger and the decision pipeline."""
import asyncio
import json
import time

from .compiler import CompileError, compile_ruleset
from .facts import MISSING, FactContext, eval_cond, facts_read
from .validation import MONEY_IN, MONEY_OUT

ACK = {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []}
SEVERITY = {"APPROVE": 0, "HOLD": 1, "DECLINE": 2}
COMPILE_BUDGET_S = float(__import__("os").getenv("COMPILE_BUDGET_S", "7.0"))


def payload_hash(ev):
    # received_at is network metadata (no order, used by nothing), so it is not part of the payload
    return json.dumps({k: v for k, v in ev.items() if k != "received_at"},
                      sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _fmt(v):
    if v is None:
        return "null"
    return json.dumps(v, ensure_ascii=False)


class Session:
    def __init__(self, sid, config):
        self.id = sid
        self.config = config
        self.gap_s = config["gap_timeout_ms"] / 1000.0
        self.capacity = config["hold_capacity_per_hour"]
        self.balances = {a["account_id"]: a["balance"] for a in config["accounts"]}
        self.frozen = set()
        self.rules = []                  # compiled enabled rules, in evaluation order
        self.default = config["rules"]["default"]
        self.holds = {}                  # seq -> dict(account, amount, to, open)
        self.holds_per_hour = {}         # "YYYY-MM-DDTHH" -> count
        self.fraud_payees = set()
        self.history = []                # processed valid events in seq order
        self.events = {}                 # seq -> processed event
        self.responses = {}              # seq -> (status, body, hash)
        self.pending = {}                # seq -> (event, hash, future, deadline)
        self.given_up = set()
        self.next_seq = 1
        self.lock = asyncio.Lock()
        self.timer = None
        self.timer_seq = None

    # ------------------------------------------------------------ ordering
    async def submit(self, ev, h, deadline):
        seq = ev["seq"]
        if seq in self.responses:
            st, body, h0 = self.responses[seq]
            return (st, body) if h0 == h else (409, {"error": "PAYLOAD_MISMATCH"})
        if seq in self.pending:
            _, h0, fut, _ = self.pending[seq]
            if h0 != h:
                return 409, {"error": "PAYLOAD_MISMATCH"}
            return await asyncio.shield(fut)
        if seq < self.next_seq or seq in self.given_up:
            return 409, {"error": "STALE_SEQ"}
        fut = asyncio.get_running_loop().create_future()
        self.pending[seq] = (ev, h, fut, deadline)
        await self.pump()
        return await asyncio.shield(fut)

    async def pump(self):
        async with self.lock:
            while self.next_seq in self.pending:
                seq = self.next_seq
                ev, h, fut, deadline = self.pending.pop(seq)
                try:
                    st, body = await self.process(ev, deadline)
                except Exception as e:  # never wedge a night on a bug
                    import traceback
                    traceback.print_exc()
                    st, body = self.safe_fallback(ev, e)
                self.responses[seq] = (st, body, h)
                self.next_seq = seq + 1
                if not fut.done():
                    fut.set_result((st, body))
            if self.pending and (self.timer is None or self.timer_seq != self.next_seq):
                if self.timer is not None:
                    self.timer.cancel()
                self.timer_seq = self.next_seq
                self.timer = asyncio.ensure_future(self._gap_wait(self.next_seq))

    async def _gap_wait(self, target):
        try:
            await asyncio.sleep(self.gap_s)
        except asyncio.CancelledError:
            return
        async with self.lock:
            if self.timer_seq != target:
                return
            self.timer = None
            self.timer_seq = None
            if self.next_seq == target and self.pending and target not in self.pending:
                first = min(self.pending)
                for q in range(target, first):   # every slot below the first waiting event is lost
                    self.given_up.add(q)
                self.next_seq = first
        await self.pump()

    def safe_fallback(self, ev, err):
        body = dict(ACK)
        if ev["type"] in MONEY_IN or ev["type"] in MONEY_OUT:
            body = {"decision": "APPROVE" if ev["type"] in MONEY_IN else self.default["decision"],
                    "reason_codes": ["NONE"], "matched_rules": [], "actions": [],
                    "balance_after": self.balances.get(ev.get("account_id")), "facts": {},
                    "explanation": "internal error: " + repr(err)}
        return 200, body

    # ------------------------------------------------------------ processing
    async def process(self, ev, deadline):
        typ = ev["type"]
        if typ == "SESSION_START":
            return await self._compile(ev["config"]["rules"], ev, deadline)
        if typ == "RULES_UPDATE":
            return await self._compile(ev["rules"], ev, deadline)
        if typ in MONEY_IN or typ in MONEY_OUT:
            body = self.money(ev)
        else:
            if typ == "ANALYST_VERDICT":
                self.verdict(ev)
            body = dict(ACK)
        self._remember(ev)
        return 200, body

    def _remember(self, ev):
        self.history.append(ev)
        self.events[ev["seq"]] = ev

    async def _compile(self, ruleset, ev, deadline):
        self._remember(ev)
        try:
            rules = await compile_ruleset(ruleset, deadline)
        except CompileError as e:
            print(f"[{self.id}] seq {ev['seq']} COMPILATION_FAILED: {e}", flush=True)
            if ev["type"] == "SESSION_START":
                self.rules = None        # night exists but has no rules: the default applies
                self.default = ruleset["default"]
            return 422, {"error": "COMPILATION_FAILED"}
        self.rules = rules
        self.default = ruleset["default"]
        print(f"[{self.id}] seq {ev['seq']} ruleset {ruleset.get('version')}: "
              + json.dumps(rules, ensure_ascii=False), flush=True)
        return 200, dict(ACK)

    def verdict(self, ev):
        ref = ev["ref_seq"]
        if ref >= ev["seq"]:
            return                        # in the future: no effect
        hold = self.holds.get(ref)
        if hold and hold["open"]:
            hold["open"] = False
            if ev["verdict"] == "FRAUD":
                self.balances[hold["account"]] += hold["amount"]          # released
            elif hold["to"] is not None:
                self.balances[hold["to"]] += hold["amount"]               # captured, INTERNAL credit
        old = self.events.get(ref)
        if ev["verdict"] == "FRAUD" and old is not None and old["type"] == "TRANSFER":
            self.fraud_payees.add(old["counterparty"]["account_id"])

    def money(self, ev):
        acct, amt, typ = ev["account_id"], ev["amount"], ev["type"]
        if typ in MONEY_IN:
            self.balances[acct] += amt
            return self._money_body(ev, "APPROVE", ["NONE"], [], [], {},
                                    f"APPROVE: incoming {typ} of {amt} Taka credited.")
        if acct in self.frozen:
            return self._money_body(ev, "DECLINE", ["ACCOUNT_FROZEN"], [], [], {},
                                    "DECLINE: the source account is frozen.")
        if self.balances[acct] < amt:
            return self._money_body(ev, "DECLINE", ["INSUFFICIENT_FUNDS"], [], [], {},
                                    f"DECLINE: available balance {self.balances[acct]} is lower "
                                    f"than the amount {amt}.")
        # 4. rule engine
        ctx = FactContext(ev, self)
        rules = self.rules or []
        names = []
        for r in rules:
            facts_read(r["when"], names)
        facts = {}
        for n in names:
            v = ctx.get(n)
            facts[n] = None if v is MISSING else v
        matched = []
        for r in rules:
            if eval_cond(r["when"], ctx):
                matched.append(r)
                if r["stop"]:
                    break
        if matched:
            decision = max((r["decision"] for r in matched), key=SEVERITY.__getitem__)
            reasons = []
            for r in matched:
                if r["reason"] != "NONE" and r["reason"] not in reasons:
                    reasons.append(r["reason"])
            reasons = reasons or ["NONE"]
        else:
            decision, reasons = self.default["decision"], [self.default["reason"]]
        matched_ids = [r["id"] for r in matched]
        note = ""
        # 5. hold capacity
        if decision == "HOLD":
            hour = ev["ts"][:13]
            if self.holds_per_hour.get(hour, 0) >= self.capacity:
                decision, reasons = "APPROVE", ["HOLD_CAPACITY_EXCEEDED"]
                note = " Analyst capacity for this hour is used up, so the hold became an approval."
            else:
                self.holds_per_hour[hour] = self.holds_per_hour.get(hour, 0) + 1
        # 6. freeze
        actions = []
        if decision == "DECLINE" and any(r["decision"] == "DECLINE" and r["freeze"] for r in matched):
            actions = [{"type": "FREEZE", "account_id": acct}]
            self.frozen.add(acct)
        # 7. apply
        to = ev["counterparty"]["account_id"] if typ == "TRANSFER" and ev["rail"] == "INTERNAL" else None
        if decision == "APPROVE":
            self.balances[acct] -= amt
            if to is not None:
                self.balances[to] += amt
        elif decision == "HOLD":
            self.balances[acct] -= amt
            self.holds[ev["seq"]] = {"account": acct, "amount": amt, "to": to, "open": True}
        by = ", ".join(matched_ids) if matched_ids else "the default (no rule matched)"
        fx = ", ".join(f"{k}={_fmt(v)}" for k, v in facts.items())
        expl = f"{decision} by {by} ({', '.join(reasons)}); facts: {fx or 'none'}.{note}"
        return self._money_body(ev, decision, reasons, matched_ids, actions, facts, expl)

    def _money_body(self, ev, decision, reasons, matched, actions, facts, expl):
        return {"decision": decision, "reason_codes": reasons, "matched_rules": matched,
                "actions": actions, "balance_after": self.balances[ev["account_id"]],
                "facts": facts, "explanation": expl}


class Store:
    def __init__(self):
        self.sessions = {}

    def get_or_create(self, ev):
        s = self.sessions.get(ev["session_id"])
        if s is None and ev["type"] == "SESSION_START":
            s = Session(ev["session_id"], ev["config"])
            self.sessions[ev["session_id"]] = s
        return s

    async def handle(self, ev, t):
        ev["_t"] = t
        deadline = time.monotonic() + COMPILE_BUDGET_S
        s = self.get_or_create(ev)
        h = payload_hash({k: v for k, v in ev.items() if k != "_t"})
        return await s.submit(ev, h, deadline)
