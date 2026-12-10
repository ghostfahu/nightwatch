"""Facts and features (Rule Language §1.4-§1.6 and §2) and the condition evaluator."""
import unicodedata
from datetime import date

MISSING = object()
OUT_TYPES = {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


# ---------- keys shared between the current event and past events ----------
def _key(ev, key):
    if key == "account":
        v = ev.get("account_id")
    elif key == "customer":
        c = ev.get("customer")
        v = c.get("id") if isinstance(c, dict) else None
    elif key == "card":
        v = ev.get("card_id")
    elif key == "device":
        v = ev.get("device_id")
    elif key == "payee":
        c = ev.get("counterparty")
        v = c.get("account_id") if isinstance(c, dict) else None
    else:
        raise RuntimeError(key)
    return MISSING if v is None else v


def _same(a, b):
    return type(a) is type(b) and a == b


def _path(ev, path):
    cur = ev
    for p in path.split("."):
        if not isinstance(cur, dict) or p not in cur:
            return MISSING
        cur = cur[p]
    return MISSING if cur is None else cur


# filters on past events
def _failed(e):
    return e.get("success") is False


def _succeeded(e):
    return e.get("success") is True


def _big(e):
    return _is_num(e.get("amount")) and e["amount"] >= 10000


def _small(e):
    return _is_num(e.get("amount")) and e["amount"] <= 100


def _new_payee(e):
    cp = e.get("counterparty")
    return not isinstance(cp, dict) or cp.get("first_seen") is None


OUT = OUT_TYPES
FEATURES = {}


def _f(name, kind, types, key, window=None, inc=False, field=None, filt=None):
    FEATURES[name] = dict(kind=kind, types=set(types), key=key, window=window, inc=inc,
                          field=field, filt=filt)


_f("f.agents_90m", "distinct", ["MFS_CASHOUT"], "account", 90, True, "agent_id")
_f("f.bills_20m", "count", ["BILL_PAY"], "account", 20)
_f("f.card_30m", "count", ["CARD_TXN"], "card", 30)
_f("f.card_cnt_5m", "count", ["CARD_TXN"], "card", 5)
_f("f.card_count_10m", "count", ["CARD_TXN"], "card", 10)
_f("f.card_max_120m", "max", ["CARD_TXN"], "card", 120, True)
_f("f.card_max_30m", "max", ["CARD_TXN"], "card", 30)
_f("f.card_txn_15m", "count", ["CARD_TXN"], "card", 15)
_f("f.cash_count_60m", "count", ["MFS_CASHOUT"], "customer", 60)
_f("f.cash_max_45m", "max", ["MFS_CASHOUT"], "account", 45)
_f("f.cashouts_10m", "count", ["MFS_CASHOUT"], "account", 10)
_f("f.cp_senders_30m", "distinct", ["TRANSFER"], "payee", 30, True, "account_id")
_f("f.cust_amt_60m", "sum", ["TRANSFER", "LOGIN"], "customer", 60)
_f("f.dev_big_60m", "count", ["TRANSFER", "MFS_CASHOUT"], "device", 60, filt=_big)
_f("f.dev_fail_30m", "count", ["LOGIN"], "device", 30, filt=_failed)
_f("f.dev_people_60m", "distinct", ["LOGIN", "TRANSFER"], "device", 60, field="customer.id")
_f("f.devices_60m", "distinct", ["LOGIN"], "customer", 60, field="device_id")
_f("f.failed_25m", "count", ["LOGIN"], "customer", 25, filt=_failed)
for _n in (20, 30, 45, 60):
    _f(f"f.failed_logins_{_n}m", "count", ["LOGIN"], "customer", _n, filt=_failed)
_f("f.last_memo", "last", ["TRANSFER"], "account", field="memo")
_f("f.last_out_memo", "last", ["TRANSFER", "MFS_CASHOUT"], "account", field="memo")
_f("f.last_reset_method", "last", ["PASSWORD_RESET"], "customer", field="method")
_f("f.mins_since_device_change", "since", ["DEVICE_CHANGE"], "customer")
_f("f.mins_since_fail", "since", ["LOGIN"], "customer", filt=_failed)
_f("f.mins_since_login", "since", ["LOGIN"], "customer", filt=_succeeded)
_f("f.mins_since_out", "since", OUT, "account")
_f("f.mins_since_reset", "since", ["PASSWORD_RESET"], "customer")
_f("f.mins_since_sim_swap", "since", ["SIM_SWAP"], "customer")
_f("f.new_device", "last", ["DEVICE_CHANGE"], "customer", field="new_device_id")
_f("f.out_cnt_60m", "count", OUT, "account", 60)
for _n in (10, 15, 20, 25, 30):
    _f(f"f.out_count_{_n}m", "count", OUT, "account", _n)
_f("f.out_new_sum_90m", "sum", ["TRANSFER"], "account", 90, filt=_new_payee)
_f("f.out_sum_30m_inc", "sum", OUT, "account", 30, True)
for _n in (15, 30, 60, 90):
    _f(f"f.out_sum_{_n}m", "sum", OUT, "account", _n)
_f("f.payers_60m", "distinct", ["TRANSFER"], "payee", 60, field="account_id")
_f("f.senders_15m", "distinct", ["TRANSFER"], "payee", 15, True, "account_id")
_f("f.senders_to_cp_60m", "distinct", ["TRANSFER"], "payee", 60, True, "account_id")
_f("f.small_card_10m", "count", ["CARD_TXN"], "card", 10, filt=_small)
_f("f.tr_max_60m", "max", ["TRANSFER"], "account", 60)

BUILTINS = {"account.balance", "txn.hour", "txn.geo_is_home", "txn.amount_pct_of_monthly_avg",
            "counterparty.is_new", "counterparty.first_seen_days", "counterparty.confirmed_fraud",
            "counterparty.mins_since_beneficiary_add"}
KEYWORDS = BUILTINS | set(FEATURES)  # facts that are echoed in `facts`


def compute_feature(name, cur, history):
    spec = FEATURES[name]
    k = _key(cur, spec["key"])
    if k is MISSING:
        return MISSING
    t = cur["_t"]
    W = spec["window"]

    def qualifies(e):
        if e["type"] not in spec["types"]:
            return False
        ek = _key(e, spec["key"])
        if ek is MISSING or not _same(ek, k):
            return False
        if spec["filt"] and not spec["filt"](e):
            return False
        if W is not None and not (t - W * 60 <= e["_t"] <= t):
            return False
        return True

    kind = spec["kind"]
    if kind in ("last", "since"):
        for e in reversed(history):
            if qualifies(e):
                if kind == "since":
                    return (t - e["_t"]) // 60
                return _path(e, spec["field"])
        return MISSING

    items = [e for e in history if qualifies(e)]
    if spec["inc"] and qualifies(cur):
        items.append(cur)
    if kind == "count":
        return len(items)
    if kind == "distinct":
        vals = set()
        for e in items:
            v = _path(e, spec["field"])
            if v is not MISSING:
                vals.add((type(v).__name__, v))
        return len(vals)
    amounts = [e["amount"] for e in items if _is_num(e.get("amount"))]
    if kind == "sum":
        return sum(amounts)
    if kind == "max":
        return max(amounts) if amounts else MISSING
    raise RuntimeError(kind)


class FactContext:
    """Computes facts for one event that reaches the rule engine."""

    def __init__(self, ev, session):
        self.ev = ev
        self.s = session
        self.cache = {}

    def get(self, name):
        if name not in self.cache:
            self.cache[name] = self._compute(name)
        return self.cache[name]

    def _compute(self, name):
        ev, s = self.ev, self.s
        if not isinstance(name, str):
            return MISSING
        if name.startswith("event."):
            return _path(ev, name[6:])
        if name in FEATURES:
            return compute_feature(name, ev, s.history)
        typ = ev["type"]
        out = typ in OUT_TYPES
        if name == "account.balance":
            return s.balances[ev["account_id"]] if out else MISSING
        if name == "txn.hour":
            return int(ev["ts"][11:13]) if out else MISSING
        if name == "txn.geo_is_home":
            if out and ev.get("geo") is not None:
                return ev["geo"] == ev["customer"]["home_geo"]
            return MISSING
        if name == "txn.amount_pct_of_monthly_avg":
            if not out:
                return MISSING
            return ev["amount"] * 100 // max(1, ev["customer"]["avg_monthly_out"])
        if typ != "TRANSFER":
            return MISSING
        cp = ev["counterparty"]
        if name == "counterparty.is_new":
            return cp.get("first_seen") is None
        if name == "counterparty.first_seen_days":
            fs = cp.get("first_seen")
            if fs is None:
                return MISSING
            return (date.fromisoformat(ev["ts"][:10]) - date.fromisoformat(fs)).days
        if name == "counterparty.confirmed_fraud":
            return cp["account_id"] in s.fraud_payees
        if name == "counterparty.mins_since_beneficiary_add":
            cid = ev["customer"]["id"]
            for e in reversed(s.history):
                if e["type"] == "BENEFICIARY_ADD" and e["customer"]["id"] == cid and \
                        e["beneficiary"]["account_id"] == cp["account_id"]:
                    return (ev["_t"] - e["_t"]) // 60
            return MISSING
        return MISSING  # not in the keyword table


def _norm(s):
    return unicodedata.normalize("NFC", s).lower()


def eval_leaf(fv, op, val):
    if op == "is_missing":
        return fv is MISSING
    if fv is MISSING:
        return False
    if op in ("eq", "neq"):
        if isinstance(fv, bool) or isinstance(val, bool):
            ok = isinstance(fv, bool) and isinstance(val, bool)
        elif _is_num(fv) or _is_num(val):
            ok = _is_num(fv) and _is_num(val)
        else:
            ok = isinstance(fv, str) and isinstance(val, str)
        if not ok:
            return False
        return (fv == val) if op == "eq" else (fv != val)
    if op in ("gt", "gte", "lt", "lte"):
        if not _is_num(fv) or not _is_num(val):
            return False
        return {"gt": fv > val, "gte": fv >= val, "lt": fv < val, "lte": fv <= val}[op]
    if op in ("in", "not_in"):
        if not isinstance(val, list) or isinstance(fv, (dict, list)):
            return False
        hit = any(_typed_eq(fv, x) for x in val)
        return hit if op == "in" else not hit
    if op == "contains_any":
        if not isinstance(fv, str) or not isinstance(val, list):
            return False
        f = _norm(fv)
        return any(isinstance(x, str) and _norm(x) in f for x in val)
    return False


def _typed_eq(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if _is_num(a) or _is_num(b):
        return _is_num(a) and _is_num(b) and a == b
    return type(a) is type(b) and a == b


def eval_cond(c, ctx):
    if "all" in c:
        return all(eval_cond(x, ctx) for x in c["all"])
    if "any" in c:
        return any(eval_cond(x, ctx) for x in c["any"])
    if "not" in c:
        return not eval_cond(c["not"], ctx)
    return eval_leaf(ctx.get(c.get("fact")), c.get("op"), c.get("value"))


def facts_read(c, out):
    """Collect fact names in a condition, in reading order."""
    if "all" in c or "any" in c:
        for x in c.get("all", c.get("any", [])):
            facts_read(x, out)
    elif "not" in c:
        facts_read(c["not"], out)
    else:
        f = c.get("fact")
        if f in KEYWORDS and f not in out:
            out.append(f)
    return out
