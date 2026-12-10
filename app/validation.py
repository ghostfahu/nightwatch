"""Validation of incoming events (Problem Statement §7 and §8.4)."""
import re
from datetime import datetime, date

TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+06:00$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

MONEY_IN = {"SALARY_CREDIT", "REMITTANCE_IN"}
MONEY_OUT = {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}
MONEY = MONEY_IN | MONEY_OUT

SEGMENTS = {"STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL"}
AGE_BANDS = {"18-25", "26-35", "36-45", "46-59", "60+"}
RAILS = {"NPSB", "BEFTN", "RTGS", "INTERNAL"}
ENTRY_MODES = {"ONLINE", "POS"}
VERDICTS = {"FRAUD", "LEGIT"}
DECISIONS = {"APPROVE", "HOLD", "DECLINE"}
REASONS = {"ACCOUNT_TAKEOVER", "MULE_ACTIVITY", "SOCIAL_ENGINEERING_SCAM",
           "CARD_TESTING", "DORMANT_REACTIVATION", "NONE"}

# type -> list of (field, kind). memo is optional and handled separately.
TYPE_FIELDS = {
    "ANALYST_VERDICT": [("ref_seq", "posint"), ("verdict", ("enum", VERDICTS))],
    "BENEFICIARY_ADD": [("customer", "customer"), ("beneficiary", "beneficiary")],
    "BILL_PAY": [("customer", "customer"), ("account_id", "str"), ("amount", "amount"),
                 ("biller_category", "str")],
    "CARD_TXN": [("customer", "customer"), ("account_id", "str"), ("amount", "amount"),
                 ("card_id", "str"), ("merchant", "merchant"), ("entry_mode", ("enum", ENTRY_MODES))],
    "DEVICE_CHANGE": [("customer", "customer"), ("old_device_id", "str"), ("new_device_id", "str")],
    "LOGIN": [("customer", "customer"), ("device_id", "str"), ("geo", "str"), ("success", "bool")],
    "MFS_CASHOUT": [("customer", "customer"), ("account_id", "str"), ("amount", "amount"),
                    ("agent_id", "str"), ("geo", "str")],
    "PASSWORD_RESET": [("customer", "customer"), ("device_id", "str"), ("method", "str")],
    "REMITTANCE_IN": [("customer", "customer"), ("account_id", "str"), ("amount", "amount"),
                      ("source_country", "str")],
    "RULES_UPDATE": [("rules", "ruleset")],
    "SALARY_CREDIT": [("customer", "customer"), ("account_id", "str"), ("amount", "amount"),
                      ("source", "str")],
    "SESSION_END": [],
    "SESSION_START": [("config", "config")],
    "SIM_SWAP": [("customer", "customer")],
    "TRANSFER": [("customer", "customer"), ("account_id", "str"), ("amount", "amount"),
                 ("rail", ("enum", RAILS)), ("device_id", "str"), ("geo", "str"),
                 ("counterparty", "counterparty")],
}
HAS_MEMO = {"TRANSFER", "MFS_CASHOUT"}

CUSTOMER_FIELDS = [("id", "str"), ("segment", ("enum", SEGMENTS)), ("age_band", ("enum", AGE_BANDS)),
                   ("account_age_days", "nonneg"), ("last_active_days", "nonneg"),
                   ("avg_monthly_out", "nonneg"), ("home_geo", "str")]
BENEFICIARY_FIELDS = [("account_id", "str"), ("bank", "str"), ("name", "str")]
MERCHANT_FIELDS = [("id", "str"), ("category", "str"), ("country", "str")]


class ValidationError(Exception):
    def __init__(self, code, status=400):
        super().__init__(code)
        self.code = code
        self.status = status


def is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def parse_ts(s):
    """Returns epoch seconds, or raises ValidationError."""
    if not isinstance(s, str) or not TS_RE.match(s):
        raise ValidationError("INVALID_FIELD")
    try:
        return int(datetime.fromisoformat(s).timestamp())
    except ValueError:
        raise ValidationError("INVALID_FIELD")


def _need(obj, key):
    if key not in obj or obj[key] is None:
        raise ValidationError("MISSING_FIELD")
    return obj[key]


def _check_block(obj, fields):
    if not isinstance(obj, dict):
        raise ValidationError("INVALID_FIELD")
    for name, kind in fields:
        _check(_need(obj, name), kind)


def _check(v, kind):
    if isinstance(kind, tuple):  # enum
        if not isinstance(v, str) or v not in kind[1]:
            raise ValidationError("INVALID_FIELD")
    elif kind == "str":
        if not isinstance(v, str):
            raise ValidationError("INVALID_FIELD")
    elif kind == "bool":
        if not isinstance(v, bool):
            raise ValidationError("INVALID_FIELD")
    elif kind in ("amount", "posint"):
        if not is_int(v) or v <= 0:
            raise ValidationError("INVALID_FIELD")
    elif kind == "nonneg":
        if not is_int(v) or v < 0:
            raise ValidationError("INVALID_FIELD")
    elif kind == "customer":
        _check_block(v, CUSTOMER_FIELDS)
    elif kind == "beneficiary":
        _check_block(v, BENEFICIARY_FIELDS)
    elif kind == "merchant":
        _check_block(v, MERCHANT_FIELDS)
    elif kind == "counterparty":
        if not isinstance(v, dict):
            raise ValidationError("INVALID_FIELD")
        _check_block(v, BENEFICIARY_FIELDS)
        if "first_seen" not in v:  # the key itself is required, null allowed
            raise ValidationError("MISSING_FIELD")
        fs = v["first_seen"]
        if fs is not None:
            if not isinstance(fs, str) or not DATE_RE.match(fs):
                raise ValidationError("INVALID_FIELD")
            try:
                date.fromisoformat(fs)
            except ValueError:
                raise ValidationError("INVALID_FIELD")
    elif kind == "ruleset":
        _check_ruleset(v)
    elif kind == "config":
        _check_config(v)
    else:
        raise RuntimeError(kind)


def _check_ruleset(rs):
    if not isinstance(rs, dict):
        raise ValidationError("INVALID_FIELD")
    _need(rs, "version")
    d = _need(rs, "default")
    if not isinstance(d, dict):
        raise ValidationError("INVALID_FIELD")
    if _need(d, "decision") not in DECISIONS or _need(d, "reason") not in REASONS:
        raise ValidationError("INVALID_FIELD")
    rules = _need(rs, "rules")
    if not isinstance(rules, list):
        raise ValidationError("INVALID_FIELD")
    for r in rules:
        if not isinstance(r, dict):
            raise ValidationError("INVALID_FIELD")
        _check(_need(r, "id"), "str")
        if not is_int(_need(r, "priority")):
            raise ValidationError("INVALID_FIELD")
        _check(_need(r, "enabled"), "bool")
        _check(_need(r, "text"), "str")


def _check_config(c):
    if not isinstance(c, dict):
        raise ValidationError("INVALID_FIELD")
    parse_ts(_need(c, "night_start"))
    parse_ts(_need(c, "night_end"))
    _check(_need(c, "hold_capacity_per_hour"), "nonneg")
    _check(_need(c, "gap_timeout_ms"), "posint")
    accts = _need(c, "accounts")
    if not isinstance(accts, list):
        raise ValidationError("INVALID_FIELD")
    for a in accts:
        _check_block(a, [("account_id", "str"), ("customer_id", "str"), ("balance", "nonneg")])
    _check_ruleset(_need(c, "rules"))


def validate_event(ev, sessions):
    """Raises ValidationError. Returns parsed epoch ts on success."""
    if not isinstance(ev, dict):
        raise ValidationError("MALFORMED_JSON")
    # type first, so an unknown type is reported as such
    typ = _need(ev, "type")
    if not isinstance(typ, str):
        raise ValidationError("INVALID_FIELD")
    if typ not in TYPE_FIELDS:
        raise ValidationError("UNKNOWN_TYPE")
    _check(_need(ev, "session_id"), "str")
    _check(_need(ev, "seq"), "posint")
    t = parse_ts(_need(ev, "ts"))
    r = parse_ts(_need(ev, "received_at"))
    if r < t:
        raise ValidationError("INVALID_FIELD")
    for name, kind in TYPE_FIELDS[typ]:
        _check(_need(ev, name), kind)
    if typ in HAS_MEMO and ev.get("memo") is not None and not isinstance(ev["memo"], str):
        raise ValidationError("INVALID_FIELD")
    if typ == "SESSION_START":
        if ev["seq"] != 1:
            raise ValidationError("INVALID_FIELD")
        return t
    s = sessions.get(ev["session_id"])
    if s is None:
        raise ValidationError("UNKNOWN_SESSION")
    if typ in MONEY:
        if ev["account_id"] not in s.balances:
            raise ValidationError("UNKNOWN_ACCOUNT")
        if typ == "TRANSFER" and ev["rail"] == "INTERNAL" and \
                ev["counterparty"]["account_id"] not in s.balances:
            raise ValidationError("UNKNOWN_ACCOUNT")
    return t
