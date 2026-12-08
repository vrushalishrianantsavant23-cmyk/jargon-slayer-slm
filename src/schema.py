"""The ONE schema used for every label in this project (see README, "Schema")."""

KEYS = ["item", "quantity", "unit", "color", "intent"]
UNITS = {"m", "kg", "pcs", "rolls"}
INTENTS = {"order", "price_check", "availability", "other"}


def validate(rec):
    """Return a list of problems with a label record (empty list = valid)."""
    errs = []
    if not isinstance(rec, dict):
        return ["record is not a dict"]
    if set(rec) != set(KEYS):
        errs.append(f"keys must be exactly {KEYS}, got {sorted(rec)}")
        return errs
    for k in ("item", "color"):
        v = rec[k]
        if v is not None and not (isinstance(v, str) and v == v.strip().lower() and v):
            errs.append(f"{k} must be null or a lowercase non-empty string, got {v!r}")
    q = rec["quantity"]
    if q is not None and (isinstance(q, bool) or not isinstance(q, (int, float)) or q <= 0):
        errs.append(f"quantity must be null or a positive number, got {q!r}")
    u = rec["unit"]
    if u is not None and u not in UNITS:
        errs.append(f"unit must be null or one of {sorted(UNITS)}, got {u!r}")
    if q is None and u is not None:
        errs.append("unit must be null when quantity is null")
    if rec["intent"] not in INTENTS:
        errs.append(f"intent must be one of {sorted(INTENTS)}, got {rec['intent']!r}")
    return errs
