"""Post-extraction sanity checks -> flags shown in the UI (a cheap trust layer)."""
from .schema import FIELDS, normalize

def validate(d):
    n = {f: normalize(f, d.get(f)) for f in FIELDS}
    flags = []
    for f in FIELDS:
        if n[f] is None: flags.append(("missing", f, "not found"))
    if n["issue_date"] and n["due_date"] and n["due_date"] < n["issue_date"]:
        flags.append(("error", "due_date", "due date is before issue date"))
    a, b = n["amount_within_due_date"], n["amount_after_due_date"]
    if a and b and b < a:
        flags.append(("error", "amount_after_due_date", "amount after due date is lower than before"))
    if a and b and b > a * 1.2:
        flags.append(("warn", "amount_after_due_date", "late surcharge looks unusually high (>20%)"))
    u = n["units_consumed"]
    if u is not None and not (0 < u < 20000):
        flags.append(("warn", "units_consumed", f"implausible units: {u}"))
    r = n["reference_no"]
    if r and not (10 <= len(r) <= 20):
        flags.append(("warn", "reference_no", f"reference has {len(r)} digits (expected ~14)"))
    return n, flags
