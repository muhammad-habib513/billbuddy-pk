"""Shared field schema + normalisation (used by extraction, validation and evaluation)."""
import re
from dateutil import parser as dparser

FIELDS = [
    "company", "customer_name", "reference_no", "billing_month",
    "issue_date", "due_date", "units_consumed",
    "amount_within_due_date", "amount_after_due_date",
]
FIELD_TYPES = {
    "company": "text", "customer_name": "text", "reference_no": "id",
    "billing_month": "month", "issue_date": "date", "due_date": "date",
    "units_consumed": "number", "amount_within_due_date": "number",
    "amount_after_due_date": "number",
}
FIELD_HELP = {
    "company": "utility provider, e.g. MEPCO, LESCO, FESCO, K-Electric, SNGPL",
    "customer_name": "name of the consumer",
    "reference_no": "reference / consumer / customer ID number",
    "billing_month": "billing month, e.g. NOV 26",
    "issue_date": "bill issue date",
    "due_date": "last date for payment without surcharge",
    "units_consumed": "total units (kWh) consumed in the period",
    "amount_within_due_date": "payable amount if paid by the due date",
    "amount_after_due_date": "payable amount after the due date WITH late surcharge: the first figure, labelled 'Upto <date>' (not the 'After <date>' one)",
}

def to_number(v):
    if v is None: return None
    s = re.sub(r"[^\d.]", "", str(v).replace(",", ""))
    if s.count(".") > 1: s = s.replace(".", "", s.count(".") - 1)
    try: return round(float(s), 2) if s else None
    except ValueError: return None

def to_date(v):
    if not v: return None
    t = str(v).strip()
    iso = re.match(r"^\d{4}-\d{1,2}-\d{1,2}", t)          # 2026-11-05 is year-month-day; dayfirst would swap it
    try: return dparser.parse(t, dayfirst=not iso, fuzzy=True).date().isoformat()
    except (ValueError, OverflowError): return None

def to_month(v):
    d = to_date(f"1 {v}") if v and not re.search(r"\d{1,2}[-/ ]\w+[-/ ]\d", str(v)) else to_date(v)
    return d[:7] if d else None

def normalize(field, value):
    """Canonical form so '1,250 ' == '1250.0' and '05-Dec-26' == '2026-12-05'."""
    if value is None or str(value).strip() == "": return None
    t = FIELD_TYPES[field]
    if t == "number": return to_number(value)
    if t == "date": return to_date(value) or str(value).strip().lower()
    if t == "month": return to_month(value) or str(value).strip().lower()
    if t == "id": return re.sub(r"\D", "", str(value)) or None
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()
