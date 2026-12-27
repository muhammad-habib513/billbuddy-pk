"""Method A - rule-based baseline for LESCO bills (v5).
Order of reliability: 1) barcode caption  2) label proximity  3) arithmetic (units = present - previous)"""
import re
from .schema import to_date, to_number

D = r"(\d{1,2}[ \t]*(?i:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Za-z]{0,6}[ \t]*\d{2,4})"  # real month names, same line
MON = r"(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Za-z]*"
CAPTION = re.compile(
    r"([A-Za-z]{3})\s*(\d{2,4})\s*[-–—]\s*(\d{6,8})\s*[-–—]\s*(\d{2}\s*\d{5}\s*\d{7}\s*[A-Za-z])\s*[-–—]\s*"
    r"(\d{1,6})\s*[-–—]\s*" + D + r"\s*[-–—]\s*(\d{1,6})\s*[-–—]\s*" + D)
COMPANIES = {"LESCO": "LESCO", "LAHORE ELECTRIC": "LESCO", "MEPCO": "MEPCO", "FESCO": "FESCO",
             "GEPCO": "GEPCO", "IESCO": "IESCO", "PESCO": "PESCO", "HESCO": "HESCO",
             "K-ELECTRIC": "K-Electric", "KELECTRIC": "K-Electric"}

def _search(pattern, text, flags=re.I):
    m = re.search(pattern, text, flags | re.S)
    return m.group(1).strip() if m else None

def _triple(chunk):
    toks = [int(t) for t in re.findall(r"(?<![\d.,/])\d{1,6}(?![\d.,/])", chunk)]
    for i in range(len(toks) - 2):
        a, b = toks[i], toks[i + 1]
        for j in (i + 2, i + 3):                      # allow the MF column in between
            if j < len(toks) and b > a and toks[j] == b - a and 0 < toks[j] < 5000:
                return str(toks[j])
    return None

def _units(text):
    m = re.search(r"previous", text, re.I)            # 1) arithmetic, only near the meter-reading table
    if m:
        r = _triple(text[m.start(): m.start() + 350])
        if r: return r
    g = re.findall(r"\d+\.\d{2,3}\s*[xX]\s*(\d{1,4})\b", text)     # GOP slab lines: '7.740 x 80'
    if g: return str(sum(map(int, g)))
    r = _search(r"units\s*consumed\W{0,10}(\d{1,5})", text)   # 2) label
    return r or _triple(text)                         # 3) arithmetic anywhere

def _issue_date(flat, due):
    seg = re.search(r"reading\s*date([\s\S]{0,220})", flat, re.I)
    if not seg: return _search(r"issue\s*date[\s\S]{0,80}?" + D, flat)
    due_iso, cands = to_date(due), []
    for d in re.findall(D, seg.group(1)):
        iso = to_date(d)
        if not iso or iso == due_iso or iso in [c[0] for c in cands]: continue
        if due_iso and abs(int(iso[:4]) - int(due_iso[:4])) > 1: continue     # garbled OCR years
        if due_iso and iso > due_iso: continue                                 # issue date is always before the due date
        cands.append((iso, d))
    cands.sort()                                       # reading date < issue date (< stamps)
    return (cands[1][1] if len(cands) >= 2 else cands[0][1]) if cands else None

def _due_date(flat, billing_month):
    """Fallback: dates after a 'DUE DATE' label, ignoring dates far from the billing year (e.g. connection date)."""
    ref = to_date("1 " + billing_month) if billing_month else None
    for m in re.finditer(r"due\s*date", flat, re.I):
        cands = []
        for d in re.findall(D, flat[m.end(): m.end() + 150]):
            iso = to_date(d)
            if not iso or (ref and abs(int(iso[:4]) - int(ref[:4])) > 1): continue
            cands.append((iso, d))
        if cands: return max(cands)[1]
    return None

def extract_rules(text):
    flat = re.sub(r"[ \t]+", " ", text)
    out = {k: None for k in ["company", "customer_name", "reference_no", "billing_month", "issue_date",
                             "due_date", "units_consumed", "amount_within_due_date", "amount_after_due_date"]}
    up = flat.upper()
    out["company"] = next((v for k, v in COMPANIES.items() if k in up), None)
    m = CAPTION.search(flat)
    if m:
        mon, yr, _cid, ref, within, due, after, _upto = m.groups()
        out.update(billing_month=f"{mon} {yr}", reference_no=ref, amount_within_due_date=within,
                   due_date=due, amount_after_due_date=after)
    out["reference_no"] = out["reference_no"] or _search(r"\b(\d{2}\s?\d{5}\s?\d{7}\s?[A-Z])\b", flat, 0)
    out["billing_month"] = out["billing_month"] or _search(r"bill\s*month[\s\S]{0,300}?(" + MON + r"\s*20\d{2})", flat) \
        or _search(r"\b(" + MON + r"\s*20\d{2})\b", flat)
    out["due_date"] = out["due_date"] or _due_date(flat, out["billing_month"])
    out["amount_within_due_date"] = out["amount_within_due_date"] or \
        _search(r"within[\s\S]{0,40}?due\s*date\W{0,30}(\d[\d,]*)", flat)
    out["amount_after_due_date"] = out["amount_after_due_date"] or \
        _search(r"upto\s*\d{1,2}\s*/\s*\d{1,2}\s*/\s*\d{2,4}\W{0,20}(\d[\d,]*)", flat)
    if not out["amount_within_due_date"] and out["amount_after_due_date"]:   # consistency: within = Upto minus a ~4% surcharge
        u = re.search(r"upto\s*\d{1,2}\s*/\s*\d{1,2}\s*/\s*\d{2,4}", flat, re.I)
        ua = to_number(out["amount_after_due_date"])
        if u and ua:
            nums = [int(t) for t in re.findall(r"(?<![\d.,/])\d{1,6}(?![\d.,/])", flat[u.start(): u.start() + 220])]
            c = [n for n in nums if 0.92 * ua <= n < ua]
            if c: out["amount_within_due_date"] = str(max(c))
    out["issue_date"] = _issue_date(flat, out["due_date"])
    out["units_consumed"] = _units(flat)
    return out
