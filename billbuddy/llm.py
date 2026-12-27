"""Methods B & C - LLM on OCR text (with few-shot examples from DEV bills), and VLM directly on the image.
Backends: local Hugging Face (LLM_BACKEND=hf, Kaggle GPU) or any OpenAI-compatible endpoint."""
import os, json, re, base64, pathlib
from functools import lru_cache
import cv2
from .schema import FIELDS, FIELD_HELP

GUIDE = """Rules for reading LESCO bills:
- Ignore the BILL HISTORY / monthly table at the bottom. Use only the CURRENT bill.
- billing_month: the current bill's month from the header (BILL MONTH), e.g. "JUN 2026" - never a month from the history table.
- The header has READING DATE, ISSUE DATE and DUE DATE in that order. issue_date is the middle one (never the reading date, never the due date).
- amount_within_due_date: the total printed next to PAYABLE WITHIN DUE DATE (it includes all taxes and FPA). Not the 'current bill' subtotal, not a tax/FPA/surcharge line.
- amount_after_due_date: the FIRST figure next to PAYABLE AFTER DUE DATE, the one labelled 'Upto <date>'. It is always larger than amount_within_due_date.
- units_consumed: units of the CURRENT month only (present reading minus previous reading, or the UNITS / UNITS CONSUMED value). Not a number from the history table. Use null if two-rate peak/off-peak units are printed.
- If a value is not readable in the text, use null. Never guess."""

def _hf(): return os.getenv("LLM_BACKEND") == "hf"

def _client():
    from openai import OpenAI
    return OpenAI(base_url=os.getenv("LLM_BASE_URL") or None, api_key=os.getenv("LLM_API_KEY", "none"))

def _schema_prompt():
    fields = "\n".join(f'- "{f}": {FIELD_HELP[f]}' for f in FIELDS)
    return ("You extract structured data from a Pakistani electricity bill.\n"
            "Return ONLY a JSON object with exactly these keys (null if absent):\n"
            f"{fields}\nDates as printed. Amounts and units as plain numbers without currency symbols.\n\n" + GUIDE)

def _parse_json(s):
    s = re.sub(r"^```(?:json)?|```$", "", s.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", s, re.S)
    try: d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError: d = {}
    return {f: d.get(f) for f in FIELDS}

@lru_cache(maxsize=1)
def _examples():
    """Few-shot (OCR text -> gold JSON) built from DEV bills only. Needs BB_DATA (data dir) and ocr_cache/."""
    d = os.getenv("BB_DATA")
    if not d: return []
    try:
        labels = json.load(open(f"{d}/labels.json", encoding="utf-8")); meta = json.load(open(f"{d}/meta.json", encoding="utf-8"))
    except Exception:
        return []
    from .ocr import to_text
    ex = []
    for name in [n for n in os.getenv("BB_FEWSHOT", "bill05.jpg,bill29.jpg").split(",") if n]:
        cf = pathlib.Path("ocr_cache") / f"{name}.json"
        if meta.get(name, {}).get("split") != "dev" or not cf.exists() or name not in labels: continue
        ex.append((to_text(json.load(open(cf))), {f: labels[name].get(f) for f in FIELDS}))
    return ex

def build_text_messages(ocr_text):
    msgs = [{"role": "system", "content": _schema_prompt()}]
    for txt, gold in _examples():
        msgs += [{"role": "user", "content": f"OCR text of the bill (layout preserved):\n\n{txt}"},
                 {"role": "assistant", "content": json.dumps(gold, ensure_ascii=False)}]
    msgs.append({"role": "user", "content": f"OCR text of the bill (layout preserved):\n\n{ocr_text}"})
    return msgs

def extract_llm(ocr_text, model=None):
    if _hf():
        from . import hf_local; return hf_local.extract_llm(ocr_text)
    r = _client().chat.completions.create(model=model or os.getenv("LLM_MODEL", "gpt-4o-mini"), temperature=0,
                                          messages=build_text_messages(ocr_text))
    return _parse_json(r.choices[0].message.content)

def extract_vlm(img_bgr, model=None):
    if _hf():
        from . import hf_local; return hf_local.extract_vlm(img_bgr)
    b64 = base64.b64encode(cv2.imencode(".jpg", img_bgr)[1]).decode()
    r = _client().chat.completions.create(
        model=model or os.getenv("VLM_MODEL", "gpt-4o-mini"), temperature=0,
        messages=[{"role": "system", "content": _schema_prompt()},
                  {"role": "user", "content": [
                      {"type": "text", "text": "Extract the fields from this bill image."},
                      {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]}])
    return _parse_json(r.choices[0].message.content)

def answer_question(question, bills, history=None, model=None):
    """Grounded Q&A over extracted bill(s). bills = list of field dicts (newest first)."""
    if _hf():
        from . import hf_local; return hf_local.answer_question(question, bills, history)
    sys = ("You are BillBuddy, a helpful assistant for Pakistani utility bills. Answer ONLY from the "
           "extracted bill data provided. If a value is missing say so. Show simple arithmetic explicitly "
           "(e.g. difference in units/amount between months). Be concise; Urdu/English as the user writes.")
    msgs = [{"role": "system", "content": sys},
            {"role": "user", "content": "Bills (JSON, newest first):\n" + json.dumps(bills, indent=2, default=str)}]
    msgs += history or []
    msgs.append({"role": "user", "content": question})
    r = _client().chat.completions.create(model=model or os.getenv("LLM_MODEL", "gpt-4o-mini"),
                                          temperature=0.2, messages=msgs)
    return r.choices[0].message.content
