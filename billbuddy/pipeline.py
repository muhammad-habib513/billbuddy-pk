import time
from .preprocess import preprocess
from .ocr import run_ocr, to_text
from .rules import extract_rules
from .llm import extract_llm, extract_vlm

METHODS = {"rules": "A: OCR + Rules (baseline)",
           "ocr_llm": "B: OCR + LLM",
           "vlm": "C: Vision-Language Model (no OCR)"}

def run(img, method="ocr_llm", do_preprocess=True, ocr_cache=None):
    t0 = time.time()
    proc = preprocess(img) if do_preprocess else img
    items, text = ocr_cache if ocr_cache else (None, None)
    if method in ("rules", "ocr_llm") and text is None:
        items = run_ocr(proc); text = to_text(items)
    if method == "rules":   fields = extract_rules(text)
    elif method == "ocr_llm": fields = extract_llm(text)
    elif method == "vlm":   fields = extract_vlm(proc)
    else: raise ValueError(method)
    return {"fields": fields, "text": text, "items": items or [], "image": proc, "seconds": time.time() - t0}
