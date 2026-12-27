"""OCR wrapper: PaddleOCR (3.x/2.x) with automatic EasyOCR fallback + layout-preserving text.
Force a backend with  os.environ["OCR_BACKEND"] = "easyocr"  (or "paddle")."""
import os
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("FLAGS_use_mkldnn", "0")
from functools import lru_cache
import numpy as np

@lru_cache(maxsize=1)
def _paddle():
    from paddleocr import PaddleOCR
    off = dict(use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False)
    attempts = [dict(lang="en", enable_mkldnn=False, **off), dict(lang="en", **off),
                dict(use_angle_cls=True, lang="en", show_log=False)]
    last = None
    for kw in attempts:
        try: return PaddleOCR(**kw)
        except (TypeError, ValueError) as e: last = e
    raise last

@lru_cache(maxsize=1)
def _easy():
    import easyocr
    try: return easyocr.Reader(["en"], gpu=True)
    except Exception: return easyocr.Reader(["en"], gpu=False)

def _item(text, score, poly):
    p = np.array(poly, dtype=float).reshape(-1, 2)
    x0, y0 = p.min(0); x1, y1 = p.max(0)
    return {"text": str(text), "score": float(score), "box": [x0, y0, x1, y1], "poly": p.tolist()}

def _run_paddle(img):
    eng, items = _paddle(), []
    try:                                                         # 3.x API
        for page in eng.predict(img):
            for t, s, p in zip(page["rec_texts"], page["rec_scores"], page["rec_polys"]):
                items.append(_item(t, s, p))
    except AttributeError:                                       # 2.x API
        for page in eng.ocr(img, cls=True) or []:
            for p, (t, s) in page or []:
                items.append(_item(t, s, p))
    return items

def _run_easy(img):
    return [_item(t, s, p) for p, t, s in _easy().readtext(img)]

def run_ocr(img):
    if os.getenv("OCR_BACKEND") == "easyocr": return _run_easy(img)
    try:
        return _run_paddle(img)
    except Exception as e:           # e.g. Paddle 3.x oneDNN/PIR crash on CPU
        print(f"[ocr] PaddleOCR failed ({type(e).__name__}); switching to EasyOCR for this session")
        os.environ["OCR_BACKEND"] = "easyocr"
        return _run_easy(img)

def to_text(items, y_tol=0.6):
    """Group boxes into visual lines (same y-centre), sort left->right."""
    if not items: return ""
    items = sorted(items, key=lambda i: (i["box"][1] + i["box"][3]) / 2)
    lines, cur, cur_y, cur_h = [], [], None, None
    for it in items:
        yc, h = (it["box"][1] + it["box"][3]) / 2, it["box"][3] - it["box"][1]
        if cur and abs(yc - cur_y) > y_tol * max(h, cur_h):
            lines.append(cur); cur = []
        cur.append(it); cur_y, cur_h = yc, max(h, 1)
    if cur: lines.append(cur)
    return "\n".join("   ".join(i["text"] for i in sorted(l, key=lambda i: i["box"][0])) for l in lines)
