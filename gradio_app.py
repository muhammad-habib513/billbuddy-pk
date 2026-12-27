"""Gradio demo for BillBuddy PK (Kaggle/Colab).
In a notebook:  from gradio_app import build; build().launch(share=True)
Uses the local Qwen model on the GPU (LLM_BACKEND=hf) by default, so no API credits are needed."""
import os, json, pathlib
os.environ.setdefault("LLM_BACKEND", "hf")
DATA = os.environ.get("BB_DATA") or ("/kaggle/working/data" if os.path.isdir("/kaggle/working/data") else "data")
os.environ.setdefault("BB_DATA", DATA)

import cv2, gradio as gr
from billbuddy.preprocess import load_image
from billbuddy import pipeline
from billbuddy.validate import validate
from billbuddy.llm import answer_question
from billbuddy.schema import FIELDS

def _text(c):                       # Gradio 6 may hand back content blocks instead of a plain string
    if isinstance(c, list):
        return " ".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in c)
    return str(c)

def _cached_ocr(name, pre):
    """Instant OCR for sample bills that were already processed (ocr_cache/<name>.json)."""
    cf = pathlib.Path("ocr_cache") / f"{name}{'' if pre else '_nopre'}.json"
    if cf.exists():
        from billbuddy.ocr import to_text
        items = json.load(open(cf)); return items, to_text(items)
    return None

def build():
    img_dir = pathlib.Path(DATA) / "images"
    samples = sorted(p.name for p in img_dir.glob("*.jpg")) if img_dir.exists() else []

    def extract(files, picked, method, pre):
        paths = [f if isinstance(f, str) else f.name for f in (files or [])]
        paths += [str(img_dir / s) for s in (picked or [])]
        if not paths: raise gr.Error("Upload a bill or pick a sample bill first.")
        gal, rows, bills = [], [], []
        for path in paths:
            name = os.path.basename(path)
            try:
                res = pipeline.run(load_image(path), method, pre, ocr_cache=_cached_ocr(name, pre))
            except Exception as e:
                rows.append([name, "ERROR", f"{type(e).__name__}: {e}"[:300]]); continue
            norm, flags = validate(res["fields"])
            img = res["image"].copy()
            for it in res["items"]:
                x0, y0, x1, y1 = map(int, it["box"]); cv2.rectangle(img, (x0, y0), (x1, y1), (0, 160, 0), 2)
            gal.append((cv2.cvtColor(img, cv2.COLOR_BGR2RGB), name))
            rows += [[name, k, norm[k]] for k in FIELDS]
            rows += [[name, f"check ({lvl})", f"{fld}: {msg}"] for lvl, fld, msg in flags]
            rows.append([name, "time", f"{res['seconds']:.1f}s"])
            bills.append(norm)
        return gal, rows, bills

    def chat(q, history, bills):
        hist = [{"role": m["role"], "content": _text(m["content"])} for m in (history or [])]
        if not bills:
            ans = "Please extract at least one bill first (click Extract), then ask your question."
        else:
            data = sorted(bills, key=lambda d: d.get("issue_date") or "", reverse=True)
            try: ans = answer_question(q, data, hist)
            except Exception as e: ans = f"Error: {type(e).__name__}: {e}"
        return hist + [{"role": "user", "content": q}, {"role": "assistant", "content": ans}], ""

    with gr.Blocks(title="BillBuddy PK") as demo:
        gr.Markdown("# 🧾 BillBuddy PK — Utility Bill Assistant\nUpload bills or pick samples, choose a method, click **Extract**, then ask questions below.")
        state = gr.State([])
        with gr.Row():
            files = gr.File(file_count="multiple", file_types=["image", ".pdf"], label="Upload bill photos / PDFs")
            with gr.Column():
                picked = gr.Dropdown(samples, multiselect=True, label="…or pick sample bills (instant OCR)")
                method = gr.Dropdown(list(pipeline.METHODS), value="rules", label="Method")
                pre = gr.Checkbox(True, label="Preprocess")
                btn = gr.Button("Extract", variant="primary")
        gallery = gr.Gallery(label="Preprocessed bill + OCR boxes")
        table = gr.Dataframe(headers=["bill", "field", "value"], label="Extracted fields, checks and time", wrap=True)
        btn.click(extract, [files, picked, method, pre], [gallery, table, state])
        try: bot = gr.Chatbot(type="messages", label="Ask about your bills", height=350)
        except TypeError: bot = gr.Chatbot(label="Ask about your bills", height=350)   # newer Gradio: messages is the default
        box = gr.Textbox(placeholder="e.g. What is the due date? Which bill has the highest amount?", label="Your question")
        box.submit(chat, [box, bot, state], [bot, box])
    return demo
