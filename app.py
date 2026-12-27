import json, cv2, pandas as pd, streamlit as st
from billbuddy.preprocess import load_image
from billbuddy import pipeline
from billbuddy.validate import validate
from billbuddy.llm import answer_question
from billbuddy.schema import FIELDS

st.set_page_config(page_title="BillBuddy PK", page_icon="🧾", layout="wide")
st.title("🧾 BillBuddy PK — Utility Bill Understanding Assistant")
st.caption("PaddleOCR + LLM/VLM extraction, validation, and grounded Q&A for Pakistani utility bills")

with st.sidebar:
    method = st.selectbox("Extraction method", list(pipeline.METHODS), format_func=pipeline.METHODS.get, index=1)
    pre = st.checkbox("Preprocess (deskew + denoise + CLAHE)", True)
    show_boxes = st.checkbox("Show OCR boxes", True)
    if st.button("Clear bills"): st.session_state.clear()

st.session_state.setdefault("bills", []); st.session_state.setdefault("chat", [])
files = st.file_uploader("Upload bill image(s) / PDF — upload several months to compare",
                         type=["jpg", "jpeg", "png", "pdf"], accept_multiple_files=True)

if files and st.button("Extract", type="primary"):
    st.session_state.bills = []
    for f in files:
        with st.spinner(f"Reading {f.name}..."):
            res = pipeline.run(load_image(f.getvalue(), f.name), method, pre)
        norm, flags = validate(res["fields"])
        st.session_state.bills.append({"name": f.name, "res": res, "norm": norm, "flags": flags})

for b in st.session_state.bills:
    st.subheader(b["name"])
    c1, c2 = st.columns([1, 1])
    img = b["res"]["image"].copy()
    if show_boxes:
        for it in b["res"]["items"]:
            x0, y0, x1, y1 = map(int, it["box"]); cv2.rectangle(img, (x0, y0), (x1, y1), (0, 160, 0), 2)
    c1.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_container_width=True)
    df = pd.DataFrame({"field": FIELDS, "raw": [b["res"]["fields"].get(f) for f in FIELDS],
                       "normalised": [b["norm"][f] for f in FIELDS]})
    c2.dataframe(df, hide_index=True, use_container_width=True)
    c2.caption(f"⏱ {b['res']['seconds']:.1f}s")
    for lvl, f, msg in b["flags"]:
        {"error": c2.error, "warn": c2.warning, "missing": c2.info}[lvl](f"**{f}**: {msg}")
    with st.expander("OCR text"): st.code(b["res"]["text"] or "(no OCR in VLM mode)")
    c2.download_button("Download JSON", json.dumps(b["norm"], default=str, indent=2), f"{b['name']}.json")

if st.session_state.bills:
    st.divider(); st.subheader("💬 Ask about your bill(s)")
    for m in st.session_state.chat: st.chat_message(m["role"]).write(m["content"])
    if q := st.chat_input("e.g. Why is this month higher? When is the due date? How much if I pay late?"):
        st.chat_message("user").write(q)
        data = sorted([b["norm"] for b in st.session_state.bills], key=lambda d: d.get("issue_date") or "", reverse=True)
        ans = answer_question(q, data, st.session_state.chat)
        st.session_state.chat += [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]
        st.chat_message("assistant").write(ans)
