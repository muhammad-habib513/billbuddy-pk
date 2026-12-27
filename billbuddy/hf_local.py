"""Local Hugging Face backend (for Kaggle/Colab GPU, no API key needed).
One Qwen2.5-VL model serves BOTH method B (text-only prompt on OCR text) and method C (image prompt).
Enable with:  os.environ["LLM_BACKEND"] = "hf"   (optional: HF_VLM=Qwen/Qwen2.5-VL-7B-Instruct)
"""
import os, json
import torch
from PIL import Image
import cv2

_M = _P = None

def _load():
    global _M, _P
    if _M is None:
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        name = os.getenv("HF_VLM", "Qwen/Qwen2.5-VL-3B-Instruct")
        _M = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            name, torch_dtype=torch.float16, device_map="auto")          # T4 has no bf16 -> fp16
        _P = AutoProcessor.from_pretrained(name, min_pixels=256 * 28 * 28, max_pixels=1400 * 28 * 28)
    return _M, _P

@torch.inference_mode()
def _generate(messages, image=None, max_new_tokens=400):
    m, p = _load()
    text = p.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = p(text=[text], images=[image] if image is not None else None,
               return_tensors="pt", padding=True).to(m.device)
    out = m.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return p.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]

def extract_llm(ocr_text):
    from .llm import build_text_messages, _parse_json
    msgs = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in build_text_messages(ocr_text)]
    return _parse_json(_generate(msgs, max_new_tokens=300))

def extract_vlm(img_bgr):
    from .llm import _schema_prompt, _parse_json
    pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    msgs = [{"role": "system", "content": [{"type": "text", "text": _schema_prompt()}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Extract the fields from this bill image."}]}]
    return _parse_json(_generate(msgs, pil))

def answer_question(question, bills, history=None):
    sys = ("You are BillBuddy, an assistant for Pakistani utility bills. Answer ONLY from the extracted bill "
           "data. If a value is missing say so. Show simple arithmetic explicitly. Be concise.")
    msgs = [{"role": "system", "content": [{"type": "text", "text": sys}]},
            {"role": "user", "content": [{"type": "text", "text": "Bills (JSON, newest first):\n" + json.dumps(bills, indent=2, default=str)}]}]
    for h in history or []:
        msgs.append({"role": h["role"], "content": [{"type": "text", "text": h["content"]}]})
    msgs.append({"role": "user", "content": [{"type": "text", "text": question}]})
    return _generate(msgs, max_new_tokens=300)
