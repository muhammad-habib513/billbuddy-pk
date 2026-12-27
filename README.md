# BillBuddy PK

Extract key fields from photos of Pakistani (LESCO) electricity bills, check them, and chat about them.
Course project: *Multimodal Document Assistant* (NLP).

The project compares three ways to read a bill, all with pretrained models and no training:

| | Method | Reads | Overall field accuracy* |
|---|---|---|---|
| A | **Rules**: OCR text + regular expressions and logic | OCR text | **87.2%** |
| C | **Vision-language model** (Qwen2.5-VL-3B) | the image | 76.1% |
| B | **OCR + LLM** (Qwen2.5-VL-3B as a text model, 2 worked examples) | OCR text | 60.6% |

\*23 held-out test bills, 180 labelled field answers, exact match after normalisation. Full tables, per-field
and per-layout breakdowns and caveats: [`results/RESULTS.md`](results/RESULTS.md).
The simple rule-based method won; the vision model was best on the two amount fields, which suggests a hybrid
(rules first, vision model for missing or invalid fields). The hybrid is **not** built or tested here.

## How it works

```
bill photo / PDF -> preprocess (resize, deskew, denoise, CLAHE) -> OCR (PaddleOCR, EasyOCR fallback)
                                   |                                        |
                                   |                          layout-preserving text
                                   |                         /                 \
                                   +--> C. VLM (image)   A. Rules          B. OCR + LLM
                                                  \            |               /
                                                   normalise + validate -> fields table + chat (Gradio / Streamlit)
```

Fields: company, reference number, billing month, issue date, due date, units consumed, amount within the due date,
amount after the due date (the "Upto" figure).

## Repository layout

```
billbuddy/          preprocess.py  ocr.py  rules.py  llm.py  hf_local.py  schema.py  validate.py  pipeline.py
evaluate.py         evaluation: per-field, per-layout, per-bill accuracy, errors, timing
dump_ocr.py         OCR every bill once and cache it (OCR is slow on CPU)
split_pdf.py        turn a PDF of bill photos into data/images/billNN.jpg
gradio_app.py       demo UI (sample picker, method choice, OCR boxes, validation, chat)
app.py              Streamlit version of the demo
notebooks/          Kaggle notebooks (one-shot run, and live demo)
tests/              unit tests for rules, normalisation and validation (no OCR/model needed)
docs/               evaluation preparation guide (PDF)
data/               format of the data (images and real labels are NOT included, see data/README.md)
```

## Quick start

```bash
pip install -r requirements.txt            # a GPU is recommended for the VLM / LLM methods
python split_pdf.py my_bills.pdf           # -> data/images/bill01.jpg ...  (or add your own images)
python dump_ocr.py --data data             # OCR once; about 90 s per bill on CPU
```

Choose how the language model runs (environment variables):

* **Local GPU (no API key):** `LLM_BACKEND=hf` (optional `HF_VLM=Qwen/Qwen2.5-VL-3B-Instruct`)
* **OpenAI-compatible API:** `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, `VLM_MODEL`
* `BB_DATA=data` lets method B use two worked examples taken from the *dev* bills

```bash
python evaluate.py --data data --methods rules ocr_llm vlm     # needs labels.json and meta.json
python -c "from gradio_app import build; build().launch(share=True)"   # or: streamlit run app.py
pytest                                                          # unit tests, no GPU needed
```

On Kaggle, use the notebooks in `notebooks/` (GPU + Internet on; datasets named `billbuddy-code` and `billbuddy-data`).

## Data and privacy

The 29 bill photos contain names, addresses and reference numbers, so they and the real `labels.json` are **not**
in this repository (see `.gitignore` and [`data/README.md`](data/README.md)). `data/labels.example.json` shows the
label format with made-up values; `data/meta.json` is the real dev/test split.

## Evaluation protocol

* 6 dev bills were used to tune the rules and pick the two prompt examples; 23 test bills were held out and scored once.
* A prediction is correct only if it equals the label after normalisation (numbers by value, dates parsed, months as
  year-month, reference numbers by digits, text ignoring case).
* Units are not scored on three-phase bills (peak and off-peak units are printed separately).

## Limitations

Small dataset (29 bills, one company); labels were made with AI assistance and checked by hand; OCR runs slowly on
CPU and reads English only; a 3B model struggles with small digits and jumbled OCR text; OCR accuracy on its own was
not measured; the preprocessing comparison was run for the rules method only and the effect (87.2% vs 86.1%) is small.

## License

MIT, see [`LICENSE`](LICENSE). Replace `<your name>` in the license before publishing.
