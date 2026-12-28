<div align="center">

<img src="docs/images/banner.svg" alt="BillBuddy PK: turn a photo of an electricity bill into trustworthy, structured data" width="100%">

<br>

[![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-3776AB?logo=python&logoColor=white)](#quick-start)
[![OCR](https://img.shields.io/badge/OCR-PaddleOCR-2932E1)](#how-it-works)
[![VLM](https://img.shields.io/badge/VLM-Qwen2.5--VL--3B-6366F1)](#how-it-works)
[![Accuracy](https://img.shields.io/badge/field%20accuracy-87.2%25-16A34A)](#results)
[![Tests](https://img.shields.io/badge/tests-15%20passed-22C55E)](#built-to-be-trusted)
[![License](https://img.shields.io/badge/license-MIT-0E9AA7)](LICENSE)

### Snap a bill. Get the data. Ask it anything.

[How it works](#how-it-works) &nbsp;·&nbsp; [Results](#results) &nbsp;·&nbsp; [What you get](#what-you-get) &nbsp;·&nbsp; [Quick start](#quick-start) &nbsp;·&nbsp; [Privacy](#data-and-privacy)

</div>

---

## The idea

A monthly electricity bill in Pakistan is a crumpled piece of paper: tilted in the photo, stamped by a shopkeeper,
scribbled on, printed in two languages, with the one number you need (**how much, by when?**) hiding between a tax
line and a barcode.

**Can a free, open-source stack read that reliably, without training a single model?**

BillBuddy PK answers by putting three approaches head to head on real phone photos of LESCO bills: classic **rules**,
an **LLM** reading OCR text, and a **vision-language model** that looks at the picture itself. The result is not what
you might expect, and it is shown in full below.

<table>
<tr>
<td width="33%" valign="top"><h4>📷 Real, messy photos</h4>Tilt, stamps, glare, handwriting, a punched hole through the due date. No clean scans, no cherry-picking.</td>
<td width="33%" valign="top"><h4>🧠 Three methods, one fair test</h4>Same bills, same fields, same scoring. Tuned on 6 dev bills, scored once on 23 held-out ones.</td>
<td width="33%" valign="top"><h4>🛡️ Checked, not blindly trusted</h4>A validation layer flags impossible values (a due date before the issue date, a late amount below the on-time one).</td>
</tr>
<tr>
<td valign="top"><h4>🔒 Private by design</h4>Everything runs locally. No bill photo is sent to an API, and no personal data is in this repo.</td>
<td valign="top"><h4>🆓 Free and open</h4>Pretrained PaddleOCR and Qwen2.5-VL. Nothing was trained; no API credits needed.</td>
<td valign="top"><h4>🧪 Tested</h4>15 unit tests on the extraction logic run in under a second, with no GPU.</td>
</tr>
</table>

## How it works

<img src="docs/images/how-it-works.svg" alt="Pipeline: bill photo, preprocess, OCR, three extraction methods (rules, OCR + LLM, vision-language model), validation, fields and chat" width="100%">

<details>
<summary><b>The pipeline in words</b> (click to expand)</summary>

1. **Preprocess**: resize to at most 2000 px, straighten small tilts, remove noise, boost local contrast (CLAHE).
2. **OCR**: PaddleOCR finds and reads every text box. Boxes on the same visual line are joined, so `Due Date  23 NOV 26` stays together. EasyOCR is an automatic fallback.
3. **Extract**, three ways:
   - **A. Rules**: a regular expression reads the caption line printed under every bill's barcode (month, reference, amounts, due date), with label rules and arithmetic (units = present minus previous reading) as backup.
   - **B. OCR + LLM**: Qwen reads the OCR text, guided by a short LESCO cheat-sheet and two worked examples.
   - **C. Vision-language model**: Qwen2.5-VL reads the image directly, so it can recover values the OCR missed.
4. **Validate**: normalise values (numbers, dates) and flag anything implausible.
5. **Use**: a table of fields, the OCR boxes drawn on the bill, and a chat that answers only from the extracted data.

</details>

## Results

<img src="docs/images/results.svg" alt="Overall accuracy: rules 87.2%, vision model 76.1%, OCR + LLM 60.6%, plus accuracy by field" width="100%">

**What the numbers say**

* 🥇 **The simplest method won overall (87.2%).** The rules exploit a structure specific to these bills, and a 3B-parameter model does not automatically beat a well-aimed rule.
* 👁️ **But no method wins every field.** The vision model reads the two amount fields better than the rules (78% vs 70% and 57% vs 48%), because it can see values the OCR dropped.
* 🧩 **That points to a hybrid** (rules first, vision model only for missing or invalid fields). It is the next step, **not built or tested yet**.
* ⚠️ **Even the best method gets every field right on only 43.5% of bills**, which is why the validation layer matters.

Full tables and caveats: [`results/RESULTS.md`](results/RESULTS.md).

## What you get

<img src="docs/images/demo.svg" alt="Illustration of the demo: choose a bill and method, see extracted fields with checks, ask questions in chat" width="100%">

*An illustration with made-up values (the real bills are private). The app lets you upload a photo or pick a sample bill, choose a method, see the OCR boxes, the extracted fields with checks and timing, and ask questions such as "which month had more units?" across several bills.*

## Which method when?

| | **A. Rules** | **B. OCR + LLM** | **C. Vision-language model** |
|---|---|---|---|
| Reads | OCR text | OCR text | the image |
| Overall accuracy | **87.2%** | 60.6% | 76.1% |
| Time per bill\* | 3.7 s | 12.4 s | 14.4 s |
| Needs a GPU | no | yes | yes |
| Explainable | fully | partly | least |
| Best when | the layout is stable | layouts vary and OCR is clean | OCR is unreliable |
| Breaks when | OCR drops or scrambles text | OCR text is jumbled | digits are tiny |

\*After OCR, which took about 90 s per bill on a CPU (cached once per bill).

## Quick start

```bash
pip install -r requirements.txt            # a GPU is recommended for the VLM and LLM methods
python split_pdf.py my_bills.pdf           # PDF of bill photos -> data/images/bill01.jpg ...  (or add your own images)
python dump_ocr.py --data data             # OCR every bill once and cache it
```

Choose how the language model runs (environment variables; on Windows use `set NAME=value`):

| Setting | Meaning |
|---|---|
| `LLM_BACKEND=hf` | local Qwen2.5-VL on your GPU, no API key (optional `HF_VLM=Qwen/Qwen2.5-VL-3B-Instruct`) |
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, `VLM_MODEL` | any OpenAI-compatible API instead |
| `BB_DATA=data` | lets method B use two worked examples from the *dev* bills |

```bash
python evaluate.py --data data --methods rules ocr_llm vlm                  # needs data/labels.json and data/meta.json
python -c "from gradio_app import build; build().launch(share=True)"       # demo UI  (or: streamlit run app.py)
pytest                                                                      # unit tests, no GPU needed
```

**On Kaggle:** use the notebooks in [`notebooks/`](notebooks) with GPU and Internet turned on (datasets named `billbuddy-code` and `billbuddy-data`).

## Built to be trusted

* **No peeking.** Rules were tuned and prompt examples chosen on 6 dev bills. The 23 test bills were scored once, and the rules were not changed afterwards.
* **Strict scoring.** A value counts only if it equals the label after normalisation (numbers by value, dates parsed, months as year-month, IDs by digits). So `6644.99` against a label of `6645` counts as wrong.
* **Honest scope.** Units are not scored on three-phase bills, which print peak and off-peak units separately.
* **Tested logic.** [`tests/`](tests) covers the rules, normalisation and validation using synthetic text.
* **An evaluation guide** with the concepts, error analysis and likely questions: [`docs/BillBuddy_Evaluation_Guide.pdf`](docs/BillBuddy_Evaluation_Guide.pdf).

## Repository map

```
billbuddy/      preprocess.py  ocr.py  rules.py  llm.py  hf_local.py  schema.py  validate.py  pipeline.py
evaluate.py     per-field, per-layout and per-bill accuracy, errors, timing
dump_ocr.py     OCR every bill once and cache it
split_pdf.py    PDF of bill photos -> data/images/billNN.jpg
gradio_app.py   demo UI: sample picker, method choice, OCR boxes, validation, chat
app.py          Streamlit version of the demo
notebooks/      Kaggle notebooks (one-shot run, live demo)
tests/          unit tests (no OCR or model needed)
docs/           evaluation guide (PDF) and the images used in this README
data/           data format only; images and real labels are not included
results/        RESULTS.md with all tables
```

## Data and privacy

The 29 bill photos contain names, addresses and reference numbers, so they and the real `labels.json` are **not**
in this repository (see `.gitignore` and [`data/README.md`](data/README.md)). `data/labels.example.json` shows the
label format with made-up values, and `data/meta.json` is the real dev/test split. Because the models run locally,
no bill leaves your machine.

## Honest limitations

* A small dataset: 29 bills from one company, 23 for testing. Differences of a field or two are not meaningful, and the alternate layout has a single test bill.
* Labels were made with AI assistance and checked by hand.
* OCR is slow on a CPU (about 90 s per bill) and reads English only.
* A 3B model struggles with tiny digits and jumbled OCR text.
* OCR accuracy on its own was not measured, and the preprocessing comparison (87.2% vs 86.1%) was run for the rules method only; the effect is small.

## Roadmap

Ideas, not promises: a hybrid that falls back to the vision model only when rules fail, a larger model and higher-resolution crops of the amount box, OCR on a GPU, Urdu text support, more companies and months, and a tolerance-based metric.

## License

MIT, see [`LICENSE`](LICENSE). BillBuddy PK is an independent student project and is not affiliated with LESCO or any utility.
