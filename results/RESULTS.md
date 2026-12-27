# Results (23 held-out test bills, 180 labelled field answers)

| Method | Overall field accuracy | Bills with every field correct | Seconds per bill (OCR cached) |
|---|---|---|---|
| A. Rules (OCR + regex/logic) | 87.2% (157/180) | 43.5% (10/23) | 3.7 |
| C. Vision-language model (Qwen2.5-VL-3B, image only) | 76.1% (137/180) | 21.7% (5/23) | 14.4 |
| B. OCR + LLM (Qwen2.5-VL-3B as text model) | 60.6% (109/180) | 8.7% (2/23) | 12.4 |

OCR itself ran on a Kaggle CPU at about 90 s per bill (PaddleOCR, English).

## Accuracy by field

| Field | A. Rules | B. OCR + LLM | C. VLM |
|---|---|---|---|
| company | 100% | 100% | 95.7% |
| reference number | 100% | 34.8% | 65.2% |
| billing month | 100% | 78.3% | 87.0% |
| issue date | 95.7% | 60.9% | 56.5% |
| due date | 95.7% | 60.9% | 82.6% |
| units consumed | 89.5% | 84.2% | 89.5% |
| amount within due date | 69.6% | 47.8% | 78.3% |
| amount after due date | 47.8% | 21.7% | 56.5% |

## Accuracy by layout

| Layout (test bills) | A. Rules | B. OCR + LLM | C. VLM |
|---|---|---|---|
| Standard single-phase (19) | 86.1% | 66.9% | 82.1% |
| Three-phase MDI (3) | 95.2% | 28.6% | 47.6% |
| Alternate single-phase (1) | 87.5% | 25.0% | 37.5% |

The alternate layout has a single test bill, so that row is an example, not evidence.

## Preprocessing comparison (rules only)

87.2% with preprocessing, 86.1% without (a difference of 2 field answers out of 180). Not measured for methods B and C.

## Caveats

* Small dataset (29 bills, one company); the labels were produced with AI assistance and checked by hand.
* Scoring is strict exact match after normalisation, so 6644.99 against a label of 6645 counts as wrong.
* OCR accuracy on its own (character error rate) was not measured.
